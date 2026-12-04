"""Ambiguous persona pairs: threshold placement fires where intended, oracle limits match."""

# pylint: disable=missing-function-docstring

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from evaluation.benchmarks.ambiguous_pairs import (
    continuing,
    PAIR_TYPES,
    ConstraintSpec,
    PairConfig,
    Task,
    draw_pair,
    threshold_interval,
)
from evaluation.benchmarks.pair_labels import shared_utterance
from evaluation.benchmarks.pair_round import intent_direction, intent_match
from uncertain_feedback.data_collection.dataset_auto_correction.clips import (
    sample_arm_q,
)
from uncertain_feedback.planners.mpc.arm_features import arm_motion_series
from uncertain_feedback.planners.mpc.costs import (
    GeneratedPythonCost,
    build_generated_cost_context,
)
from uncertain_feedback.planners.mpc.kinematics import _compose_q
from uncertain_feedback.simulated_users import compute_violations, first_complaint

_CARE_TASKS = Path(__file__).resolve().parents[1] / "evaluation/conf/care_tasks"


@pytest.fixture(scope="module", name="task")
def _task() -> Task:
    return Task.load("bathing", _CARE_TASKS)


def _sweep(task: Task, seed: int, frames: int = 60) -> np.ndarray:
    """An arm sweep between two sampled poses, speeding up then slowing down."""
    rng = np.random.default_rng(seed)
    a, b = sample_arm_q(rng, task.human), sample_arm_q(rng, task.human)
    s = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, frames))
    return a[None] + s[:, None] * (b - a)[None]


def test_speed_caps_start_at_their_floor() -> None:
    assert ConstraintSpec("speed", "wrist_speed", 1).threshold_range()[0] == 0.25
    for direction in (1, -1):
        spec = ConstraintSpec("speed", "elbow_flexion_rate", direction)
        assert spec.threshold_range()[0] == 0.15


def test_threshold_interval_synthetic() -> None:
    stat = np.array([0.0, 0.1, 0.3, 0.2, 0.5, 0.6, 0.9, 0.8, 1.0])
    low, high = threshold_interval(stat, 6, 0.02, 2)
    assert low == pytest.approx(0.6 - 0.02)
    assert high == pytest.approx(0.9 - 0.02)
    b = 0.5 * (low + high)
    assert int(np.argmax(stat > b + 0.02)) == 6
    assert stat[: 6 - 2 + 1].max() <= b


@pytest.mark.parametrize(
    "spec",
    [
        ConstraintSpec("pose", "shoulder_elevation", 1),
        ConstraintSpec("pose", "elbow_flexion", -1),
        ConstraintSpec("coupled", "elbow_flexion", 1, "shoulder_elevation", -0.8),
        ConstraintSpec("speed", "wrist_speed", 1),
        ConstraintSpec("speed", "elbow_flexion_rate", -1),
        ConstraintSpec("speed", "wrist_speed", 1, notice="every_step"),
        ConstraintSpec("speed", "elbow_flexion_rate", -1, notice="every_step"),
    ],
)
def test_placed_threshold_complains_at_t(task: Task, spec: ConstraintSpec) -> None:
    margin = 0.0 if spec.kind == "speed" else task.cfg.corrections.trigger_threshold
    cut = task.cfg.corrections.history_cut
    for seed in range(20):
        motion = _sweep(task, seed)
        stat = spec.statistic(task.human, motion)
        for t in range(cut + 5, len(motion)):
            low, high = threshold_interval(stat, t, margin, cut)
            low = max(low, spec.threshold_range()[0])
            if low < high:
                user = spec.user("probe", 0.5 * (low + high))
                complaint = first_complaint(
                    user, task.human, motion, margin, motion[:1]
                )
                assert complaint is not None and complaint.step == t
                assert (
                    first_complaint(
                        user, task.human, motion[: t - cut + 1], 0.0, motion[:1]
                    )
                    is None
                )
                return
    pytest.fail(f"no sweep gave {spec.label} a placeable threshold")


@pytest.mark.parametrize(
    "spec",
    [
        ConstraintSpec("pose", "shoulder_abduction_adduction", 1),
        ConstraintSpec("pose", "shoulder_internal_external_rotation", -1),
        ConstraintSpec("coupled", "shoulder_elevation", -1, "elbow_flexion", 1.4),
    ],
)
def test_oracle_limit_matches_persona(task: Task, spec: ConstraintSpec) -> None:
    motion = _sweep(task, 0)
    threshold = float(np.median(spec.statistic(task.human, motion)))
    context = build_generated_cost_context(task.human, motion[:1], window=1)
    limit = GeneratedPythonCost(*spec.limit_code(threshold), context)
    persona = compute_violations(spec.user("probe", threshold), task.human, motion)
    np.testing.assert_allclose(limit.pose_excess(motion), persona, atol=1e-6)


@pytest.mark.parametrize("pair_type", PAIR_TYPES)
def test_draw_pair_returns_its_type(task: Task, pair_type: str) -> None:
    want = sorted(pair_type.split("+"))
    for seed in range(20):
        rng = np.random.default_rng(seed)
        drawn = draw_pair(
            rng, task, _sweep(task, seed, frames=40), PairConfig(), pair_type
        )
        if drawn is not None:
            kinds = ["speed" if s.kind == "speed" else "pose" for s, _ in drawn[1]]
            assert sorted(kinds) == want
            return
    pytest.fail(f"no sweep gave a {pair_type} pair")


def test_mppi_averaging_smooths_the_plan(task: Task) -> None:
    start, goal = task.start(np.random.default_rng(7))
    mppi = replace(
        task, cfg=replace(task.cfg, mppi_temperature=0.3, max_angle_delta=0.005)
    )
    jitter = {}
    for name, planner in (("argmin", task), ("mppi", mppi)):
        path = planner.plan(start, goal, [], 0, stop_on_stall=True)
        assert planner.reached(path, goal)
        rate = arm_motion_series(path, task.human)["elbow_flexion_rate"]
        jitter[name] = float(np.median(np.abs(np.diff(rate))))
    assert jitter["mppi"] < 0.5 * jitter["argmin"]


def test_every_step_notice_ignores_one_jerk(task: Task) -> None:
    motion = _sweep(task, 0, frames=40)
    spec = ConstraintSpec("speed", "wrist_speed", 1)
    cap = float(np.nanmax(spec.statistic(task.human, motion)))
    jerk = motion.copy()
    jerk[20:] += 0.3 * (motion[-1] - motion[0])
    mean_user = spec.user("mean", cap)
    every_user = replace(spec, notice="every_step").user("every", cap)
    assert first_complaint(mean_user, task.human, jerk, 0.0) is not None
    assert first_complaint(every_user, task.human, jerk, 0.0) is None


def test_windowed_oracle_caps_the_window_mean(task: Task) -> None:
    motion = _sweep(task, 1)
    spec = ConstraintSpec("speed", "wrist_speed", 1, oracle_window=5)
    stat = spec.statistic(task.human, motion)
    cap = 0.8 * float(np.nanmax(stat))
    context = build_generated_cost_context(task.human, motion[:1], window=1)
    limit = GeneratedPythonCost(*spec.limit_code(cap), context)
    excess = limit.speed_excess(motion[None])[0]
    assert excess == pytest.approx(np.nanmax(stat) - cap, rel=1e-6)


def test_shared_utterance_prefers_early_non_pace_match() -> None:
    labels = {
        "labels": {
            "a": ["Move my arm slowly.", "Keep my elbow bent.", "Lift my arm less."],
            "b": ["Move my arm more slowly.", "Bend my elbow more."],
        },
        "judge": {"matches": [[1, 1], [2, 2]]},
    }
    assert shared_utterance(labels) == "Keep my elbow bent."
    assert shared_utterance({**labels, "judge": {"matches": []}}) is None


def test_intent_match_spans_plan_to_own_correction(task: Task) -> None:
    plan, own = _sweep(task, 0), _sweep(task, 1)
    assert intent_match(task.human, own, own, plan) == pytest.approx(1.0)
    assert intent_match(task.human, plan, own, plan) == pytest.approx(0.0)
    assert intent_match(task.human, own[:5], own, plan) < 1.0


def test_intent_direction_ignores_size(task: Task) -> None:
    plan, own = _sweep(task, 0), _sweep(task, 1)
    overshoot = plan + 1.5 * (own - plan)
    assert intent_direction(task.human, overshoot, own, plan) == pytest.approx(1.0)
    assert intent_match(task.human, overshoot, own, plan) < 1.0
    assert intent_direction(task.human, 2 * plan - own, own, plan) == pytest.approx(
        -1.0
    )


def test_continuing_replays_the_reference(task: Task) -> None:
    reference = _sweep(task, 0, frames=12)
    deltas = continuing(reference, 5, 10)
    q = reference[5]
    for k in range(6):
        q = _compose_q(q, deltas[k])
        np.testing.assert_allclose(q, reference[6 + k], atol=1e-9)
    assert not deltas[6:].any()
