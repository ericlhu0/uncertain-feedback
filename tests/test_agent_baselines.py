"""Tests for the pure-agent grounder (LLM-written trajectories)."""

# pylint: disable=missing-function-docstring

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from evaluation.approaches import Approach, NoCostGen
from evaluation.approaches.grounders.llm_trajectory import (
    MAX_FREE_FRAMES,
    MAX_FREE_WAYPOINTS,
    LlmTrajectoryGrounder,
    _interpolate,
    feature_rows,
)
from evaluation.benchmarks.base import InteractionBenchmark
from evaluation.benchmarks.episode import run_episode
from evaluation.benchmarks.structs import InteractionTask
from uncertain_feedback.cost_generation import CostRound
from uncertain_feedback.evaluation_mechanism import EvalState
from uncertain_feedback.planners.mpc.config import MpcRunConfig, load_mpc_config
from uncertain_feedback.planners.mpc.costs import CompositeTrajectoryCost
from uncertain_feedback.planners.mpc.human import Human
from uncertain_feedback.simulated_users import get_persona

_SMOKE_MPC = (
    Path(__file__).resolve().parents[1] / "evaluation" / "conf" / "mpc_smoke.yaml"
)
# The coupled-bound persona: its comfortable elbow flexion falls as the arm is
# raised, so this goal makes the plan violate it only near the end (step 15/24).
_PERSONA = "triceps_long_head_contracture"
_GOAL = np.array([0.25, 0.32, 0.15])
_ELBOW, _WRIST = 3, 4


class _FakeModel:
    """Stand-in for ``OpenAIModel`` replaying canned responses."""

    def __init__(self, *responses: str) -> None:
        self.responses = list(responses)
        self.calls = 0
        self.prompt = ""
        self.images: Any = None

    def get_full_output(self, text_input: str, image_input: Any = None) -> str:
        self.prompt, self.images = text_input, image_input
        self.calls += 1
        return self.responses[min(self.calls, len(self.responses)) - 1]


class _Selector:
    """Records how often the harness's cluster selector is invoked."""

    def __init__(self) -> None:
        self.calls: list[dict[int, np.ndarray]] = []

    def __call__(self, candidates: dict[int, np.ndarray]) -> tuple[int, float]:
        self.calls.append(candidates)
        return min(candidates), 1.0


def _setup() -> tuple[MpcRunConfig, Human]:
    cfg = replace(load_mpc_config(_SMOKE_MPC), seed=0)
    return cfg, Human(pose=cfg.pose, arm=cfg.arm)


def _smoke_task(cfg: MpcRunConfig) -> InteractionTask:
    bench = InteractionBenchmark(
        name="smoke",
        personas=[_PERSONA],
        verbalizers=["joint_resolved"],
        goals=[list(_GOAL)],
        max_rounds=1,
    )
    return bench.generate_tasks(0, cfg)[0]


def _bind(
    grounder: LlmTrajectoryGrounder, cfg: MpcRunConfig, tmp_path: Path, *responses: str
) -> _FakeModel:
    grounder.reset(cfg, None, get_persona(_PERSONA), _smoke_task(cfg).seed, tmp_path)
    model = _FakeModel(*responses)
    grounder._llm = model
    return model


def _nominal_plan(human: Human, n_frames: int = 21) -> np.ndarray:
    """A stand-in for the harness's nominal continuation from ``human.q``."""
    ramp = np.linspace(0.0, 1.0, n_frames)[:, None]
    delta = np.array([0.0, 0.0, 0.0, 0.1, 0.2, -0.1, 0.3])
    return human.q[None] + ramp * delta


def _position_rows(human: Human, q: np.ndarray) -> np.ndarray:
    arm = human.fk_positions_from_q(q)
    return np.concatenate([arm[:, _ELBOW], arm[:, _WRIST]], axis=1)


def _response_payloads(payloads: list[dict[str, Any]]) -> str:
    return json.dumps(
        {
            "interpretations": [
                {"interpretation": f"reading {i}", **payload}
                for i, payload in enumerate(payloads)
            ],
            "reply": "moving your arm now",
        }
    )


def _response(key: str, rows: list[list[float]], count: int) -> str:
    return json.dumps(
        {
            "interpretations": [
                {"interpretation": f"reading {i}", key: rows} for i in range(count)
            ],
            "reply": "moving your arm now",
        }
    )


def test_past_interactions_reach_the_prompt_without_the_learned_limits(
    tmp_path: Path,
) -> None:
    cfg, human = _setup()
    plan = _nominal_plan(human)
    state_path = tmp_path / "state.pkl"
    EvalState(
        cfg=cfg,
        human=human,
        correction_traj=plan,
        window=5,
        base_extra_costs=CompositeTrajectoryCost(),
        reference_traj=plan,
        rejected_trajs=(plan,),
    ).save(state_path)
    image = tmp_path / "current.png"
    image.write_bytes(b"image")
    round_ = CostRound(
        index=0,
        goal=None,
        feedback_text="keep my arm lower",
        trigger_step=0,
        round_dir=tmp_path,
        state_path=state_path,
        cost_code="LEARNED_CODE",
        params={"limit": 1.0},
        summaries={"current": {"marker": 7, "angle": 1.23456789}},
        image_paths=(image,),
        description="LEARNED_DESCRIPTION",
        interpretation="LEARNED_INTERPRETATION",
        grounding="LEARNED_GROUNDING",
    )
    grounder = LlmTrajectoryGrounder(n_waypoints=1, history="rounds")
    grounder.rounds = lambda: [round_]
    waypoint = _position_rows(human, plan[-1:]).tolist()
    model = _bind(grounder, cfg, tmp_path, _response("waypoints", waypoint, 1))

    grounder.ground("lower", human, plan, _Selector())

    assert model.prompt.startswith("Past interactions with this same person")
    assert 'They said: "keep my arm lower"' in model.prompt
    assert "A candidate they marked wrong (21 frames):" in model.prompt
    assert '{"current": {"angle": 1.235, "marker": 7}}' in model.prompt
    assert "LEARNED" not in model.prompt
    assert model.images == [str(image)]


def test_transcript_carries_each_earlier_turn_into_the_next_prompt(
    tmp_path: Path,
) -> None:
    cfg, human = _setup()
    plan = _nominal_plan(human)
    waypoint = _position_rows(human, plan[-1:]).tolist()
    written = {
        "space": "positions",
        "kind": "waypoints",
        "rows": waypoint,
        "n_frames": 40,
    }
    grounder = LlmTrajectoryGrounder(
        n_interpretations=1, output_space="free", history="transcript"
    )
    model = _bind(grounder, cfg, tmp_path, _response_payloads([written]))
    assert "offered no alternative" in grounder._system_prompt()
    assert "most likely interpretations" not in grounder._system_prompt()

    first = grounder.ground("keep my arm lower", human, plan, _Selector())
    assert len(first.candidates[0]) == 40
    assert model.prompt.endswith(
        'Conversation history:\n(none)\nUser says: "keep my arm lower"'
    )
    grounder.ground("straighten my elbow more", human, plan, _Selector())

    assert "### Earlier turn 1" in model.prompt
    assert 'User said: "keep my arm lower"' in model.prompt
    assert f'"rows": {json.dumps(waypoint)}, "n_frames": 40' in model.prompt
    assert "The robot executed interpretation 1 as written." in model.prompt
    assert "### Earlier turn 2" not in model.prompt
    assert grounder.memory()["history"][1].startswith("### Earlier turn 2")


def test_history_none_carries_nothing_between_turns(tmp_path: Path) -> None:
    cfg, human = _setup()
    plan = _nominal_plan(human)
    waypoint = _position_rows(human, plan[-1:]).tolist()
    grounder = LlmTrajectoryGrounder(n_interpretations=1, n_waypoints=1, history="none")
    model = _bind(grounder, cfg, tmp_path, _response("waypoints", waypoint, 1))

    grounder.ground("keep my arm lower", human, plan, _Selector())
    grounder.ground("straighten my elbow more", human, plan, _Selector())

    assert "keep my arm lower" not in model.prompt
    assert not grounder.memory()["history"]


def test_dense_position_frames_become_four_candidates(tmp_path: Path) -> None:
    cfg, human = _setup()
    grounder = LlmTrajectoryGrounder(output_space="positions", n_frames=16)
    target = human.q
    target[3:6] += 0.3
    rows = _position_rows(human, np.linspace(human.q, target, 16)).tolist()
    _bind(grounder, cfg, tmp_path, _response("frames", rows, 4))
    selector = _Selector()

    result = grounder.ground("lift it higher", human, _nominal_plan(human), selector)

    assert len(result.candidates) == 4
    assert len(selector.calls) == 1
    assert all(traj.shape == (16, 3, 3) for traj in result.candidates.values())
    assert result.correction_traj.shape == result.candidates[result.chosen_label].shape
    assert (tmp_path / "interpretations_00.json").exists()


def test_anatomical_frames_reproduce_the_requested_angles(tmp_path: Path) -> None:
    cfg, human = _setup()
    grounder = LlmTrajectoryGrounder(
        output_space="anatomical", n_frames=12, n_interpretations=2
    )
    target = human.q
    target[3:6] += 0.4
    target[6] += 0.5
    rows = feature_rows(np.linspace(human.q, target, 12), human)
    _bind(grounder, cfg, tmp_path, _response("frames", rows.tolist(), 2))

    result = grounder.ground(
        "bend my elbow more", human, _nominal_plan(human), _Selector()
    )

    assert len(result.candidates) == 2
    np.testing.assert_allclose(
        feature_rows(result.candidates[0], human), rows, atol=1e-9
    )


def test_interpolation_passes_through_every_waypoint_row() -> None:
    start = np.zeros(6)
    waypoints = np.array([[1.0] * 6, [2.0] * 6, [3.0] * 6])

    path = _interpolate(start, waypoints, 13)

    assert path.shape == (13, 6)
    for index, knot in enumerate([start, *waypoints]):
        np.testing.assert_allclose(path[index * 4], knot, atol=1e-12)


def test_single_waypoint_lands_the_arm_on_the_waypoint(tmp_path: Path) -> None:
    cfg, human = _setup()
    grounder = LlmTrajectoryGrounder(n_waypoints=1, n_frames=8, n_interpretations=1)
    target = human.q
    target[3:6] += 0.25
    target[6] += 0.4
    waypoint = _position_rows(human, target[None])
    _bind(grounder, cfg, tmp_path, _response("waypoints", waypoint.tolist(), 1))

    result = grounder.ground("stop there", human, _nominal_plan(human), _Selector())

    reached = human.fk.fk(result.candidates[0][-1], human.spine3_pos, human.spine3_aa)
    np.testing.assert_allclose(reached[_ELBOW], waypoint[0, :3], atol=1e-9)
    np.testing.assert_allclose(reached[_WRIST], waypoint[0, 3:], atol=1e-9)


def test_unparseable_response_offers_the_nominal_plan_without_replaying_it(
    tmp_path: Path,
) -> None:
    cfg, human = _setup()
    grounder = LlmTrajectoryGrounder()
    model = _bind(grounder, cfg, tmp_path, "sorry, I cannot help with that")
    nominal = _nominal_plan(human)
    selector = _Selector()

    result = grounder.ground("move it", human, nominal, selector)

    assert len(result.candidates) == 1 and len(selector.calls) == 1
    np.testing.assert_allclose(
        result.candidates[0], human.arm_aa_from_q(nominal), atol=1e-12
    )
    # The arm holds at the stop pose instead of replaying the stopped plan.
    np.testing.assert_allclose(
        result.correction_traj, human.arm_aa_from_q(human.q[None]), atol=1e-12
    )
    # Retried once; both attempts are on record.
    assert model.calls == 2
    saved = json.loads((tmp_path / "interpretations_00.json").read_text())
    assert [call["parsed"] for call in saved["calls"]] == [False, False]


def _in_space(human: Human, space: str, trajectory: np.ndarray) -> np.ndarray:
    """``trajectory`` as the rows the LLM writes in ``space``."""
    if space == "anatomical":
        return feature_rows(trajectory, human)
    return _position_rows(human, human.q_from_arm_aa(trajectory))


@pytest.mark.parametrize(
    "space, kind, timed",
    [
        ("positions", "waypoints", False),
        ("positions", "waypoints", True),
        ("anatomical", "waypoints", False),
        ("anatomical", "waypoints", True),
        ("positions", "frames", False),
        ("anatomical", "frames", False),
    ],
)
def test_free_form_converts_each_space_and_kind(
    tmp_path: Path, space: str, kind: str, timed: bool
) -> None:
    cfg, human = _setup()
    grounder = LlmTrajectoryGrounder(output_space="free", n_interpretations=1)
    target = human.q
    target[3:6] += 0.3
    target[6] += 0.4
    if kind == "frames":
        qs = np.linspace(human.q, target, 10)
    else:
        qs = np.stack([(human.q + target) / 2, target])
    rows = (
        _position_rows(human, qs) if space == "positions" else feature_rows(qs, human)
    )
    payload: dict[str, Any] = {"space": space, "kind": kind, "rows": rows.tolist()}
    if kind == "waypoints":
        payload["n_frames"] = 9
    if timed:
        payload["times"] = [0.25, 0.75]
    _bind(grounder, cfg, tmp_path, _response_payloads([payload]))

    result = grounder.ground("lift it", human, _nominal_plan(human), _Selector())

    written = _in_space(human, space, result.candidates[0])
    if kind == "frames":
        assert written.shape[0] == 10
        np.testing.assert_allclose(written, rows, atol=1e-9)
    else:
        assert written.shape[0] == 9
        # Frames are at t = 0, 1/8, ..., 1: the waypoints land at their times
        # (evenly spaced: 1/2 and 1), and the arm holds after the last one.
        knots = [2, 6] if timed else [4, 8]
        np.testing.assert_allclose(written[knots], rows, atol=1e-9)
        np.testing.assert_allclose(written[-1], rows[-1], atol=1e-9)
    saved = json.loads((tmp_path / "interpretations_00.json").read_text())
    assert saved["forms"] == [
        {
            "space": space,
            "kind": kind,
            "n_rows": len(rows),
            "times": timed,
            "times_given": timed,
            "n_frames": 9 if kind == "waypoints" else 10,
            "converted": True,
            "label": 0,
        }
    ]


def test_free_form_caps_and_defaults() -> None:
    grounder = LlmTrajectoryGrounder(output_space="free", n_frames=16)

    def form(**payload: Any) -> dict[str, Any] | None:
        return grounder._form({"space": "positions", "kind": "waypoints", **payload})

    waypoint = [[0.0] * 6]
    assert form(rows=waypoint)["n_frames"] == 16  # type: ignore[index]
    assert form(rows=waypoint, n_frames=500)["n_frames"] == MAX_FREE_FRAMES  # type: ignore[index]
    assert form(rows=waypoint, n_frames=1)["n_frames"] == 2  # type: ignore[index]
    assert form(rows=waypoint, n_frames=True)["n_frames"] == 16  # type: ignore[index]
    many = [[float(i)] * 6 for i in range(MAX_FREE_WAYPOINTS + 5)]
    assert len(form(rows=many)["rows"]) == MAX_FREE_WAYPOINTS  # type: ignore[index]
    # Times that are not strictly increasing in (0, 1] are not used.
    two = [[0.0] * 6, [1.0] * 6]
    assert form(rows=two, times=[0.8, 0.4])["times"] is None  # type: ignore[index]
    assert form(rows=two, times=[0.0, 0.5])["times"] is None  # type: ignore[index]
    assert form(rows=two, times=[0.5])["times"] is None  # type: ignore[index]
    frames = grounder._form(
        {"space": "anatomical", "kind": "frames", "rows": [[0.0] * 5] * 150}
    )
    assert frames is not None and len(frames["rows"]) == MAX_FREE_FRAMES
    assert (
        grounder._form({"space": "joints", "kind": "frames", "rows": waypoint}) is None
    )
    assert (
        grounder._form({"space": "positions", "kind": "path", "rows": waypoint}) is None
    )
    assert (
        grounder._form({"space": "positions", "kind": "frames", "rows": [[0.0] * 5]})
        is None
    )


def test_agent_waypoint_episode_smoke(tmp_path: Path) -> None:
    """The episode loop runs end-to-end with a stubbed interpretation call."""
    cfg, human = _setup()
    grounder = LlmTrajectoryGrounder(n_waypoints=1, n_frames=8)
    approach = Approach(name="agent_waypoint", grounder=grounder, cost_gen=NoCostGen())
    target = human.q
    target[3:6] += 0.2
    rows = _position_rows(human, target[None]).tolist()
    episode_dir = tmp_path / "episode"
    approach.reset(
        cfg, human, None, get_persona(_PERSONA), _smoke_task(cfg).seed, episode_dir
    )
    grounder._llm = _FakeModel(_response("waypoints", rows, 4))

    result = run_episode(
        cfg, human, get_persona(_PERSONA), _smoke_task(cfg), approach, episode_dir
    )

    assert (episode_dir / "episode_summary.json").exists()
    assert result, "episode recorded no interactions"
    assert len(result[0].rounds[0].grounding.candidates) == 4
