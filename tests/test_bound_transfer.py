"""Bound-transfer harness: resuming a learned state, raw draws, goal stalls, probes."""

import pickle
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from evaluation.approaches import Approach, BridgePotentialFieldGrounder, NoCostGen
from evaluation.approaches.base import LEARNED_STATE_FILE
from evaluation.approaches.grounders.base import ClusterSelector, Grounder
from evaluation.benchmarks import transfer as transfer_module
from evaluation.benchmarks.episode import with_goal_stall
from evaluation.benchmarks.structs import InteractionTask
from evaluation.benchmarks.transfer import (
    feedback_situation,
    probe_menu,
    run_transfer,
)
from evaluation.metrics.cost_learning.menu import probe_row
from evaluation.metrics.grounding.structs import GroundingResult
from uncertain_feedback.planners.mpc.arm_features import canonical_arm_q
from uncertain_feedback.planners.mpc.config import load_mpc_config
from uncertain_feedback.planners.mpc.costs import base_extra_costs
from uncertain_feedback.planners.mpc.goal_spaces import GoalStallConfig, PointRegion
from uncertain_feedback.planners.mpc.human import Human
from uncertain_feedback.planners.mpc.rollout import rollout_to_goal
from uncertain_feedback.simulated_users import (
    HiddenSpeedTerm,
    first_violation_step,
    get_persona,
    verbalize_joint_resolved,
    verbalize_speed,
)
from uncertain_feedback.uncertainty.cluster_picker import scale_trajectory

_SMOKE_MPC = (
    Path(__file__).resolve().parents[1] / "evaluation" / "conf" / "mpc_smoke.yaml"
)
_GOAL = PointRegion((-0.18, 0.40, 0.34))


def _task() -> InteractionTask:
    return InteractionTask(
        persona="elbow_contracture",
        verbalizer="joint_resolved",
        goals=(_GOAL, _GOAL),
        max_rounds=1,
        seed=0,
    )


class _SamplingGrounder(BridgePotentialFieldGrounder):
    """The bridge baseline's menu, reported as if drawn from a generator."""

    def ground(self, *args, **kwargs) -> GroundingResult:  # type: ignore[no-untyped-def]
        result = super().ground(*args, **kwargs)
        return replace(
            result,
            samples=np.ones((4, 5, 22, 3)),
            sample_labels=np.array([0, 0, 1, 1]),
        )


class _SlowedDown(Grounder):
    """Offers the interrupted plan as it was and played ten times slower."""

    def ground(
        self,
        text: str,
        human: Human,
        nominal_plan: np.ndarray,
        cluster_selector: ClusterSelector,
    ) -> GroundingResult:
        del text
        frames = np.arange(len(nominal_plan))
        tenths = np.arange(10 * len(nominal_plan) - 9) / 10.0
        slow = np.stack(
            [np.interp(tenths, frames, joint) for joint in nominal_plan.T], axis=1
        )
        candidates = {
            0: human.arm_aa_from_q(nominal_plan),
            1: human.arm_aa_from_q(slow),
        }
        label, magnitude = cluster_selector(candidates)
        return GroundingResult(
            candidates, label, magnitude, scale_trajectory(candidates[label], magnitude)
        )


def test_resumed_transfer_probes_from_the_earlier_runs_learned_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No learning goal is played; the probes start where that run's oracle ended."""
    cfg = replace(load_mpc_config(_SMOKE_MPC), seed=0)
    human = Human(pose=cfg.pose, arm=cfg.arm)
    user = get_persona("elbow_contracture")
    earlier = tmp_path / "earlier" / "task_00"
    first = Approach("full", BridgePotentialFieldGrounder(), NoCostGen())
    first.reset(cfg, human, None, user, 0, earlier / "learn")
    first.grounder._history = ["user: keep my elbow down", "robot: ok"]
    (earlier / "learn" / "goal_00").mkdir(parents=True)
    first.save(earlier / "learn" / LEARNED_STATE_FILE)
    oracle_path = np.linspace(0.0, 1.0, 21).reshape(3, 7)
    with open(earlier / "learn" / "interactions.pkl", "wb") as file:
        pickle.dump([SimpleNamespace(oracle_path=oracle_path)], file)

    def no_learning(*_args: object) -> None:
        raise AssertionError("a resumed task must not learn again")

    starts: list[np.ndarray] = []

    def probe(*args: object) -> tuple[np.ndarray, None]:
        q_start = np.asarray(args[6])
        starts.append(q_start)
        return q_start[None], None

    monkeypatch.setattr(transfer_module, "run_episode", no_learning)
    monkeypatch.setattr(transfer_module, "probe_menu", probe)
    later = Approach("full", BridgePotentialFieldGrounder(), NoCostGen())
    later_dir = tmp_path / "later" / "task_00"
    later.reset(cfg, human, None, user, 0, later_dir)

    assert not run_transfer(cfg, human, user, _task(), later, later_dir, earlier)
    assert len(starts) == 1
    np.testing.assert_array_equal(starts[0], oracle_path[-1])
    assert later.grounder._history == first.grounder._history
    assert (later_dir / "probes.pkl").exists()


def test_each_probe_starts_from_the_learning_goals_conversation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """What a grounder remembers from one probe never reaches the next."""
    cfg = replace(load_mpc_config(_SMOKE_MPC), seed=0)
    human = Human(pose=cfg.pose, arm=cfg.arm)
    user = get_persona("elbow_contracture")
    approach = Approach("agent", BridgePotentialFieldGrounder(), NoCostGen())
    approach.reset(cfg, human, None, user, 0, tmp_path)
    path = np.zeros((2, 7))

    def learn(*_args: object) -> list[SimpleNamespace]:
        approach.grounder._history = ["user: keep my elbow down"]
        return [SimpleNamespace(oracle_path=path)]

    seen: list[list[str]] = []

    def probe(*_args: object) -> tuple[np.ndarray, None]:
        seen.append(list(approach.grounder._history))
        approach.grounder._history.append("user: said during a probe")
        return path, None

    monkeypatch.setattr(transfer_module, "run_episode", learn)
    monkeypatch.setattr(transfer_module, "probe_menu", probe)
    task = replace(_task(), goals=(_GOAL, _GOAL, _GOAL))

    run_transfer(cfg, human, user, task, approach, tmp_path)

    assert seen == [["user: keep my elbow down"]] * 2


def test_probe_saves_the_raw_draws(tmp_path: Path) -> None:
    """``menu.npz`` keeps the generator's samples and labels next to the menu."""
    cfg = replace(load_mpc_config(_SMOKE_MPC), seed=0)
    human = Human(pose=cfg.pose, arm=cfg.arm)
    user = get_persona("elbow_contracture")
    approach = Approach("sampling", _SamplingGrounder(), NoCostGen())
    approach.reset(cfg, human, None, user, 0, tmp_path)

    _, probe = probe_menu(
        cfg, human, user, _task(), approach, 1, human.q, tmp_path / "probe_01"
    )

    assert probe is not None
    menu = np.load(tmp_path / "probe_01" / "menu.npz")
    assert menu["samples"].dtype == np.float32
    assert menu["samples"].shape == (4, 5, 22, 3)
    np.testing.assert_array_equal(menu["sample_labels"], [0, 0, 1, 1])
    assert {f"candidate_{label}" for label in probe.candidates} <= set(menu.files)


def test_a_path_persona_probes_as_before(tmp_path: Path) -> None:
    """Feedback comes ``history_cut`` steps before the first path violation of the
    base-cost rollout, in the task's own words, against a path-only oracle; the
    probe records the chosen candidate at the chosen size as its correction."""
    cfg = replace(load_mpc_config(_SMOKE_MPC), seed=0)
    human = Human(pose=cfg.pose, arm=cfg.arm)
    user = get_persona("elbow_contracture")
    approach = Approach("bridge", BridgePotentialFieldGrounder(), NoCostGen())
    approach.reset(cfg, human, None, user, 0, tmp_path)

    _, situation = feedback_situation(
        cfg, human, user, _task(), 1, human.q, tmp_path / "situation"
    )
    _, probe = probe_menu(
        cfg, human, user, _task(), approach, 1, human.q, tmp_path / "probe_01"
    )

    assert situation is not None and situation.complaint.speed is None
    rollout = rollout_to_goal(
        situation.goal_cfg,
        human.reset_human_with_q(human.q),
        situation.goal,
        base_extra_costs(cfg.costs, human, user),
    ).history
    trigger = first_violation_step(
        user, human, rollout, cfg.corrections.trigger_threshold
    )
    assert trigger is not None and situation.complaint.step == trigger
    feedback = max(trigger - cfg.corrections.history_cut, 0)
    np.testing.assert_array_equal(
        situation.at_feedback.history, rollout[: feedback + 1]
    )
    assert situation.utterance == verbalize_joint_resolved(situation.intent)
    assert not any(
        isinstance(term, HiddenSpeedTerm) for term in situation.oracle_costs.terms()
    )
    assert probe is not None and probe.choice is not None
    assert probe.correction_q is not None
    assert probe.trigger_speed is None and probe.utterance == situation.utterance
    np.testing.assert_array_equal(probe.q_feedback, situation.q_feedback)
    picked = scale_trajectory(
        probe.candidates[probe.chosen_label], probe.choice.magnitude
    )
    np.testing.assert_allclose(probe.correction_q, canonical_arm_q(picked, human))
    row = probe_row(probe)
    assert not row["speed_complaint"] and np.isnan(row["speed_excess"])


def test_a_speed_persona_yields_a_probe(tmp_path: Path) -> None:
    """Moved too fast, the persona says so, the oracle plans with its speed limits,
    and the slowed plan it picks is judged acceptable on speed."""
    cfg = replace(load_mpc_config(_SMOKE_MPC), seed=0)
    # cost_to_go would replan to the goal after every slowed size; not under test.
    cfg = replace(
        cfg, simulated_user=replace(cfg.simulated_user, chooser="oracle_progress")
    )
    human = Human(pose=cfg.pose, arm=cfg.arm)
    user = get_persona("moved_too_fast")
    task = replace(_task(), persona=user.name)
    approach = Approach("slowed", _SlowedDown(), NoCostGen())
    approach.reset(cfg, human, None, user, 0, tmp_path)

    _, situation = feedback_situation(
        cfg, human, user, task, 1, human.q, tmp_path / "situation"
    )
    _, probe = probe_menu(
        cfg, human, user, task, approach, 1, human.q, tmp_path / "probe_01"
    )

    assert situation is not None and situation.complaint.speed in user.speed_limits
    assert situation.utterance == verbalize_speed(situation.complaint.speed)
    assert any(
        isinstance(term, HiddenSpeedTerm) for term in situation.oracle_costs.terms()
    )
    assert probe is not None and probe.choice is not None
    assert probe.trigger_speed == situation.complaint.speed
    assert probe.choice.acceptable == {0: False, 1: True}
    row = probe_row(probe)
    assert row["speed_complaint"] and row["speed_unit"] == "m/s"
    assert row["chosen_label"] == 1 and row["menu_has_acceptable"]
    assert row["follows_request"] and row["moved_enough"] and not row["complaint"]
    assert row["acceptable"] and row["speed_excess"] == 0.0


def test_goal_stall_switch() -> None:
    """On keeps a config's own stall settings or adds the defaults; off drops them."""
    cfg = load_mpc_config(_SMOKE_MPC)
    assert cfg.cartesian is not None and cfg.cartesian.stall is None
    defaulted = with_goal_stall(cfg, True).cartesian
    assert defaulted is not None and defaulted.stall == GoalStallConfig()
    own = replace(
        cfg, cartesian=replace(cfg.cartesian, stall=GoalStallConfig(window=5))
    )
    kept = with_goal_stall(own, True).cartesian
    assert kept is not None and kept.stall == GoalStallConfig(window=5)
    dropped = with_goal_stall(own, False).cartesian
    assert dropped is not None and dropped.stall is None
