"""Every approach yaml instantiates, and invalid axis compositions fail fast."""

# pylint: disable=missing-function-docstring

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

from evaluation.approaches import (
    Approach,
    BridgePotentialFieldGrounder,
    ClassifierGuidanceSteering,
    ConsolidateCostGen,
    ImmediateCostGen,
    LearnedSteering,
    LlmTrajectoryGrounder,
    MdmGrounder,
    NoCostGen,
    NominalGrounder,
    NoSteering,
)
from evaluation.benchmarks.base import InteractionBenchmark
from evaluation.benchmarks.episode import run_episode
from uncertain_feedback.planners.mpc.config import load_mpc_config
from uncertain_feedback.planners.mpc.human import Human
from uncertain_feedback.simulated_users import get_persona

_APPROACH_DIR = Path(__file__).resolve().parents[1] / "evaluation" / "conf" / "approach"
_SMOKE_MPC = _APPROACH_DIR.parent / "mpc_smoke.yaml"
_NAMES = sorted(path.stem for path in _APPROACH_DIR.glob("*.yaml"))


def _instantiate(name: str, overrides: list[str] | None = None) -> Approach:
    with initialize_config_dir(config_dir=str(_APPROACH_DIR), version_base=None):
        cfg = compose(config_name=name, overrides=overrides or [])
    approach = instantiate(cfg)
    assert isinstance(approach, Approach)
    return approach


@pytest.mark.parametrize("name", _NAMES)
def test_every_approach_yaml_instantiates(name: str) -> None:
    approach = _instantiate(name)
    assert approach.name == name


def test_llm_grounder_reads_the_cost_learners_rounds_under_the_full_name() -> None:
    approach = _instantiate(
        "full", overrides=["grounder=llm_waypoint_history", "steering=none"]
    )
    assert approach.name == "full"
    assert isinstance(approach.grounder, LlmTrajectoryGrounder)
    assert approach.grounder.history == "rounds"
    assert approach.grounder.rounds == approach.cost_gen.rounds


def test_axis_overrides_compose_from_any_approach() -> None:
    approach = _instantiate(
        "bridge_baseline", overrides=["grounder=none", "cost_gen=language_only"]
    )
    assert isinstance(approach.grounder, NominalGrounder)
    assert isinstance(approach.cost_gen, ImmediateCostGen)
    assert approach.cost_gen.source == "nominal"


def test_full_composes_mdm_consolidate_learned_steering() -> None:
    approach = _instantiate("full")
    assert isinstance(approach.grounder, MdmGrounder)
    assert isinstance(approach.cost_gen, ConsolidateCostGen)
    assert isinstance(approach.steering, LearnedSteering)
    assert approach.grounder.steering is approach.steering
    assert approach.requires_generator
    ceiling = _instantiate("full_hidden_limit_steering")
    assert isinstance(ceiling.steering, ClassifierGuidanceSteering)


def test_full_without_consolidation_steers_from_the_immediate_learner() -> None:
    approach = _instantiate("full", overrides=["cost_gen=immediate"])
    assert isinstance(approach.cost_gen, ImmediateCostGen)
    assert isinstance(approach.steering, LearnedSteering)
    assert approach.steering.learned_costs == approach.cost_gen.learned_terms


def test_steering_axis_override_disables_cg() -> None:
    approach = _instantiate("full", overrides=["steering=none"])
    assert isinstance(approach.steering, NoSteering)
    assert isinstance(approach.grounder, MdmGrounder)
    assert approach.grounder.steering is approach.steering


def test_steering_requires_the_mdm_grounder() -> None:
    with pytest.raises(ValueError, match="mdm grounder"):
        Approach(
            name="bad",
            grounder=BridgePotentialFieldGrounder(),
            cost_gen=NoCostGen(),
            steering=ClassifierGuidanceSteering(),
        )


def test_nominal_grounder_rejects_chosen_source() -> None:
    with pytest.raises(ValueError, match="nominal"):
        Approach(
            name="bad",
            grounder=NominalGrounder(),
            cost_gen=ImmediateCostGen(source="chosen"),
        )


def test_nominal_grounder_episode_smoke(tmp_path: Path) -> None:
    cfg = replace(load_mpc_config(_SMOKE_MPC), seed=0)
    human = Human(pose=cfg.pose, arm=cfg.arm)
    user = get_persona("elbow_contracture")
    bench = InteractionBenchmark(
        name="smoke",
        personas=["elbow_contracture"],
        verbalizers=["joint_resolved"],
        goals=[[-0.18, 0.40, 0.34]],
        max_rounds=1,
    )
    task = bench.generate_tasks(0, cfg)[0]
    approach = Approach(
        name="cost_only", grounder=NominalGrounder(), cost_gen=NoCostGen()
    )
    approach.reset(cfg, human, None, user, task.seed, tmp_path / "episode")
    result = run_episode(cfg, human, user, task, approach, tmp_path / "episode")
    assert (tmp_path / "episode" / "episode_summary.json").exists()
    assert result, "episode recorded no interactions"
    rounds = [rnd for interaction in result for rnd in interaction.rounds]
    assert rounds, "the smoke episode should reach a feedback round"
    for rnd in rounds:
        assert len(rnd.grounding.candidates) == 1
        # Nothing is replayed: the round's motion is the replan from the stop pose.
        assert rnd.correction_q.shape == (1, 7)
        np.testing.assert_allclose(rnd.continuation[0], rnd.q_feedback, atol=1e-9)


def test_nominal_grounder_holds_at_the_stop_pose() -> None:
    cfg = load_mpc_config(_SMOKE_MPC)
    human = Human(pose=cfg.pose, arm=cfg.arm)
    nominal_plan = np.repeat(human.q[None], 12, axis=0)
    nominal_plan[:, 0] += np.linspace(0.0, 0.3, 12)
    judged: list[dict[int, np.ndarray]] = []

    def select(means: dict[int, np.ndarray]) -> tuple[int, float]:
        judged.append(means)
        return 0, 0.5

    result = NominalGrounder().ground("not like that", human, nominal_plan, select)
    assert len(judged) == 1 and set(judged[0]) == {0}, "the plan is still judged"
    np.testing.assert_allclose(result.candidates[0], human.arm_aa_from_q(nominal_plan))
    np.testing.assert_allclose(
        result.correction_traj, human.arm_aa_from_q(human.q[None])
    )
    assert result.magnitude == 0.5
