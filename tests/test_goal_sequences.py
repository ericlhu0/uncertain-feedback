"""Goal-sequence generator: per-seed chaining, every-seed acceptance, spacing, determinism."""

# pylint: disable=missing-function-docstring

from __future__ import annotations

from itertools import combinations, cycle
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import numpy as np
import pytest
import yaml
from hydra.utils import instantiate

from evaluation.benchmarks import goal_sequences, transfer
from evaluation.benchmarks.goal_sequences import (
    generate_goal_sequences,
    goal_sequence,
    run_configs,
    write_persona_config,
)
from uncertain_feedback.planners.mpc.config import load_mpc_config
from uncertain_feedback.planners.mpc.human import Human
from uncertain_feedback.simulated_users import PERSONAS, Complaint, Utterance
from uncertain_feedback.simulated_users.personas import COMBINED_COMPONENTS

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SMOKE_MPC = _REPO_ROOT / "evaluation" / "conf" / "mpc_smoke.yaml"
_TRANSFER_MPC = (
    _REPO_ROOT / "src/uncertain_feedback/planners/mpc/configs/mdm_llm_transfer.yaml"
)
_SEEDS = (0, 1, 2)

Call = tuple[int, int, tuple[float, ...], np.ndarray]


def _fake_situation(
    calls: list[Call], probes: Callable[[int, np.ndarray], bool] = lambda *_: True
) -> Callable[..., tuple[np.ndarray, SimpleNamespace | None]]:
    """A stand-in for ``feedback_situation`` with no rollouts.

    The oracle path jumps to a pose reaching the goal, nudged per seed so every
    seed's chain ends somewhere else; ``probes(seed, goal)`` decides whether
    the goal yields a probe.
    """

    def situation(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        cfg, human, user, task, goal_index, q_start, goal_dir, admit=None
    ) -> tuple[np.ndarray, SimpleNamespace | None]:
        del user, goal_dir
        goal = np.asarray(task.goals[goal_index].point)
        calls.append((cfg.seed, goal_index, tuple(goal), np.array(q_start)))
        end = human.q_from_wrist(goal) + np.r_[np.zeros(6), 1e-3 * cfg.seed]
        oracle_path = np.stack([q_start, end])
        if not probes(cfg.seed, goal):
            return oracle_path, None
        if admit is not None and not admit(human, oracle_path, human, 0):
            return oracle_path, None
        spoken = SimpleNamespace(
            complaint=Complaint(3), utterance=Utterance("lower", "everyday")
        )
        return oracle_path, spoken

    return situation


@pytest.fixture(name="rig")
def _rig() -> tuple[list, Human]:
    cfgs = run_configs(_SMOKE_MPC, _SEEDS)
    return cfgs, Human(pose=cfgs[0].pose, arm=cfgs[0].arm)


def test_each_seed_chains_from_its_own_oracle_end(
    rig: tuple[list, Human], monkeypatch: pytest.MonkeyPatch
) -> None:
    cfgs, human = rig
    calls: list[Call] = []
    monkeypatch.setattr(goal_sequences, "feedback_situation", _fake_situation(calls))

    entry = goal_sequence(cfgs, human, "unrestricted", 2, 50, seed=0)

    assert entry["complete"] and len(entry["goals"]) == 3
    for seed in _SEEDS:
        seen = [call for call in calls if call[0] == seed]
        assert [call[1] for call in seen] == [0, 1, 2]
        np.testing.assert_allclose(seen[0][3], human.q)
        for previous, current in zip(seen, seen[1:]):
            end = human.q_from_wrist(np.asarray(previous[2]))
            np.testing.assert_allclose(current[3][:6], end[:6])
            assert current[3][6] == pytest.approx(end[6] + 1e-3 * seed)


def test_a_goal_needs_a_probe_under_every_seed(
    rig: tuple[list, Human], monkeypatch: pytest.MonkeyPatch
) -> None:
    cfgs, human = rig
    calls: list[Call] = []
    monkeypatch.setattr(
        goal_sequences,
        "feedback_situation",
        _fake_situation(calls, lambda seed, goal: seed != 2 or goal[2] > 0.2),
    )

    entry = goal_sequence(cfgs, human, "unrestricted", 2, 50, seed=0)

    assert entry["rejected"]["no_probe"] > 0
    assert all(goal[2] > 0.2 for goal in entry["goals"])
    assert all(
        [row["seed"] for row in item["seeds"]] == list(_SEEDS)
        for item in entry["accepted"]
    )


def test_goals_keep_twice_the_reach_threshold_apart(
    rig: tuple[list, Human], monkeypatch: pytest.MonkeyPatch
) -> None:
    cfgs, human = rig
    q = human.q
    nudged = q + np.r_[0.02, np.zeros(6)]
    poses = cycle([q, nudged, q + np.r_[0.0, 0.0, 0.6, np.zeros(4)]])
    monkeypatch.setattr(goal_sequences, "sample_arm_q", lambda rng, h: next(poses))
    monkeypatch.setattr(goal_sequences, "feedback_situation", _fake_situation([]))

    entry = goal_sequence(cfgs, human, "unrestricted", 1, 3, seed=0)

    assert np.linalg.norm(human.wrist_from_q(nudged) - human.wrist_from_q(q)) < 0.1
    assert entry["rejected"] == {"too_close": 1}
    assert [item["candidate"] for item in entry["accepted"]] == [1, 3]
    for first, second in combinations(entry["goals"], 2):
        assert np.linalg.norm(np.subtract(first, second)) >= 0.1


def test_parallel_batches_accept_the_same_goals_as_one_at_a_time(
    rig: tuple[list, Human], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cfgs, human = rig
    monkeypatch.setattr(
        goal_sequences,
        "feedback_situation",
        _fake_situation([], lambda seed, goal: goal[2] > 0.15),
    )
    user = PERSONAS["unrestricted"]
    monkeypatch.setattr(
        goal_sequences,
        "_judge_in_worker",
        lambda goals, starts: goal_sequences._judge(  # pylint: disable=protected-access
            cfgs, human, user, goals, starts, tmp_path
        ),
    )
    pool = SimpleNamespace(map=map)

    serial = goal_sequence(cfgs, human, "unrestricted", 3, 60, seed=0)
    batched = goal_sequence(
        cfgs, human, "unrestricted", 3, 60, seed=0, pool=pool, batch=4  # type: ignore[arg-type]
    )

    assert serial["complete"]
    assert batched["goals"] == serial["goals"]
    assert batched["accepted"] == serial["accepted"]


def test_a_combined_persona_needs_each_condition_to_complain(
    rig: tuple[list, Human], monkeypatch: pytest.MonkeyPatch
) -> None:
    cfgs, human = rig
    monkeypatch.setattr(goal_sequences, "feedback_situation", _fake_situation([]))
    speed_only = {"spastic_elbow_flexors"}
    monkeypatch.setattr(
        goal_sequences,
        "first_complaint",
        lambda user, *_: Complaint(3) if user.name in speed_only else None,
    )

    entry = goal_sequence(cfgs, human, "stroke_synergy_spasticity", 0, 5, seed=0)

    assert not entry["goals"]
    assert entry["rejected"] == {"not_every_restriction": 5}


def test_draws_are_deterministic_per_persona(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(goal_sequences, "feedback_situation", _fake_situation([]))

    def run(personas: list[str], seed: int) -> dict:
        return generate_goal_sequences(_SMOKE_MPC, personas, (0, 1), seed, 1, 20)[
            "personas"
        ]

    first = run(["unrestricted", "moved_too_fast"], 0)
    assert first == run(["unrestricted", "moved_too_fast"], 0)
    assert first["moved_too_fast"] == run(["moved_too_fast"], 0)["moved_too_fast"]
    assert (
        first["unrestricted"]["goals"]
        != run(["unrestricted"], 1)["unrestricted"]["goals"]
    )


def test_config_copies_the_base_with_the_goals_and_menu_size(tmp_path: Path) -> None:
    goals = [[0.4, 0.3, 0.1], [0.1, 0.4, 0.3], [0.0, 0.4, 0.2]]
    manifest = {
        "seed": 0,
        "seeds": [0],
        "personas": {
            "painful_arc": {"goals": goals},
            "moved_too_fast": {"goals": []},
        },
    }
    out = tmp_path / "personas.yaml"

    write_persona_config(_TRANSFER_MPC, out, manifest, 4)

    cfg, base = load_mpc_config(out), load_mpc_config(_TRANSFER_MPC)
    assert cfg.feedback is not None and cfg.feedback.uq is not None
    assert cfg.feedback.uq.n_clusters == 4
    assert set(cfg.persona_goals) == {"painful_arc", "moved_too_fast"}
    assert cfg.persona_goals["painful_arc"].cartesian == goals[:1]
    assert cfg.persona_goals["painful_arc"].transfer == goals[1:]
    assert not cfg.persona_goals["moved_too_fast"].cartesian
    assert cfg.steps == base.steps and cfg.llm_cost == base.llm_cost


def test_persona_benchmark_runs_every_persona_on_its_five_goals(
    tmp_path: Path,
) -> None:
    conf = yaml.safe_load(
        (
            _REPO_ROOT / "evaluation/conf/benchmark/bound_transfer_personas.yaml"
        ).read_text()
    )
    benchmark = instantiate(conf)
    goals = [[0.1 * index, 0.3, 0.2] for index in range(6)]
    manifest = {
        "seed": 0,
        "seeds": [0],
        "personas": {persona: {"goals": goals} for persona in conf["personas"]},
    }
    out = tmp_path / "personas.yaml"
    write_persona_config(_TRANSFER_MPC, out, manifest, 4)

    tasks = benchmark.generate_tasks(0, load_mpc_config(out))

    assert {task.persona for task in tasks} == set(PERSONAS) - {
        "unrestricted",
        *COMBINED_COMPONENTS,
    }
    assert all(len(task.goals) == 5 for task in tasks)


def test_a_combined_complaint_is_voiced_by_one_condition(
    rig: tuple[list, Human],
) -> None:
    _, human = rig
    user = PERSONAS["frozen_shoulder_gentle"]
    capsulitis, gentle = COMBINED_COMPONENTS["frozen_shoulder_gentle"]
    still = np.repeat(human.q[None], 4, axis=0)

    by_speed = transfer.spoken_condition(
        user, human, still, Complaint(2, gentle.speed_limits[0]), 0.02
    )
    by_path = transfer.spoken_condition(user, human, still, Complaint(2), 0.02)

    assert by_speed is gentle and by_path is capsulitis
    assert transfer.spoken_condition(gentle, human, still, Complaint(2), 0.02) is gentle
