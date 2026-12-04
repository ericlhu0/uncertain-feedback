"""Per-persona goal sequences for bound transfer, chosen by one rule for every persona.

A candidate goal is the wrist position of a sampled arm pose (``sample_arm_q``,
as the scenario generators draw them), rounded to the millimetre. It is
accepted as a persona's next goal when, for every seed, the harness gets a
probe there (:func:`feedback_situation`: the unlearned plan draws a complaint
and the persona has something to say), the persona's oracle path reaches it
without a complaint, and it lies at least twice the reach threshold from the
persona's other goals, so no two goals' reach regions overlap. A combined
persona (``COMBINED_COMPONENTS``) also needs, for every seed, each of its
single conditions to complain on its own: about the whole unlearned rollout
on the first goal, so either can come up while the approach learns, and on
later goals about the unlearned rollout over the span a correction replaces
(``feedback.frames`` steps from the feedback pose), so a correction that
ignores either restriction can cross it. Each seed's
chain starts at the config's start pose and moves on to where that seed's
oracle path ended, as :func:`run_transfer` does.
"""

from __future__ import annotations

import tempfile
import time
import zlib
from collections import Counter
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import yaml

from evaluation.benchmarks.episode import with_goal_stall
from evaluation.benchmarks.structs import InteractionTask
from evaluation.benchmarks.transfer import feedback_situation
from uncertain_feedback.data_collection.dataset_auto_correction.clips import (
    sample_arm_q,
)
from uncertain_feedback.planners.mpc.config import MpcRunConfig, load_mpc_config
from uncertain_feedback.planners.mpc.goal_spaces import as_goal_region
from uncertain_feedback.planners.mpc.human import Human
from uncertain_feedback.planners.mpc.rollout import goal_reach
from uncertain_feedback.simulated_users import (
    SimulatedUser,
    first_complaint,
    get_persona,
)
from uncertain_feedback.simulated_users.personas import COMBINED_COMPONENTS

VERBALIZER = "everyday"


@dataclass(frozen=True)
class _Verdict:
    """One candidate goal judged from every seed's start.

    ``rejected`` is ``""`` when every seed passed; then ``ends`` holds each
    seed's oracle end pose (the next goal's start) and ``seeds`` its probe.
    """

    rejected: str
    ends: tuple[np.ndarray, ...] = ()
    seeds: tuple[dict[str, Any], ...] = ()


def run_configs(config_path: Path, seeds: Sequence[int]) -> list[MpcRunConfig]:
    """The planner config once per seed, loaded as ``run_bound_transfer.py`` does."""
    cfg = load_mpc_config(config_path)
    return [with_goal_stall(replace(cfg, seed=seed), True) for seed in seeds]


def _admit_every_condition(
    parts: Sequence[SimulatedUser],
    threshold: float,
    horizon: int | None,
    declined: list[bool],
) -> Callable[[Human, np.ndarray, Human, int], bool]:
    """``feedback_situation``'s ``admit``: each condition alone complains about
    the unlearned rollout, the whole of it when ``horizon`` is ``None`` (the
    first goal), else the ``horizon`` steps after the feedback pose that a
    correction replaces. Appends to ``declined`` when it says no."""

    def admit(
        start: Human, unlearned: np.ndarray, at_feedback: Human, step: int
    ) -> bool:
        played_from, motion = (
            (start, unlearned)
            if horizon is None
            else (at_feedback, unlearned[step : step + horizon + 1])
        )
        ok = all(
            first_complaint(part, played_from, motion, threshold, played_from.history)
            is not None
            for part in parts
        )
        if not ok:
            declined.append(True)
        return ok

    return admit


def _judge(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    cfgs: Sequence[MpcRunConfig],
    human: Human,
    user: SimulatedUser,
    goals: list[np.ndarray],
    starts: Sequence[np.ndarray],
    work_dir: Path,
) -> _Verdict:
    """Judge the last of ``goals`` from each seed's start, stopping at the first failure."""
    goal = goals[-1]
    ends: list[np.ndarray] = []
    seeds: list[dict[str, Any]] = []
    for cfg, q_start in zip(cfgs, starts):
        task = InteractionTask(
            persona=user.name,
            verbalizer=VERBALIZER,
            goals=tuple(as_goal_region(item) for item in goals),
            max_rounds=1,
            seed=cfg.seed,
        )
        threshold = cfg.corrections.trigger_threshold
        parts = COMBINED_COMPONENTS.get(user.name, ())
        horizon = None
        if parts and len(goals) > 1:
            assert cfg.feedback is not None
            horizon = cfg.feedback.frames
        declined: list[bool] = []
        oracle_path, situation = feedback_situation(
            cfg,
            human,
            user,
            task,
            len(goals) - 1,
            q_start,
            work_dir / f"seed{cfg.seed}",
            admit=_admit_every_condition(parts, threshold, horizon, declined),
        )
        if situation is None:
            return _Verdict("not_every_restriction" if declined else "no_probe")
        if not goal_reach(human, cfg, oracle_path, goal)["reached"]:
            return _Verdict("oracle_not_reached")
        if first_complaint(user, human, oracle_path, threshold) is not None:
            return _Verdict("oracle_complains")
        complaint = situation.complaint
        ends.append(np.asarray(oracle_path[-1], dtype=np.float64))
        seeds.append(
            {
                "seed": cfg.seed,
                "trigger": int(complaint.step),
                "complaint": (
                    "path" if complaint.speed is None else complaint.speed.feature
                ),
                "utterance": situation.utterance.text,
            }
        )
    return _Verdict("", tuple(ends), tuple(seeds))


_WORKER: dict[str, Any] = {}


def _init_judge_worker(config_path: Path, seeds: tuple[int, ...], persona: str) -> None:
    cfgs = run_configs(config_path, seeds)
    _WORKER.update(
        cfgs=cfgs,
        human=Human(pose=cfgs[0].pose, arm=cfgs[0].arm),
        user=get_persona(persona),
    )


def _judge_in_worker(goals: list[np.ndarray], starts: Sequence[np.ndarray]) -> _Verdict:
    with tempfile.TemporaryDirectory() as work:
        return _judge(
            _WORKER["cfgs"],
            _WORKER["human"],
            _WORKER["user"],
            goals,
            starts,
            Path(work),
        )


def goal_sequence(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    cfgs: Sequence[MpcRunConfig],
    human: Human,
    persona: str,
    later_goals: int,
    max_candidates: int,
    seed: int,
    pool: Executor | None = None,
    batch: int = 1,
) -> dict[str, Any]:
    """Draw candidates until ``persona`` has a first goal and ``later_goals`` more.

    The draws come from an rng keyed by ``seed`` and the persona's name, so a
    persona's sequence does not depend on which others are generated with it.
    Gives up after ``max_candidates`` draws. With ``pool`` (workers set up by
    :func:`_init_judge_worker`) ``batch`` drawn candidates are judged at once;
    the first accepted in draw order wins and the ones after it are judged
    again against the longer sequence, so the result matches ``batch=1``.
    Returns the persona's manifest entry: its goals, whether the sequence is
    complete, how many candidates were tried and why the rest were rejected,
    and per accepted goal and seed the complaint that makes it a probe.
    """
    assert cfgs[0].cartesian is not None
    min_separation = 2.0 * cfgs[0].cartesian.threshold
    user = get_persona(persona)
    rng = np.random.default_rng([seed, zlib.crc32(persona.encode())])
    starts: tuple[np.ndarray, ...] = tuple(np.asarray(human.q) for _ in cfgs)
    goals: list[np.ndarray] = []
    accepted: list[dict[str, Any]] = []
    rejected: Counter[str] = Counter()
    pending: list[tuple[int, np.ndarray]] = []
    tried = 0
    began = time.perf_counter()
    with tempfile.TemporaryDirectory() as work:
        while len(goals) <= later_goals and (pending or tried < max_candidates):
            while len(pending) < batch and tried < max_candidates:
                tried += 1
                drawn = np.round(human.wrist_from_q(sample_arm_q(rng, human)), 3)
                pending.append((tried, drawn))
            judged: list[tuple[int, np.ndarray]] = []
            for number, candidate in pending:
                if any(np.linalg.norm(candidate - g) < min_separation for g in goals):
                    rejected["too_close"] += 1
                else:
                    judged.append((number, candidate))
            pending = []
            if pool is None:
                verdicts = [
                    _judge(cfgs, human, user, [*goals, c], starts, Path(work))
                    for _, c in judged
                ]
            else:
                verdicts = list(
                    pool.map(
                        _judge_in_worker,
                        [[*goals, c] for _, c in judged],
                        [starts] * len(judged),
                    )
                )
            for index, ((number, candidate), verdict) in enumerate(
                zip(judged, verdicts)
            ):
                if verdict.rejected:
                    rejected[verdict.rejected] += 1
                    continue
                goals.append(candidate)
                starts = verdict.ends
                accepted.append(
                    {
                        "goal": candidate.tolist(),
                        "candidate": number,
                        "seeds": list(verdict.seeds),
                    }
                )
                print(
                    f"[goal_sequences] {persona} goal {len(goals) - 1}: "
                    f"{candidate.tolist()} (candidate {number})",
                    flush=True,
                )
                pending = judged[index + 1 :]
                break
    print(
        f"[goal_sequences] {persona}: {len(goals)}/{later_goals + 1} goals "
        f"from {tried} candidates in {time.perf_counter() - began:.0f} s",
        flush=True,
    )
    return {
        "goals": [goal.tolist() for goal in goals],
        "complete": len(goals) == later_goals + 1,
        "tried": tried,
        "rejected": dict(rejected),
        "accepted": accepted,
    }


def persona_goal_sequence(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    config_path: Path,
    seeds: Sequence[int],
    later_goals: int,
    max_candidates: int,
    seed: int,
    judge_workers: int,
    persona: str,
) -> dict[str, Any]:
    """:func:`goal_sequence` for one persona, from the config path.

    ``judge_workers`` processes judge that many candidates at a time.
    """
    cfgs = run_configs(config_path, seeds)
    human = Human(pose=cfgs[0].pose, arm=cfgs[0].arm)
    if judge_workers == 1:
        return goal_sequence(cfgs, human, persona, later_goals, max_candidates, seed)
    with ProcessPoolExecutor(
        judge_workers,
        initializer=_init_judge_worker,
        initargs=(config_path, tuple(seeds), persona),
    ) as pool:
        return goal_sequence(
            cfgs,
            human,
            persona,
            later_goals,
            max_candidates,
            seed,
            pool=pool,
            batch=judge_workers,
        )


def generate_goal_sequences(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    config_path: Path,
    personas: Sequence[str],
    seeds: Sequence[int],
    seed: int,
    later_goals: int,
    max_candidates: int,
    workers: int = 1,
    judge_workers: int = 1,
) -> dict[str, Any]:
    """Every persona's goal sequence, ``workers`` personas at a time; the manifest.

    Each persona judges ``judge_workers`` candidates at a time.
    """
    job = partial(
        persona_goal_sequence,
        config_path,
        tuple(seeds),
        later_goals,
        max_candidates,
        seed,
        judge_workers,
    )
    if workers == 1:
        entries = [job(persona) for persona in personas]
    else:
        with ProcessPoolExecutor(workers) as pool:
            entries = list(pool.map(job, personas))
    return {
        "config": str(config_path),
        "seed": seed,
        "seeds": list(seeds),
        "later_goals": later_goals,
        "max_candidates": max_candidates,
        "personas": dict(zip(personas, entries)),
    }


def write_persona_config(
    base_path: Path, out_path: Path, manifest: dict[str, Any], n_clusters: int
) -> None:
    """Copy ``base_path`` with the manifest's goals as ``persona_goals`` and the menu size.

    Every persona gets an entry, an empty one when no goal was found, so the
    benchmark fails loudly instead of falling back to the config's own goals.
    """
    data = yaml.safe_load(base_path.read_text(encoding="utf-8"))
    data["feedback"]["uq"]["n_clusters"] = n_clusters
    data["persona_goals"] = {
        persona: {"cartesian": entry["goals"][:1], "transfer": entry["goals"][1:]}
        for persona, entry in manifest["personas"].items()
    }
    header = (
        f"# Generated by evaluation/generate_goal_sequences.py from {base_path} "
        f"(seed {manifest['seed']}, checked on seeds {manifest['seeds']});\n"
        "# see the manifest written with it for why each goal was kept.\n"
    )
    out_path.write_text(
        header + yaml.safe_dump(data, sort_keys=False, default_flow_style=None),
        encoding="utf-8",
    )
