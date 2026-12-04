"""Experiment 1: one learning round per persona of an ambiguous pair, then its
frozen learned limits on the pair's held-out tasks.

Both personas say the pair's shared utterance at the feedback pose. Each arm
turns it into the evidence of one cost-generation call:

- ``none``: the words alone (language-only cost generation on the robot's plan);
- ``none_verbal``: the words, the robot's one clarifying question and the
  persona's answer;
- ``llm_menu`` / ``mdm``: a menu of ``MENU_SIZE`` candidate corrections
  (LLM-written, or clustered MDM samples without steering), the same for both
  personas. The persona picks, among the candidates it accepts, the one most
  like its own correction (by distance, :func:`intent_match`, or by
  direction, :func:`intent_direction`), if it is close enough, else "none of
  these", and cost generation learns from the pick (from the words alone after
  "none of these").
"""

from __future__ import annotations

import json
import multiprocessing
import os
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache, partial
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from evaluation.approaches.cost_gen.immediate import ImmediateCostGen
from evaluation.approaches.cost_gen.structs import RoundContext
from evaluation.approaches.grounders.base import Grounder
from evaluation.approaches.grounders.llm_trajectory import LlmTrajectoryGrounder
from evaluation.approaches.grounders.mdm import MdmGrounder
from evaluation.approaches.grounders.nominal import stop_pose
from evaluation.benchmarks.ambiguous_pairs import (
    ConstraintSpec,
    PairConfig,
    Task,
    acceptable,
    excess,
    load_pair,
)
from evaluation.benchmarks.pair_labels import (
    answer_question,
    ask_question,
    shared_utterance,
)
from evaluation.metrics.grounding.structs import GroundingResult
from uncertain_feedback.llm.openai_model import OpenAIModel
from uncertain_feedback.motion_generators.base import MotionGenerator
from uncertain_feedback.planners.mpc.arm_features import canonical_arm_q
from uncertain_feedback.planners.mpc.costs import base_extra_costs
from uncertain_feedback.planners.mpc.goal_spaces import GoalRegion
from uncertain_feedback.planners.mpc.human import Human
from uncertain_feedback.simulated_users import SimulatedUser
from uncertain_feedback.simulated_users.base import SPEED_NOTICE_WINDOW
from uncertain_feedback.uncertainty.cluster_picker import scale_trajectory

ARMS = ("none", "none_verbal", "llm_menu", "mdm")
MENU_SIZE = 4


def _persona(
    pair: dict[str, Any], name: str, side: str
) -> tuple[ConstraintSpec, float, SimulatedUser]:
    persona = pair["personas"]["ab".index(side)]
    spec = ConstraintSpec(**persona["spec"])
    return spec, persona["threshold"], spec.user(f"{name}_{side}", persona["threshold"])


def _frames(human: Human, motion: np.ndarray, n: int) -> np.ndarray:
    """``motion`` as ``(n, 7)`` arm angles: cut at ``n`` frames, or holding its
    last pose when shorter."""
    q = canonical_arm_q(motion, human).reshape(-1, 7)[:n]
    return np.concatenate([q, np.repeat(q[-1:], n - len(q), axis=0)])


def intent_match(
    human: Human, candidate: np.ndarray, intent: np.ndarray, plan: np.ndarray
) -> float:
    """``R = 1 - d(candidate, intent) / d(plan, intent)``, ``d`` the mean
    per-frame arm-angle distance over the intent's frames: 1 is the persona's
    own correction, 0 no closer to it than the robot's plan."""
    n = len(canonical_arm_q(intent, human).reshape(-1, 7))
    target = _frames(human, intent, n)

    def dist(motion: np.ndarray) -> float:
        return float(np.linalg.norm(_frames(human, motion, n) - target, axis=-1).mean())

    return 1.0 - dist(candidate) / max(dist(plan), 1e-9)


def intent_direction(
    human: Human, candidate: np.ndarray, intent: np.ndarray, plan: np.ndarray
) -> float:
    """Cosine between how ``candidate`` and the persona's own correction each
    depart from the robot's plan, over the intent's frames (arm angles): 1 is
    the same way at any size."""
    n = len(canonical_arm_q(intent, human).reshape(-1, 7))
    base = _frames(human, plan, n)
    got = (_frames(human, candidate, n) - base).ravel()
    want = (_frames(human, intent, n) - base).ravel()
    return float(got @ want / max(np.linalg.norm(got) * np.linalg.norm(want), 1e-9))


# Score each rule picks by, and its default least score: ``distance`` takes
# any option closer to the persona's correction than the plan.
RULES = {"distance": ("match", 0.0), "direction": ("direction", 0.8)}


def choose(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    user: SimulatedUser,
    human: Human,
    candidates: dict[int, np.ndarray],
    intent: np.ndarray,
    plan: np.ndarray,
    magnitudes: Sequence[float],
    rule: str,
    threshold: float,
) -> dict[str, Any]:
    """The persona's pick from a menu: the accepted (no complaint at all, with
    the executed motion filling its speed window) candidate size scoring
    highest by ``rule`` (:func:`intent_match` or :func:`intent_direction`),
    when that is at least ``threshold``; ``label`` is ``None`` for "none of
    these"."""
    options = []
    for label, mean in sorted(candidates.items()):
        for magnitude in magnitudes:
            motion = scale_trajectory(mean, magnitude)
            options.append(
                {
                    "label": label,
                    "magnitude": magnitude,
                    "accepted": acceptable(user, human, motion, human.history),
                    "match": intent_match(human, motion, intent, plan),
                    "direction": intent_direction(human, motion, intent, plan),
                }
            )
    score = RULES[rule][0]
    fits = [o for o in options if o["accepted"] and o[score] >= threshold]
    best = max(fits, key=lambda o: o[score]) if fits else None
    return {
        "label": None if best is None else best["label"],
        "magnitude": None if best is None else best["magnitude"],
        "score": None if best is None else best[score],
        "options": options,
    }


def menu(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    arm: str,
    task: Task,
    gen: MotionGenerator | None,
    user: SimulatedUser,
    at_feedback: Human,
    utterance: str,
    plan: np.ndarray,
    seed: int,
    out_dir: Path,
) -> dict[int, np.ndarray]:
    """The arm's candidate corrections for ``utterance``; both personas see them."""
    grounder: Grounder = (
        MdmGrounder(n_clusters=MENU_SIZE)
        if arm == "mdm"
        else LlmTrajectoryGrounder(n_interpretations=MENU_SIZE, output_space="free")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    grounder.reset(task.cfg, gen, user, seed, out_dir)
    # MDM's lazy loader moves the cwd; the configs' relative paths need it back.
    cwd = os.getcwd()
    try:
        result = grounder.ground(utterance, at_feedback, plan, lambda c: (min(c), 1.0))
    finally:
        os.chdir(cwd)
    return result.candidates


def learn(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    task: Task,
    user: SimulatedUser,
    at_feedback: Human,
    goal: GoalRegion,
    text: str,
    plan: np.ndarray,
    grounding: GroundingResult | None,
    rejected: frozenset[int],
    round_dir: Path,
) -> list[dict[str, Any]]:
    """One cost-generation call: from the picked correction (``grounding``) or,
    without one, from the words on the robot's plan. Returns the learned limits."""
    learner = ImmediateCostGen("nominal" if grounding is None else "chosen")
    learner.reset(
        task.cfg, base_extra_costs(task.cfg.costs, task.human, user), round_dir
    )
    if grounding is None:
        grounding = GroundingResult(
            candidates={0: at_feedback.arm_aa_from_q(plan)},
            chosen_label=0,
            magnitude=1.0,
            correction_traj=stop_pose(at_feedback),
        )
    learner.learn(
        RoundContext(
            round_dir=round_dir,
            goal=goal,
            utterance_text=text,
            grounding=grounding,
            human=at_feedback,
            event_index=0,
            rejected_labels=rejected,
            nominal_plan=plan,
        )
    )
    return [
        {"code": r.cost_code, "params": r.params, "description": r.description}
        for r in learner.rounds()
    ]


@lru_cache(maxsize=None)
def _task(name: str, config_dir: Path) -> Task:
    return Task.load(name, config_dir)


def _heldout_one(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    row: dict[str, Any],
    spec: ConstraintSpec,
    threshold: float,
    side: str,
    learned: tuple[tuple[str, dict[str, Any]], ...],
    config_dir: Path,
) -> dict[str, Any]:
    task = _task(row["task"], config_dir)
    user = spec.user(side, threshold)
    start = task.human.reset_human_with_q(np.asarray(row["start_q"]))
    goal = task.goal.bind(task.human.arm_aa_from_q(start.q), task.human)
    path = task.plan(
        start, goal, [], task.cfg.seed, stop_on_stall=True, learned=learned
    )
    reached = task.reached(path, goal)
    ok = acceptable(user, task.human, path, path[:1])
    return {
        "task": row["task"],
        "kind": row["kind"],
        "reached": reached,
        "accepted": ok,
        "success": reached and ok,
        "excess": excess(user, task.human, path, path[:1]),
        "steps_ratio": (len(path) - 1) / max(row["steps"][side], 1),
    }


def score_heldout(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    pair: dict[str, Any],
    side: str,
    learned: list[dict[str, Any]],
    config_dir: Path,
    workers: int,
) -> list[dict[str, Any]]:
    """The learned limits, frozen, planning every diagnostic and
    ``conservative_<side>`` held-out task; the persona's verdict on each."""
    spec, threshold, _ = _persona(pair, "", side)
    rows = [
        r
        for r in pair["heldout_rows"]
        if {"diagnostic", f"conservative_{side}"} & set(r["kind"].split("+"))
    ]
    code = tuple((limit["code"], limit["params"]) for limit in learned)
    one = partial(
        _heldout_one,
        spec=spec,
        threshold=threshold,
        side=side,
        learned=code,
        config_dir=config_dir,
    )
    with ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        return list(pool.map(one, rows))


def margin_errors(
    pair: dict[str, Any],
    paths: dict[str, np.ndarray],
    side: str,
    learned: list[dict[str, Any]],
    config_dir: Path,
) -> dict[str, float]:
    """False accepts and rejects of the learned limits against the persona's,
    frame by frame over the pair's stored held-out plans: a frame violates
    when the persona's statistic is past its threshold (a speed cap by its
    notice window), and violates the learned limits when a path margin is
    positive or the speed margins are, over the same window."""
    spec, threshold, _ = _persona(pair, "", side)
    true_bad, learned_bad = [], []
    for key, path in paths.items():
        if not key.startswith("heldout_"):
            continue
        task = _task(pair["heldout_rows"][int(key.split("_")[1])]["task"], config_dir)
        truth = spec.statistic(task.human, path) - threshold
        flagged = np.zeros(len(path), dtype=bool)
        for limit in learned:
            cost = task.limit_cost(limit["code"], limit["params"])
            flagged |= cost.pose_excess(path) > 0
            steps = cost.step_speed_excess(path)
            if len(steps) >= SPEED_NOTICE_WINDOW:
                windows = np.lib.stride_tricks.sliding_window_view(
                    steps, SPEED_NOTICE_WINDOW
                )
                noticed = (
                    windows.min(axis=-1)
                    if spec.notice == "every_step"
                    else windows.mean(axis=-1)
                )
                flagged[SPEED_NOTICE_WINDOW:] |= noticed > 0
        valid = np.isfinite(truth)
        true_bad.append(truth[valid] > 0)
        learned_bad.append(flagged[valid])
    bad, flag = np.concatenate(true_bad), np.concatenate(learned_bad)
    return {
        "far": float((bad & ~flag).sum() / max(bad.sum(), 1)),
        "frr": float((~bad & flag).sum() / max((~bad).sum(), 1)),
        "frames_violating": int(bad.sum()),
        "frames": int(len(bad)),
    }


def learned_features(learned: list[dict[str, Any]]) -> list[str]:
    """The arm features the learned limits' code reads."""
    return sorted(
        {
            name
            for limit in learned
            for name in re.findall(r"features\[[\"'](\w+)[\"']\]", limit["code"])
        }
    )


def _summary(
    heldout: list[dict[str, Any]], side: str, cost_ratio: float
) -> dict[str, float]:
    diagnostic = [r for r in heldout if "diagnostic" in r["kind"].split("+")]
    conservative = [
        r for r in heldout if f"conservative_{side}" in r["kind"].split("+")
    ]
    return {
        "diagnostic_success": float(np.mean([r["success"] for r in diagnostic])),
        "diagnostic_violation": float(np.mean([not r["accepted"] for r in diagnostic])),
        "conservative_success": float(
            np.mean(
                [r["success"] and r["steps_ratio"] < cost_ratio for r in conservative]
            )
        ),
        "n_diagnostic": len(diagnostic),
        "n_conservative": len(conservative),
    }


def run_pair(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    pair_dir: Path,
    arms: Sequence[str],
    seed: int,
    out_dir: Path,
    config_dir: Path,
    gen: MotionGenerator | None,
    llm: OpenAIModel,
    rule: str,
    threshold: float,
    workers: int,
    menus: Path | None = None,
) -> list[dict[str, Any]]:
    """Every arm's round for both personas of the pair, and their held-out scores.

    Menus come from ``menus`` (an earlier ``out_dir``) when given, else are
    generated. Writes ``<out_dir>/<pair>/<arm>/<side>/round.json`` and
    ``heldout.json``; returns one summary row per arm and persona.
    """
    pair, paths = load_pair(pair_dir)
    labels = json.loads((pair_dir / "labels.json").read_text())
    utterance = shared_utterance(labels)
    if utterance is None:
        return []
    task = _task(pair_dir.name.rsplit("_", 1)[0], config_dir)
    start = task.human.reset_human_with_q(np.asarray(pair["start_q"]))
    goal = task.goal.bind(task.human.arm_aa_from_q(start.q), task.human)
    feedback = pair["feedback_frame"]
    at_feedback = start.step(paths["reference"][1 : feedback + 1])
    plan = paths["reference"][
        feedback : feedback + task.cfg.simulated_user.nominal_steps + 1
    ]
    task = replace(task, cfg=replace(task.cfg, seed=seed))
    personas = {side: _persona(pair, pair_dir.name, side) for side in "ab"}
    rows = []
    for arm in arms:
        arm_dir = out_dir / pair_dir.name / arm
        shared: dict[str, Any] = {"utterance": utterance}
        candidates: dict[int, np.ndarray] = {}
        if arm == "none_verbal":
            shared["question"] = ask_question(llm, utterance)
        elif arm in ("llm_menu", "mdm") and menus is not None:
            with np.load(menus / pair_dir.name / arm / "menu" / "candidates.npz") as z:
                candidates = {int(k.split("_")[1]): z[k] for k in z.files}
        elif arm in ("llm_menu", "mdm"):
            candidates = menu(
                arm,
                task,
                gen,
                personas["a"][2],
                at_feedback,
                utterance,
                plan,
                seed,
                arm_dir / "menu",
            )
        if candidates:
            (arm_dir / "menu").mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                arm_dir / "menu" / "candidates.npz",
                **{f"candidate_{k}": v for k, v in candidates.items()},
            )
        for side in "ab":
            spec, limit, user = personas[side]
            round_dir = arm_dir / side
            round_dir.mkdir(parents=True, exist_ok=True)
            record = dict(shared)
            text = utterance
            grounding: GroundingResult | None = None
            rejected: frozenset[int] = frozenset()
            if arm == "none_verbal":
                record["answer"] = answer_question(
                    pair_dir, task, side, llm, utterance, shared["question"]
                )
                text = (
                    f'{utterance} (The robot asked: "{shared["question"]}" '
                    f'The person answered: "{record["answer"]}")'
                )
            elif candidates:
                intent = paths[f"correction_{side}_{pair['representative'][side]}"]
                choice = choose(
                    user,
                    at_feedback,
                    candidates,
                    intent,
                    plan,
                    task.cfg.simulated_user.magnitudes,
                    rule,
                    threshold,
                )
                record["choice"] = choice
                accepted = {o["label"] for o in choice["options"] if o["accepted"]}
                rejected = frozenset(set(candidates) - accepted)
                if choice["label"] is not None:
                    grounding = GroundingResult(
                        candidates=candidates,
                        chosen_label=choice["label"],
                        magnitude=choice["magnitude"],
                        correction_traj=scale_trajectory(
                            candidates[choice["label"]], choice["magnitude"]
                        ),
                    )
            record["learned"] = learn(
                task,
                user,
                at_feedback,
                goal,
                text,
                plan,
                grounding,
                rejected,
                round_dir,
            )
            (round_dir / "round.json").write_text(
                json.dumps(record, indent=1, default=float)
            )
            heldout = score_heldout(pair, side, record["learned"], config_dir, workers)
            (round_dir / "heldout.json").write_text(
                json.dumps(heldout, indent=1, default=float)
            )
            rows.append(
                {
                    "pair": pair_dir.name,
                    "pair_type": pair["pair_type"],
                    "side": side,
                    "persona": spec.describe(limit),
                    "arm": arm,
                    "utterance": utterance,
                    "picked": (record.get("choice") or {}).get("label", "-"),
                    "n_learned": len(record["learned"]),
                    "learned_features": " ".join(learned_features(record["learned"])),
                    "identified": spec.feature in learned_features(record["learned"]),
                    **_summary(heldout, side, PairConfig().cost_ratio),
                    **margin_errors(pair, paths, side, record["learned"], config_dir),
                }
            )
    return rows
