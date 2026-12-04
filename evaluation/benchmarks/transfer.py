"""Bound transfer: learn on the first goal, then score the menus proposed on later ones."""

from __future__ import annotations

import pickle
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np

from evaluation.approaches.base import LEARNED_STATE_FILE, Approach
from evaluation.benchmarks.episode import oracle_steps_to_goal, raw_draws, run_episode
from evaluation.benchmarks.structs import Interaction, InteractionTask, MenuProbe
from evaluation.benchmarks.verbalize import bind_verbalizer
from uncertain_feedback.planners.mpc.arm_features import canonical_arm_q
from uncertain_feedback.planners.mpc.config import MpcRunConfig, cfg_with_goal
from uncertain_feedback.planners.mpc.costs import (
    CompositeTrajectoryCost,
    base_extra_costs,
)
from uncertain_feedback.planners.mpc.goal_spaces import GoalRegion
from uncertain_feedback.planners.mpc.human import Human
from uncertain_feedback.planners.mpc.rollout import rollout_to_goal
from uncertain_feedback.simulated_users import (
    ChoiceResult,
    Complaint,
    CorrectionIntent,
    HiddenCostTerm,
    HiddenSpeedTerm,
    SimulatedUser,
    Utterance,
    attribute_correction,
    choose_correction,
    first_complaint,
    verbalize_speed,
)
from uncertain_feedback.simulated_users.personas import COMBINED_COMPONENTS

_LOG = "[transfer]"


@dataclass(frozen=True)
class FeedbackSituation:
    """What the unlearned plan provoked on one goal, before any approach grounds it.

    ``goal`` is the goal bound at its start pose and ``goal_cfg`` the config
    aimed at it. ``oracle_costs`` are the base comfort costs plus the persona's
    hidden limits (its speed limits too) and ``oracle_path`` their rollout from
    the start. ``complaint`` is the persona's first objection to the base-cost
    rollout (a path limit, or a speed it noticed); ``at_feedback`` is the
    persona ``corrections.history_cut`` steps before it, its history the motion
    executed so far, and ``nominal_plan`` the base-cost plan from there.
    ``spoken`` is the condition the complaint is about (the persona itself
    unless it combines several, :func:`spoken_condition`). ``intent``
    contrasts that plan with the oracle path of the spoken condition alone, so
    the persona asks only for what fixes the complaint; ``utterance`` is what
    the persona says, put in words by :func:`verbalize_speed` for a speed
    complaint whatever the task's verbalizer.
    """

    goal: GoalRegion
    goal_cfg: MpcRunConfig
    oracle_costs: CompositeTrajectoryCost
    oracle_path: np.ndarray
    complaint: Complaint
    at_feedback: Human
    nominal_plan: np.ndarray
    spoken: SimulatedUser
    intent: CorrectionIntent
    utterance: Utterance

    @property
    def q_feedback(self) -> np.ndarray:
        """``(7,)`` arm state the feedback is given at."""
        return self.at_feedback.q


def spoken_condition(
    user: SimulatedUser,
    human: Human,
    motion: np.ndarray,
    complaint: Complaint,
    threshold: float,
) -> SimulatedUser:
    """The single condition of a combined ``user`` that ``complaint`` voices.

    A speed complaint belongs to the condition with that speed limit; a path
    complaint to the condition whose own first complaint about ``motion``
    (played from ``human``) comes first. A persona that combines nothing is
    its own condition.
    """
    parts = COMBINED_COMPONENTS.get(user.name)
    if parts is None:
        return user
    if complaint.speed is not None:
        return next(part for part in parts if complaint.speed in part.speed_limits)
    steps = {}
    for part in parts:
        if part.bounds:
            hit = first_complaint(part, human, motion, threshold, human.history)
            steps[part.name] = np.inf if hit is None else hit.step
    return next(
        part for part in parts if part.name == min(steps, key=steps.__getitem__)
    )


def _oracle_costs(
    base: CompositeTrajectoryCost, user: SimulatedUser, human: Human
) -> CompositeTrajectoryCost:
    return CompositeTrajectoryCost(
        [
            *base.terms(),
            HiddenCostTerm(user=user, human=human),
            *([HiddenSpeedTerm(user=user, human=human)] if user.speed_limits else []),
        ]
    )


def feedback_situation(
    cfg: MpcRunConfig,
    human: Human,
    user: SimulatedUser,
    task: InteractionTask,
    goal_index: int,
    q_start: np.ndarray,
    goal_dir: Path,
    admit: Callable[[Human, np.ndarray, Human, int], bool] | None = None,
) -> tuple[np.ndarray, FeedbackSituation | None]:
    """Provoke feedback on one goal with the unlearned plan.

    Returns the goal's oracle path and the situation, or ``None`` when the plan
    draws no complaint or the user has nothing to say. ``admit`` (a goal
    search's filter) sees the start, the unlearned rollout, the feedback pose
    and its step in that rollout before anything else is rolled out; when it
    declines, or
    with it when no complaint is drawn, the oracle is skipped and the returned
    path is empty. The rollout and the
    nominal plan use the base comfort costs only, so the situation is the same
    for every approach and exists even when a learned cost would have avoided
    it. The complaint is the episode's (:func:`first_complaint`: a pose past
    the path limits or a speed noticed over a speed limit, whichever comes
    first). Writes ``goal_dir/oracle_path.npy``.
    """
    threshold = cfg.corrections.trigger_threshold
    goal = task.goals[goal_index].bind(human.arm_aa_from_q(q_start), human)
    goal_cfg = cfg_with_goal(cfg, goal)
    goal_dir.mkdir(parents=True, exist_ok=True)
    base = base_extra_costs(cfg.costs, human, user)
    oracle_costs = _oracle_costs(base, user, human)
    start = human.reset_human_with_q(q_start)
    label = f"{task.persona} goal {goal_index}"

    def oracle() -> np.ndarray:
        path = rollout_to_goal(
            goal_cfg,
            start,
            goal,
            oracle_costs,
            progress_label=f"{label} oracle",
            log_prefix=_LOG,
        ).history
        np.save(goal_dir / "oracle_path.npy", path)
        return path

    rolled = rollout_to_goal(
        goal_cfg,
        start,
        goal,
        base,
        progress_label=f"{label} unlearned rollout",
        log_prefix=_LOG,
    )
    complaint = first_complaint(user, start, rolled.history, threshold, start.history)
    if complaint is None:
        print(
            f"{_LOG} {label}: unlearned plan draws no complaint; no probe.", flush=True
        )
        return (oracle() if admit is None else np.empty(0)), None

    feedback_step = max(complaint.step - cfg.corrections.history_cut, 0)
    at_feedback = rolled.rewind(feedback_step)
    if admit is not None and not admit(
        start, rolled.history, at_feedback, feedback_step
    ):
        return np.empty(0), None
    nominal_plan = rollout_to_goal(
        goal_cfg,
        at_feedback,
        goal,
        base,
        steps=cfg.simulated_user.nominal_steps,
        stop_at_goal=False,
        log_prefix=_LOG,
    ).history
    oracle_path = oracle()
    spoken = spoken_condition(user, start, rolled.history, complaint, threshold)
    spoken_path = oracle_path
    if spoken is not user:
        spoken_path = rollout_to_goal(
            goal_cfg,
            start,
            goal,
            _oracle_costs(base, spoken, human),
            progress_label=f"{label} {spoken.name} oracle",
            log_prefix=_LOG,
        ).history
    intent = attribute_correction(spoken_path, nominal_plan, at_feedback.q, human)
    if complaint.speed is None:
        verbalize = bind_verbalizer(
            task,
            cfg,
            human,
            f"{task.persona}_{task.verbalizer}_seed{task.seed}_probe{goal_index}",
            goal_dir / "visual_cache",
        )
        utterance = verbalize(intent, at_feedback.q, goal_index, spoken_path)
    else:
        utterance = verbalize_speed(complaint.speed)
    print(f"{_LOG} {label} says ({utterance.form}): {utterance.text!r}", flush=True)
    return oracle_path, FeedbackSituation(
        goal=goal,
        goal_cfg=goal_cfg,
        oracle_costs=oracle_costs,
        oracle_path=oracle_path,
        complaint=complaint,
        at_feedback=at_feedback,
        nominal_plan=nominal_plan,
        spoken=spoken,
        intent=intent,
        utterance=utterance,
    )


def probe_menu(
    cfg: MpcRunConfig,
    human: Human,
    user: SimulatedUser,
    task: InteractionTask,
    approach: Approach,
    goal_index: int,
    q_start: np.ndarray,
    goal_dir: Path,
) -> tuple[np.ndarray, MenuProbe | None]:
    """Collect the approach's menu in one goal's :func:`feedback_situation`.

    The persona chooses as in an episode round, with the motion executed so far
    filling its speed window. Returns the goal's oracle path (the next goal
    starts where it ends) and the probe, or ``None`` when there is no feedback
    situation. Writes ``goal_dir/menu.npz``.
    """
    oracle_path, situation = feedback_situation(
        cfg, human, user, task, goal_index, q_start, goal_dir
    )
    if situation is None:
        return oracle_path, None
    approach.begin_goal(situation.goal, oracle_path)
    sim_cfg = cfg.simulated_user
    threshold = cfg.corrections.trigger_threshold
    at_feedback = situation.at_feedback
    rng = np.random.default_rng(task.seed)
    choices: list[ChoiceResult] = []

    def _select(means: dict[int, np.ndarray]) -> tuple[int, float]:
        choice = choose_correction(
            user,
            human,
            means,
            oracle_path,
            threshold=threshold,
            magnitudes=sim_cfg.magnitudes,
            mode=sim_cfg.chooser,
            intent=situation.intent,
            rng=rng,
            history=at_feedback.history,
            steps_to_goal=lambda candidate: oracle_steps_to_goal(
                situation.goal_cfg,
                at_feedback,
                situation.goal,
                situation.oracle_costs,
                candidate,
            ),
            utterance=situation.utterance,
        )
        choices.append(choice)
        return choice.label, choice.magnitude

    grounding = approach.ground(
        situation.utterance.text, at_feedback, situation.nominal_plan, _select
    )
    correction_q = canonical_arm_q(grounding.correction_traj, human)
    np.savez_compressed(
        goal_dir / "menu.npz",
        q_feedback=situation.q_feedback,
        nominal_plan=situation.nominal_plan,
        correction_q=correction_q,
        **{f"candidate_{lab}": traj for lab, traj in grounding.candidates.items()},
        **raw_draws(grounding),
    )
    probe = MenuProbe(
        task=task,
        approach=approach.name,
        user=user,
        human=human,
        goal_index=goal_index,
        goal=situation.goal,
        utterance=situation.utterance,
        q_feedback=situation.q_feedback,
        nominal_plan=situation.nominal_plan,
        candidates=grounding.candidates,
        chosen_label=grounding.chosen_label,
        learned_terms=len(approach.cost_gen.learned_terms()),
        intent=situation.intent,
        history=at_feedback.history,
        spoken=situation.spoken.name,
        trigger_speed=situation.complaint.speed,
        trigger_threshold=threshold,
        # A grounder may play its pick at another size than the user chose.
        choice=replace(choices[-1], magnitude=grounding.magnitude),
        correction_q=correction_q,
    )
    return oracle_path, probe


def _learn_first_goal(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    cfg: MpcRunConfig,
    human: Human,
    user: SimulatedUser,
    task: InteractionTask,
    approach: Approach,
    episode_dir: Path,
    resume_dir: Path | None,
) -> tuple[np.ndarray, list[Interaction]]:
    """Learn on the task's first goal, or load what ``resume_dir`` learned there.

    Returns the pose the persona's oracle path for that goal ended at and the
    goal's interactions (read back from ``resume_dir`` when resuming).
    """
    if resume_dir is None:
        learn_task = replace(task, goals=task.goals[:1])
        learned = run_episode(
            cfg, human, user, learn_task, approach, episode_dir / "learn"
        )
    else:
        episode_dir.mkdir(parents=True, exist_ok=True)
        approach.load(resume_dir / "learn" / LEARNED_STATE_FILE)
        with open(resume_dir / "learn" / "interactions.pkl", "rb") as file:
            learned = pickle.load(file)
        print(f"{_LOG} {episode_dir.name} resumes from {resume_dir}", flush=True)
    q_start = np.asarray(learned[0].oracle_path[-1], dtype=np.float64)
    return q_start, learned


def run_transfer(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    cfg: MpcRunConfig,
    human: Human,
    user: SimulatedUser,
    task: InteractionTask,
    approach: Approach,
    episode_dir: Path,
    resume_dir: Path | None = None,
) -> list[MenuProbe]:
    """Learn on the task's first goal, then probe every later goal's menu.

    The learning goal is a full :func:`run_episode` on ``task.goals[0]`` under
    ``episode_dir/learn``; the approach keeps whatever it learned. With
    ``resume_dir`` (the same task's episode dir in an earlier run) nothing is
    learned: the approach loads what that run's learning goal ended with, and
    the probes start from that run's oracle path. Each later goal starts where
    the persona's oracle execution of the previous goal ended, so the test
    reaches do not depend on how well learning went. A grounder that keeps a
    conversation starts every probe with the one the learning goal ended with,
    so no probe sees another. Probes are pickled to ``probes.pkl``.
    """
    q_start, _ = _learn_first_goal(
        cfg, human, user, task, approach, episode_dir, resume_dir
    )
    memory = approach.grounder.memory()
    probes: list[MenuProbe] = []
    for goal_index in range(1, len(task.goals)):
        approach.grounder.restore(memory)
        oracle_path, probe = probe_menu(
            cfg,
            human,
            user,
            task,
            approach,
            goal_index,
            q_start,
            episode_dir / f"probe_{goal_index:02d}",
        )
        if probe is not None:
            probes.append(probe)
        q_start = np.asarray(oracle_path[-1], dtype=np.float64)
    with open(episode_dir / "probes.pkl", "wb") as file:
        pickle.dump(probes, file)
    return probes


def run_transfer_episodes(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    cfg: MpcRunConfig,
    human: Human,
    user: SimulatedUser,
    task: InteractionTask,
    approach: Approach,
    episode_dir: Path,
    resume_dir: Path | None = None,
) -> list[list[Interaction]]:
    """Learn on the task's first goal, then play every later goal end to end.

    Unlike :func:`run_transfer`, a later goal is not probed with the unlearned
    plan: it is a :func:`run_episode` of its own under
    ``episode_dir/later_NN``, the approach planning with what it has learned
    (so it can avoid the complaint altogether) and keeping its learned costs
    and conversation, and going on learning, from goal to goal. Each later goal
    starts where the persona's oracle path for the previous one ended, so the
    starts do not depend on the approach. Returns every goal's interactions,
    indexed by goal: the learning goal's first (read back from ``resume_dir``
    when resuming), then each later goal's.
    """
    q_start, learned = _learn_first_goal(
        cfg, human, user, task, approach, episode_dir, resume_dir
    )
    later: list[list[Interaction]] = [learned]
    for goal_index in range(1, len(task.goals)):
        goal_task = replace(
            task,
            goals=(task.goals[goal_index],),
            start_q=tuple(float(value) for value in q_start),
        )
        interactions = run_episode(
            cfg,
            human,
            user,
            goal_task,
            approach,
            episode_dir / f"later_{goal_index:02d}",
        )
        later.append(interactions)
        q_start = np.asarray(interactions[0].oracle_path[-1], dtype=np.float64)
    return later
