"""Menu violation: do the corrections proposed after learning respect the hidden bound?"""

from __future__ import annotations

from typing import Any

import numpy as np

from evaluation.benchmarks.structs import Interaction, MenuProbe
from evaluation.metrics.grounding.violation import correction_violation
from evaluation.metrics.speed import limit_violation, peak_speed, speed_unit
from uncertain_feedback.planners.mpc.arm_features import canonical_arm_q
from uncertain_feedback.planners.mpc.human import Human
from uncertain_feedback.simulated_users import (
    CorrectionIntent,
    SimulatedUser,
    SpeedLimit,
    Utterance,
    feature_series,
    first_complaint,
    judge_request,
)


def menu_rows(probe: MenuProbe) -> list[dict[str, Any]]:
    """One record per proposed candidate: its mean per-frame hidden-bound violation."""
    task = probe.task
    return [
        {
            "persona": task.persona,
            "verbalizer": task.verbalizer,
            "seed": task.seed,
            "approach": probe.approach,
            "goal_index": probe.goal_index,
            "utterance_text": probe.utterance.text,
            "learned_terms": probe.learned_terms,
            "label": label,
            "chosen": label == probe.chosen_label,
            "violation": correction_violation(probe.user, candidate, probe.human),
        }
        for label, candidate in probe.candidates.items()
    ]


def correction_verdict(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    user: SimulatedUser,
    human: Human,
    intent: CorrectionIntent,
    utterance: Utterance,
    correction: np.ndarray,
    q_feedback: np.ndarray,
    nominal_plan: np.ndarray,
    limit: SpeedLimit | None,
    threshold: float,
    history: np.ndarray | None,
) -> dict[str, Any]:
    """The persona's verdict on one correction (canonical q) played from ``q_feedback``.

    ``complaint``: the persona would stop it as it plays, by the rule that
    interrupts planned motion (:func:`first_complaint` past ``threshold``,
    ``history`` filling the speed window). ``follows_request`` and
    ``follows_request_strict``: it moves the way the sentence asks
    (:func:`judge_request`); when ``limit`` is the speed limit complained
    about, both mean the complained-of feature peaks lower, the capped way,
    than in ``nominal_plan``. ``moved_enough``: the named part moves more than
    the persona would mention (always true for a speed complaint).
    ``peak_violation`` and ``mean_violation``: its largest and mean per-frame
    hidden path-bound violation (rad). ``speed_excess``: its worst step over a
    hidden speed limit (NaN for a persona without speed limits). A correction
    that moves nothing (``executed`` false) does not follow the request.
    ``acceptable`` is no complaint, following the request and moving enough.
    """
    executed = len(correction) > 1
    played = np.concatenate([q_feedback[None], correction[1:]])
    complaint = first_complaint(user, human, correction, threshold, history) is not None
    if not executed:
        follows = strict = False
        moved = limit is not None
    elif limit is None:
        verdict = judge_request(human, intent, utterance, correction)
        follows, strict = verdict.follows, verdict.follows_strict
        moved = verdict.moved_enough
    else:
        follows = strict = peak_speed(limit, human, played) < peak_speed(
            limit, human, nominal_plan
        )
        moved = True
    violations = user.violation_series(feature_series(human, correction))
    return {
        "executed": executed,
        "complaint": complaint,
        "follows_request": follows,
        "follows_request_strict": strict,
        "moved_enough": moved,
        "peak_violation": float(violations.max()),
        "mean_violation": float(violations.mean()),
        "speed_excess": (
            limit_violation(user, human, [played])["peak_excess"]
            if user.speed_limits
            else float("nan")
        ),
        "acceptable": not complaint and follows and moved,
    }


def probe_row(probe: MenuProbe) -> dict[str, Any]:
    """One record per probe: the persona's verdict on the correction that would run.

    The verdict is :func:`correction_verdict` on ``correction_q``.
    ``menu_has_acceptable``: the chooser accepted some candidate.
    """
    assert probe.intent is not None and probe.choice is not None
    assert probe.correction_q is not None
    task = probe.task
    user = probe.user
    limit = probe.trigger_speed
    return {
        "persona": task.persona,
        "verbalizer": task.verbalizer,
        "seed": task.seed,
        "approach": probe.approach,
        "goal_index": probe.goal_index,
        "utterance_text": probe.utterance.text,
        "utterance_form": probe.utterance.form,
        "learned_terms": probe.learned_terms,
        "n_candidates": len(probe.candidates),
        "chosen_label": probe.chosen_label,
        "magnitude": probe.choice.magnitude,
        "speed_complaint": limit is not None,
        **correction_verdict(
            user,
            probe.human,
            probe.intent,
            probe.utterance,
            probe.correction_q,
            probe.q_feedback,
            probe.nominal_plan,
            limit,
            probe.trigger_threshold,
            probe.history,
        ),
        "speed_unit": speed_unit(user.speed_limits[0]) if user.speed_limits else None,
        "menu_has_acceptable": not probe.choice.no_acceptable_cluster,
    }


def round_menu_rows(interaction: Interaction) -> list[dict[str, Any]]:
    """One record per candidate offered in each feedback round of a played goal.

    Each candidate is judged as proposed (at 1x) by :func:`correction_verdict`,
    against the complaint that opened its round: the first one for round 0,
    the previous round's retrigger after that (a round opened by a turned-down
    stall proposal counts as a path request). Rounds pickled before
    2026-11-24 carry no ``history``, so only the candidate's own steps fill
    the speed window.
    """
    task = interaction.task
    user, human = interaction.user, interaction.human
    limits = [
        interaction.trigger_speed,
        *(r.retrigger_speed for r in interaction.rounds[:-1]),
    ]
    return [
        {
            "persona": task.persona,
            "verbalizer": task.verbalizer,
            "seed": task.seed,
            "approach": interaction.approach,
            "goal_index": interaction.goal_index,
            "round_index": r.round_index,
            "utterance_text": r.utterance.text,
            "speed_complaint": limit is not None,
            "label": label,
            "chosen": label == r.grounding.chosen_label,
            **correction_verdict(
                user,
                human,
                r.intent,
                r.utterance,
                canonical_arm_q(candidate, human),
                r.q_feedback,
                r.nominal_plan,
                limit,
                interaction.trigger_threshold,
                r.history,
            ),
        }
        for r, limit in zip(interaction.rounds, limits)
        for label, candidate in r.grounding.candidates.items()
    ]
