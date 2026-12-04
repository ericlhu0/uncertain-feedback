"""Past interactions as prompt context for an LLM grounder.

Each past round is rendered from the record the cost learner kept of it: the
evidence the cost generator read (the instruction, its motion summaries with
numbers rounded to three decimals, and its images) and the motions themselves
frame by frame, which the consolidation agent reads from the round's eval state. Nothing the cost generator concluded
(its interpretation, numeric grounding or limits) is included, so the LLM has
to personalize from the interactions alone.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from uncertain_feedback.cost_generation import CostRound
from uncertain_feedback.evaluation_mechanism import EvalState
from uncertain_feedback.planners.mpc.arm_features import (
    FEATURE_NAMES,
    arm_feature_series,
)
from uncertain_feedback.planners.mpc.human import Human

PAST_INTERACTIONS_NOTE = (
    "\n\nUnder 'Past interactions' you are given this same person's earlier "
    "corrections: what they said, the motion the robot had executed, the plan "
    "they interrupted, the correction they picked from the candidates offered, "
    "and the candidates they marked wrong. They are your only evidence of this "
    "person's mobility limits and preferences, which they have not stated "
    "outright. Work out from them what this person's arm can and cannot "
    "comfortably do, and make every interpretation a motion that respects it."
)

_IMAGE_LEGEND = {
    "current": "the correction they picked",
    "others": "the correction they picked with the end poses of the candidates "
    "they marked wrong (grey)",
    "reference": "the correction they picked with the plan they interrupted (green)",
}


def _table(trajectory: np.ndarray, human: Human, rows: int) -> list[str]:
    """Up to ``rows`` evenly spaced frames, first and last included, as CSV."""
    series = arm_feature_series(trajectory, human)
    table = np.stack([np.atleast_1d(series[name]) for name in FEATURE_NAMES], axis=-1)
    frames = np.unique(
        np.linspace(0, len(table) - 1, min(rows, len(table))).round().astype(int)
    )
    return [
        "frame," + ",".join(FEATURE_NAMES),
        *(
            f"{frame}," + ",".join(f"{value:.3f}" for value in table[frame])
            for frame in frames
        ),
    ]


def _rounded(summaries: dict[str, Any]) -> str:
    """The summaries as JSON with every float at three decimals, like the tables."""
    return json.dumps(
        json.loads(
            json.dumps(summaries), parse_float=lambda text: round(float(text), 3)
        ),
        sort_keys=True,
    )


def _round_text(index: int, round_: CostRound, rows: int) -> str:
    state = EvalState.load(round_.state_path)
    human = state.human

    def motion(title: str, trajectory: np.ndarray) -> list[str]:
        return [
            f"{title} ({len(trajectory)} frames):",
            *_table(trajectory, human, rows),
        ]

    lines = [
        f"### Past interaction {index}",
        f'They said: "{round_.feedback_text}"',
        *motion(
            "Motion the robot executed before they spoke, which they let happen; "
            "the last row is the pose they spoke at",
            human.history,
        ),
    ]
    if state.reference_traj is not None:
        lines += motion(
            "The robot's plan from that pose, which they interrupted",
            state.reference_traj,
        )
    lines += motion(
        "The correction they picked from the candidates offered, as executed",
        state.correction_traj,
    )
    for rejected in state.rejected_trajs:
        lines += motion("A candidate they marked wrong", rejected)
    if not state.rejected_trajs:
        lines.append("They marked no candidate wrong.")
    lines += [
        'Motion summaries ("recent" is the motion before they spoke, "mdm_traj" '
        'the correction they picked, "reference" the plan they interrupted, '
        '"candidate_comparison" the picked correction\'s end against the '
        "marked-wrong candidates' ends):",
        _rounded(round_.summaries),
        "Images, attached in this order: "
        + "; ".join(_IMAGE_LEGEND[path.stem] for path in round_.image_paths)
        + ".",
    ]
    return "\n".join(lines)


def past_interactions_text(
    rounds: Sequence[CostRound], rows: int = 10
) -> tuple[str, list[Path]]:
    """The prompt block for ``rounds`` and the images to attach, oldest first.

    Empty when nothing has been learned from yet. Feature tables keep ``rows``
    frames of each motion.
    """
    if not rounds:
        return "", []
    head = (
        "Past interactions with this same person, oldest first. Feature tables "
        "are in radians, in the feature order the scene below defines. In every "
        "image the picked correction is the blue arm, the pose they spoke at the "
        "orange arm, and the gold star that interaction's goal."
    )
    sections = [
        _round_text(index, round_, rows) for index, round_ in enumerate(rounds, 1)
    ]
    images = [path for round_ in rounds for path in round_.image_paths]
    return "\n\n".join([head, *sections]) + "\n\n", images
