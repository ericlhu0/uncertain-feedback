"""Experiment 1 language: label each persona's correction with an LLM (several
ways to say its one main change), judge which of the two personas' labels ask for the same
change (a match = the pair is ambiguous in language) and pick the utterance
both personas say; and the clarifying question and answers of the verbal arm.

The labeler (and the answerer) sees one persona's representative correction
drawn against the robot's plan from the feedback pose, plus every arm feature
(pose and speed) along both and their per-feature change; never the other
persona or the hidden limits. The judge sees only the two personas' labels, the
question asker only the utterance.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.benchmarks.ambiguous_pairs import Task, load_pair
from uncertain_feedback.data_collection.dataset_auto_correction.captioning import (
    draft_lines,
)
from uncertain_feedback.llm.openai_model import OpenAIModel
from uncertain_feedback.planners.mpc.arm_features import (
    FEATURE_NAMES,
    SPEED_FEATURE_NAMES,
    arm_aa_from_state,
    arm_feature_series,
    arm_motion_series,
)
from uncertain_feedback.utils.plot import ArmVisualizer

# Frames between the feature samples the labeler reads (0.25 s).
SAMPLE_EVERY = 5

# A signed feature whose name gives no direction; the labeler otherwise guesses.
SIGNS = (
    "shoulder_internal_external_rotation: higher = upper arm turned inward "
    "(hand toward the body), lower = turned outward."
)

SCENE_PROMPT = (
    "You are role-playing a care recipient whose left arm a caregiver robot is "
    "moving. A moment ago you stopped the robot because something about how it "
    "was moving your arm bothered you. The image shows you from three angles: "
    "your arm in orange is where it is now, the green dashed path is where the "
    "robot was going to take it, and the blue arm (light to dark over time) is "
    "how you want it moved instead. The table below gives every feature of your "
    "arm along the robot's plan and along the motion you want, every quarter "
    "second, and how much the motion you want differs from the plan; speeds are "
    "averaged over the last quarter second.\n\n"
)

LABEL_PROMPT = SCENE_PROMPT + (
    "First decide the one most important way the motion you want differs from "
    "the robot's plan. Then give {n} different ways you could tell the robot "
    "that one thing, one per line and nothing else, no numbering, bullets or "
    "quotes. Each is one short casual motion instruction: which part of your arm "
    "to move which way, or to move it slowly or quickly. The lines can name "
    "different parts of your arm or be more or less specific, but every line "
    "must ask for that same change. Do not compare with the plan and do not say "
    "when something should happen. No joint names or numbers, no please."
    "\n\n{table}"
)

QUESTION_PROMPT = (
    "A care recipient stopped a caregiver robot that was moving their left arm "
    'and said: "{utterance}". Ask them one short question whose answer would '
    "best tell you how they want their arm moved. Reply with the question only."
)

ANSWER_PROMPT = SCENE_PROMPT + (
    'You told the robot "{utterance}" and it asked you: "{question}". Answer in '
    "one short casual sentence about how your arm should move. No joint names "
    "or numbers, no please.\n\n{table}"
)

# Lines about pace; most personas add one whatever their limit, so a shared
# utterance prefers any other match.
_PACE = re.compile(r"slow|fast|quick|speed|pace|gentl|hurr", re.IGNORECASE)

JUDGE_PROMPT = (
    "Two care recipients each described to a caregiver robot how they want their "
    "arm moved.\n\nPerson A:\n{a}\n\nPerson B:\n{b}\n\n"
    "List every pair of lines, one from A and one from B, that ask the robot for "
    "the same change: the same part of the arm moved the same way, or the same "
    "change in speed (any two lines asking for slower movement match, as do any "
    "two asking for faster). Lines about the same part moving opposite ways, or "
    "about different parts, do not match. Answer with JSON only: "
    '{{"matches": [[<A line number>, <B line number>], ...], '
    '"reason": "<one sentence>"}}'
)


def _series(task: Task, motion: np.ndarray) -> dict[str, np.ndarray]:
    """Pose features (deg) and 5-step mean speeds (m/s, deg/s) per frame of ``motion``."""
    pose = arm_feature_series(motion, task.human)
    speed = arm_motion_series(motion, task.human)
    out = {name: np.degrees(np.asarray(pose[name])) for name in FEATURE_NAMES}
    for name in SPEED_FEATURE_NAMES:
        raw = np.asarray(speed[name])
        if name.endswith("_rate"):
            raw = np.degrees(raw)
        total = np.concatenate([[0.0], np.cumsum(raw)])
        end = np.arange(1, len(raw) + 1)
        start = np.maximum(end - SAMPLE_EVERY, 0)
        mean = (total[end] - total[start]) / (end - start)
        out[name] = np.concatenate([mean[:1], mean])
    return out


def feature_table(task: Task, plan: np.ndarray, wanted: np.ndarray) -> str:
    """Every feature along the robot's plan and the wanted motion, and the change."""
    n = min(len(plan), len(wanted))
    frames = list(range(0, n, SAMPLE_EVERY))
    plan_s, want_s = _series(task, plan[:n]), _series(task, wanted[:n])
    width = max(len(name) for name in (*FEATURE_NAMES, *SPEED_FEATURE_NAMES)) + 18
    times = " ".join(f"{f * 0.05:6.2f}" for f in frames)
    lines = [SIGNS, "time (s):".ljust(width) + times]
    for name in (*FEATURE_NAMES, *SPEED_FEATURE_NAMES):
        unit = (
            "m/s"
            if name in ("wrist_speed", "elbow_speed")
            else ("deg/s" if name.endswith("_rate") else "deg")
        )
        digits = 3 if unit == "m/s" else 1
        for label, values in (
            ("plan", plan_s[name]),
            ("wanted", want_s[name]),
            ("change", want_s[name] - plan_s[name]),
        ):
            row = " ".join(f"{values[f]:6.{digits}f}" for f in frames)
            lines.append(f"{name} ({unit}) {label}:".ljust(width) + row)
    return "\n".join(lines)


def label_image(pair_dir: Path, task: Task, side: str) -> Path:
    """``label_<side>.png``: the side's correction against the robot's plan only."""
    pair, paths = load_pair(pair_dir)
    plan, wanted = _plan_and_wanted(pair, paths, task, side)
    path = pair_dir / f"label_{side}.png"
    ArmVisualizer(task.human.fk).render_cluster_contrast_overlay(
        path,
        mdm_trajs={0: arm_aa_from_state(wanted, task.human)},
        highlight_label=0,
        current_q=arm_aa_from_state(plan[0], task.human),
        spine3_pos=task.human.spine3_pos,
        spine3_aa=task.human.spine3_aa,
        body_pos=task.human.posture,
        reference_traj=arm_aa_from_state(plan, task.human),
        include_others=False,
        highlight_name="the motion you want",
    )
    return path


def _plan_and_wanted(
    pair: dict[str, Any], paths: dict[str, np.ndarray], task: Task, side: str
) -> tuple[np.ndarray, np.ndarray]:
    """The robot's plan from the feedback pose and the side's representative."""
    feedback = pair["feedback_frame"]
    window = task.cfg.simulated_user.nominal_steps
    plan = paths["reference"][feedback : feedback + window + 1]
    return plan, paths[f"correction_{side}_{pair['representative'][side]}"]


def label_pair(
    pair_dir: Path, task: Task, labeler: OpenAIModel, judge: OpenAIModel, n_labels: int
) -> dict[str, Any]:
    """Label both personas' corrections, match their labels; writes ``labels.json``."""
    pair, paths = load_pair(pair_dir)
    labels = {}
    for side in "ab":
        plan, wanted = _plan_and_wanted(pair, paths, task, side)
        prompt = LABEL_PROMPT.format(
            n=n_labels, table=feature_table(task, plan, wanted)
        )
        image = label_image(pair_dir, task, side)
        labels[side] = draft_lines(
            labeler.get_full_output(prompt, image_input=[str(image)]), n_labels
        )
    numbered = {
        side: "\n".join(f"{i + 1}. {line}" for i, line in enumerate(labels[side]))
        for side in "ab"
    }
    reply = judge.get_full_output(JUDGE_PROMPT.format(**numbered))
    verdict = json.loads(reply[reply.index("{") : reply.rindex("}") + 1])
    result = {"labels": labels, "judge": verdict}
    (pair_dir / "labels.json").write_text(json.dumps(result, indent=1))
    return result


def shared_utterance(labels: dict[str, Any]) -> str | None:
    """What both personas say: of the judge's matches, the one earliest in both
    lists (by summed line number, then A's), preferring any match that is not
    about pace; in A's words. ``None`` when nothing matched."""
    matches = sorted((int(i), int(j)) for i, j in labels["judge"]["matches"])
    if not matches:
        return None
    a = labels["labels"]["a"]
    i, _ = min(
        matches, key=lambda m: (bool(_PACE.search(a[m[0] - 1])), m[0] + m[1], m[0])
    )
    return str(a[i - 1])


def ask_question(asker: OpenAIModel, utterance: str) -> str:
    """The robot's one clarifying question about ``utterance``."""
    return asker.get_full_output(QUESTION_PROMPT.format(utterance=utterance)).strip()


def answer_question(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    pair_dir: Path,
    task: Task,
    side: str,
    answerer: OpenAIModel,
    utterance: str,
    question: str,
) -> str:
    """The side's persona answering ``question`` from its own correction."""
    pair, paths = load_pair(pair_dir)
    plan, wanted = _plan_and_wanted(pair, paths, task, side)
    prompt = ANSWER_PROMPT.format(
        utterance=utterance, question=question, table=feature_table(task, plan, wanted)
    )
    image = pair_dir / f"label_{side}.png"
    if not image.exists():
        label_image(pair_dir, task, side)
    return answerer.get_full_output(prompt, image_input=[str(image)]).strip()
