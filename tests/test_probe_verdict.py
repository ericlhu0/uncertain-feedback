"""The persona's verdict on a probe's correction, on hand-built trajectories."""

from dataclasses import replace
from typing import Any

import numpy as np
import pytest

from evaluation.benchmarks.structs import InteractionTask, MenuProbe
from evaluation.metrics.cost_learning.menu import probe_row
from uncertain_feedback.planners.mpc.goal_spaces import PointRegion
from uncertain_feedback.planners.mpc.human import Human
from uncertain_feedback.planners.mpc.kinematics import Q_ELBOW
from uncertain_feedback.simulated_users import (
    ATTRIBUTED_FEATURES,
    ChoiceResult,
    CorrectionIntent,
    SimulatedUser,
    SpeedLimit,
    Utterance,
    feature_series,
    get_persona,
    judge_request,
    verbalize_joint_resolved,
    verbalize_speed,
)

_HUMAN = Human()
# elbow_flexion = q[Q_ELBOW] + 0.132 here; elbow_contracture needs it >= 0.5.
_Q0 = np.zeros(7)
_Q0[Q_ELBOW] = 0.7


def _intent(
    elbow_flexion: float = 0.0, wrist_offset: tuple[float, ...] = (0.0, 0.0, 0.0)
) -> CorrectionIntent:
    deltas = {name: 0.0 for name in ATTRIBUTED_FEATURES}
    deltas["elbow_flexion"] = elbow_flexion
    return CorrectionIntent(0, deltas, np.asarray(wrist_offset), np.zeros(3))


def _elbow(start: float, end: float, frames: int = 11) -> np.ndarray:
    """A ``(frames, 7)`` motion of the elbow alone, from ``start`` to ``end``."""
    q = np.tile(_Q0, (frames, 1))
    q[:, Q_ELBOW] = np.linspace(start, end, frames)
    return q


def _row(
    user: SimulatedUser,
    correction: np.ndarray,
    utterance: Utterance,
    intent: CorrectionIntent,
    nominal_plan: np.ndarray,
    trigger_speed: SpeedLimit | None = None,
) -> dict[str, Any]:
    task = InteractionTask(
        user.name, "joint_resolved", (PointRegion((0.0, 0.0, 0.0)),), 1, 0
    )
    probe = MenuProbe(
        task=task,
        approach="hand_built",
        user=user,
        human=_HUMAN,
        goal_index=1,
        goal=task.goals[0],
        utterance=utterance,
        q_feedback=nominal_plan[0],
        nominal_plan=nominal_plan,
        candidates={0: correction},
        chosen_label=0,
        learned_terms=0,
        intent=intent,
        history=nominal_plan[:1],
        trigger_speed=trigger_speed,
        choice=ChoiceResult(0, 1.0, {0: True}, {}, False),
        correction_q=correction,
    )
    return probe_row(probe)


@pytest.mark.parametrize(
    ("end", "complaint", "follows", "moved_enough"),
    [
        (0.1, True, True, True),  # straightens past the contracture limit
        (1.2, False, False, True),  # bends instead
        (0.66, False, True, False),  # straightens, but barely
        (0.45, False, True, True),  # straightens and stays inside the limit
    ],
)
def test_path_verdicts(
    end: float, complaint: bool, follows: bool, moved_enough: bool
) -> None:
    """Asked to straighten the elbow, each motion is judged on the three counts."""
    user = get_persona("elbow_contracture")
    intent = _intent(elbow_flexion=0.3)
    utterance = verbalize_joint_resolved(intent)
    assert utterance is not None and utterance.text == "straighten my elbow more"

    correction = _elbow(0.7, end)
    row = _row(user, correction, utterance, intent, _elbow(0.7, 1.0))

    assert row["executed"] and not row["speed_complaint"]
    assert row["complaint"] is complaint
    assert row["follows_request"] is follows is row["follows_request_strict"]
    assert row["moved_enough"] is moved_enough
    assert row["acceptable"] is (not complaint and follows and moved_enough)
    flexion = feature_series(_HUMAN, correction)["elbow_flexion"]
    assert row["peak_violation"] == pytest.approx(max(0.5 - flexion.min(), 0.0))
    assert np.isnan(row["speed_excess"]) and row["speed_unit"] is None


def test_a_grounder_that_moves_nothing_is_not_scored_as_its_nominal_plan() -> None:
    """The one-frame stop pose: nothing ran, so the request was not followed."""
    user = get_persona("elbow_contracture")
    intent = _intent(elbow_flexion=0.3)
    utterance = verbalize_joint_resolved(intent)
    assert utterance is not None

    row = _row(user, _Q0[None], utterance, intent, _elbow(0.7, 1.0))

    assert not row["executed"] and not row["complaint"]
    assert not (row["follows_request"] or row["moved_enough"] or row["acceptable"])


def test_moved_enough_reads_a_named_direction_in_meters() -> None:
    """3 cm of hand motion up is under the 5 cm dead band, though it weighs 9 cm
    in the chooser's coordinates; 11 cm is over it."""
    intent = _intent(wrist_offset=(0.0, -0.1, 0.0))
    utterance = Utterance("move my left arm up", "motion_directive")
    shoulder = 5  # raises the hand, mostly along +y, at this pose

    def lift(angle: float) -> np.ndarray:
        q = np.tile(_Q0, (11, 1))
        q[:, shoulder] += np.linspace(0.0, angle, 11)
        return q

    rises = {}
    for angle in (0.12, 0.5):
        wrist = _HUMAN.wrist_from_q(lift(angle))
        rises[angle] = wrist[1:, 1].mean() - wrist[0, 1]
    assert 0.02 < rises[0.12] < 0.04 and rises[0.5] > 0.08

    small = judge_request(_HUMAN, intent, utterance, lift(0.12))
    large = judge_request(_HUMAN, intent, utterance, lift(0.5))
    assert small.follows and not small.moved_enough
    assert large.follows and large.moved_enough


def test_speed_verdicts() -> None:
    """Asked to straighten the elbow more slowly: the same speed is not following,
    a slower one is, and only a step over the cap counts as excess (rad/s)."""
    limit = SpeedLimit("elbow_flexion_rate", cap=1.0, direction=-1)
    user = replace(get_persona("spastic_elbow_flexors"), speed_limits=(limit,))
    utterance = verbalize_speed(limit)
    nominal = _elbow(1.2, 0.6, frames=7)  # 2 rad/s of extension

    same = _row(user, nominal, utterance, _intent(), nominal, limit)
    slow = _row(user, _elbow(1.2, 0.6, frames=21), utterance, _intent(), nominal, limit)
    still = _row(user, nominal[:1], utterance, _intent(), nominal, limit)

    assert same["speed_complaint"] and same["speed_unit"] == "rad/s"
    assert same["complaint"] and not same["follows_request"]
    assert same["speed_excess"] == pytest.approx(1.0)
    assert not slow["complaint"] and slow["follows_request_strict"]
    assert slow["moved_enough"] and slow["acceptable"] and slow["speed_excess"] == 0.0
    assert not still["executed"] and not still["acceptable"]
    assert np.isnan(still["speed_excess"])
