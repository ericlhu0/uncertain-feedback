"""Clinically motivated simulated-user personas.

Each persona encodes a documented movement restriction as hidden bounds over the
shared joint features (radians; degree equivalents in the descriptions). The
feature values are the coarse SMPL-space proxies from ``GeneratedCostContext``,
not clinical goniometry, so thresholds are chosen to be behaviorally meaningful
in this model rather than exact clinical norms.
"""

from __future__ import annotations

from uncertain_feedback.simulated_users.base import (
    CoupledBound,
    HiddenBound,
    JointBoxLimit,
    SimulatedUser,
    SpeedLimit,
)

# Anatomical box limits shared by every persona (radians, per axis-angle
# component of the controlled slots). The upper-arm (left_elbow slot) and
# forearm (left_wrist slot) rotations get generous ball/hinge-joint boxes.
# The clavicle-driving left_shoulder slot is currently unrestricted.
DEFAULT_ARM_JOINT_LIMITS = (
    JointBoxLimit(joint="left_elbow", low=(-2.0, -2.0, -2.0), high=(2.0, 2.0, 2.0)),
    JointBoxLimit(joint="left_wrist", low=(-2.2, -2.2, -2.2), high=(2.2, 2.2, 2.2)),
)

UNRESTRICTED = SimulatedUser(
    name="unrestricted",
    description="No movement restrictions.",
    feedback_text="",
    bounds=(),
    joint_limits=DEFAULT_ARM_JOINT_LIMITS,
)

ADHESIVE_CAPSULITIS = SimulatedUser(
    name="adhesive_capsulitis",
    description=(
        "Frozen shoulder (adhesive capsulitis): painful restriction of "
        "glenohumeral elevation in every plane; comfortable elevation "
        "limited to ~72 deg, below the ~90 deg typical of stage-2 "
        "capsulitis."
    ),
    feedback_text="keep my arm down and close to my body",
    bounds=(
        HiddenBound(
            feature="shoulder_elevation",
            bound_type="upper_bound",
            high=1.25,
        ),
    ),
    joint_limits=DEFAULT_ARM_JOINT_LIMITS,
)

ELBOW_CONTRACTURE = SimulatedUser(
    name="elbow_contracture",
    description=(
        "Elbow flexion contracture: the elbow cannot fully extend; a ~30 deg "
        "extension deficit is a common clinically significant contracture."
    ),
    feedback_text="don't straighten my elbow all the way",
    bounds=(
        HiddenBound(
            feature="elbow_flexion",
            bound_type="lower_bound",
            low=0.5,
        ),
    ),
    joint_limits=DEFAULT_ARM_JOINT_LIMITS,
)

PAINFUL_ARC = SimulatedUser(
    name="painful_arc",
    description=(
        "Subacromial painful arc: pain specifically in the ~60-120 deg "
        "elevation range in any plane; comfortable below and above it."
    ),
    feedback_text="lifting my arm partway up hurts",
    bounds=(
        HiddenBound(
            feature="shoulder_elevation",
            bound_type="avoid_band",
            low=1.05,
            high=2.1,
        ),
    ),
    joint_limits=DEFAULT_ARM_JOINT_LIMITS,
)

STROKE_FLEXOR_SYNERGY = SimulatedUser(
    name="stroke_flexor_synergy",
    description=(
        "Post-stroke flexor synergy during unsupported active or active-assisted "
        "movement: shoulder-abduction effort couples with involuntary elbow "
        "flexion. This elevation-based bound is a pose-only proxy for antigravity "
        "effort and does not apply to a fully passive, relaxed arm. Required "
        "elbow flexion rises linearly from 0 at ~66 deg elevation "
        "to ~90 deg bend at ~96 deg elevation."
    ),
    feedback_text="keep my elbow bent, don't straighten it while you lift my arm",
    bounds=(
        CoupledBound(
            feature="elbow_flexion",
            bound_type="lower_bound",
            cond_feature="shoulder_elevation",
            intercept=-3.45,
            slope=3.0,
        ),
    ),
    joint_limits=DEFAULT_ARM_JOINT_LIMITS,
)

OUT_OF_SYNERGY_REACH_PREFERENCE = SimulatedUser(
    name="out_of_synergy_reach_preference",
    description=(
        "Soft rehabilitation preference, not a passive joint limit: the user "
        "wants to practice an upward/outward reach outside the post-stroke "
        "flexor synergy, combining greater shoulder elevation with progressively "
        "more elbow extension. The inverse coupling is a simplified task goal, "
        "not a universal requirement for every elevated-arm activity."
    ),
    feedback_text="as you lift my arm, straighten my elbow more",
    bounds=(
        CoupledBound(
            feature="elbow_flexion",
            bound_type="upper_bound",
            cond_feature="shoulder_elevation",
            intercept=2.4,
            slope=-0.65,
        ),
    ),
    joint_limits=DEFAULT_ARM_JOINT_LIMITS,
)

TRICEPS_LONG_HEAD_CONTRACTURE = SimulatedUser(
    name="triceps_long_head_contracture",
    description=(
        "Shortened long head of the triceps, as may contribute to an elbow "
        "extension contracture in arthrogryposis or after spastic elbow "
        "extension: shoulder elevation and elbow flexion lengthen this "
        "two-joint muscle together, so the maximum comfortable elbow flexion "
        "decreases as the arm is raised."
    ),
    feedback_text="I can't bend my elbow that much while my arm is raised",
    bounds=(
        CoupledBound(
            feature="elbow_flexion",
            bound_type="upper_bound",
            cond_feature="shoulder_elevation",
            intercept=2.6,
            slope=-0.65,
        ),
    ),
    joint_limits=DEFAULT_ARM_JOINT_LIMITS,
)

BICEPS_LONG_HEAD_CONTRACTURE = SimulatedUser(
    name="biceps_long_head_contracture",
    description=(
        "Shortened long head of the biceps: shoulder extension and elbow "
        "extension lengthen this two-joint muscle together, so the minimum "
        "comfortable elbow flexion increases as the upper arm moves behind "
        "the torso."
    ),
    feedback_text="don't straighten my elbow when you move my arm behind me",
    bounds=(
        CoupledBound(
            feature="elbow_flexion",
            bound_type="lower_bound",
            cond_feature="shoulder_flexion_extension",
            intercept=0.2,
            slope=-1.0,
        ),
    ),
    joint_limits=DEFAULT_ARM_JOINT_LIMITS,
)

BRACHIAL_PLEXUS_MECHANOSENSITIVITY = SimulatedUser(
    name="brachial_plexus_mechanosensitivity",
    description=(
        "Symptom-limited neural mechanosensitivity after brachial-plexus or "
        "peripheral-nerve injury: shoulder abduction and elbow extension "
        "increase neural loading together, so progressively more elbow flexion "
        "is required as the arm moves laterally. This is a coarse proxy because "
        "neck, wrist, forearm, and scapular pose also affect neural loading."
    ),
    feedback_text="keep my elbow bent when you move my arm out to the side",
    bounds=(
        CoupledBound(
            feature="elbow_flexion",
            bound_type="lower_bound",
            cond_feature="shoulder_abduction_adduction",
            intercept=-0.3,
            slope=1.0,
        ),
    ),
    joint_limits=DEFAULT_ARM_JOINT_LIMITS,
)

CROSS_BODY_PAIN = SimulatedUser(
    name="cross_body_pain",
    description=(
        "Acromioclavicular joint pain: moving the arm across the chest while "
        "it is elevated compresses the AC joint and hurts (the cross-body "
        "adduction test), and the pain grows the farther across and the "
        "higher the arm is carried; reaching up in front or out to the side, "
        "or carrying the arm across low, is comfortable. Pose-dependent "
        "bound: the tolerable elevation drops linearly as the upper arm "
        "adducts past the midline (~2.2 rad allowed at neutral, ~0 by "
        "~0.5 rad of adduction)."
    ),
    feedback_text="bring my arm up in front of me, don't drag it across my chest",
    bounds=(
        CoupledBound(
            feature="shoulder_elevation",
            bound_type="upper_bound",
            cond_feature="shoulder_abduction_adduction",
            intercept=2.2,
            slope=4.5,
        ),
    ),
    joint_limits=DEFAULT_ARM_JOINT_LIMITS,
)

SPASTIC_ELBOW_FLEXORS = SimulatedUser(
    name="spastic_elbow_flexors",
    description=(
        "Spastic elbow flexors after stroke: the catch depends on how fast the "
        "elbow is straightened (Tardieu scale: R1 at a fast stretch comes "
        "earlier than R2 at a slow one). The dynamic stretch-reflex threshold "
        "falls linearly with stretch velocity, lambda* = lambda - mu * v "
        "(Levin & Feldman 1994, Brain Res 657:23-30), so the fastest extension "
        "that reaches a given elbow angle without a catch is "
        "(flexion - flexion at lambda) / mu. Tonic threshold lambda at ~45 deg "
        "of flexion (0.79 rad; reported 110-159 deg with 180 = straight, "
        "Subramanian, Feldman & Levin 2018, J Neurophysiol 119:5-20), "
        "mu = 0.4 s, and never below 0.14 rad/s (8 deg/s, the slowest stretch "
        "Levin & Feldman applied to hemiparetic elbows). Path is unrestricted: "
        "any elbow angle is fine if reached slowly enough."
    ),
    feedback_text="slow down when you straighten my elbow",
    bounds=(),
    joint_limits=DEFAULT_ARM_JOINT_LIMITS,
    speed_limits=(
        SpeedLimit(
            feature="elbow_flexion_rate",
            direction=-1,
            cap=0.14,
            cond_feature="elbow_flexion",
            cond_start=0.79,
            slope=2.5,
        ),
    ),
)

MOVED_TOO_FAST = SimulatedUser(
    name="moved_too_fast",
    description=(
        "Wants to be moved gently, wherever the arm goes: hand speed capped at "
        "0.25 m/s, the reduced-speed limit ISO 10218-1 sets for a robot moving "
        "next to a person, and elbow speed at 0.125 m/s, the same swing rate "
        "about the shoulder for a joint at half the hand's distance from it."
    ),
    feedback_text="slow down, you're moving my arm too fast",
    bounds=(),
    joint_limits=DEFAULT_ARM_JOINT_LIMITS,
    speed_limits=(
        SpeedLimit(feature="wrist_speed", cap=0.25),
        SpeedLimit(feature="elbow_speed", cap=0.125),
    ),
)


def _combined(
    name: str, description: str, feedback_text: str, *users: SimulatedUser
) -> SimulatedUser:
    """A persona with every one of ``users``' path and speed limits, unchanged."""
    return SimulatedUser(
        name=name,
        description=description,
        feedback_text=feedback_text,
        bounds=tuple(bound for user in users for bound in user.bounds),
        joint_limits=DEFAULT_ARM_JOINT_LIMITS,
        speed_limits=tuple(limit for user in users for limit in user.speed_limits),
    )


# Two restrictions that can plausibly co-occur in one person, each kept
# exactly as its single-condition persona defines it.
COMBINED_COMPONENTS: dict[str, tuple[SimulatedUser, ...]] = {
    "stroke_synergy_spasticity": (STROKE_FLEXOR_SYNERGY, SPASTIC_ELBOW_FLEXORS),
    "stroke_spasticity_stiff_shoulder": (ADHESIVE_CAPSULITIS, SPASTIC_ELBOW_FLEXORS),
    "frozen_shoulder_gentle": (ADHESIVE_CAPSULITIS, MOVED_TOO_FAST),
    "painful_arc_gentle": (PAINFUL_ARC, MOVED_TOO_FAST),
    "ac_arthropathy_gentle": (CROSS_BODY_PAIN, MOVED_TOO_FAST),
    "subacromial_ac_pain": (PAINFUL_ARC, CROSS_BODY_PAIN),
    "frozen_shoulder_ac_pain": (ADHESIVE_CAPSULITIS, CROSS_BODY_PAIN),
}

STROKE_SYNERGY_SPASTICITY = _combined(
    "stroke_synergy_spasticity",
    "Post-stroke arm with two upper motor neuron signs: the flexor synergy of "
    "stroke_flexor_synergy and the velocity-dependent elbow-flexor catch of "
    "spastic_elbow_flexors.",
    "keep my elbow bent as you lift my arm, and straighten it slowly",
    *COMBINED_COMPONENTS["stroke_synergy_spasticity"],
)

STROKE_SPASTICITY_STIFF_SHOULDER = _combined(
    "stroke_spasticity_stiff_shoulder",
    "Post-stroke arm with spastic elbow flexors (spastic_elbow_flexors) and a "
    "painful, stiff shoulder whose elevation is capped as in "
    "adhesive_capsulitis.",
    "keep my arm low, and straighten my elbow slowly",
    *COMBINED_COMPONENTS["stroke_spasticity_stiff_shoulder"],
)

FROZEN_SHOULDER_GENTLE = _combined(
    "frozen_shoulder_gentle",
    "Adhesive capsulitis in its painful freezing phase: elevation capped as in "
    "adhesive_capsulitis, and the user wants to be moved at moved_too_fast's "
    "gentle speeds.",
    "keep my arm down and move it slowly",
    *COMBINED_COMPONENTS["frozen_shoulder_gentle"],
)

PAINFUL_ARC_GENTLE = _combined(
    "painful_arc_gentle",
    "Irritable subacromial pain: the painful arc of painful_arc, and the user "
    "wants to be moved at moved_too_fast's gentle speeds.",
    "lifting my arm partway up hurts, so go slowly",
    *COMBINED_COMPONENTS["painful_arc_gentle"],
)

AC_ARTHROPATHY_GENTLE = _combined(
    "ac_arthropathy_gentle",
    "Acromioclavicular arthropathy in an older adult: raised cross-body "
    "adduction hurts as in cross_body_pain, and the user wants to be moved at "
    "moved_too_fast's gentle speeds.",
    "don't carry my arm up across my chest, and go slowly",
    *COMBINED_COMPONENTS["ac_arthropathy_gentle"],
)

SUBACROMIAL_AC_PAIN = _combined(
    "subacromial_ac_pain",
    "Subacromial pain with acromioclavicular arthropathy: the painful arc of "
    "painful_arc and the raised cross-body pain of cross_body_pain.",
    "lifting my arm partway up hurts, and don't drag it across my chest",
    *COMBINED_COMPONENTS["subacromial_ac_pain"],
)

FROZEN_SHOULDER_AC_PAIN = _combined(
    "frozen_shoulder_ac_pain",
    "Adhesive capsulitis with acromioclavicular arthropathy: elevation capped "
    "as in adhesive_capsulitis, and raised cross-body adduction hurts as in "
    "cross_body_pain.",
    "keep my arm down, and don't bring it up across my chest",
    *COMBINED_COMPONENTS["frozen_shoulder_ac_pain"],
)

PERSONAS: dict[str, SimulatedUser] = {
    user.name: user
    for user in (
        UNRESTRICTED,
        ADHESIVE_CAPSULITIS,
        ELBOW_CONTRACTURE,
        PAINFUL_ARC,
        STROKE_FLEXOR_SYNERGY,
        OUT_OF_SYNERGY_REACH_PREFERENCE,
        TRICEPS_LONG_HEAD_CONTRACTURE,
        BICEPS_LONG_HEAD_CONTRACTURE,
        BRACHIAL_PLEXUS_MECHANOSENSITIVITY,
        CROSS_BODY_PAIN,
        SPASTIC_ELBOW_FLEXORS,
        MOVED_TOO_FAST,
        STROKE_SYNERGY_SPASTICITY,
        STROKE_SPASTICITY_STIFF_SHOULDER,
        FROZEN_SHOULDER_GENTLE,
        PAINFUL_ARC_GENTLE,
        AC_ARTHROPATHY_GENTLE,
        SUBACROMIAL_AC_PAIN,
        FROZEN_SHOULDER_AC_PAIN,
    )
}


def get_persona(name: str) -> SimulatedUser:
    """Return a registered persona by name."""
    try:
        return PERSONAS[name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown persona {name!r}; expected one of {sorted(PERSONAS)}."
        ) from exc
