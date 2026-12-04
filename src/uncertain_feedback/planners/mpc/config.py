"""YAML configuration for MPC controller settings.

Planner capabilities are selected by the presence of top-level sections, one
per :class:`~uncertain_feedback.planners.mpc.mpc.ArmMPC` module slot:

* ``cartesian:`` — the Cartesian goal space (targets + reach threshold).
* ``feedback:`` — the MDM feedback method, with an optional nested ``uq:``.
* ``constraints:`` — named feasibility constraints (e.g. ``robot_ik:``).
* ``robot_actions:`` — switch the action space to robot joint deltas.

The parsed section dataclasses are passed straight into ``ArmMPC``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from uncertain_feedback.consts import MDM_START_POSE_PATH
from uncertain_feedback.motion_generators.steering import SteeringConfig
from uncertain_feedback.planners.mpc.action_spaces import RobotActionsConfig
from uncertain_feedback.planners.mpc.arm_features import FEATURE_NAMES
from uncertain_feedback.planners.mpc.constraints import CONSTRAINT_BUILDERS
from uncertain_feedback.planners.mpc.costs import available_cost_names
from uncertain_feedback.planners.mpc.feedback import FeedbackConfig
from uncertain_feedback.planners.mpc.goal_spaces import (
    BoxRegion,
    CartesianConfig,
    DisplacementRegion,
    FeatureRegion,
    ForearmBoxRegion,
    GoalRegion,
    GoalStallConfig,
    SphereRegion,
)
from uncertain_feedback.simulated_users.base import HiddenBound
from uncertain_feedback.uncertainty.uq_selector import UqConfig

# Relative ``base:`` paths resolve here, matching how configs name pose files.
_REPO_ROOT = Path(__file__).resolve().parents[4]

# Keys of the retired name-based planner schema; present only to fail loudly
# so a stale config cannot silently load with different capabilities (e.g. a
# gated real-robot config running unconstrained).
_LEGACY_KEYS = {
    "planner": "select modules with the cartesian:/feedback:/constraints:/"
    "robot_actions: sections",
    "goal_threshold": "removed with the joint-space goal queue",
    "advance_threshold": "removed with the joint-space goal queue",
    "max_playback_delta": "moved to feedback.max_playback_delta",
    "trajectory_fraction": "moved to feedback.trajectory_fraction",
    "mdm_frames": "moved to feedback.frames",
    "text_time": "moved to feedback.text_time",
    "uq": "moved under feedback.uq",
    "max_grasp_ik_residual": "moved to constraints.robot_ik.max_residual",
    "playback_stall_steps": "moved to constraints.robot_ik.playback_stall_steps",
    "max_robot_joint_delta": "moved to robot_actions.max_joint_delta",
    "robot_joint_delta_std": "moved to robot_actions.joint_delta_std",
    "robot_infeasibility_weight": "moved to robot_actions.infeasibility_weight",
    "max_grasp_residual": "moved to robot_actions.max_grasp_residual",
    "grasp_residual_frames": "moved to constraints.robot_ik / robot_actions",
}


@dataclass(frozen=True)
class TransferConfig:
    """Held-out goals + trigger settings for the simulated-user transfer experiment."""

    goals: list[list[float]] = field(default_factory=list)
    trigger_threshold: float = 0.02


@dataclass(frozen=True)
class CorrectionConfig:
    """Repeated within-trajectory feedback trigger settings.

    ``history_cut`` is how many steps before a complaint the feedback is taken
    to be given: the motion up to there counts as accepted, the rest is
    discarded. A fixed count, so nothing about the person's limits is read.
    """

    trigger_threshold: float = 0.02
    history_cut: int = 10


@dataclass(frozen=True)
class SimulatedUserConfig:
    """Automated simulated-user episode settings (verbalizer + re-trigger loop)."""

    verbalizer: str = "everyday"
    seed: int = 0
    max_rounds: int = 3
    magnitudes: tuple[float, ...] = (0.5, 0.75, 1.0, 1.25, 1.5)
    nominal_steps: int = 20
    # Candidate-selection model: cost_to_go | oracle_progress | intent_aligned | progress
    # | random | robot_top (no user choice: the first candidate at magnitude 1).
    chooser: str = "cost_to_go"


@dataclass(frozen=True)
class PersonaGoals:
    """Per-persona override of the correction goal and transfer goals.

    Each restricted persona needs goals tuned to its own restriction so the
    default plan visually requires a correction (a frozen-shoulder user needs
    high goals it cannot reach compliantly; a flexor-synergy user needs
    high-but-reachable goals that force a straight-vs-bent elbow contrast).
    """

    cartesian: list[list[float]] = field(default_factory=list)
    transfer: list[list[float]] = field(default_factory=list)


@dataclass(frozen=True)
class LlmCostConfig:
    """Which cost-generation backend runs, with what model and artifacts."""

    enabled: bool = False
    model: str | None = None
    strict: bool = False
    artifact_dir: Path = Path("llm_cost_artifacts")
    use_images: bool = True
    # Which cost generator to use: "llm" (single-turn, default), "turns"
    # (multi-turn conversation), or "agent" (delegate to the codex CLI).
    backend: str = "llm"
    max_turns: int = 6  # used by the "turns" backend
    # The coding-agent command (codex or claude) for the "agent" backend and the
    # combiner. --skip-git-repo-check is required because the per-generation
    # artifact run dir is not a git repo. AgentCostGenerator wraps this command in
    # a fail-closed sandbox, so an inner danger-full-access flag does not expose
    # the repository or simulator oracle.
    agent_cmd: str = "codex exec --skip-git-repo-check"
    reasoning_effort: str | None = None
    # Planner penalty per unit (rad, rad/s, m/s) a rollout's worst step goes
    # past a learned limit: high, so a limit acts as a wall rather than a taste.
    limit_weight: float = 1000.0
    # Planner penalty per rad of path excess averaged over a rollout: small, so
    # an arm a chosen correction left past a limit returns inside as it goes on.
    pullback_weight: float = 10.0
    # "hard" charges the two weights above; "soft" charges a unit-weight mean
    # squared excess instead (the form steering uses), so a limit only bends the plan.
    enforcement: str = "hard"


COST_BACKENDS = {"llm", "turns", "agent", "direct"}
LIMIT_ENFORCEMENTS = {"hard", "soft"}


@dataclass(frozen=True)
class MpcRunConfig:
    """Everything one MPC run needs: module sections, solver sizes, sub-configs."""

    steps: int
    horizon: int
    n_mpc_samples: int
    max_angle_delta: float
    # Whole-body HML263 start pose; defaults to consts.MDM_START_POSE_PATH when
    # the YAML omits `pose:`.  Set `pose: null` for configs that supply the arm
    # directly via `arm:` and need no HML pose at all.
    pose: Path | None
    # Optional (3, 3) [shoulder, elbow, wrist] axis-angle override for the
    # initial left-arm pose (same semantics as the --arm CLI flag, which wins).
    arm: list[list[float]] | None
    costs: dict[str, dict[str, Any]]
    llm_cost: LlmCostConfig
    # ArmMPC module sections; each is enabled by its section's presence.
    cartesian: CartesianConfig | None = None
    feedback: FeedbackConfig | None = None
    constraints: dict[str, Any] = field(default_factory=dict)
    robot_actions: RobotActionsConfig | None = None
    preference_learning: bool = True
    preference_alpha: float = 0.5
    preference_window: int = 50
    motion_generator: str = "mdm"
    env: str = "kinematic"
    # Keyword arguments forwarded to the env constructor via make_env
    # (e.g. sim_mannequin's robot_base_offset / robot_max_joint_delta).
    env_params: dict[str, Any] = field(default_factory=dict)
    transfer: TransferConfig = TransferConfig()
    corrections: CorrectionConfig = CorrectionConfig()
    simulated_user: SimulatedUserConfig = SimulatedUserConfig()
    # Simulated-user persona name (see simulated_users.PERSONAS); every run
    # loads this user alongside the pose.
    user: str = "unrestricted"
    # Optional per-persona goal overrides for the transfer experiment, keyed by
    # persona name. When the active persona is present, its goals replace the
    # top-level cartesian/transfer goals (see PersonaGoals).
    persona_goals: dict[str, PersonaGoals] = field(default_factory=dict)
    # Seed for planner-local MPC action sampling.
    seed: int = 0
    # MPPI averaging instead of the argmin sample (see ArmMPC); None = argmin.
    mppi_temperature: float | None = None


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a mapping.")
    return value


def _positive_int(value: Any, name: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive integer.") from exc
    if parsed <= 0:
        raise ValueError(f"{name} must be positive.")
    return parsed


def _nonnegative_int(value: Any, name: str) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a nonnegative integer.") from exc
    if parsed < 0:
        raise ValueError(f"{name} must be nonnegative.")
    return parsed


def _float(value: Any, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number.") from exc


def _bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "yes", "on", "1"}:
            return True
        if normalized in {"false", "no", "off", "0"}:
            return False
    raise ValueError(f"{name} must be a boolean.")


def _optional_path(value: Any, name: str) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a path string.")
    return Path(value)


def _optional_str(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string or null.")
    return value


def _cost_backend(value: Any) -> str:
    backend = value if value is not None else "llm"
    if backend not in COST_BACKENDS:
        raise ValueError(
            f"llm_cost.backend must be one of {sorted(COST_BACKENDS)}, got {value!r}."
        )
    return backend


def _enforcement(value: Any) -> str:
    if value not in LIMIT_ENFORCEMENTS:
        raise ValueError(
            f"llm_cost.enforcement must be one of {sorted(LIMIT_ENFORCEMENTS)}, "
            f"got {value!r}."
        )
    return value


def _goal_list(value: Any, name: str) -> list[list[float]]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list.")
    goals: list[list[float]] = []
    for idx, goal in enumerate(value):
        if not isinstance(goal, list) or len(goal) != 3:
            raise ValueError(f"{name}[{idx}] must be a 3-number list.")
        goals.append([_float(v, f"{name}[{idx}]") for v in goal])
    return goals


def _point(value: Any, name: str) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{name} must be a 3-number list.")
    x, y, z = (_float(v, name) for v in value)
    return (x, y, z)


def _parse_goal_region(value: Any, name: str) -> list[float] | GoalRegion:
    if isinstance(value, list):
        return list(_point(value, name))
    region = _mapping(value, name)
    if len(region) != 1 or next(iter(region)) not in (
        "box",
        "forearm_box",
        "sphere",
        "features",
        "displacement",
    ):
        raise ValueError(
            f"{name} must be a 3-number list or a mapping with exactly one of "
            "'box', 'forearm_box', 'sphere', 'features', 'displacement'."
        )
    kind, params = next(iter(region.items()))
    if kind == "displacement":
        params = _mapping(params, f"{name}.displacement")
        joint = params.get("joint")
        if not isinstance(joint, str):
            raise ValueError(f"{name}.displacement.joint must be a string.")
        return DisplacementRegion(
            joint=joint,
            min_distance=_float(
                params.get("min_distance"), f"{name}.displacement.min_distance"
            ),
        )
    if kind in ("box", "forearm_box"):
        params = _mapping(params, f"{name}.{kind}")
        low = _point(params.get("low"), f"{name}.{kind}.low")
        high = _point(params.get("high"), f"{name}.{kind}.high")
        if any(lo >= hi for lo, hi in zip(low, high)):
            raise ValueError(f"{name}.{kind}.low must be below high on every axis.")
        if kind == "box":
            return BoxRegion(low=low, high=high)
        wrist: BoxRegion | None = None
        if "wrist" in params:
            wrist_region = _parse_goal_region(
                {"box": params["wrist"]}, f"{name}.forearm_box.wrist"
            )
            assert isinstance(wrist_region, BoxRegion)
            wrist = wrist_region
        elbow: BoxRegion | None = None
        if "elbow" in params:
            elbow_region = _parse_goal_region(
                {"box": params["elbow"]}, f"{name}.forearm_box.elbow"
            )
            assert isinstance(elbow_region, BoxRegion)
            elbow = elbow_region
        return ForearmBoxRegion(low=low, high=high, wrist=wrist, elbow=elbow)
    if kind == "sphere":
        params = _mapping(params, f"{name}.sphere")
        radius = _float(params.get("radius"), f"{name}.sphere.radius")
        if radius <= 0.0:
            raise ValueError(f"{name}.sphere.radius must be positive.")
        return SphereRegion(
            center=_point(params.get("center"), f"{name}.sphere.center"), radius=radius
        )
    bounds: dict[str, tuple[float | None, float | None]] = {}
    for feature, limits in _mapping(params, f"{name}.features").items():
        if feature not in FEATURE_NAMES:
            raise ValueError(
                f"{name}.features keys must be in {list(FEATURE_NAMES)}; got {feature!r}."
            )
        if not isinstance(limits, list) or len(limits) != 2:
            raise ValueError(f"{name}.features.{feature} must be a [low, high] list.")
        limit_name = f"{name}.features.{feature}"
        lower = None if limits[0] is None else _float(limits[0], limit_name)
        upper = None if limits[1] is None else _float(limits[1], limit_name)
        if lower is None and upper is None:
            raise ValueError(f"{limit_name} needs at least one bound.")
        bounds[feature] = (lower, upper)
    if not bounds:
        raise ValueError(f"{name}.features must be non-empty.")
    return FeatureRegion(bounds=bounds)


def _str_list(value: Any, name: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"{name} must be a list of strings.")
    out: list[str] = []
    for idx, item in enumerate(value):
        if not isinstance(item, str):
            raise ValueError(f"{name}[{idx}] must be a string.")
        out.append(item)
    return out


def _parse_steering_bound(data: dict[str, Any]) -> HiddenBound:
    """Parse one ``feedback.uq.steering.bounds`` entry into a hidden bound."""
    return HiddenBound(
        feature=str(data["feature"]),
        bound_type=str(data["bound_type"]),
        low=None if data.get("low") is None else _float(data["low"], "steering.low"),
        high=(
            None if data.get("high") is None else _float(data["high"], "steering.high")
        ),
    )


def _parse_steering(data: dict[str, Any]) -> SteeringConfig:
    steps = data.get("resample_steps")
    bounds = data.get("bounds") or ()
    return SteeringConfig(
        mode=str(data.get("mode", SteeringConfig.mode)),
        resample_steps=(
            SteeringConfig.resample_steps
            if steps is None
            else tuple(
                _nonnegative_int(step, "feedback.uq.steering.resample_steps")
                for step in steps
            )
        ),
        temperature=_float(
            data.get("temperature", 0.5), "feedback.uq.steering.temperature"
        ),
        guide_from=_nonnegative_int(
            data.get("guide_from", 10), "feedback.uq.steering.guide_from"
        ),
        guidance_weight=_float(
            data.get("guidance_weight", 1e5), "feedback.uq.steering.guidance_weight"
        ),
        speed_guidance_weight=_float(
            data.get("speed_guidance_weight", 1e4),
            "feedback.uq.steering.speed_guidance_weight",
        ),
        bounds=tuple(_parse_steering_bound(bound) for bound in bounds),
    )


def _parse_uq(data: dict[str, Any]) -> UqConfig:
    return UqConfig(
        diffusion_samples=_positive_int(
            data.get("diffusion_samples", 128), "feedback.uq.diffusion_samples"
        ),
        n_clusters=_positive_int(data.get("n_clusters", 3), "feedback.uq.n_clusters"),
        clusterer=str(data.get("clusterer", "agglo_end_pose")),
        auto_cluster=(
            None if data.get("auto_cluster") is None else int(data["auto_cluster"])
        ),
        scale=_float(data.get("scale", 1.0), "feedback.uq.scale"),
        user_cluster=_bool(data.get("user_cluster", False), "feedback.uq.user_cluster"),
        steering=_parse_steering(
            _mapping(data.get("steering", {}), "feedback.uq.steering")
        ),
    )


def _parse_feedback(data: dict[str, Any]) -> FeedbackConfig:
    return FeedbackConfig(
        max_playback_delta=_float(
            data.get("max_playback_delta", 0.05), "feedback.max_playback_delta"
        ),
        trajectory_fraction=_float(
            data.get("trajectory_fraction", 1.0), "feedback.trajectory_fraction"
        ),
        frames=(
            None
            if data.get("frames") is None
            else _positive_int(data["frames"], "feedback.frames")
        ),
        text_time=int(data.get("text_time", 0)),
        anchor_correction=_bool(
            data.get("anchor_correction", True), "feedback.anchor_correction"
        ),
        uq=(_parse_uq(_mapping(data["uq"], "feedback.uq")) if "uq" in data else None),
    )


def _parse_stall(data: dict[str, Any]) -> GoalStallConfig:
    return GoalStallConfig(
        window=_positive_int(
            data.get("window", GoalStallConfig.window), "cartesian.stall.window"
        ),
        min_gain=_float(
            data.get("min_gain", GoalStallConfig.min_gain), "cartesian.stall.min_gain"
        ),
        max_travel=_float(
            data.get("max_travel", GoalStallConfig.max_travel),
            "cartesian.stall.max_travel",
        ),
    )


def _parse_constraints(data: dict[str, Any]) -> dict[str, Any]:
    constraints: dict[str, Any] = {}
    for name, params in data.items():
        if name not in CONSTRAINT_BUILDERS:
            raise ValueError(
                f"Unknown constraint '{name}'; choose from "
                f"{sorted(CONSTRAINT_BUILDERS)}."
            )
        cfg_cls = CONSTRAINT_BUILDERS[name][0]
        params_map = _mapping(params, f"constraints.{name}")
        valid = {f.name for f in fields(cfg_cls)}
        unknown = set(params_map) - valid
        if unknown:
            raise ValueError(f"Unknown constraints.{name} keys: {sorted(unknown)}.")
        constraints[name] = cfg_cls(**params_map)
    return constraints


def _parse_robot_actions(data: dict[str, Any]) -> RobotActionsConfig:
    return RobotActionsConfig(
        max_joint_delta=_float(
            data.get("max_joint_delta", 0.005), "robot_actions.max_joint_delta"
        ),
        joint_delta_std=(
            None
            if data.get("joint_delta_std") is None
            else _float(data["joint_delta_std"], "robot_actions.joint_delta_std")
        ),
        infeasibility_weight=_float(
            data.get("infeasibility_weight", 1.0),
            "robot_actions.infeasibility_weight",
        ),
        max_grasp_residual=_float(
            data.get("max_grasp_residual", 0.02), "robot_actions.max_grasp_residual"
        ),
        grasp_residual_frames=_positive_int(
            data.get("grasp_residual_frames", 3),
            "robot_actions.grasp_residual_frames",
        ),
    )


def _read_config_data(path: Path, including: tuple[Path, ...] = ()) -> dict[str, Any]:
    """Read a config's YAML mapping, with its ``base:`` files merged underneath.

    ``base`` is a path or list of paths (relative ones resolved against the repo
    root, like ``pose``). Merging is per top-level section: later bases replace
    earlier ones, and the file's own sections replace every base's.
    """
    path = path.resolve()
    if path in including:
        raise ValueError(f"Config base cycle through {path}.")
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    data = dict(_mapping(raw, f"MPC config {path}"))
    bases = data.pop("base", [])
    if isinstance(bases, str):
        bases = [bases]
    if not isinstance(bases, list) or not all(isinstance(b, str) for b in bases):
        raise ValueError(f"{path}: base must be a path or a list of paths.")
    merged: dict[str, Any] = {}
    for base in bases:
        base_path = Path(base)
        if not base_path.is_absolute():
            base_path = _REPO_ROOT / base_path
        merged.update(_read_config_data(base_path, (*including, path)))
    merged.update(data)
    return merged


def load_mpc_config(path: Path) -> MpcRunConfig:
    """Load required MPC controller settings from YAML (see ``_read_config_data``)."""
    data = _read_config_data(Path(path))

    for key in sorted(_LEGACY_KEYS.keys() & data.keys()):
        raise ValueError(f"'{key}' is retired: {_LEGACY_KEYS[key]}.")

    from uncertain_feedback.motion_generators import (  # pylint: disable=import-outside-toplevel
        MOTION_GENERATOR_BUILDERS,
    )

    motion_generator = str(data.get("motion_generator", "mdm"))
    if motion_generator not in MOTION_GENERATOR_BUILDERS:
        raise ValueError(
            "motion_generator must be one of "
            f"{sorted(MOTION_GENERATOR_BUILDERS)}; got {motion_generator!r}."
        )

    from uncertain_feedback.envs import (  # pylint: disable=import-outside-toplevel
        ENV_BUILDERS,
    )

    env = str(data.get("env", "kinematic"))
    if env not in ENV_BUILDERS:
        raise ValueError(f"env must be one of {sorted(ENV_BUILDERS)}; got {env!r}.")
    env_params = _mapping(data.get("env_params"), "env_params")

    cost_data = _mapping(data.get("costs"), "costs")
    llm_cost_data = _mapping(data.get("llm_cost"), "llm_cost")

    cartesian: CartesianConfig | None = None
    if "cartesian" in data:
        cartesian_data = _mapping(data["cartesian"], "cartesian")
        goals_data = cartesian_data.get("goals", [])
        if not isinstance(goals_data, list):
            raise ValueError("cartesian.goals must be a list.")
        goals = [
            _parse_goal_region(goal, f"cartesian.goals[{idx}]")
            for idx, goal in enumerate(goals_data)
        ]
        if not goals:
            raise ValueError("cartesian.goals must be non-empty.")
        stall_data = cartesian_data.get("stall")
        cartesian = CartesianConfig(
            goals=goals,
            threshold=_float(
                cartesian_data.get("threshold", 0.01), "cartesian.threshold"
            ),
            stall=(
                None
                if stall_data is None
                else _parse_stall(_mapping(stall_data, "cartesian.stall"))
            ),
        )

    feedback: FeedbackConfig | None = None
    if "feedback" in data:
        feedback = _parse_feedback(_mapping(data["feedback"], "feedback"))

    constraints = _parse_constraints(_mapping(data.get("constraints"), "constraints"))

    robot_actions: RobotActionsConfig | None = None
    if "robot_actions" in data:
        robot_actions = _parse_robot_actions(
            _mapping(data["robot_actions"], "robot_actions")
        )

    if constraints and robot_actions is not None:
        raise ValueError(
            "constraints and robot_actions are mutually exclusive; robot "
            "rollouts are feasible by construction."
        )

    arm_data = data.get("arm")
    arm: list[list[float]] | None = None
    if arm_data is not None:
        arm = _goal_list(arm_data, "arm")
        if len(arm) != 3:
            raise ValueError(
                "arm must be a 3x3 list of [shoulder, elbow, wrist] axis-angles."
            )
    transfer_data = _mapping(data.get("transfer"), "transfer")
    corrections_data = _mapping(data.get("corrections"), "corrections")
    transfer_goals = _goal_list(transfer_data.get("goals", []), "transfer.goals")

    persona_goals: dict[str, PersonaGoals] = {}
    for persona, goals in _mapping(data.get("persona_goals"), "persona_goals").items():
        goals_map = _mapping(goals, f"persona_goals.{persona}")
        persona_goals[persona] = PersonaGoals(
            cartesian=_goal_list(
                goals_map.get("cartesian", []), f"persona_goals.{persona}.cartesian"
            ),
            transfer=_goal_list(
                goals_map.get("transfer", []), f"persona_goals.{persona}.transfer"
            ),
        )

    costs: dict[str, dict[str, Any]] = {}
    cost_names = available_cost_names()
    for name, params in cost_data.items():
        if name not in cost_names:
            raise ValueError(f"Unknown MPC cost '{name}'.")
        params_map = _mapping(params, f"costs.{name}")
        costs[name] = dict(params_map)

    trigger_threshold = _float(
        corrections_data.get(
            "trigger_threshold", transfer_data.get("trigger_threshold", 0.02)
        ),
        "corrections.trigger_threshold",
    )
    if trigger_threshold < 0.0:
        raise ValueError("corrections.trigger_threshold must be nonnegative.")

    simulated_user_data = _mapping(data.get("simulated_user"), "simulated_user")
    default_sim_user = SimulatedUserConfig()
    magnitudes_value = simulated_user_data.get(
        "magnitudes", list(default_sim_user.magnitudes)
    )
    if not isinstance(magnitudes_value, list) or not magnitudes_value:
        raise ValueError("simulated_user.magnitudes must be a non-empty list.")
    chooser_value = str(simulated_user_data.get("chooser", default_sim_user.chooser))
    if chooser_value not in (
        "oracle_progress",
        "intent_aligned",
        "progress",
        "random",
        "robot_top",
        "cost_to_go",
    ):
        raise ValueError(
            "simulated_user.chooser must be oracle_progress, intent_aligned, "
            "progress, random, robot_top, or cost_to_go."
        )
    simulated_user = SimulatedUserConfig(
        verbalizer=str(
            simulated_user_data.get("verbalizer", default_sim_user.verbalizer)
        ),
        seed=_nonnegative_int(
            simulated_user_data.get("seed", default_sim_user.seed),
            "simulated_user.seed",
        ),
        max_rounds=_positive_int(
            simulated_user_data.get("max_rounds", default_sim_user.max_rounds),
            "simulated_user.max_rounds",
        ),
        magnitudes=tuple(
            _float(value, f"simulated_user.magnitudes[{idx}]")
            for idx, value in enumerate(magnitudes_value)
        ),
        nominal_steps=_positive_int(
            simulated_user_data.get("nominal_steps", default_sim_user.nominal_steps),
            "simulated_user.nominal_steps",
        ),
        chooser=chooser_value,
    )

    if "codex_cmd" in llm_cost_data:
        raise ValueError("llm_cost.codex_cmd is now llm_cost.agent_cmd.")
    return MpcRunConfig(
        steps=_positive_int(data.get("steps"), "steps"),
        horizon=_positive_int(data.get("horizon"), "horizon"),
        n_mpc_samples=_positive_int(data.get("n_mpc_samples"), "n_mpc_samples"),
        max_angle_delta=_float(data.get("max_angle_delta"), "max_angle_delta"),
        pose=_optional_path(data.get("pose", str(MDM_START_POSE_PATH)), "pose"),
        arm=arm,
        cartesian=cartesian,
        feedback=feedback,
        constraints=constraints,
        robot_actions=robot_actions,
        costs=costs,
        llm_cost=LlmCostConfig(
            enabled=_bool(llm_cost_data.get("enabled", False), "llm_cost.enabled"),
            model=_optional_str(llm_cost_data.get("model"), "llm_cost.model"),
            strict=_bool(llm_cost_data.get("strict", False), "llm_cost.strict"),
            artifact_dir=Path(
                _optional_str(
                    llm_cost_data.get("artifact_dir", "llm_cost_artifacts"),
                    "llm_cost.artifact_dir",
                )
                or "llm_cost_artifacts"
            ),
            use_images=_bool(
                llm_cost_data.get("use_images", True), "llm_cost.use_images"
            ),
            backend=_cost_backend(llm_cost_data.get("backend", "llm")),
            max_turns=_positive_int(
                llm_cost_data.get("max_turns", 6), "llm_cost.max_turns"
            ),
            agent_cmd=(
                _optional_str(
                    llm_cost_data.get("agent_cmd", "codex exec"), "llm_cost.agent_cmd"
                )
                or "codex exec"
            ),
            limit_weight=_float(
                llm_cost_data.get("limit_weight", 1000.0), "llm_cost.limit_weight"
            ),
            pullback_weight=_float(
                llm_cost_data.get("pullback_weight", 10.0),
                "llm_cost.pullback_weight",
            ),
            enforcement=_enforcement(llm_cost_data.get("enforcement", "hard")),
        ),
        seed=_nonnegative_int(data.get("seed", 0), "seed"),
        mppi_temperature=(
            None
            if data.get("mppi_temperature") is None
            else _float(data["mppi_temperature"], "mppi_temperature")
        ),
        preference_learning=_bool(
            data.get("preference_learning", True), "preference_learning"
        ),
        preference_alpha=_float(data.get("preference_alpha", 0.5), "preference_alpha"),
        preference_window=_positive_int(
            data.get("preference_window", 50), "preference_window"
        ),
        motion_generator=motion_generator,
        env=env,
        env_params=env_params,
        user=str(data.get("user", "unrestricted")),
        persona_goals=persona_goals,
        transfer=TransferConfig(
            goals=transfer_goals,
            trigger_threshold=trigger_threshold,
        ),
        corrections=CorrectionConfig(
            trigger_threshold=trigger_threshold,
            history_cut=_nonnegative_int(
                corrections_data.get("history_cut", 10), "corrections.history_cut"
            ),
        ),
        simulated_user=simulated_user,
    )


def cfg_with_goal(cfg: MpcRunConfig, goal: np.ndarray | GoalRegion) -> MpcRunConfig:
    """The run config with its Cartesian goal queue replaced by ``goal``."""
    assert cfg.cartesian is not None
    return replace(cfg, cartesian=replace(cfg.cartesian, goals=[goal]))
