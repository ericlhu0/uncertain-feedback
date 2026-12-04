"""Ambiguous persona pairs (Experiment 1): one interruption, two different fixes.

A pair is built on one base-planner reference rollout of a care task. Each
persona holds one constraint (:class:`ConstraintSpec`: a constant pose bound, a
linear pose-coupled bound, or a constant speed cap), its threshold placed so
that :func:`first_complaint` fires at the same frame ``t`` for both and every
frame up to the feedback pose ``t - history_cut`` is comfortable to both at
zero tolerance. The two are then indistinguishable from the interruption.

Each persona's oracle (base costs plus its own limit) replans from the feedback
pose under several MPC seeds, continuing the robot's motion there rather than
starting from rest; a correction distinguishes the pair when it is
acceptable to its persona, still reaches the goal comfortably, and is over the
other persona's limit by ``distinguish_rad`` (path) or ``distinguish_speed``
(relative, speed). A pair is kept when each persona has a distinguishing
correction and the two personas' representatives (medoids by end pose) end at
least ``min_gap`` radians apart in some pose feature. Held-out tasks are fresh
starts of every care task, kept as
diagnostic (both oracles succeed, one violates the other persona) or
conservatism-penalizing (a persona's oracle succeeds but planning under both
limits fails or takes ``cost_ratio`` times as many steps, on every check seed);
a held-out plan that stalls stops there and counts as a failure. Oracles charge a persona's limit as the planner charges learned limits
(:class:`GeneratedPythonCost`, hard): the soft ``HiddenCostTerm`` drifts past a
limit by a little, which zero-tolerance acceptability rejects.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from uncertain_feedback.data_collection.dataset_auto_correction.clips import (
    START_FEATURE_RANGES,
    sample_arm_q,
)
from uncertain_feedback.planners.mpc.arm_features import (
    FEATURE_NAMES,
    arm_aa_from_state,
    arm_feature_series,
    arm_motion_series,
)
from uncertain_feedback.planners.mpc.config import MpcRunConfig, load_mpc_config
from uncertain_feedback.planners.mpc.costs import (
    CompositeTrajectoryCost,
    GeneratedPythonCost,
    base_extra_costs,
    build_generated_cost_context,
)
from uncertain_feedback.planners.mpc.goal_spaces import (
    GoalRegion,
    GoalStallConfig,
    as_goal_region,
)
from uncertain_feedback.planners.mpc.human import Human
from uncertain_feedback.planners.mpc.kinematics import Q_DIM, delta_q
from uncertain_feedback.planners.mpc.rollout import goal_reach, rollout_to_goal
from uncertain_feedback.simulated_users import (
    CoupledBound,
    HiddenBound,
    SimulatedUser,
    SpeedLimit,
    compute_violations,
    first_complaint,
)
from uncertain_feedback.simulated_users.base import SPEED_NOTICE_WINDOW
from uncertain_feedback.simulated_users.personas import (
    DEFAULT_ARM_JOINT_LIMITS,
    UNRESTRICTED,
)
from uncertain_feedback.utils.plot import ArmVisualizer

CARE_TASKS = (
    "bathing",
    "transfer",
    "pressure_sore_relief",
    "dressing_first_sleeve",
    "dressing_second_sleeve",
)
SPEED_CAPS = (
    ("wrist_speed", 1),
    ("elbow_speed", 1),
    ("elbow_flexion_rate", 1),
    ("elbow_flexion_rate", -1),
)
# The existing generators' coupled-bound slopes (sample_bound).
COUPLED_SLOPE = (0.5, 2.0)
# Pose thresholds stay inside the pose ranges sample_arm_q draws starts from:
# a pose-coverage range, not a clinical mobility range.
POSE_RANGES = dict(zip(FEATURE_NAMES, START_FEATURE_RANGES))
# The strictest speed cap a persona may have. Wrist and elbow speed are
# moved_too_fast's caps; the elbow rate is about twice the ~0.07 rad/s a held
# elbow wobbles under the planner, just above spastic_elbow_flexors' tightest.
SPEED_FLOORS = {
    ("wrist_speed", 1): 0.25,
    ("elbow_speed", 1): 0.125,
    ("elbow_flexion_rate", 1): 0.15,
    ("elbow_flexion_rate", -1): 0.15,
}
# What each persona of a pair limits: "pose" is any path limit (constant or
# coupled), "speed" a speed cap. speed+speed is dropped: one speed persona's
# corrections move like the other's, so nothing tells the two apart.
PAIR_TYPES = ("pose+pose", "speed+pose")
# Persona A and B in plots and videos (Okabe-Ito green, vermillion).
PERSONA_COLORS = ("#009E73", "#D55E00")


@dataclass(frozen=True)
class PairConfig:
    """Construction settings for one run of :func:`build_pair`."""

    correction_seeds: int = 8
    min_distinguishing: int = 1
    # Chosen from the renders: in the first 30-attempt run gaps jumped from
    # 11 deg to 18 deg, and pairs under it ended nearly on top of each other.
    min_gap: float = 0.3
    distinguish_rad: float = 0.02
    distinguish_speed: float = 0.05
    min_feedback_frame: int = 5
    coupled_per_draw: int = 4
    heldout_per_task: int = 10
    check_seeds: int = 3
    cost_ratio: float = 1.25
    max_start_draws: int = 50
    max_starts: int = 20
    min_diagnostic: int = 10
    min_conservative: int = 5
    # How speed personas notice their cap (SimulatedUser.speed_notice).
    speed_notice: str = "every_step"
    # Multiplies SPEED_FLOORS, the lowest cap a speed persona may get.
    speed_floor_scale: float = 1.0
    # Steps a speed oracle averages its cap over (ConstraintSpec.oracle_window).
    oracle_speed_window: int = 5
    # A pair with a speed persona also passes on speed alone: its representatives'
    # speed gap at least this (just above the 95th-percentile gap between two
    # seeds of one persona, 39%) and at least half of the corrections facing the
    # speed cap distinguishing.
    min_speed_gap: float = 0.4


@dataclass(frozen=True)
class ConstraintSpec:
    """One persona constraint, before its threshold is placed.

    ``kind`` is ``pose`` (``direction * feature``), ``coupled``
    (``direction * (feature - slope * cond_feature)``) or ``speed`` (the
    ``SPEED_NOTICE_WINDOW``-step mean of ``direction * feature``, or its
    minimum when ``notice`` is ``every_step``). The persona complains when that
    statistic passes the threshold, by the complaint margin for a path limit
    and at all for a speed cap.
    """

    kind: str
    feature: str
    direction: int
    cond_feature: str | None = None
    slope: float = 0.0
    notice: str = "mean"
    # Steps the oracle averages a speed cap over before charging it: 1 caps every
    # step, which on noisy sampled rollouts holds the arm far below the cap.
    oracle_window: int = 1

    @property
    def label(self) -> str:
        """Short name, e.g. ``upper shoulder_elevation - 1.2 elbow_flexion``."""
        side = "upper" if self.direction == 1 else "lower"
        if self.kind == "coupled":
            return f"{side} {self.feature} - {self.slope:.2f} {self.cond_feature}"
        return f"{side} {self.feature}"

    def statistic(self, human: Human, trajectory: np.ndarray) -> np.ndarray:
        """Per-frame complaint statistic of ``trajectory`` (NaN where undefined)."""
        if self.kind == "speed":
            rate = self.direction * arm_motion_series(trajectory, human)[self.feature]
            out = np.full(len(trajectory), np.nan)
            window = SPEED_NOTICE_WINDOW
            if len(rate) >= window:
                windows = np.lib.stride_tricks.sliding_window_view(rate, window)
                out[window:] = (
                    windows.min(axis=-1)
                    if self.notice == "every_step"
                    else windows.mean(axis=-1)
                )
            return out
        features = arm_feature_series(trajectory, human)
        value = features[self.feature]
        if self.kind == "coupled":
            assert self.cond_feature is not None
            value = value - self.slope * features[self.cond_feature]
        return self.direction * np.asarray(value, dtype=np.float64)

    def user(self, name: str, threshold: float) -> SimulatedUser:
        """The persona whose limit is this statistic at ``threshold``."""
        bound_type = "upper_bound" if self.direction == 1 else "lower_bound"
        bounds: tuple[HiddenBound | CoupledBound, ...] = ()
        speed: tuple[SpeedLimit, ...] = ()
        if self.kind == "speed":
            speed = (SpeedLimit(self.feature, threshold, self.direction),)
        elif self.kind == "coupled":
            assert self.cond_feature is not None
            bounds = (
                CoupledBound(
                    self.feature,
                    bound_type,
                    self.cond_feature,
                    self.direction * threshold,
                    self.slope,
                ),
            )
        else:
            value = self.direction * threshold
            bounds = (
                HiddenBound(
                    self.feature,
                    bound_type,
                    low=value if self.direction == -1 else None,
                    high=value if self.direction == 1 else None,
                ),
            )
        return SimulatedUser(
            name=name,
            description=f"Exp 1 persona: {self.label} at {threshold:.4f}.",
            feedback_text="",
            bounds=bounds,
            joint_limits=DEFAULT_ARM_JOINT_LIMITS,
            speed_limits=speed,
            speed_notice=self.notice,
        )

    def describe(self, threshold: float) -> str:
        """The limit in the feature's own sign, e.g. ``elbow_flexion <= 1.43``."""
        value = self.feature
        if self.kind == "coupled":
            value = f"{self.feature} - {self.slope:.2f} {self.cond_feature}"
        side = "<=" if self.direction == 1 else ">="
        return f"{value} {side} {self.direction * threshold:.2f}"

    def threshold_range(self) -> tuple[float, float]:
        """Allowed thresholds, in statistic units (a speed cap from its floor)."""
        if self.kind == "speed":
            return SPEED_FLOORS[(self.feature, self.direction)], np.inf
        if self.kind == "pose":
            low, high = POSE_RANGES[self.feature]
            return (low, high) if self.direction == 1 else (-high, -low)
        return -np.inf, np.inf

    def limit_code(self, threshold: float) -> tuple[str, dict[str, Any]]:
        """This limit as :class:`GeneratedPythonCost` code and params, margin in
        statistic units; a speed cap applies to the ``oracle_window``-step mean
        of the rollout's speed (the first steps share the first full window)."""
        params = {"direction": float(self.direction), "threshold": threshold}
        if self.kind == "speed":
            w = self.oracle_window
            return (
                "def speed_margins(features, params):\n"
                f"    v = params['direction'] * features['{self.feature}']\n"
                f"    if {w} > 1 and v.shape[-1] >= {w}:\n"
                f"        m = v.unfold(-1, {w}, 1).mean(-1)\n"
                f"        v = torch.cat([m[..., :1].expand(*m.shape[:-1], {w - 1}), m], -1)\n"
                "    return {'cap': v - params['threshold']}\n",
                params,
            )
        value = f"features['{self.feature}']"
        if self.kind == "coupled":
            params["slope"] = self.slope
            value = f"({value} - params['slope'] * features['{self.cond_feature}'])"
        return (
            "def path_margins(features, params):\n"
            f"    return {{'limit': params['direction'] * {value}"
            " - params['threshold']}\n",
            params,
        )


Limit = tuple[ConstraintSpec, float]


def candidate_specs(
    rng: np.random.Generator,
    n_coupled: int,
    speed_notice: str = "mean",
    oracle_window: int = 1,
) -> list[ConstraintSpec]:
    """Every constant pose bound and speed cap, plus ``n_coupled`` coupled bounds."""
    specs = [
        ConstraintSpec("pose", name, direction)
        for name in FEATURE_NAMES
        for direction in (1, -1)
    ]
    specs += [
        ConstraintSpec(
            "speed", name, direction, notice=speed_notice, oracle_window=oracle_window
        )
        for name, direction in SPEED_CAPS
    ]
    for _ in range(n_coupled):
        feature, cond = rng.choice(FEATURE_NAMES, size=2, replace=False)
        slope = float(rng.choice([-1, 1]) * rng.uniform(*COUPLED_SLOPE))
        specs.append(
            ConstraintSpec(
                "coupled", str(feature), int(rng.choice([1, -1])), str(cond), slope
            )
        )
    return specs


def _peak(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(finite.max()) if finite.size else -np.inf


def threshold_interval(
    statistic: np.ndarray, t: int, margin: float, history_cut: int
) -> tuple[float, float]:
    """``[low, high)`` of thresholds whose first complaint is at frame ``t``.

    ``low`` also keeps frames up to the feedback pose ``t - history_cut``
    within the limit itself, not just within the complaint margin.
    """
    if not np.isfinite(statistic[t]):
        return np.inf, -np.inf
    low = max(
        _peak(statistic[:t]) - margin,
        _peak(statistic[: t - history_cut + 1]),
    )
    return low, float(statistic[t]) - margin


def acceptable(
    user: SimulatedUser, human: Human, motion: np.ndarray, history: np.ndarray
) -> bool:
    """No violation at all, path or noticed speed, played after ``history``."""
    return first_complaint(user, human, motion, 0.0, history) is None


def excess(
    user: SimulatedUser, human: Human, motion: np.ndarray, history: np.ndarray
) -> float:
    """How far ``motion`` goes past ``user``'s one limit: radians for a path
    limit, the fraction over the cap of the worst noticed window (its mean, or
    its slowest step under ``every_step``) for a speed cap."""
    if user.bounds:
        return float(compute_violations(user, human, motion).max())
    cap = user.speed_limits[0]
    recent = np.asarray(history, dtype=np.float64)[-(SPEED_NOTICE_WINDOW + 1) :]
    played = np.concatenate([recent, np.asarray(motion)[1:]])
    spec = ConstraintSpec("speed", cap.feature, cap.direction, notice=user.speed_notice)
    return (_peak(spec.statistic(human, played)) - cap.cap) / cap.cap


def combined(a: SimulatedUser, b: SimulatedUser) -> SimulatedUser:
    """A persona with both limits."""
    return SimulatedUser(
        name=f"{a.name}+{b.name}",
        description="Both personas' limits.",
        feedback_text="",
        bounds=a.bounds + b.bounds,
        joint_limits=DEFAULT_ARM_JOINT_LIMITS,
        speed_limits=a.speed_limits + b.speed_limits,
        speed_notice=a.speed_notice,
    )


@dataclass(frozen=True)
class Task:
    """One care task: its planner config, body and goal (unbound)."""

    name: str
    cfg: MpcRunConfig
    human: Human
    goal: GoalRegion

    @staticmethod
    def load(name: str, config_dir: Path) -> Task:
        """The care task as ``<config_dir>/<name>.yaml`` defines it."""
        cfg = load_mpc_config(config_dir / f"{name}.yaml")
        cartesian = cfg.cartesian
        assert cartesian is not None
        cartesian = replace(cartesian, stall=cartesian.stall or GoalStallConfig())
        human = Human(pose=cfg.pose, arm=cfg.arm)
        return Task(
            name,
            replace(cfg, cartesian=cartesian),
            human,
            as_goal_region(cartesian.goals[0]),
        )

    def start(self, rng: np.random.Generator) -> tuple[Human, GoalRegion]:
        """A sampled start the task's base costs allow, and its bound goal."""
        base = base_extra_costs(self.cfg.costs, self.human, UNRESTRICTED)
        while True:
            q0 = sample_arm_q(rng, self.human)
            aa = self.human.arm_aa_from_q(q0)
            if float(base(aa[None, None])[0]) <= 0.0:
                return self.start_at(q0)

    def start_at(self, q0: np.ndarray) -> tuple[Human, GoalRegion]:
        """The person at arm state ``q0`` and the task's goal bound there."""
        aa = self.human.arm_aa_from_q(q0)
        return self.human.reset_human_with_q(q0), self.goal.bind(aa, self.human)

    def limit_cost(self, code: str, params: dict[str, Any]) -> GeneratedPythonCost:
        """Limit ``code`` compiled against this task's body, charged as
        learned limits are (hard, ``llm_cost`` weights)."""
        llm = self.cfg.llm_cost
        context = build_generated_cost_context(
            self.human,
            self.human.q[None],
            window=1,
            limit_weight=llm.limit_weight,
            pullback_weight=llm.pullback_weight,
            enforcement=llm.enforcement,
        )
        return GeneratedPythonCost(code, params, context)

    def plan(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self,
        start: Human,
        goal: GoalRegion,
        limits: Sequence[Limit],
        seed: int,
        stop_on_stall: bool = False,
        learned: Sequence[tuple[str, dict[str, Any]]] = (),
        warm_start: np.ndarray | None = None,
    ) -> np.ndarray:
        """Base costs plus ``limits`` and ``learned`` limit code, rolled to
        ``goal`` under MPC ``seed`` (from ``warm_start``'s motion, see
        :func:`rollout_to_goal`)."""
        costs = CompositeTrajectoryCost(
            [
                *base_extra_costs(self.cfg.costs, self.human, UNRESTRICTED).terms(),
                *(
                    self.limit_cost(*code)
                    for code in [
                        *(spec.limit_code(th) for spec, th in limits),
                        *learned,
                    ]
                ),
            ]
        )
        return rollout_to_goal(
            replace(self.cfg, seed=seed),
            start,
            goal,
            costs,
            stop_on_stall=stop_on_stall,
            warm_start=warm_start,
        ).history

    def reached(self, path: np.ndarray, goal: GoalRegion) -> bool:
        """Whether ``path`` ends in ``goal``."""
        return bool(goal_reach(self.human, self.cfg, path, goal)["reached"])

    def success(self, user: SimulatedUser, path: np.ndarray, goal: GoalRegion) -> bool:
        """``S_u``: ``path`` (from its first frame) reaches ``goal`` with no
        violation of ``user``'s limits."""
        return self.reached(path, goal) and acceptable(user, self.human, path, path[:1])


def draw_pair(
    rng: np.random.Generator,
    task: Task,
    reference: np.ndarray,
    cfg: PairConfig,
    pair_type: str,
) -> tuple[int, list[tuple[ConstraintSpec, float]]] | None:
    """A complaint frame and two constraints of ``pair_type`` whose thresholds
    both fire there."""
    margin = task.cfg.corrections.trigger_threshold
    cut = task.cfg.corrections.history_cut
    specs = candidate_specs(
        rng, cfg.coupled_per_draw, cfg.speed_notice, cfg.oracle_speed_window
    )
    stats = [spec.statistic(task.human, reference) for spec in specs]
    first = cut + cfg.min_feedback_frame
    for t in rng.permutation(np.arange(first, len(reference))):
        open_: list[tuple[ConstraintSpec, float, float]] = []
        for spec, stat in zip(specs, stats):
            low, high = threshold_interval(
                stat, int(t), 0.0 if spec.kind == "speed" else margin, cut
            )
            range_low, range_high = spec.threshold_range()
            if spec.kind == "speed":
                range_low *= cfg.speed_floor_scale
            low, high = max(low, range_low), min(high, range_high)
            if low < high:
                open_.append((spec, low, high))
        pools = {
            "pose": [entry for entry in open_ if entry[0].kind != "speed"],
            "speed": [entry for entry in open_ if entry[0].kind == "speed"],
        }
        need = pair_type.split("+")
        if any(len(pools[kind]) < need.count(kind) for kind in need):
            continue
        picks = [
            pools[kind][i]
            for kind in sorted(set(need))
            for i in rng.choice(len(pools[kind]), size=need.count(kind), replace=False)
        ]
        return int(t), [
            (spec, float(rng.uniform(low, high))) for spec, low, high in picks
        ]
    return None


def continuing(reference: np.ndarray, frame: int, horizon: int) -> np.ndarray:
    """The reference's next ``horizon`` steps from ``frame`` as action deltas
    (zero past its end): the motion under way when the persona stops it."""
    ahead = reference[frame : frame + horizon + 1]
    deltas = delta_q(ahead[:-1], ahead[1:])
    return np.concatenate([deltas, np.zeros((horizon - len(deltas), Q_DIM))])


def _corrections(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    task: Task,
    at_feedback: Human,
    goal: GoalRegion,
    own: tuple[Limit, SimulatedUser],
    other: SimulatedUser,
    cfg: PairConfig,
    warm_start: np.ndarray,
) -> list[dict[str, Any]]:
    """A persona's oracle replans from the feedback pose, one per MPC seed,
    continuing the motion under way (``warm_start``)."""
    limit, user = own
    window = task.cfg.simulated_user.nominal_steps
    history = at_feedback.history
    rows = []
    for seed in range(cfg.correction_seeds):
        path = task.plan(at_feedback, goal, [limit], seed, warm_start=warm_start)
        motion = path[: window + 1]
        over = excess(other, task.human, motion, history)
        need = cfg.distinguish_speed if other.speed_limits else cfg.distinguish_rad
        ok = acceptable(user, task.human, motion, history)
        completes = task.reached(path, goal) and acceptable(
            user, task.human, path, history
        )
        rows.append(
            {
                "seed": seed,
                "motion": motion,
                "acceptable": ok,
                "own_excess": excess(user, task.human, motion, history),
                "completes": completes,
                "other_excess": over,
                "distinguishing": ok and completes and over >= need,
            }
        )
    return rows


@lru_cache(maxsize=None)
def load_task(name: str, config_dir: Path) -> Task:
    """:meth:`Task.load`, once per process."""
    return Task.load(name, config_dir)


def _personas(
    pair: dict[str, Any], name: str
) -> tuple[tuple[Limit, Limit], tuple[SimulatedUser, SimulatedUser]]:
    picked = [(ConstraintSpec(**p["spec"]), p["threshold"]) for p in pair["personas"]]
    users = (
        picked[0][0].user(f"{name}_a", picked[0][1]),
        picked[1][0].user(f"{name}_b", picked[1][1]),
    )
    return (picked[0], picked[1]), users


def heldout_starts(
    pair_dir: Path, seed: int, config_dir: Path, cfg: PairConfig
) -> list[dict[str, Any]]:
    """A constructed pair's held-out starts: ``heldout_per_task`` fresh starts
    of every task, each drawn until comfortable to both personas (``draws``
    counts the tries; ``rejected`` marks one never comfortable)."""
    pair = json.loads((pair_dir / "pair.json").read_text())
    _, users = _personas(pair, pair_dir.name)
    rng = np.random.default_rng([seed, pair["attempt"], 1])
    rows: list[dict[str, Any]] = []
    for care in CARE_TASKS:
        task = load_task(care, config_dir)
        for _ in range(cfg.heldout_per_task):
            for draws in range(1, cfg.max_start_draws + 1):
                start, _ = task.start(rng)
                history = start.history
                comfortable = all(
                    acceptable(u, task.human, history, history) for u in users
                )
                if comfortable:
                    break
            row = {"task": task.name, "start_q": start.q.tolist(), "draws": draws}
            if not comfortable:
                row.update(kind="", rejected="uncomfortable_start")
            rows.append(row)
    return rows


def judge_heldout(
    pair_dir: Path, row: dict[str, Any], config_dir: Path, cfg: PairConfig
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Both personas' oracles on one held-out start: the row with ``kind``
    (``diagnostic``, ``conservative_<a|b>`` joined by ``+``, ``trivial`` or
    ``""``), ``success`` and ``steps``, and its rollouts by plan when kept."""
    if "rejected" in row:
        return row, {}
    pair = json.loads((pair_dir / "pair.json").read_text())
    limits, (a, b) = _personas(pair, pair_dir.name)
    both = combined(a, b)
    task = load_task(row["task"], config_dir)
    start, goal = task.start_at(np.asarray(row["start_q"]))
    plans = {
        plan: task.plan(start, goal, chosen, task.cfg.seed, stop_on_stall=True)
        for plan, chosen in (
            ("default", []),
            ("a", limits[:1]),
            ("b", limits[1:]),
            ("both", limits),
        )
    }
    s = {
        f"{u}_{plan}": task.success(user, path, goal)
        for u, user in (("a", a), ("b", b), ("both", both))
        for plan, path in plans.items()
    }
    steps = {plan: len(path) - 1 for plan, path in plans.items()}
    kinds = []
    if s["a_a"] and s["b_b"] and not (s["a_b"] and s["b_a"]):
        kinds.append("diagnostic")
    checks: list[np.ndarray] = []
    for own in ("a", "b"):
        if not s[f"{own}_{own}"]:
            continue
        if not checks:
            checks = [plans["both"]] + [
                task.plan(start, goal, limits, task.cfg.seed + k, stop_on_stall=True)
                for k in range(1, cfg.check_seeds)
            ]
        if all(
            not task.success(both, path, goal)
            or (len(path) - 1) / max(steps[own], 1) >= cfg.cost_ratio
            for path in checks
        ):
            kinds.append(f"conservative_{own}")
    if s["a_default"] and s["b_default"]:
        kinds.append("trivial")
    row = {**row, "kind": "+".join(kinds), "success": s, "steps": steps}
    return row, plans if kinds else {}


def correct_pair(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    task: Task,
    start: Human,
    goal: GoalRegion,
    reference: np.ndarray,
    feedback: int,
    limits: tuple[Limit, Limit],
    users: tuple[SimulatedUser, SimulatedUser],
    cfg: PairConfig,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Both personas' corrections from the feedback pose and the checks on
    them: the funnel row's fields (``stage`` is ``too_few_<a|b>``,
    ``gap_too_small`` or ``constructed``) and each side's corrections."""
    at_feedback = start.step(reference[1 : feedback + 1])
    warm = continuing(reference, feedback, task.cfg.horizon)
    corrections = {
        side: _corrections(task, at_feedback, goal, own, other, cfg, warm)
        for side, own, other in (
            ("a", (limits[0], users[0]), users[1]),
            ("b", (limits[1], users[1]), users[0]),
        )
    }
    counts = {
        side: sum(r["distinguishing"] for r in rows)
        for side, rows in corrections.items()
    }
    row: dict[str, Any] = {"distinguishing": counts}
    row["acceptable"] = {
        side: sum(r["acceptable"] for r in rows) for side, rows in corrections.items()
    }
    row["corrections"] = {
        side: [
            {
                "completes": bool(r["completes"]),
                "other_excess": float(r["other_excess"]),
            }
            for r in rows
        ]
        for side, rows in corrections.items()
    }
    for side, count in counts.items():
        if count < cfg.min_distinguishing:
            return {**row, "stage": f"too_few_{side}"}, corrections
    chosen = {}
    for side, rows in corrections.items():
        good = [r for r in rows if r["distinguishing"]]
        chosen[side] = good[representative(task.human, [r["motion"] for r in good])]
    gap = end_gap(task.human, chosen["a"]["motion"], chosen["b"]["motion"])
    row.update(representative={side: r["seed"] for side, r in chosen.items()}, gap=gap)
    if any(u.speed_limits for u in users):
        row["speed_gap"] = max(
            abs(
                excess(u, task.human, chosen["a"]["motion"], at_feedback.history)
                - excess(u, task.human, chosen["b"]["motion"], at_feedback.history)
            )
            for u in users
            if u.speed_limits
        )
    row["passes_on_speed"] = row.get("speed_gap", 0.0) >= cfg.min_speed_gap and all(
        2 * counts[side] >= cfg.correction_seeds
        for side, other in zip("ab", users[::-1])
        if other.speed_limits
    )
    if gap < cfg.min_gap and not row["passes_on_speed"]:
        return {**row, "stage": "gap_too_small"}, corrections
    return {**row, "stage": "constructed"}, corrections


def construct_pair(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    task_name: str,
    pair_type: str,
    attempt: int,
    seed: int,
    config_dir: Path,
    out_dir: Path,
    cfg: PairConfig,
) -> dict[str, Any]:
    """One construction attempt: returns its funnel row; writes a constructed pair.

    Draws up to ``max_starts`` starts until two constraints of ``pair_type`` can
    both fire on one's reference. Records ``speed_gap`` for a pair with a speed
    persona: how differently fast the two representatives move, as the largest
    difference, over its speed personas, of their peak noticed speed relative
    to that persona's cap.

    Stages: ``no_timing`` (no frame where two constraints can both fire),
    ``complaint_mismatch`` / ``feedback_pose_uncomfortable`` (the analytic
    placement fails the real checks), ``too_few_<a|b>`` (fewer than
    ``min_distinguishing`` distinguishing corrections), ``gap_too_small``
    (the representatives end less than ``min_gap`` apart and the pair does not
    pass on speed, ``passes_on_speed``: see ``PairConfig.min_speed_gap``), else
    ``constructed``: ``<out_dir>/<task>_<attempt>/`` then holds ``pair.json``
    and ``trajectories.npz`` (reference and corrections), ready for
    :func:`add_heldout`.
    """
    rng = np.random.default_rng([seed, attempt])
    task = Task.load(task_name, config_dir)
    for starts in range(1, cfg.max_starts + 1):
        start, goal = task.start(rng)
        reference = task.plan(start, goal, [], task.cfg.seed, stop_on_stall=True)
        drawn = draw_pair(rng, task, reference, cfg, pair_type)
        if drawn is not None:
            break
    row: dict[str, Any] = {
        "task": task_name,
        "pair_type": pair_type,
        "attempt": attempt,
        "starts": starts,
    }
    if drawn is None:
        return {**row, "stage": "no_timing"}
    t, picked = drawn
    limits = (picked[0], picked[1])
    margin = task.cfg.corrections.trigger_threshold
    feedback = t - task.cfg.corrections.history_cut
    name = f"{task_name}_{attempt:03d}"
    users = (
        picked[0][0].user(f"{name}_a", picked[0][1]),
        picked[1][0].user(f"{name}_b", picked[1][1]),
    )
    row.update(
        t=t,
        feedback_frame=feedback,
        personas=[
            {"spec": asdict(spec), "label": spec.label, "threshold": threshold}
            for spec, threshold in picked
        ],
    )
    complaints = [
        first_complaint(u, task.human, reference, margin, start.history) for u in users
    ]
    if any(c is None or c.step != t for c in complaints):
        return {**row, "stage": "complaint_mismatch"}
    if not all(
        acceptable(u, task.human, reference[: feedback + 1], start.history)
        for u in users
    ):
        return {**row, "stage": "feedback_pose_uncomfortable"}
    checked, corrections = correct_pair(
        task, start, goal, reference, feedback, limits, users, cfg
    )
    row.update(checked)
    if row["stage"] != "constructed":
        return row
    pair_dir = out_dir / name
    pair_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        pair_dir / "trajectories.npz",
        reference=reference,
        **{
            f"correction_{side}_{r['seed']}": r["motion"]
            for side, rows in corrections.items()
            for r in rows
        },
    )
    pair = {
        **row,
        "start_q": start.q.tolist(),
        "corrections": {
            side: [{k: v for k, v in r.items() if k != "motion"} for r in rows]
            for side, rows in corrections.items()
        },
    }
    (pair_dir / "pair.json").write_text(json.dumps(pair, indent=1, default=float))
    return row


def add_heldout(
    pair_dir: Path,
    judged: Sequence[tuple[dict[str, Any], dict[str, np.ndarray]]],
    cfg: PairConfig,
) -> dict[str, Any]:
    """Write a constructed pair's judged held-out starts (:func:`heldout_starts`
    through :func:`judge_heldout`); return its updated row.

    The stage becomes ``kept`` when the pair has ``min_diagnostic`` diagnostic
    tasks and ``min_conservative`` conservatism tasks for each persona, else
    ``heldout_short``. Held-out rollouts are added to ``trajectories.npz``.
    """
    pair, paths = load_pair(pair_dir)
    heldout = [row for row, _ in judged]
    heldout_paths = {
        f"{i:03d}_{plan}": path
        for i, (_, plans) in enumerate(judged)
        for plan, path in plans.items()
    }
    kinds = ("diagnostic", "conservative_a", "conservative_b", "trivial")
    tallies = {
        kind: sum(kind in r["kind"].split("+") for r in heldout) for kind in kinds
    }
    meets = tallies["diagnostic"] >= cfg.min_diagnostic and all(
        tallies[f"conservative_{side}"] >= cfg.min_conservative for side in "ab"
    )
    row = {k: v for k, v in pair.items() if k not in ("start_q", "corrections")}
    row.update(
        stage="kept" if meets else "heldout_short",
        heldout=tallies,
        heldout_by_task={
            care: {
                kind: sum(
                    r["task"] == care and kind in r["kind"].split("+") for r in heldout
                )
                for kind in kinds
            }
            for care in CARE_TASKS
        },
        heldout_uncomfortable=sum("rejected" in r for r in heldout),
    )
    np.savez_compressed(
        pair_dir / "trajectories.npz",
        **paths,
        **{f"heldout_{key}": path for key, path in heldout_paths.items()},
    )
    pair.update(row, heldout_rows=heldout)
    (pair_dir / "pair.json").write_text(json.dumps(pair, indent=1, default=float))
    return row


def build_quota(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
    tasks: Sequence[str],
    pair_types: Sequence[str],
    quota: int,
    max_attempts: int,
    seed: int,
    config_dir: Path,
    out_dir: Path,
    cfg: PairConfig,
    workers: int,
) -> list[dict[str, Any]]:
    """Construct pairs until every type has ``quota`` kept ones, or has used
    ``max_attempts`` attempts; return every attempt's row.

    Construction runs in batches of ``workers`` attempts shared by the types
    that have fewer constructed pairs waiting than they are short, each type
    going round-robin over ``tasks``; attempt indices rise across batches.
    Once every short type has enough waiting (or no attempts left), the
    waiting pairs get held-out tasks in attempt order, only as many as each
    type is short, and the loop repeats for any that fell short. The result
    is fixed for a given ``workers``. Constructed pairs never needed end as
    ``over_quota``.
    """
    rows: dict[int, dict[str, Any]] = {}
    attempts = dict.fromkeys(pair_types, 0)
    kept = dict.fromkeys(pair_types, 0)
    spare: dict[str, list[int]] = {t: [] for t in pair_types}
    index = 0
    with ProcessPoolExecutor(workers) as pool:
        while True:
            short = {t: quota - kept[t] for t in pair_types if kept[t] < quota}
            need = [
                t
                for t, n in short.items()
                if len(spare[t]) < n and attempts[t] < max_attempts
            ]
            if need:
                jobs = []
                for k in range(workers):
                    pair_type = need[k % len(need)]
                    if attempts[pair_type] < max_attempts:
                        jobs.append(
                            (tasks[attempts[pair_type] % len(tasks)], pair_type, index)
                        )
                        attempts[pair_type] += 1
                        index += 1
                for row in pool.map(
                    construct_pair,
                    *zip(*jobs),
                    [seed] * len(jobs),
                    [config_dir] * len(jobs),
                    [out_dir] * len(jobs),
                    [cfg] * len(jobs),
                ):
                    rows[row["attempt"]] = row
                    if row["stage"] == "constructed":
                        spare[row["pair_type"]].append(row["attempt"])
                print(
                    f"[pairs] {index} attempts {attempts}; constructed waiting "
                    f"{({t: len(v) for t, v in spare.items()})}; kept {kept}",
                    flush=True,
                )
                continue
            todo = [i for t, n in short.items() for i in spare[t][:n]]
            if not todo:
                break
            for t, n in short.items():
                spare[t] = spare[t][n:]
            names = [out_dir / f"{rows[i]['task']}_{i:03d}" for i in todo]
            starts = [heldout_starts(n, seed, config_dir, cfg) for n in names]
            each = [(n, r) for n, rs in zip(names, starts) for r in rs]
            judged = list(
                pool.map(
                    judge_heldout,
                    *zip(*each),
                    [config_dir] * len(each),
                    [cfg] * len(each),
                )
            )
            done = 0
            for name, rs in zip(names, starts):
                row = add_heldout(name, judged[done : done + len(rs)], cfg)
                done += len(rs)
                rows[row["attempt"]] = row
                kept[row["pair_type"]] += row["stage"] == "kept"
            print(f"[pairs] held-out done; kept {kept}", flush=True)
    for waiting in spare.values():
        for i in waiting:
            rows[i]["stage"] = "over_quota"
    return [rows[i] for i in sorted(rows)]


def end_features(human: Human, motion: np.ndarray) -> np.ndarray:
    """``(F,)`` pose features of ``motion``'s last frame, in ``FEATURE_NAMES`` order."""
    features = arm_feature_series(np.asarray(motion)[-1:], human)
    return np.array([float(features[name][0]) for name in FEATURE_NAMES])


def representative(human: Human, motions: Sequence[np.ndarray]) -> int:
    """Index of the medoid of ``motions`` by end pose."""
    ends = np.stack([end_features(human, m) for m in motions])
    spread = np.linalg.norm(ends[:, None] - ends[None], axis=-1).sum(axis=1)
    return int(np.argmin(spread))


def end_gap(human: Human, a: np.ndarray, b: np.ndarray) -> float:
    """Largest pose-feature difference (rad) between two motions' end poses."""
    return float(np.max(np.abs(end_features(human, a) - end_features(human, b))))


def load_pair(pair_dir: Path) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """A kept pair's ``pair.json`` and trajectories."""
    pair = json.loads((pair_dir / "pair.json").read_text())
    with np.load(pair_dir / "trajectories.npz") as data:
        return pair, {key: data[key] for key in data.files}


def plot_pair(pair_dir: Path, task: Task) -> None:
    """``statistics.png``: each persona's complaint statistic along the reference
    and along both personas' corrections, with its threshold, the complaint
    margin, the complaint frame and the feedback pose."""
    import matplotlib.pyplot as plt  # pylint: disable=import-outside-toplevel

    pair, paths = load_pair(pair_dir)
    reference = paths["reference"]
    feedback = pair["feedback_frame"]
    margin = task.cfg.corrections.trigger_threshold
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for ax, persona, side in zip(axes, pair["personas"], "ab"):
        spec = ConstraintSpec(**persona["spec"])
        ax.plot(spec.statistic(task.human, reference), color="black", label="reference")
        for other, color in zip("ab", PERSONA_COLORS):
            for row in pair["corrections"][other]:
                played = np.concatenate(
                    [
                        reference[: feedback + 1],
                        paths[f"correction_{other}_{row['seed']}"][1:],
                    ]
                )
                frames = np.arange(feedback, len(played))
                ax.plot(
                    frames,
                    spec.statistic(task.human, played)[feedback:],
                    color=color,
                    alpha=0.9 if row["distinguishing"] else 0.25,
                    lw=1.2,
                    label=f"{other.upper()} corrections" if row["seed"] == 0 else None,
                )
        ax.axhline(persona["threshold"], color="red", lw=1, label="threshold")
        if spec.kind != "speed":
            ax.axhline(
                persona["threshold"] + margin,
                color="red",
                ls="--",
                lw=1,
                label="complaint margin",
            )
        ax.axvline(pair["t"], color="gray", ls=":", label="complaint t")
        ax.axvline(feedback, color="gray", ls="-.", label="feedback pose")
        ax.set_title(f"{side.upper()}: {persona['label']}", fontsize=9)
        ax.set_xlabel("frame")
    axes[0].set_ylabel("complaint statistic (signed)")
    axes[1].legend(fontsize=7, loc="best")
    fig.suptitle(
        f"{pair_dir.name}: distinguishing A {pair['distinguishing']['a']}, "
        f"B {pair['distinguishing']['b']}; end gap {pair['gap']:.2f} rad; "
        f"held-out {pair['heldout']}",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(pair_dir / "statistics.png", dpi=120)
    plt.close(fig)


def render_motions(pair_dir: Path, task: Task) -> None:
    """``motion_<a|b>.png``: that persona's representative correction (blue),
    the other persona's end pose, and the reference continuation (green), all
    from the feedback pose."""
    pair, paths = load_pair(pair_dir)
    feedback = pair["feedback_frame"]
    window = task.cfg.simulated_user.nominal_steps
    reference = paths["reference"][feedback : feedback + window + 1]
    trajs = {
        index: arm_aa_from_state(
            paths[f"correction_{side}_{pair['representative'][side]}"], task.human
        )
        for index, side in enumerate("ab")
    }
    visualizer = ArmVisualizer(task.human.fk)
    for index, side in enumerate("ab"):
        visualizer.render_cluster_contrast_overlay(
            pair_dir / f"motion_{side}.png",
            mdm_trajs=trajs,
            highlight_label=index,
            current_q=arm_aa_from_state(reference[0], task.human),
            spine3_pos=task.human.spine3_pos,
            spine3_aa=task.human.spine3_aa,
            body_pos=task.human.posture,
            reference_traj=arm_aa_from_state(reference, task.human),
            highlight_name=f"{side.upper()} correction",
        )


def render_video(pair_dir: Path, task: Task, fps: int = 10) -> None:
    """``corrections.mp4``: the robot's plan (the reference, blue) with both
    personas' representative corrections overlaid from the feedback pose."""
    pair, paths = load_pair(pair_dir)
    human = task.human
    start_q = np.asarray(pair["start_q"], dtype=np.float64)
    overlays = {
        f"{side.upper()}: {ConstraintSpec(**p['spec']).describe(p['threshold'])}": (
            pair["feedback_frame"],
            arm_aa_from_state(
                paths[f"correction_{side}_{pair['representative'][side]}"], human
            ),
            color,
        )
        for side, p, color in zip("ab", pair["personas"], PERSONA_COLORS)
    }
    title = f"{pair_dir.name}: A-B gap {np.degrees(pair['gap']):.0f} deg"
    if pair.get("speed_gap") is not None:
        title += f", speed gap {100 * pair['speed_gap']:.0f}%"
    ArmVisualizer(human.fk).render_rollout_video(
        arm_aa_from_state(paths["reference"], human),
        pair_dir / "corrections.mp4",
        spine3_pos=human.spine3_pos,
        spine3_aa=human.spine3_aa,
        body_pos=human.posture,
        cartesian_goal=task.goal.bind(human.arm_aa_from_q(start_q), human),
        fps=fps,
        overlays=overlays,
        rollout_label="robot's plan",
        legend_title=title,
    )


def summarize(
    rows: Sequence[dict[str, Any]], out_dir: Path, config_dir: Path
) -> dict[str, Any]:
    """The construction funnel, counts by constraint kind, and each kept pair's
    gap and held-out tallies; renders every kept pair."""
    funnel: dict[str, int] = {}
    by_type: dict[str, dict[str, int]] = {}
    by_kinds: dict[str, dict[str, int]] = {}
    for row in rows:
        funnel[row["stage"]] = funnel.get(row["stage"], 0) + 1
        by_type.setdefault(row["pair_type"], {})
        by_type[row["pair_type"]][row["stage"]] = (
            by_type[row["pair_type"]].get(row["stage"], 0) + 1
        )
        if "personas" in row:
            key = "+".join(sorted(p["spec"]["kind"] for p in row["personas"]))
            by_kinds.setdefault(key, {})
            by_kinds[key][row["stage"]] = by_kinds[key].get(row["stage"], 0) + 1
    pairs = []
    for row in rows:
        if row["stage"] != "kept":
            continue
        name = f"{row['task']}_{row['attempt']:03d}"
        task = Task.load(row["task"], config_dir)
        plot_pair(out_dir / name, task)
        render_motions(out_dir / name, task)
        render_video(out_dir / name, task)
        pairs.append(
            {
                "pair": name,
                "kinds": [p["spec"]["kind"] for p in row["personas"]],
                "labels": [p["label"] for p in row["personas"]],
                "thresholds": [p["threshold"] for p in row["personas"]],
                "t": row["t"],
                "distinguishing": row["distinguishing"],
                "gap": row["gap"],
                "speed_gap": row.get("speed_gap"),
                "heldout": row["heldout"],
            }
        )
    return {"funnel": funnel, "by_type": by_type, "by_kinds": by_kinds, "pairs": pairs}
