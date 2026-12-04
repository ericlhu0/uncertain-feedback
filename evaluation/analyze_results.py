"""Aggregate evaluation runs into per-approach tables and plots.

uv run python evaluation/analyze_results.py outputs/ multirun/ --out analysis/

Loads every ``interactions.pkl`` an episode wrote under the roots and runs the
cost-learning metric on the pooled :class:`Interaction` list: per approach, the
mean success, user turns, violation count, executed violation, robot time and
motion time to the goal (``summary.csv``); success within k
user turns (feedback rounds plus approved stall proposals) per approach and,
for goal sequences, per goal index; the
breakdown of goal results; per-round grounding quality against feedback events.
Every ``menu.csv`` a bound-transfer run wrote is pooled into ``all_menus.csv``
with mean menu violation per approach and goal index, and every ``probes.csv``
into ``all_probes.csv`` with ``probe_summary.csv`` (:func:`_probe_summary`);
roots holding only those (runs resumed with ``resume_from`` learn nothing, so
write no ``interactions.pkl``) skip the interaction tables. For speed personas,
every cost an episode learned (its ``learned_state.json``) is checked against
the hidden limits in ``learned_limits.csv`` (:func:`learned_limit_row`), with
the share retired by stall relaxation.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # pylint: disable=wrong-import-position
import pandas as pd  # pylint: disable=wrong-import-position

from evaluation.benchmarks.structs import (  # pylint: disable=wrong-import-position
    Interaction,
)
from evaluation.metrics.cost_learning.rounds import (  # pylint: disable=wrong-import-position
    round_rows,
)
from evaluation.metrics.cost_learning.success import (  # pylint: disable=wrong-import-position
    goal_table,
    success_at_k,
)
from evaluation.metrics.speed import (  # pylint: disable=wrong-import-position
    learned_limit_row,
)


def _collect(roots: list[Path]) -> list[Interaction]:
    interactions: list[Interaction] = []
    for root in roots:
        for path in sorted(root.rglob("interactions.pkl")):
            with open(path, "rb") as file:
                interactions.extend(pickle.load(file))
    return interactions


def _learned_limits(roots: list[Path]) -> pd.DataFrame:
    """One row per cost a speed persona's episode learned, retired or not."""
    rows = []
    for root in roots:
        for path in sorted(root.rglob("interactions.pkl")):
            with open(path, "rb") as file:
                first = pickle.load(file)[0]
            state_path = path.parent / "learned_state.json"
            if not first.user.speed_limits or not state_path.exists():
                continue
            state = json.loads(state_path.read_text(encoding="utf-8"))
            for round_ in state["cost_gen"]["rounds"]:
                rows.append(
                    {
                        "episode": str(path.parent),
                        "persona": first.task.persona,
                        "approach": first.approach,
                        "round": round_["index"],
                        "retired": bool(round_["retired"]),
                        **learned_limit_row(
                            round_["cost_code"], round_["params"], first.user
                        ),
                    }
                )
    return pd.DataFrame(rows)


def _probe_summary(probes: pd.DataFrame) -> pd.DataFrame:
    """Per approach: probes, share acceptable, share of menus with an option the
    persona accepts, mean peak path violation (rad) over path personas and mean
    speed excess over speed personas, one column per unit, never pooled."""
    summary = probes.groupby("approach").agg(
        probes=("acceptable", "size"),
        acceptable=("acceptable", "mean"),
        menu_has_acceptable=("menu_has_acceptable", "mean"),
    )
    path = probes[probes["speed_unit"].isna()]
    summary["peak_violation_rad"] = path.groupby("approach")["peak_violation"].mean()
    for unit, rows in probes.dropna(subset=["speed_unit"]).groupby("speed_unit"):
        summary[f"speed_excess_{unit}"] = rows.groupby("approach")[
            "speed_excess"
        ].mean()
    return summary


def _plot_success_at_k(curve: pd.DataFrame, path: Path) -> None:
    fig, axis = plt.subplots(figsize=(5.5, 4))
    for approach, group in curve.groupby("approach"):
        axis.plot(group["k"], group["success"], marker="o", label=str(approach))
    axis.set_xlabel("user turns k (feedback rounds + approvals)")
    axis.set_xticks(sorted(curve["k"].unique()))
    axis.set_ylabel("fraction of goals resolved within k")
    axis.set_ylim(0, 1.02)
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_by_goal(curve: pd.DataFrame, max_k: int, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for axis, k, label in (
        (axes[0], 0, "zero-shot success (no feedback)"),
        (axes[1], max_k, f"success within {max_k} turns"),
    ):
        at_k = curve[curve["k"] == k]
        for approach, group in at_k.groupby("approach"):
            axis.plot(
                group["goal_index"], group["success"], marker="o", label=str(approach)
            )
        axis.set_ylabel(label)
        axis.set_ylim(0, 1.02)
        axis.set_xlabel("goal index in sequence")
        axis.set_xticks(sorted(curve["goal_index"].unique()))
        axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_by_event(rows: pd.DataFrame, columns: dict[str, str], path: Path) -> None:
    fig, axes = plt.subplots(1, len(columns), figsize=(5.5 * len(columns), 4))
    if len(columns) == 1:
        axes = [axes]
    for axis, (column, label) in zip(axes, columns.items()):
        for approach, group in rows.groupby("approach"):
            series = group.groupby("event_index")[column].mean()
            axis.plot(series.index, series.values, marker="o", label=str(approach))
        axis.set_xlabel("feedback event")
        axis.set_ylabel(label)
        axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _interaction_tables(interactions: list[Interaction], out: Path) -> None:
    """Goal, success-at-k and round tables and plots of the pooled interactions."""
    goals = goal_table(interactions)
    goals.to_csv(out / "all_goals.csv", index=False)
    # Goals resolved by following an approved stall proposal get their own column.
    result = goals["result"].where(
        ~goals["proposal_approved"], goals["result"] + "_via_proposal"
    )
    results = pd.crosstab(goals["approach"], result, normalize="index")
    results.to_csv(out / "goal_results.csv")
    print(results.to_string())

    # Per-goal means per approach; time to complete only counts goals reached.
    summary = goals.groupby("approach").agg(
        success=("resolved", "mean"),
        reached=("reached", "mean"),
        user_turns=("user_turns", "mean"),
        violation_count=("violation_count", "mean"),
        speed_complaints=("speed_complaints", "mean"),
        executed_mean_violation=("executed_mean_violation", "mean"),
        felt_over_limit_share=("felt_over_limit_share", "mean"),
        felt_peak_excess=("felt_peak_excess", "mean"),
        robot_seconds=("robot_seconds", "mean"),
    )
    reached = goals[goals["reached"]].groupby("approach")
    summary["motion_steps_when_reached"] = reached["motion_steps"].mean()
    summary["duration_ratio_when_reached"] = reached["duration_ratio"].mean()
    summary.to_csv(out / "summary.csv")
    print(summary.to_string())

    # Approvals count as turns too, so a goal can resolve past max_rounds.
    max_k = max(
        max(item.task.max_rounds for item in interactions),
        max(item.user_turns for item in interactions),
    )
    curve = success_at_k(interactions, max_k)
    curve.to_csv(out / "success_at_k.csv", index=False)
    print(curve.pivot(index="k", columns="approach", values="success").to_string())
    _plot_success_at_k(curve, out / "success_at_k.png")

    if len({item.goal_index for item in interactions}) > 1:
        by_goal = success_at_k(interactions, max_k, by=("approach", "goal_index"))
        by_goal.to_csv(out / "success_at_k_by_goal.csv", index=False)
        _plot_by_goal(by_goal, max_k, out / "success_by_goal.png")

    rows = pd.DataFrame([row for item in interactions for row in round_rows(item)])
    if not rows.empty:
        rows.to_csv(out / "all_rounds.csv", index=False)
        _plot_by_event(
            rows,
            {
                "any_acceptable": "candidate coverage",
                "candidate_hidden_mean": "mean candidate hidden cost",
            },
            out / "grounding_vs_events.png",
        )
        _plot_by_event(
            rows,
            {"continuation_mean_violation": "continuation mean violation (rad)"},
            out / "violation_vs_events.png",
        )


def main() -> None:
    """Pool every interactions.pkl, menu.csv and probes.csv under the roots."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("roots", type=Path, nargs="+", help="Run/multirun dirs")
    parser.add_argument("--out", type=Path, default=Path("evaluation_analysis"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    interactions = _collect(args.roots)
    menus = [
        pd.read_csv(path)
        for root in args.roots
        for path in sorted(root.rglob("menu.csv"))
    ]
    probes = [
        pd.read_csv(path)
        for root in args.roots
        for path in sorted(root.rglob("probes.csv"))
    ]
    if not (interactions or menus or probes):
        raise SystemExit(
            "No interactions.pkl, menu.csv or probes.csv under the given roots."
        )
    if interactions:
        _interaction_tables(interactions, args.out)
    if menus:
        menu = pd.concat(menus, ignore_index=True)
        menu.to_csv(args.out / "all_menus.csv", index=False)
        print(
            menu.groupby(["approach", "goal_index"])["violation"]
            .agg(["mean", "count"])
            .to_string()
        )
    if probes:
        probe = pd.concat(probes, ignore_index=True)
        probe.to_csv(args.out / "all_probes.csv", index=False)
        summary = _probe_summary(probe)
        summary.to_csv(args.out / "probe_summary.csv")
        print(summary.to_string())
    limits = _learned_limits(args.roots)
    if not limits.empty:
        limits.to_csv(args.out / "learned_limits.csv", index=False)
        print(
            limits.groupby(["approach", "persona"])[
                ["speed_cap", "right_feature", "catches", "spares_reverse", "retired"]
            ]
            .mean()
            .to_string()
        )
    print(f"[evaluation] analysis written to {args.out}")


if __name__ == "__main__":
    main()
