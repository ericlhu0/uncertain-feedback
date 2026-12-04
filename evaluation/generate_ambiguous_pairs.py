"""Build Experiment 1's ambiguous persona pairs, a quota of kept pairs per type."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from evaluation.benchmarks.ambiguous_pairs import (
    CARE_TASKS,
    PAIR_TYPES,
    PairConfig,
    build_quota,
    summarize,
)


def main() -> None:
    """Construct until each pair type has its quota of kept pairs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--quota", type=int, default=5, help="Kept pairs per type")
    parser.add_argument(
        "--max-attempts", type=int, default=60, help="Attempts per type at most"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--tasks", nargs="+", default=list(CARE_TASKS))
    parser.add_argument("--pair-types", nargs="+", default=list(PAIR_TYPES))
    parser.add_argument(
        "--config-dir", type=Path, default=Path("evaluation/conf/exp1_care_tasks")
    )
    parser.add_argument("--correction-seeds", type=int, default=8)
    parser.add_argument("--heldout-per-task", type=int, default=10)
    parser.add_argument(
        "--min-gap", type=float, default=0.3, help="End-pose gap (rad) a pair needs"
    )
    parser.add_argument(
        "--speed-notice",
        choices=("mean", "every_step"),
        default="every_step",
        help="Speed personas notice a cap when the 5-step mean, or every step, is over it",
    )
    parser.add_argument(
        "--speed-floor-scale",
        type=float,
        default=1.0,
        help="Multiplies the lowest cap a speed persona may get",
    )
    parser.add_argument(
        "--oracle-speed-window",
        type=int,
        default=5,
        help="Steps a speed persona's oracle averages its cap over (1 = every step)",
    )
    parser.add_argument(
        "--min-speed-gap",
        type=float,
        default=0.4,
        help="Speed gap a pair with a speed persona may pass on instead of the end-pose gap",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cfg = PairConfig(
        correction_seeds=args.correction_seeds,
        heldout_per_task=args.heldout_per_task,
        min_gap=args.min_gap,
        speed_notice=args.speed_notice,
        speed_floor_scale=args.speed_floor_scale,
        oracle_speed_window=args.oracle_speed_window,
        min_speed_gap=args.min_speed_gap,
    )
    rows = build_quota(
        args.tasks,
        args.pair_types,
        args.quota,
        args.max_attempts,
        args.seed,
        args.config_dir,
        args.out,
        cfg,
        args.workers,
    )
    summary = summarize(rows, args.out, args.config_dir)
    (args.out / "summary.json").write_text(
        json.dumps(
            {"config": asdict(cfg), "rows": rows, **summary}, indent=1, default=float
        )
    )
    print(
        json.dumps({k: summary[k] for k in ("funnel", "by_type", "by_kinds")}, indent=1)
    )
    for pair in summary["pairs"]:
        print(json.dumps(pair, default=float))


if __name__ == "__main__":
    main()
