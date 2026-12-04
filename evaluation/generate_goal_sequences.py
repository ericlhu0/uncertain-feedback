"""Generate every persona's bound-transfer goal sequence by one acceptance rule."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.benchmarks.goal_sequences import (
    generate_goal_sequences,
    write_persona_config,
)
from uncertain_feedback.simulated_users import PERSONAS


def main() -> None:
    """Generate goal sequences from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mpc-config",
        type=Path,
        default=Path(
            "src/uncertain_feedback/planners/mpc/configs/mdm_llm_transfer.yaml"
        ),
    )
    parser.add_argument(
        "--personas",
        nargs="+",
        default=[
            name for name, user in PERSONAS.items() if user.bounds or user.speed_limits
        ],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--seed", type=int, default=0, help="Candidate draws")
    parser.add_argument("--later-goals", type=int, default=4)
    parser.add_argument("--max-candidates", type=int, default=200)
    parser.add_argument(
        "--n-clusters", type=int, default=4, help="feedback.uq.n_clusters written"
    )
    parser.add_argument("--workers", type=int, default=1, help="Personas at a time")
    parser.add_argument(
        "--judge-workers", type=int, default=1, help="Candidates judged at a time"
    )
    parser.add_argument(
        "--config-out",
        type=Path,
        default=Path("evaluation/conf/mpc_transfer_personas.yaml"),
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=Path("evaluation/conf/mpc_transfer_personas_manifest.json"),
    )
    args = parser.parse_args()
    manifest = generate_goal_sequences(
        args.mpc_config,
        args.personas,
        args.seeds,
        args.seed,
        args.later_goals,
        args.max_candidates,
        args.workers,
        args.judge_workers,
    )
    args.manifest_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    write_persona_config(args.mpc_config, args.config_out, manifest, args.n_clusters)
    for persona, entry in manifest["personas"].items():
        if not entry["complete"]:
            print(
                f"[goal_sequences] INCOMPLETE {persona}: {len(entry['goals'])} of "
                f"{args.later_goals + 1} goals in {entry['tried']} candidates"
            )


if __name__ == "__main__":
    main()
