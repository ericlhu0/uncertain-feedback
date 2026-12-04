"""Run Experiment 1's learning round on the kept, labelled pairs of a
``generate_ambiguous_pairs.py`` run (labels from ``label_ambiguous_pairs.py``).

    uv run python evaluation/run_pair_round.py --run outputs/exp1_pairs \\
        --out outputs/exp1_pilot --n-pairs 3

Per seed, pair, arm and persona: ``<out>/seed<k>/<pair>/<arm>/<a|b>/round.json``
(the utterance, question and answer or menu choice, learned limits) and
``heldout.json`` (the frozen limits on the held-out tasks); one row each in
``<out>/rows.csv``. Every OpenAI call is metered in ``<out>/api_cost.jsonl``;
the run stops starting pairs at ``--budget`` dollars. Needs ``OPENAI_API_KEY``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from evaluation.benchmarks.ambiguous_pairs import Task
from evaluation.benchmarks.pair_labels import shared_utterance
from evaluation.benchmarks.pair_round import ARMS, RULES, run_pair
from uncertain_feedback.llm.openai_model import OpenAIModel
from uncertain_feedback.llm.spend import SpendLedger
from uncertain_feedback.motion_generators import make_motion_generator


def main() -> None:
    """Parse arguments and run the rounds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", nargs="*", help="Default: the first --n-pairs")
    parser.add_argument("--n-pairs", type=int, default=3)
    parser.add_argument("--arms", nargs="*", default=list(ARMS), choices=ARMS)
    parser.add_argument("--seeds", nargs="*", type=int, default=[0])
    parser.add_argument("--rule", default="direction", choices=RULES)
    parser.add_argument(
        "--threshold", type=float, help="Least score of a pick; default per rule"
    )
    parser.add_argument(
        "--menus", type=Path, help="An earlier run's seed dir to take menus from"
    )
    parser.add_argument("--budget", type=float, default=2.0, help="Dollars")
    parser.add_argument("--workers", type=int, default=30)
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument(
        "--config-dir", type=Path, default=Path("evaluation/conf/exp1_care_tasks")
    )
    args = parser.parse_args()
    run, out, config_dir = (p.resolve() for p in (args.run, args.out, args.config_dir))
    menus = args.menus.resolve() if args.menus else None
    threshold = RULES[args.rule][1] if args.threshold is None else args.threshold
    out.mkdir(parents=True, exist_ok=True)
    ledger = SpendLedger(out / "api_cost.jsonl", args.budget)
    ledger.meter_all()
    names = (
        args.pairs
        or [
            p["pair"]
            for p in json.loads((run / "summary.json").read_text())["pairs"]
            if shared_utterance(
                json.loads((run / p["pair"] / "labels.json").read_text())
            )
        ][: args.n_pairs]
    )
    llm = OpenAIModel(args.model, "You answer briefly.")
    rows = []
    for seed in args.seeds:
        gen = None
        if "mdm" in args.arms and menus is None:
            cfg = Task.load(names[0].rsplit("_", 1)[0], config_dir).cfg
            gen = make_motion_generator(cfg.motion_generator, None, seed=seed)
        for name in names:
            if ledger.exhausted:
                print(f"budget ${args.budget:.2f} spent; stopping")
                break
            rows += [
                {"seed": seed, "rule": args.rule, **row}
                for row in run_pair(
                    run / name,
                    args.arms,
                    seed,
                    out / f"seed{seed}",
                    config_dir,
                    gen,
                    llm,
                    args.rule,
                    threshold,
                    args.workers,
                    menus,
                )
            ]
            pd.DataFrame(rows).to_csv(out / "rows.csv", index=False)
            print(f"{name} done; spent ${ledger.total:.4f}", flush=True)
    if rows:
        print(pd.DataFrame(rows).drop(columns=["utterance", "persona"]).to_string())
    print(f"spent ${ledger.total:.4f}")


if __name__ == "__main__":
    main()
