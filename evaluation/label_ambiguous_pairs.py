"""Label every kept pair of a ``generate_ambiguous_pairs.py`` run (Experiment 1 step 5).

    uv run python evaluation/label_ambiguous_pairs.py --run outputs/exp1_pairs

Writes ``<pair>/labels.json`` (each persona's labels and the judge's verdict),
``<pair>/label_<a|b>.png`` (the image each labeler saw) and
``<run>/labels_summary.json``; meters spend in ``<run>/api_cost.jsonl`` and stops
at ``--budget`` dollars. Needs ``OPENAI_API_KEY``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation.benchmarks.ambiguous_pairs import Task
from evaluation.benchmarks.pair_labels import label_pair
from uncertain_feedback.llm.openai_model import OpenAIModel
from uncertain_feedback.llm.spend import SpendLedger


def main() -> None:
    """Parse arguments and label the run's kept pairs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--n-labels", type=int, default=4)
    parser.add_argument("--budget", type=float, default=1.0, help="Dollars")
    parser.add_argument(
        "--config-dir", type=Path, default=Path("evaluation/conf/exp1_care_tasks")
    )
    args = parser.parse_args()
    ledger = SpendLedger(args.run / "api_cost.jsonl", args.budget)
    labeler = ledger.meter(
        OpenAIModel(args.model, "You answer with short spoken sentences, one per line.")
    )
    judge = ledger.meter(OpenAIModel(args.model, "You answer with JSON only."))
    summary = json.loads((args.run / "summary.json").read_text())
    results = {}
    for pair in summary["pairs"]:
        if ledger.exhausted:
            print(f"budget ${args.budget:.2f} spent; stopping")
            break
        task = Task.load(pair["pair"].rsplit("_", 1)[0], args.config_dir)
        results[pair["pair"]] = label_pair(
            args.run / pair["pair"], task, labeler, judge, args.n_labels
        )
        print(pair["pair"], json.dumps(results[pair["pair"]]["judge"]))
    (args.run / "labels_summary.json").write_text(json.dumps(results, indent=1))
    print(f"spent ${ledger.total:.4f}")


if __name__ == "__main__":
    main()
