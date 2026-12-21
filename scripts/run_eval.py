"""Build (if needed) and run the draft-labelled evaluation comparison.

Run:  python scripts/run_eval.py
      python scripts/run_eval.py --rebuild
      python scripts/run_eval.py --dataset data/eval/dataset.json --db data/greenline.db

The report is stored in the local SQLite evals table (shown on /evaluation) and
written to data/eval/report.json and data/eval/report.md. In mock mode the
numbers demonstrate the harness only and are not accuracy claims about a live
model. Set GREENLINE_PROVIDER=openai and GREENLINE_API_KEY to use a live model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from greenline import db, eval_dataset, eval_runner  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the GreenLine evaluation comparison.")
    ap.add_argument("--dataset", default=str(eval_dataset.DEFAULT_DATASET), help="path to dataset.json")
    ap.add_argument("--db", default=str(eval_dataset.DEFAULT_DB), help="SQLite database path")
    ap.add_argument("--out", default=str(eval_dataset.DEFAULT_DATASET.parent), help="directory for report.json and report.md")
    ap.add_argument("--rebuild", action="store_true", help="rebuild the draft dataset before evaluating")
    ap.add_argument("--no-save", action="store_true", help="do not insert the report into the evals table")
    args = ap.parse_args(argv)

    dataset_path = Path(args.dataset)
    db_path = Path(args.db)
    if args.rebuild or not dataset_path.exists():
        payload = eval_dataset.build_dataset(out_path=dataset_path, db_path=db_path)
        print(f"Rebuilt draft dataset: {payload['counts']}")
        if not payload["labels_verified"]:
            print("Labels are DRAFT-GENERATED and UNVERIFIED.")

    result = eval_runner.run_eval(
        dataset_path=dataset_path,
        db_path=db_path,
        out_dir=args.out,
        save=not args.no_save,
    )
    report = result["report"]
    print(result["markdown"])
    print(f"Dataset: {dataset_path}")
    if result["eval_id"]:
        print(f"Saved report #{result['eval_id']} to {db_path} (visible at /evaluation).")
    print(f"Wrote {Path(args.out) / 'report.json'} and {Path(args.out) / 'report.md'}")
    # concise machine-readable footer
    print("SUMMARY " + json.dumps({
        "mode": report["mode"],
        "dataset_sha": report["dataset_sha"][:16],
        "labels_verified": report["labels_verified"],
        "methods": {
            m: {
                "precision": report["methods"][m]["precision"],
                "recall": report["methods"][m]["recall"],
                "flagged": report["methods"][m]["flagged"],
                "total": report["methods"][m]["total"],
                "missed_severe": report["methods"][m]["missed_severe"],
                "false_positives": report["methods"][m]["false_positives"],
                "false_negatives": report["methods"][m]["false_negatives"],
            }
            for m in eval_runner.METHOD_KEYS
        },
    }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
