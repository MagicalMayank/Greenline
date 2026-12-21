"""Build the draft-labelled evaluation dataset and write data/eval/dataset.json.

Run:  python scripts/build_eval_dataset.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from greenline.eval_dataset import DEFAULT_DATASET, DEFAULT_DB, build_dataset  # noqa: E402


def main() -> int:
    payload = build_dataset(out_path=DEFAULT_DATASET, db_path=DEFAULT_DB)
    print(f"Wrote {DEFAULT_DATASET.relative_to(ROOT)}")
    print(json.dumps(payload["counts"], indent=2))
    if not payload["labels_verified"]:
        print("Labels are DRAFT-GENERATED and UNVERIFIED. Do not quote them as ground truth.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
