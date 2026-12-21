"""One-command GreenLine demo in mock mode.

Runs all five scripted scenarios against the synthetic Solfield pack, checks
the expected governance decisions, and retests the corrected answers for the
trap scenario and the omitted-evidence scenario. No API key is needed.

Run:  python run_demo.py
      python run_demo.py --fresh     (delete the local demo database first)
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from greenline import config, db, ingest, pipeline  # noqa: E402
from greenline.demo_scripts import DEMO_SCENARIOS  # noqa: E402
from greenline.llm import get_provider  # noqa: E402
from greenline.schemas import RunResult  # noqa: E402


def resolve_template(template: str, passages) -> str | None:
    out = template
    for needle in re.findall(r"\[\[(.+?)\]\]", template):
        marker = None
        for p in passages:
            if needle.lower() in config.normalize_text(p.text).lower():
                marker = p.marker
                break
        if marker is None:
            return None
        out = out.replace(f"[[{needle}]]", f"[{marker}]")
    return out


def _print_run(label: str, run: RunResult) -> None:
    print(f"  {label} run #{run.meta.id}: {run.decision} ({run.severity})")
    for c in run.claims:
        score = f"{c.score:.1f}" if c.score is not None else "n/a"
        print(f"    claim: {c.claim.text[:110]}")
        print(
            f"      status={c.status} severity={c.severity} decision={c.decision} score={score} "
            f"changes={','.join(c.change_types) or 'none'} stage={c.remediation.failure_stage}"
        )
    for f in run.findings:
        print(f"    answer finding [{f.kind}] severity={f.severity} decision={f.decision} stage={f.failure_stage}")
        for c in f.conflicts:
            print(f"      conflict: {c.metric}: {c.value_a} vs {c.value_b}")


def _fail(msg: str, failures: list[str]) -> None:
    failures.append(msg)
    print(f"  EXPECTATION FAILED: {msg}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run the GreenLine mock-mode demo.")
    ap.add_argument("--db", default=os.environ.get("GREENLINE_DB") or str(ROOT / "data" / "greenline.db"))
    ap.add_argument("--fresh", action="store_true", help="delete the target database first")
    args = ap.parse_args(argv)

    db_path = Path(args.db)
    if args.fresh and db_path.exists():
        db_path.unlink()
    db.init_db(db_path)
    if not db.list_documents(db_path=db_path):
        print(f"Ingesting documents into {db_path} ...")
        ingest.ingest_all(reset=False, verbose=False, db_path=db_path)

    provider = get_provider()
    print("GreenLine demo")
    print(f"  database: {db_path}")
    print(f"  provider: {getattr(provider, 'name', '?')} | model: {getattr(provider, 'model', '?')} | mode: {getattr(provider, 'mode', '?')}")
    if getattr(provider, "mode", "mock") == "mock":
        print("  Mock mode uses deterministic fixtures and scripted scenarios. It demonstrates the harness, not live-model accuracy.")
    print()

    failures: list[str] = []
    for scenario in DEMO_SCENARIOS:
        key = scenario["key"]
        print(f"[{key}] {scenario['title']}")
        print(f"  question: {scenario['question']}")
        run = pipeline.run_pipeline(scenario["question"], provider=provider, db_path=db_path, save=True)
        _print_run("initial", run)

        if key == "use_of_proceeds":
            if run.decision != "block_and_escalate" or not any(c.status == "contradicted" for c in run.claims):
                _fail("trap answer should be contradicted and blocked", failures)
        elif key == "solar_share_conflict":
            if run.decision != "hold_for_review" or not any(c.conflicts for c in run.claims):
                _fail("conflicting documents should be shown as a conflict and held", failures)
        elif key in ("disbursed", "rooftop_exclusion"):
            if run.decision != "release" or not all(c.status == "supported" for c in run.claims):
                _fail("faithful answer should be supported and released", failures)
        elif key == "solar_and_co2":
            if run.decision != "hold_for_review" or not any(f.kind == "omission" for f in run.findings):
                _fail("omitted evidence should produce an omission finding and hold", failures)

        corrected = scenario.get("corrected_answer")
        if corrected:
            resolved = resolve_template(corrected, run.passages)
            if resolved is None:
                _fail("corrected answer template could not be resolved from retrieved passages", failures)
                print()
                continue
            print(f"  retest with corrected answer: {resolved}")
            new_run = pipeline.retest(run.meta.id, resolved, provider=provider, db_path=db_path)
            _print_run("retest", new_run)
            rows = db.get_run_findings(run.meta.id, db_path=db_path)
            for row in rows:
                rem = row["result"].get("remediation", {})
                if rem.get("retest_run_id"):
                    print(
                        f"    original finding #{row['id']} ({row['kind']}/{row['status']}): "
                        f"retest={rem.get('retest_status', rem.get('status'))} -> run #{rem.get('retest_run_id')}"
                    )
            if key == "use_of_proceeds" and new_run.decision != "release":
                _fail("corrected trap answer should be released", failures)
            if key == "solar_and_co2":
                if any(f.kind == "omission" for f in new_run.findings):
                    _fail("corrected two-part answer should clear the omission finding", failures)
                if new_run.decision != "hold_for_review":
                    _fail("conflict between 54% and 62% remains and should still hold", failures)
        print()

    if failures:
        print(f"Demo completed with {len(failures)} failed expectation(s).")
        return 1
    print("All demo expectations passed.")
    print("Next: run `python scripts/run_eval.py` for the evaluation comparison, or `python app.py` and open http://127.0.0.1:5000.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
