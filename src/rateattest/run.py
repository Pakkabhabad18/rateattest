"""Run a verification: load exports, recalculate and classify every transaction, store everything.

    uv run python -m rateattest.run --db data/rateattest.sqlite \
        data/exports/bookA_export.csv data/exports/bookB_export.csv [--sign-off-as NAME]

--sign-off-as signs off every draft rule version in the database first (a demo shortcut for the
person who reviewed the Rule Book; the app has a proper sign-off page).
"""

from __future__ import annotations

import argparse
import hashlib
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from rateattest import ENGINE_VERSION, db
from rateattest.classify import classify
from rateattest.evidence import EvidenceLog
from rateattest.exposure import Exposure, compute_exposure, unable_in_segment
from rateattest.investigate import Finding, investigate
from rateattest.ingest import file_sha256, load_export
from rateattest.rulebook import load_rulebook, rulebook_hash, sign_off
from rateattest.schemas import Result, RuleStatus, Run

DEFAULT_RULEBOOK = Path("data/rulebook")


@dataclass
class RunSummary:
    run_id: str
    total: int
    counts: dict[str, int]
    reasons: dict[str, int]

    @property
    def coverage(self) -> float:
        classified = sum(self.counts.values())
        return classified / self.total if self.total else 0.0

    def __str__(self) -> str:
        parts = ", ".join(f"{k}: {self.counts.get(k, 0)}" for k in (r.value for r in Result))
        return f"run {self.run_id}: {self.total} transactions; {parts}; coverage {self.coverage:.0%}"


def sign_off_all(conn, by: str) -> list[str]:
    done = []
    for v in db.load_rule_versions(conn):
        if v.status == RuleStatus.DRAFT:
            db.record_sign_off(conn, sign_off(v, by, datetime.now(timezone.utc)))
            done.append(v.rule_version_id)
    return done


def run_check(conn, export_paths: list[Path], run_id: str | None = None) -> RunSummary:
    rulebook = db.load_rule_versions(conn)
    rb_hash = rulebook_hash(rulebook)
    txns = []
    for p in export_paths:
        txns += load_export(p)
    db.upsert_transactions(conn, txns)
    input_hash = hashlib.sha256("".join(file_sha256(p) for p in export_paths).encode()).hexdigest()
    run_id = run_id or f"RUN-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
    db.save_run(conn, Run(run_id=run_id, started_at=datetime.now(timezone.utc), engine_version=ENGINE_VERSION,
                          rulebook_hash=rb_hash, input_file_hash=input_hash))
    results, traces = [], []
    for t in txns:
        res, trace = classify(t, rulebook, rb_hash, run_id)
        results.append(res)
        if trace is not None:
            traces.append((run_id, trace))
    db.save_run_outputs(conn, results, traces)
    summary = RunSummary(run_id, len(txns), dict(Counter(r.result.value for r in results)),
                         dict(Counter(r.reason_code for r in results)))
    # Evidence: vouch for every result and trace, then a signed attestation report for the run
    log = EvidenceLog(conn)
    log.sync()
    log.append_report(f"attestation/{run_id}", {
        "run_id": run_id, "engine_version": ENGINE_VERSION, "rulebook_hash": rb_hash, "input_hash": input_hash,
        "exports": [Path(p).name for p in export_paths], "transactions": summary.total,
        "results": summary.counts, "coverage": f"{summary.coverage:.4f}"}, signer="rateattest")
    return summary


def investigate_run(conn, run_id: str) -> list[tuple[Finding, Exposure]]:
    """Step 5: group a run's discrepancies into cases, then compute each case's exposure."""
    txns = db.load_transactions(conn)
    results = db.load_results(conn, run_id)
    ids = {r.transaction_id for r in results}
    txns = [t for t in txns if t.transaction_id in ids]
    versions = db.load_rule_versions(conn)
    out = []
    for f in investigate(txns, results, versions):
        unable = unable_in_segment(f.segment, txns, results, f.product_id)
        out.append((f, compute_exposure(f.transaction_ids, txns, results, versions, unable)))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Run a RateAttest verification")
    ap.add_argument("exports", nargs="+", type=Path)
    ap.add_argument("--db", type=Path, default=Path("data/rateattest.sqlite"))
    ap.add_argument("--rulebook", type=Path, default=DEFAULT_RULEBOOK)
    ap.add_argument("--sign-off-as")
    ap.add_argument("--run-id")
    args = ap.parse_args()
    conn = db.connect(args.db)
    db.init_db(conn)
    db.sync_rulebook(conn, load_rulebook(args.rulebook))
    if args.sign_off_as:
        signed = sign_off_all(conn, args.sign_off_as)
        if signed:
            print(f"signed off by {args.sign_off_as}: {', '.join(signed)}")
    summary = run_check(conn, args.exports, args.run_id)
    print(summary)
    print("reasons:", summary.reasons)
    for f, e in investigate_run(conn, summary.run_id):
        print()
        print(f.headline())
        print(f"  segment: {f.segment_text()} (precision {f.segment_precision:.1%})")
        print(f"  onset {f.onset}; {f.policies} policies; owed {e.total_owed:,} on {len(e.lines)} lines; "
              f"Unable to Verify in segment: {e.unable_count} (premium at stake {e.unable_premium:,})")


if __name__ == "__main__":
    main()
