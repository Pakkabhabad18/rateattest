"""Score a RateAttest run against the hidden answer key (proposal Table 10).

This is the ONLY code that reads answer_key/. It sits outside the product package.

    uv run python -m scoring.score --db data/rateattest.sqlite [--run RUN-ID]
"""

from __future__ import annotations

import argparse
import csv
import json
from decimal import Decimal
from pathlib import Path

from rateattest import db


def load_key(key_dir: Path) -> dict[str, dict]:
    with (key_dir / "transactions.csv").open() as fh:
        return {r["transaction_id"]: r for r in csv.DictReader(fh)}


def score_run(conn, run_id: str, key_dir: Path = Path("answer_key")) -> dict:
    key = load_key(key_dir)
    results = {r.transaction_id: r for r in db.load_results(conn, run_id)}
    rows = [key[t] for t in results]
    planted = [r for r in rows if r["expected_result"] == "Discrepancy"]
    lookalikes = [r for r in rows if r["scenario"] in {"5", "6", "7", "8", "14", "15"}]
    should_be_unable = [r for r in rows if r["expected_result"] == "Unable to Verify"]
    got = lambda r: results[r["transaction_id"]]

    found = sum(got(r).result == "Discrepancy" for r in planted)
    false_flags_lookalike = sum(got(r).result == "Discrepancy" for r in lookalikes)
    false_flags_all = sum(got(r).result == "Discrepancy" and r["expected_result"] != "Discrepancy" for r in rows)
    unable_right = sum(got(r).result == "Unable to Verify" and "|".join(got(r).missing) == r["missing"]
                       for r in should_be_unable)
    unable_extra = sum(got(r).result == "Unable to Verify" and r["expected_result"] != "Unable to Verify" for r in rows)
    priced = [r for r in rows if r["true_expected_premium"] and got(r).expected_premium is not None]
    exact = sum(got(r).expected_premium == Decimal(r["true_expected_premium"]) for r in priced)
    explained = sum(got(r).reason_code == "explained" for r in rows if r["scenario"] == "7")
    scenario7 = sum(r["scenario"] == "7" for r in rows)

    metrics = {
        "run_id": run_id,
        "transactions": len(rows),
        "coverage": f"{len(results)}/{len(rows)}",
        "recall (planted errors found)": f"{found}/{len(planted)}",
        "false flags on look-alikes (5-8, 14-15)": false_flags_lookalike,
        "false flags overall": false_flags_all,
        "Unable to Verify correct (and naming the right gap)": f"{unable_right}/{len(should_be_unable)}",
        "Unable to Verify on other rows": unable_extra,
        "expected premium exact": f"{exact}/{len(priced)}",
        "discretion explained (scenario 7)": f"{explained}/{scenario7}",
    }
    metrics["pass"] = (found == len(planted) and false_flags_all == 0 and unable_right == len(should_be_unable)
                       and unable_extra == 0 and exact == len(priced) and len(results) == len(rows))
    return metrics


def checked_policies(conn, run_id: str) -> set[str]:
    return {r[0] for r in conn.execute("SELECT DISTINCT t.policy_id FROM results r JOIN transactions t "
                                       "USING (transaction_id) WHERE r.run_id = ?", (run_id,))}


def score_investigation(findings, key_dir: Path = Path("answer_key"), policies: set[str] | None = None) -> dict:
    """Root cause, onset and refunds per planted case, against the answer key.

    The key also covers policies sold after the reported fix, which arrive in a later file. Pass `policies` (those
    the run checked) so refunds are compared only for data the run has seen.
    """
    cases = json.loads((key_dir / "cases.json").read_text())
    owed_key: dict[tuple[str, str], Decimal] = {}
    with (key_dir / "policy_refunds.csv").open() as fh:
        for r in csv.DictReader(fh):
            if policies is not None and r["policy_id"] not in policies:
                continue
            k = (r["cause"], r["policy_id"])
            owed_key[k] = owed_key.get(k, Decimal(0)) + Decimal(r["owed"])
    by_pattern = {f.pattern: (f, e) for f, e in findings}
    out = {}
    for cause, case in cases.items():
        if cause not in by_pattern:
            out[cause] = {"root cause": "MISSED"}
            continue
        f, e = by_pattern[cause]
        mine = e.by_policy()
        theirs = {p: v for (c, p), v in owed_key.items() if c == cause}
        wrong = sum(mine.get(p, Decimal(0)) != theirs.get(p, Decimal(0)) for p in set(mine) | set(theirs))
        out[cause] = {
            "root cause": "match",
            "onset (found / planted)": f"{f.onset} / {case['onset_date']}",
            "onset difference (days)": (f.onset - __import__("datetime").date.fromisoformat(case["onset_date"])).days,
            "refund total (found / key)": f"{e.total_owed} / {sum(theirs.values())}",
            "policies with a different refund": wrong,
        }
    extra = [f.pattern for f, _ in findings if f.pattern not in cases]
    out["unexpected cases"] = extra
    out["pass"] = (not extra and all(v.get("root cause") == "match" and v["onset difference (days)"] == 0
                                    and v["policies with a different refund"] == 0
                                    for k, v in out.items() if k in cases))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Score a run against the hidden answer key")
    ap.add_argument("--db", type=Path, default=Path("data/rateattest.sqlite"))
    ap.add_argument("--run")
    ap.add_argument("--key", type=Path, default=Path("answer_key"))
    args = ap.parse_args()
    conn = db.connect(args.db)
    run_id = args.run or conn.execute("SELECT run_id FROM runs ORDER BY started_at DESC LIMIT 1").fetchone()[0]
    print(json.dumps(score_run(conn, run_id, args.key), indent=2))
    from rateattest.run import investigate_run
    print(json.dumps(score_investigation(investigate_run(conn, run_id), args.key,
                                         checked_policies(conn, run_id)), indent=2, default=str))


if __name__ == "__main__":
    main()
