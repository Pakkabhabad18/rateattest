"""Remediation Case Manager: a fixed state machine with maker-checker approval.

    detected -> under_review -> cause_confirmed -> remediation_prepared -> remediation_approved
             -> fix_reported -> verification_passed -> closed
                                 \\-> verification_failed -> (fix reported again)
    under_review -> dismissed (needs a reason)

RateAttest enforces the order and records who did what in an append-only event log
(the database refuses to change or delete an event). The preparer of a refund worksheet can
never approve it, and an approval is tied to the exact worksheet it approved (by hash).
RateAttest never pays anyone: it exports the approved refund file for the insurer's own systems.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

from rateattest.evidence import EvidenceLog
from rateattest.exposure import Exposure, compute_exposure, unable_in_segment
from rateattest.investigate import Condition, Finding
from rateattest.schemas import ClassificationResult, RuleVersion, Transaction
from rateattest.verify import ForwardCheck, RefundCheck, forward_check, refund_check

CASE_SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    case_id       TEXT PRIMARY KEY,
    run_id        TEXT NOT NULL REFERENCES runs (run_id),
    product_id    TEXT NOT NULL,
    pattern       TEXT NOT NULL,
    state         TEXT NOT NULL,
    finding_json  TEXT NOT NULL,
    worksheet_json TEXT,
    worksheet_hash TEXT,
    created_at    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS case_events (
    case_id    TEXT NOT NULL REFERENCES cases (case_id),
    seq        INTEGER NOT NULL,
    at         TEXT NOT NULL,
    actor      TEXT NOT NULL,
    action     TEXT NOT NULL,
    from_state TEXT,
    to_state   TEXT NOT NULL,
    note       TEXT NOT NULL DEFAULT '',
    payload_json TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (case_id, seq)
);

CREATE TRIGGER IF NOT EXISTS case_events_no_update BEFORE UPDATE ON case_events
BEGIN SELECT RAISE(ABORT, 'case events are append-only'); END;
CREATE TRIGGER IF NOT EXISTS case_events_no_delete BEFORE DELETE ON case_events
BEGIN SELECT RAISE(ABORT, 'case events are append-only'); END;
"""

TRANSITIONS = {
    "start_review": ({"detected"}, "under_review"),
    "dismiss": ({"under_review"}, "dismissed"),
    "confirm_cause": ({"under_review"}, "cause_confirmed"),
    "prepare_remediation": ({"cause_confirmed"}, "remediation_prepared"),
    "approve_remediation": ({"remediation_prepared"}, "remediation_approved"),
    "report_fix": ({"remediation_approved", "verification_failed"}, "fix_reported"),
    "verification_passed": ({"fix_reported"}, "verification_passed"),
    "verification_failed": ({"fix_reported"}, "verification_failed"),
    "close": ({"verification_passed"}, "closed"),
}


class CaseError(ValueError):
    pass


class MakerCheckerError(CaseError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def finding_to_dict(f: Finding) -> dict:
    return {
        "case_key": f.case_key, "product_id": f.product_id, "pattern": f.pattern,
        "details": dict(f.details), "transaction_ids": f.transaction_ids, "reproduced": f.reproduced,
        "segment": [{"column": c.column, "values": list(c.values) if c.values is not None else None,
                     "start": c.start.isoformat() if c.start else None, "end": c.end.isoformat() if c.end else None,
                     "low": None if c.low is None else str(c.low), "high": None if c.high is None else str(c.high)}
                    for c in f.segment],
        "segment_precision": f.segment_precision, "onset": f.onset.isoformat() if f.onset else None,
        "policies": f.policies, "headline": f.headline(), "segment_text": f.segment_text(),
    }


def segment_from_dict(d: dict) -> list[Condition]:
    return [Condition(c["column"], tuple(c["values"]) if c["values"] is not None else None,
                      date.fromisoformat(c["start"]) if c["start"] else None,
                      date.fromisoformat(c["end"]) if c["end"] else None,
                      Decimal(c["low"]) if c.get("low") is not None else None,
                      Decimal(c["high"]) if c.get("high") is not None else None) for c in d["segment"]]


def worksheet_lines(e: Exposure) -> list[dict]:
    """One row per policy: the approved refund file. Amounts are strings (exact decimals)."""
    per_policy: dict[str, dict] = {}
    for line in e.lines:
        row = per_policy.setdefault(line.policy_id, {"policy_id": line.policy_id, "refund": Decimal(0),
                                                     "interest": Decimal(0), "lines": []})
        row["refund"] += line.owed
        row["interest"] += e.interest_for(line)
        row["lines"].append(f"{line.transaction_id}: charged {line.charged}, approved {line.approved}; "
                            f"{line.basis} = {line.owed}")
    out = []
    for p in sorted(per_policy):
        r = per_policy[p]
        out.append({"policy_id": p, "refund": str(r["refund"]), "interest": str(r["interest"]),
                    "total": str(r["refund"] + r["interest"]), "calculation": " | ".join(r["lines"])})
    return out


@dataclass
class Case:
    case_id: str
    run_id: str
    product_id: str
    pattern: str
    state: str
    finding: dict
    worksheet: dict | None
    worksheet_hash: str | None

    def approved_refunds(self) -> dict[str, Decimal]:
        if not self.worksheet:
            return {}
        return {r["policy_id"]: Decimal(r["total"]) for r in self.worksheet["rows"]}


class CaseManager:
    def __init__(self, conn: sqlite3.Connection, evidence: EvidenceLog | None = None):
        self.conn = conn
        conn.executescript(CASE_SCHEMA)
        conn.commit()
        self.evidence = evidence or EvidenceLog(conn)

    def _vouch(self) -> None:
        self.evidence.sync()

    # ---------------------------------------------------------------- reading

    def get(self, case_id: str) -> Case:
        r = self.conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
        if r is None:
            raise CaseError(f"no case {case_id}")
        return Case(r["case_id"], r["run_id"], r["product_id"], r["pattern"], r["state"],
                    json.loads(r["finding_json"]), json.loads(r["worksheet_json"]) if r["worksheet_json"] else None,
                    r["worksheet_hash"])

    def list(self) -> list[Case]:
        return [self.get(r["case_id"]) for r in self.conn.execute("SELECT case_id FROM cases ORDER BY case_id")]

    def events(self, case_id: str) -> list[dict]:
        return [dict(r) for r in self.conn.execute(
            "SELECT * FROM case_events WHERE case_id = ? ORDER BY seq", (case_id,))]

    # ---------------------------------------------------------------- writing

    def _event(self, case_id: str, actor: str, action: str, from_state: str | None, to_state: str,
               note: str = "", payload: dict | None = None) -> None:
        seq = self.conn.execute("SELECT COALESCE(MAX(seq), 0) + 1 FROM case_events WHERE case_id = ?",
                                (case_id,)).fetchone()[0]
        self.conn.execute(
            "INSERT INTO case_events (case_id, seq, at, actor, action, from_state, to_state, note, payload_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (case_id, seq, _now(), actor, action, from_state, to_state, note, _json(payload or {})))

    def _move(self, case_id: str, actor: str, action: str, note: str = "", payload: dict | None = None,
              **updates) -> Case:
        if not actor or not actor.strip():
            raise CaseError("every action needs a named person")
        case = self.get(case_id)
        allowed, to_state = TRANSITIONS[action]
        if case.state not in allowed:
            raise CaseError(f"cannot {action} a case in state '{case.state}'")
        with self.conn:
            sets = ", ".join(f"{k} = ?" for k in ["state", *updates])
            self.conn.execute(f"UPDATE cases SET {sets} WHERE case_id = ?", (to_state, *updates.values(), case_id))
            self._event(case_id, actor, action, case.state, to_state, note, payload)
        self._vouch()
        return self.get(case_id)

    def open_case(self, run_id: str, finding: Finding) -> Case:
        n = self.conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0] + 1
        case_id = f"CASE-{n:04d}"
        with self.conn:
            self.conn.execute(
                "INSERT INTO cases (case_id, run_id, product_id, pattern, state, finding_json, created_at) "
                "VALUES (?, ?, ?, ?, 'detected', ?, ?)",
                (case_id, run_id, finding.product_id, finding.pattern, _json(finding_to_dict(finding)), _now()))
            self._event(case_id, "rateattest", "detect", None, "detected", finding.headline())
        self._vouch()
        return self.get(case_id)

    def start_review(self, case_id: str, analyst: str) -> Case:
        return self._move(case_id, analyst, "start_review")

    def dismiss(self, case_id: str, analyst: str, reason: str) -> Case:
        if not reason.strip():
            raise CaseError("a dismissal needs a reason")
        return self._move(case_id, analyst, "dismiss", reason)

    def confirm_cause(self, case_id: str, analyst: str, note: str = "") -> Case:
        return self._move(case_id, analyst, "confirm_cause", note)

    def prepare_remediation(
        self, case_id: str, preparer: str, txns: list[Transaction], results: list[ClassificationResult],
        versions: list[RuleVersion], interest_rate: Decimal = Decimal(0), interest_to: date | None = None,
    ) -> Case:
        case = self.get(case_id)
        seg = segment_from_dict(case.finding)
        e = compute_exposure(case.finding["transaction_ids"], txns, results, versions,
                             unable_in_segment(seg, txns, results, case.product_id), interest_rate, interest_to)
        rows = worksheet_lines(e)
        worksheet = {
            "case_id": case_id, "prepared_by": preparer, "interest_rate": str(interest_rate),
            "interest_to": interest_to.isoformat() if interest_to else None,
            "rows": rows, "policies": len(rows), "total_refund": str(e.total_owed),
            "total_interest": str(e.total_interest), "total": str(e.total_owed + e.total_interest),
            "undercharges_not_billed": len(e.undercharges), "unable_to_verify_at_stake":
                {"count": e.unable_count, "premium": str(e.unable_premium)},
            "by_year": {str(k): str(v) for k, v in e.by_year.items()}, "input_hash": e.input_hash(),
        }
        wjson = _json(worksheet)
        whash = hashlib.sha256(wjson.encode()).hexdigest()
        return self._move(case_id, preparer, "prepare_remediation",
                          f"{len(rows)} policies, total {worksheet['total']}",
                          {"worksheet_hash": whash}, worksheet_json=wjson, worksheet_hash=whash)

    def approve_remediation(self, case_id: str, approver: str) -> Case:
        case = self.get(case_id)
        preparer = case.worksheet["prepared_by"]
        if approver.strip().lower() == preparer.strip().lower():
            raise MakerCheckerError(f"{approver} prepared this worksheet and cannot approve it")
        return self._move(case_id, approver, "approve_remediation", f"approved worksheet {case.worksheet_hash[:12]}",
                          {"worksheet_hash": case.worksheet_hash})

    def report_fix(self, case_id: str, reporter: str, fix_date: date, change_ref: str) -> Case:
        if not change_ref.strip():
            raise CaseError("a fix needs the insurer's change reference")
        return self._move(case_id, reporter, "report_fix", f"fixed from {fix_date} ({change_ref})",
                          {"fix_date": fix_date.isoformat(), "change_ref": change_ref})

    def fix_date(self, case_id: str) -> date:
        ev = [e for e in self.events(case_id) if e["action"] == "report_fix"]
        if not ev:
            raise CaseError("no fix reported")
        return date.fromisoformat(json.loads(ev[-1]["payload_json"])["fix_date"])

    def verify_fix(
        self, case_id: str, new_txns: list[Transaction], versions: list[RuleVersion],
        refunds_paid: list[tuple[str, Decimal]],
    ) -> tuple[Case, ForwardCheck, RefundCheck]:
        case = self.get(case_id)
        if case.state != "fix_reported":
            raise CaseError(f"cannot verify a case in state '{case.state}'")
        fwd = forward_check(case.pattern, case.product_id, segment_from_dict(case.finding),
                            self.fix_date(case_id), new_txns, versions)
        ref = refund_check(case.approved_refunds(), refunds_paid)
        payload = {
            "forward": {"status": fwd.status, "checked": fwd.checked, "still_wrong": fwd.still_wrong[:50],
                        "message": fwd.message},
            "refunds": {"status": ref.status, "approved_total": str(ref.approved_total),
                        "paid_total": str(ref.paid_total), "paid_correctly": ref.policies_paid_correctly,
                        "issues": [{**asdict(i), "approved": str(i.approved), "paid": str(i.paid)}
                                   for i in ref.issues]},
        }
        if fwd.status == "pending":
            note = fwd.message  # no state change: not enough evidence either way
            with self.conn:
                self._event(case_id, "rateattest", "verification_pending", case.state, case.state, note, payload)
            self._vouch()
            return self.get(case_id), fwd, ref
        passed = fwd.status == "passed" and ref.status == "passed"
        action = "verification_passed" if passed else "verification_failed"
        note = f"forward check {fwd.status}; refund check {ref.status} ({len(ref.issues)} issues)"
        return self._move(case_id, "rateattest", action, note, payload), fwd, ref

    def close(self, case_id: str, approver: str) -> Case:
        case = self.get(case_id)
        if case.worksheet and approver.strip().lower() == case.worksheet["prepared_by"].strip().lower():
            raise MakerCheckerError("the preparer cannot close the case")
        closed = self._move(case_id, approver, "close")
        # Signed case closure report: the whole story in one record
        self.evidence.append_report(f"case-report/{case_id}", {
            "case_id": case_id, "run_id": closed.run_id, "headline": closed.finding["headline"],
            "segment": closed.finding["segment_text"], "onset": closed.finding["onset"],
            "worksheet_hash": closed.worksheet_hash, "total": closed.worksheet["total"] if closed.worksheet else "0",
            "events": [{k: e[k] for k in ("seq", "at", "actor", "action", "to_state", "note")}
                       for e in self.events(case_id)]}, signer=approver)
        return closed

    def export_refund_file(self, case_id: str, path: str | Path) -> Path:
        case = self.get(case_id)
        if case.state in ("detected", "under_review", "cause_confirmed", "remediation_prepared", "dismissed"):
            raise CaseError("only an approved worksheet can be exported")
        path = Path(path)
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["policy_id", "refund", "interest", "total", "calculation"],
                               lineterminator="\n")
            w.writeheader()
            w.writerows(case.worksheet["rows"])
        return path
