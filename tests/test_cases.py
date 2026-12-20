import json
import sqlite3
from datetime import date
from decimal import Decimal

import pytest

from rateattest import db
from rateattest.cases import CaseError, CaseManager, MakerCheckerError
from rateattest.ingest import load_export
from rateattest.run import investigate_run
from rateattest.verify import load_refunds_paid, refund_check


@pytest.fixture(scope="module")
def ctx(main_run):
    conn, summary, out = main_run
    cm = CaseManager(conn)
    findings = {f.pattern: f for f, _ in investigate_run(conn, "R-MAIN")}
    cases = {p: cm.open_case("R-MAIN", f) for p, f in findings.items()}
    txns = db.load_transactions(conn)
    results = db.load_results(conn, "R-MAIN")
    versions = db.load_rule_versions(conn)
    return cm, cases, txns, results, versions, out


def test_cases_open_in_detected(ctx):
    cm, cases, *_ = ctx
    assert set(cases) == {"unfiled_loading", "discount_dropped", "stale_version", "wrong_factor", "cap_not_applied",
                          "early_collection"}
    assert all(c.state == "detected" for c in cases.values())


def test_steps_cannot_be_skipped(ctx):
    cm, cases, txns, results, versions, _ = ctx
    cid = cases["wrong_factor"].case_id
    with pytest.raises(CaseError, match="cannot confirm_cause"):
        cm.confirm_cause(cid, "asha")
    with pytest.raises(CaseError, match="cannot prepare_remediation"):
        cm.prepare_remediation(cid, "asha", txns, results, versions)


def test_dismissal_needs_a_reason(ctx):
    cm, cases, *_ = ctx
    cid = cases["discount_dropped"].case_id
    cm.start_review(cid, "asha")
    with pytest.raises(CaseError, match="reason"):
        cm.dismiss(cid, "asha", "  ")


def test_events_are_append_only(ctx):
    cm, cases, *_ = ctx
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        cm.conn.execute("UPDATE case_events SET actor = 'someone' WHERE seq = 1")
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        cm.conn.execute("DELETE FROM case_events")


def test_hdfc_case_end_to_end_with_failed_verification(ctx):
    cm, cases, txns, results, versions, out = ctx
    cid = cases["unfiled_loading"].case_id
    cm.start_review(cid, "asha")
    cm.confirm_cause(cid, "asha", "unfiled loading confirmed with pricing owner")
    case = cm.prepare_remediation(cid, "ravi", txns, results, versions)
    assert case.worksheet["total"] == "14776790"  # Rs 1,47,76,790: the answer key's total for the main book
    with pytest.raises(MakerCheckerError):
        cm.approve_remediation(cid, "ravi")  # the preparer cannot approve
    case = cm.approve_remediation(cid, "meera")
    assert case.state == "remediation_approved"
    refund_file = cm.export_refund_file(cid, out / "refunds_approved.csv")
    assert refund_file.read_text().count("\n") == case.worksheet["policies"] + 1

    cm.report_fix(cid, "it.team", date(2025, 10, 1), "CHG-4471")
    post = load_export(out / "data" / "exports" / "bookA_export_postfix.csv")
    paid = load_refunds_paid(out / "data" / "exports" / "bookA_refunds_paid.csv")
    case, fwd, ref = cm.verify_fix(cid, post, versions, paid)
    assert case.state == "verification_failed"
    assert fwd.status == "failed" and len(fwd.still_wrong) == 44  # security loans still loaded after the fix
    planted = json.loads((out / "answer_key" / "cases.json").read_text())["unfiled_loading"]["refund_export_planted_errors"]
    found = {i.kind: i.policy_id for i in ref.issues}
    assert found == {"missed": planted["missed"], "short": planted["short_by_100"],
                     "duplicate": planted["duplicate"], "not_on_approved_list": planted["not_on_approved_list"]}
    with pytest.raises(CaseError):
        cm.close(cid, "meera")  # cannot close a failed case


def test_book_b_case_closes_after_clean_verification(ctx):
    cm, cases, txns, results, versions, out = ctx
    cid = cases["stale_version"].case_id
    cm.start_review(cid, "asha")
    cm.confirm_cause(cid, "asha")
    cm.prepare_remediation(cid, "ravi", txns, results, versions)
    cm.approve_remediation(cid, "meera")
    cm.report_fix(cid, "it.team", date(2024, 12, 1), "CHG-2290")
    paid = load_refunds_paid(out / "data" / "exports" / "bookB_refunds_paid.csv")
    book_b = [t for t in txns if t.product_id == "B-MOTOR"]
    case, fwd, ref = cm.verify_fix(cid, book_b, versions, paid)
    assert (fwd.status, ref.status, case.state) == ("passed", "passed", "verification_passed")
    with pytest.raises(MakerCheckerError):
        cm.close(cid, "ravi")
    assert cm.close(cid, "meera").state == "closed"
    actions = [e["action"] for e in cm.events(cid)]
    assert actions == ["detect", "start_review", "confirm_cause", "prepare_remediation", "approve_remediation",
                       "report_fix", "verification_passed", "close"]


def test_too_few_new_transactions_is_pending_not_a_pass(ctx):
    cm, cases, txns, results, versions, out = ctx
    cid = cases["wrong_factor"].case_id
    cm.start_review(cid, "asha")
    cm.confirm_cause(cid, "asha")
    cm.prepare_remediation(cid, "ravi", txns, results, versions)
    cm.approve_remediation(cid, "meera")
    cm.report_fix(cid, "it.team", date(2025, 12, 30), "CHG-9")
    book_b = [t for t in txns if t.product_id == "B-MOTOR"]
    case, fwd, _ = cm.verify_fix(cid, book_b, versions, [])
    assert fwd.status == "pending" and case.state == "fix_reported"


def test_refund_check_categories():
    approved = {"P1": Decimal("100"), "P2": Decimal("50"), "P3": Decimal("70"), "P4": Decimal("10")}
    paid = [("P1", Decimal("100")), ("P2", Decimal("40")), ("P3", Decimal("70")), ("P3", Decimal("70")),
            ("P9", Decimal("5")), ("P4", Decimal("11"))]
    r = refund_check(approved, paid)
    assert {(i.kind, i.policy_id) for i in r.issues} == {("short", "P2"), ("duplicate", "P3"),
                                                         ("not_on_approved_list", "P9"), ("excess", "P4")}
    assert r.policies_paid_correctly == 1 and r.status == "failed"
    assert refund_check({"P1": Decimal("1")}, []).issues[0].kind == "missed"
