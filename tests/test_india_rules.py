"""India rule pack, worked by hand.

C-HEALTH-IN-v2 (from 2025-04-01): age 60-65, sum insured 10L = 45,900; zone Z2 x 1.00.
  - IRDAI senior cap (IRDAI/HLT/CIR/MISC/27/1/2025): a renewal at 60+ is at most prior x 1.10, rounded down.
  - Renewal premium may not be collected more than 90 days before the renewal date.
"""

from datetime import date, datetime, timezone
from decimal import Decimal

import pytest

from rateattest.classify import classify
from rateattest.investigate import match_patterns
from rateattest.rulebook import load_rulebook, rulebook_hash, select_version, sign_off
from rateattest.schemas import Result, Transaction

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def book():
    return [sign_off(v, "test", datetime(2026, 12, 20, tzinfo=timezone.utc))
            for v in load_rulebook(ROOT / "data" / "rulebook")]


def health(age, prior, charged, *, start="2025-06-01", txn_type="renewal", collected="2025-05-01", tier="10L"):
    s = date.fromisoformat(start)
    return Transaction(
        transaction_id="C-TEST", policy_id="C-P1", product_id="C-HEALTH", jurisdiction="IN", txn_type=txn_type,
        txn_date=s, term_start=s, term_end=s.replace(year=s.year + 1), channel="online",
        attributes={"age": str(age), "sum_insured_tier": tier, "zone": "Z2",
                    "prior_premium": None if prior is None else str(prior), "premium_collected_date": collected},
        premium_charged=Decimal(str(charged)), source_file="test.csv", source_row=1)


def _c(book, t):
    return classify(t, book, rulebook_hash(book), "R")[0]


def test_cap_binds_for_a_senior_renewal(book):
    # filed 45,900; cap = 32,800 x 1.10 = 36,080 -> approved 36,080
    r = _c(book, health(62, 32800, 36080))
    assert (r.result, r.reason_code, r.expected_premium) == (Result.VERIFIED, "match", Decimal("36080"))


def test_full_filed_rate_charged_to_a_senior_is_a_discrepancy(book):
    r = _c(book, health(62, 32800, 45900))
    assert r.result == Result.DISCREPANCY and r.difference == Decimal("9820")


def test_cap_rounds_down(book):
    # 32,805 x 1.10 = 36,085.5 -> cap 36,085 (never 36,086)
    assert _c(book, health(62, 32805, 36085)).expected_premium == Decimal("36085")


def test_cap_does_not_apply_under_60_or_to_new_business(book):
    assert _c(book, health(59, 23900, 25800)).expected_premium == Decimal("25800")  # 56-59 band, no cap
    assert _c(book, health(62, None, 45900, txn_type="new", collected=None)).expected_premium == Decimal("45900")


def test_missing_prior_premium_on_a_senior_renewal_is_unable_to_verify(book):
    r = _c(book, health(62, None, 36080))
    assert r.result == Result.UNABLE_TO_VERIFY and r.missing == ["prior_premium"]


def test_collected_exactly_90_days_early_is_fine_91_is_not(book):
    ok = _c(book, health(50, 18000, 18300, collected="2025-03-03"))  # 90 days before 2025-06-01
    early = _c(book, health(50, 18000, 18300, collected="2025-03-02"))  # 91 days
    assert ok.result == Result.VERIFIED
    assert (early.result, early.reason_code, early.difference) == (Result.DISCREPANCY, "collected_too_early", 0)
    assert "91 days" in early.blocking_rule


def test_missing_collection_date_on_a_renewal_is_unable_to_verify(book):
    r = _c(book, health(50, 18000, 18300, collected=None))
    assert r.result == Result.UNABLE_TO_VERIFY and r.missing == ["premium_collected_date"]


def test_investigator_names_the_missing_cap(book):
    t = health(62, 32800, 45900)
    rv = select_version(book, "C-HEALTH", "IN", t.term_start)
    assert {(m.pattern, m.detail) for m in match_patterns(t, rv, book)} >= {("cap_not_applied", "IRDAI_SENIOR_10PCT")}


def test_blocking_rule_names_the_irdai_cap(book):
    r = _c(book, health(62, 32800, 45900))
    assert "IRDAI/HLT/CIR/MISC/27/1/2025" in r.blocking_rule and "36080" in r.blocking_rule


def test_senior_cap_case_runs_end_to_end_with_interest(main_run):
    """Open the cap case, prepare the worksheet with 9% interest, approve it as a second person."""
    from rateattest.cases import CaseManager
    from rateattest import db
    from rateattest.run import investigate_run

    conn, _, _ = main_run
    cm = CaseManager(conn)
    finding = next(f for f, _ in investigate_run(conn, "R-MAIN") if f.pattern == "cap_not_applied")
    assert "age from 60 to" in finding.segment_text()
    case = cm.open_case("R-MAIN", finding)
    cm.start_review(case.case_id, "ravi")
    cm.confirm_cause(case.case_id, "ravi")
    results = db.load_results(conn, "R-MAIN")
    case = cm.prepare_remediation(case.case_id, "ravi", db.load_transactions(conn), results,
                                  db.load_rule_versions(conn), Decimal("0.09"), date(2026, 12, 31))
    ws = case.worksheet
    assert ws["total_refund"] == "24586370" and Decimal(ws["total_interest"]) > 0
    assert cm.approve_remediation(case.case_id, "meera").state == "remediation_approved"
