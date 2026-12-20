from datetime import datetime, timezone
from pathlib import Path

import pytest

from insurer_sim.generate import generate
from rateattest import db
from rateattest.classify import classify
from rateattest.rulebook import load_rulebook, rulebook_hash, sign_off
from rateattest.run import run_check, sign_off_all
from scoring.score import score_run
from tests.test_hand_worked import loan, motor

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def book():
    return [sign_off(v, "test", datetime(2026, 12, 20, tzinfo=timezone.utc)) for v in load_rulebook(ROOT / "data" / "rulebook")]


def _c(book, txn):
    res, _ = classify(txn, book, rulebook_hash(book), "R")
    return res


def test_exact_match_is_verified(book):
    r = _c(book, loan("gold", 36, 200000, premium_charged="900"))
    assert (r.result, r.reason_code, r.difference) == ("Verified", "match", 0)


def test_hdfc_style_loading_is_a_discrepancy(book):
    r = _c(book, loan("gold", 36, 200000, premium_charged="1530"))
    assert (r.result, r.expected_premium, r.difference) == ("Discrepancy", 900, 630)
    assert "A-LOAN-IN-v1: approved premium is 900" in r.blocking_rule


def test_difference_inside_tolerance_is_rounding(book):
    r = _c(book, motor("T3", 45, "A", "Y", 0, "online", start="2024-03-01", premium_charged="613.85"))
    assert (r.result, r.reason_code) == ("Verified", "rounding")


def test_just_outside_tolerance_is_flagged(book):
    r = _c(book, motor("T3", 45, "A", "Y", 0, "online", start="2024-03-01", premium_charged="614.84"))
    assert r.result == "Discrepancy"


def _referred(**kw):
    t = motor("T1", 30, "B", "N", 1, "agent", **kw)  # standard premium 820.00 on v1
    return t.model_copy(update={"attributes": {**t.attributes, "uw_referral": "Y"}})


def test_documented_discretion_is_explained(book):
    r = _c(book, _referred(premium_charged="779.00"))  # 820 x 0.95
    assert (r.result, r.reason_code) == ("Verified", "explained")
    assert r.explanation == ["UW_DISCRETION factor 0.9500 reproduces 779.00 (B-MOTOR-CA-v1)"]


def test_discretion_outside_filed_range_is_flagged(book):
    r = _c(book, _referred(premium_charged="935.00"))  # 820 x 1.14: beyond 1.10
    assert r.result == "Discrepancy"
    assert "range 0.90-1.10 gives 738.00 to 902.00" in r.explanation[0]


def test_discretion_without_a_recorded_referral_is_flagged(book):
    r = _c(book, motor("T1", 30, "B", "N", 1, "agent", premium_charged="779.00"))
    assert r.result == "Discrepancy"
    assert "not applicable" in r.explanation[0]


def test_dropped_online_discount_is_not_explained_by_discretion(book):
    # 12% online discount removed: ratio 1/0.88 = 1.136, outside 0.90-1.10 even if referred
    t = motor("T1", 30, "B", "N", 1, "online", premium_charged="820.00")
    t = t.model_copy(update={"attributes": {**t.attributes, "uw_referral": "Y"}})
    assert _c(book, t).result == "Discrepancy"


def test_missing_data_is_never_a_discrepancy(book):
    r = _c(book, loan(None, 36, 200000, premium_charged="1530"))
    assert (r.result, r.missing, r.expected_premium) == ("Unable to Verify", ["loan_type"], None)


def test_endorsement_says_how_it_was_priced(book):
    t = motor("T2", 30, "B", "N", 1, "agent", start="2024-02-01", txn_type="endorsement", txn_date="2024-09-01",
              premium_charged="996.40")
    r = _c(book, t)
    assert r.result == "Verified" and "under B-MOTOR-CA-v2" in r.explanation[0]


# ---- end to end: generate, run, score against the hidden answer key ----


def test_full_run_scores_perfectly(tmp_path):
    generate(2026, tmp_path)
    conn = db.connect(tmp_path / "t.sqlite")
    db.init_db(conn)
    db.sync_rulebook(conn, load_rulebook(ROOT / "data" / "rulebook"))
    sign_off_all(conn, "test")
    exports = tmp_path / "data" / "exports"
    summary = run_check(conn, [exports / "bookA_export.csv", exports / "bookA_export_postfix.csv",
                               exports / "bookB_export.csv"], run_id="R-TEST")
    assert summary.coverage == 1.0
    metrics = score_run(conn, "R-TEST", tmp_path / "answer_key")
    assert metrics["false flags on look-alikes 5-8"] == 0
    assert metrics["pass"], metrics
    # A rerun on the same inputs gives the same results
    again = run_check(conn, [exports / "bookA_export.csv", exports / "bookA_export_postfix.csv",
                             exports / "bookB_export.csv"], run_id="R-TEST-2")
    assert again.counts == summary.counts
