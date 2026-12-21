from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from rateattest.classify import classify
from rateattest.exposure import compute_exposure, owed_if_stopped_by
from rateattest.investigate import describe_segment, match_patterns as find_patterns
from rateattest.rulebook import load_rulebook, rulebook_hash, select_version, sign_off
from rateattest.run import investigate_run
from scoring.score import checked_policies, score_investigation
from tests.test_hand_worked import loan, motor

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def book():
    return [sign_off(v, "t", datetime(2026, 12, 20, tzinfo=timezone.utc)) for v in load_rulebook(ROOT / "data" / "rulebook")]


def _patterns(book, t):
    rv = select_version(book, t.product_id, t.jurisdiction, t.term_start)
    return {(m.pattern, m.detail) for m in find_patterns(t, rv, book)}


# ---- each failure pattern on a hand-made transaction ----


def test_unfiled_loading(book):
    assert ("unfiled_loading", "1.70") in _patterns(book, loan("gold", 36, 200000, premium_charged="1530"))


def test_stale_version(book):
    # term starts on the v3 date but was charged the v2 price 996.40 (hand-worked B6)
    t = motor("T2", 25, "B", "N", 1, "agent", start="2024-08-01", premium_charged="996.40")
    assert ("stale_version", "B-MOTOR-CA-v2") in _patterns(book, t)


def test_early_version(book):
    t = motor("T2", 25, "B", "N", 1, "agent", start="2024-07-31", premium_charged="709.44")
    assert ("early_version", "B-MOTOR-CA-v3") in _patterns(book, t)


def test_discount_dropped(book):
    # 820 x 0.88 = 721.60 approved; charged 820.00 = ONLINE discount missing
    t = motor("T1", 30, "B", "N", 1, "online", premium_charged="820.00")
    assert ("discount_dropped", "ONLINE") in _patterns(book, t)


def test_wrong_factor(book):
    t = motor("T3", 30, "B", "N", 1, "agent", premium_charged="1260.00")  # T3 priced with T4's 1260
    assert ("wrong_factor", "territory T3->T4") in _patterns(book, t)


def test_wrong_step_order(book):
    # Book B v3 hand-worked B4: 437.05 before the minimum. If the minimum is applied before the last
    # discount: 496.6445637 -> min 496.64 -> x 0.88 = 437.05
    t = motor("T3", 45, "A", "Y", 0, "online", start="2024-08-01", premium_charged="437.05")
    assert any(p == "wrong_step_order" for p, _ in _patterns(book, t))


def test_a_random_error_matches_no_pattern(book):
    assert _patterns(book, motor("T1", 30, "B", "N", 1, "agent", premium_charged="1003.17")) == set()


# ---- segment description ----


def test_segment_finds_the_simplest_rule(book):
    case = [loan(lt, 36, 200000, channel="bank", transaction_id=f"c{i}") for i, lt in enumerate(["gold", "personal"] * 5)]
    rest = ([loan(lt, 36, 200000, channel="bank", transaction_id=f"r{i}") for i, lt in enumerate(["home"] * 10)]
            + [loan("gold", 36, 200000, channel="agent", transaction_id=f"a{i}") for i in range(10)])
    seg, precision = describe_segment(case, case + rest)
    assert precision == 1.0
    assert {str(c) for c in seg} == {"channel = bank", "loan_type in {gold, personal}"}


# ---- exposure rules ----


def _run(book, txns):
    rs = [classify(t, book, rulebook_hash(book), "R")[0] for t in txns]
    return rs


def test_premium_owes_for_the_days_it_was_in_force(book):
    # $100 overcharged on the original premium, then a correct mid-term change at day 73 of 366
    new = motor("T1", 30, "B", "N", 1, "agent", start="2024-01-01", end="2025-01-01", premium_charged="969.20",
                transaction_id="N")  # v2 approved 869.20
    end = motor("T2", 30, "B", "N", 1, "agent", start="2024-01-01", end="2025-01-01", premium_charged="996.40",
                txn_type="endorsement", txn_date="2024-03-14", transaction_id="E")
    results = _run(book, [new, end])
    e = compute_exposure(["N"], [new, end], results, book)
    [line] = e.lines
    assert (line.in_force_days, line.term_days, line.owed) == (73, 366, Decimal("19.95"))  # 100 x 73/366 = 19.945


def test_cancelled_term_owes_on_premium_kept(book):
    new = loan("gold", 36, 200000, start="2017-04-01", end="2020-04-01", premium_charged="1530", transaction_id="N")
    can = loan("gold", 36, 200000, start="2017-04-01", end="2020-04-01", premium_charged="510",
               txn_type="cancellation", txn_date="2018-04-01", transaction_id="C")  # 1530 x 365/1096 = 509.5
    results = _run(book, [new, can])
    e = compute_exposure(["N", "C"], [new, can], results, book)
    [line] = e.lines
    assert (line.transaction_id, line.owed) == ("C", Decimal("210"))  # 510 kept - 300 approved kept
    # "caught early" dates the term by its sale (April 2017), not by the cancellation row a year later
    assert owed_if_stopped_by(e, [new, can], date(2017, 5, 1)) == (1, Decimal("210"))
    assert owed_if_stopped_by(e, [new, can], date(2017, 4, 1)) == (0, Decimal(0))


def test_undercharges_are_never_owed(book):
    t = loan("gold", 36, 200000, premium_charged="800", transaction_id="U")
    e = compute_exposure(["U"], [t], _run(book, [t]), book)
    assert e.lines == [] and len(e.undercharges) == 1 and e.total_owed == 0


def test_interest_is_simple_and_set_by_the_approver(book):
    t = loan("gold", 36, 200000, start="2024-01-01", end="2027-01-01", premium_charged="1530", transaction_id="I")
    e = compute_exposure(["I"], [t], _run(book, [t]), book, interest_rate=Decimal("0.10"), interest_to=date(2025, 1, 1))
    assert e.interest_for(e.lines[0]) == Decimal("63")  # 630 x 10% x 366/365 = 63.17 -> 63


@given(st.lists(st.integers(min_value=0, max_value=5000), min_size=1, max_size=20))
def test_total_is_the_sum_of_rounded_lines_and_never_negative(book, extras):
    txns = [loan("gold", 36, 200000, premium_charged=str(900 + x), transaction_id=f"T{i}", policy_id=f"P{i}")
            for i, x in enumerate(extras)]
    e = compute_exposure([t.transaction_id for t in txns], txns, _run(book, txns), book)
    assert e.total_owed == sum(l.owed for l in e.lines) == sum(Decimal(x) for x in extras if x > 1)
    assert all(l.owed > 0 for l in e.lines)


# ---- end to end against the answer key ----


def test_investigation_finds_every_planted_cause(full_run, main_run):
    conn, summary, out, _ = full_run
    findings = investigate_run(conn, "R-TEST")
    scored = score_investigation(findings, out / "answer_key")
    assert scored["pass"], scored
    headline = {f.pattern: f.headline() for f, _ in findings}
    assert headline["stale_version"].startswith("Stale rate version: 888 of 888")

    # the demo checks the three main exports only: policies sold after the fix must not count as refund errors
    conn, _, out = main_run
    main = score_investigation(investigate_run(conn, "R-MAIN"), out / "answer_key", checked_policies(conn, "R-MAIN"))
    assert main["pass"], main
    assert main["unfiled_loading"]["refund total (found / key)"] == "14776790 / 14776790"
