"""22 premiums worked out step by step from the filed tables. The engine must match every one exactly.

This is the answer to "how do you know the engine is right?". Each case shows its arithmetic so
anyone can redo it with a calculator.

Book A (data/rulebook/A-LOAN-IN-v1.json): premium = rate per 1,000 x sum insured / 1,000,
minimum Rs 250, round half-up to Rs 1. Bands: 1-36 months 0-3y, 37-60 3-5y, 61-120 5-10y.

Book B (data/rulebook/B-MOTOR-CA-v1..v3.json): base by territory x age factor x score factor,
then discounts MULTI_POLICY 10%, SAFE_DRIVER 15% (0 claims), ONLINE 12%, in that order;
minimum $450; round half-up to the cent. Version chosen by term start.
"""

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from rateattest.recalc import Unverifiable, recalculate
from rateattest.rulebook import load_rulebook, rulebook_hash, sign_off
from rateattest.schemas import Transaction

ROOT = Path(__file__).resolve().parents[1]
SIGNED_AT = datetime(2026, 12, 20, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def book():
    return [sign_off(v, "test", SIGNED_AT) for v in load_rulebook(ROOT / "data" / "rulebook")]


def loan(lt, months, si, start="2018-06-15", end="2021-06-15", **kw):
    d = dict(transaction_id="X", policy_id="P", product_id="A-LOAN", jurisdiction="IN", txn_type="new",
             txn_date=start, term_start=start, term_end=end, channel="bank",
             attributes={"loan_type": lt, "tenure_months": str(months), "sum_insured": str(si)},
             premium_charged="0", source_file="hand", source_row=1)
    d.update(kw)
    return Transaction.model_validate(d)


def motor(terr, age, score, multi, claims, sale, start="2023-03-01", end=None, **kw):
    if end is None:
        y, m, dd = start.split("-")
        end = f"{int(y) + 1}-{m}-{dd}"
    d = dict(transaction_id="X", policy_id="P", product_id="B-MOTOR", jurisdiction="CA", txn_type="new",
             txn_date=start, term_start=start, term_end=end, channel=sale,
             attributes={"territory": terr, "driver_age": str(age), "score_band": score, "multi_policy": multi,
                         "claims_3y": str(claims), "sale_channel": sale, "uw_referral": "N"},
             premium_charged="0", source_file="hand", source_row=1)
    d.update(kw)
    return Transaction.model_validate(d)


HAND_WORKED = [
    # ---- Book A ----
    ("A1 gold 36m 2,00,000", loan("gold", 36, 200000), "900"),  # 4.50 x 200 = 900.00
    ("A2 minimum premium", loan("gold", 6, 50000), "250"),  # 4.50 x 50 = 225 -> min 250
    ("A3 gold 3-5y band", loan("gold", 60, 120000), "750"),  # 6.25 x 120 = 750
    ("A4 personal 24m", loan("personal", 24, 1427000), "7278"),  # 5.10 x 1427 = 7277.70 -> 7278
    ("A5 personal 60m", loan("personal", 60, 333333), "2333"),  # 7.00 x 333.333 = 2333.331 -> 2333
    ("A6 security 12m", loan("security", 12, 100000), "320"),  # 3.20 x 100 = 320
    ("A7 security under minimum", loan("security", 36, 77000), "250"),  # 3.20 x 77 = 246.40 -> 250
    ("A8 home 10y", loan("home", 120, 7500000), "38250"),  # 5.10 x 7500 = 38250
    ("A9 home first month of 5-10y", loan("home", 61, 1000500), "5103"),  # 5.10 x 1000.5 = 5102.55 -> 5103
    ("A10 business 37m", loan("business", 37, 250100), "1651"),  # 6.60 x 250.1 = 1650.66 -> 1651
    ("A11 exact half rounds up", loan("gold", 12, 101000), "455"),  # 4.50 x 101 = 454.5 -> 455 (banker's: 454)
    # A12: cancelled after 365 of 1,096 days (2017-04-01 to 2020-04-01 includes 29 Feb 2020)
    #      900 x 365 / 1096 = 299.726... -> 300
    ("A12 cancellation pro rata",
     loan("gold", 36, 200000, start="2017-04-01", end="2020-04-01", txn_type="cancellation", txn_date="2018-04-01"),
     "300"),
    # ---- Book B ----
    ("B1 v1 plain", motor("T1", 30, "B", "N", 1, "agent"), "820.00"),  # 820 x 1 x 1
    ("B2 young driver, poor score", motor("T5", 20, "D", "N", 2, "phone"), "3970.10"),  # 1480 x 1.85 x 1.45
    # B3: 1166 x 0.92 = 1072.72; x 0.85 = 911.812; x 0.90 = 820.6308; x 0.85 = 697.53618;
    #     x 0.88 = 613.8318384 -> 613.83
    ("B3 v2 all three discounts", motor("T3", 45, "A", "Y", 0, "online", start="2024-03-01"), "613.83"),
    # B4: same driver on v3: 830.19 x 0.92 x 0.85 x 0.90 x 0.85 x 0.88 = 437.047... -> minimum 450.00
    ("B4 v3 rate cut hits minimum", motor("T3", 45, "A", "Y", 0, "online", start="2024-08-01"), "450.00"),
    # B5: 618.87 x 1.15 = 711.7005; x 1.20 = 854.0406; x 0.85 = 725.93451 -> 725.93
    ("B5 v3 senior", motor("T1", 70, "C", "N", 0, "agent", start="2024-09-10"), "725.93"),
    ("B6 last day of v2", motor("T2", 25, "B", "N", 1, "agent", start="2024-07-31"), "996.40"),
    ("B7 first day of v3", motor("T2", 25, "B", "N", 1, "agent", start="2024-08-01"), "709.44"),
    # B8: 1260 x 0.92 = 1159.2; x 0.90 = 1043.28; x 0.88 = 918.0864 -> 918.09 (age 64 still 40-64)
    ("B8 age 64 band edge", motor("T4", 64, "B", "Y", 1, "online"), "918.09"),
    # B9: 1260 x 1.15 = 1449; x 0.90 = 1304.1; x 0.88 = 1147.608 -> 1147.61 (age 65 is 65+)
    ("B9 age 65 band edge", motor("T4", 65, "B", "Y", 1, "online"), "1147.61"),
    # B10: mid-term change on 2024-09-01 of a term that started 2024-02-01: priced on v2 (term start),
    #      not v3, so 996.40 and not 709.44
    ("B10 endorsement keeps term's version",
     motor("T2", 30, "B", "N", 1, "agent", start="2024-02-01", txn_type="endorsement", txn_date="2024-09-01"),
     "996.40"),
]


@pytest.mark.parametrize("name,txn,expected", HAND_WORKED, ids=[h[0] for h in HAND_WORKED])
def test_engine_matches_hand_worked_premium(book, name, txn, expected):
    trace = recalculate(txn, book, rulebook_hash(book))
    assert not isinstance(trace, Unverifiable), trace
    assert trace.expected_premium == Decimal(expected)
    assert str(trace.expected_premium) == expected  # same digits, no stray precision


def test_there_are_at_least_20_hand_worked_cases():
    assert len(HAND_WORKED) >= 20


def test_trace_explains_each_step(book):
    trace = recalculate(HAND_WORKED[14][1], book, rulebook_hash(book))  # B3
    ops = [s.op for s in trace.steps]
    assert ops == ["derive_band", "base_rate", "factor", "factor", "discount", "discount", "discount",
                   "minimum_premium", "round"]
    assert trace.rule_version_id == "B-MOTOR-CA-v2"
    assert "territory T3" in trace.steps[1].inputs["source"]  # cites the filed table cell
    assert all(s.rule_ref.startswith("B-MOTOR-CA-v2#") for s in trace.steps)


# ---- cases the engine must refuse to price (they become Unable to Verify) ----


@pytest.mark.parametrize(
    "txn,reason,missing",
    [
        (loan(None, 36, 200000), "missing_attribute", ["loan_type"]),
        (loan("car", 36, 200000), "invalid_attribute", ["no filed rate for {'loan_type': 'car', 'tenure_band': '0-3y'}"]),
        (loan("gold", 121, 200000), "invalid_attribute", ["tenure_months=121 is outside the filed bands"]),
        (loan("gold", "abc", 200000), "invalid_attribute", ["tenure_months='abc' is not a number"]),
        (motor("T1", 30, "B", "N", 1, "agent", start="2022-12-15"), "no_rule_for_date",
         ["signed-off rule for B-MOTOR/CA on 2022-12-15"]),
        (motor("T9", 30, "B", "N", 1, "agent"), "invalid_attribute", ["no filed rate for {'territory': 'T9'}"]),
        (motor("T1", 17, "B", "N", 1, "agent"), "invalid_attribute", ["driver_age=17 is outside the filed bands"]),
    ],
)
def test_engine_refuses_to_guess(book, txn, reason, missing):
    out = recalculate(txn, book, rulebook_hash(book))
    assert isinstance(out, Unverifiable)
    assert (out.reason_code, out.missing) == (reason, missing)


def test_unsigned_rule_is_not_used():
    drafts = load_rulebook(ROOT / "data" / "rulebook")
    out = recalculate(loan("gold", 36, 200000), drafts, rulebook_hash(drafts))
    assert isinstance(out, Unverifiable) and out.reason_code == "rule_not_signed_off"
    assert out.missing == ["sign-off of A-LOAN-IN-v1"]
