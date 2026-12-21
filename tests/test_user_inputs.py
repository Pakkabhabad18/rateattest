"""User-supplied inputs: uploaded exports, typed premiums, uploaded PDFs. Bad input must be reported, never filled in."""

from decimal import Decimal
from pathlib import Path

import pytest

from rateattest.gate import compare_given
from rateattest.ingest import validate_export
from rateattest.source_reader import text_layout

HEADER = ("transaction_id,policy_id,product_id,jurisdiction,txn_type,txn_date,term_start,term_end,channel,"
          "discounts_recorded,premium_charged,loan_type,tenure_months,sum_insured")
GOOD = "A-T1,A1,A-LOAN,IN,new,2024-05-01,2024-05-01,2027-05-01,bank,,1530,gold,36,200000"


def write(tmp_path: Path, *lines: str, name: str = "up.csv") -> Path:
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def test_a_clean_file_has_no_problems(tmp_path):
    txns, problems, n = validate_export(write(tmp_path, HEADER, GOOD))
    assert (len(txns), problems, n) == (1, [], 1)
    assert txns[0].premium_charged == Decimal("1530")


def test_every_bad_row_is_reported_with_row_and_column(tmp_path):
    rows = [HEADER, GOOD,
            GOOD.replace("A-T1,", "A-T2,").replace("2024-05-01,2024-05-01", "2024-13-01,2024-05-01"),  # bad date
            GOOD.replace("A-T1,", "A-T3,").replace(",1530,", ",abc,"),                                  # bad money
            GOOD.replace("A-T1,", "A-T4,").replace("A1,", ","),                                         # empty policy
            GOOD,                                                                                       # duplicate id
            GOOD.replace("A-T1,", "A-T6,") + ",extra"]                                                  # extra cell
    txns, problems, n = validate_export(write(tmp_path, *rows))
    assert n == 6 and len(txns) == 1
    by_row = {p["row"]: p for p in problems}
    assert set(by_row) == {3, 4, 5, 6, 7}
    assert "txn_date" in by_row[3]["column"]
    assert "premium_charged" in by_row[4]["column"]
    assert by_row[5]["column"] == "policy_id" and "empty" in by_row[5]["problem"]
    assert "duplicate" in by_row[6]["problem"]
    assert "more cells" in by_row[7]["problem"]


def test_missing_columns_stop_before_any_row(tmp_path):
    txns, problems, n = validate_export(write(tmp_path, "transaction_id,premium_charged", "X,1"))
    assert txns == [] and n == 0 and "missing" in problems[0]["problem"] and "policy_id" in problems[0]["column"]


def test_empty_non_utf8_and_oversize_files(tmp_path):
    assert "empty" in validate_export(write(tmp_path, ""))[1][0]["problem"]
    p = tmp_path / "x.csv"
    p.write_bytes(b"\xff\xfe\x00bad")
    assert "UTF-8" in validate_export(p)[1][0]["problem"]
    big = write(tmp_path, HEADER, *[GOOD.replace("A-T1,", f"A-T{i},") for i in range(5)], name="big.csv")
    txns, problems, _ = validate_export(big, max_rows=3)
    assert len(txns) == 3 and "more than 3" in problems[-1]["problem"]


def test_a_missing_rating_detail_is_valid_and_left_empty(tmp_path):
    txns, problems, _ = validate_export(write(tmp_path, HEADER, GOOD.replace(",36,", ",,")))
    assert problems == [] and txns[0].attributes["tenure_months"] is None  # becomes Unable to Verify, not a guess


@pytest.mark.parametrize("approved, proposed, decision, diff", [
    ("900", "1530", "BLOCK", "630"), ("900", "900.50", "PASS", "0.50"), ("900", "850", "REVIEW", "-50")])
def test_compare_given(approved, proposed, decision, diff):
    g = compare_given(approved, proposed, Decimal("1"))
    assert (g["decision"], g["difference"]) == (decision, diff)


@pytest.mark.parametrize("approved, proposed", [("0", "10"), ("900", "-1"), ("abc", "1")])
def test_compare_given_refuses_bad_numbers(approved, proposed):
    with pytest.raises((ValueError, ArithmeticError)):
        compare_given(approved, proposed, Decimal("1"))


def test_uploaded_pdf_layout_finds_the_rate_grid():
    pages = text_layout(Path(__file__).parents[1] / "data" / "sources" / "bookA_filed_rate_schedule.pdf")
    grid = pages[1]["tables"][0]
    assert grid[0][0] == "Loan type" and ["gold", "4.50", "6.25", "9.80"] in grid
