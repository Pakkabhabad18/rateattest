from decimal import Decimal

import pytest

from rateattest.ingest import file_sha256, load_export

HEADER = "transaction_id,policy_id,product_id,jurisdiction,txn_type,txn_date,term_start,term_end,channel,discounts_recorded,premium_charged,loan_type,tenure_months\n"


def test_blank_cell_becomes_missing_and_money_stays_exact(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text(HEADER + "T1,P1,A-LOAN,IN,new,2018-01-01,2018-01-01,2021-01-01,bank,,1530.10,,36\n")
    [t] = load_export(f)
    assert t.attributes == {"loan_type": None, "tenure_months": "36"}
    assert t.premium_charged == Decimal("1530.10") and str(t.premium_charged) == "1530.10"
    assert (t.source_file, t.source_row) == ("x.csv", 2)


def test_discounts_are_split(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text(HEADER + "T1,P1,A-LOAN,IN,new,2018-01-01,2018-01-01,2021-01-01,bank,SAFE_DRIVER|ONLINE,10,gold,36\n")
    assert load_export(f)[0].discounts_recorded == ["SAFE_DRIVER", "ONLINE"]


def test_missing_core_column_is_an_error(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("transaction_id,policy_id\nT1,P1\n")
    with pytest.raises(ValueError, match="missing columns"):
        load_export(f)


def test_file_hash_changes_with_content(tmp_path):
    f = tmp_path / "x.csv"
    f.write_text("a")
    h = file_sha256(f)
    f.write_text("b")
    assert file_sha256(f) != h
