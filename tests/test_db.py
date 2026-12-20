import sqlite3
from datetime import datetime, timezone

import pytest

from rateattest import db
from rateattest.schemas import ClassificationResult, Run


@pytest.fixture
def conn():
    c = db.connect(":memory:")
    db.init_db(c)
    yield c
    c.close()


def test_init_is_idempotent(conn):
    db.init_db(conn)  # running twice must not fail


def test_rule_version_round_trip(conn, loan_rule):
    db.save_rule_version(conn, loan_rule)
    [back] = db.load_rule_versions(conn, "A-LOAN")
    assert back == loan_rule


def test_signed_off_rule_cannot_be_edited(conn, signed_loan_rule):
    db.save_rule_version(conn, signed_loan_rule)
    with pytest.raises(sqlite3.DatabaseError, match="cannot be edited"):
        conn.execute("UPDATE rule_versions SET content_json = '{}' WHERE rule_version_id = 'A-LOAN-IN-v1'")


def test_signed_off_rule_can_be_retired(conn, signed_loan_rule):
    db.save_rule_version(conn, signed_loan_rule)
    conn.execute("UPDATE rule_versions SET status = 'retired' WHERE rule_version_id = 'A-LOAN-IN-v1'")


def test_tampered_rule_is_detected_on_load(conn, loan_rule):
    db.save_rule_version(conn, loan_rule)
    conn.execute("UPDATE rule_versions SET content_json = replace(content_json, '4.50', '7.65')")
    with pytest.raises(ValueError, match="hash"):
        db.load_rule_versions(conn)


def test_transaction_round_trip_keeps_exact_money(conn, txn):
    db.save_transactions(conn, [txn])
    [back] = db.load_transactions(conn)
    assert back == txn
    stored = conn.execute("SELECT premium_charged, typeof(premium_charged) t FROM transactions").fetchone()
    assert (stored["premium_charged"], stored["t"]) == ("1530", "text")


def test_one_result_per_transaction_per_run(conn, loan_rule, txn):
    db.save_rule_version(conn, loan_rule)
    db.save_transactions(conn, [txn])
    db.save_run(conn, Run(run_id="R1", started_at=datetime.now(timezone.utc), engine_version="0.1.0",
                          rulebook_hash="h", input_file_hash="f"))
    res = ClassificationResult(run_id="R1", transaction_id="T0001", result="Verified", reason_code="match",
                               premium_charged="1530", expected_premium="1530", difference="0",
                               rule_version_id="A-LOAN-IN-v1")
    db.save_result(conn, res)
    assert db.load_results(conn, "R1") == [res]
    with pytest.raises(sqlite3.IntegrityError):
        db.save_result(conn, res)


def test_result_table_only_accepts_the_three_results(conn, txn):
    db.save_transactions(conn, [txn])
    conn.execute("INSERT INTO runs VALUES ('R1', 'now', 'v', 'h', 'f')")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO results (run_id, transaction_id, result, reason_code, premium_charged, content_json) "
            "VALUES ('R1', 'T0001', 'Probably fine', 'x', '1', '{}')"
        )
