"""Shared test fixtures.

The rule version here is a SMALL ILLUSTRATIVE example shaped like Book A (loan-linked cover).
The real Book A and Book B rule tables are written in Step 2.
"""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest

from rateattest.schemas import RuleVersion, Transaction

SRC = {"document": "bookA_filed_rates_v1.pdf", "page": 1, "locator": "whole document"}


def loan_rule_dict(**overrides) -> dict:
    d = {
        "rule_version_id": "A-LOAN-IN-v1",
        "product_id": "A-LOAN",
        "jurisdiction": "IN",
        "version": 1,
        "effective_from": "2017-04-01",
        "effective_to": None,
        "currency": "INR",
        "required_attributes": ["loan_type", "tenure_months", "sum_insured"],
        "tolerance": "1",
        "source": SRC,
        "steps": [
            {
                "op": "derive_band",
                "source_attribute": "tenure_months",
                "target_attribute": "tenure_band",
                "bands": [
                    {"lower": "1", "upper": "36", "label": "0-3y"},
                    {"lower": "37", "upper": "60", "label": "3-5y"},
                ],
            },
            {
                "op": "base_rate",
                "dimensions": ["loan_type", "tenure_band"],
                "exposure_attribute": "sum_insured",
                "per_units": "1000",
                "rows": [
                    {"keys": ["gold", "0-3y"], "rate": "4.50"},
                    {"keys": ["gold", "3-5y"], "rate": "6.25"},
                    {"keys": ["personal", "0-3y"], "rate": "5.10"},
                    {"keys": ["personal", "3-5y"], "rate": "7.00"},
                    {"keys": ["security", "0-3y"], "rate": "3.20"},
                    {"keys": ["security", "3-5y"], "rate": "4.10"},
                ],
            },
            {"op": "minimum_premium", "amount": "250"},
            {"op": "round", "unit": "1"},
        ],
    }
    d.update(overrides)
    return d


def txn_dict(**overrides) -> dict:
    d = {
        "transaction_id": "T0001",
        "policy_id": "P0001",
        "product_id": "A-LOAN",
        "jurisdiction": "IN",
        "txn_type": "new",
        "txn_date": "2018-06-15",
        "term_start": "2018-06-15",
        "term_end": "2021-06-14",
        "channel": "bank",
        "attributes": {"loan_type": "gold", "tenure_months": "36", "sum_insured": "200000"},
        "discounts_recorded": [],
        "premium_charged": "1530",
        "source_file": "bookA_export_2018.csv",
        "source_row": 2,
    }
    d.update(overrides)
    return d


@pytest.fixture
def loan_rule() -> RuleVersion:
    return RuleVersion.model_validate(loan_rule_dict())


@pytest.fixture
def signed_loan_rule() -> RuleVersion:
    return RuleVersion.model_validate(
        loan_rule_dict(
            status="signed_off",
            sign_off={"signed_off_by": "analyst.a", "signed_off_at": datetime(2026, 12, 23, tzinfo=timezone.utc)},
        )
    )


@pytest.fixture
def txn() -> Transaction:
    return Transaction.model_validate(txn_dict())


TODAY = date(2026, 12, 20)


@pytest.fixture(scope="session", autouse=True)
def _signing_keys_in_temp(tmp_path_factory):
    """Tests never write signing keys into the project folder."""
    import os

    os.environ["RATEATTEST_KEYS"] = str(tmp_path_factory.mktemp("keys"))


@pytest.fixture(scope="session")
def full_run(tmp_path_factory):
    """Generate the books, sign off the Rule Book and run a full verification once per test session."""
    from pathlib import Path

    from insurer_sim.generate import generate
    from rateattest import db
    from rateattest.rulebook import load_rulebook
    from rateattest.run import run_check, sign_off_all

    out = tmp_path_factory.mktemp("full")
    generate(2026, out)
    conn = db.connect(out / "t.sqlite")
    db.init_db(conn)
    db.sync_rulebook(conn, load_rulebook(Path(__file__).resolve().parents[1] / "data" / "rulebook"))
    sign_off_all(conn, "test")
    exports = out / "data" / "exports"
    paths = [exports / "bookA_export.csv", exports / "bookA_export_postfix.csv", exports / "bookB_export.csv",
             exports / "bookC_export.csv"]
    summary = run_check(conn, paths, run_id="R-TEST")
    return conn, summary, out, paths


@pytest.fixture(scope="session")
def main_run(tmp_path_factory):
    """The demo flow: run on the main exports only; the post-fix export arrives later for verification."""
    from pathlib import Path

    from insurer_sim.generate import generate
    from rateattest import db
    from rateattest.rulebook import load_rulebook
    from rateattest.run import run_check, sign_off_all

    out = tmp_path_factory.mktemp("main")
    generate(2026, out)
    conn = db.connect(out / "m.sqlite")
    db.init_db(conn)
    db.sync_rulebook(conn, load_rulebook(Path(__file__).resolve().parents[1] / "data" / "rulebook"))
    sign_off_all(conn, "test")
    exports = out / "data" / "exports"
    summary = run_check(conn, [exports / "bookA_export.csv", exports / "bookB_export.csv", exports / "bookC_export.csv"],
                        run_id="R-MAIN")
    return conn, summary, out
