from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from rateattest.schemas import (
    BaseRateStep,
    CalculationTrace,
    ClassificationResult,
    Result,
    RuleVersion,
    Transaction,
)
from tests.conftest import loan_rule_dict, txn_dict

# --- rule versions ------------------------------------------------------------ #


def test_valid_rule_version_loads(loan_rule):
    assert loan_rule.status == "draft"
    assert isinstance(loan_rule.steps[1], BaseRateStep)
    assert loan_rule.steps[1].rows[0].rate == Decimal("4.50")


def test_effective_dates_are_half_open():
    rv = RuleVersion.model_validate(loan_rule_dict(effective_from="2024-04-01", effective_to="2024-08-01"))
    assert rv.covers(date(2024, 4, 1))
    assert rv.covers(date(2024, 7, 31))
    assert not rv.covers(date(2024, 8, 1))  # next version starts here
    assert not rv.covers(date(2024, 3, 31))


def test_effective_to_must_follow_effective_from():
    with pytest.raises(ValidationError, match="effective_to"):
        RuleVersion.model_validate(loan_rule_dict(effective_from="2024-08-01", effective_to="2024-08-01"))


def test_signed_off_requires_sign_off_record():
    with pytest.raises(ValidationError, match="sign_off"):
        RuleVersion.model_validate(loan_rule_dict(status="signed_off"))


def test_float_rate_is_refused():
    d = loan_rule_dict()
    d["steps"][1]["rows"][0]["rate"] = 4.5  # float sneaks in
    with pytest.raises(ValidationError, match="float"):
        RuleVersion.model_validate(d)


def test_last_step_must_round():
    d = loan_rule_dict()
    d["steps"] = d["steps"][:-1]
    with pytest.raises(ValidationError, match="round"):
        RuleVersion.model_validate(d)


def test_duplicate_rate_rows_refused():
    d = loan_rule_dict()
    d["steps"][1]["rows"].append({"keys": ["gold", "0-3y"], "rate": "9.99"})
    with pytest.raises(ValidationError, match="duplicate"):
        RuleVersion.model_validate(d)


def test_overlapping_bands_refused():
    d = loan_rule_dict()
    d["steps"][0]["bands"][1]["lower"] = "36"
    with pytest.raises(ValidationError, match="overlap"):
        RuleVersion.model_validate(d)


def test_unknown_step_type_refused():
    d = loan_rule_dict()
    d["steps"].insert(0, {"op": "magic_adjustment", "pct": "0.7"})
    with pytest.raises(ValidationError):
        RuleVersion.model_validate(d)


def test_unknown_field_refused():
    with pytest.raises(ValidationError):
        RuleVersion.model_validate(loan_rule_dict(loading_factor="1.7"))


def test_hash_is_stable_and_detects_a_changed_cell(loan_rule):
    again = RuleVersion.model_validate(loan_rule_dict())
    assert again.content_hash() == loan_rule.content_hash()
    d = loan_rule_dict()
    d["steps"][1]["rows"][0]["rate"] = "4.51"
    assert RuleVersion.model_validate(d).content_hash() != loan_rule.content_hash()


def test_json_round_trip_keeps_every_digit(loan_rule):
    back = RuleVersion.model_validate_json(loan_rule.model_dump_json())
    assert back == loan_rule
    assert '"4.50"' in loan_rule.model_dump_json()  # stored as a string, trailing zero kept


# --- transactions ------------------------------------------------------------- #


def test_transaction_keeps_raw_attributes(txn):
    assert txn.attributes["tenure_months"] == "36"
    assert txn.premium_charged == Decimal("1530")


def test_missing_attribute_is_allowed_at_load_time():
    # A missing loan type is a fact about the data, not a load error. It becomes Unable to Verify later.
    t = Transaction.model_validate(txn_dict(attributes={"loan_type": None, "tenure_months": "36", "sum_insured": "200000"}))
    assert t.attributes["loan_type"] is None


def test_float_premium_refused():
    with pytest.raises(ValidationError, match="float"):
        Transaction.model_validate(txn_dict(premium_charged=1530.0))


def test_row_hash_changes_with_premium(txn):
    other = Transaction.model_validate(txn_dict(premium_charged="1531"))
    assert other.row_hash() != txn.row_hash()


# --- results ------------------------------------------------------------------ #


def _result(**kw):
    base = dict(run_id="R1", transaction_id="T0001", reason_code="match", premium_charged="1530")
    base.update(kw)
    return ClassificationResult.model_validate(base)


def test_verified_needs_expected_and_rule():
    r = _result(result="Verified", expected_premium="1530", difference="0", rule_version_id="A-LOAN-IN-v1")
    assert r.result == Result.VERIFIED
    with pytest.raises(ValidationError):
        _result(result="Verified")


def test_difference_must_be_charged_minus_expected():
    with pytest.raises(ValidationError, match="charged - expected"):
        _result(result="Discrepancy", expected_premium="900", difference="600", rule_version_id="A-LOAN-IN-v1")


def test_unable_to_verify_must_name_what_is_missing():
    with pytest.raises(ValidationError, match="missing"):
        _result(result="Unable to Verify", reason_code="missing_attribute")
    r = _result(result="Unable to Verify", reason_code="missing_attribute", missing=["loan_type"])
    assert r.expected_premium is None


def test_unable_to_verify_cannot_carry_a_guess():
    with pytest.raises(ValidationError, match="recomputed"):
        _result(result="Unable to Verify", reason_code="missing_attribute", missing=["loan_type"], expected_premium="900")


def test_trace_answer_must_match_last_step():
    step = {"step_no": 1, "op": "round", "rule_ref": "A-LOAN-IN-v1#4 round", "description": "round", "value_after": "900"}
    with pytest.raises(ValidationError):
        CalculationTrace.model_validate(
            dict(transaction_id="T1", rule_version_id="A-LOAN-IN-v1", rulebook_hash="x", engine_version="0.1.0",
                 steps=[step], expected_premium="901")
        )
