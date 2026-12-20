"""AI Source Reader, tested offline with a stand-in model that returns a fixed extraction.
The live model is exercised by `python -m rateattest.source_reader` (needs API keys)."""

import copy
import json
from pathlib import Path

import pytest

from rateattest.llm import LLMReply, _json_from
from rateattest.rulebook import load_rulebook
from rateattest.source_reader import compare, read_pdf, read_source

SOURCES = Path("data/sources")
MOTOR_COLS = ["territory", "driver_age", "score_band", "multi_policy", "claims_3y", "sale_channel", "uw_referral"]

PERFECT_V3 = {
    "product_id": "B-MOTOR", "jurisdiction": "CA", "version": 3, "effective_from": "2024-08-01",
    "effective_to": None, "currency": "USD",
    "bands": [{"source_attribute": "driver_age", "target_attribute": "age_band", "page": 3,
               "bands": [{"lower": "18", "upper": "24", "label": "18-24"}, {"lower": "25", "upper": "39", "label": "25-39"},
                         {"lower": "40", "upper": "64", "label": "40-64"}, {"lower": "65", "upper": "99", "label": "65+"}]}],
    "base_rate": {"dimensions": ["territory"], "page": 2,
                  "rows": [{"keys": [t], "rate": r} for t, r in
                           [("T1", "618.87"), ("T2", "709.44"), ("T3", "830.19"), ("T4", "950.95"), ("T5", "1116.99")]]},
    "factors": [{"name": "driver_age", "attribute": "age_band", "page": 3,
                 "values": {"18-24": "1.85", "25-39": "1.00", "40-64": "0.92", "65+": "1.15"}},
                {"name": "insurance_score", "attribute": "score_band", "page": 4,
                 "values": {"A": "0.85", "B": "1.00", "C": "1.20", "D": "1.45"}}],
    "discounts": [{"code": "MULTI_POLICY", "pct": "0.10", "attribute": "multi_policy", "value": "Y", "page": 5},
                  {"code": "SAFE_DRIVER", "pct": "0.15", "attribute": "claims_3y", "value": "0", "page": 5},
                  {"code": "ONLINE", "pct": "0.12", "attribute": "sale_channel", "value": "online", "page": 5}],
    "minimum_premium": {"amount": "450.00", "page": 6}, "rounding_unit": "0.01", "rounding_page": 6,
    "legitimate_events": [{"code": "UW_DISCRETION", "factor_min": "0.90", "factor_max": "1.10",
                           "attribute": "uw_referral", "value": "Y", "page": 6}],
    "worked_examples": [{"page": 7, "premium": "450.00", "attributes": {
        "territory": "T3", "driver_age": "45", "score_band": "A", "multi_policy": "Y", "claims_3y": "0",
        "sale_channel": "online"}}],
}


class FakeLLM:
    def __init__(self, reply: dict):
        self.reply = reply
        self.prompts = []

    def complete_json(self, system, user, purpose, max_tokens=8192):
        self.prompts.append(user)
        return self.reply, LLMReply(json.dumps(self.reply), "fake", "fake", 0, 0, 0.0)


@pytest.fixture(scope="module")
def rulebook():
    return load_rulebook("data/rulebook")


def test_pdf_pages_and_tables_are_read():
    pages = read_pdf(SOURCES / "bookB_rate_manual_v3.pdf")
    assert len(pages) == 7
    assert ["T3", "830.19"] in pages[1]["tables"][0]


def test_perfect_extraction_matches_rule_book_cell_for_cell(rulebook):
    fake = FakeLLM(PERFECT_V3)
    res = read_source(SOURCES / "bookB_rate_manual_v3.pdf", MOTOR_COLS, fake, rulebook)
    assert res.errors == [] and res.rule_version.status.value == "draft"
    assert res.accuracy.differences == [] and res.accuracy.pct == 1.0
    assert "830.19" in fake.prompts[0]  # the table text was given to the model


def test_worked_example_is_priced_by_the_engine_not_the_model(rulebook):
    x = copy.deepcopy(PERFECT_V3)
    x["worked_examples"][0]["premium"] = "999.99"  # model misreads the printed premium
    res = read_source(SOURCES / "bookB_rate_manual_v3.pdf", MOTOR_COLS, FakeLLM(x), rulebook)
    ex = res.examples[0]
    assert ex.ok is False and ex.computed == "450.00"


def test_one_misread_cell_is_reported_exactly(rulebook):
    x = copy.deepcopy(PERFECT_V3)
    x["base_rate"]["rows"][2]["rate"] = "880.19"
    res = read_source(SOURCES / "bookB_rate_manual_v3.pdf", MOTOR_COLS, FakeLLM(x), rulebook)
    assert res.accuracy.differences == ["rate t3: Rule Book 830.19, extracted 880.19"]
    assert res.accuracy.matched == res.accuracy.total - 1


def test_bad_extraction_is_rejected_not_guessed(rulebook):
    res = read_source(SOURCES / "bookB_rate_manual_v3.pdf", MOTOR_COLS, FakeLLM({"product_id": "B"}), rulebook)
    assert res.rule_version is None and res.errors[0].startswith("extraction format")


def test_json_is_found_inside_a_chatty_reply():
    assert _json_from('Here you go:\n```json\n{"a": 1}\n```') == {"a": "1"}


def test_json_numbers_keep_their_exact_text():
    # A float would turn 450.00 into 450.0 and 0.1 into 0.1000000000000000055...;
    # rates must reach Decimal exactly as written.
    got = _json_from('{"rate": 450.00, "factor": 0.1, "age": 18}')
    assert got == {"rate": "450.00", "factor": "0.1", "age": "18"}
