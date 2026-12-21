"""AI Source Reader, tested offline with a stand-in model that returns a fixed extraction.
The live model is exercised by `python -m rateattest.source_reader` (needs API keys)."""

import copy
import json
from pathlib import Path

import pytest

from rateattest.llm import LLMReply, _json_from
from rateattest.rulebook import load_rulebook
from rateattest.source_reader import read_pdf, read_source

SOURCES = Path("data/sources")
MOTOR_COLS = ["territory", "driver_age", "score_band", "multi_policy", "claims_3y", "sale_channel", "uw_referral"]

MAP_V3 = {  # what a correct model returns in v2: addresses, not copied tables
    "product_id": {"value": "B-MOTOR", "ref": "P1.L3"}, "jurisdiction": {"value": "CA", "ref": "P1.L3"},
    "currency": {"value": "USD", "ref": "P1.L3"}, "version": {"value": "3", "ref": "P1.L2"},
    "effective_from": {"printed": "01 August 2024", "ref": "P1.L4"}, "effective_to": None,
    "bands": [{"source_attribute": "driver_age", "target_attribute": "age_band", "items": [
        {"label": "18-24", "lower": "18", "upper": "24", "ref": "P3.T0.r1c1"},
        {"label": "25-39", "lower": "25", "upper": "39", "ref": "P3.T0.r2c1"},
        {"label": "40-64", "lower": "40", "upper": "64", "ref": "P3.T0.r3c1"},
        {"label": "65+", "lower": "65", "upper": "99", "ref": "P3.L8"}]}],
    "base_rate": {"table": "P2.T0", "header_rows": 1, "row_key_column": 0, "row_attribute": "territory",
                  "column_attribute": None, "value_columns": [{"column": 1, "key": None}]},
    "factors": [{"name": "driver_age", "attribute": "age_band", "table": "P3.T0", "key_column": 0, "value_column": 2},
                {"name": "insurance_score", "attribute": "score_band", "table": "P4.T0", "key_column": 0,
                 "value_column": 1}],
    "discounts": [{"code": c, "percent": {"value": v, "ref": f"P5.T0.r{r}c1"}, "attribute": a, "value": q,
                   "condition_ref": f"P5.T0.r{r}c2"} for r, c, v, a, q in
                  [(1, "MULTI_POLICY", "10", "multi_policy", "Y"), (2, "SAFE_DRIVER", "15", "claims_3y", "0"),
                   (3, "ONLINE", "12", "sale_channel", "online")]],
    "minimum_premium": {"value": "450.00", "ref": "P6.L5"}, "rounding": {"unit": "0.01", "ref": "P6.L6"},
    "legitimate_events": [{"code": "UW_DISCRETION", "factor_min": {"value": "0.90", "ref": "P6.L4"},
                           "factor_max": {"value": "1.10", "ref": "P6.L4"}, "attribute": "uw_referral", "value": "Y"}],
}
EXAMPLES_V3 = {"worked_examples": [{"premium": {"value": "450.00", "ref": "P7.L4"}, "attributes": {
    "territory": "T3", "driver_age": "45", "score_band": "A", "multi_policy": "Y", "claims_3y": "0",
    "sale_channel": "online"}}]}


class FakeLLM:
    """Answers each stage from a queue; the purpose says which stage is asking."""

    def __init__(self, maps: list[dict], examples: list[dict] | None = None):
        self.maps, self.examples = list(maps), list(examples or [EXAMPLES_V3])
        self.prompts: list[tuple[str, str]] = []

    def complete_json(self, system, user, purpose, max_tokens=8192, prefer=None):
        self.prompts.append((purpose, user))
        q = self.examples if "examples" in purpose else self.maps
        reply = q.pop(0) if len(q) > 1 else q[0]
        return copy.deepcopy(reply), LLMReply(json.dumps(reply), "fake", "fake", 10, 10, 0.1)


@pytest.fixture(scope="module")
def rulebook():
    return load_rulebook("data/rulebook")


def _read(fake, rulebook, doc="bookB_rate_manual_v3.pdf", cols=MOTOR_COLS):
    return read_source(SOURCES / doc, cols, fake, rulebook)


def test_pdf_pages_and_tables_are_read():
    pages = read_pdf(SOURCES / "bookB_rate_manual_v3.pdf")
    assert len(pages) == 7
    assert ["T3", "830.19"] in pages[1]["tables"][0]


def test_correct_map_matches_rule_book_cell_for_cell_with_two_calls(rulebook):
    fake = FakeLLM([MAP_V3])
    res = _read(fake, rulebook)
    assert res.errors == [] and not res.repaired and res.rule_version.status.value == "draft"
    assert res.accuracy.differences == [] and res.accuracy.pct == 1.0
    assert [s.stage for s in res.stages] == ["worked examples", "rules map (model)"]
    assert "r3c1='830.19'" in fake.prompts[0][1]  # cells are shown to the model with their addresses


def test_rates_come_from_the_pdf_cells_not_from_the_model(rulebook):
    res = _read(FakeLLM([MAP_V3]), rulebook)
    rates = {r.keys[0]: str(r.rate) for r in res.rule_version.steps[1].rows}
    assert rates == {"T1": "618.87", "T2": "709.44", "T3": "830.19", "T4": "950.95", "T5": "1116.99"}


def test_a_number_not_printed_where_cited_is_caught_and_repaired(rulebook):
    bad = copy.deepcopy(MAP_V3)
    bad["minimum_premium"] = {"value": "500.00", "ref": "P6.L5"}  # misread
    fake = FakeLLM([bad, MAP_V3])
    res = _read(fake, rulebook)
    assert res.repaired and res.errors == [] and res.accuracy.pct == 1.0
    repair_prompt = next(u for p, u in fake.prompts if "repair" in p)
    assert "minimum_premium: 500.00 is not printed at P6.L5" in repair_prompt


def test_errors_left_after_the_one_repair_are_shown_not_guessed(rulebook):
    bad = copy.deepcopy(MAP_V3)
    bad["factors"][0]["value_column"] = 1  # points at the "Ages" column: '18-24' is not a number
    res = _read(FakeLLM([bad]), rulebook)
    assert res.repaired and res.rule_version is None
    assert any("is not a number" in e for e in res.errors)


def test_a_wrong_address_is_reported(rulebook):
    bad = copy.deepcopy(MAP_V3)
    bad["base_rate"]["table"] = "P9.T0"
    res = _read(FakeLLM([bad]), rulebook)
    assert any("table 'P9.T0' does not exist" in e for e in res.errors)


def test_overlapping_bands_are_caught(rulebook):
    bad = copy.deepcopy(MAP_V3)
    bad["bands"][0]["items"][1]["lower"] = "24"
    bad["bands"][0]["items"][1]["ref"] = "P3.L4"  # wrong line too
    res = _read(FakeLLM([bad]), rulebook)
    assert any("gap or overlap" in e for e in res.errors) or any("not printed" in e for e in res.errors)


def test_worked_example_is_priced_by_the_engine_and_a_mismatch_triggers_repair(rulebook):
    wrong = {"worked_examples": [{**EXAMPLES_V3["worked_examples"][0],
                                  "attributes": {**EXAMPLES_V3["worked_examples"][0]["attributes"],
                                                 "territory": "T5"}}]}
    fake = FakeLLM([MAP_V3], [wrong, EXAMPLES_V3])
    res = _read(fake, rulebook)
    assert res.repaired and res.examples[0].ok and res.errors == []
    repair = next(u for p, u in fake.prompts if "repair_examples" in p)
    assert "document says 450.00" in repair


def test_bad_json_shape_is_rejected_not_guessed(rulebook):
    res = _read(FakeLLM([{"product_id": "B"}]), rulebook)
    assert res.rule_version is None and res.errors


def test_book_a_two_way_rate_table(rulebook):
    m = {"product_id": {"value": "A-LOAN", "ref": "P1.L3"}, "jurisdiction": {"value": "IN", "ref": "P1.L3"},
         "currency": {"value": "INR", "ref": "P1.L3"},
         "effective_from": {"printed": "1 April 2017", "ref": "P1.L4"},
         "bands": [{"source_attribute": "tenure_months", "target_attribute": "tenure_band", "items": [
             {"label": "0-3y", "lower": "1", "upper": "36", "ref": "P2.T0.r0c1"},
             {"label": "3-5y", "lower": "37", "upper": "60", "ref": "P2.T0.r0c2"},
             {"label": "5-10y", "lower": "61", "upper": "120", "ref": "P2.T0.r0c3"}]}],
         "base_rate": {"table": "P2.T0", "row_key_column": 0, "row_attribute": "loan_type",
                       "column_attribute": "tenure_band", "exposure_attribute": "sum_insured",
                       "per_units": {"value": "1,000", "ref": "P2.L11"},
                       "value_columns": [{"column": 1, "key": "0-3y"}, {"column": 2, "key": "3-5y"},
                                         {"column": 3, "key": "5-10y"}]},
         "minimum_premium": {"value": "250", "ref": "P3.L3"}, "rounding": {"unit": "1", "ref": "P3.L4"}}
    ex = {"worked_examples": [{"attributes": {"loan_type": "gold", "tenure_months": "36", "sum_insured": "200000"},
                               "premium": {"value": "900", "ref": "P3.L9"}}]}
    res = _read(FakeLLM([m], [ex]), rulebook, "bookA_filed_rate_schedule.pdf",
                ["loan_type", "tenure_months", "sum_insured"])
    assert res.errors == [] and res.examples[0].ok and res.accuracy.pct == 1.0, (res.errors, res.accuracy)
    # the raw column named for the tenure columns, and "until replaced" as the end: both read correctly
    m2 = copy.deepcopy(m)
    m2["base_rate"]["column_attribute"] = "tenure_months"
    m2["effective_to"] = {"printed": "until replaced by a later filing", "ref": "P1.L4"}
    res = _read(FakeLLM([m2], [ex]), rulebook, "bookA_filed_rate_schedule.pdf",
                ["loan_type", "tenure_months", "sum_insured"])
    assert res.errors == [] and res.accuracy.pct == 1.0
    assert any("keyed on tenure_band" in n for n in res.notes) and any("open-ended" in n for n in res.notes)


def test_dates_are_read_by_code():
    from rateattest.source_map import parse_date
    assert str(parse_date("01 August 2024")) == "2024-08-01" and str(parse_date("1 April 2017")) == "2017-04-01"


def test_json_is_found_inside_a_chatty_reply():
    assert _json_from('Here you go:\n```json\n{"a": 1}\n```') == {"a": "1"}


def test_json_numbers_keep_their_exact_text():
    # A float would turn 450.00 into 450.0 and 0.1 into 0.1000000000000000055...;
    # rates must reach Decimal exactly as written.
    got = _json_from('{"rate": 450.00, "factor": 0.1, "age": 18}')
    assert got == {"rate": "450.00", "factor": "0.1", "age": "18"}


def test_a_forgotten_factor_table_is_caught(rulebook):
    bad = copy.deepcopy(MAP_V3)
    bad["factors"] = bad["factors"][:1]  # leaves out the insurance-score table
    res = _read(FakeLLM([bad]), rulebook)
    assert any(e.startswith("table P4.T0") and "is not in the map" in e for e in res.errors)


def test_sloppy_addresses_are_tidied_but_still_checked(rulebook):
    m = copy.deepcopy(MAP_V3)
    m["currency"]["ref"] = "ref: P1.L3"
    m["discounts"][2]["percent"]["ref"] = "P5.T0.T0.r3c1"
    m["minimum_premium"]["value"] = "USD 450.00"
    m["effective_to"] = {"printed": None, "ref": "P1.L4"}
    res = _read(FakeLLM([m]), rulebook)
    assert res.errors == [] and res.accuracy.pct == 1.0
    m["minimum_premium"]["value"] = "USD 500.00"  # tidying never lets a wrong number through
    assert any("500.00 is not printed" in e for e in _read(FakeLLM([m]), rulebook).errors)


def test_currency_code_is_taken_from_the_cited_text(rulebook):
    m = copy.deepcopy(MAP_V3)
    m["currency"]["value"] = "Currency: USD"
    assert _read(FakeLLM([m]), rulebook).errors == []


def test_no_model_answering_is_reported_not_a_crash(rulebook):
    from rateattest.llm import LLMError

    class Down:
        def complete_json(self, *a, **k):
            raise LLMError("sarvam: bad JSON; gemini: 503")

    res = _read(Down(), rulebook)
    assert res.rule_version is None and any("no model answered" in e for e in res.errors)


def test_factor_keyed_by_band_labels_uses_the_band_and_says_so(rulebook):
    m = copy.deepcopy(MAP_V3)
    m["factors"][0]["attribute"] = "driver_age"  # raw column named, but the keys are the age_band labels
    res = _read(FakeLLM([m]), rulebook)
    assert res.errors == [] and res.accuracy.pct == 1.0
    assert any("keyed on age_band" in n for n in res.notes)


def test_comparison_prints_band_bounds_plainly():
    from rateattest.source_reader import _cells
    rv = next(v for v in load_rulebook("data/rulebook") if v.rule_version_id == "B-MOTOR-CA-v2")
    assert "band driver_age 40-64" in _cells(rv) and not any("E+" in k for k in _cells(rv))


def test_two_readers_the_map_that_passes_more_checks_wins(rulebook):
    bad = copy.deepcopy(MAP_V3)
    bad["minimum_premium"] = {"value": "500.00", "ref": "P6.L5"}

    class TwoReaders(FakeLLM):
        available = ["sarvam", "gemini"]

        def complete_json(self, system, user, purpose, max_tokens=8192, prefer=None):
            if "examples" in purpose:
                return super().complete_json(system, user, purpose, max_tokens)
            reply = bad if prefer == "sarvam" else MAP_V3
            return copy.deepcopy(reply), LLMReply("{}", prefer or "fake", "m", 1, 1, 0.1)

    res = _read(TwoReaders([MAP_V3]), rulebook)
    assert res.errors == [] and not res.repaired and res.accuracy.pct == 1.0
    assert [s.stage for s in res.stages] == ["worked examples", "rules map (sarvam)", "rules map (gemini)"]


def test_category_codes_listed_as_a_band_are_dropped(rulebook):
    m = copy.deepcopy(MAP_V3)
    m["bands"].append({"source_attribute": "score_band", "target_attribute": "score", "items": [
        {"label": "A", "ref": "P4.T0.r1c0"}, {"label": "B", "ref": "P4.T0.r2c0"}]})
    assert _read(FakeLLM([m]), rulebook).errors == []
