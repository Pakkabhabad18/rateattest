"""Quote Gate and the insurer's AI sales agent.

A-LOAN-IN-v1: gold loan, 36 months, Rs 2,00,000 -> rate 4.50 per 1,000 = 900 (minimum 500). The bank's
calculator carries the unfiled 1.70 loading (HDFC ERGO case): 1,530.
"""

from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from insurer_sim.sales_agent import Inputs, bank_calculator, run_turn
from rateattest.gate import check_quote
from rateattest.llm import LLMError, LLMReply
from rateattest.rulebook import load_rulebook, sign_off

ROOT = Path(__file__).resolve().parents[1]
REQ = {"product_id": "A-LOAN", "jurisdiction": "IN", "term_start": "2026-12-20", "channel": "bank",
       "attributes": {"loan_type": "gold", "tenure_months": "36", "sum_insured": "200000"}}


@pytest.fixture(scope="module")
def book():
    return [sign_off(v, "test", datetime(2026, 12, 20, tzinfo=timezone.utc))
            for v in load_rulebook(ROOT / "data" / "rulebook")]


def test_approved_quote_is_allowed(book):
    d = check_quote({**REQ, "quoted_premium": "900"}, book)
    assert (d.decision, d.approved_premium, d.rule_version_id) == ("allow", "900", "A-LOAN-IN-v1")


def test_loaded_quote_is_blocked_with_the_approved_premium(book):
    d = check_quote({**REQ, "quoted_premium": "1530"}, book)
    assert (d.decision, d.approved_premium, d.difference) == ("block", "900", "630")
    assert "Do not confirm" in d.message and d.blocking_rule


def test_missing_input_is_referred_to_a_person(book):
    d = check_quote({**REQ, "attributes": {**REQ["attributes"], "loan_type": None}, "quoted_premium": "900"}, book)
    assert d.decision == "refer" and d.missing == ["loan_type"]


def test_quote_before_any_approved_rule_is_referred(book):
    d = check_quote({**REQ, "term_start": "2010-01-01", "quoted_premium": "900"}, book)
    assert d.decision == "refer"


def test_senior_health_renewal_over_the_irdai_cap_is_blocked(book):
    req = {"product_id": "C-HEALTH", "jurisdiction": "IN", "term_start": "2026-06-01", "channel": "online",
           "txn_type": "renewal", "quoted_premium": "45900",
           "attributes": {"age": "62", "sum_insured_tier": "10L", "zone": "Z2", "prior_premium": "32800",
                          "premium_collected_date": "2026-05-15"}}
    d = check_quote(req, book)
    assert (d.decision, d.approved_premium) == ("block", "36080")


def test_same_request_same_hash(book):
    a, b = check_quote({**REQ, "quoted_premium": "900"}, book), check_quote({**REQ, "quoted_premium": "900"}, book)
    assert a.request_hash == b.request_hash and a.quote_id == b.quote_id


# ---- the agent -----------------------------------------------------------------------------------------


class FakeLLM:
    available = True

    def __init__(self, intake: dict | None, reply: str):
        self.intake, self.reply = intake, reply

    def complete_json(self, system, user, purpose, max_tokens=8192):
        if self.intake is None:
            raise LLMError("down")
        return self.intake, LLMReply(text="{}", provider="fake", model="m", prompt_tokens=0, completion_tokens=0, seconds=0.0)

    def complete(self, system, user, purpose, want_json=False, max_tokens=8192):
        return LLMReply(text=self.reply, provider="fake", model="m", prompt_tokens=0, completion_tokens=0, seconds=0.0)


def _gate(book):
    return lambda req: check_quote(req, book).to_json()


def test_bank_calculator_carries_the_unfiled_loading():
    i = Inputs(loan_type="gold", tenure_months=36, loan_amount=200000)
    assert bank_calculator(i) == Decimal("1530") and bank_calculator(i, buggy=False) == Decimal("900")


def test_agent_holds_the_loaded_price_and_never_says_it(book):
    llm = FakeLLM({"loan_type": "gold", "tenure_months": 36, "loan_amount": 200000},
                  "Your premium is Rs 1530.")  # a model that tries to state the blocked price
    t = run_turn("gold loan 2 lakh for 3 years", llm, _gate(book), today=date(2026, 12, 20))
    assert t.status == "ON HOLD" and t.gate_answer["decision"] == "block"
    assert "1530" not in t.reply and "1,530" not in t.reply and not t.reply_by_model


def test_agent_confirms_when_the_gate_allows(book):
    llm = FakeLLM({"loan_type": "gold", "tenure_months": 36, "loan_amount": 200000},
                  "Your cover costs Rs 900 for the whole term.")
    t = run_turn("gold loan 2 lakh for 3 years", llm, _gate(book), buggy=False, today=date(2026, 12, 20))
    assert t.status == "CONFIRMED" and t.reply_by_model and "900" in t.reply


def test_agent_asks_for_missing_details_without_calling_the_gate(book):
    calls = []
    t = run_turn("I need cover for a home loan", FakeLLM({"loan_type": "home"}, "What amount and tenure?"),
                 lambda r: calls.append(r), today=date(2026, 12, 20))
    assert t.status == "NEED DETAILS" and calls == []


def test_intake_rejects_a_product_we_do_not_sell_and_absurd_numbers(book):
    t = run_turn("car loan", FakeLLM({"loan_type": "car", "tenure_months": 36, "loan_amount": 5}, "ok"),
                 _gate(book), today=date(2026, 12, 20))
    assert t.status == "NEED DETAILS" and t.gate_answer is None
