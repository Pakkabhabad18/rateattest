from types import SimpleNamespace

from rateattest.llm import LLMReply
from rateattest.narrate import numbers_in, summarise_case

CASE = SimpleNamespace(case_id="CASE-0001", state="approved", worksheet={"total": "14776790"}, finding={
    "product_id": "A-LOAN", "headline": "Unfiled loading x1.70 on gold and personal loans", "onset": "2017-04-01",
    "segment_text": "channel = bank", "transaction_ids": ["a"] * 9000, "policies": 7786})


class Stub:
    available = ["stub"]

    def __init__(self, text):
        self.text = text

    def complete(self, system, user, purpose, want_json=False, max_tokens=0):
        return LLMReply(self.text, "stub", "stub", 0, 0, 0.0)


def test_numbers_are_normalised():
    assert numbers_in("Rs 1,47,76,790 on 7,786 policies (x1.70)") == {"14776790", "7786", "1.7"}


def test_text_using_only_given_numbers_is_kept():
    d = summarise_case(CASE, Stub("Since 2017-04-01, 7,786 policies were charged a 1.70 loading; refund 14,776,790."))
    assert d.by_model and d.unsupported_numbers == []


def test_an_invented_number_is_rejected_and_template_used():
    d = summarise_case(CASE, Stub("About 8,000 policies were overcharged by roughly 15 million."))
    assert not d.by_model and "8000" in d.unsupported_numbers
    assert "14776790" in d.text


def test_no_model_falls_back_to_template():
    d = summarise_case(CASE, None)
    assert not d.by_model and "CASE-0001" in d.text
