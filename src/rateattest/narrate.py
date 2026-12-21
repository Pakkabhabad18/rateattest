"""AI-written case summaries and customer letters, with a number check.

The model only writes prose around facts that code computed. Every number in its text must be one of
the numbers we gave it (after removing formatting); otherwise the draft is rejected and a plain
template is used. Nothing here is sent anywhere: drafts go to a person.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from rateattest.llm import LLM, LLMError

NUM = re.compile(r"(?<![\d.])\d[\d,]*(?:\.\d+)?")


def _norm(s: str) -> str | None:
    try:
        return format(Decimal(s.replace(",", "")).normalize(), "f")
    except InvalidOperation:
        return None


def numbers_in(text: str) -> set[str]:
    return {n for n in (_norm(m.group()) for m in NUM.finditer(text)) if n is not None}


def allowed_numbers(facts: dict) -> set[str]:
    out = set()
    for v in facts.values():
        out |= numbers_in(str(v))
    return out


@dataclass
class Draft:
    text: str
    by_model: bool
    provider: str | None
    unsupported_numbers: list[str]
    note: str = ""


def _check(text: str, facts: dict) -> list[str]:
    ok = allowed_numbers(facts) | {"1", "2", "3", "4", "5"}  # list numbering
    return sorted(numbers_in(text) - ok)


def case_facts(case) -> dict:
    f = case.finding
    total = case.worksheet["total"] if case.worksheet else None
    return {
        "case": case.case_id, "product": f["product_id"], "what went wrong": f["headline"],
        "who is affected": f["segment_text"], "started on": f["onset"],
        "transactions affected": len(f["transaction_ids"]), "policies affected": f["policies"],
        "approved refund total": total, "currency": f.get("currency", ""), "state": case.state,
    }


SUMMARY_SYSTEM = (
    "You write short, plain-English case summaries for an insurance compliance team. Use ONLY the facts given. "
    "Do not compute, round, estimate or add any number that is not in the facts. Do not recommend approving or "
    "rejecting anything. 4 to 6 sentences."
)
LETTER_SYSTEM = (
    "You draft a short, polite letter to a policyholder about a premium correction. Use ONLY the facts given; do not "
    "add any number, date or promise not in the facts. Do not admit legal liability. Plain language. Under 160 words. "
    "Leave [Customer name] and [Signature] as placeholders."
)


def _template_summary(facts: dict) -> str:
    return (f"{facts['case']}: {facts['what went wrong']}. Affected: {facts['who is affected']}. "
            f"Started on {facts['started on']}; {facts['transactions affected']} transactions on "
            f"{facts['policies affected']} policies. Approved refund total: {facts['approved refund total'] or 'not yet prepared'}.")


def summarise_case(case, llm: LLM | None) -> Draft:
    facts = case_facts(case)
    return _draft(facts, SUMMARY_SYSTEM, "case_summary", llm, _template_summary(facts))


def letter_for_policy(case, policy_id: str, refund: str, interest: str, currency: str, llm: LLM | None) -> Draft:
    facts = {"policy": policy_id, "refund amount": refund, "interest included": interest, "currency": currency,
             "reason": case.finding["headline"], "period starting": case.finding["onset"]}
    template = (f"Dear [Customer name],\n\nWe found that the premium on policy {policy_id} was higher than our approved "
                f"rates. We will refund {currency} {refund}, including {currency} {interest} interest.\n\n[Signature]")
    return _draft(facts, LETTER_SYSTEM, "letter", llm, template)


def _draft(facts: dict, system: str, purpose: str, llm: LLM | None, template: str) -> Draft:
    if llm is None or not llm.available:
        return Draft(template, False, None, [], "no model configured: template used")
    prompt = "Facts:\n" + "\n".join(f"- {k}: {v}" for k, v in facts.items())
    try:
        reply = llm.complete(system, prompt, purpose=purpose, max_tokens=2048)
    except LLMError as exc:
        return Draft(template, False, None, [], f"model unavailable ({exc}); template used")
    bad = _check(reply.text, facts)
    if bad:
        return Draft(template, False, reply.provider, bad,
                     f"model text had numbers not in the facts ({', '.join(bad)}); template used")
    return Draft(reply.text, True, reply.provider, [])


BOARD_SYSTEM = (
    "You write a short note to an insurer's board risk committee about a premium attestation report. Use ONLY the "
    "facts given. Do not compute, round, estimate or add any number that is not in the facts. Do not give the "
    "attestation opinion yourself and do not recommend signing or not signing: state the opinion given in the facts. "
    "Plain English, 3 to 5 sentences."
)


def summarise_attestation(facts: dict, llm: LLM | None) -> Draft:
    template = (f"{facts['transactions checked']} premium transactions were checked: {facts['verified']} verified, "
                f"{facts['discrepancy']} discrepancies, {facts['unable to verify']} unable to verify. "
                f"Opinion: attestation {facts['opinion']}. Open cases: {facts['open cases']} "
                f"({facts['causes of open cases']}). Evidence chain: {facts['evidence chain']}.")
    return _draft(facts, BOARD_SYSTEM, "attestation_summary", llm, template)
