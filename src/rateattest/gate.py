"""Quote Gate: the same check, before the price reaches the customer.

RateAttest normally checks premiums after they were charged. The Quote Gate runs the identical engine on a
quote before it is bound: rating inputs and the quoted premium in, one of three answers out.

    allow   Verified: the quote is the approved premium (or within tolerance, or a documented event explains it)
    block   Discrepancy: the quote is not the approved premium; the answer carries the approved premium and the
            rule that blocks it
    refer   Unable to Verify: an input is missing or invalid, or no signed-off rule covers the date; a person
            decides

Any caller can use it: a web form, a broker system, or an AI sales agent that must ask before it confirms
a price. It is deterministic and never uses a language model. Request and answer are plain JSON:

    uv run python -m rateattest.gate --db data/rateattest.sqlite < request.json

Request: {"product_id", "jurisdiction", "term_start", "channel", "attributes": {...}, "quoted_premium",
          optional "txn_type" (default "new"), "term_end", "discounts_recorded", "quote_id"}
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime

from pydantic import Field

from rateattest.classify import classify
from rateattest.rulebook import rulebook_hash
from rateattest.schemas import Dec, Result, RuleVersion, Transaction, TxnType, _Model

DECISION = {Result.VERIFIED: "allow", Result.DISCREPANCY: "block", Result.UNABLE_TO_VERIFY: "refer"}


class QuoteRequest(_Model):
    product_id: str = Field(min_length=1)
    jurisdiction: str = Field(min_length=1)
    term_start: date
    term_end: date | None = None
    txn_type: TxnType = TxnType.NEW
    channel: str = Field(min_length=1)
    attributes: dict[str, str | None]
    discounts_recorded: list[str] = Field(default_factory=list)
    quoted_premium: Dec
    quote_id: str | None = None


@dataclass
class GateDecision:
    quote_id: str
    decision: str  # allow | block | refer
    result: str
    reason_code: str
    quoted_premium: str
    approved_premium: str | None
    difference: str | None
    rule_version_id: str | None
    message: str
    blocking_rule: str | None = None
    missing: list[str] = field(default_factory=list)
    explanation: list[str] = field(default_factory=list)
    trace: list[dict] = field(default_factory=list)
    rulebook_hash: str = ""
    request_hash: str = ""
    checked_at: str = ""

    def to_json(self) -> dict:
        return asdict(self)


def check_quote(request: QuoteRequest | dict, rulebook: list[RuleVersion]) -> GateDecision:
    req = request if isinstance(request, QuoteRequest) else QuoteRequest.model_validate(request)
    request_hash = req.content_hash()
    quote_id = req.quote_id or f"Q-{request_hash[:10]}"
    term_end = req.term_end or date(req.term_start.year + 1, req.term_start.month, min(req.term_start.day, 28))
    txn = Transaction(
        transaction_id=quote_id, policy_id=quote_id, product_id=req.product_id, jurisdiction=req.jurisdiction,
        txn_type=req.txn_type, txn_date=req.term_start, term_start=req.term_start, term_end=term_end,
        channel=req.channel, attributes=req.attributes, discounts_recorded=req.discounts_recorded,
        premium_charged=req.quoted_premium, source_file="quote-gate", source_row=1,
    )
    h = rulebook_hash(rulebook)
    result, trace = classify(txn, rulebook, h, run_id="QUOTE-GATE")
    decision = DECISION[result.result]
    if decision == "allow":
        message = f"Quote {req.quoted_premium} is the approved premium under {result.rule_version_id}."
    elif decision == "block":
        message = (f"Blocked: quote {req.quoted_premium} is not the approved premium {result.expected_premium} "
                   f"under {result.rule_version_id} (difference {result.difference}). Do not confirm this price.")
    else:
        message = f"Referred to a person: cannot verify ({'; '.join(result.missing)})."
    return GateDecision(
        quote_id=quote_id, decision=decision, result=result.result.value, reason_code=result.reason_code,
        quoted_premium=str(req.quoted_premium),
        approved_premium=None if result.expected_premium is None else str(result.expected_premium),
        difference=None if result.difference is None else str(result.difference),
        rule_version_id=result.rule_version_id, message=message,
        blocking_rule=result.blocking_rule.replace("charged", "quoted") if result.blocking_rule else None,
        missing=list(result.missing), explanation=list(result.explanation),
        trace=[{"step": s.step_no, "rule": s.rule_ref, "what": s.description,
                "after": None if s.value_after is None else str(s.value_after)} for s in (trace.steps if trace else [])],
        rulebook_hash=h, request_hash=request_hash,
        checked_at=datetime.now(UTC).isoformat(timespec="seconds"),
    )


def main() -> None:
    from rateattest import db
    from rateattest.schemas import RuleStatus

    ap = argparse.ArgumentParser(description="Quote Gate: check a quote before it is bound (JSON on stdin)")
    ap.add_argument("--db", default="data/rateattest.sqlite")
    args = ap.parse_args()
    conn = db.connect(args.db)
    book = [v for v in db.load_rule_versions(conn) if v.status == RuleStatus.SIGNED_OFF]
    out = check_quote(json.load(sys.stdin), book)
    print(json.dumps(out.to_json(), indent=2))


if __name__ == "__main__":
    main()


def compare_given(approved: Dec, proposed: Dec, tolerance: Dec) -> dict:
    """Compare a proposed premium with an approved figure the user supplies (not from the Rule Book).
    Exact decimal arithmetic; PASS within tolerance, BLOCK above it, REVIEW below it (an undercharge is not a
    customer harm but needs a person)."""
    from decimal import Decimal

    a, p, t = Decimal(str(approved)), Decimal(str(proposed)), Decimal(str(tolerance))
    if a <= 0 or p <= 0 or t < 0:
        raise ValueError("premiums must be above zero and the tolerance not negative")
    diff = p - a
    decision = "PASS" if abs(diff) <= t else ("BLOCK" if diff > 0 else "REVIEW")
    return {"decision": decision, "approved": str(a), "proposed": str(p), "difference": str(diff),
            "percent": str((diff / a * 100).quantize(Decimal("0.1"))), "tolerance": str(t)}
