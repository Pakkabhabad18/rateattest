"""Three-way classification: Verified, Discrepancy or Unable to Verify.

For each transaction:
  1. Recalculate. If the engine refuses -> Unable to Verify, naming what is missing.
  2. charged == expected                        -> Verified (match)
  3. |charged - expected| <= approved tolerance -> Verified (rounding)
  4. Explanation Search: does a documented legitimate event in the Rule Book reproduce the
     charged premium? (e.g. underwriting discretion 0.90-1.10 on a recorded referral)
                                                -> Verified (explained), listing the event and factor
  5. Otherwise                                  -> Discrepancy, with expected premium, difference and
                                                   the rule that blocks it.
False alarms are kept out by steps 3 and 4, and by never turning missing data into a Discrepancy.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from rateattest.money import round_money
from rateattest.recalc import Unverifiable, recalculate
from rateattest.rulebook import select_version
from rateattest.schemas import (
    CalculationTrace,
    ClassificationResult,
    LegitimateEvent,
    MinimumPremiumStep,
    Result,
    RuleVersion,
    Transaction,
    TxnType,
)


@dataclass(frozen=True)
class Explanation:
    event: str
    factor: Decimal
    reproduced: Decimal


def _premium_with_factor(trace: CalculationTrace, rv: RuleVersion, event: LegitimateEvent, f: Decimal) -> Decimal:
    """Re-run the tail of the calculation with factor f inserted just before `event.applies_before`."""
    idx = next(i for i, s in enumerate(trace.steps) if s.op == event.applies_before)
    p = trace.steps[idx].value_before * f
    if event.applies_before == "minimum_premium":
        minimum = next(s for s in rv.steps if isinstance(s, MinimumPremiumStep)).amount
        p = max(p, minimum)
    return round_money(p, rv.steps[-1].unit)


def explanation_search(
    txn: Transaction, trace: CalculationTrace, rv: RuleVersion
) -> tuple[Explanation | None, list[str]]:
    """Find a documented legitimate event that reproduces the charged premium within tolerance.

    Returns (explanation or None, notes on every event checked). The premium is non-decreasing in
    the factor, so for one factor-range event it is enough to test the factor that would give the
    charged premium exactly (clamped to the filed range) and the two ends of the range.
    """
    notes: list[str] = []
    if txn.txn_type == TxnType.CANCELLATION:
        return None, ["legitimate events are not applied to cancellations"]
    for event in rv.legitimate_events:
        if not all(txn.attributes.get(c.attribute) in c.any_of for c in event.conditions):
            needs = ", ".join(f"{c.attribute} in {c.any_of}" for c in event.conditions)
            notes.append(f"{event.code}: not applicable (needs {needs})")
            continue
        idx = next(i for i, s in enumerate(trace.steps) if s.op == event.applies_before)
        base = trace.steps[idx].value_before
        candidates = [event.factor_min, event.factor_max]
        if base:
            exact = txn.premium_charged / base
            candidates.insert(0, min(max(exact, event.factor_min), event.factor_max))
        for f in candidates:
            value = _premium_with_factor(trace, rv, event, f)
            if abs(txn.premium_charged - value) <= rv.tolerance:
                return Explanation(event.code, f.quantize(Decimal("0.0001")), value), notes
        lo = _premium_with_factor(trace, rv, event, event.factor_min)
        hi = _premium_with_factor(trace, rv, event, event.factor_max)
        notes.append(f"{event.code}: applicable but range {event.factor_min}-{event.factor_max} gives "
                     f"{lo} to {hi}, not {txn.premium_charged}")
    if not rv.legitimate_events:
        notes.append("no documented legitimate events for this rule version")
    return None, notes


def classify(
    txn: Transaction, rulebook: list[RuleVersion], rulebook_hash: str, run_id: str
) -> tuple[ClassificationResult, CalculationTrace | None]:
    out = recalculate(txn, rulebook, rulebook_hash)
    base = dict(run_id=run_id, transaction_id=txn.transaction_id, premium_charged=txn.premium_charged)

    if isinstance(out, Unverifiable):
        return ClassificationResult(**base, result=Result.UNABLE_TO_VERIFY, reason_code=out.reason_code,
                                    missing=out.missing, rule_version_id=None), None

    rv = select_version(rulebook, txn.product_id, txn.jurisdiction, txn.term_start)
    expected = out.expected_premium
    diff = txn.premium_charged - expected
    common = dict(**base, expected_premium=expected, difference=diff, rule_version_id=rv.rule_version_id)
    context = []
    if txn.txn_type == TxnType.ENDORSEMENT:
        context = [f"mid-term change on {txn.txn_date}: priced with the attributes recorded on the change, "
                   f"under {rv.rule_version_id} (in force at term start {txn.term_start})"]

    if diff == 0:
        return ClassificationResult(**common, result=Result.VERIFIED, reason_code="match", explanation=context), out
    if abs(diff) <= rv.tolerance:
        return ClassificationResult(**common, result=Result.VERIFIED, reason_code="rounding",
                                    explanation=context + [f"difference {diff} within approved tolerance "
                                                           f"{rv.tolerance}"]), out

    found, notes = explanation_search(txn, out, rv)
    if found:
        return ClassificationResult(
            **common, result=Result.VERIFIED, reason_code="explained",
            explanation=context + [f"{found.event} factor {found.factor} reproduces {found.reproduced} "
                                   f"({rv.rule_version_id})"]), out

    return ClassificationResult(
        **common, result=Result.DISCREPANCY, reason_code="no_approved_basis",
        explanation=notes,
        blocking_rule=(f"{rv.rule_version_id}: approved premium is {expected}; charged {txn.premium_charged} "
                       f"(difference {diff}) exceeds tolerance {rv.tolerance} and no documented event "
                       f"reproduces it"),
    ), out
