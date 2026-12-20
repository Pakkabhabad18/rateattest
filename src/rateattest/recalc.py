"""Independent Recalculation Engine.

Recomputes the premium a transaction should have been charged, using ONLY:
  - the signed-off rule version in force on the transaction's term start, and
  - the rating attributes recorded on the transaction.
It never reads the insurer's pricing setup, never uses floats and never uses an LLM.

Two possible outcomes for each transaction:
  - CalculationTrace: the expected premium plus every step that produced it
  - Unverifiable:     why it could not be recomputed, naming exactly what is missing

`price()` is the pure core: rule steps + attributes in, premium + trace out. Step 5's failure-pattern
tests reuse it with modified steps (an older version, a dropped discount, a swapped attribute).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import ROUND_FLOOR, Decimal

from rateattest import ENGINE_VERSION
from rateattest.money import MoneyError, round_money, to_decimal
from rateattest.rulebook import select_version
from rateattest.schemas import (
    BaseRateStep,
    CalculationTrace,
    CapIncreaseStep,
    Condition,
    DeriveBandStep,
    DiscountStep,
    FactorStep,
    LoadingStep,
    MinimumPremiumStep,
    RoundStep,
    RuleStatus,
    RuleVersion,
    TraceStep,
    Transaction,
    TxnType,
)


@dataclass(frozen=True)
class Unverifiable:
    """Why a premium could not be recomputed. Becomes an 'Unable to Verify' result in Step 4."""

    reason_code: str  # no_rule_for_date | rule_not_signed_off | missing_attribute | invalid_attribute
    missing: list[str] = field(default_factory=list)
    rule_version_id: str | None = None


class PriceError(Exception):
    def __init__(self, reason_code: str, missing: list[str]):
        self.reason_code, self.missing = reason_code, missing


def _fmt(x: Decimal | None) -> str:
    return "" if x is None else f"{x:,}"


def _value(attrs: dict[str, str | None], name: str) -> str:
    v = attrs.get(name)
    if v is None or v == "":
        raise PriceError("missing_attribute", [name])
    return v


def _number(attrs: dict[str, str | None], name: str) -> Decimal:
    raw = _value(attrs, name)
    try:
        return to_decimal(raw)
    except MoneyError:
        raise PriceError("invalid_attribute", [f"{name}={raw!r} is not a number"]) from None


def rating_inputs(txn: Transaction) -> dict[str, str | None]:
    """The values a rule step may read: the export's rating attributes plus the transaction type."""
    return {**txn.attributes, "txn_type": txn.txn_type.value}


def _holds(conditions: list[Condition], attrs: dict[str, str | None]) -> bool:
    return all(_value(attrs, c.attribute) in c.any_of for c in conditions)


def price(
    rule_version_id: str, steps: list, attributes: dict[str, str | None], *, with_trace: bool = True
) -> tuple[Decimal, list[TraceStep]]:
    """Run the rating steps in order. Raises PriceError if an input is missing or invalid.

    with_trace=False skips building the trace (used when the investigator re-prices thousands of
    transactions under alternative hypotheses).
    """
    attrs = dict(attributes)
    trace: list[TraceStep] = []
    p: Decimal | None = None

    def record(i: int, op: str, label: str, description: str, before, after, **inputs: str) -> None:
        if not with_trace:
            return
        trace.append(
            TraceStep(
                step_no=len(trace) + 1,
                op=op,
                rule_ref=f"{rule_version_id}#{i} {label}",
                description=description,
                inputs={k: v for k, v in inputs.items() if v},
                value_before=before,
                value_after=after,
            )
        )

    for i, step in enumerate(steps, start=1):
        if isinstance(step, DeriveBandStep):
            x = _number(attrs, step.source_attribute)
            band = next((b for b in step.bands if b.lower <= x <= b.upper), None)
            if band is None:
                raise PriceError("invalid_attribute", [f"{step.source_attribute}={x} is outside the filed bands"])
            attrs[step.target_attribute] = band.label
            record(i, step.op, f"derive_band:{step.target_attribute}",
                   f"{step.source_attribute} {x} falls in band '{band.label}' ({band.lower} to {band.upper})",
                   p, p, source=step.citation.locator if step.citation else "")

        elif isinstance(step, BaseRateStep):
            keys = [_value(attrs, d) for d in step.dimensions]
            row = next((r for r in step.rows if r.keys == keys), None)
            if row is None:
                raise PriceError("invalid_attribute",
                            [f"no filed rate for {dict(zip(step.dimensions, keys))}"])
            where = ", ".join(f"{d}={k}" for d, k in zip(step.dimensions, keys))
            if step.exposure_attribute:
                exposure = _number(attrs, step.exposure_attribute)
                if exposure <= 0:
                    raise PriceError("invalid_attribute", [f"{step.exposure_attribute}={exposure} must be positive"])
                p = row.rate * exposure / step.per_units
                desc = (f"Base rate {row.rate} per {_fmt(step.per_units)} x {step.exposure_attribute} "
                        f"{_fmt(exposure)} = {_fmt(p)} ({where})")
            else:
                p = row.rate
                desc = f"Base premium {_fmt(p)} ({where})"
            record(i, step.op, "base_rate", desc, None, p, source=row.citation.locator if row.citation else "")

        elif isinstance(step, FactorStep):
            key = _value(attrs, step.attribute)
            if key not in step.values:
                raise PriceError("invalid_attribute", [f"{step.attribute}={key!r} has no filed factor"])
            f = step.values[key]
            before, p = p, p * f
            record(i, step.op, f"factor:{step.name}", f"x {f} for {step.attribute}={key}", before, p,
                   source=step.citation.locator if step.citation else "")

        elif isinstance(step, DiscountStep):
            if _holds(step.eligibility, attrs):
                before, p = p, p * (1 - step.pct)
                record(i, step.op, f"discount:{step.code}", f"{step.code} applies: x (1 - {step.pct})",
                       before, p, source=step.citation.locator if step.citation else "")
            else:
                record(i, step.op, f"discount:{step.code}", f"{step.code} not eligible: unchanged", p, p)

        elif isinstance(step, LoadingStep):
            if _holds(step.conditions, attrs):
                before, p = p, p * (1 + step.pct)
                record(i, step.op, f"loading:{step.code}", f"{step.code} applies: x (1 + {step.pct})",
                       before, p, source=step.citation.locator if step.citation else "")
            else:
                record(i, step.op, f"loading:{step.code}", f"{step.code} does not apply: unchanged", p, p)

        elif isinstance(step, CapIncreaseStep):
            if _holds(step.conditions, attrs):
                prior = _number(attrs, step.prior_attribute)
                cap = (prior * (1 + step.max_increase)).quantize(step.unit, rounding=ROUND_FLOOR)
                before, p = p, min(p, cap)
                note = (f"capped at {_fmt(cap)}" if p != before else f"within the cap of {_fmt(cap)}: unchanged")
                record(i, step.op, f"cap_increase:{step.code}",
                       f"{step.code}: at most prior premium {_fmt(prior)} x (1 + {step.max_increase}), rounded down "
                       f"to {step.unit}; {note}", before, p,
                       source=step.citation.locator if step.citation else "")
            else:
                record(i, step.op, f"cap_increase:{step.code}", f"{step.code} does not apply: unchanged", p, p)

        elif isinstance(step, MinimumPremiumStep):
            before, p = p, max(p, step.amount)
            note = "minimum applies" if p != before else "above minimum: unchanged"
            record(i, step.op, "minimum_premium", f"Minimum premium {_fmt(step.amount)}: {note}", before, p,
                   source=step.citation.locator if step.citation else "")

        elif isinstance(step, RoundStep):
            before, p = p, round_money(p, step.unit)
            record(i, step.op, "round", f"Round half-up to {step.unit}", before, p,
                   source=step.citation.locator if step.citation else "")

        else:  # pragma: no cover - the schema only allows the step types above
            raise TypeError(f"unknown step {step!r}")

    return p, trace


def recalculate(
    txn: Transaction, rulebook: list[RuleVersion], rulebook_hash: str
) -> CalculationTrace | Unverifiable:
    """Expected premium for one transaction, with its full trace, or the reason it can't be computed."""
    rv = select_version(rulebook, txn.product_id, txn.jurisdiction, txn.term_start)
    if rv is None:
        return Unverifiable(
            "no_rule_for_date",
            [f"signed-off rule for {txn.product_id}/{txn.jurisdiction} on {txn.term_start.isoformat()}"],
        )
    if rv.status != RuleStatus.SIGNED_OFF:
        return Unverifiable("rule_not_signed_off", [f"sign-off of {rv.rule_version_id}"], rv.rule_version_id)

    missing = [a for a in rv.required_attributes if not txn.attributes.get(a)]
    if missing:
        return Unverifiable("missing_attribute", missing, rv.rule_version_id)

    try:
        premium, steps = price(rv.rule_version_id, rv.steps, rating_inputs(txn))
    except PriceError as stop:
        return Unverifiable(stop.reason_code, stop.missing, rv.rule_version_id)

    if txn.txn_type == TxnType.CANCELLATION:
        # Approved premium for the period actually covered: pro rata by days (Rule Book cancellation_basis)
        unit = rv.steps[-1].unit
        term_days = (txn.term_end - txn.term_start).days
        covered = (txn.txn_date - txn.term_start).days
        before = premium
        premium = round_money(premium * covered / term_days, unit)
        steps.append(
            TraceStep(
                step_no=len(steps) + 1,
                op="pro_rata_cancellation",
                rule_ref=f"{rv.rule_version_id} cancellation_basis:{rv.cancellation_basis}",
                description=(f"Cancelled on {txn.txn_date}: kept premium = {_fmt(before)} x {covered} / "
                             f"{term_days} days, rounded half-up to {unit}"),
                inputs={"covered_days": str(covered), "term_days": str(term_days)},
                value_before=before,
                value_after=premium,
            )
        )

    return CalculationTrace(
        transaction_id=txn.transaction_id,
        rule_version_id=rv.rule_version_id,
        rulebook_hash=rulebook_hash,
        engine_version=ENGINE_VERSION,
        steps=steps,
        expected_premium=premium,
    )
