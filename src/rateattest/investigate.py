"""Investigator: from discrepancies to cases with a reproducible root cause.

RateAttest never reads the insurer's configuration, so it cannot point at a line of code. Instead it
re-prices every discrepant transaction under a fixed library of known failure patterns and counts how
many each one reproduces (within the approved tolerance). Patterns (proposal Table 4):

  unfiled_loading     charged = approved premium x a constant loading
  stale_version       charged = premium under the PREVIOUS approved version
  early_version       charged = premium under the NEXT approved version (effective date applied early)
  discount_dropped    charged = approved premium with one eligible discount removed
  wrong_factor        charged = premium with one rating attribute swapped for another valid value
  wrong_step_order    charged = premium with two adjacent steps swapped (e.g. minimum before a discount)
  cap_not_applied     charged = premium with a regulatory renewal cap left out (IRDAI senior 10% cap)
  early_collection    the amount is right but it was collected before the approved window opened

Then, per case:
  - segment: a short rule (greedy, decision-tree style) that describes which transactions are affected
  - onset:   the date of the first discrepant transaction with that pattern
  - affected transactions and policies: from the full history in the run
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from rateattest.money import round_money
from rateattest.recalc import PriceError, price, rating_inputs
from rateattest.rulebook import select_version
from rateattest.schemas import (
    BaseRateStep,
    CapIncreaseStep,
    ClassificationResult,
    DeriveBandStep,
    DiscountStep,
    FactorStep,
    MinimumPremiumStep,
    Result,
    RoundStep,
    RuleVersion,
    Transaction,
    TxnType,
)

PATTERN_LABELS = {
    "unfiled_loading": "Unfiled loading",
    "stale_version": "Stale rate version",
    "early_version": "Effective date applied early",
    "discount_dropped": "Discount dropped",
    "wrong_factor": "Wrong factor for an attribute",
    "wrong_step_order": "Wrong order of steps",
    "cap_not_applied": "Regulatory cap not applied",
    "early_collection": "Premium collected too early",
    "cause_not_reproduced": "Cause not reproduced",
}


@dataclass(frozen=True)
class PatternMatch:
    pattern: str
    detail: str  # e.g. "1.70", "B-MOTOR-CA-v2", "ONLINE", "territory T3->T4"


@dataclass
class Condition:
    column: str
    values: tuple[str, ...] | None = None  # categorical: value in values
    start: date | None = None  # date window (inclusive)
    end: date | None = None
    low: Decimal | None = None  # numeric range (inclusive), e.g. age 60 to 77
    high: Decimal | None = None

    def holds(self, t: Transaction) -> bool | None:
        v = _column(t, self.column)
        if v is None:
            return None
        if self.values is not None:
            return v in self.values
        if self.low is not None:
            n = _num(v)
            return None if n is None else self.low <= n <= self.high
        return self.start <= v <= self.end

    def __str__(self) -> str:
        if self.values is not None:
            vals = ", ".join(self.values)
            return f"{self.column} = {vals}" if len(self.values) == 1 else f"{self.column} in {{{vals}}}"
        if self.low is not None:
            return f"{self.column} from {self.low} to {self.high}"
        return f"{self.column} from {self.start} to {self.end}"


def _num(v) -> Decimal | None:
    if isinstance(v, (int, Decimal)):
        return Decimal(v)
    try:
        return Decimal(str(v))
    except Exception:
        return None


@dataclass
class Finding:
    case_key: str
    product_id: str
    pattern: str
    details: Counter
    transaction_ids: list[str]
    reproduced: int
    segment: list[Condition] = field(default_factory=list)
    segment_precision: float = 0.0
    onset: date | None = None
    policies: int = 0

    @property
    def label(self) -> str:
        return PATTERN_LABELS[self.pattern]

    def headline(self) -> str:
        n = f"{len(self.transaction_ids):,}"
        if self.pattern == "cause_not_reproduced":
            return f"Cause not reproduced: {n} discrepant transactions; sent to an analyst with the segment description"
        params = ", ".join(f"{d} ({c:,})" for d, c in self.details.most_common())
        return f"{self.label}: {self.reproduced:,} of {n} discrepant transactions reproduce [{params}]"

    def segment_text(self) -> str:
        return " and ".join(str(c) for c in self.segment) or "(whole product)"


# --------------------------------------------------------------------------- pattern tests


def _p(rv_id: str, steps, attrs) -> Decimal | None:
    try:
        return price(rv_id, steps, attrs, with_trace=False)[0]
    except PriceError:
        return None


def _close(a: Decimal | None, b: Decimal, tol: Decimal) -> bool:
    return a is not None and abs(a - b) <= tol


def _cancel_adjust(t: Transaction, premium: Decimal | None, unit: Decimal) -> Decimal | None:
    if premium is None or t.txn_type != TxnType.CANCELLATION:
        return premium
    return round_money(premium * (t.txn_date - t.term_start).days / (t.term_end - t.term_start).days, unit)


def match_patterns(t: Transaction, rv: RuleVersion, versions: list[RuleVersion]) -> list[PatternMatch]:
    """Every failure pattern that reproduces this transaction's charged premium."""
    out: list[PatternMatch] = []
    steps, attrs, tol, unit = rv.steps, rating_inputs(t), rv.tolerance, rv.steps[-1].unit
    charged = t.premium_charged

    def check(alt_steps, alt_attrs=attrs, rv_id=rv.rule_version_id) -> bool:
        return _close(_cancel_adjust(t, _p(rv_id, alt_steps, alt_attrs), unit), charged, tol)

    # unfiled loading: constant multiplier on the approved premium before rounding
    pre = _p(rv.rule_version_id, steps[:-1], attrs)
    if pre:
        full = pre
        if t.txn_type == TxnType.CANCELLATION:
            full = pre * (t.txn_date - t.term_start).days / (t.term_end - t.term_start).days
        ratio = charged / full
        # Try a "round" loading first (multiples of 0.05, as loadings usually are), then 0.01 steps.
        for step in (Decimal("0.05"), Decimal("0.01")):
            loading = (ratio / step).quantize(Decimal(1)) * step
            if (loading != 1 and Decimal("0.5") <= loading <= Decimal("3")
                    and _close(round_money(full * loading, unit), charged, tol)):
                out.append(PatternMatch("unfiled_loading", f"{loading:.2f}"))
                break

    # stale or early version
    same = sorted((v for v in versions if v.product_id == rv.product_id and v.jurisdiction == rv.jurisdiction
                   and v.rule_version_id != rv.rule_version_id), key=lambda v: v.effective_from)
    for other in same:
        if check(other.steps, rv_id=other.rule_version_id):
            kind = "stale_version" if other.effective_from < rv.effective_from else "early_version"
            out.append(PatternMatch(kind, other.rule_version_id))

    # discount dropped (only discounts the customer qualifies for)
    for i, s in enumerate(steps):
        if isinstance(s, DiscountStep):
            if all(attrs.get(c.attribute) in c.any_of for c in s.eligibility):
                if check(steps[:i] + steps[i + 1:]):
                    out.append(PatternMatch("discount_dropped", s.code))

    # regulatory cap not applied (e.g. a senior's renewal raised by more than the 10% IRDAI cap)
    for i, s in enumerate(steps):
        # (its conditions may use bands derived during pricing, so just re-price without it; where the cap did
        # not bind, leaving it out gives the approved premium again, which is not the charged one)
        if isinstance(s, CapIncreaseStep):
            if check(steps[:i] + steps[i + 1:]):
                out.append(PatternMatch("cap_not_applied", s.code))

    # wrong factor: swap one raw attribute for another valid value
    candidates: dict[str, set[str]] = defaultdict(set)
    derived = {s.target_attribute for s in steps if isinstance(s, DeriveBandStep)}
    for s in steps:
        if isinstance(s, BaseRateStep):
            for d_i, dim in enumerate(s.dimensions):
                if dim not in derived:
                    candidates[dim] |= {r.keys[d_i] for r in s.rows}
        elif isinstance(s, FactorStep) and s.attribute not in derived:
            candidates[s.attribute] |= set(s.values)
    for attr, values in sorted(candidates.items()):
        for v in sorted(values - {attrs.get(attr)}):
            if check(steps, {**attrs, attr: v}):
                out.append(PatternMatch("wrong_factor", f"{attr} {attrs.get(attr)}->{v}"))

    # wrong order of steps: swap two adjacent money steps (never the bands, base rate or final round)
    movable = (FactorStep, DiscountStep, MinimumPremiumStep)
    for i in range(len(steps) - 2):
        a, b = steps[i], steps[i + 1]
        if isinstance(a, movable) and isinstance(b, movable) and (
                isinstance(a, MinimumPremiumStep) or isinstance(b, MinimumPremiumStep)):
            swapped = steps[:i] + [b, a] + steps[i + 2:]
            if check(swapped):
                out.append(PatternMatch("wrong_step_order", f"{_name(a)} <-> {_name(b)}"))
    return out


def _name(step) -> str:
    return getattr(step, "code", None) or getattr(step, "name", None) or step.op


# --------------------------------------------------------------------------- segment description


DAYS_BEFORE = "days before term start: "


def _column(t: Transaction, col: str):
    if col.startswith(DAYS_BEFORE):  # a date column seen as "how many days before the term started"
        raw = t.attributes.get(col[len(DAYS_BEFORE):])
        try:
            return (t.term_start - date.fromisoformat(raw)).days if raw else None
        except ValueError:
            return None
    if col == "channel":
        return t.channel
    if col == "txn_type":
        return t.txn_type.value
    if col in ("term_start", "txn_date"):
        return getattr(t, col)
    return t.attributes.get(col)


def _is_date(v) -> bool:
    try:
        date.fromisoformat(str(v))
        return True
    except ValueError:
        return False


def describe_segment(case: list[Transaction], population: list[Transaction], max_conditions: int = 4
                     ) -> tuple[list[Condition], float]:
    """Greedy, decision-tree style: add the condition that best separates the case from the rest.

    Each condition keeps every case transaction (recall stays 100%); we pick the one that raises
    precision most, and stop at 99.9% precision, at max_conditions, or when nothing helps by 1 point.
    """
    columns = ["channel", "txn_type"] + sorted({k for t in case for k in t.attributes})
    candidates: list[Condition] = []
    for col in columns:
        case_vals = {_column(t, col) for t in case}
        pop_vals = {_column(t, col) for t in population}
        if None in case_vals or not case_vals <= pop_vals:
            continue
        if len(pop_vals) <= 12 and case_vals < pop_vals:
            candidates.append(Condition(col, values=tuple(sorted(case_vals))))
        # many distinct values: a numeric range (age 60 to 77), or for a date column, days before the term start
        if len(pop_vals) > 12 and None not in case_vals:
            if all(_num(v) is not None for v in case_vals):
                nums = [_num(v) for v in case_vals]
                candidates.append(Condition(col, low=min(nums), high=max(nums)))
            elif all(_is_date(v) for v in case_vals):
                days = [_column(t, DAYS_BEFORE + col) for t in case]
                candidates.append(Condition(DAYS_BEFORE + col, low=Decimal(min(days)), high=Decimal(max(days))))
    for col in ("term_start", "txn_date"):
        candidates.append(Condition(col, start=min(_column(t, col) for t in case),
                                    end=max(_column(t, col) for t in case)))

    case_ids = {t.transaction_id for t in case}
    chosen: list[Condition] = []
    current = population
    precision = len(case_ids) / len(current) if current else 0.0
    while len(chosen) < max_conditions and precision < 0.999:
        best, best_prec, best_rows = None, precision, current
        for c in candidates:
            if c in chosen:
                continue
            rows = [t for t in current if c.holds(t)]
            if rows:
                prec = sum(t.transaction_id in case_ids for t in rows) / len(rows)
                if prec > best_prec + 0.01:
                    best, best_prec, best_rows = c, prec, rows
        if best is None:
            break
        chosen.append(best)
        current, precision = best_rows, best_prec
    return chosen, precision


# --------------------------------------------------------------------------- investigation


def investigate(
    txns: list[Transaction], results: list[ClassificationResult], versions: list[RuleVersion]
) -> list[Finding]:
    """Group a run's discrepancies into cases, each with its best-reproducing failure pattern."""
    by_id = {t.transaction_id: t for t in txns}
    res = {r.transaction_id: r for r in results}
    discrepant = [by_id[r.transaction_id] for r in results if r.result == Result.DISCREPANCY]

    matches: dict[str, list[PatternMatch]] = {}
    counts: dict[str, Counter] = defaultdict(Counter)
    for t in discrepant:
        rv = select_version(versions, t.product_id, t.jurisdiction, t.term_start)
        if res[t.transaction_id].reason_code == "collected_too_early":
            # Nothing to re-price: the amount is right, the timing is not. Detail = how early, in 30-day steps.
            w = rv.collection_window
            days = (t.term_start - date.fromisoformat(t.attributes[w.collected_attribute])).days
            lo = w.max_days_before_start + 1 + 30 * ((days - w.max_days_before_start - 1) // 30)
            m = [PatternMatch("early_collection", f"{lo}-{lo + 29} days early")]
        else:
            m = match_patterns(t, rv, versions)
        matches[t.transaction_id] = m
        for name in {x.pattern for x in m}:
            counts[t.product_id][name] += 1

    groups: dict[tuple[str, str], list[Transaction]] = defaultdict(list)
    details: dict[tuple[str, str], Counter] = defaultdict(Counter)
    for t in discrepant:
        m = matches[t.transaction_id]
        if m:
            best = max({x.pattern for x in m}, key=lambda name: (counts[t.product_id][name], name))
            for x in m:
                if x.pattern == best:
                    details[(t.product_id, best)][x.detail] += 1
                    break
        else:
            best = "cause_not_reproduced"
        groups[(t.product_id, best)].append(t)

    findings = []
    for (product, pattern), case in sorted(groups.items()):
        population = [by_id[r.transaction_id] for r in results
                      if r.result != Result.UNABLE_TO_VERIFY and by_id[r.transaction_id].product_id == product]
        segment, precision = describe_segment(case, population)
        findings.append(Finding(
            case_key=f"{product}:{pattern}",
            product_id=product,
            pattern=pattern,
            details=details[(product, pattern)],
            transaction_ids=sorted(t.transaction_id for t in case),
            reproduced=0 if pattern == "cause_not_reproduced" else len(case),
            segment=segment,
            segment_precision=precision,
            onset=min(t.txn_date for t in case),
            policies=len({t.policy_id for t in case}),
        ))
    return findings
