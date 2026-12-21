"""Historical impact and financial exposure. All money by code, in exact decimals.

Rules (fixed in advance, shown on every refund line):
  - Only Discrepancy results can owe money. Unable to Verify is reported separately, never as owed.
  - Each premium row owes (charged - approved) x the share of the term that premium was in force
    (from its own date to the next change in the term, or to the end of the term).
  - A cancelled term owes (premium kept - approved premium kept) on the cancellation row; earlier
    rows of that term owe nothing extra, because the kept amount already replaced them.
  - Each line is rounded half-up to the currency unit; totals are sums of rounded lines.
  - Undercharges (approved > charged) are listed separately for the insurer. RateAttest never proposes
    billing a customer more.
  - Interest: simple interest at a rate and dates the approver sets per case (default 0).
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from rateattest.money import round_money
from rateattest.schemas import ClassificationResult, Result, RuleVersion, Transaction, TxnType


@dataclass(frozen=True)
class RefundLine:
    policy_id: str
    transaction_id: str
    txn_date: date
    charged: Decimal
    approved: Decimal
    difference: Decimal
    in_force_days: int
    term_days: int
    owed: Decimal
    basis: str  # human-readable formula


@dataclass
class Exposure:
    lines: list[RefundLine]
    undercharges: list[RefundLine]
    unable_count: int
    unable_premium: Decimal
    interest_rate: Decimal = Decimal(0)
    interest_to: date | None = None
    by_year: dict[int, Decimal] = field(default_factory=dict)

    @property
    def total_owed(self) -> Decimal:
        return sum((l.owed for l in self.lines), Decimal(0))

    @property
    def total_interest(self) -> Decimal:
        return sum((self.interest_for(l) for l in self.lines), Decimal(0))

    def interest_for(self, line: RefundLine) -> Decimal:
        if not self.interest_rate or self.interest_to is None:
            return Decimal(0)
        days = max((self.interest_to - line.txn_date).days, 0)
        unit = Decimal(1) if line.owed == line.owed.to_integral_value() else Decimal("0.01")
        return round_money(line.owed * self.interest_rate * days / 365, unit)

    def by_policy(self) -> dict[str, Decimal]:
        out: dict[str, Decimal] = defaultdict(Decimal)
        for l in self.lines:
            out[l.policy_id] += l.owed
        return dict(out)

    def input_hash(self) -> str:
        h = hashlib.sha256()
        for l in sorted(self.lines, key=lambda l: l.transaction_id):
            h.update(f"{l.transaction_id}|{l.charged}|{l.approved}|{l.owed}\n".encode())
        return h.hexdigest()


def compute_exposure(
    case_txn_ids: list[str],
    txns: list[Transaction],
    results: list[ClassificationResult],
    versions: list[RuleVersion],
    unable_in_segment: list[Transaction] | None = None,
    interest_rate: Decimal = Decimal(0),
    interest_to: date | None = None,
) -> Exposure:
    by_id = {t.transaction_id: t for t in txns}
    res = {r.transaction_id: r for r in results}
    unit_of = {v.rule_version_id: v.steps[-1].unit for v in versions}
    in_case = set(case_txn_ids)

    # every transaction of each affected policy term, to know how long each premium was in force
    terms: dict[tuple[str, date], list[Transaction]] = defaultdict(list)
    affected_terms = {(by_id[i].policy_id, by_id[i].term_start) for i in in_case}
    for t in txns:
        if (t.policy_id, t.term_start) in affected_terms:
            terms[(t.policy_id, t.term_start)].append(t)

    order = {TxnType.NEW: 0, TxnType.RENEWAL: 0, TxnType.ENDORSEMENT: 1, TxnType.CANCELLATION: 2}
    lines, under = [], []
    for (_policy, _start), rows in terms.items():
        rows.sort(key=lambda t: (t.txn_date, order[t.txn_type]))
        cancelled = any(t.txn_type == TxnType.CANCELLATION for t in rows)
        for i, t in enumerate(rows):
            if t.transaction_id not in in_case:
                continue
            r = res[t.transaction_id]
            if r.result != Result.DISCREPANCY:
                continue
            unit = unit_of[r.rule_version_id]
            term_days = (t.term_end - t.term_start).days
            if t.txn_type == TxnType.CANCELLATION:
                days, share, basis = term_days, Decimal(1), "premium kept - approved premium kept"
            elif cancelled:
                continue  # superseded by the cancellation row
            else:
                until = rows[i + 1].txn_date if i + 1 < len(rows) else t.term_end
                days = (until - t.txn_date).days
                share = Decimal(days) / Decimal(term_days)
                basis = f"(charged - approved) x {days}/{term_days} days in force"
            owed = round_money(r.difference * days / term_days if t.txn_type != TxnType.CANCELLATION
                               else r.difference, unit)
            line = RefundLine(t.policy_id, t.transaction_id, t.txn_date, t.premium_charged, r.expected_premium,
                              r.difference, days, term_days, owed, basis)
            if owed > 0:
                lines.append(line)
            elif owed < 0:
                under.append(line)  # nothing owed when only the timing was wrong (collected too early)

    by_year: dict[int, Decimal] = defaultdict(Decimal)
    for l in lines:
        by_year[l.txn_date.year] += l.owed
    unable = unable_in_segment or []
    return Exposure(lines=sorted(lines, key=lambda l: l.transaction_id), undercharges=under,
                    unable_count=len(unable), unable_premium=sum((t.premium_charged for t in unable), Decimal(0)),
                    interest_rate=interest_rate, interest_to=interest_to, by_year=dict(sorted(by_year.items())))


def owed_if_stopped_by(e: Exposure, case_txns: list[Transaction], cutoff: date) -> tuple[int, Decimal]:
    """(policies, amount owed) had the error been found and stopped before `cutoff`.

    A policy term counts if its first wrong premium was charged before the cutoff. A cancelled term is dated by
    the sale, not by the cancellation row its refund sits on.
    """
    first: dict[tuple[str, date], date] = {}
    term_of = {}
    for t in case_txns:
        key = (t.policy_id, t.term_start)
        term_of[t.transaction_id] = key
        first[key] = min(first.get(key, t.txn_date), t.txn_date)
    lines = [l for l in e.lines if first[term_of[l.transaction_id]] < cutoff]
    return len({l.policy_id for l in lines}), sum((l.owed for l in lines), Decimal(0))


def unable_in_segment(segment, txns: list[Transaction], results: list[ClassificationResult], product_id: str):
    """Unable to Verify transactions that could belong to the case: every condition we can evaluate holds."""
    res = {r.transaction_id: r for r in results}
    out = []
    for t in txns:
        if t.product_id != product_id or res[t.transaction_id].result != Result.UNABLE_TO_VERIFY:
            continue
        if all(c.holds(t) is not False for c in segment):
            out.append(t)
    return out
