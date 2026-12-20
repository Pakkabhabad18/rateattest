"""Fix verification: is it really fixed, and were the right people paid the right amount?

Two checks, both deterministic:
  forward_check   re-price every transaction in the affected segment dated on/after the reported fix;
                  pass only if none shows the case's failure pattern. Too few new transactions means
                  "pending", never a pass.
  refund_check    reconcile the insurer's export of refunds actually paid against the approved worksheet:
                  missed, short, excess, duplicate, and payments to customers not on the approved list.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from pathlib import Path

from rateattest.classify import classify
from rateattest.investigate import Condition, match_patterns
from rateattest.money import to_decimal
from rateattest.rulebook import rulebook_hash, select_version
from rateattest.schemas import Result, RuleVersion, Transaction

MIN_FORWARD_TRANSACTIONS = 20


@dataclass
class ForwardCheck:
    status: str  # passed | failed | pending
    checked: int
    still_wrong: list[str] = field(default_factory=list)  # transaction ids still showing the pattern
    other_discrepancies: list[str] = field(default_factory=list)
    message: str = ""


def forward_check(
    pattern: str,
    product_id: str,
    segment: list[Condition],
    fix_date: date,
    txns: list[Transaction],
    versions: list[RuleVersion],
    minimum: int = MIN_FORWARD_TRANSACTIONS,
) -> ForwardCheck:
    # Date windows describe when the error happened; after the fix only the other conditions matter.
    who = [c for c in segment if c.values is not None]
    new = [t for t in txns if t.product_id == product_id and t.txn_date >= fix_date
           and all(c.holds(t) for c in who)]
    if len(new) < minimum:
        return ForwardCheck("pending", len(new), message=(
            f"pending: only {len(new)} new transactions in the segment since {fix_date}; need {minimum}"))
    h = rulebook_hash(versions)
    still, other = [], []
    for t in new:
        res, _ = classify(t, versions, h, "forward-check")
        if res.result != Result.DISCREPANCY:
            continue
        rv = select_version(versions, t.product_id, t.jurisdiction, t.term_start)
        if any(m.pattern == pattern for m in match_patterns(t, rv, versions)):
            still.append(t.transaction_id)
        else:
            other.append(t.transaction_id)
    status = "failed" if still else "passed"
    msg = (f"{len(still)} of {len(new)} new transactions since {fix_date} still show '{pattern}'"
           if still else f"all {len(new)} new transactions since {fix_date} are free of '{pattern}'")
    return ForwardCheck(status, len(new), still, other, msg)


@dataclass
class RefundIssue:
    kind: str  # missed | short | excess | duplicate | not_on_approved_list
    policy_id: str
    approved: Decimal
    paid: Decimal
    payments: int


@dataclass
class RefundCheck:
    status: str  # passed | failed
    approved_total: Decimal
    paid_total: Decimal
    policies_paid_correctly: int
    issues: list[RefundIssue]


def load_refunds_paid(path: str | Path) -> list[tuple[str, Decimal]]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return [(r["policy_id"].strip(), to_decimal(r["amount_paid"])) for r in csv.DictReader(fh)]


def refund_check(approved: dict[str, Decimal], payments: list[tuple[str, Decimal]]) -> RefundCheck:
    paid: dict[str, list[Decimal]] = defaultdict(list)
    for policy, amount in payments:
        paid[policy].append(amount)
    issues: list[RefundIssue] = []
    ok = 0
    for policy in sorted(set(approved) | set(paid)):
        a, ps = approved.get(policy), paid.get(policy, [])
        total = sum(ps, Decimal(0))
        if a is None:
            issues.append(RefundIssue("not_on_approved_list", policy, Decimal(0), total, len(ps)))
        elif not ps:
            issues.append(RefundIssue("missed", policy, a, Decimal(0), 0))
        elif len(ps) > 1:
            issues.append(RefundIssue("duplicate", policy, a, total, len(ps)))
        elif total < a:
            issues.append(RefundIssue("short", policy, a, total, 1))
        elif total > a:
            issues.append(RefundIssue("excess", policy, a, total, 1))
        else:
            ok += 1
    return RefundCheck("failed" if issues else "passed", sum(approved.values(), Decimal(0)),
                       sum((p for _, p in payments), Decimal(0)), ok, issues)
