"""Generate the synthetic books, the planted scenarios and the hidden answer key.

    uv run python -m insurer_sim.generate            # default seed 2026
    uv run python -m insurer_sim.generate --seed 7 --out /tmp/x

Writes
    <out>/data/exports/bookA_export.csv          Book A, FY2017-18 to 30 Sep 2025
    <out>/data/exports/bookA_export_postfix.csv  Book A, Oct-Dec 2025, after the reported fix (scenario 11)
    <out>/data/exports/bookB_export.csv          Book B, 2022-12 to 2025-12
    <out>/data/exports/bookA_refunds_paid.csv    refunds the insurer says it paid (scenario 11, with planted errors)
    <out>/data/exports/bookB_refunds_paid.csv    refunds paid for the Book B stale-version case (all correct)
    <out>/data/exports/bookC_export.csv          Book C, Indian individual health, Apr 2021 to Mar 2026
    <out>/answer_key/transactions.csv            truth for every transaction (scoring only)
    <out>/answer_key/policy_refunds.csv          true amount owed per policy and cause
    <out>/answer_key/cases.json                  planted causes: segment, onset, counts, totals
    <out>/answer_key/manifest.json               seed and file hashes

Scenario numbers follow Table 9 of the proposal.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from calendar import monthrange
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from insurer_sim import production_config as cfg
from insurer_sim.pricing import (health_version_for, motor_version_for, price_health, price_loan, price_motor,
                                 pro_rata_kept)

D = Decimal
DEFAULT_SEED = 2026

A_START, A_END = date(2017, 4, 1), date(2025, 9, 30)
A_POST_START, A_POST_END = date(2025, 10, 1), date(2025, 12, 31)
B_START, B_END = date(2023, 1, 1), date(2025, 12, 31)
B_LEGACY_START = date(2022, 12, 1)  # before the first filing: no rule (scenario 9)
C_START, C_NEW_END, C_END = date(2021, 4, 1), date(2025, 3, 31), date(2026, 3, 31)
N_C = 3_000

N_A, N_A_POST, N_B, N_B_LEGACY = 20_000, 600, 4_000, 40

A_ATTRS = ["loan_type", "tenure_months", "sum_insured"]
B_ATTRS = ["territory", "driver_age", "score_band", "multi_policy", "claims_3y", "sale_channel", "uw_referral"]
C_ATTRS = ["age", "sum_insured_tier", "zone", "prior_premium", "premium_collected_date"]
CORE = ["transaction_id", "policy_id", "product_id", "jurisdiction", "txn_type", "txn_date",
        "term_start", "term_end", "channel", "discounts_recorded", "premium_charged"]


# --------------------------------------------------------------------------- helpers


def add_months(d: date, months: int) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    y, m = d.year + y, m + 1
    return date(y, m, min(d.day, monthrange(y, m)[1]))


def rand_date(rng: random.Random, start: date, end: date) -> date:
    return start + timedelta(days=rng.randint(0, (end - start).days))


def r2(x: Decimal) -> Decimal:
    return x.quantize(D("0.01"), rounding=ROUND_HALF_UP)


@dataclass
class Txn:
    book: str
    policy_id: str
    txn_type: str
    txn_date: date
    term_start: date
    term_end: date
    channel: str
    attrs: dict  # as exported (None = blank cell)
    discounts: list[str]
    charged: Decimal
    # ---- truth (answer key only) ----
    true_expected: Decimal | None
    result: str
    reason: str
    scenario: int | None = None
    cause: str | None = None
    explanation: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    owed: Decimal = D(0)
    file: str = ""
    transaction_id: str = ""


def weighted(rng: random.Random, options: dict):
    keys = list(options)
    return rng.choices(keys, weights=[options[k] for k in keys])[0]


# --------------------------------------------------------------------------- Book A


def _book_a_policy(rng, pid, start, export_end, file, forced=None) -> list[Txn]:
    if forced:
        channel, lt, tenure, si, missing = forced["channel"], forced["loan_type"], forced["tenure"], forced["si"], False
    else:
        channel = weighted(rng, {"bank": 60, "branch": 25, "agent": 15})
        lt = weighted(rng, {"gold": 25, "personal": 30, "security": 10, "home": 20, "business": 15})
        tenure = rng.choice({"gold": [6, 12, 24, 36], "personal": [12, 24, 36, 48, 60], "security": [12, 24, 36],
                             "home": [60, 84, 120], "business": [12, 24, 36, 48, 60, 84]}[lt])
        lo, hi = {"gold": (50, 500), "personal": (100, 1500), "security": (100, 2500),
                  "home": (1000, 7500), "business": (200, 3000)}[lt]
        si = rng.randint(lo, hi) * 1000
        missing = rng.random() < 0.008

    bug = cfg.BUGS["unfiled_loading"]
    loading = D(1)
    if channel == bug["channel"] and lt in bug["loading"]:
        if start < bug["fixed_from"] or lt in bug["still_broken_after_fix"]:
            loading = bug["loading"][lt]

    term_end = add_months(start, tenure)
    expected = price_loan(lt, tenure, D(si))
    charged = price_loan(lt, tenure, D(si), loading)
    attrs = {"loan_type": None if missing else lt, "tenure_months": str(tenure), "sum_insured": str(si)}
    post = start >= A_POST_START

    def classify(t: Txn, charged_amt, expected_amt, scen_bug):
        if missing:
            t.result, t.reason, t.missing, t.scenario = "Unable to Verify", "missing_attribute", ["loan_type"], 9
        elif charged_amt != expected_amt:
            t.result, t.reason, t.cause = "Discrepancy", "no_approved_basis", "unfiled_loading"
            t.scenario = 11 if post else scen_bug
            t.owed = charged_amt - expected_amt
        else:
            t.result, t.reason = "Verified", "match"

    new = Txn("A", pid, "new", start, start, term_end, channel, attrs, [], charged, expected, "", "", file=file)
    classify(new, charged, expected, 1)
    txns = [new]

    term_days = (term_end - start).days
    if not forced and rng.random() < 0.08 and term_days > 60:
        cancel = start + timedelta(days=rng.randint(30, term_days - 1))
        if cancel <= export_end:
            covered = (cancel - start).days
            kept_c = pro_rata_kept(charged, covered, term_days, cfg.LOAN_ROUND)
            kept_e = pro_rata_kept(expected, covered, term_days, cfg.LOAN_ROUND)
            can = Txn("A", pid, "cancellation", cancel, start, term_end, channel, dict(attrs), [], kept_c, kept_e,
                      "", "", file=file)
            classify(can, kept_c, kept_e, 10)
            # The premium owed back is on what the insurer kept, so the new-business line owes nothing extra.
            new.owed = D(0)
            txns.append(can)
    return txns


def gen_book_a(rng: random.Random) -> list[Txn]:
    txns: list[Txn] = []
    # Forced onset policy: first day of the data, bank gold loan (the hand-check example: 900 vs 1530)
    txns += _book_a_policy(rng, "A0000001", A_START, A_END, "bookA_export.csv",
                           forced={"channel": "bank", "loan_type": "gold", "tenure": 36, "si": 200000})
    for i in range(2, N_A + 1):
        txns += _book_a_policy(rng, f"A{i:07d}", rand_date(rng, A_START, A_END), A_END, "bookA_export.csv")
    for i in range(N_A + 1, N_A + N_A_POST + 1):
        txns += _book_a_policy(rng, f"A{i:07d}", rand_date(rng, A_POST_START, A_POST_END), A_POST_END,
                               "bookA_export_postfix.csv")
    return txns


# --------------------------------------------------------------------------- Book B


def _discounts_for(attrs: dict, dropped: str | None = None) -> list[str]:
    out = [code for code, a, v, _ in cfg.MOTOR_DISCOUNTS if attrs.get(a) == v and code != dropped]
    return out


def _book_b_policy(rng, pid, start, forced=None) -> list[Txn]:
    forced = forced or {}
    channel = forced.get("sale_channel") or weighted(rng, {"online": 40, "agent": 35, "phone": 25})
    attrs = {
        "territory": forced.get("territory") or rng.choice(["T1", "T2", "T3", "T4", "T5"]),
        "driver_age": rng.randint(18, 80),
        "score_band": weighted(rng, {"A": 20, "B": 40, "C": 25, "D": 15}),
        "multi_policy": "Y" if rng.random() < 0.35 else "N",
        "claims_3y": weighted(rng, {"0": 60, "1": 30, "2": 10}),
        "sale_channel": channel,
    }
    stale, wrong, drop = cfg.BUGS["stale_version"], cfg.BUGS["wrong_factor"], cfg.BUGS["discount_dropped"]
    txns: list[Txn] = []
    t, first = start, True
    while t <= B_END:
        version = motor_version_for(t)
        legacy = t < B_START
        term_end = add_months(t, 12)
        term_days = (term_end - t).days
        missing_age = not forced and rng.random() < 0.01
        is_stale = stale["from"] <= t < stale["until"]
        is_wrong = attrs["territory"] == wrong["territory"] and wrong["from"] <= t < wrong["until"]
        in_wrong_window = wrong["from"] <= t < wrong["until"]
        phone = channel == "phone"

        discretion = D(1)
        if (channel == "agent" and not (legacy or missing_age or is_stale or is_wrong or forced)
                and rng.random() < 0.06):
            discretion = D(rng.choice(["0.90", "0.95", "1.05", "1.10"]))

        def exported(a: dict, referral: bool) -> dict:
            e = {k: str(v) for k, v in a.items()}
            e["uw_referral"] = "Y" if referral else "N"
            if missing_age:
                e["driver_age"] = None
            return e

        # ---- new business or renewal
        charged = price_motor(version, attrs,
                              base_version=stale["used_version"] if is_stale else None,
                              territory_as=wrong["priced_as"] if is_wrong else None,
                              round_each_step=phone, discretion=discretion)
        expected = None if legacy else price_motor(version, attrs)
        tx = Txn("B", pid, "new" if first else "renewal", t, t, term_end, channel,
                 exported(attrs, discretion != 1), _discounts_for(attrs), charged, expected, "", "",
                 file="bookB_export.csv")
        txns.append(tx)
        term_txns = [tx]

        # ---- maybe one mid-term change
        endorse = None
        if not (legacy or is_stale or in_wrong_window or discretion != 1) and (
                forced.get("endorse_on") or (not forced and rng.random() < 0.25)):
            e_date = forced.get("endorse_on") or t + timedelta(days=rng.randint(15, term_days - 15))
            if e_date <= B_END and t < e_date < term_end:
                new_attrs = dict(attrs)
                if forced.get("endorse_on") or rng.random() < 0.5:
                    change = "territory"
                    new_attrs["territory"] = rng.choice([x for x in ["T1", "T2", "T4", "T5"] if x != attrs["territory"]])
                else:
                    change = "multi_off" if attrs["multi_policy"] == "Y" else "multi_on"
                    new_attrs["multi_policy"] = "N" if change == "multi_off" else "Y"
                dropped = drop["discount"] if (e_date >= drop["from"] and channel == "online") else None
                e_charged = price_motor(version, new_attrs, drop_discount=dropped, round_each_step=phone)
                e_expected = price_motor(version, new_attrs)
                endorse = Txn("B", pid, "endorsement", e_date, t, term_end, channel, exported(new_attrs, False),
                              _discounts_for(new_attrs, dropped), e_charged, e_expected, "", "",
                              file="bookB_export.csv")
                endorse.explanation = ["ENDORSEMENT:" + change]
                endorse.scenario = 6 if change == "multi_off" else 5
                endorse._dropped = dropped  # type: ignore[attr-defined]
                txns.append(endorse)
                term_txns.append(endorse)
                attrs = new_attrs

        # ---- truth for this term's transactions
        for i, x in enumerate(term_txns):
            in_force_to = term_txns[i + 1].txn_date if i + 1 < len(term_txns) else term_end
            days = (in_force_to - x.txn_date).days
            if legacy:
                x.result, x.reason, x.scenario = "Unable to Verify", "no_rule_for_date", 9
                x.missing = [f"signed-off rule for B-MOTOR/CA on {x.term_start.isoformat()}"]
                x.explanation = []
            elif missing_age:
                x.result, x.reason, x.scenario, x.missing = "Unable to Verify", "missing_attribute", 9, ["driver_age"]
                x.explanation = []
            elif x.charged - x.true_expected != 0 and (
                    is_stale or is_wrong or getattr(x, "_dropped", None)):
                x.result, x.reason = "Discrepancy", "no_approved_basis"
                x.cause, x.scenario = (("stale_version", 3) if is_stale else
                                       ("wrong_factor", 4) if is_wrong else ("discount_dropped", 2))
                x.explanation = []
                diff = x.charged - x.true_expected
                x.owed = r2(diff * days / term_days) if diff > 0 else D(0)
            else:
                diff = x.charged - x.true_expected
                x.result = "Verified"
                if discretion != 1 and x.txn_type != "endorsement":
                    x.reason, x.scenario, x.explanation = "explained", 7, [f"UW_DISCRETION:{discretion}"]
                elif diff != 0:
                    # only the phone channel's step-by-step rounding may cause a difference here
                    assert phone and abs(diff) <= D("1.00"), (pid, x.txn_type, diff)
                    x.reason = "rounding"
                    if x.txn_type != "endorsement":
                        x.scenario = 8
                else:
                    x.reason = "match"

        # ---- renew
        t, first = term_end, False
        attrs = dict(attrs)
        attrs["driver_age"] += 1
        if rng.random() < 0.15:
            attrs["claims_3y"] = weighted(rng, {"0": 60, "1": 30, "2": 10})
        if forced.get("no_renewal"):
            break
    return txns


def gen_book_b(rng: random.Random) -> list[Txn]:
    txns: list[Txn] = []
    # Forced onset examples, one per Book B cause
    txns += _book_b_policy(rng, "B0000001", date(2024, 8, 1), {"territory": "T2", "sale_channel": "agent", "no_renewal": True})
    txns += _book_b_policy(rng, "B0000002", date(2024, 1, 15),
                           {"territory": "T1", "sale_channel": "online", "endorse_on": date(2024, 3, 1), "no_renewal": True})
    txns += _book_b_policy(rng, "B0000003", date(2025, 1, 15), {"territory": "T3", "sale_channel": "agent", "no_renewal": True})
    for i in range(4, N_B + 4):
        txns += _book_b_policy(rng, f"B{i:07d}", rand_date(rng, B_START, B_END))
    for i in range(N_B + 4, N_B + 4 + N_B_LEGACY):
        txns += _book_b_policy(rng, f"B{i:07d}", rand_date(rng, B_LEGACY_START, date(2022, 12, 31)))
    return txns


# --------------------------------------------------------------------------- refunds paid (scenario 11)


def gen_refunds_paid(rng: random.Random, txns: list[Txn]) -> tuple[list[dict], dict]:
    owed = defaultdict(lambda: D(0))
    for t in txns:
        if t.book == "A" and t.file == "bookA_export.csv" and t.cause == "unfiled_loading":
            owed[t.policy_id] += t.owed
    policies = sorted(p for p, amt in owed.items() if amt > 0)
    picks = rng.sample([p for p in policies if owed[p] > 200], 3)  # short-by-100 must stay positive
    missed, short, dup = picks
    verified = sorted({t.policy_id for t in txns if t.book == "A" and t.result == "Verified"
                       and t.file == "bookA_export.csv"} - set(owed))
    unlisted = rng.choice(verified)
    rows = []
    for p in policies:
        if p == missed:
            continue
        amount = owed[p] - 100 if p == short else owed[p]
        rows.append({"policy_id": p, "amount_paid": str(amount), "paid_date": "2026-02-16"})
        if p == dup:
            rows.append({"policy_id": p, "amount_paid": str(amount), "paid_date": "2026-02-17"})
    rows.append({"policy_id": unlisted, "amount_paid": "500", "paid_date": "2026-02-16"})
    rows.sort(key=lambda r: (r["paid_date"], r["policy_id"]))
    for i, r in enumerate(rows, start=1):
        r["payment_id"] = f"PAY{i:06d}"
    planted = {"missed": missed, "short_by_100": short, "duplicate": dup, "not_on_approved_list": unlisted}
    return rows, planted


# --------------------------------------------------------------------------- Book C


def _book_c_policy(rng, pid, start) -> list[Txn]:
    """One individual health policy: new business, then a renewal every year up to the end of the export."""
    channel = weighted(rng, {"agent": 45, "online": 35, "bank": 20})
    tier = weighted(rng, {"5L": 40, "10L": 40, "25L": 20})
    zone = weighted(rng, {"Z1": 30, "Z2": 45, "Z3": 25})
    age = rng.choice([rng.randint(25, 45), rng.randint(46, 59), rng.randint(55, 76)])
    cap_bug, early_bug = cfg.BUGS["cap_not_applied"], cfg.BUGS["early_collection"]
    txns, prior, term_start, first = [], None, start, True
    while term_start <= C_END:
        term_end = add_months(term_start, 12)
        renewal = not first
        v = health_version_for(term_start)
        expected = price_health(v, age, tier, zone, prior, renewal)
        senior_renewal = renewal and age >= cfg.HEALTH_SENIOR_AGE
        uncapped = price_health(v, age, tier, zone, prior, renewal, apply_cap=False)
        buggy = senior_renewal and term_start >= cap_bug["from"] and uncapped > expected
        charged = uncapped if buggy else expected

        collected, early = None, False
        if renewal:
            days = 90 if rng.random() < 0.03 else rng.randint(0, 60)  # 90 exactly is allowed (look-alike)
            if (not buggy and channel == early_bug["channel"] and term_start >= early_bug["from"]
                    and rng.random() < early_bug["share"]):
                days, early = rng.randint(*early_bug["days"]), True
            collected = term_start - timedelta(days=days)
        miss_prior = senior_renewal and not buggy and not early and rng.random() < 0.01
        miss_date = renewal and not senior_renewal and not early and rng.random() < 0.004
        attrs = {"age": str(age), "sum_insured_tier": tier, "zone": zone,
                 "prior_premium": None if (prior is None or miss_prior) else str(prior),
                 "premium_collected_date": None if (collected is None or miss_date) else collected.isoformat()}
        # The export dates a renewal by its renewal date; when it was paid is the premium_collected_date column.
        t = Txn("C", pid, "renewal" if renewal else "new", term_start, term_start, term_end, channel, attrs, [],
                charged, expected, "", "", file="bookC_export.csv")
        if miss_prior:
            t.result, t.reason, t.missing, t.scenario, t.true_expected = ("Unable to Verify", "missing_attribute",
                                                                          ["prior_premium"], 9, None)
        elif miss_date:
            # the amount can be priced; only the timing cannot be checked, so the approved premium stays in the key
            t.result, t.reason, t.missing, t.scenario = ("Unable to Verify", "missing_attribute",
                                                         ["premium_collected_date"], 9)
        elif buggy:
            t.result, t.reason, t.cause, t.scenario, t.owed = ("Discrepancy", "no_approved_basis", "cap_not_applied",
                                                               12, charged - expected)
        elif early:
            t.result, t.reason, t.cause, t.scenario = "Discrepancy", "collected_too_early", "early_collection", 13
        else:
            t.result, t.reason = "Verified", "match"
            if renewal and days == 90:
                t.scenario = 14  # look-alike: collected exactly at the 90-day limit
            elif senior_renewal and uncapped > expected:
                t.scenario = 15  # look-alike: a big rise for a senior, correctly capped at 10%
        txns.append(t)
        prior, age, term_start, first = charged, age + 1, term_end, False
    return txns


def gen_book_c(rng: random.Random) -> list[Txn]:
    txns: list[Txn] = []
    for i in range(1, N_C + 1):
        txns += _book_c_policy(rng, f"C{i:07d}", rand_date(rng, C_START, C_NEW_END))
    return txns


# --------------------------------------------------------------------------- writing


def _assign_ids(txns: list[Txn]) -> None:
    order = {"new": 0, "renewal": 0, "endorsement": 1, "cancellation": 2}
    for book in ("A", "B", "C"):
        book_txns = sorted((t for t in txns if t.book == book),
                           key=lambda t: (t.txn_date, t.policy_id, order[t.txn_type]))
        for i, t in enumerate(book_txns, start=1):
            t.transaction_id = f"{book}-T{i:07d}"


def _write_csv(path: Path, header: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=header, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def _export_row(t: Txn) -> dict:
    row = {
        "transaction_id": t.transaction_id, "policy_id": t.policy_id,
        "product_id": {"A": "A-LOAN", "B": "B-MOTOR", "C": "C-HEALTH"}[t.book],
        "jurisdiction": "CA" if t.book == "B" else "IN",
        "txn_type": t.txn_type, "txn_date": t.txn_date.isoformat(), "term_start": t.term_start.isoformat(),
        "term_end": t.term_end.isoformat(), "channel": t.channel, "discounts_recorded": "|".join(t.discounts),
        "premium_charged": str(t.charged),
    }
    row.update({k: ("" if v is None else v) for k, v in t.attrs.items()})
    return row


def _cases(txns: list[Txn], planted_refund_errors: dict) -> dict:
    segments = {
        "unfiled_loading": "channel = bank and loan_type in {gold, personal, security}; factors 1.70 (gold, personal), 1.20 (security)",
        "discount_dropped": "mid-term changes on/after 2024-03-01 for online-sold policies; ONLINE discount (12%) removed",
        "stale_version": "new and renewal terms starting 2024-08-01 to 2024-11-30 priced on v2 instead of v3 (28.8% cut)",
        "wrong_factor": "territory T3 terms starting 2025-01-15 to 2025-06-30 priced with T4 base rate",
        "cap_not_applied": "health renewals of people aged 60+ from 2025-04-01 charged the full v2 rate, above "
                           "prior premium x 1.10 (IRDAI senior cap)",
        "early_collection": "online health renewals from 2025-07-01 with premium collected 91-150 days before the "
                            "renewal date (limit 90)",
    }
    out = {}
    for cause, seg in segments.items():
        hits = [t for t in txns if t.cause == cause and t.scenario != 11]
        post = [t for t in txns if t.cause == cause and t.scenario == 11]
        out[cause] = {
            "book": hits[0].book,
            "segment": seg,
            "onset_date": min(t.txn_date for t in hits).isoformat(),
            "discrepant_transactions": len(hits),
            "affected_policies": len({t.policy_id for t in hits}),
            "total_owed": str(sum((t.owed for t in hits), D(0))),
            "after_fix_still_discrepant": len(post),
        }
    out["unfiled_loading"]["refund_export_planted_errors"] = planted_refund_errors
    out["unfiled_loading"]["interest"] = "0 (order summary does not mention interest)"
    out["cap_not_applied"]["interest"] = "9% a year from payment (Bombay HC, Universal Sompo, 27 Nov 2026)"
    return out


def generate(seed: int = DEFAULT_SEED, out: Path = Path(".")) -> dict:
    rng = random.Random(seed)
    # Book C has its own random stream, so adding it left Books A and B exactly as they were.
    txns = gen_book_a(rng) + gen_book_b(rng) + gen_book_c(random.Random(seed * 7 + 3))
    _assign_ids(txns)
    refunds, planted = gen_refunds_paid(rng, txns)

    exports = out / "data" / "exports"
    key = out / "answer_key"
    a_hdr = CORE + A_ATTRS
    b_hdr = CORE + B_ATTRS
    by_file = defaultdict(list)
    for t in sorted(txns, key=lambda t: t.transaction_id):
        by_file[t.file].append(t)
    _write_csv(exports / "bookA_export.csv", a_hdr, [_export_row(t) for t in by_file["bookA_export.csv"]])
    _write_csv(exports / "bookA_export_postfix.csv", a_hdr, [_export_row(t) for t in by_file["bookA_export_postfix.csv"]])
    _write_csv(exports / "bookB_export.csv", b_hdr, [_export_row(t) for t in by_file["bookB_export.csv"]])
    _write_csv(exports / "bookC_export.csv", CORE + C_ATTRS, [_export_row(t) for t in by_file["bookC_export.csv"]])
    _write_csv(exports / "bookA_refunds_paid.csv", ["payment_id", "policy_id", "amount_paid", "paid_date"], refunds)
    # Book B stale-version case: the insurer pays every refund correctly (lets a case close in the demo)
    b_owed = defaultdict(lambda: D(0))
    for t in txns:
        if t.cause == "stale_version":
            b_owed[t.policy_id] += t.owed
    _write_csv(exports / "bookB_refunds_paid.csv", ["payment_id", "policy_id", "amount_paid", "paid_date"],
               [{"payment_id": f"PAYB{i:06d}", "policy_id": pid, "amount_paid": str(v), "paid_date": "2025-02-20"}
                for i, (pid, v) in enumerate(sorted(b_owed.items()), start=1)])

    _write_csv(key / "transactions.csv",
               ["transaction_id", "file", "policy_id", "scenario", "expected_result", "reason", "true_expected_premium",
                "premium_charged", "cause", "explanation", "missing", "owed"],
               [{"transaction_id": t.transaction_id, "file": t.file, "policy_id": t.policy_id,
                 "scenario": t.scenario or "", "expected_result": t.result, "reason": t.reason,
                 "true_expected_premium": "" if t.true_expected is None else str(t.true_expected),
                 "premium_charged": str(t.charged), "cause": t.cause or "", "explanation": "|".join(t.explanation),
                 "missing": "|".join(t.missing), "owed": str(t.owed)}
                for t in sorted(txns, key=lambda t: t.transaction_id)])
    owed = defaultdict(lambda: D(0))
    for t in txns:
        if t.owed:
            owed[(t.book, t.policy_id, t.cause, t.file)] += t.owed
    _write_csv(key / "policy_refunds.csv", ["book", "policy_id", "cause", "file", "owed"],
               [{"book": b, "policy_id": p, "cause": c, "file": f, "owed": str(v)}
                for (b, p, c, f), v in sorted(owed.items())])
    cases = _cases(txns, planted)
    (key / "cases.json").write_text(json.dumps(cases, indent=2) + "\n")

    files = sorted(list(exports.glob("*.csv")) + list(key.glob("*.csv")) + [key / "cases.json"])
    manifest = {"seed": seed, "files": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
    (key / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return {"txns": txns, "cases": cases, "manifest": manifest}


def summary(txns: list[Txn]) -> str:
    lines = []
    for book in ("A", "B", "C"):
        bt = [t for t in txns if t.book == book]
        counts = defaultdict(int)
        for t in bt:
            counts[t.result] += 1
        lines.append(f"Book {book}: {len(bt)} transactions, {len({t.policy_id for t in bt})} policies, "
                     + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
    scen = defaultdict(int)
    for t in txns:
        if t.scenario:
            scen[t.scenario] += 1
    lines.append("Scenario rows: " + ", ".join(f"#{k}: {v}" for k, v in sorted(scen.items())))
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", type=Path, default=Path("."))
    args = ap.parse_args()
    result = generate(args.seed, args.out)
    print(summary(result["txns"]))
    print(json.dumps(result["cases"], indent=2))


if __name__ == "__main__":
    main()
