"""The simulated insurer's pricing code. Deliberately written by hand, separately from
RateAttest's engine, so that the two can cross-check each other in Step 3.

Each function can price correctly (the answer key) or with a planted behaviour switched on
(what the insurer actually charged).
"""

from __future__ import annotations

from datetime import date
from decimal import ROUND_HALF_UP, Decimal

from insurer_sim import production_config as cfg


def _round(x: Decimal, unit: Decimal) -> Decimal:
    return x.quantize(unit, rounding=ROUND_HALF_UP)


def _band(value: int, bands) -> str:
    for lo, hi, label in bands:
        if lo <= value <= hi:
            return label
    raise ValueError(f"{value} outside all bands")


# ---------------- Book A ----------------


def price_loan(loan_type: str, tenure_months: int, sum_insured: Decimal, loading: Decimal = Decimal(1)) -> Decimal:
    rate = cfg.LOAN_RATES_PER_1000[loan_type][_band(tenure_months, cfg.LOAN_BANDS)]
    premium = sum_insured * rate / 1000
    premium = max(premium, cfg.LOAN_MIN_PREMIUM)
    premium = premium * loading  # the unfiled loading, when switched on
    return _round(premium, cfg.LOAN_ROUND)


def pro_rata_kept(term_premium: Decimal, covered_days: int, term_days: int, unit: Decimal) -> Decimal:
    return _round(term_premium * covered_days / term_days, unit)


# ---------------- Book B ----------------


def motor_version_for(term_start: date) -> int:
    version = None
    for v, (eff, _) in sorted(cfg.MOTOR_VERSIONS.items()):
        if term_start >= eff:
            version = v
    if version is None:
        raise ValueError(f"no rates at all for {term_start}")
    return version


def price_motor(
    version: int,
    attrs: dict,
    *,
    base_version: int | None = None,  # stale_version bug: price with an older table
    territory_as: str | None = None,  # wrong_factor bug: look up another territory's base
    drop_discount: str | None = None,  # discount_dropped bug
    round_each_step: bool = False,  # a channel system that rounds after every step (look-alike)
    discretion: Decimal = Decimal(1),  # documented underwriting discretion (look-alike)
) -> Decimal:
    table = cfg.MOTOR_VERSIONS[base_version if base_version is not None else version][1]
    p = table[territory_as or attrs["territory"]]

    def step(x: Decimal) -> Decimal:
        return _round(x, cfg.MOTOR_ROUND) if round_each_step else x

    p = step(p * cfg.MOTOR_AGE_FACTOR[_band(int(attrs["driver_age"]), cfg.MOTOR_AGE_BANDS)])
    p = step(p * cfg.MOTOR_SCORE_FACTOR[attrs["score_band"]])
    for code, attribute, value, pct in cfg.MOTOR_DISCOUNTS:
        if attrs[attribute] == value and code != drop_discount:
            p = step(p * (1 - pct))
    p = p * discretion
    p = max(p, cfg.MOTOR_MIN_PREMIUM)
    return _round(p, cfg.MOTOR_ROUND)


# ---------------- Book C ----------------


def health_version_for(term_start: date) -> int:
    version = None
    for v, (eff, _) in sorted(cfg.HEALTH_VERSIONS.items()):
        if term_start >= eff:
            version = v
    if version is None:
        raise ValueError(f"no health rates for {term_start}")
    return version


def price_health(version: int, age: int, tier: str, zone: str, prior: Decimal | None = None,
                 renewal: bool = False, apply_cap: bool = True) -> Decimal:
    """Annual premium. For a renewal of someone aged 60+, at most prior x 1.10 (rounded down to the rupee)."""
    p = cfg.HEALTH_VERSIONS[version][1][_band(age, cfg.HEALTH_AGE_BANDS)][tier]
    p = p * cfg.HEALTH_ZONE_FACTOR[zone]
    if renewal and age >= cfg.HEALTH_SENIOR_AGE and apply_cap:
        cap = (prior * (1 + cfg.HEALTH_SENIOR_CAP)).quantize(cfg.HEALTH_ROUND, rounding="ROUND_FLOOR")
        p = min(p, cap)
    return _round(p, cfg.HEALTH_ROUND)
