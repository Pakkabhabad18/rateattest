"""Data model for RateAttest.

Three families of records:

1. Approved rules  - RuleVersion and its rating Steps. What was approved, versioned by date.
2. Transactions    - Transaction. What was actually charged, as read from a read-only export.
3. Results         - CalculationTrace and ClassificationResult. What RateAttest concluded, and how.

Design choices (explained in README "Data model"):
- The rating algorithm is data, not code: an ordered list of typed steps that a person signs off.
- Money and rates are Decimal. Floats are refused at the boundary.
- Transaction attributes stay as the strings the export contained; the engine parses what it needs.
- The record types enforce the "honest results" rules, e.g. Unable to Verify must name what is missing.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Annotated, Literal, Union

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    field_validator,
    model_validator,
)

from rateattest.money import is_rounding_unit, to_decimal

# --------------------------------------------------------------------------- #
# Exact decimal type
# --------------------------------------------------------------------------- #

# Accepts Decimal, int or str; refuses float. Serialises to a string so JSON keeps every digit.
Dec = Annotated[
    Decimal,
    BeforeValidator(to_decimal),
    PlainSerializer(lambda d: str(d), return_type=str, when_used="json"),
]


class _Model(BaseModel):
    """Base: immutable, and unknown fields are an error (typos must not pass silently)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    def canonical_json(self) -> str:
        """Stable JSON (sorted keys, no spaces) used for hashing."""
        return json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))

    def content_hash(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------- #
# Enums
# --------------------------------------------------------------------------- #


class Result(StrEnum):
    VERIFIED = "Verified"
    DISCREPANCY = "Discrepancy"
    UNABLE_TO_VERIFY = "Unable to Verify"


class TxnType(StrEnum):
    NEW = "new"
    RENEWAL = "renewal"
    ENDORSEMENT = "endorsement"  # mid-term change
    CANCELLATION = "cancellation"


class RuleStatus(StrEnum):
    DRAFT = "draft"  # extracted or typed in, not yet approved
    SIGNED_OFF = "signed_off"  # a person approved it; it can now be used to verify
    RETIRED = "retired"  # replaced; kept for history and replays


# --------------------------------------------------------------------------- #
# Approved rules
# --------------------------------------------------------------------------- #


class SourceCitation(_Model):
    """Where a rule came from: document, page and the exact cell or sentence."""

    document: str = Field(min_length=1)
    page: int = Field(ge=1)
    locator: str = Field(min_length=1, description="e.g. 'Table 2, row Gold, col 3-5 yrs'")
    quote: str = ""


class SignOff(_Model):
    signed_off_by: str = Field(min_length=1)
    signed_off_at: datetime


class Band(_Model):
    """Inclusive range [lower, upper] mapped to a label, e.g. 37-60 months -> '3-5y'."""

    lower: Dec
    upper: Dec
    label: str = Field(min_length=1)

    @model_validator(mode="after")
    def _ordered(self) -> Band:
        if self.upper < self.lower:
            raise ValueError(f"band {self.label}: upper {self.upper} < lower {self.lower}")
        return self


class DeriveBandStep(_Model):
    """Turn a numeric attribute into a band label that later lookups use."""

    op: Literal["derive_band"] = "derive_band"
    source_attribute: str
    target_attribute: str
    bands: list[Band] = Field(min_length=1)
    citation: SourceCitation | None = None

    @model_validator(mode="after")
    def _no_overlap(self) -> DeriveBandStep:
        ordered = sorted(self.bands, key=lambda b: b.lower)
        for a, b in zip(ordered, ordered[1:]):
            if b.lower <= a.upper:
                raise ValueError(f"bands {a.label} and {b.label} overlap")
        labels = [b.label for b in self.bands]
        if len(set(labels)) != len(labels):
            raise ValueError("band labels must be unique")
        return self


class RateRow(_Model):
    keys: list[str] = Field(min_length=1)
    rate: Dec
    citation: SourceCitation | None = None


class BaseRateStep(_Model):
    """Look up the base rate.

    If exposure_attribute is set: premium = rate x exposure / per_units (e.g. per 1,000 of loan amount).
    Otherwise the rate is the premium itself (a flat base premium).
    """

    op: Literal["base_rate"] = "base_rate"
    dimensions: list[str] = Field(min_length=1)
    rows: list[RateRow] = Field(min_length=1)
    exposure_attribute: str | None = None
    per_units: Dec | None = None

    @model_validator(mode="after")
    def _check(self) -> BaseRateStep:
        seen: set[tuple[str, ...]] = set()
        for row in self.rows:
            if len(row.keys) != len(self.dimensions):
                raise ValueError(f"row {row.keys} does not match dimensions {self.dimensions}")
            key = tuple(row.keys)
            if key in seen:
                raise ValueError(f"duplicate rate row {row.keys}")
            seen.add(key)
            if row.rate < 0:
                raise ValueError(f"negative rate in row {row.keys}")
        if (self.exposure_attribute is None) != (self.per_units is None):
            raise ValueError("exposure_attribute and per_units go together")
        if self.per_units is not None and self.per_units <= 0:
            raise ValueError("per_units must be positive")
        return self


class FactorStep(_Model):
    """Multiply by a factor chosen by one attribute (territory, age band, score band...)."""

    op: Literal["factor"] = "factor"
    name: str
    attribute: str
    values: dict[str, Dec] = Field(min_length=1)
    citation: SourceCitation | None = None

    @field_validator("values")
    @classmethod
    def _positive(cls, v: dict[str, Decimal]) -> dict[str, Decimal]:
        bad = [k for k, x in v.items() if x <= 0]
        if bad:
            raise ValueError(f"factors must be positive: {bad}")
        return v


class Condition(_Model):
    """attribute value must be one of `any_of`. All conditions on a step must hold."""

    attribute: str
    any_of: list[str] = Field(min_length=1)


class DiscountStep(_Model):
    """premium x (1 - pct) when the customer qualifies under the approved conditions."""

    op: Literal["discount"] = "discount"
    code: str
    pct: Dec = Field(gt=0, le=1)
    eligibility: list[Condition] = Field(min_length=1)
    citation: SourceCitation | None = None


class LoadingStep(_Model):
    """premium x (1 + pct) when the conditions hold (an approved surcharge or loading)."""

    op: Literal["loading"] = "loading"
    code: str
    pct: Dec = Field(gt=0)
    conditions: list[Condition] = Field(default_factory=list)  # empty = always applies
    citation: SourceCitation | None = None


class MinimumPremiumStep(_Model):
    op: Literal["minimum_premium"] = "minimum_premium"
    amount: Dec = Field(ge=0)
    citation: SourceCitation | None = None


class RoundStep(_Model):
    op: Literal["round"] = "round"
    unit: Dec
    citation: SourceCitation | None = None

    @field_validator("unit")
    @classmethod
    def _unit(cls, v: Decimal) -> Decimal:
        if not is_rounding_unit(v):
            raise ValueError(f"rounding unit must be 1, 0.1, 0.01 ...: {v}")
        return v


class CapIncreaseStep(_Model):
    """A regulatory cap on a renewal increase: premium <= prior premium x (1 + max_increase).

    Example: IRDAI circular IRDAI/HLT/CIR/MISC/27/1/2025 (30 Jan 2025) for individual indemnity health
    cover of people aged 60 and over: no more than 10% a year without prior consultation with IRDAI.
    The cap is rounded DOWN to `unit`, so the final half-up rounding can never lift a premium above it.
    `prior_attribute` is read only when the conditions hold (a renewal of a senior), so a missing prior
    premium on such a renewal is Unable to Verify, never a guess. `txn_type` can be used in conditions.
    """

    op: Literal["cap_increase"] = "cap_increase"
    code: str = Field(min_length=1)
    prior_attribute: str
    max_increase: Dec = Field(gt=0)
    unit: Dec
    conditions: list[Condition] = Field(min_length=1)
    citation: SourceCitation | None = None

    @field_validator("unit")
    @classmethod
    def _unit(cls, v: Decimal) -> Decimal:
        if not is_rounding_unit(v):
            raise ValueError(f"cap unit must be 1, 0.1, 0.01 ...: {v}")
        return v


Step = Annotated[
    Union[
        DeriveBandStep,
        BaseRateStep,
        FactorStep,
        DiscountStep,
        LoadingStep,
        CapIncreaseStep,
        MinimumPremiumStep,
        RoundStep,
    ],
    Field(discriminator="op"),
]


class LegitimateEvent(_Model):
    """A documented, approved reason a premium may differ from the standard calculation.

    Example: underwriting discretion of 0.90 to 1.10, allowed only when the export records an
    underwriter referral, applied just before the minimum premium. Explanation Search (Step 4)
    uses these; nothing outside this list can explain a difference.
    """

    code: str = Field(min_length=1)
    description: str
    kind: Literal["factor_range"] = "factor_range"
    factor_min: Dec = Field(gt=0)
    factor_max: Dec = Field(gt=0)
    conditions: list[Condition] = Field(default_factory=list)
    applies_before: Literal["minimum_premium", "round"] = "minimum_premium"
    citation: SourceCitation | None = None

    @model_validator(mode="after")
    def _range(self) -> LegitimateEvent:
        if self.factor_max < self.factor_min:
            raise ValueError("factor_max must be >= factor_min")
        return self


class CollectionWindow(_Model):
    """A conduct rule on WHEN premium may be collected, not on how much.

    Example: renewal premium for health cover may not be collected more than 90 days before the renewal
    date (Health Insurance Regulations, proviso to Reg. 13(iii); IRDAI cautioned Star Health on 20 Nov
    2026 for breaching it). A renewal collected earlier is a Discrepancy even when the amount is right.
    """

    code: str = Field(min_length=1)
    collected_attribute: str = Field(description="export column holding the date the premium was collected")
    max_days_before_start: int = Field(ge=0)
    txn_types: list[str] = Field(default_factory=lambda: ["renewal"], min_length=1)
    citation: SourceCitation | None = None


class RuleVersion(_Model):
    """One approved version of a product's rating rules, in force for a date range.

    effective_from is inclusive and effective_to is exclusive, so consecutive versions
    meet without a gap or an overlap (v1 to 2024-08-01, v2 from 2024-08-01).

    Which version prices a transaction: the one in force on the transaction's term_start.
    Rates are locked for the term, so a mid-term change is priced with the term's version.
    """

    rule_version_id: str = Field(min_length=1)
    product_id: str = Field(min_length=1)
    jurisdiction: str = Field(min_length=1)
    version: int = Field(ge=1)
    effective_from: date
    effective_to: date | None = None
    currency: str = Field(pattern=r"^[A-Z]{3}$")
    required_attributes: list[str] = Field(min_length=1)
    steps: list[Step] = Field(min_length=2)
    tolerance: Dec = Field(ge=0, description="max |charged - expected| still Verified as rounding")
    legitimate_events: list[LegitimateEvent] = Field(default_factory=list)
    collection_window: CollectionWindow | None = None
    cancellation_basis: Literal["pro_rata"] = "pro_rata"
    status: RuleStatus = RuleStatus.DRAFT
    sign_off: SignOff | None = None
    source: SourceCitation

    @model_validator(mode="after")
    def _check(self) -> RuleVersion:
        if self.effective_to is not None and self.effective_to <= self.effective_from:
            raise ValueError("effective_to must be after effective_from")
        if (self.status == RuleStatus.SIGNED_OFF) != (self.sign_off is not None):
            raise ValueError("a signed-off version needs a sign_off record, and only then")
        if not any(isinstance(s, BaseRateStep) for s in self.steps):
            raise ValueError("a rule version needs a base_rate step")
        if not isinstance(self.steps[-1], RoundStep):
            raise ValueError("the last step must be a round step, so every premium is rounded once at the end")
        return self

    def covers(self, on: date) -> bool:
        return self.effective_from <= on and (self.effective_to is None or on < self.effective_to)


# --------------------------------------------------------------------------- #
# Transactions (read-only export rows)
# --------------------------------------------------------------------------- #


class Transaction(_Model):
    """One row of the insurer's export: what was charged and the attributes recorded at the time.

    premium_charged is the full-term premium in force after this transaction. For a cancellation
    it is the premium the insurer kept. term_end is exclusive (the day after cover ends).

    attributes keep the export's raw strings (None = missing). The engine parses the ones a rule
    needs, so a missing or malformed value becomes "Unable to Verify", never a guess.
    """

    transaction_id: str = Field(min_length=1)
    policy_id: str = Field(min_length=1)
    product_id: str = Field(min_length=1)
    jurisdiction: str = Field(min_length=1)
    txn_type: TxnType
    txn_date: date = Field(description="effective date of this transaction (change or cancellation date)")
    term_start: date = Field(description="selects the rule version in force (rates locked for the term)")
    term_end: date
    channel: str
    attributes: dict[str, str | None]
    discounts_recorded: list[str] = Field(default_factory=list)
    premium_charged: Dec
    source_file: str
    source_row: int = Field(ge=1)

    @model_validator(mode="after")
    def _dates(self) -> Transaction:
        if self.term_end <= self.term_start:
            raise ValueError("term_end must be after term_start")
        if self.txn_type in (TxnType.ENDORSEMENT, TxnType.CANCELLATION) and not (
            self.term_start <= self.txn_date < self.term_end
        ):
            raise ValueError("a mid-term change or cancellation must fall inside the term")
        return self

    def row_hash(self) -> str:
        return self.content_hash()


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #


class TraceStep(_Model):
    step_no: int = Field(ge=1)
    op: str
    rule_ref: str = Field(description="e.g. 'B-MOTOR-v2#3 discount:MULTI_POLICY'")
    description: str
    inputs: dict[str, str] = Field(default_factory=dict)
    value_before: Dec | None = None
    value_after: Dec | None = None  # None for steps that only derive an attribute (e.g. a band)


class CalculationTrace(_Model):
    transaction_id: str
    rule_version_id: str
    rulebook_hash: str
    engine_version: str
    steps: list[TraceStep] = Field(min_length=1)
    expected_premium: Dec

    @model_validator(mode="after")
    def _last_step_is_the_answer(self) -> CalculationTrace:
        if self.steps[-1].value_after != self.expected_premium:
            raise ValueError("expected_premium must equal the last trace step's value")
        return self


class ClassificationResult(_Model):
    """Exactly one of three results per transaction, with its reason.

    - Verified / Discrepancy: the premium was recomputed, so expected and difference are present.
    - Unable to Verify: nothing was recomputed; `missing` names exactly what stopped it.
    """

    run_id: str
    transaction_id: str
    result: Result
    reason_code: str = Field(min_length=1)
    premium_charged: Dec
    expected_premium: Dec | None = None
    difference: Dec | None = None  # charged - expected
    rule_version_id: str | None = None
    missing: list[str] = Field(default_factory=list)
    explanation: list[str] = Field(default_factory=list)  # rule refs that explain a difference
    blocking_rule: str | None = None

    @model_validator(mode="after")
    def _honest(self) -> ClassificationResult:
        if self.result == Result.UNABLE_TO_VERIFY:
            if not self.missing:
                raise ValueError("Unable to Verify must name what is missing")
            if self.expected_premium is not None or self.difference is not None:
                raise ValueError("Unable to Verify must not carry a recomputed premium")
        else:
            if self.expected_premium is None or self.difference is None:
                raise ValueError(f"{self.result} needs expected_premium and difference")
            if self.difference != self.premium_charged - self.expected_premium:
                raise ValueError("difference must equal charged - expected")
            if self.rule_version_id is None:
                raise ValueError(f"{self.result} must name the rule version used")
            if self.missing:
                raise ValueError("only Unable to Verify lists missing inputs")
        return self


class Run(_Model):
    run_id: str
    started_at: datetime
    engine_version: str
    rulebook_hash: str
    input_file_hash: str
