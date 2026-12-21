"""The insurer's own release tests for the bank's premium calculator (part of the simulated insurer).

This is how the HDFC ERGO case could run for years: the calculator's tests check it against the
calculator's own configuration (the product spec the bank channel was given), so a loading that was never
filed with the regulator is "expected behaviour" and every test passes. Nothing in the insurer's test suite
asks the question RateAttest asks: is this the premium that was approved?

RateAttest never imports this module; the app only shows its output next to RateAttest's answer.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal

from insurer_sim import production_config as cfg
from insurer_sim.sales_agent import Inputs, bank_calculator

# The bank channel's product spec: (loan type, tenure months, loan amount) -> premium the spec says to quote.
# It was written from the production configuration, loading included.
SPEC_CASES = [
    ("gold", 36, 200_000, Decimal(1530)),
    ("personal", 48, 500_000, Decimal(5950)),
    ("security", 24, 300_000, Decimal(1152)),
    ("home", 120, 2_500_000, Decimal(12750)),
    ("gold", 12, 20_000, Decimal(425)),  # minimum premium 250, then the channel loading
]


@dataclass
class TestResult:
    name: str
    inputs: dict
    expected: str
    got: str
    passed: bool


def run_release_tests(buggy: bool = True) -> list[TestResult]:
    out = []
    for loan_type, tenure, amount, expected in SPEC_CASES:
        got = bank_calculator(Inputs(loan_type=loan_type, tenure_months=tenure, loan_amount=amount), buggy)
        out.append(TestResult(f"quote matches channel spec: {loan_type}, {tenure} months, Rs {amount:,}",
                              {"loan_type": loan_type, "tenure_months": tenure, "loan_amount": amount},
                              str(expected), str(got), got == expected))
    # structural checks a QA team would also have
    whole = all(Decimal(r.got) == Decimal(r.got).to_integral_value() for r in out)
    out.append(TestResult("premiums are whole rupees", {}, "True", str(whole), whole))
    floor = all(Decimal(r.got) >= cfg.LOAN_MIN_PREMIUM for r in out[:len(SPEC_CASES)])
    out.append(TestResult(f"no premium below the Rs {cfg.LOAN_MIN_PREMIUM} minimum", {}, "True", str(floor), floor))
    return out
