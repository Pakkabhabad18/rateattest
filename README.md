# RateAttest

Independent, continuous proof that live insurance premiums match approved rates, and a controlled
path from a wrong premium to a verified fix. Built for the Flarre AI Innovation Challenge 2026.

RateAttest reads only two things: **what was approved** (rate filings and manuals) and **what was
actually charged** (a read-only export of transactions). It recomputes every premium from the
approved rules and gives each transaction one of three results: **Verified**, **Discrepancy** or
**Unable to Verify**.

> AI reads documents and explains results. Code calculates money. No premium, refund or interest
> figure ever comes from a language model.

## Build status

| Step | Component | Status |
|---|---|---|
| 1 | Project foundation and data model | done |
| 2 | Synthetic data (Book A loan-linked, Book B motor) and Rule Book | next |
| 3 | Independent Recalculation Engine | planned |
| 4 | Three-way classification | planned |
| 5 | Investigation and historical impact | planned |
| 6 | Remediation cases and verification | planned |
| 7 | Evidence chain and verification tool | planned |
| 8 | AI Source Reader and Streamlit UI | planned |

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
uv run pytest
```

## Layout

```
src/rateattest/     the product (never imports insurer_sim)
  money.py          Decimal conversion and the single rounding function
  schemas.py        data model: rules, transactions, traces, results
  db.py             SQLite schema and storage
insurer_sim/        the simulated insurer: synthetic exports, planted bugs, hidden answer key (Step 2)
data/sources/       approved source documents (rate tables as PDF)
data/rulebook/      signed-off rule versions (JSON)
data/exports/       generated transaction exports (not committed; reproducible from a seed)
tests/              pytest + hypothesis
```

## Data model

**Rule version.** One approved version of a product's rating rules for one jurisdiction, in force
from `effective_from` (inclusive) to `effective_to` (exclusive). The rating algorithm is stored as
data: an ordered list of typed steps that a person can read and sign off.

| Step | What it does |
|---|---|
| `derive_band` | numeric attribute to a band label (e.g. 37 to 60 months is `3-5y`) |
| `base_rate` | look up a rate by one or more attributes; optionally x exposure / per_units |
| `factor` | multiply by a factor chosen by an attribute (territory, score band) |
| `discount` | x (1 - pct) when the customer meets the approved eligibility |
| `loading` | x (1 + pct) for an approved surcharge |
| `minimum_premium` | floor |
| `round` | half-up to a currency unit; always the last step |

Signed-off versions cannot be edited in the database (a trigger blocks it). A change means a new
version and a new sign-off.

**Transaction.** One row of the insurer's export. Rating attributes stay as the raw strings from the
export; a missing or malformed one later becomes *Unable to Verify*, never a guess.

**Calculation trace.** Every step of a recomputation, with the rule applied and the value before and
after. The final step's value is the expected premium.

**Classification result.** Exactly one of the three results per transaction per run, enforced by the
model and by the database primary key. *Unable to Verify* must name what is missing and may not carry
a recomputed premium.

## Design rules

- **Money is `Decimal`.** Floats are refused at every boundary. Money is stored in SQLite as text.
- **One rounding function**, half-up, used everywhere.
- **Independence is tested.** `tests/test_independence.py` fails if the product imports the simulated
  insurer's pricing code.
