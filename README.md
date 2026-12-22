# RateAttest

Independent, continuous proof that live insurance premiums match approved rates, and a controlled
path from a wrong premium to a verified fix. Built for the Flarre AI Innovation Challenge 2026.

RateAttest reads only two things: **what was approved** (rate filings and manuals) and **what was
actually charged** (a read-only export of transactions). It recomputes every premium from the
approved rules and gives each transaction one of three results: **Verified**, **Discrepancy** or
**Unable to Verify**.

> AI reads documents and explains results. Code calculates money. No premium, refund or interest
> figure ever comes from a language model.

**Live prototype:** https://pakkabhabad18.github.io/rateattest/ (opens in any browser; the first load
takes about 30 s while the engine starts and checks 41,012 transactions in your browser).

## Build status

| Step | Component | Status |
|---|---|---|
| 1 | Project foundation and data model | done |
| 2 | Synthetic data (Book A loan-linked, Book B motor, Book C India health renewals) and Rule Book | done |
| 3 | Independent Recalculation Engine | done |
| 4 | Three-way classification | done |
| 5 | Investigation and historical impact | done |
| 6 | Remediation cases and verification | done |
| 7 | Evidence chain and verification tool | done |
| 8 | AI Source Reader and Streamlit UI | done: Source Reader v2 measured live, 12 of 12 reads of the filed PDFs pass every check in 3-7 s |
| 9 | India rules (IRDAI senior 10% renewal cap, 90-day collection window) | done |
| 10 | Quote Gate: the same check before a price is quoted, with a simulated AI sales agent | done |

## Run it

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
uv run python -m insurer_sim.generate   # writes data/exports/ and answer_key/ (seed 2026)
uv run python -m rateattest.run --sign-off-as yourname data/exports/book{A,B,C}_export.csv
uv run python -m scoring.score          # compares the latest run with the answer key
uv run python -m rateattest.evidence    # auditor's check: chain, signatures, every stored row
uv run pytest
```

## Layout

```
src/rateattest/     the product (never imports insurer_sim)
  money.py          Decimal conversion and the single rounding function
  schemas.py        data model: rules, transactions, traces, results
  db.py             SQLite schema and storage
  rulebook.py       load, line up, select by date, sign off and hash rule versions
  ingest.py         read a CSV export into transactions (csv module: values stay exact strings)
  recalc.py         independent recalculation engine: expected premium + step-by-step trace
  classify.py       Verified / Discrepancy / Unable to Verify, with tolerance and Explanation Search
  run.py            run a verification over export files and store results
  investigate.py    failure-pattern library, cases, segment rule, onset
  exposure.py       refunds owed per line and policy, undercharges, Unable at stake, interest
  cases.py          case state machine, maker-checker approval, refund worksheet and file
  verify.py         forward check after a fix, refund-paid reconciliation
  evidence.py       append-only SHA-256 hash chain, Ed25519 signatures, verification tool
  llm.py            Sarvam (primary) and Gemini (fallback) client, usage log
  source_reader.py  Layout pass, worked-example check, cell-by-cell accuracy, CLI
  source_map.py     Source Reader v2: models map where each rule sits (page, line, cell);
                    code copies the values and checks every cited number is printed there
  gate.py           Quote Gate: allow / block / refer for one quote, same engine
  narrate.py        AI case summaries and letters, rejected if any number was not computed by code
streamlit_app.py    the prototype (browser via stlite, or any Python server)
tools/build_web.py  builds the GitHub Pages site
worker/             the AI proxy (Cloudflare Worker + D1 usage log)
scoring/            score a run against the hidden answer key (the only reader of answer_key/)
insurer_sim/        the simulated insurer: its own config, its own pricing code, planted bugs,
                    the generator and the hidden answer key. RateAttest never imports it.
data/sources/       approved source documents as PDF (Step 8)
data/rulebook/      rule versions transcribed from the filings (JSON, draft until signed off)
data/exports/       generated transaction exports (not committed; reproducible from the seed)
answer_key/         generated truth for scoring only (not committed; never read by RateAttest)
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

## Synthetic books

| Book | What | Size | Rule versions |
|---|---|---|---|
| A | Loan-linked cover, India, modelled on the IRDAI order against HDFC ERGO (Dec 2026) | ~20,600 policies, FY2017-18 to Dec 2025 | 1 (rate per 1,000 by loan type and tenure band) |
| B | Personal motor, California-style, modelled on Auto & General, Sompo and Occidental | ~4,000 policies, ~9,200 transactions, Dec 2022 to Dec 2025 | 3 (v2 +6%, v3 the 28.8% cut from 1 Aug 2024) |
| C | Individual health renewals, India, modelled on Universal Sompo (Bombay HC, Nov 2026) and Star Health (IRDAI, Nov 2026) | ~3,000 policies, ~10,500 transactions | 2 (the senior 10% renewal cap and the 90-day collection window are rule steps) |

Planted scenarios (proposal Table 9): unfiled 1.70/1.20 loading (1), online discount dropped on mid-term
changes (2), rate cut not applied (3), territory T3 priced as T4 (4), valid endorsements (5, 6),
documented underwriting discretion (7), rounding inside tolerance (8), missing attributes and dates
with no rule (9), cancellations in the affected segment (10), a segment still wrong after the fix and
a refund file with a missed, short, duplicate and unlisted payment (11), senior renewal cap not applied (12), renewal
premium collected too early (13), and two health look-alikes that must not be flagged (14, 15).

**Pricing conventions.** The rule version in force on the term start prices every transaction in that
term. An export row's premium is the full-term premium in force after that transaction; a
cancellation row shows the premium the insurer kept (pro rata by days). `term_end` is exclusive.

## Design rules

- **Money is `Decimal`.** Floats are refused at every boundary. Money is stored in SQLite as text.
- **One rounding function**, half-up, used everywhere.
- **Independence is tested.** `tests/test_independence.py` fails if the product imports the simulated
  insurer's pricing code.

## How we know the engine is right

1. `tests/test_hand_worked.py`: 22 premiums worked out step by step from the filed tables (arithmetic in
   the comments). The engine matches every one to the last digit.
2. `tests/test_engine_crosscheck.py`: the simulated insurer prices with its own separately written code.
   On every generated transaction the engine gives the same approved premium, and it refuses
   exactly the transactions the answer key marks as Unable to Verify.

## How this was built

I used Claude for most of the code, for research and for drafting documents. I chose the problem and
set the rules for the build: no language model in money calculations, independence from the pricing
system, and a person approving every refund. The commit history shows this openly: commits made with
Claude carry a `Co-Authored-By` line.

Three decisions shaped the code:

- **AI points, code copies.** Source Reader v1 had the model retype every rate from the PDF. In v2 the
  model only says where each number is, and code copies it from that place.
- **Independence is a test.** `tests/test_independence.py` fails if `src/rateattest` ever imports the
  simulated insurer or refers to its settings or the answer key.
- **22 worked premiums.** `tests/test_hand_worked.py` writes the arithmetic next to each one, so anyone
  can redo it with a calculator, and the engine must match all of them exactly.

## Current score (seed 2026, the live demo's run: 41,012 transactions, 3 books)

| Metric | Result |
|---|---|
| Coverage | 41,012 / 41,012 (29,613 Verified, 11,073 Discrepancy, 326 Unable to Verify) |
| Planted errors found | 11,073 / 11,073 |
| False flags (look-alikes 5-8, 14 and 15, and overall) | 0 |
| Unable to Verify correct, naming the right gap | 326 / 326, none elsewhere |
| Expected premium exact | 40,686 / 40,686 |
| Documented discretion explained | 151 / 151 |
| Automated tests | 228, run before every deploy |

### Investigation (Step 5)

| Planted case | Found | Segment found | Onset | Refund vs answer key |
|---|---|---|---|---|
| Unfiled loading (Book A) | 8,349 of 8,349 reproduce at 1.70 / 1.20 | channel = bank and loan_type in {gold, personal, security} | 2017-04-01 (exact) | Rs 1,47,76,790 on 7,786 policies, exact |
| Discount dropped (Book B) | 294 of 294, ONLINE | endorsement, online, from 2024-03-01 | 2024-03-01 (exact) | $19,936.49, exact |
| Stale rate version (Book B) | 888 of 888 under v2 | term start 2024-08-01 to 2024-11-30 | 2024-08-01 (exact) | $303,743.87, exact |
| Wrong factor (Book B) | 339 of 339, territory T3 -> T4 | territory T3, term start 2025-01-15 to 2025-06-30 | 2025-01-15 (exact) | $40,921.68, exact |
| Senior renewal cap not applied (Book C) | 1,040 of 1,040 | age 60 and over, terms from 2025-04-02 | 2025-04-02 (exact) | Rs 2,45,86,370 before interest, exact |
| Premium collected too early (Book C) | 163 of 163 | collected 91-150 days before the renewal date | 2025-07-02 (exact) | nothing owed: the amount is right, the timing is not |

**Two HDFC-style totals, and why they differ.** The app shows Rs 1,58,67,729 "charged above approved" and a refund
worksheet of Rs 1,47,76,790. The first adds up every flagged row, so a cancelled policy is in it twice: once for the
sale and once for the cancellation. The worksheet refunds each customer once, on the premium the insurer actually kept.
The gap of Rs 10,90,939 is exactly the sale rows of the 563 cancelled policies.

**If the same error had been stopped 30 days after it started:** Rs 1,41,660 on 85 policies, instead of Rs 1,47,76,790
on 7,786. The app shows this figure under each refund worksheet (synthetic data).

### Remediation and fix verification (Step 6)

- **HDFC-style case (Book A):** worksheet Rs 1,47,76,790 prepared by one person; the same person is blocked
  from approving; a second person approves. After the reported fix (1 Oct 2025), the forward check finds
  44 of 239 new transactions still loaded, all on security loans, and the refund check finds the missed, short, duplicate and
  unlisted payments. The case cannot close.
- **Sompo-style case (Book B):** fix on 1 Dec 2024, forward check passes, all 888 refunds reconcile; the
  approver closes the case. Every action is in an append-only event log.

### Evidence (Step 7)

Every result (with its trace), rule sign-off and case action is vouched for in an append-only, SHA-256
hash-chained log. Approvals, dismissals, closures, rule sign-offs and run attestation reports are signed
with Ed25519 keys (one per person; public keys are written into the chain). `python -m rateattest.evidence`
re-checks everything. In the tests, changing one stored result, one trace, one evidence record or one
signature is reported at the exact record.

## Try the prototype

```
cp .env.example .env        # add SARVAM_API_KEY and/or GEMINI_API_KEY
uv run streamlit run streamlit_app.py
```

On first start the app generates the synthetic data and runs the engine (about 15 s). Each browser session
then gets its own private copy, so sign-offs, case actions and tamper tests never affect other visitors.

**Hosting (free, always on):**

| Part | Where | What it does |
| --- | --- | --- |
| The app | GitHub Pages, built by `tools/build_web.py` | [stlite](https://github.com/whitphx/stlite) runs `streamlit_app.py` and the whole engine in the visitor's browser (Pyodide). Each visitor has a private workspace; nothing to keep awake |
| AI proxy | Cloudflare Worker, `worker/` | Holds the Sarvam and Gemini keys as secrets, allows only the app's origin and known models, caps calls per day, logs each call (no prompt text) to D1 |
| Deploy | `.github/workflows/pages.yml` | Every push to `main` runs all tests; only a passing build is published |

The page never holds a key. To deploy the Worker on your own account:

```
cd worker
npx wrangler d1 create rateattest-ai-usage      # put the id in wrangler.toml
npx wrangler d1 execute rateattest-ai-usage --remote --file schema.sql
npx wrangler secret put SARVAM_API_KEY
npx wrangler secret put GEMINI_API_KEY
npx wrangler deploy
```

The same `streamlit_app.py` also runs on any Python server (`streamlit run`), reading keys from `.env`
or Streamlit secrets. Live AI calls are capped at 20 per browser session and shown on the AI usage page.

### What the AI does and does not do

The AI reads approved rate documents into **draft** rules and writes case summaries and letter drafts.
It never calculates a premium, refund or interest, and never approves anything. Every draft rule is checked
by pricing the document's own worked example with the engine and compared cell by cell with the signed-off
Rule Book, and a person must sign it off. Any AI text containing a number the code did not compute is
rejected and a plain template is used instead.
