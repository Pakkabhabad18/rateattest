"""Two independent implementations must agree on every transaction.

The simulated insurer prices with its own hand-written code and config (insurer_sim/pricing.py).
RateAttest prices from the Rule Book with its generic engine (src/rateattest/recalc.py). Neither
imports the other. For all ~41,600 generated transactions:
  - where the answer key has an approved premium, the engine must produce exactly that amount
  - where the answer key says Unable to Verify, the engine must refuse, naming the same gap
"""

import csv
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import pytest

from insurer_sim.generate import generate
from rateattest.ingest import load_export
from rateattest.recalc import Unverifiable, recalculate
from rateattest.rulebook import load_rulebook, rulebook_hash, sign_off

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("xcheck")
    generate(2026, out)
    txns = []
    for name in ("bookA_export.csv", "bookA_export_postfix.csv", "bookB_export.csv", "bookC_export.csv"):
        txns += load_export(out / "data" / "exports" / name)
    with (out / "answer_key" / "transactions.csv").open() as fh:
        key = {r["transaction_id"]: r for r in csv.DictReader(fh)}
    book = [sign_off(v, "test", datetime(2026, 12, 20, tzinfo=timezone.utc))
            for v in load_rulebook(ROOT / "data" / "rulebook")]
    return txns, key, book


def test_engine_agrees_with_independent_insurer_pricing(data):
    txns, key, book = data
    h = rulebook_hash(book)
    priced = refused = 0
    disagreements = []
    for t in txns:
        truth = key[t.transaction_id]
        out = recalculate(t, book, h)
        if truth["missing"] == "premium_collected_date":
            # The premium is computable; only the collection timing is unknown. classify() refuses these
            # (tests/test_classify.py); recalculation must still give the approved amount.
            priced += 1
            if isinstance(out, Unverifiable) or out.expected_premium != Decimal(truth["true_expected_premium"]):
                disagreements.append((t.transaction_id, truth["true_expected_premium"], out))
        elif truth["expected_result"] == "Unable to Verify":
            refused += 1
            if not isinstance(out, Unverifiable) or "|".join(out.missing) != truth["missing"]:
                disagreements.append((t.transaction_id, "should refuse", out))
        else:
            priced += 1
            if isinstance(out, Unverifiable) or out.expected_premium != Decimal(truth["true_expected_premium"]):
                disagreements.append((t.transaction_id, truth["true_expected_premium"],
                                      getattr(out, "expected_premium", out)))
    assert not disagreements, disagreements[:10]
    assert priced > 40_000 and refused > 280
