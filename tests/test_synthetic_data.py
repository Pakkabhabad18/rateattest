"""Checks on the synthetic books (Step 2).

These tests may read the answer key: they check the test data itself, not RateAttest.
"""

import csv
import json
from collections import Counter, defaultdict
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from insurer_sim import production_config as cfg
from insurer_sim.generate import generate
from rateattest.ingest import load_export
from rateattest.rulebook import load_rulebook
from rateattest.schemas import BaseRateStep, DeriveBandStep, DiscountStep, FactorStep, MinimumPremiumStep, RoundStep

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def gen(tmp_path_factory):
    out = tmp_path_factory.mktemp("gen")
    result = generate(2026, out)
    return out, result


def _key(out):
    with (out / "answer_key" / "transactions.csv").open() as fh:
        return list(csv.DictReader(fh))


def test_same_seed_gives_identical_files(gen, tmp_path):
    _, first = gen
    again = generate(2026, tmp_path)
    assert again["manifest"] == first["manifest"]


def test_every_planted_scenario_has_enough_rows(gen):
    out, _ = gen
    counts = Counter(r["scenario"] for r in _key(out) if r["scenario"])
    for scenario in range(1, 16):
        assert counts[str(scenario)] >= 30, (scenario, counts)


def test_onset_dates_are_the_planted_dates(gen):
    _, result = gen
    onsets = {k: v["onset_date"] for k, v in result["cases"].items()}
    assert onsets == {
        "unfiled_loading": "2017-04-01",
        "discount_dropped": "2024-03-01",
        "stale_version": "2024-08-01",
        "wrong_factor": "2025-01-15",
        "cap_not_applied": "2025-04-02",
        "early_collection": "2025-07-02",
    }


def test_look_alikes_are_verified_in_the_key(gen):
    out, _ = gen
    for r in _key(out):
        if r["scenario"] in {"5", "6", "7", "8", "14", "15"}:
            assert r["expected_result"] == "Verified", r
        if r["scenario"] == "9":
            assert r["expected_result"] == "Unable to Verify" and r["missing"], r


def test_refund_totals_add_up(gen):
    out, result = gen
    by_cause = defaultdict(Decimal)
    with (out / "answer_key" / "policy_refunds.csv").open() as fh:
        for r in csv.DictReader(fh):
            if r["file"] != "bookA_export_postfix.csv":
                by_cause[r["cause"]] += Decimal(r["owed"])
    for cause, case in result["cases"].items():
        assert by_cause[cause] == Decimal(case["total_owed"]), cause


def test_hand_check_example_is_in_the_data(gen):
    out, _ = gen
    first = _key(out)[0]
    assert (first["transaction_id"], first["true_expected_premium"], first["premium_charged"], first["owed"]) == (
        "A-T0000001", "900", "1530", "630")


def test_exports_load_and_hide_the_truth(gen):
    out, _ = gen
    exports = out / "data" / "exports"
    total = 0
    for name in ("bookA_export.csv", "bookA_export_postfix.csv", "bookB_export.csv", "bookC_export.csv"):
        header = (exports / name).read_text().splitlines()[0].split(",")
        assert not {"scenario", "cause", "owed", "true_expected_premium", "expected_result"} & set(header)
        total += len(load_export(exports / name))
    assert total == len(_key(out))


def test_refund_export_has_the_planted_errors(gen):
    out, result = gen
    planted = result["cases"]["unfiled_loading"]["refund_export_planted_errors"]
    with (out / "data" / "exports" / "bookA_refunds_paid.csv").open() as fh:
        paid = Counter(r["policy_id"] for r in csv.DictReader(fh))
    assert paid[planted["missed"]] == 0
    assert paid[planted["duplicate"]] == 2
    assert paid[planted["not_on_approved_list"]] == 1


# --- the insurer's production config must agree with the Rule Book where it is correct ---


def _steps(rv, kind):
    return [s for s in rv.steps if isinstance(s, kind)]


def test_book_a_config_matches_filing():
    [a] = [v for v in load_rulebook(ROOT / "data" / "rulebook") if v.product_id == "A-LOAN"]
    filed = {tuple(r.keys): r.rate for r in _steps(a, BaseRateStep)[0].rows}
    config = {(lt, band): rate for lt, bands in cfg.LOAN_RATES_PER_1000.items() for band, rate in bands.items()}
    assert filed == config
    assert [(int(b.lower), int(b.upper), b.label) for b in _steps(a, DeriveBandStep)[0].bands] == cfg.LOAN_BANDS
    assert _steps(a, MinimumPremiumStep)[0].amount == cfg.LOAN_MIN_PREMIUM
    assert _steps(a, RoundStep)[0].unit == cfg.LOAN_ROUND


def test_book_b_config_matches_filing():
    versions = {v.version: v for v in load_rulebook(ROOT / "data" / "rulebook") if v.product_id == "B-MOTOR"}
    assert set(versions) == {1, 2, 3}
    for n, rv in versions.items():
        eff, table = cfg.MOTOR_VERSIONS[n]
        assert rv.effective_from == eff
        assert {r.keys[0]: r.rate for r in _steps(rv, BaseRateStep)[0].rows} == table
        age, score = _steps(rv, FactorStep)
        assert age.values == cfg.MOTOR_AGE_FACTOR and score.values == cfg.MOTOR_SCORE_FACTOR
        assert [(d.code, d.eligibility[0].attribute, d.eligibility[0].any_of[0], d.pct)
                for d in _steps(rv, DiscountStep)] == cfg.MOTOR_DISCOUNTS
        assert _steps(rv, MinimumPremiumStep)[0].amount == cfg.MOTOR_MIN_PREMIUM
    assert date(2022, 12, 1) < versions[1].effective_from  # legacy business has no filing loaded


def test_health_filed_rules_match_the_insurer_config():
    """Book C: the Rule Book (typed from the filed chart) and the insurer's own config agree, and the cap
    and the collection window carry the IRDAI numbers."""
    from rateattest.schemas import CapIncreaseStep

    book = {v.rule_version_id: v for v in load_rulebook(ROOT / "data" / "rulebook")}
    for version, (eff, table) in cfg.HEALTH_VERSIONS.items():
        rv = book[f"C-HEALTH-IN-v{version}"]
        assert rv.effective_from == eff
        base = next(s for s in rv.steps if isinstance(s, BaseRateStep))
        filed = {tuple(r.keys): r.rate for r in base.rows}
        assert filed == {(band, tier): v for band, tiers in table.items() for tier, v in tiers.items()}
        zone = next(s for s in rv.steps if isinstance(s, FactorStep))
        assert zone.values == cfg.HEALTH_ZONE_FACTOR
        cap = next(s for s in rv.steps if isinstance(s, CapIncreaseStep))
        assert cap.max_increase == cfg.HEALTH_SENIOR_CAP
        assert rv.collection_window.max_days_before_start == cfg.HEALTH_MAX_EARLY_DAYS
