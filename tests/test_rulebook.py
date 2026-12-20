from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from rateattest.rulebook import check_versions, load_rulebook, rulebook_hash, select_version, sign_off
from rateattest.schemas import RuleVersion
from tests.conftest import loan_rule_dict

RULEBOOK = Path(__file__).resolve().parents[1] / "data" / "rulebook"


@pytest.fixture(scope="module")
def book():
    return load_rulebook(RULEBOOK)


def test_rulebook_loads_and_lines_up(book):
    assert sorted(v.rule_version_id for v in book) == ["A-LOAN-IN-v1", "B-MOTOR-CA-v1", "B-MOTOR-CA-v2", "B-MOTOR-CA-v3",
                                                         "C-HEALTH-IN-v1", "C-HEALTH-IN-v2"]
    assert check_versions(book) == []


@pytest.mark.parametrize(
    "on,expected",
    [
        (date(2022, 12, 31), None),  # before the first filing: Unable to Verify
        (date(2023, 1, 1), "B-MOTOR-CA-v1"),
        (date(2023, 12, 31), "B-MOTOR-CA-v1"),
        (date(2024, 1, 1), "B-MOTOR-CA-v2"),
        (date(2024, 7, 31), "B-MOTOR-CA-v2"),
        (date(2024, 8, 1), "B-MOTOR-CA-v3"),  # the rate-cut day uses the new version
        (date(2030, 1, 1), "B-MOTOR-CA-v3"),
    ],
)
def test_select_version_by_date(book, on, expected):
    v = select_version(book, "B-MOTOR", "CA", on)
    assert (v.rule_version_id if v else None) == expected


def test_unknown_jurisdiction_has_no_rule(book):
    assert select_version(book, "B-MOTOR", "NV", date(2024, 1, 1)) is None


def test_v3_is_the_filed_28_8_percent_cut(book):
    v2 = select_version(book, "B-MOTOR", "CA", date(2024, 7, 1)).steps[1]
    v3 = select_version(book, "B-MOTOR", "CA", date(2024, 9, 1)).steps[1]
    for r2, r3 in zip(v2.rows, v3.rows):
        assert abs(r3.rate - r2.rate * 712 / 1000) < 0.005


def test_check_versions_finds_gaps_and_overlaps():
    v1 = RuleVersion.model_validate(loan_rule_dict(effective_to="2020-01-01"))
    gap = RuleVersion.model_validate(loan_rule_dict(rule_version_id="A-LOAN-IN-v2", version=2, effective_from="2020-02-01"))
    overlap = RuleVersion.model_validate(loan_rule_dict(rule_version_id="A-LOAN-IN-v2", version=2, effective_from="2019-06-01"))
    assert "gap" in check_versions([v1, gap])[0]
    assert "overlap" in check_versions([v1, overlap])[0]


def test_sign_off_only_once(book):
    draft = book[0]
    signed = sign_off(draft, "prakash", datetime(2026, 12, 23, tzinfo=timezone.utc))
    assert signed.status == "signed_off" and signed.sign_off.signed_off_by == "prakash"
    assert draft.status == "draft"  # original untouched
    with pytest.raises(ValueError):
        sign_off(signed, "someone.else", datetime(2026, 12, 24, tzinfo=timezone.utc))


def test_rulebook_hash_changes_when_any_version_changes(book):
    signed = sign_off(book[0], "prakash", datetime(2026, 12, 23, tzinfo=timezone.utc))
    assert rulebook_hash(book) != rulebook_hash([signed, *book[1:]])
    assert rulebook_hash(book) == rulebook_hash(list(reversed(book)))  # order does not matter
