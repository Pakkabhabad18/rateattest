"""The Rule Book: approved rule versions, loaded from data/rulebook/*.json.

- load_rulebook()   reads and validates every version
- check_versions()  finds gaps and overlaps between versions of the same product
- select_version()  picks the version in force on a date (or None: Unable to Verify)
- sign_off()        records a person's approval; returns a new, signed-off copy
- rulebook_hash()   one hash for the whole Rule Book, stored with every run
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

from rateattest.schemas import RuleStatus, RuleVersion, SignOff


def load_rulebook(directory: str | Path) -> list[RuleVersion]:
    paths = sorted(Path(directory).glob("*.json"))
    versions = [RuleVersion.model_validate_json(p.read_text()) for p in paths]
    ids = [v.rule_version_id for v in versions]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate rule_version_id in the Rule Book")
    return versions


def check_versions(versions: list[RuleVersion]) -> list[str]:
    """Problems with how versions of one product/jurisdiction line up in time. Empty list = fine."""
    problems: list[str] = []
    groups: dict[tuple[str, str], list[RuleVersion]] = defaultdict(list)
    for v in versions:
        if v.status != RuleStatus.RETIRED:
            groups[(v.product_id, v.jurisdiction)].append(v)
    for (product, juris), vs in groups.items():
        vs.sort(key=lambda v: v.effective_from)
        numbers = [v.version for v in vs]
        if numbers != sorted(numbers) or len(set(numbers)) != len(numbers):
            problems.append(f"{product}/{juris}: version numbers out of date order: {numbers}")
        for a, b in zip(vs, vs[1:]):
            if a.effective_to is None:
                problems.append(f"{product}/{juris}: v{a.version} is open-ended but v{b.version} follows it")
            elif a.effective_to < b.effective_from:
                problems.append(f"{product}/{juris}: gap {a.effective_to} to {b.effective_from}")
            elif a.effective_to > b.effective_from:
                problems.append(f"{product}/{juris}: v{a.version} and v{b.version} overlap")
            if a.currency != b.currency:
                problems.append(f"{product}/{juris}: currency changes between versions")
    return problems


def select_version(
    versions: list[RuleVersion], product_id: str, jurisdiction: str, on: date
) -> RuleVersion | None:
    """The single version in force on `on`, or None if no version covers that date."""
    matches = [
        v
        for v in versions
        if v.product_id == product_id
        and v.jurisdiction == jurisdiction
        and v.status != RuleStatus.RETIRED
        and v.covers(on)
    ]
    if len(matches) > 1:
        raise ValueError(f"{len(matches)} versions of {product_id}/{jurisdiction} cover {on}")
    return matches[0] if matches else None


def sign_off(version: RuleVersion, by: str, at: datetime) -> RuleVersion:
    if version.status != RuleStatus.DRAFT:
        raise ValueError(f"only a draft can be signed off; {version.rule_version_id} is {version.status}")
    return version.model_copy(
        update={"status": RuleStatus.SIGNED_OFF, "sign_off": SignOff(signed_off_by=by, signed_off_at=at)}
    )


def rulebook_hash(versions: list[RuleVersion]) -> str:
    h = hashlib.sha256()
    for v in sorted(versions, key=lambda v: v.rule_version_id):
        h.update(v.rule_version_id.encode())
        h.update(v.content_hash().encode())
    return h.hexdigest()
