"""AI Source Reader: approved source documents (PDF) -> a DRAFT rule version for human sign-off.

This module holds the layout pass, the intermediate Extraction, its conversion to a RuleVersion, the
worked-example check and the cell-by-cell comparison. The v2 pipeline that drives them (the model maps,
code copies) is in rateattest.source_map. Nothing becomes usable until a person signs it off.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from rateattest.llm import LLM
from rateattest.money import to_decimal
from rateattest.recalc import PriceError, price
from rateattest.schemas import (
    BaseRateStep,
    DeriveBandStep,
    DiscountStep,
    FactorStep,
    MinimumPremiumStep,
    RoundStep,
    RuleVersion,
)

# --------------------------------------------------------------------------- extraction format


class _M(BaseModel):
    model_config = ConfigDict(extra="ignore")


class XBand(_M):
    lower: str
    upper: str
    label: str


class XBands(_M):
    source_attribute: str
    target_attribute: str
    bands: list[XBand]
    page: int = 1


class XRow(_M):
    keys: list[str]
    rate: str
    cell: str = ""


class XBase(_M):
    dimensions: list[str]
    exposure_attribute: str | None = None
    per_units: str | None = None
    page: int = 1
    rows: list[XRow]


class XFactor(_M):
    name: str
    attribute: str
    values: dict[str, str]
    page: int = 1


class XDiscount(_M):
    code: str
    pct: str
    attribute: str
    value: str
    page: int = 1
    quote: str = ""


class XAmount(_M):
    amount: str
    page: int = 1
    quote: str = ""


class XEvent(_M):
    code: str
    factor_min: str
    factor_max: str
    attribute: str
    value: str
    page: int = 1


class XExample(_M):
    attributes: dict[str, str]
    premium: str
    page: int = 1


class Extraction(_M):
    product_id: str
    jurisdiction: str
    version: int = 1
    effective_from: str
    effective_to: str | None = None
    currency: str
    bands: list[XBands] = []
    base_rate: XBase
    factors: list[XFactor] = []
    discounts: list[XDiscount] = []
    minimum_premium: XAmount | None = None
    rounding_unit: str
    rounding_page: int = 1
    legitimate_events: list[XEvent] = []
    worked_examples: list[XExample] = []


def layout_path(pdf: str | Path) -> Path:
    return Path(str(pdf) + ".layout.json")


def extract_layout(path: str | Path) -> list[dict]:
    """The deterministic layout pass: each page's text and tables, straight from pdfplumber."""
    import pdfplumber  # not available in the browser build; there the saved layout is used

    pages = []
    with pdfplumber.open(str(path)) as pdf:
        for i, pg in enumerate(pdf.pages, start=1):
            pages.append({"page": i, "text": pg.extract_text() or "", "tables": pg.extract_tables() or []})
    return pages


def save_layout(path: str | Path) -> Path:
    """Store the layout pass next to the PDF, with the PDF's hash, for the browser build."""
    pdf = Path(path)
    out = layout_path(pdf)
    out.write_text(json.dumps({"pdf_sha256": hashlib.sha256(pdf.read_bytes()).hexdigest(),
                               "pages": extract_layout(pdf)}, ensure_ascii=False, indent=1))
    return out


def text_layout(path: str | Path) -> list[dict]:
    """Simpler layout pass for any uploaded PDF where pdfplumber is not available (the browser build).

    pypdf (pure Python) extracts each page's text keeping column spacing. Runs of two or more consecutive lines
    that split into the same number (3+) of cells on gaps of two or more spaces are treated as a table. This finds
    plain rate grids; it does not see ruled or merged cells, which is why results carry a warning.
    """
    import re

    from pypdf import PdfReader

    split = re.compile(r"\s{2,}")
    pages = []
    for i, pg in enumerate(PdfReader(str(path)).pages, start=1):
        try:
            raw = pg.extract_text(extraction_mode="layout") or ""
        except Exception:  # noqa: BLE001  (an odd page must not stop the read; plain mode is the fallback)
            raw = pg.extract_text() or ""
        lines = [ln.rstrip() for ln in raw.splitlines() if ln.strip()]
        tables, run = [], []
        for ln in [*lines, ""]:
            cells = [c for c in split.split(ln.strip()) if c] if ln.strip() else []
            if len(cells) >= 3 and (not run or len(cells) == len(run[0])):
                run.append(cells)
                continue
            if len(run) >= 2:
                tables.append(run)
            run = [cells] if len(cells) >= 3 else []
        pages.append({"page": i, "text": "\n".join(" ".join(split.split(ln.strip())) for ln in lines),
                      "tables": tables})
    return pages


def read_pdf(path: str | Path) -> list[dict]:
    """Layout pass. pdfplumber when installed; otherwise the saved layout of a known PDF (refused if the PDF
    changed); otherwise, for an uploaded PDF, the simpler pypdf pass."""
    try:
        return extract_layout(path)
    except ImportError:
        lp = layout_path(path)
        if lp.exists():
            saved = json.loads(lp.read_text())
            if saved["pdf_sha256"] != hashlib.sha256(Path(path).read_bytes()).hexdigest():
                raise ValueError(f"saved layout for {Path(path).name} does not match the PDF; rebuild it") from None
            return saved["pages"]
        return text_layout(path)


# --------------------------------------------------------------------------- conversion and checks


def to_rule_version(x: Extraction, document: str, tolerance: str) -> RuleVersion:
    def cite(page: int, loc: str, quote: str = "") -> dict:
        return {"document": document, "page": max(page, 1), "locator": loc or "see page", "quote": quote}

    steps: list[dict] = []
    for b in x.bands:
        steps.append({"op": "derive_band", "source_attribute": b.source_attribute, "target_attribute": b.target_attribute,
                      "bands": [bb.model_dump() for bb in b.bands], "citation": cite(b.page, f"{b.target_attribute} bands")})
    steps.append({"op": "base_rate", "dimensions": x.base_rate.dimensions,
                  "exposure_attribute": x.base_rate.exposure_attribute,
                  "per_units": x.base_rate.per_units if x.base_rate.exposure_attribute else None,
                  "rows": [{"keys": r.keys, "rate": r.rate, "citation": cite(x.base_rate.page, r.cell or "rate table")}
                           for r in x.base_rate.rows]})
    for f in x.factors:
        steps.append({"op": "factor", "name": f.name, "attribute": f.attribute, "values": f.values,
                      "citation": cite(f.page, f"{f.name} table")})
    for d in x.discounts:
        steps.append({"op": "discount", "code": d.code, "pct": d.pct,
                      "eligibility": [{"attribute": d.attribute, "any_of": [d.value]}],
                      "citation": cite(d.page, f"{d.code} discount", d.quote)})
    if x.minimum_premium:
        steps.append({"op": "minimum_premium", "amount": x.minimum_premium.amount,
                      "citation": cite(x.minimum_premium.page, "minimum premium", x.minimum_premium.quote)})
    steps.append({"op": "round", "unit": x.rounding_unit, "citation": cite(x.rounding_page, "rounding")})

    derived = {b.target_attribute for b in x.bands}
    required = [b.source_attribute for b in x.bands]
    required += [d for d in x.base_rate.dimensions if d not in derived]
    if x.base_rate.exposure_attribute:
        required.append(x.base_rate.exposure_attribute)
    required += [f.attribute for f in x.factors if f.attribute not in derived]
    required += [d.attribute for d in x.discounts]
    required = list(dict.fromkeys(required))

    return RuleVersion.model_validate({
        "rule_version_id": f"{x.product_id}-{x.jurisdiction}-v{x.version}",
        "product_id": x.product_id, "jurisdiction": x.jurisdiction, "version": x.version,
        "effective_from": x.effective_from, "effective_to": x.effective_to, "currency": x.currency,
        "required_attributes": required, "steps": steps, "tolerance": tolerance,
        "legitimate_events": [{"code": e.code, "description": f"{e.code} {e.factor_min}-{e.factor_max}",
                               "factor_min": e.factor_min, "factor_max": e.factor_max,
                               "conditions": [{"attribute": e.attribute, "any_of": [e.value]}],
                               "citation": cite(e.page, e.code)} for e in x.legitimate_events],
        "status": "draft", "source": cite(1, "whole document"),
    })


@dataclass
class ExampleCheck:
    page: int
    attributes: dict
    printed: str
    computed: str | None
    ok: bool
    note: str = ""


def check_worked_examples(rv: RuleVersion, x: Extraction) -> list[ExampleCheck]:
    out = []
    for ex in x.worked_examples:
        try:
            premium, _ = price(rv.rule_version_id, rv.steps, ex.attributes, with_trace=False)
            ok = premium == to_decimal(ex.premium)
            out.append(ExampleCheck(ex.page, ex.attributes, ex.premium, str(premium), ok))
        except (PriceError, ValueError) as exc:
            out.append(ExampleCheck(ex.page, ex.attributes, ex.premium, None, False, str(exc)))
    return out


def _plain(d: Decimal) -> str:
    return format(d.normalize(), "f")  # 40, never 4E+1


def _cells(rv: RuleVersion) -> dict[str, Decimal | str]:
    """Flatten a rule version into comparable cells, with band labels replaced by their bounds."""
    cells: dict[str, Decimal | str] = {"effective_from": str(rv.effective_from), "effective_to": str(rv.effective_to),
                                       "currency": rv.currency}
    label_to_bounds = {}
    for s in rv.steps:
        if isinstance(s, DeriveBandStep):
            for b in s.bands:
                label_to_bounds[b.label] = f"{_plain(b.lower)}-{_plain(b.upper)}"
                cells[f"band {s.source_attribute} {label_to_bounds[b.label]}"] = "present"
    for s in rv.steps:
        if isinstance(s, BaseRateStep):
            for r in s.rows:
                key = "/".join(label_to_bounds.get(k, k.lower()) for k in r.keys)
                cells[f"rate {key}"] = r.rate.normalize()
        elif isinstance(s, FactorStep):
            for k, v in s.values.items():
                # identified by what it rates on, not by its free-text name
                cells[f"factor {s.attribute} {label_to_bounds.get(k, k)}"] = v.normalize()
        elif isinstance(s, DiscountStep):
            cells[f"discount {s.code.upper()}"] = s.pct.normalize()
        elif isinstance(s, MinimumPremiumStep):
            cells["minimum premium"] = s.amount.normalize()
        elif isinstance(s, RoundStep):
            cells["rounding unit"] = s.unit.normalize()
    for e in rv.legitimate_events:
        cells[f"event {e.code} range"] = f"{e.factor_min.normalize()}-{e.factor_max.normalize()}"
    return cells


@dataclass
class Accuracy:
    matched: int
    total: int
    differences: list[str] = field(default_factory=list)

    @property
    def pct(self) -> float:
        return self.matched / self.total if self.total else 0.0


def compare(extracted: RuleVersion, reference: RuleVersion) -> Accuracy:
    """Cell-by-cell comparison with the hand-checked Rule Book. Bands are compared by their bounds and
    factor tables by the attribute they rate on, so labels and names a model chooses do not matter."""
    ref, got = _cells(reference), _cells(extracted)
    diffs, ok = [], 0
    for k, v in ref.items():
        if got.get(k) == v:
            ok += 1
        else:
            diffs.append(f"{k}: Rule Book {v}, extracted {got.get(k, 'missing')}")
    extra = sorted(set(got) - set(ref))
    diffs += [f"{k}: extracted {got[k]}, not in the Rule Book" for k in extra]
    return Accuracy(ok, len(ref) + len(extra), diffs)


def read_source(*args, **kwargs):
    """The v2 pipeline (rateattest.source_map.read_source); imported late because it builds on this module."""
    from rateattest.source_map import read_source as v2

    return v2(*args, **kwargs)


DOCUMENTS = {  # source PDF -> the export columns of its book
    "bookA_filed_rate_schedule.pdf": ["loan_type", "tenure_months", "sum_insured"],
    "bookB_rate_manual_v1.pdf": ["territory", "driver_age", "score_band", "multi_policy", "claims_3y", "sale_channel", "uw_referral"],
    "bookB_rate_manual_v2.pdf": ["territory", "driver_age", "score_band", "multi_policy", "claims_3y", "sale_channel", "uw_referral"],
    "bookB_rate_manual_v3.pdf": ["territory", "driver_age", "score_band", "multi_policy", "claims_3y", "sale_channel", "uw_referral"],
}


def main() -> None:
    import argparse

    from rateattest.rulebook import load_rulebook

    ap = argparse.ArgumentParser(description="Read a source PDF with the live model and compare with the Rule Book")
    ap.add_argument("pdf", nargs="*", default=[f"data/sources/{d}" for d in DOCUMENTS])
    args = ap.parse_args()
    llm, ref = LLM(), load_rulebook("data/rulebook")
    for pdf in args.pdf:
        res = read_source(pdf, DOCUMENTS[Path(pdf).name], llm, ref)
        print(f"\n{res.document}: {res.pages} pages, {res.seconds:.1f}s in {len(res.stages)} model calls"
              f"{' (one repair round)' if res.repaired else ''}")
        for st in res.stages:
            print(f"  {st.stage}: {st.provider}/{st.model} {st.seconds:.1f}s {st.tokens} tokens"
                  + (f" FORMAT ERRORS {st.errors[:3]}" if st.errors else ""))
        for e in res.errors:
            print("  ERROR", e[:400])
        for n in res.notes:
            print("  NOTE", n)
        for ex in res.examples:
            print(f"  worked example p{ex.page}: printed {ex.printed}, engine {ex.computed} -> {'OK' if ex.ok else 'MISMATCH'}")
        if res.accuracy:
            print(f"  accuracy vs Rule Book: {res.accuracy.matched}/{res.accuracy.total} ({res.accuracy.pct:.1%})")
            for d in res.accuracy.differences:
                print("   -", d)


if __name__ == "__main__":
    main()
