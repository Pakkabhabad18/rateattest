"""AI Source Reader: approved source documents (PDF) -> a DRAFT rule version for human sign-off.

Pipeline (only step 2 uses a language model; it never calculates anything):
  1. pdfplumber reads each page's text and tables (deterministic).
  2. The LLM turns them into a structured extraction, citing the page of every rule.
  3. Code converts the extraction into a RuleVersion and validates it against the schema.
  4. Worked-example check: the engine prices each worked example printed in the document with the
     extracted rules; the result must equal the printed premium.
  5. Cell-by-cell comparison with the Rule Book (when one exists): the measured extraction accuracy.
Nothing becomes usable until a person signs it off.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path

from pydantic import BaseModel, ConfigDict, ValidationError

from rateattest.llm import LLM, LLMReply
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


SHAPE = """{
  "product_id": "product code exactly as written", "jurisdiction": "IN or CA etc", "version": 1,
  "effective_from": "YYYY-MM-DD", "effective_to": "YYYY-MM-DD or null (first day it NO LONGER applies)",
  "currency": "INR or USD",
  "bands": [{"source_attribute": "numeric export column", "target_attribute": "name for the band, e.g. tenure_band",
             "bands": [{"lower": "1", "upper": "36", "label": "short label exactly as used in the rate table"}],
             "page": 2}],
  "base_rate": {"dimensions": ["export column or band target_attribute"], "exposure_attribute": "column or null",
                "per_units": "e.g. 1000 or null", "page": 2,
                "rows": [{"keys": ["value per dimension"], "rate": "number as printed", "cell": "where in the table"}]},
  "factors": [{"name": "short name", "attribute": "export column or band target_attribute",
               "values": {"label": "factor"}, "page": 3}],
  "discounts": [{"code": "CODE", "pct": "0.10 for 10%", "attribute": "export column", "value": "qualifying value",
                 "page": 5, "quote": "short quote"}],
  "minimum_premium": {"amount": "number", "page": 3, "quote": "short quote"},
  "rounding_unit": "1 or 0.01", "rounding_page": 3,
  "legitimate_events": [{"code": "UW_DISCRETION", "factor_min": "0.90", "factor_max": "1.10",
                         "attribute": "export column that records it", "value": "Y", "page": 6}],
  "worked_examples": [{"attributes": {"export column": "value"}, "premium": "final premium as printed", "page": 3}]
}"""

SYSTEM = (
    "You extract insurance rating rules from a filed rate document into JSON for a compliance tool. "
    "Copy numbers exactly as printed; never calculate, round or invent values. Every rule must give the page it "
    "came from. Use the export column names you are given for attributes. List discounts and factors in the order "
    "the document says they are applied. If something is not in the document, leave it out. Reply with JSON only."
)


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


def read_pdf(path: str | Path) -> list[dict]:
    """Layout pass. Uses pdfplumber when installed; otherwise the saved layout, refused if the PDF changed."""
    try:
        return extract_layout(path)
    except ImportError:
        saved = json.loads(layout_path(path).read_text())
        if saved["pdf_sha256"] != hashlib.sha256(Path(path).read_bytes()).hexdigest():
            raise ValueError(f"saved layout for {Path(path).name} does not match the PDF; rebuild it") from None
        return saved["pages"]


def build_prompt(pages: list[dict], export_columns: list[str]) -> str:
    parts = [f"Export columns available: {', '.join(export_columns)}", "", "Document pages:"]
    for p in pages:
        parts.append(f"--- PAGE {p['page']} ---\n{p['text']}")
        for t in p["tables"]:
            parts.append("TABLE (rows): " + " | ".join("; ".join(c or "" for c in row) for row in t))
    parts += ["", "Return one JSON object with exactly this shape:", SHAPE]
    return "\n".join(parts)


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


def _cells(rv: RuleVersion) -> dict[str, Decimal | str]:
    """Flatten a rule version into comparable cells, with band labels replaced by their bounds."""
    cells: dict[str, Decimal | str] = {"effective_from": str(rv.effective_from), "effective_to": str(rv.effective_to),
                                       "currency": rv.currency}
    label_to_bounds = {}
    for s in rv.steps:
        if isinstance(s, DeriveBandStep):
            for b in s.bands:
                label_to_bounds[b.label] = f"{b.lower.normalize()}-{b.upper.normalize()}"
                cells[f"band {s.source_attribute} {label_to_bounds[b.label]}"] = "present"
    for s in rv.steps:
        if isinstance(s, BaseRateStep):
            for r in s.rows:
                key = "/".join(label_to_bounds.get(k, k.lower()) for k in r.keys)
                cells[f"rate {key}"] = r.rate.normalize()
        elif isinstance(s, FactorStep):
            for k, v in s.values.items():
                cells[f"factor {s.name.lower()} {label_to_bounds.get(k, k)}"] = v.normalize()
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
    """Cell-by-cell comparison with the hand-checked Rule Book. Factor names may differ, so factors are
    compared by value set when names don't line up."""
    ref, got = _cells(reference), _cells(extracted)
    # align factor names: map each extracted factor table to the reference table with the same labels
    ref_f = {k for k in ref if k.startswith("factor ")}
    if ref_f and not (set(got) & ref_f):
        ref_names = {k.split(" ")[1] for k in ref_f}
        got_names = {k.split(" ")[1] for k in got if k.startswith("factor ")}
        for gn in got_names:
            labels = {k.split(" ", 2)[2] for k in got if k.startswith(f"factor {gn} ")}
            for rn in ref_names:
                if labels == {k.split(" ", 2)[2] for k in ref if k.startswith(f"factor {rn} ")}:
                    for k in [k for k in got if k.startswith(f"factor {gn} ")]:
                        got[k.replace(f"factor {gn} ", f"factor {rn} ", 1)] = got.pop(k)
    diffs, ok = [], 0
    for k, v in ref.items():
        if got.get(k) == v:
            ok += 1
        else:
            diffs.append(f"{k}: Rule Book {v}, extracted {got.get(k, 'missing')}")
    extra = sorted(set(got) - set(ref))
    diffs += [f"{k}: extracted {got[k]}, not in the Rule Book" for k in extra]
    return Accuracy(ok, len(ref) + len(extra), diffs)


@dataclass
class ReaderResult:
    document: str
    pages: int
    reply: LLMReply | None
    extraction: Extraction | None
    rule_version: RuleVersion | None
    errors: list[str]
    examples: list[ExampleCheck]
    accuracy: Accuracy | None


def read_source(
    path: str | Path, export_columns: list[str], llm: LLM, reference: list[RuleVersion] | None = None,
    tolerance: str = "1",
) -> ReaderResult:
    path = Path(path)
    pages = read_pdf(path)
    raw, reply = llm.complete_json(SYSTEM, build_prompt(pages, export_columns), purpose=f"source_reader:{path.name}")
    errors: list[str] = []
    try:
        x = Extraction.model_validate(raw)
    except ValidationError as exc:
        return ReaderResult(path.name, len(pages), reply, None, None, [f"extraction format: {exc}"], [], None)
    ref = None
    if reference:
        ref = next((v for v in reference if v.product_id == x.product_id and v.jurisdiction == x.jurisdiction
                    and v.version == x.version), None)
    try:
        rv = to_rule_version(x, path.name, str(ref.tolerance) if ref else tolerance)
    except ValidationError as exc:
        return ReaderResult(path.name, len(pages), reply, x, None, [f"rule schema: {exc}"], [], None)
    examples = check_worked_examples(rv, x)
    if not examples:
        errors.append("no worked example found to self-check against")
    return ReaderResult(path.name, len(pages), reply, x, rv, errors, examples, compare(rv, ref) if ref else None)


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
        print(f"\n{res.document}: {res.pages} pages, model {res.reply.provider}/{res.reply.model} "
              f"({res.reply.seconds:.1f}s, {res.reply.prompt_tokens}+{res.reply.completion_tokens} tokens)")
        for e in res.errors:
            print("  ERROR", e[:400])
        for ex in res.examples:
            print(f"  worked example p{ex.page}: printed {ex.printed}, engine {ex.computed} -> {'OK' if ex.ok else 'MISMATCH'}")
        if res.accuracy:
            print(f"  accuracy vs Rule Book: {res.accuracy.matched}/{res.accuracy.total} ({res.accuracy.pct:.1%})")
            for d in res.accuracy.differences:
                print("   -", d)


if __name__ == "__main__":
    main()
