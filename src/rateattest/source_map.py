"""AI Source Reader v2: the model says WHERE the rules are; code copies WHAT they say.

Why v2. In v1 the model retyped every rate into one large JSON object. That is slow, it is where misreads
come from, and on the live link the reply often failed the schema. In v2 nothing the engine prices with
is typed by the model:

  1. Layout pass (code). pdfplumber's pages, with every prose line and every table cell given an address:
     P3.L4 is page 3, line 4; P2.T0 is page 2, table 0; P2.T0.r1c2 is row 1, column 2 of that table.
  2. Stage 1, rules map (model). Which table is the rate table, which columns are keys and which are
     values, which tables are factors and bands, and for any number that sits in a sentence (minimum
     premium, rounding, a discount %), the value AND the line it is on.
  3. Copy and validate (code). Table values are copied from the cells; a number the model gave from prose
     must appear in the line it cited, and dates are parsed by code from the printed text. Structural
     checks: references exist, bands do not overlap or leave gaps, every rate-table key is a band label,
     the rate grid is complete, every attribute is an export column or a band.
  4. Stage 2, worked examples (model). The printed examples mapped to export columns, each premium cited.
  5. Engine check (code). The engine prices every worked example with the draft rules; it must match.
  6. One repair round. If anything failed, the model gets its own map back with the exact errors (and the
     engine trace for a mismatched example) and one chance to correct it. Then whatever remains is shown.
  7. Cell-by-cell comparison with the signed-off Rule Book, when there is one.

The model never calculates, and nothing becomes usable until a person signs it off.
"""

from __future__ import annotations

import itertools
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from rateattest.llm import LLM, LLMError, LLMReply
from rateattest.recalc import PriceError, price
from rateattest.schemas import RuleVersion
from rateattest.source_reader import (
    Accuracy,
    ExampleCheck,
    Extraction,
    check_worked_examples,
    compare,
    read_pdf,
    to_rule_version,
)

# --------------------------------------------------------------------------- 1. addressed layout


def norm_ref(ref: str) -> str:
    """Tidy how a model writes an address ('ref: P1.L3', 'P5.T0.T0.r3c1', 'p2.t0') without guessing a new one."""
    r = re.sub(r"^\s*(ref|at|see)\s*[:=]?\s*", "", str(ref), flags=re.IGNORECASE).strip().strip("'\"")
    r = re.sub(r"\s+", "", r)
    r = re.sub(r"^p(\d)", r"P\1", r)
    r = re.sub(r"\.l(\d)", r".L\1", r)
    r = re.sub(r"\.t(\d)", r".T\1", r)
    r = re.sub(r"(\.T\d+)(?:\1)+", r"\1", r)
    return r


@dataclass
class Layout:
    lines: dict[str, str]  # "P3.L4" -> text
    tables: dict[str, list[list[str]]]  # "P2.T0" -> rows of cells
    pages: int

    def near(self, ref: str) -> str:
        """Where a cited value may be found: a line plus the next line (sentences wrap in PDFs), or a cell plus
        the rest of its table row (a band's label and its range sit side by side)."""
        ref = norm_ref(ref)
        if ref in self.lines:
            pg, n = ref.rsplit(".L", 1)
            return self.lines[ref] + " " + self.lines.get(f"{pg}.L{int(n) + 1}", "")
        m = re.fullmatch(r"(P\d+\.T\d+)\.r(\d+)c(\d+)", ref)
        if m and m.group(1) in self.tables:
            self.cell(m.group(1), int(m.group(2)), int(m.group(3)))  # the cited cell itself must exist
            return " ".join(self.tables[m.group(1)][int(m.group(2))])
        return self.text(ref)

    def text(self, ref: str) -> str:
        """The text at a line, cell or table address. Raises KeyError for an address that does not exist."""
        ref = norm_ref(ref)
        if ref in self.lines:
            return self.lines[ref]
        m = re.fullmatch(r"(P\d+\.T\d+)\.r(\d+)c(\d+)", ref)
        if m:
            return self.cell(m.group(1), int(m.group(2)), int(m.group(3)))
        if ref in self.tables:
            return "\n".join(" | ".join(r) for r in self.tables[ref])
        raise KeyError(ref)

    def cell(self, table: str, row: int, col: int) -> str:
        if table not in self.tables:
            raise KeyError(table)
        t = self.tables[table]
        if not (0 <= row < len(t) and 0 <= col < len(t[row])):
            raise KeyError(f"{table}.r{row}c{col}")
        return t[row][col]


def addressed(pages: list[dict]) -> Layout:
    lines, tables = {}, {}
    for p in pages:
        n = p["page"]
        for i, line in enumerate((p["text"] or "").splitlines(), start=1):
            lines[f"P{n}.L{i}"] = line
        for j, t in enumerate(p["tables"]):
            tables[f"P{n}.T{j}"] = [[(c or "").strip() for c in row] for row in t]
    return Layout(lines, tables, len(pages))


def render(layout: Layout) -> str:
    out, page = [], None
    for ref, text in layout.lines.items():
        pg = ref.split(".")[0]
        if pg != page:
            page = pg
            out.append(f"=== PAGE {pg[1:]} ===")
            for tref, rows in layout.tables.items():
                if tref.startswith(pg + "."):
                    out.append(f"TABLE {tref} ({len(rows)} rows x {len(rows[0]) if rows else 0} columns):")
                    for r, row in enumerate(rows):
                        out.append("  " + " | ".join(f"r{r}c{c}={v!r}" for c, v in enumerate(row)))
        out.append(f"{ref}: {text}")
    return "\n".join(out)


# --------------------------------------------------------------------------- 2. what the model returns


class _M(BaseModel):
    model_config = ConfigDict(extra="ignore")


class Cited(_M):
    value: str
    ref: str


class CitedDate(_M):
    printed: str
    ref: str


class MBandItem(_M):
    label: str
    lower: str
    upper: str
    ref: str


class MBands(_M):
    source_attribute: str
    target_attribute: str
    items: list[MBandItem] = Field(min_length=1)


class MColumn(_M):
    column: int
    key: str | None = None


class MBase(_M):
    table: str
    header_rows: int = 1
    row_key_column: int = 0
    row_attribute: str
    column_attribute: str | None = None
    value_columns: list[MColumn] = Field(min_length=1)
    exposure_attribute: str | None = None
    per_units: Cited | None = None


class MFactor(_M):
    name: str
    attribute: str
    table: str
    header_rows: int = 1
    key_column: int = 0
    value_column: int = -1  # last column


class MDiscount(_M):
    code: str
    percent: Cited
    attribute: str
    value: str
    condition_ref: str

    @model_validator(mode="before")
    @classmethod
    def _bare_percent(cls, d):
        # "percent": "12%" with no address: look for it in the condition's row, where discount tables print it
        if isinstance(d, dict) and isinstance(d.get("percent"), str) and d.get("condition_ref"):
            d = {**d, "percent": {"value": d["percent"], "ref": d["condition_ref"]}}
        return d


class MEvent(_M):
    code: str
    factor_min: Cited
    factor_max: Cited
    attribute: str
    value: str


class MRounding(_M):
    unit: str
    ref: str


class RulesMap(_M):
    product_id: Cited
    jurisdiction: Cited
    currency: Cited
    version: Cited | None = None
    effective_from: CitedDate
    effective_to: CitedDate | None = None
    bands: list[MBands] = []
    base_rate: MBase
    factors: list[MFactor] = []
    discounts: list[MDiscount] = []
    minimum_premium: Cited | None = None
    rounding: MRounding
    legitimate_events: list[MEvent] = []
    ignored_tables: list[dict] = []  # [{"table": "P4.T1", "reason": "..."}]


class MExample(_M):
    attributes: dict[str, str]
    premium: Cited

    @model_validator(mode="before")
    @classmethod
    def _drop_absent(cls, d):
        if isinstance(d, dict) and isinstance(d.get("attributes"), dict):
            d = {**d, "attributes": {k: v for k, v in d["attributes"].items() if v is not None}}
        return d


class ExamplesMap(_M):
    worked_examples: list[MExample] = []


RULES_SHAPE = """{
 "product_id": {"value": "code as printed", "ref": "line"}, "jurisdiction": {"value": "IN, CA ...", "ref": "line"},
 "currency": {"value": "INR or USD", "ref": "line"}, "version": {"value": "2", "ref": "line"} or null,
 "effective_from": {"printed": "the date exactly as printed", "ref": "line"},
 "effective_to": {"printed": "the first date it NO LONGER applies, as printed", "ref": "line"} or null,
 "bands": [{"source_attribute": "numeric export column", "target_attribute": "e.g. age_band",
            "items": [{"label": "label exactly as the rate or factor table uses it", "lower": "18", "upper": "24",
                       "ref": "line or cell where the range is printed"}]}],
 "base_rate": {"table": "P2.T0", "header_rows": 1, "row_key_column": 0, "row_attribute": "export column or band",
               "column_attribute": "band or column the value columns stand for, or null if one value column",
               "value_columns": [{"column": 1, "key": "band label this column stands for, or null"}],
               "exposure_attribute": "column the rate is multiplied by (per units), or null",
               "per_units": {"value": "1000", "ref": "line"} or null},
 "factors": [{"name": "short name", "attribute": "export column or band", "table": "P3.T0", "header_rows": 1,
              "key_column": 0, "value_column": 2}],
 "discounts": [{"code": "CODE", "percent": {"value": "10", "ref": "cell or line"}, "attribute": "export column",
                "value": "qualifying value", "condition_ref": "cell or line stating the condition"}],
 "minimum_premium": {"value": "450.00", "ref": "line"} or null,
 "rounding": {"unit": "1 or 0.01", "ref": "line"},
 "legitimate_events": [{"code": "UW_DISCRETION", "factor_min": {"value": "0.90", "ref": "line"},
                        "factor_max": {"value": "1.10", "ref": "line"}, "attribute": "export column", "value": "Y"}],
 "ignored_tables": [{"table": "P9.T0", "reason": "why this table does not affect the premium"}]
}
Every TABLE in the document must appear once: as the base_rate table, a factor table, a band source, a discount
table, or in ignored_tables with a reason."""

RULES_SYSTEM = (
    "You map a filed insurance rate document for a compliance tool. Every line and table cell has an address "
    "(P3.L4 = page 3 line 4; P2.T0.r1c2 = page 2 table 0 row 1 column 2). Do NOT copy table values: point to "
    "the table and say which column holds the keys and which holds the values; code copies them. For a number "
    "that is in a sentence, give the number as printed AND the address of the line it is on. Never calculate. "
    "Use the export column names you are given for attributes; a band's target_attribute is a new name. Bands "
    "are only for a NUMERIC export column cut into ranges (ages, months); a column of names or codes is not a band. "
    "Use JSON null (not an object of nulls) for anything absent, such as no end date. column_attribute is null "
    "when the rate table has a single value column. List "
    "factors and discounts in the order the document says they apply. Leave out anything not in the document. "
    "Reply with JSON only, in exactly the shape given."
)
EXAMPLES_SYSTEM = (
    "You find the worked examples in a filed insurance rate document. For each, give the rating inputs as export "
    "columns (use the raw value, e.g. an age as a number, not a band) and the final premium exactly as printed "
    "with the address of the line it is on. Never calculate. Reply with JSON only: "
    'Use only the export column names given as keys. Example of the shape (made-up values): '
    '{"worked_examples": [{"attributes": {"loan_type": "home", "tenure_months": "24", "sum_insured": "500000"}, '
    '"premium": {"value": "1200", "ref": "P4.L6"}}]}'
)


# --------------------------------------------------------------------------- 3. copy and validate (code)

_NUM = re.compile(r"(?<![\d.])\d[\d,]*(?:\.\d+)?")
ROUNDING_WORDS = {"cent": Decimal("0.01"), "paisa": Decimal("0.01"), "rupee": Decimal(1), "dollar": Decimal(1)}
DATE_FORMATS = ("%d %B %Y", "%d %b %Y", "%B %d, %Y", "%Y-%m-%d", "%d/%m/%Y")


def numbers_in(text: str) -> set[Decimal]:
    out = set()
    for m in _NUM.finditer(text):
        try:
            out.add(Decimal(m.group().replace(",", "")).normalize())
        except InvalidOperation:
            pass
    return out


def _num(s: str) -> Decimal:
    return Decimal(s.replace(",", "").replace("%", "").strip())


def parse_date(printed: str) -> date:
    t = re.sub(r"\s+", " ", printed.strip().rstrip("."))
    t = re.sub(r"(\d)(st|nd|rd|th)\b", r"\1", t)
    for f in DATE_FORMATS:
        try:
            return datetime.strptime(t, f).date()
        except ValueError:
            pass
    raise ValueError(f"cannot read the date {printed!r}")


def _squash(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


class Checker:
    """Collects errors instead of stopping at the first, so one repair round can fix them all."""

    def __init__(self, layout: Layout):
        self.layout, self.errors, self.notes = layout, [], []

    def at(self, ref: str, what: str) -> str | None:
        try:
            return self.layout.near(ref)
        except KeyError:
            self.errors.append(f"{what}: address {ref!r} does not exist in the document")
            return None

    def number(self, c: Cited, what: str) -> Decimal | None:
        text = self.at(c.ref, what)
        if text is None:
            return None
        raw = c.value
        try:
            v = _num(raw)
        except InvalidOperation:
            found = [m.group() for m in _NUM.finditer(raw)]
            if len(found) != 1:
                self.errors.append(f"{what}: {c.value!r} is not a number")
                return None
            raw = found[0]  # 'USD 450.00' -> '450.00'; still checked against the document below
            v = _num(raw)
        if v.normalize() not in numbers_in(text):
            self.errors.append(f"{what}: {c.value} is not printed at {c.ref} ({text.strip()[:120]!r})")
            return None
        return Decimal(raw.replace(",", "").replace("%", "").strip())  # keep the printed precision

    def word(self, c: Cited, what: str) -> str | None:
        text = self.at(c.ref, what)
        if text is not None and _squash(c.value) not in _squash(text):
            self.errors.append(f"{what}: {c.value!r} is not printed at {c.ref}")
            return None
        return c.value.strip() if text is not None else None

    def date(self, c: CitedDate, what: str) -> date | None:
        text = self.at(c.ref, what)
        if text is None:
            return None
        if _squash(c.printed) not in _squash(text):
            self.errors.append(f"{what}: {c.printed!r} is not printed at {c.ref}")
            return None
        try:
            return parse_date(c.printed)
        except ValueError as exc:
            self.errors.append(f"{what}: {exc}")
            return None

    def table_values(self, table: str, header_rows: int, key_col: int, val_col: int, what: str) -> dict[str, str]:
        table = norm_ref(table)
        if table not in self.layout.tables:
            self.errors.append(f"{what}: table {table!r} does not exist")
            return {}
        width = max((len(r) for r in self.layout.tables[table]), default=0)
        key_col, val_col = (c + width if c < 0 else c for c in (key_col, val_col))
        out = {}
        for r, row in enumerate(self.layout.tables[table][header_rows:], start=header_rows):
            try:
                key, val = self.layout.cell(table, r, key_col), self.layout.cell(table, r, val_col)
            except KeyError as exc:
                self.errors.append(f"{what}: column out of range ({exc})")
                return {}
            if not key:
                continue
            try:
                _num(val)
            except InvalidOperation:
                self.errors.append(f"{what}: {table}.r{r}c{val_col} = {val!r} is not a number")
                continue
            if key in out:
                self.errors.append(f"{what}: key {key!r} appears twice in {table}")
            out[key] = val.replace(",", "")
        if not out:
            self.errors.append(f"{what}: no values found in {table} (check header_rows and columns)")
        return out


def build_extraction(m: RulesMap, ex: ExamplesMap | None, layout: Layout, export_columns: list[str]
                     ) -> tuple[Extraction | None, list[str], list[str]]:
    """Code copies every value from the document at the addresses the map gives, and checks the structure."""
    ck = Checker(layout)
    meta = {k: ck.word(getattr(m, k), k) for k in ("product_id", "jurisdiction", "currency")}
    for k, n in (("currency", 3), ("jurisdiction", 2)):  # 'INR (Rs)' -> INR, 'India (IN)' -> IN
        if meta[k] and not re.fullmatch(f"[A-Z]{{{n}}}", meta[k]):
            codes = re.findall(rf"\b[A-Z]{{{n}}}\b", meta[k])
            if len(codes) == 1:
                meta[k] = codes[0]
            else:
                ck.errors.append(f"{k}: {meta[k]!r} does not give one {n}-letter code")
    version = 1
    if m.version:
        v = ck.number(m.version, "version")
        version = int(v) if v is not None else 1
    eff_from = ck.date(m.effective_from, "effective_from")
    eff_to = None
    if m.effective_to and not re.search(r"\d", m.effective_to.printed):
        ck.notes.append(f"effective_to: {m.effective_to.printed!r} gives no date, so the version is open-ended")
    elif m.effective_to:
        eff_to = ck.date(m.effective_to, "effective_to")
    if eff_from and eff_to and eff_to <= eff_from:
        ck.errors.append(f"effective_to {eff_to} is not after effective_from {eff_from}")

    # bands
    bands, labels_of = [], {}
    for b in m.bands:
        what = f"band {b.target_attribute}"
        if b.source_attribute not in export_columns:
            ck.errors.append(f"{what}: source {b.source_attribute!r} is not an export column")
        items = []
        for it in b.items:
            text = ck.at(it.ref, what)
            if text is None:
                continue
            nums = numbers_in(text)
            try:
                _num(it.lower), _num(it.upper)
            except InvalidOperation:
                ck.errors.append(f"{what}: band {it.label!r} bounds {it.lower!r} to {it.upper!r} must be numbers")
                continue
            for part in (it.lower, it.upper):
                if _num(part).normalize() not in nums:
                    ck.errors.append(f"{what}: {part} (band {it.label}) is not printed at {it.ref}")
            if _squash(it.label) not in _squash(text):
                ck.errors.append(f"{what}: label {it.label!r} is not printed at {it.ref}")
            items.append({"lower": it.lower, "upper": it.upper, "label": it.label})
        ordered = sorted(items, key=lambda i: _num(i["lower"]))
        for a, c in itertools.pairwise(ordered):
            if _num(c["lower"]) != _num(a["upper"]) + 1:  # whole-number bands: next starts one above the last
                ck.errors.append(f"{what}: gap or overlap between {a['label']} and {c['label']}")
        labels_of[b.target_attribute] = {i["label"] for i in items}
        bands.append({"source_attribute": b.source_attribute, "target_attribute": b.target_attribute,
                      "bands": items, "page": int(b.items[0].ref.split(".")[0][1:])})
    known = set(export_columns) | set(labels_of)

    def attr(a: str | None, what: str) -> None:
        if a is not None and a not in known:
            ck.errors.append(f"{what}: {a!r} is neither an export column nor a band")

    band_from = {b.source_attribute: b.target_attribute for b in m.bands}

    def keyed_on(attribute: str, keys: set[str], what: str) -> str:
        """A table keyed by a band's labels but naming the band's raw column means the band: say so and use it."""
        band = band_from.get(attribute)
        if band and keys and keys == labels_of.get(band):
            ck.notes.append(f"{what}: keys are the {band} labels, so it is keyed on {band} (not raw {attribute})")
            return band
        return attribute

    def keys_match(attribute: str, keys: set[str], what: str) -> None:
        if attribute in labels_of and keys != labels_of[attribute]:
            ck.errors.append(f"{what}: keys {sorted(keys)} do not match the {attribute} labels "
                             f"{sorted(labels_of[attribute])}")

    # base rate: code copies the grid
    br = m.base_rate
    if len(br.value_columns) == 1 and br.value_columns[0].key is None and br.column_attribute:
        # one value column has nothing to key on: a column_attribute here is the column's heading, not a dimension
        br = br.model_copy(update={"column_attribute": None})
    attr(br.row_attribute, "base_rate row_attribute")
    attr(br.column_attribute, "base_rate column_attribute")
    attr(br.exposure_attribute, "base_rate exposure_attribute")
    rows, row_keys = [], set()
    for col in br.value_columns:
        vals = ck.table_values(br.table, br.header_rows, br.row_key_column, col.column, "base_rate")
        row_keys |= set(vals)
        for key, rate in vals.items():
            ks = [key] if not br.column_attribute else [key, col.key or ""]
            rows.append({"keys": ks, "rate": rate, "cell": f"{br.table} row {key!r} column {col.column}"})
    row_attr = keyed_on(br.row_attribute, row_keys, "base_rate rows")
    keys_match(row_attr, row_keys, "base_rate rows")
    col_attr = br.column_attribute
    if col_attr:
        col_keys = {c.key for c in br.value_columns}
        if None not in col_keys:
            col_attr = keyed_on(col_attr, col_keys, "base_rate columns")
        if None in col_keys:
            ck.errors.append("base_rate: every value column needs its key when column_attribute is set")
        else:
            keys_match(col_attr, col_keys, "base_rate columns")
            for c in br.value_columns:  # the column's key must be printed in its header
                head = " ".join(ck.layout.tables.get(br.table, [[]])[0][c.column:c.column + 1])
                if _squash(c.key) not in _squash(head):
                    ck.errors.append(f"base_rate: column {c.column} header {head!r} does not show {c.key!r}")
    per_units = None
    if br.exposure_attribute:
        if br.per_units is None:
            ck.errors.append("base_rate: exposure_attribute given without per_units")
        else:
            pu = ck.number(br.per_units, "base_rate per_units")
            per_units = str(pu) if pu is not None else None
    page = lambda ref: int(ref.split(".")[0][1:])

    factors = []
    for f in m.factors:
        attr(f.attribute, f"factor {f.name}")
        vals = ck.table_values(f.table, f.header_rows, f.key_column, f.value_column, f"factor {f.name}")
        fa = keyed_on(f.attribute, set(vals), f"factor {f.name}")
        keys_match(fa, set(vals), f"factor {f.name}")
        factors.append({"name": f.name, "attribute": fa, "values": vals, "page": page(norm_ref(f.table))})

    discounts = []
    for d in m.discounts:
        attr(d.attribute, f"discount {d.code}")
        pct = ck.number(d.percent, f"discount {d.code} percent")
        cond = ck.at(d.condition_ref, f"discount {d.code} condition")
        if cond is not None and _squash(d.value) not in _squash(cond):
            ck.errors.append(f"discount {d.code}: qualifying value {d.value!r} is not at {d.condition_ref}")
        if pct is not None:
            if not 0 < pct < 100:
                ck.errors.append(f"discount {d.code}: {pct}% is not a discount")
            discounts.append({"code": d.code, "pct": str((pct / 100).normalize()), "attribute": d.attribute,
                              "value": d.value, "page": page(d.percent.ref),
                              "quote": (ck.at(d.condition_ref, "") or "")[:120]})

    minimum = None
    if m.minimum_premium:
        amt = ck.number(m.minimum_premium, "minimum_premium")
        if amt is not None:
            minimum = {"amount": str(amt), "page": page(m.minimum_premium.ref),
                       "quote": layout.text(m.minimum_premium.ref)[:120]}

    unit, rtext = None, ck.at(m.rounding.ref, "rounding")
    if rtext is not None:
        try:
            unit = _num(m.rounding.unit)
        except InvalidOperation:
            ck.errors.append(f"rounding: {m.rounding.unit!r} is not a number")
        words = {u for w, u in ROUNDING_WORDS.items() if w in rtext.lower()}
        if unit is not None and unit.normalize() not in numbers_in(rtext) and unit not in words:
            ck.errors.append(f"rounding: unit {m.rounding.unit} is not what {m.rounding.ref} says ({rtext.strip()!r})")

    events = []
    for e in m.legitimate_events:
        attr(e.attribute, f"event {e.code}")
        lo, hi = ck.number(e.factor_min, f"event {e.code} min"), ck.number(e.factor_max, f"event {e.code} max")
        if lo is not None and hi is not None:
            if lo > hi:
                ck.errors.append(f"event {e.code}: min {lo} is above max {hi}")
            events.append({"code": e.code, "factor_min": str(lo), "factor_max": str(hi), "attribute": e.attribute,
                           "value": e.value, "page": page(e.factor_min.ref)})

    # coverage: every table is accounted for, so a forgotten factor table cannot pass silently
    used = {norm_ref(br.table)} | {norm_ref(f.table) for f in m.factors}
    used |= {norm_ref(it.ref).split(".r")[0] for b in m.bands for it in b.items if ".T" in norm_ref(it.ref)}
    used |= {norm_ref(r).split(".r")[0] for d in m.discounts for r in (d.percent.ref, d.condition_ref)
             if ".T" in norm_ref(r)}
    used |= {norm_ref(str(t.get("table", ""))) for t in m.ignored_tables}
    for t, grid in layout.tables.items():
        if t not in used:
            ck.errors.append(f"table {t} (columns: {' | '.join(grid[0]) if grid else ''}) is not in the map: is it a "
                             f"factor, band or discount table? If it does not affect the premium, list it in "
                             f"ignored_tables with a reason")

    examples = []
    for i, w in enumerate(ex.worked_examples if ex else [], start=1):
        p = ck.number(w.premium, f"worked example {i} premium")
        for col in w.attributes:
            if col not in export_columns:
                ck.errors.append(f"worked example {i}: {col!r} is not an export column")
        if p is not None:
            examples.append({"attributes": w.attributes, "premium": str(p), "page": page(w.premium.ref)})

    if ck.errors:
        return None, ck.errors, ck.notes
    try:
        x = Extraction.model_validate({
            "product_id": meta["product_id"], "jurisdiction": meta["jurisdiction"], "version": version,
            "effective_from": eff_from.isoformat(), "effective_to": eff_to.isoformat() if eff_to else None,
            "currency": meta["currency"], "bands": bands,
            "base_rate": {"dimensions": [row_attr] + ([col_attr] if col_attr else []),
                          "exposure_attribute": br.exposure_attribute, "per_units": per_units,
                          "page": page(norm_ref(br.table)), "rows": rows},
            "factors": factors, "discounts": discounts, "minimum_premium": minimum,
            "rounding_unit": str(unit), "rounding_page": page(m.rounding.ref),
            "legitimate_events": events, "worked_examples": examples,
        })
    except ValidationError as exc:
        return None, [f"extraction: {exc}"], ck.notes
    return x, [], ck.notes


# --------------------------------------------------------------------------- the pipeline


@dataclass
class StageLog:
    stage: str
    provider: str | None
    model: str | None
    seconds: float
    tokens: int
    errors: list[str] = field(default_factory=list)


@dataclass
class ReaderResult:
    document: str
    pages: int
    reply: LLMReply | None  # the last model reply (provider and model shown in the app)
    extraction: Extraction | None
    rule_version: RuleVersion | None
    errors: list[str]
    examples: list[ExampleCheck]
    accuracy: Accuracy | None
    stages: list[StageLog] = field(default_factory=list)
    repaired: bool = False
    notes: list[str] = field(default_factory=list)  # corrections code made, for the reviewer

    @property
    def seconds(self) -> float:
        return sum(s.seconds for s in self.stages)


def _clean(v):
    """An object whose every value is null means 'absent': make it null. Numbers stay as their text."""
    if isinstance(v, dict):
        v = {k: _clean(x) for k, x in v.items()}
        if v and all(x is None for x in v.values()):
            return None
        if set(v) <= {"value", "printed", "ref"} and (v.get("value", v.get("printed")) is None):
            return None  # a citation with no value: nothing was cited
        return v
    if isinstance(v, list):
        return [_clean(x) for x in v]
    return v


def _drop_category_bands(raw: dict) -> dict:
    """A 'band' with no numeric bounds is a list of category codes (score A-D), not a range: leave it out.
    If a table really needed it, the key checks still fail, so nothing wrong can pass this way."""
    bands = raw.get("bands")
    if isinstance(bands, list):
        def numeric(it):
            return isinstance(it, dict) and all(isinstance(it.get(k), str) and _NUM.fullmatch(it[k].replace(",", ""))
                                                for k in ("lower", "upper"))
        raw = {**raw, "bands": [b for b in bands if isinstance(b, dict) and any(numeric(i) for i in b.get("items", []))]}
        raw["bands"] = [{**b, "items": [i for i in b["items"] if numeric(i)]} for b in raw["bands"]]
    return raw


def _plain(err: dict) -> str:
    where = ".".join(str(p) for p in err["loc"])
    hint = {"missing": "is required", "string_type": "must be text (a number in quotes, as printed)",
            "dict_type": "must be an object like {\"value\": ..., \"ref\": ...}",
            "int_type": "must be a whole number"}.get(err["type"], err["msg"])
    return f"{where} {hint}"


def _ask(llm: LLM, system: str, prompt: str, purpose: str, schema, log: list[StageLog], stage: str,
         prefer: str | None = None):
    try:
        raw, reply = (llm.complete_json(system, prompt, purpose=purpose, prefer=prefer) if prefer
                      else llm.complete_json(system, prompt, purpose=purpose))
    except LLMError as exc:  # both providers failed this stage: report it, do not crash the read
        log.append(StageLog(stage, None, None, 0.0, 0, [f"no model answered: {str(exc)[:300]}"]))
        return None, {}, None
    raw = _clean(raw) if isinstance(raw, dict) else raw
    if schema is RulesMap and isinstance(raw, dict):
        raw = _drop_category_bands(raw)
    entry = StageLog(stage, reply.provider, reply.model, reply.seconds,
                     (reply.prompt_tokens or 0) + (reply.completion_tokens or 0))
    log.append(entry)
    if schema is None:
        return raw if isinstance(raw, dict) else {}, raw, reply
    try:
        return schema.model_validate(raw), raw, reply
    except ValidationError as exc:
        entry.errors = [_plain(e) for e in exc.errors()][:12]
        return None, raw, reply


def _merge(schema, previous, patch: dict, entry: StageLog):
    """Apply a repair patch to the previous answer (top-level fields replace, the rest is kept) and validate."""
    merged = {**(previous if isinstance(previous, dict) else {}), **(_clean(patch or {}) or {})}
    if schema is RulesMap:
        merged = _drop_category_bands(merged)
    try:
        return schema.model_validate(merged)
    except ValidationError as exc:
        entry.errors = [_plain(e) for e in exc.errors()][:12]
        return None


def _example_errors(examples: list[ExampleCheck], rv: RuleVersion) -> list[str]:
    out = []
    for e in examples:
        if e.ok:
            continue
        trace = ""
        try:
            _, t = price(rv.rule_version_id, rv.steps, e.attributes)
            trace = "; ".join(f"{s.rule_ref}: {s.value_after}" for s in t if s.value_after is not None)
        except (PriceError, ValueError) as exc:
            trace = str(exc)
        out.append(f"worked example on page {e.page}: document says {e.printed}, engine with this map gives "
                   f"{e.computed} (steps: {trace[:400]})")
    return out


def read_source(path: str | Path, export_columns: list[str], llm: LLM, reference: list[RuleVersion] | None = None,
                tolerance: str = "1", repair: bool = True) -> ReaderResult:
    path = Path(path)
    layout = addressed(read_pdf(path))
    doc = render(layout)
    cols = f"Export columns: {', '.join(export_columns)}"
    stages: list[StageLog] = []
    notes: list[str] = []

    rules_prompt = f"{cols}\n\n{doc}\n\nReturn one JSON object with exactly this shape:\n{RULES_SHAPE}"

    def attempt(m, ex, m_errors):
        """Build, validate and price one candidate. Returns (x, rv, checks, errors, notes)."""
        if m is None:
            return None, None, [], m_errors or ["rules map missing"], []
        x, errs, found = build_extraction(m, ex, layout, export_columns)
        if x is None:
            return None, None, [], errs, found
        ref = _reference(reference, x)
        try:
            rv = to_rule_version(x, path.name, str(ref.tolerance) if ref else tolerance)
        except ValidationError as exc:
            return x, None, [], [f"rule schema: {exc}"], found
        checks = check_worked_examples(rv, x)
        errs = _example_errors(checks, rv)
        if not checks:
            errs.append("no worked example found to self-check against")
        return x, rv, checks, errs, found

    def better(a, b):  # a usable rule version first, then fewer problems
        return min((a, b), key=lambda t: (t[1] is None, len(t[3])))

    # Two independent readers map the rules (each provider first in turn); the examples are read once.
    providers = list(getattr(llm, "available", [])) or [None]
    ex, ex_raw, reply_ex = _ask(llm, EXAMPLES_SYSTEM, f"{cols}\n\n{doc}", f"source_reader:examples:{path.name}",
                                ExamplesMap, stages, "worked examples")
    ex_stage = stages[-1]
    best, best_raw, best_stage, reply = None, {}, None, reply_ex
    for name in providers[:2]:
        m, raw, r = _ask(llm, RULES_SYSTEM, rules_prompt, f"source_reader:map:{path.name}", RulesMap, stages,
                         f"rules map ({name or 'model'})", prefer=name)
        cand = attempt(m, ex, stages[-1].errors)
        if best is None or better(cand, best) is cand:
            best, best_raw, best_stage, reply = cand, raw, stages[-1], r or reply
    x, rv, checks, errors, notes = best
    if ex is None and ex_stage.errors:
        errors = errors + [f"worked examples format: {e}" for e in ex_stage.errors]

    repaired = False
    if errors and repair:
        repaired = True
        fix = ("Checking your answer against the document found these problems:\n- " + "\n- ".join(errors)
               + "\n\nReturn a JSON object with ONLY the top-level fields you change, each one complete (for example "
               "the whole \"factors\" list). Fields you leave out are kept as they were.")
        # the repair goes to the other model first: a second reader is likelier to see what the first missed
        other = lambda st: next((n for n in providers if n and n != st.provider), None)
        patch, _, r = _ask(llm, RULES_SYSTEM, f"{rules_prompt}\n\nYour previous answer:\n{json.dumps(best_raw)}\n\n{fix}",
                           f"source_reader:repair:{path.name}", None, stages, "repair: rules map",
                           prefer=other(best_stage))
        reply = r or reply
        m2 = _merge(RulesMap, best_raw, patch, stages[-1])
        ex2 = ex
        if not checks or not all(c.ok for c in checks):  # the examples were never confirmed by the engine
            patch_ex, _, r = _ask(llm, EXAMPLES_SYSTEM, f"{cols}\n\n{doc}\n\nYour previous answer:\n"
                                  f"{json.dumps(ex_raw)}\n\n{fix}", f"source_reader:repair_examples:{path.name}",
                                  None, stages, "repair: worked examples", prefer=other(ex_stage))
            reply = r or reply
            ex2 = _merge(ExamplesMap, ex_raw, patch_ex, stages[-1])
        if m2 is not None or ex2 is not ex:
            m_best = m2 if m2 is not None else (RulesMap.model_validate(best_raw) if _valid(RulesMap, best_raw)
                                                else None)
            second = attempt(m_best, ex2 or ex, stages[-1].errors)
            x, rv, checks, errors, notes = better(second, (x, rv, checks, errors, notes))
    acc = None
    if rv is not None:
        ref = _reference(reference, x)
        acc = compare(rv, ref) if ref else None
    return ReaderResult(path.name, layout.pages, reply, x, rv, errors, checks, acc, stages, repaired, list(notes))


def _valid(schema, raw) -> bool:
    try:
        schema.model_validate(raw)
        return True
    except ValidationError:
        return False


def _reference(reference: list[RuleVersion] | None, x: Extraction) -> RuleVersion | None:
    if not reference:
        return None
    return next((v for v in reference if v.product_id == x.product_id and v.jurisdiction == x.jurisdiction
                 and v.version == x.version), None)
