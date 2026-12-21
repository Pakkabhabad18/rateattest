"""Read an insurer's transaction export (CSV) into Transaction records.

Uses the csv module, not pandas, on purpose: pandas guesses column types and would turn
"1530.50" into a float. Here every value stays the exact string from the file.

Export format: the core columns below, plus any number of rating-attribute columns.
Every non-core column becomes an attribute; an empty cell becomes None (missing).
discounts_recorded is a "|"-separated list of discount codes.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path

from pydantic import ValidationError

from rateattest.schemas import Transaction

CORE_COLUMNS = (
    "transaction_id",
    "policy_id",
    "product_id",
    "jurisdiction",
    "txn_type",
    "txn_date",
    "term_start",
    "term_end",
    "channel",
    "discounts_recorded",
    "premium_charged",
)


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_export(path: str | Path) -> list[Transaction]:
    path = Path(path)
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in CORE_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path.name}: missing columns {missing}")
        attribute_columns = [c for c in reader.fieldnames if c not in CORE_COLUMNS]
        out = []
        for row_no, row in enumerate(reader, start=2):  # row 1 is the header
            discounts = (row["discounts_recorded"] or "").strip()
            try:
                out.append(
                    Transaction(
                        **{c: (row[c] or "").strip() for c in CORE_COLUMNS if c != "discounts_recorded"},
                        discounts_recorded=discounts.split("|") if discounts else [],
                        attributes={c: ((row[c] or "").strip() or None) for c in attribute_columns},
                        source_file=path.name,
                        source_row=row_no,
                    )
                )
            except ValidationError as exc:  # name the row and the field, so a person can fix the file
                first = exc.errors()[0]
                where = ".".join(str(x) for x in first["loc"])
                raise ValueError(f"{path.name} row {row_no}: {where}: {first['msg']}") from None
    return out


MAX_PROBLEMS = 200


def validate_export(path: str | Path, max_rows: int = 20_000) -> tuple[list[Transaction], list[dict], int]:
    """Read an uploaded export and report EVERY problem instead of stopping at the first.

    Returns (valid transactions, problems, rows read). Each problem names the row, the column and what is wrong.
    Nothing is guessed or filled in: an invalid row is reported and left out, and the caller decides whether
    to go on with the valid rows. Rows missing a rating detail are valid: they come out as Unable to Verify.
    """
    path = Path(path)
    problems: list[dict] = []
    out: list[Transaction] = []
    try:
        text = path.read_bytes().decode("utf-8-sig")
    except UnicodeDecodeError:
        return [], [{"row": "", "column": "", "problem": "the file is not UTF-8 text (is it an Excel file? save it as CSV)"}], 0
    reader = csv.DictReader(text.splitlines())
    header = [h.strip() for h in (reader.fieldnames or [])]
    if not header:
        return [], [{"row": 1, "column": "", "problem": "the file is empty"}], 0
    reader.fieldnames = header
    missing = [c for c in CORE_COLUMNS if c not in header]
    if missing:
        return [], [{"row": 1, "column": ", ".join(missing), "problem": "required column(s) missing"}], 0
    dupes = sorted({h for h in header if header.count(h) > 1})
    if dupes:
        return [], [{"row": 1, "column": ", ".join(dupes), "problem": "column name used twice"}], 0
    attribute_columns = [c for c in header if c not in CORE_COLUMNS]
    seen: set[str] = set()
    n = 0
    for row_no, row in enumerate(reader, start=2):
        n += 1
        if n > max_rows:
            problems.append({"row": row_no, "column": "", "problem": f"more than {max_rows:,} rows; the rest were not read"})
            break
        if None in row:  # more cells than header columns
            problems.append({"row": row_no, "column": "", "problem": "more cells than there are columns"})
            continue
        blanks = [c for c in CORE_COLUMNS if c != "discounts_recorded" and not (row.get(c) or "").strip()]
        if blanks:
            problems.append({"row": row_no, "column": ", ".join(blanks), "problem": "required value is empty"})
            continue
        tid = row["transaction_id"].strip()
        if tid in seen:
            problems.append({"row": row_no, "column": "transaction_id", "problem": f"duplicate transaction_id {tid}"})
            continue
        discounts = (row.get("discounts_recorded") or "").strip()
        try:
            t = Transaction(**{c: row[c].strip() for c in CORE_COLUMNS if c != "discounts_recorded"},
                            discounts_recorded=discounts.split("|") if discounts else [],
                            attributes={c: ((row[c] or "").strip() or None) for c in attribute_columns},
                            source_file=path.name, source_row=row_no)
        except ValidationError as exc:
            for e in exc.errors()[:3]:
                problems.append({"row": row_no, "column": ".".join(str(x) for x in e["loc"]), "problem": e["msg"]})
            continue
        seen.add(tid)
        out.append(t)
    return out, problems[:MAX_PROBLEMS], n
