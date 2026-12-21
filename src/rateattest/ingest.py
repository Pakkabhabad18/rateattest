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
