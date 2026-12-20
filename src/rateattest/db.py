"""SQLite storage.

One file, no server, easy to ship with the demo. Money is stored as TEXT (the exact Decimal string),
never as REAL, so nothing is rounded by the database.

Tables in Step 1: rule_versions, transactions, runs, calc_traces, results.
Cases, approvals and the evidence chain are added in Steps 6 and 7.
"""

from __future__ import annotations

import sqlite3
import zlib
from pathlib import Path

from rateattest.schemas import (
    CalculationTrace,
    ClassificationResult,
    RuleVersion,
    Run,
    Transaction,
)

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS rule_versions (
    rule_version_id TEXT PRIMARY KEY,
    product_id      TEXT NOT NULL,
    jurisdiction    TEXT NOT NULL,
    version         INTEGER NOT NULL CHECK (version >= 1),
    effective_from  TEXT NOT NULL,              -- ISO date, inclusive
    effective_to    TEXT,                       -- ISO date, exclusive; NULL = open-ended
    status          TEXT NOT NULL CHECK (status IN ('draft', 'signed_off', 'retired')),
    content_json    TEXT NOT NULL,
    content_hash    TEXT NOT NULL,
    UNIQUE (product_id, jurisdiction, version)
);

-- A signed-off rule is never edited. A change means a new version and a new sign-off.
-- The only change allowed is retiring it.
CREATE TRIGGER IF NOT EXISTS rule_versions_signed_off_frozen
BEFORE UPDATE ON rule_versions
WHEN OLD.status = 'signed_off'
     AND NOT (NEW.status = 'retired'
              AND NEW.content_json = OLD.content_json
              AND NEW.content_hash = OLD.content_hash)
BEGIN
    SELECT RAISE(ABORT, 'signed-off rule versions cannot be edited; create a new version');
END;

CREATE TABLE IF NOT EXISTS transactions (
    transaction_id  TEXT PRIMARY KEY,
    policy_id       TEXT NOT NULL,
    product_id      TEXT NOT NULL,
    jurisdiction    TEXT NOT NULL,
    txn_type        TEXT NOT NULL,
    txn_date     TEXT NOT NULL,
    premium_charged TEXT NOT NULL,              -- exact decimal string
    source_file     TEXT NOT NULL,
    source_row      INTEGER NOT NULL,
    content_json    TEXT NOT NULL,
    row_hash        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_txn_policy ON transactions (policy_id);
CREATE INDEX IF NOT EXISTS idx_txn_product_date ON transactions (product_id, jurisdiction, txn_date);

CREATE TABLE IF NOT EXISTS runs (
    run_id          TEXT PRIMARY KEY,
    started_at      TEXT NOT NULL,
    engine_version  TEXT NOT NULL,
    rulebook_hash   TEXT NOT NULL,
    input_file_hash TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS calc_traces (
    run_id          TEXT NOT NULL REFERENCES runs (run_id),
    transaction_id  TEXT NOT NULL REFERENCES transactions (transaction_id),
    rule_version_id TEXT NOT NULL REFERENCES rule_versions (rule_version_id),
    expected_premium TEXT NOT NULL,
    content_zlib    BLOB NOT NULL,              -- zlib-compressed canonical JSON (traces are ~10x smaller)
    PRIMARY KEY (run_id, transaction_id)
);

CREATE TABLE IF NOT EXISTS results (
    run_id          TEXT NOT NULL REFERENCES runs (run_id),
    transaction_id  TEXT NOT NULL REFERENCES transactions (transaction_id),
    result          TEXT NOT NULL CHECK (result IN ('Verified', 'Discrepancy', 'Unable to Verify')),
    reason_code     TEXT NOT NULL,
    premium_charged TEXT NOT NULL,
    expected_premium TEXT,
    difference      TEXT,
    content_json    TEXT NOT NULL,
    PRIMARY KEY (run_id, transaction_id)       -- exactly one result per transaction per run
);
"""


def connect(path: str | Path = ":memory:") -> sqlite3.Connection:
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()


# --- rule versions ---------------------------------------------------------- #


def save_rule_version(conn: sqlite3.Connection, rv: RuleVersion) -> None:
    conn.execute(
        """INSERT INTO rule_versions
           (rule_version_id, product_id, jurisdiction, version, effective_from, effective_to,
            status, content_json, content_hash)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            rv.rule_version_id,
            rv.product_id,
            rv.jurisdiction,
            rv.version,
            rv.effective_from.isoformat(),
            rv.effective_to.isoformat() if rv.effective_to else None,
            rv.status.value,
            rv.canonical_json(),
            rv.content_hash(),
        ),
    )
    conn.commit()


def load_rule_versions(conn: sqlite3.Connection, product_id: str | None = None) -> list[RuleVersion]:
    sql = "SELECT content_json, content_hash FROM rule_versions"
    args: tuple = ()
    if product_id is not None:
        sql += " WHERE product_id = ?"
        args = (product_id,)
    sql += " ORDER BY product_id, jurisdiction, version"
    out = []
    for row in conn.execute(sql, args):
        rv = RuleVersion.model_validate_json(row["content_json"])
        if rv.content_hash() != row["content_hash"]:
            raise ValueError(f"rule version {rv.rule_version_id} does not match its stored hash")
        out.append(rv)
    return out


# --- transactions ----------------------------------------------------------- #


def save_transactions(conn: sqlite3.Connection, txns: list[Transaction]) -> None:
    conn.executemany(
        """INSERT INTO transactions
           (transaction_id, policy_id, product_id, jurisdiction, txn_type, txn_date,
            premium_charged, source_file, source_row, content_json, row_hash)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [
            (
                t.transaction_id,
                t.policy_id,
                t.product_id,
                t.jurisdiction,
                t.txn_type.value,
                t.txn_date.isoformat(),
                str(t.premium_charged),
                t.source_file,
                t.source_row,
                t.canonical_json(),
                t.row_hash(),
            )
            for t in txns
        ],
    )
    conn.commit()


def load_transactions(conn: sqlite3.Connection, product_id: str | None = None) -> list[Transaction]:
    sql = "SELECT content_json FROM transactions"
    args: tuple = ()
    if product_id is not None:
        sql += " WHERE product_id = ?"
        args = (product_id,)
    sql += " ORDER BY txn_date, transaction_id"
    return [Transaction.model_validate_json(r["content_json"]) for r in conn.execute(sql, args)]


# --- runs, traces, results -------------------------------------------------- #


def save_run(conn: sqlite3.Connection, run: Run) -> None:
    conn.execute(
        "INSERT INTO runs (run_id, started_at, engine_version, rulebook_hash, input_file_hash) VALUES (?, ?, ?, ?, ?)",
        (run.run_id, run.started_at.isoformat(), run.engine_version, run.rulebook_hash, run.input_file_hash),
    )
    conn.commit()


def save_trace(conn: sqlite3.Connection, run_id: str, trace: CalculationTrace) -> None:
    conn.execute(
        """INSERT INTO calc_traces (run_id, transaction_id, rule_version_id, expected_premium, content_zlib)
           VALUES (?, ?, ?, ?, ?)""",
        (run_id, trace.transaction_id, trace.rule_version_id, str(trace.expected_premium), _pack(trace)),
    )
    conn.commit()


def _pack(trace: CalculationTrace) -> bytes:
    return zlib.compress(trace.canonical_json().encode("utf-8"), 6)


def load_trace(conn: sqlite3.Connection, run_id: str, transaction_id: str) -> CalculationTrace | None:
    row = conn.execute(
        "SELECT content_zlib FROM calc_traces WHERE run_id = ? AND transaction_id = ?", (run_id, transaction_id)
    ).fetchone()
    return None if row is None else CalculationTrace.model_validate_json(zlib.decompress(row["content_zlib"]))


def save_result(conn: sqlite3.Connection, res: ClassificationResult) -> None:
    conn.execute(
        """INSERT INTO results (run_id, transaction_id, result, reason_code, premium_charged,
                                expected_premium, difference, content_json)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            res.run_id,
            res.transaction_id,
            res.result.value,
            res.reason_code,
            str(res.premium_charged),
            None if res.expected_premium is None else str(res.expected_premium),
            None if res.difference is None else str(res.difference),
            res.canonical_json(),
        ),
    )
    conn.commit()


def load_results(conn: sqlite3.Connection, run_id: str) -> list[ClassificationResult]:
    rows = conn.execute(
        "SELECT content_json FROM results WHERE run_id = ? ORDER BY transaction_id", (run_id,)
    )
    return [ClassificationResult.model_validate_json(r["content_json"]) for r in rows]


# --- bulk writes and Rule Book sync (Step 4) -------------------------------- #


def save_run_outputs(
    conn: sqlite3.Connection, results: list[ClassificationResult], traces: list[tuple[str, CalculationTrace]]
) -> None:
    """Write a whole run's results and traces in one transaction."""
    with conn:
        conn.executemany(
            """INSERT INTO calc_traces (run_id, transaction_id, rule_version_id, expected_premium, content_zlib)
               VALUES (?, ?, ?, ?, ?)""",
            [(run_id, t.transaction_id, t.rule_version_id, str(t.expected_premium), _pack(t))
             for run_id, t in traces],
        )
        conn.executemany(
            """INSERT INTO results (run_id, transaction_id, result, reason_code, premium_charged,
                                    expected_premium, difference, content_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            [(r.run_id, r.transaction_id, r.result.value, r.reason_code, str(r.premium_charged),
              None if r.expected_premium is None else str(r.expected_premium),
              None if r.difference is None else str(r.difference), r.canonical_json())
             for r in results],
        )


def upsert_transactions(conn: sqlite3.Connection, txns: list[Transaction]) -> int:
    """Insert new transactions; an existing id must have the same row hash. Returns how many were new."""
    existing = {r["transaction_id"]: r["row_hash"] for r in conn.execute("SELECT transaction_id, row_hash FROM transactions")}
    new = []
    for t in txns:
        if t.transaction_id in existing:
            if existing[t.transaction_id] != t.row_hash():
                raise ValueError(f"transaction {t.transaction_id} changed since it was first loaded")
        else:
            new.append(t)
    if new:
        save_transactions(conn, new)
    return len(new)


def sync_rulebook(conn: sqlite3.Connection, versions: list[RuleVersion]) -> None:
    """Add rule versions from the Rule Book files that the database does not have yet.

    A version already in the database is kept as it is there (it may have been signed off).
    """
    have = {r["rule_version_id"] for r in conn.execute("SELECT rule_version_id FROM rule_versions")}
    for v in versions:
        if v.rule_version_id not in have:
            save_rule_version(conn, v)


def record_sign_off(conn: sqlite3.Connection, signed: RuleVersion) -> None:
    """Store a signed-off copy of a draft. The database trigger stops any later edit."""
    cur = conn.execute(
        "UPDATE rule_versions SET status = ?, content_json = ?, content_hash = ? "
        "WHERE rule_version_id = ? AND status = 'draft'",
        (signed.status.value, signed.canonical_json(), signed.content_hash(), signed.rule_version_id),
    )
    if cur.rowcount != 1:
        raise ValueError(f"{signed.rule_version_id} is not a draft in the database")
    conn.commit()
