"""Evidence Record: an append-only, hash-chained log with Ed25519 signatures.

Every result, rule sign-off and case action is written to `evidence_log`. Each record stores
  payload_hash  SHA-256 of the thing it vouches for (e.g. the stored result row)
  prev_hash     the previous record's hash
  record_hash   SHA-256 over (seq, time, kind, ref, payload_hash, prev_hash)
so changing any past record, or the row it vouches for, breaks the chain at that exact place.

Approvals, sign-offs, dismissals, case closures and run attestation reports are also signed with
Ed25519. Each person (and RateAttest itself) has a key pair; the public key is written into the chain
the first time it is used, so an auditor can check signatures without trusting the operator.

verify_evidence() re-derives everything from the database and reports every problem it finds.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

GENESIS = "0" * 64
SYSTEM_SIGNER = "rateattest"
RESULT_COLUMNS = ("result", "reason_code", "premium_charged", "expected_premium", "difference")
SIGNED_CASE_ACTIONS = {"approve_remediation", "dismiss", "close", "confirm_cause"}

EVIDENCE_SCHEMA = """
CREATE TABLE IF NOT EXISTS evidence_log (
    seq          INTEGER PRIMARY KEY,
    at           TEXT NOT NULL,
    kind         TEXT NOT NULL,      -- key | run | result | rule_sign_off | case_event | report
    ref          TEXT NOT NULL,      -- what it vouches for, e.g. 'R-1/A-T0000001'
    payload_json TEXT,               -- inline payload (reports, keys); NULL when the row lives elsewhere
    payload_hash TEXT NOT NULL,
    prev_hash    TEXT NOT NULL,
    record_hash  TEXT NOT NULL,
    signer       TEXT,
    signature    TEXT,
    UNIQUE (kind, ref)
);
CREATE TRIGGER IF NOT EXISTS evidence_no_update BEFORE UPDATE ON evidence_log
BEGIN SELECT RAISE(ABORT, 'evidence is append-only'); END;
CREATE TRIGGER IF NOT EXISTS evidence_no_delete BEFORE DELETE ON evidence_log
BEGIN SELECT RAISE(ABORT, 'evidence is append-only'); END;
"""


def sha256(text: str | bytes) -> str:
    return hashlib.sha256(text.encode() if isinstance(text, str) else text).hexdigest()


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def _record_hash(seq: int, at: str, kind: str, ref: str, payload_hash: str, prev_hash: str) -> str:
    return sha256(f"{seq}|{at}|{kind}|{ref}|{payload_hash}|{prev_hash}")


# --------------------------------------------------------------------------- keys


class KeyStore:
    """One Ed25519 key per signer, kept as PEM files outside git (default ./keys)."""

    def __init__(self, directory: str | Path | None = None):
        self.dir = Path(directory or os.environ.get("RATEATTEST_KEYS", "keys"))

    def _path(self, signer: str) -> Path:
        return self.dir / f"{re.sub(r'[^A-Za-z0-9_.-]', '_', signer)}.pem"

    def private_key(self, signer: str) -> Ed25519PrivateKey:
        path = self._path(signer)
        if path.exists():
            return serialization.load_pem_private_key(path.read_bytes(), password=None)
        self.dir.mkdir(parents=True, exist_ok=True)
        key = Ed25519PrivateKey.generate()
        path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                           serialization.NoEncryption()))
        path.chmod(0o600)
        return key


def _public_hex(key: Ed25519PrivateKey) -> str:
    return key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()


# --------------------------------------------------------------------------- the log


class EvidenceLog:
    def __init__(self, conn: sqlite3.Connection, keys: KeyStore | None = None):
        self.conn = conn
        self.keys = keys or KeyStore()
        conn.executescript(EVIDENCE_SCHEMA)
        conn.commit()

    def _last(self) -> tuple[int, str]:
        r = self.conn.execute("SELECT seq, record_hash FROM evidence_log ORDER BY seq DESC LIMIT 1").fetchone()
        return (r[0], r[1]) if r else (0, GENESIS)

    def has(self, kind: str, ref: str) -> bool:
        return self.conn.execute("SELECT 1 FROM evidence_log WHERE kind = ? AND ref = ?", (kind, ref)).fetchone() is not None

    def _ensure_key(self, signer: str) -> Ed25519PrivateKey:
        key = self.keys.private_key(signer)
        pub = _public_hex(key)
        if not self.has("key", signer):
            self._append_raw("key", signer, canonical({"signer": signer, "ed25519_public_key": pub}), None)
        return key

    def _append_raw(self, kind: str, ref: str, payload_json: str | None, payload_hash: str | None,
                    signer: str | None = None) -> int:
        key = self._ensure_key(signer) if signer else None  # may append the signer's public key first
        seq, prev = self._last()
        seq += 1
        at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        phash = payload_hash or sha256(payload_json)
        rhash = _record_hash(seq, at, kind, ref, phash, prev)
        signature = key.sign(rhash.encode()).hex() if key else None
        self.conn.execute(
            "INSERT INTO evidence_log (seq, at, kind, ref, payload_json, payload_hash, prev_hash, record_hash, "
            "signer, signature) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (seq, at, kind, ref, payload_json, phash, prev, rhash, signer, signature))
        return seq

    def append_report(self, ref: str, report: dict, signer: str) -> int:
        with self.conn:
            return self._append_raw("report", ref, canonical(report), None, signer)

    # ---- sync: vouch for everything in the database that the log doesn't cover yet ----

    def sync(self) -> int:
        added = 0
        with self.conn:
            for r in self.conn.execute("SELECT * FROM runs ORDER BY started_at, run_id").fetchall():
                if not self.has("run", r["run_id"]):
                    self._append_raw("run", r["run_id"], None, sha256(canonical(dict(r))))
                    added += 1
            existing = {row[0] for row in self.conn.execute("SELECT ref FROM evidence_log WHERE kind = 'result'")}
            for r in self.conn.execute(
                    "SELECT r.run_id, r.transaction_id, r.content_json, t.content_zlib FROM results r "
                    "LEFT JOIN calc_traces t USING (run_id, transaction_id) ORDER BY r.run_id, r.transaction_id"
            ).fetchall():
                ref = f"{r['run_id']}/{r['transaction_id']}"
                if ref not in existing:
                    self._append_raw("result", ref, None, _result_hash(r["content_json"], r["content_zlib"]))
                    added += 1
            for r in self.conn.execute("SELECT * FROM rule_versions WHERE status != 'draft' ORDER BY rule_version_id").fetchall():
                ref = f"{r['rule_version_id']}@{r['content_hash'][:16]}"
                if not self.has("rule_sign_off", ref):
                    signer = json.loads(r["content_json"]).get("sign_off", {}).get("signed_off_by")
                    self._append_raw("rule_sign_off", ref, None, r["content_hash"], signer)
                    added += 1
            if _table_exists(self.conn, "case_events"):
                for r in self.conn.execute("SELECT * FROM case_events ORDER BY case_id, seq").fetchall():
                    ref = f"{r['case_id']}#{r['seq']}"
                    if not self.has("case_event", ref):
                        signer = r["actor"] if r["action"] in SIGNED_CASE_ACTIONS else None
                        self._append_raw("case_event", ref, None, sha256(canonical(dict(r))), signer)
                        added += 1
        return added


def _result_hash(content_json: str, trace_zlib: bytes | None) -> str:
    return sha256(content_json + "|" + (sha256(trace_zlib) if trace_zlib else "no-trace"))


def _table_exists(conn, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


# --------------------------------------------------------------------------- verification


@dataclass
class EvidenceProblem:
    seq: int | None
    kind: str
    ref: str
    problem: str

    def __str__(self) -> str:
        where = f"record {self.seq}" if self.seq is not None else "database"
        return f"{where} [{self.kind} {self.ref}]: {self.problem}"


def verify_evidence(conn: sqlite3.Connection) -> tuple[int, list[EvidenceProblem]]:
    """Check the whole chain, every signature, and that each vouched-for row is unchanged."""
    problems: list[EvidenceProblem] = []
    rows = conn.execute("SELECT * FROM evidence_log ORDER BY seq").fetchall()
    prev, keys = GENESIS, {}

    # what the database holds now
    runs = {r["run_id"]: sha256(canonical(dict(r))) for r in conn.execute("SELECT * FROM runs")}
    results = {f"{r['run_id']}/{r['transaction_id']}": _result_hash(r["content_json"], r["content_zlib"])
               for r in conn.execute("SELECT r.run_id, r.transaction_id, r.content_json, t.content_zlib FROM results r "
                                     "LEFT JOIN calc_traces t USING (run_id, transaction_id)")}
    rules = {f"{r['rule_version_id']}@{r['content_hash'][:16]}": (r["content_hash"], r["content_json"])
             for r in conn.execute("SELECT * FROM rule_versions")}
    events = ({f"{r['case_id']}#{r['seq']}": sha256(canonical(dict(r))) for r in conn.execute("SELECT * FROM case_events")}
              if _table_exists(conn, "case_events") else {})
    seen_results = set()

    for i, r in enumerate(rows, start=1):
        p = lambda msg: problems.append(EvidenceProblem(r["seq"], r["kind"], r["ref"], msg))
        if r["seq"] != i:
            p(f"sequence gap: expected {i}")
        if r["prev_hash"] != prev:
            p("chain broken: prev_hash does not match the previous record")
        if r["payload_json"] is not None and sha256(r["payload_json"]) != r["payload_hash"]:
            p("inline payload changed")
        if _record_hash(r["seq"], r["at"], r["kind"], r["ref"], r["payload_hash"], r["prev_hash"]) != r["record_hash"]:
            p("record changed: its hash does not match its contents")
        if r["kind"] == "key":
            keys[r["ref"]] = Ed25519PublicKey.from_public_bytes(bytes.fromhex(json.loads(r["payload_json"])["ed25519_public_key"]))
        if r["signer"]:
            if r["signer"] not in keys:
                p(f"signed by {r['signer']} but no public key was registered earlier in the chain")
            else:
                try:
                    keys[r["signer"]].verify(bytes.fromhex(r["signature"] or ""), r["record_hash"].encode())
                except (InvalidSignature, ValueError):
                    p(f"signature by {r['signer']} is not valid")
        kind, ref = r["kind"], r["ref"]
        if kind == "run" and runs.get(ref) != r["payload_hash"]:
            p("stored run record differs from the evidence" if ref in runs else "run record missing")
        elif kind == "result":
            seen_results.add(ref)
            if results.get(ref) != r["payload_hash"]:
                p("stored result or calculation trace differs from the evidence" if ref in results
                  else "result row missing")
        elif kind == "rule_sign_off":
            if ref not in rules or rules[ref][0] != r["payload_hash"] or sha256(rules[ref][1]) != rules[ref][0]:
                p("signed-off rule version differs from the evidence")
        elif kind == "case_event" and events.get(ref) != r["payload_hash"]:
            p("stored case event differs from the evidence" if ref in events else "case event missing")
        prev = r["record_hash"]

    flagged = {p.ref for p in problems if p.kind == "result"}  # one problem per result is enough
    # The summary columns of each result (what reports and screens read) must say what the vouched-for JSON says.
    for r in conn.execute("SELECT run_id, transaction_id, result, reason_code, premium_charged, expected_premium, "
                          "difference, content_json FROM results"):
        j = json.loads(r["content_json"])
        bad = [k for k in RESULT_COLUMNS if str(j.get(k)) != str(r[k])]
        if bad and f"{r['run_id']}/{r['transaction_id']}" not in flagged:
            problems.append(EvidenceProblem(None, "result", f"{r['run_id']}/{r['transaction_id']}",
                                            f"stored {', '.join(bad)} differs from the vouched-for result"))
    for ref in sorted(set(results) - seen_results):
        problems.append(EvidenceProblem(None, "result", ref, "result not covered by the evidence log"))
    return len(rows), problems


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Verify the RateAttest evidence chain and signatures")
    ap.add_argument("--db", default="data/rateattest.sqlite")
    args = ap.parse_args()
    conn = sqlite3.connect(args.db)
    conn.row_factory = sqlite3.Row
    n, problems = verify_evidence(conn)
    if problems:
        print(f"FAILED: {len(problems)} problem(s) in {n} records")
        for pr in problems[:100]:
            print(" ", pr)
        raise SystemExit(1)
    print(f"OK: {n} records, chain intact, all signatures valid, every stored row matches its evidence")


if __name__ == "__main__":
    main()
