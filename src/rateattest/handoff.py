"""Remediation hand-off: one case, packed as a file a remediation firm can work from and verify.

RateAttest finds the problem, everyone affected and what is owed. Paying customers at scale (tracing them,
letters, payment runs, complaints) is the work of remediation firms and in-house teams. The hand-off is the
step between: a zip that carries the case with its evidence, so the receiver can prove that nothing was
changed on the way and does not need access to RateAttest.

  README.txt                  what is in the pack and how to check it
  case.json                   the finding, the state, the full event log (who did what, when)
  affected_transactions.csv   every transaction in the case: charged, approved, difference, rule, evidence hash
  refund_worksheet.csv        per policy refund and interest (only once a worksheet exists; marked draft or approved)
  rule_versions.json          the signed-off rule versions that set the approved premiums, with their sources
  evidence.json               the evidence records for this case's events and the signers' public keys
  manifest.json               SHA-256 of every file above
  receipt.json                the evidence record that logs this export: Ed25519-signed over the manifest

verify_case_file() is what the receiver runs: it re-hashes every file, checks the manifest against the
receipt and the receipt's signature.
"""

from __future__ import annotations

import csv
import io
import json
import sqlite3
import zipfile
from datetime import UTC, datetime

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from rateattest.attestation import APPROVED_STATES
from rateattest.cases import CaseManager
from rateattest.evidence import EvidenceLog, _record_hash, sha256

TXN_COLUMNS = ["transaction_id", "policy_id", "txn_type", "txn_date", "premium_charged", "expected_premium",
               "difference", "result", "reason_code", "rule_version_id", "evidence_record_hash"]

README = """RateAttest case file: {case_id}
================================
{headline}
Affected: {segment}. Since {onset}. {policies} policies, {transactions} transactions.
Case state when exported: {state}. Refund worksheet: {worksheet}.
Exported by {exported_by} at {exported_at}.

How to check this pack has not been changed
-------------------------------------------
1. SHA-256 every file and compare with manifest.json.
2. SHA-256 of manifest.json (as stored) must equal receipt.json "payload_hash".
3. receipt.json "record_hash" = SHA-256 of "seq|at|kind|ref|payload_hash|prev_hash".
4. "signature" is Ed25519 by "signer" over record_hash; the public key is in receipt.json and is also
   registered in the insurer's RateAttest evidence chain, where the receipt sits at record "seq".
In Python: rateattest.handoff.verify_case_file(open("pack.zip","rb").read())

Every amount was computed by RateAttest's code from the signed-off rule versions included here.
No figure in this pack was produced by a language model.
"""


def _csv(rows: list[dict], columns: list[str]) -> str:
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def build_case_file(conn: sqlite3.Connection, case_id: str, exported_by: str) -> tuple[bytes, dict]:
    """Returns (zip bytes, receipt). The export itself is logged and signed in the evidence chain."""
    if not exported_by or not exported_by.strip():
        raise ValueError("a hand-off needs a named person")
    exported_by = exported_by.strip()
    cm = CaseManager(conn)
    case = cm.get(case_id)
    f = case.finding
    ids = f["transaction_ids"]

    ev_hash = {r["ref"]: r["record_hash"] for r in conn.execute(
        "SELECT ref, record_hash FROM evidence_log WHERE kind = 'result' AND ref LIKE ?", (f"{case.run_id}/%",))}
    rows = []
    for chunk in range(0, len(ids), 500):
        part = ids[chunk:chunk + 500]
        q = ("SELECT r.transaction_id, t.policy_id, t.txn_type, t.txn_date, r.premium_charged, r.expected_premium, "
             "r.difference, r.result, r.reason_code, json_extract(r.content_json, '$.rule_version_id') AS rule_version_id "
             f"FROM results r JOIN transactions t USING (transaction_id) WHERE r.run_id = ? AND r.transaction_id IN "
             f"({','.join('?' * len(part))})")
        for r in conn.execute(q, (case.run_id, *part)):
            d = dict(r)
            d["evidence_record_hash"] = ev_hash.get(f"{case.run_id}/{d['transaction_id']}", "")
            rows.append(d)
    rows.sort(key=lambda d: d["transaction_id"])

    used = sorted({r["rule_version_id"] for r in rows if r["rule_version_id"]})
    rules = [json.loads(r["content_json"]) | {"content_hash": r["content_hash"]} for r in conn.execute(
        f"SELECT content_json, content_hash FROM rule_versions WHERE rule_version_id IN ({','.join('?' * len(used))})",
        used)] if used else []

    events = cm.events(case_id)
    refs = [f"{case_id}#{e['seq']}" for e in events]
    records = [dict(r) for r in conn.execute(
        f"SELECT seq, at, kind, ref, payload_hash, prev_hash, record_hash, signer, signature FROM evidence_log "
        f"WHERE kind = 'case_event' AND ref IN ({','.join('?' * len(refs))}) ORDER BY seq", refs)] if refs else []
    signers = sorted({r["signer"] for r in records if r["signer"]} | {exported_by})
    log = EvidenceLog(conn)
    for s in signers:
        log._ensure_key(s)  # make sure every signer's public key is in the chain before we read them
    conn.commit()
    keys = {r["ref"]: json.loads(r["payload_json"])["ed25519_public_key"] for r in conn.execute(
        f"SELECT ref, payload_json FROM evidence_log WHERE kind = 'key' AND ref IN ({','.join('?' * len(signers))})",
        signers)}

    approved = case.state in APPROVED_STATES
    exported_at = datetime.now(UTC).isoformat(timespec="seconds")
    files: dict[str, str] = {
        "case.json": json.dumps({
            "case_id": case_id, "run_id": case.run_id, "product_id": case.product_id, "pattern": case.pattern,
            "state": case.state, "finding": {k: v for k, v in f.items() if k != "transaction_ids"},
            "worksheet_hash": case.worksheet_hash,
            "worksheet_summary": {k: v for k, v in case.worksheet.items() if k != "rows"} if case.worksheet else None,
            "events": events}, indent=2, default=str),
        "affected_transactions.csv": _csv(rows, TXN_COLUMNS),
        "rule_versions.json": json.dumps(rules, indent=2, default=str),
        "evidence.json": json.dumps({"case_event_records": records, "public_keys_ed25519": keys}, indent=2),
    }
    if case.worksheet:
        files["refund_worksheet.csv"] = _csv(
            [{**r, "status": "approved" if approved else "draft, not approved"} for r in case.worksheet["rows"]],
            ["policy_id", "refund", "interest", "total", "status", "calculation"])
    files["README.txt"] = README.format(
        case_id=case_id, headline=f["headline"], segment=f["segment_text"], onset=f["onset"],
        policies=f"{f['policies']:,}", transactions=f"{len(ids):,}", state=case.state,
        worksheet=("approved, hash " + case.worksheet_hash) if approved and case.worksheet
        else ("prepared, NOT yet approved" if case.worksheet else "not yet prepared"),
        exported_by=exported_by, exported_at=exported_at)
    manifest = {"case_id": case_id, "run_id": case.run_id, "exported_by": exported_by, "exported_at": exported_at,
                "files": {name: sha256(body) for name, body in sorted(files.items())}}
    manifest_text = json.dumps(manifest, indent=2, sort_keys=True)

    ref = f"handoff:{case_id}:{sha256(manifest_text)[:16]}"
    with conn:
        seq = log._append_raw("handoff", ref, manifest_text, None, exported_by)
    rec = dict(conn.execute("SELECT * FROM evidence_log WHERE seq = ?", (seq,)).fetchone())
    receipt = {k: rec[k] for k in ("seq", "at", "kind", "ref", "payload_hash", "prev_hash", "record_hash", "signer",
                                   "signature")} | {"public_key_ed25519": keys[exported_by]}

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, body in files.items():
            z.writestr(name, body)
        z.writestr("manifest.json", manifest_text)
        z.writestr("receipt.json", json.dumps(receipt, indent=2))
    return buf.getvalue(), receipt


def verify_case_file(data: bytes) -> list[str]:
    """What the receiver runs. Returns the problems found; an empty list means the pack is intact."""
    problems = []
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names = set(z.namelist())
        manifest_text = z.read("manifest.json").decode()
        manifest = json.loads(manifest_text)
        receipt = json.loads(z.read("receipt.json"))
        for name, digest in manifest["files"].items():
            if name not in names:
                problems.append(f"{name} is missing")
            elif sha256(z.read(name)) != digest:
                problems.append(f"{name} was changed")
        extra = names - set(manifest["files"]) - {"manifest.json", "receipt.json"}
        problems += [f"{n} is not in the manifest" for n in sorted(extra)]
    if sha256(manifest_text) != receipt["payload_hash"]:
        problems.append("manifest.json does not match the signed receipt")
    if _record_hash(receipt["seq"], receipt["at"], receipt["kind"], receipt["ref"], receipt["payload_hash"],
                    receipt["prev_hash"]) != receipt["record_hash"]:
        problems.append("receipt record hash does not match its fields")
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(receipt["public_key_ed25519"])).verify(
            bytes.fromhex(receipt["signature"]), receipt["record_hash"].encode())
    except (InvalidSignature, ValueError):
        problems.append("receipt signature is not valid")
    return problems


