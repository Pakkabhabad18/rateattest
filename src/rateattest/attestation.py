"""Attestation report: one page that a CRO, compliance head or internal auditor can sign.

Regulators ask a named senior person to attest that customers were charged what was approved (the UK FCA's
annual GIPP attestation; IRDAI's file-and-use regime holds the board to the same thing). The FCA's
2022 review found that only 11 of 66 firms could back their attestation with adequate evidence.
This module turns a run into that evidence:

  build_report()  counts of Verified / Discrepancy / Unable to Verify per product, the signed-off rule versions
                  behind them, the open cases and refunds, and the state of the evidence chain, all computed
                  by code from the database. The report's own SHA-256 is part of it.
  sign_report()   a second, named person (never the preparer) attests. The signed report goes into the
                  evidence chain with an Ed25519 signature, so the page can later be proved unchanged.
                  Signing is refused if the evidence chain fails verification.
  render_html()   the printable page (print to PDF from the browser).

The opinion is decided by rules, not by a model: "no exceptions" only when there are no discrepancies, no
open cases and the chain verifies; "with exceptions" when the chain verifies but something is open;
"cannot attest" when the evidence itself fails.
"""

from __future__ import annotations

import html
import json
import sqlite3
from collections import Counter, defaultdict
from datetime import UTC, datetime
from decimal import Decimal

from rateattest.evidence import EvidenceLog, canonical, sha256, verify_evidence

CLOSED_STATES = ("closed", "dismissed")
APPROVED_STATES = ("remediation_approved", "fix_reported", "verification_passed", "verification_failed", "closed")
CLEAN, EXCEPTIONS, CANNOT = "no exceptions", "with exceptions", "cannot attest"


class AttestationError(ValueError):
    pass


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _dec(s) -> Decimal:
    return Decimal(str(s)) if s not in (None, "") else Decimal(0)


def _table(conn: sqlite3.Connection, name: str) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone() is not None


def build_report(conn: sqlite3.Connection, run_id: str, prepared_by: str) -> dict:
    if not prepared_by or not prepared_by.strip():
        raise AttestationError("a report needs a named preparer")
    run = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    if run is None:
        raise AttestationError(f"no run {run_id}")

    currency = {r["product_id"]: json.loads(r["content_json"])["currency"]
                for r in conn.execute("SELECT product_id, content_json FROM rule_versions")}
    per = defaultdict(lambda: {"Verified": 0, "Discrepancy": 0, "Unable to Verify": 0, "charged": Decimal(0),
                               "overcharged": Decimal(0), "undercharged": Decimal(0), "first": None, "last": None})
    unable = Counter()
    used_versions = Counter()
    for r in conn.execute(
            "SELECT t.product_id, t.txn_date, r.result, r.reason_code, r.premium_charged, r.difference, "
            "json_extract(r.content_json, '$.rule_version_id') AS rv "
            "FROM results r JOIN transactions t USING (transaction_id) WHERE r.run_id = ?", (run_id,)):
        p = per[r["product_id"]]
        p[r["result"]] += 1
        p["charged"] += _dec(r["premium_charged"])
        if r["result"] == "Discrepancy":
            d = _dec(r["difference"])
            p["overcharged" if d > 0 else "undercharged"] += abs(d)
        if r["result"] == "Unable to Verify":
            unable[(r["product_id"], r["reason_code"])] += 1
        if r["rv"]:
            used_versions[r["rv"]] += 1
        p["first"] = min(p["first"] or r["txn_date"], r["txn_date"])
        p["last"] = max(p["last"] or r["txn_date"], r["txn_date"])
    if not per:
        raise AttestationError(f"run {run_id} has no results")

    products = [{"product_id": k, "currency": currency.get(k, ""), "transactions": v["Verified"] + v["Discrepancy"]
                 + v["Unable to Verify"], "verified": v["Verified"], "discrepancy": v["Discrepancy"],
                 "unable_to_verify": v["Unable to Verify"], "premium_charged": str(v["charged"]),
                 "overcharged": str(v["overcharged"]), "undercharged": str(v["undercharged"]),
                 "period": [v["first"], v["last"]]} for k, v in sorted(per.items())]
    totals = {k: sum(p[k] for p in products) for k in ("transactions", "verified", "discrepancy", "unable_to_verify")}

    rules = []
    for r in conn.execute("SELECT * FROM rule_versions WHERE status = 'signed_off' ORDER BY rule_version_id"):
        c = json.loads(r["content_json"])
        rules.append({"rule_version_id": r["rule_version_id"], "effective_from": r["effective_from"],
                      "effective_to": r["effective_to"], "signed_off_by": c["sign_off"]["signed_off_by"],
                      "content_hash": r["content_hash"][:16], "transactions_priced": used_versions.get(r["rule_version_id"], 0),
                      "source": c.get("source", {}).get("document", "")})

    cases = []
    if _table(conn, "cases"):
        for r in conn.execute("SELECT * FROM cases WHERE run_id = ? ORDER BY case_id", (run_id,)):
            f = json.loads(r["finding_json"])
            ws = json.loads(r["worksheet_json"]) if r["worksheet_json"] else None
            cases.append({"case_id": r["case_id"], "product_id": r["product_id"], "cause": f["headline"],
                          "segment": f["segment_text"], "onset": f["onset"], "policies": f["policies"],
                          "transactions": len(f["transaction_ids"]), "state": r["state"],
                          "open": r["state"] not in CLOSED_STATES, "currency": currency.get(r["product_id"], ""),
                          "refund_in_worksheet": ws["total"] if ws else None,
                          "worksheet_approved": r["state"] in APPROVED_STATES})

    total_records, problems = verify_evidence(conn)
    head = conn.execute("SELECT seq, record_hash FROM evidence_log ORDER BY seq DESC LIMIT 1").fetchone()
    evidence = {"records": total_records, "problems": len(problems), "chain_head_seq": head["seq"] if head else 0,
                "chain_head_hash": head["record_hash"] if head else None, "verified_at": _now(),
                "first_problems": [str(p) for p in problems[:5]]}

    open_cases = [c for c in cases if c["open"]]
    if problems:
        opinion = CANNOT
    elif totals["discrepancy"] or open_cases:
        opinion = EXCEPTIONS
    else:
        opinion = CLEAN
    exceptions = [f"{c['case_id']} ({c['product_id']}): {c['cause']}; {c['policies']:,} policies since {c['onset']}; "
                  f"state {c['state']}" for c in open_cases]
    exceptions += [f"{n:,} {prod} transactions Unable to Verify ({reason.replace('_', ' ')}): not checked, "
                   "excluded from the statement" for (prod, reason), n in sorted(unable.items())]
    if problems:
        exceptions.insert(0, f"Evidence chain FAILED verification: {len(problems)} problem(s). No attestation possible.")

    report = {
        "title": "Premium attestation evidence report", "run_id": run_id, "engine_version": run["engine_version"],
        "rulebook_hash": run["rulebook_hash"], "input_file_hash": run["input_file_hash"],
        "prepared_by": prepared_by.strip(), "prepared_at": _now(), "products": products, "totals": totals,
        "rule_versions": rules, "cases": cases, "evidence": evidence, "opinion": opinion,
        "exceptions": exceptions, "statement": _statement(totals, open_cases, opinion),
        "scope": ("Every premium transaction in the insurer's exports for the products listed, recalculated "
                  "independently from the signed-off rule versions listed. RateAttest shares no code or configuration "
                  "with the insurer's pricing systems and only reads their exports."),
    }
    report["report_hash"] = sha256(canonical(report))
    return report


def _statement(totals: dict, open_cases: list[dict], opinion: str) -> str:
    if opinion == CANNOT:
        return "The evidence record failed verification, so no statement can be made on this run."
    s = (f"Of {totals['transactions']:,} premium transactions, {totals['verified']:,} were independently "
         f"recalculated and match the approved rates, {totals['discrepancy']:,} do not match any approved basis, "
         f"and {totals['unable_to_verify']:,} could not be verified because data was missing or invalid.")
    if open_cases:
        s += (f" {len(open_cases)} case(s) covering {sum(c['policies'] for c in open_cases):,} policies are open "
              "and listed below as exceptions.")
    return s


def sign_report(conn: sqlite3.Connection, report: dict, signer: str, role: str) -> dict:
    """The attester signs the exact report. Returns the evidence record that now carries it."""
    signer, role = (signer or "").strip(), (role or "").strip()
    if not signer or not role:
        raise AttestationError("the attester's name and role are both required")
    if signer == report["prepared_by"]:
        raise AttestationError("the person who prepared the report cannot attest it (maker-checker)")
    body = {k: v for k, v in report.items() if k != "report_hash"}
    if sha256(canonical(body)) != report.get("report_hash"):
        raise AttestationError("the report was changed after it was prepared; prepare it again")
    _, problems = verify_evidence(conn)
    if problems:
        raise AttestationError(f"the evidence chain fails verification ({len(problems)} problem(s)); cannot attest")
    signed = {**report, "attested_by": signer, "attester_role": role, "attested_at": _now()}
    log = EvidenceLog(conn)
    ref = f"attestation:{report['run_id']}:{report['report_hash'][:16]}"
    if log.has("report", ref):
        raise AttestationError("this exact report is already attested")
    seq = log.append_report(ref, signed, signer)
    rec = conn.execute("SELECT * FROM evidence_log WHERE seq = ?", (seq,)).fetchone()
    return {"seq": seq, "ref": ref, "record_hash": rec["record_hash"], "signature": rec["signature"],
            "payload_hash": rec["payload_hash"], "attested_by": signer, "attester_role": role,
            "attested_at": signed["attested_at"]}


def facts_for_summary(report: dict) -> dict:
    """What the AI may talk about. Every number in its text must come from here (see narrate)."""
    t = report["totals"]
    open_cases = [c for c in report["cases"] if c["open"]]
    return {"transactions checked": t["transactions"], "verified": t["verified"], "discrepancy": t["discrepancy"],
            "unable to verify": t["unable_to_verify"], "opinion": report["opinion"],
            "open cases": len(open_cases), "policies in open cases": sum(c["policies"] for c in open_cases),
            "causes of open cases": "; ".join(f"{c['cause']} ({c['product_id']})" for c in open_cases) or "none",
            "evidence chain": "verified" if not report["evidence"]["problems"] else "FAILED"}


# --------------------------------------------------------------------------- page

_CSS = """body{font-family:Calibri,Arial,sans-serif;color:#17231E;max-width:900px;margin:24px auto;font-size:13px}
h1{font-family:Cambria,serif;color:#1F4E3D;font-size:22px;margin:0}h2{font-size:14px;color:#1F4E3D;margin:14px 0 4px}
table{border-collapse:collapse;width:100%}td,th{border:1px solid #c9d8d0;padding:3px 6px;text-align:left}
th{background:#EEF3F0}td.n{text-align:right}.op{font-size:15px;font-weight:bold;padding:6px 10px;border-radius:4px}
.clean{background:#e3f1e9}.exc{background:#fbefd9}.bad{background:#f7dcd9}.mono{font-family:Consolas,monospace;font-size:11px}
.sig{margin-top:18px;border-top:1px solid #1F4E3D;padding-top:8px}@media print{body{margin:0}}"""


def render_html(report: dict, signature: dict | None = None) -> str:
    e = html.escape
    cls = {CLEAN: "clean", EXCEPTIONS: "exc", CANNOT: "bad"}[report["opinion"]]
    rows = "".join(
        f"<tr><td>{e(p['product_id'])}</td><td>{e(p['period'][0])} to {e(p['period'][1])}</td>"
        f"<td class=n>{p['transactions']:,}</td><td class=n>{p['verified']:,}</td><td class=n>{p['discrepancy']:,}</td>"
        f"<td class=n>{p['unable_to_verify']:,}</td><td class=n>{e(p['currency'])} {_dec(p['overcharged']):,.2f}</td></tr>"
        for p in report["products"])
    t = report["totals"]
    rows += (f"<tr><th>Total</th><th></th><th class=n>{t['transactions']:,}</th><th class=n>{t['verified']:,}</th>"
             f"<th class=n>{t['discrepancy']:,}</th><th class=n>{t['unable_to_verify']:,}</th><th></th></tr>")
    cases = "".join(
        f"<tr><td>{e(c['case_id'])}</td><td>{e(c['cause'])}</td><td>{e(c['onset'] or '')}</td>"
        f"<td class=n>{c['policies']:,}</td><td>{e(c['state'])}</td><td class=n>"
        f"{e(c['currency'] + ' ' + format(_dec(c['refund_in_worksheet']), ',.2f')) if c['refund_in_worksheet'] else 'not yet worked out'}"
        f"{' (approved)' if c['worksheet_approved'] else ''}</td></tr>" for c in report["cases"]) or \
        "<tr><td colspan=6>No cases</td></tr>"
    rules = ", ".join(f"{e(r['rule_version_id'])} (signed off by {e(r['signed_off_by'])}, {e(r['content_hash'])})"
                      for r in report["rule_versions"] if r["transactions_priced"])
    exc = "".join(f"<li>{e(x)}</li>" for x in report["exceptions"]) or "<li>None</li>"
    ev = report["evidence"]
    if signature:
        sig = (f"<div class=sig><b>Attested by:</b> {e(signature['attested_by'])}, {e(signature['attester_role'])}, "
               f"{e(signature['attested_at'])}<br><b>Signature:</b> Ed25519, evidence record #{signature['seq']} "
               f"<span class=mono>{e(signature['record_hash'])}</span></div>")
    else:
        sig = ("<div class=sig><b>Attested by:</b> ______________________ &nbsp; <b>Role:</b> ____________ &nbsp; "
               "<b>Date:</b> __________<br><i>Not yet signed. Sign in RateAttest so the signature enters the evidence "
               "chain.</i></div>")
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{e(report['title'])} {e(report['run_id'])}</title>
<style>{_CSS}</style></head><body>
<h1>{e(report['title'])}</h1>
<div>Run {e(report['run_id'])} &middot; prepared by {e(report['prepared_by'])} at {e(report['prepared_at'])} &middot;
engine {e(report['engine_version'])}</div>
<h2>Opinion</h2><div class="op {cls}">Attestation {e(report['opinion'])}</div>
<p>{e(report['statement'])}</p>
<h2>Results by product</h2><table><tr><th>Product</th><th>Period</th><th>Transactions</th><th>Verified</th>
<th>Discrepancy</th><th>Unable to Verify</th><th>Charged above approved</th></tr>{rows}</table>
<h2>Exceptions</h2><ul>{exc}</ul>
<h2>Cases and refunds</h2><table><tr><th>Case</th><th>Cause</th><th>Since</th><th>Policies</th><th>State</th>
<th>Refund worksheet</th></tr>{cases}</table>
<h2>Basis</h2><p>{e(report['scope'])}</p><p>Signed-off rule versions used: {rules or 'none'}.</p>
<h2>Evidence</h2><p>{ev['records']:,} evidence records re-verified at {e(ev['verified_at'])}:
{'chain intact, all signatures valid, every stored row matches' if not ev['problems'] else str(ev['problems']) + ' problem(s)'}.
Chain head #{ev['chain_head_seq']} <span class=mono>{e(ev['chain_head_hash'] or '')}</span><br>
Report SHA-256 <span class=mono>{e(report['report_hash'])}</span></p>
{sig}
</body></html>"""
