"""RateAttest: hosted prototype (Streamlit).

On first start the app generates the synthetic insurer data (seeded, about 1 s), loads the Rule Book as
drafts, and prepares a ready-run workspace with the live engine. Every visitor then gets a private copy
of that workspace, so one person's sign-offs, case actions or tampering never affect another's.

The AI (Sarvam, Gemini fallback) is called live: keys come from Streamlit secrets or .env on a server.

Two ways to host the same file:
  * a Python server (streamlit run streamlit_app.py);
  * the visitor's browser (stlite on GitHub Pages, built by tools/build_web.py). There the whole
    engine runs in the browser, and AI calls go through our Cloudflare Worker, which holds the keys;
    web_config.json names the Worker.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import time
from collections import Counter
from datetime import date
from decimal import Decimal
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))  # hosted: run straight from the repo without installing the package
BASE = Path(tempfile.gettempdir()) / "rateattest_base"
AI_CALLS_PER_SESSION = 20
IN_BROWSER = sys.platform == "emscripten"

st.set_page_config(page_title="RateAttest", page_icon="✅", layout="wide")

# keys: Streamlit secrets -> environment (never shown, never written to the repo)
try:
    for k in ("SARVAM_API_KEY", "GEMINI_API_KEY", "SARVAM_MODEL", "GEMINI_MODEL"):
        if k in st.secrets:
            os.environ.setdefault(k, str(st.secrets[k]))
except Exception:  # no secrets file locally
    pass
os.environ.setdefault("RATEATTEST_KEYS", str(BASE / "keys"))
if (ROOT / "web_config.json").exists():  # browser build: where the AI proxy lives (no keys in the page)
    for k, v in json.loads((ROOT / "web_config.json").read_text()).items():
        os.environ.setdefault(k, str(v))

from insurer_sim.generate import generate  # noqa: E402  (the fake insurer; RateAttest never imports it)
from rateattest import db  # noqa: E402
from rateattest.attestation import AttestationError, build_report, facts_for_summary, render_html, sign_report  # noqa: E402
from rateattest.handoff import build_case_file, verify_case_file  # noqa: E402
from insurer_sim.release_tests import SPEC_CASES, run_release_tests  # noqa: E402  (the insurer's own QA, for the HDFC demo)
from rateattest.cases import TRANSITIONS, CaseError, CaseManager  # noqa: E402
from insurer_sim.sales_agent import run_turn  # noqa: E402  (the insurer's AI sales agent, for the Quote Gate demo)
from rateattest.evidence import EvidenceLog, verify_evidence  # noqa: E402
from rateattest.gate import check_quote  # noqa: E402
from rateattest.ingest import load_export  # noqa: E402
from rateattest.llm import LLM, LLMError, proxy_usage, usage_summary  # noqa: E402
from rateattest.narrate import letter_for_policy, summarise_attestation, summarise_case  # noqa: E402
from rateattest.rulebook import load_rulebook  # noqa: E402
from rateattest.run import investigate_run, run_check, sign_off_all  # noqa: E402
from rateattest.schemas import Result, RuleStatus  # noqa: E402
from rateattest.source_reader import DOCUMENTS, read_source  # noqa: E402
from rateattest.verify import load_refunds_paid  # noqa: E402

EXPORTS = BASE / "data" / "exports"
MAIN_EXPORTS = [EXPORTS / "bookA_export.csv", EXPORTS / "bookB_export.csv", EXPORTS / "bookC_export.csv"]
POSTFIX = EXPORTS / "bookA_export_postfix.csv"
REFUNDS = {"A-LOAN": EXPORTS / "bookA_refunds_paid.csv", "B-MOTOR": EXPORTS / "bookB_refunds_paid.csv"}
RUN_ID = "R-DEMO"


# --------------------------------------------------------------------------- workspace


@st.cache_resource(show_spinner="Preparing the demo: generating insurer data and running the engine on 41,012 "
                                "transactions (about 15 s, once)")
def base_workspace() -> dict:
    """Built once per server: synthetic data, a drafts-only DB, and a ready-run DB."""
    BASE.mkdir(parents=True, exist_ok=True)
    if not (EXPORTS / "bookA_export.csv").exists():
        generate(2026, BASE)
    drafts = BASE / "drafts.sqlite"
    if not drafts.exists():
        c = db.connect(drafts)
        db.init_db(c)
        db.sync_rulebook(c, load_rulebook(ROOT / "data" / "rulebook"))
        c.close()
    ready = BASE / "ready.sqlite"
    timings = {}
    if not ready.exists():
        tmp = BASE / "ready.tmp.sqlite"
        shutil.copy(drafts, tmp)
        c = db.connect(tmp)
        sign_off_all(c, "meera.pricing")
        t0 = time.time()
        summary = run_check(c, MAIN_EXPORTS, RUN_ID)
        timings["run_seconds"] = round(time.time() - t0, 1)
        cm = CaseManager(c)
        for f, _ in investigate_run(c, RUN_ID):
            cm.open_case(RUN_ID, f)
        c.close()
        tmp.rename(ready)
        timings["summary"] = str(summary)
    return {"drafts": drafts, "ready": ready, **timings}


def session_db() -> sqlite3.Connection:
    """Each visitor works on a private copy."""
    if "db_path" not in st.session_state:
        base = base_workspace()
        d = Path(tempfile.mkdtemp(prefix="rateattest_"))
        path = d / "session.sqlite"
        shutil.copy(base["ready"], path)
        st.session_state.db_path = str(path)
        st.session_state.run_id = RUN_ID
        st.session_state.ai_calls = 0
    conn = db.connect(st.session_state.db_path)
    return conn


def reset_workspace(fresh: bool) -> None:
    base = base_workspace()
    shutil.copy(base["drafts"] if fresh else base["ready"], st.session_state.db_path)
    st.session_state.run_id = None if fresh else RUN_ID
    load_run_data.clear()


@st.cache_data(show_spinner=False, max_entries=4)
def load_run_data(db_path: str, run_id: str, _stamp: float):
    c = db.connect(db_path)
    rows = c.execute(
        "SELECT r.transaction_id, t.product_id, t.policy_id, t.txn_type, t.txn_date, "
        "json_extract(t.content_json, '$.term_start') AS term_start, json_extract(t.content_json, '$.channel') AS channel, "
        "r.result, r.reason_code, r.premium_charged, r.expected_premium, r.difference, json_extract(r.content_json, '$.rule_version_id') AS rule_version "
        "FROM results r JOIN transactions t USING (transaction_id) WHERE r.run_id = ?", (run_id,)).fetchall()
    return [dict(r) for r in rows]


@st.cache_resource(show_spinner=False, max_entries=2)
def engine_inputs(db_path: str, run_id: str, _stamp: float):
    c = db.connect(db_path)
    results = db.load_results(c, run_id)
    ids = {r.transaction_id for r in results}
    txns = [t for t in db.load_transactions(c) if t.transaction_id in ids]
    return txns, results, db.load_rule_versions(c)


def usage_db() -> sqlite3.Connection:
    """One AI usage log for the whole server, so credit use is tracked across all visitors."""
    base_workspace()
    return db.connect(BASE / "ai_usage.sqlite")


def llm_for_session(conn=None) -> LLM | None:
    llm = LLM(usage_db())
    if not llm.available:
        return None
    return llm


def ai_budget_ok() -> bool:
    if st.session_state.get("ai_calls", 0) >= AI_CALLS_PER_SESSION:
        st.warning(f"This session has used its {AI_CALLS_PER_SESSION} live AI calls (to protect the demo's credits). "
                   "Open a new browser session to try again.")
        return False
    return True


REASON_TEXT = {
    "match": "Matches the approved premium", "rounding": "Matches, within the approved rounding tolerance",
    "explained": "Explained by a documented, approved event", "no_approved_basis": "No approved rule gives this premium",
    "collected_too_early": "Premium collected earlier than the rules allow", "missing_attribute":
    "A rating detail is missing", "invalid_attribute": "A rating detail is invalid", "no_rule_for_date":
    "No signed-off rule covers this date",
}


def reason_text(code: str) -> str:
    return REASON_TEXT.get(code, code.replace("_", " "))


def money(x) -> str:
    return f"{Decimal(str(x)):,.2f}" if x not in (None, "") else ""


# --------------------------------------------------------------------------- pages


def page_home(conn):
    st.title("RateAttest")
    st.markdown(
        "**Independent evidence that every premium charged matches what was approved**, for whoever signs the "
        "pricing attestation: the CRO, compliance or internal audit. When a premium doesn't match, RateAttest finds "
        "everyone affected, works out what is owed, hands the case to remediation and checks that the fix held. "
        "It sits beside the insurer's pricing and core systems, shares no code with them and only reads their "
        "exports. This prototype runs the real engine on three synthetic insurance books "
        "(an Indian loan-linked credit product, a California motor product, and Indian individual health "
        "renewals) with planted errors modelled on real enforcement cases, including the IRDAI rules that capped "
        "senior citizens' renewal increases at 10% and limit early collection of renewal premium.")
    base = base_workspace()
    run_id = st.session_state.get("run_id")
    c1, c2, c3 = st.columns(3)
    n_rules = conn.execute("SELECT COUNT(*) FROM rule_versions").fetchone()[0]
    n_signed = conn.execute("SELECT COUNT(*) FROM rule_versions WHERE status='signed_off'").fetchone()[0]
    c1.metric("Rule versions signed off", f"{n_signed} / {n_rules}")
    c2.metric("Transactions checked", conn.execute("SELECT COUNT(*) FROM results WHERE run_id=?",
                                                    (run_id or "",)).fetchone()[0])
    c3.metric("Open cases", conn.execute("SELECT COUNT(*) FROM cases WHERE state NOT IN ('closed','dismissed')")
              .fetchone()[0] if _has(conn, "cases") else 0)
    st.success("New here? Press **Take the 5-minute guided tour** in the sidebar, or **Try it yourself** to use your "
               "own numbers.")
    st.subheader("How to try it")
    st.markdown("""
1. **Rule Book**: see each approved rule with its source page. Try the **AI Source Reader**: it reads a filed PDF live
   and drafts the rules; the engine checks the draft against the document's own worked example.
2. **Attestation board**: every transaction gets exactly one of *Verified*, *Discrepancy* or *Unable to Verify*.
   **Attestation report**: the one page the CRO or compliance signs, with the evidence behind it.
   **HDFC-style demo**: the insurer's own tests pass, yet customers pay an unfiled 70% loading. See RateAttest catch it.
3. **Why this premium?**: pick any transaction and see the step-by-step recalculation with the rule behind each step.
4. **Cases**: six root causes found automatically. Walk a case through review, refund worksheet, approval by a
   *different* person, fix and verification. Ask the AI for a plain-English summary or a customer letter. Hand the
   case to a remediation firm as a signed, verifiable case file.
5. **Evidence**: verify the tamper-evident record, then tamper with a result and watch the check catch it.
6. **Quote Gate**: chat with an insurer's AI sales agent. Before it may confirm a price it must ask RateAttest, which
   blocks a quote carrying an unfiled loading.
7. **Where RateAttest fits**: what pricing, core and remediation tools already do, and the gap RateAttest fills.
""")
    st.info("Your workspace is private to this browser session. The demo starts with the check already run "
            f"(engine time on this server: {base.get('run_seconds', 'cached')} s). You can also start from scratch.")
    a, b = st.columns(2)
    if a.button("Start from scratch (unsigned rules, nothing run)"):
        reset_workspace(fresh=True)
        st.rerun()
    if b.button("Reset to the ready demo"):
        reset_workspace(fresh=False)
        st.rerun()
    with st.expander("What the AI does, and does not do"):
        st.markdown(
            "- **Does:** reads rate documents into *draft* rules; writes case summaries and letter drafts.\n"
            "- **Does not:** calculate any premium, refund or interest, or approve anything. A person signs off every "
            "rule; a second person approves every refund. AI text containing any number the code did not compute "
            "is rejected.\n"
            f"- Live provider: Sarvam (fallback Gemini). Each browser session may make {AI_CALLS_PER_SESSION} AI calls.")


def _has(conn, table) -> bool:
    return conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone() is not None


def page_rules(conn):
    st.title("Rule Book")
    versions = db.load_rule_versions(conn)
    st.dataframe([{"Rule version": v.rule_version_id, "Effective from": str(v.effective_from),
                   "Effective to (exclusive)": str(v.effective_to or "open"), "Status": v.status.value,
                   "Signed off by": v.sign_off.signed_off_by if v.sign_off else "", "Steps": len(v.steps),
                   "Tolerance": str(v.tolerance)} for v in versions], hide_index=True, use_container_width=True)
    drafts = [v for v in versions if v.status.value == "draft"]
    if drafts:
        st.warning(f"{len(drafts)} rule versions are drafts. RateAttest will not verify against an unsigned rule: "
                   "those transactions come out as Unable to Verify.")
        name = st.text_input("Your name (pricing owner)", key="signer")
        if st.button("Sign off all drafts", disabled=not name.strip()):
            done = sign_off_all(conn, name.strip())
            EvidenceLog(conn).sync()
            st.success(f"Signed off {', '.join(done)} as {name}. Rule versions are now frozen (the database refuses edits).")
            st.rerun()
    pick = st.selectbox("Inspect a rule version", [v.rule_version_id for v in versions])
    v = next(v for v in versions if v.rule_version_id == pick)
    for i, s in enumerate(v.steps, 1):
        d = s.model_dump(mode="json")
        cite = d.pop("citation", None)
        rows = d.pop("rows", None)
        st.markdown(f"**Step {i}: {d.pop('op')}**  " + (f"_(source: {cite['document']} p.{cite['page']}, {cite['locator']})_" if cite else ""))
        if rows:
            st.dataframe([{"keys": " / ".join(r["keys"]), "rate": r["rate"],
                           "source": f"p.{r['citation']['page']} {r['citation']['locator']}" if r.get("citation") else ""}
                          for r in rows], hide_index=True)
        st.json(d, expanded=False)
    if v.legitimate_events:
        st.markdown("**Approved exceptions (legitimate events)**")
        st.json([e.model_dump(mode="json") for e in v.legitimate_events], expanded=False)

    st.divider()
    st.header("AI Source Reader (live)")
    st.caption("The model says **where** the rules are (which table, which column, which line); code copies **what** "
               "they say from the PDF's own cells, checks every cited number is printed where the model said, prices "
               "the document's worked example with the engine, and compares every cell with the signed-off Rule "
               "Book. Two independent readers (Sarvam and Gemini); one repair round if anything fails. The draft "
               "is never used until a person signs it off.")
    doc = st.selectbox("Filed document", list(DOCUMENTS))
    pdf_path = ROOT / "data" / "sources" / doc
    st.download_button("Download this PDF", pdf_path.read_bytes(), file_name=doc, mime="application/pdf")
    if st.button("Read it with AI now") and ai_budget_ok():
        llm = llm_for_session(conn)
        if llm is None:
            st.error("No AI key is configured on this server.")
            return
        with st.spinner("Reading the document: worked examples, then two independent rule maps (under a minute)..."):
            try:
                res = read_source(pdf_path, DOCUMENTS[doc], llm, versions)
            except LLMError as exc:
                st.error(f"Both AI providers failed: {exc}")
                return
        st.session_state.ai_calls += len(res.stages)  # three model calls, five with the repair round
        st.success(f"Read {res.pages} pages in {res.seconds:.0f} s with {len(res.stages)} model calls"
                   f"{' (including one repair round)' if res.repaired else ''}.")
        st.dataframe([{"Stage": x.stage, "Model": f"{x.provider}/{x.model}", "Seconds": round(x.seconds, 1),
                       "Tokens": x.tokens, "Format problems": "; ".join(x.errors[:3])} for x in res.stages],
                     hide_index=True, use_container_width=True)
        for n in res.notes:
            st.info(f"Code corrected an unambiguous slip (check it at sign-off): {n}")
        if res.errors:
            st.error("Problems left after the repair round (a reviewer must fix these; nothing was guessed):")
            for e in res.errors:
                st.write(f"- {e[:400]}")
        for ex in res.examples:
            (st.success if ex.ok else st.error)(
                f"Worked example on page {ex.page}: document says {ex.printed}, engine with the AI's draft rules gives "
                f"{ex.computed}: {'MATCH' if ex.ok else 'MISMATCH, draft needs correction'}")
        if res.accuracy:
            st.metric("Cells matching the signed-off Rule Book", f"{res.accuracy.matched} / {res.accuracy.total}",
                      f"{res.accuracy.pct:.1%}")
            if res.accuracy.differences:
                st.write("Differences a reviewer must fix before sign-off:")
                st.write(res.accuracy.differences)
        if res.rule_version:
            st.download_button("Download the AI draft (JSON)", res.rule_version.model_dump_json(indent=2),
                               file_name=f"{res.rule_version.rule_version_id}-draft.json")


def page_board(conn):
    st.title("Attestation board")
    run_id = st.session_state.get("run_id")
    if st.button("Run the check now on the insurer's exports (about 10 s)"):
        if conn.execute("SELECT COUNT(*) FROM rule_versions WHERE status='signed_off'").fetchone()[0] == 0:
            st.info("No rule is signed off yet, so every transaction will be Unable to Verify. Sign off in Rule Book first "
                    "to see real results.")
        with st.spinner("Recalculating every transaction..."):
            t0 = time.time()
            s = run_check(conn, MAIN_EXPORTS)
            cm = CaseManager(conn)
            for f, _ in investigate_run(conn, s.run_id):
                cm.open_case(s.run_id, f)
        st.session_state.run_id = s.run_id
        st.success(f"{s} in {time.time() - t0:.1f} s")
        run_id = s.run_id
    if not run_id:
        st.info("Nothing has been checked yet in this workspace.")
        return
    rows = load_run_data(st.session_state.db_path, run_id, os.path.getmtime(st.session_state.db_path))
    counts = Counter(r["result"] for r in rows)
    st.caption(f"Run {run_id}: {len(rows):,} transactions")
    c = st.columns(4)
    c[0].metric("Verified", f"{counts.get('Verified', 0):,}")
    c[1].metric("Discrepancy", f"{counts.get('Discrepancy', 0):,}")
    c[2].metric("Unable to Verify", f"{counts.get('Unable to Verify', 0):,}")
    c[3].metric("Recalculated", f"{(counts.get('Verified', 0) + counts.get('Discrepancy', 0)) / max(len(rows), 1):.1%}")
    by = Counter((r["product_id"], r["result"], r["reason_code"]) for r in rows)
    st.dataframe([{"Product": p, "Result": res, "Reason": reason_text(reason), "Transactions": n}
                  for (p, res, reason), n in sorted(by.items())], hide_index=True, use_container_width=True)
    f1, f2, f3 = st.columns(3)
    prod = f1.selectbox("Product", ["all", "A-LOAN", "B-MOTOR"])
    result = f2.selectbox("Result", ["Discrepancy", "Unable to Verify", "Verified", "all"])
    limit = f3.number_input("Rows to show", 50, 5000, 200)
    sel = [r for r in rows if (prod == "all" or r["product_id"] == prod) and (result == "all" or r["result"] == result)]
    st.dataframe(sel[: int(limit)], hide_index=True, use_container_width=True)
    buf = io.StringIO()
    if sel:
        import csv

        w = csv.DictWriter(buf, fieldnames=list(sel[0]))
        w.writeheader()
        w.writerows(sel)
    st.download_button(f"Download these {len(sel):,} rows (CSV)", buf.getvalue(), file_name=f"{run_id}_results.csv")


def page_why(conn):
    st.title("Why this premium?")
    run_id = st.session_state.get("run_id")
    if not run_id:
        st.info("Run the check first.")
        return
    examples = {
        "Unfiled bank loading (Book A)": "A-T0000001",
    }
    for label, sql in [("Senior cap not applied (Book C)",
                        "SELECT r.transaction_id FROM results r JOIN transactions t USING (transaction_id) WHERE "
                        "r.run_id=? AND t.product_id='C-HEALTH' AND r.reason_code='no_approved_basis' "
                        "ORDER BY r.transaction_id LIMIT 1 OFFSET 3"),
                       ("Collected too early (Book C)",
                        "SELECT transaction_id FROM results WHERE run_id=? AND reason_code='collected_too_early' "
                        "ORDER BY transaction_id LIMIT 1 OFFSET 3")]:
        r = conn.execute(sql, (run_id,)).fetchone()
        if r:
            examples[label] = r[0]
    for label, reason in [("Stale rate version (Book B)", "no_approved_basis"), ("Underwriter discretion, explained", "explained"),
                          ("Missing data: Unable to Verify", "missing_attribute")]:
        r = conn.execute("SELECT transaction_id FROM results WHERE run_id=? AND reason_code=? ORDER BY transaction_id "
                         "LIMIT 1 OFFSET 3", (run_id, reason)).fetchone()
        if r:
            examples[label] = r[0]
    pick = st.radio("Examples", list(examples), horizontal=True)
    tid = st.text_input("Transaction ID", examples[pick]).strip()
    res = conn.execute("SELECT content_json FROM results WHERE run_id=? AND transaction_id=?", (run_id, tid)).fetchone()
    if not res:
        st.warning("No such transaction in this run.")
        return
    r = json.loads(res[0])
    txn = conn.execute("SELECT content_json FROM transactions WHERE transaction_id=?", (tid,)).fetchone()
    colour = {"Verified": st.success, "Discrepancy": st.error, "Unable to Verify": st.warning}[r["result"]]
    colour(f"**{r['result']}** ({r['reason_code']}). Charged {money(r['premium_charged'])}"
           + (f", expected {money(r['expected_premium'])}, difference {money(r['difference'])}" if r.get("expected_premium") else "")
           + (f". Missing: {', '.join(r['missing'])}" if r.get("missing") else ""))
    for e in r.get("explanation", []):
        st.write("•", e)
    if r.get("blocking_rule"):
        st.write("Blocking rule:", r["blocking_rule"])
    with st.expander("Transaction as exported by the insurer"):
        st.json(json.loads(txn[0]) if txn else {})
    trace = db.load_trace(conn, run_id, tid)
    if trace:
        st.subheader(f"Recalculation with {trace.rule_version_id}")
        st.dataframe([{"#": s.step_no, "Step": s.op, "Rule": s.rule_ref, "What": s.description,
                       "Before": money(s.value_before) if s.value_before is not None else "",
                       "After": money(s.value_after) if s.value_after is not None else ""} for s in trace.steps],
                     hide_index=True, use_container_width=True)


def next_actions(state: str) -> list[str]:
    """Derived from the case state machine itself, so the UI can never offer an illegal step."""
    acts = [a for a, (src, _) in TRANSITIONS.items() if state in src and not a.startswith("verification_")]
    if state == "fix_reported":
        acts.append("verify_fix")
    return sorted(acts, key=lambda a: a == "dismiss")  # the forward step first, dismissal last


def page_cases(conn):
    st.title("Cases")
    if not _has(conn, "cases"):
        st.info("Run the check first.")
        return
    cm = CaseManager(conn)
    cases = [c for c in cm.list() if c.run_id == st.session_state.get("run_id")] or cm.list()
    if not cases:
        st.info("No cases.")
        return
    st.dataframe([{"Case": c.case_id, "Product": c.product_id, "What went wrong": c.finding["headline"],
                   "Who": c.finding["segment_text"], "Since": c.finding["onset"], "Policies": c.finding["policies"],
                   "State": c.state} for c in cases], hide_index=True, use_container_width=True)
    cid = st.selectbox("Open case", [c.case_id for c in cases])
    case = cm.get(cid)
    st.subheader(f"{cid}: {case.finding['headline']}")
    st.write(f"**Affected segment:** {case.finding['segment_text']} (precision {case.finding['segment_precision']:.1%}). "
             f"**Onset:** {case.finding['onset']}. **State:** `{case.state}`")
    who = st.text_input("Acting as (your name)", key=f"who_{cid}", placeholder="e.g. ravi.analyst")
    actions = next_actions(case.state)
    if actions:
        act = st.radio("Next action", actions, horizontal=True, key=f"act_{cid}_{case.state}")
        note = ""
        fix_date, change_ref = date(2025, 10, 1), ""
        if act == "dismiss":
            note = st.text_input("Reason for dismissal (required)")
        if act == "report_fix":
            fix_date = st.date_input("Fix effective from", value={"A-LOAN": date(2025, 10, 1), "B-MOTOR": date(2024, 12, 1)}.get(case.product_id, date(2026, 4, 1)))
            change_ref = st.text_input("Insurer's change reference", "CHG-4471")
        rate, rate_to = Decimal(0), None
        if act == "prepare_remediation":
            court = case.pattern == "cap_not_applied"
            pct = st.number_input("Interest, % a year (simple)", 0.0, 24.0, 9.0 if court else 0.0, 0.5,
                                  help="Set by the approver. The Bombay HC ordered 9% a year on the Universal Sompo "
                                       "senior-citizen refunds (27 Nov 2026).")
            rate = Decimal(str(pct)) / 100
            if rate:
                rate_to = st.date_input("Interest up to", value=date(2026, 12, 31))
        if act == "verify_fix":
            st.caption("Verification uses the insurer's newer export (transactions after the fix) and the file of "
                       "refunds actually paid.")
        if st.button(f"Do: {act}", disabled=not who.strip() and act != "verify_fix"):
            try:
                w = who.strip()
                if act == "start_review":
                    cm.start_review(cid, w)
                elif act == "confirm_cause":
                    cm.confirm_cause(cid, w)
                elif act == "dismiss":
                    cm.dismiss(cid, w, note)
                elif act == "prepare_remediation":
                    txns, results, versions = engine_inputs(st.session_state.db_path, case.run_id, 0)
                    cm.prepare_remediation(cid, w, txns, results, versions, rate, rate_to)
                elif act == "approve_remediation":
                    cm.approve_remediation(cid, w)
                elif act == "report_fix":
                    cm.report_fix(cid, w, fix_date, change_ref)
                elif act == "verify_fix":
                    versions = db.load_rule_versions(conn)
                    new = load_export(POSTFIX) if case.product_id == "A-LOAN" else []
                    if case.product_id == "B-MOTOR":
                        txns, _, _ = engine_inputs(st.session_state.db_path, case.run_id, 0)
                        new = [t for t in txns if t.product_id == "B-MOTOR"]
                    # Book C has no refund-paid export yet: every approved refund shows as not paid
                    paid = load_refunds_paid(REFUNDS[case.product_id]) if case.product_id in REFUNDS else []
                    _, fwd, ref = cm.verify_fix(cid, new, versions, paid)
                    st.session_state[f"verify_{cid}"] = (fwd, ref)
                elif act == "close":
                    cm.close(cid, w)
                st.rerun()
            except CaseError as exc:
                st.error(str(exc))
    else:
        st.write("No further actions in this state.")
    if f"verify_{cid}" in st.session_state:
        fwd, ref = st.session_state[f"verify_{cid}"]
        (st.success if fwd.status == "passed" else st.error)(f"Forward check: {fwd.status}. {fwd.message}")
        (st.success if ref.status == "passed" else st.error)(
            f"Refund check: {ref.status}. Approved {money(ref.approved_total)}, paid {money(ref.paid_total)}; "
            f"{ref.policies_paid_correctly:,} policies paid correctly; {len(ref.issues)} issues.")
        if ref.issues:
            st.dataframe([{"Policy": i.policy_id, "Issue": i.kind, "Approved": str(i.approved), "Paid": str(i.paid)}
                          for i in ref.issues], hide_index=True)
    case = cm.get(cid)
    if case.worksheet:
        ws = case.worksheet
        st.subheader("Refund worksheet")
        c = st.columns(5)
        c[0].metric("Policies", f"{ws['policies']:,}")
        c[1].metric("Refund", money(ws["total_refund"]))
        c[2].metric(f"Interest ({Decimal(ws.get('interest_rate') or 0) * 100:g}% a year)",
                    money(ws.get("total_interest") or 0))
        c[3].metric("Prepared by", ws["prepared_by"])
        c[4].metric("Worksheet hash", case.worksheet_hash[:12])
        st.dataframe(ws["rows"][:200], hide_index=True, use_container_width=True)
        st.caption(f"Undercharges found but never billed: {ws['undercharges_not_billed']}. "
                   f"Unable to Verify in this segment (at stake, not owed): {ws['unable_to_verify_at_stake']['count']:,} "
                   f"transactions, premium {money(ws['unable_to_verify_at_stake']['premium'])}.")
        if case.state not in ("remediation_prepared", "cause_confirmed", "under_review", "detected"):
            path = Path(st.session_state.db_path).parent / f"{cid}_refunds.csv"
            try:
                cm.export_refund_file(cid, path)
                st.download_button("Download the approved refund file", path.read_bytes(), file_name=path.name)
            except CaseError:
                pass
    st.subheader("AI drafts (live)")
    a, b = st.columns(2)
    if a.button("Write a plain-English case summary") and ai_budget_ok():
        st.session_state.ai_calls += 1
        with st.spinner("Asking the model..."):
            d = summarise_case(case, llm_for_session(conn))
        st.session_state[f"sum_{cid}"] = d
    if case.worksheet and b.button("Draft a customer letter (first policy)") and ai_budget_ok():
        st.session_state.ai_calls += 1
        row = case.worksheet["rows"][0]
        cur = "USD" if case.product_id == "B-MOTOR" else "INR"
        with st.spinner("Asking the model..."):
            d = letter_for_policy(case, row["policy_id"], row["refund"], row["interest"], cur, llm_for_session(conn))
        st.session_state[f"letter_{cid}"] = d
    for key, label in ((f"sum_{cid}", "Summary"), (f"letter_{cid}", "Letter draft")):
        if key in st.session_state:
            d = st.session_state[key]
            st.markdown(f"**{label}** ({'written by ' + d.provider if d.by_model else 'template'})")
            st.text(d.text)
            if d.note:
                st.caption(d.note)
    with st.expander("Event log (append-only)"):
        st.dataframe([{k: e[k] for k in ("seq", "at", "actor", "action", "from_state", "to_state", "note")}
                      for e in cm.events(cid)], hide_index=True, use_container_width=True)
    st.subheader("Hand off to remediation")
    st.caption("RateAttest finds everyone affected and what is owed. Paying them at scale is the work of a remediation "
               "team or firm (for example Deloitte, Genpact or Broadridge). The case file gives them the case, every "
               "affected transaction, the refund worksheet, the rules and the evidence, signed so they can prove "
               "nothing changed on the way, without access to RateAttest.")
    h1, h2 = st.columns([2, 1])
    exporter = h1.text_input("Exported by", key=f"exp_{cid}", placeholder="e.g. ravi.analyst")
    if h2.button("Build the case file", disabled=not exporter.strip(), key=f"hand_{cid}"):
        data, receipt = build_case_file(conn, cid, exporter)
        st.session_state[f"pack_{cid}"] = (data, receipt, verify_case_file(data))
    if f"pack_{cid}" in st.session_state:
        data, receipt, problems = st.session_state[f"pack_{cid}"]
        st.success(f"Case file ready ({len(data) / 1024:,.0f} KB). Export logged and signed by {receipt['signer']} as "
                   f"evidence record #{receipt['seq']}. Receiver's check: "
                   f"{'all files match the signed manifest' if not problems else '; '.join(problems)}.")
        if not case.worksheet:
            st.caption("No refund worksheet yet: the pack says so. Prepare and approve one first to hand over refunds.")
        elif case.state not in ("remediation_approved", "fix_reported", "verification_passed", "verification_failed", "closed"):
            st.caption("The refund worksheet is in the pack marked 'draft, not approved'.")
        st.download_button("Download the case file (zip)", data, file_name=f"{cid}_case_file.zip",
                           mime="application/zip", key=f"dl_{cid}")


def page_evidence(conn):
    st.title("Evidence record")
    st.markdown("Every result (with its calculation), rule sign-off and case action is in a SHA-256 hash chain. "
                "Approvals, sign-offs, closures and run reports are signed with Ed25519.")
    n = conn.execute("SELECT COUNT(*) FROM evidence_log").fetchone()[0] if _has(conn, "evidence_log") else 0
    st.metric("Evidence records", f"{n:,}")
    if st.button("Verify the whole record now"):
        with st.spinner("Re-checking every record, signature and stored row..."):
            t0 = time.time()
            total, problems = verify_evidence(conn)
        if problems:
            st.error(f"FAILED: {len(problems)} problem(s) in {total:,} records ({time.time() - t0:.1f} s)")
            st.write([str(p) for p in problems[:50]])
        else:
            st.success(f"OK: {total:,} records, chain intact, all signatures valid, every stored row matches "
                       f"({time.time() - t0:.1f} s)")
    st.subheader("Try to tamper")
    st.caption("This edits your private copy directly in the database, the way an insider might, bypassing the app.")
    tid = st.text_input("Change this transaction's result to Verified", "A-T0000001")
    if st.button("Tamper with it"):
        run_id = st.session_state.get("run_id")
        row = conn.execute("SELECT content_json FROM results WHERE run_id=? AND transaction_id=?", (run_id, tid)).fetchone()
        if row:
            d = json.loads(row[0])
            d.update(result="Verified", reason_code="match")
            conn.execute("UPDATE results SET result='Verified', content_json=? WHERE run_id=? AND transaction_id=?",
                         (json.dumps(d), run_id, tid))
            conn.commit()
            st.warning(f"{tid} now shows Verified. Press 'Verify the whole record now'.")
        else:
            st.error("No such transaction in this run.")
    with st.expander("Latest evidence records"):
        if n:
            st.dataframe([dict(r) for r in conn.execute(
                "SELECT seq, at, kind, ref, signer, substr(record_hash,1,16) AS record_hash FROM evidence_log "
                "ORDER BY seq DESC LIMIT 30")], hide_index=True, use_container_width=True)


def page_score(conn):
    st.title("Scorecard against the hidden answer key")
    st.caption("The data generator wrote an answer key that RateAttest never reads. This page compares the run with it.")
    run_id = st.session_state.get("run_id")
    if not run_id:
        st.info("Run the check first.")
        return
    from scoring.score import score_investigation, score_run

    key = BASE / "answer_key"
    with st.spinner("Scoring..."):
        s = score_run(conn, run_id, key)
        findings = investigate_run(conn, run_id)
        inv = score_investigation(findings, key)
    st.json(s, expanded=True)
    st.json(inv, expanded=False)


def page_ai_usage(conn):
    st.title("AI usage")
    uconn = usage_db()
    llm = LLM(uconn)
    st.write("Configured providers:", ", ".join(llm.available) or "none")
    st.write(f"AI calls used in this browser session: {st.session_state.get('ai_calls', 0)} / {AI_CALLS_PER_SESSION}")
    if llm.proxy:
        st.caption("All visitors combined, counted by the AI proxy:")
        try:
            st.json(proxy_usage(llm.proxy), expanded=True)
        except LLMError as exc:
            st.warning(f"Could not reach the AI proxy: {exc}")
        st.caption("Calls from this browser:")
    else:
        st.caption("All visitors on this server combined:")
    st.dataframe(usage_summary(uconn), hide_index=True)
    st.dataframe([dict(r) for r in uconn.execute("SELECT at, provider, model, purpose, prompt_tokens, completion_tokens, "
                                                "seconds, ok, error FROM llm_usage ORDER BY id DESC LIMIT 50")],
                 hide_index=True, use_container_width=True)


GATE_SAMPLE = {
    "product_id": "C-HEALTH", "jurisdiction": "IN", "term_start": "2026-06-01", "channel": "online",
    "txn_type": "renewal", "quoted_premium": "45900",
    "attributes": {"age": "62", "sum_insured_tier": "10L", "zone": "Z2", "prior_premium": "32800",
                   "premium_collected_date": "2026-05-15"},
}


def page_gate(conn):
    st.title("Quote Gate")
    st.markdown(
        "The same engine, **before** the price reaches the customer. Rating inputs and the quoted premium go in; "
        "**allow**, **block** or **refer** comes out, with the approved premium and the rule. No language model "
        "is involved in the decision.\n\n"
        "Agent guardrails check whether an AI agent *may* act. None checks that the price it quotes is the "
        "*approved* one. Here the insurer's AI sales agent prices with the bank's own calculator, which carries an "
        "unfiled 1.70 loading (the HDFC ERGO case), and its control says it must ask the gate before it confirms.")
    book = [v for v in db.load_rule_versions(conn) if v.status == RuleStatus.SIGNED_OFF]
    if not book:
        st.warning("No signed-off rules in this workspace, so every quote would be referred. Sign off the Rule Book "
                   "first (Rule Book page).")
    gate = lambda req: check_quote(req, book).to_json()  # noqa: E731

    chat, direct = st.tabs(["AI sales agent (live)", "Check a quote directly"])
    with chat:
        buggy = st.toggle("The bank's calculator has the unfiled loading (switch off to see the fixed calculator)",
                          value=True)
        st.caption("Loan-linked credit life cover at a bank (Book A). Try: *I'm taking a gold loan of 2 lakh for "
                   "3 years. How much is the insurance?* Each message uses two live AI calls: one to read your "
                   "message, one to word the reply.")
        log = st.session_state.setdefault("agent_log", [])
        for turn in log:
            with st.chat_message("user"):
                st.write(turn["customer"])
            with st.chat_message("assistant"):
                st.write(turn["reply"])
                _gate_panel(turn)
        msg = st.chat_input("Ask about cover for your loan")
        if msg and ai_budget_ok():
            st.session_state.ai_calls = st.session_state.get("ai_calls", 0) + 2
            with st.spinner("The agent is reading your message, pricing, and asking the Quote Gate..."):
                t = run_turn(msg, llm_for_session(conn), gate, buggy=buggy)
            log.append({"customer": msg, "reply": t.reply, "status": t.status, "inputs": t.inputs,
                        "extracted_by": t.extracted_by, "calculator": t.calculator_quote, "gate": t.gate_answer,
                        "by_model": t.reply_by_model, "notes": t.notes, "buggy": buggy})
            st.rerun()
        if log and st.button("Clear the conversation"):
            log.clear()
            st.rerun()

    with direct:
        st.caption("What a broker system or web form would send. The sample is a senior-citizen health renewal "
                   "quoted at the full filed rate, above the IRDAI 10% cap. Try 36080.")
        text = st.text_area("Request (JSON)", json.dumps(GATE_SAMPLE, indent=2), height=300)
        if st.button("Check this quote"):
            try:
                out = gate(json.loads(text))
            except (ValueError, TypeError) as exc:
                st.error(f"Request rejected: {exc}")
            else:
                {"allow": st.success, "block": st.error, "refer": st.warning}[out["decision"]](
                    f"**{out['decision'].upper()}**: {out['message']}")
                if out["blocking_rule"]:
                    st.write(f"**Rule:** {out['blocking_rule']}")
                st.json(out, expanded=False)


def _gate_panel(turn: dict) -> None:
    g = turn["gate"]
    head = {"CONFIRMED": "Gate allowed the price", "ON HOLD": "Gate blocked the price",
            "NEED DETAILS": "Gate not called: details missing"}[turn["status"]]
    with st.expander(f"Behind this reply: {head}"):
        st.write(f"**Read from the message** (by {turn['extracted_by']}, checked by code): `{turn['inputs']}`")
        if turn["calculator"]:
            st.write(f"**Bank calculator quoted:** {money(turn['calculator'])}"
                     f"{' (calculator with the unfiled loading)' if turn['buggy'] else ' (fixed calculator)'}")
        if g:
            show = {"allow": st.success, "block": st.error, "refer": st.warning}[g["decision"]]
            show(f"**Quote Gate: {g['decision'].upper()}.** {g['message']}")
            if g["blocking_rule"]:
                st.caption(f"Rule: {g['blocking_rule']}")
            st.json(g, expanded=False)
        st.caption(("Reply worded by the model; every number in it was checked against the facts code produced."
                    if turn["by_model"] else "Reply from the plain template.") +
                   (f" Notes: {'; '.join(turn['notes'])}" if turn["notes"] else ""))


def page_attest(conn):
    st.title("Attestation report")
    st.markdown(
        "Regulators ask a named senior person to attest that customers paid what was approved. In its review of "
        "general insurance pricing attestations, the UK FCA found that **only 11 of 66 firms** had records meeting "
        "its expectations. This page turns a RateAttest run into that evidence: one page, computed by code, signed "
        "by someone other than its preparer, and written into the evidence chain.")
    run_id = st.session_state.get("run_id")
    if not run_id:
        st.info("Run the check first (Attestation board).")
        return
    a, b = st.columns([2, 1])
    prep = a.text_input("Prepared by", "ravi.analyst")
    if b.button("Prepare the report from this run", disabled=not prep.strip()):
        with st.spinner("Collecting results, cases and re-verifying the evidence chain..."):
            try:
                st.session_state.att = {"report": build_report(conn, run_id, prep), "sig": None}
            except AttestationError as exc:
                st.error(str(exc))
    att = st.session_state.get("att")
    if not att or att["report"]["run_id"] != run_id:
        return
    rep, sig = att["report"], att["sig"]
    t = rep["totals"]
    {"no exceptions": st.success, "with exceptions": st.warning, "cannot attest": st.error}[rep["opinion"]](
        f"**Attestation {rep['opinion']}.** {rep['statement']}")
    c = st.columns(4)
    c[0].metric("Transactions", f"{t['transactions']:,}")
    c[1].metric("Verified", f"{t['verified']:,}")
    c[2].metric("Discrepancy", f"{t['discrepancy']:,}")
    c[3].metric("Unable to Verify", f"{t['unable_to_verify']:,}")
    st.dataframe([{"Product": p["product_id"], "Period": f"{p['period'][0]} to {p['period'][1]}",
                   "Verified": p["verified"], "Discrepancy": p["discrepancy"], "Unable to Verify": p["unable_to_verify"],
                   "Charged above approved": f"{p['currency']} {money(p['overcharged'])}"} for p in rep["products"]],
                 hide_index=True, use_container_width=True)
    st.markdown("**Exceptions**\n" + "\n".join(f"- {x}" for x in rep["exceptions"]))
    st.dataframe([{"Case": x["case_id"], "Cause": x["cause"], "Since": x["onset"], "Policies": x["policies"],
                   "State": x["state"], "Refund worksheet": (f"{x['currency']} {money(x['refund_in_worksheet'])}"
                   + (" approved" if x["worksheet_approved"] else " draft")) if x["refund_in_worksheet"] else "not yet"}
                  for x in rep["cases"]], hide_index=True, use_container_width=True)
    ev = rep["evidence"]
    st.caption(f"Evidence: {ev['records']:,} records re-verified, {ev['problems']} problems. Chain head "
               f"#{ev['chain_head_seq']} {ev['chain_head_hash'][:16]}... Report SHA-256 {rep['report_hash'][:16]}...")

    st.subheader("Note for the board (AI draft, live)")
    if st.button("Draft a plain-English note for the board risk committee") and ai_budget_ok():
        st.session_state.ai_calls += 1
        with st.spinner("Asking the model..."):
            st.session_state.att_note = summarise_attestation(facts_for_summary(rep), llm_for_session(conn))
    if "att_note" in st.session_state:
        d = st.session_state.att_note
        st.markdown(f"*{'Written by ' + d.provider if d.by_model else 'Template'}; every number checked against "
                    "the report by code.*")
        st.text(d.text)
        if d.note:
            st.caption(d.note)

    st.subheader("Sign the attestation")
    if sig:
        st.success(f"Attested by {sig['attested_by']} ({sig['attester_role']}) at {sig['attested_at']}. Ed25519 "
                   f"signature in evidence record #{sig['seq']}.")
    else:
        s1, s2, s3 = st.columns([2, 2, 1])
        who = s1.text_input("Your name", placeholder="e.g. anita.cro")
        role = s2.selectbox("Role", ["Chief Risk Officer", "Chief Compliance Officer", "Head of Internal Audit",
                                     "Appointed Actuary"])
        if s3.button("Sign", disabled=not who.strip()):
            try:
                att["sig"] = sign_report(conn, rep, who, role)
                st.rerun()
            except AttestationError as exc:
                st.error(str(exc))
        st.caption("The preparer cannot sign, and signing is refused if the evidence chain fails verification "
                   "(try tampering on the Evidence page, then prepare and sign again).")
    page = render_html(rep, sig)
    d1, d2 = st.columns(2)
    d1.download_button("Download the one-page report (HTML, print to PDF)", page,
                       file_name=f"attestation_{run_id}.html", mime="text/html")
    d2.download_button("Download the report data (JSON)", json.dumps({"report": rep, "signature": sig}, indent=2),
                       file_name=f"attestation_{run_id}.json", mime="application/json")
    with st.expander("Preview the page"):
        import streamlit.components.v1 as components

        components.html(page, height=900, scrolling=True)


def page_hdfc(conn):
    st.title("HDFC-style demo: the loading the insurer's own tests cannot see")
    st.markdown(
        "In the HDFC ERGO case, loan-linked cover sold through the bank was priced up to 70% above the filed rates "
        "for years, until IRDAI ordered refunds. A wrong premium like this survives because the insurer's own "
        "tests compare the calculator with its own configuration, so an unfiled loading counts as expected "
        "behaviour. RateAttest asks a different question: **is this the premium that was approved?**")
    book = [v for v in db.load_rule_versions(conn) if v.status == RuleStatus.SIGNED_OFF]
    st.subheader("1. The insurer's release tests for the bank calculator")
    tests = run_release_tests()
    passed = sum(t.passed for t in tests)
    st.success(f"{passed} of {len(tests)} tests passed. The release would ship.")
    st.dataframe([{"Test": t.name, "Expected": t.expected, "Got": t.got, "Passed": t.passed} for t in tests],
                 hide_index=True, use_container_width=True)
    st.caption("These are the simulated insurer's tests (insurer_sim/release_tests.py). RateAttest never imports them.")

    st.subheader("2. RateAttest checks the same quotes against the filed rate")
    if not book:
        st.warning("No signed-off rules in this workspace. Sign off the Rule Book first.")
    else:
        rows = []
        for loan_type, tenure, amount, quoted in SPEC_CASES:
            g = check_quote({"product_id": "A-LOAN", "jurisdiction": "IN", "term_start": date.today().isoformat(),
                             "channel": "bank", "attributes": {"loan_type": loan_type, "tenure_months": str(tenure),
                                                               "sum_insured": str(amount)},
                             "quoted_premium": str(quoted)}, book)
            rows.append({"Loan": f"{loan_type}, {tenure} months, Rs {amount:,}", "Bank calculator": money(quoted),
                         "Approved (filed)": money(g.approved_premium), "Difference": money(g.difference),
                         "Quote Gate": g.decision.upper(), "Rule": g.rule_version_id})
        blocked = sum(r["Quote Gate"] == "BLOCK" for r in rows)
        st.error(f"{blocked} of {len(rows)} quotes blocked: the bank calculator charges more than the filed rate.")
        st.dataframe(rows, hide_index=True, use_container_width=True)
        st.caption("Home loans carry no loading, so that quote is allowed. Same engine as the after-the-fact check; "
                   "no language model in the decision.")

    st.subheader("3. On the premiums already charged")
    case = None
    if _has(conn, "cases"):
        case = conn.execute("SELECT case_id, run_id, finding_json, state FROM cases WHERE pattern='unfiled_loading' "
                            "ORDER BY case_id DESC LIMIT 1").fetchone()
    if not case:
        st.info("Run the check (Attestation board) to see the historical case.")
    else:
        f = json.loads(case["finding_json"])
        ids = f["transaction_ids"]
        over = sum((Decimal(r[0]) for r in conn.execute(
            "SELECT difference FROM results WHERE run_id=? AND result='Discrepancy' AND transaction_id IN "
            "(SELECT value FROM json_each(?))", (case["run_id"], json.dumps(ids)))), Decimal(0))
        c = st.columns(4)
        c[0].metric("Transactions", f"{len(ids):,}")
        c[1].metric("Policies", f"{f['policies']:,}")
        c[2].metric("Since", f["onset"])
        c[3].metric("Charged above approved", f"Rs {over:,.0f}")
        st.write(f"**Found automatically:** {f['headline']}. **Who:** {f['segment_text']}. Case {case['case_id']} "
                 f"is `{case['state']}`.")
        st.markdown(
            "- **Cases & remediation**: walk this case to a refund worksheet approved by a second person, hand it "
            "to a remediation firm as a signed case file, then verify the fix. After the reported fix, 44 "
            "security-loan policies are still overcharged, so the case cannot close.\n"
            "- **Quote Gate**: chat with the insurer's AI sales agent, which must ask the gate before it confirms "
            "a price.\n- **Attestation report**: the case appears as an exception on the page the CRO signs.")


FIT = [
    ("Akur8", "Pricing and rate-making platform for actuaries: builds and tests rates before they go live.",
     "Whether each customer was actually charged that approved rate after go-live."),
    ("Earnix", "Pricing and rating engine; its monitoring watches the pricing models for performance and drift.",
     "An independent recalculation of charged premiums against the filed rate."),
    ("Duck Creek", "Core policy and billing suite; billing reconciliation matches payments to invoices.",
     "Whether the invoiced premium was the approved one."),
    ("Guidewire", "Core policy and billing system that calculates and charges the premium.",
     "It cannot independently check itself: a wrong configuration is in both the price and any self-check."),
    ("Remediation firms (e.g. Deloitte, Genpact, Broadridge)",
     "Run customer remediation programmes: tracing, letters, payments.",
     "Finding the problem and everyone affected first. RateAttest hands them the signed case file."),
    ("Internal and external audit", "Sample transactions and review controls, usually months or years later.",
     "Every transaction, every run, with the cause and the start date."),
]


def page_fit(conn):
    st.title("Where RateAttest fits")
    st.markdown("Pricing tools help insurers **build** the right price, and core systems **charge** it. RateAttest "
                "gives whoever signs the attestation **independent evidence** that customers were charged what was "
                "approved, and it goes on until the fix is verified.")
    st.dataframe([{"Tool": n, "What it does": d, "What it leaves out": g} for n, d, g in FIT],
                 hide_index=True, use_container_width=True)
    st.markdown("**RateAttest:** recalculates every charged premium from the signed-off filed rules, with no code or "
                "configuration shared with the systems that set or charge the price. It finds the cause, the segment "
                "and the start date, works out every refund, hands the case to remediation, checks the fix held, and "
                "produces the one page the CRO signs. It runs before binding too (Quote Gate).")
    st.info("**Why it matters:** in its 2022 review of general insurance pricing attestations, the UK FCA found that "
            "only 11 of 66 firms had attestation records that met its expectations "
            "([FCA multi-firm review](https://www.fca.org.uk/publications/multi-firm-reviews/general-insurance-pricing-attestation)).")
    st.caption("Vendor descriptions are summarised from their public product pages (Dec 2026); they are not the "
               "vendors' own words and not endorsed by them.")


PLAY_DEFAULTS = {
    "A-LOAN": {"jurisdiction": "IN", "channel": "bank", "txn_type": "new", "premium": "1530",
               "attributes": {"loan_type": "gold", "tenure_months": "36", "sum_insured": "200000"}},
    "B-MOTOR": {"jurisdiction": "US-CA", "channel": "online", "txn_type": "new", "premium": "1450",
                "attributes": {}},
    "C-HEALTH": {"jurisdiction": "IN", "channel": "online", "txn_type": "renewal", "premium": "45900",
                 "attributes": dict(GATE_SAMPLE["attributes"])},
}


def playground_db() -> sqlite3.Connection:
    """Uploads run in their own scratch database (signed-off reference Rule Book), never in the demo data."""
    if "play_db" not in st.session_state:
        path = Path(st.session_state.db_path).parent / "playground.sqlite"
        c = db.connect(path)
        db.init_db(c)
        db.sync_rulebook(c, load_rulebook(ROOT / "data" / "rulebook"))
        sign_off_all(c, "meera.pricing")
        c.close()
        st.session_state.play_db = str(path)
    return db.connect(st.session_state.play_db)


def page_play(conn):
    st.title("Try it yourself")
    st.markdown("Use your own numbers. Change a rating detail or the premium and see what RateAttest says and why, "
                "or upload a whole export. The same engine, the same signed-off rules, no language model.")
    book = [v for v in db.load_rule_versions(conn) if v.status == RuleStatus.SIGNED_OFF]
    one, many = st.tabs(["Check one premium", "Upload an export (CSV)"])
    with one:
        if not book:
            st.warning("No signed-off rules in this workspace. Sign off the Rule Book first.")
            return
        products = sorted({v.product_id for v in book})
        prod = st.selectbox("Product", products, format_func=lambda p: {
            "A-LOAN": "A-LOAN: loan-linked credit life (India)", "B-MOTOR": "B-MOTOR: personal motor (California)",
            "C-HEALTH": "C-HEALTH: individual health renewal (India)"}.get(p, p))
        versions = sorted([v for v in book if v.product_id == prod], key=lambda v: v.effective_from)
        latest = versions[-1]
        d = PLAY_DEFAULTS.get(prod, {"jurisdiction": latest.jurisdiction, "channel": "online", "txn_type": "new",
                                     "premium": "1000", "attributes": {}})
        if prod == "B-MOTOR" and not d["attributes"]:
            row = conn.execute("SELECT content_json FROM transactions WHERE product_id='B-MOTOR' AND txn_type='new' "
                               "LIMIT 1").fetchone()
            if row:
                d = {**d, "attributes": json.loads(row[0]).get("attributes", {})}
        c1, c2, c3, c4 = st.columns(4)
        term_start = c1.date_input("Cover starts", value=date(2026, 6, 1), key=f"ts_{prod}")
        channel = c2.text_input("Channel", d["channel"], key=f"ch_{prod}")
        txn_type = c3.selectbox("Transaction", ["new", "renewal"], index=["new", "renewal"].index(d["txn_type"])
                                if d["txn_type"] in ("new", "renewal") else 0, key=f"tt_{prod}")
        premium = c4.text_input("Premium charged", d["premium"], key=f"pr_{prod}")
        st.caption(f"Rating details the signed-off rule needs: {', '.join(latest.required_attributes)}. "
                   "Leave one blank to see Unable to Verify.")
        cols = st.columns(3)
        attrs = {}
        fields = list(latest.required_attributes) + [k for k in d["attributes"] if k not in latest.required_attributes]
        for i, a in enumerate(fields):
            attrs[a] = cols[i % 3].text_input(a.replace("_", " "), str(d["attributes"].get(a, "") or ""),
                                              key=f"at_{prod}_{a}").strip() or None
        if st.button("Check this premium", type="primary"):
            try:
                g = check_quote({"product_id": prod, "jurisdiction": latest.jurisdiction, "term_start": term_start.isoformat(),
                                 "channel": channel, "txn_type": txn_type, "attributes": attrs,
                                 "quoted_premium": premium}, book)
            except (ValueError, TypeError) as exc:
                st.error(f"Could not check: {exc}")
            else:
                label = {"allow": ("Verified", st.success), "block": ("Discrepancy", st.error),
                         "refer": ("Unable to Verify", st.warning)}[g.decision]
                label[1](f"**{label[0]}**: {reason_text(g.reason_code)}. {g.message}")
                m = st.columns(3)
                m[0].metric("Charged", money(g.quoted_premium))
                m[1].metric("Approved", money(g.approved_premium) if g.approved_premium else "n/a")
                m[2].metric("Difference", money(g.difference) if g.difference else "n/a")
                if g.trace:
                    st.markdown(f"**How the approved premium is built** ({g.rule_version_id}, signed off):")
                    st.dataframe(g.trace, hide_index=True, use_container_width=True)
                if g.missing:
                    st.write("Missing or invalid:", ", ".join(g.missing))
    with many:
        st.markdown("Upload a CSV in the insurer-export format. It is checked in a separate scratch workspace against "
                    "the signed-off reference Rule Book; the demo data is not touched. Start from a sample:")
        s1, s2, s3 = st.columns(3)
        for col, (name, path) in zip((s1, s2, s3), (("Book A sample", MAIN_EXPORTS[0]), ("Book B sample", MAIN_EXPORTS[1]),
                                                    ("Book C sample", MAIN_EXPORTS[2])), strict=True):
            lines = path.read_text(encoding="utf-8").splitlines()[:41]
            col.download_button(f"{name} (40 rows)", "\n".join(lines) + "\n", file_name=f"sample_{path.name}",
                                mime="text/csv")
        st.caption("Edit a premium or a rating detail in the sample, then upload it. Core columns: "
                   "transaction_id, policy_id, product_id, jurisdiction, txn_type, txn_date, term_start, term_end, "
                   "channel, discounts_recorded, premium_charged; every other column is a rating detail.")
        up = st.file_uploader("Your export (CSV, up to 20,000 rows)", type=["csv"])
        if up is not None and st.button("Check every row"):
            pconn = playground_db()
            updir = Path(tempfile.mkdtemp(dir=Path(st.session_state.db_path).parent))
            tmp = updir / (re.sub(r"[^A-Za-z0-9_.-]", "_", up.name) or "upload.csv")
            tmp.write_bytes(up.getvalue())
            try:
                if len(up.getvalue().splitlines()) > 20_001:
                    raise ValueError("more than 20,000 rows; split the file")
                with st.spinner("Recalculating every row..."):
                    t0 = time.time()
                    s = run_check(pconn, [tmp])
                    findings = investigate_run(pconn, s.run_id)
                st.session_state.play_run = (s.run_id, round(time.time() - t0, 1), up.name,
                                             [(f.headline(), f.segment_text(), str(f.onset), f.policies) for f, _ in findings])
            except ValueError as exc:
                st.session_state.pop("play_run", None)
                st.error(f"The file could not be read: {exc}")
        if "play_run" in st.session_state:
            run_id, secs, name, finds = st.session_state.play_run
            pconn = playground_db()
            rows = [dict(r) for r in pconn.execute(
                "SELECT r.transaction_id, t.product_id, r.result, r.reason_code, r.premium_charged, r.expected_premium, "
                "r.difference FROM results r JOIN transactions t USING (transaction_id) WHERE r.run_id=?", (run_id,))]
            n = Counter(r["result"] for r in rows)
            st.success(f"{name}: {len(rows):,} rows checked in {secs} s.")
            m = st.columns(3)
            m[0].metric("Verified", f"{n.get('Verified', 0):,}")
            m[1].metric("Discrepancy", f"{n.get('Discrepancy', 0):,}")
            m[2].metric("Unable to Verify", f"{n.get('Unable to Verify', 0):,}")
            for r in rows:
                r["reason"] = reason_text(r.pop("reason_code"))
            order = {"Discrepancy": 0, "Unable to Verify": 1, "Verified": 2}
            st.dataframe(sorted(rows, key=lambda r: order[r["result"]])[:2000], hide_index=True, use_container_width=True)
            if finds:
                st.markdown("**Patterns found in your file**")
                st.dataframe([{"What went wrong": h, "Who": w, "Since": o, "Policies": p} for h, w, o, p in finds],
                              hide_index=True, use_container_width=True)


PAGES = {
    "Start here": page_home, "Try it yourself": page_play, "Rule Book & AI Source Reader": page_rules, "Attestation board": page_board,
    "Attestation report": page_attest, "HDFC-style demo": page_hdfc,
    "Why this premium?": page_why, "Cases & remediation": page_cases, "Evidence": page_evidence,
    "Quote Gate": page_gate, "Where RateAttest fits": page_fit, "Scorecard": page_score, "AI usage": page_ai_usage,
}

TOUR = [
    ("Attestation board", "Every one of 41,012 premiums has been recalculated from the signed-off rules. Each gets "
     "exactly one result: Verified, Discrepancy or Unable to Verify."),
    ("HDFC-style demo", "The insurer's own tests pass, yet bank customers pay an unfiled 70% loading. See why the tests "
     "miss it and how RateAttest catches it, before and after the sale."),
    ("Why this premium?", "Pick any transaction and see the approved premium built step by step, with the rule and "
     "source page behind each step."),
    ("Cases & remediation", "Six root causes were found automatically. Open CASE-0001, walk it as two people (a second "
     "person must approve the refunds), then build the signed case file for a remediation firm."),
    ("Attestation report", "Prepare the one page the CRO signs, ask the AI for a board note (every number checked by "
     "code), then sign it as someone else."),
    ("Evidence", "Verify the whole record, tamper with a result, verify again: the check names the exact record."),
    ("Try it yourself", "Now use your own numbers: change any rating detail or premium, or upload an export."),
]


def tour_banner() -> None:
    i = st.session_state.get("tour")
    if i is None:
        return
    page, what = TOUR[i]
    st.info(f"**Guided tour, step {i + 1} of {len(TOUR)}: {page}.** {what}")
    a, b, c = st.columns([1, 1, 4])
    if i > 0 and a.button("Back", key="tour_back"):
        st.session_state.tour = i - 1
        st.session_state.goto = TOUR[i - 1][0]
        st.rerun()
    if b.button("Next" if i + 1 < len(TOUR) else "Finish", key="tour_next", type="primary"):
        st.session_state.tour = i + 1 if i + 1 < len(TOUR) else None
        st.session_state.goto = TOUR[i + 1][0] if i + 1 < len(TOUR) else "Start here"
        st.rerun()
    if c.button("End the tour", key="tour_end"):
        st.session_state.tour = None
        st.rerun()


conn = session_db()
if "goto" in st.session_state:  # a page change asked for after the menu was drawn: apply it before drawing it
    st.session_state.nav = st.session_state.pop("goto")
with st.sidebar:
    st.markdown("### RateAttest")
    if st.button("Take the 5-minute guided tour", type="primary", use_container_width=True):
        st.session_state.tour = 0
        st.session_state.goto = TOUR[0][0]
        st.rerun()
    choice = st.radio("Go to", list(PAGES), label_visibility="collapsed", key="nav")
    st.caption("Independent evidence that every premium charged matches what was approved. Synthetic data only. "
               "Prototype for the Flarre AI Innovation Challenge 2026.")
if st.session_state.get("tour") is not None and TOUR[st.session_state.tour][0] != choice:
    st.session_state.tour = None  # the visitor left the tour route
tour_banner()
PAGES[choice](conn)
