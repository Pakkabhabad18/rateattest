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
from rateattest.cases import TRANSITIONS, CaseError, CaseManager  # noqa: E402
from insurer_sim.sales_agent import run_turn  # noqa: E402  (the insurer's AI sales agent, for the Quote Gate demo)
from rateattest.evidence import EvidenceLog, verify_evidence  # noqa: E402
from rateattest.gate import check_quote  # noqa: E402
from rateattest.ingest import load_export  # noqa: E402
from rateattest.llm import LLM, LLMError, proxy_usage, usage_summary  # noqa: E402
from rateattest.narrate import letter_for_policy, summarise_case  # noqa: E402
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


def money(x) -> str:
    return f"{Decimal(str(x)):,.2f}" if x not in (None, "") else ""


# --------------------------------------------------------------------------- pages


def page_home(conn):
    st.title("RateAttest")
    st.markdown(
        "**Independent proof that every premium charged matches the approved rate**, and a controlled path to "
        "fix and refund when it doesn't. This prototype runs the real engine on three synthetic insurance books "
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
    st.subheader("How to try it")
    st.markdown("""
1. **Rule Book**: see each approved rule with its source page. Try the **AI Source Reader**: it reads a filed PDF live
   and drafts the rules; the engine checks the draft against the document's own worked example.
2. **Attestation board**: every transaction gets exactly one of *Verified*, *Discrepancy* or *Unable to Verify*.
3. **Why this premium?**: pick any transaction and see the step-by-step recalculation with the rule behind each step.
4. **Cases**: six root causes found automatically. Walk a case through review, refund worksheet, approval by a
   *different* person, fix and verification. Ask the AI for a plain-English summary or a customer letter.
5. **Evidence**: verify the tamper-evident record, then tamper with a result and watch the check catch it.
6. **Quote Gate**: chat with an insurer's AI sales agent. Before it may confirm a price it must ask RateAttest, which
   blocks a quote carrying an unfiled loading.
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
    st.dataframe([{"Product": p, "Result": res, "Reason": reason, "Transactions": n}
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


PAGES = {
    "Start here": page_home, "Rule Book & AI Source Reader": page_rules, "Attestation board": page_board,
    "Why this premium?": page_why, "Cases & remediation": page_cases, "Evidence": page_evidence,
    "Quote Gate": page_gate, "Scorecard": page_score, "AI usage": page_ai_usage,
}

conn = session_db()
with st.sidebar:
    st.markdown("### RateAttest")
    choice = st.radio("Go to", list(PAGES), label_visibility="collapsed")
    st.caption("Synthetic data only. Prototype for the Flarre AI Innovation Challenge 2026.")
PAGES[choice](conn)
