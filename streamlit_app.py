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
from datetime import date, timedelta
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
from rateattest.exposure import compute_exposure, owed_if_stopped_by  # noqa: E402
from rateattest.gate import check_quote, compare_given  # noqa: E402
from rateattest.ingest import validate_export, load_export  # noqa: E402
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


PLAIN = {"Verified": "✅ Matches", "Discrepancy": "❌ Doesn't match", "Unable to Verify": "⚠️ Can't check"}


def reason_text(code: str) -> str:
    return REASON_TEXT.get(code, code.replace("_", " "))


FIELD_LABELS = {
    "loan_type": "loan type", "tenure_months": "loan tenure in months", "tenure_band": "tenure band",
    "sum_insured_tier": "sum insured tier", "sum_insured": "sum insured", "driver_age": "driver age",
    "age_band": "age band", "age_group": "age group", "score_band": "score band", "claims_3y": "claims in 3 years",
    "multi_policy": "multi-policy", "prior_premium": "previous premium", "sale_channel": "sale channel",
    "loan_amount": "loan amount", "txn_type": "transaction type", "txn_date": "transaction date",
    "term_start": "policy start", "premium_collected_date": "collection date",
}
_FIELD_NAME = re.compile(r"\b(" + "|".join(sorted(FIELD_LABELS, key=len, reverse=True)) + r")\b")


def plain_fields(text) -> str:
    """Display only: export column names (loan_type) as words (loan type). Stored data keeps the column names."""
    return _FIELD_NAME.sub(lambda m: FIELD_LABELS[m.group(1)], str(text))


def plain_trace(trace: list[dict]) -> list[dict]:
    return [{k: plain_fields(v) if isinstance(v, str) else v for k, v in row.items()} for row in trace]


def plain_inputs(inputs) -> str:
    items = inputs.items() if isinstance(inputs, dict) else vars(inputs).items()
    return ", ".join(f"{plain_fields(k)}: {v if v is not None else 'not given'}" for k, v in items)


def money(x) -> str:
    return f"{Decimal(str(x)):,.2f}" if x not in (None, "") else ""


HOME, OV, TV, INV, REM, REP, EV, QG, SR, PLAY, GUIDE = (
    "Home", "Results dashboard", "All checked premiums", "Why was this flagged?", "Customer impact & fix",
    "Pricing assurance report", "Verify the evidence", "Check a premium", "Where approved rates come from",
    "Upload my transactions", "How it works")
SECTIONS = {"Home": [HOME], "Check Premiums": [QG, PLAY, TV], "Resolve Issues": [INV, REM],
            "Assurance Report": [REP, EV]}
MORE = [SR, OV, GUIDE]
EXPLAIN = {  # page: (what am I looking at, why does it matter)
    QG: ("Type in a quote. RateAttest works out the approved premium and says PASS, BLOCK or REVIEW.",
         "Stopping a wrong price before the customer pays is cheaper than refunding it later."),
    PLAY: ("Upload a CSV of premiums charged. Every row is checked against the approved rates.",
           "You can test RateAttest on your own numbers, not only on the sample data."),
    TV: ("Every premium in the sample data, checked: Matches, Doesn't match, or Can't check (data missing).",
         "Audits look at samples; customers are charged one by one. Pick a premium that doesn't match to see why."),
    INV: ("One premium that doesn't match: what was charged, what should have been, and why it was flagged.",
          "A difference must be explained before anyone is refunded."),
    REM: ("The issue behind the flagged premium: how many customers it affects, what they are owed, and how it is fixed.",
          "Each refund must be exact, approved by a second person, and actually paid."),
    REP: ("One page summarising every check, open issue and customer impact, for the person who signs off pricing.",
          "Regulators ask a named senior person to confirm customers paid the approved price."),
    EV: ("A tamper-evident record of every check, approval and report.",
         "If anyone changes a result afterwards, this check shows exactly which record."),
}
NEXT = {  # page: (next page, button text)
    HOME: (QG, "Start: check a premium"),
    QG: (TV, "Next: see all checked premiums"), PLAY: (INV, "Next: open one of your rows"),
    TV: (INV, "Next: why was a premium flagged?"), INV: (REM, "Next: customer impact & fix"),
    REM: (REP, "Next: the pricing assurance report"), REP: (EV, "Next: verify the evidence"),
    EV: (HOME, "Back to Home"),
}
WORKFLOW = [  # stage, page, what happens, why, what RateAttest produces
    ("Approved rate", SR, "The filed rate documents become signed-off rule versions, each step cited to its page.",
     "Without an approved basis nothing can be verified.", "Signed-off, frozen rule versions."),
    ("Verification", TV, "Every premium charged is recalculated from the rule in force on its date.",
     "Audits sample; customers are charged one by one.", "Verified, Discrepancy or Unable to Verify for each one."),
    ("Discrepancy", INV, "A premium no approved combination produces is a Discrepancy, with the blocking rule.",
     "A difference must be explained, not averaged away.", "The approved vs charged premium and the calculation."),
    ("Investigation", INV, "Discrepancies are grouped into a likely cause, segment and start date.",
     "Regulators ask why, since when and who else.", "A suggested root cause a person confirms or rejects."),
    ("Customer impact", REM, "Code works out what each affected customer is owed, with interest if set.",
     "Refunds must be exact per customer.", "A refund worksheet, per policy."),
    ("Remediation", REM, "A second person approves; the fix and the refunds paid are checked.",
     "Fixes and payments often fail silently.", "Approval, fix check and payment reconciliation."),
    ("Evidence", EV, "Every result, rule and decision is hash-chained; approvals are signed.",
     "The proof must survive an audit and tampering.", "A verifiable evidence record."),
    ("Attestation", REP, "One page for the CRO or compliance, signed by a different person.",
     "A named senior person attests to regulators.", "A signed pricing assurance report."),
]


def cur_money(cur: str, x) -> str:
    """Display only: Rs amounts in Indian grouping (1,58,67,729.00), USD as $. Values stay Decimal elsewhere."""
    if x in (None, ""):
        return "n/a"
    d = Decimal(str(x)).quantize(Decimal("0.01"))
    if cur != "INR":
        return f"{'$' if cur == 'USD' else cur + ' '}{d:,.2f}"
    sign, d = ("-" if d < 0 else ""), abs(d)
    whole, frac = f"{d:.2f}".split(".")
    head_, tail = whole[:-3], whole[-3:]
    groups = []
    while len(head_) > 2:
        groups.insert(0, head_[-2:])
        head_ = head_[:-2]
    return f"{sign}₹{','.join([g for g in [head_, *groups] if g] + [tail]) if head_ or groups else tail}.{frac}"


def goto(page: str, **state) -> None:
    """Move to another page (applied before the menu is drawn on the next run)."""
    st.session_state.update(state)
    st.session_state.goto = page
    st.rerun()


def head(title: str, purpose: str) -> None:
    st.title(title)
    what, why = EXPLAIN.get(title, (purpose, ""))
    st.markdown(f"{what}" + (f"  \n<span style='color:#5f6b7a'>**Why it matters:** {why}</span>" if why else ""),
                unsafe_allow_html=True)


def currency_of(conn) -> dict:
    return {r[0]: json.loads(r[1])["currency"] for r in conn.execute("SELECT product_id, content_json FROM rule_versions")}


def workflow_strip(key: str) -> None:
    cols = st.columns(len(WORKFLOW))
    for i, (col, (stage, page, *_)) in enumerate(zip(cols, WORKFLOW, strict=True)):
        if col.button(f"{i + 1}. {stage}", key=f"{key}_{i}", use_container_width=True, help=f"Open {page}"):
            goto(page)


# --------------------------------------------------------------------------- pages


def page_overview(conn):
    st.title("RateAttest")
    st.markdown("#### Independently verifies that the premiums charged to customers match the approved rates, "
                "investigates discrepancies, tracks remediation and produces evidence for pricing assurance.")
    st.warning("**Demonstration environment.** Three synthetic insurance books with errors planted from public "
               "enforcement cases. No real customers. Your actions stay in your browser session.", icon="🧪")
    a, b, c = st.columns(3)
    if a.button("Start the guided demo (3 min)", type="primary", use_container_width=True):
        goto(TOUR[0][0], tour=0)
    if b.button("Explore a discrepancy", use_container_width=True):
        goto(INV, inv_source="demo", inv_tid="A-T0000001")
    if c.button("Test a premium in the Quote Gate", use_container_width=True):
        goto(QG)
    run_id = st.session_state.get("run_id")
    if not run_id:
        st.info("Nothing has been checked in this workspace yet. Open \"All checked premiums\" and run the check.")
        return
    rows = load_run_data(st.session_state.db_path, run_id, os.path.getmtime(st.session_state.db_path))
    products = sorted({r["product_id"] for r in rows})
    sel = st.multiselect("Products", products, default=products, help="Filters every number and chart below")
    rows = [r for r in rows if r["product_id"] in sel]
    n = Counter(r["result"] for r in rows)
    cur = currency_of(conn)
    over = Counter()
    for r in rows:
        if r["result"] == "Discrepancy" and r["difference"] and Decimal(r["difference"]) > 0:
            over[cur.get(r["product_id"], "")] += Decimal(r["difference"])
    k = st.columns([2, 1, 1, 1])
    k[0].metric("Discrepancies found", f"{n.get('Discrepancy', 0):,}", help=f"Out of {len(rows):,} premiums checked")
    k[1].metric("Verified", f"{n.get('Verified', 0):,}")
    k[2].metric("Unable to Verify", f"{n.get('Unable to Verify', 0):,}")
    k[3].metric("Coverage", f"{(n.get('Verified', 0) + n.get('Discrepancy', 0)) / max(len(rows), 1):.1%}",
                help="Share of premiums that could be recalculated")
    st.markdown("**Potential customer impact** (charged above the approved premium, before refund rules): "
                + (" and ".join(cur_money(c, v) for c, v in sorted(over.items())) if over else "none"))
    import pandas as pd

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Verification results**")
        st.bar_chart(pd.DataFrame({"Transactions": [n.get(x, 0) for x in ("Verified", "Discrepancy", "Unable to Verify")]},
                                  index=["Verified", "Discrepancy", "Unable to Verify"]), horizontal=True, height=200)
    with c2:
        st.markdown("**Discrepancies by product**")
        dp = Counter(r["product_id"] for r in rows if r["result"] == "Discrepancy")
        st.bar_chart(pd.DataFrame({"Discrepancies": [dp.get(p, 0) for p in sel]}, index=sel), horizontal=True,
                     height=200)
    cases = [c for c in CaseManager(conn).list() if c.run_id == run_id and c.product_id in sel] if _has(conn, "cases") else []
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("**Discrepancies by suggested cause**")
        if cases:
            st.bar_chart(pd.DataFrame({"Transactions": [len(c.finding["transaction_ids"]) for c in cases]},
                                      index=[c.finding["headline"].split(":")[0] for c in cases]), horizontal=True,
                         height=240)
    with c4:
        st.markdown("**Remediation cases by status**")
        if cases:
            sc = Counter(stage_of(c.state)[1] for c in cases)
            st.bar_chart(pd.DataFrame({"Cases": list(sc.values())}, index=list(sc.keys())), horizontal=True, height=240)
    st.markdown("##### How it works: click a stage")
    workflow_strip("ov")


def page_start(conn):
    st.title("Are customers paying the right premium?")
    st.markdown("#### Insurers get their rates approved, but the price a customer is actually charged passes through "
                "banks, agents and several systems, and sometimes it is wrong.")
    st.markdown("**RateAttest checks whether customers are charged the correct insurance premium, identifies "
                "overcharges and helps track their correction with verifiable evidence.**")
    st.caption("🧪 Demonstration environment: synthetic data, no real customers. Anything you do stays in your browser.")
    st.write("")
    a, b, c = st.columns(3)
    with a:
        if st.button("Check a Premium", type="primary", use_container_width=True):
            goto(QG)
        st.caption("Type in a quote and get PASS or BLOCK, with the reason.")
    with b:
        if st.button("Upload My Transactions", use_container_width=True):
            goto(PLAY)
        st.caption("Check your own CSV. A sample file and the format are provided.")
    with c:
        if st.button("Explore a Sample Investigation", use_container_width=True):
            goto(INV, inv_source="demo", inv_tid="A-T0000001")
        st.caption("See one overcharge, why it happened and who else is affected.")
    run_id = st.session_state.get("run_id")
    if run_id:
        n = dict(conn.execute("SELECT result, COUNT(*) FROM results WHERE run_id=? GROUP BY result", (run_id,)).fetchall())
        cases = conn.execute("SELECT COUNT(*) FROM cases WHERE run_id=?", (run_id,)).fetchone()[0] if _has(conn, "cases") else 0
        st.divider()
        st.markdown("##### What RateAttest found in the sample data")
        st.markdown(f"Of **{sum(n.values()):,}** premiums charged across three synthetic insurance products, "
                    f"**{n.get('Discrepancy', 0):,}** did not match the approved rate. They trace back to **{cases} "
                    "issues**, such as a bank adding an unapproved 70% loading since 2017.")
    st.write("")
    if st.button("Or take the 3-minute guided tour"):
        goto(TOUR[0][0], tour=0)
    with st.expander("How it works, in five steps"):
        st.markdown("1. **Check premiums**: every premium is recalculated from the approved rates.\n"
                    "2. **Find a problem**: premiums that don't match are flagged with the reason.\n"
                    "3. **Understand the impact**: similar problems are grouped, and the customers affected and what "
                    "they are owed are worked out.\n"
                    "4. **Resolve the issue**: a reviewer confirms the cause, a second person approves the refunds, "
                    "then the fix and the payments are checked.\n"
                    "5. **Verify the evidence**: a senior person signs the pricing assurance report, backed by a "
                    "record nobody can quietly change.\n\n"
                    "AI helps read rate documents and draft letters. It never calculates a premium or approves a refund.")


def page_guide(conn):
    head(GUIDE, "The product in one page: each stage, why it matters, what it produces, and the real cases behind it.")
    workflow_strip("gd")
    for i, (stage, page, what, why, out) in enumerate(WORKFLOW):
        nxt = WORKFLOW[i + 1][0] if i + 1 < len(WORKFLOW) else "the regulator or board"
        with st.expander(f"{i + 1}. {stage}  ({page})", expanded=i == 0):
            st.markdown(f"- **What happens:** {what}\n- **Why:** {why}\n- **RateAttest produces:** {out}\n"
                        f"- **Next:** {nxt}")
            if st.button(f"Open {page}", key=f"gdo_{i}"):
                goto(page)
    t1, t2, t3, t4, t5 = st.tabs(["The HDFC story", "Where RateAttest fits", "Scorecard", "AI: what it does", "Demo settings"])
    with t1:
        page_hdfc(conn)
    with t2:
        page_fit(conn)
    with t3:
        page_score(conn)
    with t4:
        st.markdown(
            "- **Does:** maps where the rules sit in a filed PDF (code copies the values); reads a customer's message "
            "for the sales agent; drafts case summaries, letters and the board note.\n"
            "- **Does not:** calculate any premium, refund, interest or total, or approve anything. A person signs off "
            "every rule; a second person approves every refund. AI text with a number the code did not compute is "
            f"rejected.\n- Live: Sarvam, with Gemini as fallback. {AI_CALLS_PER_SESSION} AI calls per browser session.")
        page_ai_usage(conn)
    with t5:
        st.write("Start from unsigned rules and nothing run, to try the whole flow yourself.")
        if st.button("Start from scratch (unsigned rules, nothing run)"):
            reset_workspace(fresh=True)
            st.rerun()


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
    head(SR, "Where approved rates come from: the signed-off Rule Book (each step cited to its page), and the AI "
             "Source Reader, which drafts rules from a filed PDF for a person to check and sign off.")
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
    st.warning("**Extracted is not verified.** What the AI reads is a *draft*. RateAttest never verifies a premium "
               "against a draft; only rules a person has signed off are used.", icon="⚠️")
    src_kind = st.radio("Document", ["A filed document in the demo", "Upload your own PDF"], horizontal=True)
    if src_kind.startswith("A filed"):
        doc = st.selectbox("Filed document", list(DOCUMENTS))
        pdf_path = ROOT / "data" / "sources" / doc
        cols = DOCUMENTS[doc]
        st.download_button("Download this PDF", pdf_path.read_bytes(), file_name=doc, mime="application/pdf")
    else:
        st.caption("PDF with selectable text (not a scan), up to 5 MB and 20 pages. Rate grids laid out as plain "
                   "columns read best. Tip: download a demo PDF, then upload it to see the same result.")
        pdf_up = st.file_uploader("Rate document (PDF)", type=["pdf"])
        book = st.selectbox("Which export columns does it price?", ["Book A (loan type, tenure in months, sum insured)",
                                                                   "Book B (motor rating factors)"])
        cols = DOCUMENTS["bookA_filed_rate_schedule.pdf" if book.startswith("Book A") else "bookB_rate_manual_v1.pdf"]
        if pdf_up is None:
            return
        data = pdf_up.getvalue()
        if len(data) > 5_000_000 or not data.startswith(b"%PDF"):
            st.error("That is not a PDF under 5 MB. Nothing was read.")
            return
        pdf_path = Path(tempfile.mkdtemp(dir=Path(st.session_state.db_path).parent)) / "upload.pdf"
        pdf_path.write_bytes(data)
        try:
            from rateattest.source_reader import read_pdf

            layout = read_pdf(pdf_path)
        except Exception as exc:  # noqa: BLE001  (a broken or encrypted PDF must give a message, not a crash)
            st.error(f"The PDF could not be read: {exc}")
            return
        if len(layout) > 20:
            st.error(f"{len(layout)} pages; the limit is 20.")
            return
        words = sum(len(pg["text"].split()) for pg in layout)
        n_tab = sum(len(pg["tables"]) for pg in layout)
        (st.success if words > 50 else st.error)(
            f"Read {len(layout)} pages, {words:,} words, {n_tab} table(s) found by the layout pass.")
        if words <= 50:
            st.write("Almost no text: is it a scanned image? Scans need OCR, which this prototype does not do.")
            return
        if n_tab == 0:
            st.warning("No rate table was recognised. The AI may still find rates in the text, but expect gaps.")
        with st.expander("What the layout pass extracted, page by page (before any AI)"):
            for pg in layout:
                st.markdown(f"**Page {pg['page']}**")
                st.text(pg["text"][:1500])
                for t in pg["tables"]:
                    st.dataframe(t, hide_index=True)
    if st.button("Read it with AI now") and ai_budget_ok():
        llm = llm_for_session(conn)
        if llm is None:
            st.error("No AI key is configured on this server.")
            return
        with st.spinner("Reading the document: worked examples, then two independent rule maps (under a minute)..."):
            try:
                res = read_source(pdf_path, cols, llm, versions)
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
    head(TV, "Every premium charged, recalculated from the signed-off rule in force on its date. Each gets exactly one "
              "result. Search, filter, sort, and open any transaction.")
    run_id = st.session_state.get("run_id")
    with st.expander("Run the check again on the insurer's exports"):
        rerun = st.button("Run the check now (about 10 s)")
    if rerun:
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
    f1, f2, f3, f4 = st.columns([1, 1, 1, 2])
    prod = f1.selectbox("Product", ["all", *sorted({r["product_id"] for r in rows})])
    result = f2.selectbox("Result", ["Discrepancy", "Unable to Verify", "Verified", "all"],
                          format_func=lambda x: PLAIN.get(x, x))
    reasons = sorted({reason_text(r["reason_code"]) for r in rows})
    why = f3.selectbox("Reason", ["all", *reasons])
    q = f4.text_input("Search transaction or customer (policy) reference", placeholder="e.g. A-T0000001 or A0000001")
    sel = [r for r in rows if (prod == "all" or r["product_id"] == prod) and (result == "all" or r["result"] == result)
           and (why == "all" or reason_text(r["reason_code"]) == why)
           and (not q.strip() or q.strip().upper() in r["transaction_id"].upper() or q.strip().upper() in r["policy_id"].upper())]
    st.caption(f"{len(sel):,} transactions match. Click a column header to sort.")
    view = [{"Transaction": r["transaction_id"], "Customer (policy)": r["policy_id"], "Product": r["product_id"],
             "Date": r["txn_date"], "Result": PLAIN.get(r["result"], r["result"]), "Reason": reason_text(r["reason_code"]),
             "Charged": r["premium_charged"], "Approved": r["expected_premium"], "Difference": r["difference"]}
            for r in sel[:2000]]
    st.dataframe(view, hide_index=True, use_container_width=True)
    if sel:
        o1, o2 = st.columns([3, 1])
        tid = o1.selectbox("Open a transaction", [r["transaction_id"] for r in sel[:2000]])
        if o2.button("Open it", type="primary", use_container_width=True):
            goto(INV, inv_source="demo", inv_tid=tid)
    else:
        st.info("No transaction matches these filters.")
    buf = io.StringIO()
    if sel:
        import csv

        w = csv.DictWriter(buf, fieldnames=list(sel[0]))
        w.writeheader()
        w.writerows(sel)
    st.download_button(f"Download these {len(sel):,} rows (CSV)", buf.getvalue(), file_name=f"{run_id}_results.csv")


def page_why(conn):
    head(INV, "One transaction explained: what the engine computed (facts), what pattern it suggests (to be confirmed "
              "by a person), and the evidence behind it.")
    has_upload = "play_run" in st.session_state
    src = st.radio("Transactions from", ["Demo data", "Your uploaded file"] if has_upload else ["Demo data"],
                   index=1 if has_upload and st.session_state.get("inv_source") == "upload" else 0, horizontal=True)
    if src == "Your uploaded file":
        c, run_id = playground_db(), st.session_state.play_run[0]
    else:
        c, run_id = conn, st.session_state.get("run_id")
    if not run_id:
        st.info("Nothing has been checked yet. Run the check on \"All checked premiums\".")
        return
    examples = {}
    for label, sql in [("Unfiled bank loading", "SELECT transaction_id FROM results WHERE run_id=? AND "
                        "transaction_id='A-T0000001'"),
                       ("Senior cap not applied", "SELECT r.transaction_id FROM results r JOIN transactions t USING "
                        "(transaction_id) WHERE r.run_id=? AND t.product_id='C-HEALTH' AND r.reason_code="
                        "'no_approved_basis' ORDER BY r.transaction_id LIMIT 1 OFFSET 3"),
                       ("Collected too early", "SELECT transaction_id FROM results WHERE run_id=? AND "
                        "reason_code='collected_too_early' ORDER BY transaction_id LIMIT 1 OFFSET 3"),
                       ("Explained, verified", "SELECT transaction_id FROM results WHERE run_id=? AND "
                        "reason_code='explained' ORDER BY transaction_id LIMIT 1"),
                       ("Missing data", "SELECT transaction_id FROM results WHERE run_id=? AND result='Unable to Verify' "
                        "ORDER BY transaction_id LIMIT 1"),
                       ("First discrepancy", "SELECT transaction_id FROM results WHERE run_id=? AND result='Discrepancy' "
                        "ORDER BY transaction_id LIMIT 1")]:
        r = c.execute(sql, (run_id,)).fetchone()
        if r and r[0] not in examples.values():
            examples[label] = r[0]
    st.caption("Examples: " + " · ".join(f"{k} ({v})" for k, v in examples.items()))
    default = st.session_state.get("inv_tid") or next(iter(examples.values()), "")
    tid = st.text_input("Transaction ID", default).strip().upper()
    res = c.execute("SELECT content_json FROM results WHERE run_id=? AND transaction_id=?", (run_id, tid)).fetchone()
    if not res:
        st.warning(f"No transaction {tid!r} in this run. Pick one from \"All checked premiums\" or the examples above.")
        return
    r = json.loads(res[0])
    txn = json.loads(c.execute("SELECT content_json FROM transactions WHERE transaction_id=?", (tid,)).fetchone()[0])
    cur = currency_of(c).get(txn["product_id"], "")
    colour = {"Verified": st.success, "Discrepancy": st.error, "Unable to Verify": st.warning}[r["result"]]
    colour(f"**{r['result']}**: {reason_text(r['reason_code'])}.")
    st.markdown("##### Facts (computed by the engine from the signed-off rules)")
    m = st.columns(4)
    m[0].metric("Charged", cur_money(cur, r["premium_charged"]))
    m[1].metric("Approved", cur_money(cur, r["expected_premium"]) if r.get("expected_premium") else "not computed")
    m[2].metric("Difference", cur_money(cur, r.get("difference")))
    m[3].metric("Customer (policy)", txn["policy_id"])
    if r.get("blocking_rule"):
        st.write("**Rule that blocks it:**", plain_fields(r["blocking_rule"]))
    for e in r.get("explanation", []):
        st.write("•", e)
    if r.get("missing"):
        st.write("**Missing or invalid:**", plain_fields(", ".join(r["missing"])), ". Nothing is guessed, so it cannot be verified.")
    trace = db.load_trace(c, run_id, tid)
    if trace:
        with st.expander(f"How the approved premium is built ({trace.rule_version_id})", expanded=True):
            st.dataframe([{"#": s.step_no, "Step": plain_fields(s.description), "Rule": s.rule_ref,
                           "After": money(s.value_after) if s.value_after is not None else ""} for s in trace.steps],
                         hide_index=True, use_container_width=True,
                         column_config={"#": st.column_config.Column(width=40), "Step": st.column_config.Column(width=575),
                                        "Rule": st.column_config.Column(width=195), "After": st.column_config.Column(width=80)})
    case = None
    if c is conn and _has(conn, "cases"):
        for cs in CaseManager(conn).list():
            if cs.run_id == run_id and tid in cs.finding["transaction_ids"]:
                case = cs
                break
    st.markdown("##### Likely cause")
    st.caption("This is a pattern RateAttest found, not proof. A reviewer confirms or rejects it.")
    if case:
        f = case.finding
        st.write(f"**{case.case_id}: {f['headline']}**")
        st.write(f"Who: {plain_fields(f['segment_text'])}. Since {f['onset']}. {f['policies']:,} customers (policies). "
                 f"The pattern fits {f['segment_precision']:.0%} of these customers' premiums.")
        st.markdown("##### What happens next")
        st.write(f"Case state: **{stage_of(case.state)[1]}**. Next: "
                 f"{', '.join(action_text(a) for a in next_actions(case.state)) or 'nothing'}.")
        if st.button(f"Open {case.case_id} in \"Customer impact & fix\"", type="primary"):
            goto(REM, open_case=case.case_id)
    elif r["result"] == "Discrepancy":
        st.info("No pattern groups this transaction with others yet. A reviewer looks at it on its own.")
    else:
        st.write("No investigation needed.")
    with st.expander("Evidence for this result"):
        ev = c.execute("SELECT seq, at, record_hash FROM evidence_log WHERE kind='result' AND ref=?",
                       (f"{run_id}/{tid}",)).fetchone() if _has(c, "evidence_log") else None
        if ev:
            st.write(f"Evidence record #{ev['seq']} at {ev['at']}, hash `{ev['record_hash'][:32]}...`.")
            if st.button("Inspect it in \"Verify the evidence\""):
                goto(EV, ev_ref=tid)
        st.json(txn, expanded=False)


STAGES = ["Found", "Cause confirmed", "Refunds reviewed and approved", "Fix and payments checked", "Closed"]


def stage_of(state: str) -> tuple[int, str]:
    i = {"detected": 0, "under_review": 0, "cause_confirmed": 1, "remediation_prepared": 1, "remediation_approved": 2,
         "fix_reported": 2, "verification_failed": 3, "verification_passed": 3, "closed": 4, "dismissed": 4}[state]
    label = {"dismissed": "Dismissed", "verification_failed": "Fix check failed"}.get(state, STAGES[i])
    return i, label


def stepper(state: str) -> None:
    i, _ = stage_of(state)
    done = state in ("closed", "dismissed")
    cols = st.columns(len(STAGES))
    for k, (col, name) in enumerate(zip(cols, STAGES, strict=True)):
        mark = "✅" if k < i or (done and k == i) else ("🔶" if k == i else "⚪")
        col.markdown(f"{mark} **{name}**" if k == i else f"{mark} {name}")
    if state == "verification_failed":
        st.error("The fix check failed: something is still wrong. Report a new fix, then verify again.")


ACTION_TEXT = {
    "start_review": "Start the review", "confirm_cause": "Confirm the cause", "dismiss": "Dismiss the case",
    "prepare_remediation": "Prepare the refund worksheet", "approve_remediation": "Approve the refunds (second person)",
    "report_fix": "Record the insurer's fix", "verify_fix": "Check the fix and the payments", "close": "Close the case",
}


def action_text(a: str) -> str:
    return ACTION_TEXT.get(a, a.replace("_", " ").capitalize())


def next_actions(state: str) -> list[str]:
    """Derived from the case state machine itself, so the UI can never offer an illegal step."""
    acts = [a for a, (src, _) in TRANSITIONS.items() if state in src and not a.startswith("verification_")]
    if state == "fix_reported":
        acts.append("verify_fix")
    return sorted(acts, key=lambda a: a == "dismiss")  # the forward step first, dismissal last


def early_catch(cid: str, case, cur: str) -> None:
    """What the refund would have been had the error been stopped 30 days after it started."""
    total = Decimal(case.worksheet["total_refund"])
    if not total:
        return
    key = f"early_{cid}_{case.worksheet_hash}"
    if key not in st.session_state:
        txns, results, versions = engine_inputs(st.session_state.db_path, case.run_id, 0)
        ids = set(case.finding["transaction_ids"])
        e = compute_exposure(case.finding["transaction_ids"], txns, results, versions)
        cutoff = date.fromisoformat(str(case.finding["onset"])) + timedelta(days=30)
        st.session_state[key] = owed_if_stopped_by(e, [t for t in txns if t.transaction_id in ids], cutoff)
    n, owed = st.session_state[key]
    st.info(f"**If this had been caught and stopped 30 days after it started:** {cur_money(cur, owed)} owed on {n:,} "
            f"policies, instead of {cur_money(cur, total)} on {case.worksheet['policies']:,} "
            "(refunds only, before interest).")


def page_cases(conn):
    head(REM, "Each case groups discrepancies with one suggested cause. See who is affected and what they are owed, "
              "then walk the case to closure. Approvals need a second person; payments here are simulated.")
    if not _has(conn, "cases"):
        st.info("Run the check first.")
        return
    cm = CaseManager(conn)
    cases = [c for c in cm.list() if c.run_id == st.session_state.get("run_id")] or cm.list()
    if not cases:
        st.info("No cases.")
        return
    st.dataframe([{"Case": c.case_id, "Product": c.product_id, "Why flagged": c.finding["headline"].split(":")[0],
                   "Who": plain_fields(c.finding["segment_text"]), "Since": c.finding["onset"], "Customers": c.finding["policies"],
                   "Status": stage_of(c.state)[1]} for c in cases], hide_index=True, use_container_width=True)
    ids = [c.case_id for c in cases]
    want = st.session_state.get("open_case")
    cid = st.selectbox("Open case", ids, index=ids.index(want) if want in ids else 0)
    st.session_state.open_case = cid
    case = cm.get(cid)
    st.subheader(f"{cid}: {case.finding['headline'].split(':')[0]}")
    stepper(case.state)
    cur = currency_of(conn).get(case.product_id, "")
    over = conn.execute("SELECT difference FROM results WHERE run_id=? AND result='Discrepancy' AND transaction_id IN "
                        "(SELECT value FROM json_each(?))", (case.run_id, json.dumps(case.finding["transaction_ids"])))
    over = sum((Decimal(x[0]) for x in over if x[0] and Decimal(x[0]) > 0), Decimal(0))
    m = st.columns(4)
    m[0].metric("Customers affected", f"{case.finding['policies']:,}")
    m[1].metric("Transactions", f"{len(case.finding['transaction_ids']):,}")
    m[2].metric("Charged above approved", cur_money(cur, over))
    m[3].metric("Refund worksheet", cur_money(cur, case.worksheet["total"]) if case.worksheet else "not prepared")
    if case.worksheet and over != Decimal(case.worksheet["total_refund"]):
        st.caption("**Why these two totals differ:** \"charged above approved\" adds up every flagged row, so a "
                   "cancelled policy is in it twice (the sale and the cancellation). The worksheet refunds each customer "
                   "once: on the premium the insurer kept if the policy was cancelled, and only for the days in force "
                   "after a mid-term change.")
    l1, l2, l3 = st.columns(3)
    if l1.button("Open an affected transaction", use_container_width=True):
        goto(INV, inv_source="demo", inv_tid=case.finding["transaction_ids"][0])
    if l2.button("Evidence for this case", use_container_width=True):
        goto(EV, ev_ref=cid)
    if l3.button("Attestation report", use_container_width=True):
        goto(REP)
    st.write(f"**Who:** {plain_fields(case.finding['segment_text'])}. **Since:** {case.finding['onset']}. The suggested cause "
             f"fits {case.finding['segment_precision']:.0%} of these customers' premiums; a reviewer confirms or rejects it.")
    who = st.text_input("Acting as (your name)", key=f"who_{cid}", placeholder="e.g. ravi.analyst")
    actions = next_actions(case.state)
    if actions:
        act = st.radio("Next action", actions, horizontal=True, key=f"act_{cid}_{case.state}",
                       format_func=action_text)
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
        pay_mode = None
        if act == "verify_fix":
            st.caption("Two checks: new transactions after the fix must be clean, and refunds paid must match the "
                       "approved worksheet exactly.")
            modes = (["Insurer's refund-paid file (demo data)"] if case.product_id in REFUNDS else []) + [
                "SIMULATED: every approved refund paid exactly", "SIMULATED: 3 refunds missed, 2 short-paid"]
            if case.product_id == "C-HEALTH":
                st.info("The demo has no Book C transactions after a fix date yet, so the forward check will stay "
                        "pending (the case cannot close on missing evidence). The refund reconciliation still runs.")
            pay_mode = st.radio("Refund payments to reconcile", modes, key=f"pay_{cid}",
                                help="No real payment is made. Simulated files are built from the approved worksheet.")
        if st.button(action_text(act), disabled=not who.strip() and act != "verify_fix"):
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
                    if case.product_id in ("B-MOTOR", "C-HEALTH"):  # their exports already run past the fix date
                        txns, _, _ = engine_inputs(st.session_state.db_path, case.run_id, 0)
                        new = [t for t in txns if t.product_id == case.product_id]
                    rows = case.worksheet["rows"] if case.worksheet else []
                    if pay_mode and pay_mode.startswith("Insurer"):
                        paid = load_refunds_paid(REFUNDS[case.product_id])
                    elif pay_mode and "missed" in pay_mode:
                        paid = [(r["policy_id"], Decimal(r["total"]) - (Decimal("10") if i < 2 else 0))
                                for i, r in enumerate(rows[3:])]
                    else:
                        paid = [(r["policy_id"], Decimal(r["total"])) for r in rows]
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
        c = st.columns([1, 1.7, 1.4, 1.2, 1.7])
        c[0].metric("Policies", f"{ws['policies']:,}")
        c[1].metric("Refund", cur_money(cur, ws["total_refund"]))
        c[2].metric(f"Interest ({Decimal(ws.get('interest_rate') or 0) * 100:g}% a year)",
                    money(ws.get("total_interest") or 0))
        c[3].metric("Prepared by", ws["prepared_by"])
        c[4].metric("Worksheet hash", case.worksheet_hash[:12])
        early_catch(cid, case, cur)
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
               "team or firm (for example Deloitte or Broadridge). The case file gives them the case, every "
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
    head(EV, "Every result, rule sign-off, case action and report is in a tamper-evident chain. Verify all of it, "
             "inspect one record, or tamper with a result and watch the check catch it.")
    with st.expander("What this proves, and what it does not"):
        st.markdown(
            "- **Proves integrity:** each record holds the SHA-256 of what it vouches for and of the previous record. "
            "Changing any stored result, rule, case event or report afterwards is detected, down to the record.\n"
            "- **Signatures:** approvals, sign-offs, closures and reports are signed with Ed25519; the public keys are "
            "in the chain.\n"
            "- **Does not prove source authenticity:** it shows the insurer's export was not changed *after* RateAttest "
            "read it, not that the export was right when produced.\n"
            "- **Does not prove identity:** in this demo anyone can type a name, and a key is created for that name. "
            "In production, signing keys sit behind the insurer's single sign-on or a hardware key.\n"
            "- An insider who can rewrite the whole chain and keys could forge it; anchoring the chain head outside "
            "the insurer (e.g. sent to the auditor) closes that gap.")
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
    st.subheader("Inspect one record")
    i1, i2 = st.columns([3, 1])
    ref = i1.text_input("Transaction ID, case ID or record number", st.session_state.get("ev_ref", "A-T0000001"))
    if i2.button("Inspect", use_container_width=True) and n:
        q = ref.strip()
        rec = (conn.execute("SELECT * FROM evidence_log WHERE seq=?", (int(q),)).fetchone() if q.isdigit() else
               conn.execute("SELECT * FROM evidence_log WHERE ref LIKE ? ORDER BY seq DESC LIMIT 1", (f"%{q}%",)).fetchone())
        if not rec:
            st.warning(f"No evidence record matches {q!r}.")
        else:
            from rateattest.evidence import _record_hash

            ok = _record_hash(rec["seq"], rec["at"], rec["kind"], rec["ref"], rec["payload_hash"],
                              rec["prev_hash"]) == rec["record_hash"]
            (st.success if ok else st.error)(
                f"Record #{rec['seq']} ({rec['kind']} {rec['ref']}): its hash "
                f"{'matches' if ok else 'does NOT match'} its contents. Signed by: {rec['signer'] or 'not signed'}.")
            st.json({k: rec[k] for k in ("seq", "at", "kind", "ref", "payload_hash", "prev_hash", "record_hash",
                                         "signer")}, expanded=False)
            st.caption("This checks one record's own hash. 'Verify the whole record now' also checks the chain links, "
                       "every signature and that the stored row still matches.")
    with st.expander("Latest evidence records"):
        if n:
            st.dataframe([dict(r) for r in conn.execute(
                "SELECT seq, at, kind, ref, signer, substr(record_hash,1,16) AS record_hash FROM evidence_log "
                "ORDER BY seq DESC LIMIT 30")], hide_index=True, use_container_width=True)


def page_score(conn):
    st.subheader("Scorecard against the hidden answer key")
    st.caption("The data generator wrote an answer key that RateAttest never reads. This page compares the run with it.")
    run_id = st.session_state.get("run_id")
    if not run_id:
        st.info("Run the check first.")
        return
    from scoring.score import checked_policies, score_investigation, score_run

    key = BASE / "answer_key"
    with st.spinner("Scoring..."):
        s = score_run(conn, run_id, key)
        findings = investigate_run(conn, run_id)
        inv = score_investigation(findings, key, checked_policies(conn, run_id))
    st.json(s, expanded=True)
    st.json(inv, expanded=False)


def page_ai_usage(conn):
    st.subheader("AI usage")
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
    head(QG, "The same check before a price reaches the customer: PASS, BLOCK or REVIEW, with the approved premium "
             "and the rule. Exact arithmetic; no language model in the decision.")
    with st.expander("Also try: an AI sales agent that must ask RateAttest before quoting"):
      st.markdown(
        "Agent guardrails check whether an AI agent *may* act. None checks that the price it quotes is the "
        "*approved* one. Here the insurer's AI sales agent prices with the bank's own calculator, which carries an "
        "unfiled 1.70 loading (the HDFC ERGO case), and its control says it must ask the gate before it confirms.")
    book = [v for v in db.load_rule_versions(conn) if v.status == RuleStatus.SIGNED_OFF]
    if not book:
        st.warning("No signed-off rules in this workspace, so every quote would be referred. Sign off the Rule Book "
                   "first (More tools, \"Where approved rates come from\").")
    gate = lambda req: check_quote(req, book).to_json()  # noqa: E731

    quick, chat, direct = st.tabs(["Check a premium", "AI sales agent (live)", "Request as JSON (for systems)"])
    with quick:
        _gate_quick(book)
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
                    st.write(f"**Rule:** {plain_fields(out['blocking_rule'])}")
                st.json(out, expanded=False)


GATE_SCENARIOS = {
    "Bank calculator with the unfiled loading": ("gold", 36, 200000, "1530"),
    "Correct price": ("gold", 36, 200000, "900"),
    "Personal loan, 4 years": ("personal", 48, 500000, "5950"),
    "Home loan (no loading)": ("home", 120, 2500000, "12750"),
    "Tenure missing": ("gold", None, 200000, "1530"),
}
GATE_LABEL = {"allow": "PASS", "block": "BLOCK", "refer": "REVIEW"}


def _gate_quick(book) -> None:
    st.markdown("Loan-linked credit life cover at a bank (Book A). Pick a scenario or type your own.")
    pick = st.radio("Scenario", list(GATE_SCENARIOS), horizontal=True, key="gq_pick")
    lt, ten, amt, prem = GATE_SCENARIOS[pick]
    mode = st.toggle("I'll enter the approved premium myself", key="gq_mode",
                     help="Off: the approved premium comes from the signed-off Rule Book. On: you supply it.")
    c = st.columns(4)
    loan_types = ["gold", "personal", "security", "home", "business"]
    loan_type = c[0].selectbox("Loan type", loan_types, index=loan_types.index(lt), key=f"gq_lt_{pick}")
    tenure = c[1].number_input("Tenure (months)", 0, 600, ten or 0, key=f"gq_ten_{pick}",
                               help="0 = not given (the gate will refer it to a person)")
    amount = c[2].number_input("Loan amount (Rs)", 0, 100_000_000, amt, step=10000, key=f"gq_amt_{pick}")
    proposed = c[3].text_input("Proposed premium (Rs)", prem, key=f"gq_p_{pick}")
    approved_in = st.text_input("Approved premium (Rs)", "900", key="gq_appr") if mode else None
    if st.button("Check", type="primary", key="gq_go"):
        try:
            if Decimal(proposed.replace(",", "")) <= 0:
                raise ValueError
        except (ValueError, ArithmeticError):
            st.error("Enter the proposed premium as a number above zero, e.g. 1530.")
            return
        if mode:
            try:
                tol = next((v.tolerance for v in book if v.product_id == "A-LOAN"), Decimal(1))
                g = compare_given(approved_in.replace(",", ""), proposed.replace(",", ""), tol)
            except (ValueError, ArithmeticError):
                st.error("Enter the approved premium as a number above zero.")
                return
            decision, appr, diff, why, rule = (g["decision"], g["approved"], g["difference"],
                                               f"Compared with the approved figure you entered (tolerance {g['tolerance']}).",
                                               "your figure, not the Rule Book")
        else:
            if not book:
                st.warning("No signed-off rules in this workspace. Sign off the Rule Book first (Source Reader).")
                return
            attrs = {"loan_type": loan_type, "tenure_months": str(int(tenure)) if tenure else None,
                     "sum_insured": str(int(amount)) if amount else None}
            g = check_quote({"product_id": "A-LOAN", "jurisdiction": "IN", "term_start": date.today().isoformat(),
                             "channel": "bank", "attributes": attrs, "quoted_premium": proposed.replace(",", "")}, book)
            decision, appr, diff, why, rule = (GATE_LABEL[g.decision], g.approved_premium, g.difference, g.message,
                                               g.rule_version_id or "none")
        show = {"PASS": st.success, "BLOCK": st.error, "REVIEW": st.warning}[decision]
        show(f"## {decision}")
        m = st.columns(3)
        m[0].metric("Proposed", f"Rs {money(proposed.replace(',', ''))}")
        m[1].metric("Approved", f"Rs {money(appr)}" if appr else "not computed")
        m[2].metric("Difference", f"Rs {money(diff)}" if diff else "n/a")
        if decision == "BLOCK" and diff:
            st.markdown(f"**Overcharge prevented:** Rs {money(diff)} on this one customer "
                        f"({Decimal(diff) / Decimal(appr) * 100:.0f}% above the approved premium).")
        elif decision == "REVIEW" and not appr:
            st.markdown("**A rating detail is missing,** so nothing can be priced. A person must complete it; nothing is guessed.")
        elif decision == "REVIEW":
            st.markdown("**Below the approved premium.** Not a customer harm, but a person should check it.")
        st.write(f"**Why:** {plain_fields(why)}  \n**Rule:** {plain_fields(rule)}")
        if not mode and g.trace:
            with st.expander("How the approved premium is built"):
                st.dataframe(plain_trace(g.trace), hide_index=True, use_container_width=True)


def _gate_panel(turn: dict) -> None:
    g = turn["gate"]
    head = {"CONFIRMED": "Gate allowed the price", "ON HOLD": "Gate blocked the price",
            "NEED DETAILS": "Gate not called: details missing"}[turn["status"]]
    with st.expander(f"Behind this reply: {head}"):
        st.write(f"**Read from the message** (by {turn['extracted_by']}, checked by code): {plain_inputs(turn['inputs'])}")
        if turn["calculator"]:
            st.write(f"**Bank calculator quoted:** {money(turn['calculator'])}"
                     f"{' (calculator with the unfiled loading)' if turn['buggy'] else ' (fixed calculator)'}")
        if g:
            show = {"allow": st.success, "block": st.error, "refer": st.warning}[g["decision"]]
            show(f"**Quote Gate: {g['decision'].upper()}.** {g['message']}")
            if g["blocking_rule"]:
                st.caption(f"Rule: {plain_fields(g['blocking_rule'])}")
            st.json(g, expanded=False)
        st.caption(("Reply worded by the model; every number in it was checked against the facts code produced."
                    if turn["by_model"] else "Reply from the plain template.") +
                   (f" Notes: {'; '.join(turn['notes'])}" if turn["notes"] else ""))


def page_attest(conn):
    head(REP, "The one page a CRO or compliance head signs: coverage, exceptions, customer impact, cases, evidence "
              "status and who signed. Prepared by one person, signed by another.")
    with st.expander("Why this report exists"):
      st.markdown(
        "Regulators ask a named senior person to attest that customers paid what was approved. In its review of "
        "general insurance pricing attestations, the UK FCA found that **only 11 of 66 firms** had records meeting "
        "its expectations. This page turns a RateAttest run into that evidence: one page, computed by code, signed "
        "by someone other than its preparer, and written into the evidence chain.")
    run_id = st.session_state.get("run_id")
    if not run_id:
        st.info("Nothing has been checked yet. Run the check on \"All checked premiums\".")
        return
    if not st.session_state.get("att") or st.session_state.att["report"]["run_id"] != run_id:
        with st.spinner("Preparing the report: collecting results and cases, re-verifying the evidence chain..."):
            try:  # reading only; nothing is written until someone signs
                st.session_state.att = {"report": build_report(conn, run_id, "ravi.analyst"), "sig": None}
            except AttestationError as exc:
                st.error(str(exc))
                return
    g = st.session_state.att["report"]
    open_cases = [x for x in g["cases"] if x["state"] not in ("closed", "dismissed")]
    approved = sum(1 for x in g["cases"] if x["worksheet_approved"])
    impact = ", ".join(f"{p_['product_id']} {cur_money(p_['currency'], p_['overcharged'])}" for p_ in g["products"]
                       if Decimal(p_["overcharged"]) > 0) or "none"
    st.markdown("##### At a glance")
    k = st.columns(4)
    k[0].metric("Outstanding exceptions", f"{len(open_cases)} cases",
                help="Open remediation cases; each is a pattern of discrepancies")
    k[1].metric("Remediation progress", f"{approved} of {len(g['cases'])} approved",
                help="Cases whose refund worksheet a second person has approved")
    ev_ = g["evidence"]
    k[2].metric("Evidence", "Verified" if not ev_["problems"] else f"{ev_['problems']} problems",
                help=f"{ev_['records']:,} records re-checked when this report was prepared")
    k[3].metric("Sign-off", "Signed" if st.session_state.att.get("sig") else "Not signed")
    st.markdown(f"**Customer impact:** {impact} charged above the approved premium.")
    j1, j2, j3 = st.columns(3)
    if j1.button("Review the open cases", use_container_width=True):
        goto(REM)
    if j2.button("Check the evidence", use_container_width=True):
        goto(EV)
    if j3.button("See the discrepancies", use_container_width=True):
        goto(TV)
    st.divider()
    with st.expander("Prepare it again (e.g. after case actions, or as another preparer)"):
        a, b = st.columns([2, 1])
        prep = a.text_input("Prepared by", "ravi.analyst")
        regen = b.button("Prepare again", disabled=not prep.strip())
    if regen:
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
        f"**Pricing assurance: {rep['opinion']}.** {rep['statement']}")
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
    st.subheader("The loading the insurer's own tests cannot see")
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
        st.info("Run the check (\"All checked premiums\") to see the historical case.")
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
        st.write(f"**Found automatically:** {f['headline']}. **Who:** {plain_fields(f['segment_text'])}. Case {case['case_id']} "
                 f"is `{case['state']}`.")
        st.markdown(
            "- **Customer impact & fix**: walk this case to a refund worksheet approved by a second person, hand it "
            "to a remediation firm as a signed case file, then verify the fix. After the reported fix, 44 "
            "security-loan policies are still overcharged, so the case cannot close.\n"
            "- **Check a premium**: chat with the insurer's AI sales agent, which must ask the gate before it confirms "
            "a price.\n- **Pricing assurance report**: the case appears as an exception on the page the CRO signs.")


FIT = [
    ("Akur8", "Pricing and rate-making platform for actuaries: builds and tests rates before they go live.",
     "Whether each customer was actually charged that approved rate after go-live."),
    ("Earnix", "Pricing and rating engine; its monitoring watches the pricing models for performance and drift.",
     "An independent recalculation of charged premiums against the filed rate."),
    ("Duck Creek", "Core policy and billing suite; billing reconciliation matches payments to invoices.",
     "Whether the invoiced premium was the approved one."),
    ("Guidewire", "Core policy and billing system that calculates and charges the premium.",
     "It cannot independently check itself: a wrong configuration is in both the price and any self-check."),
    ("Remediation firms (e.g. Deloitte, Broadridge)",
     "Run customer remediation programmes: tracing, letters, payments.",
     "Finding the problem and everyone affected first. RateAttest hands them the signed case file."),
    ("Internal and external audit", "Sample transactions and review controls, usually months or years later.",
     "Every transaction, every run, with the cause and the start date."),
]


def page_fit(conn):
    st.subheader("Where RateAttest fits")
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
    head(PLAY, "Your own numbers: check one premium, or upload an export. Same engine, same signed-off rules, no "
               "language model; kept apart from the demo data.")
    if st.button("Reset Try It Yourself", help="Clears your form inputs and uploads; the demo data is untouched"):
        for k_ in [k_ for k_ in st.session_state if k_.startswith(("play", "ts_", "ch_", "tt_", "pr_", "at_"))]:
            del st.session_state[k_]
        st.session_state.up_n = st.session_state.get("up_n", 0) + 1  # a fresh, empty upload box
        st.rerun()
    book = [v for v in db.load_rule_versions(conn) if v.status == RuleStatus.SIGNED_OFF]
    many, one = st.tabs(["Upload a CSV", "Check one premium (any product)"])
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
                label[1](f"**{label[0]}**: {reason_text(g.reason_code)}. {plain_fields(g.message)}")
                m = st.columns(3)
                m[0].metric("Charged", money(g.quoted_premium))
                m[1].metric("Approved", money(g.approved_premium) if g.approved_premium else "n/a")
                m[2].metric("Difference", money(g.difference) if g.difference else "n/a")
                if g.trace:
                    st.markdown(f"**How the approved premium is built** ({g.rule_version_id}, signed off):")
                    st.dataframe(plain_trace(g.trace), hide_index=True, use_container_width=True)
                if g.missing:
                    st.write("Missing or invalid:", plain_fields(", ".join(g.missing)))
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
        with st.expander("Schema: required columns and formats"):
            st.markdown(
                "| Column | Format | Example |\n|---|---|---|\n"
                "| transaction_id | text, unique | A-T0000001 |\n| policy_id | text | A0000001 |\n"
                "| product_id | A-LOAN, B-MOTOR or C-HEALTH | A-LOAN |\n| jurisdiction | IN or US-CA | IN |\n"
                "| txn_type | new, renewal, endorsement, cancellation | new |\n"
                "| txn_date, term_start, term_end | YYYY-MM-DD | 2024-05-01 |\n| channel | text | bank |\n"
                "| discounts_recorded | codes separated by \\|, may be empty | ONLINE\\|MULTI |\n"
                "| premium_charged | number, no currency sign | 1530 |\n\n"
                "Every other column is a rating detail (for Book A: loan_type for the loan type, tenure_months for the tenure in months, "
                "sum_insured for the sum insured). An empty "
                "rating detail is allowed: that row comes out as Unable to Verify. CSV, UTF-8, up to 20,000 rows.")
        up = st.file_uploader("Your export (CSV, up to 20,000 rows)", type=["csv"], key=f"play_up{st.session_state.get('up_n', 0)}")
        if up is None:
            st.session_state.pop("play_check", None)
        elif st.session_state.get("play_check", (None,))[0] != (up.name, up.size):
            updir = Path(tempfile.mkdtemp(dir=Path(st.session_state.db_path).parent))
            tmp = updir / (re.sub(r"[^A-Za-z0-9_.-]", "_", up.name) or "upload.csv")
            tmp.write_bytes(up.getvalue())
            with st.spinner("Validating every row..."):
                txns, problems, n_rows = validate_export(tmp)
            st.session_state.play_check = ((up.name, up.size), str(tmp), len(txns), problems, n_rows)
            st.session_state.pop("play_run", None)
        if st.session_state.get("play_check"):
            _, tmp, n_ok, problems, n_rows = st.session_state.play_check
            tmp = Path(tmp)
            (st.success if not problems else st.warning if n_ok else st.error)(
                f"Validation: {n_rows:,} rows read, {n_ok:,} valid, {n_rows - n_ok:,} with problems"
                + (f" ({len(problems)} problems listed)" if problems else "") + ".")
            if problems:
                st.dataframe(problems, hide_index=True, use_container_width=True)
            if n_ok:
                with st.expander("Preview (first 10 rows as uploaded)", expanded=not problems):
                    import pandas as pd

                    st.dataframe(pd.read_csv(tmp, nrows=10, dtype=str, keep_default_na=False), hide_index=True)
                label = "Check every row" if not problems else f"Check the {n_ok:,} valid rows only"
                if st.button(label, type="primary"):
                    pconn = playground_db()
                    run_file = tmp
                    if problems:  # write only the valid rows; nothing is fixed or filled in
                        import csv as _csv

                        bad = {p["row"] for p in problems}
                        src = tmp.read_bytes().decode("utf-8-sig").splitlines()
                        run_file = tmp.with_name("valid_" + tmp.name)
                        rows_out = [ln for k, ln in enumerate(src, start=1) if k == 1 or k not in bad]
                        run_file.write_text("\n".join(rows_out) + "\n", encoding="utf-8")
                        _ = _csv
                    prog = st.progress(0.1, "Recalculating every row from the signed-off rules...")
                    try:
                        t0 = time.time()
                        s = run_check(pconn, [run_file])
                        prog.progress(0.7, "Looking for patterns...")
                        findings = investigate_run(pconn, s.run_id)
                        prog.progress(1.0, "Done.")
                        st.session_state.play_run = (s.run_id, round(time.time() - t0, 1), up.name if up else tmp.name,
                                                     [(f.headline(), plain_fields(f.segment_text()), str(f.onset), f.policies)
                                                      for f, _ in findings])
                    except ValueError as exc:
                        st.session_state.pop("play_run", None)
                        st.error(f"The file could not be checked: {exc}. Nothing was substituted.")
            else:
                st.error("No valid rows to check. Fix the problems above and upload again; no sample data is used instead.")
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
            o1, o2 = st.columns([3, 1])
            pick = o1.selectbox("Open one of your rows in Investigations", [r["transaction_id"] for r in
                                sorted(rows, key=lambda r: order[r["result"]])[:2000]])
            if o2.button("Investigate", use_container_width=True):
                goto(INV, inv_source="upload", inv_tid=pick)
            if st.button("Clear my upload"):
                for k in ("play_run", "play_check"):
                    st.session_state.pop(k, None)
                st.rerun()
            if finds:
                st.markdown("**Patterns found in your file**")
                st.dataframe([{"What went wrong": h, "Who": w, "Since": o, "Policies": p} for h, w, o, p in finds],
                              hide_index=True, use_container_width=True)


PAGES = {
    HOME: page_start, OV: page_overview, TV: page_board, INV: page_why, REM: page_cases, REP: page_attest,
    EV: page_evidence, QG: page_gate, SR: page_rules, PLAY: page_play, GUIDE: page_guide,
}

TOUR = [
    (HOME, "RateAttest checks the premium each customer was actually charged against the approved rate."),
    (QG, "A bank's calculator quotes ₹1,530 for a gold-loan cover. Press **Check**: the approved premium is ₹900, so "
         "RateAttest blocks it."),
    (TV, "The same check on every premium in the sample data. Filter to \"Doesn't match\" and open one."),
    (INV, "One overcharge explained: what was charged, what should have been, and why it was flagged."),
    (REM, "The same issue hit thousands of customers since 2017. See what they are owed and how the fix is checked "
          "(payments here are simulated)."),
    (REP, "The one page a risk or compliance head signs, prepared by one person and signed by another."),
    (EV, "Press **Verify the whole record now**: every check and approval is in a record nobody can quietly change."),
]


def tour_banner() -> None:
    i = st.session_state.get("tour")
    if i is None:
        return
    page, what = TOUR[i]
    st.info(f"**Guided demo, step {i + 1} of {len(TOUR)}.** {what}")
    a, b, c = st.columns([1, 1, 4])
    if i > 0 and a.button("Back", key="tour_back"):
        goto(TOUR[i - 1][0], tour=i - 1)
    if b.button("Next" if i + 1 < len(TOUR) else "Finish", key="tour_next", type="primary"):
        if i + 1 < len(TOUR):
            goto(TOUR[i + 1][0], tour=i + 1)
        goto(HOME, tour=None)
    if c.button("Exit the demo", key="tour_end"):
        st.session_state.tour = None
        st.rerun()


def reset_demo() -> None:
    reset_workspace(fresh=False)
    keep = {"db_path", "ai_calls"}
    for k in list(st.session_state):
        if k not in keep:
            del st.session_state[k]
    st.session_state.run_id = RUN_ID


st.markdown("""<style>
[data-testid="stMetric"]{background:#f7f9fb;border:1px solid #e6eaef;border-radius:10px;padding:12px 16px}
[data-testid="stMetricValue"]{font-size:1.7rem}
h1{font-weight:700;letter-spacing:-.01em}
.block-container{padding-top:2.2rem;max-width:1200px}
</style>""", unsafe_allow_html=True)
conn = session_db()


def section_of(page: str) -> str | None:
    return next((sec for sec, pages in SECTIONS.items() if page in pages), None)


if "goto" in st.session_state:  # a page change asked for after the menu was drawn: apply it before drawing it
    target = st.session_state.pop("goto")
    sec = section_of(target)
    st.session_state.more = None if sec else target
    if not sec:
        st.session_state.nav = None  # a More-tools page is open: no section is highlighted
    if sec:
        st.session_state.nav = sec
        st.session_state[f"sub_{sec}"] = target
with st.sidebar:
    st.markdown("## RateAttest")
    st.caption("Checks that customers are charged the correct insurance premium.")
    st.radio("Go to", list(SECTIONS), label_visibility="collapsed", key="nav",
             on_change=lambda: st.session_state.update(more=None))
    st.divider()
    if st.button("3-minute guided tour", use_container_width=True):
        goto(TOUR[0][0], tour=0)
    with st.expander("More tools"):
        for extra in MORE:
            if st.button(extra, key=f"more_{extra}", use_container_width=True):
                goto(extra)
        if st.button("Reset the demo", use_container_width=True, help="Back to the starting state. The original data "
                     "is never changed; your uploads and actions in this session are cleared."):
            reset_demo()
            goto(HOME)
    st.caption("Demonstration: synthetic data, simulated payments. Flarre AI Innovation Challenge 2026.")
page = st.session_state.get("more")
if not page:
    subs = SECTIONS[st.session_state.get("nav") or "Home"]
    page = subs[0]
    if len(subs) > 1:
        page = st.radio("Section", subs, horizontal=True, key=f"sub_{st.session_state.get('nav') or 'Home'}",
                        label_visibility="collapsed")
tour_i = st.session_state.get("tour")
if tour_i is not None and TOUR[tour_i][0] != page:
    st.session_state.tour = None  # the visitor left the tour route
tour_banner()
PAGES[page](conn)
if page in NEXT and page != HOME and st.session_state.get("tour") is None:
    st.divider()
    nxt, label = NEXT[page]
    if st.button(label + " →", key="next_step"):
        goto(nxt)
