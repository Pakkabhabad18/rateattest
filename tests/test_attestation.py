"""Attestation report, remediation hand-off and the HDFC-style release-test demo."""

import io
import json
import zipfile

import pytest

from insurer_sim.release_tests import SPEC_CASES, run_release_tests
from rateattest import db
from rateattest.attestation import CANNOT, EXCEPTIONS, AttestationError, build_report, render_html, sign_report
from rateattest.cases import CaseManager
from rateattest.gate import check_quote
from rateattest.handoff import build_case_file, verify_case_file
from rateattest.narrate import summarise_attestation
from rateattest.run import investigate_run
from rateattest.schemas import RuleStatus


@pytest.fixture
def conn(main_run, tmp_path):
    """A private copy of the main run with cases opened, so these tests change nothing shared."""
    src, _, _ = main_run
    c = db.connect(tmp_path / "copy.sqlite")
    src.backup(c)
    cm = CaseManager(c)
    if not cm.list():
        for f, _ in investigate_run(c, "R-MAIN"):
            cm.open_case("R-MAIN", f)
    return c


def test_report_counts_match_the_results(conn):
    rep = build_report(conn, "R-MAIN", "ravi.analyst")
    n = dict(conn.execute("SELECT result, COUNT(*) FROM results WHERE run_id='R-MAIN' GROUP BY result").fetchall())
    assert rep["totals"]["verified"] == n["Verified"]
    assert rep["totals"]["discrepancy"] == n["Discrepancy"]
    assert rep["totals"]["unable_to_verify"] == n["Unable to Verify"]
    assert rep["opinion"] == EXCEPTIONS  # discrepancies and open cases exist
    assert len([c for c in rep["cases"] if c["open"]]) == 6
    assert rep["evidence"]["problems"] == 0
    assert f"{n['Verified']:,}" in rep["statement"]


def test_preparer_cannot_sign_and_signature_enters_the_chain(conn):
    rep = build_report(conn, "R-MAIN", "ravi.analyst")
    with pytest.raises(AttestationError, match="maker-checker"):
        sign_report(conn, rep, "ravi.analyst", "Chief Risk Officer")
    sig = sign_report(conn, rep, "anita.cro", "Chief Risk Officer")
    row = conn.execute("SELECT * FROM evidence_log WHERE seq = ?", (sig["seq"],)).fetchone()
    assert row["signer"] == "anita.cro" and row["signature"]
    assert json.loads(row["payload_json"])["report_hash"] == rep["report_hash"]
    with pytest.raises(AttestationError, match="already attested"):
        sign_report(conn, rep, "anita.cro", "Chief Risk Officer")
    assert "anita.cro" in render_html(rep, sig)


def test_edited_report_cannot_be_signed(conn):
    rep = build_report(conn, "R-MAIN", "ravi.analyst")
    rep["totals"]["discrepancy"] = 0
    with pytest.raises(AttestationError, match="changed after it was prepared"):
        sign_report(conn, rep, "anita.cro", "Chief Risk Officer")


def test_tampered_evidence_means_cannot_attest(conn):
    conn.execute("UPDATE results SET reason_code = 'match' WHERE run_id='R-MAIN' AND transaction_id = "
                 "(SELECT transaction_id FROM results WHERE run_id='R-MAIN' AND result='Discrepancy' LIMIT 1)")
    conn.commit()
    rep = build_report(conn, "R-MAIN", "ravi.analyst")
    assert rep["opinion"] == CANNOT and rep["evidence"]["problems"] >= 1
    with pytest.raises(AttestationError, match="fails verification"):
        sign_report(conn, rep, "anita.cro", "Chief Risk Officer")


def test_board_note_without_model_uses_the_template(conn):
    from rateattest.attestation import facts_for_summary

    d = summarise_attestation(facts_for_summary(build_report(conn, "R-MAIN", "ravi.analyst")), None)
    assert not d.by_model and "attestation with exceptions" in d.text


def test_case_file_is_verifiable_and_tampering_is_caught(conn):
    case = next(c for c in CaseManager(conn).list() if c.pattern == "unfiled_loading")
    data, receipt = build_case_file(conn, case.case_id, "ravi.analyst")
    assert verify_case_file(data) == []
    z = zipfile.ZipFile(io.BytesIO(data))
    rows = z.read("affected_transactions.csv").decode().splitlines()
    assert len(rows) - 1 == len(case.finding["transaction_ids"])
    assert all(r.split(",")[-1] for r in rows[1:])  # every row carries its evidence record hash
    assert "refund_worksheet.csv" not in z.namelist()  # no worksheet prepared yet
    assert conn.execute("SELECT signer FROM evidence_log WHERE seq = ?", (receipt["seq"],)).fetchone()[0] == "ravi.analyst"

    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as w:
        for n in z.namelist():
            body = z.read(n)
            w.writestr(n, body.replace(b"Discrepancy", b"Verified", 1) if n == "affected_transactions.csv" else body)
    assert verify_case_file(out.getvalue()) == ["affected_transactions.csv was changed"]


def test_insurer_tests_pass_but_the_gate_blocks_the_loading(conn):
    assert all(t.passed for t in run_release_tests())
    book = [v for v in db.load_rule_versions(conn) if v.status == RuleStatus.SIGNED_OFF]
    decisions = {}
    for loan_type, tenure, amount, quoted in SPEC_CASES:
        g = check_quote({"product_id": "A-LOAN", "jurisdiction": "IN", "term_start": "2026-06-01", "channel": "bank",
                         "attributes": {"loan_type": loan_type, "tenure_months": str(tenure), "sum_insured": str(amount)},
                         "quoted_premium": str(quoted)}, book)
        decisions[(loan_type, tenure)] = (g.decision, g.approved_premium)
    assert decisions[("gold", 36)] == ("block", "900")
    assert decisions[("home", 120)][0] == "allow"
    assert sum(d == "block" for d, _ in decisions.values()) == 4
