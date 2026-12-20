"""Scenario 12: an evidence record altered after sign-off must be detected, at the exact record."""

import json
import sqlite3

import pytest

from rateattest import db
from rateattest.evidence import EvidenceLog, verify_evidence


@pytest.fixture
def copy(main_run, tmp_path):
    conn, _, _ = main_run
    EvidenceLog(conn).sync()
    dst = db.connect(tmp_path / "copy.sqlite")
    conn.backup(dst)
    return dst


def _drop_guards(c):
    # An insider with direct database access can remove the append-only triggers; the chain still catches it.
    for t in ("evidence_no_update", "evidence_no_delete", "case_events_no_update", "case_events_no_delete"):
        c.execute(f"DROP TRIGGER IF EXISTS {t}")


def test_untouched_database_verifies(copy):
    n, problems = verify_evidence(copy)
    assert n > 30_000 and problems == []


def test_editing_a_result_is_detected_exactly(copy):
    # Turn the HDFC-style overcharge on the very first policy into a "Verified"
    row = copy.execute("SELECT content_json FROM results WHERE transaction_id = 'A-T0000001'").fetchone()
    doc = json.loads(row["content_json"])
    doc.update(result="Verified", reason_code="match")
    copy.execute("UPDATE results SET result = 'Verified', content_json = ? WHERE transaction_id = 'A-T0000001'",
                 (json.dumps(doc),))
    _, problems = verify_evidence(copy)
    assert [(p.kind, p.ref) for p in problems] == [("result", "R-MAIN/A-T0000001")]
    assert "differs from the evidence" in problems[0].problem


def test_editing_a_trace_is_detected(copy):
    copy.execute("UPDATE calc_traces SET content_zlib = x'00' WHERE transaction_id = 'A-T0000002'")
    _, problems = verify_evidence(copy)
    assert [p.ref for p in problems] == ["R-MAIN/A-T0000002"]


def test_rewriting_the_evidence_itself_breaks_the_chain(copy):
    _drop_guards(copy)
    seq = copy.execute("SELECT seq FROM evidence_log WHERE ref = 'R-MAIN/A-T0000001'").fetchone()[0]
    copy.execute("UPDATE evidence_log SET payload_hash = ? WHERE seq = ?", ("f" * 64, seq))
    _, problems = verify_evidence(copy)
    assert any(p.seq == seq and "record changed" in p.problem for p in problems)


def test_a_forged_signature_is_detected(copy):
    _drop_guards(copy)
    seq = copy.execute("SELECT seq FROM evidence_log WHERE signer IS NOT NULL LIMIT 1").fetchone()[0]
    copy.execute("UPDATE evidence_log SET signature = ? WHERE seq = ?", ("00" * 64, seq))
    _, problems = verify_evidence(copy)
    assert [(p.seq, "signature" in p.problem) for p in problems] == [(seq, True)]


def test_deleting_a_record_is_detected(copy):
    _drop_guards(copy)
    copy.execute("DELETE FROM evidence_log WHERE seq = 100")
    _, problems = verify_evidence(copy)
    assert problems  # sequence gap and broken chain


def test_evidence_log_refuses_edits_normally(copy):
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        copy.execute("UPDATE evidence_log SET ref = 'x' WHERE seq = 1")


def test_run_attestation_report_is_signed(main_run):
    conn, _, _ = main_run
    r = conn.execute("SELECT signer, signature, payload_json FROM evidence_log WHERE ref = 'attestation/R-MAIN'").fetchone()
    assert r["signer"] == "rateattest" and r["signature"]
    assert json.loads(r["payload_json"])["results"]["Discrepancy"] > 0
