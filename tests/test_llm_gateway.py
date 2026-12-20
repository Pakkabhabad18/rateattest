"""The AI gateway: proxy mode sends no key, and the browser layout fallback refuses a changed PDF."""

import json
from pathlib import Path

import pytest

from rateattest import llm as llm_mod
from rateattest import source_reader as sr

SOURCES = Path(__file__).resolve().parent.parent / "data" / "sources"


def test_proxy_mode_sends_no_key(monkeypatch):
    monkeypatch.setenv("RATEATTEST_AI_PROXY", "https://proxy.example/")
    monkeypatch.setenv("SARVAM_API_KEY", "secret-should-not-travel")
    seen = {}

    def fake_post(url, body, headers, timeout):
        seen.update(url=url, headers=headers, body=body)
        return 200, json.dumps({"choices": [{"message": {"content": "OK"}}], "usage": {}})

    monkeypatch.setattr(llm_mod, "_post", fake_post)
    reply = llm_mod.LLM().complete("s", "u", purpose="test")
    assert reply.text == "OK"
    assert seen["url"] == "https://proxy.example/sarvam"
    assert seen["headers"] == {}
    assert "secret-should-not-travel" not in json.dumps(seen)


def test_proxy_mode_gemini_route(monkeypatch):
    monkeypatch.setenv("RATEATTEST_AI_PROXY", "https://proxy.example")
    l = llm_mod.LLM()
    assert l._target("gemini") == (f"https://proxy.example/gemini/{l.gemini_model}", {})


def _no_pdfplumber(path):
    raise ImportError("pdfplumber is not available in the browser")


def test_saved_layout_used_without_pdfplumber(monkeypatch):
    pdf = SOURCES / "bookA_filed_rate_schedule.pdf"
    expected = sr.extract_layout(pdf)
    monkeypatch.setattr(sr, "extract_layout", _no_pdfplumber)
    assert sr.read_pdf(pdf) == expected


def test_saved_layout_refused_when_pdf_changed(monkeypatch, tmp_path):
    pdf = SOURCES / "bookA_filed_rate_schedule.pdf"
    copy = tmp_path / pdf.name
    copy.write_bytes(pdf.read_bytes() + b"\n% changed")
    sr.layout_path(copy).write_text(sr.layout_path(pdf).read_text())
    monkeypatch.setattr(sr, "extract_layout", _no_pdfplumber)
    with pytest.raises(ValueError, match="does not match"):
        sr.read_pdf(copy)
