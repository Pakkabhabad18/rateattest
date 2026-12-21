"""Language-model access: Sarvam first, Gemini as fallback. Used ONLY for reading documents and
writing text. Never for premiums, refunds, interest or decisions.

Two ways to reach the models:
  * direct: keys come from the environment (.env locally, Streamlit secrets on a server):
        SARVAM_API_KEY, GEMINI_API_KEY, optional SARVAM_MODEL, GEMINI_MODEL
  * proxy: RATEATTEST_AI_PROXY names our Cloudflare Worker (worker/). The hosted page runs in the
        visitor's browser, so it must never hold a key: the Worker adds the key, caps usage, and
        forwards the same request body. Code here sends no key in proxy mode.
Every call is logged to the llm_usage table (provider, model, purpose, tokens, outcome) so credit use
can be tracked.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import sys

try:  # httpx on a normal Python; in the browser (Pyodide) the request goes through XMLHttpRequest instead
    import httpx
    _HTTP_ERRORS: tuple = (httpx.HTTPError,)
except ImportError:  # pragma: no cover - browser only
    httpx = None
    _HTTP_ERRORS = ()

SARVAM_URL = "https://api.sarvam.ai/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

USAGE_SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_usage (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL, purpose TEXT NOT NULL,
    prompt_tokens INTEGER, completion_tokens INTEGER, seconds REAL, ok INTEGER NOT NULL, error TEXT
);
"""


class LLMError(RuntimeError):
    pass


def load_dotenv(path: str | Path = ".env") -> None:
    """Minimal .env reader (KEY=VALUE lines). Existing environment variables win."""
    p = Path(path)
    if not p.exists():
        return
    for line in p.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


@dataclass
class LLMReply:
    text: str
    provider: str
    model: str
    prompt_tokens: int | None
    completion_tokens: int | None
    seconds: float


def _json_from(text: str) -> dict:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < 0:
        raise LLMError("reply contained no JSON object")
    # Numbers are kept as the exact text the model wrote (never via float), so 450.00 stays 450.00.
    return json.loads(text[start:end + 1], parse_float=str, parse_int=str)


def _get(url: str, timeout: float = 20.0) -> tuple[int, str]:
    if sys.platform == "emscripten":  # pragma: no cover - browser only
        from js import XMLHttpRequest
        xhr = XMLHttpRequest.new()
        xhr.open("GET", url, False)
        try:
            xhr.send()
        except Exception as exc:
            raise LLMError(f"network error: {exc}") from exc
        return int(xhr.status), str(xhr.responseText)
    r = httpx.get(url, timeout=timeout)
    return r.status_code, r.text


def proxy_usage(proxy: str) -> dict:
    """Totals the AI proxy keeps for all visitors (calls and tokens per provider, today's cap)."""
    status, text = _get(proxy.rstrip("/") + "/usage")
    if status != 200:
        raise LLMError(f"proxy HTTP {status}")
    return json.loads(text)


def _post(url: str, body: dict, headers: dict, timeout: float) -> tuple[int, str]:
    """POST JSON, return (status, text). One function so the browser and the server share every other line."""
    if sys.platform == "emscripten":  # pragma: no cover - runs only inside Pyodide (stlite)
        from js import XMLHttpRequest  # synchronous XHR is allowed in the web worker stlite runs in
        xhr = XMLHttpRequest.new()
        xhr.open("POST", url, False)
        xhr.setRequestHeader("content-type", "application/json")
        for k, v in headers.items():
            xhr.setRequestHeader(k, v)
        try:
            xhr.send(json.dumps(body))
        except Exception as exc:  # network failure or CORS refusal
            raise LLMError(f"network error: {exc}") from exc
        return int(xhr.status), str(xhr.responseText)
    r = httpx.post(url, json=body, timeout=timeout, headers=headers)
    return r.status_code, r.text


class LLM:
    def __init__(self, conn: sqlite3.Connection | None = None, timeout: float = 180.0):
        load_dotenv()
        self.conn = conn
        if conn is not None:
            conn.executescript(USAGE_SCHEMA)
        self.timeout = timeout
        self.sarvam_key = os.environ.get("SARVAM_API_KEY", "").strip()
        self.gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        self.sarvam_model = os.environ.get("SARVAM_MODEL", "sarvam-105b")
        self.gemini_model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.proxy = os.environ.get("RATEATTEST_AI_PROXY", "").strip().rstrip("/")

    @property
    def available(self) -> list[str]:
        if self.proxy:  # the Worker holds both keys
            return ["sarvam", "gemini"]
        return [n for n, k in (("sarvam", self.sarvam_key), ("gemini", self.gemini_key)) if k]

    def _target(self, provider: str) -> tuple[str, dict]:
        if self.proxy:
            path = "/sarvam" if provider == "sarvam" else f"/gemini/{self.gemini_model}"
            return self.proxy + path, {}
        if provider == "sarvam":
            return SARVAM_URL, {"api-subscription-key": self.sarvam_key, "Authorization": f"Bearer {self.sarvam_key}"}
        return GEMINI_URL.format(model=self.gemini_model), {"x-goog-api-key": self.gemini_key}

    def _log(self, provider, model, purpose, pt, ct, secs, ok, error=None):
        if self.conn is None:
            return
        self.conn.execute(
            "INSERT INTO llm_usage (at, provider, model, purpose, prompt_tokens, completion_tokens, seconds, ok, error) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), provider, model, purpose, pt, ct,
             round(secs, 2), int(ok), (error or "")[:500]))
        self.conn.commit()

    def _sarvam(self, system: str, user: str, want_json: bool, max_tokens: int) -> LLMReply:
        body = {"model": self.sarvam_model, "messages": [{"role": "system", "content": system},
                                                         {"role": "user", "content": user}],
                "temperature": 0.2, "max_tokens": max_tokens, "reasoning_effort": "low"}
        if want_json:
            body["response_format"] = {"type": "json_object"}
        t0 = time.time()
        url, headers = self._target("sarvam")
        status, text = _post(url, body, headers, self.timeout)
        if status != 200:
            raise LLMError(f"Sarvam HTTP {status}: {text[:300]}")
        d = json.loads(text)
        text = (d["choices"][0]["message"].get("content") or "").strip()
        if not text:
            raise LLMError(f"Sarvam returned no content (finish_reason={d['choices'][0].get('finish_reason')})")
        u = d.get("usage") or {}
        return LLMReply(text, "sarvam", self.sarvam_model, u.get("prompt_tokens"), u.get("completion_tokens"),
                        time.time() - t0)

    def _gemini(self, system: str, user: str, want_json: bool, max_tokens: int) -> LLMReply:
        cfg = {"temperature": 0.2, "maxOutputTokens": max_tokens}
        if want_json:
            cfg["responseMimeType"] = "application/json"
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}], "generationConfig": cfg}
        t0 = time.time()
        url, headers = self._target("gemini")
        status, text = _post(url, body, headers, self.timeout)
        if status != 200:
            raise LLMError(f"Gemini HTTP {status}: {text[:300]}")
        d = json.loads(text)
        try:
            text = "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"]).strip()
        except (KeyError, IndexError) as exc:
            raise LLMError(f"Gemini reply had no text: {str(d)[:300]}") from exc
        u = d.get("usageMetadata") or {}
        return LLMReply(text, "gemini", self.gemini_model, u.get("promptTokenCount"), u.get("candidatesTokenCount"),
                        time.time() - t0)

    def complete(self, system: str, user: str, purpose: str, want_json: bool = False,
                 max_tokens: int = 4096, prefer: str | None = None) -> LLMReply:
        """Try Sarvam, then Gemini (or `prefer` first). Raises LLMError if neither is configured or both fail."""
        errors = []
        order = sorted(self.available, key=lambda n: n != prefer) if prefer else self.available
        for name in order:
            call = self._sarvam if name == "sarvam" else self._gemini
            model = self.sarvam_model if name == "sarvam" else self.gemini_model
            t0 = time.time()
            try:
                reply = call(system, user, want_json, max_tokens)
                if want_json:
                    _json_from(reply.text)  # must parse, or try the next provider
                self._log(name, model, purpose, reply.prompt_tokens, reply.completion_tokens, reply.seconds, True)
                return reply
            except (LLMError, json.JSONDecodeError, KeyError, *_HTTP_ERRORS) as exc:
                self._log(name, model, purpose, None, None, time.time() - t0, False, str(exc))
                errors.append(f"{name}: {exc}")
        if not errors:
            raise LLMError("no language model configured: set SARVAM_API_KEY or GEMINI_API_KEY")
        raise LLMError("; ".join(errors))

    def complete_json(self, system: str, user: str, purpose: str, max_tokens: int = 8192,
                      prefer: str | None = None) -> tuple[dict, LLMReply]:
        reply = self.complete(system, user, purpose, want_json=True, max_tokens=max_tokens, prefer=prefer)
        return _json_from(reply.text), reply


def usage_summary(conn: sqlite3.Connection) -> list[dict]:
    conn.executescript(USAGE_SCHEMA)
    return [dict(r) for r in conn.execute(
        "SELECT provider, model, COUNT(*) calls, SUM(ok) ok, SUM(COALESCE(prompt_tokens,0)) prompt_tokens, "
        "SUM(COALESCE(completion_tokens,0)) completion_tokens FROM llm_usage GROUP BY provider, model")]
