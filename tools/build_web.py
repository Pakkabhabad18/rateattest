"""Build the browser version of the app into site/ (published on GitHub Pages).

The page loads stlite (Streamlit on Pyodide). Pyodide runs the same streamlit_app.py and the same engine in
the visitor's browser, so every visitor has a private workspace and nothing needs a server. The only server
is the AI proxy (worker/), which holds the model keys.

    uv run python tools/build_web.py [--proxy https://rateattest-ai.<account>.workers.dev]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

STLITE = "1.14.0"  # pinned: a new stlite release cannot change the judged app
REQUIREMENTS = ["pydantic", "cryptography", "pypdf"]  # both ship with Pyodide; httpx and pdfplumber are not needed there
DEFAULT_PROXY = "https://rateattest-ai.pakkabhabad18.workers.dev"
SOURCES = ["streamlit_app.py", "src/rateattest", "insurer_sim", "scoring", "data/rulebook", "data/sources"]
SKIP = {"make_sources.py"}  # needs fpdf2; only used to write the source PDFs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--proxy", default=DEFAULT_PROXY)
    ap.add_argument("--out", default=str(ROOT / "site"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.iterdir():  # empty it but keep the folder, so a local server running in it keeps working
        shutil.rmtree(old) if old.is_dir() else old.unlink()

    from rateattest.source_reader import save_layout  # the layout pass, saved so the browser needs no pdfplumber
    for pdf in sorted((ROOT / "data" / "sources").glob("*.pdf")):
        save_layout(pdf)

    files = []
    for src in SOURCES:
        p = ROOT / src
        for f in ([p] if p.is_file() else sorted(p.rglob("*"))):
            if f.is_file() and "__pycache__" not in f.parts and f.name not in SKIP and f.suffix in {".py", ".json", ".pdf"}:
                rel = f.relative_to(ROOT).as_posix()
                (out / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, out / rel)
                files.append(rel)
    (out / "web_config.json").write_text(json.dumps({"RATEATTEST_AI_PROXY": a.proxy}))
    files.append("web_config.json")

    # ?v=<content hash> on every file: after an update, browsers fetch exactly the files that changed
    ver = {r: hashlib.sha256((out / r).read_bytes()).hexdigest()[:10] for r in files}
    mounts = ",\n".join(f'      {json.dumps(r)}: {{url: "./{r}?v={ver[r]}"}}' for r in files)
    (out / "index.html").write_text(f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>RateAttest</title>
<meta name="description" content="RateAttest: independent evidence that every premium charged matches what was approved.">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/@stlite/browser@{STLITE}/build/stlite.css">
</head><body>
<noscript>RateAttest runs in your browser and needs JavaScript.</noscript>
<div id="boot" style="position:fixed;inset:0;display:flex;align-items:center;justify-content:center;background:#fff;
font-family:system-ui,sans-serif;color:#17231E;z-index:9999;text-align:center;padding:24px">
<div><div style="font-size:28px;font-weight:700;color:#1F4E3D">RateAttest</div>
<p>Independent evidence that every premium charged matches what was approved.</p>
<p><b>Starting in your browser:</b> loading Python and the engine, then checking 41,012 transactions.<br>
About 30 to 60 seconds the first time; quicker after that. Nothing is installed on your computer.</p></div></div>
<div id="root"></div>
<script>
new MutationObserver((_, o) => {{ if (document.querySelector('[data-testid="stSidebar"]')) {{
  document.getElementById("boot").remove(); o.disconnect(); }} }}).observe(document.body, {{childList: true, subtree: true}});
</script>
<script type="module">
import {{ mount }} from "https://cdn.jsdelivr.net/npm/@stlite/browser@{STLITE}/build/stlite.js";
mount({{
  requirements: {json.dumps(REQUIREMENTS)},
  entrypoint: "streamlit_app.py",
  streamlitConfig: {{"theme.primaryColor": "#1F6F50", "client.toolbarMode": "viewer"}},
  files: {{
{mounts}
  }}
}}, document.getElementById("root"));
</script>
</body></html>
""")
    (out / ".nojekyll").write_text("")
    print(f"site/: {len(files)} files, proxy {a.proxy}")


if __name__ == "__main__":
    main()
