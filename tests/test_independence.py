"""RateAttest must stay independent of the system it checks.

src/rateattest may never import insurer_sim (the simulated insurer's pricing code), and may never
refer to production configuration. This is principle 1 in the proposal, enforced as a test.
"""

import ast
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "rateattest"
FORBIDDEN_MODULES = {"insurer_sim"}
FORBIDDEN_STRINGS = ("insurer_sim", "production_config")


def _python_files():
    files = sorted(PACKAGE.rglob("*.py"))
    assert files, "package not found"
    return files


def test_package_never_imports_the_insurer_simulator():
    offenders = []
    for path in _python_files():
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for name in names:
                if name.split(".")[0] in FORBIDDEN_MODULES:
                    offenders.append(f"{path.name}:{node.lineno} imports {name}")
    assert not offenders, offenders


def test_package_code_does_not_reference_insurer_paths():
    offenders = []
    for path in _python_files():
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                # Docstrings may explain the rule; only executable string values count.
                if any(s in node.value for s in FORBIDDEN_STRINGS) and "\n" not in node.value:
                    offenders.append(f"{path.name}:{node.lineno}")
    assert not offenders, offenders
