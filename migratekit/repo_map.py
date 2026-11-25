"""Plain-code repository analysis for the planner. No LLM.

Finds the application modules that still use Pydantic v1 constructs, the import
graph between them, and which test files cover each one.
"""
from __future__ import annotations

import ast
import io
import re
import tokenize
from dataclasses import dataclass, field
from pathlib import Path

from migratekit.repo_tools import HIDDEN_PARTS

V1_PATTERNS = {
    "@validator": r"@validator\b",
    "@root_validator": r"@root_validator\b",
    "class Config": r"^\s*class Config\b",
    ".dict(": r"\.dict\(",
    ".json(": r"\.json\(",
    "parse_obj": r"\bparse_obj\b",
    "parse_raw": r"\bparse_raw\b",
    ".copy(": r"\.copy\(",
}


def is_test_path(rel: str) -> bool:
    parts = Path(rel).parts
    name = parts[-1]
    return (
        "tests" in parts or "test" in parts
        or name.startswith("test_") or name.endswith("_test.py") or name == "conftest.py"
    )


def _code_only(text: str) -> str:
    """The source with comments and string literals blanked out, line numbers kept."""
    lines = text.splitlines()
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, SyntaxError):
        return text
    for tok in reversed(tokens):  # right to left, so earlier columns stay valid
        if tok.type not in (tokenize.COMMENT, tokenize.STRING):
            continue
        (r0, c0), (r1, c1) = tok.start, tok.end
        for r in range(r0, r1 + 1):
            line = lines[r - 1]
            a = c0 if r == r0 else 0
            b = c1 if r == r1 else len(line)
            lines[r - 1] = line[:a] + " " * (b - a) + line[b:]
    return "\n".join(lines)


def protected_snapshot(root: str | Path) -> dict[str, bytes]:
    """Bytes of every test file and pytest.ini, to prove afterwards nobody edited them."""
    root = Path(root)
    out = {}
    for f in sorted(root.rglob("*")):
        rel = f.relative_to(root).as_posix()
        if f.is_file() and ".git" not in f.parts and (is_test_path(rel) or f.name == "pytest.ini"):
            out[rel] = f.read_bytes()
    return out


def v1_hits(text: str) -> list[str]:
    """'line: construct' for every v1-style construct in a file's code
    (mentions in comments and docstrings do not count)."""
    hits = []
    for n, line in enumerate(_code_only(text).splitlines(), 1):
        for label, rx in V1_PATTERNS.items():
            if re.search(rx, line):
                hits.append(f"{n}: {label}")
    return hits


@dataclass
class ModuleInfo:
    path: str                                       # e.g. "app/order.py"
    imports: list[str] = field(default_factory=list)  # repo modules it imports
    v1: list[str] = field(default_factory=list)     # v1 constructs found
    tests: list[str] = field(default_factory=list)  # test files that import it


@dataclass
class RepoMap:
    modules: dict[str, ModuleInfo]                  # only modules needing migration
    test_files: list[str]
    test_deps: dict[str, list[str]] = field(default_factory=dict)  # test -> modules it imports

    def describe(self) -> str:
        lines = []
        for m in self.modules.values():
            lines.append(f"- {m.path}")
            lines.append(f"    imports: {', '.join(m.imports) or '(no repo modules)'}")
            lines.append(f"    v1 constructs: {'; '.join(m.v1)}")
            lines.append(f"    tests: {', '.join(m.tests) or '(none)'}")
        return "\n".join(lines)


def _py_files(root: Path) -> list[str]:
    out = []
    for f in sorted(root.rglob("*.py")):
        rel = f.relative_to(root)
        if not any(part in HIDDEN_PARTS for part in rel.parts):
            out.append(rel.as_posix())
    return out


def _module_name(rel: str) -> str:
    parts = list(Path(rel).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def _imported_modules(rel: str, text: str) -> set[str]:
    """Dotted names this file imports, with relative imports made absolute."""
    package = _module_name(rel).split(".")
    if not rel.endswith("__init__.py"):
        package = package[:-1]
    names: set[str] = set()
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            names.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = package[: len(package) - node.level + 1]
                mod = ".".join(base + ([node.module] if node.module else []))
            else:
                mod = node.module or ""
            names.add(mod)
            # "from app import user" imports the submodule app.user
            names.update(f"{mod}.{a.name}" for a in node.names)
    return names


def analyze_repo(root: str | Path) -> RepoMap:
    root = Path(root)
    files = _py_files(root)
    by_name = {_module_name(f): f for f in files}

    def resolve(rel: str) -> set[str]:
        text = (root / rel).read_text(encoding="utf-8", errors="replace")
        return {by_name[n] for n in _imported_modules(rel, text) if n in by_name} - {rel}

    modules: dict[str, ModuleInfo] = {}
    for rel in files:
        if is_test_path(rel):
            continue
        hits = v1_hits((root / rel).read_text(encoding="utf-8", errors="replace"))
        if hits:
            modules[rel] = ModuleInfo(path=rel, v1=hits)
    for m in modules.values():
        m.imports = sorted(resolve(m.path) & modules.keys())

    test_files = [f for f in files if is_test_path(f) and Path(f).name != "conftest.py"]
    test_deps: dict[str, list[str]] = {}
    for t in test_files:
        deps = sorted(resolve(t) & modules.keys())
        test_deps[t] = deps
        for dep in deps:
            modules[dep].tests.append(t)
    return RepoMap(modules=modules, test_files=test_files, test_deps=test_deps)
