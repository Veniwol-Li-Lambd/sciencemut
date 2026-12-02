"""Classify where each test's expected value comes from.

A test whose expected value can only have come from running the code under test
checks that the code still does what it did, not that it is right. This module
does not prove where a value came from; it sorts assertions into evidence
classes that a reviewer can check.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path

ASSERT_FUNCS = {
    "assert_allclose", "assert_array_almost_equal", "assert_almost_equal", "assert_equal",
    "assert_array_equal", "assert_approx_equal", "assert_array_almost_equal_nulp",
    "assertAlmostEqual", "assertEqual", "allclose", "isclose",
    "assert_close", "assert_tensor_equal",
}
PROPERTY_CALLS = {"isfinite", "isinstance", "len", "all", "any", "isnan", "issubdtype", "callable", "hasattr"}
ANALYTIC_NAMES = {"pi", "e", "inf", "sqrt", "exp", "log", "cos", "sin", "tan", "arctan", "atan", "zeros",
                  "ones", "eye", "arange", "linspace", "full", "tau"}
ORACLE_COMMENT = re.compile(r"#\s*oracle\s*:", re.I)

CLASSES = ("annotated", "analytic", "short-literal", "long-literal", "derived", "non-numeric", "property-only", "no-assert")
# What a reviewer should do with each class.
MEANING = {
    "annotated": "expected value has a stated source",
    "analytic": "expected value is a closed form (pi, sqrt, exp...)",
    "short-literal": "expected value is a short number a person could know or derive",
    "long-literal": "expected value has 10+ significant digits: most likely pasted from the code's own output",
    "derived": "expected value is computed in the test; circular if it calls the code under test",
    "non-numeric": "compares strings, booleans or None, not a computed number",
    "property-only": "checks shape/type/length/finiteness only, no value is checked",
    "no-assert": "runs the code, checks nothing",
}


@dataclass
class TestOracle:
    file: str
    test: str
    lineno: int
    klass: str
    detail: str = ""
    circular_calls: list[str] = field(default_factory=list)


def _sig_digits(x: float) -> int:
    s = repr(abs(x)).lower()
    if "e" in s:
        s = s.split("e")[0]
    s = s.replace(".", "").lstrip("0")
    return len(s.rstrip("0")) if "." in repr(x) else len(s)


def _numbers(node: ast.AST) -> list[float]:
    out = []
    for n in ast.walk(node):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            out.append(n.value)
    return out


def _names(node: ast.AST) -> set[str]:
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
    return out


def _calls(node: ast.AST) -> set[str]:
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Call):
            f = n.func
            out.add(f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "?"))
    return out


def _expected_side(stmt: ast.AST):
    """Return (actual, expected) expression pair for one assertion, or (None, None) if property-only."""
    if isinstance(stmt, ast.Assert):
        t = stmt.test
        if isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], (ast.Eq, ast.Lt, ast.LtE)):
            left, right = t.left, t.comparators[0]
            if isinstance(t.ops[0], ast.Eq):
                # pytest.approx(x) wraps the expected value
                for side, other in ((right, left), (left, right)):
                    if isinstance(side, ast.Call) and getattr(side.func, "attr", getattr(side.func, "id", "")) == "approx":
                        return other, side.args[0] if side.args else side
                return left, right
            # abs(a - b) < tol
            if isinstance(left, ast.Call) and getattr(left.func, "id", "") == "abs" and left.args \
                    and isinstance(left.args[0], ast.BinOp) and isinstance(left.args[0].op, ast.Sub):
                return left.args[0].left, left.args[0].right
            return None, None
        if isinstance(t, ast.Call):
            name = getattr(t.func, "attr", getattr(t.func, "id", ""))
            if name in ("allclose", "isclose", "array_equal", "equal", "assert_close") and len(t.args) >= 2:
                return t.args[0], t.args[1]
        return None, None
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        c = stmt.value
        name = getattr(c.func, "attr", getattr(c.func, "id", ""))
        if name in ASSERT_FUNCS and len(c.args) >= 2:
            return c.args[0], c.args[1]
    return None, None


def _is_assertion(stmt) -> bool:
    if isinstance(stmt, ast.Assert):
        return True
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        name = getattr(stmt.value.func, "attr", getattr(stmt.value.func, "id", ""))
        return name in ASSERT_FUNCS or name.startswith("assert")
    if isinstance(stmt, ast.With):
        for item in stmt.items:
            ce = item.context_expr
            if isinstance(ce, ast.Call) and getattr(ce.func, "attr", "") in ("raises", "warns", "assertRaises"):
                return True
    return False


SHAPE_ATTRS = {"shape", "ndim", "dtype", "size", "keys", "columns", "index", "name", "__class__"}


def is_property_expr(expr: ast.AST) -> bool:
    """True for len(x), x.shape, type(x), x.dtype and similar: not a computed value."""
    if isinstance(expr, ast.Call):
        f = expr.func
        name = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
        return name in {"len", "type", "isinstance", "sorted", "set", "list", "keys"}
    if isinstance(expr, ast.Attribute):
        return expr.attr in SHAPE_ATTRS
    if isinstance(expr, ast.Subscript):
        return is_property_expr(expr.value)
    return False


def classify_expected(expr: ast.AST, assigned: dict[str, ast.AST], under_test: set[str],
                      actual: ast.AST | None = None) -> tuple[str, str, list[str]]:
    if actual is not None and is_property_expr(actual):
        return "property-only", ast.unparse(actual)[:60], []
    # Follow one level of local assignment: expected = 0.12345...
    if isinstance(expr, ast.Name) and expr.id in assigned:
        expr = assigned[expr.id]
    if isinstance(expr, ast.Constant) and (isinstance(expr.value, (str, bytes, bool)) or expr.value is None):
        return "non-numeric", repr(expr.value)[:60], []
    if isinstance(expr, (ast.Tuple, ast.List)) and all(isinstance(e, ast.Constant) and isinstance(e.value, int) for e in expr.elts):
        return "property-only", ast.unparse(expr)[:60], []
    calls = _calls(expr)
    circ = sorted(calls & under_test)
    if circ:
        return "derived", "calls " + ", ".join(circ), circ
    nums = [x for x in _numbers(expr) if isinstance(x, float)]
    names = _names(expr) - {"np", "numpy", "math", "pytest", "approx", "array", "asarray"}
    if any(_sig_digits(x) >= 10 for x in nums):
        best = max(nums, key=_sig_digits)
        return "long-literal", repr(best), []
    if names & ANALYTIC_NAMES and not (names - ANALYTIC_NAMES - {"dtype", "float64", "float32"}):
        return "analytic", ast.unparse(expr)[:60], []
    if not (names - {"dtype", "float64", "float32", "int64"}):
        return "short-literal", ast.unparse(expr)[:60], []
    return "derived", ast.unparse(expr)[:60], []


def scan_file(path: Path, under_test: set[str]) -> list[TestOracle]:
    src = path.read_text(encoding="utf-8", errors="replace")
    lines = src.splitlines()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return []
    out = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) or not fn.name.startswith("test"):
            continue
        assigned = {}
        for st in ast.walk(fn):
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                assigned[st.targets[0].id] = st.value
        asserts = [s for s in ast.walk(fn) if _is_assertion(s)]
        if not asserts:
            out.append(TestOracle(str(path), fn.name, fn.lineno, "no-assert"))
            continue
        rank = {k: i for i, k in enumerate(CLASSES)}
        best = None
        for s in asserts:
            # The source may be stated on the assertion line or on the comment line just above it.
            here = lines[s.lineno - 1] if s.lineno - 1 < len(lines) else ""
            above = lines[s.lineno - 2].strip() if s.lineno >= 2 else ""
            note = here if ORACLE_COMMENT.search(here) else (above if above.startswith("#") and ORACLE_COMMENT.search(above) else "")
            if note:
                cand = ("annotated", note.split("#", 1)[1].split(":", 1)[1].strip()[:60], [])
            else:
                actual, expected = _expected_side(s)
                cand = ("property-only", "", []) if expected is None else classify_expected(expected, assigned, under_test, actual)
            # A test is as good as its best value check.
            if best is None or rank[cand[0]] < rank[best[0]]:
                best = cand
        out.append(TestOracle(str(path), fn.name, fn.lineno, best[0], best[1], best[2]))
    return out


def public_names(src_dir: Path) -> set[str]:
    """Function and class names defined in the code under test."""
    names = set()
    for p in src_dir.rglob("*.py"):
        if "test" in p.name or "tests" in p.parts:
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
        except SyntaxError:
            continue
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)) and not n.name.startswith("_"):
                names.add(n.name)
    return names


def scan(tests_dir: Path, src_dir: Path) -> list[TestOracle]:
    under_test = public_names(src_dir)
    out = []
    files = [tests_dir] if tests_dir.is_file() else sorted(tests_dir.rglob("test*.py"))
    for p in files:
        out.extend(scan_file(p, under_test))
    return out
