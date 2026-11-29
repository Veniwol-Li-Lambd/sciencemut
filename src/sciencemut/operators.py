"""Mutation operators that model real mistakes in scientific Python code.

Each operator finds sites in a module's AST and can rewrite one site at a time.
"""
from __future__ import annotations

import ast
import copy
from dataclasses import dataclass

NP_NAMES = {"np", "numpy", "jnp", "math", "torch", "scipy"}


@dataclass(frozen=True)
class Site:
    operator: str
    lineno: int
    col: int
    before: str
    after: str
    index: int  # index of the site among this operator's sites in the file


def _attr_name(node: ast.AST) -> str | None:
    """Return 'np.log' for np.log, 'log' for bare log, None otherwise."""
    if isinstance(node, ast.Attribute):
        base = node.value
        if isinstance(base, ast.Name):
            return f"{base.id}.{node.attr}"
        if isinstance(base, ast.Attribute) and isinstance(base.value, ast.Name):
            return f"{base.value.id}.{base.attr}.{node.attr}"
        return f"?.{node.attr}"
    if isinstance(node, ast.Name):
        return node.id
    return None


def _tail(name: str | None) -> str | None:
    return name.rsplit(".", 1)[-1] if name else None


class Operator:
    name = "base"
    description = ""

    def matches(self, node: ast.AST) -> bool:
        raise NotImplementedError

    def rewrite(self, node: ast.AST) -> ast.AST:
        raise NotImplementedError


class DropAngleConversion(Operator):
    name = "angle-units"
    description = "Drops a degrees/radians conversion (deg2rad, radians, rad2deg, degrees)."
    FUNCS = {"deg2rad", "radians", "rad2deg", "degrees"}

    def matches(self, node):
        return (isinstance(node, ast.Call) and len(node.args) == 1 and not node.keywords
                and _tail(_attr_name(node.func)) in self.FUNCS)

    def rewrite(self, node):
        return node.args[0]


class SwapLogBase(Operator):
    name = "log-base"
    description = "Swaps natural log and log10 (or log2)."
    SWAP = {"log": "log10", "log10": "log", "log2": "log"}

    def matches(self, node):
        if not isinstance(node, ast.Call):
            return False
        n = _attr_name(node.func)
        return isinstance(node.func, ast.Attribute) and _tail(n) in self.SWAP and len(node.args) == 1

    def rewrite(self, node):
        node.func.attr = self.SWAP[node.func.attr]
        return node


class FlipDdof(Operator):
    name = "ddof"
    description = "Population vs sample variance: toggles ddof between 0 and 1."
    FUNCS = {"std", "var", "nanstd", "nanvar"}

    def matches(self, node):
        return isinstance(node, ast.Call) and _tail(_attr_name(node.func)) in self.FUNCS

    def rewrite(self, node):
        for kw in node.keywords:
            if kw.arg == "ddof":
                cur = kw.value.value if isinstance(kw.value, ast.Constant) else None
                kw.value = ast.Constant(0 if cur == 1 else 1)
                return node
        node.keywords.append(ast.keyword(arg="ddof", value=ast.Constant(1)))
        return node


class SwapAxis(Operator):
    name = "axis"
    description = "Reduces along the wrong axis (axis=0 <-> axis=1, -1 <-> 0)."
    SWAP = {0: 1, 1: 0, -1: 0, 2: 1}

    def matches(self, node):
        if not isinstance(node, ast.Call):
            return False
        return any(kw.arg == "axis" and isinstance(kw.value, ast.Constant)
                   and kw.value.value in self.SWAP for kw in node.keywords)

    def rewrite(self, node):
        for kw in node.keywords:
            if kw.arg == "axis" and isinstance(kw.value, ast.Constant) and kw.value.value in self.SWAP:
                kw.value = ast.Constant(self.SWAP[kw.value.value])
                break
        return node


class MeanMedian(Operator):
    name = "mean-median"
    description = "Swaps mean and median."
    SWAP = {"mean": "median", "median": "mean", "nanmean": "nanmedian", "nanmedian": "nanmean"}

    def matches(self, node):
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name) and node.func.value.id in NP_NAMES
                and node.func.attr in self.SWAP)

    def rewrite(self, node):
        node.func.attr = self.SWAP[node.func.attr]
        return node


class LowerPrecision(Operator):
    name = "float32"
    description = "Silently computes in float32 instead of float64."

    def matches(self, node):
        return (isinstance(node, ast.Attribute) and node.attr == "float64"
                and isinstance(node.value, ast.Name) and node.value.id in NP_NAMES)

    def rewrite(self, node):
        node.attr = "float32"
        return node


class UnitFactor(Operator):
    name = "unit-factor"
    description = "Missing or doubled unit conversion: scales a decimal constant by 1000."

    def matches(self, node):
        return (isinstance(node, ast.Constant) and isinstance(node.value, float)
                and node.value not in (0.0, 1.0, 0.5, 2.0) and not getattr(node, "_in_annotation", False))

    def rewrite(self, node):
        return ast.Constant(node.value * 1000.0)


class OffByOneRange(Operator):
    name = "off-by-one"
    description = "Off-by-one loop bound: range(n) -> range(n - 1), range(a, b) -> range(a, b - 1)."

    def matches(self, node):
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "range" and 1 <= len(node.args) <= 2)

    def rewrite(self, node):
        stop = node.args[-1]
        node.args[-1] = ast.BinOp(left=stop, op=ast.Sub(), right=ast.Constant(1))
        return node


class FlipSign(Operator):
    name = "sign"
    description = "Sign convention mistake: drops a unary minus."

    def matches(self, node):
        return isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) \
            and not isinstance(node.operand, ast.Constant)

    def rewrite(self, node):
        return node.operand


class IntegerDivision(Operator):
    name = "int-div"
    description = "True division vs floor division."

    def matches(self, node):
        return isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv))

    def rewrite(self, node):
        node.op = ast.FloorDiv() if isinstance(node.op, ast.Div) else ast.Div()
        return node


ALL = [DropAngleConversion(), SwapLogBase(), FlipDdof(), SwapAxis(), MeanMedian(),
       LowerPrecision(), UnitFactor(), OffByOneRange(), FlipSign(), IntegerDivision()]
BY_NAME = {op.name: op for op in ALL}


def _mark_skips(tree: ast.AST) -> None:
    """Mark nodes we should not mutate (annotations, docstrings, default args of tests)."""
    for node in ast.walk(tree):
        for field in ("annotation", "returns"):
            sub = getattr(node, field, None)
            if sub is not None:
                for n in ast.walk(sub):
                    n._in_annotation = True


def find_sites(source: str, operators=ALL) -> list[Site]:
    tree = ast.parse(source)
    _mark_skips(tree)
    sites = []
    for op in operators:
        i = 0
        for node in ast.walk(tree):
            if getattr(node, "_in_annotation", False):
                continue
            if op.matches(node):
                before = ast.unparse(node)
                after = ast.unparse(op.rewrite(copy.deepcopy(node)))
                if before != after:
                    sites.append(Site(op.name, getattr(node, "lineno", 0), getattr(node, "col_offset", 0),
                                      before[:80], after[:80], i))
                i += 1
    return sites


def apply(source: str, site: Site) -> str:
    """Return source with exactly one site mutated."""
    tree = ast.parse(source)
    _mark_skips(tree)
    op = BY_NAME[site.operator]
    # Sites are indexed in ast.walk (breadth-first) order, as in find_sites.
    order = [n for n in ast.walk(tree) if not getattr(n, "_in_annotation", False) and op.matches(n)]
    target = order[site.index]

    class Replace(ast.NodeTransformer):
        def visit(self, node):
            if node is target:
                return op.rewrite(node)
            return super().visit(node)

    new = Replace().visit(tree)
    ast.fix_missing_locations(new)
    return ast.unparse(new)
