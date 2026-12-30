"""Reading Brian2-style equation strings.

Nothing here is handed to eval. Expressions are parsed with ``ast`` and only a fixed set of node types and
function names is let through, so a model string cannot run Python code.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass

import sympy as sp


class ModelError(ValueError):
    """The model description cannot be used as written."""


# name: number of arguments
FUNCTIONS = {
    "exp": 1, "log": 1, "log10": 1, "sqrt": 1, "abs": 1, "sin": 1, "cos": 1, "tan": 1, "arcsin": 1,
    "arccos": 1, "arctan": 1, "sinh": 1, "cosh": 1, "tanh": 1, "exprel": 1, "sign": 1, "floor": 1,
    "ceil": 1, "int": 1, "clip": 3, "min": 2, "max": 2, "rand": 0, "randn": 0,
}

_FLAG = r"(?:unless refractory|constant over dt|constant|event-driven|clock-driven|summed|shared)"
_FLAGS_AT_END = re.compile(r"\(\s*(" + _FLAG + r"(?:\s*,\s*" + _FLAG + r")*)\s*\)\s*$")
_DIFF = re.compile(r"^d([A-Za-z]\w*)\s*/\s*dt\s*=\s*(.+)$")
_ASSIGN = re.compile(r"^([A-Za-z]\w*)\s*=(?!=)\s*(.+)$")
_NAME = re.compile(r"^([A-Za-z]\w*)$")


@dataclass
class Equation:
    kind: str                  # "diff", "sub" (name = expression) or "var" (declared only)
    name: str
    expr: ast.expr | None
    flags: frozenset
    text: str


def _logical_lines(text):
    buf = ""
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        buf = f"{buf} {line}" if buf else line
        if buf.endswith("\\"):
            buf = buf[:-1].rstrip()
            continue
        if buf.count("(") > buf.count(")") or re.search(r"[-+*/=]$", buf):
            continue
        yield buf
        buf = ""
    if buf:
        yield buf


def parse_equations(text: str) -> list[Equation]:
    """Split a block of equations. Units after ':' are accepted and ignored; flags are kept."""
    out, seen = [], set()
    for line in _logical_lines(text or ""):
        body, flags = line, frozenset()
        m = _FLAGS_AT_END.search(body)
        if m:
            flags = frozenset(f.strip() for f in m.group(1).split(","))
            body = body[:m.start()].rstrip()
        body = body.split(":", 1)[0].strip()
        if m := _DIFF.match(body):
            eq = Equation("diff", m.group(1), parse_expr(m.group(2)), flags, line)
        elif m := _ASSIGN.match(body):
            eq = Equation("sub", m.group(1), parse_expr(m.group(2)), flags, line)
        elif m := _NAME.match(body):
            eq = Equation("var", m.group(1), None, flags, line)
        else:
            raise ModelError(f"cannot read the equation line {line!r}")
        if eq.name in seen:
            raise ModelError(f"{eq.name!r} is defined twice")
        if eq.name in RESERVED:
            raise ModelError(f"{eq.name!r} is a reserved name")
        seen.add(eq.name)
        out.append(eq)
    return out


RESERVED = {"t", "dt", "i", "j", "xi", "N", "N_pre", "N_post", "lastspike", "lastupdate", "not_refractory"} | set(FUNCTIONS)

_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.Mod)
_UNARY = (ast.USub, ast.UAdd, ast.Not)
_CMP = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)


def _check(node, src):
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.BitXor):
            raise ModelError(f"use ** for powers, not ^ ({src!r})")
        if not isinstance(node.op, _BINOPS):
            raise ModelError(f"operator not supported in {src!r}")
        _check(node.left, src), _check(node.right, src)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, _UNARY):
        _check(node.operand, src)
    elif isinstance(node, ast.Compare) and all(isinstance(o, _CMP) for o in node.ops):
        _check(node.left, src)
        for c in node.comparators:
            _check(c, src)
    elif isinstance(node, ast.BoolOp):
        for v in node.values:
            _check(v, src)
    elif isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS or node.keywords:
            raise ModelError(f"unknown function in {src!r}. Known: {', '.join(sorted(FUNCTIONS))}")
        if len(node.args) != FUNCTIONS[node.func.id]:
            raise ModelError(f"{node.func.id}() takes {FUNCTIONS[node.func.id]} argument(s) ({src!r})")
        for a in node.args:
            _check(a, src)
    elif isinstance(node, ast.Name):
        if node.id.startswith("_"):
            raise ModelError(f"names may not start with an underscore ({node.id!r})")
    elif isinstance(node, ast.Constant) and isinstance(node.value, (int, float, bool)):
        pass
    else:
        raise ModelError(f"cannot use this in an expression: {src!r}")


def parse_expr(src: str) -> ast.expr:
    try:
        tree = ast.parse(str(src).strip(), mode="eval")
    except SyntaxError as e:
        raise ModelError(f"cannot read the expression {src!r}: {e.msg}") from None
    _check(tree.body, src)
    return tree.body


@dataclass
class Statement:
    target: str
    op: str                    # "=", "+=", "-=", "*=", "/="
    expr: ast.expr


_AUG = {ast.Add: "+=", ast.Sub: "-=", ast.Mult: "*=", ast.Div: "/="}


def parse_statements(text: str) -> list[Statement]:
    """Assignments for reset, on_pre and on_post, separated by newlines or ';'."""
    out = []
    for part in re.split(r"[;\n]", text or ""):
        part = part.split("#", 1)[0].strip()
        if not part:
            continue
        try:
            body = ast.parse(part).body
        except SyntaxError as e:
            raise ModelError(f"cannot read the statement {part!r}: {e.msg}") from None
        node = body[0] if len(body) == 1 else None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            st = Statement(node.targets[0].id, "=", node.value)
        elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and type(node.op) in _AUG:
            st = Statement(node.target.id, _AUG[type(node.op)], node.value)
        else:
            raise ModelError(f"only assignments such as 'v = v_reset' or 'g += w' are allowed, not {part!r}")
        _check(st.expr, part)
        out.append(st)
    return out


def names_in(node: ast.expr) -> set[str]:
    """Variable names used in an expression (function names left out)."""
    funcs = {id(n.func) for n in ast.walk(node) if isinstance(n, ast.Call)}
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and id(n) not in funcs}


def calls_in(node: ast.expr) -> set[str]:
    return {n.func.id for n in ast.walk(node) if isinstance(n, ast.Call)}


def all_names(node: ast.expr, subs: dict) -> set[str]:
    """Like names_in, following subexpressions."""
    out, todo, done = set(), [node], set()
    while todo:
        for n in names_in(todo.pop()):
            if n in subs:
                if n not in done:
                    done.add(n)
                    todo.append(subs[n])
            else:
                out.add(n)
    return out


def all_calls(node: ast.expr, subs: dict) -> set[str]:
    out, todo, done = set(), [node], set()
    while todo:
        cur = todo.pop()
        out |= calls_in(cur)
        for n in names_in(cur):
            if n in subs and n not in done:
                done.add(n)
                todo.append(subs[n])
    return out


def check_subexpressions(subs: dict):
    """Refuse subexpressions that refer back to themselves."""
    state = {}

    def visit(name):
        if state.get(name) == 1:
            raise ModelError(f"subexpression {name!r} depends on itself")
        if state.get(name) == 2:
            return
        state[name] = 1
        for n in names_in(subs[name]):
            if n in subs:
                visit(n)
        state[name] = 2

    for name in subs:
        visit(name)


# ------------------------------------------------------------------ to sympy (only for analysing linearity)

_SYMPY = {"exp": sp.exp, "log": sp.log, "sqrt": sp.sqrt, "abs": sp.Abs, "sin": sp.sin, "cos": sp.cos,
          "tan": sp.tan, "arcsin": sp.asin, "arccos": sp.acos, "arctan": sp.atan, "sinh": sp.sinh,
          "cosh": sp.cosh, "tanh": sp.tanh}


def _pairwise(name, parts):
    out = parts[0]
    for p in parts[1:]:
        out = sp.Function(name)(out, p)
    return out


def to_sympy(node: ast.expr, subs: dict) -> sp.Expr:
    if isinstance(node, ast.Constant):
        v = node.value
        return sp.Integer(int(v)) if isinstance(v, (int, bool)) else sp.Float(v, 17)
    if isinstance(node, ast.Name):
        return to_sympy(subs[node.id], subs) if node.id in subs else sp.Symbol(node.id)
    if isinstance(node, ast.BinOp):
        a, b = to_sympy(node.left, subs), to_sympy(node.right, subs)
        op = type(node.op)
        if op is ast.Add:
            return a + b
        if op is ast.Sub:
            return a - b
        if op is ast.Mult:
            return a * b
        if op is ast.Div:
            return a / b
        if op is ast.Pow:
            return a ** b
        return sp.Function("pymod")(a, b)
    if isinstance(node, ast.UnaryOp):
        a = to_sympy(node.operand, subs)
        if isinstance(node.op, ast.USub):
            return -a
        if isinstance(node.op, ast.UAdd):
            return a
        return sp.Function("lnot")(a)
    if isinstance(node, ast.Call):
        args = [to_sympy(a, subs) for a in node.args]
        f = node.func.id
        return _SYMPY[f](*args) if f in _SYMPY else sp.Function(f)(*args)
    if isinstance(node, ast.Compare):
        parts, left = [], to_sympy(node.left, subs)
        for op, c in zip(node.ops, node.comparators):
            right = to_sympy(c, subs)
            parts.append(sp.Function("cmp_" + type(op).__name__)(left, right))
            left = right
        return _pairwise("land", parts)
    if isinstance(node, ast.BoolOp):
        args = [to_sympy(v, subs) for v in node.values]
        return _pairwise("land" if isinstance(node.op, ast.And) else "lor", args)
    raise ModelError("unsupported expression")


def depends_inside_function(expr: sp.Expr, symbols: set) -> bool:
    """True if any of the symbols appears inside a function call (which rules out a linear system)."""
    for f in expr.atoms(sp.Function):
        if f.free_symbols & symbols:
            return True
    return False
