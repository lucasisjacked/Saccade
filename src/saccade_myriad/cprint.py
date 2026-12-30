"""Turning expressions into C.

Two routes. Expressions the user wrote (thresholds, statements, Euler right-hand sides) are printed straight
from their syntax tree, so the order of operations is the one that was typed. Expressions that had to be
rearranged with sympy (exponential Euler, the noise split, the constant part of a linear system) go through
sympy's C printer.
"""
from __future__ import annotations

import ast

import sympy as sp

from .equations import ModelError

_C_FUNCS = {
    "exp": "exp", "log": "log", "log10": "log10", "sqrt": "sqrt", "abs": "fabs", "sin": "sin",
    "cos": "cos", "tan": "tan", "arcsin": "asin", "arccos": "acos", "arctan": "atan", "sinh": "sinh",
    "cosh": "cosh", "tanh": "tanh", "exprel": "myr_exprel", "sign": "myr_sign", "floor": "floor",
    "ceil": "ceil", "int": "trunc", "clip": "myr_clip", "min": "fmin", "max": "fmax", "pymod": "myr_mod",
}
_BIN = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
_CMP = {ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">=", ast.Eq: "==", ast.NotEq: "!="}


def number(v) -> str:
    """A C double literal."""
    v = float(v)
    if v != v or v in (float("inf"), float("-inf")):
        raise ModelError("a constant in the model is not finite")
    s = repr(v)
    return f"({s})" if s.startswith("-") else s


def to_c(node: ast.expr, name) -> str:
    """``name(identifier)`` gives the C text for a variable."""
    if isinstance(node, ast.Constant):
        return number(node.value)
    if isinstance(node, ast.Name):
        return name(node.id)
    if isinstance(node, ast.BinOp):
        a, b = to_c(node.left, name), to_c(node.right, name)
        if isinstance(node.op, ast.Pow):
            return f"pow({a}, {b})"
        if isinstance(node.op, ast.Mod):
            return f"myr_mod({a}, {b})"
        return f"({a} {_BIN[type(node.op)]} {b})"
    if isinstance(node, ast.UnaryOp):
        a = to_c(node.operand, name)
        if isinstance(node.op, ast.USub):
            return f"(-{a})"
        if isinstance(node.op, ast.UAdd):
            return a
        return f"((double)!({a}))"
    if isinstance(node, ast.Compare):
        parts, left = [], to_c(node.left, name)
        for op, c in zip(node.ops, node.comparators):
            right = to_c(c, name)
            parts.append(f"({left} {_CMP[type(op)]} {right})")
            left = right
        return "((double)(" + " & ".join(parts) + "))"
    if isinstance(node, ast.BoolOp):
        op = " && " if isinstance(node.op, ast.And) else " || "
        return "((double)(" + op.join(f"({to_c(v, name)} != 0.0)" for v in node.values) + "))"
    if isinstance(node, ast.Call):
        f = node.func.id
        if f == "rand":
            return "myr_uniform(&C->rng)"
        if f == "randn":
            return "myr_normal(&C->rng)"
        return f"{_C_FUNCS[f]}(" + ", ".join(to_c(a, name) for a in node.args) + ")"
    raise ModelError("unsupported expression")


_SYMPY_USER = {
    "exprel": "myr_exprel", "sign": "myr_sign", "int": "trunc", "clip": "myr_clip", "min": "fmin",
    "max": "fmax", "pymod": "myr_mod", "floor": "floor", "ceil": "ceil", "log10": "log10",
    "cmp_Lt": "myr_lt", "cmp_LtE": "myr_le", "cmp_Gt": "myr_gt", "cmp_GtE": "myr_ge", "cmp_Eq": "myr_eq",
    "cmp_NotEq": "myr_ne", "land": "myr_and", "lor": "myr_or", "lnot": "myr_not",
}


def sympy_to_c(expr: sp.Expr, name) -> str:
    syms = sorted(expr.free_symbols, key=lambda s: s.name)
    marks = {s: sp.Symbol(f"MYRSYM{k}_") for k, s in enumerate(syms)}
    text = sp.ccode(expr.xreplace(marks), user_functions=_SYMPY_USER, strict=False)
    if "// Not supported" in text:
        raise ModelError(f"cannot write C for {expr}")
    # highest index first so that MYRSYM1_ is not replaced inside MYRSYM11_
    for k in range(len(syms) - 1, -1, -1):
        text = text.replace(f"MYRSYM{k}_", name(syms[k].name))
    return "(" + text + ")"
