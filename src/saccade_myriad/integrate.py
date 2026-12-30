"""Numerical integration methods.

The default choice follows Brian2: the exact solution if the equations are linear with constant coefficients,
otherwise Euler, and Heun if the noise depends on the state.

Every method here writes C that reads the old values ``x_<var>`` and defines new values ``<prefix><var>``.
A variable marked "unless refractory" has a derivative of zero while its neuron is refractory, which is how
Brian2 defines it; the refractory version of an update is built that way.
"""
from __future__ import annotations

import numpy as np
import sympy as sp
from scipy.linalg import expm

from .cprint import sympy_to_c, to_c
from .equations import ModelError, all_calls, all_names, depends_inside_function, to_sympy

METHODS = ("auto", "exact", "linear", "exponential_euler", "euler", "rk2", "rk4", "heun")


def is_noise(name: str) -> bool:
    return name == "xi" or name.startswith("xi_")


class Model:
    """The differential equations of one population, analysed once."""

    def __init__(self, diffs: dict, subs: dict, frozen: set, volatile: set, per_neuron: set, method: str):
        self.diffs, self.subs = diffs, subs
        self.states = list(diffs)
        self.frozen = [s for s in self.states if s in frozen]
        self.per_neuron = per_neuron
        self.names = set()
        self.calls = set()
        for expr in diffs.values():
            self.names |= all_names(expr, subs)
            self.calls |= all_calls(expr, subs)
        self.noises = sorted(n for n in self.names if is_noise(n))
        if method not in METHODS:
            raise ModelError(f"unknown method {method!r}; choose one of {', '.join(METHODS)}")
        method = "exact" if method == "linear" else method
        self.linear = None
        if method in ("auto", "exact"):
            self.linear = self._linear(volatile)
            if method == "exact" and self.diffs and self.linear is None:
                raise ModelError("these equations cannot be solved exactly (they must be linear, with "
                                 "constant coefficients and no noise); use another method")
        if method == "auto":
            # Brian2's exact solver gives up when the matrix has no inverse (a pure integrator, say) and its default
            # then becomes Euler. 'auto' does the same so that results can be compared; method="exact" still works.
            if self.linear is not None and not self._singular():
                method = "exact"
            elif self.noises and self._noise_depends_on_state():
                method = "heun"
            else:
                method = "euler"
        if self.noises and method not in ("euler", "heun"):
            raise ModelError("equations with noise (xi) need method 'euler' or 'heun'")
        if method == "euler" and self.noises and self._noise_depends_on_state():
            raise ModelError("the noise depends on the state; use method 'heun'")
        self.method = method

    # -- analysis ----------------------------------------------------------------------------

    def _sym(self, name):
        return to_sympy(self.diffs[name], self.subs)

    def _linear(self, volatile):
        """(A, b) with dx/dt = A x + b, or None."""
        if self.noises or {"t", "lastspike"} & self.names or {"rand", "randn"} & self.calls:
            return None
        xs = [sp.Symbol(s) for s in self.states]
        rows = [self._sym(s) for s in self.states]
        if any(depends_inside_function(r, set(xs)) for r in rows):
            return None
        bad = set(xs) | {sp.Symbol(v) for v in volatile}
        A = [[sp.diff(r, x) for x in xs] for r in rows]
        if any(a.free_symbols & bad for row in A for a in row):
            return None
        zero = {x: 0 for x in xs}
        b = [r.xreplace(zero) for r in rows]
        if any(e.has(sp.nan, sp.zoo, sp.oo) for e in b):
            return None
        A_syms = {s.name for row in A for a in row for s in a.free_symbols}
        b_syms = {s.name for e in b for s in e.free_symbols}
        return dict(A=A, b=b, A_syms=sorted(A_syms), b_syms=sorted(b_syms),
                    b_volatile=bool(b_syms & volatile))

    def _singular(self):
        return bool(self.states) and sp.cancel(sp.Matrix(self.linear["A"]).det()) == 0

    def _split_noise(self, name):
        """drift, {noise name: factor}"""
        f = sp.expand(self._sym(name))
        factors = {}
        for n in self.noises:
            s = sp.Symbol(n)
            if s not in f.free_symbols:
                continue
            g = sp.diff(f, s)
            if {sp.Symbol(m) for m in self.noises} & g.free_symbols:
                raise ModelError("noise terms must enter linearly")
            factors[n] = g
        drift = f.xreplace({sp.Symbol(n): 0 for n in self.noises})
        return drift, factors

    def _noise_depends_on_state(self):
        xs = {sp.Symbol(s) for s in self.states}
        for name in self.states:
            for g in self._split_noise(name)[1].values():
                if g.free_symbols & xs:
                    return True
        return False

    # -- code --------------------------------------------------------------------------------

    def explicit(self, resolve, prefix: str, frozen: set) -> list[str]:
        """C lines for every method other than 'exact'. ``resolve(name, stage, time)`` gives the C text of a
        name, where ``stage`` maps state names to the C local that holds their value."""
        if not self.states:
            return []
        base = {s: f"x_{s}" for s in self.states}
        out = []
        if self.method == "exponential_euler":
            return self._exponential_euler(resolve, base, prefix, frozen)
        if self.noises:
            return self._stochastic(resolve, base, prefix, frozen)

        def slope(stage, time, tag):
            names = {}
            for s in self.states:
                names[s] = f"{prefix}{tag}_{s}"
                rhs = "0.0" if s in frozen else to_c(self.diffs[s], lambda n: resolve(n, stage, time))
                out.append(f"const double {names[s]} = {rhs};")
            return names

        def move(k, factor, tag):
            stage = {}
            for s in self.states:
                stage[s] = f"{prefix}{tag}_{s}"
                out.append(f"const double {stage[s]} = x_{s} + {factor}*{k[s]};")
            return stage

        if self.method == "euler":
            k1 = slope(base, "t_now", "k1")
            out += [f"const double {prefix}{s} = x_{s} + dt*{k1[s]};" for s in self.states]
        elif self.method == "rk2":
            k1 = slope(base, "t_now", "k1")
            k2 = slope(move(k1, "(0.5*dt)", "m"), "(t_now + 0.5*dt)", "k2")
            out += [f"const double {prefix}{s} = x_{s} + dt*{k2[s]};" for s in self.states]
        else:  # rk4
            k1 = slope(base, "t_now", "k1")
            k2 = slope(move(k1, "(0.5*dt)", "m2"), "(t_now + 0.5*dt)", "k2")
            k3 = slope(move(k2, "(0.5*dt)", "m3"), "(t_now + 0.5*dt)", "k3")
            k4 = slope(move(k3, "dt", "m4"), "(t_now + dt)", "k4")
            out += [f"const double {prefix}{s} = x_{s} + (dt/6.0)*({k1[s]} + 2.0*{k2[s]} + 2.0*{k3[s]} + {k4[s]});"
                    for s in self.states]
        return out

    def _exponential_euler(self, resolve, base, prefix, frozen):
        if {"rand", "randn"} & self.calls:
            raise ModelError("exponential_euler cannot be used with rand() or randn(); use 'euler'")
        out = []
        xs = {s: sp.Symbol(s) for s in self.states}
        for s in self.states:
            if s in frozen:
                out.append(f"const double {prefix}{s} = x_{s};")
                continue
            x = xs[s]
            A, B = self._conditionally_linear(s, x)
            text = lambda e: sympy_to_c(e, lambda n: resolve(n, base, "t_now"))
            if A == 0:
                out.append(f"const double {prefix}{s} = x_{s} + dt*{text(B)};")
            elif B == 0:
                out.append(f"const double {prefix}{s} = x_{s}*exp({text(A)}*dt);")
            else:
                out.append(f"const double {prefix}A_{s} = {text(A)};")
                out.append(f"const double {prefix}BA_{s} = {text(B)}/{prefix}A_{s};")
                out.append(f"const double {prefix}{s} = (x_{s} + {prefix}BA_{s})*exp({prefix}A_{s}*dt) - {prefix}BA_{s};")
        return out

    def _conditionally_linear(self, s, x):
        """(A, B) with dx/dt = A*x + B, split the way Brian2 does it: x has to appear as a plain factor at most.
        Where x only sits inside a function (the exponential in AdEx) that function counts as part of B, or of A,
        and is evaluated at the start of the step. The functions are set aside while splitting so that the
        expression keeps the form it was written in."""
        f = self._sym(s)
        hidden = {}
        for part in sorted(f.atoms(sp.Function), key=sp.count_ops, reverse=True):
            if x in part.free_symbols:
                hidden[part] = sp.Dummy()
        g = f.xreplace(hidden)
        A = sp.diff(g, x)
        if x in A.free_symbols:
            A = sp.cancel(A)
        if x in A.free_symbols:
            raise ModelError(f"exponential_euler needs d{s}/dt to be linear in {s}; use 'euler', 'rk2' or 'rk4'")
        B = g.xreplace({x: sp.S.Zero})
        back = {v: k for k, v in hidden.items()}
        A, B = A.xreplace(back), B.xreplace(back)
        if A == 0 and x in B.free_symbols:
            raise ModelError(f"exponential_euler needs d{s}/dt to be linear in {s}; use 'euler', 'rk2' or 'rk4'")
        return A, B

    def _stochastic(self, resolve, base, prefix, frozen):
        out = [f"const double {prefix}dW_{n} = sqrt_dt*z_{n};" for n in self.noises]

        def terms(stage, tag):
            drift, diff = {}, {}
            for s in self.states:
                if s in frozen:
                    drift[s], diff[s] = "0.0", {}
                    continue
                f, g = self._split_noise(s)
                text = lambda e: sympy_to_c(e, lambda n: resolve(n, stage, "t_now"))
                drift[s] = f"{prefix}f{tag}_{s}"
                out.append(f"const double {drift[s]} = {text(f)};")
                diff[s] = {}
                for n, e in g.items():
                    diff[s][n] = f"{prefix}g{tag}_{s}_{n}"
                    out.append(f"const double {diff[s][n]} = {text(e)};")
            return drift, diff

        def noise_sum(diff, s):
            return "".join(f" + {diff[s][n]}*{prefix}dW_{n}" for n in diff[s])

        f0, g0 = terms(base, "0")
        if self.method == "euler":
            out += [f"const double {prefix}{s} = x_{s} + dt*{f0[s]}{noise_sum(g0, s)};" for s in self.states]
            return out
        support = {}
        for s in self.states:
            support[s] = f"{prefix}sup_{s}"
            out.append(f"const double {support[s]} = x_{s} + dt*{f0[s]}{noise_sum(g0, s)};")
        f1, g1 = terms(support, "1")
        for s in self.states:
            noise = "".join(f" + 0.5*({g0[s][n]} + {g1[s][n]})*{prefix}dW_{n}" for n in g0[s])
            out.append(f"const double {prefix}{s} = x_{s} + 0.5*dt*({f0[s]} + {f1[s]}){noise};")
        return out


# ------------------------------------------------------------------ exact propagators

def _reach(pattern: np.ndarray) -> np.ndarray:
    """Which entries of expm(A) can be non-zero, given which entries of A are."""
    m = len(pattern)
    r = pattern | np.eye(m, dtype=bool)
    for k in range(m):
        r |= np.outer(r[:, k], r[k, :])
    return r


def _evaluate(exprs, syms, values, n):
    """Evaluate sympy expressions for the given symbol values. Returns (n_eval, len(exprs))."""
    args = [sp.Symbol(s) for s in syms]
    f = sp.lambdify(args, exprs, "numpy")
    res = f(*[values[s] for s in syms])
    return np.stack([np.broadcast_to(np.asarray(r, dtype=float), (n,)) for r in res], axis=1)


def propagators(model: Model, values: dict, per_neuron: set, n: int, dt: float):
    """Numbers needed by the exact update.

    values      name -> float (shared constant) or array of length n (per-neuron variable)
    per_neuron  names whose value is an array

    Returns a dict with 'P', 'Q' (active), 'Pr', 'Qr' (refractory), each (n_eval, m, m), 'rest' (n_eval, m) or
    None, and the structural patterns. n_eval is 1 when every neuron shares the same numbers.
    """
    lin, m = model.linear, len(model.states)
    A_exprs = [a for row in lin["A"] for a in row]
    hetero = bool((set(lin["A_syms"]) | (set() if lin["b_volatile"] else set(lin["b_syms"]))) & per_neuron)
    n_eval = n if hetero else 1
    vals = {k: (v if hetero or k not in per_neuron else v[:1]) for k, v in values.items()}
    A = _evaluate(A_exprs, lin["A_syms"], vals, n_eval).reshape(n_eval, m, m)
    b = None
    if not lin["b_volatile"]:
        b = _evaluate(lin["b"], lin["b_syms"], vals, n_eval)
    if not (np.isfinite(A).all() and (b is None or np.isfinite(b).all())):
        raise ModelError("a parameter makes a coefficient of the equations infinite or undefined "
                         "(a time constant of zero?)")

    frozen = np.array([s in model.frozen for s in model.states])
    pattern = np.array([[a != 0 for a in row] for row in lin["A"]], dtype=bool).reshape(m, m)
    out = dict(n_eval=n_eval)
    for key, mask in (("", np.zeros(m, bool)), ("r", frozen)):
        if key == "r" and not frozen.any():
            continue
        As = A.copy()
        As[:, mask, :] = 0.0
        uniq, inverse = np.unique(As.reshape(n_eval, -1), axis=0, return_inverse=True)
        big = np.zeros((len(uniq), 2 * m, 2 * m))
        big[:, :m, :m] = uniq.reshape(-1, m, m) * dt
        big[:, :m, m:] = np.eye(m) * dt
        E = np.concatenate([expm(big[k:k + 4096]) for k in range(0, len(big), 4096)])
        inverse = np.ravel(inverse)
        P, Q = E[inverse, :m, :m].copy(), E[inverse, :m, m:].copy()
        Q[:, :, mask] = 0.0            # a frozen variable's constant term is zero too
        pat = pattern.copy()
        pat[mask, :] = False
        out["P" + key], out["Q" + key] = P, Q
        out["pat" + key] = _reach(pat)

    # Rest point x* (A x* + b = 0). With it the update is x* + P (x - x*), which leaves a neuron at rest
    # exactly where it is, and that is what lets quiet neurons be skipped.
    out["rest"] = None
    if b is not None:
        sign, _ = np.linalg.slogdet(A)
        if np.all(sign != 0) and np.all(np.linalg.cond(A) < 1e12):
            rest = np.linalg.solve(A, -b[..., None])[..., 0]
            near = np.round(rest, 10)
            out["rest"] = np.where(np.abs(near - rest) <= 1e-12 * np.maximum(1.0, np.abs(rest)), near, rest) + 0.0
    return out
