"""The Python interface.

    import saccade_myriad as sm

    net = sm.Network(dt=0.1, seed=1)
    G = net.neurons(100, '''dv/dt = (v0 - v + g)/tau_m : volt (unless refractory)
                            dg/dt = -g/tau_s : volt''',
                    threshold="v > v_th", reset="v = v_reset", refractory=2.2,
                    params=dict(v0=-52, v_th=-45, v_reset=-52, tau_m=20, tau_s=5))
    G.v = -52
    S = net.synapses(G, G, "w : volt", on_pre="g += w", delay=1.8)
    S.connect(p=0.1)
    S.w = 0.5
    spikes = net.record_spikes(G)
    net.run(1000)

Numbers carry no units. Time is in the same unit as dt (milliseconds if rates are given in hertz), and every
other quantity is in whatever consistent set of units the equations assume.
"""
from __future__ import annotations

import ast
import ctypes as C
import time
import warnings

import numpy as np

from . import build, codegen
from .equations import (ModelError, all_calls, all_names, check_subexpressions, names_in, parse_equations,
                        parse_expr, parse_statements, to_sympy)
from .integrate import Model, is_noise

_BUILTINS = {"t", "dt", "i", "N", "lastspike"}


def _scalar(name, value):
    if hasattr(value, "dim") or hasattr(value, "dimensions"):
        raise ModelError(f"{name}: pass plain numbers, not quantities with units")
    a = np.asarray(value)
    if a.ndim:
        raise ModelError(f"{name}: parameters are single numbers. For one value per neuron or synapse, declare "
                         f"'{name} : 1' in the equations and assign to it")
    v = float(a)
    if not np.isfinite(v):
        raise ModelError(f"{name}: not a finite number")
    return v


def _values_array(name, value, n):
    if hasattr(value, "dim") or hasattr(value, "dimensions"):
        raise ModelError(f"{name}: pass plain numbers, not quantities with units")
    return np.broadcast_to(np.asarray(value, dtype=np.float64), (n,))


def _indices(name, ids, n):
    a = np.asarray(ids)
    if a.dtype == bool:
        a = np.flatnonzero(a)
    a = a.ravel()
    if a.size and not np.issubdtype(a.dtype, np.integer):
        raise ModelError(f"{name}: neuron indices must be integers")
    if a.size and (a.min() < 0 or a.max() >= n):
        raise ModelError(f"{name}: index out of range 0..{n - 1}")
    return np.ascontiguousarray(a, dtype=np.int32)


# ================================================================== populations

class Group:
    kind = None

    def __init__(self, net, n, name):
        n = int(n)
        if not 0 < n < 2_000_000_000:
            raise ModelError("a population needs between 1 and 2e9 neurons")
        object.__setattr__(self, "n", n)
        self._net, self.index = net, len(net.groups)
        self.name = name or f"{self.kind}{self.index}"

    def __len__(self):
        return self.n

    def _has(self, var):
        return False

    def __repr__(self):
        return f"<{type(self).__name__} {self.name!r}, n={self.n}>"


class _Variables:
    """G.v, G.v = ..., G["v"] for objects that keep their state in self.data."""

    def __getattr__(self, name):
        data = self.__dict__.get("data")
        if data is not None and name in data:
            return self._get(name)
        raise AttributeError(f"{type(self).__name__} has no attribute or variable {name!r}")

    def __setattr__(self, name, value):
        data = self.__dict__.get("data")
        if data is not None and name in data:
            self._set(name, value)
        elif data is not None and name not in self.__dict__ and not name.startswith("_") \
                and self.__dict__.get("_sealed"):
            raise AttributeError(f"no variable called {name!r}; declared variables are {sorted(data)}")
        else:
            object.__setattr__(self, name, value)

    def __getitem__(self, name):
        return self._get(name)

    def __setitem__(self, name, value):
        self._set(name, value)


class NeuronGroup(_Variables, Group):
    kind = "neurons"

    def __init__(self, net, n, equations, threshold, reset, refractory, method, params, update, name):
        Group.__init__(self, net, n, name)
        eqs = parse_equations(equations)
        for e in eqs:
            bad = e.flags & {"summed", "event-driven", "shared", "clock-driven"}
            if bad:
                raise ModelError(f"{self.name}: flag ({', '.join(bad)}) is not supported on neuron variables")
        self.diffs = {e.name: e.expr for e in eqs if e.kind == "diff"}
        self.subs = {e.name: e.expr for e in eqs if e.kind == "sub"}
        check_subexpressions(self.subs)
        self.unless_refractory = {e.name for e in eqs if e.kind == "diff" and "unless refractory" in e.flags}
        self.params = {k: _scalar(k, v) for k, v in (params or {}).items()}
        declared = [e.name for e in eqs if e.kind in ("diff", "var")]
        clash = set(self.params) & {e.name for e in eqs}
        if clash:
            raise ModelError(f"{self.name}: {sorted(clash)} given both as parameter and in the equations")
        self.threshold = parse_expr(threshold) if threshold is not None else None
        self.reset = parse_statements(reset) if reset else []
        if self.reset and self.threshold is None:
            raise ModelError(f"{self.name}: a reset needs a threshold")
        data = {v: np.zeros(n) for v in declared}

        self.refractory, self.ref_condition, self.ref_time = refractory, None, None
        if refractory is not None:
            if self.threshold is None:
                raise ModelError(f"{self.name}: a refractory period needs a threshold")
            if isinstance(refractory, str):
                node = parse_expr(refractory)
                if isinstance(node, (ast.Compare, ast.BoolOp)):
                    self.ref_condition = node
                else:
                    self.ref_time = node
            elif np.ndim(refractory) == 0:
                self.params["myr_refractory"] = _scalar("refractory", refractory)
                self.ref_time = ast.Name("myr_refractory")
            else:
                data["myr_refractory"] = _values_array("refractory", refractory, n).copy()
                self.ref_time = ast.Name("myr_refractory")

        self.method, self.update = method, update
        if update not in ("auto", "dense", "sparse"):
            raise ModelError("update must be 'auto', 'dense' or 'sparse'")
        self.until = np.zeros(n)                      # step until which each neuron is refractory
        self.lastspike = np.full(n, -1e9)
        self._coefs = {}
        self.data = data
        self.model = None
        self._check_names()
        self._sealed = True

    def _check_names(self):
        known = set(self.data) | set(self.subs) | set(self.params) | _BUILTINS
        exprs = [(f"d{k}/dt", v, True) for k, v in self.diffs.items()]
        exprs += [(k, v, False) for k, v in self.subs.items()]
        exprs += [(w, x, False) for w, x in (("threshold", self.threshold), ("refractory", self.ref_condition),
                                             ("refractory", self.ref_time)) if x is not None]
        for st in self.reset:
            if st.target not in self.data:
                raise ModelError(f"{self.name}: reset writes {st.target!r}, which is not a variable")
            exprs.append(("reset", st.expr, False))
        for where, expr, noisy in exprs:
            unknown = {n for n in names_in(expr) if n not in known and not (noisy and is_noise(n))}
            if unknown:
                raise ModelError(f"{self.name}: unknown name(s) {sorted(unknown)} in {where}. Give constants in "
                                 f"params= or declare variables in the equations")

    def _get(self, var):
        if var in self.data:
            return self.data[var]
        raise KeyError(var)

    def _set(self, var, value):
        if var not in self.data:
            raise KeyError(f"{self.name} has no variable {var!r}; it has {sorted(self.data)}")
        self.data[var][:] = _values_array(var, value, self.n)

    def _has(self, var):
        return var in self.data or var in self.subs

    # -- used at run time --------------------------------------------------------------------

    def _build_model(self, volatile):
        frozen = self.unless_refractory if self.refractory is not None else set()
        self.model = Model(self.diffs, self.subs, frozen, volatile, set(self.data), self.method)

    def _values(self, lin):
        return {s: (self.data[s] if s in self.data else self._constant(s))
                for s in set(lin["A_syms"]) | set(lin["b_syms"])}

    def _constant(self, name):
        if name == "dt":
            return self._net.dt
        if name == "N":
            return float(self.n)
        if name == "i":
            raise ModelError(f"{self.name}: 'i' in a linear equation is not supported; use method='euler'")
        return self.params[name]

    def _coef(self, key, values):
        a = self._coefs.get(key)
        if a is None:
            a = self._coefs[key] = np.empty(self.n)
        a[:] = values
        return a

    def _sparse_allowed(self, net):
        """Skipping a neuron is only right if nothing but input can change it."""
        if self.update == "dense" or self.model.noises:
            return False
        exprs = list(self.diffs.values())
        exprs += [x for x in (self.threshold, self.ref_condition) if x is not None]
        names, calls = set(), set()
        for e in exprs:
            names |= all_names(e, self.subs)
            calls |= all_calls(e, self.subs)
        if "t" in names or "lastspike" in names or calls & {"rand", "randn"}:
            return False
        return not any(s.target is self and s.summed for s in net._synapses)


class PoissonGroup(Group):
    kind = "poisson"

    def __init__(self, net, n, rates, name=None):
        super().__init__(net, n, name)
        r = np.asarray(rates, dtype=np.float64)
        self.rates = np.array(r) if r.ndim == 0 else np.array(np.broadcast_to(r, (self.n,)))
        self._mark = np.zeros(self.n, dtype=np.uint8)
        self._check()

    def _check(self):
        if np.any(self.rates < 0) or np.any(self.rates * self._net.dt * 1e-3 > 1):
            raise ModelError("Poisson rates must be between 0 and one spike per time step")


class SpikeGenerator(Group):
    kind = "generator"

    def __init__(self, net, n, ids, times, name=None):
        super().__init__(net, n, name)
        ids = _indices("spike generator", ids, self.n)
        steps = np.floor(np.asarray(times, dtype=np.float64).ravel() / net.dt + 1e-3).astype(np.int64)
        if len(ids) != len(steps):
            raise ModelError("ids and times must have the same length")
        order = np.lexsort((ids, steps))
        self.steps, self.ids = np.ascontiguousarray(steps[order]), np.ascontiguousarray(ids[order])
        if len(ids) > 1 and np.any((np.diff(self.steps) == 0) & (np.diff(self.ids) == 0)):
            raise ModelError("a neuron cannot spike twice in one time step")


# ================================================================== synapses

class Synapses(_Variables):
    def __init__(self, net, source, target, model, on_pre, on_post, delay, params, name):
        self._net, self.index = net, len(net._synapses)
        self.name = name or f"synapses{self.index}"
        if target.kind != "neurons":
            raise ModelError(f"{self.name}: synapses must end on a neuron group")
        self.source, self.target = source, target
        eqs = parse_equations(model or "")
        self.subs, self._diffs, self.summed = {}, {}, {}
        declared = []
        for e in eqs:
            if "summed" in e.flags:
                if e.kind != "sub" or not e.name.endswith("_post") or e.name[:-5] not in target.data:
                    raise ModelError(f"{self.name}: a summed line reads 'x_post = ... (summed)', where x is a "
                                     f"variable of the target group")
                if e.name[:-5] in target.diffs:
                    raise ModelError(f"{self.name}: a summed variable cannot also have a differential equation")
                self.summed[e.name[:-5]] = e.expr
            elif e.kind == "sub":
                self.subs[e.name] = e.expr
            elif e.kind == "diff":
                if "event-driven" not in e.flags:
                    raise ModelError(f"{self.name}: differential equations on synapses must be marked "
                                     f"(event-driven)")
                self._diffs[e.name] = e.expr
                declared.append(e.name)
            else:
                declared.append(e.name)
        check_subexpressions(self.subs)
        self.params = {k: _scalar(k, v) for k, v in (params or {}).items()}
        self.on_pre = parse_statements(on_pre) if on_pre else []
        self.on_post = parse_statements(on_post) if on_post else []
        self.delay = delay
        self.data = {v: np.zeros(0) for v in declared}
        self.pre, self.post = np.zeros(0, np.int32), np.zeros(0, np.int32)
        self._perm, self._scratches = None, {}
        self.post_sorted = self.pre_sorted = self.delay_steps = self.rowptr = self.dsyn = None
        self.queue_length = 0
        self.lastupdate = self.byp_id = self.byp_pre = self.byp_ptr = None
        self.event_driven = {}
        self.changed = set(self._diffs) | {st.target for st in self.on_pre + self.on_post if st.target in self.data}
        self._sealed = True

    # -- building ----------------------------------------------------------------------------

    def connect(self, pre=None, post=None, *, p=None, one_to_one=False, allow_self=True, rng=None):
        """Add synapses: index arrays, a probability p for every pair, or one_to_one."""
        if self._perm is not None:
            raise ModelError("connections cannot be added after the first run")
        ns, nt = self.source.n, self.target.n
        if pre is not None or post is not None:
            if pre is None or post is None:
                raise ModelError("give both pre and post")
            pre, post = _indices(self.name, pre, ns), _indices(self.name, post, nt)
            if len(pre) != len(post):
                raise ModelError("pre and post must have the same length")
        elif one_to_one:
            if ns != nt:
                raise ModelError("one_to_one needs groups of the same size")
            pre = post = np.arange(ns, dtype=np.int32)
        elif p is not None:
            rng = rng or self._net._rng
            total = ns * nt
            k = int(rng.binomial(total, min(max(float(p), 0.0), 1.0)))
            flat = np.sort(rng.choice(total, size=k, replace=False).astype(np.int64))
            pre, post = (flat // nt).astype(np.int32), (flat % nt).astype(np.int32)
        else:
            raise ModelError("connect() needs pre and post, p, or one_to_one")
        if not allow_self and self.source is self.target:
            keep = pre != post
            pre, post = pre[keep], post[keep]
        self.pre, self.post = np.concatenate([self.pre, pre]), np.concatenate([self.post, post])
        for v in self.data:
            self.data[v] = np.concatenate([self.data[v], np.zeros(len(pre))])
        return self

    @property
    def n_synapses(self):
        return len(self.pre)

    def __len__(self):
        return len(self.pre)

    def _get(self, var):
        """A copy, in the order the synapses were added. Assign to change."""
        if var not in self.data:
            raise KeyError(var)
        if self._perm is None:
            return self.data[var].copy()
        out = np.empty(len(self.pre))
        out[self._perm] = self.data[var]
        return out

    def _set(self, var, value):
        if var not in self.data:
            raise KeyError(f"{self.name} has no variable {var!r}; it has {sorted(self.data)}")
        a = _values_array(var, value, len(self.pre))
        self.data[var][:] = a if self._perm is None else a[self._perm]

    # -- used at run time --------------------------------------------------------------------

    def _finalize(self):
        """Sort by (source, delay) and build the lookup tables."""
        n, dt = len(self.pre), self._net.dt
        d = np.floor(_values_array(f"{self.name} delay", self.delay, n) / dt + 0.5).astype(np.int64)
        if n and d.min() < 0:
            raise ModelError("delays must not be negative")
        perm = np.lexsort((d, self.pre)) if n else np.zeros(0, np.int64)
        self._perm = perm
        pre_s, d_s = self.pre[perm], d[perm]
        self.post_sorted = np.ascontiguousarray(self.post[perm])
        self.pre_sorted = np.ascontiguousarray(pre_s)
        for v in self.data:
            self.data[v] = np.ascontiguousarray(self.data[v][perm])
        if n and d_s.max() >= 2_000_000_000:
            raise ModelError("delay is too long")
        steps = np.unique(d_s)
        self.delay_steps = np.ascontiguousarray(steps.astype(np.int64))
        self.dsyn = np.ascontiguousarray(d_s.astype(np.int32))           # delay of each synapse, in steps
        self.rowptr = np.zeros(self.source.n + 1, dtype=np.int64)        # synapses of source i, by delay
        np.cumsum(np.bincount(pre_s, minlength=self.source.n), out=self.rowptr[1:])
        self.lastupdate = np.zeros(n if self._diffs else 0)
        if self.on_post or self.summed:                      # the same synapses, grouped by target
            order = np.lexsort((self.pre_sorted, self.post_sorted))
            self.byp_id = np.ascontiguousarray(order.astype(np.int64))
            self.byp_pre = np.ascontiguousarray(self.pre_sorted[order])
            self.byp_ptr = np.zeros(self.target.n + 1, dtype=np.int64)
            np.cumsum(np.bincount(self.post_sorted, minlength=self.target.n), out=self.byp_ptr[1:])
        self.queue_length = int(steps[-1]) + 1 if self.on_pre and n else 0
        self._linear_events()

    def _linear_events(self):
        import sympy as sp
        for var, expr in self._diffs.items():
            f = to_sympy(expr, self.subs)
            x = sp.Symbol(var)
            a = sp.diff(f, x)
            b = f.xreplace({x: 0})
            banned = {sp.Symbol(v) for v in self._diffs} | {sp.Symbol("t")}
            used = a.free_symbols | b.free_symbols
            unknown = {s for s in used if str(s) not in self.data and str(s) not in self.params}
            if used & banned or unknown:
                raise ModelError(f"{self.name}: d{var}/dt must be of the form (c - {var})/tau with c and tau "
                                 f"constants or synapse variables")
            self.event_driven[var] = (a, b)

    def _by_post(self, var):
        return np.ascontiguousarray(self.data[var][self.byp_id])

    def _scratch(self, *key):
        a = self._scratches.get(key)
        if a is None:
            a = self._scratches[key] = np.zeros(self.source.n)
        return a


# ================================================================== inputs and monitors

class PoissonInput:
    def __init__(self, net, target, var, rate, weight, n, ids):
        if target.kind != "neurons" or var not in target.data:
            raise ModelError(f"poisson_input needs a variable of a neuron group, got {var!r}")
        self.target, self.var = target, var
        self.rate, self.weight, self.n = _scalar("rate", rate), _scalar("weight", weight), int(n)
        self.ids = _indices("poisson_input", np.arange(target.n) if ids is None else ids, target.n)
        if len(np.unique(self.ids)) != len(self.ids):
            raise ModelError("poisson_input: ids must not repeat")
        if self.n < 1 or not 0 <= self.rate * net.dt * 1e-3 <= 1:
            raise ModelError("poisson_input: n must be at least 1 and rate*dt at most 1")
        m = max(len(self.ids), 1)
        self._tmp, self._cnt = np.zeros(m, np.int32), np.zeros(m, np.int32)
        self._mark = np.zeros(m, np.uint8)


class SpikeMonitor:
    def __init__(self, net, group, ids):
        self._net, self._k, self.group = net, len(net._spike_monitors), group
        self.mask = None
        if ids is not None:
            self.mask = np.zeros(group.n, dtype=np.uint8)
            self.mask[_indices("record_spikes", ids, group.n)] = 1
        self._cache = None

    def _fetch(self):
        net = self._net
        if net._ctx is None:
            return np.zeros(0, np.int64), np.zeros(0, np.int32)
        n = int(net._lib.myr_spike_count(net._ctx, self._k))
        steps, ids = np.empty(n, np.int64), np.empty(n, np.int32)
        net._lib.myr_spike_copy(net._ctx, self._k, steps.ctypes.data_as(build.P_I64),
                                ids.ctypes.data_as(build.P_I32))
        order = np.lexsort((ids, steps))
        return steps[order], ids[order]

    @property
    def count(self) -> int:
        net = self._net
        return 0 if net._ctx is None else int(net._lib.myr_spike_count(net._ctx, self._k))

    @property
    def steps(self):
        return self._fetch()[0]

    @property
    def i(self):
        """Neuron index of each spike, ordered by time and then index."""
        return self._fetch()[1]

    @property
    def t(self):
        return self._fetch()[0] * self._net.dt

    def counts(self):
        """Number of spikes of every neuron in the group."""
        return np.bincount(self.i, minlength=self.group.n)

    def clear(self):
        if self._net._ctx is not None:
            self._net._lib.myr_spike_clear(self._net._ctx, self._k)


class StateMonitor:
    """values has one row per recorded step and one column per neuron. Values are taken at the start of a step,
    as Brian2's StateMonitor does."""

    def __init__(self, net, group, var, ids, every):
        if group.kind != "neurons" or not group._has(var):
            raise ModelError(f"record: {var!r} is not a variable of {group.name}")
        self._net, self._k, self.group, self.var = net, len(net._state_monitors), group, var
        self.ids = _indices("record", np.atleast_1d(ids), group.n).astype(np.int64)
        self.every = int(every)
        if self.every < 1:
            raise ModelError("record: every is a number of time steps, at least 1")

    @property
    def values(self):
        net = self._net
        n = 0 if net._ctx is None else int(net._lib.myr_state_count(net._ctx, self._k))
        out = np.empty((n, len(self.ids)))
        if n:
            net._lib.myr_state_copy(net._ctx, self._k, out.ctypes.data_as(build.P_F64))
        return out

    @property
    def t(self):
        net = self._net
        n = 0 if net._ctx is None else int(net._lib.myr_state_count(net._ctx, self._k))
        return np.arange(n) * self.every * net.dt

    def __getattr__(self, name):
        if name == self.__dict__.get("var"):
            return self.values
        raise AttributeError(name)

    def clear(self):
        if self._net._ctx is not None:
            self._net._lib.myr_state_clear(self._net._ctx, self._k)


# ================================================================== the network

class Network:
    def __init__(self, dt: float = 0.1, seed: int = 0):
        self.dt = _scalar("dt", dt)
        if self.dt <= 0:
            raise ModelError("dt must be positive")
        self.seed = int(seed)
        self.groups, self._synapses, self._drives = [], [], []
        self._spike_monitors, self._state_monitors = [], []
        self._rng = np.random.default_rng(self.seed + 1)
        self._ctx = self._lib = None
        self._initial = None
        self.last_run_seconds = self.last_build_seconds = 0.0
        self.source = None

    def _open(self):
        if self._initial is not None:
            raise ModelError("the network cannot be changed after its first run")

    def _add(self, group):
        self.groups.append(group)
        return group

    def neurons(self, n, equations="", *, threshold=None, reset=None, refractory=None, method="auto",
                params=None, update="auto", name=None) -> NeuronGroup:
        """A group of neurons described by equations.

        equations   Brian2 syntax. Units after ':' are ignored. '(unless refractory)' is honoured.
        threshold   condition for a spike, for example "v > v_th". Leave out for neurons that do not spike.
        reset       statements run on a spike, for example "v = c; u += d".
        refractory  a duration (number, parameter or variable name, or one value per neuron) or a condition
                    such as "v > -40" under which the neuron stays refractory.
        method      "auto", "exact", "exponential_euler", "euler", "rk2", "rk4" or "heun".
        params      constants used by the equations. They can be changed between runs.
        update      "auto" skips neurons that cannot change until they get input; "dense" never skips.
        """
        self._open()
        return self._add(NeuronGroup(self, n, equations, threshold, reset, refractory, method, params, update, name))

    def poisson_group(self, n, rates, name=None) -> PoissonGroup:
        self._open()
        return self._add(PoissonGroup(self, n, rates, name))

    def spike_generator(self, n, ids, times, name=None) -> SpikeGenerator:
        self._open()
        return self._add(SpikeGenerator(self, n, ids, times, name))

    def synapses(self, source, target, model="", *, on_pre=None, on_post=None, delay=0.0, params=None,
                 name=None) -> Synapses:
        """Connections from one group to another. Call connect() on the result, then set its variables.

        model    per-synapse variables ("w : volt"), event-driven traces and summed lines such as
                 "I_post = w*(v_pre - v_post) : amp (summed)" for gap junctions and graded synapses.
        on_pre   statements run when a source spike arrives. Bare names refer to synapse variables, then to
                 the target; name_pre and name_post say which side.
        on_post  statements run when a target neuron spikes.
        delay    time from a source spike to on_pre: a number or one value per synapse.
        """
        self._open()
        s = Synapses(self, source, target, model, on_pre, on_post, delay, params, name)
        self._synapses.append(s)
        return s

    def poisson_input(self, target, var, rate, weight, n=1, ids=None):
        """n independent Poisson sources per neuron, each event adding weight to var (Brian2's PoissonInput).
        rate is in hertz, with dt in milliseconds."""
        self._open()
        d = PoissonInput(self, target, var, rate, weight, n, ids)
        self._drives.append(d)
        return d

    def record_spikes(self, group, ids=None) -> SpikeMonitor:
        self._open()
        m = SpikeMonitor(self, group, ids)
        self._spike_monitors.append(m)
        return m

    def record(self, group, var, ids, every=1) -> StateMonitor:
        self._open()
        m = StateMonitor(self, group, var, ids, every)
        self._state_monitors.append(m)
        return m

    # -- running -----------------------------------------------------------------------------

    @property
    def t(self):
        return 0.0 if self._ctx is None else self._lib.myr_step(self._ctx) * self.dt

    def _finalize(self):
        volatile = {g: set() for g in self.groups if g.kind == "neurons"}
        for g in volatile:
            volatile[g] |= {st.target for st in g.reset}
        for s in self._synapses:
            for st in s.on_pre + s.on_post:
                for side, group, suffix in (("pre", s.source, "_pre"), ("post", s.target, "_post")):
                    base = st.target[:-len(suffix)] if st.target.endswith(suffix) else None
                    if base and group._has(base):
                        volatile[group].add(base)
                if st.target not in s.data and s.target._has(st.target):
                    volatile[s.target].add(st.target)
            volatile[s.target] |= set(s.summed)
        for d in self._drives:
            volatile[d.target].add(d.var)
        for g, v in volatile.items():
            g._build_model(v)
        for s in self._synapses:
            s._finalize()
        self._volatile = volatile

    def _snapshot(self):
        """Everything the simulation itself changes, so that reset() can put it back."""
        keep = []
        for g, v in self._volatile.items():
            for name in set(g.diffs) | (v & set(g.data)):
                keep.append((g.data, name, g.data[name].copy()))
            keep.append((g.__dict__, "until", g.until.copy()))
            keep.append((g.__dict__, "lastspike", g.lastspike.copy()))
        for s in self._synapses:
            for name in s.changed:
                keep.append((s.data, name, s.data[name].copy()))
            keep.append((s.__dict__, "lastupdate", s.lastupdate.copy()))
        return keep

    def _create_context(self, lib):
        def i64(values):
            return np.asarray(values or [0], dtype=np.int64)

        n = i64([g.n for g in self.groups])
        widths = i64([len(m.ids) for m in self._state_monitors])
        queues = i64([s.queue_length for s in self._synapses])
        ctx = lib.myr_create(self.seed, len(self.groups), n.ctypes.data_as(build.P_I64), len(self._spike_monitors),
                             len(self._state_monitors), widths.ctypes.data_as(build.P_I64), len(self._synapses),
                             queues.ctypes.data_as(build.P_I64))
        if not ctx:
            raise MemoryError("could not create the simulation")
        return ctx

    def run(self, duration: float) -> float:
        """Advance by ``duration``. Returns the seconds spent in the time loop (building not included)."""
        if not self.groups:
            raise ModelError("the network is empty")
        t0 = time.perf_counter()
        if self._initial is None:
            self._finalize()
        for g in self.groups:
            if g.kind == "poisson":
                g._check()
        source, tables = codegen.generate(self)
        lib, _ = build.timed_compile(source)
        self.source = source
        if self._initial is None:
            self._ctx = self._create_context(lib)
            self._lib = lib
            self._initial = self._snapshot()
        self._lib = lib
        A = (C.c_void_p * max(len(tables.ptrs), 1))(*[a.ctypes.data for a in tables.ptrs])
        I = np.asarray(tables.ints or [0], dtype=np.int64)
        K = np.asarray(tables.dbls or [0.0], dtype=np.float64)
        steps = int(np.floor(duration / self.dt + 1e-3))
        self.last_build_seconds = time.perf_counter() - t0
        t0 = time.perf_counter()
        status = lib.myr_run(self._ctx, A, I.ctypes.data_as(build.P_I64), K.ctypes.data_as(build.P_F64), steps)
        self.last_run_seconds = time.perf_counter() - t0
        if status:
            raise MemoryError("ran out of memory during the run")
        self._check_finite()
        return self.last_run_seconds

    def _check_finite(self):
        for g in self.groups:
            if g.kind == "neurons":
                for v in g.diffs:
                    if not np.isfinite(g.data[v]).all():
                        warnings.warn(f"{g.name}.{v} is no longer finite: the integration has probably blown up "
                                      f"(try a smaller dt or another method)", RuntimeWarning, stacklevel=3)

    def reset(self, seed: int | None = None):
        """Back to time zero for another trial. State variables, plastic weights and anything else the
        simulation changes return to their values at the first run; parameters and weights you set yourself
        are left as they are now."""
        if seed is not None:
            self.seed = int(seed)
        if self._initial is None:
            return
        for holder, name, value in self._initial:
            holder[name][:] = value
        self._lib.myr_reset(self._ctx, self.seed)

    def n_active(self, group) -> int:
        """How many neurons of a group the last run was still updating (all of them if it was not skipping)."""
        return group.n if self._ctx is None else int(self._lib.myr_active(self._ctx, group.index))

    def close(self):
        if getattr(self, "_ctx", None):
            self._lib.myr_free(self._ctx)
            self._ctx = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
