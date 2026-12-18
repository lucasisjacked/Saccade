"""Python interface to the Saccade Atlas core.

Units are milliseconds, millivolts and hertz. Plain floats and numpy arrays are used everywhere.

    import numpy as np
    import saccade_atlas as sc

    net = sc.Network(dt=0.1, seed=1)
    exc = net.add_population(3200, "lif_coba", v_rest=-49, v_reset=-60, v_th=-50, tau_m=20,
                             tau_e=5, tau_i=10, E_e=0, E_i=-80, t_ref=5, method="euler")
    net.connect_random(exc, exc, p=0.02, weight=0.6, port="ge")
    mon = net.monitor_spikes(exc)
    net.run(1000.0)
    print(len(mon.t) / exc.n, "spikes per neuron")
"""
from __future__ import annotations

import ctypes as C
import time
from dataclasses import dataclass, field

import numpy as np

from . import _core as core
from ._core import lib


def _ptr(a, ctype):
    return a.ctypes.data_as(C.POINTER(ctype)) if a is not None else None


class Population:
    """A group of neurons or a spike source. Created by Network.add_*."""

    def __init__(self, net, index, name, n, kind, model):
        self._net, self.index, self.name, self.n, self.kind, self.model = net, index, name, n, kind, model
        self._keep = []

    def get(self, var: str) -> np.ndarray:
        out = np.empty(self.n, dtype=np.float64)
        core.check(lib.sac_get_state(self._net._h, self.index, core.PORT[var], _ptr(out, C.c_double)))
        return out

    def set(self, var: str, values) -> None:
        a = np.ascontiguousarray(np.broadcast_to(np.asarray(values, dtype=np.float64), (self.n,)))
        core.check(lib.sac_set_state(self._net._h, self.index, core.PORT[var], _ptr(a, C.c_double)))

    @property
    def n_active(self) -> int:
        """Neurons the sparse update is currently tracking (equals n when the population is dense)."""
        return int(lib.sac_pop_active(self._net._h, self.index))

    def __len__(self):
        return self.n

    def __repr__(self):
        return f"Population({self.name!r}, n={self.n}, {self.kind}/{self.model})"


@dataclass
class Projection:
    src: Population
    dst: Population
    port: str
    n_synapses: int
    n_delay_groups: int
    _keep: list = field(default_factory=list, repr=False)


class SpikeMonitor:
    def __init__(self, net, index, pop):
        self._net, self._i, self.pop = net, index, pop

    def _fetch(self):
        n = int(lib.sac_spike_count(self._net._h, self._i))
        steps = np.empty(n, dtype=np.int64)
        ids = np.empty(n, dtype=np.int32)
        core.check(lib.sac_spike_copy(self._net._h, self._i, _ptr(steps, C.c_int64), _ptr(ids, C.c_int32)))
        return steps, ids

    @property
    def count(self) -> int:
        return int(lib.sac_spike_count(self._net._h, self._i))

    @property
    def steps(self) -> np.ndarray:
        return self._fetch()[0]

    @property
    def i(self) -> np.ndarray:
        return self._fetch()[1]

    @property
    def t(self) -> np.ndarray:
        """Spike times in ms."""
        return self._fetch()[0] * self._net.dt

    def sorted(self):
        """(steps, ids) sorted by step and then by neuron index."""
        s, i = self._fetch()
        o = np.lexsort((i, s))
        return s[o], i[o]

    def clear(self):
        lib.sac_spike_clear(self._net._h, self._i)

    def rate_hz(self, duration_ms: float) -> float:
        return self.count / self.pop.n / (duration_ms * 1e-3)


class StateMonitor:
    def __init__(self, net, index, ids, every):
        self._net, self._i, self.ids, self.every = net, index, ids, every

    @property
    def values(self) -> np.ndarray:
        n = int(lib.sac_state_count(self._net._h, self._i))
        out = np.empty((n, len(self.ids)), dtype=np.float64)
        core.check(lib.sac_state_copy(self._net._h, self._i, _ptr(out, C.c_double)))
        return out

    @property
    def t(self) -> np.ndarray:
        n = int(lib.sac_state_count(self._net._h, self._i))
        return np.arange(n) * self.every * self._net.dt

    def clear(self):
        lib.sac_state_clear(self._net._h, self._i)


def random_pairs(n_src: int, n_dst: int, p: float, rng: np.random.Generator):
    """Each (pre, post) pair is present with probability p. Returns (pre, post) in pre-major order."""
    total = n_src * n_dst
    if p >= 1.0:
        idx = np.arange(total, dtype=np.int64)
    elif p <= 0.0:
        idx = np.empty(0, dtype=np.int64)
    else:
        k = int(rng.binomial(total, p))
        idx = np.sort(rng.choice(total, size=k, replace=False).astype(np.int64))
    return (idx // n_dst).astype(np.int32), (idx % n_dst).astype(np.int32)


class Network:
    def __init__(self, dt: float = 0.1, seed: int = 0):
        self.dt = float(dt)
        self.seed = int(seed)
        self._h = lib.sac_create(self.dt, self.seed)
        if not self._h:
            raise MemoryError("could not create the network")
        self.populations: list[Population] = []
        self.projections: list[Projection] = []
        self._rng = np.random.default_rng(self.seed + 1)
        self.last_run_seconds = 0.0

    # -- populations -------------------------------------------------------------------------

    def _steps(self, t_ms):
        return np.floor(np.asarray(t_ms, dtype=np.float64) / self.dt + 1e-3).astype(np.int64)

    def add_population(self, n, model="lif_cuba", *, v_rest=-52.0, v_reset=None, v_th=-45.0,
                       tau_m=20.0, tau_e=5.0, tau_i=None, E_e=0.0, E_i=-80.0, t_ref=0.0, i_ext=0.0,
                       method=None, unless_refractory=("v",), reset_syn=False, update="auto", name=None):
        """Add leaky integrate-and-fire neurons.

        model            "lif_delta": input jumps v (use port "v").
                         "lif_cuba": exponential currents ge, gi in mV; input goes to ge or gi (exact update).
                         "lif_coba": conductances ge, gi relative to the leak, with reversal potentials E_e, E_i.
        method           lif_coba only: "exponential_euler" (default) or "euler".
        t_ref            refractory period in ms (a number or one value per neuron).
        i_ext            constant input in mV (a number or one value per neuron).
        unless_refractory  variables that are frozen, and that ignore input, while a neuron is refractory.
        reset_syn        set ge and gi to zero when a neuron spikes.
        update           "dense", "sparse" or "auto". Sparse tracks only neurons that have received input.
        """
        if model not in core.MODEL:
            raise ValueError(f"model must be one of {list(core.MODEL)}")
        if model == "lif_coba":
            method = method or "exponential_euler"
            if method not in ("euler", "exponential_euler"):
                raise ValueError("lif_coba supports method 'euler' or 'exponential_euler'")
        else:
            if method not in (None, "exact"):
                raise ValueError(f"{model} is integrated exactly; method must be None or 'exact'")
            method = "exact"
        bad = set(unless_refractory) - {"v", "ge", "gi"}
        if bad:
            raise ValueError(f"unknown variable in unless_refractory: {sorted(bad)}")
        tau_i = tau_e if tau_i is None else tau_i
        v_reset = v_rest if v_reset is None else v_reset
        p = core.PopParams()
        p.kind, p.n, p.model, p.method = core.KIND["neuron"], int(n), core.MODEL[model], core.METHOD[method]
        p.flag_v, p.flag_ge, p.flag_gi = ("v" in unless_refractory), ("ge" in unless_refractory), ("gi" in unless_refractory)
        p.reset_g, p.mode = int(bool(reset_syn)), core.MODE[update]
        keep = []
        ref = np.asarray(t_ref, dtype=np.float64)
        if ref.ndim == 0:
            p.ref_steps = int(self._steps(float(ref)))
        else:
            arr = np.ascontiguousarray(self._steps(ref).astype(np.int32))
            keep.append(arr)
            p.ref_arr = _ptr(arr, C.c_int32)
        cur = np.asarray(i_ext, dtype=np.float64)
        if cur.ndim == 0:
            p.i_ext = float(cur)
        else:
            arr = np.ascontiguousarray(cur)
            keep.append(arr)
            p.i_ext_arr = _ptr(arr, C.c_double)
        p.v_rest, p.v_reset, p.v_th = v_rest, v_reset, v_th
        p.tau_m, p.tau_e, p.tau_i, p.E_e, p.E_i = tau_m, tau_e, tau_i, E_e, E_i
        idx = core.check(lib.sac_add_pop(self._h, C.byref(p)))
        pop = Population(self, idx, name or f"pop{idx}", int(n), "neuron", model)
        pop._keep = keep
        self.populations.append(pop)
        return pop

    def add_poisson_group(self, n, rate_hz, name=None):
        """n independent Poisson spike sources. Each fires in a step with probability rate*dt."""
        p = core.PopParams()
        p.kind, p.n, p.rate_hz = core.KIND["poisson"], int(n), float(rate_hz)
        idx = core.check(lib.sac_add_pop(self._h, C.byref(p)))
        pop = Population(self, idx, name or f"poisson{idx}", int(n), "poisson", None)
        self.populations.append(pop)
        return pop

    def add_spike_train_group(self, n, times_ms, ids, name=None):
        """Sources that fire at the given times (ms, rounded down to a step) and neuron indices."""
        steps = self._steps(times_ms)
        ids = np.asarray(ids, dtype=np.int32)
        if steps.shape != ids.shape:
            raise ValueError("times and ids must have the same length")
        o = np.argsort(steps, kind="stable")
        steps = np.ascontiguousarray(steps[o])
        ids = np.ascontiguousarray(ids[o])
        if len(ids) and (ids.min() < 0 or ids.max() >= n):
            raise ValueError("spike train index out of range")
        if len(ids) and len(np.unique(steps * np.int64(n) + ids)) != len(ids):
            raise ValueError("a neuron cannot spike more than once in the same time step")
        p = core.PopParams()
        p.kind, p.n, p.train_len = core.KIND["train"], int(n), len(ids)
        p.train_step, p.train_id = _ptr(steps, C.c_int64), _ptr(ids, C.c_int32)
        idx = core.check(lib.sac_add_pop(self._h, C.byref(p)))
        pop = Population(self, idx, name or f"train{idx}", int(n), "train", None)
        pop._keep = [steps, ids]
        self.populations.append(pop)
        return pop

    # -- connections -------------------------------------------------------------------------

    def connect(self, src: Population, dst: Population, pre, post, weight, delay=0.0, port=None) -> Projection:
        """Add synapses from src[pre] to dst[post].

        weight  mV for delta and cuba targets, or a conductance relative to the leak for coba targets
        delay   ms (a number or one value per synapse), rounded to a whole number of steps
        port    "v", "ge" or "gi" (default: "v" for lif_delta, "ge" otherwise)
        """
        if dst.kind != "neuron":
            raise ValueError("synapses must end on a neuron population")
        port = port or ("v" if dst.model == "lif_delta" else "ge")
        pre = np.ascontiguousarray(pre, dtype=np.int32)
        post = np.ascontiguousarray(post, dtype=np.int32)
        m = len(pre)
        if len(post) != m:
            raise ValueError("pre and post must have the same length")
        if m and (pre.min() < 0 or pre.max() >= src.n or post.min() < 0 or post.max() >= dst.n):
            raise ValueError("synapse index out of range")
        w = np.ascontiguousarray(np.broadcast_to(np.asarray(weight, dtype=np.float64), (m,)))
        d = np.floor(np.broadcast_to(np.asarray(delay, dtype=np.float64), (m,)) / self.dt + 0.5).astype(np.int64)
        if m and d.min() < 0:
            raise ValueError("delays must not be negative")
        order = np.lexsort((pre, d)) if m else np.empty(0, dtype=np.int64)
        pre, post, w, d = pre[order], post[order], w[order], d[order]
        bounds = np.flatnonzero(np.diff(d)) + 1 if m else np.empty(0, dtype=np.int64)
        starts = np.concatenate(([0], bounds)).astype(np.int64)
        ends = np.concatenate((bounds, [m])).astype(np.int64)
        keep, groups = [post, w], []
        for a, b in zip(starts, ends):
            if b == a:
                continue
            rp = np.zeros(src.n + 1, dtype=np.int64)
            np.cumsum(np.bincount(pre[a:b], minlength=src.n), out=rp[1:])
            sl_post = np.ascontiguousarray(post[a:b]); sl_w = np.ascontiguousarray(w[a:b])
            keep += [rp, sl_post, sl_w]
            groups.append(core.Group(int(d[a]), src.n, _ptr(rp, C.c_int64), _ptr(sl_post, C.c_int32), _ptr(sl_w, C.c_double)))
        arr = (core.Group * max(len(groups), 1))(*groups)
        core.check(lib.sac_add_projection(self._h, src.index, dst.index, core.PORT[port], len(groups), arr))
        pr = Projection(src, dst, port, m, len(groups), keep)
        self.projections.append(pr)
        return pr

    def connect_random(self, src, dst, p, weight, delay=0.0, port=None, allow_self=True, rng=None) -> Projection:
        """Every pair is connected with probability p (Brian2's connect(p=p))."""
        rng = rng or self._rng
        pre, post = random_pairs(src.n, dst.n, p, rng)
        if not allow_self and src is dst:
            keep = pre != post
            pre, post = pre[keep], post[keep]
        return self.connect(src, dst, pre, post, weight, delay, port)

    def add_drive(self, dst: Population, ids, rate_hz, weight, port="v", n_inputs=1):
        """Poisson input to each listed neuron, like Brian2's PoissonInput: every neuron has `n_inputs`
        independent sources of `rate_hz` each, and each event adds `weight` to `port` (ge, gi or v)."""
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        dst._keep.append(ids)
        core.check(lib.sac_add_drive(self._h, dst.index, core.PORT[port], len(ids), _ptr(ids, C.c_int32),
                                     float(rate_hz), float(weight), int(n_inputs)))

    # -- monitors and running ----------------------------------------------------------------

    def monitor_spikes(self, pop: Population, ids=None) -> SpikeMonitor:
        mask = None
        if ids is not None:
            mask = np.zeros(pop.n, dtype=np.uint8)
            mask[np.asarray(ids, dtype=np.int64)] = 1
        i = core.check(lib.sac_add_spike_monitor(self._h, pop.index, _ptr(mask, C.c_uint8)))
        return SpikeMonitor(self, i, pop)

    def monitor_state(self, pop: Population, var: str, ids, every: int = 1) -> StateMonitor:
        ids = np.ascontiguousarray(ids, dtype=np.int32)
        i = core.check(lib.sac_add_state_monitor(self._h, pop.index, core.PORT[var], len(ids), _ptr(ids, C.c_int32), int(every)))
        return StateMonitor(self, i, ids, int(every))

    @property
    def t(self) -> float:
        """Current simulation time in ms."""
        return lib.sac_step(self._h) * self.dt

    def run(self, duration_ms: float) -> float:
        """Advance the simulation. Returns the wall-clock seconds spent in the time loop."""
        steps = int(np.floor(duration_ms / self.dt + 1e-3))
        t0 = time.perf_counter()
        core.check(lib.sac_run(self._h, steps))
        self.last_run_seconds = time.perf_counter() - t0
        return self.last_run_seconds

    def reset(self, seed: int | None = None) -> None:
        """Back to time zero with every neuron at rest (v = v_rest, ge = gi = 0), spike history and monitors
        cleared, and the random generator reseeded. Connections and parameters are kept. Use it to run
        repeated trials without rebuilding the network; set any other initial state again afterwards."""
        if seed is not None:
            self.seed = int(seed)
        lib.sac_reset(self._h, self.seed)

    def close(self):
        if getattr(self, "_h", None):
            lib.sac_free(self._h)
            self._h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def binomial_samples(n: int, p: float, count: int, seed: int = 0) -> np.ndarray:
    """Draw from the core's binomial sampler (used by the tests)."""
    out = np.empty(count, dtype=np.int64)
    lib.sac_test_binom(int(n), float(p), int(count), int(seed), _ptr(out, C.c_int64))
    return out
