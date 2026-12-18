"""Saccade Mayflower: a fast re-implementation of Shiu et al.'s LIF model.

Same model as data/Drosophila_brain_model/model.py, written as a compiled
(numba) event loop instead of Brian2, so that weight sweeps and fitting can run
thousands of simulations. It follows Brian2's per-step schedule (checked in
Brian2 2.11.0: dt = 0.1 ms; order groups -> thresholds -> synapses -> resets):

  1. state update (exact solution of the linear ODEs), only for neurons that
     are not refractory ("unless refractory" on both v and g):
         dv/dt = (v_0 - v + g) / t_mbr,   dg/dt = -g / tau
  2. threshold: spike if v > v_th and not refractory
  3. synapses: Poisson input (v += w_syn * f_poi with probability r_poi * dt per
     step, for stimulated neurons) and delivery of spikes emitted t_dly ago
     (g_post += w). Input to a neuron that is refractory, or that spiked in
     this step, is discarded: Brian2 clamps variables marked "(unless
     refractory)" (both v and g in Shiu's equations), and Shiu's model relies
     on this. Verified with a deterministic two-neuron test (see
     src/two_neuron_test.py and results/README.md).
  4. reset: v = v_rst, g = 0 for neurons that spiked this step

Refractory: a neuron that spiked at step n is refractory until step n + 22
(t_rfc = 2.2 ms); stimulated neurons have no refractory period, as in Shiu's
poi(). Neurons that have never received input stay exactly at rest (v = v_0,
g = 0 is a fixed point), so only neurons that have been touched are updated.

It also accepts pre-generated Poisson inputs (`Drive`, see below): background
drive on chosen neurons, and the stimulus itself drawn per neuron from the
trial seed, so stimulus and control runs share identical trains. They enter at
step 3 like the exc input, with the same discard rule. Runs without drives use
the plain Shiu input path.

Weights: w_ij = (signed synapse count from Connectivity_783.parquet) * w_syn,
exactly Shiu's model.py line 183. `load_network` takes an optional function to
transform weights, for sensitivity sweeps and fitting.

Usage:
    from sim_fast import load_network, run_trials, rates_from_spikes
    net = load_network("783")
    spikes = run_trials(net, exc_ids=[...], n_trials=30, seed=1)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numba
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHIU = ROOT / "data" / "Drosophila_brain_model"
FILES = {
    "630": (SHIU / "2023_03_23_completeness_630_final.csv", SHIU / "2023_03_23_connectivity_630_final.parquet"),
    "783": (SHIU / "Completeness_783.csv", SHIU / "Connectivity_783.parquet"),
}

# Shiu et al. default_params (model.py), in mV and ms
PARAMS = dict(v_0=-52.0, v_rst=-52.0, v_th=-45.0, t_mbr=20.0, tau=5.0, t_rfc=2.2, t_dly=1.8,
              w_syn=0.275, r_poi=150.0, r_poi2=0.0, f_poi=250.0, t_run=1000.0, dt=0.1)


@dataclass
class Network:
    version: str
    n: int
    root_ids: np.ndarray            # model index -> FlyWire root ID
    indptr: np.ndarray              # CSR over presynaptic neurons
    indices: np.ndarray             # postsynaptic model index
    weight: np.ndarray              # mV per presynaptic spike
    index_of: dict = field(repr=False, default_factory=dict)

    def idx(self, root_ids):
        return np.array([self.index_of[int(r)] for r in root_ids], dtype=np.int64)


CACHE = ROOT / "data" / "cache"


def load_network(version: str = "783", weight_fn=None, w_syn: float = PARAMS["w_syn"]) -> Network:
    """Build the CSR weight matrix. weight_fn(df) -> array of signed weights in
    units of synapses (before w_syn); df has Presynaptic_Index, Postsynaptic_Index,
    Connectivity, Excitatory. Default: Excitatory * Connectivity (Shiu).

    The default network is cached in data/cache/ (git-ignored) so later loads
    are fast and use little memory."""
    cache = CACHE / f"net_{version}.npz"
    if weight_fn is None and cache.exists():
        z = np.load(cache)
        root_ids = z["root_ids"]
        return Network(version, len(root_ids), root_ids, z["indptr"], z["indices"].astype(np.int64),
                       z["signed_count"].astype(np.float64) * w_syn, {int(r): i for i, r in enumerate(root_ids)})
    path_comp, path_con = FILES[version]
    comp = pd.read_csv(path_comp, index_col=0)
    con = pd.read_parquet(path_con, columns=["Presynaptic_Index", "Postsynaptic_Index", "Connectivity", "Excitatory"])
    n = len(comp)
    w = (con["Excitatory"].to_numpy() * con["Connectivity"].to_numpy()).astype(np.float64) if weight_fn is None \
        else np.asarray(weight_fn(con), dtype=np.float64)
    w = w * w_syn
    pre = con["Presynaptic_Index"].to_numpy()
    order = np.argsort(pre, kind="stable")
    pre_sorted = pre[order]
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(indptr, pre_sorted + 1, 1)
    indptr = np.cumsum(indptr)
    root_ids = comp.index.to_numpy().astype(np.int64)
    if weight_fn is None:
        CACHE.mkdir(parents=True, exist_ok=True)
        np.savez(cache, root_ids=root_ids, indptr=indptr,
                 indices=con["Postsynaptic_Index"].to_numpy()[order].astype(np.int32),
                 signed_count=(w[order] / w_syn).round().astype(np.int32))
    return Network(version, n, root_ids, indptr, con["Postsynaptic_Index"].to_numpy()[order].astype(np.int64),
                   w[order], {int(r): i for i, r in enumerate(root_ids)})


@numba.njit(cache=True)
def _run(indptr, indices, weight, n, exc, exc2, p_exc, p_exc2, w_poi,
         v_0, v_rst, v_th, decay_v, decay_g, coef_a, refr_steps, delay_steps, n_steps, seed,
         ext_ptr, ext_idx, ext_w, norefr, max_active):
    np.random.seed(seed)
    nact = 0   # neurons that have spiked at least once; the run stops early past max_active
    v = np.full(n, v_0)
    g = np.zeros(n)
    lastspike = np.full(n, -10_000_000, dtype=np.int64)
    refr = np.full(n, refr_steps, dtype=np.int64)
    touched = np.zeros(n, dtype=np.bool_)
    tlist = np.empty(n, dtype=np.int64)
    nt = 0
    for i in exc:
        refr[i] = 0
        if not touched[i]:
            touched[i] = True; tlist[nt] = i; nt += 1
    for i in exc2:
        refr[i] = 0
        if not touched[i]:
            touched[i] = True; tlist[nt] = i; nt += 1
    # pre-generated inputs: neurons in norefr are stimulated (no
    # refractory period, like exc); ext_* holds kicks to v, CSR over steps.
    for i in norefr:
        refr[i] = 0
        if not touched[i]:
            touched[i] = True; tlist[nt] = i; nt += 1
    n_ext_steps = ext_ptr.shape[0] - 1

    # ring buffer of spikes for the synaptic delay
    nbuf = delay_steps + 1
    cap = 4096
    buf = np.empty((nbuf, cap), dtype=np.int64)
    bufn = np.zeros(nbuf, dtype=np.int64)
    out_idx = np.empty(1 << 16, dtype=np.int64)
    out_step = np.empty(1 << 16, dtype=np.int64)
    nout = 0
    spiking = np.empty(n, dtype=np.int64)

    for step in range(n_steps):
        # 1. state update (exact), unless refractory
        for k in range(nt):
            i = tlist[k]
            if step - lastspike[i] >= refr[i]:
                gi = g[i]
                u = v[i] - v_0
                a = coef_a * gi
                v[i] = v_0 + (u - a) * decay_v + a * decay_g
                g[i] = gi * decay_g
        # 2. threshold
        ns = 0
        for k in range(nt):
            i = tlist[k]
            if v[i] > v_th and step - lastspike[i] >= refr[i]:
                if lastspike[i] < 0:
                    nact += 1
                lastspike[i] = step
                spiking[ns] = i; ns += 1
        if nact > max_active:
            break
        slot = step % nbuf
        if ns > cap:
            raise ValueError("too many spikes in one step for the delay buffer")
        for s in range(ns):
            buf[slot, s] = spiking[s]
        bufn[slot] = ns
        if nout + ns > out_idx.shape[0]:
            new = max(out_idx.shape[0] * 2, nout + ns)
            oi = np.empty(new, dtype=np.int64); oi[:nout] = out_idx[:nout]; out_idx = oi
            os_ = np.empty(new, dtype=np.int64); os_[:nout] = out_step[:nout]; out_step = os_
        for s in range(ns):
            out_idx[nout] = spiking[s]; out_step[nout] = step; nout += 1
        # 3. synapses: Poisson input, then delayed spike delivery
        # Brian2 clamps "(unless refractory)" variables: input arriving while the
        # target is refractory, or in the step it spikes, is discarded.
        for i in exc:
            if np.random.random() < p_exc:
                if lastspike[i] != step and step - lastspike[i] >= refr[i]:
                    v[i] += w_poi
        for i in exc2:
            if np.random.random() < p_exc2:
                if lastspike[i] != step and step - lastspike[i] >= refr[i]:
                    v[i] += w_poi
        if step < n_ext_steps:
            for e in range(ext_ptr[step], ext_ptr[step + 1]):
                i = ext_idx[e]
                if not touched[i]:
                    touched[i] = True; tlist[nt] = i; nt += 1
                if lastspike[i] != step and step - lastspike[i] >= refr[i]:
                    v[i] += ext_w[e]
        if step >= delay_steps:
            dslot = (step - delay_steps) % nbuf
            for s in range(bufn[dslot]):
                pre = buf[dslot, s]
                for e in range(indptr[pre], indptr[pre + 1]):
                    post = indices[e]
                    if lastspike[post] != step and step - lastspike[post] >= refr[post]:
                        g[post] += weight[e]
                    if not touched[post]:
                        touched[post] = True; tlist[nt] = post; nt += 1
        # 4. reset
        for s in range(ns):
            i = spiking[s]
            v[i] = v_rst
            g[i] = 0.0
    return out_idx[:nout], out_step[:nout], nact


# --- pre-generated Poisson input ---------------------------------
# Shiu's PoissonInput adds w_syn * f_poi = 68.75 mV per event, which forces a
# spike whatever the inhibition, so it can't serve as background activity.
# A Drive is an independent Poisson train per neuron, drawn per time step
# (event with probability rate * dt, the same rule as the exc input above) from
# numpy's Generator seeded by (stream, trial seed, FlyWire root ID). The train
# of a neuron therefore depends only on the trial seed and the neuron, not on
# which other neurons or drives are in the run: a stimulus run and its control
# run with the same trial seed get identical background (and, for stimulus
# drives, identical trains for the neurons they share), and so does every
# weight setting during fitting (common random numbers).
STREAM_STIM, STREAM_BG = 1, 2


@dataclass(frozen=True)
class Drive:
    ids: tuple                  # FlyWire root IDs
    rate_hz: float
    kick_mv: float              # added to v per event
    refractory: bool            # False: stimulated neuron, no refractory period (Shiu's poi());
                                # True: normal refractory period (background)

    @staticmethod
    def stimulus(ids, rate_hz, w_syn=PARAMS["w_syn"], f_poi=PARAMS["f_poi"]):
        return Drive(tuple(int(i) for i in ids), float(rate_hz), w_syn * f_poi, False)

    @staticmethod
    def background(ids, rate_hz, kick_mv):
        return Drive(tuple(int(i) for i in ids), float(rate_hz), float(kick_mv), True)


def drive_trains(drive: Drive, trial_seed: int, n_steps: int, dt: float = PARAMS["dt"]):
    """{root_id: event steps} for one trial."""
    p = drive.rate_hz * dt * 1e-3
    stream = STREAM_BG if drive.refractory else STREAM_STIM
    out = {}
    for r in drive.ids:
        u = np.random.default_rng([stream, int(trial_seed), int(r)]).random(n_steps)
        out[r] = np.flatnonzero(u < p)
    return out


def drive_events(net: Network, drives, trial_seed: int, n_steps: int, dt: float = PARAMS["dt"]):
    """CSR over steps of (model index, kick) for one trial, plus the stimulated
    (no-refractory) model indices. Neurons missing from net (e.g. outside a
    subcircuit) are skipped."""
    steps, idx, w, norefr = [], [], [], []
    seen = {}
    for d in drives:
        for r, s in drive_trains(d, trial_seed, n_steps, dt).items():
            if int(r) not in net.index_of:
                continue
            i = net.index_of[int(r)]
            if i in seen and seen[i] != d.refractory:
                raise ValueError(f"neuron {r} has both stimulus and background drive")
            seen[i] = d.refractory
            if not d.refractory:
                norefr.append(i)
            steps.append(s); idx.append(np.full(s.size, i, dtype=np.int64)); w.append(np.full(s.size, d.kick_mv))
    if steps:
        steps, idx, w = np.concatenate(steps), np.concatenate(idx), np.concatenate(w)
        o = np.argsort(steps, kind="stable")
        steps, idx, w = steps[o], idx[o], w[o]
    else:
        steps, idx, w = np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0)
    ptr = np.searchsorted(steps, np.arange(n_steps + 1)).astype(np.int64)
    return ptr, idx, w, np.unique(np.asarray(norefr, dtype=np.int64))


def _args(net: Network, exc, exc2, p):
    dt = p["dt"]
    tau_m, tau_s = p["t_mbr"], p["tau"]
    coef_a = tau_s / (tau_s - tau_m)
    return (net.indptr, net.indices, net.weight, net.n, exc, exc2,
            p["r_poi"] * dt * 1e-3, p["r_poi2"] * dt * 1e-3, p["w_syn"] * p["f_poi"],
            p["v_0"], p["v_rst"], p["v_th"], math.exp(-dt / tau_m), math.exp(-dt / tau_s), coef_a,
            int(round(p["t_rfc"] / dt)), int(round(p["t_dly"] / dt)), int(round(p["t_run"] / dt)))


_NO_EXT = (np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0), np.empty(0, np.int64))


def run_trials(net: Network, exc_ids, n_trials: int = 30, seed: int = 0, exc2_ids=(), params: dict | None = None,
               drives=(), trial_seeds=None):
    """Run n_trials; returns a DataFrame with columns trial, flywire_id, t (s).

    drives: optional pre-generated Poisson inputs (Drive). trial_seeds: explicit
    seed per trial (default seed * 100_003 + t). With neither, this is exactly
    the plain Shiu model."""
    p = dict(PARAMS)
    if params:
        p.update(params)
    dt = p["dt"]
    n_steps = int(round(p["t_run"] / dt))
    exc = net.idx(exc_ids) if len(exc_ids) else np.empty(0, dtype=np.int64)
    exc2 = net.idx(exc2_ids) if len(exc2_ids) else np.empty(0, dtype=np.int64)
    args = _args(net, exc, exc2, p)
    seeds = list(trial_seeds) if trial_seeds is not None else [seed * 100_003 + t for t in range(n_trials)]
    frames = []
    for t, s in enumerate(seeds):
        if drives:
            ext = drive_events(net, drives, s, n_steps, dt)
        else:
            ext = (np.zeros(n_steps + 1, np.int64),) + _NO_EXT[1:]
        idx, step, _ = _run(*args, s, *ext, net.n + 1)
        frames.append(pd.DataFrame({"trial": t, "flywire_id": net.root_ids[idx], "t": step * dt * 1e-3}))
    return pd.concat(frames, ignore_index=True)


def run_counts(net: Network, drives, trial_seeds, count_ids, params: dict | None = None, max_active: int | None = None):
    """Runner for pre-generated drives only (no exc/exc2). Returns
    (counts, n_active, aborted): spike counts per trial for count_ids (array
    trials x neurons; 0 for IDs missing from net), the number of neurons that
    spiked at least once per trial, and whether a trial stopped early because
    more than max_active neurons became active (its counts are then partial)."""
    p = dict(PARAMS)
    if params:
        p.update(params)
    dt = p["dt"]
    n_steps = int(round(p["t_run"] / dt))
    empty = np.empty(0, dtype=np.int64)
    args = _args(net, empty, empty, p)
    col = np.full(net.n, -1, dtype=np.int64)
    present = [(k, net.index_of[int(r)]) for k, r in enumerate(count_ids) if int(r) in net.index_of]
    for k, i in present:
        col[i] = k
    counts = np.zeros((len(trial_seeds), len(count_ids)), dtype=np.int64)
    n_active = np.zeros(len(trial_seeds), dtype=np.int64)
    aborted = np.zeros(len(trial_seeds), dtype=bool)
    lim = net.n + 1 if max_active is None else int(max_active)
    for t, s in enumerate(trial_seeds):
        ext = drive_events(net, drives, s, n_steps, dt)
        idx, _, nact = _run(*args, s, *ext, lim)
        c = col[idx]
        c = c[c >= 0]
        counts[t] = np.bincount(c, minlength=len(count_ids))
        n_active[t] = nact
        aborted[t] = nact > lim
    return counts, n_active, aborted


def rates_from_spikes(spikes: pd.DataFrame, n_trials: int, t_run_s: float = 1.0) -> pd.DataFrame:
    c = spikes.groupby(["flywire_id", "trial"]).size().unstack(fill_value=0)
    c = c.reindex(columns=range(n_trials), fill_value=0) / t_run_s
    return pd.DataFrame({"rate_hz": c.mean(axis=1), "sd_hz": c.std(axis=1, ddof=1)})
