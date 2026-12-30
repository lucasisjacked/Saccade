"""Benchmark networks, written once as data and built in both simulators.

Each `*_data(seed)` returns a plain dict (sizes, parameters, connection arrays, initial state). `build_atlas(data)`
and `build_brian2(data)` turn it into a runnable network. The two builds use identical connections.
Units: ms, mV, Hz.
"""
from __future__ import annotations

import numpy as np


# ------------------------------------------------------------------ data

def va_data(seed=1, n=4000):
    """Vogels and Abbott (2005) conductance-based network, as in the Brian2 examples (method='euler')."""
    rng = np.random.default_rng(seed)
    ne = n * 4 // 5
    p = 0.02
    pre_e, post_e = _pairs(rng, ne, n, p)
    pre_i, post_i = _pairs(rng, n - ne, n, p)
    pre_i = pre_i + ne
    return dict(
        name="va", kind="coba", n=n, dt=0.1, duration=1000.0,
        params=dict(v_rest=-49.0, v_reset=-60.0, v_th=-50.0, tau_m=20.0, tau_e=5.0, tau_i=10.0, E_e=0.0, E_i=-80.0, t_ref=5.0),
        method="euler", unless=("v",),
        syn=[dict(pre=pre_e, post=post_e, weight=0.6, delay=0.0, port="ge"),
             dict(pre=pre_i, post=post_i, weight=6.7, delay=0.0, port="gi")],
        v0=rng.uniform(-60.0, -50.0, n),
        ge0=rng.normal(4, 1.5, n), gi0=rng.normal(20, 12, n),
        drives=[],
    )


def brunel_data(seed=1, ne=4000, ni=1000, eta=2.0):
    """Brunel (2000) network with delta synapses and Poisson input, in the asynchronous irregular regime."""
    rng = np.random.default_rng(seed)
    n = ne + ni
    ce, ci = ne // 10, ni // 10
    J, g, D, theta, vr, tau, tref = 0.2, 5.0, 1.5, 20.0, 10.0, 20.0, 2.0
    nu_thr = theta / (J * ce * tau * 1e-3)   # Hz per external synapse at threshold
    nu_ext = eta * nu_thr
    # fixed in-degree: every neuron gets ce excitatory and ci inhibitory inputs
    pre_e = rng.integers(0, ne, size=(n, ce)).ravel().astype(np.int32)
    pre_i = (rng.integers(0, ni, size=(n, ci)) + ne).ravel().astype(np.int32)
    post_e = np.repeat(np.arange(n, dtype=np.int32), ce)
    post_i = np.repeat(np.arange(n, dtype=np.int32), ci)
    return dict(
        name="brunel", kind="delta", n=n, dt=0.1, duration=1000.0,
        params=dict(v_rest=0.0, v_reset=vr, v_th=theta, tau_m=tau, t_ref=tref),
        method=None, unless=("v",),
        syn=[dict(pre=pre_e, post=post_e, weight=J, delay=D, port="v"),
             dict(pre=pre_i, post=post_i, weight=-g * J, delay=D, port="v")],
        v0=rng.uniform(0, theta, n), ge0=None, gi0=None,
        drives=[dict(n_inputs=ce, rate=nu_ext, weight=J, port="v")],
    )


def random_cuba_data(seed=1, n=10000, k=100):
    """Sparse random network of current-based neurons: k random targets per neuron, 80% excitatory,
    random delays of 1 to 3 ms, Poisson background."""
    rng = np.random.default_rng(seed)
    ne = n * 4 // 5
    pre = np.repeat(np.arange(n, dtype=np.int32), k)
    post = rng.integers(0, n, size=n * k).astype(np.int32)
    exc = pre < ne
    w = np.where(exc, 0.8, -3.2)
    delay = rng.integers(10, 31, size=n * k) * 0.1
    return dict(
        name=f"cuba{n // 1000}k", kind="cuba", n=n, dt=0.1, duration=1000.0,
        params=dict(v_rest=-60.0, v_reset=-60.0, v_th=-50.0, tau_m=20.0, tau_e=5.0, tau_i=5.0, E_e=0.0, E_i=-80.0, t_ref=2.0),
        method=None, unless=("v",),
        syn=[dict(pre=pre, post=post, weight=w, delay=delay, port="ge")],
        v0=rng.uniform(-60, -50, n), ge0=np.zeros(n), gi0=np.zeros(n),
        drives=[dict(n_inputs=1, rate=1500.0, weight=2.5, port="ge")],
    )


def _pairs(rng, n_src, n_dst, p):
    total = n_src * n_dst
    k = int(rng.binomial(total, p))
    idx = np.sort(rng.choice(total, size=k, replace=False).astype(np.int64))
    return (idx // n_dst).astype(np.int32), (idx % n_dst).astype(np.int32)


DATA = {"va": va_data, "brunel": brunel_data,
        "cuba10k": lambda seed=1: random_cuba_data(seed, 10000, 100),
        "cuba100k": lambda seed=1: random_cuba_data(seed, 100000, 100)}


# ------------------------------------------------------------------ Saccade Atlas

def build_atlas(d, update="auto", seed=1):
    import saccade_atlas as sc
    model = {"coba": "lif_coba", "cuba": "lif_cuba", "delta": "lif_delta"}[d["kind"]]
    net = sc.Network(dt=d["dt"], seed=seed)
    P = d["params"]
    kw = {k: v for k, v in P.items() if k in ("v_rest", "v_reset", "v_th", "tau_m", "tau_e", "tau_i", "E_e", "E_i", "t_ref")}
    pop = net.add_population(d["n"], model, method=d["method"], unless_refractory=d["unless"], update=update, **kw)
    pop.set("v", d["v0"])
    if d["ge0"] is not None:
        pop.set("ge", d["ge0"]); pop.set("gi", d["gi0"])
    for s in d["syn"]:
        net.connect(pop, pop, s["pre"], s["post"], s["weight"], s["delay"], port=s["port"])
    for dr in d["drives"]:
        net.add_drive(pop, np.arange(d["n"]), dr["rate"], dr["weight"], port=dr["port"], n_inputs=dr["n_inputs"])
    mon = net.monitor_spikes(pop)
    return net, mon
