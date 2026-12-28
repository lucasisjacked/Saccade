"""Benchmark networks. Each is a description with equation strings that both simulators read unchanged.

Time constants are written as tau*ms. ms is the millisecond unit in Brian2 and the number 1 in Myriad; everything
else is dimensionless. The first four match the networks used for Saccade Atlas.
"""
from __future__ import annotations

import os

import numpy as np


def _pairs(rng, n_src, n_dst, p):
    total = n_src * n_dst
    k = int(rng.binomial(total, p))
    idx = np.sort(rng.choice(total, size=k, replace=False).astype(np.int64))
    return (idx // n_dst).astype(np.int32), (idx % n_dst).astype(np.int32)


def va(seed=1, n=4000):
    """Vogels and Abbott (2005) conductance-based network."""
    rng = np.random.default_rng(seed)
    ne = n * 4 // 5
    ei, ej = _pairs(rng, ne, n, 0.02)
    ii, ij = _pairs(rng, n - ne, n, 0.02)
    eqs = """dv/dt = (v_rest + ge*(E_e - v) + gi*(E_i - v) - v)/(tau_m*ms) : 1 (unless refractory)
             dge/dt = -ge/(tau_e*ms) : 1
             dgi/dt = -gi/(tau_i*ms) : 1"""
    return dict(duration=1000.0, groups={"G": dict(
        n=n, eqs=eqs, threshold="v > v_th", reset="v = v_reset", refractory=5.0, method="euler",
        params=dict(v_rest=-49.0, v_reset=-60.0, v_th=-50.0, tau_m=20.0, tau_e=5.0, tau_i=10.0, E_e=0.0, E_i=-80.0),
        init=dict(v=rng.uniform(-60, -50, n), ge=rng.normal(4, 1.5, n), gi=rng.normal(20, 12, n)))},
        synapses=[dict(source="G", target="G", model="", on_pre="ge += 0.6", i=ei, j=ej),
                  dict(source="G", target="G", model="", on_pre="gi += 6.7", i=ii + ne, j=ij)])


def brunel(seed=1, ne=4000, ni=1000, eta=2.0):
    """Brunel (2000) network: delta synapses and Poisson input."""
    rng = np.random.default_rng(seed)
    n = ne + ni
    ce, ci = ne // 10, ni // 10
    J, g, D, theta, vr, tau = 0.2, 5.0, 1.5, 20.0, 10.0, 20.0
    nu_ext = eta * theta / (J * ce * tau * 1e-3)
    pre_e = rng.integers(0, ne, size=(n, ce)).ravel().astype(np.int32)
    pre_i = (rng.integers(0, ni, size=(n, ci)) + ne).ravel().astype(np.int32)
    return dict(duration=1000.0, groups={"G": dict(
        n=n, eqs="dv/dt = -v/(tau_m*ms) : 1 (unless refractory)", threshold="v > v_th", reset="v = v_reset",
        refractory=2.0, method="exact", params=dict(v_th=theta, v_reset=vr, tau_m=tau),
        init=dict(v=rng.uniform(0, theta, n)))},
        synapses=[dict(source="G", target="G", model="", on_pre=f"v += {J}", delay=D, i=pre_e,
                       j=np.repeat(np.arange(n, dtype=np.int32), ce)),
                  dict(source="G", target="G", model="", on_pre=f"v += {-g * J}", delay=D, i=pre_i,
                       j=np.repeat(np.arange(n, dtype=np.int32), ci))],
        drives=[dict(target="G", var="v", n=ce, rate=nu_ext, weight=J)])


def cuba(n, seed=1, k=100):
    """Sparse random current-based network with a different delay on every synapse (1 to 3 ms)."""
    rng = np.random.default_rng(seed)
    pre = np.repeat(np.arange(n, dtype=np.int32), k)
    post = rng.integers(0, n, size=n * k).astype(np.int32)
    w = np.where(pre < n * 4 // 5, 0.8, -3.2)
    delay = rng.integers(10, 31, size=n * k) * 0.1
    eqs = """dv/dt = (v_rest - v + ge)/(tau_m*ms) : 1 (unless refractory)
             dge/dt = -ge/(tau_e*ms) : 1"""
    return dict(duration=1000.0, groups={"G": dict(
        n=n, eqs=eqs, threshold="v > v_th", reset="v = v_rest", refractory=2.0, method="exact",
        params=dict(v_rest=-60.0, v_th=-50.0, tau_m=20.0, tau_e=5.0), init=dict(v=rng.uniform(-60, -50, n)))},
        synapses=[dict(source="G", target="G", model="w : 1", on_pre="ge += w", delay=delay, i=pre, j=post,
                       init=dict(w=w))],
        drives=[dict(target="G", var="ge", n=1, rate=1500.0, weight=2.5)])


def cobahh(seed=1, n=4000):
    """Hodgkin-Huxley network of the Brian2 COBAHH example (Traub-Miles kinetics)."""
    rng = np.random.default_rng(seed)
    ne = n * 4 // 5
    eqs = """dv/dt = (gl*(El - v) + ge*(Ee - v) + gi*(Ei - v) - g_na*m**3*h*(v - ENa) - g_kd*nn**4*(v - EK))/(Cm*ms) : 1
             dm/dt = (alpha_m*(1 - m) - beta_m*m)/ms : 1
             dnn/dt = (alpha_n*(1 - nn) - beta_n*nn)/ms : 1
             dh/dt = (alpha_h*(1 - h) - beta_h*h)/ms : 1
             dge/dt = -ge/(taue*ms) : 1
             dgi/dt = -gi/(taui*ms) : 1
             alpha_m = 0.32*4/exprel((13 - v + VT)/4) : 1
             beta_m = 0.28*5/exprel((v - VT - 40)/5) : 1
             alpha_h = 0.128*exp((17 - v + VT)/18) : 1
             beta_h = 4/(1 + exp((40 - v + VT)/5)) : 1
             alpha_n = 0.032*5/exprel((15 - v + VT)/5) : 1
             beta_n = 0.5*exp((10 - v + VT)/40) : 1"""
    ei, ej = _pairs(rng, ne, n, 0.02)
    ii, ij = _pairs(rng, n - ne, n, 0.02)
    # conductances in nS, capacitance in pF
    params = dict(gl=10.0, El=-60.0, g_na=20000.0, g_kd=6000.0, ENa=50.0, EK=-90.0, Ee=0.0, Ei=-80.0, Cm=200.0,
                  VT=-63.0, taue=5.0, taui=10.0)
    v0 = -60 + rng.standard_normal(n) * 5 - 5
    return dict(duration=1000.0, groups={"G": dict(
        n=n, eqs=eqs, threshold="v > -20", refractory="v > -20", method="exponential_euler", params=params,
        init=dict(v=v0, ge=(rng.standard_normal(n) * 1.5 + 4) * 10, gi=(rng.standard_normal(n) * 12 + 20) * 10))},
        synapses=[dict(source="G", target="G", model="", on_pre="ge += 6", i=ei, j=ej),
                  dict(source="G", target="G", model="", on_pre="gi += 67", i=ii + ne, j=ij)])


def izhikevich(seed=1, n=10000, k=100):
    """Izhikevich neurons, regular spiking and fast spiking, delays of 1 to 20 ms, noisy input."""
    rng = np.random.default_rng(seed)
    ne = n * 4 // 5
    re, ri = rng.random(ne), rng.random(n - ne)
    a = np.r_[np.full(ne, 0.02), 0.02 + 0.08 * ri]
    b = np.r_[np.full(ne, 0.2), 0.25 - 0.05 * ri]
    c = np.r_[-65 + 15 * re**2, np.full(n - ne, -65.0)]
    d = np.r_[8 - 6 * re**2, np.full(n - ne, 2.0)]
    pre = np.repeat(np.arange(n, dtype=np.int32), k)
    post = rng.integers(0, n, size=n * k).astype(np.int32)
    w = np.where(pre < ne, 0.5 * rng.random(n * k), -rng.random(n * k))
    delay = np.where(pre < ne, rng.integers(10, 201, size=n * k) * 0.1, 1.0)
    eqs = """dv/dt = (0.04*v**2 + 5*v + 140 - u + I)/ms : 1
             du/dt = a*(b*v - u)/ms : 1
             dI/dt = -I/(2*ms) : 1
             a : 1
             b : 1
             c : 1
             d : 1"""
    return dict(duration=1000.0, groups={"G": dict(
        n=n, eqs=eqs, threshold="v >= 30", reset="v = c; u += d", method="euler", params={},
        init=dict(v=-65.0, u=b * -65.0, a=a, b=b, c=c, d=d))},
        synapses=[dict(source="G", target="G", model="w : 1", on_pre="I += w", delay=delay, i=pre, j=post,
                       init=dict(w=w))],
        drives=[dict(target="G", var="I", n=100, rate=100.0, weight=3.0)])


def stdp(seed=1, n_in=1000, n_out=200):
    """Spike-timing dependent plasticity (Song, Miller and Abbott 2000): Poisson inputs onto plastic synapses."""
    rng = np.random.default_rng(seed)
    i = np.repeat(np.arange(n_in, dtype=np.int32), n_out)
    j = np.tile(np.arange(n_out, dtype=np.int32), n_in)
    eqs = """dv/dt = (ge*(Ee - v) + El - v)/(taum*ms) : 1
             dge/dt = -ge/(taue*ms) : 1"""
    model = """w : 1
               dApre/dt = -Apre/(taupre*ms) : 1 (event-driven)
               dApost/dt = -Apost/(taupost*ms) : 1 (event-driven)"""
    dApre = 0.01 * 0.01
    params = dict(taupre=20.0, taupost=20.0, gmax=0.01, dApre=dApre, dApost=-dApre * 1.05)
    return dict(duration=10000.0, groups={
        "P": dict(kind="poisson", n=n_in, rate=15.0),
        "G": dict(n=n_out, eqs=eqs, threshold="v > -54", reset="v = -60", method="euler",
                  params=dict(taum=10.0, taue=5.0, Ee=0.0, El=-74.0), init=dict(v=-60.0))},
        synapses=[dict(source="P", target="G", model=model, params=params, i=i, j=j,
                       on_pre="ge += w; Apre += dApre; w = clip(w + Apost, 0, gmax)",
                       on_post="Apost += dApost; w = clip(w + Apre, 0, gmax)",
                       init=dict(w=rng.random(len(i)) * params["gmax"]))])


def graded(seed=1, n=2000, k_gap=20, k_chem=50):
    """Non-spiking neurons with gap junctions and graded synapses, as in worm and much of insect vision."""
    rng = np.random.default_rng(seed)
    gi = rng.integers(0, n, size=n * k_gap).astype(np.int32)
    gj = np.repeat(np.arange(n, dtype=np.int32), k_gap)
    ci = rng.integers(0, n, size=n * k_chem).astype(np.int32)
    cj = np.repeat(np.arange(n, dtype=np.int32), k_chem)
    E = np.where(ci < n * 4 // 5, 0.0, -80.0)
    eqs = """dv/dt = (gl*(El - v) + Igap + Isyn + Iin)/(C*ms) : 1
             Iin : 1
             Igap : 1
             Isyn : 1"""
    return dict(duration=500.0, check=("G", "v"), groups={"G": dict(
        n=n, eqs=eqs, method="euler", params=dict(gl=1.0, El=-35.0, C=10.0),
        init=dict(v=rng.uniform(-40, -30, n), Iin=np.where(rng.random(n) < 0.1, 20.0, 0.0)))},
        synapses=[dict(source="G", target="G", model="g : 1\nIgap_post = g*(v_pre - v_post) : 1 (summed)", i=gi,
                       j=gj, init=dict(g=rng.uniform(0, 0.05, len(gi)))),
                  dict(source="G", target="G",
                       model="w : 1\nE : 1\nIsyn_post = w*(E - v_post)/(1 + exp((Vth - v_pre)/Vw)) : 1 (summed)",
                       params=dict(Vth=-30.0, Vw=3.0), i=ci, j=cj,
                       init=dict(w=rng.uniform(0, 0.02, len(ci)), E=E))])


# ------------------------------------------------------------------ the fly brain

MN9 = 720575940660219265


def fly(seed=1, experiment="sugarR"):
    """Shiu et al.'s whole-brain model (equations, threshold, reset and constants as in their model.py), with the
    sugar neurons driven. Needs mayflower/data (bash mayflower/get_data.sh)."""
    import sys

    import pandas as pd
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "mayflower")
    data = os.path.join(root, "data", "Drosophila_brain_model")
    sys.path.insert(0, os.path.join(root, "src"))
    from experiments import EXPERIMENTS
    exc = [int(x) for x in EXPERIMENTS[experiment + "_v783"]["exc"]]

    comp = pd.read_csv(os.path.join(data, "Completeness_783.csv"), index_col=0)
    con = pd.read_parquet(os.path.join(data, "Connectivity_783.parquet"),
                          columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
    n = len(comp)
    index = {int(r): k for k, r in enumerate(comp.index)}
    driven = np.array([index[x] for x in exc], dtype=np.int32)
    rfc = np.full(n, 2.2)
    rfc[driven] = 0.0                      # the driven neurons have no refractory period in Shiu's model
    w_syn, f_poi = 0.275, 250
    eqs = """dv/dt = (v_0 - v + g)/(t_mbr*ms) : 1 (unless refractory)
             dg/dt = -g/(tau*ms) : 1 (unless refractory)
             rfc : 1"""
    return dict(duration=1000.0, groups={"G": dict(
        n=n, eqs=eqs, threshold="v > v_th", reset="v = v_rst; g = 0", refractory="rfc*ms", method="exact",
        params=dict(v_0=-52.0, v_rst=-52.0, v_th=-45.0, t_mbr=20.0, tau=5.0), init=dict(v=-52.0, g=0.0, rfc=rfc))},
        synapses=[dict(source="G", target="G", model="w : 1", on_pre="g += w", delay=1.8,
                       i=con["Presynaptic_Index"].to_numpy(), j=con["Postsynaptic_Index"].to_numpy(),
                       init=dict(w=con["Excitatory x Connectivity"].to_numpy() * w_syn))],
        drives=[dict(target="G", var="v", n=1, rate=150.0, weight=w_syn * f_poi, ids=driven)],
        watch=dict(group="G", neuron=index[MN9], name="MN9"))


def fly_every_neuron(seed=1):
    """The fly model with Myriad made to update all neurons at every step, as Brian2 does. It shows how much of the
    difference on this model comes from skipping neurons that cannot change."""
    spec = fly(seed)
    spec["groups"]["G"]["update"] = "dense"
    return spec


NETWORKS = dict(va=va, brunel=brunel, cuba10k=lambda s=1: cuba(10000, s), cuba100k=lambda s=1: cuba(100000, s),
                cobahh=cobahh, izhikevich=izhikevich, stdp=stdp, graded=graded, fly=fly,
                fly_every_neuron=fly_every_neuron)
