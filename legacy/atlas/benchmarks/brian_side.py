"""Build a benchmark network in Brian2's C++ standalone mode and run it.

The time reported is the one Brian2 itself writes after the time loop (results/last_run_info.txt). It covers
the simulation loop including the spike monitor, and leaves out code generation, compilation and network
construction, which is also what the Saccade timing covers.
"""
from __future__ import annotations

import os
import subprocess

import numpy as np


def equations(kind, unless):
    fl = lambda name: " (unless refractory)" if name in unless else ""
    if kind == "delta":
        return f"dv/dt = (v_rest - v)/tau_m : volt{fl('v')}"
    if kind == "cuba":
        return (f"dv/dt = (v_rest - v + ge + gi)/tau_m : volt{fl('v')}\n"
                f"dge/dt = -ge/tau_e : volt{fl('ge')}\ndgi/dt = -gi/tau_i : volt{fl('gi')}")
    return (f"dv/dt = (v_rest + ge*(E_e - v) + gi*(E_i - v) - v)/tau_m : volt{fl('v')}\n"
            f"dge/dt = -ge/tau_e : 1{fl('ge')}\ndgi/dt = -gi/tau_i : 1{fl('gi')}")


def build(d, directory, float32=False, seed=None):
    import brian2 as b2
    from brian2 import ms, mV, Hz
    b2.start_scope()
    if seed is not None:
        b2.seed(seed)
    if float32:
        b2.prefs.core.default_float_dtype = np.float32
    b2.set_device("cpp_standalone", directory=directory, build_on_run=False)
    b2.defaultclock.dt = d["dt"] * ms
    P = d["params"]
    kind = d["kind"]
    ns = dict(v_rest=P["v_rest"] * mV, tau_m=P["tau_m"] * ms)
    if kind != "delta":
        ns.update(tau_e=P["tau_e"] * ms, tau_i=P["tau_i"] * ms)
    if kind == "coba":
        ns.update(E_e=P["E_e"] * mV, E_i=P["E_i"] * mV)
    method = d["method"] or "exact"
    G = b2.NeuronGroup(d["n"], equations(kind, d["unless"]), threshold=f"v > {P['v_th']}*mV",
                       reset=f"v = {P['v_reset']}*mV", refractory=P["t_ref"] * ms, method=method, namespace=ns)
    G.v = d["v0"] * mV
    if kind == "coba":
        G.ge = d["ge0"]; G.gi = d["gi0"]
    elif kind == "cuba":
        G.ge = d["ge0"] * mV; G.gi = d["gi0"] * mV
    objs = [G]
    for s in d["syn"]:
        dimless = kind == "coba" and s["port"] != "v"
        unit = 1 if dimless else mV
        S = b2.Synapses(G, G, "w : " + ("1" if dimless else "volt"), on_pre=f"{s['port']} += w")
        S.connect(i=s["pre"], j=s["post"])
        S.w = np.broadcast_to(np.asarray(s["weight"], dtype=float), (len(s["pre"]),)) * unit
        S.delay = np.broadcast_to(np.asarray(s["delay"], dtype=float), (len(s["pre"]),)) * ms
        objs.append(S)
    for dr in d["drives"]:
        unit = 1 if (kind == "coba" and dr["port"] != "v") else mV
        objs.append(b2.PoissonInput(G, dr["port"], dr["n_inputs"], dr["rate"] * Hz, weight=dr["weight"] * unit))
    M = b2.SpikeMonitor(G)
    objs.append(M)
    net = b2.Network(*objs)
    net.run(d["duration"] * ms)
    b2.device.build(directory=directory, compile=True, run=True, debug=False)
    return M


def rerun(directory):
    """Run the compiled binary again and return its own timing of the time loop, in seconds."""
    subprocess.run(["./main"], cwd=directory, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with open(os.path.join(directory, "results", "last_run_info.txt")) as f:
        return float(f.read().split()[0])


def last_time(directory):
    with open(os.path.join(directory, "results", "last_run_info.txt")) as f:
        return float(f.read().split()[0])
