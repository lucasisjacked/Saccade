"""Shiu et al. (2024) fly brain model in Brian2's C++ standalone mode, for timing against Saccade Mark II.

The equations, threshold, reset, refractory rule, delay and weights are the ones in Shiu et al.'s model.py
(https://github.com/philshiu/Drosophila_brain_model, MIT licence), only built for the standalone device.
The time reported is the one Brian2 writes after the time loop (results/last_run_info.txt), which leaves out
code generation, compilation and network construction.

    python3 benchmarks/brian_fly.py build sugarR --shiu DIR --flyght-src DIR --dir BUILD --out OUT
    python3 benchmarks/brian_fly.py rerun --dir BUILD --repeats 3
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def build(exp_name, shiu_dir, flyght_src, directory, seed=7000):
    import brian2 as b2
    from brian2 import ms, mV, Hz
    sys.path.insert(0, shiu_dir)
    from model import default_params
    from fly_brain import load_experiment

    exc, exc2, r2 = load_experiment(exp_name, flyght_src)
    comp = pd.read_csv(os.path.join(shiu_dir, "Completeness_783.csv"), index_col=0)
    con = pd.read_parquet(os.path.join(shiu_dir, "Connectivity_783.parquet"),
                          columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
    index = {int(r): i for i, r in enumerate(comp.index)}
    p = dict(default_params)

    b2.start_scope()
    b2.set_device("cpp_standalone", directory=directory, build_on_run=False)
    b2.seed(seed)
    neu = b2.NeuronGroup(len(comp), p["eqs"], method="linear", threshold=p["eq_th"], reset=p["eq_rst"],
                         refractory="rfc", name="default_neurons", namespace=p)
    neu.v = p["v_0"]
    neu.g = 0
    rfc = np.full(len(comp), float(p["t_rfc"] / ms))
    i1 = [index[int(x)] for x in exc]
    i2 = [index[int(x)] for x in exc2]
    rfc[i1] = 0.0
    rfc[i2] = 0.0
    neu.rfc = rfc * ms
    syn = b2.Synapses(neu, neu, "w : volt", on_pre="g += w", delay=p["t_dly"], name="default_synapses")
    syn.connect(i=con["Presynaptic_Index"].values, j=con["Postsynaptic_Index"].values)
    syn.w = con["Excitatory x Connectivity"].values * p["w_syn"]
    mon = b2.SpikeMonitor(neu)
    pois = [b2.PoissonInput(neu[i], "v", 1, p["r_poi"], weight=p["w_syn"] * p["f_poi"]) for i in i1]
    pois += [b2.PoissonInput(neu[i], "v", 1, r2 * Hz, weight=p["w_syn"] * p["f_poi"]) for i in i2 if r2 > 0]
    net = b2.Network(neu, syn, mon, *pois)
    t0 = time.time()
    net.run(p["t_run"])
    b2.device.build(directory=directory, compile=True, run=True, debug=False)
    return np.bincount(np.asarray(mon.i), minlength=len(comp)), comp.index.to_numpy().astype(np.int64), time.time() - t0


def loop_seconds(directory):
    with open(os.path.join(directory, "results", "last_run_info.txt")) as f:
        return float(f.read().split()[0])


def rerun(directory):
    subprocess.run(["./main"], cwd=directory, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return loop_seconds(directory)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("exp")
    b.add_argument("--shiu", required=True)
    b.add_argument("--flyght-src", required=True)
    b.add_argument("--dir", required=True)
    b.add_argument("--out", required=True)
    r = sub.add_parser("rerun")
    r.add_argument("--dir", required=True)
    r.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args()
    if a.cmd == "build":
        counts, ids, wall = build(a.exp, a.shiu, a.flyght_src, a.dir)
        os.makedirs(a.out, exist_ok=True)
        np.savez_compressed(os.path.join(a.out, f"brian2standalone_{a.exp}.npz"), root_ids=ids, counts=counts[None, :],
                            secs=np.array([loop_seconds(a.dir)]), build=wall)
        print(f"brian2 standalone {a.exp}: loop {loop_seconds(a.dir):.3f} s, {counts.sum()} spikes, build+run wall {wall:.0f} s")
    else:
        t = [rerun(a.dir) for _ in range(a.repeats)]
        print("loop seconds:", " ".join(f"{x:.3f}" for x in t), f"median {np.median(t):.3f}")


if __name__ == "__main__":
    main()
