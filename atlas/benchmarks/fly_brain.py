"""Shiu et al. (2024) whole-brain fly model, run through the general Saccade Atlas interface.

This checks that the general simulator reproduces the published model. Three simulators can be run on
the same experiment and compared:

    atlas      Saccade Atlas (this package), built only from the public API (population, connect, add_drive)
    mayflower  Saccade Mayflower, the model-specific simulator (mayflower/src/sim_fast.py)
    brian2     Shiu et al.'s own model.py, run by Brian2

The data files (Connectivity_783.parquet, Completeness_783.csv, model.py) come from
https://github.com/philshiu/Drosophila_brain_model (MIT licence) and are not copied into this repository.

    python3 benchmarks/fly_brain.py run atlas sugarR --trials 30 --shiu DIR --flyght-src DIR --out OUT
    python3 benchmarks/fly_brain.py compare sugarR --a atlas --b mayflower --out OUT

run `bash ../mayflower/get_data.sh` first; then DIR for --shiu is ../mayflower/data/Drosophila_brain_model and DIR for
--flyght-src is ../mayflower/src (the folder holding sim_fast.py and experiments.py).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

W_SYN = 0.275     # mV per synapse
F_POI = 250.0
T_REF = 2.2
MN9 = 720575940660219265
ABN1 = 720575940630907434
READOUT = {"sugarR": MN9, "waterR": MN9, "sugarR_bitter": MN9, "sugarR_ir94e": MN9,
           "JON_all": ABN1, "JON_CE": ABN1, "JON_F": ABN1}


def load_experiment(name, flyght_src):
    """Neuron sets (v783 root IDs) from the In-Flyght experiment table."""
    sys.path.insert(0, flyght_src)
    from experiments import EXPERIMENTS
    e = EXPERIMENTS[name + "_v783"]
    return list(e["exc"]), list(e.get("exc2", [])), float(e.get("params", {}).get("r_poi2", ("Hz", 0))[1])


def load_shiu(shiu_dir):
    comp = pd.read_csv(os.path.join(shiu_dir, "Completeness_783.csv"), index_col=0)
    con = pd.read_parquet(os.path.join(shiu_dir, "Connectivity_783.parquet"),
                          columns=["Presynaptic_Index", "Postsynaptic_Index", "Excitatory x Connectivity"])
    return comp.index.to_numpy().astype(np.int64), con


def run_atlas(name, trials, shiu_dir, flyght_src, seed0=7000, after_trial=None):
    import saccade_atlas as sc
    root_ids, con = load_shiu(shiu_dir)
    exc, exc2, r2 = load_experiment(name, flyght_src)
    index = {int(r): i for i, r in enumerate(root_ids)}
    i1 = np.array([index[int(x)] for x in exc], dtype=np.int32)
    i2 = np.array([index[int(x)] for x in exc2], dtype=np.int32)
    n = len(root_ids)
    t_ref = np.full(n, T_REF)
    t_ref[i1] = 0.0
    t_ref[i2] = 0.0                      # Poisson targets have no refractory period in Shiu's model
    t0 = time.time()
    net = sc.Network(dt=0.1, seed=seed0)
    pop = net.add_population(n, "lif_cuba", v_rest=-52.0, v_reset=-52.0, v_th=-45.0, tau_m=20.0, tau_e=5.0,
                             t_ref=t_ref, unless_refractory=("v", "ge"), reset_syn=True, update="auto")
    net.connect(pop, pop, con["Presynaptic_Index"].to_numpy(), con["Postsynaptic_Index"].to_numpy(),
                con["Excitatory x Connectivity"].to_numpy().astype(np.float64) * W_SYN, delay=1.8, port="ge")
    if len(i1):
        net.add_drive(pop, i1, 150.0, W_SYN * F_POI, port="v")
    if len(i2) and r2 > 0:
        net.add_drive(pop, i2, r2, W_SYN * F_POI, port="v")
    mon = net.monitor_spikes(pop)
    build = time.time() - t0
    counts = np.zeros((trials, n), dtype=np.int32)
    secs = []
    for t in range(trials):
        net.reset(seed0 + t)
        secs.append(net.run(1000.0))
        counts[t] = np.bincount(mon.i, minlength=n)
        if after_trial is not None:
            after_trial(t)
    return root_ids, counts, np.array(secs), build


def run_mayflower(name, trials, shiu_dir, flyght_src, seed0=7000):
    sys.path.insert(0, flyght_src)
    from sim_fast import load_network, run_trials
    exc, exc2, r2 = load_experiment(name, flyght_src)
    net = load_network("783")
    params = {"r_poi2": r2} if r2 else None
    counts = np.zeros((trials, net.n), dtype=np.int32)
    secs = []
    for t in range(trials):
        t0 = time.time()
        sp = run_trials(net, exc, n_trials=1, seed=seed0 + t, exc2_ids=exc2, params=params)
        secs.append(time.time() - t0)
        idx = net.idx(sp["flywire_id"].to_numpy()) if len(sp) else np.empty(0, dtype=np.int64)
        counts[t] = np.bincount(idx, minlength=net.n)
    return net.root_ids, counts, np.array(secs), 0.0


def run_brian2(name, trials, shiu_dir, flyght_src, seed0=7000):
    sys.path.insert(0, shiu_dir)
    sys.path.insert(0, flyght_src)
    from brian2 import Network, seed as b2seed, ms, Hz
    from model import create_model, poi, default_params
    exc, exc2, r2 = load_experiment(name, flyght_src)
    params = dict(default_params)
    if r2:
        params["r_poi2"] = r2 * Hz
    comp = pd.read_csv(os.path.join(shiu_dir, "Completeness_783.csv"), index_col=0)
    index = {int(r): i for i, r in enumerate(comp.index)}
    t0 = time.time()
    neu, syn, mon = create_model(os.path.join(shiu_dir, "Completeness_783.csv"),
                                 os.path.join(shiu_dir, "Connectivity_783.parquet"), params)
    pois, neu = poi(neu, [index[int(x)] for x in exc], [index[int(x)] for x in exc2], params)
    net = Network(neu, syn, mon, *pois)
    net.store("init")
    build = time.time() - t0
    n = len(comp)
    counts = np.zeros((trials, n), dtype=np.int32)
    secs = []
    for t in range(trials):
        net.restore("init")
        b2seed(seed0 + t)
        t1 = time.time()
        net.run(1000 * ms)
        secs.append(time.time() - t1)
        counts[t] = np.bincount(np.asarray(mon.i), minlength=n)
    return comp.index.to_numpy().astype(np.int64), counts, np.array(secs), build


RUNNERS = {"atlas": run_atlas, "mayflower": run_mayflower, "brian2": run_brian2}


def summarize(root_ids, counts, name):
    rate = counts.mean(axis=0)            # Hz, because trials last 1 s
    sd = counts.std(axis=0, ddof=1) if counts.shape[0] > 1 else np.zeros(counts.shape[1])
    ro = int(np.flatnonzero(root_ids == READOUT[name])[0])
    return dict(rate=rate, sd=sd, readout=rate[ro], total=counts.sum(axis=1).mean(), active=(counts.sum(axis=0) > 0).sum())


def compare(a, b, exc_ids, name):
    ra, rb = a["rate"], b["rate"]
    act = (ra > 0) | (rb > 0)
    r = np.corrcoef(ra[act], rb[act])[0, 1]
    mask = np.ones_like(ra, dtype=bool)
    mask[exc_ids] = False
    top = lambda x: set(np.argsort(-np.where(mask, x, -1))[:20])
    overlap = len(top(ra) & top(rb))
    return dict(r=r, top20=overlap, active_either=int(act.sum()))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("sim", choices=list(RUNNERS))
    r.add_argument("exp")
    r.add_argument("--trials", type=int, default=30)
    r.add_argument("--shiu", required=True)
    r.add_argument("--flyght-src", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--seed0", type=int, default=7000)
    c = sub.add_parser("compare")
    c.add_argument("exp")
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--flyght-src", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.cmd == "run":
        root_ids, counts, secs, build = RUNNERS[args.sim](args.exp, args.trials, args.shiu, args.flyght_src, args.seed0)
        np.savez_compressed(os.path.join(args.out, f"{args.sim}_{args.exp}.npz"), root_ids=root_ids, counts=counts, secs=secs, build=build)
        s = summarize(root_ids, counts, args.exp)
        print(f"{args.sim} {args.exp}: {args.trials} trials, {secs.mean():.3f} s per trial (median {np.median(secs):.3f}), "
              f"build {build:.1f} s, readout {s['readout']:.1f} Hz, {s['total']:.0f} spikes/trial, {s['active']} neurons active")
    else:
        A = np.load(os.path.join(args.out, f"{args.a}_{args.exp}.npz"))
        B = np.load(os.path.join(args.out, f"{args.b}_{args.exp}.npz"))
        assert np.array_equal(A["root_ids"], B["root_ids"])
        exc, exc2, _ = load_experiment(args.exp, args.flyght_src)
        index = {int(x): i for i, x in enumerate(A["root_ids"])}
        exc_idx = [index[int(x)] for x in exc + exc2]
        sa, sb = summarize(A["root_ids"], A["counts"], args.exp), summarize(B["root_ids"], B["counts"], args.exp)
        cmp = compare(sa, sb, exc_idx, args.exp)
        # neurons whose mean rates differ by more than two standard errors
        se = np.sqrt(sa["sd"] ** 2 / len(A["counts"]) + sb["sd"] ** 2 / len(B["counts"]))
        act = (sa["rate"] > 0) | (sb["rate"] > 0)
        within = np.mean(np.abs(sa["rate"] - sb["rate"])[act] <= 2 * se[act] + 1e-9)
        print(f"{args.exp}: {args.a} vs {args.b}: Pearson r {cmp['r']:.5f}, top-20 overlap {cmp['top20']}/20, "
              f"{100 * within:.0f}% of {cmp['active_either']} active neurons within 2 SE; "
              f"readout {sa['readout']:.2f} vs {sb['readout']:.2f} Hz; spikes/trial {sa['total']:.0f} vs {sb['total']:.0f}")


if __name__ == "__main__":
    main()
