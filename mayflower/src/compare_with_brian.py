"""Check the fast simulator (src/sim_fast.py) against Brian2 (src/sim_brian.py).

For each experiment with all 30 Brian2 trials saved, runs 30 trials of
the fast simulator (different random seeds, so agreement is in the mean, not
spike by spike) and compares firing rates. Targets set beforehand: Pearson r
>= 0.95 across neurons active in either run, and the same top 20 neurons.
Also reports the share of neurons whose rates agree within 2 standard errors.

Writes results/fast_vs_brian.csv, figures/fast_vs_brian_<exp>.png and
results/rates_fast_<exp>.parquet.

Usage: python3 src/compare_with_brian.py [EXP ...]   (default: every complete v783 experiment)
"""
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from experiments import EXPERIMENTS, MN9, ABN1  # noqa: E402
from sim_brian import rates, done_trials  # noqa: E402
from sim_fast import load_network, run_trials, rates_from_spikes  # noqa: E402

OUT = ROOT / "results"
FIG = ROOT / "figures"
N = 30


def hz_params(exp):
    return {k: float(v[1]) for k, v in exp.get("params", {}).items() if v[0] == "Hz"}


def main(names):
    OUT.mkdir(parents=True, exist_ok=True)
    nets = {}
    rows, joined = [], {}
    for name in names:
        e = EXPERIMENTS[name]
        if len(done_trials(name)) < N:
            print(f"[compare] {name}: Brian2 run incomplete, skipping")
            continue
        ver = e["connectome"]
        if ver not in nets:
            nets[ver] = load_network(ver)
        t0 = time.time()
        sp = run_trials(nets[ver], e["exc"], n_trials=N, seed=e.get("base_seed", 1000) + 7,
                        exc2_ids=e.get("exc2", []), params=hz_params(e))
        wall = time.time() - t0
        fast = rates_from_spikes(sp, N)
        fast.to_parquet(OUT / f"rates_fast_{name}.parquet")
        br = rates(name, n_trials=N)
        j = br.join(fast, lsuffix="_brian", rsuffix="_fast", how="outer").fillna(0)
        act = j[(j.rate_hz_brian > 0) | (j.rate_hz_fast > 0)]
        se = np.sqrt(act.sd_hz_brian ** 2 / N + act.sd_hz_fast ** 2 / N)
        diff = (act.rate_hz_fast - act.rate_hz_brian).abs()
        within = ((diff <= 2 * se) | (diff == 0)).mean()
        top_b, top_f = set(j.rate_hz_brian.nlargest(20).index), set(j.rate_hz_fast.nlargest(20).index)
        stim = set(e["exc"]) | set(e.get("exc2", []))
        ns = j.drop(index=[i for i in stim if i in j.index])
        top_bn, top_fn = set(ns.rate_hz_brian.nlargest(20).index), set(ns.rate_hz_fast.nlargest(20).index)
        ro = e.get("readout", [MN9])[0]
        r = {
            "experiment": name, "n_active_either": len(act),
            "pearson_r": round(np.corrcoef(act.rate_hz_brian, act.rate_hz_fast)[0, 1], 4),
            "top20_overlap": len(top_b & top_f), "top20_unstimulated_overlap": len(top_bn & top_fn),
            "frac_within_2se": round(float(within), 3),
            "spikes_per_trial_brian": round(j.rate_hz_brian.sum(), 0), "spikes_per_trial_fast": round(j.rate_hz_fast.sum(), 0),
            "readout": {MN9: "MN9", ABN1: "aBN1"}.get(ro, str(ro)),
            "readout_hz_brian": round(j.rate_hz_brian.get(ro, 0.0), 1), "readout_hz_fast": round(j.rate_hz_fast.get(ro, 0.0), 1),
            "fast_seconds_per_trial": round(wall / N, 2),
            "passes": bool(np.corrcoef(act.rate_hz_brian, act.rate_hz_fast)[0, 1] >= 0.95 and len(top_bn & top_fn) >= 19),
        }
        rows.append(r)
        joined[name] = (j, r)
        print(f"[compare] {r}", flush=True)
    df = pd.DataFrame(rows)
    prev = OUT / "fast_vs_brian.csv"
    if prev.exists():
        old = pd.read_csv(prev)
        df = pd.concat([old[~old.experiment.isin(df.experiment)], df], ignore_index=True)
    df.to_csv(prev, index=False)

    # figure: one scatter per experiment in this run
    if joined:
        k = len(joined)
        fig, axes = plt.subplots(1, k, figsize=(4.4 * k, 4.4), squeeze=False)
        for ax, (name, (j, r)) in zip(axes[0], joined.items()):
            lim = max(j.rate_hz_brian.max(), j.rate_hz_fast.max()) * 1.05
            ax.plot([0, lim], [0, lim], color="0.75", lw=1, zorder=0)
            ax.scatter(j.rate_hz_brian, j.rate_hz_fast, s=8, color="#3b6ea8", alpha=0.7)
            ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect("equal")
            ax.set_xlabel("Brian2 (Hz)"); ax.set_ylabel("fast simulator (Hz)")
            ax.set_title(f"{name}\nr = {r['pearson_r']:.4f}, top-20 (unstim.) {r['top20_unstimulated_overlap']}/20, "
                         f"{100 * r['frac_within_2se']:.0f}% within 2 SE", fontsize=8.5)
        fig.suptitle("Fast simulator vs Brian2, 30 trials each, v783", fontsize=10.5)
        fig.tight_layout()
        fig.savefig(FIG / f"fast_vs_brian_{'_'.join(joined)}.png", dpi=140)


if __name__ == "__main__":
    names = sys.argv[1:] or [k for k in EXPERIMENTS if k.endswith("_v783")]
    main(names)
