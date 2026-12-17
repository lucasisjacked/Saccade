"""Cut subcircuits and check them against the whole brain.

For each experiment, grows the path-length limit L (src/circuits.py) from 3
until the readout neuron's rate on the subcircuit is within 10% of the
whole-brain fast-simulator rate (or within 2 standard errors, for low rates
where 10% is below trial noise), and records runs per minute for both.

The 10% target is a starting point, not a rule from a paper.

Writes results/subcircuits.csv and figures/subcircuits.png.
Usage: python3 src/subcircuit_check.py [EXP ...]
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
from sim_fast import load_network, run_trials, rates_from_spikes  # noqa: E402
from circuits import path_subcircuit, subnetwork  # noqa: E402

OUT = ROOT / "results"
N = 30
NAMES = {MN9: "MN9", ABN1: "aBN1"}


def hz_params(e):
    return {k: float(v[1]) for k, v in e.get("params", {}).items() if v[0] == "Hz"}


def main(names):
    nets = {}
    rows = []
    for name in names:
        e = EXPERIMENTS[name]
        ver = e["connectome"]
        if ver not in nets:
            nets[ver] = load_network(ver)
        net = nets[ver]
        seed = e.get("base_seed", 1000) + 11
        kw = dict(exc2_ids=e.get("exc2", []), params=hz_params(e))
        t0 = time.time()
        whole = rates_from_spikes(run_trials(net, e["exc"], n_trials=N, seed=seed, **kw), N)
        t_whole = (time.time() - t0) / N
        ro = e["readout"][0]
        r_whole, sd_whole = whole.rate_hz.get(ro, 0.0), whole.sd_hz.get(ro, 0.0)
        S = net.idx(e["exc"] + list(e.get("exc2", [])))
        O = net.idx(e["readout"])
        for L in range(3, 8):
            keep = path_subcircuit(net, S, O, L)
            sub = subnetwork(net, keep)
            t0 = time.time()
            sr = rates_from_spikes(run_trials(sub, e["exc"], n_trials=N, seed=seed + 1, **kw), N)
            t_sub = (time.time() - t0) / N
            r_sub, sd_sub = sr.rate_hz.get(ro, 0.0), sr.sd_hz.get(ro, 0.0)
            se = np.sqrt(sd_whole ** 2 / N + sd_sub ** 2 / N)
            rel = abs(r_sub - r_whole) / r_whole if r_whole > 0 else np.nan
            ok10 = bool(rel <= 0.10) if r_whole > 0 else bool(r_sub == 0)
            ok_se = bool(abs(r_sub - r_whole) <= 2 * se)
            shared = whole.index.intersection(sr.index)
            row = {"experiment": name, "readout": NAMES[ro], "max_hops": L, "n_neurons": len(keep),
                   "n_connections": int(sub.indices.size),
                   "readout_hz_whole": round(r_whole, 2), "readout_hz_sub": round(r_sub, 2),
                   "rel_error": round(rel, 3), "within_10pct": ok10, "within_2se": ok_se,
                   "runs_per_min_whole": round(60 / t_whole, 1), "runs_per_min_sub": round(60 / t_sub, 1),
                   "r_rates_shared_neurons": round(np.corrcoef(whole.rate_hz.reindex(shared), sr.rate_hz.reindex(shared))[0, 1], 3) if len(shared) > 2 else np.nan}
            rows.append(row)
            print(f"[subcircuit] {row}", flush=True)
            if ok10 or (ok_se and r_whole < 20):
                break
    df = pd.DataFrame(rows)
    prev = OUT / "subcircuits.csv"
    if prev.exists():
        old = pd.read_csv(prev)
        df = pd.concat([old[~old.experiment.isin(df.experiment)], df], ignore_index=True)
    df.to_csv(prev, index=False)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for name, d in df.groupby("experiment"):
        ax.plot(d.max_hops, 100 * d.readout_hz_sub / d.readout_hz_whole.replace(0, np.nan), marker="o", label=f"{name} ({d.readout.iloc[0]})")
    ax.axhspan(90, 110, color="0.9", zorder=0, label="±10% of whole brain")
    ax.axhline(100, color="0.6", lw=1)
    ax.set_xlabel("path-length limit L (synapses)"); ax.set_ylabel("readout rate, % of whole-brain run")
    ax.set_title("Subcircuit readout vs whole brain (fast simulator, 30 trials)", fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "subcircuits.png", dpi=140)


if __name__ == "__main__":
    main(sys.argv[1:] or ["sugarR_v783", "waterR_v783", "sugarR_bitter_v783"])
