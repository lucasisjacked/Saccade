"""Thin wrapper around Shiu et al.'s Brian2 model (data/Drosophila_brain_model/model.py).

What it adds to Shiu's run_exp:
- runs a chosen subset of trials, so a 30-trial experiment can be split into
  chunks that each finish in under 10 minutes;
- saves every chunk to results/brian2_spikes/<exp>/trials_<a>-<b>.parquet and skips
  chunks that already exist, so an interrupted run resumes where it stopped;
- builds the network once per chunk and resets it between trials (see run_chunk);
- seeds each trial (seed = base_seed + trial index) so runs are reproducible.
  Shiu's code does not set a seed; this changes which random Poisson inputs a
  trial gets, not the model.

The model itself (equations, parameters, weights) is Shiu's code, imported
unchanged. Shiu's code is MIT-licensed (third_party/LICENSE-Shiu at the repo root).

Usage
-----
python3 src/sim_brian.py EXP_NAME              # all missing trials of 0-29, 10 per chunk
python3 src/sim_brian.py EXP_NAME --trials 0-9
python3 src/sim_brian.py EXP_NAME --status
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SHIU = ROOT / "data" / "Drosophila_brain_model"
SPIKES = ROOT / "results" / "brian2_spikes"
sys.path.insert(0, str(SHIU))
sys.path.insert(0, str(ROOT / "src"))

CONNECTOMES = {
    "630": (SHIU / "2023_03_23_completeness_630_final.csv",
            SHIU / "2023_03_23_connectivity_630_final.parquet"),
    "783": (SHIU / "Completeness_783.csv", SHIU / "Connectivity_783.parquet"),
}


def parse_trials(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def chunk_path(exp_name: str, trials: list[int]) -> Path:
    return SPIKES / exp_name / f"trials_{min(trials):03d}-{max(trials):03d}.parquet"


def done_trials(exp_name: str) -> set[int]:
    d = SPIKES / exp_name
    done = set()
    for p in d.glob("trials_*.parquet"):
        a, b = p.stem.split("_")[1].split("-")
        done.update(range(int(a), int(b) + 1))
    return done


def run_chunk(exp_name: str, trials: list[int], n_proc: int = 1) -> Path:
    """Run `trials` of one experiment in this process and save them as one chunk.

    The network is built once with Shiu's create_model/poi/silence, stored, and
    restored to that initial state before every trial (Brian2 store/restore), so
    each trial starts from the same state a fresh build would. This avoids
    rebuilding the 15M-synapse network per trial. Two parallel workers ran out
    of memory on a 7.8 GB machine, so trials run serially; n_proc is kept
    only for the command line and must be 1.
    """
    from brian2 import Network, seed as b2seed
    from model import create_model, poi, silence, get_spk_trn, default_params
    from experiments import EXPERIMENTS, build_params

    if n_proc != 1:
        raise ValueError("run trials serially (n_proc=1); 2 workers exceed available memory")
    exp = EXPERIMENTS[exp_name]
    out = chunk_path(exp_name, trials)
    overlap = done_trials(exp_name) & set(trials)
    if overlap:
        print(f"[sim_brian] {exp_name}: trials {sorted(overlap)} already saved, skipping chunk")
        return out

    path_comp, path_con = CONNECTOMES[exp["connectome"]]
    comp = pd.read_csv(path_comp, index_col=0)
    flyid2i = {f: i for i, f in enumerate(comp.index)}
    i2flyid = {i: f for f, i in flyid2i.items()}
    missing = [n for n in exp["exc"] + exp.get("exc2", []) + exp.get("slnc", []) if n not in flyid2i]
    if missing:
        raise KeyError(f"{len(missing)} neuron IDs not in v{exp['connectome']}: {missing}")
    exc = [flyid2i[n] for n in exp["exc"]]
    exc2 = [flyid2i[n] for n in exp.get("exc2", [])]
    slnc = [flyid2i[n] for n in exp.get("slnc", [])]
    params = build_params(default_params, exp.get("params", {}))
    base_seed = exp.get("base_seed", 1000)

    print(f"[sim_brian] {exp_name}: v{exp['connectome']}, {len(exc)} excited"
          f"{f', {len(exc2)} excited (rate 2)' if exc2 else ''}"
          f"{f', {len(slnc)} silenced' if slnc else ''}, trials {trials[0]}-{trials[-1]}", flush=True)
    t0 = time.time()
    # same steps as Shiu's run_trial, but built once
    neu, syn, spk_mon = create_model(path_comp, path_con, params)
    poi_inp, neu = poi(neu, exc, exc2, params)
    syn = silence(slnc, syn)
    net = Network(neu, syn, spk_mon, *poi_inp)
    net.store("init")
    t_build = time.time() - t0

    res = []
    for t in trials:
        net.restore("init")
        b2seed(base_seed + t)
        net.run(duration=params["t_run"])
        res.append(get_spk_trn(spk_mon))
    wall = time.time() - t0

    rows_t, rows_trial, rows_id = [], [], []
    for t, spk in zip(trials, res):
        for i, times in spk.items():
            rows_id.extend([i2flyid[i]] * len(times))
            rows_trial.extend([t] * len(times))
            rows_t.extend(float(x) for x in times)
    df = pd.DataFrame({"t": rows_t, "trial": rows_trial, "flywire_id": rows_id})
    df["exp_name"] = exp_name
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, compression="brotli", index=False)
    print(f"[sim_brian] saved {out.relative_to(ROOT)}: {len(df):,} spikes, build {t_build:.0f} s, "
          f"total {wall:.0f} s ({(wall - t_build) / len(trials):.1f} s per trial)", flush=True)
    return out


def run_all(exp_name: str, n_trials: int = 30, chunk: int = 10) -> None:
    """Run any missing trials of an experiment in chunks of `chunk` trials."""
    done = done_trials(exp_name)
    todo = [t for t in range(n_trials) if t not in done]
    i = 0
    while i < len(todo):
        # chunks are runs of consecutive missing trials, at most `chunk` long
        block = [todo[i]]
        while i + 1 < len(todo) and todo[i + 1] == block[-1] + 1 and len(block) < chunk:
            i += 1
            block.append(todo[i])
        run_chunk(exp_name, block)
        i += 1


def load_spikes(exp_name: str) -> pd.DataFrame:
    files = sorted((SPIKES / exp_name).glob("trials_*.parquet"))
    if not files:
        raise FileNotFoundError(f"no spike chunks for {exp_name}")
    return pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)


def rates(exp_name: str, n_trials: int | None = None, t_run: float = 1.0) -> pd.DataFrame:
    """Mean and SD of firing rate (Hz) per neuron across saved trials."""
    df = load_spikes(exp_name)
    trials = sorted(df["trial"].unique()) if n_trials is None else list(range(n_trials))
    df = df[df["trial"].isin(trials)]
    counts = df.groupby(["flywire_id", "trial"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=trials, fill_value=0) / t_run
    return pd.DataFrame({"rate_hz": counts.mean(axis=1), "sd_hz": counts.std(axis=1, ddof=1),
                         "n_trials": len(trials)})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_name")
    ap.add_argument("--trials", default=None, help="e.g. 0-9; default: all missing of 0-29")
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--n-proc", type=int, default=1)
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    if a.status:
        d = sorted(done_trials(a.exp_name))
        print(f"{a.exp_name}: {len(d)} trials saved {d}")
        return
    if a.trials is None:
        run_all(a.exp_name, 30, a.chunk)
    else:
        run_chunk(a.exp_name, parse_trials(a.trials), a.n_proc)


if __name__ == "__main__":
    main()
