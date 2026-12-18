"""Speed of Saccade Atlas against Brian2's C++ standalone mode, one thread each.

For each network the same model, connectivity and initial state go to both simulators. Timing is the simulation
loop only (code generation, compilation and network construction are left out on both sides), with a spike
monitor recording every spike on both sides. Atlas and Brian2 runs alternate, so slow stretches of a shared
machine hit both. Brian2 is built once and its compiled program is started again for each repeat; Atlas builds
the network again for each repeat with a new seed, which also gives the run-to-run spread of the spike counts.

A speed ratio is reported only if the spike statistics agree: the Brian2 total spike count has to lie within
three standard deviations of the Atlas totals over the repeats (or equal them, where Atlas does not vary
between seeds because the network has no random element). If they disagree the row says so and gives no ratio.

    python3 benchmarks/bench_vs_brian2.py va brunel cuba10k --repeats 5 --label local
    python3 benchmarks/bench_vs_brian2.py fly --repeats 5 --shiu DIR --flyght-src DIR --label local

The fly brain needs the Shiu et al. data files (see benchmarks/fly_brain.py).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "src"), HERE]


def brian2_spikes(directory):
    f = glob.glob(os.path.join(directory, "results", "_dynamic_array_spikemonitor_i_*"))
    return int(os.path.getsize(f[0]) // 4) if f else None      # int32 neuron indices, one per spike


def agree(b2_total, atlas_totals):
    m = np.asarray(atlas_totals, float)
    mean, sd = m.mean(), (m.std(ddof=1) if len(m) > 1 else 0.0)
    if sd == 0:
        return bool(b2_total == mean), None
    z = (b2_total - mean) / (sd * np.sqrt(1 + 1 / len(m)))
    return bool(abs(z) <= 3), float(z)


def machine():
    cpu = ""
    try:
        cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    except Exception:
        pass
    import brian2
    gcc = subprocess.run(["gcc", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    return dict(cpu=cpu, cores=os.cpu_count(), platform=platform.platform(), gcc=gcc, brian2=brian2.__version__,
                python=platform.python_version(), numpy=np.__version__)


def run_synthetic(name, repeats, workdir, rebuild):
    import networks as nw
    import brian_side as bs
    d = nw.DATA[name](1)
    n_syn = int(sum(len(s["pre"]) for s in d["syn"]))
    directory = os.path.join(workdir, "b2_" + name)
    t0 = time.time()
    if rebuild or not os.path.exists(os.path.join(directory, "main")):
        if os.path.exists(directory):
            subprocess.run(["rm", "-rf", directory])
        bs.build(d, directory)
    build_s = time.time() - t0
    b2_times, atlas_times, atlas_spikes = [bs.last_time(directory)], [], []
    for r in range(repeats):
        net, mon = nw.build_atlas(d, seed=1000 + r)
        net.run(d["duration"])
        atlas_times.append(net.last_run_seconds)
        atlas_spikes.append(int(mon.count))
        del net, mon
        if r < repeats - 1:
            b2_times.append(bs.rerun(directory))
    return dict(name=name, neurons=d["n"], synapses=n_syn, duration_ms=d["duration"], dt_ms=d["dt"],
                b2_times=b2_times, atlas_times=atlas_times, b2_spikes=brian2_spikes(directory), atlas_spikes=atlas_spikes,
                b2_build_s=build_s)


def run_fly(repeats, workdir, shiu, flyght_src, exp, rebuild):
    import fly_brain as fb
    import brian_fly as bf
    directory = os.path.join(workdir, "b2_fly_" + exp)
    t0 = time.time()
    if rebuild or not os.path.exists(os.path.join(directory, "main")):
        if os.path.exists(directory):
            subprocess.run(["rm", "-rf", directory])
        bf.build(exp, shiu, flyght_src, directory)
        if not os.path.exists(os.path.join(directory, "main")):   # build() returns after compile + first run
            raise RuntimeError("Brian2 build left no program")
    build_s = time.time() - t0
    b2_times = [bf.loop_seconds(directory)]          # time of the run that just built it
    # a Brian2 run between every two Atlas trials, so both see the same machine load
    ids, counts, secs, atlas_build = fb.run_atlas(exp, repeats, shiu, flyght_src,
                                              after_trial=lambda t: b2_times.append(bf.rerun(directory)) if t < repeats - 1 else None)
    return dict(name="fly_" + exp, neurons=int(len(ids)), synapses=15091983, duration_ms=1000.0, dt_ms=0.1,
                b2_times=b2_times, atlas_times=[float(x) for x in secs], b2_spikes=brian2_spikes(directory),
                atlas_spikes=[int(x) for x in counts.sum(axis=1)], b2_build_s=build_s)


def summarize(r):
    ok, z = agree(r["b2_spikes"], r["atlas_spikes"])
    r["agree"], r["z"] = ok, z
    r["b2_median"], r["atlas_median"] = float(np.median(r["b2_times"])), float(np.median(r["atlas_times"]))
    r["ratio_median"] = r["b2_median"] / r["atlas_median"]
    r["ratio_best"] = min(r["b2_times"]) / min(r["atlas_times"])      # best of the repeats on each side
    return r


def table(rows):
    out = ["| network | neurons | synapses | Brian2 standalone (s) | Atlas (s) | speed-up (median) | speed-up (best of repeats) | spikes agree |",
           "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        rng = lambda t: f"{np.median(t):.3f} ({min(t):.3f} to {max(t):.3f})"
        sp = f"{r['ratio_median']:.2f}x | {r['ratio_best']:.2f}x" if r["agree"] else "not reported | not reported"
        z = "exact" if r["z"] is None and r["agree"] else (f"z = {r['z']:+.1f}" if r["z"] is not None else "no")
        out.append(f"| {r['name']} | {r['neurons']:,} | {r['synapses']:,} | {rng(r['b2_times'])} | {rng(r['atlas_times'])} | {sp} | {z} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("nets", nargs="+")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--workdir", default=os.path.join(ROOT, "benchmarks", "out"))
    ap.add_argument("--label", default="local")
    ap.add_argument("--rebuild", action="store_true")
    ap.add_argument("--shiu")
    ap.add_argument("--flyght-src")
    ap.add_argument("--fly-exp", default="sugarR")
    a = ap.parse_args()
    os.makedirs(a.workdir, exist_ok=True)
    resdir = os.path.join(ROOT, "results")
    os.makedirs(resdir, exist_ok=True)
    path = os.path.join(resdir, f"bench_{a.label}.json")
    if len(a.nets) > 1:
        # Brian2 keeps device state inside a process, so every network gets a process of its own
        for net in a.nets:
            cmd = [sys.executable, os.path.abspath(__file__), net, "--repeats", str(a.repeats), "--workdir", a.workdir,
                   "--label", a.label, "--fly-exp", a.fly_exp] + (["--rebuild"] if a.rebuild else [])
            if a.shiu:
                cmd += ["--shiu", a.shiu, "--flyght-src", a.flyght_src]
            subprocess.run(cmd, check=True)
        rows = list(json.load(open(path))["rows"].values())
        open(os.path.join(resdir, f"bench_{a.label}.md"), "w").write(table(rows) + "\n")
        print(table(rows))
        return
    saved = json.load(open(path)) if os.path.exists(path) else dict(machine=machine(), rows={})
    for net in a.nets:
        r = run_fly(a.repeats, a.workdir, a.shiu, a.flyght_src, a.fly_exp, a.rebuild) if net == "fly" \
            else run_synthetic(net, a.repeats, a.workdir, a.rebuild)
        r = summarize(r)
        saved["rows"][r["name"]] = r
        json.dump(saved, open(path, "w"), indent=1)
        print(f"{r['name']}: Brian2 {r['b2_median']:.3f} s, Atlas {r['atlas_median']:.3f} s, ratio {r['ratio_median']:.2f}, "
              f"spikes Brian2 {r['b2_spikes']} vs Atlas {r['atlas_spikes']}, agree={r['agree']} z={r['z']}", flush=True)
    rows = list(saved["rows"].values())
    open(os.path.join(resdir, f"bench_{a.label}.md"), "w").write(table(rows) + "\n")
    print(table(rows))


if __name__ == "__main__":
    main()
