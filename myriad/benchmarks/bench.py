"""Speed of Saccade Myriad against Brian2's C++ standalone mode, one thread each.

Both simulators get the same equation strings, connections, initial values and compiler optimisation flags, and
both record every spike. The time compared is the simulation loop only: Brian2's own figure from
results/last_run_info.txt, and the time spent inside myr_run for Myriad. Building (code generation, compiling and
setting up the network) is reported separately. Brian2 and Myriad runs alternate so that a slow stretch of a
shared machine hits both.

A speed ratio is given only if the two produce the same activity. Networks with random input: the Brian2 spike
total has to lie within three standard deviations of the Myriad totals over the repeats. Networks without: within
2 percent (the two round differently, and these networks amplify rounding).

    python3 benchmarks/bench.py va brunel cuba10k --repeats 5 --label local
    python3 benchmarks/bench.py fly --repeats 5 --label local      (needs mayflower/data)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, "src"), HERE]

from networks import NETWORKS                                              # noqa: E402


# ------------------------------------------------------------------ Brian2, C++ standalone

def brian_build(spec, directory, dt):
    """Generate, compile and run once. Returns the wall time of all that."""
    import brian2 as b2
    t0 = time.time()
    b2.set_device("cpp_standalone", directory=directory, build_on_run=False)
    b2.defaultclock.dt = dt * b2.ms
    ns = dict(ms=b2.ms)
    groups, objs = {}, []
    for name, g in spec["groups"].items():
        if g.get("kind") == "poisson":
            groups[name] = b2.PoissonGroup(g["n"], g["rate"] * b2.Hz, name=name)
        else:
            kw = dict(method=g["method"], namespace={**ns, **g.get("params", {})}, name=name)
            for key in ("threshold", "reset"):
                if g.get(key):
                    kw[key] = g[key]
            r = g.get("refractory")
            if r is not None:
                kw["refractory"] = r if isinstance(r, str) else r * b2.ms
            G = b2.NeuronGroup(g["n"], g["eqs"], **kw)
            for var, val in g.get("init", {}).items():
                setattr(G, var, val)
            groups[name] = G
        objs.append(groups[name])
    for k, s in enumerate(spec.get("synapses", [])):
        delay = s.get("delay")
        kw = dict(model=s.get("model", ""), namespace={**ns, **s.get("params", {})}, name=f"syn{k:03d}")
        if s.get("on_pre"):
            kw["on_pre"] = s["on_pre"]
        if s.get("on_post"):
            kw["on_post"] = s["on_post"]
        if delay is not None and np.ndim(delay) == 0:
            kw["delay"] = delay * b2.ms              # one shared delay is Brian2's faster form
        S = b2.Synapses(groups[s["source"]], groups[s["target"]], **kw)
        S.connect(i=s["i"], j=s["j"])
        if delay is not None and np.ndim(delay):
            S.delay = delay * b2.ms
        for var, val in s.get("init", {}).items():
            setattr(S, var, val)
        objs.append(S)
    for d in spec.get("drives", []):
        G = groups[d["target"]]
        if "ids" in d:                              # one input object per neuron, as Shiu et al. write it
            objs += [b2.PoissonInput(G[int(i):int(i) + 1], d["var"], d["n"], d["rate"] * b2.Hz, weight=d["weight"])
                     for i in d["ids"]]
        else:
            objs.append(b2.PoissonInput(G, d["var"], d["n"], d["rate"] * b2.Hz, weight=d["weight"]))
    for name, g in spec["groups"].items():
        if g.get("threshold"):
            objs.append(b2.SpikeMonitor(groups[name], name="mon_" + name))
    net = b2.Network(*objs)
    net.run(spec["duration"] * b2.ms)
    b2.device.build(directory=directory, compile=True, run=True, debug=False)
    return time.time() - t0


def brian_result(directory, spec):
    with open(os.path.join(directory, "results", "last_run_info.txt")) as f:
        seconds = float(f.read().split()[0])
    total, watched = 0, None
    for name, g in spec["groups"].items():
        if not g.get("threshold"):
            continue
        path = glob.glob(os.path.join(directory, "results", f"_dynamic_array_mon_{name}_i_*"))[0]
        ids = np.fromfile(path, dtype=np.int32)
        total += len(ids)
        w = spec.get("watch")
        if w and w["group"] == name:
            watched = int(np.sum(ids == w["neuron"]))
    return seconds, total, watched


def brian_final(directory, spec):
    """Values of the checked variable at the end of the last run."""
    group, var = spec["check"]
    path = glob.glob(os.path.join(directory, "results", f"_array_{group}_{var}_*"))[0]
    return np.fromfile(path, dtype=np.float64)


def brian_rerun(directory, spec):
    subprocess.run(["./main"], cwd=directory, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return brian_result(directory, spec)


# ------------------------------------------------------------------ Myriad

def myriad_run(spec, dt, seed):
    """Build the network and run it. Returns (loop seconds, build seconds, spikes, watched neuron's spikes,
    checked values at the end)."""
    import saccade_myriad as sm
    t0 = time.time()
    net = sm.Network(dt=dt, seed=seed)
    groups, monitors = {}, {}
    for name, g in spec["groups"].items():
        if g.get("kind") == "poisson":
            groups[name] = net.poisson_group(g["n"], g["rate"], name=name)
        else:
            G = net.neurons(g["n"], g["eqs"], threshold=g.get("threshold"), reset=g.get("reset"),
                            refractory=g.get("refractory"), method=g["method"],
                            params={"ms": 1.0, **g.get("params", {})}, name=name, update=g.get("update", "auto"))
            for var, val in g.get("init", {}).items():
                setattr(G, var, val)
            groups[name] = G
    for s in spec.get("synapses", []):
        S = net.synapses(groups[s["source"]], groups[s["target"]], s.get("model", ""), on_pre=s.get("on_pre"),
                         on_post=s.get("on_post"), delay=s.get("delay", 0.0),
                         params={"ms": 1.0, **s.get("params", {})})
        S.connect(s["i"], s["j"])
        for var, val in s.get("init", {}).items():
            setattr(S, var, val)
    for d in spec.get("drives", []):
        net.poisson_input(groups[d["target"]], d["var"], rate=d["rate"], weight=d["weight"], n=d["n"],
                          ids=d.get("ids"))
    for name, g in spec["groups"].items():
        if g.get("threshold"):
            monitors[name] = net.record_spikes(groups[name])
    net.run(spec["duration"])
    loop = net.last_run_seconds
    total = sum(m.count for m in monitors.values())
    build = time.time() - t0 - loop
    w = spec.get("watch")
    watched = int(np.sum(monitors[w["group"]].i == w["neuron"])) if w else None
    final = groups[spec["check"][0]][spec["check"][1]].copy() if "check" in spec else None
    net.close()
    return loop, build, total, watched, final


# ------------------------------------------------------------------ one network

def machine():
    cpu = ""
    try:
        cpu = [x.split(":", 1)[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name")][0]
    except (OSError, IndexError):
        pass
    import brian2
    gcc = subprocess.run(["gcc", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    return dict(cpu=cpu, cores=os.cpu_count(), platform=platform.platform(), gcc=gcc, brian2=brian2.__version__,
                python=platform.python_version(), numpy=np.__version__)


def measure(name, repeats, workdir, dt=0.1):
    spec = NETWORKS[name]()
    directory = os.path.join(workdir, "b2_" + name)
    shutil.rmtree(directory, ignore_errors=True)
    os.environ["SACCADE_CACHE"] = tempfile.mkdtemp(prefix="myr_cache_")      # so the first build really compiles

    b_times, b_totals, b_watch, m_times, m_totals, m_watch, m_build = [], [], [], [], [], [], []
    b_wall = brian_build(spec, directory, dt)
    first = brian_result(directory, spec)
    b_build = b_wall - first[0]
    for r in range(repeats):
        loop, build, total, watched, final = myriad_run(spec, dt, seed=1000 + r)
        m_times.append(loop)
        m_build.append(build)
        m_totals.append(total)
        m_watch.append(watched)
        seconds, total, watched = first if r == 0 else brian_rerun(directory, spec)
        b_times.append(seconds)
        b_totals.append(total)
        b_watch.append(watched)

    gap = None
    if "check" in spec:
        theirs = brian_final(directory, spec)
        gap = float(np.max(np.abs(theirs - final)))
        assert np.ptp(theirs) > 1.0, "the checked variable barely varies, so agreeing on it shows nothing"
    random_input = bool(spec.get("drives")) or any(g.get("kind") == "poisson" for g in spec["groups"].values())
    mean, bmean = float(np.mean(m_totals)), float(np.mean(b_totals))
    if random_input:
        sd = float(np.std(m_totals, ddof=1))
        z = (b_totals[0] - mean) / (sd * np.sqrt(1 + 1 / len(m_totals))) if sd else float("inf")
        agree, note = bool(abs(z) <= 3), f"z = {z:+.1f}"
    else:
        diff = abs(bmean - mean) / max(mean, 1.0)
        agree, note = bool(diff <= 0.02), "identical" if diff == 0 else f"{100 * diff:.2f}% apart"
        if gap is not None:                                    # networks without spikes: compare the end state
            agree, note = bool(gap <= 1e-6), f"final {spec['check'][1]} within {max(gap, 1e-15):.0e}"
    n = sum(g["n"] for g in spec["groups"].values())
    n_syn = int(sum(len(s["i"]) for s in spec.get("synapses", [])))
    return dict(name=name, neurons=n, synapses=n_syn, duration_ms=spec["duration"], dt_ms=dt,
                brian2_loop_s=b_times, myriad_loop_s=m_times, brian2_build_s=b_build,
                myriad_first_build_s=m_build[0], myriad_later_build_s=float(np.median(m_build[1:] or m_build)),
                brian2_spikes=b_totals, myriad_spikes=m_totals, agree=agree, agreement=note, final_state_gap=gap,
                watched=spec.get("watch", {}).get("name"), brian2_watched=b_watch, myriad_watched=m_watch,
                ratio_median=float(np.median(b_times) / np.median(m_times)),
                ratio_best=float(min(b_times) / min(m_times)))


def table(rows):
    out = ["| network | neurons | synapses | Brian2 standalone loop (s) | Myriad loop (s) | ratio (median) | "
           "ratio (best of repeats) | spikes (Brian2 / Myriad) | Brian2 build (s) | Myriad build (s) |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        span = lambda t: f"{np.median(t):.3f} ({min(t):.3f} to {max(t):.3f})"
        ratio = f"{r['ratio_median']:.2f} | {r['ratio_best']:.2f}" if r["agree"] else "not given | not given"
        spikes = f"{np.mean(r['brian2_spikes']):,.0f} / {np.mean(r['myriad_spikes']):,.0f} ({r['agreement']})"
        out.append(f"| {r['name']} | {r['neurons']:,} | {r['synapses']:,} | {span(r['brian2_loop_s'])} | "
                   f"{span(r['myriad_loop_s'])} | {ratio} | {spikes} | {r['brian2_build_s']:.0f} | "
                   f"{r['myriad_first_build_s']:.1f} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("nets", nargs="+", choices=list(NETWORKS))
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--workdir", default=os.path.join(HERE, "out"))
    ap.add_argument("--label", default="local")
    a = ap.parse_args()
    os.makedirs(a.workdir, exist_ok=True)
    resdir = os.path.join(ROOT, "results")
    os.makedirs(resdir, exist_ok=True)
    path = os.path.join(resdir, f"bench_{a.label}.json")
    if len(a.nets) > 1:                       # Brian2 keeps device state, so every network gets its own process
        for net in a.nets:
            subprocess.run([sys.executable, os.path.abspath(__file__), net, "--repeats", str(a.repeats),
                            "--workdir", a.workdir, "--label", a.label], check=True)
        return
    r = measure(a.nets[0], a.repeats, a.workdir)
    saved = json.load(open(path)) if os.path.exists(path) else dict(machine=machine(), rows={})
    saved["rows"][r["name"]] = r
    with open(path, "w") as f:
        json.dump(saved, f, indent=1)
    with open(os.path.join(resdir, f"bench_{a.label}.md"), "w") as f:
        f.write(table(list(saved["rows"].values())) + "\n")
    print(table([r]))


if __name__ == "__main__":
    main()
