"""Spike-for-spike comparison with Brian2 on the FlyWire connectome (Shiu et al.'s model).

The model draws its input from a Poisson process, and two simulators never draw the same numbers. Here the input is
a fixed list of spike times, fed to both, so the two runs can be compared spike by spike.

    python3 checks/fly_exact.py            (needs mayflower/data: bash mayflower/get_data.sh)
"""
import glob
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), os.path.join(HERE, "..", "benchmarks")]

import brian2 as b2                                                        # noqa: E402

import saccade_myriad as sm                                                # noqa: E402
from networks import fly                                                   # noqa: E402

DT = 0.1
spec = fly()
G = spec["groups"]["G"]
S = spec["synapses"][0]
drive = spec["drives"][0]
driven = drive["ids"]
steps = int(round(spec["duration"] / DT))
spikes = np.random.default_rng(5).random((steps, len(driven))) < drive["rate"] * DT * 1e-3
step, source = np.nonzero(spikes)
on_input = f"v_post += {drive['weight']}"


def run_brian(directory):
    b2.set_device("cpp_standalone", directory=directory, build_on_run=False)
    b2.defaultclock.dt = DT * b2.ms
    ns = dict(ms=b2.ms, **G["params"])
    N = b2.NeuronGroup(G["n"], G["eqs"], threshold=G["threshold"], reset=G["reset"], refractory=G["refractory"],
                       method=G["method"], namespace=ns, name="G")
    for var, val in G["init"].items():
        setattr(N, var, val)
    R = b2.Synapses(N, N, S["model"], on_pre=S["on_pre"], delay=S["delay"] * b2.ms, name="syn000")
    R.connect(i=S["i"], j=S["j"])
    R.w = S["init"]["w"]
    P = b2.SpikeGeneratorGroup(len(driven), source, step * DT * b2.ms, name="P")
    D = b2.Synapses(P, N, on_pre=on_input, name="syn001")
    D.connect(i=np.arange(len(driven)), j=driven)
    mon = b2.SpikeMonitor(N, name="mon")
    b2.Network(N, R, P, D, mon).run(spec["duration"] * b2.ms)
    b2.device.build(directory=directory, compile=True, run=True, debug=False)

    def read(pattern, dtype):
        return np.fromfile(glob.glob(os.path.join(directory, "results", pattern))[0], dtype=dtype)

    return (read("_dynamic_array_mon_i_*", np.int32), read("_dynamic_array_mon_t_*", np.float64),
            read("_array_G_v_*", np.float64), read("_array_G_g_*", np.float64))


def run_myriad(update):
    net = sm.Network(dt=DT)
    N = net.neurons(G["n"], G["eqs"], threshold=G["threshold"], reset=G["reset"], refractory=G["refractory"],
                    method=G["method"], params={"ms": 1.0, **G["params"]}, name="G", update=update)
    for var, val in G["init"].items():
        setattr(N, var, val)
    R = net.synapses(N, N, S["model"], on_pre=S["on_pre"], delay=S["delay"])
    R.connect(S["i"], S["j"])
    R.w = S["init"]["w"]
    P = net.spike_generator(len(driven), source, step * DT)
    D = net.synapses(P, N, on_pre=on_input)
    D.connect(np.arange(len(driven)), driven)
    mon = net.record_spikes(N)
    net.run(spec["duration"])
    out = mon.i.copy(), mon.t.copy(), N.v.copy(), N.g.copy(), net.last_run_seconds
    net.close()
    return out


def ordered(i, t):
    k = np.round(t / (DT * (1 if t.max(initial=0) > 1 else 1e-3))).astype(np.int64)    # Brian2 t is in seconds
    order = np.lexsort((i, k))
    return np.stack([k[order], i[order].astype(np.int64)])


if __name__ == "__main__":
    bi, bt, bv, bg = run_brian(os.path.join(tempfile.mkdtemp(prefix="fly_exact_"), "b2"))
    reference = ordered(bi, bt)
    print(f"{G['n']:,} neurons, {len(S['i']):,} synapses, {spec['duration']:.0f} ms, Brian2: {len(bi):,} spikes "
          f"from {len(np.unique(bi)):,} neurons")
    failed = False
    for update in ("auto", "dense"):
        i, t, v, g, seconds = run_myriad(update)
        same = np.array_equal(ordered(i, t), reference)
        gap = max(np.abs(v - bv).max(), np.abs(g - bg).max())
        print(f"Myriad update={update}: {len(i):,} spikes, every spike identical: {same}, "
              f"largest final v or g difference {gap:.1e} mV, loop {seconds:.3f} s")
        failed |= not same or gap > 1e-8
    sys.exit(1 if failed else 0)
