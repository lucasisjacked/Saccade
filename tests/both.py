"""Builds one network description in Brian2 and in Myriad and returns both results.

The equation strings are identical. Variables are dimensionless and time constants are written as tau*ms, where ms
is the millisecond unit in Brian2 and the number 1 in Myriad. Brian2 runs with its numpy target, so no compiler
is involved on that side.
"""
import numpy as np
import brian2 as b2

import saccade_myriad as sm

b2.prefs.codegen.target = "numpy"


def brian(spec, T, dt):
    b2.start_scope()
    b2.defaultclock.dt = dt * b2.ms
    ns = dict(ms=b2.ms)
    groups, objs, mons, states = {}, [], {}, {}
    for name, g in spec["groups"].items():
        if g.get("kind") == "generator":
            G = b2.SpikeGeneratorGroup(g["n"], np.asarray(g["ids"]), np.asarray(g["times"]) * b2.ms)
        else:
            kw = dict(model=g["eqs"], namespace={**ns, **g.get("params", {})}, method=g.get("method"))
            if g.get("threshold"):
                kw["threshold"] = g["threshold"]
            if g.get("reset"):
                kw["reset"] = g["reset"]
            if g.get("refractory") is not None:
                r = g["refractory"]
                kw["refractory"] = r if isinstance(r, str) else r * b2.ms
            if kw["method"] is None:
                del kw["method"]
            elif kw["method"] == "auto":
                del kw["method"]
            G = b2.NeuronGroup(g["n"], **kw)
            for var, val in g.get("init", {}).items():
                setattr(G, var, val)
        groups[name] = G
        objs.append(G)
    syns = []
    for k, s in enumerate(spec.get("synapses", [])):
        # Brian2 runs pathways in the order of their names, so name them in the order they were made
        kw = dict(model=s.get("model", ""), namespace={**ns, **s.get("params", {})}, name=f"syn{k:03d}")
        if s.get("on_pre"):
            kw["on_pre"] = s["on_pre"]
        if s.get("on_post"):
            kw["on_post"] = s["on_post"]
        S = b2.Synapses(groups[s["source"]], groups[s["target"]], **kw)
        S.connect(i=np.asarray(s["i"]), j=np.asarray(s["j"]))
        if s.get("on_pre"):
            d = s.get("delay", 0.0)
            S.pre.delay = np.asarray(d) * b2.ms
        for var, val in s.get("init", {}).items():
            setattr(S, var, val)
        syns.append(S)
        objs.append(S)
    for name in spec.get("spikes", []):
        mons[name] = b2.SpikeMonitor(groups[name])
        objs.append(mons[name])
    for name, var, ids in spec.get("record", []):
        M = b2.StateMonitor(groups[name], var, record=list(ids))
        states[(name, var)] = M
        objs.append(M)
    net = b2.Network(*objs)
    net.run(T * b2.ms)

    out = {"spikes": {}, "states": {}, "weights": []}
    for name, m in mons.items():
        t, i = np.round(m.t / (dt * b2.ms)).astype(np.int64), np.asarray(m.i)
        order = np.lexsort((i, t))
        out["spikes"][name] = (t[order], i[order])
    for key, M in states.items():
        out["states"][key] = np.asarray(getattr(M, key[1])).T.copy()
    for s, S in zip(spec.get("synapses", []), syns):
        out["weights"].append({v: np.asarray(getattr(S, v)[:]).copy() for v in s.get("compare", [])})
    return out


def myriad(spec, T, dt, **net_kw):
    net = sm.Network(dt=dt, **net_kw)
    groups, mons, states = {}, {}, {}
    for name, g in spec["groups"].items():
        if g.get("kind") == "generator":
            G = net.spike_generator(g["n"], g["ids"], g["times"])
        else:
            G = net.neurons(g["n"], g["eqs"], threshold=g.get("threshold"), reset=g.get("reset"),
                            refractory=g.get("refractory"), method=g.get("method") or "auto",
                            params={"ms": 1.0, **g.get("params", {})}, update=g.get("update", "auto"))
            for var, val in g.get("init", {}).items():
                setattr(G, var, val)
        groups[name] = G
    syns = []
    for s in spec.get("synapses", []):
        S = net.synapses(groups[s["source"]], groups[s["target"]], s.get("model", ""), on_pre=s.get("on_pre"),
                         on_post=s.get("on_post"), delay=s.get("delay", 0.0),
                         params={"ms": 1.0, **s.get("params", {})})
        S.connect(s["i"], s["j"])
        for var, val in s.get("init", {}).items():
            setattr(S, var, val)
        syns.append(S)
    for name in spec.get("spikes", []):
        mons[name] = net.record_spikes(groups[name])
    for name, var, ids in spec.get("record", []):
        states[(name, var)] = net.record(groups[name], var, ids)
    net.run(T)

    out = {"spikes": {}, "states": {}, "weights": []}
    for name, m in mons.items():
        t, i = m.steps, m.i
        order = np.lexsort((i, t))
        out["spikes"][name] = (t[order], i[order])
    for key, M in states.items():
        out["states"][key] = M.values
    for s, S in zip(spec.get("synapses", []), syns):
        out["weights"].append({v: S[v] for v in s.get("compare", [])})
    out["net"] = net
    return out


def compare(spec, T, dt=0.1, atol=1e-8, rtol=1e-8, min_spikes=1, **net_kw):
    """Spikes must be identical; recorded states and weights must agree to rounding."""
    a, b = brian(spec, T, dt), myriad(spec, T, dt, **net_kw)
    total = 0
    for name, (t, i) in a["spikes"].items():
        tb, ib = b["spikes"][name]
        assert len(t) == len(tb), f"{name}: Brian2 {len(t)} spikes, Myriad {len(tb)}"
        np.testing.assert_array_equal(t, tb, err_msg=f"{name}: spike steps differ")
        np.testing.assert_array_equal(i, ib, err_msg=f"{name}: spiking neurons differ")
        total += len(t)
    for key, x in a["states"].items():
        assert np.isfinite(x).all(), f"{key}: the model blew up, so matching it would prove nothing"
        np.testing.assert_allclose(b["states"][key], x, atol=atol, rtol=rtol, err_msg=f"{key} differs")
    for wa, wb in zip(a["weights"], b["weights"]):
        for v in wa:
            np.testing.assert_allclose(wb[v], wa[v], atol=atol, rtol=rtol, err_msg=f"synapse {v} differs")
    if a["spikes"]:
        assert total >= min_spikes, f"only {total} spikes, the test would not show much"
    return a, b
