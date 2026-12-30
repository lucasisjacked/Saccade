"""Helpers that build the same small network in Brian2 (numpy target) and in Saccade Atlas."""
from __future__ import annotations

import numpy as np

import saccade_atlas as sc

brian2 = None


def load_brian2():
    global brian2
    if brian2 is None:
        import brian2 as b2
        b2.prefs.codegen.target = "numpy"
        brian2 = b2
    return brian2


def brian_equations(model, unless):
    fl = lambda name: " (unless refractory)" if name in unless else ""
    if model == "lif_delta":
        return f"dv/dt = (v_rest - v + I)/tau_m : volt{fl('v')}\nI : volt"
    if model == "lif_cuba":
        return (f"dv/dt = (v_rest - v + I + ge + gi)/tau_m : volt{fl('v')}\n"
                f"dge/dt = -ge/tau_e : volt{fl('ge')}\ndgi/dt = -gi/tau_i : volt{fl('gi')}\nI : volt")
    return (f"dv/dt = (v_rest + I + ge*(E_e - v) + gi*(E_i - v) - v)/tau_m : volt{fl('v')}\n"
            f"dge/dt = -ge/tau_e : 1{fl('ge')}\ndgi/dt = -gi/tau_i : 1{fl('gi')}\nI : volt")


def run_pair(model, *, n, pre, post, weight, delay_steps, port_ids, n_in=0, in_steps=None, in_ids=None,
             in_pre=None, in_post=None, in_weight=None, in_delay_steps=None, in_port_ids=None,
             i_ext=0.0, steps=1000, dt=0.1, params=None, method=None, unless=("v",), reset_syn=False,
             t_ref=2.0, v0=None, ge0=None, gi0=None):
    """Run one network in both simulators. Returns dict with spikes and traces for each.

    port_ids: 0 = ge, 1 = gi (for lif_delta everything goes to v and port_ids is ignored).
    """
    b2 = load_brian2()
    ms, mV = b2.ms, b2.mV
    P = dict(v_rest=-52.0, v_reset=-55.0, v_th=-46.0, tau_m=20.0, tau_e=5.0, tau_i=10.0, E_e=0.0, E_i=-80.0)
    if params:
        P.update(params)
    v0 = np.full(n, P["v_rest"]) if v0 is None else v0
    ge0 = np.zeros(n) if ge0 is None else ge0
    gi0 = np.zeros(n) if gi0 is None else gi0
    i_arr = np.broadcast_to(np.asarray(i_ext, dtype=float), (n,)).copy()
    reset_syn_code = "; ge = 0*{u}; gi = 0*{u}" if reset_syn else ""

    # --- Saccade
    net = sc.Network(dt=dt, seed=3)
    pop = net.add_population(n, model, v_rest=P["v_rest"], v_reset=P["v_reset"], v_th=P["v_th"], tau_m=P["tau_m"],
                             tau_e=P["tau_e"], tau_i=P["tau_i"], E_e=P["E_e"], E_i=P["E_i"], t_ref=t_ref,
                             i_ext=i_arr, method=method, unless_refractory=unless, reset_syn=reset_syn, update="dense")
    pop.set("v", v0)
    if model != "lif_delta":
        pop.set("ge", ge0); pop.set("gi", gi0)
    ports = ["v"] if model == "lif_delta" else ["ge", "gi"]
    if len(pre):
        for k, name in enumerate(ports):
            sel = port_ids == k if model != "lif_delta" else np.ones(len(pre), bool)
            if sel.any():
                net.connect(pop, pop, pre[sel], post[sel], weight[sel], delay_steps[sel] * dt, port=name)
    if n_in:
        inp = net.add_spike_train_group(n_in, in_steps * dt, in_ids)
        for k, name in enumerate(ports):
            sel = in_port_ids == k if model != "lif_delta" else np.ones(len(in_pre), bool)
            if sel.any():
                net.connect(inp, pop, in_pre[sel], in_post[sel], in_weight[sel], in_delay_steps[sel] * dt, port=name)
    smon = net.monitor_spikes(pop)
    vars_ = ["v"] if model == "lif_delta" else ["v", "ge", "gi"]
    tmon = {x: net.monitor_state(pop, x, np.arange(n)) for x in vars_}
    net.run(steps * dt)
    s_steps, s_ids = smon.sorted()
    mine = dict(spikes=(s_steps, s_ids), traces={x: tmon[x].values for x in vars_})

    # --- Brian2
    b2.start_scope()
    b2.defaultclock.dt = dt * ms
    ns = dict(v_rest=P["v_rest"] * mV, tau_m=P["tau_m"] * ms, tau_e=P["tau_e"] * ms, tau_i=P["tau_i"] * ms,
              E_e=P["E_e"] * mV, E_i=P["E_i"] * mV)
    eqs = brian_equations(model, unless)
    meth = {"lif_delta": "exact", "lif_cuba": "exact"}.get(model, method or "exponential_euler")
    reset = f"v = {P['v_reset']}*mV" + reset_syn_code.format(u="mV" if model == "lif_cuba" else "1") * (model != "lif_delta")
    G = b2.NeuronGroup(n, eqs, threshold=f"v > {P['v_th']}*mV", reset=reset, refractory=t_ref * ms,
                       method=meth, namespace=ns, dt=dt * ms)
    G.v = v0 * mV
    G.I = i_arr * mV
    if model != "lif_delta":
        unit = mV if model == "lif_cuba" else 1
        G.ge = ge0 * unit; G.gi = gi0 * unit
    objs = [G]

    def synapses(src, post_group, pre_i, post_j, w, d_steps, port_ids_):
        if len(pre_i) == 0:
            return
        for k, name in enumerate(["v", "v"] if model == "lif_delta" else ["ge", "gi"]):
            sel = port_ids_ == k if model != "lif_delta" else np.ones(len(pre_i), bool)
            if not sel.any():
                continue
            unit = mV if (model != "lif_coba" or name == "v") else 1
            S = b2.Synapses(src, post_group, "w : " + ("volt" if unit is mV else "1"), on_pre=f"{name} += w", dt=dt * ms)
            S.connect(i=pre_i[sel], j=post_j[sel])
            S.w = w[sel] * unit
            S.delay = d_steps[sel] * dt * ms
            objs.append(S)
            if model == "lif_delta":
                return

    synapses(G, G, pre, post, weight, delay_steps, port_ids)
    if n_in:
        order = np.argsort(in_steps, kind="stable")
        SG = b2.SpikeGeneratorGroup(n_in, in_ids[order], in_steps[order] * dt * ms, dt=dt * ms)
        objs.append(SG)
        synapses(SG, G, in_pre, in_post, in_weight, in_delay_steps, in_port_ids)
    SM = b2.SpikeMonitor(G)
    names = ["v"] if model == "lif_delta" else ["v", "ge", "gi"]
    ST = b2.StateMonitor(G, names, record=True, dt=dt * ms)
    objs += [SM, ST]
    b2.Network(*objs).run(steps * dt * ms)
    st = np.round(np.asarray(SM.t / ms) / dt).astype(np.int64)
    ids = np.asarray(SM.i, dtype=np.int32)
    o = np.lexsort((ids, st))
    theirs_traces = {}
    for x in names:
        arr = np.asarray(getattr(ST, x)).T
        theirs_traces[x] = arr / (1e-3 if x == "v" or (x != "v" and model == "lif_cuba") else 1.0)
    return dict(mine=mine, theirs=dict(spikes=(st[o], ids[o]), traces=theirs_traces))
