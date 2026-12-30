"""Network descriptions used by the tests (see both.py for the format)."""
import numpy as np


def wiring(n_pre, n_post, p, seed):
    rng = np.random.default_rng(seed)
    i, j = np.nonzero(rng.random((n_pre, n_post)) < p)
    order = rng.permutation(len(i))
    return i[order], j[order]


def generator(n, rate_per_ms, T, dt, seed):
    rng = np.random.default_rng(seed)
    steps = int(T / dt)
    s, ids = np.nonzero(rng.random((steps, n)) < rate_per_ms * dt)
    return dict(kind="generator", n=n, ids=ids, times=s * dt)


def lif(n=200, seed=0, refractory=2.2, method=None, delays="one"):
    """Current-based LIF with an exponential synapse, the form used by Shiu et al."""
    rng = np.random.default_rng(seed)
    i, j = wiring(n, n, 0.1, seed + 1)
    w = rng.normal(1.6, 2.5, len(i))
    d = 1.8 if delays == "one" else rng.integers(0, 40, len(i)) * 0.1
    eqs = """dv/dt = (v0 - v + g)/(tau_m*ms) : 1 (unless refractory)
             dg/dt = -g/(tau_s*ms) : 1 (unless refractory)"""
    return dict(
        groups=dict(G=dict(n=n, eqs=eqs, threshold="v > v_th", reset="v = v_r; g = 0", refractory=refractory,
                           method=method, params=dict(v0=-52.0, v_th=-45.0, v_r=-52.0, tau_m=20.0, tau_s=5.0),
                           init=dict(v=rng.uniform(-52, -40, n), g=rng.uniform(0, 8, n)))),
        synapses=[dict(source="G", target="G", model="w : 1", on_pre="g += w", delay=d, i=i, j=j, init=dict(w=w))],
        spikes=["G"], record=[("G", "v", range(0, n, 7)), ("G", "g", range(0, n, 11))])


def izhikevich(method="euler", n=100, seed=1):
    rng = np.random.default_rng(seed)
    i, j = wiring(n, n, 0.1, seed)
    eqs = """dv/dt = (0.04*v**2 + 5*v + 140 - u + I)/ms : 1
             du/dt = a*(b*v - u)/ms : 1
             I : 1"""
    return dict(
        groups=dict(G=dict(n=n, eqs=eqs, threshold="v >= 30", reset="v = c; u += d", method=method,
                           params=dict(a=0.02, b=0.2, c=-65.0, d=8.0),
                           init=dict(v=rng.uniform(-70, -50, n), u=-13.0, I=rng.uniform(4, 12, n)))),
        synapses=[dict(source="G", target="G", model="w : 1", on_pre="v += w", delay=0.5, i=i, j=j,
                       init=dict(w=rng.uniform(-1, 1.5, len(i))))],
        spikes=["G"], record=[("G", "v", range(10)), ("G", "u", range(10))])


def adex(method="rk2", n=80, seed=2):
    rng = np.random.default_rng(seed)
    i, j = wiring(n, n, 0.1, seed)
    eqs = """dv/dt = (-gL*(v - EL) + gL*DT*exp((v - VT)/DT) - w + I)/(C*ms) : 1 (unless refractory)
             dw/dt = (a*(v - EL) - w)/(tau_w*ms) : 1
             I : 1"""
    return dict(
        groups=dict(G=dict(n=n, eqs=eqs, threshold="v > -40", reset="v = EL; w += bb", refractory=2.0, method=method,
                           params=dict(gL=30.0, EL=-70.6, DT=2.0, VT=-50.4, C=281.0, a=4.0, tau_w=144.0, bb=80.5),
                           init=dict(v=rng.uniform(-70, -55, n), I=rng.uniform(600, 1000, n)))),
        synapses=[dict(source="G", target="G", model="s : 1", on_pre="v += s", delay=1.0, i=i, j=j,
                       init=dict(s=rng.uniform(0, 1.0, len(i))))],
        spikes=["G"], record=[("G", "v", range(8)), ("G", "w", range(8))])


def coba(method="exponential_euler", n=200, seed=3):
    rng = np.random.default_rng(seed)
    ne = int(0.8 * n)
    eqs = """dv/dt = (El - v + ge*(Ee - v) + gi*(Ei - v))/(tau_m*ms) : 1 (unless refractory)
             dge/dt = -ge/(tau_e*ms) : 1
             dgi/dt = -gi/(tau_i*ms) : 1"""
    ei, ej = wiring(ne, n, 0.08, seed)
    ii, ij = wiring(n - ne, n, 0.08, seed + 1)
    return dict(
        groups=dict(G=dict(n=n, eqs=eqs, threshold="v > -50", reset="v = -60", refractory=5.0, method=method,
                           params=dict(El=-49.0, Ee=0.0, Ei=-80.0, tau_m=20.0, tau_e=5.0, tau_i=10.0),
                           init=dict(v=rng.uniform(-60, -50, n), ge=rng.uniform(0, 0.2, n),
                                     gi=rng.uniform(0, 0.4, n)))),
        synapses=[dict(source="G", target="G", model="", on_pre="ge += 0.02", delay=0.3, i=ei, j=ej),
                  dict(source="G", target="G", model="", on_pre="gi += 0.1", delay=0.3, i=ii + ne, j=ij)],
        spikes=["G"], record=[("G", "v", range(0, n, 9)), ("G", "gi", range(0, n, 9))])


def hodgkin_huxley(method="exponential_euler", n=40, seed=4):
    """Traub-Miles form, as in Brian2's COBAHH example, with a condition as the refractory rule."""
    rng = np.random.default_rng(seed)
    i, j = wiring(n, n, 0.15, seed)
    eqs = """dv/dt = (gl*(El - v) + gNa*m**3*h*(ENa - v) + gK*nn**4*(EK - v) + ge*(0 - v) + I)/(Cm*ms) : 1
             dm/dt = (am*(1 - m) - bm*m)/ms : 1
             dh/dt = (ah*(1 - h) - bh*h)/ms : 1
             dnn/dt = (an*(1 - nn) - bn*nn)/ms : 1
             dge/dt = -ge/(5*ms) : 1
             am = 0.32*4/exprel((13 - v + VT)/4) : 1
             bm = 0.28*5/exprel((v - VT - 40)/5) : 1
             ah = 0.128*exp((17 - v + VT)/18) : 1
             bh = 4/(1 + exp((40 - v + VT)/5)) : 1
             an = 0.032*5/exprel((15 - v + VT)/5) : 1
             bn = 0.5*exp((10 - v + VT)/40) : 1
             I : 1"""
    return dict(
        groups=dict(G=dict(n=n, eqs=eqs, threshold="v > -20", refractory="v > -20", method=method,
                           params=dict(gl=10.0, El=-60.0, gNa=20000.0, ENa=50.0, gK=6000.0, EK=-90.0, Cm=200.0,
                                       VT=-63.0),
                           init=dict(v=rng.uniform(-65, -55, n), h=1.0, I=rng.uniform(150, 400, n)))),
        synapses=[dict(source="G", target="G", model="", on_pre="ge += 3", delay=0.5, i=i, j=j)],
        spikes=["G"], record=[("G", "v", range(6)), ("G", "nn", range(6))])


def stdp(T=200.0, dt=0.1, seed=5):
    rng = np.random.default_rng(seed)
    n_in, n_out = 100, 5
    i, j = wiring(n_in, n_out, 0.8, seed)
    model = """w : 1
               dapre/dt = -apre/(tau_pre*ms) : 1 (event-driven)
               dapost/dt = -apost/(tau_post*ms) : 1 (event-driven)"""
    out_eqs = """dv/dt = (ge - v)/(10*ms) : 1
                 dge/dt = -ge/(5*ms) : 1"""
    return dict(
        groups=dict(P=generator(n_in, 0.03, T, dt, seed),
                    G=dict(n=n_out, eqs=out_eqs, threshold="v > 1", reset="v = 0", method=None)),
        synapses=[dict(source="P", target="G", model=model, on_pre="ge += w; apre += dApre; w = clip(w + apost, 0, wmax)",
                       on_post="apost += dApost; w = clip(w + apre, 0, wmax)", delay=0.0, i=i, j=j,
                       params=dict(tau_pre=20.0, tau_post=20.0, dApre=0.01, dApost=-0.0105, wmax=0.3),
                       init=dict(w=rng.uniform(0, 0.3, len(i))), compare=["w", "apre", "apost"])],
        spikes=["G"], record=[("G", "v", range(5))])


def gap_and_graded(n_spiking=60, n_graded=40, seed=6):
    """Spiking cells, plus non-spiking cells joined by gap junctions and a voltage-dependent chemical synapse."""
    rng = np.random.default_rng(seed)
    spk = """dv/dt = (-v + I + Igap)/(10*ms) : 1
             I : 1
             Igap : 1"""
    graded = """dv/dt = (-v + I + Igap + Isyn)/(15*ms) : 1
                I : 1
                Igap : 1
                Isyn : 1"""
    gi, gj = wiring(n_graded, n_graded, 0.15, seed)
    ci, cj = wiring(n_graded, n_graded, 0.2, seed + 1)
    ei, ej = wiring(n_graded, n_spiking, 0.2, seed + 2)
    si, sj = wiring(n_spiking, n_graded, 0.2, seed + 3)
    return dict(
        groups=dict(S=dict(n=n_spiking, eqs=spk, threshold="v > 1", reset="v = 0", method="euler",
                           init=dict(v=rng.uniform(0, 1, n_spiking), I=rng.uniform(0.9, 1.6, n_spiking))),
                    N=dict(n=n_graded, eqs=graded, method="rk2",
                           init=dict(v=rng.uniform(0, 1, n_graded), I=rng.uniform(0, 1.5, n_graded)))),
        synapses=[
            dict(source="N", target="N", model="g : 1\n Igap_post = g*(v_pre - v_post) : 1 (summed)",
                 i=gi, j=gj, init=dict(g=rng.uniform(0, 0.1, len(gi)))),
            dict(source="N", target="N",
                 model="w : 1\n Isyn_post = w*(1 + tanh((v_pre - vhalf)/k))*(E - v_post) : 1 (summed)",
                 params=dict(vhalf=0.5, k=0.2, E=1.5), i=ci, j=cj, init=dict(w=rng.uniform(0, 0.05, len(ci)))),
            dict(source="N", target="S", model="w : 1\n Igap_post = w*v_pre**2 : 1 (summed)", i=ei, j=ej,
                 init=dict(w=rng.uniform(0, 0.03, len(ei)))),
            dict(source="S", target="N", model="w : 1", on_pre="v += w", delay=1.0, i=si, j=sj,
                 init=dict(w=rng.uniform(-0.05, 0.08, len(si))))],
        spikes=["S"], record=[("N", "v", range(10)), ("S", "v", range(10)), ("N", "Isyn", range(10))])
