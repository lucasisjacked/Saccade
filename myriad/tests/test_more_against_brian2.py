"""Cases that exercise particular code paths."""
import numpy as np

from both import compare
import models


def test_delta_synapses_ignored_while_refractory():
    # weights go straight onto a variable that is frozen during the refractory period
    n = 100
    rng = np.random.default_rng(11)
    i, j = models.wiring(n, n, 0.2, 11)
    spec = dict(
        groups=dict(G=dict(n=n, eqs="dv/dt = (1.1 - v)/(10*ms) : 1 (unless refractory)", threshold="v > 1",
                           reset="v = 0", refractory=3.0, init=dict(v=rng.uniform(0, 1, n)))),
        synapses=[dict(source="G", target="G", model="w : 1", on_pre="v += w", delay=1.0, i=i, j=j,
                       init=dict(w=rng.uniform(-0.1, 0.1, len(i))))],
        spikes=["G"], record=[("G", "v", range(0, n, 5))])
    compare(spec, 150, min_spikes=200)


def test_a_different_time_constant_for_every_neuron():
    n = 120
    rng = np.random.default_rng(12)
    i, j = models.wiring(n, n, 0.1, 12)
    eqs = """dv/dt = (-v + g + drive)/(tau*ms) : 1 (unless refractory)
             dg/dt = -g/(5*ms) : 1
             tau : 1
             drive : 1"""
    spec = dict(
        groups=dict(G=dict(n=n, eqs=eqs, threshold="v > 1", reset="v = 0", refractory=2.0,
                           init=dict(tau=rng.uniform(5, 30, n), drive=rng.uniform(0.9, 1.5, n)))),
        synapses=[dict(source="G", target="G", model="w : 1", on_pre="g += w", delay=0.7, i=i, j=j,
                       init=dict(w=rng.uniform(-0.1, 0.2, len(i))))],
        spikes=["G"], record=[("G", "v", range(0, n, 7))])
    compare(spec, 150, min_spikes=100)


def test_integrator_with_no_leak():
    # the matrix cannot be inverted here, so the other exact update is used
    n = 30
    rng = np.random.default_rng(13)
    eqs = """dv/dt = (g + bias)/(10*ms) : 1
             dg/dt = -g/(3*ms) : 1"""
    spec = dict(groups=dict(G=dict(n=n, eqs=eqs, threshold="v > 1", reset="v = 0; g += 0.3",
                                   params=dict(bias=0.4), init=dict(g=rng.uniform(0, 2, n), v=rng.uniform(0, 1, n)))),
                spikes=["G"], record=[("G", "v", range(n))])
    compare(spec, 100, min_spikes=50)


def test_subexpressions_time_and_index():
    n = 25
    eqs = """dv/dt = (I - v)/(8*ms) : 1
             I = gain*(1 + sin(t/(20*ms))) + i*step : 1"""
    spec = dict(groups=dict(G=dict(n=n, eqs=eqs, threshold="v > 1", reset="v = 0", method="rk4",
                                   params=dict(gain=1.0, step=0.02))),
                spikes=["G"], record=[("G", "v", range(n))])
    compare(spec, 200, min_spikes=50)


def test_several_populations_and_on_pre_using_both_sides():
    rng = np.random.default_rng(14)
    a = """dv/dt = (I - v)/(10*ms) : 1
           I : 1"""
    b = """dv/dt = (-v + g)/(15*ms) : 1
           dg/dt = -g/(4*ms) : 1
           count : 1"""
    i1, j1 = models.wiring(40, 30, 0.3, 14)
    i2, j2 = models.wiring(30, 40, 0.2, 15)
    spec = dict(
        groups=dict(A=dict(n=40, eqs=a, threshold="v > 1", reset="v = 0", init=dict(I=rng.uniform(1.0, 1.8, 40))),
                    B=dict(n=30, eqs=b, threshold="v > 0.5", reset="v = 0; count += 1")),
        synapses=[dict(source="A", target="B", model="w : 1\n hits : 1",
                       on_pre="g_post += w*(1 + 0.1*v_pre) + 0.001*i; hits += 1", delay=1.5, i=i1, j=j1,
                       init=dict(w=rng.uniform(0.1, 0.5, len(i1))), compare=["hits"]),
                  dict(source="B", target="A", model="w : 1", on_pre="v_post -= w", delay=0.0, i=i2, j=j2,
                       init=dict(w=rng.uniform(0, 0.05, len(i2))))],
        spikes=["A", "B"], record=[("B", "g", range(30)), ("A", "v", range(10))])
    compare(spec, 150, min_spikes=200)


def test_on_post_changes_the_presynaptic_neuron():
    rng = np.random.default_rng(16)
    eqs = """dv/dt = (I - v)/(10*ms) : 1
             I : 1"""
    i, j = models.wiring(30, 30, 0.2, 16)
    spec = dict(
        groups=dict(A=dict(n=30, eqs=eqs, threshold="v > 1", reset="v = 0", init=dict(I=rng.uniform(1.1, 1.6, 30))),
                    B=dict(n=30, eqs=eqs, threshold="v > 1", reset="v = 0", init=dict(I=rng.uniform(1.1, 1.6, 30)))),
        synapses=[dict(source="A", target="B", model="w : 1", on_pre="v += w", on_post="v_pre -= 0.02", delay=0.4,
                       i=i, j=j, init=dict(w=rng.uniform(0, 0.05, len(i))))],
        spikes=["A", "B"], record=[("A", "v", range(10))])
    compare(spec, 100, min_spikes=100)


def test_summed_with_a_term_that_cannot_be_split():
    rng = np.random.default_rng(17)
    eqs = """dv/dt = (-v + I + Isyn)/(10*ms) : 1
             I : 1
             Isyn : 1"""
    i, j = models.wiring(50, 50, 0.15, 17)
    spec = dict(
        groups=dict(G=dict(n=50, eqs=eqs, method="euler", init=dict(I=rng.uniform(0, 1, 50)))),
        synapses=[dict(source="G", target="G", model="w : 1\n Isyn_post = w*tanh(v_pre - v_post) : 1 (summed)",
                       i=i, j=j, init=dict(w=rng.uniform(0, 0.1, len(i))))],
        record=[("G", "v", range(50)), ("G", "Isyn", range(50))])
    compare(spec, 80)


def test_short_form_of_summed_current_is_the_same_as_the_long_one():
    # the same current written so that it splits into pieces and so that it does not
    rng = np.random.default_rng(18)
    eqs = """dv/dt = (-v + I + Isyn)/(10*ms) : 1
             I : 1
             Isyn : 1"""
    i, j = models.wiring(50, 50, 0.15, 18)
    w, I, v0 = rng.uniform(0, 0.1, len(i)), rng.uniform(0, 1, 50), rng.uniform(0, 1, 50)
    out = []
    for line in ["w*(v_pre - v_post)", "w*exp(log(exp(v_pre - v_post)))*0 + w*(v_pre - v_post)"]:
        spec = dict(groups=dict(G=dict(n=50, eqs=eqs, method="rk2", init=dict(I=I, v=v0))),
                    synapses=[dict(source="G", target="G", model=f"w : 1\n Isyn_post = {line} : 1 (summed)",
                                   i=i, j=j, init=dict(w=w))],
                    record=[("G", "v", range(50))])
        out.append(compare(spec, 40)[1]["states"][("G", "v")])
    np.testing.assert_allclose(out[0], out[1], atol=1e-12)
