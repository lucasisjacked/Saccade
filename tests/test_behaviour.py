"""Things that do not need Brian2: repeatability, skipping of quiet neurons, inputs, errors."""
import numpy as np
import pytest

import saccade_myriad as sm
from both import myriad
import models


def sparse_net(update, seed=3, n=4000):
    """A large, mostly silent network: a few neurons are driven, the rest wait."""
    rng = np.random.default_rng(seed)
    net = sm.Network(dt=0.1, seed=seed)
    G = net.neurons(n, """dv/dt = (-52 - v + g)/20 : 1 (unless refractory)
                          dg/dt = -g/5 : 1 (unless refractory)""",
                    threshold="v > -45", reset="v = -52; g = 0", refractory=2.2, update=update)
    G.v = -52
    S = net.synapses(G, G, "w : 1", on_pre="g += w", delay=1.8)
    S.connect(rng.integers(0, n, 8 * n), rng.integers(0, n, 8 * n))
    S.w = rng.normal(0.3, 3.0, len(S))
    net.poisson_input(G, "v", rate=150, weight=68.75, ids=np.arange(10))
    return net, G, net.record_spikes(G)


def test_skipping_quiet_neurons_changes_nothing():
    out = {}
    for update in ("dense", "sparse", "auto"):
        net, G, M = sparse_net(update)
        net.run(300)
        out[update] = (M.steps.copy(), M.i.copy(), G.v.copy(), G.g.copy(), net.n_active(G))
    for other in ("sparse", "auto"):
        for a, b in zip(out["dense"][:4], out[other][:4]):
            np.testing.assert_array_equal(a, b)
    assert len(out["dense"][0]) > 100
    assert out["auto"][4] < 4000, "nothing was skipped, so the test says nothing about skipping"


def test_two_runs_are_one_long_run():
    a, Ga, Ma = sparse_net("auto")
    a.run(300)
    b, Gb, Mb = sparse_net("auto")
    b.run(123)
    b.run(177)
    np.testing.assert_array_equal(Ma.steps, Mb.steps)
    np.testing.assert_array_equal(Ma.i, Mb.i)
    np.testing.assert_array_equal(Ga.v, Gb.v)
    assert b.t == pytest.approx(300)


def test_reset_repeats_the_trial_and_a_new_seed_does_not():
    net, G, M = sparse_net("auto")
    net.run(200)
    first = (M.steps.copy(), M.i.copy())
    net.reset()
    assert net.t == 0 and M.count == 0 and np.all(G.v == -52)
    net.run(200)
    np.testing.assert_array_equal(first[0], M.steps)
    np.testing.assert_array_equal(first[1], M.i)
    net.reset(seed=99)
    net.run(200)
    assert len(M.steps) != len(first[0]) or not np.array_equal(M.steps, first[0])


def test_reset_restores_plastic_weights_but_keeps_new_ones():
    net = sm.Network(dt=0.1)
    P = net.spike_generator(1, [0, 0, 0], [1.0, 5.0, 9.0])
    G = net.neurons(2, "dv/dt = -v/10 : 1")
    S = net.synapses(P, G, "w : 1\n fixed : 1", on_pre="v += w + fixed; w += 1")
    S.connect([0, 0], [0, 1])
    S.w = [1.0, 2.0]
    net.run(20)
    np.testing.assert_array_equal(S.w, [4.0, 5.0])
    S.fixed = 0.5
    net.reset()
    np.testing.assert_array_equal(S.w, [1.0, 2.0])
    np.testing.assert_array_equal(S.fixed, [0.5, 0.5])


def test_changing_parameters_and_weights_needs_no_new_code():
    net = sm.Network(dt=0.1)
    G = net.neurons(10, "dv/dt = (I - v)/tau : 1\n I : 1", threshold="v > 1", reset="v = 0",
                    params=dict(tau=10.0))
    G.I = 2.0
    M = net.record_spikes(G)
    net.run(100)
    first_source, n1 = net.source, M.count
    net.reset()
    G.params["tau"] = 40.0
    net.run(100)
    assert net.source == first_source
    assert M.count < n1


def test_poisson_group_rate_and_spike_generator_times():
    net = sm.Network(dt=0.1, seed=4)
    P = net.poisson_group(2000, 40.0)
    Q = net.poisson_group(3, [0.0, 100.0, 10000.0])
    R = net.spike_generator(3, [2, 0, 2], [3.0, 0.0, 7.5])
    mp, mq, mr = net.record_spikes(P), net.record_spikes(Q), net.record_spikes(R)
    net.run(1000)
    assert mp.count == pytest.approx(2000 * 40, rel=0.02)
    counts = mq.counts()
    assert counts[0] == 0 and counts[2] == 10000 and 60 < counts[1] < 140
    np.testing.assert_allclose(mr.t, [0.0, 3.0, 7.5])
    np.testing.assert_array_equal(mr.i, [0, 2, 2])


def test_poisson_input_mean_and_variance():
    net = sm.Network(dt=0.1, seed=5)
    G = net.neurons(5000, "x : 1")
    net.poisson_input(G, "x", rate=200, weight=1.0, n=50)
    net.run(100)
    mean = 50 * 200 * 0.1                      # sources * hertz * seconds
    var = 50 * 1000 * 0.02 * 0.98
    assert G.x.mean() == pytest.approx(mean, rel=0.01)
    assert G.x.var() == pytest.approx(var, rel=0.08)


def test_noise_has_the_spread_an_ornstein_uhlenbeck_process_should():
    net = sm.Network(dt=0.1, seed=6)
    G = net.neurons(20000, "dv/dt = -v/10 + 0.5*xi*sqrt(2/10) : 1")
    net.run(150)
    assert G.model.method == "euler"
    assert abs(G.v.mean()) < 0.01
    assert G.v.std() == pytest.approx(0.5, rel=0.03)


def test_noise_that_depends_on_the_state_uses_heun():
    net = sm.Network(dt=0.01, seed=7)
    G = net.neurons(50000, "dx/dt = 0.3*x*xi : 1")
    G.x = 1.0
    net.run(10)
    assert G.model.method == "heun"
    assert G.x.mean() == pytest.approx(np.exp(0.5 * 0.3**2 * 10), rel=0.03)


def test_state_monitor_every_nth_step():
    out = myriad(dict(groups=dict(G=dict(n=3, eqs="dv/dt = -v/(10*ms) : 1", init=dict(v=1.0))),
                      record=[("G", "v", [2])]), 10, 0.1)
    full = out["states"][("G", "v")]
    net = sm.Network(dt=0.1)
    G = net.neurons(3, "dv/dt = -v/10 : 1")
    G.v = 1.0
    M = net.record(G, "v", [2], every=7)
    net.run(10)
    np.testing.assert_array_equal(M.v, full[::7])
    np.testing.assert_allclose(M.t, np.arange(0, 100, 7) * 0.1)


@pytest.mark.parametrize("kwargs, message", [
    (dict(equations="dv/dt = -v/tau : 1"), "unknown name"),
    (dict(equations="dv/dt = -v**2 : 1", method="exact"), "linear"),
    (dict(equations="dv/dt = -v : 1", method="nonsense"), "method"),
    (dict(equations="dv/dt = -v : 1", reset="v = 0"), "threshold"),
    (dict(equations="dv/dt = -v : 1", threshold="u > 1"), "unknown name"),
    (dict(equations="dv/dt = v^2 : 1"), "\\*\\*"),
    (dict(equations="dv/dt = __import__('os') : 1"), "unknown function"),
])
def test_mistakes_are_reported(kwargs, message):
    net = sm.Network(dt=0.1)
    with pytest.raises(sm.ModelError, match=message):
        net.neurons(2, **kwargs)
        net.run(1)


def test_bad_indices_and_late_changes_are_refused():
    net = sm.Network(dt=0.1)
    G = net.neurons(5, "dv/dt = -v : 1")
    S = net.synapses(G, G, "w : 1", on_pre="v += w")
    with pytest.raises(sm.ModelError):
        S.connect([0, 5], [1, 1])
    with pytest.raises(AttributeError):
        G.u = 1.0
    net.run(1)
    with pytest.raises(sm.ModelError):
        S.connect([0], [1])
    with pytest.raises(sm.ModelError):
        net.record_spikes(G)


def test_quantities_with_units_are_refused():
    import brian2 as b2
    net = sm.Network(dt=0.1)
    with pytest.raises(sm.ModelError, match="units"):
        net.neurons(2, "dv/dt = -v/tau : 1", params=dict(tau=10 * b2.ms))


def test_connectome_from_a_table_with_named_neurons(tmp_path):
    path = tmp_path / "edges.csv"
    path.write_text("from,to,count,sign\nAVAL,AVBR,3,1\nPVCL,AVAL,7,-1\nAVBR,PVCL,2,1\n")
    c = sm.Connectome.read(path, pre="from", post="to")
    assert list(c.ids) == ["AVAL", "AVBR", "PVCL"] and c.n == 3 and len(c) == 3
    assert list(c.pre) == [0, 2, 1] and list(c.post) == [1, 0, 2]
    assert list(c.index(["PVCL", "AVAL"])) == [2, 0]
    with pytest.raises(KeyError):
        c.index(["DVB"])
    np.testing.assert_array_equal(c["count"] * c["sign"], [3, -7, 2])


def test_random_connections():
    net = sm.Network(dt=0.1, seed=8)
    G = net.neurons(300, "v : 1")
    S = net.synapses(G, G, on_pre="v += 1")
    S.connect(p=0.05, allow_self=False)
    assert len(S) == pytest.approx(0.05 * 300 * 299, rel=0.08)
    assert np.all(S.pre != S.post)
    assert len(set(zip(S.pre.tolist(), S.post.tolist()))) == len(S)


def test_exact_solution_of_an_integrator():
    # no inverse exists for this matrix; method="exact" still has to give the analytic answer
    net = sm.Network(dt=0.1)
    G = net.neurons(4, """dv/dt = (g + 0.4)/10 : 1
                          dg/dt = -g/3 : 1""", method="exact")
    G.v, G.g = [0, 1, 2, 3], [1.5, 0.5, 0, -1]
    v0, g0 = G.v.copy(), G.g.copy()
    net.run(7)
    np.testing.assert_allclose(G.v, v0 + 0.4 * 7 / 10 + g0 * 3 * (1 - np.exp(-7 / 3)) / 10, rtol=1e-12)
    np.testing.assert_allclose(G.g, g0 * np.exp(-7 / 3), rtol=1e-12)
