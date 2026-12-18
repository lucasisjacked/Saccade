"""Statistical checks of the random parts of the core: binomial sampler, Poisson groups, Poisson drives, reset.

These runs are seeded, so they give the same answer every time; the thresholds are loose enough that a correct
sampler passes with every seed used here, and a wrong rate or a wrong distribution fails.
"""
import numpy as np
import pytest
from scipy import stats

import saccade_atlas as sc

CASES = [(1000, 0.002), (3000, 0.0123), (50, 0.3), (100000, 0.001), (5000, 0.9), (138639, 1e-4), (200, 0.5), (1, 0.015)]


@pytest.mark.parametrize("n,p", CASES)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_binomial_matches_pmf(n, p, seed):
    draws = sc.binomial_samples(n, p, 400_000, seed=seed)
    mean, var = n * p, n * p * (1 - p)
    assert abs(draws.mean() - mean) < 5 * np.sqrt(var / len(draws))
    assert abs(draws.var() - var) < 0.03 * var + 1e-9
    lo, hi = stats.binom.ppf([1e-6, 1 - 1e-6], n, p).astype(int)
    k = np.arange(lo, hi + 1)
    exp = stats.binom.pmf(k, n, p) * len(draws)
    obs = np.bincount(np.clip(draws, lo, hi) - lo, minlength=len(k)).astype(float)
    # merge neighbouring values until every bin expects at least 10 draws
    groups, o, e = [], 0.0, 0.0
    for oi, ei in zip(obs, exp):
        o, e = o + oi, e + ei
        if e >= 10:
            groups.append((o, e)); o, e = 0.0, 0.0
    if e > 0:
        groups[-1] = (groups[-1][0] + o, groups[-1][1] + e)
    O, E = np.array(groups).T
    chi2 = ((O - E) ** 2 / E).sum()
    p_value = stats.chi2.sf(chi2, len(O) - 1)
    assert p_value > 1e-3, f"chi-square p = {p_value:.2g}"


def test_poisson_group_rate_and_fano():
    n, rate, T = 2000, 50.0, 10_000.0
    net = sc.Network(dt=0.1, seed=7)
    g = net.add_poisson_group(n, rate)
    mon = net.monitor_spikes(g)
    net.run(T)
    counts = np.bincount(mon.i, minlength=n).astype(float)
    mean = rate * T / 1000.0
    assert abs(counts.mean() - mean) < 4 * np.sqrt(mean / n)
    fano = counts.var(ddof=1) / counts.mean()
    assert 0.9 < fano < 1.1


@pytest.mark.parametrize("rate,n_inputs", [(150.0, 1), (50.0, 4), (25.0, 400)])
def test_drive_event_rate(rate, n_inputs):
    # One event pushes v far above threshold, and there is no refractory period. The neuron spikes in the step
    # after the event; the step order is update, threshold, drive, reset, so the drive of that spike step finds the
    # neuron refractory and is lost (this is what Brian2 does too). An event therefore gives a spike and costs the
    # next step's chance: a renewal process with cycle length 1 + Geometric(q) steps, where
    # q = 1 - (1 - rate*dt)^n_inputs is the chance that a step has at least one event.
    n, T, dt = 400, 10_000.0, 0.1
    net = sc.Network(dt=dt, seed=11)
    pop = net.add_population(n, "lif_delta", v_rest=-52.0, v_reset=-52.0, v_th=-45.0, tau_m=20.0, t_ref=0.0)
    net.add_drive(pop, np.arange(n), rate, 68.75, port="v", n_inputs=n_inputs)
    mon = net.monitor_spikes(pop)
    net.run(T)
    counts = np.bincount(mon.i, minlength=n).astype(float)
    steps = T / dt
    q = 1 - (1 - rate * dt / 1000.0) ** n_inputs
    cycle_mean, cycle_var = 1 / q + 1, (1 - q) / q ** 2
    mean, sd = steps / cycle_mean, np.sqrt(steps * cycle_var / cycle_mean ** 3)
    assert abs(counts.mean() - mean) < 4 * sd / np.sqrt(n)
    assert 0.8 < counts.std(ddof=1) / sd < 1.2


def test_reset_repeats_a_run():
    net = sc.Network(dt=0.1, seed=3)
    pop = net.add_population(200, "lif_cuba", v_rest=-52.0, v_reset=-52.0, v_th=-45.0, tau_m=20.0, tau_e=5.0, t_ref=2.2)
    pre, post = sc.random_pairs(200, 200, 0.1, np.random.default_rng(1))
    net.connect(pop, pop, pre, post, 0.8, delay=1.8, port="ge")
    net.add_drive(pop, np.arange(20), 150.0, 68.75, port="v")
    mon = net.monitor_spikes(pop)
    net.reset(5); net.run(500.0); a = (mon.steps.copy(), mon.i.copy())
    net.reset(5); mon.clear(); net.run(500.0); b = (mon.steps.copy(), mon.i.copy())
    net.reset(6); mon.clear(); net.run(500.0); c = mon.steps.copy()
    assert len(a[0]) > 0
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert len(c) != len(a[0]) or not np.array_equal(c, a[0])


@pytest.mark.parametrize("rate,n_inputs", [(500.0, 20), (200.0, 3)])
def test_drive_counts_are_binomial_per_neuron(rate, n_inputs):
    # A neuron that never decays or spikes adds weight * (events this step) to v each step, so the step-to-step
    # change of v is the event count. It must follow Binomial(n_inputs, rate*dt), a Poisson count would not.
    n, steps, dt = 200, 1500, 0.1
    net = sc.Network(dt=dt, seed=21)
    pop = net.add_population(n, "lif_delta", v_rest=0.0, v_reset=0.0, v_th=1e12, tau_m=1e12, t_ref=0.0)
    net.add_drive(pop, np.arange(n), rate, 1.0, port="v", n_inputs=n_inputs)
    mon = net.monitor_state(pop, "v", np.arange(n))
    net.run(steps * dt)
    v = np.asarray(mon.values)
    counts = np.rint(np.diff(v, axis=0)).astype(int).ravel()
    p = rate * dt / 1000.0
    expected = stats.binom.pmf(np.arange(n_inputs + 1), n_inputs, p) * len(counts)
    observed = np.bincount(np.clip(counts, 0, n_inputs), minlength=n_inputs + 1).astype(float)
    keep = expected >= 10
    O = np.append(observed[keep], observed[~keep].sum())
    E = np.append(expected[keep], expected[~keep].sum())
    if E[-1] < 10:
        O[-2] += O[-1]; E[-2] += E[-1]; O, E = O[:-1], E[:-1]
    p_value = stats.chi2.sf(((O - E) ** 2 / E).sum(), len(O) - 1)
    assert counts.max() <= n_inputs
    assert p_value > 1e-3, f"chi-square p = {p_value:.2g}"
    # neurons share one total per step; their counts must still be uncorrelated
    c = counts.reshape(steps - 1, n)
    off = np.corrcoef(c[:, :50].T)[np.triu_indices(50, 1)]
    assert abs(off.mean()) < 0.01


@pytest.mark.parametrize("model,method", [("lif_cuba", None), ("lif_coba", "euler"), ("lif_delta", None)])
def test_sparse_and_dense_updates_agree(model, method):
    # a network where only a small part is driven at first, so the sparse update has something to skip
    n = 600
    pre, post = sc.random_pairs(n, n, 0.01, np.random.default_rng(4))
    out = {}
    for mode in ("dense", "sparse", "auto"):
        net = sc.Network(dt=0.1, seed=9)
        kw = dict(v_rest=-52.0, v_reset=-52.0, v_th=-45.0, tau_m=20.0, t_ref=2.0, update=mode)
        if model != "lif_delta":
            kw.update(tau_e=5.0)
        if model == "lif_coba":
            kw.update(v_rest=-65.0, v_reset=-65.0, v_th=-50.0, tau_i=10.0, E_e=0.0, E_i=-80.0, method=method)
        pop = net.add_population(n, model, unless_refractory=("v",) if model == "lif_delta" else ("v", "ge"), **kw)
        w = 0.9 if model == "lif_cuba" else (0.25 if model == "lif_coba" else 9.0)
        net.connect(pop, pop, pre, post, w, delay=1.5, port="v" if model == "lif_delta" else "ge")
        net.add_drive(pop, np.arange(25), 300.0, 68.75 if model != "lif_coba" else 0.5,
                      port="v" if model != "lif_coba" else "ge")
        mon = net.monitor_spikes(pop)
        net.run(300.0)
        o = np.lexsort((mon.i, mon.steps))   # the order of ids inside one step depends on the mode
        out[mode] = (mon.steps[o].copy(), mon.i[o].copy())
    assert len(out["dense"][0]) > 50
    for mode in ("sparse", "auto"):
        assert np.array_equal(out["dense"][0], out[mode][0]) and np.array_equal(out["dense"][1], out[mode][1]), mode
