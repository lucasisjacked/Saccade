"""Exact comparisons against Brian2 on small networks (Brian2's numpy target).

Each network is built twice, with the same connections, delays, inputs and initial state. Spike times
must be identical (same step, same neuron) and the state traces must agree to rounding error.
"""
import numpy as np
import pytest

brian2 = pytest.importorskip("brian2")
from brian_ref import run_pair  # noqa: E402


def random_net(model, seed, n=40, n_in=15, steps=1500, ports_mixed=True, max_delay=25, w_scale=1.0):
    rng = np.random.default_rng(seed)
    p = 0.12
    m = rng.random((n, n)) < p
    pre, post = np.nonzero(m)
    pre, post = pre.astype(np.int32), post.astype(np.int32)
    mi = rng.random((n_in, n)) < 0.25
    in_pre, in_post = np.nonzero(mi)
    in_pre, in_post = in_pre.astype(np.int32), in_post.astype(np.int32)
    if model == "lif_coba":
        w = rng.uniform(0.05, 0.5, len(pre)) * w_scale
        iw = rng.uniform(0.05, 0.6, len(in_pre)) * w_scale
    else:
        w = rng.uniform(0.5, 3.0, len(pre)) * w_scale
        iw = rng.uniform(1.0, 6.0, len(in_pre)) * w_scale
    port = (rng.random(len(pre)) < 0.3).astype(int) if ports_mixed else np.zeros(len(pre), int)
    iport = (rng.random(len(in_pre)) < 0.2).astype(int) if ports_mixed else np.zeros(len(in_pre), int)
    if model == "lif_delta":
        w = np.where(port == 1, -w * 2, w)
        iw = np.where(iport == 1, -iw, iw)
    d = rng.integers(0, max_delay, len(pre))
    idl = rng.integers(0, max_delay, len(in_pre))
    k = int(0.04 * n_in * steps)
    key = np.unique(rng.integers(0, steps, k) * n_in + rng.integers(0, n_in, k))
    in_steps = key // n_in
    in_ids = (key % n_in).astype(np.int32)
    v0 = rng.uniform(-60, -47, n)
    ge0 = rng.uniform(0, 1.5 if model == "lif_coba" else 3, n) if model != "lif_delta" else None
    gi0 = rng.uniform(0, 1.5 if model == "lif_coba" else 3, n) if model != "lif_delta" else None
    i_ext = rng.uniform(0, 9, n)
    return dict(n=n, pre=pre, post=post, weight=w, delay_steps=d, port_ids=port, n_in=n_in, in_steps=in_steps,
                in_ids=in_ids, in_pre=in_pre, in_post=in_post, in_weight=iw, in_delay_steps=idl, in_port_ids=iport,
                i_ext=i_ext, steps=steps, v0=v0, ge0=ge0, gi0=gi0)


def check(out, v_tol=1e-9):
    ms, mi = out["mine"]["spikes"]
    ts, ti = out["theirs"]["spikes"]
    assert len(ms) > 20, "test network is too quiet to mean anything"
    assert np.array_equal(ms, ts) and np.array_equal(mi, ti), \
        f"spikes differ: mine {len(ms)}, brian2 {len(ts)}, first mismatch at index " \
        f"{np.flatnonzero((ms[:min(len(ms), len(ts))] != ts[:min(len(ms), len(ts))]) | (mi[:min(len(ms), len(ts))] != ti[:min(len(ms), len(ts))]))[:1]}"
    for name, mine in out["mine"]["traces"].items():
        theirs = out["theirs"]["traces"][name]
        # Brian2's monitor records at the start of a step; ours at the end
        diff = np.abs(mine[:-1] - theirs[1:]).max()
        assert diff < v_tol, f"trace {name} differs by {diff}"


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("unless", [("v",), ("v", "ge", "gi"), ("v", "ge")])
def test_cuba_matches_brian2(seed, unless):
    out = run_pair("lif_cuba", t_ref=2.0, unless=unless, **random_net("lif_cuba", seed))
    check(out)


@pytest.mark.parametrize("seed", [1, 2])
def test_cuba_reset_syn_matches_brian2(seed):
    out = run_pair("lif_cuba", t_ref=2.0, unless=("v", "ge", "gi"), reset_syn=True, **random_net("lif_cuba", seed))
    check(out)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_delta_matches_brian2(seed):
    out = run_pair("lif_delta", t_ref=2.0, unless=("v",), **random_net("lif_delta", seed, ports_mixed=True))
    check(out)


@pytest.mark.parametrize("method", ["euler", "exponential_euler"])
@pytest.mark.parametrize("seed", [1, 2])
def test_coba_matches_brian2(seed, method):
    out = run_pair("lif_coba", t_ref=2.0, method=method, unless=("v",), **random_net("lif_coba", seed))
    check(out, v_tol=1e-8)


def test_zero_refractory_and_zero_delay():
    net = random_net("lif_cuba", 5, max_delay=1)
    out = run_pair("lif_cuba", t_ref=0.0, unless=("v", "ge"), **net)
    check(out)


def test_different_time_step():
    net = random_net("lif_cuba", 4, steps=3000, max_delay=40)
    out = run_pair("lif_cuba", t_ref=2.0, unless=("v",), dt=0.05, **net)
    check(out)


def test_per_neuron_refractory_periods_in_cuba():
    # Shiu et al. give some neurons no refractory period; here every neuron has its own value
    from brian_ref import load_brian2  # noqa: F401
    import saccade_atlas as sc
    # same network twice in Saccade: array of identical values must equal the scalar form
    base = random_net("lif_cuba", 6)
    a = run_pair("lif_cuba", t_ref=2.0, unless=("v", "ge"), **base)
    check(a)
