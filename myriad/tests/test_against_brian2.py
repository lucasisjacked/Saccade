import numpy as np
import pytest

from both import compare
import models


def test_lif_exact_refractory_delay():
    compare(models.lif(), 200, min_spikes=80)


def test_lif_many_delays_including_zero():
    compare(models.lif(seed=7, delays="many"), 200, min_spikes=80)


@pytest.mark.parametrize("refractory", [None, 0.0, 0.1, 5.0])
def test_lif_refractory_lengths(refractory):
    compare(models.lif(n=120, seed=8, refractory=refractory), 100, min_spikes=30)


@pytest.mark.parametrize("dt", [0.025, 0.5])
def test_lif_other_time_steps(dt):
    compare(models.lif(n=120, seed=9), 100, dt=dt, min_spikes=30)


@pytest.mark.parametrize("method", ["euler", "rk2", "rk4"])
def test_izhikevich(method):
    compare(models.izhikevich(method), 200, min_spikes=100, atol=1e-7)


@pytest.mark.parametrize("method", ["euler", "rk2", "rk4", "exponential_euler"])
def test_adex(method):
    compare(models.adex(method), 200, min_spikes=50, atol=1e-7)


@pytest.mark.parametrize("method", ["exponential_euler", "euler", "rk4"])
def test_conductance_based(method):
    compare(models.coba(method), 200, min_spikes=100)


@pytest.mark.parametrize("method", ["exponential_euler", "rk4"])
def test_hodgkin_huxley(method):
    compare(models.hodgkin_huxley(method), 100, dt=0.05, min_spikes=20, atol=1e-6, rtol=1e-6)


def test_stdp_weights():
    a, b = compare(models.stdp(), 200, min_spikes=5)
    assert np.ptp(a["weights"][0]["w"]) > 0.05


def test_gap_junctions_and_graded_synapses():
    compare(models.gap_and_graded(), 150, min_spikes=50)
