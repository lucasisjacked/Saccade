# Saccade Myriad

A simulator for spiking and graded neural networks that are written as differential equations. You give it the equations as text. It writes a C program for that model, compiles it with gcc and runs it from Python.

Mayflower and Atlas are fast because their neuron types are fixed in the code. Myriad has no fixed types. The equation syntax follows [Brian2](https://briansimulator.org/).

This is an early version. It has been run on Linux with gcc only. It is not a drop-in replacement for Brian2.

## Install

You need Python 3.10 or newer and gcc.

```bash
pip install .              # from this folder
pip install '.[files]'     # also reads CSV and Parquet connectivity tables
```

## Example

```python
import numpy as np
import saccade_myriad as sm

net = sm.Network(dt=0.1, seed=1)                      # times are in ms

G = net.neurons(1000,
                """dv/dt = (I - v)/tau : 1 (unless refractory)
                   I : 1""",
                threshold="v > 1", reset="v = 0", refractory=2, params=dict(tau=10))
G.I = np.linspace(0.9, 1.5, 1000)

S = net.synapses(G, G, "w : 1", on_pre="v += w", delay=1.5)
S.connect(p=0.02)
S.w = 0.01

spikes = net.record_spikes(G)
net.run(500)
print(spikes.count, spikes.i[:5], spikes.t[:5])
```

[`examples/fly_sugar.py`](examples/fly_sugar.py) is Shiu et al.'s whole-brain fly model written the same way.

## What it takes

- Differential equations, subexpressions, per-neuron and per-synapse variables, and constants.
- Threshold and reset, with a refractory period given as a time, one time per neuron, or a condition.
- Integration methods `exact`, `exponential_euler`, `euler`, `rk2`, `rk4` and `heun`. Noise is written as `xi`.
- Synapses with `on_pre` and `on_post`, a delay per synapse, event-driven variables (as used for STDP) and summed variables (gap junctions and graded synapses).
- Poisson inputs, Poisson groups and fixed lists of input spikes.
- Recording of spikes and state variables.

## What it does not take

- Units. Every number is plain and time is in ms.
- Synaptic differential equations that are not event-driven, or not of the form `(c - x)/tau`.
- Shared variables, user-defined functions, time-varying input arrays and multi-compartment neurons.
- New connections after the first run.
- More than one thread, or a GPU.

## Checked against Brian2

The same equation strings are given to both simulators.

- Test suite: 52 tests. The side-by-side ones cover leaky integrate-and-fire, Izhikevich, adaptive exponential, conductance-based and Hodgkin-Huxley neurons, STDP, and gap junctions with graded synapses. They require identical spikes. Recorded values must agree within 1e-8, loosened to 1e-7 for Izhikevich and adaptive exponential and 1e-6 for Hodgkin-Huxley.
- Fruit fly (FlyWire v783, 138,639 neurons, 15,091,983 connections), with a fixed list of input spikes: all 13,468 spikes identical, and final `v` and `g` within 2e-12 mV. [`checks/fly_exact.py`](checks/fly_exact.py)
- *C. elegans* (Cook et al. 2019, 473 cells): a spiking model gave the same 12,005 spikes, and a graded model the same voltages to within 6e-16. The wiring is real. The equations and weights were made up for the test. [`checks/celegans.py`](checks/celegans.py)

Where the two can differ:

- The random number generators are different, so runs with noise or Poisson input agree only statistically.
- `exp`, `log`, `sin`, `cos` and `pow` use the vector versions in glibc, which can differ from the scalar ones in the last few bits. A long run of a chaotic network can drift apart from Brian2 because of this.
- Synapse objects run in the order they were made. Brian2 orders them by name.

## Speed

Brian2 2.11.0 in C++ standalone mode against Myriad, one thread each, with `-O3 -march=native` on both. The times are the simulation loop only, as the median of 5 runs, for 1 s of simulated time (graded: 0.5 s, STDP: 10 s). The machine was a shared 2-core cloud VM (Intel Xeon at 2.1 GHz with AVX-512, gcc 13.3). These have not been repeated on a desktop.

| Network | Neurons | Synapses | Brian2 (s) | Myriad (s) | Brian2 / Myriad |
|---|---|---|---|---|---|
| Vogels-Abbott, conductance synapses | 4,000 | 319,629 | 0.133 | 0.050 | 2.7 |
| Brunel, delta synapses | 5,000 | 2,500,000 | 1.79 | 0.91 | 2.0 |
| Current-based, mixed delays | 10,000 | 1,000,000 | 1.59 | 0.59 | 2.7 |
| Current-based, mixed delays | 100,000 | 10,000,000 | 22.0 | 8.07 | 2.7 |
| Hodgkin-Huxley (COBAHH) | 4,000 | 319,629 | 4.74 | 0.70 | 6.8 |
| Izhikevich, delays of 1 to 20 ms | 10,000 | 1,000,000 | 5.52 | 5.01 | 1.1 |
| STDP | 1,200 | 200,000 | 1.79 | 1.01 | 1.8 |
| Gap junctions and graded synapses | 2,000 | 140,000 | 3.98 | 1.23 | 3.2 |
| Fly brain (Shiu et al.) | 138,639 | 15,091,983 | 2.83 | 0.37 | 7.7 |
| Fly brain, every neuron updated | 138,639 | 15,091,983 | 2.70 | 1.22 | 2.2 |

Two things explain the larger numbers.

On the fly brain, only a few hundred neurons do anything. Myriad skips a neuron when an update would leave it exactly as it is, which gives the same result with less work. The last row has that turned off.

On Hodgkin-Huxley, much of the time goes into `exp`. Myriad calls the vector version and Brian2's compiled program does not.

Izhikevich with long delays is about even. There the time goes into delivering spikes.

Compiling took 4 to 13 s for Brian2 and 0.3 to 1.7 s for Myriad. Myriad reuses the compiled program when the equations have not changed, including when weights or constants have.

To run them:

```bash
pip install '.[files,test]'
bash ../mayflower/get_data.sh                  # only needed for the fly
python3 benchmarks/bench.py va brunel cuba10k cuba100k cobahh izhikevich stdp graded fly fly_every_neuron --repeats 5 --label mymachine
```

The results used above are in [`results/`](results/).

## Tests

```bash
pip install '.[test]'
pytest tests
```

## Credit

The equation syntax and the reference results are from Brian2 (Stimberg, Brette and Goodman 2019, *eLife* 8:e47314). The fly model is from Shiu et al. (2024, *Nature* 634, 210-219), on the FlyWire connectome (Dorkenwald et al. 2024, *Nature*). The worm wiring is from Cook et al. (2019, *Nature* 571, 63-71), read from the copy in OpenWorm's `cect` package.

## License

MIT, see [`LICENSE`](LICENSE).
