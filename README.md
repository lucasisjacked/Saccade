# Saccade

Saccade is a set of extremely fast computational neuroscience simulators, built for spiking neural networks. Saccade came out of In-Flyght, a project that had to run the whole-brain model of Shiu et al. (2024) thousands of times.

Saccade Myriad is the main version and the one to use. Atlas and Mayflower are the older versions. They are kept in [`legacy/`](legacy/).

| Version | Where | Status |
|---|---|---|
| Saccade Myriad | this folder | Current. You write your own neuron and synapse equations, Brian2 style. |
| Saccade Atlas | [`legacy/atlas/`](legacy/atlas/) | Legacy. A small fixed set of leaky integrate-and-fire neuron types. |
| Saccade Mayflower | [`legacy/mayflower/`](legacy/mayflower/) | Legacy. Runs Shiu et al.'s fly brain model and nothing else. |

## The problem with Brian2

Shiu et al. run their model in Brian2. Brian2 takes equations you input and turns it into code to run them, which is why so many labs use it. A simulator that general can't be built around any one model, and for one fixed job like this it is slow. The fly brain model has 138,639 neurons and 54.5 million synapses. In Brian2's default mode, one 1-second trial took 5.8 to 12.6 s on the 2-core cloud machine used for the timings here. In-Flyght needed thousands of trials with different inputs and different weights, so every sweep meant hours of waiting.

## Saccade Myriad

Myriad takes differential equations written the way Brian2 takes them, writes a C program for that model, compiles it with gcc and runs it from Python. It handles spiking and graded networks. It is an early version and it is not a drop-in replacement for Brian2.

### Install

You need Python 3.10 or newer and gcc.

```bash
pip install .              # from the top of this repo
pip install '.[files]'     # also reads CSV and Parquet connectivity tables
```

### Example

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

[`examples/fly_sugar.py`](examples/fly_sugar.py) is Shiu et al.'s whole-brain fly model written the same way. Run `bash fly/get_data.sh` first to download their code and the FlyWire files (about 370 MB).

### What it takes

- Differential equations, subexpressions, per-neuron and per-synapse variables, and constants.
- Threshold and reset, with a refractory period given as a time, one time per neuron, or a condition.
- The integration methods `exact`, `exponential_euler`, `euler`, `rk2`, `rk4` and `heun`. Noise is written as `xi`.
- Synapses with `on_pre` and `on_post`, a delay per synapse, event-driven variables (as used for STDP) and summed variables (gap junctions and graded synapses).
- Poisson inputs, Poisson groups and fixed lists of input spikes.
- Recording of spikes and state variables.

### What it does not take

- Units. Every number is plain and time is in ms.
- Synaptic differential equations that are not event-driven, or not of the form `(c - x)/tau`.
- Shared variables, user-defined functions, time-varying input arrays and multi-compartment neurons.
- New connections after the first run.
- More than one thread, or a GPU.

### Checked against Brian2

Both simulators are given the same equation strings.

- The test suite has 52 tests. The side-by-side ones cover leaky integrate-and-fire, Izhikevich, adaptive exponential, conductance-based and Hodgkin-Huxley neurons, STDP, and gap junctions with graded synapses. They require identical spikes, and recorded values that agree within 1e-8 (1e-7 for Izhikevich and adaptive exponential, 1e-6 for Hodgkin-Huxley).
- Fruit fly (FlyWire v783, 138,639 neurons, 15,091,983 connections) with a fixed list of input spikes: all 13,468 spikes are identical, and final `v` and `g` are within 2e-12 mV ([`tests/fly_exact.py`](tests/fly_exact.py)).
- *C. elegans* (Cook et al. 2019, 473 cells): a spiking model gave the same 12,005 spikes, and a graded model the same voltages to within 6e-16. The wiring is real. The equations and weights were made up for the test ([`tests/celegans.py`](tests/celegans.py)).

The two can differ in a few places. Their random number generators are different, so runs with noise or Poisson input only agree statistically. Myriad uses glibc's vector versions of `exp`, `log`, `sin`, `cos` and `pow`, which can differ from the scalar ones in the last few bits, so a long run of a chaotic network can drift apart from Brian2. Myriad runs synapse objects in the order they were made, while Brian2 orders them by name.

### Speed

Brian2 2.11.0 in C++ standalone mode against Myriad, one thread each, with `-O3 -march=native` on both. Times are the simulation loop only, as the median of 5 runs, for 1 s of simulated time (gap junctions: 0.5 s, STDP: 10 s). The machine was a shared 2-core cloud VM (Intel Xeon at 2.1 GHz with AVX-512, gcc 13.3). These have not been repeated on a desktop.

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

On the fly brain only a few hundred neurons do anything in a trial. Myriad skips a neuron when an update would leave it exactly as it is, which gives the same result with less work. The last row has that turned off. On Hodgkin-Huxley much of the time goes into `exp`, where Myriad calls the vector version and Brian2's compiled program does not. Izhikevich with long delays is about even because the time there goes into delivering spikes.

Compiling took 4 to 13 s for Brian2 and 0.3 to 1.7 s for Myriad. Myriad reuses the compiled program when the equations have not changed, even if weights or constants have.

Saccade Myriad v2 is currently in testing and will (hopefully) be significantly faster than any other spiking neural network simulator on a single thread CPU across any connectome.

## Legacy versions

Atlas and Mayflower are faster than Brian2 because their neuron types are fixed in the code. They are no longer the versions to use.

Myriad against the two of them, on one core of the same machine, simulation loop only:

| Network | Myriad (s) | Atlas (s) | Mayflower (s) |
|---|---|---|---|
| Vogels-Abbott | 0.052 | 0.047 | fly only |
| Brunel | 0.91 | 0.57 | fly only |
| Current-based, 10,000 neurons | 0.58 | 0.56 | fly only |
| Current-based, 100,000 neurons | 8.07 | 8.42 | fly only |
| Fly brain, seven experiments added up | 2.81 | 5.78 | 5.62 |

On the fly brain Myriad is about twice as fast as both. On the other four networks it is about even with Atlas, except Brunel, where Atlas is about 1.6 times faster.

Both legacy versions were checked against Brian2. Atlas gives identical spike times on 21 small test networks, Mayflower on a two-neuron test, and on the fly brain model both match Brian2's per-neuron firing rates with a correlation of 0.9995 or higher.

### Atlas

A C core called from Python that runs networks of leaky integrate-and-fire neurons (delta, current-based and conductance-based), with a delay on every synapse, Poisson inputs, and spike and state recording. Against Brian2's C++ standalone mode it ran 1.8 to 4.5 times faster on five networks.

```bash
pip install ./legacy/atlas
```

### Mayflower

Shiu et al.'s model written as a compiled numba loop. Against Brian2's default mode, six whole-brain experiments took 6.3 s in total instead of 49.4 s, about 8 times faster. This is a different Brian2 mode from the one Atlas was timed against, so the two speed-ups can't be compared.

```bash
pip install -r legacy/mayflower/requirements.txt
bash fly/get_data.sh
python3 legacy/mayflower/two_neuron_test.py     # spike-for-spike check against Brian2
```

## Tests and benchmarks

```bash
pip install '.[files,test]'
pytest
bash fly/get_data.sh            # only needed for the fly
python3 benchmarks/bench.py va brunel cuba10k cuba100k cobahh izhikevich stdp graded fly fly_every_neuron --repeats 5 --label mymachine
```

## Limitations

Saccade has only been tested on Linux and Windows machines.

## Credit

The model, the connectome files, and the experiment definitions are from Shiu et al. (2024), *Nature* 634, 210-219, https://doi.org/10.1038/s41586-024-07763-9. Their code is at [philshiu/Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model) (MIT license, copy in [`third_party/LICENSE-Shiu`](third_party/LICENSE-Shiu)).

The connectome used is FlyWire (Dorkenwald et al. 2024, *Nature*). Myriad's equation syntax and the reference results are from Brian2 (Stimberg, Brette and Goodman 2019, *eLife* 8:e47314). The worm wiring is from Cook et al. (2019, *Nature* 571, 63-71), read from the copy in OpenWorm's `cect` package.

## License

MIT, see [`LICENSE`](LICENSE).

## AI disclosure

Artificial intelligence tools were used for parts of the development of this tool.
