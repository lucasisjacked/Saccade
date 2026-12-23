# Saccade Atlas

A simulator for networks of leaky integrate-and-fire neurons. The core is C, called from Python with ctypes. It
runs a fixed set of neuron models on one thread and is checked against Brian2 on spike times, on state traces,
and on large networks. The aim is to be 2 to 3 times faster than Brian2's C++ standalone mode on the same network.

Saccade Mayflower (`../mayflower/`) is the simulator written only for the Shiu et al. fly brain model. Atlas
is the general version: the same fly brain model runs through its normal interface, with no model-specific code.

Status: version 0.1.0. Tested on Linux only.

## Install

    pip install .

This compiles `csrc/saccade_core.c` with the system C compiler. The default flags include `-march=native`, so the
built library may not run on another machine. To build for any x86-64 machine:

    SACCADE_CFLAGS="-O3 -ffast-math -fno-finite-math-only" pip install .

Without installing, `PYTHONPATH=src python3 ...` also works; the core is compiled on first import.
The tests need `pytest`, `scipy` and `brian2`.

## Example

    import numpy as np
    import saccade_atlas as sc

    net = sc.Network(dt=0.1, seed=1)                      # ms
    pop = net.add_population(4000, "lif_coba", v_rest=-49, v_reset=-60, v_th=-50, tau_m=20,
                             tau_e=5, tau_i=10, E_e=0, E_i=-80, t_ref=5, method="euler")
    net.connect_random(pop, pop, p=0.02, weight=0.4, port="ge")
    net.add_drive(pop, np.arange(4000), rate_hz=500, weight=0.2, port="ge")
    mon = net.monitor_spikes(pop)
    net.run(1000.0)                                       # ms; returns the seconds the loop took
    print(mon.count, "spikes")

Units are milliseconds, millivolts and hertz everywhere.

## What it does

- Models: `lif_delta` (input jumps v), `lif_cuba` (exponential currents ge and gi in mV, exact update),
  `lif_coba` (conductances with reversal potentials; `euler` or `exponential_euler`).
- Refractory periods per neuron, with the choice of which variables freeze while refractory (`unless_refractory`),
  as in Brian2. Optional reset of ge and gi at a spike (`reset_syn`).
- Synapses between populations with a weight and a delay per synapse, onto `v`, `ge` or `gi`.
- Poisson groups, spike-train groups, and Poisson drives onto chosen neurons with any number of inputs per neuron.
- Spike monitors and state monitors. `Network.reset(seed)` returns to time zero for repeated trials.
- A sparse update mode that only visits neurons that have received input, which is what makes whole-brain
  models with a few hundred active neurons fast. `update="auto"` switches by itself.

Details of the exact step order and of every place where a choice had to be made are in `docs/semantics.md`.

## How it was checked

- `tests/test_vs_brian2.py`: 21 small networks run in Brian2 and in Atlas. Spike times and neuron ids are
  identical, and state traces agree to 1e-9 (1e-8 for COBA). They cover the refractory variants, reset of ge and
  gi, delta, CUBA and COBA, zero delay, and a different dt.
- `tests/test_statistics.py`: the binomial sampler against the exact distribution, Poisson group rate and Fano
  factor, Poisson drive rates and per-neuron count distribution, and that `reset` repeats a run.
- Large networks, compared with Brian2 standalone (`benchmarks/`): the Vogels-Abbott network gives exactly the
  same spike count; the random networks give totals within three standard deviations of Atlas's spread over
  seeds. Atlas and Brian2 use different random number generators, so networks with random elements are
  compared by statistics, not spike by spike.
- Fly brain (Shiu et al., v783 connectome, sugar-sensing experiment, 30 trials): per-neuron mean rates agree
  with Shiu's own Brian2 trials with r = 0.9997 and with Mayflower with r = 0.9998. The feeding readout neuron
  (MN9) fires at 82.6 Hz in Atlas, 83.3 Hz in Brian2 and 84.1 Hz in Mayflower.

## Speed

One thread each, simulation loop only (code generation, compilation and network building are left out on both
sides), spike monitor on in both. Atlas and Brian2 runs alternate. Seconds, median with the range over
repeats. The last column compares the fastest run on each side, which is closer to an unloaded machine. A
speed-up is only listed where the spike statistics agree.

| network | neurons | synapses | Brian2 standalone | Atlas | speed-up, medians | speed-up, fastest runs |
|---|---|---|---|---|---|---|
| Vogels-Abbott, COBA | 4,000 | 320 thousand | 0.109 (0.106 to 0.112) | 0.040 (0.039 to 0.044) | 2.7x | 2.7x |
| Brunel, delta, 400 Poisson inputs per neuron | 5,000 | 2.5 million | 2.06 (1.87 to 2.22) | 0.455 (0.441 to 0.470) | 4.5x | 4.2x |
| random CUBA, heterogeneous delays | 10,000 | 1 million | 1.19 (1.16 to 1.46) | 0.647 (0.461 to 0.662) | 1.8x | 2.5x |
| random CUBA, heterogeneous delays | 100,000 | 10 million | 21.9 (18.6 to 23.6) | 7.1 (7.1 to 14.2) | 3.1x | 2.6x |
| fly brain, sugar experiment | 138,639 | 54.5 million | 3.07 (2.30 to 3.39) | 1.08 (0.65 to 1.35) | 2.8x | 3.5x |

These numbers come from a shared 2-core cloud machine (Intel Xeon 2.3 GHz, gcc 13.3, Brian2 2.11.0; 5 repeats,
3 for the 100,000-neuron network, 7 for the 10,000-neuron one and 10 for the fly brain). That machine is noisy:
the same Atlas run on the 10,000-neuron network took between 0.46 and 0.87 s on different occasions, with
identical code. The medians therefore carry an uncertainty of about 40%, and the goal of 2 to 3 times faster is
met on four of five networks by the medians and on all five by the fastest runs. The numbers have not been repeated
on a desktop machine. The random networks are the ones in `benchmarks/networks.py`.

To rerun: `python3 benchmarks/bench_vs_brian2.py va brunel cuba10k cuba100k --repeats 5 --label mymachine`.
The fly brain row also needs the data files from the Shiu et al. repository: run `bash ../mayflower/get_data.sh` first, then see `benchmarks/fly_brain.py`.

Mayflower is still faster than Atlas on the fly brain model (0.57 s against 0.64 s per trial in a run on the same
machine), as expected for a simulator written for one model.

## Limits

- One thread. Nothing here says how it compares with multi-threaded Brian2.
- Linux is the only system it has been built and run on. Windows and macOS are untested.
- Only the models above. Plasticity, other synapse shapes and custom equations are not supported.
- At most 2^30 time steps per network, and all projections must be added before the first `run`.
- Built with `-ffast-math`. Floating-point results can differ from Brian2 in the last digits; the tests set the
  tolerances.
- The Poisson drive with several inputs per neuron draws counts from a table that stops where the tail
  probability is below 1e-15.

## Credit

The fly brain model, parameters and connectome files used in the fly brain check are from Shiu et al., "A
Drosophila computational brain model reveals sensorimotor processing", Nature 634, 210-219 (2024), and the
repository https://github.com/philshiu/Drosophila_brain_model (MIT license, copy in `../third_party/LICENSE-Shiu`).
Those files are not copied here.
The semantics Atlas reproduces are those of Brian2 (Stimberg, Brette and Goodman, "Brian 2, an intuitive and
efficient neural simulator", eLife 8:e47314, 2019), which is also the reference in every comparison.

## License

MIT. See `LICENSE`.
