# Mayflower results

Checks of the fast simulator (`src/sim_fast.py`) against Brian2 running Shiu et al.'s model on the FlyWire v783 connectome. The first run was on 2026-11-24, inside the In-Flyght project. On 2026-12-16 the checks were run again from this repo. Every number below came out the same except the timings, which are listed twice in `timing.csv`.

Code: `src/compare_with_brian.py`, `src/subcircuit_check.py`, `src/two_neuron_test.py`. Figures: `figures/fast_vs_brian.png`, `figures/subcircuits.png`. The Brian2 spikes that the fast simulator is compared with are in `brian2_spikes/` (30 trials per experiment).

## Fast simulator vs Brian2

30 trials each, with different random seeds, so the two agree in the means and not spike by spike.

| Experiment | Active neurons | Pearson r | Top 20 (unstimulated) | Within 2 SE | Readout, Brian2 vs fast (Hz) | Spikes per trial, Brian2 vs fast |
|---|---|---|---|---|---|---|
| sugarR | 449 | 0.9998 | 20/20 | 98% | MN9 83.3 vs 83.1 | 13,514 vs 13,510 |
| waterR | 271 | 0.9997 | 20/20 | 94% | MN9 6.4 vs 5.5 | 5,276 vs 5,217 |
| sugarR_bitter | 445 | 0.9997 | 20/20 | 95% | MN9 8.0 vs 7.4 | 13,410 vs 13,506 |
| sugarR_ir94e | 769 | 0.9997 | 20/20 | 97% | MN9 46.2 vs 45.7 | 14,113 vs 14,071 |
| JON_all | 677 | 0.9997 | 19/20 | 95% | aBN1 49.1 vs 49.4 | 28,545 vs 28,515 |
| JON_CE | 439 | 0.9997 | 20/20 | 97% | aBN1 51.2 vs 50.9 | 14,887 vs 14,843 |
| JON_F | 111 | 0.9995 | 20/20 | 95% | aBN1 1.1 vs 1.3 | 9,730 vs 9,750 |

The targets were set before the comparison: Pearson r of at least 0.95 across the neurons active in either run, and the same top 20 neurons. The correlation target is met everywhere (r of 0.9995 or higher). The top 20 matched in six experiments. In JON_all it is 19/20 because Brian2's 20th and 21st neurons, at 63.9 and 62.6 Hz, swap places, which is a tie within trial noise. "Within 2 SE" at about 95% is what pure trial noise gives. The top-20 comparison leaves out the stimulated neurons, which all fire near the input rate in a near-tie. The full table is `fast_vs_brian.csv`.

The fast simulator's rates (`rates_fast_<experiment>_v783.parquet`) came out bit for bit the same on the rerun.

## Speed

Seconds per 1-second whole-brain trial, from `timing.csv`:

| Experiment | Brian2 | Fast | Ratio | Brian2, rerun | Fast, rerun | Ratio, rerun |
|---|---|---|---|---|---|---|
| sugarR | 6.1 | 0.81 | 7.5 | 6.0 | 0.73 | 8.2 |
| waterR | 6.3 | 0.38 | 16.6 | 5.8 | 0.35 | 16.6 |
| sugarR_ir94e | 7.1 | 0.87 | 8.2 | 7.0 | 0.85 | 8.2 |
| JON_F | 8.5 | 0.30 | 28.3 | 7.9 | 0.32 | 24.7 |
| JON_CE | 9.0 | 1.36 | 6.6 | 8.5 | 1.38 | 6.2 |
| JON_all | 12.4 | 2.55 | 4.9 | 12.6 | 2.50 | 5.0 |
| Sum of the six | 49.4 | 6.27 | 7.9 | 47.8 | 6.13 | 7.8 |

- The rerun used one 2-core cloud workspace with one core in use and nothing else running. The first run's Brian2 times are for runs that had the machine to themselves. The timings are single runs, not an average over many.
- Brian2 was run in its default runtime mode (code generation target `auto`), which is how Shiu's `model.py` sets it up. Brian2's C++ standalone mode and GPU back ends were not timed.
- The Brian2 times are per trial and leave out the network build (about 2 s). `sim_brian.py` builds the network once per chunk of trials and resets it between trials. Shiu's own run function builds it again for every trial.
- The first run's Brian2 times were read off the console output while nothing else was running. That log was not kept. The rerun lines are in `brian2_timing_rerun.txt`: 3 fresh trials per experiment.
- A first rerun of 3 trials per experiment took 6 to 75 s per trial. Most likely Brian2 was compiling its generated code during those runs, since the same experiments on fresh trials a few minutes later took 5.8 to 12.6 s. The rerun numbers above are from those second runs.
- Brian2 runs that shared the machine with other jobs were much slower (up to 52 s per trial in the first run). The comparison only means something when each simulator has the machine to itself.
- sugarR_bitter is not in the table because its Brian2 time with the machine to itself was not recorded.
- Fast simulator timings are from `compare_with_brian.py`, which times 30 trials per experiment. The network loads from cache in 0.1 s.

## Subcircuits vs whole brain

A subcircuit keeps the stimulated neurons, the readout neuron, and every neuron on a path between them of at most L synapses (`src/circuits.py`). Everything outside it stays silent. L was grown from 3 until the readout was within 10% of the whole-brain rate (fast simulator, 30 trials).

| Experiment | L | Neurons | Connections | Readout, whole vs subcircuit (Hz) | Error | Runs per minute, whole brain → subcircuit |
|---|---|---|---|---|---|---|
| sugarR | 3 | 446 | 24,347 | MN9 82.9 vs 86.03 | 3.8% | 70 → 2,823 |
| waterR | 4 | 3,258 | 315,568 | MN9 5.77 vs 6.3 | 9.2% | 171 → 852 |
| sugarR_bitter | 4 | 4,501 | 465,072 | MN9 9.07 vs 8.7 | 4.0% | 121 → 472 |
| sugarR_ir94e | 4 | 4,250 | 425,259 | MN9 46.13 vs 46.6 | 1.0% | 70 → 462 |
| JON_all | 3 | 1,386 | 77,887 | aBN1 49.83 vs 49.47 | 0.7% | 24 → 871 |
| JON_CE | 3 | 1,078 | 57,524 | aBN1 51.13 vs 51.33 | 0.4% | 43 → 1,341 |
| JON_F | 3 | 650 | 25,371 | aBN1 1.2 vs 0.87 | 27.8% (within 2 SE) | 199 → 2,418 |

The subcircuits run 4 to 40 times more often per minute than the whole brain. The rerun gave the same neurons, connections and readout rates. The runs-per-minute numbers moved by up to about 25% between runs (for example, 70 and 88 whole-brain runs per minute for sugarR). The full table, including the rows for L = 3 that missed the target, is `subcircuits.csv`.

The 10% target is a starting point, not a rule from a paper. For JON_F the readout (aBN1) fires at about 1 Hz, where 10% (0.1 Hz) is far below trial noise (SE about 0.2 Hz over 30 trials). There the criterion is "within 2 standard errors", which L = 3 meets.

## How the fast simulator works, and the one thing that mattered

It follows Brian2's per-step schedule (dt = 0.1 ms; state update, threshold, synapses, reset), with the exact solution of Shiu's linear equations, a 22-step refractory period (none for stimulated neurons), and an 18-step delay buffer. Only neurons that have received input are updated. A neuron at rest with no input stays exactly at rest, so skipping it changes nothing.

In Shiu's model as Brian2 runs it, synaptic input to a neuron is discarded while that neuron is refractory and in the step it spikes. The cause is the `(unless refractory)` flag on g in Shiu's equations. Removing the flag lets the input through (tested). A first version of the fast simulator without this rule fired 18 to 35% too fast in neurons directly downstream of the stimulated ones. With the rule, a deterministic two-neuron test (`src/two_neuron_test.py`) gives spike times identical to Brian2 at every weight tested (5, 10, 20, 40 and 80 synapses).

This is a property of Shiu's published model, so Mayflower copies it. It is also a modeling choice: real synapses don't stop delivering current while the target is refractory.
