# Saccade Mark I

A fast simulator for one model: the whole-brain leaky integrate-and-fire model of the adult fruit fly from Shiu et al. (*Nature* 634, 2024). The model gives every synapse in the FlyWire connectome a weight equal to its synapse count times one constant, with the sign set by the predicted neurotransmitter. Shiu et al. run it in Brian2. Mark I runs the same equations as a compiled numba event loop.

It does not run other models. A general-purpose simulator is Mark II.

## What it does

- Reproduces Brian2's output for this model. On seven whole-brain experiments the rates correlate with r of 0.9995 or higher over the neurons active in either run (30 trials each, different random seeds), and the top 20 neurons match, except that one experiment has 19 of 20 because of a tie. A deterministic two-neuron test gives spike times identical to Brian2.
- Runs a 1-second whole-brain trial in 0.3 to 2.6 s. Brian2 takes 5.8 to 12.6 s on the same experiments. Summed over six experiments that is 49.4 s against 6.3 s, about 8 times faster, and 5 to 28 times by experiment.
- Cuts subcircuits (every neuron on a path of at most L synapses between the stimulated and readout neurons). A 3- to 4-hop subcircuit reproduced the whole-brain readout to within 10% (within 2 standard errors for the 1 Hz readout of JON_F) and runs 4 to 40 times more often per minute.
- Takes a function that changes the weights, for sensitivity sweeps and fitting.

Tables and caveats are in [results/README.md](results/README.md).

## Limits

- It runs Shiu et al.'s model only. The equations and the order of the update steps are fixed in code.
- The speed comparison is against Brian2 in its default runtime mode, which is how Shiu's `model.py` runs. Brian2's C++ standalone mode and GPU back ends were not timed.
- The timings are single runs on a 2-core cloud workspace with one core used. Brian2's times depend a lot on whether the machine is busy.
- Agreement with Brian2 is in the means over 30 trials. The random inputs differ, so individual spikes differ.
- It copies a rule from Shiu's model as Brian2 runs it: synaptic input to a neuron is dropped while the neuron is refractory. Without that rule, neurons downstream of the stimulated ones fire 18 to 35% too fast. Real synapses don't work that way, but the aim here is to reproduce Shiu's model.
- Mark I checks that the simulator matches Brian2. It does not test whether the model matches real flies.

## Run it

```bash
pip install -r requirements.txt
bash get_data.sh               # Shiu et al.'s code and the v630 and v783 connectomes, about 370 MB, into data/
```

```python
import sys
sys.path.insert(0, "src")
from sim_fast import load_network, run_trials, rates_from_spikes
from experiments import EXPERIMENTS, MN9

e = EXPERIMENTS["sugarR_v783"]          # sugar neurons stimulated at 150 Hz, v783 connectome
net = load_network("783")               # first call reads the parquet, then caches it in data/cache/
spikes = run_trials(net, e["exc"], n_trials=30, seed=1)
rates = rates_from_spikes(spikes, 30)
print(rates.loc[MN9])                   # MN9, the feeding motor neuron: about 83 Hz
```

The first run of this example takes about 25 s: reading the connectome, compiling with numba, and the 30 trials. Whole-brain trials after that take 0.3 to 2.6 s each.

To repeat the checks (run from this folder):

```bash
python3 src/compare_with_brian.py      # fast simulator vs the saved Brian2 spikes, about 3 minutes
python3 src/subcircuit_check.py        # subcircuits vs whole brain
python3 src/two_neuron_test.py         # needs Brian2; spike steps must match exactly
python3 src/sim_brian.py waterR_v783 --trials 0-2   # run Shiu's model in Brian2 (about 3.5 GB of memory)
```

`compare_with_brian.py` and `subcircuit_check.py` overwrite the CSV files in `results/`, so copy them first if you want to keep the originals.

## Files

| Path | What |
|---|---|
| `src/sim_fast.py` | The simulator. |
| `src/circuits.py` | Subcircuit extraction. |
| `src/experiments.py` | Which neurons are stimulated in each experiment, with the source of each list. |
| `src/sim_brian.py` | A thin wrapper around Shiu et al.'s Brian2 model that runs trials in chunks and saves them. The model code is theirs, imported unchanged. |
| `src/compare_with_brian.py`, `src/subcircuit_check.py`, `src/two_neuron_test.py`, `src/make_figure.py` | The checks and the figure. |
| `reference/` | Neuron sets from Shiu et al. and the table of replaced neuron IDs. See `reference/README.md`. |
| `results/` | Check results, timings, and the Brian2 spikes (`brian2_spikes/`). |
| `figures/` | Fast simulator vs Brian2, and subcircuit readouts. |
| `get_data.sh` | Downloads Shiu et al.'s repo at a pinned commit (`91bdd1e`). |

## Credit

The model, the connectome files and the experiment definitions come from Shiu et al.:

Shiu, P. K. et al. (2024). *Nature* 634, 210-219. https://doi.org/10.1038/s41586-024-07763-9

Their code is at [philshiu/Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model) (MIT license, copy in `../third_party/LICENSE-Shiu`). The connectome is FlyWire: Dorkenwald, S. et al. (2024). Neuronal wiring diagram of an adult brain. *Nature*. Brian2 is Stimberg, M., Brette, R. & Goodman, D. F. M. (2019). *eLife* 8, e47314.
