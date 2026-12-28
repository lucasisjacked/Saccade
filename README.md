# Saccade

Saccade is a set of extremely fast computational neuroscience simulators, built for spiking neural networks. Saccade came out of In-Flyght, a project that had to run the whole-brain model of Shiu et al. (2024) thousands of times.

## The problem with Brian2

Shiu et al. run their model in Brian2. Brian2 takes any equations you write and builds code to run them, which is why so many labs use it. A simulator that general can't be built around any one model, and for one fixed job like this it is slow. The fly brain model has 138,639 neurons and 54.5 million synapses. In Brian2's default mode, one 1-second trial took 5.8 to 12.6 s on the 2-core cloud machine used for the timings here. In-Flyght needed thousands of trials with different inputs and different weights, so every sweep meant hours of waiting.

## What Saccade does differently

Mayflower and Atlas give up generality. The neuron and synapse types are fixed in the code, so each simulator is a compiled loop built around them. Atlas can also update only the neurons that have received input, which matters because only a few hundred of the 138,639 neurons fire at all in a trial.

Both were checked against Brian2. Atlas gives identical spike times on 21 small test networks, Mayflower on a two-neuron test, and on the fly brain model both match Brian2's per-neuron firing rates with a correlation of 0.9995 or higher.

| Version | Folder | What it is for |
|---|---|---|
| Saccade Mayflower | [`mayflower/`](mayflower/) | Running Shiu et al.'s fly brain model many times: stimulation experiments, sensitivity sweeps and changing the weights. It runs that one model and nothing else. |
| Saccade Atlas | [`atlas/`](atlas/) | Running your own networks of leaky integrate-and-fire neurons from Python, from a small fixed set of neuron types. The fly brain model runs on it too. |
| Saccade Myriad | [`myriad/`](myriad/) | Writing your own neuron and synapse equations, Brian2 style. It writes and compiles a C program for them. Early version. |

## Saccade Mayflower

Saccade Mayflower reimplements Shiu et al.'s leaky integrate-and-fire model of the adult fruit fly brain (FlyWire v783 connectome, 138,639 neurons) as a compiled numba event loop. On seven whole-brain experiments its firing rates match Brian2's with a correlation of 0.9995 or higher. On six of them a 1-second trial took 6.3s in total against 49.4s for Brian2, about 8 times faster (5 to 28 times by experiment).

Details, tables and the rest of the caveats are in [`mayflower/README.md`](mayflower/README.md) and [`mayflower/results/README.md`](mayflower/results/README.md).

## Saccade Atlas

Saccade Atlas is a C core called from Python. It runs networks of leaky integrate-and-fire neurons (delta, current-based and conductance-based), with a delay on every synapse, Poisson inputs, and spike and state recording. It is not tied to the fly brain: the fly brain model is one of the five networks it was timed on. On 21 small test networks its spike times and neuron ids are identical to Brian2's.

Against Brian2's C++ standalone mode, one thread each, Atlas ran 1.8 to 4.5 times faster on five networks (4,000 to 138,639 neurons). The average of the five median speed-ups is 3 times (3.1 times if each side's fastest run is used). On the fly brain model, 1s of simulated time took 1.08s against 3.07s for Brian2. Mayflower is still faster than Atlas on that model, as you would expect from a simulator written for one model.

Those timings are for the simulation loop only (building and compiling are left out on both sides) and come from a shared 2-core cloud machine whose results varied by about 40% between identical runs. They have not been repeated on a desktop. Brian2's multi-thread and GPU modes were not timed, and only Linux has been tested. The speed-up figures for Mayflower and Atlas use different Brian2 modes (default runtime mode and C++ standalone), so they should not be compared with each other. Install steps, tables and the rest of the caveats are in [`atlas/README.md`](atlas/README.md).

## Saccade Myriad

Saccade Myriad takes differential equations written the way Brian2 takes them, writes a C program for that model and runs it from Python. With the same input, it gives the same spikes as Brian2 on the fly brain model and on a test model built on the *C. elegans* connectome.

Against Brian2's C++ standalone mode, one thread each, it ran 1.1 to 7.7 times faster on nine networks (1,200 to 138,639 neurons). The top figure is the fly brain, where most of the gain comes from skipping neurons that cannot change. With that turned off it is 2.2 times. These timings come from the same kind of shared cloud machine as the ones above and have not been repeated on a desktop. They were run separately from Atlas's, so the two sets should not be compared. Features, limits and the full table are in [`myriad/README.md`](myriad/README.md).

## Limitations

Saccade has only been tested on Linux machines.

## Credit

The model, the connectome files and the experiment definitions are from Shiu et al. (2024), *Nature* 634, 210-219, https://doi.org/10.1038/s41586-024-07763-9. Their code is at [philshiu/Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model) (MIT license, copy in [`third_party/LICENSE-Shiu`](third_party/LICENSE-Shiu)). The connectome is FlyWire (Dorkenwald et al. 2024, *Nature*).

## License

MIT, see [`LICENSE`](LICENSE).

## AI disclosure

Artificial intelligence tools were used for parts of the development of this tool.
