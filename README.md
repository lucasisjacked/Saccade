# Saccade

Saccade is an extremley fast set computational neuroscience simulators. Saccade came out of In-Flyght, a project that had to run the whole-brain model of Shiu et al. (2024) thousands of times.

| Version | Folder | State |
|---|---|---|
| Saccade Mayflower | [`mark1/`](mark1/) | Runs one model, the whole-brain model of Shiu et al. (2024). |
| Saccade Atlas | [`mark2/`](mark2/) | Runs a fixed set of integrate-and-fire models, checked against Brian2 and run on the same fly brain model. |
| Saccade Myriad | none yet | In progress. Planned to take any differential equation and run any connectome. |

## Saccade Mayflower

Saccade Mayflower reimplements Shiu et al.'s leaky integrate-and-fire model of the adult fruit fly brain (FlyWire v783 connectome, 138,639 neurons) as a compiled numba event loop. On seven whole-brain experiments its firing rates match Brian2's with a correlation of 0.9995 or higher. On six of them a 1-second trial took 6.3 s in total against 49.4 s for Brian2, about 8 times faster (5 to 28 times by experiment).

That comparison is against Brian2's default runtime mode, for this one model only, from single timed runs on a 2-core cloud workspace. Brian2's C++ standalone mode and GPU back ends were not timed. Details, tables and the rest of the caveats are in [`mark1/README.md`](mark1/README.md) and [`mark1/results/README.md`](mark1/results/README.md).

## Credit

The model, the connectome files and the experiment definitions are from Shiu et al. (2024), *Nature* 634, 210-219, https://doi.org/10.1038/s41586-024-07763-9. Their code is at [philshiu/Drosophila_brain_model](https://github.com/philshiu/Drosophila_brain_model) (MIT license, copy in [`third_party/LICENSE-Shiu`](third_party/LICENSE-Shiu)). The connectome is FlyWire (Dorkenwald et al. 2024, *Nature*). This is not an official release from the Shiu lab.

## License

MIT, see [`LICENSE`](LICENSE).

## AI disclosure

Artificial intelligence tools were used for parts of the development of this tool.
