# Reference inputs

`shiu_v630_sets.json` holds the neuron sets from Shiu et al. (2024) as FlyWire v630 root IDs: sugar, water, bitter, Ir94e, three groups of Johnston's organ neurons, MN9, aBN1 and a few others. They were copied from `figures.ipynb` in the Shiu repo at commit `91bdd1e`. The cell numbers are listed in `src/experiments.py`.

`id_map_v630_to_v783.csv` covers the 5 IDs from those sets that no longer exist in v783. A neuron gets a new root ID when it is proofread. FlyWire's ID lineage service was not reachable when the table was made, so each missing neuron was matched by wiring: the candidates are v783 neurons with a new ID that connect to the same partners, ranked by cosine similarity of their connection vectors. `v783_best` is the top candidate and `v783_second` the runner-up. The best matches score 0.993 to 1.0 and the runner-ups 0.34 to 0.79. `best_cell_type` is the annotated type of the best match.

Of the 5, three fall in the sugar, bitter and JO-CE sets, which are used in the v783 experiments here. The other two (`neu_sugar_left`, `three_inhibitory_0`) are not in any of the seven experiments.
