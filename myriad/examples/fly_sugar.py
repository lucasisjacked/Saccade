"""Shiu et al.'s whole-brain fly model, with the sugar neurons driven at 150 Hz, written as equations.

    bash ../mayflower/get_data.sh        # their code and the FlyWire files, about 370 MB
    pip install -e '.[files]'
    python3 examples/fly_sugar.py
"""
import os
import sys

import numpy as np
import pandas as pd

import saccade_myriad as sm

root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "mayflower")
data = os.path.join(root, "data", "Drosophila_brain_model")
sys.path.insert(0, os.path.join(root, "src"))
from experiments import EXPERIMENTS, MN9                                   # noqa: E402

completeness = pd.read_csv(os.path.join(data, "Completeness_783.csv"), index_col=0)
connections = pd.read_parquet(os.path.join(data, "Connectivity_783.parquet"))
index = {int(root_id): k for k, root_id in enumerate(completeness.index)}
sugar = np.array([index[x] for x in EXPERIMENTS["sugarR_v783"]["exc"]])

net = sm.Network(dt=0.1, seed=1)                                           # times are in ms

brain = net.neurons(
    len(completeness),
    """dv/dt = (v_0 - v + g)/t_mbr : 1 (unless refractory)
       dg/dt = -g/tau : 1 (unless refractory)
       rfc : 1""",
    threshold="v > v_th", reset="v = v_rst; g = 0", refractory="rfc", method="exact",
    params=dict(v_0=-52, v_rst=-52, v_th=-45, t_mbr=20, tau=5))
brain.v = -52
rfc = np.full(len(completeness), 2.2)
rfc[sugar] = 0                                                             # as in their model
brain.rfc = rfc

synapses = net.synapses(brain, brain, "w : 1", on_pre="g += w", delay=1.8)
synapses.connect(connections["Presynaptic_Index"], connections["Postsynaptic_Index"])
synapses.w = 0.275 * connections["Excitatory x Connectivity"].to_numpy()

net.poisson_input(brain, "v", rate=150, weight=0.275 * 250, ids=sugar)
spikes = net.record_spikes(brain)
net.run(1000)

print(f"{spikes.count:,} spikes from {len(np.unique(spikes.i)):,} neurons in {net.last_run_seconds:.2f} s")
print(f"MN9, the feeding motor neuron: {np.sum(spikes.i == index[MN9])} Hz")
