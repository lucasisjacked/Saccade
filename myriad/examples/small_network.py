"""A thousand leaky integrate-and-fire neurons with random connections."""
import numpy as np

import saccade_myriad as sm

net = sm.Network(dt=0.1, seed=1)                      # times are in ms

G = net.neurons(1000,
                """dv/dt = (I - v)/tau : 1 (unless refractory)
                   I : 1""",
                threshold="v > 1", reset="v = 0", refractory=2, params=dict(tau=10))
G.I = np.linspace(0.9, 1.5, 1000)                     # a different drive for every neuron

S = net.synapses(G, G, "w : 1", on_pre="v += w", delay=1.5)
S.connect(p=0.02)
S.w = 0.01

spikes = net.record_spikes(G)
voltage = net.record(G, "v", [999])
net.run(500)

print(f"{spikes.count:,} spikes, {net.last_run_seconds*1000:.0f} ms to simulate half a second")
print(f"voltage trace of neuron 999: {voltage.values.shape[0]:,} samples")
