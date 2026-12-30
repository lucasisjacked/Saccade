# Deterministic two-neuron test: neuron A driven every other step, A -> B with several weights.
# Brian2 (Shiu equations) and sim_fast.py must give identical spike steps. Needs the data files
# (bash fly/get_data.sh):  python3 legacy/mayflower/two_neuron_test.py
import sys, math
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[1] / 'fly' / 'data' / 'Drosophila_brain_model'))
import numpy as np
from brian2 import NeuronGroup, Synapses, PoissonInput, SpikeMonitor, StateMonitor, Network, ms, mV, Hz, prefs
from model import default_params as P
from sim_fast import _run, PARAMS
def brian(wA, n_ms=50):
    neu = NeuronGroup(2, model=P['eqs'], method='linear', threshold=P['eq_th'], reset=P['eq_rst'], refractory='rfc', namespace=P)
    neu.v = P['v_0']; neu.g = 0; neu.rfc = P['t_rfc']
    syn = Synapses(neu, neu, 'w : volt', on_pre='g += w', delay=P['t_dly']); syn.connect(i=[0], j=[1]); syn.w = wA * P['w_syn']
    p = PoissonInput(target=neu[0:1], target_var='v', N=1, rate=10000*Hz, weight=P['w_syn']*P['f_poi']); neu[0:1].rfc = 0*ms
    mon = SpikeMonitor(neu); st = StateMonitor(neu, ['v','g'], record=[1])
    net = Network(neu, syn, p, mon, st); net.run(n_ms*ms)
    tr = mon.spike_trains()
    return (np.round(np.array(tr[0]/ms)/0.1).astype(int), np.round(np.array(tr[1]/ms)/0.1).astype(int), np.array(st.v[0]/mV))
def fast(wA, n_ms=50):
    indptr = np.array([0,1,1]); indices = np.array([1]); weight = np.array([wA*0.275])
    dt=0.1; tm, ts = 20.0, 5.0
    n_steps = int(n_ms/dt)
    no_ext = (np.zeros(n_steps + 1, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0), np.empty(0, dtype=np.int64))
    idx, step, _ = _run(indptr, indices, weight, 2, np.array([0]), np.empty(0, dtype=np.int64), 1.0, 0.0, 68.75,
                        -52.0, -52.0, -45.0, math.exp(-dt/tm), math.exp(-dt/ts), ts/(ts-tm), 22, 18, n_steps, 1,
                        *no_ext, 3)
    return step[idx==0], step[idx==1]
ok = True
for wA in [5, 10, 20, 40, 80]:
    a_b, b_b, vtrace = brian(wA); a_f, b_f = fast(wA)
    same_a, same_b = np.array_equal(a_b, a_f), np.array_equal(b_b, b_f)
    ok &= same_a and same_b
    print(f'w={wA:3d} syn | A spikes brian {len(a_b)} fast {len(a_f)} same={same_a} | B spikes brian {len(b_b)} fast {len(b_f)} same={same_b} first B: brian {b_b[:4]} fast {b_f[:4]}')
print('PASS: identical spike steps' if ok else 'FAIL: spike steps differ')
sys.exit(0 if ok else 1)

