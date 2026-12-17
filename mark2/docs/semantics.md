# Semantics of Mark II

What Mark II computes, step by step, and every place where a choice was made. These were checked against the C++
that Brian2 2.11.0 generates, and the tests in `tests/test_vs_brian2.py` compare the two directly.

## One time step

Order within a step, the same as Brian2's default:

1. State update of every neuron, using the values from the end of the previous step.
2. Threshold: neurons with `v > v_th` that are not refractory spike.
3. Delivery of spikes whose delay has run out, and of Poisson drives.
4. Reset of the neurons that spiked: `v = v_reset`, and `ge = gi = 0` if `reset_syn` is on.

A spike monitor records at the end of the step. Spike time is `step * dt`, as in Brian2. A state monitor records
after the step; Brian2's StateMonitor records at the start of the step, so entry k of Mark II is entry k+1 of
Brian2.

## Refractory period

A neuron that spikes in step s is refractory for the rest of that step and until step s + n, where
n = `int(t_ref/dt + 1e-3)`, as in Brian2's generated code. With `t_ref = 0` the neuron can receive input again in
the next step. Variables listed in `unless_refractory` do not change while the neuron is refractory.
Input added to such a variable (a synaptic event or a Poisson drive) is also ignored then. Brian2 does the same,
and the Shiu model relies on it: `v` and `g` are both frozen, and a Poisson-driven neuron has `t_ref = 0`.

One consequence: a Poisson drive that always forces a spike gives a spike in at most every second step, because
the step after the spike is still refractory when the drive is added. `tests/test_statistics.py` checks the rate
this gives.

## Update equations

- `lif_delta`: `dv/dt = (v_rest + i_ext - v)/tau_m`, exact for a constant step. Input adds to `v`.
- `lif_cuba`: `dv/dt = (v_rest + i_ext - v + ge + gi)/tau_m`, `dge/dt = -ge/tau_e`, `dgi/dt = -gi/tau_i`, ge and gi in
  mV. Exact (matrix exponential), using the old ge and gi.
- `lif_coba`: `dv/dt = (v_rest + ge*(E_e - v) + gi*(E_i - v) - v)/tau_m`, with dimensionless ge and gi.
  `euler` updates all variables from the old values. `exponential_euler` (Brian2's default) integrates v with the
  conductances held at their old values, and ge, gi decay exactly.

## Synapses and delays

A synapse has a presynaptic neuron, a postsynaptic neuron, a weight, a delay and a target variable (`v`, `ge` or
`gi`). The delay is rounded to `floor(delay/dt + 0.5)` steps. Synapses are stored per delay as compressed rows by
presynaptic neuron. Several synapses between the same pair are allowed and add up. `connect_random` allows
autapses, like Brian2's `connect(p=...)`.

## Poisson drives

`add_drive(pop, ids, rate_hz, weight, port, n_inputs)` adds `weight * k` to the chosen variable of each listed
neuron in each step, where `k` is Binomial(`n_inputs`, `rate*dt`) and independent between neurons and steps.
That is what Brian2's `PoissonInput` does. How it is drawn depends on the case:

- One input per neuron: the number of neurons that get an event is binomial, and which ones is a uniform subset.
- Several inputs per neuron, few events per step: the total is binomial over all inputs, and the inputs that fired
  are drawn one at a time without repeats, which gives exactly Binomial(`n_inputs`, p) per neuron.
- Several inputs per neuron, about one event per neuron per step or more: one uniform number per neuron is
  compared with a table of the binomial distribution. The table stops where the remaining probability is below
  1e-15.

Mark II and Brian2 use different random number generators (xoshiro256** here), so runs with Poisson input are
compared by statistics only.

## Sparse update

At the start of each `run`, the neurons that are not at their resting state (v away from `v_rest + i_ext`, or
ge or gi not zero) form the active set. The update then visits only the active set, and a neuron joins it the
first time it receives input. It stays in the set until the end of that run. `update="auto"` starts sparse when
fewer than a quarter of the neurons are active and goes dense for good once more than half are. The sparse update
needs `v_rest + i_ext < v_th` for every neuron: `update="sparse"` raises an error otherwise, and `"auto"` stays
dense. The spikes are the same in all three modes (`tests/test_statistics.py` checks this for the three models),
but the order of the ids within one step can differ, because the sparse update visits neurons in activation order.

## Not supported

Plasticity, synapse models other than the three above, heterogeneous neuron parameters other than `t_ref` and
`i_ext`, and multi-threading.
