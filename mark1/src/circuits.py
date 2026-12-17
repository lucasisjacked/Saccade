"""Subcircuit extraction.

A subcircuit for an experiment keeps the stimulated neurons, the readout
neurons, and every neuron that lies on some path from a stimulated neuron to a
readout neuron of at most `max_hops` synapses (a neuron u is kept when
hops(stim -> u) + hops(u -> readout) <= max_hops). Connections are kept only
between kept neurons, so everything outside the subcircuit is silent.

Path length counts any connection regardless of sign or synapse count, so
inhibitory side paths that land on the path are kept too.
"""
from __future__ import annotations

import numpy as np

from sim_fast import Network


def _transpose(net: Network):
    pre = np.repeat(np.arange(net.n), np.diff(net.indptr))
    order = np.argsort(net.indices, kind="stable")
    post_sorted = net.indices[order]
    indptr_t = np.zeros(net.n + 1, dtype=np.int64)
    np.add.at(indptr_t, post_sorted + 1, 1)
    return np.cumsum(indptr_t), pre[order]


def _bfs(indptr, indices, start, max_depth, n):
    dist = np.full(n, np.iinfo(np.int32).max, dtype=np.int64)
    dist[start] = 0
    frontier = np.unique(start)
    for d in range(1, max_depth + 1):
        if frontier.size == 0:
            break
        nbrs = np.concatenate([indices[indptr[i]:indptr[i + 1]] for i in frontier]) if frontier.size else np.empty(0, int)
        nbrs = np.unique(nbrs)
        new = nbrs[dist[nbrs] > d]
        dist[new] = d
        frontier = new
    return dist


_T_CACHE = {}


def path_subcircuit(net: Network, stim_idx, out_idx, max_hops: int) -> np.ndarray:
    """Model indices of neurons on stim -> readout paths of <= max_hops connections."""
    key = id(net)
    if key not in _T_CACHE:
        _T_CACHE[key] = _transpose(net)
    indptr_t, indices_t = _T_CACHE[key]
    df = _bfs(net.indptr, net.indices, np.asarray(stim_idx), max_hops, net.n)
    db = _bfs(indptr_t, indices_t, np.asarray(out_idx), max_hops, net.n)
    keep = np.where(df + db <= max_hops)[0]
    return np.union1d(keep, np.union1d(stim_idx, out_idx))


def subnetwork_structure(net: Network, keep_idx):
    """CSR of the network restricted to keep_idx, plus the index of each kept
    connection in net's arrays, so other weight vectors can be cut the same way
    (for fitting). Returns (keep_idx, indptr, indices, edge_ids)."""
    keep_idx = np.sort(np.asarray(keep_idx))
    new_of = np.full(net.n, -1, dtype=np.int64)
    new_of[keep_idx] = np.arange(keep_idx.size)
    counts = np.diff(net.indptr)[keep_idx]
    starts = net.indptr[keep_idx]
    edges = np.concatenate([np.arange(s, s + c) for s, c in zip(starts, counts)]) if keep_idx.size else np.empty(0, int)
    pre_new = np.repeat(np.arange(keep_idx.size), counts)
    post_new = new_of[net.indices[edges]]
    ok = post_new >= 0
    pre_new, post_new, edges = pre_new[ok], post_new[ok], edges[ok]
    indptr = np.zeros(keep_idx.size + 1, dtype=np.int64)
    np.add.at(indptr, pre_new + 1, 1)
    indptr = np.cumsum(indptr)
    return keep_idx, indptr, post_new.astype(np.int64), edges


def subnetwork(net: Network, keep_idx, weight=None) -> Network:
    """Network restricted to keep_idx (connections among kept neurons only).
    weight: optional full-network weight vector to use instead of net.weight."""
    keep_idx, indptr, indices, edges = subnetwork_structure(net, keep_idx)
    w = (net.weight if weight is None else weight)[edges]
    root_ids = net.root_ids[keep_idx]
    return Network(net.version, keep_idx.size, root_ids, indptr, indices, w,
                   {int(r): i for i, r in enumerate(root_ids)})
