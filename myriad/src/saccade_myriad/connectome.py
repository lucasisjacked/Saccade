"""Turning a table of connections with any kind of neuron ids into index arrays."""
from __future__ import annotations

import numpy as np


class Connectome:
    """ids[k] is the original id of neuron k. pre and post hold indices into ids, one entry per connection,
    and the other columns of the table are kept under their names."""

    def __init__(self, ids, pre, post, columns):
        self.ids, self.pre, self.post, self.columns = ids, pre, post, columns

    @property
    def n(self):
        return len(self.ids)

    def __len__(self):
        return len(self.pre)

    def __getitem__(self, name):
        return self.columns[name]

    def index(self, ids):
        """Indices of the given neuron ids."""
        wanted = np.asarray(ids)
        order = np.argsort(self.ids, kind="stable")
        pos = np.searchsorted(self.ids, wanted, sorter=order)
        pos = np.clip(pos, 0, self.n - 1)
        out = order[pos]
        missing = self.ids[out] != wanted
        if np.any(missing):
            raise KeyError(f"unknown neuron id(s): {np.asarray(wanted)[missing][:5].tolist()}")
        return out.astype(np.int32)

    @classmethod
    def from_edges(cls, pre_ids, post_ids, ids=None, **columns):
        """pre_ids and post_ids can be integers or names. Give ids to fix the neuron order or to keep neurons
        that have no connections; otherwise they are the sorted ids that appear in the table."""
        pre_ids, post_ids = np.asarray(pre_ids), np.asarray(post_ids)
        if len(pre_ids) != len(post_ids):
            raise ValueError("pre and post must have the same length")
        if ids is None:
            ids = np.unique(np.concatenate([pre_ids, post_ids]))
        ids = np.asarray(ids)
        if len(np.unique(ids)) != len(ids):
            raise ValueError("ids must not repeat")
        cols = {k: np.asarray(v) for k, v in columns.items()}
        for k, v in cols.items():
            if len(v) != len(pre_ids):
                raise ValueError(f"column {k!r} has the wrong length")
        out = cls(ids, None, None, cols)
        out.pre, out.post = out.index(pre_ids), out.index(post_ids)
        return out

    @classmethod
    def read(cls, path, pre, post, ids=None):
        """Read a .csv, .tsv or .parquet table. pre and post name the source and target columns."""
        import pandas as pd
        path = str(path)
        if path.endswith(".parquet"):
            table = pd.read_parquet(path)
        else:
            table = pd.read_csv(path, sep="\t" if path.endswith((".tsv", ".tsv.gz")) else ",")
        columns = {c: table[c].to_numpy() for c in table.columns if c not in (pre, post)}
        return cls.from_edges(table[pre].to_numpy(), table[post].to_numpy(), ids=ids, **columns)
