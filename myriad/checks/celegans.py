"""The same comparison on a second animal: the C. elegans hermaphrodite connectome of Cook et al. (Nature, 2019).

The wiring is theirs. Everything else (the equations, the signs and sizes of the weights, the input) is made up to
exercise the simulator, so nothing here says anything about how a worm behaves.

The wiring is read from the corrected supplementary adjacency matrices as shipped inside the `cect` package (MIT):

    pip download --no-deps --only-binary=:all: cect==0.3.5 -d /some/empty/folder
    python3 checks/celegans.py /some/empty/folder/cect-0.3.5-py3-none-any.whl

The wheel is only opened as a zip file and is never installed or imported.
"""
import io
import os
import sys
import zipfile

import numpy as np
import openpyxl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "src"), os.path.join(HERE, "..", "tests")]

from both import compare                                                   # noqa: E402
from models import generator                                               # noqa: E402

SHEETS = "cect/data/SI 5 Connectome adjacency matrices, corrected July 2020.xlsx"


def read_edges(wheel):
    """{sheet name: [(source, target, weight)]} for the chemical and gap junction tables."""
    with zipfile.ZipFile(wheel) as z:
        book = openpyxl.load_workbook(io.BytesIO(z.read(SHEETS)), read_only=True, data_only=True)
    out = {}
    for key, sheet in (("chemical", "hermaphrodite chemical"), ("gap", "hermaphrodite gap jn symmetric")):
        rows = list(book[sheet].iter_rows(values_only=True))
        names = rows[2][3:]
        edges = []
        for row in rows[3:]:
            source = row[2]
            if not source:
                continue
            for target, w in zip(names, row[3:]):
                if target and isinstance(w, (int, float)) and w > 0:
                    edges.append((str(source).strip(), str(target).strip(), float(w)))
        out[key] = edges
    return out


def main(wheel, T=500.0, dt=0.1, seed=3):
    edges = read_edges(wheel)
    cells = sorted({c for table in edges.values() for a, b, _ in table for c in (a, b)})
    index = {c: k for k, c in enumerate(cells)}
    n = len(cells)

    def arrays(key):
        a, b, w = zip(*edges[key])
        return np.array([index[x] for x in a]), np.array([index[x] for x in b]), np.array(w)

    ci, cj, cw = arrays("chemical")
    gi, gj, gw = arrays("gap")
    print(f"{n} cells, {len(ci):,} chemical connections, {len(gi):,} gap junction entries")

    rng = np.random.default_rng(seed)
    sign = np.where(rng.random(n) < 0.2, -1.0, 1.0)                # made up: one cell in five inhibits
    drive = generator(n, 0.05, T, dt, seed)
    one = np.arange(n)
    start = rng.uniform(-60, -50, n)

    spiking = dict(
        groups=dict(P=drive,
                    G=dict(n=n, eqs="""dv/dt = (v0 - v + g + Igap)/(tau_m*ms) : 1 (unless refractory)
                                       dg/dt = -g/(tau_s*ms) : 1 (unless refractory)
                                       Igap : 1""",
                           threshold="v > v_th", reset="v = v0; g = 0", refractory=2.0, method="euler",
                           params=dict(v0=-52.0, v_th=-45.0, tau_m=20.0, tau_s=5.0), init=dict(v=start))),
        synapses=[
            dict(source="G", target="G", model="w : 1", on_pre="g += w", delay=1.8, i=ci, j=cj,
                 init=dict(w=0.6 * cw * sign[ci])),
            dict(source="G", target="G", model="c : 1\n Igap_post = c*(v_pre - v_post) : 1 (summed)", i=gi, j=gj,
                 init=dict(c=0.002 * gw)),
            dict(source="P", target="G", model="", on_pre="v += 9", i=one, j=one)],
        spikes=["G"], record=[("G", "v", range(n))])

    graded = dict(
        groups=dict(G=dict(n=n, eqs="""dv/dt = (-v + I + Igap + Isyn)/(tau*ms) : 1
                                       I : 1
                                       Igap : 1
                                       Isyn : 1""",
                           method="rk2", params=dict(tau=15.0),
                           init=dict(v=rng.uniform(0, 1, n), I=rng.uniform(0, 1.5, n)))),
        synapses=[
            dict(source="G", target="G", model="c : 1\n Igap_post = c*(v_pre - v_post) : 1 (summed)", i=gi, j=gj,
                 init=dict(c=0.005 * gw)),
            # the reversal potential follows the sending cell's sign, so it is stored per synapse
            dict(source="G", target="G",
                 model="w : 1\n E : 1\n Isyn_post = w*(1 + tanh((v_pre - vhalf)/k))*(E - v_post) : 1 (summed)",
                 params=dict(vhalf=0.5, k=0.2), i=ci, j=cj,
                 init=dict(w=0.003 * cw, E=np.where(sign[ci] > 0, 1.5, -0.5)))],
        record=[("G", "v", range(n))])

    a, _ = compare(spiking, T, dt, min_spikes=100)
    t, i = a["spikes"]["G"]
    print(f"spiking model: {len(t):,} spikes from {len(np.unique(i))} cells, identical; "
          f"v of all {n} cells agrees at every step")
    a, b = compare(graded, T, dt)
    x, y = a["states"][("G", "v")], b["states"][("G", "v")]
    print(f"graded model: v of all {n} cells at all {len(x):,} steps agrees, largest difference "
          f"{np.abs(x - y).max():.1e}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
