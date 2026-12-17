"""Combined figure: fast simulator vs Brian2 for every v783 experiment."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sim_brian import rates  # noqa: E402

res = pd.read_csv(ROOT / "results" / "fast_vs_brian.csv").set_index("experiment")
order = ["sugarR_v783", "waterR_v783", "sugarR_bitter_v783", "sugarR_ir94e_v783", "JON_all_v783", "JON_CE_v783", "JON_F_v783"]
order = [o for o in order if o in res.index]
fig, axes = plt.subplots(2, 4, figsize=(16, 8.4))
for ax, name in zip(axes.flat, order):
    b = rates(name, n_trials=30)
    f = pd.read_parquet(ROOT / "results" / f"rates_fast_{name}.parquet")
    j = b.join(f, lsuffix="_b", rsuffix="_f", how="outer").fillna(0)
    lim = max(j.rate_hz_b.max(), j.rate_hz_f.max()) * 1.05
    ax.plot([0, lim], [0, lim], color="0.75", lw=1, zorder=0)
    ax.scatter(j.rate_hz_b, j.rate_hz_f, s=7, color="#3b6ea8", alpha=0.7)
    r = res.loc[name]
    ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_aspect("equal")
    ax.set_title(f"{name.replace('_v783', '')}\nr = {r.pearson_r:.4f}, top-20 {int(r.top20_unstimulated_overlap)}/20, "
                 f"{r.readout} {r.readout_hz_brian:.1f} vs {r.readout_hz_fast:.1f} Hz", fontsize=8.5)
    ax.set_xlabel("Brian2 (Hz)", fontsize=8); ax.set_ylabel("fast simulator (Hz)", fontsize=8)
axes.flat[-1].axis("off")
fig.suptitle("Fast simulator vs Brian2, v783, 30 trials each (top-20 counts exclude stimulated neurons)", fontsize=11)
fig.tight_layout(h_pad=3.0)
fig.savefig(ROOT / "figures" / "fast_vs_brian.png", dpi=130)
print("wrote figures/fast_vs_brian.png")
