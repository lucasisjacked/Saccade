"""Experiment definitions: which neurons get Poisson input, on which connectome.

Every neuron list cites where it came from. Add experiments here, never inline
in a run script, so each saved result can be traced back to its definition.
"""
from __future__ import annotations

import json
from pathlib import Path

_P1 = Path(__file__).resolve().parents[1] / "reference"

# Shiu et al.'s neuron sets as v630 root IDs, copied from figures.ipynb (repo
# commit 91bdd1e): neu_sugar cell 4, neu_bitter / neu_ir94e cell 23,
# neu_water cell 32, neu_JON_CE / neu_JON_F / neu_JON_D_m cell 50,
# neu_sugar_left cell 76, MN9 cell 23, aBN1 cell 62, three_inhibitory cell 70.
SHIU_SETS_V630: dict[str, list[int]] = json.load(open(_P1 / "shiu_v630_sets.json"))

# v630 IDs missing from v783, mapped by wiring similarity (see reference/README.md)
_MAP = {}
_map_file = _P1 / "id_map_v630_to_v783.csv"
if _map_file.exists():
    import csv
    for r in csv.DictReader(open(_map_file)):
        _MAP[int(r["v630_id"])] = int(r["v783_best"])


def to_v783(ids: list[int]) -> list[int]:
    return [_MAP.get(i, i) for i in ids]

# 21 sugar-sensing gustatory receptor neurons (right hemisphere), v630 root IDs.
# Source: Shiu et al. repo, example.ipynb cell 3 (commit 91bdd1e).
SUGAR_V630 = [
    720575940624963786, 720575940630233916, 720575940637568838, 720575940638202345,
    720575940617000768, 720575940630797113, 720575940632889389, 720575940621754367,
    720575940621502051, 720575940640649691, 720575940639332736, 720575940616885538,
    720575940639198653, 720575940620900446, 720575940617937543, 720575940632425919,
    720575940633143833, 720575940612670570, 720575940628853239, 720575940629176663,
    720575940611875570,
]

# MN9 proboscis motor neuron. Source: example.ipynb cell 17 (same ID in v630 and v783).
MN9 = 720575940660219265
# aBN1, antennal grooming brain neuron. Source: figures.ipynb cell 62 (same ID in v630 and v783).
ABN1 = 720575940630907434

JON_ALL_V630 = SHIU_SETS_V630["neu_JON_CE"] + SHIU_SETS_V630["neu_JON_F"] + SHIU_SETS_V630["neu_JON_D_m"]

EXPERIMENTS: dict[str, dict] = {
    # Shiu's own example, exactly as written (150 Hz, 30 trials, v630).
    "sugarR_v630": {
        "connectome": "630",
        "exc": SUGAR_V630,
        "source": "Shiu et al. repo example.ipynb cells 3 and 7",
    },
    # The repo's results/example/sugarR.parquet turned out to match a 200 Hz run,
    # not 150 Hz. These two runs compare
    # neuron by neuron against the saved files at the rates they were made with.
    "sugarR_v630_200Hz": {
        "connectome": "630",
        "exc": SUGAR_V630,
        "params": {"r_poi": ("Hz", 200)},
        "base_seed": 2000,
        "source": "check against results/example/sugarR.parquet",
    },
    "sugarR_v630_100Hz": {
        "connectome": "630",
        "exc": SUGAR_V630,
        "params": {"r_poi": ("Hz", 100)},
        "base_seed": 3000,
        "source": "check against results/example/sugarR_100Hz.parquet (example.ipynb cell 13)",
    },
}

# Paper experiments, run at Shiu's default 150 Hz on both connectomes. v630 is
# the connectome the paper's figures used; v783 uses the same sets with the 5
# missing IDs mapped (reference/id_map_v630_to_v783.csv).
_PAPER = {
    "sugarR": {"exc": SHIU_SETS_V630["neu_sugar"], "readout": [MN9],
               "source": "Shiu et al. 2024 Fig. 1; figures.ipynb cells 4-5"},
    "waterR": {"exc": SHIU_SETS_V630["neu_water"], "readout": [MN9],
               "source": "Shiu et al. 2024 Fig. 4; figures.ipynb cells 32-33"},
    "sugarR_bitter": {"exc": SHIU_SETS_V630["neu_sugar"], "exc2": SHIU_SETS_V630["neu_bitter"],
                      "params": {"r_poi2": ("Hz", 150)}, "readout": [MN9],
                      "source": "Shiu et al. 2024 Fig. 3; figures.ipynb cells 23-24 (sugar + bitter grid, 150/150 Hz point)"},
    "sugarR_ir94e": {"exc": SHIU_SETS_V630["neu_sugar"], "exc2": SHIU_SETS_V630["neu_ir94e"],
                     "params": {"r_poi2": ("Hz", 150)}, "readout": [MN9],
                     "source": "Shiu et al. 2024 Fig. 3; figures.ipynb cells 23, 27 (sugar + Ir94e grid, 150/150 Hz point)"},
    "JON_all": {"exc": JON_ALL_V630, "readout": [ABN1],
                "source": "Shiu et al. 2024 Fig. 5; figures.ipynb cells 50-51"},
    "JON_CE": {"exc": SHIU_SETS_V630["neu_JON_CE"], "readout": [ABN1],
               "source": "Shiu et al. 2024 Fig. 5g; figures.ipynb cells 63-65"},
    "JON_F": {"exc": SHIU_SETS_V630["neu_JON_F"], "readout": [ABN1],
              "source": "Shiu et al. 2024 Fig. 5g; figures.ipynb cells 66-68"},
}
for _i, (_name, _e) in enumerate(_PAPER.items()):
    for _ver in ("630", "783"):
        _key = f"{_name}_v{_ver}"
        if _key in EXPERIMENTS:  # sugarR_v630 already defined above (same thing)
            continue
        _conv = (lambda ids: ids) if _ver == "630" else to_v783
        EXPERIMENTS[_key] = {
            "connectome": _ver,
            "exc": _conv(_e["exc"]),
            **({"exc2": _conv(_e["exc2"])} if "exc2" in _e else {}),
            **({"params": _e["params"]} if "params" in _e else {}),
            "readout": _e["readout"],
            "base_seed": 10000 + 1000 * _i,
            "source": _e["source"],
        }
EXPERIMENTS["sugarR_v630"]["readout"] = [MN9]


def build_params(default_params: dict, overrides: dict) -> dict:
    """Copy Shiu's default_params and apply overrides.

    Overrides are (unit_name, value) pairs, e.g. {"r_poi": ("Hz", 200)}, so the
    experiment table stays plain data. The copy matters: Shiu's notebook edits
    default_params in place, the likely way one of his saved files ended up
    at 200 Hz.
    """
    import brian2
    p = dict(default_params)
    for k, (unit, val) in overrides.items():
        p[k] = val * getattr(brian2, unit)
    return p
