#!/usr/bin/env python3
"""Export the shipped representative duty to solver-context arrays.

Writes outputs/SOLVER_CONTEXT_SHIPPED.npz with keys
``m<mass>_t<trip>_demand`` (20 s blocks, kW) and ``_dt`` (s), and a selection
table outputs/SELECTED_TRIPS.csv.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "representative_duty"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)


def main() -> None:
    arrays = {}
    rows = []
    for mass in (24, 30, 36):
        units = pd.read_csv(DATA / f"representative_duty_{mass}t.csv")
        tr = np.load(DATA / f"traces_{mass}t.npz")
        for _, r in units.iterrows():
            tid = int(r.trip_id)
            arrays[f"m{mass}_t{tid}_demand"] = tr[f"trip_{tid}_demand_kw"]
            arrays[f"m{mass}_t{tid}_dt"] = tr[f"trip_{tid}_dt_s"]
            rows.append({"mass_t": mass, "trip_id": tid, "weight": float(r.weight),
                         "peak1s_kW": float(r.peak1s_kW), "n_blocks": int(r.n_blocks)})
    np.savez_compressed(OUT / "SOLVER_CONTEXT_SHIPPED.npz", **arrays)
    pd.DataFrame(rows).to_csv(OUT / "SELECTED_TRIPS.csv", index=False)
    print(f"wrote {OUT/'SOLVER_CONTEXT_SHIPPED.npz'} ({len(arrays)} arrays)")
    print(f"wrote {OUT/'SELECTED_TRIPS.csv'} ({len(rows)} trips)")


if __name__ == "__main__":
    main()
