#!/usr/bin/env python3
"""Validate the representative-duty package (20 s blocks, weights, peaks)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "representative_duty"


def expected() -> dict[int, tuple[int, float]]:
    man = json.loads((DATA / "DATA_MANIFEST.json").read_text(encoding="utf-8"))
    return {m["mass_t"]: (m["n_units"], m["peak1s_kW"]) for m in man["masses"]}


def check_mass(mass: int, exp: dict[int, tuple[int, float]]) -> dict:
    units = pd.read_csv(DATA / f"representative_duty_{mass}t.csv")
    tr = np.load(DATA / f"traces_{mass}t.npz")
    n_units, peak = exp[mass]
    assert len(units) == n_units, f"{mass}t: {len(units)} units, expected {n_units}"
    assert abs(units["weight"].sum() - 1.0) < 1e-9, f"{mass}t weights do not sum to 1"
    assert abs(float(units.peak1s_kW.max()) - peak) < 1e-2, f"{mass}t peak mismatch"
    n = 0
    for _, r in units.iterrows():
        tid = int(r.trip_id)
        dem = tr[f"trip_{tid}_demand_kw"]
        dt = tr[f"trip_{tid}_dt_s"]
        assert len(dem) == int(r.n_blocks), f"{mass}t block count mismatch trip {tid}"
        assert len(dt) == len(dem), f"{mass}t dt/demand length mismatch trip {tid}"
        assert np.all(dt > 0) and np.all(dt <= 20.0 + 1e-9), f"{mass}t dt out of range trip {tid}"
        assert abs(float(np.sum(dt)) - float(r.seconds)) < 1.0, f"{mass}t duration mismatch trip {tid}"
        assert abs(float(np.max(dem)) - float(r.peak20s_kW)) < 1e-6, f"{mass}t peak20 mismatch"
        n += 1
    return {"mass_t": mass, "units": len(units), "traces_checked": n,
            "weight_sum": float(units["weight"].sum()),
            "peak1s_kW": float(units.peak1s_kW.max())}


def main() -> None:
    exp = expected()
    report = [check_mass(m, exp) for m in (24, 30, 36)]
    print(json.dumps(report, indent=2))
    print("data package OK")


if __name__ == "__main__":
    main()
