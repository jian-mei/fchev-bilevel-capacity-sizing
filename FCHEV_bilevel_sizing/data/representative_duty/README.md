# Representative duty data (24 t / 30 t / 36 t)

Current representative-duty package used by the lower-level degradation-aware
dispatch model and the upper-level capacity sizing model. It is built from the
final interval-R3 canonical duty of the current results, not from the earlier
audit selection.

## Files

| File | Content |
|---|---|
| `representative_duty_24t.csv` | 41 representative trips for 24 t |
| `representative_duty_30t.csv` | 38 representative trips for 30 t |
| `representative_duty_36t.csv` | 31 representative trips for 36 t |
| `traces_24t.npz` / `traces_30t.npz` / `traces_36t.npz` | 20 s demand blocks and time steps |
| `DATA_MANIFEST.json` | source files, counts, weights, peaks |

## Unit table

Each row is one representative trip:

- `mass_t` — 24, 30 or 36 t;
- `trip_id` — source trip id;
- `month` — source month;
- `seconds` — physical trip duration;
- `n_blocks` — number of 20 s demand blocks;
- `distance_km`;
- `weight` — ECM duration weight q, normalised to sum to 1 per mass;
- `peak1s_kW` — reconstructed one-second peak demand of the trip;
- `peak20s_kW` — maximum 20 s block demand (equals max of the stored array).

## Traces

Each `.npz` stores, for every `trip_id` in the matching CSV:

- `trip_<id>_demand_kw` — 20 s reconstructed demand blocks (kW), the input
  resolution of the lower-level dispatch model;
- `trip_<id>_dt_s` — block duration (20 s).

Example:

```python
import numpy as np, pandas as pd

units = pd.read_csv("representative_duty_30t.csv")
tr = np.load("traces_30t.npz")
tid = int(units.trip_id.iloc[0])
demand = tr[f"trip_{tid}_demand_kw"]   # 20 s blocks
dt = tr[f"trip_{tid}_dt_s"]
w = float(units.weight.iloc[0])
```

## Current-result fingerprints

| Mass | Trips | Weight sum | Peak 1 s demand |
|---|---:|---:|---:|
| 24 t | 41 | 1.0 | 826.511 kW |
| 30 t | 38 | 1.0 | 1029.657 kW |
| 36 t | 31 | 1.0 | 1079.422 kW |

The 30 t peak (1029.657 kW) and 38-trip weight of trip 354 (0.020724) match
the current capacity and EMS results. The reconstructed demand is a
demand-side sizing quantity under the preprocessing assumptions (interpolated
speed, DEM-derived grade, reconstructed start/stop), not an independently
measured traction-power capability.

## Provenance

- `03_DATA_VERIFICATION/TRIP_INTERVALR3_SUMMARY.csv`
- `03_DATA_VERIFICATION/SOLVER_CONTEXT_INTERVALR3.npz`

Rows with `q > 0` are used; weights are normalised within each mass. The 42 t
case and raw fleet records are not redistributed.
