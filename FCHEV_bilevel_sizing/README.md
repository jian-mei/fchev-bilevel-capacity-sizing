# Fleet-Based Bilevel Sizing of Fuel Cell Hybrid Trucks

Reference code and representative-duty data for the paper

> *Fleet-Based Bilevel Sizing of Fuel Cell Hybrid Trucks with
> Degradation-Aware Energy Management*

## What this repository contains

```
FCHEV_bilevel_sizing/
  README.md
  requirements.txt
  config/
    params.yaml              all case, component, economic, degradation and solver parameters
    load_params.py           loads params.yaml and exposes a typed parameter object
  data/
    representative_duty/    24 t / 30 t / 36 t representative units and 20 s demand blocks
    component_models/       60 kW stack table (0227.mat) and 150 kW H2 curve
  code/
    lower/                  degradation-aware per-trip MIQP dispatch
    upper/                  lifecycle-equivalent capacity evaluation and sizing
  scripts/                  helpers (parameter checks, data checks)
```

## Representative duty data

The `data/representative_duty/` folder contains, for each mass case:

- a unit table (trip id, month, duration, distance, duration weight, provenance);
- a compressed `.npz` with the 20 s reconstructed demand blocks and time step
  for each selected trip.

Weights sum to 1 within each case. See `data/representative_duty/README.md` for
the data dictionary and a minimal loader.

The reconstructed 1 s demand is a **demand-side sizing requirement** under the
adopted preprocessing assumptions (median raw sampling interval 17.6 s, about
95% of the 1 s speed series interpolated, DEM-based grade reconstruction,
reconstructed start/stop segments). It is not an independently measured or
experimentally validated traction-power capability.

## Code

### Lower level

`code/lower/` solves the per-trip degradation-aware dispatch MIQP on the
representative units: hydrogen consumption, fuel-cell life consumption and
battery life consumption, with the fuel-cell and battery power split as
decision variables. The MATLAB/CPLEX entry point is included for
reproducibility; the Python builder assembles the model.

### Upper level

`code/upper/` evaluates the lifecycle-equivalent objective

```
F = 100 p_H H_bar
    + (100 / D_max) * sum_i [ C_fc,i * max(1, B_fc,i) + C_bat * max(1, B_bat) ]
```

over the enumerated capacity domain. Each stack's replacement term is charged
with its own installed cost, so a 60 kW stack and a 150 kW stack are weighted
respectively.

## Degradation / aging-coefficient fix

The fuel-cell life budget is formed **natively** as

```
B_fc,i = D_max * L_fc_bar_i * FC_LIFE_SCALE
FC_LIFE_SCALE = params.degradation.fc_life_scale
```

with `B_fc = 1` at the 10% end-of-life power loss. `FC_LIFE_SCALE = params.degradation.fc_life_scale`
is the corrected Pei et al. full-lifetime normalization. It replaces the
earlier `0.1` renormalization: there is no `D_eq`, no division by `0.1`, and
no re-adding of the old degradation cost. The battery replacement term is
zero when `B_bat < 1` and positive otherwise.

## Parameter template (important)

`config/params.yaml` in this repository is an **empty template**: every leaf is
`null`/`""`/`[]`, so no case value, price, degradation coefficient or solver
budget is shipped here. Fill the placeholders locally and never commit the
filled file. `scripts/check_params.py` lists the remaining empty slots; the
loader refuses to run until they are filled.

## Configuration

Every case parameter is a variable in `config/params.yaml`, including:

- masses, service distance, 2025/2030 hydrogen, fuel-cell and battery prices;
- 60/150 kW stack ratings and 168-series battery topology;
- battery parallel-count ranges and one-second admissibility thresholds;
- component capital/replacement accounting;
- degradation model coefficients (including `FC_LIFE_SCALE`);
- solver budgets, MIP gaps, thread counts;
- data paths for duty files and component curves.

`config/load_params.py` loads the YAML and returns a parameter object; the code
does not contain hard-coded case values or absolute paths. Users only need to
edit `params.yaml` (mainly `paths.*` and their price scenario).

## Requirements

Python: `numpy`, `scipy`, `pandas`, `PyYAML`.
Lower-level MATLAB solver: MATLAB R2024b + IBM CPLEX (the `.m` entry point and
the CPLEX MATLAB API path are set in `params.yaml`).

## Running

```bash
pip install -r requirements.txt
# data check
python scripts/check_data.py
# upper-level lifecycle evaluation (example)
python code/upper/run_case.py --config config/params.yaml --mass 30 --scenario 2025
```

The lower-level MIQP needs a licensed MATLAB/CPLEX installation; set
`paths.matlab_exe` and `paths.cplex_matlab` in `params.yaml` before running.

## License and citation

Code and data are released for review and reproducibility. Add the paper's
citation and the license chosen by the authors before publishing. Raw fleet
records are not redistributed; only the derived representative-duty units and
traces are included.
