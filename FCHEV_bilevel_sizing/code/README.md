# Code package

> **Template mode:** `config/params.yaml` ships with empty placeholders only. 
> Fill it locally; do not commit filled parameter values. `scripts/check_params.py`
> reports the empty slots, and `load_params()` raises a clear error until they are filled.

 — bilevel fuel-cell/battery truck sizing

Reference implementation of the paper

> *Fleet-Based Bilevel Sizing of Fuel Cell Hybrid Trucks with
> Degradation-Aware Energy Management*

The package has one entry point for configuration — `config/params.yaml` — read
through `config/load_params.py`. No case value or absolute path is hard-coded in
the Python code; the only numeric literals left in run paths are genuine unit
conversions (1000 W/kW, 3600 s/h, 100 km reference distance).

```
code/
  README.md                       this file
  lower/                          lower-level degradation-aware per-trip MIQP
    build_full_trip_miqp.py       model builder + MATLAB/CPLEX driver
    v5_capacity_miqp.py           legacy V5 capacity screen (strict stack bounds)
    algorithm_common.py           batch/warm-start helpers shared by the framework
    solve_mixed_miqp_gap_native.m MATLAB/CPLEX MIQP entry point (native MIP gap)
  upper/                          upper-level lifecycle sizing + verification
    lifecycle_econ.py             NEW lifecycle-equivalent objective F  <-- aging fix
    capacity_domain.py            frozen legal discrete capacity domain (570 points)
    run_case.py                   CLI: evaluate F for one design / list the domain
    system_life_framework.py      legacy system-life (min-SOH) objective framework
    system_life_objective.py      legacy Pei degradation model / objective builder
    lifecycle_solve.py            supplementary pilot/full lifecycle solve driver
    build_capacity_deliverables.py deliverable builder (tables 07/17 of the study)
    verify_independent_f.py       independent recomputation of F from ledgers
```

Every file starts with a `Provenance` comment block: original source path,
copy date and the exact list of changes made for this release.

---

## 1. Requirements

Python (tested with 3.12):

```
numpy >= 1.24    scipy >= 1.10    pandas >= 2.0    PyYAML >= 6.0
```

Lower-level MIQP execution additionally needs **MATLAB R2024b** with the
**IBM CPLEX Studio MATLAB API** (`cplex` object-oriented interface). The Python
builder writes the model `.mat` file and calls MATLAB in batch mode; the `.m`
solver reads the time limit, thread count and MIP gap from that model file, so
those solver settings are controlled from `params.yaml` as well.

It is **not** necessary to run MATLAB/CPLEX to use the upper-level objective
(`run_case.py`, `lifecycle_econ.py`).

---

## 2. Paths you must set (`config/params.yaml -> paths`)

| Key | Meaning | Default |
|---|---|---|
| `paths.work_dir` | repository root | empty → root of this package |
| `paths.data_root` | external data package root | empty → `<repo>/data` |
| `paths.matlab_exe` | MATLAB executable (lower level only) | empty → must be set |
| `paths.cplex_matlab` | CPLEX MATLAB API directory (lower level only) | empty → must be set |
| `paths.internal_data_root` | original project root for legacy tables used by `build_capacity_deliverables.py` / `verify_independent_f.py` / `v5_capacity_miqp.py` / `system_life_framework.py` | empty → those scripts stop with a clear message |
| `paths.internal_delivery_root` | original `FINAL_LIFECYCLE_RESEARCH_DELIVERY` directory | empty |
| `paths.r3_clean_root` | internal `r3_common` / `r3_solve_worker` package used by `lifecycle_solve.py` | empty |

Component-curve and duty files, relative to `paths.data_root`:

| Key | Content |
|---|---|
| `paths.data.parameter_file_60kw` | `0227.mat` — 60 kW stack polarisation, DC/DC efficiency and H2 table (`P_fc`, `P_fce`, `e_dcdc`, `h2_consumption`) |
| `paths.data.curve_150kw` | ST150VB 150 kW net-H2 curve (CSV: `gross_stack_power_kw`, `h2_net_bol_g_per_s`, `operating_region`) |
| `paths.data.demand_parquet` | optional full 1 s demand series for re-aggregation (user-supplied; not shipped) |
| `paths.data.duty_dir` | shipped representative-duty unit tables + 20 s demand blocks (`representative_duty_<m>t.csv`, `traces_<m>t.npz`) |

Relative paths are resolved against `work_dir` (files) or `data_root` (data).
If an entry is empty, the path becomes `None` and the calling script reports it
instead of silently guessing a location.

---

## 3. `params.yaml` data dictionary

`python config/load_params.py` prints the resolved paths, the derived
per-string battery quantities and the parameter count.

| Section | Contents |
|---|---|
| `meta` | release identifier, paper title |
| `study` | mass cases (24/30/36 t; 42 t only for legacy domain scripts), default mass, reference price scenario |
| `service` | design service mileage `D_max = 700 000 km`, chassis cost 350 000 CNY, revenue 14 CNY/km, maintenance 0.228 CNY/km |
| `prices` | 2025 and 2030 price scenarios: H2 CNY/kg, FC CNY/kW, battery CNY/kWh (values supplied in params.prices) |
| `battery` | 168S topology; cell 3.3 V / 2.422 Ah / 40 W / 14 A; linear cell-current fit slope `p10 = -0.31297437659389005`, intercepts `p01 = p00 = 0`; SOC window 0.20–0.80, set-point 0.60; Np default/step, per-mass Np bounds, legacy V5 candidate grid |
| `stack` | 60 kW and 150 kW ratings; gross-power PWL nodes, `min_on`, low/high load thresholds and ramp limits; legacy configuration name → installed stack sizes |
| `capacity_domain` | per-mass peak power, max stacks per vehicle, legal 14 architectures, enumeration order, 570-point expectation at 30 t |
| `degradation` | Pei et al. (2008) SOH-loss coefficients (values from params) (`load_per_fraction`, `start`, `low_load_per_hour`, `high_load_per_hour`, percent convention), battery SOH-loss fit (`slope_per_a`, `intercept`), end-of-life SOH loss <from params>, `fc_life_scale: <from params>` |
| `accounting` | hydrogen inclusion flag, initial battery SOH, SOH scaling, FC per-stack / battery per-pack replacement-cost basis, optional fixed system replacement cost |
| `solver` | lower-level branch, block length, time limit, threads, MIP gap, numerical emphasis, random seed, cache identity; lifecycle pilot/full stage budgets; upper-level workers, threads per process, time limit, MIP gap, PSO settings; warm-start tolerance |

Capital and replacement accounting used by the objective:

```
C_fc,i = rated_kW_i * price_fc                   [CNY]  per-stack installed cost
C_bat  = Np * KWH_PER_STRING * price_battery     [CNY]  pack installed cost
I_j    = C_j * max(1, B_j)
F      = 100*p_H2*H_bar + (100/D_max) * [sum_i I_fc,i + I_bat]   [CNY/100km]
```

Replacement is charged at the installed cost of the unit replaced: every FC
stack at **its own** `C_fc,i` (per-stack installed-cost weighting), the battery
at its installed pack/string cost `C_bat` (per-string installed-cost weighting),
never a shared average. The replacement term is `C_j*max(0, B_j-1)`, so the
battery replacement term is exactly **zero when `B_bat < 1`**.

---

## 4. Fuel-cell aging-coefficient fix (native, in the code path)

The corrected Pei et al. full-lifetime normalisation is applied where the FC
life budget is formed:

* **File / function:** `code/upper/lifecycle_econ.py`, function `evaluate()`
* **Formula in code:**

  ```python
  B_fc = [float(D_max_km) * v * FC_LIFE_SCALE for v in agg["L_fc_bar_per_km"]]
  FC_LIFE_SCALE = float(_P.degradation.fc_life_scale)      # from params from params.yaml
  ```

  i.e. `B_fc,i = D_max * L_fc_bar,i * FC_LIFE_SCALE`, with
  `FC_LIFE_SCALE = params.degradation.fc_life_scale = 1/EOL_SOH_LOSS`.

* **Why:** the Pei (2008) operating-mode coefficients are normalised to the
  useful-life interval SOH 1 → 0.9 (a 10% loss), so one full FC lifetime equals
  the full-lifetime factor replaces the earlier interval renormalisation
  renormalisation that was applied to delivered lifetime budgets **after** the
  fact; the factor is now part of the objective, so results must **not** be
  post-multiplied by 10 again. No `D_eq`, no division by `0.1`, no re-adding of
  the old degradation cost (that old cost is kept only as an auxiliary metric).
* `code/upper/verify_independent_f.py` applies the same factor independently
  (`B_fc = D_MAX_KM * L_fc_bar * FC_LIFE_SCALE`), so the two code paths cannot
  drift apart.
* `code/upper/lifecycle_econ.assert_no_forbidden_terms()` is an AST self-check
  that fails if a raw `0.1` literal or a `D_eq` symbol ever reappears in the
  executable code of the objective module.

---

## 5. How to run

```bash
# 0) resolve and validate the configuration (prints 176 leaf parameters)
python config/load_params.py

# 1) check the shipped representative-duty package
python scripts/check_data.py

# 2) upper level: frozen legal capacity domain (570 points at 30 t)
python code/upper/run_case.py --domain --mass 30

# 3) upper level: evaluate F for one design from per-trip ledgers
python code/upper/run_case.py --mass 30 --scenario 2025 \
    --arch arch0_1 --np 145 --trips-csv ledgers_30t.csv --out F_arch0_1.json

# 4) lower level (needs MATLAB + CPLEX; paths.matlab_exe / paths.cplex_matlab)
python code/lower/build_full_trip_miqp.py \
    --configuration FC150x1 --battery-np 145 \
    --demand-path <data_root>/duty/R3_REP_TRIP_1S_DEMAND_raw_wgs84.parquet

# legacy V5 capacity screen (also needs MATLAB + CPLEX)
python code/lower/v5_capacity_miqp.py --masses 30 --block-seconds 60 --time-limit 30
```

Per-trip ledger CSV columns for step 3:
`q, duration_s, distance_km, hydrogen_kg, stack_loss, battery_pwl_loss`, where
`stack_loss` is a JSON list (or semicolon-separated list) with one SOH-loss
quantity per installed stack.

### Optional / not shipped

`lifecycle_solve.py`, `system_life_framework.py`, `build_capacity_deliverables.py`
and `v5_capacity_miqp.py` are the project-internal drivers used to produce the
delivered runs. They depend on the licensed MATLAB/CPLEX production worker
modules (`r3_common`, `r3_solve_worker`, `warm_start`, batch solver `.m`) that
are **not** part of this public release; point the corresponding `paths.*`
entries at a copy of those modules to execute them. They are included for
transparency of the method, and every case parameter they use is already in
`params.yaml`.

---

## 6. Provenance of the copied files

| Release file | Original source |
|---|---|
| `lower/build_full_trip_miqp.py` | `Audit/Representative_Duty_20261201/capacity_source/build_full_trip_miqp.py` |
| `lower/solve_mixed_miqp_gap_native.m` | `Audit/Representative_Duty_20261201/capacity_source/solve_mixed_miqp_gap_native.m` |
| `lower/v5_capacity_miqp.py` | `Audit/Representative_Duty_20261201/capacity_source/v5_capacity_miqp.py` |
| `lower/algorithm_common.py` | `Audit/Representative_Duty_20261201/capacity_source/algorithm_common.py` |
| `upper/lifecycle_econ.py` | `FINAL_LIFECYCLE_RESEARCH_DELIVERY/18_REPRODUCIBLE_SOURCE_CODE/lifecycle_econ.py` |
| `upper/lifecycle_solve.py` | `.../18_REPRODUCIBLE_SOURCE_CODE/lifecycle_solve.py` |
| `upper/capacity_domain.py` | `.../18_REPRODUCIBLE_SOURCE_CODE/capacity_domain.py` |
| `upper/build_capacity_deliverables.py` | `.../18_REPRODUCIBLE_SOURCE_CODE/build_capacity_deliverables.py` |
| `upper/verify_independent_f.py` | `.../18_REPRODUCIBLE_SOURCE_CODE/verify_independent_f.py` |
| `upper/system_life_framework.py` | `Audit/Representative_Duty_20261201/capacity_source/system_life_framework.py` |
| `upper/system_life_objective.py` | `Audit/Representative_Duty_20261201/capacity_source/system_life_objective.py` |
| `upper/run_case.py` | new entry point for this release |
