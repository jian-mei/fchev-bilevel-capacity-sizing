# Provenance and release notes

## Source of the code

- Lower level: `Audit/Representative_Duty_20261201/capacity_source/build_full_trip_miqp.py`,
  `algorithm_common.py`, `v5_capacity_miqp.py` and `solve_mixed_miqp_gap_native.m`.
- Upper level: `Energy_Integrated_Revision_20261206/FINAL_LIFECYCLE_RESEARCH_DELIVERY/18_REPRODUCIBLE_SOURCE_CODE/`
  (`lifecycle_econ.py`, `lifecycle_solve.py`, `capacity_domain.py`,
  `build_capacity_deliverables.py`, `verify_independent_f.py`) plus the
  system-life framework modules from the same audit.
- The copied files carry a provenance header. Case values were removed from the
  module top level and moved to `config/params.yaml` (183 leaf parameters).

## Source of the representative duty

`data/representative_duty/` was built from the final interval-R3 canonical duty:

- `03_DATA_VERIFICATION/TRIP_INTERVALR3_SUMMARY.csv`
- `03_DATA_VERIFICATION/SOLVER_CONTEXT_INTERVALR3.npz`

for the 24 t, 30 t and 36 t cases. Rows with q > 0 are used (41/38/31 trips for 24/30/36 t); weights are
normalised to one per case. The 42 t case and raw fleet records are excluded.

## Aging-coefficient fix

The fuel-cell life budget is formed natively in code as

    B_fc,i = D_max * L_fc_bar_i * FC_LIFE_SCALE
    FC_LIFE_SCALE = 1 / EOL_SOH_LOSS (both supplied in params.degradation)

This is the corrected Pei et al. full-lifetime normalisation. There is no
`D_eq` symbol, no `0.1` renormalisation, and no re-adding of the old
degradation cost. Each stack's replacement term uses its own installed cost
(`C_fc,i = rated_kW_i * price_fc`); the battery term uses the installed pack
cost and `max(0, B_bat - 1)` and is exactly zero when `B_bat < 1`.

Implemented in `code/upper/lifecycle_econ.py` (`FC_LIFE_SCALE` at the top,
`B_fc = D_max * L_fc_bar * FC_LIFE_SCALE` in `evaluate()`) and independently in
`code/upper/verify_independent_f.py`.

## Component models

`data/component_models/0227.mat` (60 kW stack polarisation/H2 table) and
`data/component_models/st150vb_hydrogen_curve.csv` (150 kW stack curve) are the
component inputs read by `params.yaml:paths.data.*`. They are redistributed here
for reproducibility.

## Known scope

- The lower-level MIQP needs MATLAB and CPLEX; `paths.matlab_exe` and
  `paths.cplex_matlab` must be set in `params.yaml`.
- Raw fleet data, internal delivery trees and manuscript files are not part of
  this release.
- The capacity-domain floors, candidate step and one-second admissibility
  settings are parameters in `config/params.yaml`, not fixed in code.
- Reconstructed demand is a demand-side sizing quantity, not an independently
  measured traction-power capability.
