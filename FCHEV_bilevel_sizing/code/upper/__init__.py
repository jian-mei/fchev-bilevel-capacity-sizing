"""Upper level: lifecycle-equivalent capacity sizing and verification.

Modules
-------
lifecycle_econ
    Corrected lifecycle-equivalent objective ``F`` (FC life budget formed with
    ``FC_LIFE_SCALE = params.degradation.fc_life_scale``; battery replacement zero while ``B_bat < 1``).
capacity_domain
    Frozen legal discrete capacity domain (570 points at 30 t).
run_case
    CLI to evaluate ``F`` for one design or list the domain.
system_life_objective, system_life_framework
    Legacy system-life (min-SOH) objective and its PSO sizing framework.
lifecycle_solve
    Supplementary pilot/full lifecycle solve driver (needs internal workers).
build_capacity_deliverables, verify_independent_f
    Deliverable builder and independent recomputation of ``F``.
"""
