"""Lower level: per-trip degradation-aware energy-management MIQP.

Modules
-------
build_full_trip_miqp
    Sparse MIQP model builder and MATLAB/CPLEX driver.
v5_capacity_miqp
    Legacy V5 capacity screen (strict stack operating bounds).
algorithm_common
    Batch and warm-start helpers shared by the legacy system-life framework.
solve_mixed_miqp_gap_native.m
    MATLAB/CPLEX entry point (native MIQP gap evidence).
"""
