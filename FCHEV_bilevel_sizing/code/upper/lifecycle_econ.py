# -*- coding: utf-8 -*-
# =============================================================================
# Provenance
#   Source : D:\paper_data\FCHEV\Energy_Integrated_Revision_20261206\
#            FINAL_LIFECYCLE_RESEARCH_DELIVERY\18_REPRODUCIBLE_SOURCE_CODE\
#            lifecycle_econ.py
#   Copied : 2026-12-06 (github_release_20261206)
#   Changes:
#     1. All case constants (D_max, 2025/2030 prices, 168S topology, stack
#        ratings, architecture table, FC_LIFE_SCALE) are read from
#        config/params.yaml via config/load_params.py.
#     2. AGING FIX (in code path): the fuel-cell life budget is now formed
#        natively as B_fc = D_max * L_fc_bar * FC_LIFE_SCALE with
#        FC_LIFE_SCALE = params.degradation.fc_life_scale (corrected Pei et al. full-lifetime
#        normalisation).  This replaces the earlier 0.1 renormalisation that
#        was applied to delivered results outside the code; the factor must
#        not be post-multiplied onto results again.
# =============================================================================
"""Unified NEW upper-level lifecycle economic objective (2026-12-06).

Single source of truth for the replacement of the upper capacity-sizing objective:
chassis-design-service-mileage lifecycle equivalent cost.  The lower-level MIQP is NOT
touched here; this module consumes the per-trip results of the frozen lower-level model.

Definitions (project AGENTS.md ENERGY_REVISION_UPPER_OBJECTIVE_20261206):

    DENOM      = sum_s (q_s / T_s) * d_s
    H_bar      = sum_s (q_s / T_s) * H_s / DENOM                       [kg/km]
    L_fc_bar_i = sum_s (q_s / T_s) * L_fc,i,s / DENOM                  [1/km]
    L_bat_bar  = sum_s (q_s / T_s) * L_bat,s / DENOM                   [1/km]
    B_fc,i     = D_max * L_fc_bar_i * FC_LIFE_SCALE                    [-]
    B_bat      = D_max * L_bat_bar                                     [-]
    C_fc,i     = rated_kW_i * price_fc                                 [CNY]
    C_bat      = np * KWH_PER_STRING * price_battery                   [CNY]
    I_j        = C_j * max(1, B_j)                                     [CNY]  (continuous)
    F          = 100*p_H2*H_bar + (100/D_max) * [sum_i I_fc,i + I_bat] [CNY/100km]

Rules enforced here:
  * D_max = chassis service mileage supplied in params.service.
  * C_ini = C_rep = C within one economic scenario.
  * per-stack independent B and investment; fully idle stacks still pay full initial cost.
  * FC_LIFE_SCALE = params.degradation.fc_life_scale = 1/EOL_SOH_LOSS is the corrected Pei et al. full-lifetime
    normalisation and is applied where B_fc is formed.  It replaces the earlier 0.1
    renormalisation that was applied to delivered lifetime budgets after the fact;
    results must NOT be post-multiplied by 10 again.
  * replacement is weighted by the installed cost of the unit that is replaced: each
    FC stack at its own installed cost C_fc,i (per-stack installed-cost weighting),
    the battery at its pack installed cost C_bat; cost is C_j*max(0, B_j-1), so the
    battery replacement term is exactly zero when B_bat < 1.
  * no D_eq, no 0.1 re-normalisation in code, no re-adding the old degradation cost
    (the old lower-level objective cost is returned separately as an AUXILIARY metric).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_DIR = _REPO_ROOT / "config"
if str(_CONFIG_DIR) not in sys.path:
    sys.path.insert(0, str(_CONFIG_DIR))

from load_params import load_params  # noqa: E402

_P = load_params()

VERSION = "LIFECYCLE_ECON_R5_v2_fc_life_scale"

# -- service / economic parameters (config/params.yaml) ----------------------
D_MAX_KM = float(_P.service.distance_km)
D_MAX_SOURCE = (
    "13_SIZING_ENGINE_20261128/code/traj_solver.py L98 (chassis: policy-guided scrappage "
    "chassis mileage and capital cost from params; "
    "13_SIZING_ENGINE_20261128/code/sizing_base.py C_CHASSIS from params; "
    "15_ENERGY_REVISION_20261202/evidence/LG53_E0_parameter_ledger_20261204.json ECO-2; "
    "PAPER_PACKAGE_20261202/collaboration/instructions/LG-0017.txt; "
    "value now read from config/params.yaml service.distance_km"
)
PRICES = {
    scenario: {
        "h2": float(p.h2_cny_per_kg),
        "fc": float(p.fc_cny_per_kw),
        "battery": float(p.battery_cny_per_kwh),
    }
    for scenario, p in _P.prices.values.items()
}
PRICE_SCENARIOS = list(_P.prices.scenarios)

# -- battery pack topology ---------------------------------------------------
CELLS_PER_STRING = int(_P.battery.cells_per_string)
V_CELL = float(_P.battery.cell_nominal_v)
C_CELL = float(_P.battery.cell_capacity_ah)
KWH_PER_STRING = _P.kwh_per_string           # 1.3427568 kWh for 168S / 3.3 V / 2.422 Ah
KW_PER_STRING = _P.kw_per_string             # 6.72 kW for 168S / 40 W per cell

# -- degradation / full-lifetime normalisation -------------------------------
EOL_SOH_LOSS = float(_P.degradation.eol_soh_loss)          # EOL SOH loss from params
# Corrected Pei et al. full-lifetime normalisation: one full FC lifetime is
# 1/EOL_SOH_LOSS = 10x the per-interval SOH loss.  APPLIED WHERE B_fc IS FORMED.
FC_LIFE_SCALE = float(_P.degradation.fc_life_scale)        # from params

# -- capacity space ----------------------------------------------------------
ARCH_TYPES = {arch: [float(v) for v in kw] for arch, kw in _P.capacity_domain.arch_types.items()}
RATED_KW = [float(v) for v in _P.stack.ratings_kw]

LABELS = ["NEW_UPPER_OBJECTIVE", "LOWER_MIQP_UNCHANGED", "D_MAX_CHASSIS",
          "C_INI_EQUALS_C_REP", "CONTINUOUS_MAX1B_INVESTMENT", "NO_DEQ",
          "PEI_FULL_LIFETIME_NORMALISATION_FC_LIFE_SCALE_10",
          "PER_STACK_INSTALLED_COST_REPLACEMENT",
          "BATTERY_REPLACEMENT_ZERO_BELOW_B1",
          "NO_DEGRADATION_DOUBLE_COUNTING"]


def prices_of(scenario: str) -> dict:
    if scenario not in PRICES:
        raise KeyError(f"unknown price scenario {scenario!r}")
    return dict(PRICES[scenario])


def component_costs(types, np_: int, prices: dict) -> dict:
    """Initial purchase cost of every installed component (CNY)."""
    cap_fc = [float(t) * float(prices["fc"]) for t in types]
    cap_bat = float(np_) * KWH_PER_STRING * float(prices["battery"])
    return {"fc_capital_CNY": cap_fc, "fc_capital_total_CNY": float(sum(cap_fc)),
            "battery_capital_CNY": cap_bat, "np": int(np_),
            "types_kW": [float(t) for t in types],
            "kwh_per_string": KWH_PER_STRING, "kw_per_string": KW_PER_STRING}


def aggregate_duty(duty: list, weights: list | None = None) -> dict:
    """Aggregate representative-duty results with the frozen q/T weighting.

    duty: list of per-duty dicts with keys
        q (time weight), T_s (duration, s), d_km (distance), h2_kg,
        loss_fc (list, per installed stack), loss_bat
    Returns DENOM and the per-km aggregates.
    """
    denom = 0.0
    num_h2 = 0.0
    nstack = len(duty[0]["loss_fc"]) if duty else 0
    num_fc = [0.0] * nstack
    num_bat = 0.0
    for s in duty:
        w = float(s["q"]) / float(s["T_s"])
        denom += w * float(s["d_km"])
        num_h2 += w * float(s["h2_kg"])
        for i, v in enumerate(s["loss_fc"]):
            num_fc[i] += w * float(v)
        num_bat += w * float(s.get("loss_bat", 0.0))
    if denom <= 0:
        raise ValueError("aggregate_duty: non-positive denominator")
    return {"DENOM": denom, "H_bar_kg_per_km": num_h2 / denom,
            "L_fc_bar_per_km": [v / denom for v in num_fc],
            "L_bat_bar_per_km": num_bat / denom,
            "n_duties": len(duty), "n_stacks": nstack,
            "sum_q": float(sum(float(s["q"]) for s in duty)),
            "sum_weighted_distance_km": float(sum(float(s["q"]) * float(s["d_km"])
                                                  for s in duty)),
            "sum_weighted_duration_s": float(sum(float(s["q"]) * float(s["T_s"])
                                                 for s in duty))}


def evaluate(types, np_: int, scenario: str, duty: list,
             D_max_km: float = D_MAX_KM) -> dict:
    """Core new-objective evaluation for one capacity configuration.

    Returns F (CNY/100km) with the full component split required by the manuscript:
      hydrogen_cost, fc_initial, fc_replacement, battery_initial, battery_replacement.
    """
    prices = prices_of(scenario)
    agg = aggregate_duty(duty)
    cap = component_costs(types, np_, prices)
    n = len(types)
    if len(agg["L_fc_bar_per_km"]) != n:
        raise ValueError(f"stack loss length {len(agg['L_fc_bar_per_km'])} != n stacks {n}")

    # ------------------------------------------------------------------
    # AGING FIX: corrected Pei et al. full-lifetime normalisation.
    #
    # The empirical Pei (2008) stack SOH-loss coefficients are normalised to
    # the useful-life interval of 10% SOH loss (SOH 1 -> 0.9), i.e. one full
    # FC lifetime corresponds to 1/EOL_SOH_LOSS = 10x the interval loss.  The
    # earlier workflow renormalised delivered lifetime budgets outside the
    # code by dividing them by 0.1; that post-processing is replaced here by
    # forming the budget with FC_LIFE_SCALE inside the objective:
    #
    #     B_fc,i = D_max * L_fc_bar_i * FC_LIFE_SCALE,   FC_LIFE_SCALE = params.degradation.fc_life_scale
    #
    # B_fc,i is therefore in units of full FC lifetimes consumed over D_max.
    # Do NOT post-multiply results by 10 again.
    # ------------------------------------------------------------------
    B_fc = [float(D_max_km) * v * FC_LIFE_SCALE for v in agg["L_fc_bar_per_km"]]
    B_bat = float(D_max_km) * agg["L_bat_bar_per_km"]
    scale = 100.0 / float(D_max_km)
    I_fc = [cap["fc_capital_CNY"][i] * max(1.0, B_fc[i]) for i in range(n)]
    I_bat = cap["battery_capital_CNY"] * max(1.0, B_bat)
    # Replacement is charged at the installed cost of the replaced unit, never a
    # shared/average cost: each FC stack uses its own C_fc,i (per-stack
    # installed-cost weighting), and the battery replacement term is weighted by
    # its installed pack cost C_bat = np * KWH_PER_STRING * price_bat (per-string
    # installed-cost weighting).
    fc_init = [scale * cap["fc_capital_CNY"][i] for i in range(n)]
    fc_repl = [scale * cap["fc_capital_CNY"][i] * max(0.0, B_fc[i] - 1.0) for i in range(n)]
    bat_init = scale * cap["battery_capital_CNY"]
    bat_repl = scale * cap["battery_capital_CNY"] * max(0.0, B_bat - 1.0)
    h2 = 100.0 * prices["h2"] * agg["H_bar_kg_per_km"]
    F = h2 + sum(fc_init) + sum(fc_repl) + bat_init + bat_repl
    # auxiliary old lower-level objective (200 km-consistent, same q/T weighting); NOT used in F
    old_cap_fc = [cap["fc_capital_CNY"][i] * agg["L_fc_bar_per_km"][i] for i in range(n)]
    old_cap_bat = cap["battery_capital_CNY"] * agg["L_bat_bar_per_km"]
    old_cost = 100.0 * (prices["h2"] * agg["H_bar_kg_per_km"]
                        + sum(old_cap_fc) + old_cap_bat)
    out = {
        "schema": "lifecycle_econ_eval_v1", "version": VERSION,
        "scenario": scenario, "prices": prices, "D_max_km": float(D_max_km),
        "types_kW": [float(t) for t in types], "np": int(np_),
        "DENOM": agg["DENOM"],
        "H_bar_kg_per_km": agg["H_bar_kg_per_km"],
        "H2_kg_per_100km": 100.0 * agg["H_bar_kg_per_km"],
        "L_fc_bar_per_km": agg["L_fc_bar_per_km"],
        "L_bat_bar_per_km": agg["L_bat_bar_per_km"],
        "B_fc": B_fc, "B_bat": B_bat,
        "fc_life_scale": FC_LIFE_SCALE,
        "fc_life_normalisation": "B_fc = D_max * L_fc_bar * FC_LIFE_SCALE; FC_LIFE_SCALE = params.degradation.fc_life_scale = 1/EOL_SOH_LOSS",
        "fc_capital_CNY": cap["fc_capital_CNY"],
        "fc_capital_total_CNY": cap["fc_capital_total_CNY"],
        "battery_capital_CNY": cap["battery_capital_CNY"],
        "I_fc_CNY": I_fc, "I_bat_CNY": I_bat,
        "hydrogen_cost_CNY_per_100km": h2,
        "fc_initial_cost_CNY_per_100km": sum(fc_init),
        "fc_replacement_cost_CNY_per_100km": sum(fc_repl),
        "battery_initial_cost_CNY_per_100km": bat_init,
        "battery_replacement_cost_CNY_per_100km": bat_repl,
        "lifecycle_total_cost_CNY_per_100km": F,
        "lifecycle_fc_equivalent_CNY_per_100km": sum(fc_init) + sum(fc_repl),
        "lifecycle_battery_equivalent_CNY_per_100km": bat_init + bat_repl,
        "old_lower_objective_aux_CNY_per_100km": old_cost,
        "old_minus_new_CNY_per_100km": old_cost - F,
        "fc_lifetime_consumption_per_stack": B_fc,
        "battery_lifetime_consumption": B_bat,
        "replacement_cost_basis": "fc=per_stack_installed_cost, battery=pack_installed_cost",
        "battery_replacement_zero_below_B1": bool(B_bat < 1.0),
        "n_stacks_below_B1": int(sum(1 for b in B_fc if b <= 1.0)),
        "labels": LABELS,
    }
    return out


def evaluate_from_trip_rows(trip_rows, types, np_: int, scenario: str,
                            D_max_km: float = D_MAX_KM) -> dict:
    """Convenience wrapper for per-trip ledger rows of the frozen lower-level model.

    trip_rows: iterable of dicts with q, duration_s, distance_km, hydrogen_kg,
    stack_loss (list), battery_pwl_loss.
    """
    duty = []
    for r in trip_rows:
        duty.append({"q": float(r["q"]), "T_s": float(r["duration_s"]),
                     "d_km": float(r["distance_km"]),
                     "h2_kg": float(r["hydrogen_kg"]),
                     "loss_fc": [float(v) for v in r["stack_loss"]],
                     "loss_bat": float(r.get("battery_pwl_loss", 0.0))})
    return evaluate(types, np_, scenario, duty, D_max_km=D_max_km)


def assert_no_forbidden_terms() -> dict:
    """Static AST self-check: no ``D_eq`` symbol remains in executable code.

    The full-lifetime normalisation is the named parameter
    ``params.degradation.fc_life_scale``; no numeric end-of-life factor is
    checked or hard-coded here.
    """
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(__import__(__name__)))
    hits = {"D_eq_symbol": []}
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and "D_eq" in node.id:
            hits["D_eq_symbol"].append(node.id)
        if isinstance(node, ast.Attribute) and "D_eq" in node.attr:
            hits["D_eq_symbol"].append(node.attr)
    ok = not any(hits.values())
    return {"ok": ok, "banned_hits": hits, "method": "ast_code_only"}


__all__ = ["VERSION", "D_MAX_KM", "D_MAX_SOURCE", "PRICES", "PRICE_SCENARIOS", "LABELS",
           "ARCH_TYPES", "RATED_KW", "KWH_PER_STRING", "KW_PER_STRING",
           "EOL_SOH_LOSS", "FC_LIFE_SCALE", "prices_of", "component_costs",
           "aggregate_duty", "evaluate", "evaluate_from_trip_rows",
           "assert_no_forbidden_terms"]
