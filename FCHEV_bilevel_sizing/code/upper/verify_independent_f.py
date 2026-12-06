# -*- coding: utf-8 -*-
# =============================================================================
# Provenance
#   Source : D:\paper_data\FCHEV\Energy_Integrated_Revision_20261206\
#            FINAL_LIFECYCLE_RESEARCH_DELIVERY\18_REPRODUCIBLE_SOURCE_CODE\
#            verify_independent_f.py
#   Copied : 2026-12-06 (github_release_20261206)
#   Changes: legacy source roots, D_max, 168S topology, cell constants, price
#            scenarios and the architecture table are read from
#            config/params.yaml via config/load_params.py.  B_fc now uses the
#            corrected Pei full-lifetime normalisation (FC_LIFE_SCALE = params.degradation.fc_life_scale),
#            identical to lifecycle_econ.evaluate, so this script verifies the
#            corrected objective rather than the pre-fix delivered numbers.
# =============================================================================
"""INDEPENDENT re-computation of the formal lifecycle objective F from raw per-trip ledgers.

Work-flow-C deliverable (module 17 / 18).  This script deliberately does NOT import
``lifecycle_econ`` and does not read any delivered per-design F value to build its own
number: it rebuilds DENOM / H_bar / L_fc_bar / L_bat_bar / B / capital / five cost
components / F from the raw per-trip physical ledger, the architecture definition and the
official price endpoints, and only then compares with the delivered aggregate tables.

    F(x) = 100*p_H2*H_bar
         + (100/D_max) * [ SUM_i C_fc,i*max(1,B_fc,i) + C_bat*max(1,B_bat) ]   [CNY/100km]
    DENOM      = SUM_s (q_s/T_s)*d_s
    H_bar      = SUM_s (q_s/T_s)*H_s / DENOM                [kg/km]
    L_fc_bar_i = SUM_s (q_s/T_s)*L_fc,i,s / DENOM           [1/km]
    L_bat_bar  = SUM_s (q_s/T_s)*L_bat,s / DENOM            [1/km]
    B_fc,i = D_max*L_fc_bar_i ; B_bat = D_max*L_bat_bar
    C_fc,i = rated_kW_i*price_fc ; C_bat = Np*KWH_PER_STRING*price_bat

Sources verified (read-only):
  1. LC/03_NEW_CAPACITY_SIZING/solves/lc_full_2025, lc_full_2030  (local MAIN full runs)
  2. LC/02_HISTORICAL_MIQP_REUSE/recost_official_r3                (re-priced official r3)
  3. PCA/04_capacity/stage/LEDGER_D{1,2,3}.json                    (DELL cross-node ledgers)

NOTE on the delivered CSV defect: the lc_* LIFECYCLE_DESIGNS/TRIPS writers emitted the
JSON list fields (B_fc_json, stack_loss) WITHOUT CSV quoting (audit A8).  A standard
csv.DictReader therefore silently drops multi-stack rows.  This script uses a
position-aware split (stack_loss is the second-to-last column) so that every row is
recovered; it also reports how many rows a naive csv.reader would lose.

Run:  python verify_independent_f.py [--out <dir>]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path

# ---------------------------------------------------------------- constants -----
import sys

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_DIR = _REPO_ROOT / "config"
if str(_CONFIG_DIR) not in sys.path:
    sys.path.insert(0, str(_CONFIG_DIR))

from load_params import load_params  # noqa: E402

_P = load_params()

_P_ROOT_RAW = _P.paths.internal_data_root
P_ROOT = _P_ROOT_RAW if _P_ROOT_RAW is not None else Path(
    "<internal_data_root not set in config/params.yaml>"
)
LC = P_ROOT / "FINAL_RESEARCH_DELIVERY_DELTAS" / "DELTA_R5_LIFECYCLE_OBJECTIVE"
DELIVERY = _P.paths.internal_delivery_root if _P.paths.internal_delivery_root is not None else Path(
    "<internal_delivery_root not set in config/params.yaml>"
)
PCA = P_ROOT / "16_RESEARCH_TAKEOVER_20261205" / "pca_fcm_dell_20261206" / "04_capacity"
LEAD_VERIFY = DELIVERY / "_BUILD" / "verify" / "VERIFY_INDEPENDENT_F.json"

D_MAX_KM = float(_P.service.distance_km)
CELLS_PER_STRING = int(_P.battery.cells_per_string)
V_CELL, C_CELL = float(_P.battery.cell_nominal_v), float(_P.battery.cell_capacity_ah)
KWH_PER_STRING = _P.kwh_per_string            # 1.3427568 kWh
KW_PER_STRING = _P.kw_per_string              # 6.72 kW
PRICES = {
    scenario: {
        "h2": float(p.h2_cny_per_kg),
        "fc": float(p.fc_cny_per_kw),
        "battery": float(p.battery_cny_per_kwh),
    }
    for scenario, p in _P.prices.values.items()
}
EOL_SOH_LOSS = float(_P.degradation.eol_soh_loss)
FC_LIFE_SCALE = float(_P.degradation.fc_life_scale)   # from params = 1/EOL_SOH_LOSS
# Frozen checksums of the delivered canonical 38-trip duty ledger (data, not
# case parameters): used only to validate that the loaded ledgers are the
# canonical population.
DENOM_CANON = 0.010914852100289403
SUM_DIST_CANON = 2220.3745333973734
SUM_T_CANON = 196940.0
ARCH_KW = {arch: [float(v) for v in kw] for arch, kw in _P.capacity_domain.arch_types.items()}
TOL_F_ABS = 1e-6          # CNY/100km, matches the delivered 1e-6-relative audit rule
TOL_COMP_ABS = 1e-6
TOL_DENOM_FULL = 1e-9     # full-precision ledgers
TOL_CAP_ABS = 0.01        # CNY; the re-costed BY_DESIGN table rounds battery_capital to
                          # 8 decimals (~2e-6 CNY for Np=91..92), a pure display rounding


# ---------------------------------------------------------------- helpers ------
def json_list(txt):
    txt = (txt or "").strip()
    if not txt:
        return []
    if txt.startswith("["):
        return [float(v) for v in json.loads(txt)]
    return [float(txt)]


def split_ledger_line(line, n_scalar_before_list):
    """Recover a CSV line whose list field was written without quoting.

    For the lc_* LIFECYCLE_TRIPS.csv the column order is
    sc1..sc10, stack_loss, battery_pwl_loss  (10 scalars before the list).
    For LIFECYCLE_DESIGNS.csv the list column B_fc_json is followed by B_bat,
    fc_capital_total_CNY, battery_capital_CNY (i.e. three columns after the list).
    """
    parts = line.split(",", n_scalar_before_list)
    rest = parts[-1]
    return parts[:-1], rest


def read_unquoted_ledger_csv(path: Path):
    """Read LIFECYCLE_TRIPS.csv written without quoting of the stack_loss list."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    header = lines[0].split(",")
    n_before = header.index("stack_loss")
    rows, dropped_by_naive = [], 0
    for ln in lines[1:]:
        if not ln.strip():
            continue
        parts = ln.split(",", n_before)
        rest = parts[-1]
        sl_txt, bpl = rest.rsplit(",", 1)
        vals = parts[:-1] + [sl_txt, bpl]
        if len(vals) != len(header):
            raise ValueError(f"bad ledger row in {path.name}: {ln[:120]}")
        rec = dict(zip(header, vals))
        rows.append(rec)
    # how many rows would a plain csv reader lose?
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        rd = csv.reader(fh)
        next(rd)
        for fields in rd:
            if len(fields) != len(header):
                dropped_by_naive += 1
    return rows, header, dropped_by_naive


def read_unquoted_designs_csv(path: Path):
    """Read LIFECYCLE_DESIGNS.csv whose B_fc_json list may be unquoted."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    header = lines[0].split(",")
    n_before = header.index("B_fc_json")
    n_after = len(header) - n_before - 1
    rows, dropped_by_naive = [], 0
    for ln in lines[1:]:
        if not ln.strip():
            continue
        parts = ln.split(",", n_before)
        rest = parts[-1]
        tail = rest.rsplit(",", n_after)
        list_txt = tail[0]
        vals = parts[:-1] + [list_txt] + tail[1:]
        if len(vals) != len(header):
            raise ValueError(f"bad design row in {path.name}: {ln[:120]}")
        rows.append(dict(zip(header, vals)))
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        rd = csv.reader(fh)
        next(rd)
        for fields in rd:
            if len(fields) != len(header):
                dropped_by_naive += 1
    return rows, dropped_by_naive


def rel(a, b):
    if b == 0:
        return float("nan")
    return (a - b) / b


def aggregate(rows, n_stack):
    """Rebuild DENOM and the per-km weighted aggregates from raw trip rows."""
    denom = 0.0
    num_h2 = 0.0
    num_fc = [0.0] * n_stack
    num_bat = 0.0
    sum_q = 0.0
    sum_d = 0.0
    sum_T = 0.0
    for r in rows:
        q = float(r["q"])
        T = float(r["duration_s"])
        d = float(r["distance_km"])
        w = q / T
        denom += w * d
        num_h2 += w * float(r["hydrogen_kg"])
        sl = [float(v) for v in r["_stack_loss"]]
        if len(sl) != n_stack:
            raise ValueError(f"stack count {len(sl)} != {n_stack}")
        for i, v in enumerate(sl):
            num_fc[i] += w * v
        num_bat += w * float(r["battery_pwl_loss"])
        sum_q += q
        sum_d += d
        sum_T += T
    if denom <= 0:
        raise ValueError("non-positive DENOM")
    return {
        "DENOM": denom,
        "H_bar_kg_per_km": num_h2 / denom,
        "L_fc_bar_per_km": [v / denom for v in num_fc],
        "L_bat_bar_per_km": num_bat / denom,
        "sum_q": sum_q, "sum_distance_km": sum_d, "sum_duration_s": sum_T,
        "n_trips": len(rows),
    }


def evaluate(types, np_, endpoint, agg, fc_capital_table, battery_capital_table,
             capital_source):
    """Evaluate F from the aggregates; capital is taken from the delivered DESIGN table
    and independently cross-checked against price*rated-capacity."""
    p = PRICES[endpoint]
    scale = 100.0 / D_MAX_KM
    # --- capital identity checks (task requirement: do NOT back-solve capital from F)
    fc_cap_identity = [float(t) * p["fc"] for t in types]
    bat_cap_identity = float(np_) * KWH_PER_STRING * p["battery"]
    checks = {
        "fc_capital_identity_abs_diff_CNY": abs(sum(fc_cap_identity) - fc_capital_table),
        "battery_capital_identity_abs_diff_CNY": abs(bat_cap_identity - battery_capital_table),
        "fc_capital_identity_ok": abs(sum(fc_cap_identity) - fc_capital_table) <= TOL_CAP_ABS,
        "battery_capital_identity_ok": abs(bat_cap_identity - battery_capital_table) <= TOL_CAP_ABS,
        "capital_source": capital_source,
    }
    # Corrected Pei full-lifetime normalisation, identical to lifecycle_econ:
    # B_fc = D_max * L_fc_bar * FC_LIFE_SCALE with FC_LIFE_SCALE = 1/EOL_SOH_LOSS.
    B_fc = [D_MAX_KM * v * FC_LIFE_SCALE for v in agg["L_fc_bar_per_km"]]
    B_bat = D_MAX_KM * agg["L_bat_bar_per_km"]
    # per-stack investment split: use the identity capital (== table within tolerance)
    I_fc = [c * max(1.0, b) for c, b in zip(fc_cap_identity, B_fc)]
    I_bat = bat_cap_identity * max(1.0, B_bat)
    h2 = 100.0 * p["h2"] * agg["H_bar_kg_per_km"]
    fc_init = sum(scale * c for c in fc_cap_identity)
    fc_repl = sum(scale * c * max(0.0, b - 1.0) for c, b in zip(fc_cap_identity, B_fc))
    bat_init = scale * bat_cap_identity
    bat_repl = scale * bat_cap_identity * max(0.0, B_bat - 1.0)
    F = h2 + fc_init + fc_repl + bat_init + bat_repl
    # consistency of the two equivalent closed forms
    F_closed = (h2 + scale * (sum(I_fc) + I_bat))
    return {
        "DENOM": agg["DENOM"],
        "H2_kg_per_100km": 100.0 * agg["H_bar_kg_per_km"],
        "H_bar_kg_per_km": agg["H_bar_kg_per_km"],
        "L_fc_bar_per_km": agg["L_fc_bar_per_km"],
        "L_bat_bar_per_km": agg["L_bat_bar_per_km"],
        "B_fc": B_fc, "B_bat": B_bat,
        "fc_life_scale": FC_LIFE_SCALE,
        "fc_life_normalisation": "B_fc = D_max * L_fc_bar * FC_LIFE_SCALE; FC_LIFE_SCALE = params.degradation.fc_life_scale = 1/EOL_SOH_LOSS",
        "fc_capital_CNY_per_stack": fc_cap_identity,
        "fc_capital_total_CNY": sum(fc_cap_identity),
        "battery_capital_CNY": bat_cap_identity,
        "hydrogen_cost_CNY_per_100km": h2,
        "fc_initial_cost_CNY_per_100km": fc_init,
        "fc_replacement_cost_CNY_per_100km": fc_repl,
        "battery_initial_cost_CNY_per_100km": bat_init,
        "battery_replacement_cost_CNY_per_100km": bat_repl,
        "lifecycle_total_cost_CNY_per_100km": F,
        "F_closed_form_CNY_per_100km": F_closed,
        "closed_form_abs_diff": abs(F - F_closed),
        **checks,
    }


# --------------------------------------------------------------- loaders -------
def load_lc_stage(stage: str, endpoint: str):
    d = LC / "03_NEW_CAPACITY_SIZING" / "solves" / stage
    designs, drop_d = read_unquoted_designs_csv(d / "LIFECYCLE_DESIGNS.csv")
    trip_rows, header, drop_t = read_unquoted_ledger_csv(d / "LIFECYCLE_TRIPS.csv")
    groups = {}
    for r in trip_rows:
        r["_stack_loss"] = json_list(r["stack_loss"])
        groups.setdefault((r["arch"], int(r["np"])), []).append(r)
    out = {"designs": designs, "groups": groups, "header": header,
           "dropped_designs_naive_csv": drop_d, "dropped_trips_naive_csv": drop_t,
           "path_designs": str(d / "LIFECYCLE_DESIGNS.csv"),
           "path_trips": str(d / "LIFECYCLE_TRIPS.csv")}
    return out


def load_recost_official():
    d = LC / "02_HISTORICAL_MIQP_REUSE" / "recost_official_r3"
    by_design = {}
    with (d / "R3_NEW_OBJECTIVE_BY_DESIGN.csv").open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            by_design[r["group_id"]] = r
    groups = {}
    with (d / "R3_NEW_OBJECTIVE_TRIPS.csv").open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["stage"] not in ("s1", "s2"):
                continue
            if r["mass_t"].strip() != "30":
                continue
            if r["input_convention"].strip() != "CORRECTED_R3_INTERVALR3":
                continue
            if r["endpoint"] not in ("2025", "2030"):
                continue
            r["_stack_loss"] = json_list(r["stack_loss"])
            key = (r["stage"], r["arch"], int(r["np"]), r["endpoint"])
            groups.setdefault(key, []).append(r)
    return {"by_design": by_design, "groups": groups,
            "path_designs": str(d / "R3_NEW_OBJECTIVE_BY_DESIGN.csv"),
            "path_trips": str(d / "R3_NEW_OBJECTIVE_TRIPS.csv")}


def load_dell_ledgers():
    out = {}
    for tag in ("D1", "D2", "D3"):
        p = PCA / "stage" / f"LEDGER_{tag}.json"
        if not p.is_file():
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        groups = {}
        for c in d.get("cases", []):
            groups.setdefault(c["arch"], []).append(c)
        out[tag] = {"path": str(p), "stage": d.get("stage"),
                    "scenario": d.get("scenario"), "groups": groups}
    t10 = json.loads((PCA / "P0_07_T10_COMPARISON.json").read_text(encoding="utf-8"))
    return out, t10


# ------------------------------------------------------------------ main -------
def build_records():
    records = []
    meta = {}

    # ---- 1) local MAIN full runs -------------------------------------------------
    lc_meta = {}
    for stage, endpoint in (("lc_full_2025", "2025"), ("lc_full_2030", "2030")):
        st = load_lc_stage(stage, endpoint)
        lc_meta[stage] = {k: v for k, v in st.items() if k not in ("designs", "groups")}
        lc_meta[stage]["n_designs"] = len(st["designs"])
        lc_meta[stage]["n_trip_rows"] = sum(len(v) for v in st["groups"].values())
        for drow in st["designs"]:
            arch = drow["arch"]
            npv = int(drow["np"])
            types = ARCH_KW[arch]
            trips = st["groups"].get((arch, npv), [])
            agg = aggregate(trips, len(types))
            cap = evaluate(types, npv, endpoint, agg,
                           float(drow["fc_capital_total_CNY"]),
                           float(drow["battery_capital_CNY"]),
                           "LC/03_LIFECYCLE_DESIGNS.csv")
            F_del = float(drow["lifecycle_total_cost_CNY_per_100km"])
            comp_del = {
                "hydrogen_cost_CNY_per_100km": float(drow["hydrogen_cost_CNY_per_100km"]),
                "fc_initial_cost_CNY_per_100km": float(drow["fc_initial_cost_CNY_per_100km"]),
                "fc_replacement_cost_CNY_per_100km": float(drow["fc_replacement_cost_CNY_per_100km"]),
                "battery_initial_cost_CNY_per_100km": float(drow["battery_initial_cost_CNY_per_100km"]),
                "battery_replacement_cost_CNY_per_100km": float(drow["battery_replacement_cost_CNY_per_100km"]),
            }
            component_dev = {k: cap[k] - comp_del[k] for k in comp_del}
            max_comp_dev = max(abs(v) for v in component_dev.values())
            F_comp_sum = sum(comp_del.values())
            rec = {
                "source_kind": "lc_full_local",
                "stage": stage, "endpoint": endpoint, "design": f"{arch}|Np{npv}",
                "arch": arch, "np": npv, "population": drow["population"],
                "n_trips": len(trips), "n_trips_declared": int(drow["n_trips"]),
                "q_coverage": float(drow["q_coverage"]),
                "n_stacks": len(types),
                **{k: cap[k] for k in (
                    "DENOM", "H_bar_kg_per_km", "L_fc_bar_per_km", "L_bat_bar_per_km",
                    "B_fc", "B_bat", "H2_kg_per_100km",
                    "fc_capital_CNY_per_stack", "fc_capital_total_CNY",
                    "battery_capital_CNY")},
                "recomputed": {k: cap[k] for k in (
                    "hydrogen_cost_CNY_per_100km", "fc_initial_cost_CNY_per_100km",
                    "fc_replacement_cost_CNY_per_100km",
                    "battery_initial_cost_CNY_per_100km",
                    "battery_replacement_cost_CNY_per_100km",
                    "lifecycle_total_cost_CNY_per_100km")},
                "delivered": {"lifecycle_total_cost_CNY_per_100km": F_del, **comp_del},
                "F_recomputed": cap["lifecycle_total_cost_CNY_per_100km"],
                "F_delivered": F_del,
                "abs_dev_F": abs(cap["lifecycle_total_cost_CNY_per_100km"] - F_del),
                "rel_dev_F": rel(cap["lifecycle_total_cost_CNY_per_100km"], F_del),
                "abs_dev_components": component_dev,
                "max_abs_dev_component": max_comp_dev,
                "delivered_component_sum_minus_F": F_comp_sum - F_del,
                "fc_capital_identity_abs_diff_CNY": cap["fc_capital_identity_abs_diff_CNY"],
                "battery_capital_identity_abs_diff_CNY": cap["battery_capital_identity_abs_diff_CNY"],
                "fc_capital_identity_ok": cap["fc_capital_identity_ok"],
                "battery_capital_identity_ok": cap["battery_capital_identity_ok"],
                "closed_form_abs_diff": cap["closed_form_abs_diff"],
                "denom_vs_canonical_abs_diff": abs(agg["DENOM"] - DENOM_CANON),
                "sum_q": agg["sum_q"], "sum_distance_km": agg["sum_distance_km"],
                "sum_duration_s": agg["sum_duration_s"],
                "value_source_designs": st["path_designs"],
                "value_source_trips": st["path_trips"],
            }
            rec["status"] = _verdict(rec)
            records.append(rec)
        meta[stage] = lc_meta[stage]

    # ---- 2) official r3 re-costed designs ---------------------------------------
    rc = load_recost_official()
    rc_meta = {"path_designs": rc["path_designs"], "path_trips": rc["path_trips"],
               "n_groups_selected": len(rc["groups"])}
    for key, trips in sorted(rc["groups"].items()):
        stage, arch, npv, endpoint = key
        if len(trips) != 38:
            continue
        gid = f"{stage}|{arch}|Np{npv}|{endpoint}|m30"
        drow = rc["by_design"].get(gid)
        if drow is None:
            continue
        types = ARCH_KW[arch]
        agg = aggregate(trips, len(types))
        cap = evaluate(types, npv, endpoint, agg,
                       float(drow["fc_capital_total_CNY"]),
                       float(drow["battery_capital_CNY"]),
                       "LC/02_R3_NEW_OBJECTIVE_BY_DESIGN.csv")
        F_del = float(drow[f"F_{endpoint}_CNY_per_100km"])
        comp_del = {
            "hydrogen_cost_CNY_per_100km": float(drow["hydrogen_cost_CNY_per_100km"]),
            "fc_initial_cost_CNY_per_100km": float(drow["fc_initial_cost_CNY_per_100km"]),
            "fc_replacement_cost_CNY_per_100km": float(drow["fc_replacement_cost_CNY_per_100km"]),
            "battery_initial_cost_CNY_per_100km": float(drow["battery_initial_cost_CNY_per_100km"]),
            "battery_replacement_cost_CNY_per_100km": float(drow["battery_replacement_cost_CNY_per_100km"]),
        }
        component_dev = {k: cap[k] - comp_del[k] for k in comp_del}
        rec = {
            "source_kind": "recost_official_r3",
            "stage": stage, "endpoint": endpoint, "design": f"{arch}|Np{npv}",
            "arch": arch, "np": npv, "population": "COMPLETE_38",
            "n_trips": len(trips), "n_trips_declared": int(drow["n_accepted"]),
            "q_coverage": float(sum(float(r["q"]) for r in trips)),
            "n_stacks": len(types),
            **{k: cap[k] for k in (
                "DENOM", "H_bar_kg_per_km", "L_fc_bar_per_km", "L_bat_bar_per_km",
                "B_fc", "B_bat", "H2_kg_per_100km",
                "fc_capital_CNY_per_stack", "fc_capital_total_CNY",
                "battery_capital_CNY")},
            "recomputed": {k: cap[k] for k in (
                "hydrogen_cost_CNY_per_100km", "fc_initial_cost_CNY_per_100km",
                "fc_replacement_cost_CNY_per_100km",
                "battery_initial_cost_CNY_per_100km",
                "battery_replacement_cost_CNY_per_100km",
                "lifecycle_total_cost_CNY_per_100km")},
            "delivered": {"lifecycle_total_cost_CNY_per_100km": F_del, **comp_del},
            "F_recomputed": cap["lifecycle_total_cost_CNY_per_100km"],
            "F_delivered": F_del,
            "abs_dev_F": abs(cap["lifecycle_total_cost_CNY_per_100km"] - F_del),
            "rel_dev_F": rel(cap["lifecycle_total_cost_CNY_per_100km"], F_del),
            "abs_dev_components": component_dev,
            "max_abs_dev_component": max(abs(v) for v in component_dev.values()),
            "delivered_component_sum_minus_F": sum(comp_del.values()) - F_del,
            "fc_capital_identity_abs_diff_CNY": cap["fc_capital_identity_abs_diff_CNY"],
            "battery_capital_identity_abs_diff_CNY": cap["battery_capital_identity_abs_diff_CNY"],
            "fc_capital_identity_ok": cap["fc_capital_identity_ok"],
            "battery_capital_identity_ok": cap["battery_capital_identity_ok"],
            "closed_form_abs_diff": cap["closed_form_abs_diff"],
            "denom_vs_canonical_abs_diff": abs(agg["DENOM"] - DENOM_CANON),
            "sum_q": agg["sum_q"], "sum_distance_km": agg["sum_distance_km"],
            "sum_duration_s": agg["sum_duration_s"],
            "value_source_designs": rc["path_designs"],
            "value_source_trips": rc["path_trips"],
        }
        rec["status"] = _verdict(rec)
        records.append(rec)
    meta["recost_official_r3"] = rc_meta

    # ---- 3) DELL cross-node replicas --------------------------------------------
    dell, t10 = load_dell_ledgers()
    t10_by_design = {r["design"]: r for r in t10.get("T10_rows", [])}
    for tag, d in sorted(dell.items()):
        for arch, cases in sorted(d["groups"].items()):
            cases = [c for c in cases if c.get("gate_pass")]
            if not cases:
                continue
            npv = int(cases[0]["np"])
            endpoint = str(d["scenario"])
            types = ARCH_KW[arch]
            trips = []
            for c in cases:
                trips.append({"q": c["q"], "duration_s": c["T_s"],
                              "distance_km": c["d_km"],
                              "hydrogen_kg": c["hydrogen_kg"],
                              "battery_pwl_loss": c["battery_pwl_loss"],
                              "_stack_loss": [float(v) for v in c["stack_loss"]]})
            agg = aggregate(trips, len(types))
            p = PRICES[endpoint]
            cap = evaluate(types, npv, endpoint, agg,
                           float(sum(t * p["fc"] for t in types)),
                           float(npv * KWH_PER_STRING * p["battery"]),
                           "identity (no design table on DELL side)")
            t10row = t10_by_design.get(f"{arch}|Np{npv}")
            F_del = float(t10row["F_real"]) if t10row else float("nan")
            rec = {
                "source_kind": "dell_cross_node",
                "stage": f"DELL_{tag}", "endpoint": endpoint,
                "design": f"{arch}|Np{npv}", "arch": arch, "np": npv,
                "population": "COMPLETE_38" if len(trips) == 38 else "SUBSET",
                "n_trips": len(trips), "n_trips_declared": len(trips),
                "q_coverage": agg["sum_q"], "n_stacks": len(types),
                **{k: cap[k] for k in (
                    "DENOM", "H_bar_kg_per_km", "L_fc_bar_per_km", "L_bat_bar_per_km",
                    "B_fc", "B_bat", "H2_kg_per_100km",
                    "fc_capital_CNY_per_stack", "fc_capital_total_CNY",
                    "battery_capital_CNY")},
                "recomputed": {k: cap[k] for k in (
                    "hydrogen_cost_CNY_per_100km", "fc_initial_cost_CNY_per_100km",
                    "fc_replacement_cost_CNY_per_100km",
                    "battery_initial_cost_CNY_per_100km",
                    "battery_replacement_cost_CNY_per_100km",
                    "lifecycle_total_cost_CNY_per_100km")},
                "delivered": {"lifecycle_total_cost_CNY_per_100km": F_del,
                              "t10_gap_max": t10row.get("gap_max") if t10row else None,
                              "t10_gate": t10row.get("gate") if t10row else None},
                "F_recomputed": cap["lifecycle_total_cost_CNY_per_100km"],
                "F_delivered": F_del,
                "abs_dev_F": abs(cap["lifecycle_total_cost_CNY_per_100km"] - F_del),
                "rel_dev_F": rel(cap["lifecycle_total_cost_CNY_per_100km"], F_del),
                "abs_dev_components": {},
                "max_abs_dev_component": 0.0,
                "delivered_component_sum_minus_F": 0.0,
                "fc_capital_identity_abs_diff_CNY": cap["fc_capital_identity_abs_diff_CNY"],
                "battery_capital_identity_abs_diff_CNY": cap["battery_capital_identity_abs_diff_CNY"],
                "fc_capital_identity_ok": cap["fc_capital_identity_ok"],
                "battery_capital_identity_ok": cap["battery_capital_identity_ok"],
                "closed_form_abs_diff": cap["closed_form_abs_diff"],
                "denom_vs_canonical_abs_diff": abs(agg["DENOM"] - DENOM_CANON),
                "sum_q": agg["sum_q"], "sum_distance_km": agg["sum_distance_km"],
                "sum_duration_s": agg["sum_duration_s"],
                "value_source_designs": str(PCA / "P0_07_T10_COMPARISON.json"),
                "value_source_trips": d["path"],
            }
            # compare the DELL component split too (hydrogen/fc_init/bat_init present in T10)
            if t10row:
                for k_src, k_dst in (("hydrogen", "hydrogen_cost_CNY_per_100km"),
                                     ("fc_init", "fc_initial_cost_CNY_per_100km"),
                                     ("bat_init", "battery_initial_cost_CNY_per_100km")):
                    rec["abs_dev_components"][k_dst] = cap[k_dst] - float(t10row[k_src])
            rec["status"] = _verdict(rec)
            records.append(rec)
    meta["dell"] = {tag: {"path": d["path"], "n_designs": len(d["groups"])}
                    for tag, d in dell.items()}
    meta["t10_path"] = str(PCA / "P0_07_T10_COMPARISON.json")
    return records, meta


def _verdict(rec):
    ok = rec["abs_dev_F"] <= TOL_F_ABS
    ok = ok and rec["max_abs_dev_component"] <= TOL_COMP_ABS
    ok = ok and rec["fc_capital_identity_ok"] and rec["battery_capital_identity_ok"]
    ok = ok and rec["delivered_component_sum_minus_F"] <= 1e-6
    ok = ok and rec["closed_form_abs_diff"] <= 1e-9
    return "PASS" if ok else "FAIL"


def cross_check_lead(records):
    """Compare my independent recompute with the Lead's independent recompute."""
    if not LEAD_VERIFY.is_file():
        return {"available": False, "path": str(LEAD_VERIFY)}
    d = json.loads(LEAD_VERIFY.read_text(encoding="utf-8"))
    lead = {}
    for r in d.get("records", []):
        lead[(str(r["scenario"]), r["design"])] = r
    diffs = []
    for rec in records:
        if rec["source_kind"] != "lc_full_local":
            continue
        k = (rec["endpoint"], rec["design"])
        if k not in lead:
            continue
        lf = float(lead[k]["F_recomputed"])
        diffs.append({"endpoint": rec["endpoint"], "design": rec["design"],
                      "this_script_F": rec["F_recomputed"],
                      "lead_script_F": lf,
                      "abs_diff": abs(rec["F_recomputed"] - lf)})
    return {
        "available": True, "path": str(LEAD_VERIFY),
        "lead_records": len(lead), "compared": len(diffs),
        "max_abs_diff": max((x["abs_diff"] for x in diffs), default=0.0),
        "max_abs_diff_le_1e-9": all(x["abs_diff"] <= 1e-9 for x in diffs),
        "details": diffs,
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DELIVERY / "_BUILD" / "capacity" / "out_verify"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    records, meta = build_records()
    lead_x = cross_check_lead(records)

    n = len(records)
    n_pass = sum(1 for r in records if r["status"] == "PASS")
    n_fail = n - n_pass
    official = [r for r in records
                if r["source_kind"] == "lc_full_local" and r["population"] == "FULL"]
    worst = max(records, key=lambda r: r["abs_dev_F"])
    payload = {
        "schema": "verify_independent_F_workflowC_v2",
        "generated_at": "2026-12-06T09:40:00+08:00",
        "role": "Work-flow C independent recomputation of the formal upper objective F",
        "method": (
            "Rebuild DENOM/H_bar/L_fc_bar/L_bat_bar/B/capital/five components/F from the raw "
            "per-trip physical ledger (q, duration_s, distance_km, hydrogen_kg, stack_loss[], "
            "battery_pwl_loss) + the architecture rated-kW list + the official 2025/2030 prices. "
            "The delivered per-design F is NOT used as an input. Capital is taken from the "
            "delivered design table (fc_capital_total_CNY, battery_capital_CNY) and "
            "independently cross-checked against price x rated-capacity; capital is never "
            "back-solved from F.  NOTE: lifecycle_econ is NOT imported."
        ),
        "constants": {
            "D_MAX_KM": D_MAX_KM, "KWH_PER_STRING": KWH_PER_STRING,
            "KW_PER_STRING": KW_PER_STRING, "CELLS_PER_STRING": CELLS_PER_STRING,
            "V_CELL": V_CELL, "C_CELL": C_CELL, "PRICES": PRICES,
            "DENOM_r3_canonical_expected": DENOM_CANON,
            "SUM_DIST_canonical_expected_km": SUM_DIST_CANON,
            "SUM_T_canonical_expected_s": SUM_T_CANON,
            "ABS_TOL_F_CNY_per_100km": TOL_F_ABS,
            "ABS_TOL_COMPONENT_CNY_per_100km": TOL_COMP_ABS,
            "ABS_TOL_CAPITAL_CNY": TOL_CAP_ABS,
        },
        "inputs": meta,
        "csv_defect_note": (
            "The lc_* LIFECYCLE_DESIGNS/TRIPS CSVs join the JSON list field without CSV "
            "quoting (independent audit A8). A naive csv.reader silently drops multi-stack "
            "rows; this script recovers them by a position-aware split. Dropped-row counts "
            "are reported per file in inputs.lc_full_*."
        ),
        "summary": {
            "n_records": n, "n_pass": n_pass, "n_fail": n_fail,
            "n_official_full_pass": sum(1 for r in official if r["status"] == "PASS"),
            "n_official_full": len(official),
            "max_abs_dev_F_CNY_per_100km": worst["abs_dev_F"],
            "max_abs_dev_F_design": f'{worst["design"]}|{worst["endpoint"]}|{worst["source_kind"]}',
            "max_abs_dev_component_CNY_per_100km": max(r["max_abs_dev_component"] for r in records),
            "all_fc_capital_identity_ok": all(r["fc_capital_identity_ok"] for r in records),
            "all_battery_capital_identity_ok": all(r["battery_capital_identity_ok"] for r in records),
            "verdict": "PASS" if n_fail == 0 else "FAIL",
        },
        "cross_check_vs_lead_independent_script": lead_x,
        "records": records,
    }
    (out / "VERIFY_INDEPENDENT_F.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    cols = ["source_kind", "stage", "endpoint", "design", "arch", "np", "population",
            "n_trips", "n_trips_declared", "q_coverage", "status",
            "F_delivered", "F_recomputed", "abs_dev_F", "rel_dev_F",
            "max_abs_dev_component", "delivered_component_sum_minus_F",
            "fc_capital_identity_abs_diff_CNY", "battery_capital_identity_abs_diff_CNY",
            "denom_vs_canonical_abs_diff", "H2_kg_per_100km", "B_bat"]
    with (out / "VERIFY_INDEPENDENT_F.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in records:
            w.writerow(r)

    print(json.dumps(payload["summary"], ensure_ascii=False, indent=1))
    print(json.dumps({k: v for k, v in lead_x.items() if k != "details"},
                     ensure_ascii=False, indent=1))
    print("out:", out)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
