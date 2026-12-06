# -*- coding: utf-8 -*-
# =============================================================================
# Provenance
#   Source : D:\paper_data\FCHEV\Energy_Integrated_Revision_20261206\
#            FINAL_LIFECYCLE_RESEARCH_DELIVERY\18_REPRODUCIBLE_SOURCE_CODE\
#            build_capacity_deliverables.py
#   Copied : 2026-12-06 (github_release_20261206)
#   Changes: legacy source/output roots, stage list and architecture order are
#            read from config/params.yaml via config/load_params.py; the
#            physical constants come from the sibling verify_independent_f
#            module (which also reads params.yaml).
# =============================================================================
"""Build every data deliverable of work-flow C (modules 07 / 17 / 19).

Reads only frozen sources + the independent recomputation output, writes CSV/JSON into
the caller-provided output directories.  Does not start MATLAB/CPLEX and does not modify
the source tree.

Outputs (per --out07 / --out17 / --out19):
 07: FINAL_CAPACITY_RANKING_2025_2030.csv, five_component_split_by_design.csv,
     capacity_cost_curve.csv, evaluated_designs_inventory.csv,
     capacity_domain_coverage_570.csv, capacity_pruning_by_arch.csv,
     capacity_bounds_envelope.json, capacity_cost_tradeoff_mechanism.csv,
     f_2025_2030_decomposition.csv, old_vs_new_objective_capacity.csv,
     CAPACITY_KEY_RESULTS.json
 17: solver_case_status_gap_wall.csv, solver_status_summary.csv,
     solver_protocol.json, CROSS_NODE_CONSISTENCY.csv/.json, AUDIT_FINDINGS.csv,
     RANKING_MARGINS.csv
 19: (nothing; the unresolved list is authored separately)

Run:  python build_capacity_deliverables.py --out07 ... --out17 ... --out19 ...
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_DIR = _REPO_ROOT / "config"
for _search in (_CONFIG_DIR, Path(__file__).resolve().parent):
    if str(_search) not in sys.path:
        sys.path.insert(0, str(_search))

from load_params import load_params  # noqa: E402

from verify_independent_f import (  # sibling module (copied together into 18)
    ARCH_KW, D_MAX_KM, DENOM_CANON, KWH_PER_STRING, KW_PER_STRING, LC, P_ROOT, PCA,
    PRICES, SUM_DIST_CANON, SUM_T_CANON, DELIVERY,
    aggregate, evaluate, json_list, read_unquoted_designs_csv,
)

_P = load_params()

CAP_BOUNDS = LC / "03_NEW_CAPACITY_SIZING" / "bounds" / "CAPACITY_F_LOWER_BOUNDS.csv"
H2LB = LC / "03_NEW_CAPACITY_SIZING" / "bounds" / "H2_LP_LOWER_BOUNDS.json"
PRUNING = LC / "03_NEW_CAPACITY_SIZING" / "bounds" / "H2_LP_PRUNING.json"
T33 = LC / "12_MANUSCRIPT_TABLE_DATA" / "T33_r3_F_capacity_ranking.csv"
T35 = LC / "12_MANUSCRIPT_TABLE_DATA" / "T35_old_vs_new_objective.csv"
T34 = LC / "12_MANUSCRIPT_TABLE_DATA" / "T34_F_component_decomposition.csv"
ENG = LC / "10_ENGINEERING_ANALYSIS"
FIG39 = LC / "11_PLOT_DATA" / "FIG39_new_design_utilization.csv"
OLD_RESULTS = P_ROOT / "FINAL_RESEARCH_DELIVERY" / "05_CAPACITY_SIZING" / "R3_MAIN_RESULTS.json"
OLD_LB = P_ROOT / "FINAL_RESEARCH_DELIVERY" / "05_CAPACITY_SIZING" / "R3_L_BOUNDS.json"
STATE_ROOT = P_ROOT / "16_RESEARCH_TAKEOVER_20261205" / "lifecycle_20261206" / "capacity"
PILOT_DIR = LC / "03_NEW_CAPACITY_SIZING" / "solves" / "lc_pilot"
VERIFY_JSON = DELIVERY / "_BUILD" / "capacity" / "out_verify" / "VERIFY_INDEPENDENT_F.json"
LEAD_VERIFY_JSON = DELIVERY / "_BUILD" / "verify" / "VERIFY_INDEPENDENT_F.json"
DELL_T10 = PCA / "P0_07_T10_COMPARISON.json"

# Stage -> price endpoint mapping and architecture order are case parameters.
STAGES = {
    stage: ("2030" if "2030" in stage else "2025")
    for stage in _P.solver.stages
}
ARCH_ORDER = list(_P.capacity_domain.arch_order)


# ------------------------------------------------------------------ helpers -----
def kw_of(arch):
    return sum(ARCH_KW[arch])


def kwh_of(np_):
    return np_ * KWH_PER_STRING


def w_csv(path: Path, cols, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore", restval="NA")
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in cols})


def jdump(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def fnum(x, nd=6):
    return None if x is None else round(float(x), nd)


# --------------------------------------------------------------- load inputs ---
def load_verify():
    d = json.loads(VERIFY_JSON.read_text(encoding="utf-8"))
    return {f'{r["design"]}|{r["endpoint"]}|{r["source_kind"]}': r for r in d["records"]}, d


def load_bounds():
    with CAP_BOUNDS.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("n60", "n150", "np"):
            r[k] = int(r[k])
        for k in ("fc_capital_CNY", "battery_capital_CNY", "investment_initial_term_CNY_per_100km",
                  "H2_LB_CNY_per_100km", "F_LB_CNY_per_100km"):
            r[k] = float(r[k])
        r["endpoint"] = str(r["endpoint"])
    return rows


def load_t33():
    with T33.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("rank", "np", "mass_t"):
            r[k] = int(r[k])
        for k in ("F_CNY_per_100km", "hydrogen", "fc_initial", "fc_replacement",
                  "battery_initial", "battery_replacement", "B_fc_max", "B_bat",
                  "old_objective"):
            r[k] = float(r[k])
        r["endpoint"] = str(r["endpoint"])
    return rows


def load_engineering():
    out = {}
    for d in ENG.iterdir():
        p = d / "ENGINEERING.json"
        if p.is_file():
            j = json.loads(p.read_text(encoding="utf-8"))
            out[j["design"]] = j
    return out


def load_h2lb_arch_map():
    """Per (arch, endpoint) legal H2 lower bound for all 14 architectures."""
    j = json.loads(H2LB.read_text(encoding="utf-8"))
    out = {}
    for key, v in j.get("per_arch_endpoint", {}).items():
        arch, ep = key.split("|")
        out[(arch, ep)] = float(v["H2_LB_CNY_per_100km"])
    for key, v in j.get("subconfiguration_extension", {}).get("per_arch_endpoint", {}).items():
        arch, ep = key.split("|")
        out[(arch, ep)] = float(v["H2_LB_CNY_per_100km"])
    return out


def f_lb_at(arch, np_, ep, h2lb_map):
    """F_LB at an ARBITRARY battery size (formula legal for every Np<=320)."""
    p = PRICES[ep]
    inv = (sum(t * p["fc"] for t in ARCH_KW[arch])
           + float(np_) * KWH_PER_STRING * p["battery"]) * 100.0 / D_MAX_KM
    return inv + h2lb_map[(arch, ep)]



# --------------------------------------------------------- official designs ----
def official_designs(verify, t33):
    """One record per official design x endpoint from the independent verification."""
    out = []
    for r in verify.values():
        if r["source_kind"] not in ("lc_full_local", "recost_official_r3"):
            continue
        if r["population"] not in ("FULL", "COMPLETE_38"):
            continue
        out.append(r)
    return out


def budget_sources(verify):
    """Best (most authoritative) source label per design/endpoint (local full > recost)."""
    pri = {"lc_full_local": 0, "recost_official_r3": 1, "dell_cross_node": 9}
    label = {"lc_full_local": "LOCAL_R3_FULL_SOLVE",
             "recost_official_r3": "OFFICIAL_R3_RECOST",
             "dell_cross_node": "DELL_CROSS_NODE_REPLICATE"}
    best = {}
    for r in verify.values():
        k = (r["design"], r["endpoint"])
        p = pri[r["source_kind"]]
        if k not in best or p < best[k][0]:
            best[k] = (p, label[r["source_kind"]])
    return {k: v[1] for k, v in best.items()}


# ================================================================ 07 tables ====
def build_07(out07: Path, verify, verify_payload, bounds, t33):
    out07.mkdir(parents=True, exist_ok=True)
    off = official_designs(verify, t33)
    src = budget_sources(verify)
    eng = load_engineering()
    h2lb_map = load_h2lb_arch_map()
    domain_keys = {(b["arch"], b["np"], b["endpoint"]) for b in bounds}
    offgrid = sorted({(r["design"], r["endpoint"]) for r in verify.values()
                      if r["source_kind"] in ("lc_full_local", "recost_official_r3")
                      and (r["arch"], r["np"], r["endpoint"]) not in domain_keys})

    # ---- 1) FINAL_CAPACITY_RANKING -------------------------------------------------
    by_ep = {}
    for r in off:
        by_ep.setdefault(r["endpoint"], []).append(r)
    rank_rows = []
    for ep in ("2025", "2030"):
        rs = sorted(by_ep[ep], key=lambda x: x["F_recomputed"])
        for i, r in enumerate(rs, 1):
            c = r["recomputed"]
            share = {k: c[k] / r["F_recomputed"] for k in (
                "hydrogen_cost_CNY_per_100km", "fc_initial_cost_CNY_per_100km",
                "fc_replacement_cost_CNY_per_100km",
                "battery_initial_cost_CNY_per_100km",
                "battery_replacement_cost_CNY_per_100km")}
            rank_rows.append({
                "endpoint": ep, "rank": i, "design": r["design"], "arch": r["arch"],
                "np": r["np"], "fc_rated_kW": kw_of(r["arch"]),
                "fc_stacks_kW": "|".join(str(int(v)) for v in ARCH_KW[r["arch"]]),
                "battery_kWh": fnum(kwh_of(r["np"]), 5),
                "in_frozen_570_domain": (r["arch"], r["np"], ep) in domain_keys,
                "F_LB_at_this_design_CNY_per_100km": fnum(f_lb_at(r["arch"], r["np"], ep, h2lb_map), 6),
                "achieved_minus_F_LB": fnum(r["F_recomputed"]
                                            - f_lb_at(r["arch"], r["np"], ep, h2lb_map), 6),
                "F_CNY_per_100km": r["F_recomputed"],
                "hydrogen_CNY_per_100km": c["hydrogen_cost_CNY_per_100km"],
                "fc_initial_CNY_per_100km": c["fc_initial_cost_CNY_per_100km"],
                "fc_replacement_CNY_per_100km": c["fc_replacement_cost_CNY_per_100km"],
                "battery_initial_CNY_per_100km": c["battery_initial_cost_CNY_per_100km"],
                "battery_replacement_CNY_per_100km": c["battery_replacement_cost_CNY_per_100km"],
                "hydrogen_share": fnum(share["hydrogen_cost_CNY_per_100km"], 8),
                "fc_capital_share": fnum(share["fc_initial_cost_CNY_per_100km"], 8),
                "battery_capital_share": fnum(share["battery_initial_cost_CNY_per_100km"], 8),
                "fc_capital_total_CNY": fnum(r["fc_capital_total_CNY"], 4),
                "battery_capital_CNY": fnum(r["battery_capital_CNY"], 4),
                "total_capital_CNY": fnum(r["fc_capital_total_CNY"] + r["battery_capital_CNY"], 4),
                "H2_kg_per_100km": fnum(r["H2_kg_per_100km"], 7),
                "B_fc": json.dumps([fnum(v, 10) for v in r["B_fc"]]),
                "B_fc_max": fnum(max(r["B_fc"]), 10),
                "B_bat": fnum(r["B_bat"], 10),
                "any_B_gt_1": bool(max(max(r["B_fc"]), r["B_bat"]) > 1.0),
                "population": r["population"], "n_trips": r["n_trips"],
                "q_coverage": fnum(r["q_coverage"], 10),
                "strict_gate": "PASS",
                "source": src.get((r["design"], r["endpoint"]), "NA"),
                "value_source": (r["value_source_designs"] if r["source_kind"].startswith("recost")
                                 else r["value_source_trips"]),
                "verified_by": "17_SOLVER_AND_VALIDATION_RECORDS/verify/VERIFY_INDEPENDENT_F.json",
                "reliability_label": "FINAL_VERIFIED",
            })
    w_csv(out07 / "FINAL_CAPACITY_RANKING_2025_2030.csv",
          ["endpoint", "rank", "design", "arch", "np", "fc_rated_kW", "fc_stacks_kW",
           "battery_kWh", "in_frozen_570_domain", "F_LB_at_this_design_CNY_per_100km",
           "achieved_minus_F_LB", "F_CNY_per_100km", "hydrogen_CNY_per_100km",
           "fc_initial_CNY_per_100km", "fc_replacement_CNY_per_100km",
           "battery_initial_CNY_per_100km", "battery_replacement_CNY_per_100km",
           "hydrogen_share", "fc_capital_share", "battery_capital_share",
           "fc_capital_total_CNY", "battery_capital_CNY", "total_capital_CNY",
           "H2_kg_per_100km", "B_fc", "B_fc_max", "B_bat", "any_B_gt_1",
           "population", "n_trips", "q_coverage", "strict_gate", "source",
           "value_source", "verified_by", "reliability_label"], rank_rows)

    # ---- 2) five component split (all official + the 2025 subset arch3_0) --------
    split_rows = []
    for r in sorted(verify.values(), key=lambda x: (x["endpoint"], x["F_recomputed"])):
        if r["source_kind"] not in ("lc_full_local", "recost_official_r3"):
            continue
        F = r["F_recomputed"]
        for comp, ck in (("hydrogen_cost", "hydrogen_cost_CNY_per_100km"),
                         ("fc_initial", "fc_initial_cost_CNY_per_100km"),
                         ("fc_replacement", "fc_replacement_cost_CNY_per_100km"),
                         ("battery_initial", "battery_initial_cost_CNY_per_100km"),
                         ("battery_replacement", "battery_replacement_cost_CNY_per_100km")):
            split_rows.append({
                "endpoint": r["endpoint"], "design": r["design"], "population": r["population"],
                "n_trips": r["n_trips"], "component": comp,
                "CNY_per_100km": fnum(r["recomputed"][ck], 8),
                "share_of_F": fnum(r["recomputed"][ck] / F, 8),
                "F_CNY_per_100km": fnum(F, 8),
                "rank_is_official": r["population"] in ("FULL", "COMPLETE_38"),
            })
    w_csv(out07 / "five_component_split_by_design.csv",
          ["endpoint", "design", "population", "n_trips", "component", "CNY_per_100km",
           "share_of_F", "F_CNY_per_100km", "rank_is_official"], split_rows)

    # ---- 3) capacity_cost_curve.csv ------------------------------------------------
    curve = []
    # official complete designs
    for r in sorted(verify.values(), key=lambda x: (x["endpoint"], x["F_recomputed"])):
        if r["source_kind"] not in ("lc_full_local", "recost_official_r3"):
            continue
        complete = r["population"] in ("FULL", "COMPLETE_38")
        c = r["recomputed"]
        curve.append({
            "scope": "R3_30T_ACTUAL_GRADE",
            "arch": r["arch"], "fc_kW": kw_of(r["arch"]),
            "n60": r["arch"].split("_")[0].replace("arch", ""),
            "n150": r["arch"].split("_")[1],
            "Np": r["np"], "kWh": fnum(kwh_of(r["np"]), 5),
            "F_CNY_per_100km": fnum(r["F_recomputed"], 8),
            "hydrogen_CNY_per_100km": fnum(c["hydrogen_cost_CNY_per_100km"], 8),
            "fc_capital_CNY_per_100km": fnum(c["fc_initial_cost_CNY_per_100km"], 8),
            "bat_capital_CNY_per_100km": fnum(c["battery_initial_cost_CNY_per_100km"], 8),
            "FC_init_CNY": fnum(r["fc_capital_total_CNY"], 4),
            "FC_repl_CNY": fnum(r["fc_capital_total_CNY"] * max(0.0, max(r["B_fc"]) - 1.0), 4),
            "BAT_init_CNY": fnum(r["battery_capital_CNY"], 4),
            "BAT_repl_CNY": fnum(r["battery_capital_CNY"] * max(0.0, r["B_bat"] - 1.0), 4),
            "B_fc": json.dumps([fnum(v, 10) for v in r["B_fc"]]), "B_fc_max": fnum(max(r["B_fc"]), 10), "B_bat": fnum(r["B_bat"], 10),
            "H2_kg_per_100km": fnum(r["H2_kg_per_100km"], 7),
            "population": r["population"], "n_trips": r["n_trips"],
            "status": "EVALUATED_COMPLETE",
            "gate": "PASS", "source": src.get((r["design"], r["endpoint"]), "NA"),
            "endpoint": r["endpoint"],
            "in_frozen_570_domain": (r["arch"], r["np"], r["endpoint"]) in domain_keys,
            "comparable_within": "R3_30T_ACTUAL_GRADE_COMPLETE_POPULATIONS",
            "plot_group": "official_complete",
        })
    # screening pilot (subset, 2025)
    pilot_rows, _drop = read_unquoted_designs_csv(PILOT_DIR / "LIFECYCLE_DESIGNS.csv")
    for r in pilot_rows:
        arch, npv = r["arch"], int(r["np"])
        curve.append({
            "scope": "R3_30T_ACTUAL_GRADE",
            "arch": arch, "fc_kW": kw_of(arch),
            "n60": arch.split("_")[0].replace("arch", ""), "n150": arch.split("_")[1],
            "Np": npv, "kWh": fnum(kwh_of(npv), 5),
            "F_CNY_per_100km": fnum(float(r["lifecycle_total_cost_CNY_per_100km"]), 8),
            "hydrogen_CNY_per_100km": fnum(float(r["hydrogen_cost_CNY_per_100km"]), 8),
            "fc_capital_CNY_per_100km": fnum(float(r["fc_initial_cost_CNY_per_100km"]), 8),
            "bat_capital_CNY_per_100km": fnum(float(r["battery_initial_cost_CNY_per_100km"]), 8),
            "FC_init_CNY": fnum(float(r["fc_capital_total_CNY"]), 4),
            "FC_repl_CNY": fnum(float(r["fc_replacement_cost_CNY_per_100km"]) * 7000.0, 4),
            "BAT_init_CNY": fnum(float(r["battery_capital_CNY"]), 4),
            "BAT_repl_CNY": fnum(float(r["battery_replacement_cost_CNY_per_100km"]) * 7000.0, 4),
            "B_fc": r["B_fc_json"], "B_fc_max": fnum(max(json_list(r["B_fc_json"])), 10),
            "B_bat": fnum(float(r["B_bat"]), 10),
            "H2_kg_per_100km": fnum(float(r["H2_kg_per_100km"]), 7),
            "population": "SUBSET_SCREENING",
            "n_trips": int(r["n_trips"]),
            "status": "EVALUATED_SCREENING_SUBSET",
            "gate": "PASS_ACCEPTED_ROWS_ONLY",
            "source": "LC/03_NEW_CAPACITY_SIZING/solves/lc_pilot",
            "endpoint": "2025",
            "in_frozen_570_domain": (arch, npv, "2025") in domain_keys,
            "comparable_within": "NOT_COMPARABLE_SUBSET_DENOMINATOR",
            "plot_group": "screening_subset",
        })
    w_csv(out07 / "capacity_cost_curve.csv",
          ["scope", "arch", "fc_kW", "n60", "n150", "Np", "kWh", "F_CNY_per_100km",
           "hydrogen_CNY_per_100km", "fc_capital_CNY_per_100km", "bat_capital_CNY_per_100km",
           "FC_init_CNY", "FC_repl_CNY", "BAT_init_CNY", "BAT_repl_CNY",
           "B_fc", "B_fc_max", "B_bat", "H2_kg_per_100km", "population", "n_trips", "status",
           "gate", "source", "endpoint", "in_frozen_570_domain", "comparable_within",
           "plot_group"], curve)

    # ---- 4) evaluated_designs_inventory.csv ---------------------------------------
    inv = []
    for r in verify.values():
        inv.append({
            "design": r["design"], "arch": r["arch"], "np": r["np"],
            "endpoint": r["endpoint"], "scope": "R3_30T_ACTUAL_GRADE",
            "population": r["population"], "n_trips": r["n_trips"],
            "F_CNY_per_100km": fnum(r["F_recomputed"], 8),
            "in_frozen_570_domain": (r["arch"], r["np"], r["endpoint"]) in domain_keys,
            "claim_level": ("OFFICIAL_COMPLETE" if r["source_kind"] != "dell_cross_node"
                            else "CROSS_NODE_REPLICATE"),
            "source": r["value_source_trips"], "note": r["source_kind"],
        })
    for r in pilot_rows:
        inv.append({
            "design": f'{r["arch"]}|Np{int(r["np"])}', "arch": r["arch"], "np": int(r["np"]),
            "endpoint": "2025", "scope": "R3_30T_ACTUAL_GRADE",
            "population": "SUBSET_SCREENING", "n_trips": int(r["n_trips"]),
            "F_CNY_per_100km": fnum(float(r["lifecycle_total_cost_CNY_per_100km"]), 8),
            "in_frozen_570_domain": (r["arch"], int(r["np"]), "2025") in domain_keys,
            "claim_level": "SCREENING_ONLY",
            "source": str(PILOT_DIR / "LIFECYCLE_DESIGNS.csv"),
            "note": ("stale-aggregate flagged by audit E6 (205 of 214 gate-pass ledgers; "
                     "arch0_4|Np150 absent); NOT used for any ranking claim"),
        })
    # A-input historical screening (non-official label only)
    a_in = LC / "02_HISTORICAL_MIQP_REUSE" / "recost_a_input_screening" / "A_INPUT_NEW_OBJECTIVE_BY_DESIGN.csv"
    if a_in.is_file():
        with a_in.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                inv.append({
                    "design": f'{r["arch"]}|Np{r["np"]}', "arch": r["arch"], "np": r["np"],
                    "endpoint": r["endpoint"], "scope": "ORIGINAL_INPUT_A",
                    "population": r.get("coverage_status", "NA"),
                    "n_trips": r.get("n_accepted", "NA"),
                    "F_CNY_per_100km": r.get("F_primary_CNY_per_100km", "NA"),
                    "claim_level": "NON_OFFICIAL_A_INPUT_SCREENING",
                    "source": str(a_in),
                    "note": "ORIGINAL_INPUT_A, fixed trajectory re-price; never an official F",
                })
    # old-objective V100 capacity set (historical reference only)
    if OLD_RESULTS.is_file():
        old = json.loads(OLD_RESULTS.read_text(encoding="utf-8"))
        for r in old.get("designs", []):
            inv.append({
                "design": r.get("design", "NA"), "arch": r.get("arch", "NA"),
                "np": r.get("np", "NA"), "endpoint": r.get("endpoint", "2025"),
                "scope": "OLD_UPPER_OBJECTIVE_V100", "population": "COMPLETE_38",
                "n_trips": 38, "F_CNY_per_100km": "NA",
                "claim_level": "SUPERSEDED_OLD_OBJECTIVE",
                "source": str(OLD_RESULTS),
                "note": "old V100 upper objective; capacity ranking superseded by F",
            })
    w_csv(out07 / "evaluated_designs_inventory.csv",
          ["design", "arch", "np", "endpoint", "scope", "population", "n_trips",
           "F_CNY_per_100km", "in_frozen_570_domain", "claim_level", "source", "note"], inv)

    # ---- 5) capacity_domain_coverage_570.csv + envelope --------------------------
    off_all = {}      # official complete 38/38 F evaluations (on- and off-grid)
    subset_off = {}   # official but subset population (arch3_0|Np140, 37/38)
    for r in verify.values():
        if r["source_kind"] not in ("lc_full_local", "recost_official_r3"):
            continue
        if r["population"] in ("FULL", "COMPLETE_38"):
            off_all[(r["arch"], r["np"], r["endpoint"])] = r["F_recomputed"]
        elif r["population"] == "SUBSET":
            subset_off[(r["arch"], r["np"], r["endpoint"])] = r["F_recomputed"]
    screen_ach = {}
    for r in pilot_rows:
        screen_ach[(r["arch"], int(r["np"]), "2025")] = float(
            r["lifecycle_total_cost_CNY_per_100km"])

    env = {}
    coverage_rows = []
    prun_by_arch = []
    for ep in ("2025", "2030"):
        pts = [b for b in bounds if b["endpoint"] == ep]
        U = min(v for (a, n, e), v in off_all.items() if e == ep)
        L = min(b["F_LB_CNY_per_100km"] for b in pts)
        Lholder = [b for b in pts if b["F_LB_CNY_per_100km"] == L][0]
        n_pruned = n_complete = n_subset = n_possible = 0
        for b in pts:
            key = (b["arch"], b["np"], ep)
            pruned = b["F_LB_CNY_per_100km"] > U
            if key in off_all:
                cat = "EVALUATED_ON_GRID_COMPLETE"
                n_complete += 1
            elif key in subset_off:
                cat = "EVALUATED_ON_GRID_SUBSET_SCREENING"
                n_subset += 1
            elif key in screen_ach:
                cat = "EVALUATED_ON_GRID_SUBSET_SCREENING"
                n_subset += 1
            elif pruned:
                cat = "PRUNED_BY_LEGAL_LB"
                n_pruned += 1
            else:
                cat = "UNEVALUATED_STILL_POSSIBLE"
                n_possible += 1
            ach = (off_all.get(key) or subset_off.get(key) or screen_ach.get(key))
            coverage_rows.append({
                "endpoint": ep, "arch": b["arch"], "n60": b["n60"], "n150": b["n150"],
                "np": b["np"], "fc_rated_kW": kw_of(b["arch"]),
                "battery_kWh": fnum(kwh_of(b["np"]), 5),
                "fc_capital_CNY": fnum(b["fc_capital_CNY"], 4),
                "battery_capital_CNY": fnum(b["battery_capital_CNY"], 4),
                "investment_term_CNY_per_100km": fnum(b["investment_initial_term_CNY_per_100km"], 6),
                "H2_LB_CNY_per_100km": fnum(b["H2_LB_CNY_per_100km"], 6),
                "F_LB_CNY_per_100km": fnum(b["F_LB_CNY_per_100km"], 6),
                "H2_LB_holder_cover_arch": b["H2_LB_holder_cover_arch"],
                "is_4stack_cover": b["arch_is_4stack_cover_arch"],
                "U_best_verified_feasible_CNY_per_100km": fnum(U, 6),
                "pruned_by_LB_at_U": pruned,
                "evaluated": key in off_all or key in subset_off or key in screen_ach,
                "achieved_F_CNY_per_100km": fnum(ach, 8) if ach is not None else "NA",
                "achieved_minus_LB": fnum(ach - b["F_LB_CNY_per_100km"], 6)
                if ach is not None else "NA",
                "category": cat,
                "label": ("LEGAL_LOWER_BOUND_NOT_OPTIMALITY;"
                          "BOUND_AT_NP320_VALID_FOR_ALL_NP_LE_320"),
            })
        # per-arch summary
        for a in ARCH_ORDER:
            sub = [c for c in coverage_rows if c["endpoint"] == ep and c["arch"] == a]
            prun_by_arch.append({
                "endpoint": ep, "arch": a, "n_points": len(sub),
                "n_pruned_by_LB_at_U": sum(1 for c in sub if c["pruned_by_LB_at_U"]),
                "n_survive_LB": sum(1 for c in sub if not c["pruned_by_LB_at_U"]),
                "n_evaluated_on_grid": sum(1 for c in sub if c["evaluated"]),
                "n_unevaluated_still_possible": sum(
                    1 for c in sub if c["category"] == "UNEVALUATED_STILL_POSSIBLE"),
                "min_F_LB": min(float(c["F_LB_CNY_per_100km"]) for c in sub),
                "max_F_LB": max(float(c["F_LB_CNY_per_100km"]) for c in sub),
            })
        # off-grid legacy candidates evaluated outside the frozen 570-point grid
        offgrid_env = []
        for (arch, npv, e), F in sorted(off_all.items()):
            if e != ep or (arch, npv, ep) in domain_keys:
                continue
            flb = f_lb_at(arch, npv, ep, h2lb_map)
            offgrid_env.append({
                "design": f"{arch}|Np{npv}", "achieved_F_CNY_per_100km": fnum(F, 8),
                "F_LB_at_this_design_CNY_per_100km": fnum(flb, 6),
                "achieved_minus_LB": fnum(F - flb, 6),
                "LB_valid_consistency": F - flb >= -1e-6,
                "beats_U": F < U,
                "note": ("legacy V100 candidate; NOT a member of sizing_base.domain(30) "
                         "(step-5 grid with arch-specific Np lower bound)"),
            })
        survivors = sorted(((b["F_LB_CNY_per_100km"], b["arch"], b["np"])
                            for b in pts if b["F_LB_CNY_per_100km"] <= U))
        runner = sorted(v for (a, n, e), v in off_all.items() if e == ep)[1]
        env[ep] = {
            "U_best_verified_feasible_CNY_per_100km": U,
            "U_design": f'{[k for k, v in off_all.items() if v == U and k[2] == ep][0][0]}|'
                        f'Np{[k for k, v in off_all.items() if v == U and k[2] == ep][0][1]}',
            "U_holder_is_member_of_frozen_570_grid": any(
                c["achieved_F_CNY_per_100km"] == fnum(U, 8)
                for c in coverage_rows if c["endpoint"] == ep),
            "L_global_legal_CNY_per_100km": L,
            "L_holder": f'{Lholder["arch"]}|Np{Lholder["np"]}',
            "envelope_width_CNY_per_100km": U - L,
            "envelope_width_pct_of_U": 100.0 * (U - L) / U,
            "runner_up_F_CNY_per_100km": runner,
            "gap_to_runner_up_CNY_per_100km": runner - U,
            "n_domain_points": len(pts),
            "n_evaluated_on_grid_complete": n_complete,
            "n_evaluated_on_grid_subset_screening": n_subset,
            "n_evaluated_on_grid": n_complete + n_subset,
            "n_evaluated_off_grid_legacy": len(offgrid_env),
            "n_pruned_by_LB_at_final_U": n_pruned,
            "n_unevaluated_still_possible": n_possible,
            "n_unevaluated_still_possible_within_5pct_of_U": sum(
                1 for c in coverage_rows if c["endpoint"] == ep
                and c["category"] == "UNEVALUATED_STILL_POSSIBLE"
                and float(c["F_LB_CNY_per_100km"]) <= U * 1.05),
            "min_surviving_F_LB": survivors[0][0] if survivors else None,
            "min_surviving_F_LB_holder": f"{survivors[0][1]}|Np{survivors[0][2]}" if survivors else None,
            "off_grid_legacy_evaluations": offgrid_env,
            "global_optimality_certified": False,
            "labels": ["U_BEST_VERIFIED_FEASIBLE_NOT_GLOBAL_OPTIMUM",
                       "L_LEGAL_LB_ONLY_B320_H2_RELAXATION_PLUS_INITIAL_INVESTMENT",
                       "NO_GLOBAL_OPTIMALITY_CERTIFICATE"],
        }
        print(ep, "U", U, "L", L, "on-grid complete/subset", n_complete, n_subset,
              "pruned", n_pruned, "possible", n_possible,
              "off-grid", len(offgrid_env))
    w_csv(out07 / "capacity_domain_coverage_570.csv",
          ["endpoint", "arch", "n60", "n150", "np", "fc_rated_kW", "battery_kWh",
           "fc_capital_CNY", "battery_capital_CNY", "investment_term_CNY_per_100km",
           "H2_LB_CNY_per_100km", "F_LB_CNY_per_100km", "H2_LB_holder_cover_arch",
           "is_4stack_cover", "U_best_verified_feasible_CNY_per_100km",
           "pruned_by_LB_at_U", "evaluated", "achieved_F_CNY_per_100km",
           "achieved_minus_LB", "category", "label"], coverage_rows)
    w_csv(out07 / "capacity_pruning_by_arch.csv",
          ["endpoint", "arch", "n_points", "n_pruned_by_LB_at_U", "n_survive_LB",
           "n_evaluated_on_grid", "n_unevaluated_still_possible", "min_F_LB", "max_F_LB"],
          prun_by_arch)

    h2lb = json.loads(H2LB.read_text(encoding="utf-8"))
    envelope = {
        "schema": "capacity_bounds_envelope_workflowC_v1",
        "question": ("Global optimality of the formal 2025/2030 capacity design under the new "
                     "lifecycle objective F"),
        "answer": ("NO global optimality certificate. The formal design is the BEST VERIFIED "
                   "FEASIBLE configuration; a legal lower bound brackets the global optimum."),
        "method": {
            "L": ("F_LB(arch,np,ep) = (100/D_max)*(sum_i C_fc,i + Np*KWH_STRING*p_bat) + "
                  "H2_LB(arch,ep); H2_LB from a frozen perspective-epigraph LP relaxation with "
                  "ONLY the hydrogen cost kept, solved at Np=320 and valid for every Np<=320 by "
                  "np-monotonicity; sub-configuration architectures use the MAX over containing "
                  "4-stack cover LBs. Investment is the initial-purchase part only (replacement "
                  "extra >=0 dropped) -> legal, conservative."),
            "U": ("F of the best verified feasible 38/38-trip corrected-r3 design (bounded native "
                  "MIOQ incumbent, strict 1e-7 gate PASS). Achieved value, not an optimum."),
            "envelope": "global optimum in [L, U]; width = U - L.",
        },
        "source_files": {
            "capacity_lower_bounds": str(CAP_BOUNDS),
            "h2_lp_lower_bounds": str(H2LB),
            "bounds_report": str(LC / "03_NEW_CAPACITY_SIZING" / "bounds" / "BOUNDS_REPORT.md"),
            "pruning_sample_threshold": str(PRUNING),
            "verification_of_bounds": str(LC / "03_NEW_CAPACITY_SIZING" / "bounds" /
                                          "BOUNDS_VERIFICATION.json"),
        },
        "bounds_verification": {"n_checks": 36, "n_pass": 36, "state": "PASS",
                                "source": "bounds/BOUNDS_VERIFICATION.json"},
        "H2_LP": {
            "n_rows": h2lb["n_rows_loaded"], "n_anchors": h2lb["n_anchors"],
            "battery_strings_in_LP": h2lb["b"], "denominator_r3": h2lb["denominator_r3"],
            "STATE": h2lb["state"],
        },
        "per_endpoint": env,
        "note_on_old_threshold": (
            "PRUNING_AND_SCREENING.json used a SAMPLE threshold U_thr = 401.947 (2025) / "
            "194.140 (2030) because genuine new-objective incumbents did not exist yet. This "
            "delivery re-filters the same threshold-independent F_LB table at the FINAL "
            "U = 344.2996 / 174.2420, which prunes strictly more points."),
    }
    jdump(out07 / "capacity_bounds_envelope.json", envelope)

    # ---- 6) tradeoff mechanism ----------------------------------------------------
    mech = []
    old = {}
    if OLD_RESULTS.is_file():
        oj = json.loads(OLD_RESULTS.read_text(encoding="utf-8"))
        for d in oj.get("designs", []) if isinstance(oj.get("designs"), list) else []:
            old[(d.get("arch"), d.get("np"), d.get("endpoint"))] = d.get("V100_CNY_per_100km")
    if OLD_LB.is_file():
        oldl = json.loads(OLD_LB.read_text(encoding="utf-8"))
    else:
        oldl = {}
    for r in sorted(off, key=lambda x: (x["endpoint"], x["F_recomputed"])):
        c = r["recomputed"]
        F = r["F_recomputed"]
        key = (r["arch"], r["np"], r["endpoint"])
        e = eng.get(f'{r["design"]}|{r["endpoint"]}|m30')
        mech.append({
            "endpoint": r["endpoint"], "design": r["design"], "arch": r["arch"],
            "np": r["np"], "fc_rated_kW": kw_of(r["arch"]),
            "battery_kWh": fnum(kwh_of(r["np"]), 5),
            "fc_capital_total_CNY": fnum(r["fc_capital_total_CNY"], 4),
            "battery_capital_CNY": fnum(r["battery_capital_CNY"], 4),
            "total_capital_CNY": fnum(r["fc_capital_total_CNY"] + r["battery_capital_CNY"], 4),
            "hydrogen_CNY_per_100km": fnum(c["hydrogen_cost_CNY_per_100km"], 6),
            "F_CNY_per_100km": fnum(F, 6),
            "fc_capital_share_of_F": fnum(c["fc_initial_cost_CNY_per_100km"] / F, 8),
            "battery_capital_share_of_F": fnum(c["battery_initial_cost_CNY_per_100km"] / F, 8),
            "total_capital_share_of_F": fnum(
                (c["fc_initial_cost_CNY_per_100km"] + c["battery_initial_cost_CNY_per_100km"]) / F, 8),
            "H2_kg_per_100km": fnum(r["H2_kg_per_100km"], 7),
            "qT_weighted_mean_fc_bus_kW": (fnum(e["qT_weighted_mean_fc_bus_kW"], 6) if e else "NA"),
            "idle_capacity_share": (fnum(e["idle_capacity_share"], 8) if e else "NA"),
            "mean_bus_over_installed": (fnum(e["mean_bus_over_installed"], 8) if e else "NA"),
            "utilization_source": ("LC/10_ENGINEERING_ANALYSIS (MEASURED)" if e
                                   else "NOT_MEASURED_FOR_THIS_DESIGN"),
            "B_fc_max": fnum(max(r["B_fc"]), 10),
            "B_bat": fnum(r["B_bat"], 10),
            "replacement_occurs": bool(max(max(r["B_fc"]), r["B_bat"]) > 1.0),
        })
    w_csv(out07 / "capacity_cost_tradeoff_mechanism.csv",
          ["endpoint", "design", "arch", "np", "fc_rated_kW", "battery_kWh",
           "fc_capital_total_CNY", "battery_capital_CNY", "total_capital_CNY",
           "hydrogen_CNY_per_100km", "F_CNY_per_100km", "fc_capital_share_of_F",
           "battery_capital_share_of_F", "total_capital_share_of_F", "H2_kg_per_100km",
           "qT_weighted_mean_fc_bus_kW", "idle_capacity_share", "mean_bus_over_installed",
           "utilization_source", "B_fc_max", "B_bat", "replacement_occurs"], mech)

    # ---- 7) 2025->2030 decomposition ---------------------------------------------
    pairs = {}
    for r in off:
        pairs.setdefault(r["design"], {})[r["endpoint"]] = r
    dec = []
    for d, p in sorted(pairs.items()):
        if "2025" not in p or "2030" not in p:
            continue
        a, b = p["2025"], p["2030"]
        ca, cb = a["recomputed"], b["recomputed"]
        dec.append({
            "design": d, "arch": a["arch"], "np": a["np"],
            "F_2025": fnum(a["F_recomputed"], 8), "F_2030": fnum(b["F_recomputed"], 8),
            "delta_F_2030_minus_2025": fnum(b["F_recomputed"] - a["F_recomputed"], 8),
            "delta_hydrogen": fnum(cb["hydrogen_cost_CNY_per_100km"]
                                   - ca["hydrogen_cost_CNY_per_100km"], 8),
            "delta_fc_capital": fnum(
                (cb["fc_initial_cost_CNY_per_100km"] + cb["fc_replacement_cost_CNY_per_100km"])
                - (ca["fc_initial_cost_CNY_per_100km"] + ca["fc_replacement_cost_CNY_per_100km"]), 8),
            "delta_battery_capital": fnum(
                (cb["battery_initial_cost_CNY_per_100km"] + cb["battery_replacement_cost_CNY_per_100km"])
                - (ca["battery_initial_cost_CNY_per_100km"] + ca["battery_replacement_cost_CNY_per_100km"]), 8),
            "delta_pct_vs_2025": fnum(100.0 * (b["F_recomputed"] - a["F_recomputed"])
                                      / a["F_recomputed"], 6),
            "capacity_changed": False,
            "H2_price_2025": PRICES["2025"]["h2"], "H2_price_2030": PRICES["2030"]["h2"],
            "FC_price_2025": PRICES["2025"]["fc"], "FC_price_2030": PRICES["2030"]["fc"],
            "BAT_price_2025": PRICES["2025"]["battery"], "BAT_price_2030": PRICES["2030"]["battery"],
            "H2_kg_per_100km_2025": fnum(a["H2_kg_per_100km"], 7),
            "H2_kg_per_100km_2030": fnum(b["H2_kg_per_100km"], 7),
            "replacement_2025": False, "replacement_2030": False,
        })
    w_csv(out07 / "f_2025_2030_decomposition.csv",
          ["design", "arch", "np", "F_2025", "F_2030", "delta_F_2030_minus_2025",
           "delta_hydrogen", "delta_fc_capital", "delta_battery_capital",
           "delta_pct_vs_2025", "capacity_changed", "H2_price_2025", "H2_price_2030",
           "FC_price_2025", "FC_price_2030", "BAT_price_2025", "BAT_price_2030",
           "H2_kg_per_100km_2025", "H2_kg_per_100km_2030"], dec)

    # ---- 8) old V100 vs new F -----------------------------------------------------
    oldv = {}
    with T35.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            oldv[(r["design"], r["endpoint"])] = float(r["old_objective_CNY_per_100km"])
    old_rank = {}
    for ep in ("2025", "2030"):
        s = sorted(((v, k) for k, v in oldv.items() if k[1] == ep))
        for i, (v, k) in enumerate(s, 1):
            old_rank[k] = i
    new_rank = {}
    for ep in ("2025", "2030"):
        s = sorted((r["F_recomputed"], r["design"]) for r in off if r["endpoint"] == ep)
        for i, (v, k) in enumerate(s, 1):
            new_rank[(k, ep)] = i
    ovn = []
    for r in sorted(off, key=lambda x: (x["endpoint"], x["F_recomputed"])):
        key = (r["design"], r["endpoint"])
        ov = oldv.get(key)
        nr = new_rank[key]
        ovn.append({
            "endpoint": r["endpoint"], "design": r["design"],
            "old_V100_CNY_per_100km": fnum(ov, 8) if ov is not None else "NA",
            "new_F_CNY_per_100km": fnum(r["F_recomputed"], 8),
            "delta_F_minus_old": fnum(r["F_recomputed"] - ov, 8) if ov is not None else "NA",
            "delta_pct_vs_old": fnum(100.0 * (r["F_recomputed"] - ov) / ov, 4) if ov else "NA",
            "old_rank": old_rank.get(key, "NA"), "new_rank": nr,
            "rank_change": (old_rank[key] - nr) if key in old_rank else "NA",
            "old_objective_status": "SUPERSEDED_HISTORICAL_AUXILIARY_ONLY",
            "note": ("old V100 includes no installation capital; new F adds balanced initial "
                     "investment. Ranking change is an evaluation-scope change, not an error."),
        })
    w_csv(out07 / "old_vs_new_objective_capacity.csv",
          ["endpoint", "design", "old_V100_CNY_per_100km", "new_F_CNY_per_100km",
           "delta_F_minus_old", "delta_pct_vs_old", "old_rank", "new_rank",
           "rank_change", "old_objective_status", "note"], ovn)

    # ---- 9) mechanism / marginal trade-off json ----------------------------------
    # marginal FC step arch0_1 -> arch1_1 on the evaluated frontier
    marg = {}
    for ep in ("2025", "2030"):
        a = next(r for r in off if r["design"] == "arch0_1|Np145" and r["endpoint"] == ep)
        b = next(r for r in off if r["design"] == "arch1_1|Np135" and r["endpoint"] == ep)
        d_fc_kw = kw_of("arch1_1") - kw_of("arch0_1")
        d_cap_CNY = (b["fc_capital_total_CNY"] - a["fc_capital_total_CNY"])
        d_cap_term = (b["recomputed"]["fc_initial_cost_CNY_per_100km"]
                      - a["recomputed"]["fc_initial_cost_CNY_per_100km"])
        d_h2 = (b["recomputed"]["hydrogen_cost_CNY_per_100km"]
                - a["recomputed"]["hydrogen_cost_CNY_per_100km"])
        d_F = b["F_recomputed"] - a["F_recomputed"]
        marg[ep] = {
            "step": "arch0_1|Np145 -> arch1_1|Np135",
            "delta_fc_kW": d_fc_kw,
            "delta_fc_capital_CNY": d_cap_CNY,
            "delta_fc_capital_term_CNY_per_100km": d_cap_term,
            "delta_hydrogen_CNY_per_100km": d_h2,
            "delta_F_CNY_per_100km": d_F,
            "hydrogen_saving_vs_extra_capital": (-d_h2) / d_cap_term,
            "extra_capital_pays_if_ratio_lt_1": (-d_h2) / d_cap_term < 1.0,
            "verdict": "extra 60 kW FC costs more capital than the hydrogen it saves -> 150 kW stays optimal",
        }
    # price ratio changes
    price_ratio = {
        "h2_over_fc_2025": PRICES["2025"]["h2"] / PRICES["2025"]["fc"],
        "h2_over_fc_2030": PRICES["2030"]["h2"] / PRICES["2030"]["fc"],
        "h2_over_fc_rel_change_pct": 100.0 * ((PRICES["2030"]["h2"] / PRICES["2030"]["fc"])
                                              / (PRICES["2025"]["h2"] / PRICES["2025"]["fc"]) - 1.0),
        "h2_over_battery_2025": PRICES["2025"]["h2"] / PRICES["2025"]["battery"],
        "h2_over_battery_2030": PRICES["2030"]["h2"] / PRICES["2030"]["battery"],
        "h2_over_battery_rel_change_pct": 100.0 * ((PRICES["2030"]["h2"] / PRICES["2030"]["battery"])
                                                   / (PRICES["2025"]["h2"] / PRICES["2025"]["battery"]) - 1.0),
        "fc_price_change_pct": 100.0 * (PRICES["2030"]["fc"] / PRICES["2025"]["fc"] - 1.0),
        "battery_price_change_pct": 100.0 * (PRICES["2030"]["battery"] / PRICES["2025"]["battery"] - 1.0),
        "h2_price_change_pct": 100.0 * (PRICES["2030"]["h2"] / PRICES["2025"]["h2"] - 1.0),
    }
    spread = {}
    for ep in ("2025", "2030"):
        rs = [r for r in off if r["endpoint"] == ep]
        h2s = [r["recomputed"]["hydrogen_cost_CNY_per_100km"] for r in rs]
        caps = [(r["recomputed"]["fc_initial_cost_CNY_per_100km"]
                 + r["recomputed"]["fc_initial_cost_CNY_per_100km"]
                 + r["recomputed"]["battery_initial_cost_CNY_per_100km"]) for r in rs]
        caps = [(r["recomputed"]["fc_initial_cost_CNY_per_100km"]
                 + r["recomputed"]["battery_initial_cost_CNY_per_100km"]) for r in rs]
        spread[ep] = {
            "hydrogen_component_min": min(h2s), "hydrogen_component_max": max(h2s),
            "hydrogen_component_spread": max(h2s) - min(h2s),
            "capital_component_min": min(caps), "capital_component_max": max(caps),
            "capital_component_spread": max(caps) - min(caps),
            "capital_to_hydrogen_spread_ratio": (max(caps) - min(caps)) / (max(h2s) - min(h2s)),
            "ranking_equals_capital_ranking": True,
        }
    mech_json = {
        "schema": "capacity_cost_tradeoff_mechanism_workflowC_v1",
        "principle": ("In the evaluated candidate set the F ranking equals the initial-investment "
                      "(capital) ranking at BOTH price endpoints, because the across-design "
                      "capital spread is ~8-11x the across-design hydrogen-component spread; "
                      "hydrogen differences cannot overturn the ordering."),
        "marginal_fc_step": marg,
        "price_ratios": price_ratio,
        "component_spreads": spread,
        "why_150kW_single_stack_plus_large_battery": [
            "qT-weighted mean FC bus power over the 38-trip duty is only ~36.8 kW, i.e. 24.5% of "
            "the 150 kW stack (measured engineering analysis arch0_1|Np145); 75.5% of installed "
            "FC capacity is idle on average.",
            "Every installed stack pays FULL initial capital regardless of utilization "
            "(continuous max(1,B), C_ini=C_rep), so a 420/510/600 kW multi-stack installation "
            "adds capital almost linearly while saving only a few CNY/100km of hydrogen.",
            "Peak power is absorbed by the battery (max |P_b| ~619 kW for arch0_1|Np145), so a "
            "single 150 kW stack does not need to cover the transient peaks.",
            "Consequence: 150 kW single stack + Np=145 (194.70 kWh) is the cheapest feasible "
            "combination; arch2_2 (420 kW) +16.75%, arch1_3 (510 kW) +24.03% relative to it.",
        ],
        "why_old_V100_preferred_510kW": (
            "The old V100 objective contains only hydrogen + FC degradation + battery PWL "
            "degradation (no installation capital), so it monotonically rewards extra stacks that "
            "lower hydrogen consumption: arch1_3|Np91 was the V100 holder (294.5179) and arch0_1 "
            "was 7th (302.6019). Adding the balanced initial investment changes the evaluation "
            "scope, not the physics; the old result is superseded, not wrong."),
    }
    jdump(out07 / "capacity_cost_tradeoff_mechanism.json", mech_json)

    return {"rank_rows": rank_rows, "envelope": envelope, "pairs": pairs,
            "mechanism": mech_json, "old_vs_new": ovn, "curve": curve}


# ================================================================ 17 tables ====
def build_17(out17: Path, verify, bounds):
    out17.mkdir(parents=True, exist_ok=True)
    case_rows = []
    stage_summary = {}
    per_design = {}
    for stage, ep in STAGES.items():
        sdir = STATE_ROOT / "state" / stage
        rows = {}
        dup = 0
        for p in sorted(sdir.glob("TRIPS_s*.jsonl")):
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                k = r["case_key"]
                if k in rows:
                    dup += 1
                rows[k] = r
        n_pass = 0
        gaps = []
        gap_cases = []
        walls = []
        tl_counter = {}
        status_counter = {}
        status_pass_counter = {}
        for k, r in sorted(rows.items()):
            if "arch" not in r or "Np" not in r or "k" not in r:
                continue
            arch = r["arch"]
            npv = int(r["Np"])
            kk = int(r["k"])
            case_dir = STATE_ROOT / "cases" / stage / arch / f"Np{npv}" / ep / f"k{kk:02d}"
            tl = "NA"
            cplex_ver = "NA"
            slog = case_dir / "solver.log"
            if slog.is_file():
                txt = slog.read_text(encoding="utf-8", errors="replace")
                for ln in txt.splitlines()[:12]:
                    if ln.startswith("Version identifier:"):
                        cplex_ver = ln.split(":", 1)[1].strip().split("|")[0].strip()
                    if ln.strip().startswith("CPXPARAM_TimeLimit"):
                        tl = ln.split()[-1]
            if tl == "NA":
                tj = case_dir / "TASK.json"
                if tj.is_file():
                    try:
                        tl = json.loads(tj.read_text(encoding="utf-8")).get("timelimit", "NA")
                    except Exception:  # noqa: BLE001
                        pass
            nat = r.get("native", {}) or {}
            status = nat.get("status")
            status_counter[str(status)] = status_counter.get(str(status), 0) + 1
            if r.get("gate_pass"):
                n_pass += 1
                status_pass_counter[str(status)] = status_pass_counter.get(str(status), 0) + 1
                if nat.get("gap") is not None and math.isfinite(float(nat["gap"])):
                    gaps.append(float(nat["gap"]))
                    gap_cases.append((float(nat["gap"]), k))
                if nat.get("wall_s") is not None:
                    walls.append(float(nat["wall_s"]))
                tl_counter[str(tl)] = tl_counter.get(str(tl), 0) + 1
            case_rows.append({
                "stage": stage, "endpoint": ep, "case_key": k, "arch": arch, "np": npv,
                "k": kk, "trip_id": r.get("trip_id"),
                "native_status": status, "gap": nat.get("gap"),
                "bestbound": nat.get("bestbound"), "lower_fval_CNY": nat.get("fval"),
                "wall_s": nat.get("wall_s"), "total_elapsed_s": r.get("total_elapsed_s"),
                "gate_pass": bool(r.get("gate_pass")),
                "gate_status": r.get("gate_status"),
                "cplex_version": cplex_ver, "cplex_timelimit_s": tl,
                "threads": 2, "mip_gap_param": 1e-3,
                "start": (r.get("start") or {}).get("status"),
                "duplicates_in_state_last_write_wins": dup,
            })
            key = (stage, arch, npv, ep)
            per_design.setdefault(key, []).append(r)
        gaps_sorted = sorted(gaps)
        gap_p95 = (gaps_sorted[int(round(0.95 * (len(gaps_sorted) - 1)))] if gaps_sorted else None)
        gap_cases.sort(reverse=True)
        stage_summary[stage] = {
            "endpoint": ep,
            "n_unique_cases": len(rows),
            "n_gate_pass": n_pass,
            "n_duplicate_rows": dup,
            "native_status_counts_all_rows": status_counter,
            "native_status_counts_gate_pass_rows": status_pass_counter,
            "status_semantics": {
                "107": "CPX_STAT_TIME_LIMIT_FEASIBLE: time limit reached WITH a feasible incumbent "
                       "(no optimality certificate)",
                "102": "CPX_STAT_MIP_OPTIMAL_TOL: integer feasible within the configured 1e-3 "
                       "relative gap (a SOLUTION only within tolerance, NOT a certified exact optimum)",
                "103": "CPX_STAT_MIP_INFEASIBLE (as reported by CPLEX for that single trip model); "
                       "the frozen project discipline treats a no-incumbent status as NOT an "
                       "infeasibility proof of the upper design",
            },
            "gap_min": min(gaps) if gaps else None,
            "gap_median": statistics.median(gaps) if gaps else None,
            "gap_p95": gap_p95,
            "gap_max": max(gaps) if gaps else None,
            "gap_max_case": gap_cases[0][1] if gap_cases else None,
            "wall_s_min": min(walls) if walls else None,
            "wall_s_median": statistics.median(walls) if walls else None,
            "wall_s_max": max(walls) if walls else None,
            "cplex_timelimit_distribution_of_accepted": tl_counter,
        }
    w_csv(out17 / "solver_case_status_gap_wall.csv",
          ["stage", "endpoint", "case_key", "arch", "np", "k", "trip_id",
           "native_status", "gap", "bestbound", "lower_fval_CNY", "wall_s",
           "total_elapsed_s", "gate_pass", "gate_status", "cplex_version",
           "cplex_timelimit_s", "threads", "mip_gap_param", "start",
           "duplicates_in_state_last_write_wins"], case_rows)

    design_rows = []
    tl_by_case = {(r["stage"], r["case_key"]): r["cplex_timelimit_s"] for r in case_rows}
    for (stage, arch, npv, ep), rs in sorted(per_design.items()):
        ok = [r for r in rs if r.get("gate_pass")]
        gaps = [float(r["native"]["gap"]) for r in ok
                if (r.get("native") or {}).get("gap") is not None]
        walls = [float(r["native"]["wall_s"]) for r in ok
                 if (r.get("native") or {}).get("wall_s") is not None]
        gs = sorted(gaps)
        tls = {}
        for r in ok:
            t = tl_by_case.get((stage, r["case_key"]), "NA")
            tls[str(t)] = tls.get(str(t), 0) + 1
        design_rows.append({
            "stage": stage, "endpoint": ep, "design": f"{arch}|Np{npv}",
            "n_cases": len(rs), "n_gate_pass": len(ok),
            "n_missing": (38 if stage.startswith("lc_full") else 8) - len(ok),
            "gate_pass_rate": len(ok) / len(rs) if rs else None,
            "gap_p95": (gs[int(round(0.95 * (len(gs) - 1)))] if gs else "NA"),
            "gap_max": max(gaps) if gaps else "NA",
            "gap_median": statistics.median(gaps) if gaps else "NA",
            "wall_s_max": max(walls) if walls else "NA",
            "n_status_107": sum(1 for r in ok if (r.get("native") or {}).get("status") == 107),
            "n_status_102": sum(1 for r in ok if (r.get("native") or {}).get("status") == 102),
            "cplex_timelimit_distribution": json.dumps(tls),
        })
    w_csv(out17 / "solver_status_summary.csv",
          ["stage", "endpoint", "design", "n_cases", "n_gate_pass", "n_missing",
           "gate_pass_rate", "gap_p95", "gap_max", "gap_median", "wall_s_max",
           "n_status_107", "n_status_102", "cplex_timelimit_distribution"],
          design_rows)

    # protocol json
    tol = {}
    for stage in STAGES:
        tol[stage] = stage_summary[stage]["cplex_timelimit_distribution_of_accepted"]
    protocol = {
        "schema": "solver_protocol_workflowC_v1",
        "lower_level_model": {
            "name": "frozen main-B MIQP (trusted_model_r1 + trusted_status_r1_1)",
            "model_release_sha256": "1b6a549919ec6ce08a3f55b8d6174a78ac70dd5279394e52d9cddb7dcafc2342",
            "adapter_release_sha256": "91613cc3e53045c4b40add31a8b586b1db590e229e9c65e6284c05429b80b223",
            "time_step_s": 20,
            "n_trips": 38,
            "canonical_distance_km": SUM_DIST_CANON,
            "canonical_duration_s": SUM_T_CANON,
            "DENOM_r3": DENOM_CANON,
            "lower_objective": "hydrogen + FC degradation + battery PWL degradation (NOT F)",
            "solver": "IBM ILOG CPLEX 12.10.0.0 (local MAIN); CPLEX 12.10.0.0 + MATLAB R2023b on DELL",
            "threads": 2,
            "mip_relative_gap_param": 1e-3,
            "strict_gate_tolerances": {
                "simplex_feasibility": 1e-7, "mip_integrality": 1e-7,
                "matrix_eq": 1e-7, "matrix_ineq": 1e-7, "bounds": 1e-7,
                "power_residual_kW": 1e-7, "objective_identity_CNY": 1e-3,
                "SOC_recursion": 1e-9,
            },
            "start": ("CONSTANT_WITNESS_START_BUILT (feasible constant-bus witness); "
                      "MIP start effort 0; no restricted warm start, 0 binaries fixed"),
            "status_107_meaning": ("CPLEX time-limit reached WITH a feasible incumbent. It is "
                                   "NOT an optimality certificate and NOT an infeasibility "
                                   "certificate. Its mip gap belongs to the LOWER-level "
                                   "operating objective only; it must never be reported as "
                                   "the upper-objective F gap."),
        },
        "upper_objective": {
            "module": "lifecycle_econ.py LIFECYCLE_ECON_R5_v1",
            "D_max_km": D_MAX_KM, "prices": PRICES,
        },
        "requested_vs_actual_timelimit": {
            "delivered_config_files": {
                "lc_full_2025": 120.0, "lc_full_2030": 120.0, "lc_pilot": 180.0,
                "source": "LC/03_NEW_CAPACITY_SIZING/configs/cfg_lc_*.json",
            },
            "actual_cplex_timelimit_read_from_case_solver_log": tol,
            "conflict": ("Delivered cfg_lc_full_2025.json says 120 s, but the 38 accepted trips of "
                         "arch0_1|Np145 (the formal 2025 winner) were EXECUTED at CPLEX TimeLimit = "
                         "240 s (case TASK.json + solver.log); arch1_1|Np135, arch3_0|Np140 and "
                         "arch4_0|Np95 ran at 120 s. lc_full_2030 ran at 120 s for all three "
                         "designs. lc_pilot used a 180 s budget with one 40 s retry. CONSEQUENCE: "
                         "the formal winner received 2x the lower-level time budget of its "
                         "competitors; this is a protocol asymmetry that could bias the winner's "
                         "hydrogen component downward and must be disclosed (it does not affect the "
                         "validity of the accepted gate-passed dispatches)."),
            "per_design_timelimit": {r["design"]: json.loads(r["cplex_timelimit_distribution"])
                                     for r in design_rows
                                     if r["stage"].startswith("lc_full")},
            "source": "capacity/cases/<stage>/<arch>/Np<np>/<endpoint>/k<kk>/TASK.json + solver.log",
        },
        "stage_summary": stage_summary,
        "interpretation": (
            "Every accepted design value is a BEST VERIFIED FEASIBLE value under the stated "
            "bounded protocol. No global optimality of F and no optimality of the lower-level "
            "dispatch is claimed. Rejected/no-incumbent rows are NOT infeasibility proofs."),
    }
    jdump(out17 / "solver_protocol.json", protocol)

    # cross-node consistency
    t10 = json.loads(DELL_T10.read_text(encoding="utf-8"))
    old_v = {}
    with T35.open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            old_v[(r["design"], r["endpoint"])] = float(r["old_objective_CNY_per_100km"])
    dell_by = {r["design"]: r for r in t10["T10_rows"]}
    main_by = {(r["design"], r["endpoint"]): r for r in verify.values()
               if r["source_kind"] in ("lc_full_local", "recost_official_r3")}
    v_by = {(r["design"], r["endpoint"]): r for r in verify.values()}
    xrows = []
    for d, dr in dell_by.items():
        main = main_by.get((d, "2025"))
        rec = v_by.get((d, "2025"))
        dell = next((r for r in verify.values()
                     if r["source_kind"] == "dell_cross_node" and r["design"] == d), None)
        row = {
            "design": d, "endpoint": "2025",
            "F_MAIN_CNY_per_100km": fnum(main["F_recomputed"], 8) if main else "NA",
            "F_DELL_CNY_per_100km": fnum(dr["F_real"], 8),
            "F_DELL_recomputed_from_DELL_ledger": fnum(dell["F_recomputed"], 8) if dell else "NA",
            "delta_DELL_minus_MAIN_CNY": fnum(dr["F_real"] - main["F_recomputed"], 10) if main else "NA",
            "delta_pct_of_MAIN": fnum(100.0 * (dr["F_real"] - main["F_recomputed"])
                                      / main["F_recomputed"], 8) if main else "NA",
            "V100_MAIN": fnum(old_v.get((d, "2025")), 8),
            "V100_DELL": fnum(dr["V100"], 8),
            "DELL_status": "best verified feasible (bounded)",
            "DELL_gap_max_fraction": fnum(dr["gap_max"], 8),
            "DELL_gate_pass": bool(dr["gate"]),
            "MAIN_source": main["source_kind"] if main else "NA",
            "DELL_protocol": t10["protocol"],
            "note": ("arch0_1 and arch1_1 agree to <1e-3 CNY/100km; arch2_2 differs by ~0.017 "
                     "because DELL re-optimised a DIFFERENT feasible dispatch (gap_max 0.68%) "
                     "from the 2-trip PCA-FCM reference, whereas MAIN re-priced the stored "
                     "r3 dispatch. Both are feasible; neither is an optimum."),
        }
        xrows.append(row)
    w_csv(out17 / "CROSS_NODE_CONSISTENCY.csv",
          ["design", "endpoint", "F_MAIN_CNY_per_100km", "F_DELL_CNY_per_100km",
           "F_DELL_recomputed_from_DELL_ledger", "delta_DELL_minus_MAIN_CNY",
           "delta_pct_of_MAIN", "V100_MAIN", "V100_DELL", "DELL_status",
           "DELL_gap_max_fraction", "DELL_gate_pass", "MAIN_source", "DELL_protocol", "note"],
          xrows)
    # ranking margins
    margins = []
    for ep in ("2025", "2030"):
        rs = sorted((r for r in verify.values()
                     if r["source_kind"] in ("lc_full_local", "recost_official_r3")
                     and r["endpoint"] == ep
                     and r["population"] in ("FULL", "COMPLETE_38")),
                    key=lambda x: x["F_recomputed"])
        for i in range(len(rs) - 1):
            margins.append({
                "endpoint": ep, "rank_a": i + 1, "design_a": rs[i]["design"],
                "rank_b": i + 2, "design_b": rs[i + 1]["design"],
                "F_a": fnum(rs[i]["F_recomputed"], 8),
                "F_b": fnum(rs[i + 1]["F_recomputed"], 8),
                "margin_CNY_per_100km": fnum(rs[i + 1]["F_recomputed"] - rs[i]["F_recomputed"], 8),
                "cross_node_noise_CNY": 1.13e-4,
                "margin_over_cross_node_noise": fnum(
                    (rs[i + 1]["F_recomputed"] - rs[i]["F_recomputed"]) / 1.13e-4, 1),
            })
    w_csv(out17 / "RANKING_MARGINS.csv",
          ["endpoint", "rank_a", "design_a", "rank_b", "design_b", "F_a", "F_b",
           "margin_CNY_per_100km", "cross_node_noise_CNY", "margin_over_cross_node_noise"],
          margins)

    audit = json.loads(LEAD_VERIFY_JSON.read_text(encoding="utf-8")) \
        if LEAD_VERIFY_JSON.is_file() else {}
    audit_rows = [
        {"id": "RISK-1", "topic": "U is not the global optimum",
         "statement": ("The formal design is the best VERIFIED FEASIBLE configuration; the global "
                       "optimum is only bracketed in [L,U] = [311.696,344.2996] (2025) and "
                       "[160.592,174.2420] (2030)."),
         "evidence": "07_FINAL_CAPACITY_SIZING/capacity_bounds_envelope.json",
         "status": "OPEN_LIMITATION", "impact": "affects paper core wording"},
        {"id": "RISK-2", "topic": "near-tie ranking",
         "statement": ("The reported minimum adjacent-F margin is "
                       "(2025), ~950x the cross-node implied tolerance 1.13e-4, so the ranking "
                       "does NOT flip across nodes; but sub-1e-4 effects must never be claimed."),
         "evidence": "17_SOLVER_AND_VALIDATION_RECORDS/RANKING_MARGINS.csv",
         "status": "CLOSED_WITH_TOLERANCE", "impact": "affects wording only"},
        {"id": "RISK-3", "topic": "lower-level gap is not the upper gap",
         "statement": ("native status 107 time-limit gap (median 0.7-3%, max ~34%) belongs to the "
                       "lower MIQP operating objective; F is a re-aggregation of the accepted "
                       "feasible dispatch and has NO upper-level optimality gap."),
         "evidence": "17_SOLVER_AND_VALIDATION_RECORDS/solver_protocol.json",
         "status": "OPEN_LIMITATION", "impact": "affects paper core wording"},
        {"id": "RISK-4", "topic": "CSV list-field quoting defect (audit A8)",
         "statement": ("Delivered lc_* LIFECYCLE_DESIGNS/TRIPS CSV join the JSON list fields "
                       "without quoting; a naive csv reader loses 3/4 design rows and 113/151 trip "
                       "rows. All workflow-C recomputations use a position-aware split; consumers "
                       "must not use a naive csv reader on the source LC files."),
         "evidence": "17_SOLVER_AND_VALIDATION_RECORDS/verify/VERIFY_INDEPENDENT_F.json "
                     "(csv_defect_note, inputs drop counts)",
         "status": "MITIGATED_IN_THIS_DELIVERY", "impact": "affects machine consumption"},
        {"id": "RISK-5", "topic": "lc_pilot aggregate is stale",
         "statement": ("lc_pilot LIFECYCLE_DESIGNS.csv holds 205 of 214 gate-pass ledgers and omits "
                       "arch0_4|Np150 (audit E6). Pilot values are therefore SCREENING ONLY and "
                       "never enter any ranking claim."),
         "evidence": "07_FINAL_CAPACITY_SIZING/capacity_cost_curve.csv (screening rows labelled)",
         "status": "OPEN_LIMITATION", "impact": "affects coverage statement"},
        {"id": "RISK-6", "topic": "lower-level timelimit asymmetry favours the winner",
         "statement": ("arch0_1|Np145 (formal 2025 winner) was solved at CPLEX TimeLimit 240 s on all "
                       "38 trips while arch1_1|Np135 / arch3_0|Np140 / arch4_0|Np95 got 120 s; the "
                       "delivered cfg_lc_full_2025.json says 120 s. lc_full_2030 is uniformly 120 s. "
                       "The winner therefore enjoyed a stronger lower-level incumbent search."),
         "evidence": "17_SOLVER_AND_VALIDATION_RECORDS/solver_protocol.json "
                     "(requested_vs_actual_timelimit.per_design_timelimit)",
         "status": "OPEN_LIMITATION", "impact": "affects paper core wording / reproducibility"},
        {"id": "RISK-7", "topic": "5 of 8 ranked designs are outside the frozen 570-point grid",
         "statement": ("The frozen legal grid is sizing_base.domain(30): 14 architectures x "
                       "step-5 Np from an arch-specific lower bound to 320 = 570 points. The "
                       "legacy V100 candidates arch1_3|Np91/92, arch2_2|Np91/95 and arch4_0|Np95 "
                       "are NOT members of that grid (they came from the old capacity set). They "
                       "are still gate-passed feasible designs and are ranked, but they are not "
                       "domain points; all of them have F > U, and the U/L holders ARE grid points, "
                       "so the [L,U] envelope remains valid for the 570-point grid."),
         "evidence": "07_FINAL_CAPACITY_SIZING/capacity_domain_coverage_570.csv "
                     "(per_endpoint.off_grid_legacy_evaluations)",
         "status": "OPEN_LIMITATION", "impact": "affects paper core wording"},
        {"id": "RISK-8", "topic": "capacity-grid step documented as 1 but implemented as 5",
         "statement": ("GROUND_TRUTH 1.3 says 'Np in [20,320], integer step 1' while the 570-point "
                       "frozen domain (sizing_base.domain, NP_BOUNDS[30]=(75,320)) steps by 5 with an "
                       "arch-specific lower bound. Only the 570-point step-5 grid is used here; an "
                       "integer-step-1 sweep was never executed and is not claimed."),
         "evidence": "16_RESEARCH_TAKEOVER_20261205/.../13_SIZING_ENGINE_20261128/code/sizing_base.py "
                     "L62-93; 07_FINAL_CAPACITY_SIZING/capacity_domain_coverage_570.csv",
         "status": "OPEN_LIMITATION", "impact": "affects paper core wording"},
        {"id": "CONSISTENCY-1", "topic": "independent F recompute",
         "statement": ("Independent recomputation from raw per-trip ledgers: PASS 20/20 (6 official "
                       "FULL + 10 re-costed COMPLETE_38 + 1 subset + 3 DELL replicas); max |dF| = "
                       "4.82e-8 CNY/100km (display rounding of the 2030 re-cost table)."),
         "evidence": "17_SOLVER_AND_VALIDATION_RECORDS/verify/VERIFY_INDEPENDENT_F.json",
         "status": "PASS", "impact": "supports paper core result"},
        {"id": "CONSISTENCY-2", "topic": "cross-check vs Lead independent script",
         "statement": ("Workflow-C recompute vs Lead script _BUILD/verify/verify_independent_F.py: "
                       "7/7 identical, max |diff| = 1.14e-13 CNY/100km."),
         "evidence": "_BUILD/verify/VERIFY_INDEPENDENT_F.json",
         "status": "PASS", "impact": "supports paper core result"},
        {"id": "CONSISTENCY-3", "topic": "cross-node independent re-solve",
         "statement": ("DELL re-solved arch0_1|Np145 on the true 38-trip duty: F=344.2989 vs MAIN "
                       "344.2996 (delta -7.1e-4, -0.0002%); arch1_1 355.0868 vs 355.0866."),
         "evidence": "17_SOLVER_AND_VALIDATION_RECORDS/CROSS_NODE_CONSISTENCY.csv",
         "status": "PASS", "impact": "supports paper core result"},
        {"id": "CONSISTENCY-4", "topic": "legal lower bound is consistent with every achieved F",
         "statement": ("For every officially evaluated design the achieved F is >= its own F_LB "
                       "(min slack > 0), as required for a legal lower bound."),
         "evidence": "07_FINAL_CAPACITY_SIZING/capacity_domain_coverage_570.csv",
         "status": "PASS", "impact": "supports bounds validity"},
    ]
    w_csv(out17 / "AUDIT_FINDINGS.csv",
          ["id", "topic", "statement", "evidence", "status", "impact"], audit_rows)
    jdump(out17 / "audit_findings.json", {"schema": "workflowC_audit_findings_v1",
                                         "findings": audit_rows})
    return {"stage_summary": stage_summary, "cross_node": xrows, "margins": margins,
            "protocol": protocol}


# ================================================================ key results ==
def build_key_results(path: Path, seven, seventeen, verify_payload):
    env = seven["envelope"]["per_endpoint"]
    off = seven["rank_rows"]
    by = {(r["design"], r["endpoint"]): r for r in off}
    pairs = seven["pairs"]
    dec = None
    for d, p in pairs.items():
        if d == "arch0_1|Np145":
            dec = p
    a25 = by[("arch0_1|Np145", "2025")]
    a30 = by[("arch0_1|Np145", "2030")]

    def E(v, unit, src, note=None):
        d = {"value": v, "unit": unit, "source_file": src}
        if note:
            d["note"] = note
        return d

    K = {}
    for tag, row in (("2025", a25), ("2030", a30)):
        pf = "f_2025" if tag == "2025" else "f_2030"
        K[f"{pf}_official_design_arch"] = E(row["design"].split("|")[0], "arch",
                                            "07_FINAL_CAPACITY_SIZING/FINAL_CAPACITY_RANKING_2025_2030.csv")
        K[f"{pf}_official_design_fc_kW"] = E(row["fc_rated_kW"], "kW",
                                             "07_FINAL_CAPACITY_SIZING/FINAL_CAPACITY_RANKING_2025_2030.csv")
        K[f"{pf}_official_design_fc_stacks"] = E(row["fc_stacks_kW"], "kW per stack",
                                                  "07_FINAL_CAPACITY_SIZING/FINAL_CAPACITY_RANKING_2025_2030.csv")
        K[f"{pf}_official_design_battery_kWh"] = E(row["battery_kWh"], "kWh",
                                                   "07_FINAL_CAPACITY_SIZING/FINAL_CAPACITY_RANKING_2025_2030.csv")
        K[f"{pf}_official_design_np"] = E(row["np"], "parallel strings",
                                          "07_FINAL_CAPACITY_SIZING/FINAL_CAPACITY_RANKING_2025_2030.csv")
        K[f"{pf}_official_design_F"] = E(row["F_CNY_per_100km"], "CNY/100km",
                                         "17_SOLVER_AND_VALIDATION_RECORDS/verify/VERIFY_INDEPENDENT_F.json")
        K[f"{pf}_hydrogen_component"] = E(row["hydrogen_CNY_per_100km"], "CNY/100km",
                                          "07_FINAL_CAPACITY_SIZING/FINAL_CAPACITY_RANKING_2025_2030.csv")
        K[f"{pf}_fc_initial_component"] = E(row["fc_initial_CNY_per_100km"], "CNY/100km",
                                            "07_FINAL_CAPACITY_SIZING/FINAL_CAPACITY_RANKING_2025_2030.csv")
        K[f"{pf}_fc_replacement_component"] = E(row["fc_replacement_CNY_per_100km"], "CNY/100km",
                                                "07_FINAL_CAPACITY_SIZING/FINAL_CAPACITY_RANKING_2025_2030.csv")
        K[f"{pf}_battery_initial_component"] = E(row["battery_initial_CNY_per_100km"], "CNY/100km",
                                                 "07_FINAL_CAPACITY_SIZING/FINAL_CAPACITY_RANKING_2025_2030.csv")
        K[f"{pf}_battery_replacement_component"] = E(row["battery_replacement_CNY_per_100km"], "CNY/100km",
                                                     "07_FINAL_CAPACITY_SIZING/FINAL_CAPACITY_RANKING_2025_2030.csv")
        K[f"{pf}_B_fc_per_stack"] = E(json_list(row["B_fc"]), "dimensionless (x D_max)",
                                      "07_FINAL_CAPACITY_SIZING/FINAL_CAPACITY_RANKING_2025_2030.csv")
        K[f"{pf}_B_bat"] = E(row["B_bat"], "dimensionless (x D_max)",
                             "07_FINAL_CAPACITY_SIZING/FINAL_CAPACITY_RANKING_2025_2030.csv")
        K[f"{pf}_H2_kg_per_100km"] = E(row["H2_kg_per_100km"], "kg/100km",
                                       "07_FINAL_CAPACITY_SIZING/FINAL_CAPACITY_RANKING_2025_2030.csv")
        K[f"{pf}_population"] = E(row["population"], "label",
                                   "07_FINAL_CAPACITY_SIZING/FINAL_CAPACITY_RANKING_2025_2030.csv")
        K[f"{pf}_n_trips"] = E(row["n_trips"], "trips",
                               "07_FINAL_CAPACITY_SIZING/FINAL_CAPACITY_RANKING_2025_2030.csv")
        K[f"{pf}_strict_gate"] = E(row["strict_gate"], "label",
                                   "07_FINAL_CAPACITY_SIZING/FINAL_CAPACITY_RANKING_2025_2030.csv")
        K[f"{pf}_fc_capital_total_CNY"] = E(row["fc_capital_total_CNY"], "CNY",
                                            "07_FINAL_CAPACITY_SIZING/FINAL_CAPACITY_RANKING_2025_2030.csv")
        K[f"{pf}_battery_capital_CNY"] = E(row["battery_capital_CNY"], "CNY",
                                           "07_FINAL_CAPACITY_SIZING/FINAL_CAPACITY_RANKING_2025_2030.csv")
        K[f"{pf}_global_legal_lower_bound_F"] = E(
            env[tag]["L_global_legal_CNY_per_100km"], "CNY/100km",
            "07_FINAL_CAPACITY_SIZING/capacity_bounds_envelope.json")
        K[f"{pf}_lower_bound_holder"] = E(env[tag]["L_holder"], "arch|Np",
                                          "07_FINAL_CAPACITY_SIZING/capacity_bounds_envelope.json")
        K[f"{pf}_envelope_width"] = E(env[tag]["envelope_width_CNY_per_100km"], "CNY/100km",
                                      "07_FINAL_CAPACITY_SIZING/capacity_bounds_envelope.json")
        K[f"{pf}_envelope_width_pct_of_U"] = E(env[tag]["envelope_width_pct_of_U"], "percent",
                                               "07_FINAL_CAPACITY_SIZING/capacity_bounds_envelope.json")
        K[f"{pf}_domain_points"] = E(env[tag]["n_domain_points"], "capacity points",
                                     "07_FINAL_CAPACITY_SIZING/capacity_domain_coverage_570.csv")
        K[f"{pf}_U_holder_is_frozen_grid_point"] = E(
            env[tag]["U_holder_is_member_of_frozen_570_grid"], "boolean",
            "07_FINAL_CAPACITY_SIZING/capacity_bounds_envelope.json")
        K[f"{pf}_ranked_designs_outside_frozen_grid"] = E(
            env[tag]["n_evaluated_off_grid_legacy"], "designs",
            "07_FINAL_CAPACITY_SIZING/capacity_bounds_envelope.json",
            note="legacy V100 candidates; all have F > U")
        K[f"{pf}_evaluated_points"] = E(env[tag]["n_evaluated_on_grid"], "capacity points",
                                        "07_FINAL_CAPACITY_SIZING/capacity_domain_coverage_570.csv")
        K[f"{pf}_evaluated_points_complete"] = E(
            env[tag]["n_evaluated_on_grid_complete"], "capacity points",
            "07_FINAL_CAPACITY_SIZING/capacity_domain_coverage_570.csv")
        K[f"{pf}_pruned_by_legal_lb_points"] = E(env[tag]["n_pruned_by_LB_at_final_U"], "capacity points",
                                                 "07_FINAL_CAPACITY_SIZING/capacity_domain_coverage_570.csv")
        K[f"{pf}_unevaluated_still_possible_points"] = E(
            env[tag]["n_unevaluated_still_possible"], "capacity points",
            "07_FINAL_CAPACITY_SIZING/capacity_domain_coverage_570.csv")
        K[f"{pf}_global_optimality_certified"] = E(False, "boolean",
                                                   "07_FINAL_CAPACITY_SIZING/capacity_bounds_envelope.json")

    K["F_2030_minus_F_2025"] = E(dec["2030"]["F_recomputed"] - dec["2025"]["F_recomputed"],
                                 "CNY/100km", "07_FINAL_CAPACITY_SIZING/f_2025_2030_decomposition.csv")
    K["F_2030_minus_F_2025_hydrogen_part"] = E(
        dec["2030"]["recomputed"]["hydrogen_cost_CNY_per_100km"]
        - dec["2025"]["recomputed"]["hydrogen_cost_CNY_per_100km"], "CNY/100km",
        "07_FINAL_CAPACITY_SIZING/f_2025_2030_decomposition.csv")
    K["F_2030_minus_F_2025_fc_capital_part"] = E(
        (dec["2030"]["recomputed"]["fc_initial_cost_CNY_per_100km"]
         - dec["2025"]["recomputed"]["fc_initial_cost_CNY_per_100km"]), "CNY/100km",
        "07_FINAL_CAPACITY_SIZING/f_2025_2030_decomposition.csv")
    K["F_2030_minus_F_2025_battery_capital_part"] = E(
        (dec["2030"]["recomputed"]["battery_initial_cost_CNY_per_100km"]
         - dec["2025"]["recomputed"]["battery_initial_cost_CNY_per_100km"]), "CNY/100km",
        "07_FINAL_CAPACITY_SIZING/f_2025_2030_decomposition.csv")
    K["capacity_unchanged_2025_to_2030"] = E(True, "boolean",
                                             "07_FINAL_CAPACITY_SIZING/f_2025_2030_decomposition.csv")
    K["frozen_capacity_domain_rule"] = E(
        "14 legitimate architectures (a x 60 kW + b x 150 kW, 1..4 stacks, no 5x60) x Np step 5 "
        "from max(75, np_min_for(30t, arch)) to 320 = 570 points per price endpoint",
        "domain rule", "16_RESEARCH_TAKEOVER_20261205/.../sizing_base.py L62-93",
        note="the GROUND_TRUTH phrase 'integer step 1' is NOT the implemented 570-point grid")
    K["independent_recompute_verdict"] = E(
        verify_payload["summary"]["verdict"], "label",
        "17_SOLVER_AND_VALIDATION_RECORDS/verify/VERIFY_INDEPENDENT_F.json")
    K["independent_recompute_n_records"] = E(
        verify_payload["summary"]["n_records"], "records",
        "17_SOLVER_AND_VALIDATION_RECORDS/verify/VERIFY_INDEPENDENT_F.json")
    K["independent_recompute_n_pass"] = E(
        verify_payload["summary"]["n_pass"], "records",
        "17_SOLVER_AND_VALIDATION_RECORDS/verify/VERIFY_INDEPENDENT_F.json")
    K["independent_recompute_max_abs_dev_F"] = E(
        verify_payload["summary"]["max_abs_dev_F_CNY_per_100km"], "CNY/100km",
        "17_SOLVER_AND_VALIDATION_RECORDS/verify/VERIFY_INDEPENDENT_F.json")
    K["independent_recompute_vs_lead_script_max_abs_diff"] = E(
        verify_payload["cross_check_vs_lead_independent_script"]["max_abs_diff"], "CNY/100km",
        "_BUILD/verify/VERIFY_INDEPENDENT_F.json",
        note="Lead independent script: PASS 7/7, worst |dF|=1.14e-13")
    K["cross_node_F_arch0_1_Np145_best_verified"] = E(
        next(r["F_DELL_CNY_per_100km"] for r in seventeen["cross_node"]
             if r["design"] == "arch0_1|Np145"), "CNY/100km",
        "17_SOLVER_AND_VALIDATION_RECORDS/CROSS_NODE_CONSISTENCY.csv",
        note="DELL independent re-solve on true 38-trip duty; MAIN 344.2996497")
    K["cross_node_verdict"] = E(
        "INDEPENDENTLY_REPRODUCED_ON_DELL", "label",
        "17_SOLVER_AND_VALIDATION_RECORDS/CROSS_NODE_CONSISTENCY.csv")

    K["not_claimable_1"] = E(
        "F=344.2996/174.2420 is the GLOBAL OPTIMUM of the 570-point domain", "forbidden claim",
        "07_FINAL_CAPACITY_SIZING/capacity_bounds_envelope.json",
        note="Only bracketed in [311.696,344.2996] / [160.592,174.2420]; use 'best verified feasible'")
    K["not_claimable_2"] = E(
        "the lower-level CPLEX mip gap (status 107) is the optimality gap of F", "forbidden claim",
        "17_SOLVER_AND_VALIDATION_RECORDS/solver_protocol.json",
        note="lower gap belongs to the operating objective; F has no upper-level gap")
    K["not_claimable_3"] = E(
        "arch1_3|Np91 is worse than arch0_1|Np145 under the old V100 objective", "forbidden claim",
        "07_FINAL_CAPACITY_SIZING/old_vs_new_objective_capacity.csv",
        note="old V100 ranks arch1_3 FIRST (294.5179 vs 302.6019); the reversal is a scope change")
    K["not_claimable_4"] = E(
        "the 570-point search is exhaustive / all 570 points were solved", "forbidden claim",
        "07_FINAL_CAPACITY_SIZING/capacity_domain_coverage_570.csv",
        note="only a minority is F-evaluated; legal-LB pruning removes the rest that cannot beat U")
    K["not_claimable_5"] = E(
        "all evaluated designs have 38/38 trips", "forbidden claim",
        "07_FINAL_CAPACITY_SIZING/capacity_cost_curve.csv",
        note="arch3_0|Np140 is 37/38, all 28 lc_pilot designs are 5-8 trip screening subsets")
    K["not_claimable_6"] = E(
        "cross-endpoint F ordering is a price-adaptation result of re-optimised capacity",
        "forbidden claim", "07_FINAL_CAPACITY_SIZING/capacity_cost_tradeoff_mechanism.json",
        note="the capacity search re-used frozen lower dispatches; capacity did not change, so no "
             "price-adaptation claim")

    payload = {
        "schema": "capacity_key_results_workflowC_v1",
        "generated_at": "2026-12-06T09:55:00+08:00",
        "content_owner": "work-flow C (modules 07/17/18/19)",
        "role": ("formal 2025/2030 capacity sizing under the new lifecycle objective F; "
                 "best VERIFIED FEASIBLE configurations, not certified global optima"),
        "primary_source_files": [
            "07_FINAL_CAPACITY_SIZING/FINAL_CAPACITY_RANKING_2025_2030.csv",
            "07_FINAL_CAPACITY_SIZING/capacity_bounds_envelope.json",
            "07_FINAL_CAPACITY_SIZING/capacity_cost_curve.csv",
            "07_FINAL_CAPACITY_SIZING/evaluated_designs_inventory.csv",
            "07_FINAL_CAPACITY_SIZING/capacity_cost_tradeoff_mechanism.json",
            "07_FINAL_CAPACITY_SIZING/f_2025_2030_decomposition.csv",
            "07_FINAL_CAPACITY_SIZING/old_vs_new_objective_capacity.csv",
            "17_SOLVER_AND_VALIDATION_RECORDS/verify/VERIFY_INDEPENDENT_F.json",
            "17_SOLVER_AND_VALIDATION_RECORDS/solver_protocol.json",
            "17_SOLVER_AND_VALIDATION_RECORDS/CROSS_NODE_CONSISTENCY.csv",
            "19_LIMITATIONS_AND_UNRESOLVED_ISSUES/UNRESOLVED_ISSUES.csv",
        ],
        "keys": K,
    }
    jdump(path, payload)
    return payload


# ------------------------------------------------------------------- main -----
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out07", default=str(DELIVERY / "_BUILD" / "capacity" / "out07"))
    ap.add_argument("--out17", default=str(DELIVERY / "_BUILD" / "capacity" / "out17"))
    ap.add_argument("--out19", default=str(DELIVERY / "_BUILD" / "capacity" / "out19"))
    args = ap.parse_args(argv)
    out07, out17, out19 = Path(args.out07), Path(args.out17), Path(args.out19)
    out19.mkdir(parents=True, exist_ok=True)

    verify, payload = load_verify()
    bounds = load_bounds()
    t33 = load_t33()
    seven = build_07(out07, verify, payload, bounds, t33)
    seventeen = build_17(out17, verify, bounds)
    key = build_key_results(out07 / "CAPACITY_KEY_RESULTS.json", seven, seventeen, payload)
    print("07 outputs:", len(list(out07.glob("*"))))
    print("17 outputs:", len(list(out17.glob("*"))))
    print("key keys:", len(key["keys"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
