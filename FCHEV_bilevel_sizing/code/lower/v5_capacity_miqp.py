# -*- coding: utf-8 -*-
# =============================================================================
# Provenance
#   Source : D:\paper_data\FCHEV\Audit\Representative_Duty_20261201\
#            capacity_source\v5_capacity_miqp.py
#   Copied : 2026-12-06 (github_release_20261206)
#   Changes: component-model paths, MATLAB/CPLEX paths, mass cases, stack
#            operating envelopes, Np candidate grids, Pei / battery SOH-loss
#            coefficients, EOL SOH loss, 2025 prices, chassis cost, revenue,
#            maintenance, SOC set-points and the V5 screen solver budget are
#            read from config/params.yaml via config/load_params.py.
#            The legacy internal data root (paths.internal_data_root) must be
#            set to re-run prepare_working_set() on the original project data.
# =============================================================================
"""V5 capacity screen: MIQP + strict stack bounds + degradation metrics.

Screens the candidate (n60, n150, Np) capacity grid on the selected
representative scenarios and writes METRICS/SCREEN_RESULTS.  This is the legacy
pre-PSO screen used to seed the capacity search; the final ranking uses the
lifecycle objective in code/upper/lifecycle_econ.py.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, vstack

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_DIR = _REPO_ROOT / "config"
if str(_CONFIG_DIR) not in sys.path:
    sys.path.insert(0, str(_CONFIG_DIR))

from load_params import load_params  # noqa: E402

_P = load_params()

PROJECT_ROOT = _P.paths.repo_root
_INTERNAL_RAW = _P.paths.internal_data_root
V5_ROOT = _INTERNAL_RAW if _INTERNAL_RAW is not None else Path(
    "<internal_data_root not set in config/params.yaml>"
)
_LOWER_CODE = _REPO_ROOT / "code" / "lower"
MIXED_SOURCE = _LOWER_CODE / "build_full_trip_miqp.py"
SOLVER_SCRIPT = _P.paths.solver_script
PARAMETER_FILE = _P.paths.parameter_file_60kw
CURVE_150 = _P.paths.curve_150kw
MATLAB_EXE = _P.paths.matlab_exe
CPLEX_PATH = _P.paths.cplex_matlab
MODEL_CONSTRAINT_VERSION = "V5_STRICT_MIN_ON_2_THRESHOLD_FIX"

RATING_KW = [float(v) for v in _P.stack.ratings_kw]
CELLS_PER_STRING = int(_P.battery.cells_per_string)
CELL_ENERGY_KWH = (
    float(_P.battery.cell_nominal_v) * float(_P.battery.cell_capacity_ah) / 1000.0
)
KWH_PER_STRING = _P.kwh_per_string


def load_mixed_module():
    spec = importlib.util.spec_from_file_location("v5_mixed_miqp_source", MIXED_SOURCE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    module.PARAMETER_FILE = PARAMETER_FILE
    module.CURVE_150 = CURVE_150
    module.RESULT_DIR = V5_ROOT / "Results" / "capacity"
    module.STATUS_DIR = V5_ROOT / "Results" / "capacity" / "status"
    module.MIQP_DIR = V5_ROOT / "Results" / "capacity" / "miqp"
    module.SOLVER_SCRIPT = SOLVER_SCRIPT
    module.MATLAB_EXE = MATLAB_EXE
    module.CPLEX_PATH = CPLEX_PATH
    original_build_profiles = module.build_profiles

    def normalized_build_profiles():
        profiles = original_build_profiles()
        # Operating envelope from config/params.yaml.  Source note: 0227.mat
        # defines off=0.6, low=6, high=36, ramp=18 kW/s for the 60 kW system;
        # the ST150VB continuous range begins at 11 kW and keeps the same
        # low/high/ramp fractions (15/90/45 for 150 kW).
        for rating in RATING_KW:
            envelope = _P.stack.profiles[str(int(rating))]
            profiles[rating].min_on_kw = float(envelope.min_on_kw)
            profiles[rating].low_load_kw = float(envelope.low_load_kw)
            profiles[rating].high_load_kw = float(envelope.high_load_kw)
            profiles[rating].ramp_kw_per_s = float(envelope.ramp_kw_per_s)
        return profiles

    module.build_profiles = normalized_build_profiles
    return module


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def apply_strict_stack_bounds(model: dict, profiles: dict[float, Any]) -> dict:
    """Add Pmin*u <= Pfc <= Pmax*u to every stack and time block."""
    rows = []
    rhs = []
    stack_types = np.asarray(model["stackTypesKW"], dtype=float)
    stack_offsets = np.asarray(
        model["offsets"]["stackVariableOffsets"], dtype=int
    )
    n_blocks = int(model["nBlocks"])
    n_variables = len(model["c"])
    for stack_index, stack_type in enumerate(stack_types):
        profile = profiles[float(stack_type)]
        nodes = np.asarray(profile.power_nodes_kw, dtype=float)
        segment_count = len(nodes) - 1
        minimum_on = float(profile.min_on_kw)
        maximum = float(stack_type)
        for block in range(n_blocks):
            base = int(stack_offsets[stack_index]) + block * (
                2 * segment_count + 2
            )
            on_index = base
            lambda_indices = (
                base + 1 + segment_count + np.arange(len(nodes))
            )
            columns = np.r_[on_index, lambda_indices]
            row_indices = np.zeros(len(columns), dtype=int)
            lower = csr_matrix(
                (
                    np.r_[minimum_on, -nodes],
                    (row_indices, columns),
                ),
                shape=(1, n_variables),
            )
            upper = csr_matrix(
                (
                    np.r_[-maximum, nodes],
                    (row_indices, columns),
                ),
                shape=(1, n_variables),
            )
            rows.extend([lower, upper])
            rhs.extend([0.0, 0.0])
    model["Aineq"] = vstack([model["Aineq"], *rows], format="csr")
    model["bineq"] = np.r_[model["bineq"], np.asarray(rhs)]
    model["strictStackBoundsApplied"] = True
    model["modelConstraintVersion"] = MODEL_CONSTRAINT_VERSION
    model["stackOperatingEnvelope"] = {
        str(stack_type): {
            "minimumOnKW": float(profiles[float(stack_type)].min_on_kw),
            "maximumKW": float(stack_type),
            "lowLoadKW": float(profiles[float(stack_type)].low_load_kw),
            "highLoadKW": float(profiles[float(stack_type)].high_load_kw),
            "rampKWPerS": float(profiles[float(stack_type)].ramp_kw_per_s),
        }
        for stack_type in stack_types
    }
    return model


def prepare_working_set() -> pd.DataFrame:
    output = V5_ROOT / "Results" / "capacity" / "working_set"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for mass in _P.study.domain_masses_t:
        selected = pd.read_csv(
            V5_ROOT / "Results" / "design" / f"m{mass}" / "selected_scenarios.csv",
            encoding="utf-8-sig",
        )
        keep = (
            selected.sort_values("weight", ascending=False)
            .groupby("vehicle", sort=True, as_index=False)
            .head(1)
            .sort_values("vehicle")
        )
        for row in keep.itertuples(index=False):
            rank = int(row.rank)
            frame = pd.read_parquet(
                V5_ROOT
                / "Results"
                / "design"
                / f"m{mass}"
                / "scenarios"
                / f"m{mass}T_scenario_{rank:02d}_1s.parquet",
                columns=["durationSeconds", "demandPowerKW", "speedKmh"],
            )
            frame["timestamp"] = (
                pd.Timestamp("2025-01-01")
                + pd.to_timedelta(np.arange(len(frame)), unit="s")
            )
            path = output / f"m{mass}T_scenario_{rank:02d}.parquet"
            frame[["timestamp", "demandPowerKW", "speedKmh"]].to_parquet(
                path, index=False
            )
            rows.append(
                {
                    "massT": mass,
                    "rank": rank,
                    "vehicle": row.vehicle,
                    "weight": float(row.weight),
                    "durationSeconds": int(row.durationSeconds),
                    "distanceKm": float(
                        (
                            frame["speedKmh"].to_numpy(dtype=float)
                            * frame["durationSeconds"].to_numpy(dtype=float)
                        ).sum()
                        / 3600.0
                    ),
                    "demandPath": str(path),
                    "demandSha256": sha256_file(path),
                }
            )
    frame = pd.DataFrame(rows)
    frame["normalizedWithinMassWeight"] = frame["weight"] / frame.groupby("massT")[
        "weight"
    ].transform("sum")
    frame.to_csv(
        output / "PSO_WORKING_SET.csv", index=False, encoding="utf-8-sig"
    )
    return frame


def candidate_grid(mass: int) -> list[tuple[int, int, int]]:
    """Candidate (n60, n150, Np) grid of the legacy V5 screen (params.yaml)."""
    return [
        (int(entry["n60"]), int(entry["n150"]), int(np_value))
        for entry in _P.battery.np.v5_candidates[mass]
        for np_value in entry["np"]
    ]


def degradation_metrics(
    trace: pd.DataFrame,
    model: dict,
    metadata: Any,
    n60: int,
    n150: int,
) -> dict[str, float]:
    duration = trace["durationSeconds"].to_numpy(dtype=float)
    cell_current = trace["batteryCellCurrentA"].to_numpy(dtype=float)
    kdeg = _P.degradation.battery.slope_per_a
    bdeg = _P.degradation.battery.intercept
    battery_dsoh = float(
        np.sum(np.maximum(kdeg * np.abs(cell_current) + bdeg, 0.0) * duration)
    )
    stack_types = np.asarray(model["stackTypesKW"], dtype=float)
    pei = _P.degradation.pei
    stack_losses = []
    for stack_index, stack_type in enumerate(stack_types):
        gross = trace[f"stack{stack_index}_grossPowerKW"].to_numpy(dtype=float)
        on = trace[f"stack{stack_index}_on"].to_numpy(dtype=float)
        envelope = _P.stack.profiles[str(int(stack_type))]
        high = float(envelope.high_load_kw)
        low = float(envelope.low_load_kw)
        minimum = float(envelope.min_on_kw)
        previous_gross = np.r_[0.0, gross[:-1]]
        previous_on = np.r_[0.0, on[:-1]]
        load_loss = (
            np.abs(gross - previous_gross)
            / (high - low)
            * pei.load_per_fraction_percent
            / 100.0
        )
        start_loss = (
            ((previous_on < 0.5) & (on >= 0.5) & (gross >= minimum))
            * pei.start_percent
            / 100.0
        )
        low_loss = (
            (gross > 0)
            & (gross < low)
        ) * duration * pei.low_load_per_hour_percent / 3600.0 / 100.0
        high_loss = (
            gross > high
        ) * duration * pei.high_load_per_hour_percent / 3600.0 / 100.0
        stack_losses.append(
            float(np.sum(load_loss + start_loss + low_loss + high_loss))
        )
    distance_km = max(float(metadata.distanceKm), 1e-9)
    battery_rate = battery_dsoh / distance_km
    fc_rates = [loss / distance_km for loss in stack_losses]
    fc_worst_rate = max(fc_rates)
    hydrogen_per_km = float(
        (
            trace["hydrogenGPS"].to_numpy(dtype=float) * duration
        ).sum()
        / 1000.0
        / distance_km
    )
    eol = float(_P.degradation.eol_soh_loss)
    life_battery = eol / max(battery_rate, 1e-15)
    life_fc = eol / max(fc_worst_rate, 1e-15)
    service_distance = min(life_battery, life_fc)
    battery_np = int(model["batteryNp"])
    prices = _P.price(_P.study.reference_price_scenario)
    capital = (
        n60 * RATING_KW[0] * prices.fc_cny_per_kw
        + n150 * RATING_KW[1] * prices.fc_cny_per_kw
        + CELLS_PER_STRING * battery_np * KWH_PER_STRING * prices.battery_cny_per_kwh
        + _P.service.chassis_cost_cny
    )
    economic = (
        (_P.service.revenue_cny_per_km - _P.service.maintenance_cny_per_km)
        * service_distance
        - prices.h2_cny_per_kg * hydrogen_per_km * service_distance
        - capital
    )
    brake_energy = float(
        np.dot(trace["brakePowerKW"].to_numpy(dtype=float), duration) / 3600.0
    )
    regen_energy = float(
        np.dot(
            np.maximum(-trace["batteryPowerKW"].to_numpy(dtype=float), 0.0),
            duration,
        )
        / 3600.0
    )
    return {
        "hydrogenKgPerKm": hydrogen_per_km,
        "batteryDSOHPerKm": battery_rate,
        "fcStackDSOHPerKm": fc_rates,
        "fcWorstDSOHPerKm": fc_worst_rate,
        "batteryLifeKm": life_battery,
        "fcWorstLifeKm": life_fc,
        "serviceDistanceKm": service_distance,
        "serviceLifeLimiter": (
            "BATTERY" if life_battery <= life_fc else "FC_STACK"
        ),
        "capitalCostCNY": capital,
        "economicValueCNY": economic,
        "mechanicalBrakeEnergyKWh": brake_energy,
        "batteryRecoveredEnergyKWh": regen_energy,
        "maximumBalanceResidualKW": float(
            trace["balanceResidualKW"].abs().max()
        ),
        "maximumSocError": float(
            abs(trace["socEnd"].iloc[-1] - _P.battery.soc_terminal)
        ),
        "minimumSoc": float(min(trace["socStart"].min(), trace["socEnd"].min())),
        "maximumSoc": float(max(trace["socStart"].max(), trace["socEnd"].max())),
        "minimumCellCurrentA": float(cell_current.min()),
        "maximumCellCurrentA": float(cell_current.max()),
    }


def run_one(
    mixed,
    profiles,
    metadata: Any,
    n60: int,
    n150: int,
    battery_np: int,
    block_seconds: float,
    time_limit: float,
    force: bool,
) -> dict:
    configuration = f"{n60}+{n150}"
    stem = (
        f"m{int(metadata.massT)}_r{int(metadata.rank)}_{configuration}_"
        f"Np{battery_np}_B{block_seconds:g}_{MODEL_CONSTRAINT_VERSION}"
    )
    output = V5_ROOT / "Results" / "capacity" / "miqp"
    output.mkdir(parents=True, exist_ok=True)
    metrics_path = output / f"{stem}_METRICS.json"
    if metrics_path.exists() and not force:
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    stack_types = [RATING_KW[0]] * n60 + [RATING_KW[1]] * n150
    model, demand = mixed.build_model(
        _P.solver.lower.branch,
        Path(metadata.demandPath),
        stack_types,
        profiles,
        battery_np=battery_np,
        objective="hydrogen",
        requested_block_seconds=block_seconds,
        soc_initial=_P.battery.soc_initial,
        soc_terminal=_P.battery.soc_terminal,
    )
    model = apply_strict_stack_bounds(model, profiles)
    model["solverTimeLimitSeconds"] = float(time_limit)
    model_path = output / f"{stem}_MODEL.mat"
    result_path = output / f"{stem}_RESULT.mat"
    mixed.sio.savemat(model_path, model, do_compression=True)
    result = mixed.call_cplex(
        model_path, result_path, None, time_limit_seconds=time_limit
    )
    cplex_status = float(
        np.asarray(result.get("cplexStatus", np.nan)).ravel()[0]
    )
    x = np.asarray(result.get("x", []))
    payload = {
        "massT": int(metadata.massT),
        "scenarioRank": int(metadata.rank),
        "vehicle": metadata.vehicle,
        "configuration": configuration,
        "n60": n60,
        "n150": n150,
        "batteryNp": battery_np,
        "batteryEnergyKWh": CELLS_PER_STRING * battery_np * CELL_ENERGY_KWH,
        "blockSeconds": block_seconds,
        "blocks": len(demand),
        "cplexStatus": cplex_status,
        "solverWallSeconds": float(
            np.asarray(result.get("wall", np.nan)).ravel()[0]
        ),
        "feasible": bool(x.size and cplex_status in {101, 102, 107}),
        "strictStackBoundsApplied": True,
        "modelConstraintVersion": MODEL_CONSTRAINT_VERSION,
        "stackOperatingEnvelope": model["stackOperatingEnvelope"],
        "modelPath": str(model_path),
        "modelSha256": sha256_file(model_path),
        "resultPath": str(result_path),
        "resultSha256": sha256_file(result_path),
    }
    if payload["feasible"]:
        trace, extraction = mixed.extract_solution(model, result)
        payload.update(extraction)
        active_minima = []
        active_maxima = []
        off_violations = 0
        for stack_index, stack_type in enumerate(model["stackTypesKW"]):
            gross = trace[f"stack{stack_index}_grossPowerKW"].to_numpy(
                dtype=float
            )
            on = trace[f"stack{stack_index}_on"].to_numpy(dtype=float)
            active = on >= 0.5
            if active.any():
                active_minima.append(float(gross[active].min()))
                active_maxima.append(float(gross[active].max()))
            off_violations += int((gross[~active] > 1e-7).sum())
        payload["minimumActiveStackPowersKW"] = active_minima
        payload["maximumActiveStackPowersKW"] = active_maxima
        payload["powerOnWhileOffFrames"] = off_violations
        payload.update(
            degradation_metrics(trace, model, metadata, n60, n150)
        )
    else:
        payload["economicValueCNY"] = -1e15
    metrics_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--masses", default=",".join(str(m) for m in _P.study.domain_masses_t))
    parser.add_argument("--block-seconds", type=float,
                        default=_P.solver.lower.v5_screen_block_seconds)
    parser.add_argument("--time-limit", type=float,
                        default=_P.solver.lower.v5_screen_time_limit_s)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    masses = [int(item) for item in args.masses.split(",") if item.strip()]
    working = prepare_working_set()
    mixed = load_mixed_module()
    profiles = mixed.build_profiles()
    rows = []
    for mass in masses:
        mass_working = working.loc[working["massT"].eq(mass)]
        for n60, n150, battery_np in candidate_grid(mass):
            for metadata in mass_working.itertuples(index=False):
                try:
                    result = run_one(
                        mixed,
                        profiles,
                        metadata,
                        n60,
                        n150,
                        battery_np,
                        args.block_seconds,
                        args.time_limit,
                        args.force,
                    )
                except Exception as exc:
                    result = {
                        "massT": mass,
                        "scenarioRank": int(metadata.rank),
                        "vehicle": metadata.vehicle,
                        "configuration": f"{n60}+{n150}",
                        "n60": n60,
                        "n150": n150,
                        "batteryNp": battery_np,
                        "blockSeconds": args.block_seconds,
                        "cplexStatus": np.nan,
                        "feasible": False,
                        "failure": str(exc),
                        "economicValueCNY": -1e15,
                    }
                rows.append(result)
                print(
                    f"m{mass} r{metadata.rank} {n60}+{n150} Np{battery_np} "
                    f"status={result['cplexStatus']} "
                    f"F={result.get('economicValueCNY', np.nan):.3f}",
                    flush=True,
                )
    output = V5_ROOT / "Results" / "capacity" / "SCREEN_RESULTS.csv"
    pd.DataFrame(rows).to_csv(output, index=False, encoding="utf-8-sig")
    print(output)


if __name__ == "__main__":
    main()
