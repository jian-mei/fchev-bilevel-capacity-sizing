# -*- coding: utf-8 -*-
# =============================================================================
# Provenance
#   Source : D:\paper_data\FCHEV\Audit\Representative_Duty_20261201\
#            capacity_source\algorithm_common.py
#   Copied : 2026-12-06 (github_release_20261206)
#   Changes: legacy project paths, working-set / domain paths, MATLAB and
#            CPLEX locations, stack ratings, 168S topology, SOC set-points,
#            EOL SOH loss, prices, revenue, maintenance and thread/MIP-gap
#            defaults are read from config/params.yaml via
#            config/load_params.py.  paths.internal_data_root must be set to
#            use the legacy working-set/domain files.
# =============================================================================
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.io import loadmat, savemat

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_DIR = _REPO_ROOT / "config"
_LOWER_CODE = Path(__file__).resolve().parent
for _search in (_CONFIG_DIR, _LOWER_CODE):
    if str(_search) not in sys.path:
        sys.path.insert(0, str(_search))

from load_params import load_params  # noqa: E402

_P = load_params()

PROJECT_ROOT = _P.paths.repo_root
_INTERNAL_RAW = _P.paths.internal_data_root
V6_ROOT = (
    _INTERNAL_RAW / "01_CYCLES" / "MSDQ_V6_RAW_CORRECTED_20261123"
    if _INTERNAL_RAW is not None
    else Path("<internal_data_root not set in config/params.yaml>")
)
V5_CODE = _LOWER_CODE
EXPERIMENT_ROOT = _P.paths.upper_results_dir
RESULT_ROOT = _P.paths.upper_results_dir
SOLVER_CACHE = _P.paths.upper_cache_dir
SOLVER_SCRIPT = _P.paths.solver_script
BATCH_SOLVER_SCRIPT = SOLVER_SCRIPT.with_name(
    "solve_mixed_miqp_gap_batch_native.m"
)


def _runtime_path(
    environment_name: str,
    configured: Path | None,
) -> Path | None:
    value = os.environ.get(environment_name)
    if value:
        return Path(value)
    if configured is not None:
        return Path(configured)
    return None


def _require_tool(path: Path | None, name: str) -> Path:
    if path is None:
        raise FileNotFoundError(
            f"{name} is not configured; set it in config/params.yaml "
            f"(paths.matlab_exe / paths.cplex_matlab) or via environment"
        )
    return path


MATLAB_EXE = _runtime_path("FCHEV_MATLAB_EXE", _P.paths.matlab_exe)
CPLEX_PATH = _runtime_path("FCHEV_CPLEX_PATH", _P.paths.cplex_matlab)
MIXED_SOURCE = _LOWER_CODE / "build_full_trip_miqp.py"
MODEL_CONSTRAINT_VERSION = "V6_ALGORITHM_COMPARISON_STRICT_BOUNDS"
DOMAIN_PATH = (
    V6_ROOT
    / "Results"
    / "capacity"
    / "V6_COMPLETE_CAPACITY_DOMAIN.csv"
)
WORKING_SET_PATH = (
    V6_ROOT
    / "Results"
    / "capacity"
    / "working_set"
    / "WORKING_SET.csv"
)

RATING_KW = [float(v) for v in _P.stack.ratings_kw]
CELLS_PER_STRING = int(_P.battery.cells_per_string)
CELL_ENERGY_KWH = (
    float(_P.battery.cell_nominal_v) * float(_P.battery.cell_capacity_ah) / 1000.0
)
EOL_SOH_LOSS = float(_P.degradation.eol_soh_loss)
REFERENCE_PRICES = _P.price()

import v5_capacity_miqp as v5_capacity  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def configure_backend() -> None:
    v5_capacity.V5_ROOT = V6_ROOT
    v5_capacity.MODEL_CONSTRAINT_VERSION = MODEL_CONSTRAINT_VERSION
    v5_capacity.PARAMETER_FILE = _P.paths.parameter_file_60kw
    v5_capacity.CURVE_150 = _P.paths.curve_150kw


def load_mixed_module():
    configure_backend()
    return v5_capacity.load_mixed_module()


def domain() -> pd.DataFrame:
    return pd.read_csv(DOMAIN_PATH, encoding="utf-8-sig")


def working_set() -> pd.DataFrame:
    path = Path(
        os.environ.get(
            "FCHEV_WORKING_SET_PATH",
            str(WORKING_SET_PATH),
        )
    )
    return pd.read_csv(path, encoding="utf-8-sig")


def local_scenario_rank(mass: int, working: pd.DataFrame) -> int:
    """Predeclared local scenario: largest weight, then smallest rank."""
    subset = working.loc[working["massT"].eq(mass)].copy()
    if subset.empty:
        raise ValueError(f"No working scenarios for mass {mass}")
    subset = subset.sort_values(
        ["weight", "rank"], ascending=[False, True]
    )
    return int(subset.iloc[0]["rank"])


def _scalar(result: dict[str, Any], name: str) -> float:
    value = np.asarray(result.get(name, np.nan)).ravel()
    return float(value[0]) if value.size else float("nan")


def _flat_numeric(value: Any, dtype: Any = float) -> np.ndarray:
    array = np.asarray(value)
    while array.dtype == object and array.size == 1:
        array = np.asarray(array.ravel()[0])
    return array.ravel().astype(dtype)


def call_cplex_gap(
    model_path: Path,
    result_path: Path,
    time_limit: float,
) -> dict[str, Any]:
    command = (
        "addpath('"
        + str(_require_tool(CPLEX_PATH, "paths.cplex_matlab")).replace("'", "''")
        + "'); addpath('"
        + str(SOLVER_SCRIPT.parent).replace("'", "''")
        + "'); solve_mixed_miqp_gap_native('"
        + str(model_path).replace("'", "''")
        + "','"
        + str(result_path).replace("'", "''")
        + "');"
    )
    completed = subprocess.run(
        [str(_require_tool(MATLAB_EXE, "paths.matlab_exe")), "-batch", command],
        cwd=str(SOLVER_SCRIPT.parent),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=time_limit + 180.0,
    )
    result_path.with_suffix(".stdout.log").write_text(
        completed.stdout, encoding="utf-8"
    )
    result_path.with_suffix(".stderr.log").write_text(
        completed.stderr, encoding="utf-8"
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "MATLAB/CPLEX failed: " + completed.stderr[-4000:]
        )
    result = loadmat(result_path)
    return {
        key: value
        for key, value in result.items()
        if not key.startswith("__")
    }


def run_cplex_batch(
    tasks: list[dict[str, Any]],
    batch_root: Path,
    threads_per_process: int,
    time_limit: float,
    force: bool = False,
) -> Path:
    batch_root.mkdir(parents=True, exist_ok=True)
    jobs_path = batch_root / "jobs.csv"
    result_dir = batch_root / "raw_results"
    result_dir.mkdir(parents=True, exist_ok=True)
    job_rows = []
    for task in tasks:
        model_path = Path(task["modelPath"])
        result_path = result_dir / f"{task['taskId']}_RESULT.mat"
        if force and result_path.is_file():
            result_path.unlink()
        job_rows.append(
            {
                "CaseId": task["taskId"],
                "ModelPath": str(model_path),
                "ResultPath": str(result_path),
                "TimeLimitSeconds": float(time_limit),
                "Threads": float(threads_per_process),
                "MipGap": float(task.get("mipGap", _P.solver.lower.mip_gap)),
                "RandomSeed": int(task.get("randomSeed", 0)),
                "StartPath": str(task.get("startPath", "")),
            }
        )
    pd.DataFrame(job_rows).to_csv(
        jobs_path, index=False, encoding="utf-8-sig"
    )
    command = (
        "addpath('"
        + str(_require_tool(CPLEX_PATH, "paths.cplex_matlab")).replace("'", "''")
        + "'); addpath('"
        + str(BATCH_SOLVER_SCRIPT.parent).replace("'", "''")
        + "'); solve_mixed_miqp_gap_batch_native('"
        + str(jobs_path).replace("'", "''")
        + "','"
        + str(result_dir).replace("'", "''")
        + "');"
    )
    completed = subprocess.run(
        [str(_require_tool(MATLAB_EXE, "paths.matlab_exe")), "-batch", command],
        cwd=str(BATCH_SOLVER_SCRIPT.parent),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=time_limit * len(tasks) + 3600.0,
    )
    (batch_root / "stdout.log").write_text(
        completed.stdout, encoding="utf-8"
    )
    (batch_root / "stderr.log").write_text(
        completed.stderr, encoding="utf-8"
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "MATLAB/CPLEX batch failed: "
            + completed.stderr[-4000:]
        )
    return result_dir


def prepare_task_model(
    mixed: Any,
    profiles: Any,
    metadata: Any,
    n60: int,
    n150: int,
    battery_np: int,
    block_seconds: float,
    time_limit: float,
    force: bool = False,
    random_seed: int = 0,
) -> dict[str, Any]:
    configuration = f"{n60}+{n150}"
    cache_root = SOLVER_CACHE / f"m{int(metadata.massT)}"
    cache_root.mkdir(parents=True, exist_ok=True)
    stem = (
        f"m{int(metadata.massT)}_r{int(metadata.rank)}_{configuration}_"
        f"Np{battery_np}_B{block_seconds:g}_TL{time_limit:g}_MG{_P.solver.lower.mip_gap:g}"
    )
    if random_seed:
        stem += f"_RS{int(random_seed)}"
    metrics_path = cache_root / f"{stem}_METRICS.json"
    if metrics_path.is_file() and not force:
        try:
            return json.loads(metrics_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass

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
    model = v5_capacity.apply_strict_stack_bounds(model, profiles)
    model["solverTimeLimitSeconds"] = float(time_limit)
    model["solverThreads"] = float(_P.solver.upper.threads_per_process)
    model["solverMipGap"] = float(_P.solver.lower.mip_gap)
    model_path = cache_root / f"{stem}_MODEL.mat"
    result_path = cache_root / f"{stem}_RESULT.mat"
    savemat(model_path, model, do_compression=True)
    task_metadata = {
        "massT": int(metadata.massT),
        "scenarioRank": int(metadata.rank),
        "vehicle": str(metadata.vehicle),
        "configuration": configuration,
        "n60": int(n60),
        "n150": int(n150),
        "batteryNp": int(battery_np),
        "batteryEnergyKWh": CELLS_PER_STRING * battery_np * CELL_ENERGY_KWH,
        "blockSeconds": float(block_seconds),
        "blocks": len(demand),
        "strictStackBoundsApplied": True,
        "modelConstraintVersion": MODEL_CONSTRAINT_VERSION,
        "stackOperatingEnvelope": model["stackOperatingEnvelope"],
        "modelPath": str(model_path),
        "modelSha256": sha256_file(model_path),
        "resultPath": str(result_path),
        "metricsPath": str(metrics_path),
        "taskId": stem,
        "mipGap": float(_P.solver.lower.mip_gap),
        "randomSeed": int(random_seed),
    }
    sidecar = cache_root / f"{stem}_TASK.json"
    sidecar.write_text(
        json.dumps(
            task_metadata, ensure_ascii=False, indent=2, default=str
        )
        + "\n",
        encoding="utf-8",
    )
    return task_metadata


def finalize_task_result(
    mixed: Any,
    task: dict[str, Any],
    profiles: Any | None = None,
    force: bool = False,
) -> dict[str, Any]:
    metrics_path = Path(task["metricsPath"])
    if metrics_path.is_file() and not force:
        try:
            return json.loads(metrics_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            pass
    model_path = Path(task["modelPath"])
    result_path = Path(task["resultPath"])
    if not result_path.is_file():
        raise FileNotFoundError(result_path)
    result = {
        key: value
        for key, value in loadmat(result_path).items()
        if not key.startswith("__")
    }
    cplex_status = _scalar(result, "cplexStatus")
    x = np.asarray(result.get("x", []))
    payload_keys = [
        "massT",
        "scenarioRank",
        "vehicle",
        "configuration",
        "n60",
        "n150",
        "batteryNp",
        "batteryEnergyKWh",
        "blockSeconds",
        "blocks",
        "strictStackBoundsApplied",
        "modelConstraintVersion",
        "stackOperatingEnvelope",
        "modelPath",
        "modelSha256",
    ]
    payload: dict[str, Any] = {
        key: task[key] for key in payload_keys
    }
    payload["randomSeed"] = int(task.get("randomSeed", 0))
    payload.update(
        {
            "cplexStatus": cplex_status,
            "cplexStatusString": str(
                np.asarray(
                    result.get("cplexStatusString", "")
                ).ravel()[0]
                if np.asarray(
                    result.get("cplexStatusString", "")
                ).size
                else ""
            ),
            "solverWallSeconds": _scalar(result, "wall"),
            "processWallSeconds": float("nan"),
            "bestObjectiveBound": _scalar(result, "bestObjVal"),
            "mipRelativeGap": _scalar(result, "mipRelativeGap"),
            "nodeCount": _scalar(result, "nodeCount"),
            "nodeLeftCount": _scalar(result, "nodeLeftCount"),
            "feasible": bool(
                x.size and cplex_status in {101, 102, 107}
            ),
            "resultPath": str(result_path),
            "resultSha256": sha256_file(result_path),
        }
    )
    if payload["feasible"]:
        model = loadmat(model_path)
        model["stackTypesKW"] = np.asarray(
            model["stackTypesKW"], dtype=float
        ).ravel()
        for key in (
            "demandBusKW",
            "blockSeconds",
            "initialFcGrossKW",
            "terminalFcGrossKW",
        ):
            if key in model:
                model[key] = np.asarray(model[key]).ravel()
        model["nBlocks"] = int(
            np.asarray(model["nBlocks"]).ravel()[0]
        )
        model["batteryNp"] = int(
            np.asarray(model["batteryNp"]).ravel()[0]
        )
        loaded_offsets = model["offsets"]
        offsets = {
            "stackVariableOffsets": _flat_numeric(
                loaded_offsets["stackVariableOffsets"], int
            )
        }
        for key in ("batteryP", "brake", "soc", "variableCount"):
            offsets[key] = int(
                _flat_numeric(loaded_offsets[key], int)[0]
            )
        model["offsets"] = offsets
        if profiles is not None:
            model["stackProfiles"] = {
                str(float(stack_type)): {
                    "powerNodesKW": profiles[
                        float(stack_type)
                    ].power_nodes_kw,
                    "busNodesKW": profiles[
                        float(stack_type)
                    ].bus_nodes_kw,
                    "h2NodesGPS": profiles[
                        float(stack_type)
                    ].h2_nodes_gps,
                    "rampKWPerS": profiles[
                        float(stack_type)
                    ].ramp_kw_per_s,
                }
                for stack_type in model["stackTypesKW"]
            }
        metadata = type(
            "TaskMetadata",
            (),
            {
                "massT": task["massT"],
                "rank": task["scenarioRank"],
                "vehicle": task["vehicle"],
                "distanceKm": float(
                    working_set()
                    .set_index(["massT", "rank"])
                    .loc[
                        (task["massT"], task["scenarioRank"]),
                        "distanceKm",
                    ]
                ),
                "demandPath": str(
                    working_set()
                    .set_index(["massT", "rank"])
                    .loc[
                        (task["massT"], task["scenarioRank"]),
                        "demandPath",
                    ]
                ),
            },
        )()
        trace, extraction = mixed.extract_solution(model, result)
        payload.update(extraction)
        active_minima: list[float] = []
        active_maxima: list[float] = []
        off_violations = 0
        for stack_index, _stack_type in enumerate(
            model["stackTypesKW"]
        ):
            gross = trace[
                f"stack{stack_index}_grossPowerKW"
            ].to_numpy(dtype=float)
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
            v5_capacity.degradation_metrics(
                trace,
                model,
                metadata,
                task["n60"],
                task["n150"],
            )
        )
    else:
        payload["economicValueCNY"] = -1e15
    staging = metrics_path.with_suffix(".json.tmp")
    staging.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str)
        + "\n",
        encoding="utf-8",
    )
    staging.replace(metrics_path)
    return payload


def run_one_gap(
    mixed: Any,
    profiles: Any,
    metadata: Any,
    n60: int,
    n150: int,
    battery_np: int,
    block_seconds: float,
    time_limit: float,
    force: bool = False,
    random_seed: int = 0,
) -> dict[str, Any]:
    task = prepare_task_model(
        mixed,
        profiles,
        metadata,
        n60,
        n150,
        battery_np,
        block_seconds,
        time_limit,
        force,
        random_seed,
    )
    if not Path(task["resultPath"]).is_file() or force:
        result_path = Path(task["resultPath"])
        if result_path.is_file():
            result_path.unlink()
        call_batch = run_cplex_batch(
            [task],
            Path(task["modelPath"]).parent
            / f"single_{task['taskId']}",
            threads_per_process=_P.solver.upper.threads_per_process,
            time_limit=time_limit,
            force=force,
        )
        produced = call_batch / f"{task['taskId']}_RESULT.mat"
        produced.replace(Path(task["resultPath"]))
    return finalize_task_result(mixed, task, profiles, force)


def aggregate_scenarios(
    rows: list[dict[str, Any]],
    mass: int,
    candidates: tuple[int, int, int],
    working: pd.DataFrame,
    scenario_ranks: Iterable[int],
) -> dict[str, Any]:
    n60, n150, battery_np = candidates
    selected_ranks = [int(rank) for rank in scenario_ranks]
    expected = set(selected_ranks)
    observed = {int(row["scenarioRank"]) for row in rows}
    solver_feasible = bool(
        rows
        and all(row.get("feasible", False) for row in rows)
        and observed == expected
        and len(rows) == len(expected)
    )
    physical_audit_passed = bool(
        solver_feasible
        and all(
            float(row.get("maximumBalanceResidualKW", np.inf))
            <= 1e-6
            and float(row.get("maximumSocError", np.inf)) <= 1e-8
            and int(row.get("powerOnWhileOffFrames", 1)) == 0
            for row in rows
        )
    )
    feasible = solver_feasible and physical_audit_passed
    base = {
        "massT": int(mass),
        "configuration": f"{n60}+{n150}",
        "n60": int(n60),
        "n150": int(n150),
        "batteryNp": int(battery_np),
        "scenarioRanks": ";".join(map(str, selected_ranks)),
        "scenarioCount": len(selected_ranks),
        "solverFeasible": solver_feasible,
        "physicalAuditPassed": physical_audit_passed,
        "allScenariosFeasible": feasible,
        "solverWallSecondsSum": float(
            sum(
                float(row.get("solverWallSeconds", np.nan))
                for row in rows
                if np.isfinite(
                    float(row.get("solverWallSeconds", np.nan))
                )
            )
        ),
        "processWallSecondsSum": float(
            sum(
                float(row.get("processWallSeconds", np.nan))
                for row in rows
                if np.isfinite(
                    float(row.get("processWallSeconds", np.nan))
                )
            )
        ),
        "allLowerStatusOptimal": bool(
            rows and all(float(row.get("cplexStatus", -1)) == 101 for row in rows)
        ),
        "maximumLowerMipRelativeGap": float(
            max(
                [
                    float(row.get("mipRelativeGap", np.nan))
                    for row in rows
                    if np.isfinite(float(row.get("mipRelativeGap", np.nan)))
                ]
                or [np.nan]
            )
        ),
    }
    if not feasible:
        return {**base, "economicValueCNY": -1e15}

    lookup = working.set_index(["massT", "rank"])
    weights = np.asarray(
        [
            float(lookup.loc[(mass, int(row["scenarioRank"])), "weight"])
            for row in rows
        ],
        dtype=float,
    )
    distances = np.asarray(
        [
            float(
                lookup.loc[
                    (mass, int(row["scenarioRank"])),
                    "distanceKm",
                ]
            )
            for row in rows
        ],
        dtype=float,
    )
    normalized_weights = weights / weights.sum()
    distance_weights = normalized_weights * distances
    distance_weights /= distance_weights.sum()
    h2 = float(
        np.dot(distance_weights, [row["hydrogenKgPerKm"] for row in rows])
    )
    battery_rate = float(
        np.dot(
            distance_weights,
            [row["batteryDSOHPerKm"] for row in rows],
        )
    )
    fc_rate = float(
        np.dot(
            distance_weights,
            [row["fcWorstDSOHPerKm"] for row in rows],
        )
    )
    battery_life = EOL_SOH_LOSS / max(battery_rate, 1e-15)
    fc_life = EOL_SOH_LOSS / max(fc_rate, 1e-15)
    service = min(battery_life, fc_life)
    capital = float(rows[0]["capitalCostCNY"])
    economic = (
        (_P.service.revenue_cny_per_km - _P.service.maintenance_cny_per_km) * service
        - REFERENCE_PRICES.h2_cny_per_kg * h2 * service
        - capital
    )
    return {
        **base,
        "batteryEnergyKWh": float(rows[0]["batteryEnergyKWh"]),
        "hydrogenKgPerKm": h2,
        "batteryDSOHPerKm": battery_rate,
        "fcWorstDSOHPerKm": fc_rate,
        "serviceDistanceKm": service,
        "serviceLifeLimiter": (
            "BATTERY" if battery_life <= fc_life else "FC_STACK"
        ),
        "capitalCostCNY": capital,
        "economicValueCNY": economic,
        "maximumBalanceResidualKW": float(
            max(row["maximumBalanceResidualKW"] for row in rows)
        ),
        "maximumSocError": float(
            max(row["maximumSocError"] for row in rows)
        ),
    }


def evaluate_candidate(
    mixed: Any,
    profiles: Any,
    metadata_by_rank: dict[int, Any],
    working: pd.DataFrame,
    mass: int,
    candidates: tuple[int, int, int],
    scenario_ranks: Iterable[int],
    block_seconds: float,
    time_limit: float,
) -> dict[str, Any]:
    n60, n150, battery_np = candidates
    ranks = [int(rank) for rank in scenario_ranks]
    rows = [
        run_one_gap(
            mixed,
            profiles,
            metadata_by_rank[rank],
            n60,
            n150,
            battery_np,
            block_seconds,
            time_limit,
        )
        for rank in ranks
    ]
    return aggregate_scenarios(
        rows, mass, candidates, working, ranks
    )


def candidate_coordinates(
    mass_domain: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    candidates = mass_domain[
        ["n60", "n150", "batteryNp"]
    ].to_numpy(dtype=float)
    scale = np.asarray([6.0, 4.0, 100.0], dtype=float)
    return candidates, candidates / scale
