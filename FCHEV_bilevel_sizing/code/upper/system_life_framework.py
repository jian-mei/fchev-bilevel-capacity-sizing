# -*- coding: utf-8 -*-
# =============================================================================
# Provenance
#   Source : D:\paper_data\FCHEV\Audit\Representative_Duty_20261201\
#            capacity_source\system_life_framework.py
#   Copied : 2026-12-06 (github_release_20261206)
#   Changes: project/cache roots, default prices, revenue, maintenance, chassis
#            cost, EOL SOH loss, SOC set-points, 168S topology, thread counts,
#            PSO bounds/inertia and warm-start tolerance are read from
#            config/params.yaml via config/load_params.py.  The optional
#            warm_start helper is imported defensively (it is not part of this
#            release); warm starts are skipped when it is unavailable.
# =============================================================================
from __future__ import annotations

import json
import os
import sys
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import loadmat, savemat

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CODE_ROOT = _REPO_ROOT / "code"
_CONFIG_DIR = _REPO_ROOT / "config"
for _search in (_CONFIG_DIR, _CODE_ROOT / "lower", Path(__file__).resolve().parent):
    if str(_search) not in sys.path:
        sys.path.insert(0, str(_search))

from load_params import load_params  # noqa: E402

import algorithm_common as common  # noqa: E402
from system_life_objective import (  # noqa: E402
    SystemLifeObjectiveConfig,
    add_system_life_objective,
    extract_system_life_values,
    set_component_sum_objective,
)

try:  # optional legacy helper, not shipped in this release
    from warm_start import (  # type: ignore
        project_hydrogen_trace,
        save_warm_start,
    )
except ImportError:  # pragma: no cover - depends on optional internal module
    project_hydrogen_trace = None
    save_warm_start = None

_P = load_params()

# Defaults of the legacy system-life economic metric (config/params.yaml).
_REFERENCE_PRICES = _P.price()
FC_PRICE_DEFAULT = float(_REFERENCE_PRICES.fc_cny_per_kw)
BATTERY_PRICE_DEFAULT = float(_REFERENCE_PRICES.battery_cny_per_kwh)
HYDROGEN_PRICE_DEFAULT = float(_REFERENCE_PRICES.h2_cny_per_kg)
REVENUE_DEFAULT = float(_P.service.revenue_cny_per_km)
MAINTENANCE_DEFAULT = float(_P.service.maintenance_cny_per_km)
CHASSIS_COST_DEFAULT = float(_P.service.chassis_cost_cny)
EOL_SOH_LOSS = float(_P.degradation.eol_soh_loss)
SOC_INITIAL = float(_P.battery.soc_initial)
SOC_TERMINAL = float(_P.battery.soc_terminal)
CELLS_PER_STRING = int(_P.battery.cells_per_string)
CELL_ENERGY_KWH = (
    float(_P.battery.cell_nominal_v) * float(_P.battery.cell_capacity_ah) / 1000.0
)

ROOT = _P.paths.upper_state_dir.parent
RESULT_ROOT = _P.paths.upper_results_dir
CACHE_ROOT = _P.paths.upper_cache_dir
MODEL_VERSION = "V6_SYSTEM_MIN_SOH_V4"
WORKER_CONTEXT: dict[str, Any] = {}


def scenario_ranks(
    mass: int,
    scope: str,
    working: pd.DataFrame,
) -> list[int]:
    if scope == "local":
        return [common.local_scenario_rank(mass, working)]
    if scope == "search":
        mask = (
            working["massT"].eq(mass)
            & working["searchSubset"].astype(bool)
        )
    elif scope == "positive":
        mask = (
            working["massT"].eq(mass)
            & working["weight"].gt(1e-12)
        )
    else:
        raise ValueError(scope)
    return sorted(
        working.loc[mask, "rank"].astype(int).tolist()
    )


def domain(mass: int) -> pd.DataFrame:
    frame = common.domain()
    return frame.loc[
        frame["massT"].eq(mass),
        ["n60", "n150", "batteryNp"],
    ].reset_index(drop=True)


def _init_worker(
    mass: int,
    ranks: list[int],
    block_seconds: float,
    time_limit: float,
    mip_gap: float,
    hydrogen_price: float,
    eol_loss: float,
    fc_price: float = FC_PRICE_DEFAULT,
    battery_price: float = BATTERY_PRICE_DEFAULT,
    revenue: float = REVENUE_DEFAULT,
    maintenance: float = MAINTENANCE_DEFAULT,
    chassis_cost: float = CHASSIS_COST_DEFAULT,
    fc_aging_scale: float = 1.0,
    battery_aging_scale: float = 1.0,
    experiment_tag: str = "",
    objective_strategy: str = "system_worst",
) -> None:
    working = common.working_set()
    metadata = {
        int(row.rank): SimpleNamespace(
            massT=int(row.massT),
            rank=int(row.rank),
            vehicle=str(row.vehicle),
            distanceKm=float(row.distanceKm),
            demandPath=str(row.demandPath),
        )
        for row in working.loc[
            working["massT"].eq(mass)
        ].itertuples(index=False)
    }
    mixed = common.load_mixed_module()
    WORKER_CONTEXT.update(
        {
            "mass": mass,
            "ranks": ranks,
            "metadata": metadata,
            "mixed": mixed,
            "profiles": mixed.build_profiles(),
            "working": working,
            "blockSeconds": block_seconds,
            "timeLimit": time_limit,
            "mipGap": mip_gap,
            "lifeConfig": SystemLifeObjectiveConfig(
                hydrogen_price_cny_per_kg=hydrogen_price,
                eol_soh_loss=eol_loss,
                include_hydrogen=True,
                fc_price_cny_per_kw=fc_price,
                battery_price_cny_per_kwh=battery_price,
                fc_degradation_scale=fc_aging_scale,
                battery_degradation_scale=battery_aging_scale,
            ),
            "revenue": revenue,
            "maintenance": maintenance,
            "chassisCost": chassis_cost,
            "experimentTag": experiment_tag,
            "objectiveStrategy": objective_strategy,
        }
    )


def _task_stem(
    mass: int,
    rank: int,
    candidate: tuple[int, int, int],
    block_seconds: float,
    time_limit: float,
    mip_gap: float,
    experiment_tag: str = "",
) -> str:
    stem = (
        f"m{mass}_r{rank}_{candidate[0]}+{candidate[1]}_"
        f"Np{candidate[2]}_B{block_seconds:g}_"
        f"TL{time_limit:g}_MG{mip_gap:g}_{MODEL_VERSION}"
    )
    if experiment_tag:
        stem += "_" + experiment_tag
    return stem


def _prepare_candidate(
    candidate: tuple[int, int, int],
) -> list[dict[str, Any]]:
    context = WORKER_CONTEXT
    mass = int(context["mass"])
    output = CACHE_ROOT / f"m{mass}"
    output.mkdir(parents=True, exist_ok=True)
    prepared = []
    for rank in context["ranks"]:
        stem = _task_stem(
            mass,
            rank,
            candidate,
            context["blockSeconds"],
            context["timeLimit"],
            context["mipGap"],
            str(context.get("experimentTag", "")),
        )
        metrics_path = output / f"{stem}_METRICS.json"
        if metrics_path.is_file():
            prepared.append(
                json.loads(metrics_path.read_text(encoding="utf-8"))
            )
            continue
        task_path = output / f"{stem}_TASK.json"
        if task_path.is_file():
            task = json.loads(
                task_path.read_text(encoding="utf-8")
            )
            model_path = Path(task.get("modelPath", ""))
            result_path = Path(task.get("resultPath", ""))
            if model_path.is_file() and (
                result_path.is_file()
                or model_path.stat().st_size > 0
            ):
                prepared.append(task)
                continue
        metadata = context["metadata"][rank]
        stack_types = [60.0] * candidate[0] + [
            150.0
        ] * candidate[1]
        model, demand = context["mixed"].build_model(
            "raw_wgs84",
            Path(metadata.demandPath),
            stack_types,
            context["profiles"],
            battery_np=candidate[2],
            objective="hydrogen",
            requested_block_seconds=context["blockSeconds"],
            soc_initial=SOC_INITIAL,
            soc_terminal=SOC_TERMINAL,
        )
        model = common.v5_capacity.apply_strict_stack_bounds(
            model, context["profiles"]
        )
        model = add_system_life_objective(
            model,
            context["profiles"],
            context["lifeConfig"],
        )
        strategy = str(
            context.get("objectiveStrategy", "system_worst")
        )
        if strategy == "sum_components":
            model = set_component_sum_objective(
                model, context["lifeConfig"]
            )
        elif strategy == "h2_only":
            adjusted = np.asarray(model["c"], dtype=float).copy()
            adjusted[
                int(model["systemLifeObjective"]["systemLossIndex"])
            ] = 0.0
            model = dict(model)
            model["c"] = adjusted
            model["objective"] = "h2_only"
            model["systemLifeObjective"] = {
                **model["systemLifeObjective"],
                "objectiveMode": "h2_only",
                "equation": "hydrogenCNY",
            }
        elif strategy != "system_worst":
            raise ValueError(
                f"Unknown objective strategy: {strategy}"
            )
        model["solverTimeLimitSeconds"] = float(
            context["timeLimit"]
        )
        model["solverThreads"] = float(_P.solver.upper.threads_per_process)
        model["solverMipGap"] = float(context["mipGap"])
        model_path = output / f"{stem}_MODEL.mat"
        result_path = output / f"{stem}_RESULT.mat"
        savemat(model_path, model, do_compression=True)
        life_spec = model["systemLifeObjective"]
        old_metrics_candidates = sorted(
            (CACHE_ROOT / f"m{mass}").glob(
                f"m{mass}_r{rank}_{candidate[0]}+{candidate[1]}_"
                f"Np{candidate[2]}_B{context['blockSeconds']:g}_"
                "TL*_METRICS.json"
            ),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        old_metrics_path = (
            old_metrics_candidates[0]
            if old_metrics_candidates
            else Path("")
        )
        start_path = ""
        if (
            _P.solver.warm_start.enabled
            and project_hydrogen_trace is not None
            and save_warm_start is not None
            and old_metrics_path.is_file()
        ):
            old_metrics = json.loads(
                old_metrics_path.read_text(encoding="utf-8")
            )
            old_result_path = Path(old_metrics.get("resultPath", ""))
            if old_metrics.get("feasible") and old_result_path.is_file():
                old_result = {
                    key: value
                    for key, value in loadmat(old_result_path).items()
                    if not key.startswith("__")
                }
                projection = project_hydrogen_trace(
                    model,
                    context["profiles"],
                    context["mixed"],
                    old_result,
                )
                maximum_violation = max(
                    projection["maximumEqualityResidual"],
                    projection["maximumInequalityViolation"],
                    projection["maximumLowerBoundViolation"],
                    projection["maximumUpperBoundViolation"],
                )
                if maximum_violation <= _P.solver.warm_start.maximum_violation:
                    start_file = output / f"{stem}_START.mat"
                    save_warm_start(projection, start_file)
                    start_path = str(start_file)
        task = {
            "taskId": stem,
            "massT": mass,
            "scenarioRank": rank,
            "vehicle": str(metadata.vehicle),
            "configuration": f"{candidate[0]}+{candidate[1]}",
            "n60": candidate[0],
            "n150": candidate[1],
            "batteryNp": candidate[2],
            "batteryEnergyKWh": CELLS_PER_STRING * candidate[2] * CELL_ENERGY_KWH,
            "blockSeconds": float(context["blockSeconds"]),
            "blocks": len(demand),
            "strictStackBoundsApplied": True,
            "modelConstraintVersion": MODEL_VERSION,
            "stackOperatingEnvelope": model[
                "stackOperatingEnvelope"
            ],
            "modelPath": str(model_path),
            "modelSha256": common.sha256_file(model_path),
            "resultPath": str(result_path),
            "metricsPath": str(metrics_path),
            "startPath": start_path,
            "mipGap": float(context["mipGap"]),
            "timeLimit": float(context["timeLimit"]),
            "randomSeed": 0,
            "experimentTag": str(
                context.get("experimentTag", "")
            ),
            "lowerObjectiveMode": (
                "h2_system_life"
                if strategy == "system_worst"
                else strategy
            ),
            "objectiveStrategy": strategy,
            "systemReplacementCostCNY": float(
                life_spec["systemReplacementCostCNY"]
            ),
            "sohScale": float(life_spec["sohScale"]),
            "initialMinimumSOH": float(
                life_spec["initialMinimumSOH"]
            ),
            "initialFCSOH": np.asarray(
                life_spec["initialFCSOH"], dtype=float
            ).ravel().tolist(),
            "initialBatterySOH": float(
                life_spec["initial_battery_soh"]
            ),
            "systemLossIndex": int(
                life_spec["systemLossIndex"]
            ),
            "batteryLossStart": int(
                life_spec["batteryLossStart"]
            ),
            "stackLossStart": int(
                life_spec["stackLossStart"]
            ),
            "stackLossCount": int(
                life_spec["stackLossCount"]
            ),
            "hydrogenPriceCNYPerKg": float(
                context["lifeConfig"].hydrogen_price_cny_per_kg
            ),
            "eolSohLoss": float(
                context["lifeConfig"].eol_soh_loss
            ),
            "fuelCellPriceCNYPerKW": float(
                context["lifeConfig"].fc_price_cny_per_kw
            ),
            "batteryPriceCNYPerKWh": float(
                context["lifeConfig"].battery_price_cny_per_kwh
            ),
            "fcAgingScale": float(
                context["lifeConfig"].fc_degradation_scale
            ),
            "batteryAgingScale": float(
                context["lifeConfig"].battery_degradation_scale
            ),
            "revenueCNYPerKm": float(context["revenue"]),
            "maintenanceCNYPerKm": float(
                context["maintenance"]
            ),
            "chassisCostCNY": float(context["chassisCost"]),
        }
        sidecar = output / f"{stem}_TASK.json"
        sidecar.write_text(
            json.dumps(task, ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )
        prepared.append(task)
    return prepared


def prepare_candidates(
    candidates: list[tuple[int, int, int]],
    mass: int,
    ranks: list[int],
    block_seconds: float,
    time_limit: float,
    mip_gap: float,
    hydrogen_price: float,
    eol_loss: float,
    workers: int,
    fc_price: float = FC_PRICE_DEFAULT,
    battery_price: float = BATTERY_PRICE_DEFAULT,
    revenue: float = REVENUE_DEFAULT,
    maintenance: float = MAINTENANCE_DEFAULT,
    chassis_cost: float = CHASSIS_COST_DEFAULT,
    fc_aging_scale: float = 1.0,
    battery_aging_scale: float = 1.0,
    experiment_tag: str = "",
    objective_strategy: str = "system_worst",
) -> list[dict[str, Any]]:
    records = []
    with ProcessPoolExecutor(
        max_workers=min(workers, len(candidates)),
        initializer=_init_worker,
        initargs=(
            mass,
            ranks,
            block_seconds,
            time_limit,
            mip_gap,
            hydrogen_price,
            eol_loss,
            fc_price,
            battery_price,
            revenue,
            maintenance,
            chassis_cost,
            fc_aging_scale,
            battery_aging_scale,
            experiment_tag,
            objective_strategy,
        ),
    ) as executor:
        futures = {
            executor.submit(_prepare_candidate, candidate): candidate
            for candidate in candidates
        }
        for future in as_completed(futures):
            records.extend(future.result())
    return records


def _solve_batch(
    payload: tuple[list[dict[str, Any]], str, int]
) -> int:
    tasks, output, threads_per_process = payload
    pending = [
        task
        for task in tasks
        if not Path(task["resultPath"]).is_file()
    ]
    if not pending:
        return 0
    raw_dir = common.run_cplex_batch(
        pending,
        Path(output),
        threads_per_process,
        float(pending[0]["timeLimit"]),
        False,
    )
    for task in pending:
        produced = raw_dir / f"{task['taskId']}_RESULT.mat"
        target = Path(task["resultPath"])
        if produced.is_file() and not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            produced.replace(target)
    return len(pending)


def solve_pending_tasks(
    records: list[dict[str, Any]],
    mass: int,
    workers: int = 4,
    threads_per_process: int = 8,
) -> None:
    tasks = [
        record
        for record in records
        if "systemLossIndex" in record
    ]
    pending = [
        task
        for task in tasks
        if not Path(task["resultPath"]).is_file()
    ]
    if not pending:
        return
    run_tag = uuid.uuid4().hex[:12]
    chunk_size = max(
        1,
        int(os.environ.get(
            "FCHEV_TASK_CHUNK_SIZE",
            str(_P.solver.upper.chunk_size),
        )),
    )
    payloads = [
        (
            pending[index : index + chunk_size],
            str(
                RESULT_ROOT
                / "batches"
                / f"m{mass}"
                / f"{run_tag}_batch_{batch_index:03d}"
            ),
            threads_per_process,
        )
        for batch_index, index in enumerate(
            range(0, len(pending), chunk_size)
        )
    ]
    completed = 0
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(_solve_batch, payload): len(payload[0])
            for payload in payloads
        }
        for future in as_completed(futures):
            completed += future.result()
            print(
                f"m{mass} solved {completed}/{len(pending)} "
                f"pending tasks",
                flush=True,
            )


def _finalize_task(task: dict[str, Any]) -> dict[str, Any]:
    mixed = WORKER_CONTEXT["mixed"]
    result = {
        key: value
        for key, value in loadmat(task["resultPath"]).items()
        if not key.startswith("__")
    }
    x = np.asarray(result.get("x", []), dtype=float).ravel()
    status = float(
        np.asarray(result.get("cplexStatus", np.nan)).ravel()[0]
    )
    feasible = bool(x.size and status in {101, 102, 107})
    required_keys = (
        "taskId",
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
        "modelConstraintVersion",
        "modelPath",
        "modelSha256",
        "resultPath",
        "lowerObjectiveMode",
        "systemReplacementCostCNY",
        "hydrogenPriceCNYPerKg",
        "eolSohLoss",
    )
    payload = {key: task[key] for key in required_keys}
    payload.update(
        {
            "fuelCellPriceCNYPerKW": float(
                task.get("fuelCellPriceCNYPerKW", FC_PRICE_DEFAULT)
            ),
            "batteryPriceCNYPerKWh": float(
                task.get("batteryPriceCNYPerKWh", BATTERY_PRICE_DEFAULT)
            ),
            "fcAgingScale": float(
                task.get("fcAgingScale", 1.0)
            ),
            "batteryAgingScale": float(
                task.get("batteryAgingScale", 1.0)
            ),
            "revenueCNYPerKm": float(
                task.get("revenueCNYPerKm", REVENUE_DEFAULT)
            ),
            "maintenanceCNYPerKm": float(
                task.get("maintenanceCNYPerKm", MAINTENANCE_DEFAULT)
            ),
            "chassisCostCNY": float(
                task.get("chassisCostCNY", CHASSIS_COST_DEFAULT)
            ),
        }
    )
    payload["sohScale"] = float(task.get("sohScale", 1.0))
    payload.update(
        {
            "cplexStatus": status,
            "cplexStatusString": str(
                np.asarray(
                    result.get("cplexStatusString", "")
                ).ravel()[0]
                if np.asarray(
                    result.get("cplexStatusString", "")
                ).size
                else ""
            ),
            "solverWallSeconds": float(
                np.asarray(result.get("wall", np.nan)).ravel()[0]
            ),
            "bestObjectiveBound": float(
                np.asarray(result.get("bestObjVal", np.nan)).ravel()[0]
            ),
            "mipRelativeGap": float(
                np.asarray(
                    result.get("mipRelativeGap", np.nan)
                ).ravel()[0]
            ),
            "feasible": feasible,
            "resultSha256": common.sha256_file(
                Path(task["resultPath"])
            ),
        }
    )
    if not feasible:
        payload["economicValueCNY"] = -1e15
        payload["systemDSOH"] = float("nan")
    else:
        n_blocks = int(task["blocks"])
        scale = float(task.get("sohScale", 1.0))
        battery_loss = float(
            x[
                task["batteryLossStart"] :
                task["batteryLossStart"] + n_blocks
            ].sum()
        ) / scale
        stack_losses = np.asarray(
            [
                x[index] / scale
                for index in range(
                    task["stackLossStart"],
                    task["stackLossStart"]
                    + task["stackLossCount"],
                )
            ],
            dtype=float,
        )
        system_loss = float(
            x[task["systemLossIndex"]]
        ) / scale
        initial_fc = np.asarray(
            task["initialFCSOH"], dtype=float
        ).ravel()
        battery_relative_loss = (
            battery_loss
            + task["initialMinimumSOH"]
            - task["initialBatterySOH"]
        )
        stack_relative_loss = (
            stack_losses
            + task["initialMinimumSOH"]
            - initial_fc
        )
        payload.update(
            {
                "lowerObjectiveCNY": float(
                    np.asarray(result["fval"]).ravel()[0]
                ),
                "systemDSOH": system_loss,
                "batteryDSOH": battery_loss,
                "stackDSOH": stack_losses.tolist(),
                "stackDSOHMaximum": float(stack_losses.max()),
                "initialMinimumSOH": float(
                    task["initialMinimumSOH"]
                ),
                "initialFCSOH": initial_fc.tolist(),
                "initialBatterySOH": float(
                    task["initialBatterySOH"]
                ),
                "terminalMinimumSOH": float(
                    task["initialMinimumSOH"] - system_loss
                ),
                "systemClosureError": float(
                    abs(
                        system_loss
                        - max(
                            battery_relative_loss,
                            float(stack_relative_loss.max()),
                        )
                    )
                ),
            }
        )
        model = loadmat(task["modelPath"])
        model["stackTypesKW"] = np.asarray(
            model["stackTypesKW"], dtype=float
        ).ravel()
        for key in (
            "demandBusKW",
            "blockSeconds",
            "initialFcGrossKW",
            "terminalFcGrossKW",
        ):
            model[key] = np.asarray(model[key]).ravel()
        model["nBlocks"] = int(
            np.asarray(model["nBlocks"]).ravel()[0]
        )
        model["batteryNp"] = int(
            np.asarray(model["batteryNp"]).ravel()[0]
        )
        model["offsets"] = {
            "stackVariableOffsets": common._flat_numeric(
                model["offsets"]["stackVariableOffsets"], int
            ),
            "batteryP": int(
                common._flat_numeric(
                    model["offsets"]["batteryP"], int
                )[0]
            ),
            "brake": int(
                common._flat_numeric(
                    model["offsets"]["brake"], int
                )[0]
            ),
            "soc": int(
                common._flat_numeric(
                    model["offsets"]["soc"], int
                )[0]
            ),
            "variableCount": int(
                common._flat_numeric(
                    model["offsets"]["variableCount"], int
                )[0]
            ),
        }
        model["stackProfiles"] = {
            str(float(stack_type)): {
                "powerNodesKW": WORKER_CONTEXT["profiles"][
                    float(stack_type)
                ].power_nodes_kw,
                "busNodesKW": WORKER_CONTEXT["profiles"][
                    float(stack_type)
                ].bus_nodes_kw,
                "h2NodesGPS": WORKER_CONTEXT["profiles"][
                    float(stack_type)
                ].h2_nodes_gps,
                "rampKWPerS": WORKER_CONTEXT["profiles"][
                    float(stack_type)
                ].ramp_kw_per_s,
            }
            for stack_type in model["stackTypesKW"]
        }
        trace, extraction = mixed.extract_solution(model, result)
        payload.update(extraction)
        active_minima = []
        active_maxima = []
        off_violations = 0
        for stack_index, _stack_type in enumerate(
            model["stackTypesKW"]
        ):
            gross = trace[
                f"stack{stack_index}_grossPowerKW"
            ].to_numpy(dtype=float)
            on = trace[
                f"stack{stack_index}_on"
            ].to_numpy(dtype=float)
            active = on >= 0.5
            if active.any():
                active_minima.append(float(gross[active].min()))
                active_maxima.append(float(gross[active].max()))
            off_violations += int((gross[~active] > 1e-7).sum())
        payload["minimumActiveStackPowersKW"] = active_minima
        payload["maximumActiveStackPowersKW"] = active_maxima
        payload["powerOnWhileOffFrames"] = off_violations
        metadata = WORKER_CONTEXT["metadata"][
            int(task["scenarioRank"])
        ]
        physical = common.v5_capacity.degradation_metrics(
            trace,
            model,
            metadata,
            int(task["n60"]),
            int(task["n150"]),
        )
        hydrogen_kg = float(extraction["hydrogenKg"])
        payload["hydrogenCostCNY"] = (
            task["hydrogenPriceCNYPerKg"] * hydrogen_kg
        )
        mode = str(
            task.get("objectiveStrategy", "system_worst")
        )
        if mode == "h2_only":
            degradation_cost = 0.0
        elif mode == "sum_components":
            stack_types = np.asarray(
                [60.0] * int(task["n60"])
                + [150.0] * int(task["n150"]),
                dtype=float,
            )
            fc_component_cost = float(
                np.sum(
                    stack_types
                    * task["fuelCellPriceCNYPerKW"]
                    * stack_losses
                )
            )
            battery_component_cost = float(
                task["batteryEnergyKWh"]
                * task["batteryPriceCNYPerKWh"]
                * battery_loss
            )
            degradation_cost = (
                fc_component_cost + battery_component_cost
            )
        else:
            degradation_cost = (
                task["systemReplacementCostCNY"]
                * system_loss
            )
        payload["degradationCostCNY"] = degradation_cost
        payload["objectiveClosureErrorCNY"] = float(
            abs(
                payload["hydrogenCostCNY"]
                + payload["degradationCostCNY"]
                - payload["lowerObjectiveCNY"]
            )
        )
        payload.update(physical)
        fc_scale = float(task.get("fcAgingScale", 1.0))
        battery_scale = float(
            task.get("batteryAgingScale", 1.0)
        )
        battery_rate = float(
            payload["batteryDSOHPerKm"]
        ) * battery_scale
        fc_rates = np.asarray(
            payload["fcStackDSOHPerKm"], dtype=float
        ) * fc_scale
        fc_rate = float(fc_rates.max())
        battery_life = EOL_SOH_LOSS / max(battery_rate, 1e-15)
        fc_life = EOL_SOH_LOSS / max(fc_rate, 1e-15)
        service = min(battery_life, fc_life)
        capital = (
            float(task.get("chassisCostCNY", CHASSIS_COST_DEFAULT))
            + (
                int(task["n60"]) * 60.0
                + int(task["n150"]) * 150.0
            )
            * float(
                task.get("fuelCellPriceCNYPerKW", FC_PRICE_DEFAULT)
            )
            + float(task["batteryEnergyKWh"])
            * float(task.get("batteryPriceCNYPerKWh", BATTERY_PRICE_DEFAULT))
        )
        hydrogen_rate = float(payload["hydrogenKgPerKm"])
        economic = (
            (
                float(task.get("revenueCNYPerKm", REVENUE_DEFAULT))
                - float(task.get("maintenanceCNYPerKm", MAINTENANCE_DEFAULT))
            )
            * service
            - float(task["hydrogenPriceCNYPerKg"])
            * hydrogen_rate
            * service
            - capital
        )
        payload.update(
            {
                "batteryDSOHPerKm": battery_rate,
                "fcStackDSOHPerKm": fc_rates.tolist(),
                "fcWorstDSOHPerKm": fc_rate,
                "serviceDistanceKm": service,
                "serviceLifeLimiter": (
                    "BATTERY"
                    if battery_life <= fc_life
                    else "FC_STACK"
                ),
                "capitalCostCNY": capital,
                "economicValueCNY": economic,
            }
        )
        # The common extractor labels fval/1000 as a hydrogen proxy.
        # That convention is invalid when fval is monetary.
        payload["objectiveHydrogenProxyKg"] = np.nan
    metrics_path = Path(task["metricsPath"])
    staging = metrics_path.with_suffix(".json.tmp")
    staging.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str)
        + "\n",
        encoding="utf-8",
    )
    staging.replace(metrics_path)
    return payload


def finalize_candidates(
    records: list[dict[str, Any]],
    mass: int,
    ranks: list[int],
) -> list[dict[str, Any]]:
    completed = [
        record
        for record in records
        if "systemLossIndex" not in record
    ]
    tasks = [
        record
        for record in records
        if "systemLossIndex" in record
    ]
    if tasks:
        with ProcessPoolExecutor(
            max_workers=min(
                8, len(tasks), os.cpu_count() or 1
            ),
            initializer=_init_worker,
            initargs=(
                mass,
                ranks,
                tasks[0]["blockSeconds"],
                tasks[0]["timeLimit"],
                tasks[0]["mipGap"],
                tasks[0]["hydrogenPriceCNYPerKg"],
                tasks[0]["eolSohLoss"],
                tasks[0].get("fuelCellPriceCNYPerKW", FC_PRICE_DEFAULT),
                tasks[0].get("batteryPriceCNYPerKWh", BATTERY_PRICE_DEFAULT),
                tasks[0].get("revenueCNYPerKm", REVENUE_DEFAULT),
                tasks[0].get("maintenanceCNYPerKm", MAINTENANCE_DEFAULT),
                tasks[0].get("chassisCostCNY", CHASSIS_COST_DEFAULT),
                tasks[0].get("fcAgingScale", 1.0),
                tasks[0].get("batteryAgingScale", 1.0),
                tasks[0].get("experimentTag", ""),
                tasks[0].get(
                    "objectiveStrategy", "system_worst"
                ),
            ),
        ) as executor:
            completed.extend(
                executor.map(_finalize_task, tasks)
            )
    return completed


def aggregate_records(
    records: list[dict[str, Any]],
    mass: int,
    ranks: list[int],
    working: pd.DataFrame,
) -> list[dict[str, Any]]:
    groups: dict[tuple[int, int, int], list[dict[str, Any]]] = {}
    for record in records:
        if "scenarioRank" not in record:
            continue
        key = (
            int(record["n60"]),
            int(record["n150"]),
            int(record["batteryNp"]),
        )
        groups.setdefault(key, []).append(record)
    results = []
    for candidate, rows in groups.items():
        expected = set(int(rank) for rank in ranks)
        observed = {int(row["scenarioRank"]) for row in rows}
        solver_feasible = bool(
            rows
            and all(row.get("feasible", False) for row in rows)
            and observed == expected
            and len(rows) == len(expected)
        )
        physical_audit = bool(
            solver_feasible
            and all(
                float(row.get("maximumBalanceResidualKW", np.inf))
                <= 1e-6
                and float(row.get("maximumSocError", np.inf))
                <= 1e-8
                and int(row.get("powerOnWhileOffFrames", 1)) == 0
                for row in rows
            )
        )
        base = {
            "massT": mass,
            "configuration": f"{candidate[0]}+{candidate[1]}",
            "n60": candidate[0],
            "n150": candidate[1],
            "batteryNp": candidate[2],
            "scenarioRanks": ";".join(
                str(rank) for rank in ranks
            ),
            "scenarioCount": len(ranks),
            "solverFeasible": solver_feasible,
            "physicalAuditPassed": physical_audit,
            "allScenariosFeasible": (
                solver_feasible and physical_audit
            ),
            "allLowerStatusOptimal": bool(
                rows
                and all(
                    float(row.get("cplexStatus", -1)) == 101
                    for row in rows
                )
            ),
            "maximumLowerMipRelativeGap": float(
                max(
                    [
                        float(row.get("mipRelativeGap", np.nan))
                        for row in rows
                        if np.isfinite(
                            float(row.get("mipRelativeGap", np.nan))
                        )
                    ]
                    or [np.nan]
                )
            ),
            "solverWallSecondsSum": float(
                sum(
                    float(row.get("solverWallSeconds", 0.0))
                    for row in rows
                )
            ),
        }
        if not base["allScenariosFeasible"]:
            results.append(
                {**base, "economicValueCNY": -1e15}
            )
            continue
        lookup = working.set_index(["massT", "rank"])
        ordered = sorted(
            rows, key=lambda row: int(row["scenarioRank"])
        )
        weights = np.asarray(
            [
                float(
                    lookup.loc[
                        (mass, int(row["scenarioRank"])),
                        "weight",
                    ]
                )
                for row in ordered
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
                for row in ordered
            ],
            dtype=float,
        )
        distance_weights = weights * distances
        distance_weights /= distance_weights.sum()
        h2_rate = float(
            np.dot(
                distance_weights,
                [row["hydrogenKgPerKm"] for row in ordered],
            )
        )
        battery_rate = float(
            np.dot(
                distance_weights,
                [row["batteryDSOHPerKm"] for row in ordered],
            )
        )
        stack_matrix = np.asarray(
            [row["fcStackDSOHPerKm"] for row in ordered],
            dtype=float,
        )
        if stack_matrix.ndim != 2:
            raise ValueError(
                "Every scenario must contain the same per-stack rates"
            )
        fc_stack_rates = distance_weights @ stack_matrix
        fc_rate = float(fc_stack_rates.max())
        battery_life = EOL_SOH_LOSS / max(battery_rate, 1e-15)
        fc_life = EOL_SOH_LOSS / max(fc_rate, 1e-15)
        service = min(battery_life, fc_life)
        capital = float(ordered[0]["capitalCostCNY"])
        revenue = float(
            ordered[0].get("revenueCNYPerKm", REVENUE_DEFAULT)
        )
        maintenance = float(
            ordered[0].get("maintenanceCNYPerKm", MAINTENANCE_DEFAULT)
        )
        hydrogen_price = float(
            ordered[0].get("hydrogenPriceCNYPerKg", HYDROGEN_PRICE_DEFAULT)
        )
        economic = (
            (revenue - maintenance) * service
            - hydrogen_price * h2_rate * service
            - capital
        )
        results.append(
            {
                **base,
                "batteryEnergyKWh": float(
                    ordered[0]["batteryEnergyKWh"]
                ),
                "hydrogenKgPerKm": h2_rate,
                "batteryDSOHPerKm": battery_rate,
                "fcStackDSOHPerKm": fc_stack_rates.tolist(),
                "fcWorstDSOHPerKm": fc_rate,
                "serviceDistanceKm": service,
                "serviceLifeLimiter": (
                    "BATTERY"
                    if battery_life <= fc_life
                    else "FC_STACK"
                ),
                "capitalCostCNY": capital,
                "economicValueCNY": economic,
                "maximumBalanceResidualKW": float(
                    max(
                        row["maximumBalanceResidualKW"]
                        for row in ordered
                    )
                ),
                "maximumSocError": float(
                    max(
                        row["maximumSocError"]
                        for row in ordered
                    )
                ),
                "distanceWeighting": (
                    "q_s*d_s/sum(q*d)"
                ),
            }
        )
    return results


def evaluate_candidates(
    candidates: list[tuple[int, int, int]],
    mass: int,
    ranks: list[int],
    block_seconds: float,
    time_limit: float,
    mip_gap: float,
    hydrogen_price: float,
    eol_loss: float,
    build_workers: int = 8,
    matlab_workers: int = 4,
    threads_per_process: int = 8,
    fc_price: float = FC_PRICE_DEFAULT,
    battery_price: float = BATTERY_PRICE_DEFAULT,
    revenue: float = REVENUE_DEFAULT,
    maintenance: float = MAINTENANCE_DEFAULT,
    chassis_cost: float = CHASSIS_COST_DEFAULT,
    fc_aging_scale: float = 1.0,
    battery_aging_scale: float = 1.0,
    experiment_tag: str = "",
    objective_strategy: str = "system_worst",
) -> list[dict[str, Any]]:
    records = prepare_candidates(
        candidates,
        mass,
        ranks,
        block_seconds,
        time_limit,
        mip_gap,
        hydrogen_price,
        eol_loss,
        build_workers,
        fc_price,
        battery_price,
        revenue,
        maintenance,
        chassis_cost,
        fc_aging_scale,
        battery_aging_scale,
        experiment_tag,
        objective_strategy,
    )
    solve_pending_tasks(
        records, mass, matlab_workers, threads_per_process
    )
    completed = finalize_candidates(records, mass, ranks)
    return aggregate_records(
        completed, mass, ranks, common.working_set()
    )


def decode_positions(
    positions: np.ndarray,
    candidates: np.ndarray,
) -> np.ndarray:
    distance = (
        (positions[:, None, 0] - candidates[None, :, 0]) ** 2
        + (positions[:, None, 1] - candidates[None, :, 1]) ** 2
        + (
            (positions[:, None, 2] - candidates[None, :, 2])
            / float(_P.battery.np.step)
        )
        ** 2
    )
    return np.argmin(distance, axis=1)


def pso_capacity(
    mass: int,
    ranks: list[int],
    block_seconds: float,
    time_limit: float,
    mip_gap: float,
    particles: int,
    iterations: int,
    restarts: int,
    seed: int,
    hydrogen_price: float,
    eol_loss: float,
    threads_per_process: int = 8,
    build_workers: int = 8,
    matlab_workers: int = 4,
    fc_price: float = FC_PRICE_DEFAULT,
    battery_price: float = BATTERY_PRICE_DEFAULT,
    revenue: float = REVENUE_DEFAULT,
    maintenance: float = MAINTENANCE_DEFAULT,
    chassis_cost: float = CHASSIS_COST_DEFAULT,
    fc_aging_scale: float = 1.0,
    battery_aging_scale: float = 1.0,
    experiment_tag: str = "",
    initial_candidate: tuple[int, int, int] | None = None,
) -> dict[str, Any]:
    candidates_frame = domain(mass)
    candidates = [
        tuple(int(value) for value in row)
        for row in candidates_frame.itertuples(index=False, name=None)
    ]
    candidate_array = np.asarray(candidates, dtype=float)
    cache: dict[tuple[int, int, int], dict[str, Any]] = {}
    rng = np.random.default_rng(seed)
    lower = np.asarray(_P.solver.upper.pso_position_lower, dtype=float)
    upper = np.asarray(_P.solver.upper.pso_position_upper, dtype=float)
    span = upper - lower
    restart_results = []

    for restart in range(restarts):
        position = lower + span * rng.random((particles, 3))
        if restart == 0 and initial_candidate is not None:
            local_count = max(1, particles // 2)
            center = np.asarray(initial_candidate, dtype=float)
            position[:local_count, 0] = np.clip(
                center[0]
                + rng.normal(0.0, _P.solver.upper.pso_restart_sigma[0], local_count),
                lower[0],
                upper[0],
            )
            position[:local_count, 1] = np.clip(
                center[1]
                + rng.normal(0.0, _P.solver.upper.pso_restart_sigma[1], local_count),
                lower[1],
                upper[1],
            )
            position[:local_count, 2] = np.clip(
                center[2]
                + rng.normal(0.0, _P.solver.upper.pso_restart_sigma[2], local_count),
                lower[2],
                upper[2],
            )
            position[0] = center
        velocity = np.zeros_like(position)
        personal = position.copy()
        personal_score = np.full(particles, -np.inf)
        best_position = position[0].copy()
        best_score = -np.inf
        history = []
        for iteration in range(iterations):
            indices = decode_positions(position, candidate_array)
            requested = {
                candidates[int(index)] for index in indices
            }
            missing = [
                candidate
                for candidate in requested
                if candidate not in cache
            ]
            if missing:
                generated = evaluate_candidates(
                    missing,
                    mass,
                    ranks,
                    block_seconds,
                    time_limit,
                    mip_gap,
                    hydrogen_price,
                    eol_loss,
                    build_workers=build_workers,
                    matlab_workers=matlab_workers,
                    threads_per_process=threads_per_process,
                    fc_price=fc_price,
                    battery_price=battery_price,
                    revenue=revenue,
                    maintenance=maintenance,
                    chassis_cost=chassis_cost,
                    fc_aging_scale=fc_aging_scale,
                    battery_aging_scale=battery_aging_scale,
                    experiment_tag=experiment_tag,
                )
                for item in generated:
                    cache[
                        (
                            int(item["n60"]),
                            int(item["n150"]),
                            int(item["batteryNp"]),
                        )
                    ] = item
            scores = np.asarray(
                [
                    cache[candidates[int(index)]][
                        "economicValueCNY"
                    ]
                    for index in indices
                ],
                dtype=float,
            )
            improve = scores > personal_score
            personal[improve] = position[improve]
            personal_score[improve] = scores[improve]
            winner = int(np.argmax(personal_score))
            if personal_score[winner] > best_score:
                best_score = float(personal_score[winner])
                best_position = personal[winner].copy()
            history.append(
                {
                    "iteration": iteration + 1,
                    "bestScore": best_score,
                    "bestCandidate": candidates[
                        int(
                            decode_positions(
                                best_position.reshape(1, 3),
                                candidate_array,
                            )[0]
                        )
                    ],
                    "uniqueEvaluated": len(cache),
                }
            )
            inertia_span = (
                _P.solver.upper.pso_inertia_start - _P.solver.upper.pso_inertia_end
            )
            weight = _P.solver.upper.pso_inertia_start - inertia_span * iteration / max(
                iterations - 1, 1
            )
            velocity = (
                weight * velocity
                + _P.solver.upper.pso_acceleration
                * rng.random(position.shape)
                * (personal - position)
                + _P.solver.upper.pso_acceleration
                * rng.random(position.shape)
                * (best_position - position)
            )
            velocity = np.clip(
                velocity,
                -_P.solver.upper.pso_velocity_fraction * span,
                _P.solver.upper.pso_velocity_fraction * span,
            )
            position = np.clip(position + velocity, lower, upper)
        best_index = int(
            decode_positions(
                best_position.reshape(1, 3), candidate_array
            )[0]
        )
        restart_results.append(
            {
                "restart": restart,
                "candidate": candidates[best_index],
                "bestScore": best_score,
                "history": history,
            }
        )
    best_restart = max(
        restart_results, key=lambda item: item["bestScore"]
    )
    return {
        "massT": mass,
        "scenarioRanks": ranks,
        "blockSeconds": block_seconds,
        "particles": particles,
        "iterations": iterations,
        "restarts": restarts,
        "seed": seed,
        "best": best_restart,
        "bestRecord": cache[best_restart["candidate"]],
        "uniqueCandidatesEvaluated": len(cache),
        "restartResults": restart_results,
        "cache": {
            "_".join(map(str, key)): value
            for key, value in cache.items()
        },
    }
