# -*- coding: utf-8 -*-
# =============================================================================
# Provenance
#   Source : D:\paper_data\FCHEV\Audit\Representative_Duty_20261201\
#            capacity_source\build_full_trip_miqp.py
#   Copied : 2026-12-06 (github_release_20261206)
#   Changes: all case constants and absolute paths at module top (root/results/
#            status dirs, 0227.mat, ST150VB curve, MATLAB/CPLEX paths, block
#            length, 168S topology, cell constants, current fit, SOC window,
#            solver time limit, stack PWL nodes / operating envelope, stack
#            configurations) are read from config/params.yaml via
#            config/load_params.py.  Solver threads and MIP gap are written
#            into the model struct consumed by solve_mixed_miqp_gap_native.m.
# =============================================================================
"""Full-trip mixed-stack MIQP model builder (lower level).

Builds the per-trip degradation-aware energy-management MIQP as sparse matrices,
saves them to MATLAB format, calls the native CPLEX solver through MATLAB, and
extracts the per-block dispatch trace and physical metrics.

Usage (lower level, requires MATLAB + CPLEX):
    python build_full_trip_miqp.py --configuration FC150x1 --battery-np 145 \
        --demand-path data/duty/...parquet [--warm-start-trace TRACE.parquet]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.io import loadmat
from scipy.sparse import coo_matrix

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_DIR = _REPO_ROOT / "config"
if str(_CONFIG_DIR) not in sys.path:
    sys.path.insert(0, str(_CONFIG_DIR))

from load_params import load_params  # noqa: E402

_P = load_params()


def _require_path(path, name: str) -> Path:
    """Parameterised external path; fail with an actionable message if unset."""
    if path is None:
        raise FileNotFoundError(
            f"{name} is not configured; set it in config/params.yaml"
        )
    return Path(path)


ROOT = _P.paths.work_dir
RESULT_DIR = _P.paths.lower_result_dir
STATUS_DIR = _P.paths.lower_status_dir
MIQP_DIR = _P.paths.lower_miqp_dir
PARAMETER_FILE = _P.paths.parameter_file_60kw
CURVE_150 = _P.paths.curve_150kw
MATLAB_EXE = _P.paths.matlab_exe
CPLEX_PATH = _P.paths.cplex_matlab
SOLVER_SCRIPT = _P.paths.solver_script

BLOCK_SECONDS = float(_P.solver.lower.block_seconds)
BATTERY_NS = int(_P.battery.cells_per_string)
BATTERY_NP = int(_P.battery.np.default)
CELL_CAPACITY_AH = float(_P.battery.cell_capacity_ah)
CELL_NOMINAL_V = float(_P.battery.cell_nominal_v)
ORIGIN_CURRENT_P10_A_PER_W = float(_P.battery.origin_current_p10_a_per_w)
ORIGIN_CURRENT_P01 = float(_P.battery.origin_current_p01)
ORIGIN_CURRENT_P00 = float(_P.battery.origin_current_p00)
CELL_CURRENT_MAX = float(_P.battery.cell_current_max_a)
CELL_POWER_MAX_W = float(_P.battery.cell_power_max_w)
SOC_MIN = float(_P.battery.soc_min)
SOC_MAX = float(_P.battery.soc_max)
SOC_INITIAL = float(_P.battery.soc_initial)
SOC_TERMINAL = float(_P.battery.soc_terminal)
SOLVER_TIME_LIMIT_SECONDS = float(_P.solver.lower.time_limit_s)
SOLVER_THREADS = int(_P.solver.lower.threads)
SOLVER_MIP_GAP = float(_P.solver.lower.mip_gap)
CACHE_IDENTITY_VERSION = str(_P.solver.lower.cache_identity_version)
RATING_KW = [float(v) for v in _P.stack.ratings_kw]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(payload: dict) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def scalar(payload: dict, key: str, default=np.nan) -> float:
    value = np.asarray(payload.get(key, default)).ravel()
    return float(value[0]) if value.size else float(default)


def bus_required_battery_power(
    demand_kw: float,
    fc_bus_kw: float,
    brake_equivalent_kw: float,
) -> float:
    """Return Pbat from FC + Pbat - brake = demand."""
    return demand_kw - fc_bus_kw + brake_equivalent_kw


def physical_bus_residual_kw(
    demand_kw: float,
    fc_bus_kw: float,
    battery_power_kw: float,
    brake_equivalent_kw: float,
) -> float:
    """Independent residual using battery-discharge-positive convention."""
    return (
        demand_kw
        - fc_bus_kw
        - battery_power_kw
        + brake_equivalent_kw
    )


def validate_terminal_fc_contract(
    trace: pd.DataFrame,
    expected_initial_gross_kw: list[float] | None = None,
    expected_terminal_gross_kw: list[float] | None = None,
) -> dict:
    stack_indices = sorted(
        {
            int(column.split("_")[0].removeprefix("stack"))
            for column in trace.columns
            if column.startswith("stack")
            and column.endswith("_grossPowerKW")
        }
    )
    if not stack_indices:
        raise ValueError("Trace has no per-stack gross-power columns")
    if expected_initial_gross_kw is None:
        expected_initial_gross_kw = [0.0] * len(stack_indices)
    if expected_terminal_gross_kw is None:
        expected_terminal_gross_kw = [0.0] * len(stack_indices)
    if len(expected_initial_gross_kw) != len(stack_indices):
        raise ValueError("Initial expected FC vector length mismatch")
    if len(expected_terminal_gross_kw) != len(stack_indices):
        raise ValueError("Terminal expected FC vector length mismatch")
    durations = trace["durationSeconds"].to_numpy(dtype=float)
    ramp_limit_kw_per_s = float(_P.stack.profiles["60"].ramp_kw_per_s)
    checks = {}
    for index, stack in enumerate(stack_indices):
        values = trace[f"stack{stack}_grossPowerKW"].to_numpy(
            dtype=float
        )
        transitions = np.abs(
            np.diff(
                np.r_[
                    expected_initial_gross_kw[index],
                    values,
                    expected_terminal_gross_kw[index],
                ]
            )
        )
        limits = np.r_[
            ramp_limit_kw_per_s * durations[0],
            ramp_limit_kw_per_s * durations[1:],
            ramp_limit_kw_per_s * durations[-1],
        ]
        checks[f"stack{stack}"] = {
            "initialMatches": bool(
                abs(values[0] - expected_initial_gross_kw[index])
                <= 1e-9
            ),
            "terminalMatches": bool(
                abs(values[-1] - expected_terminal_gross_kw[index])
                <= 1e-9
            ),
            "rampRespects18KWPerS": bool(
                np.all(transitions <= limits + 1e-6)
            ),
            "initialGrossKW": float(values[0]),
            "terminalGrossKW": float(values[-1]),
            "maximumRampViolationKW": float(
                np.max(transitions - limits)
            ),
        }
    return {
        "status": (
            "PASS"
            if all(
                item["initialMatches"]
                and item["terminalMatches"]
                and item["rampRespects18KWPerS"]
                for item in checks.values()
            )
            else "FAIL_BOUNDARY_OR_RAMP"
        ),
        "stacks": checks,
    }


@dataclass
class StackProfile:
    rated_kw: float
    power_nodes_kw: np.ndarray
    bus_nodes_kw: np.ndarray
    h2_nodes_gps: np.ndarray
    min_on_kw: float
    low_load_kw: float
    high_load_kw: float
    ramp_kw_per_s: float

    @property
    def segment_count(self) -> int:
        return len(self.power_nodes_kw) - 1


def build_profiles() -> dict[float, StackProfile]:
    p60 = loadmat(PARAMETER_FILE)
    gross60 = p60["P_fc"].ravel().astype(float)
    system_net60 = p60["P_fce"].ravel().astype(float)
    dcdc60 = p60["e_dcdc"].ravel().astype(float)
    hydrogen60 = p60["h2_consumption"].ravel().astype(float) / 60.0
    system_efficiency60 = np.divide(
        system_net60,
        gross60,
        out=np.zeros_like(gross60),
        where=gross60 > 0,
    )
    bus60 = system_net60 * dcdc60

    curve150 = pd.read_csv(CURVE_150, encoding="utf-8-sig")
    curve150 = curve150.loc[
        curve150["operating_region"].isin(["continuous", "peak"])
    ].sort_values("gross_stack_power_kw")
    rated_system_net60 = float(system_net60[-1])

    p60 = _P.stack.profiles["60"]
    p150 = _P.stack.profiles["150"]
    rated60 = float(RATING_KW[0])
    rated150 = float(RATING_KW[1])

    nodes60 = np.asarray(p60.power_nodes_kw, dtype=float)
    bus_nodes60 = np.interp(nodes60, gross60, bus60)
    h2_nodes60 = np.interp(nodes60, gross60, hydrogen60)

    nodes150 = np.asarray(p150.power_nodes_kw, dtype=float)
    load_fraction = nodes150 / rated150
    system_efficiency150 = np.interp(
        load_fraction * rated60, gross60, system_efficiency60
    )
    dcdc150 = np.interp(
        load_fraction * rated_system_net60,
        system_net60,
        dcdc60,
    )
    bus_nodes150 = nodes150 * system_efficiency150 * dcdc150
    h2_nodes150 = np.interp(
        nodes150,
        curve150["gross_stack_power_kw"],
        curve150["h2_net_bol_g_per_s"],
    )

    return {
        rated60: StackProfile(
            rated_kw=rated60,
            power_nodes_kw=nodes60,
            bus_nodes_kw=bus_nodes60,
            h2_nodes_gps=h2_nodes60,
            min_on_kw=float(p60.min_on_kw),
            low_load_kw=float(p60.low_load_kw),
            high_load_kw=float(p60.high_load_kw),
            ramp_kw_per_s=float(p60.ramp_kw_per_s),
        ),
        rated150: StackProfile(
            rated_kw=rated150,
            power_nodes_kw=nodes150,
            bus_nodes_kw=bus_nodes150,
            h2_nodes_gps=h2_nodes150,
            min_on_kw=float(p150.min_on_kw),
            low_load_kw=float(p150.low_load_kw),
            high_load_kw=float(p150.high_load_kw),
            ramp_kw_per_s=float(p150.ramp_kw_per_s),
        ),
    }


def aggregate_demand(
    demand_path: Path,
    block_seconds: float,
) -> tuple[pd.DataFrame, np.ndarray]:
    frame = pd.read_parquet(
        demand_path, columns=["timestamp", "demandPowerKW"]
    )
    frame["block"] = (
        np.arange(len(frame)) // int(block_seconds)
    )
    rows = []
    durations = []
    for _, group in frame.groupby("block", sort=True):
        duration = float(len(group))
        rows.append(
            {
                "block": int(group["block"].iloc[0]),
                "startTime": group["timestamp"].iloc[0],
                "endTime": group["timestamp"].iloc[-1]
                + pd.Timedelta(seconds=1),
                "durationSeconds": duration,
                "demandBusKW": float(group["demandPowerKW"].mean()),
            }
        )
        durations.append(duration)
    return pd.DataFrame(rows), np.asarray(durations, dtype=float)


class SparseBuilder:
    def __init__(self, nvars: int):
        self.nvars = nvars
        self.eq_rows: list[int] = []
        self.eq_cols: list[int] = []
        self.eq_data: list[float] = []
        self.eq_rhs: list[float] = []
        self.in_rows: list[int] = []
        self.in_cols: list[int] = []
        self.in_data: list[float] = []
        self.in_rhs: list[float] = []

    def add_equality(self, terms: dict[int, float], rhs: float) -> None:
        row = len(self.eq_rhs)
        self.eq_rhs.append(float(rhs))
        for col, value in terms.items():
            if value:
                self.eq_rows.append(row)
                self.eq_cols.append(col)
                self.eq_data.append(float(value))

    def add_inequality(self, terms: dict[int, float], rhs: float) -> None:
        row = len(self.in_rhs)
        self.in_rhs.append(float(rhs))
        for col, value in terms.items():
            if value:
                self.in_rows.append(row)
                self.in_cols.append(col)
                self.in_data.append(float(value))

    def build(self):
        aeq = coo_matrix(
            (self.eq_data, (self.eq_rows, self.eq_cols)),
            shape=(len(self.eq_rhs), self.nvars),
        ).tocsr()
        aineq = coo_matrix(
            (self.in_data, (self.in_rows, self.in_cols)),
            shape=(len(self.in_rhs), self.nvars),
        ).tocsr()
        return aeq, np.asarray(self.eq_rhs), aineq, np.asarray(self.in_rhs)


def build_model(
    branch: str,
    demand_path: Path,
    stack_types: list[float],
    profiles: dict[float, StackProfile],
    battery_np: int = BATTERY_NP,
    objective: str = "hydrogen",
    requested_block_seconds: float = BLOCK_SECONDS,
    soc_initial: float = SOC_INITIAL,
    soc_terminal: float = SOC_TERMINAL,
    initial_fc_gross_kw: list[float] | None = None,
    terminal_fc_gross_kw: list[float] | None = None,
) -> tuple[dict, pd.DataFrame]:
    if battery_np <= 0:
        raise ValueError("battery_np must be a positive integer")
    if objective not in {"hydrogen", "feasibility"}:
        raise ValueError(f"Unknown objective: {objective}")
    if requested_block_seconds <= 0:
        raise ValueError("requested_block_seconds must be positive")
    demand_frame, block_seconds = aggregate_demand(
        demand_path, requested_block_seconds
    )
    n_blocks = len(demand_frame)
    if initial_fc_gross_kw is None:
        initial_fc_gross_kw = [0.0] * len(stack_types)
    if terminal_fc_gross_kw is None:
        terminal_fc_gross_kw = [0.0] * len(stack_types)
    if len(initial_fc_gross_kw) != len(stack_types):
        raise ValueError("Initial FC gross vector length mismatch")
    if len(terminal_fc_gross_kw) != len(stack_types):
        raise ValueError("Terminal FC gross vector length mismatch")
    mcell = BATTERY_NS * battery_np
    pack_power_max_kw = (
        mcell * min(CELL_CURRENT_MAX * CELL_NOMINAL_V, CELL_POWER_MAX_W)
        / 1000.0
    )

    offsets = []
    offset = 0
    for stack_type in stack_types:
        profile = profiles[stack_type]
        offsets.append(offset)
        offset += n_blocks * (1 + profile.segment_count + profile.segment_count + 1)
    battery_p_offset = offset
    offset += n_blocks
    brake_offset = offset
    offset += n_blocks
    soc_offset = offset
    offset += n_blocks + 1
    nvars = offset
    builder = SparseBuilder(nvars)
    c = np.zeros(nvars)
    lb = np.full(nvars, -np.inf)
    ub = np.full(nvars, np.inf)
    integer_vars = []

    def idx_on(s, k):
        return offsets[s] + k * (2 * profiles[stack_types[s]].segment_count + 2)

    def idx_z(s, k, segment):
        profile = profiles[stack_types[s]]
        return idx_on(s, k) + 1 + segment

    def idx_lambda(s, k, node):
        profile = profiles[stack_types[s]]
        return idx_on(s, k) + 1 + profile.segment_count + node

    def gross_terms(s, k):
        profile = profiles[stack_types[s]]
        return {
            idx_lambda(s, k, node): profile.power_nodes_kw[node]
            for node in range(profile.segment_count + 1)
        }

    def bus_terms(s, k):
        profile = profiles[stack_types[s]]
        return {
            idx_lambda(s, k, node): profile.bus_nodes_kw[node]
            for node in range(profile.segment_count + 1)
        }

    for s, stack_type in enumerate(stack_types):
        profile = profiles[stack_type]
        for k in range(n_blocks):
            on_var = idx_on(s, k)
            lb[on_var] = 0
            ub[on_var] = 1
            integer_vars.append(on_var)
            for segment in range(profile.segment_count):
                variable = idx_z(s, k, segment)
                lb[variable] = 0
                ub[variable] = 1
                integer_vars.append(variable)
            for node in range(profile.segment_count + 1):
                variable = idx_lambda(s, k, node)
                lb[variable] = 0
                ub[variable] = 1

            terms = {on_var: -1.0}
            terms.update(
                {
                    idx_lambda(s, k, node): 1.0
                    for node in range(profile.segment_count + 1)
                }
            )
            builder.add_equality(terms, 0.0)
            builder.add_equality(
                {
                    on_var: -1.0,
                    **{
                        idx_z(s, k, segment): 1.0
                        for segment in range(profile.segment_count)
                    },
                },
                0.0,
            )
            for node in range(profile.segment_count + 1):
                terms = {idx_lambda(s, k, node): 1.0}
                if node > 0:
                    terms[idx_z(s, k, node - 1)] = -1.0
                if node < profile.segment_count:
                    terms[idx_z(s, k, node)] = -1.0
                builder.add_inequality(terms, 0.0)

            if k == 0:
                initial_fc = float(initial_fc_gross_kw[s])
                builder.add_equality(
                    gross_terms(s, k),
                    initial_fc,
                )
                initial_terms = gross_terms(s, k)
                builder.add_inequality(
                    initial_terms,
                    profile.ramp_kw_per_s * block_seconds[k]
                    + initial_fc,
                )
                builder.add_inequality(
                    {
                        col: -value
                        for col, value in initial_terms.items()
                    },
                    profile.ramp_kw_per_s * block_seconds[k]
                    - initial_fc,
                )
            else:
                current = gross_terms(s, k)
                previous = gross_terms(s, k - 1)
                builder.add_inequality(
                    {
                        **current,
                        **{col: -value for col, value in previous.items()},
                    },
                    profile.ramp_kw_per_s * block_seconds[k],
                )
                builder.add_inequality(
                    {
                        **{col: -value for col, value in current.items()},
                        **previous,
                    },
                    profile.ramp_kw_per_s * block_seconds[k],
                )

            if k == n_blocks - 1:
                builder.add_equality(
                    gross_terms(s, k),
                    float(terminal_fc_gross_kw[s]),
                )

            if objective == "hydrogen":
                for node, h2 in enumerate(profile.h2_nodes_gps):
                    c[idx_lambda(s, k, node)] += h2 * block_seconds[k]

    for k in range(n_blocks):
        battery_idx = battery_p_offset + k
        brake_idx = brake_offset + k
        lb[battery_idx] = -pack_power_max_kw
        ub[battery_idx] = pack_power_max_kw
        lb[brake_idx] = 0
        ub[brake_idx] = max(0.0, -float(demand_frame.at[k, "demandBusKW"]))
        terms = {battery_idx: 1.0, brake_idx: -1.0}
        for s in range(len(stack_types)):
            terms.update(bus_terms(s, k))
        builder.add_equality(
            terms,
            float(demand_frame.at[k, "demandBusKW"]),
        )

    for k in range(n_blocks):
        battery_idx = battery_p_offset + k
        soc_now = soc_offset + k
        soc_next = soc_offset + k + 1
        dt_hours = block_seconds[k] / 3600.0
        current_per_kw = (
            -ORIGIN_CURRENT_P10_A_PER_W * 1000.0 / mcell
        )
        builder.add_equality(
            {
                soc_next: 1.0,
                soc_now: -1.0,
                battery_idx: current_per_kw * dt_hours / CELL_CAPACITY_AH,
            },
            0.0,
        )

    for k in range(n_blocks + 1):
        variable = soc_offset + k
        lb[variable] = SOC_MIN
        ub[variable] = SOC_MAX
    lb[soc_offset] = soc_initial
    ub[soc_offset] = soc_initial
    lb[soc_offset + n_blocks] = soc_terminal
    ub[soc_offset + n_blocks] = soc_terminal

    aeq, beq, aineq, bineq = builder.build()
    integer_var_set = set(integer_vars)
    model = {
        "H": coo_matrix((nvars, nvars)).tocsc(),
        "c": c,
        "Aeq": aeq,
        "beq": beq,
        "Aineq": aineq,
        "bineq": bineq,
        "lb": lb,
        "ub": ub,
        "ctype": np.asarray(
            [
                "B" if index in integer_var_set else "C"
                for index in range(nvars)
            ]
        ),
        "branch": branch,
        "demandPath": str(demand_path),
        "stackTypesKW": np.asarray(stack_types, dtype=float),
        "nBlocks": n_blocks,
        "blockSeconds": block_seconds,
        "aggregationBlockSeconds": requested_block_seconds,
        "demandBusKW": demand_frame["demandBusKW"].to_numpy(float),
        "batteryNs": BATTERY_NS,
        "batteryNp": battery_np,
        "batteryEnergyKWh": (
            mcell * CELL_CAPACITY_AH * CELL_NOMINAL_V / 1000.0
        ),
        "objective": objective,
        "cellCapacityAh": CELL_CAPACITY_AH,
        "cellNominalV": CELL_NOMINAL_V,
        "originCurrentP10APerW": ORIGIN_CURRENT_P10_A_PER_W,
        "originCurrentP01": ORIGIN_CURRENT_P01,
        "originCurrentP00": ORIGIN_CURRENT_P00,
        "socInitial": soc_initial,
        "socTerminal": soc_terminal,
        "initialFcGrossKW": np.asarray(
            initial_fc_gross_kw, dtype=float
        ),
        "terminalFcGrossKW": np.asarray(
            terminal_fc_gross_kw, dtype=float
        ),
        "offsets": {
            "stackVariableOffsets": np.asarray(offsets),
            "batteryP": battery_p_offset,
            "brake": brake_offset,
            "soc": soc_offset,
            "variableCount": nvars,
        },
        "stackProfiles": {
            str(stack_type): {
                "powerNodesKW": profiles[stack_type].power_nodes_kw,
                "busNodesKW": profiles[stack_type].bus_nodes_kw,
                "h2NodesGPS": profiles[stack_type].h2_nodes_gps,
                "rampKWPerS": profiles[stack_type].ramp_kw_per_s,
            }
            for stack_type in stack_types
        },
    }
    return model, demand_frame


def build_expanded_mip_start(
    model: dict,
    trace_path: Path,
) -> tuple[np.ndarray, dict]:
    trace = pd.read_parquet(trace_path)
    n_blocks = int(model["nBlocks"])
    stack_types = np.asarray(model["stackTypesKW"], dtype=float)
    offsets = model["offsets"]
    stack_offsets = offsets["stackVariableOffsets"].astype(int)
    battery_offset = int(offsets["batteryP"])
    brake_offset = int(offsets["brake"])
    soc_offset = int(offsets["soc"])
    if "grossPowerKW" not in trace.columns:
        raise RuntimeError("Warm-start trace lacks grossPowerKW")
    durations = trace["durationSeconds"].astype(int).to_numpy()
    if int(durations.sum()) != n_blocks:
        raise RuntimeError("Warm-start trace has incompatible duration")
    ramp_limit_kw_per_s = float(_P.stack.profiles["60"].ramp_kw_per_s)
    min_on_kw = float(_P.stack.profiles["60"].min_on_kw)
    ceiling = np.minimum(
        ramp_limit_kw_per_s * (np.arange(n_blocks) + 1),
        ramp_limit_kw_per_s * (n_blocks - 1 - np.arange(n_blocks)),
    )
    total_bus = np.zeros(n_blocks)
    stack_gross = []
    for stack_index, stack_type in enumerate(stack_types):
        profile = model["stackProfiles"][str(float(stack_type))]
        field = f"stack{stack_index}_grossPowerKW"
        if field not in trace.columns:
            raise RuntimeError(f"Warm-start trace lacks {field}")
        gross = np.repeat(
            trace[field].to_numpy(dtype=float), durations
        )
        gross = np.minimum(gross, ceiling)
        gross = np.where(gross >= min_on_kw, gross, 0.0)
        stack_gross.append(gross)
        total_bus += np.interp(
            gross,
            np.asarray(profile["powerNodesKW"], dtype=float),
            np.asarray(profile["busNodesKW"], dtype=float),
        )

    x0 = np.zeros(int(offsets["variableCount"]))
    for stack_index, stack_type in enumerate(stack_types):
        profile = model["stackProfiles"][str(float(stack_type))]
        power_nodes = np.asarray(profile["powerNodesKW"], dtype=float)
        segment_count = len(power_nodes) - 1
        gross_values = stack_gross[stack_index]
        for block, value in enumerate(gross_values):
            base = (
                int(stack_offsets[stack_index])
                + block * (2 * segment_count + 2)
            )
            if value <= 1e-10:
                continue
            active_segment = max(
                0,
                min(
                    segment_count - 1,
                    int(
                        np.searchsorted(
                            power_nodes, value, side="right"
                        )
                        - 1
                    ),
                ),
            )
            x0[base] = 1.0
            x0[base + 1 + active_segment] = 1.0
            lower = power_nodes[active_segment]
            upper = power_nodes[active_segment + 1]
            fraction = (
                0.0
                if upper <= lower
                else np.clip(
                    (value - lower) / (upper - lower), 0.0, 1.0
                )
            )
            lambda_base = base + 1 + segment_count
            x0[lambda_base + active_segment] = 1.0 - fraction
            x0[lambda_base + active_segment + 1] = fraction

    demand = np.asarray(model["demandBusKW"], dtype=float)
    mcell = BATTERY_NS * int(model["batteryNp"])
    pack_power_limit_kw = (
        mcell * min(
            CELL_CURRENT_MAX * CELL_NOMINAL_V,
            CELL_POWER_MAX_W,
        )
        / 1000.0
    )
    friction = np.maximum(
        0.0, -pack_power_limit_kw - demand + total_bus
    )
    friction = np.minimum(friction, np.maximum(-demand, 0.0))
    battery = demand + friction - total_bus
    x0[battery_offset:brake_offset] = battery
    x0[brake_offset:soc_offset] = friction
    current = ORIGIN_CURRENT_P10_A_PER_W * battery * 1000.0 / mcell
    soc = np.concatenate(
        (
            [SOC_INITIAL],
            SOC_INITIAL
            + np.cumsum(
                current / (3600.0 * CELL_CAPACITY_AH)
            ),
        )
    )
    x0[soc_offset : soc_offset + n_blocks + 1] = soc
    aeq_residual = np.asarray(
        model["Aeq"] @ x0 - model["beq"]
    ).ravel()
    info = {
        "tracePath": str(trace_path),
        "traceSha256": sha256(trace_path),
        "warmStartMaximumEquationResidual": float(
            np.max(np.abs(aeq_residual))
        ),
        "warmStartMaximumBoundViolation": float(
            max(
                np.max(x0 - np.asarray(model["ub"])),
                np.max(np.asarray(model["lb"]) - x0),
            )
        ),
        "warmStartTerminalFCGrossKW": float(
            sum(values[-1] for values in stack_gross)
        ),
    }
    return x0, info


def call_cplex(
    model_path: Path,
    result_path: Path,
    start_path: Path | None = None,
    time_limit_seconds: float = SOLVER_TIME_LIMIT_SECONDS,
) -> dict:
    matlab_exe = _require_path(MATLAB_EXE, "paths.matlab_exe")
    cplex_path = _require_path(CPLEX_PATH, "paths.cplex_matlab")
    command = (
        "addpath('"
        + str(cplex_path).replace("'", "''")
        + "'); addpath('"
        + str(SOLVER_SCRIPT.parent).replace("'", "''")
        + "'); solve_full_trip_miqp_native('"
        + str(model_path).replace("'", "''")
        + "','"
        + str(result_path).replace("'", "''")
        + "'"
    )
    if start_path is not None:
        command += ",'" + str(start_path).replace("'", "''") + "'"
    command += ");"
    completed = subprocess.run(
        [str(matlab_exe), "-batch", command],
        cwd=str(SOLVER_SCRIPT.parent),
        capture_output=True,
        text=True,
        timeout=time_limit_seconds + 180.0,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            "MATLAB/CPLEX failed: " + completed.stderr[-4000:]
        )
    result_path.with_suffix(".stdout.log").write_text(
        completed.stdout, encoding="utf-8"
    )
    result_path.with_suffix(".stderr.log").write_text(
        completed.stderr, encoding="utf-8"
    )
    result = sio.loadmat(result_path)
    return {key: value for key, value in result.items() if not key.startswith("__")}


def extract_solution(
    model: dict,
    result: dict,
) -> tuple[pd.DataFrame, dict]:
    x = np.asarray(result["x"]).ravel()
    offsets = model["offsets"]
    stack_offsets = offsets["stackVariableOffsets"].astype(int)
    battery_p_offset = int(offsets["batteryP"])
    brake_offset = int(offsets["brake"])
    soc_offset = int(offsets["soc"])
    n_blocks = int(model["nBlocks"])
    stack_types = np.asarray(model["stackTypesKW"], dtype=float)
    profiles = model["stackProfiles"]
    rows = []
    for k in range(n_blocks):
        gross_total = 0.0
        bus_total = 0.0
        h2_total = 0.0
        stack_rows = []
        for s, stack_type in enumerate(stack_types):
            profile = profiles[str(stack_type)]
            power_nodes = np.asarray(profile["powerNodesKW"], dtype=float)
            bus_nodes = np.asarray(profile["busNodesKW"], dtype=float)
            h2_nodes = np.asarray(profile["h2NodesGPS"], dtype=float)
            segment_count = len(power_nodes) - 1
            base = int(stack_offsets[s]) + k * (2 * segment_count + 2)
            segment_values = x[base + 1 : base + 1 + segment_count]
            lambda_values = x[
                base + 1 + segment_count : base + 1 + segment_count + len(power_nodes)
            ]
            gross = float(lambda_values @ power_nodes)
            bus = float(lambda_values @ bus_nodes)
            h2 = float(lambda_values @ h2_nodes)
            gross_total += gross
            bus_total += bus
            h2_total += h2
            stack_rows.append(
                {
                    "stackTypeKW": stack_type,
                    "grossPowerKW": gross,
                    "busPowerKW": bus,
                    "hydrogenGPS": h2,
                    "on": float(x[base]),
                    "activeSegment": int(np.argmax(segment_values)) if segment_values.size else -1,
                }
            )
        battery_power = float(x[battery_p_offset + k])
        brake_power = float(x[brake_offset + k])
        demand = float(model["demandBusKW"][k])
        rows.append(
            {
                "block": k,
                "durationSeconds": float(model["blockSeconds"][k]),
                "demandBusKW": demand,
                "grossPowerKW": gross_total,
                "fcBusKW": bus_total,
                "batteryPowerKW": battery_power,
                "brakePowerKW": brake_power,
                "balanceResidualKW": physical_bus_residual_kw(
                    demand,
                    bus_total,
                    battery_power,
                    brake_power,
                ),
                "hydrogenGPS": h2_total,
                **{
                    f"stack{index}_{key}": value
                    for index, item in enumerate(stack_rows)
                    for key, value in item.items()
                },
            }
        )
    frame = pd.DataFrame(rows)
    soc = x[soc_offset : soc_offset + n_blocks + 1]
    battery_np = int(model["batteryNp"])
    mcell = BATTERY_NS * battery_np
    cell_current = (
        ORIGIN_CURRENT_P10_A_PER_W
        * frame["batteryPowerKW"]
        * 1000.0
        / mcell
    )
    frame["batteryCellCurrentA"] = cell_current
    frame["socStart"] = soc[:-1]
    frame["socEnd"] = soc[1:]
    metrics = {
        "objectiveHydrogenProxyKg": float(
            np.asarray(result.get("fval", np.nan)).ravel()[0] / 1000.0
        ),
        "solverExitFlag": float(np.asarray(result.get("exitflag", np.nan)).ravel()[0]),
        "cplexStatus": float(
            np.asarray(result.get("cplexStatus", np.nan)).ravel()[0]
        ),
        "socInitialSolved": float(soc[0]),
        "socTerminalSolved": float(soc[-1]),
        "socTerminalError": float(abs(soc[-1] - SOC_TERMINAL)),
        "minimumSOC": float(soc.min()),
        "maximumSOC": float(soc.max()),
        "maximumAbsoluteBalanceResidualKW": float(
            frame["balanceResidualKW"].abs().max()
        ),
        "maximumChargeCellCurrentA": float(cell_current.min()),
        "maximumDischargeCellCurrentA": float(cell_current.max()),
        "hydrogenKg": float(
            (frame["hydrogenGPS"] * frame["durationSeconds"]).sum() / 1000.0
        ),
    }
    return frame, metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--branch", default="raw_wgs84")
    parser.add_argument("--demand-path", default="")
    parser.add_argument("--warm-start-trace", default="")
    parser.add_argument("--case-id", default="REP")
    parser.add_argument("--battery-np", type=int, default=BATTERY_NP)
    parser.add_argument("--block-seconds", type=float, default=BLOCK_SECONDS)
    parser.add_argument("--soc-initial", type=float, default=SOC_INITIAL)
    parser.add_argument("--soc-terminal", type=float, default=SOC_TERMINAL)
    parser.add_argument("--initial-fc-gross", default="")
    parser.add_argument("--terminal-fc-gross", default="")
    parser.add_argument("--mass-t", type=float, default=float(_P.study.default_mass_t))
    parser.add_argument(
        "--task-semantics",
        default=_P.solver.lower.task_semantics,
    )
    parser.add_argument(
        "--objective",
        choices=["hydrogen", "feasibility"],
        default="hydrogen",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=MIQP_DIR,
    )
    parser.add_argument(
        "--reuse-existing-result",
        action="store_true",
    )
    parser.add_argument(
        "--solver-time-limit-seconds",
        type=float,
        default=SOLVER_TIME_LIMIT_SECONDS,
    )
    parser.add_argument(
        "--configuration",
        default="FC150x1",
        choices=list(_P.stack.configurations),
    )
    args = parser.parse_args()
    if args.solver_time_limit_seconds <= 0:
        raise ValueError("solver time limit must be positive")
    configurations = {
        name: [float(v) for v in sizes]
        for name, sizes in _P.stack.configurations.items()
    }
    stack_types = configurations[args.configuration]
    if any(stack_type != RATING_KW[0] for stack_type in stack_types):
        raise RuntimeError(
            f"LG-0100 permits only pure {RATING_KW[0]:g} kW stacks in the active run"
        )
    profiles = build_profiles()
    initial_fc_gross = [
        float(item)
        for item in args.initial_fc_gross.split(",")
        if item.strip()
    ] or [0.0] * len(stack_types)
    terminal_fc_gross = [
        float(item)
        for item in args.terminal_fc_gross.split(",")
        if item.strip()
    ] or [0.0] * len(stack_types)
    demand_path = (
        Path(args.demand_path)
        if args.demand_path
        else RESULT_DIR / f"R3_REP_TRIP_1S_DEMAND_{args.branch}.parquet"
    )
    model, demand_frame = build_model(
        args.branch,
        demand_path,
        stack_types,
        profiles,
        battery_np=args.battery_np,
        objective=args.objective,
        requested_block_seconds=args.block_seconds,
        soc_initial=args.soc_initial,
        soc_terminal=args.soc_terminal,
        initial_fc_gross_kw=initial_fc_gross,
        terminal_fc_gross_kw=terminal_fc_gross,
    )
    model["solverTimeLimitSeconds"] = float(
        args.solver_time_limit_seconds
    )
    model["solverThreads"] = float(SOLVER_THREADS)
    model["solverMipGap"] = float(SOLVER_MIP_GAP)
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    case_id = args.case_id.replace(" ", "_")
    stem = (
        f"R3_FULL_TRIP_MIQP_{case_id}_{args.configuration}_"
        f"Np{args.battery_np}_B{args.block_seconds:g}s_{args.branch}"
    )
    model_path = output_dir / f"{stem}_MODEL.mat"
    result_path = output_dir / f"{stem}_RESULT.mat"
    result_identity_path = output_dir / f"{stem}_RESULT_IDENTITY.json"
    source_rows = pd.read_parquet(
        demand_path, columns=["timestamp"]
    )
    case_identity = {
        "identityVersion": CACHE_IDENTITY_VERSION,
        "branch": args.branch,
        "caseId": case_id,
        "sourceDemand": str(demand_path.resolve()),
        "sourceDemandSha256": sha256(demand_path),
        "sourceRows": int(len(source_rows)),
        "sourceStartTimestamp": str(source_rows["timestamp"].iloc[0]),
        "sourceEndTimestamp": str(source_rows["timestamp"].iloc[-1]),
        "aggregationBlockSeconds": float(args.block_seconds),
        "configuration": args.configuration,
        "n60": len(stack_types),
        "batteryNp": int(args.battery_np),
        "socInitial": float(args.soc_initial),
        "socTerminal": float(args.soc_terminal),
        "initialFcGrossKW": initial_fc_gross,
        "terminalFcGrossKW": terminal_fc_gross,
        "vehicleMassT": float(args.mass_t),
        "taskSemantics": args.task_semantics,
        "objective": args.objective,
        "modelBuilder": str(Path(__file__).resolve()),
        "modelBuilderSha256": sha256(Path(__file__).resolve()),
        "constraintContract": (
            "ORIGIN_BATTERY_CORRECTED_BRAKE_INITIAL_TERMINAL_FC_OFF_V1"
        ),
        "solverTimeLimitSeconds": float(
            args.solver_time_limit_seconds
        ),
    }
    case_identity["caseIdentitySha256"] = canonical_sha256(
        case_identity
    )
    model["caseIdentityJson"] = json.dumps(
        case_identity,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    start_path = None
    warm_start_info = None
    reuse_result = args.reuse_existing_result and result_path.exists()
    if model_path.exists():
        stored_model = sio.loadmat(model_path)
        stored_identity = str(
            np.asarray(
                stored_model.get("caseIdentityJson", "")
            ).ravel()[0]
            if np.asarray(
                stored_model.get("caseIdentityJson", "")
            ).size
            else ""
        )
        expected_identity = str(model["caseIdentityJson"])
        if stored_identity != expected_identity and reuse_result:
            raise RuntimeError(
                "Refusing to reuse an incompatible stored model/result "
                f"pair: {model_path}"
            )
    if not model_path.exists() or not reuse_result:
        temporary_model_path = model_path.with_suffix(
            ".candidate.mat"
        )
        sio.savemat(
            temporary_model_path, model, do_compression=True
        )
        temporary_model_path.replace(model_path)
    if reuse_result:
        if not result_identity_path.exists():
            raise RuntimeError(
                "Refusing result-only reuse without identity sidecar: "
                f"{result_path}"
            )
        result_identity = json.loads(
            result_identity_path.read_text(encoding="utf-8")
        )
        if result_identity.get("caseIdentitySha256") != case_identity[
            "caseIdentitySha256"
        ]:
            raise RuntimeError(
                "Refusing result reuse with mismatched case identity"
            )
        if result_identity.get("modelSha256") != sha256(model_path):
            raise RuntimeError(
                "Refusing result reuse with mismatched model fingerprint"
            )
        if result_identity.get("resultSha256") != sha256(result_path):
            raise RuntimeError(
                "Refusing result reuse with mismatched result fingerprint"
            )
    if args.warm_start_trace:
        warm_trace = Path(args.warm_start_trace)
        x0, warm_start_info = build_expanded_mip_start(
            model, warm_trace
        )
        start_path = output_dir / f"{stem}_START.mat"
        sio.savemat(
            start_path,
            {
                "x0": x0,
                "tracePath": str(warm_trace),
                "traceSha256": warm_start_info["traceSha256"],
            },
            do_compression=True,
        )
        warm_start_info["startPath"] = str(start_path)
        warm_start_info["startSha256"] = sha256(start_path)
    if reuse_result:
        result = {
            key: value
            for key, value in sio.loadmat(result_path).items()
            if not key.startswith("__")
        }
    else:
        working_result_path = result_path.with_name(
            f"{stem}_RESULT.{os.getpid()}.mat"
        )
        result = call_cplex(
            model_path,
            working_result_path,
            start_path,
            time_limit_seconds=args.solver_time_limit_seconds,
        )
        working_result_path.replace(result_path)
        for suffix in (".stdout.log", ".stderr.log"):
            working_log = working_result_path.with_suffix(suffix)
            final_log = result_path.with_suffix(suffix)
            if working_log.exists():
                working_log.replace(final_log)
    if not reuse_result:
        result_identity = {
            **case_identity,
            "modelPath": str(model_path),
            "modelSha256": sha256(model_path),
            "resultPath": str(result_path),
            "resultSha256": sha256(result_path),
            "effectiveTimeLimitSeconds": scalar(
                result, "effectiveTimeLimit"
            ),
            "solverWallSeconds": scalar(result, "wall"),
            "cplexStatus": scalar(result, "cplexStatus"),
            "cplexStatusString": str(
                np.asarray(
                    result.get("cplexStatusString", "")
                ).ravel()[0]
                if np.asarray(
                    result.get("cplexStatusString", "")
                ).size
                else ""
            ),
            "startProvided": bool(
                np.asarray(
                    result.get("startProvided", False)
                ).ravel()[0]
            ),
            "resultStdoutLog": str(
                result_path.with_suffix(".stdout.log")
            ),
            "resultStderrLog": str(
                result_path.with_suffix(".stderr.log")
            ),
        }
        temporary_identity_path = result_identity_path.with_suffix(
            ".json.tmp"
        )
        temporary_identity_path.write_text(
            json.dumps(
                result_identity,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        temporary_identity_path.replace(result_identity_path)
    x_value = np.asarray(result.get("x", []))
    if x_value.size == 0:
        exitflag = float(
            np.asarray(result.get("exitflag", np.nan)).ravel()[0]
        )
        cplex_status = float(
            np.asarray(result.get("cplexStatus", np.nan)).ravel()[0]
        )
        if cplex_status == 103:
            solution_status = "STRICTLY_INFEASIBLE_CPLEX_103"
        elif cplex_status in {1, 101, 102, 107}:
            solution_status = "NO_SOLUTION_UNRESOLVED"
        else:
            solution_status = "SOLVER_FAILED_OR_UNRESOLVED"
        metrics = {
            "solutionStatus": solution_status,
            "solverExitFlag": exitflag,
            "cplexStatus": cplex_status,
            "configuration": args.configuration,
            "n60": len(stack_types),
            "branch": args.branch,
            "vehicleMassT": args.mass_t,
            "taskSemantics": args.task_semantics,
            "socInitial": args.soc_initial,
            "socTerminal": args.soc_terminal,
            "initialFcGrossKW": initial_fc_gross,
            "terminalFcGrossKW": terminal_fc_gross,
            "batteryNp": args.battery_np,
            "objective": args.objective,
            "startProvided": bool(result.get("startProvided", False)),
            "warmStart": warm_start_info,
            "blocks": int(model["nBlocks"]),
            "blockSeconds": args.block_seconds,
            "sourceDemand": str(demand_path),
            "caseId": case_id,
            "modelPath": str(model_path),
            "modelSha256": sha256(model_path),
            "resultPath": str(result_path),
            "resultIdentityPath": str(result_identity_path),
            "effectiveTimeLimitSeconds": scalar(
                result, "effectiveTimeLimit"
            ),
            "solverWallSeconds": scalar(result, "wall"),
            "socClosureApplied": True,
            "socClosureEquation": f"SOC(1)=SOC(T+1)={SOC_TERMINAL:.2f}",
            "busBalanceEquation": (
                "FC_net + Pbat - brake_equivalent = demand_bus"
            ),
            "batteryCurrentRelation": (
                "Ic = p10*(1000*Pbat/Mbat) + p01*SOC + p00; "
                f"p10={ORIGIN_CURRENT_P10_A_PER_W!r}, "
                f"p01={ORIGIN_CURRENT_P01!r}, p00={ORIGIN_CURRENT_P00!r}"
            ),
        }
        report_path = STATUS_DIR / f"{stem}_AUDIT.json"
        report_path.write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(
            json.dumps(
                {"report": str(report_path), **metrics},
                ensure_ascii=False,
                indent=2,
            )
        )
        return
    frame, metrics = extract_solution(model, result)
    terminal_contract = validate_terminal_fc_contract(
        frame,
        np.asarray(model["initialFcGrossKW"], dtype=float).tolist(),
        np.asarray(model["terminalFcGrossKW"], dtype=float).tolist(),
    )
    metrics["terminalFcContract"] = terminal_contract
    metrics["solutionStatus"] = (
        "OPTIMAL_CPLEX_101"
        if terminal_contract["status"] == "PASS"
        else "BOUNDARY_FC_CONTRACT_GAP"
    )
    trace_path = output_dir / f"{stem}_TRACE.parquet"
    frame.to_parquet(trace_path, index=False)
    metrics.update(
        {
            "configuration": args.configuration,
            "n60": len(stack_types),
            "branch": args.branch,
            "vehicleMassT": args.mass_t,
            "taskSemantics": args.task_semantics,
            "socInitial": args.soc_initial,
            "socTerminal": args.soc_terminal,
            "initialFcGrossKW": initial_fc_gross,
            "terminalFcGrossKW": terminal_fc_gross,
            "batteryNp": args.battery_np,
            "batteryEnergyKWh": float(model["batteryEnergyKWh"]),
            "objective": args.objective,
            "startProvided": bool(result.get("startProvided", False)),
            "warmStart": warm_start_info,
            "blocks": len(frame),
            "blockSeconds": args.block_seconds,
            "sourceDemand": str(demand_path),
            "caseId": case_id,
            "modelPath": str(model_path),
            "modelSha256": sha256(model_path),
            "resultPath": str(result_path),
            "resultIdentityPath": str(result_identity_path),
            "effectiveTimeLimitSeconds": scalar(
                result, "effectiveTimeLimit"
            ),
            "solverWallSeconds": scalar(result, "wall"),
            "tracePath": str(trace_path),
            "traceSha256": sha256(trace_path),
            "socClosureApplied": True,
            "socClosureEquation": f"SOC(1)=SOC(T+1)={SOC_TERMINAL:.2f}",
            "busBalanceEquation": (
                "FC_net + Pbat - brake_equivalent = demand_bus"
            ),
            "busBalanceResidualEquation": (
                "demand_bus - FC_net - Pbat + brake_equivalent"
            ),
            "batteryCurrentRelation": (
                "Ic = p10*(1000*Pbat/Mbat) + p01*SOC + p00; "
                f"p10={ORIGIN_CURRENT_P10_A_PER_W!r}, "
                f"p01={ORIGIN_CURRENT_P01!r}, p00={ORIGIN_CURRENT_P00!r}"
            ),
        }
    )
    report_path = STATUS_DIR / f"{stem}_AUDIT.json"
    report_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"report": str(report_path), **metrics}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
