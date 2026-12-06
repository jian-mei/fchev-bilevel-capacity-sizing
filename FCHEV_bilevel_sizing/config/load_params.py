# -*- coding: utf-8 -*-
"""Typed loader for ``config/params.yaml`` (single source of truth for the study).

The loader turns the YAML parameter file into a frozen :class:`Params` object
built from nested dataclasses.  Every module of the code package imports:

.. code-block:: python

    from load_params import load_params
    params = load_params()                 # config/params.yaml next to this file
    params = load_params("my_params.yaml") # alternative file

No case value or absolute path is hard-coded in the code package; the only
numerical literals that remain in the code are genuine unit conversions
(1000 W/kW, 3600 s/h, 100 km reference distance).

Resolution rules
----------------
* ``paths.work_dir`` empty  -> repository root (parent of ``config/``).
* ``paths.data_root`` empty -> ``<work_dir>/data``.
* a relative file path      -> resolved against its documented base directory;
  an absolute path is used as given.
* ``paths.matlab_exe``, ``paths.cplex_matlab``, ``paths.internal_*`` and
  ``paths.r3_clean_root`` may be empty -> ``None`` (feature unavailable, the
  calling script reports it instead of guessing a path).

The environment variable ``FCHEV_PARAMS`` overrides the default YAML path.
"""
from __future__ import annotations

import dataclasses
import os
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:  # PyYAML is a declared dependency (see requirements.txt / code/README.md)
    import yaml
except ImportError as exc:  # pragma: no cover - explicit dependency error
    raise ImportError(
        "PyYAML is required to read params.yaml: pip install PyYAML"
    ) from exc

DEFAULT_PARAMS_FILENAME = "params.yaml"
PARAMS_ENV_VAR = "FCHEV_PARAMS"

CONFIG_DIR = Path(__file__).resolve().parent
REPO_ROOT = CONFIG_DIR.parent


# --------------------------------------------------------------------------- #
#  Parameter dataclasses
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Meta:
    version: str
    release: str
    paper_title: str


@dataclass(frozen=True)
class Study:
    masses_t: list[int]
    domain_masses_t: list[int]
    default_mass_t: int
    reference_price_scenario: str
    default_available_scenarios: list[str]


@dataclass(frozen=True)
class Service:
    distance_km: float
    chassis_cost_cny: float
    revenue_cny_per_km: float
    maintenance_cny_per_km: float


@dataclass(frozen=True)
class PriceScenario:
    h2_cny_per_kg: float
    fc_cny_per_kw: float
    battery_cny_per_kwh: float


@dataclass(frozen=True)
class Prices:
    scenarios: list[str]
    values: dict[str, PriceScenario]


@dataclass(frozen=True)
class NpRanges:
    default: int
    step: int
    bounds: dict[int, list[int]]
    v5_candidates: dict[int, list[dict]]


@dataclass(frozen=True)
class Battery:
    cells_per_string: int
    cell_nominal_v: float
    cell_capacity_ah: float
    cell_power_max_w: float
    cell_current_max_a: float
    origin_current_p10_a_per_w: float
    origin_current_p01: float
    origin_current_p00: float
    soc_min: float
    soc_max: float
    soc_initial: float
    soc_terminal: float
    np: NpRanges


@dataclass(frozen=True)
class StackProfile:
    power_nodes_kw: list[float]
    min_on_kw: float
    low_load_kw: float
    high_load_kw: float
    ramp_kw_per_s: float


@dataclass(frozen=True)
class Stack:
    ratings_kw: list[float]
    profiles: dict[str, StackProfile]
    configurations: dict[str, list[float]]


@dataclass(frozen=True)
class CapacityDomain:
    peak_power_kw: dict[int, float]
    max_total_stacks: int
    expected_points_m30: int
    legal_archs: list[str]
    arch_order: list[str]
    arch_types: dict[str, list[float]]


@dataclass(frozen=True)
class PeiCoefficients:
    load_per_fraction_percent: float
    start_percent: float
    low_load_per_hour_percent: float
    high_load_per_hour_percent: float


@dataclass(frozen=True)
class BatteryDegradation:
    slope_per_a: float
    intercept: float


@dataclass(frozen=True)
class Degradation:
    pei: PeiCoefficients
    battery: BatteryDegradation
    eol_soh_loss: float
    fc_life_scale: float


@dataclass(frozen=True)
class Accounting:
    include_hydrogen: bool
    initial_battery_soh: float
    soh_scale: float
    fc_replacement_basis: str
    battery_replacement_basis: str
    system_replacement_cost_cny: float | None


@dataclass(frozen=True)
class SolverLower:
    branch: str
    block_seconds: float
    time_limit_s: float
    threads: int
    mip_gap: float
    emphasis_numerical: int
    mip_display: int
    random_seed: int
    cache_identity_version: str
    task_semantics: str
    v5_screen_block_seconds: float
    v5_screen_time_limit_s: float


@dataclass(frozen=True)
class SolverStage:
    threads: int
    time_limit_s: float
    mip_gap: float
    mip_emphasis: int
    start_policy: str
    trips_scope: str


@dataclass(frozen=True)
class SolverUpper:
    build_workers: int
    matlab_workers: int
    threads_per_process: int
    chunk_size: int
    time_limit_s: float
    mip_gap: float
    pso_position_lower: list[float]
    pso_position_upper: list[float]
    pso_restart_sigma: list[float]
    pso_inertia_start: float
    pso_inertia_end: float
    pso_acceleration: float
    pso_velocity_fraction: float


@dataclass(frozen=True)
class WarmStart:
    enabled: bool
    maximum_violation: float


@dataclass(frozen=True)
class Solver:
    engine: str
    lower: SolverLower
    stages: dict[str, SolverStage]
    upper: SolverUpper
    warm_start: WarmStart


# --------------------------------------------------------------------------- #
#  Paths (built explicitly because of the resolution rules)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Paths:
    repo_root: Path
    work_dir: Path
    data_root: Path
    matlab_exe: Path | None
    cplex_matlab: Path | None
    internal_data_root: Path | None
    internal_delivery_root: Path | None
    r3_clean_root: Path | None
    duty_dir: Path
    parameter_file_60kw: Path
    curve_150kw: Path
    demand_parquet: Path
    solver_script: Path
    lower_result_dir: Path
    lower_status_dir: Path
    lower_miqp_dir: Path
    upper_state_dir: Path
    upper_cases_dir: Path
    upper_results_dir: Path
    upper_cache_dir: Path
    deliverables_dir: Path

    def output_dirs(self) -> dict[str, Path]:
        return {
            "lower_result_dir": self.lower_result_dir,
            "lower_status_dir": self.lower_status_dir,
            "lower_miqp_dir": self.lower_miqp_dir,
            "upper_state_dir": self.upper_state_dir,
            "upper_cases_dir": self.upper_cases_dir,
            "upper_results_dir": self.upper_results_dir,
            "upper_cache_dir": self.upper_cache_dir,
            "deliverables_dir": self.deliverables_dir,
        }


@dataclass
class Params:
    """Typed view of params.yaml (see config/params.yaml for the data dictionary)."""

    meta: Meta
    paths: Paths
    study: Study
    service: Service
    prices: Prices
    battery: Battery
    stack: Stack
    capacity_domain: CapacityDomain
    degradation: Degradation
    accounting: Accounting
    solver: Solver

    # -- derived / convenience accessors -----------------------------------
    def price(self, scenario: str | int | None = None) -> PriceScenario:
        """Price scenario (CNY); default = study.reference_price_scenario."""
        key = self.study.reference_price_scenario if scenario is None else str(scenario)
        if key not in self.prices.values:
            raise KeyError(
                f"unknown price scenario {key!r}; "
                f"available: {sorted(self.prices.values)}"
            )
        return self.prices.values[key]

    @property
    def kwh_per_string(self) -> float:
        b = self.battery
        return b.cells_per_string * b.cell_nominal_v * b.cell_capacity_ah / 1000.0

    @property
    def kw_per_string(self) -> float:
        b = self.battery
        return b.cells_per_string * b.cell_power_max_w / 1000.0

    @property
    def representative_duty_csv(self) -> dict[int, Path]:
        return {
            mass: self.paths.duty_dir / f"representative_duty_{mass}t.csv"
            for mass in self.study.masses_t
        }

    @property
    def representative_duty_traces(self) -> dict[int, Path]:
        return {
            mass: self.paths.duty_dir / f"traces_{mass}t.npz"
            for mass in self.study.masses_t
        }

    def arch_kw(self, arch: str) -> list[float]:
        if arch not in self.capacity_domain.arch_types:
            raise KeyError(f"unknown architecture {arch!r}")
        return list(self.capacity_domain.arch_types[arch])

    def stack_rating(self, index: int) -> float:
        return float(self.stack.ratings_kw[index])

    def create_output_dirs(self) -> dict[str, Path]:
        """Create the configured output directories and return them."""
        created = {}
        for name, path in self.paths.output_dirs().items():
            path.mkdir(parents=True, exist_ok=True)
            created[name] = path
        return created

    # -- checks -------------------------------------------------------------
    def validate(self) -> None:
        """Fail early on physically/implicitly inconsistent parameters."""
        errors: list[str] = []
        if not self.study.masses_t:
            errors.append("study.masses_t must not be empty")
        if min(self.study.masses_t) <= 0:
            errors.append("study.masses_t must be positive")
        if self.study.default_mass_t not in self.study.masses_t:
            errors.append("study.default_mass_t must be one of study.masses_t")
        if self.service.distance_km <= 0:
            errors.append("service.distance_km must be positive")
        if set(self.prices.scenarios) != set(self.prices.values):
            errors.append("prices.scenarios and prices.values must list the same scenarios")
        for scenario, p in self.prices.values.items():
            if min(p.h2_cny_per_kg, p.fc_cny_per_kw, p.battery_cny_per_kwh) < 0:
                errors.append(f"price scenario {scenario}: negative price")
        b = self.battery
        if b.cells_per_string <= 0:
            errors.append("battery.cells_per_string must be positive")
        if b.np.default <= 0 or b.np.step <= 0:
            errors.append("battery.np.default/step must be positive")
        for mass, (lo, hi) in b.np.bounds.items():
            if not 0 < lo <= hi:
                errors.append(f"battery.np.bounds[{mass}] must satisfy 0 < lo <= hi")
        if not 0 < b.soc_min < b.soc_max < 1:
            errors.append("battery SOC limits must satisfy 0 < min < max < 1")
        if not b.soc_min <= b.soc_initial <= b.soc_max:
            errors.append("battery.soc_initial outside [soc_min, soc_max]")
        if not b.soc_min <= b.soc_terminal <= b.soc_max:
            errors.append("battery.soc_terminal outside [soc_min, soc_max]")
        if self.stack.ratings_kw != sorted(self.stack.ratings_kw):
            errors.append("stack.ratings_kw must be ascending")
        for rating, profile in self.stack.profiles.items():
            if not profile.power_nodes_kw:
                errors.append(f"stack.profiles[{rating}].power_nodes_kw empty")
            if profile.power_nodes_kw != sorted(profile.power_nodes_kw):
                errors.append(f"stack.profiles[{rating}].power_nodes_kw not ascending")
            if not profile.low_load_kw < profile.high_load_kw:
                errors.append(f"stack.profiles[{rating}] low_load >= high_load")
            if profile.min_on_kw > profile.power_nodes_kw[-1]:
                errors.append(f"stack.profiles[{rating}] min_on above rated power")
        d = self.degradation
        if not 0 < d.eol_soh_loss < 1:
            errors.append("degradation.eol_soh_loss must be in (0, 1)")
        if d.fc_life_scale <= 0:
            errors.append("degradation.fc_life_scale must be positive")
        if not 0 < self.accounting.initial_battery_soh <= 1:
            errors.append("accounting.initial_battery_soh must be in (0, 1]")
        if self.accounting.soh_scale <= 0:
            errors.append("accounting.soh_scale must be positive")
        s = self.solver
        if s.lower.time_limit_s <= 0:
            errors.append("solver.lower.time_limit_s must be positive")
        if s.lower.threads < 1:
            errors.append("solver.lower.threads must be >= 1")
        if not 0 <= s.lower.mip_gap < 1:
            errors.append("solver.lower.mip_gap must be in [0, 1)")
        for stage, cfg in s.stages.items():
            if cfg.time_limit_s <= 0:
                errors.append(f"solver.stages[{stage}].time_limit_s must be positive")
            if not 0 <= cfg.mip_gap < 1:
                errors.append(f"solver.stages[{stage}].mip_gap must be in [0, 1)")
        if s.upper.time_limit_s <= 0:
            errors.append("solver.upper.time_limit_s must be positive")
        if not 0 <= s.upper.mip_gap < 1:
            errors.append("solver.upper.mip_gap must be in [0, 1)")
        if errors:
            raise ValueError(
                "invalid params.yaml:\n  - " + "\n  - ".join(errors)
            )

    def validate_files(self) -> list[dict[str, Any]]:
        """Report existence of the external files referenced by the config.

        Returns a list of ``{"name", "path", "exists"}`` dicts.  Missing files
        are a warning, not an error: the MATLAB/CPLEX-only lower level may be
        run on another machine where the data root differs.
        """
        candidates = {
            "parameter_file_60kw": self.paths.parameter_file_60kw,
            "curve_150kw": self.paths.curve_150kw,
            "demand_parquet": self.paths.demand_parquet,
            "solver_script": self.paths.solver_script,
            "matlab_exe": self.paths.matlab_exe,
            "cplex_matlab": self.paths.cplex_matlab,
        }
        report = []
        for name, path in candidates.items():
            report.append(
                {
                    "name": name,
                    "path": None if path is None else str(path),
                    "exists": bool(path is not None and Path(path).exists()),
                }
            )
        return report


# --------------------------------------------------------------------------- #
#  Generic YAML -> dataclass coercion
# --------------------------------------------------------------------------- #
def _is_union(annotation: Any) -> bool:
    return typing.get_origin(annotation) in (typing.Union, types.UnionType)


def _coerce(annotation: Any, value: Any, where: str) -> Any:
    if _is_union(annotation):
        if value is None:
            return None
        for arg in typing.get_args(annotation):
            if arg is type(None):
                continue
            try:
                return _coerce(arg, value, where)
            except (TypeError, ValueError):
                continue
        raise TypeError(f"{where}: cannot interpret {value!r} as {annotation}")

    origin = typing.get_origin(annotation)
    if origin is list:
        if not isinstance(value, (list, tuple)):
            raise TypeError(f"{where}: expected a list, got {type(value).__name__}")
        (item_type,) = typing.get_args(annotation)
        return [_coerce(item_type, item, f"{where}[{i}]") for i, item in enumerate(value)]
    if origin is dict:
        if not isinstance(value, dict):
            raise TypeError(f"{where}: expected a mapping, got {type(value).__name__}")
        key_type, value_type = typing.get_args(annotation)
        return {
            _coerce(key_type, key, f"{where}.key"): _coerce(
                value_type, item, f"{where}[{key!r}]"
            )
            for key, item in value.items()
        }
    if dataclasses.is_dataclass(annotation):
        return _build(annotation, value, where)
    if annotation is bool:
        if isinstance(value, bool):
            return value
        raise TypeError(f"{where}: expected bool, got {value!r}")
    if annotation is float:
        return float(value)
    if annotation is int:
        if isinstance(value, bool) or int(value) != value:
            raise TypeError(f"{where}: expected integer, got {value!r}")
        return int(value)
    if annotation is str:
        return str(value)
    if annotation is Path:
        return Path(value)
    return value


def _build(cls: type, data: Any, where: str = "") -> Any:
    where = where or cls.__name__
    if not isinstance(data, dict):
        raise TypeError(f"{where}: expected a mapping, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = sorted(set(data) - known)
    if unknown:
        raise KeyError(f"{where}: unknown keys in params.yaml: {unknown}")
    missing = sorted(known - set(data))
    if missing:
        raise KeyError(f"{where}: missing keys in params.yaml: {missing}")
    return cls(**{name: _coerce(hints[name], data[name], f"{where}.{name}") for name in known})


def _optional_path(value: Any) -> Path | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = (REPO_ROOT / path)
    return path.resolve() if path.exists() else path


def _resolve_path(value: Any, base: Path) -> Path:
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = base / path
    return path


def _build_paths(data: dict[str, Any]) -> Paths:
    work_dir_raw = str(data.get("work_dir") or "").strip()
    work_dir = _resolve_path(work_dir_raw, REPO_ROOT) if work_dir_raw else REPO_ROOT
    work_dir = work_dir.resolve() if work_dir.exists() else work_dir

    data_root_raw = str(data.get("data_root") or "").strip()
    data_root = _resolve_path(data_root_raw, work_dir) if data_root_raw else work_dir / "data"
    data_root = data_root.resolve() if data_root.exists() else data_root

    files = data.get("data") or {}
    results = data.get("results") or {}

    return Paths(
        repo_root=work_dir,
        work_dir=work_dir,
        data_root=data_root,
        matlab_exe=_optional_path(data.get("matlab_exe")),
        cplex_matlab=_optional_path(data.get("cplex_matlab")),
        internal_data_root=_optional_path(data.get("internal_data_root")),
        internal_delivery_root=_optional_path(data.get("internal_delivery_root")),
        r3_clean_root=_optional_path(data.get("r3_clean_root")),
        duty_dir=_resolve_path(files.get("duty_dir", "representative_duty"), data_root),
        parameter_file_60kw=_resolve_path(
            files.get("parameter_file_60kw", "component_models/matlab_MIQP/code/0227.mat"),
            data_root,
        ),
        curve_150kw=_resolve_path(
            files.get("curve_150kw", "component_models/stack150/model/st150vb_hydrogen_curve.csv"),
            data_root,
        ),
        demand_parquet=_resolve_path(
            files.get("demand_parquet", "duty/R3_REP_TRIP_1S_DEMAND_raw_wgs84.parquet"),
            data_root,
        ),
        solver_script=_resolve_path(
            data.get("solver_script", "code/lower/solve_mixed_miqp_gap_native.m"),
            work_dir,
        ),
        lower_result_dir=_resolve_path(results.get("lower_result_dir", "results/lower"), work_dir),
        lower_status_dir=_resolve_path(results.get("lower_status_dir", "results/lower/status"), work_dir),
        lower_miqp_dir=_resolve_path(results.get("lower_miqp_dir", "results/lower/miqp"), work_dir),
        upper_state_dir=_resolve_path(results.get("upper_state_dir", "results/upper/state"), work_dir),
        upper_cases_dir=_resolve_path(results.get("upper_cases_dir", "results/upper/cases"), work_dir),
        upper_results_dir=_resolve_path(results.get("upper_results_dir", "results/upper/results"), work_dir),
        upper_cache_dir=_resolve_path(results.get("upper_cache_dir", "results/upper/cache"), work_dir),
        deliverables_dir=_resolve_path(results.get("deliverables_dir", "results/deliverables"), work_dir),
    )


# --------------------------------------------------------------------------- #
#  Public entry point
# --------------------------------------------------------------------------- #
def resolve_params_path(path: str | Path | None = None) -> Path:
    """Return the params.yaml path used by :func:`load_params`."""
    if path is None:
        path = os.environ.get(PARAMS_ENV_VAR)
    if path is None:
        return CONFIG_DIR / DEFAULT_PARAMS_FILENAME
    candidate = Path(path).expanduser()
    if candidate.is_dir():
        candidate = candidate / DEFAULT_PARAMS_FILENAME
    if not candidate.is_absolute():
        candidate = (Path.cwd() / candidate).resolve()
    return candidate




def _blank_slots(node: Any, prefix: str = "") -> list[str]:
    """Return paths of empty parameter slots (template mode)."""
    out: list[str] = []
    if isinstance(node, dict):
        for key, value in node.items():
            out.extend(_blank_slots(value, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(node, list):
        if not node:
            out.append(prefix + " (list)")
        else:
            for index, value in enumerate(node):
                out.extend(_blank_slots(value, f"{prefix}[{index}]"))
    elif node in (None, ""):
        out.append(prefix)
    return out


def load_params(path: str | Path | None = None, validate: bool = True) -> Params:
    """Load ``params.yaml`` into a typed :class:`Params` object.

    Parameters
    ----------
    path
        YAML file (or directory containing ``params.yaml``).  Defaults to the
        file next to this module, or ``$FCHEV_PARAMS`` when that is set.
    validate
        Run :meth:`Params.validate` after loading (default True).
    """
    params_path = resolve_params_path(path)
    if not params_path.is_file():
        raise FileNotFoundError(f"params file not found: {params_path}")
    with params_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    if not isinstance(raw, dict):
        raise TypeError(f"{params_path}: top level must be a mapping")
    slots = _blank_slots(raw)
    if slots:
        raise ValueError(
            "config/params.yaml is an empty parameter template. Fill every "
            "placeholder before running; first empty slots: " + ", ".join(slots[:8])
        )

    for required in ("meta", "paths", "study", "service", "prices", "battery",
                     "stack", "capacity_domain", "degradation", "accounting", "solver"):
        if required not in raw:
            raise KeyError(f"{params_path}: missing section {required!r}")

    params = Params(
        meta=_build(Meta, raw["meta"]),
        paths=_build_paths(raw["paths"]),
        study=_build(Study, raw["study"]),
        service=_build(Service, raw["service"]),
        prices=_build(Prices, raw["prices"]),
        battery=_build(Battery, raw["battery"]),
        stack=_build(Stack, raw["stack"]),
        capacity_domain=_build(CapacityDomain, raw["capacity_domain"]),
        degradation=_build(Degradation, raw["degradation"]),
        accounting=_build(Accounting, raw["accounting"]),
        solver=_build(Solver, raw["solver"]),
    )
    if validate:
        params.validate()
    return params


def count_parameters(params_path: str | Path | None = None) -> dict[str, int]:
    """Count configurable parameters in params.yaml (leaf parameters / keys / sections).

    A "leaf parameter" is any scalar value or complete list; mappings are
    descended into.  Used by ``python config/load_params.py``.
    """
    path = resolve_params_path(params_path)
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    leaves = 0
    keys = 0

    def walk(node: Any) -> None:
        nonlocal leaves
        if isinstance(node, dict):
            for value in node.values():
                walk(value)
        elif isinstance(node, list) and node and all(
            not isinstance(item, (dict, list)) for item in node
        ):
            leaves += 1
        elif isinstance(node, list):
            for item in node:
                walk(item)
        else:
            leaves += 1

    def count_keys(node: Any) -> None:
        nonlocal keys
        if isinstance(node, dict):
            keys += len(node)
            for value in node.values():
                count_keys(value)
        elif isinstance(node, list):
            for item in node:
                count_keys(item)

    walk(raw)
    count_keys(raw)
    return {
        "leaf_parameters": leaves,
        "mapping_keys": keys,
        "top_level_sections": len(raw),
    }


if __name__ == "__main__":
    import json

    loaded = load_params()
    print(json.dumps(
        {
            "params_file": str(resolve_params_path()),
            "repo_root": str(loaded.paths.repo_root),
            "data_root": str(loaded.paths.data_root),
            "kwh_per_string": loaded.kwh_per_string,
            "kw_per_string": loaded.kw_per_string,
            "counts": count_parameters(),
        },
        indent=2,
    ))
    print("\nfile check:")
    for item in loaded.validate_files():
        mark = "OK      " if item["exists"] else "MISSING "
        print(f"  {mark} {item['name']:24s} {item['path']}")
