# -*- coding: utf-8 -*-
# =============================================================================
# Provenance
#   Source : D:\paper_data\FCHEV\Audit\Representative_Duty_20261201\
#            capacity_source\system_life_objective.py
#   Copied : 2026-12-06 (github_release_20261206)
#   Changes: Pei degradation coefficients, battery SOH-loss fit, EOL SOH loss,
#            stack operating thresholds, 168S battery topology, prices and
#            capital constants are read from config/params.yaml via
#            config/load_params.py.
# =============================================================================
from __future__ import annotations

import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_DIR = _REPO_ROOT / "config"
if str(_CONFIG_DIR) not in sys.path:
    sys.path.insert(0, str(_CONFIG_DIR))

from load_params import load_params  # noqa: E402

_P = load_params()

# Pei et al. (2008) operating-mode SOH-loss coefficients.  The YAML stores them
# in the PERCENT convention of the source table; /100 converts to SOH fractions.
_PEI = _P.degradation.pei
BATTERY_DEGRADATION_SLOPE_PER_A = float(_P.degradation.battery.slope_per_a)
BATTERY_DEGRADATION_INTERCEPT = float(_P.degradation.battery.intercept)
FC_LOAD_DEGRADATION_PER_FRACTION = float(_PEI.load_per_fraction_percent) / 100.0
FC_START_DEGRADATION = float(_PEI.start_percent) / 100.0
FC_LOW_LOAD_DEGRADATION_PER_HOUR = float(_PEI.low_load_per_hour_percent) / 100.0
FC_HIGH_LOAD_DEGRADATION_PER_HOUR = float(_PEI.high_load_per_hour_percent) / 100.0
FC_LOW_LOAD_KW = {float(rating): float(cfg.low_load_kw)
                  for rating, cfg in _P.stack.profiles.items()}
FC_HIGH_LOAD_KW = {float(rating): float(cfg.high_load_kw)
                   for rating, cfg in _P.stack.profiles.items()}
FC_MINIMUM_ON_KW = {float(rating): float(cfg.min_on_kw)
                    for rating, cfg in _P.stack.profiles.items()}
EOL_SOH_LOSS = float(_P.degradation.eol_soh_loss)
CELLS_PER_STRING = int(_P.battery.cells_per_string)

_REFERENCE_PRICES = _P.price()


@dataclass(frozen=True)
class SystemLifeObjectiveConfig:
    hydrogen_price_cny_per_kg: float = float(_REFERENCE_PRICES.h2_cny_per_kg)
    eol_soh_loss: float = EOL_SOH_LOSS
    include_hydrogen: bool = bool(_P.accounting.include_hydrogen)
    initial_battery_soh: float = float(_P.accounting.initial_battery_soh)
    system_replacement_cost_cny: float | None = _P.accounting.system_replacement_cost_cny
    fc_price_cny_per_kw: float = float(_REFERENCE_PRICES.fc_cny_per_kw)
    battery_price_cny_per_kwh: float = float(_REFERENCE_PRICES.battery_cny_per_kwh)
    battery_cell_energy_kwh: float = (
        float(_P.battery.cell_nominal_v) * float(_P.battery.cell_capacity_ah) / 1000.0
    )
    soh_scale: float = float(_P.accounting.soh_scale)
    fc_degradation_scale: float = 1.0
    battery_degradation_scale: float = 1.0

    def validate(self) -> None:
        if self.hydrogen_price_cny_per_kg < 0:
            raise ValueError("hydrogen price must be non-negative")
        if not 0 < self.eol_soh_loss < 1:
            raise ValueError("eol_soh_loss must be in (0,1)")
        if not 0 < self.initial_battery_soh <= 1:
            raise ValueError("initial_battery_soh must be in (0,1]")
        if self.soh_scale <= 0:
            raise ValueError("soh_scale must be positive")
        if self.fc_degradation_scale <= 0:
            raise ValueError("fc_degradation_scale must be positive")
        if self.battery_degradation_scale <= 0:
            raise ValueError(
                "battery_degradation_scale must be positive"
            )
        if (
            self.system_replacement_cost_cny is not None
            and self.system_replacement_cost_cny <= 0
        ):
            raise ValueError("system replacement cost must be positive")


def _append_rows(
    rows: list[dict[int, float]],
    rhs: list[float],
    terms: dict[int, float],
    bound: float,
) -> None:
    rows.append({int(key): float(value) for key, value in terms.items()})
    rhs.append(float(bound))


def _rows_to_matrix(
    rows: list[dict[int, float]],
    rhs: list[float],
    nvars: int,
) -> tuple[csr_matrix, np.ndarray]:
    rr: list[int] = []
    cc: list[int] = []
    data: list[float] = []
    for row_index, row in enumerate(rows):
        for column, value in row.items():
            if value:
                rr.append(row_index)
                cc.append(column)
                data.append(value)
    matrix = coo_matrix(
        (data, (rr, cc)), shape=(len(rows), nvars)
    ).tocsr()
    return matrix, np.asarray(rhs, dtype=float)


def _gross_terms(
    model: dict[str, Any],
    profiles: dict[float, Any],
    stack_index: int,
    block: int,
) -> dict[int, float]:
    stack_type = float(np.asarray(model["stackTypesKW"]).ravel()[stack_index])
    profile = profiles[stack_type]
    offsets = np.asarray(
        model["offsets"]["stackVariableOffsets"], dtype=int
    ).ravel()
    segment_count = profile.segment_count
    base = int(offsets[stack_index]) + block * (
        2 * segment_count + 2
    )
    lambda_base = base + 1 + segment_count
    return {
        lambda_base + node: float(profile.power_nodes_kw[node])
        for node in range(len(profile.power_nodes_kw))
    }


def _on_index(
    model: dict[str, Any],
    profiles: dict[float, Any],
    stack_index: int,
    block: int,
) -> int:
    stack_types = np.asarray(model["stackTypesKW"]).ravel()
    stack_type = float(stack_types[stack_index])
    offsets = np.asarray(
        model["offsets"]["stackVariableOffsets"], dtype=int
    ).ravel()
    return int(offsets[stack_index]) + block * (
        2 * profiles[stack_type].segment_count + 2
    )


def _segment_indices(
    model: dict[str, Any],
    profiles: dict[float, Any],
    stack_index: int,
    block: int,
) -> list[int]:
    stack_types = np.asarray(model["stackTypesKW"]).ravel()
    stack_type = float(stack_types[stack_index])
    profile = profiles[stack_type]
    offsets = np.asarray(
        model["offsets"]["stackVariableOffsets"], dtype=int
    ).ravel()
    base = int(offsets[stack_index]) + block * (
        2 * profile.segment_count + 2
    )
    return [
        base + 1 + segment
        for segment in range(profile.segment_count)
    ]


def default_system_replacement_cost(
    model: dict[str, Any],
    config: SystemLifeObjectiveConfig,
) -> float:
    stack_types = np.asarray(model["stackTypesKW"], dtype=float).ravel()
    fuel_cell_cost = float(
        np.sum(stack_types) * config.fc_price_cny_per_kw
    )
    battery_np = int(np.asarray(model["batteryNp"]).ravel()[0])
    battery_cost = (
        CELLS_PER_STRING
        * battery_np
        * config.battery_price_cny_per_kwh
        * config.battery_cell_energy_kwh
    )
    return float(fuel_cell_cost + battery_cost)


def minimum_soh_transition(
    initial_fc_soh: np.ndarray | list[float],
    initial_battery_soh: float,
    loss_fc: np.ndarray | list[float],
    loss_battery: float,
) -> dict[str, Any]:
    """Evaluate the start/terminal minimum-SOH contract on a fixed trace."""
    initial_fc_array = np.asarray(
        initial_fc_soh, dtype=float
    ).ravel()
    terminal_fc_array = initial_fc_array - np.asarray(
        loss_fc, dtype=float
    ).ravel()
    initial_terminal = (
        float(initial_battery_soh) - float(loss_battery)
    )
    initial_minimum = float(
        min(initial_fc_array.min(), initial_battery_soh)
    )
    terminal_minimum = float(
        min(terminal_fc_array.min(), initial_terminal)
    )
    return {
        "initialMinimumSOH": initial_minimum,
        "terminalMinimumSOH": terminal_minimum,
        "systemDSOH": initial_minimum - terminal_minimum,
        "initialLimiter": (
            "BATTERY"
            if float(initial_battery_soh) <= initial_fc_array.min()
            else "FC_STACK"
        ),
        "terminalLimiter": (
            "BATTERY"
            if initial_terminal <= terminal_fc_array.min()
            else "FC_STACK"
        ),
        "terminalFCSOH": terminal_fc_array.tolist(),
        "terminalBatterySOH": initial_terminal,
    }


def add_system_life_objective(
    model: dict[str, Any],
    profiles: dict[float, Any],
    config: SystemLifeObjectiveConfig | None = None,
    initial_fc_soh: np.ndarray | list[float] | None = None,
) -> dict[str, Any]:
    """Replace the additive stack/battery ageing objective by system lifetime.

    The added optimization variables are:

    * absolute battery current;
    * battery SOH loss per block;
    * absolute FC gross-power change per stack/block;
    * FC start event indicators;
    * FC low-load and high-load exposure terms, represented by the
      pre-existing power-segment binaries rather than new binaries;
    * total SOH loss per FC stack;
    * one system SOH-loss epigraph variable.

    Initial and terminal minimum SOH are treated separately, because the
    minimum-SOH component at the beginning need not be the minimum-SOH
    component at the end:

        initialMin = min_i SOH_i(0)
        terminalMin = min_i [SOH_i(0) - loss_i]
        systemLoss = initialMin - terminalMin
                   = max_i [loss_i + initialMin - SOH_i(0)]

    The epigraph below enforces this identity without selecting one fixed
    component for both endpoints.
    """
    config = config or SystemLifeObjectiveConfig()
    config.validate()
    scale = float(config.soh_scale)
    stack_types = np.asarray(
        model["stackTypesKW"], dtype=float
    ).ravel()
    n_stacks = len(stack_types)
    n_blocks = int(np.asarray(model["nBlocks"]).ravel()[0])
    battery_np = int(np.asarray(model["batteryNp"]).ravel()[0])
    if initial_fc_soh is None:
        initial_fc_soh_array = np.ones(n_stacks, dtype=float)
    else:
        initial_fc_soh_array = np.asarray(
            initial_fc_soh, dtype=float
        ).ravel()
        if len(initial_fc_soh_array) != n_stacks:
            raise ValueError(
                "initial_fc_soh must contain one value per FC stack"
            )
    if np.any(initial_fc_soh_array <= 0) or np.any(
        initial_fc_soh_array > 1
    ):
        raise ValueError("initial FC SOH values must be in (0,1]")
    initial_minimum_soh = float(
        min(
            initial_fc_soh_array.min(),
            config.initial_battery_soh,
        )
    )
    block_seconds = np.asarray(
        model["blockSeconds"], dtype=float
    ).ravel()
    battery_mass_cells = CELLS_PER_STRING * battery_np
    battery_current_per_kw = float(
        np.asarray(model["originCurrentP10APerW"]).ravel()[0]
        * 1000.0
        / battery_mass_cells
    )

    n_old = int(np.asarray(model["offsets"]["variableCount"]).ravel()[0])
    battery_abs_start = n_old
    battery_loss_start = battery_abs_start + n_blocks
    change_start = battery_loss_start + n_blocks
    start_start = change_start + n_stacks * n_blocks
    stack_loss_start = start_start + n_stacks * n_blocks
    system_loss_index = stack_loss_start + n_stacks
    n_new = system_loss_index + 1

    lower = np.r_[
        np.asarray(model["lb"], dtype=float),
        np.zeros(n_new - n_old),
    ]
    upper = np.r_[
        np.asarray(model["ub"], dtype=float),
        np.full(n_new - n_old, np.inf),
    ]
    ctype = list(
        np.asarray(model["ctype"]).astype(str).ravel()
    ) + ["C"] * (n_new - n_old)
    integer_variables = {
        index
        for index, value in enumerate(ctype)
        if value == "B"
    }

    battery_loss_upper_per_block = max(
        BATTERY_DEGRADATION_SLOPE_PER_A * _P.battery.cell_current_max_a
        + BATTERY_DEGRADATION_INTERCEPT,
        0.0,
    ) * config.battery_degradation_scale
    max_battery_loss = float(
        battery_loss_upper_per_block
        * block_seconds.sum()
        * scale
    )
    max_stack_loss = 0.0
    for stack_type in stack_types:
        profile = profiles[float(stack_type)]
        load_max = float(
            profile.power_nodes_kw.max()
            / (
                FC_HIGH_LOAD_KW[float(stack_type)]
                - FC_LOW_LOAD_KW[float(stack_type)]
            )
            * FC_LOAD_DEGRADATION_PER_FRACTION
        )
        stack_max = float(
            (
                load_max
                + FC_START_DEGRADATION
                + FC_LOW_LOAD_DEGRADATION_PER_HOUR
                * block_seconds.max()
                / 3600.0
                + FC_HIGH_LOAD_DEGRADATION_PER_HOUR
                * block_seconds.max()
                / 3600.0
            )
            * config.fc_degradation_scale
            * n_blocks
            * scale
        )
        max_stack_loss = max(max_stack_loss, stack_max)

    equality_rows: list[dict[int, float]] = []
    equality_rhs: list[float] = []
    inequality_rows: list[dict[int, float]] = []
    inequality_rhs: list[float] = []

    for block in range(n_blocks):
        abs_index = battery_abs_start + block
        loss_index = battery_loss_start + block
        battery_power_index = (
            int(
                np.asarray(model["offsets"]["batteryP"]).ravel()[0]
            )
            + block
        )
        current_coefficient = battery_current_per_kw
        lower[abs_index] = 0.0
        upper[abs_index] = float(_P.battery.cell_current_max_a)
        lower[loss_index] = 0.0
        upper[loss_index] = max(
            battery_loss_upper_per_block
            * block_seconds[block]
            * scale,
            1e-15,
        )
        _append_rows(
            inequality_rows,
            inequality_rhs,
            {
                abs_index: -1.0,
                battery_power_index: current_coefficient,
            },
            0.0,
        )
        _append_rows(
            inequality_rows,
            inequality_rhs,
            {
                abs_index: -1.0,
                battery_power_index: -current_coefficient,
            },
            0.0,
        )
        _append_rows(
            inequality_rows,
            inequality_rhs,
            {
                loss_index: -1.0,
                abs_index: (
                    BATTERY_DEGRADATION_SLOPE_PER_A
                    * config.battery_degradation_scale
                    * block_seconds[block]
                    * scale
                ),
            },
            -BATTERY_DEGRADATION_INTERCEPT
            * config.battery_degradation_scale
            * block_seconds[block]
            * scale,
        )

    for stack_index, stack_type in enumerate(stack_types):
        profile = profiles[float(stack_type)]
        high_load_kw = FC_HIGH_LOAD_KW[float(stack_type)]
        low_load_kw = FC_LOW_LOAD_KW[float(stack_type)]
        stack_rated_kw = float(profile.power_nodes_kw.max())
        stack_loss_terms: dict[int, float] = {}
        for block in range(n_blocks):
            change_index = (
                change_start + stack_index * n_blocks + block
            )
            start_index = (
                start_start + stack_index * n_blocks + block
            )
            on_index = _on_index(
                model, profiles, stack_index, block
            )
            segment_indices = _segment_indices(
                model, profiles, stack_index, block
            )
            gross = _gross_terms(
                model, profiles, stack_index, block
            )
            previous_gross = (
                _gross_terms(
                    model, profiles, stack_index, block - 1
                )
                if block > 0
                else {}
            )
            previous_on = (
                _on_index(
                    model, profiles, stack_index, block - 1
                )
                if block > 0
                else None
            )
            lower[change_index] = 0.0
            upper[change_index] = max(
                stack_rated_kw,
                profile.ramp_kw_per_s * block_seconds[block],
            )
            lower[start_index] = 0.0
            upper[start_index] = 1.0

            change_terms = {
                change_index: -1.0,
                **gross,
                **{
                    column: -value
                    for column, value in previous_gross.items()
                },
            }
            _append_rows(
                inequality_rows,
                inequality_rhs,
                change_terms,
                0.0,
            )
            _append_rows(
                inequality_rows,
                inequality_rhs,
                {
                    change_index: -1.0,
                    **{column: -value for column, value in gross.items()},
                    **previous_gross,
                },
                0.0,
            )

            start_terms = {start_index: -1.0, on_index: 1.0}
            if previous_on is not None:
                start_terms[previous_on] = -1.0
            _append_rows(
                inequality_rows,
                inequality_rhs,
                start_terms,
                0.0,
            )

            load_contribution = (
                FC_LOAD_DEGRADATION_PER_FRACTION
                / (high_load_kw - low_load_kw)
            )
            stack_loss_terms[change_index] = (
                load_contribution
                * config.fc_degradation_scale
            )
            stack_loss_terms[start_index] = (
                FC_START_DEGRADATION
                * config.fc_degradation_scale
            )
            stack_loss_terms[segment_indices[0]] = (
                FC_LOW_LOAD_DEGRADATION_PER_HOUR
                * config.fc_degradation_scale
                * block_seconds[block]
                / 3600.0
            )
            for segment, column in enumerate(segment_indices):
                if (
                    float(profile.power_nodes_kw[segment])
                    >= high_load_kw
                ):
                    stack_loss_terms[column] = (
                        FC_HIGH_LOAD_DEGRADATION_PER_HOUR
                        * config.fc_degradation_scale
                        * block_seconds[block]
                        / 3600.0
                    )

        stack_loss_index = stack_loss_start + stack_index
        lower[stack_loss_index] = 0.0
        upper[stack_loss_index] = max(max_stack_loss, 1e-12)
        equality_rows.append(
            {
                stack_loss_index: 1.0,
                **{
                    column: -scale * value
                    for column, value in stack_loss_terms.items()
                },
            }
        )
        equality_rhs.append(0.0)
        _append_rows(
            inequality_rows,
            inequality_rhs,
            {
                stack_loss_index: 1.0,
                system_loss_index: -1.0,
            },
            (
                initial_fc_soh_array[stack_index]
                - initial_minimum_soh
            )
            * scale,
        )

    lower[system_loss_index] = 0.0
    upper[system_loss_index] = max(
        max_battery_loss, max_stack_loss, 1e-12
    )
    _append_rows(
        inequality_rows,
        inequality_rhs,
        {
            **{
                battery_loss_start + block: 1.0
                for block in range(n_blocks)
            },
            system_loss_index: -1.0,
        },
        (
            config.initial_battery_soh - initial_minimum_soh
        )
        * scale,
    )

    extra_eq, extra_eq_rhs = _rows_to_matrix(
        equality_rows, equality_rhs, n_new
    )
    extra_ineq, extra_ineq_rhs = _rows_to_matrix(
        inequality_rows, inequality_rhs, n_new
    )
    old_eq = csr_matrix(model["Aeq"])
    old_ineq = csr_matrix(model["Aineq"])
    aeq = vstack(
        [
            hstack(
                [
                    old_eq,
                    csr_matrix(
                        (old_eq.shape[0], n_new - n_old)
                    ),
                ],
                format="csr",
            ),
            extra_eq,
        ],
        format="csr",
    )
    aineq = vstack(
        [
            hstack(
                [
                    old_ineq,
                    csr_matrix(
                        (old_ineq.shape[0], n_new - n_old)
                    ),
                ],
                format="csr",
            ),
            extra_ineq,
        ],
        format="csr",
    )
    beq = np.r_[np.asarray(model["beq"]).ravel(), extra_eq_rhs]
    bineq = np.r_[
        np.asarray(model["bineq"]).ravel(), extra_ineq_rhs
    ]

    replacement_cost = (
        float(config.system_replacement_cost_cny)
        if config.system_replacement_cost_cny is not None
        else default_system_replacement_cost(model, config)
    )
    c = np.r_[np.zeros(n_new)]
    old_c = np.asarray(model["c"], dtype=float).ravel()
    c[:n_old] = (
        config.hydrogen_price_cny_per_kg / 1000.0 * old_c
        if config.include_hydrogen
        else 0.0
    )
    c[system_loss_index] = replacement_cost / scale
    old_H = csr_matrix(model["H"])
    if old_H.nnz:
        raise ValueError(
            "The current V6 builder is linear; a nonzero existing H "
            "matrix is not expected."
        )
    H = csr_matrix((n_new, n_new))

    model = dict(model)
    model.update(
        {
            "H": H,
            "c": c,
            "Aeq": aeq,
            "beq": beq,
            "Aineq": aineq,
            "bineq": bineq,
            "lb": lower,
            "ub": upper,
            "ctype": np.asarray(ctype),
            "objective": "h2_system_life",
            "systemLifeObjective": {
                **{
                    key: value
                    for key, value in asdict(config).items()
                    if value is not None
                },
                "initialFCSOH": initial_fc_soh_array.tolist(),
                "initialMinimumSOH": initial_minimum_soh,
                "systemReplacementCostCNY": replacement_cost,
                "sohScale": scale,
                "equation": (
                    "hydrogenCNY + systemReplacementCostCNY "
                    "* (initialMinimumSOH-terminalMinimumSOH)"
                ),
                "systemLossIndex": int(system_loss_index),
                "batteryAbsStart": int(battery_abs_start),
                "batteryLossStart": int(battery_loss_start),
                "changeStart": int(change_start),
                "startStart": int(start_start),
                "stackLossStart": int(stack_loss_start),
                "stackLossCount": int(n_stacks),
                "extendedVariableCount": int(n_new),
            },
        }
    )
    return model


def set_component_sum_objective(
    model: dict[str, Any],
    config: SystemLifeObjectiveConfig,
) -> dict[str, Any]:
    """Replace max-system ageing by sum-of-component ageing costs."""
    specification = model["systemLifeObjective"]
    scale = float(specification["sohScale"])
    stack_types = np.asarray(
        model["stackTypesKW"], dtype=float
    ).ravel()
    battery_np = int(
        np.asarray(model["batteryNp"]).ravel()[0]
    )
    c = np.asarray(model["c"], dtype=float).copy()
    c[int(specification["systemLossIndex"])] = 0.0
    stack_loss_start = int(specification["stackLossStart"])
    for stack_index, stack_type in enumerate(stack_types):
        c[stack_loss_start + stack_index] = (
            float(stack_type)
            * config.fc_price_cny_per_kw
            / scale
        )
    battery_replacement_cost = (
        CELLS_PER_STRING
        * battery_np
        * config.battery_price_cny_per_kwh
        * config.battery_cell_energy_kwh
    )
    battery_loss_start = int(specification["batteryLossStart"])
    battery_loss_end = (
        battery_loss_start
        + int(np.asarray(model["nBlocks"]).ravel()[0])
    )
    c[battery_loss_start:battery_loss_end] = (
        battery_replacement_cost / scale
    )
    model = dict(model)
    model["c"] = c
    model["objective"] = "component_sum_life"
    model["systemLifeObjective"] = {
        **specification,
        "objectiveMode": "component_sum_life",
        "equation": (
            "hydrogenCNY + sum_j(FC_j cost*dSOH_j) "
            "+ battery cost*dSOH_battery"
        ),
    }
    return model


def extract_system_life_values(
    model: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, float]:
    specification = model["systemLifeObjective"]
    x = np.asarray(result["x"], dtype=float).ravel()
    scale = float(specification["sohScale"])
    system_loss = float(
        x[specification["systemLossIndex"]]
    ) / scale
    battery_loss = float(
        x[
            specification["batteryLossStart"] :
            specification["batteryLossStart"] + int(
                np.asarray(model["nBlocks"]).ravel()[0]
            )
        ].sum()
    ) / scale
    stack_losses = np.asarray(
        [
            x[index] / scale
            for index in range(
                specification["stackLossStart"],
                specification["stackLossStart"]
                + specification["stackLossCount"],
            )
        ],
        dtype=float,
    )
    initial_fc = np.asarray(
        specification["initialFCSOH"], dtype=float
    ).ravel()
    initial_battery = float(
        specification["initial_battery_soh"]
    )
    initial_minimum = float(
        specification["initialMinimumSOH"]
    )
    battery_relative_loss = (
        battery_loss + initial_minimum - initial_battery
    )
    stack_relative_loss = (
        stack_losses + initial_minimum - initial_fc
    )
    return {
        "systemDSOH": system_loss,
        "initialMinimumSOH": initial_minimum,
        "terminalMinimumSOH": float(
            specification["initialMinimumSOH"] - system_loss
        ),
        "batteryDSOH": battery_loss,
        "stackDSOHMaximum": float(stack_losses.max()),
        "stackDSOH": stack_losses.tolist(),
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
