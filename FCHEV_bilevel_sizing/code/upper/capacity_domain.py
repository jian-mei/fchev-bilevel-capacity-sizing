# -*- coding: utf-8 -*-
# =============================================================================
# Provenance
#   Source : D:\paper_data\FCHEV\Energy_Integrated_Revision_20261206\
#            FINAL_LIFECYCLE_RESEARCH_DELIVERY\18_REPRODUCIBLE_SOURCE_CODE\
#            capacity_domain.py
#   Copied : 2026-12-06 (github_release_20261206)
#   Changes: every case constant (168S topology, cell power/energy, Np bounds,
#            Np step, peak power, 60/150 kW ratings, legal architectures) is
#            now read from config/params.yaml through config/load_params.py.
# =============================================================================
"""Frozen legal discrete capacity domain of the design case (570 points at 30 t).

This is a self-contained enumeration of the domain definition used by the
capacity sizing engine, so that a reader can reproduce the exact 570-point grid
from the delivered data without running any solver.

Source of the rule (internal, read-only):
  13_SIZING_ENGINE_20261128/code/sizing_base.py  L60-93
      NP_BOUNDS       = {..., 30: (75, 320), ...}
      PEAK_KW         = params.capacity_domain.peak_power_kw
      KW_PER_STRING   = 168 * 40 W / 1000 = 6.72 kW
      np_min_for(m, a, b) = ceil( max(0, PEAK_KW[m] - (60a + 150b)) / KW_PER_STRING / 5 ) * 5
      domain(m): for each (a, b) with a+b in 1..4 and not (a,b)==(5,0):
                    lo = max(NP_BOUNDS[m][0], np_min_for(m, a, b))
                    Np in range(lo, hi + 1, 5)

Result: 14 architectures x an arch-specific Np grid with step 5 up to 320 = **570 points**.
NOTE: the grid step is 5, not 1.  An "integer step 1" enumeration was never executed and is
not part of any delivered claim.  All these values are parameters in config/params.yaml.

Usage:  python capacity_domain.py [mass]
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_DIR = _REPO_ROOT / "config"
if str(_CONFIG_DIR) not in sys.path:
    sys.path.insert(0, str(_CONFIG_DIR))

from load_params import load_params  # noqa: E402

_P = load_params()

CELLS_PER_STRING = _P.battery.cells_per_string
P_CELL_W = _P.battery.cell_power_max_w
KW_PER_STRING = _P.kw_per_string
KWH_PER_STRING = _P.kwh_per_string
NOMINAL_V = _P.battery.cell_nominal_v
CAPACITY_AH = _P.battery.cell_capacity_ah

NP_BOUNDS = {int(mass): (int(b[0]), int(b[1])) for mass, b in _P.battery.np.bounds.items()}
NP_STEP = int(_P.battery.np.step)
PEAK_KW = {int(mass): float(v) for mass, v in _P.capacity_domain.peak_power_kw.items()}
LEGAL_ARCHS = list(_P.capacity_domain.legal_archs)
MAX_TOTAL_STACKS = int(_P.capacity_domain.max_total_stacks)
EXPECTED_POINTS_M30 = int(_P.capacity_domain.expected_points_m30)
RATING_KW = [float(v) for v in _P.stack.ratings_kw]
DEFAULT_MASS = int(_P.study.default_mass_t)


def arch_components(arch):
    """'arch3_1' -> (3, 1) = (n60, n150)."""
    a, b = arch.replace("arch", "").split("_")
    return int(a), int(b)


def np_min_for(mass, n60, n150):
    fc_kw = RATING_KW[0] * n60 + RATING_KW[1] * n150
    need = max(0.0, PEAK_KW[mass] - fc_kw)
    return int(math.ceil(need / KW_PER_STRING / NP_STEP)) * NP_STEP


def domain(mass=DEFAULT_MASS):
    """Return [(arch, np), ...] - the frozen legal discrete capacity domain."""
    lo_g, hi = NP_BOUNDS[mass]
    out = []
    for n60 in range(0, MAX_TOTAL_STACKS + 1):
        for n150 in range(0, MAX_TOTAL_STACKS + 1):
            if not 1 <= n60 + n150 <= MAX_TOTAL_STACKS:
                continue
            lo = max(lo_g, np_min_for(mass, n60, n150))
            arch = f"arch{n60}_{n150}"
            for np_ in range(int(lo), hi + 1, NP_STEP):
                out.append((arch, np_))
    return out


def main(mass=DEFAULT_MASS):
    d = domain(mass)
    per_arch = {}
    for arch, np_ in d:
        per_arch.setdefault(arch, []).append(np_)
    print(f"{mass} t frozen discrete capacity domain: {len(d)} points, {len(per_arch)} architectures")
    print(f"{'arch':9s} {'FC kW':>6s} {'Np min':>6s} {'Np max':>6s} {'n points':>8s}")
    for arch in LEGAL_ARCHS:
        nps = per_arch[arch]
        a, b = arch_components(arch)
        print(f"{arch:9s} {RATING_KW[0]*a+RATING_KW[1]*b:6.0f} {min(nps):6d} {max(nps):6d} {len(nps):8d}")
    if mass == 30:
        assert len(d) == EXPECTED_POINTS_M30, (
            f"expected {EXPECTED_POINTS_M30} domain points, got {len(d)}"
        )
        assert len(per_arch) == len(LEGAL_ARCHS)
        print(f"\nVALIDATION: PASS ({EXPECTED_POINTS_M30} points, "
              f"{len(LEGAL_ARCHS)} architectures, Np step {NP_STEP})")
    return d


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_MASS)
