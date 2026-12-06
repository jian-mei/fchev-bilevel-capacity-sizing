# -*- coding: utf-8 -*-
# =============================================================================
# Provenance
#   New entry point added for the github_release_20261206 package.  It wires
#   config/params.yaml -> code/upper/lifecycle_econ.py so the corrected
#   lifecycle-equivalent objective can be evaluated from per-trip ledgers
#   without editing any case value in the code.
# =============================================================================
"""Evaluate the lifecycle-equivalent objective F for one capacity design.

Upper level of the bilevel sizing study.  The core objective lives in
``lifecycle_econ.evaluate`` (FC life budget is formed natively as
``B_fc = D_max * L_fc_bar * FC_LIFE_SCALE``).

Trip-ledger CSV format (one row per representative trip; produced by the
lower-level solve or by lifecycle aggregation)::

    q,duration_s,distance_km,hydrogen_kg,stack_loss,battery_pwl_loss
    0.031,1200,12.4,0.81,"[1.2e-6, 0.9e-6]",4.1e-7

``stack_loss`` is a JSON list with one SOH-loss quantity per installed stack;
a semicolon-separated list ("1.2e-6;0.9e-6") is also accepted.

Usage
-----
    # list the frozen 570-point legal capacity domain for 30 t
    python code/upper/run_case.py --domain --mass 30

    # evaluate F for arch0_1, Np=145, 2025 prices
    python code/upper/run_case.py --mass 30 --scenario 2025 \
        --arch arch0_1 --np 145 --trips-csv ledgers_30t.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

_CODE_ROOT = Path(__file__).resolve().parents[1]
_REPO_ROOT = _CODE_ROOT.parent
for _search in (_REPO_ROOT / "config", Path(__file__).resolve().parent):
    if str(_search) not in sys.path:
        sys.path.insert(0, str(_search))

from load_params import load_params  # noqa: E402
import capacity_domain  # noqa: E402
import lifecycle_econ as LE  # noqa: E402


def parse_stack_loss(text: str) -> list[float]:
    text = (text or "").strip()
    if not text:
        return []
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = [item for item in text.replace(";", ",").split(",") if item.strip()]
    if isinstance(value, (int, float)):
        value = [value]
    return [float(v) for v in value]


def read_trip_rows(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"no trip rows in {path}")
    required = {"q", "duration_s", "distance_km", "hydrogen_kg", "stack_loss"}
    missing = required - set(rows[0])
    if missing:
        raise KeyError(f"{path} is missing columns: {sorted(missing)}")
    out = []
    for row in rows:
        out.append(
            {
                "q": float(row["q"]),
                "duration_s": float(row["duration_s"]),
                "distance_km": float(row["distance_km"]),
                "hydrogen_kg": float(row["hydrogen_kg"]),
                "stack_loss": parse_stack_loss(row["stack_loss"]),
                "battery_pwl_loss": float(row.get("battery_pwl_loss") or 0.0),
            }
        )
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=None,
                        help="params.yaml path (default: <repo>/config/params.yaml)")
    parser.add_argument("--mass", type=int, default=None)
    parser.add_argument("--scenario", default=None,
                        help="price scenario, e.g. 2025 or 2030")
    parser.add_argument("--arch", default=None, help="e.g. arch0_1")
    parser.add_argument("--np", dest="np_", type=int, default=None,
                        help="battery parallel strings Np")
    parser.add_argument("--trips-csv", default=None,
                        help="per-trip ledger CSV used to evaluate F")
    parser.add_argument("--domain", action="store_true",
                        help="print the legal discrete capacity domain")
    parser.add_argument("--out", default=None,
                        help="optional JSON output path")
    args = parser.parse_args(argv)

    params = load_params(args.config)
    mass = args.mass if args.mass is not None else params.study.default_mass_t
    scenario = args.scenario or params.study.reference_price_scenario

    # With no design/ledger arguments, fall back to listing the legal domain.
    if not args.domain and args.trips_csv is None and args.arch is None and args.np_ is None:
        args.domain = True

    if args.domain:
        points = capacity_domain.domain(mass)
        per_arch: dict[str, list[int]] = {}
        for arch, np_ in points:
            per_arch.setdefault(arch, []).append(np_)
        summary = {
            "mass_t": mass,
            "n_points": len(points),
            "np_step": int(params.battery.np.step),
            "architectures": {
                arch: {"np_min": min(nps), "np_max": max(nps), "n_points": len(nps)}
                for arch, nps in per_arch.items()
            },
        }
        print(json.dumps(summary, indent=2))
        if args.out:
            payload = {
                "mass_t": mass,
                "n_points": len(points),
                "np_step": int(params.battery.np.step),
                "points": [{"arch": arch, "np": np_} for arch, np_ in points],
            }
            Path(args.out).write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return 0

    if args.trips_csv is None or args.arch is None or args.np_ is None:
        parser.error("--trips-csv, --arch and --np are required unless --domain is used")
    if args.arch not in params.capacity_domain.arch_types:
        parser.error(f"unknown architecture {args.arch!r}")
    if scenario not in params.prices.values:
        parser.error(f"unknown price scenario {scenario!r}; "
                     f"choose from {sorted(params.prices.values)}")

    types = params.arch_kw(args.arch)
    trip_rows = read_trip_rows(Path(args.trips_csv))
    n_stack = len(trip_rows[0]["stack_loss"])
    if n_stack != len(types):
        raise ValueError(
            f"architecture {args.arch} has {len(types)} stacks but the ledger "
            f"rows carry {n_stack} per-stack SOH losses"
        )
    result = LE.evaluate_from_trip_rows(
        trip_rows, types, args.np_, scenario,
        D_max_km=params.service.distance_km,
    )
    result["mass_t"] = mass
    result["arch"] = args.arch
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
