# -*- coding: utf-8 -*-
# =============================================================================
# Provenance
#   Source : D:\paper_data\FCHEV\Energy_Integrated_Revision_20261206\
#            FINAL_LIFECYCLE_RESEARCH_DELIVERY\18_REPRODUCIBLE_SOURCE_CODE\
#            lifecycle_solve.py
#   Copied : 2026-12-06 (github_release_20261206)
#   Changes: state/case/result roots, default threads / time limits / MIP gaps /
#            MIP emphasis / start policy and the price endpoints are read from
#            config/params.yaml via config/load_params.py instead of being
#            hard-coded.  The internal r3_clean worker package is NOT shipped;
#            set paths.r3_clean_root in params.yaml to point at it.
# =============================================================================
"""Lifecycle-objective capacity PILOT/FULL solver (external job; frozen lower model).

Runs the frozen main-B lower model for NEW capacity designs (1/2/3-stack architectures that
were never solved before) on the corrected intervalr3 canonical duty, 2025/2030 price
scenarios, bounded native MIP with the established strict r3 gate.  This is a SUPPLEMENTARY
solve for the new upper objective; the lower MIQP itself is unchanged.

Requires the internal R3 worker package (``r3_common`` / ``r3_solve_worker``); set
``paths.r3_clean_root`` in ``config/params.yaml`` to its directory.  Those modules are not
part of this public release because they wrap the licensed MATLAB/CPLEX production solver.

Stages:
  lc_pilot : screening subset (few trips) to rank a broad (arch,np) grid
  lc_full  : full 38-trip populations for finalists
State rows: <state_dir>/<stage>/TRIPS_s<shard>.jsonl (resumable).

Usage:
    python lifecycle_solve.py --cfg cases.json --stage lc_full_2025 [--shard 0 --shards 1]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_DIR = _REPO_ROOT / "config"
if str(_CONFIG_DIR) not in sys.path:
    sys.path.insert(0, str(_CONFIG_DIR))

from load_params import load_params  # noqa: E402

_P = load_params()

_R3_ROOT = _P.paths.r3_clean_root
if _R3_ROOT is not None:
    sys.path.insert(0, str(_R3_ROOT))
try:
    import r3_common as X            # noqa: E402
    import r3_solve_worker as W      # noqa: E402
except ImportError as exc:  # pragma: no cover - depends on user-provided path
    raise ImportError(
        "lifecycle_solve.py requires the internal r3_clean worker package "
        "(r3_common.py / r3_solve_worker.py), which is not shipped in this public "
        "release.  Point paths.r3_clean_root in config/params.yaml at a copy of it."
    ) from exc

STATE = _P.paths.upper_state_dir
CASES = _P.paths.upper_cases_dir
RESULTS = _P.paths.upper_results_dir

DEFAULT_STAGE = "lc_pilot"


def _stage_defaults(stage: str) -> dict:
    """Default solver settings for a stage (config/params.yaml solver.stages)."""
    if stage in _P.solver.stages:
        return {
            "threads": _P.solver.stages[stage].threads,
            "timelimit": _P.solver.stages[stage].time_limit_s,
            "gap": _P.solver.stages[stage].mip_gap,
            "mip_emphasis": _P.solver.stages[stage].mip_emphasis,
            "start_policy": _P.solver.stages[stage].start_policy,
        }
    base = _P.solver.stages[DEFAULT_STAGE]
    return {
        "threads": base.threads,
        "timelimit": base.time_limit_s,
        "gap": base.mip_gap,
        "mip_emphasis": base.mip_emphasis,
        "start_policy": base.start_policy,
    }


def read_cfg(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_cases(cfg: dict, stage: str) -> list:
    defaults = _stage_defaults(stage)
    rows = {int(r["k"]): r for r in X.rows30()["rows"]}
    ks = cfg.get("trips_k")
    if ks is None:
        ks = list(rows)  # all canonical trips of the stage population
    ks = [int(k) for k in ks if int(k) in rows]
    endpoints = cfg.get("endpoints", list(_P.study.default_available_scenarios))
    out = []
    for design in cfg["designs"]:
        arch = design["arch"]
        npv = int(design["np"])
        for ep in endpoints:
            for k in ks:
                row = rows[k]
                out.append({
                    "case_key": f"lc|{arch}|Np{npv}|{ep}|k{k:02d}",
                    "stage": stage, "input": "r3", "arch": arch, "np": npv,
                    "endpoint": ep, "prices": X.price_of(ep), "row": row,
                    "threads": int(cfg.get("threads", defaults["threads"])),
                    "timelimit": float(cfg.get("timelimit", defaults["timelimit"])),
                    "gap": float(cfg.get("gap", defaults["gap"])),
                    "mip_emphasis": int(cfg.get("mip_emphasis", defaults["mip_emphasis"])),
                    "start_effort": 0,
                    "start_policy": cfg.get("start_policy", defaults["start_policy"]),
                    "case_dir": str(CASES / stage / arch / f"Np{npv}" / ep / f"k{k:02d}"),
                })
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", required=True)
    ap.add_argument("--stage", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args(argv)
    cfg = read_cfg(Path(args.cfg))
    cases = build_cases(cfg, args.stage)
    todo = [c for i, c in enumerate(cases) if i % args.shards == args.shard]
    state_dir = STATE / args.stage
    state_dir.mkdir(parents=True, exist_ok=True)
    out_path = state_dir / f"TRIPS_s{args.shard:02d}.jsonl"
    done = set()
    if out_path.is_file():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                if r.get("gate_pass"):
                    done.add(r["case_key"])
            except Exception:  # noqa: BLE001
                pass
    print(f"stage {args.stage} shard {args.shard}: {len(todo)} cases "
          f"({len(done)} done)", flush=True)
    n_new = n_ok = 0
    for c in todo:
        if c["case_key"] in done:
            continue
        t0 = time.time()
        try:
            row = W.run_one(c)
        except Exception as exc:  # noqa: BLE001
            row = {"case_key": c["case_key"], "stage": args.stage,
                   "gate_pass": False, "error": "EXC: " + repr(exc)[:200]}
        W.append_row(out_path, row)
        n_new += 1
        n_ok += int(bool(row.get("gate_pass")))
        print(f"{c['case_key']} pass={row.get('gate_pass')} "
              f"err={row.get('error')} t={round(time.time()-t0,1)}", flush=True)
    print(f"shard {args.shard} finished: {n_ok}/{n_new} new pass", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
