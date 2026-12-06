#!/usr/bin/env python3
"""Report empty parameter slots in config/params.yaml (template mode)."""
from __future__ import annotations
from pathlib import Path
import yaml
ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "config" / "params.yaml"

def blanks(node, prefix=""):
    out = []
    if isinstance(node, dict):
        for k, v in node.items():
            out += blanks(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(node, list):
        if not node:
            out.append(prefix + " (list)")
        else:
            for i, v in enumerate(node):
                out += blanks(v, f"{prefix}[{i}]")
    elif node in (None, ""):
        out.append(prefix)
    return out

def main() -> int:
    raw = yaml.safe_load(PATH.read_text(encoding="utf-8"))
    empty = blanks(raw)
    print(f"empty parameter slots: {len(empty)}")
    for p in empty[:40]:
        print("  <fill>", p)
    if len(empty) > 40:
        print(f"  ... and {len(empty)-40} more")
    return 1 if empty else 0

if __name__ == "__main__":
    raise SystemExit(main())
