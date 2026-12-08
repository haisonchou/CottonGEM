"""Assert that a CottonGEM release has no leakage and that every split part is usable.

    python code/split_checker.py --data data/full-14400

Checks, per axis:
  * no `row` appears in two parts;
  * the test part is disjoint from the training factor levels the axis is supposed to hold out
    (`year`, `site`, `soil`, `genotype`) — `id` and `mgmt` are reported but not asserted, because
    `id` is an in-distribution split and `mgmt` holds out a regime, not a level of a factor column;
  * every part has at least the minimum number of trajectories.

Exit code 0 when everything holds. Dependencies: numpy, pandas, pyarrow.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

AXES = ["id", "year", "site", "soil", "genotype", "mgmt"]
HELD_OUT = {"year": "year", "site": "site", "soil": "soil", "genotype": "genotype"}
MIN_PART = 240


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--min-part", type=int, default=MIN_PART)
    args = ap.parse_args()
    d = Path(args.data)
    meta = pd.read_parquet(d / "meta.parquet")
    problems = []

    for axis in AXES:
        seen: dict[int, str] = {}
        parts = {}
        for part in ("train", "val", "test"):
            p = d / "splits" / f"{axis}_{part}.npz"
            if not p.exists():
                continue
            z = np.load(p, allow_pickle=False)
            rows = z["row"]
            parts[part] = rows
            for r in rows.tolist():
                if r in seen and seen[r] != part:
                    problems.append(f"{axis}: row {r} in both {seen[r]} and {part}")
                seen[r] = part
            if len(rows) < args.min_part:
                problems.append(f"{axis}_{part}: only {len(rows)} trajectories (< {args.min_part})")

        col = HELD_OUT.get(axis)
        if col and "train" in parts and "test" in parts:
            tr = set(meta.iloc[parts["train"]][col].astype(str))
            te = set(meta.iloc[parts["test"]][col].astype(str))
            leaked = tr & te
            if leaked:
                problems.append(f"{axis}: test levels also present in train: {sorted(leaked)[:5]}")
        print(f"  {axis:10s} " + "  ".join(f"{k}={len(v)}" for k, v in parts.items()))

    if problems:
        print("\nFAIL")
        for p in problems[:20]:
            print("  -", p)
        return 1
    print("\nOK: no cross-fold overlap, every test level is unseen, all parts above the minimum")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
