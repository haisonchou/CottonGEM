"""Recompute the acceptance table of a CottonGEM release, from the released files only.

    python code/verify.py --data data/full-14400
    python code/verify.py --data data/core-2880

Exit code 0 when every check passes. Dependencies: numpy, pandas, pyarrow.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

AXES = ["id", "year", "site", "soil", "genotype", "mgmt"]
EXPECT = {
    "full-14400": {"n": 14400, "env": 200, "envm": 1200, "soils": 5, "site_soil": 40},
    "core-2880": {"n": 2880, "env": 40, "envm": 240, "soils": 5, "site_soil": None},
}


def decode(a: np.ndarray, spec: dict) -> np.ndarray:
    out = a.astype(np.float64) * np.asarray(spec["std"]) + np.asarray(spec["mean"])
    for c in spec.get("log1p_cols", []):
        out[..., c] = np.sign(out[..., c]) * np.expm1(np.abs(out[..., c]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="a release directory, e.g. data/full-14400")
    args = ap.parse_args()
    d = Path(args.data)
    if not (d / "genotype_full.npz").exists():
        raise SystemExit(f"{d} does not look like a release directory")

    exp = EXPECT.get(d.name, {})
    rows = []

    def add(item, target, got, ok):
        rows.append({"item": item, "target": str(target), "measured": str(got),
                     "verdict": "PASS" if ok else "FAIL"})

    z = np.load(d / "genotype_full.npz", allow_pickle=False)
    meta = pd.read_parquet(d / "meta.parquet")
    n = int(z["gid"].shape[0])
    add("rows", exp.get("n", n), n, n == exp.get("n", n))
    add("u shape", "(N,275,17)", z["u"].shape[1:], z["u"].shape[1:] == (275, 17))
    add("y shape", "(N,275,8)", z["y"].shape[1:], z["y"].shape[1:] == (275, 8))
    add("p shape", "(N,275,16)", z["p"].shape[1:], z["p"].shape[1:] == (275, 16))
    add("meta rows", n, len(meta), len(meta) == n)

    got = {"env": len(np.unique(z["env"])), "envm": len(np.unique(z["envm"])),
           "gid": len(np.unique(z["gid"])), "mgmt": len(np.unique(z["mgmt"]))}
    for k, v in got.items():
        add(f"index {k}", exp.get(k, v), v, v == exp.get(k, v))

    if exp.get("site_soil"):
        pairs = meta.groupby(["site", "soil"]).ngroups
        add("site x soil cells", exp["site_soil"], pairs, pairs == exp["site_soil"])

    span = (z["harvest_day"] - z["sowing_day"] + 1)
    mask_days = z["y_mask"][..., 0].sum(axis=1)
    add("mask == season length", True, bool(np.array_equal(mask_days, span)),
        bool(np.array_equal(mask_days, span)))

    spec = json.loads((d / "norms" / "id.json").read_text(encoding="utf-8"))["yf"]
    yf = decode(z["yf"], spec)
    if "seed_cotton_kg" in meta:
        err = float(np.abs(yf[:, 0] - meta["seed_cotton_kg"].to_numpy()).max())
        add("decode round-trip", "< 0.01 kg/ha", f"{err:.2e}", err < 0.01)

    overlap = 0
    for axis in AXES:
        seen: dict[int, str] = {}
        for part in ("train", "val", "test"):
            p = d / "splits" / f"{axis}_{part}.npz"
            if not p.exists():
                continue
            for r in np.load(p)["row"].tolist():
                if r in seen and seen[r] != part:
                    overlap += 1
                seen[r] = part
    add("cross-fold overlap", 0, overlap, overlap == 0)

    df = pd.DataFrame(rows)
    print(df.to_string(index=False))
    bad = int((df["verdict"] == "FAIL").sum())
    print(f"\n{len(df) - bad}/{len(df)} checks pass")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
