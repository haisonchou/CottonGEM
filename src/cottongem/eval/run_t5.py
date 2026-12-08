"""T5: conservation / physical-consistency audit of predicted trajectories.

Reads the per-axis predictions dumped by `run_t1 --save-pred` and asks the question a pure RMSE
benchmark cannot: does the predicted trajectory respect the physics the simulator obeys?

Checks (per day, inside the valid window):
  LAI  < 0                     leaf area cannot be negative
  AGW  < 0                     biomass cannot be negative
  Boll > AGW                   bolls are part of above-ground biomass
  Lint + Seed + Bur > Boll     the three boll fractions cannot exceed the boll
  dvs decreasing               development is monotone in thermal time
  theta outside [0, 2]         volumetric water content is bounded

Then a deterministic repair (clip negatives, cap children at their parent) and the RMSE cost of
repair — a model that needs a large repair is admitting it never learned the constraints.

    python -m cottongem.eval.run_t5 --pred results/pred --out results
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import metrics

NAMES = ["dvs", "theta", "LAI", "AGW", "Boll", "Lint", "Seed", "Bur"]
I = {n: i for i, n in enumerate(NAMES)}
TOL = 1e-6


def check(pred: np.ndarray, mask: np.ndarray) -> dict:
    m = mask.astype(bool)
    p = pred
    v = {}
    lai = p[:, :, I["LAI"]]
    agw = p[:, :, I["AGW"]]
    boll = p[:, :, I["Boll"]]
    lint, seed, bur = p[:, :, I["Lint"]], p[:, :, I["Seed"]], p[:, :, I["Bur"]]
    dvs = p[:, :, I["dvs"]]
    theta = p[:, :, I["theta"]]

    v["lai_negative"] = float(((lai < -TOL) & m).sum() / m.sum())
    v["agw_negative"] = float(((agw < -TOL) & m).sum() / m.sum())
    v["boll_gt_agw"] = float(((boll > agw + TOL) & m).sum() / m.sum())
    v["children_gt_boll"] = float((((lint + seed + bur) > boll + 1e-3) & m).sum() / m.sum())
    v["theta_out_of_range"] = float((((theta < 0) | (theta > 2)) & m).sum() / m.sum())
    d = np.diff(dvs, axis=1)
    md = m[:, 1:] & m[:, :-1]
    v["dvs_decreasing"] = float(((d < -1e-6) & md).sum() / max(md.sum(), 1))
    v["any_violation"] = float((
        ((lai < -TOL) | (agw < -TOL) | (boll > agw + TOL) | ((lint + seed + bur) > boll + 1e-3)
         | (theta < 0) | (theta > 2)) & m).sum() / m.sum())
    return v


def repair(pred: np.ndarray, mask: np.ndarray) -> np.ndarray:
    p = pred.copy()
    m = mask.astype(bool)[..., None]
    p[:, :, I["LAI"]] = np.maximum(p[:, :, I["LAI"]], 0.0)
    p[:, :, I["AGW"]] = np.maximum(p[:, :, I["AGW"]], 0.0)
    p[:, :, I["Boll"]] = np.clip(p[:, :, I["Boll"]], 0.0, p[:, :, I["AGW"]])
    total = p[:, :, I["Lint"]] + p[:, :, I["Seed"]] + p[:, :, I["Bur"]]
    scale = np.where(total > p[:, :, I["Boll"]], p[:, :, I["Boll"]] / np.maximum(total, 1e-9), 1.0)
    for n in ("Lint", "Seed", "Bur"):
        p[:, :, I[n]] = p[:, :, I[n]] * scale
    p[:, :, I["theta"]] = np.clip(p[:, :, I["theta"]], 0.0, 2.0)
    p[:, :, I["dvs"]] = np.maximum.accumulate(p[:, :, I["dvs"]], axis=1)
    return np.where(m, p, pred)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="directory with T1_<axis>_<model>.npz")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    rows, out = [], {}
    for f in sorted(Path(args.pred).glob("T1_*.npz")):
        z = np.load(f, allow_pickle=False)
        pred, truth, mask = z["pred"], z["truth"], z["mask"]
        axis = f.stem.split("_")[1]
        viol = check(pred, mask)
        fixed = repair(pred, mask)
        m = mask.astype(bool)
        rec = {"axis": str(axis), "violations": viol,
               "rmse_before": round(float(metrics.rmse(truth[m], pred[m])), 2),
               "rmse_after_repair": round(float(metrics.rmse(truth[m], fixed[m])), 2),
               "violations_after_repair": check(fixed, mask)["any_violation"]}
        out[str(axis)] = rec
        rows.append((axis, viol["any_violation"], viol["boll_gt_agw"], viol["children_gt_boll"],
                     viol["dvs_decreasing"], rec["rmse_before"], rec["rmse_after_repair"]))

    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "T5_conservation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"{'axis':10s} {'any%':>7s} {'Boll>AGW%':>10s} {'child>Boll%':>12s} {'dvs_down%':>10s} "
          f"{'RMSE':>8s} {'RMSE_fix':>9s}")
    for r in rows:
        print(f"{str(r[0]):10s} {100*r[1]:7.2f} {100*r[2]:10.2f} {100*r[3]:12.2f} "
              f"{100*r[4]:10.2f} {r[5]:8.2f} {r[6]:9.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
