"""Baselines for CottonGEM task T2 (season-end yield extrapolation).

    python -m cottongem.eval.run_baseline --data <release>/data/full-14400 --axis all --model gbdt
    python -m cottongem.eval.run_baseline --data ... --axis genotype --model mean

Writes one JSON per (axis, model) with the metric block defined in `schema`/`plan/02`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder

from . import metrics
from .load import feature_names, load_split, weather_summary

CAT_COLS = ["genotype", "site", "soil", "year", "mgmt"]
NUM_COLS = ["lat", "lon", "alt", "plausible", "native_soil",
            "tmax_mean", "tmin_mean", "srad_mean", "rain_sum", "et0_sum",
            "irrig_sum", "n_sum", "density_mean", "taw_mean"]


def build_xy(data_dir: Path, axis: str, part: str):
    tens, meta = load_split(data_dir, axis, part)
    names = feature_names(data_dir)["u"]
    wx = weather_summary(tens["u"], names)
    df = meta[["genotype", "site", "soil", "year", "mgmt", "lat", "lon", "alt",
               "plausible", "native_soil"]].reset_index(drop=True)
    df = pd.concat([df, wx], axis=1)
    df["plausible"] = df["plausible"].astype(float)
    df["native_soil"] = df["native_soil"].astype(float)
    y = tens["yf"][:, 0]          # seed cotton, kg/ha (decoded)
    return df, y


def fit_predict(train, test, model: str, seed: int = 0):
    Xtr, ytr = train
    Xte, yte = test
    if model == "mean":
        pred = np.full(len(yte), float(np.mean(ytr)))
        return pred
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    A = enc.fit_transform(Xtr[CAT_COLS])
    B = enc.transform(Xte[CAT_COLS])
    Xtr_n = np.hstack([A, Xtr[NUM_COLS].to_numpy(float)])
    Xte_n = np.hstack([B, Xte[NUM_COLS].to_numpy(float)])
    reg = HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
        min_samples_leaf=20, l2_regularization=1.0, early_stopping=True,
        validation_fraction=0.15, random_state=seed,
    )
    reg.fit(Xtr_n, ytr)
    return reg.predict(Xte_n)


def _sanitize(obj):
    """JSON has no NaN/Infinity: turn them into null so the files load anywhere."""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


def git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=Path(__file__).resolve().parents[3],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="path to data/full-14400 (or core-2880)")
    ap.add_argument("--axis", default="all")
    ap.add_argument("--model", default="gbdt", choices=["mean", "gbdt", "both"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    data_dir = Path(args.data)
    axes = ["id", "year", "site", "soil", "genotype", "mgmt"] if args.axis == "all" else [args.axis]
    models = ["mean", "gbdt"] if args.model == "both" else [args.model]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for axis in axes:
        tr = build_xy(data_dir, axis, "train")
        te = build_xy(data_dir, axis, "test")
        for model in models:
            t0 = time.time()
            pred = fit_predict(tr, te, model, args.seed)
            m = metrics.score(te[1], pred)
            rec = {"task": "T2", "axis": axis, "model": model, "seed": args.seed,
                   "n_train": int(len(tr[1])), "n_test": int(len(te[1])),
                   "metrics": m, "runtime_s": round(time.time() - t0, 1),
                   "git_sha": git_sha(), "data": str(data_dir)}
            name = f"T2_{axis}_{model}.json"
            (out_dir / name).write_text(json.dumps(_sanitize(rec), indent=2), encoding="utf-8")
            rows.append((axis, model, m["nrmse"], m["r2"], m["bias"], m["spearman"],
                         rec["runtime_s"]))

    print(f"{'axis':10s} {'model':6s} {'NRMSE':>7s} {'R2':>7s} {'bias':>8s} {'rho':>6s} {'sec':>6s}")
    for r in rows:
        print(f"{r[0]:10s} {r[1]:6s} {r[2]:7.4f} {r[3]:7.4f} {r[4]:8.1f} {r[5]:6.3f} {r[6]:6.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
