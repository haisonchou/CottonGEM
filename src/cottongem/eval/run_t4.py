"""T4 baseline: rank the six management regimes within each (genotype, environment) cell.

Training uses only M1-M4 (the `mgmt` train split), so M5/M6 are unseen regimes at ranking time —
that is the counterfactual part of the task. Reported per cell: Spearman over the six regimes,
top-1 accuracy, and relative regret of the predicted-best regime.

    python -m cottongem.eval.run_t4 --data <release>/data/full-14400
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder

from . import metrics
from .load import decode, feature_names, load_norms, load_split, weather_summary

CAT_COLS = ["genotype", "site", "soil", "year", "mgmt"]
NUM_COLS = ["lat", "lon", "alt", "plausible", "native_soil",
            "tmax_mean", "tmin_mean", "srad_mean", "rain_sum", "et0_sum",
            "irrig_sum", "n_sum", "density_mean", "taw_mean"]


def frame(data_dir: Path, axis: str, part: str):
    tens, meta = load_split(data_dir, axis, part)
    wx = weather_summary(tens["u"], feature_names(data_dir)["u"])
    df = meta[["genotype", "site", "soil", "year", "mgmt", "lat", "lon", "alt",
               "plausible", "native_soil"]].reset_index(drop=True)
    df = pd.concat([df, wx], axis=1)
    df["plausible"] = df["plausible"].astype(float)
    df["native_soil"] = df["native_soil"].astype(float)
    return df, tens["yf"][:, 0], tens["row"], meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="gbdt", choices=["gbdt", "ridge"])
    ap.add_argument("--mgmt", default="onehot", choices=["onehot", "numeric"],
                    help="onehot cannot extrapolate to an unseen regime; numeric can")
    args = ap.parse_args()
    data_dir = Path(args.data)

    tr_x, tr_y, _, _ = frame(data_dir, "mgmt", "train")

    # rebuild the full table from the release's genotype_full.npz
    import numpy as _np
    z = _np.load(data_dir / "genotype_full.npz", allow_pickle=False)
    norms = load_norms(data_dir).get("id", {})
    u = decode(z["u"], norms["u"])
    yf = decode(z["yf"], norms["yf"])
    meta = pd.read_parquet(data_dir / "meta.parquet")
    wx = weather_summary(u, feature_names(data_dir)["u"])
    df = meta[["genotype", "site", "soil", "year", "mgmt", "lat", "lon", "alt",
               "plausible", "native_soil"]].reset_index(drop=True)
    df = pd.concat([df, wx], axis=1)
    df["plausible"] = df["plausible"].astype(float)
    df["native_soil"] = df["native_soil"].astype(float)
    y = yf[:, 0]

    cats = [c for c in CAT_COLS if not (c == "mgmt" and args.mgmt == "numeric")]
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(df[cats].astype(str))

    def mat(d):
        return np.hstack([enc.transform(d[cats].astype(str)), d[NUM_COLS].to_numpy(float)])

    train_mask = np.isin(meta["management"], ["M1_d12_n100", "M2_d12_n450", "M3_d18_n250", "M4_d24_n100"])
    if args.model == "gbdt":
        reg = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06, max_leaf_nodes=31,
                                            l2_regularization=1.0, early_stopping=True,
                                            validation_fraction=0.15, random_state=args.seed)
    else:
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        reg = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    reg.fit(mat(df[train_mask]), y[train_mask])
    pred = reg.predict(mat(df))

    groups = (meta["gid"].astype(str) + "|" + meta["env"].astype(str)).to_numpy()
    rows = []
    for g in np.unique(groups):
        m = groups == g
        if m.sum() < 6:
            continue
        rows.append({"g": g, "n": int(m.sum()),
                     "spearman": metrics.spearman(y[m], pred[m]),
                     "regret": metrics.regret(y[m], pred[m], np.zeros(m.sum())),
                     "top1": float(np.argmax(pred[m]) == np.argmax(y[m])),
                     "best_is_unseen": bool(np.argmax(y[m]) in (4, 5))})  # M5/M6 = mgmt idx 4/5
    r = pd.DataFrame(rows)

    out = {
        "task": "T4", "model": args.model, "mgmt_features": args.mgmt,
        "protocol": "rank 6 management regimes per (genotype, env); trained on M1-M4 only",
        "n_groups": int(len(r)),
        "spearman_mean": round(float(r["spearman"].mean()), 4),
        "top1_accuracy": round(float(r["top1"].mean()), 4),
        "regret_mean": round(float(r["regret"].mean()), 4),
        "regret_p90": round(float(r["regret"].quantile(0.9)), 4),
        "groups_whose_best_is_unseen": int(r["best_is_unseen"].sum()),
        "top1_when_best_seen": round(float(r.loc[~r.best_is_unseen, "top1"].mean()), 4),
        "spearman_when_best_unseen": round(float(r.loc[r.best_is_unseen, "spearman"].mean()), 4),
        "regret_when_best_unseen": round(float(r.loc[r.best_is_unseen, "regret"].mean()), 4),
    }
    Path(args.out).mkdir(parents=True, exist_ok=True)
    tag = f"T4_mgmt_ranking_{args.model}_{args.mgmt}"
    (Path(args.out) / f"{tag}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    r.to_csv(Path(args.out) / f"{tag}_groups.csv", index=False)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
