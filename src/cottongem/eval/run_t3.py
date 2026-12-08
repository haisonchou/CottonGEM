"""T3 baseline: recover the 8 genotype traits from observable trajectories.

Zero-shot protocol: the held-out genotype (`XLZ63`, the `genotype` test split) never appears in
training. Predictions are made per trajectory and then averaged over k environments of the same
genotype (k = 1/2/4/8), which is the calibration-cost curve reported in the paper.

    python -m cottongem.eval.run_t3 --data <release>/data/full-14400 --k 1 2 4 8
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
from .features import season_features
from .load import feature_names

CAT_COLS = ["site", "soil", "year", "mgmt"]

# What is observable decides what is identifiable. `full` includes the phenology dates, which pin the
# five thermal-time traits almost exactly; `yield-only` is the setting a forecast model actually faces.
SETTINGS = {
    "full": None,
    "no-phenology": ["yf_emergence_das", "yf_squaring_das", "yf_flowering_das", "yf_maturity_das",
                     "dvs_end", "season_len"],
    "yield-only": ["lai_max", "agw_max", "boll_max", "theta_mean", "fassim_sum", "tr_sum",
                   "trpot_sum", "radn_sum", "rue_mean", "cover_max", "fw_min",
                   "yf_emergence_das", "yf_squaring_das", "yf_flowering_das", "yf_maturity_das",
                   "yf_lai_max", "yf_height_cm", "dvs_end", "season_len"],
}


def _xy(f: pd.DataFrame):
    cat = f[CAT_COLS].astype(str)
    num = f.drop(columns=CAT_COLS).astype(float)
    return cat, num


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--k", nargs="+", type=int, default=[1, 2, 4, 8])
    ap.add_argument("--out", default="results")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--setting", default="full", choices=list(SETTINGS))
    ap.add_argument("--genotypes-per-env", type=int, default=0,
                    help="subsample the training design to K genotypes per environment (0 = all 11); "
                         "this is the design-rank manipulation behind Fig. 2")
    args = ap.parse_args()

    data_dir = Path(args.data)
    names = feature_names(data_dir)["g_traits"]

    tr_f, tr_t, tr_meta = season_features(data_dir, "genotype", "train")
    te_f, te_t, te_meta = season_features(data_dir, "genotype", "test")

    if args.genotypes_per_env:
        rng0 = np.random.default_rng(args.seed)
        keep = []
        for env, idx in tr_meta.groupby("env").groups.items():
            idx = np.asarray(idx)
            g = tr_meta.loc[idx, "genotype"].to_numpy()
            uniq_g = np.unique(g)
            pick = rng0.choice(uniq_g, size=min(args.genotypes_per_env, len(uniq_g)), replace=False)
            keep.append(idx[np.isin(g, pick)])
        keep = np.sort(np.concatenate(keep))
        tr_f = tr_f.iloc[keep].reset_index(drop=True)
        tr_t = tr_t[keep]

    drop = SETTINGS[args.setting]
    if drop:
        cols = [c for c in drop if c in tr_f.columns]
        tr_f = tr_f.drop(columns=cols)
        te_f = te_f.drop(columns=cols)

    cats = pd.concat([tr_f[CAT_COLS], te_f[CAT_COLS]]).astype(str)
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(cats)
    Xtr = np.hstack([enc.transform(tr_f[CAT_COLS].astype(str)),
                     tr_f.drop(columns=CAT_COLS).astype(float).to_numpy()])
    Xte = np.hstack([enc.transform(te_f[CAT_COLS].astype(str)),
                     te_f.drop(columns=CAT_COLS).astype(float).to_numpy()])

    preds = np.zeros_like(te_t)
    for j in range(tr_t.shape[1]):
        reg = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06,
                                            max_leaf_nodes=31, l2_regularization=1.0,
                                            early_stopping=True, random_state=args.seed)
        reg.fit(Xtr, tr_t[:, j])
        preds[:, j] = reg.predict(Xte)

    rng = np.random.default_rng(args.seed)
    groups = te_meta["env"].to_numpy()
    uniq = np.unique(groups)
    rows = []
    out = {"task": "T3", "setting": args.setting,
           "genotypes_per_env": args.genotypes_per_env or "all",
           "protocol": "zero-shot genotype, per-trajectory prediction averaged over k environments",
           "n_test": int(len(te_t)), "n_train": int(len(tr_t)), "traits": names, "curves": {}}
    for k in args.k:
        errs, rhos = [], []
        for _ in range(20):                       # 20 random environment draws per k
            pick = rng.choice(uniq, size=min(k, len(uniq)), replace=False)
            m = np.isin(groups, pick)
            avg = preds[m].mean(0, keepdims=True)  # one genotype -> one trait vector
            true = te_t[m][0]
            errs.append(float(np.mean(np.abs(avg[0] - true) / np.maximum(np.abs(true), 1e-9))))
            rhos.append(metrics.spearman(true, avg[0]))
        out["curves"][str(k)] = {"mape": round(float(np.mean(errs)), 4),
                                 "mape_sd": round(float(np.std(errs)), 4),
                                 "spearman": round(float(np.nanmean(rhos)), 4)}
        rows.append((k, out["curves"][str(k)]["mape"], out["curves"][str(k)]["spearman"]))

    # per-trait error at the largest k (one draw, for the appendix table)
    k = max(args.k)
    pick = rng.choice(uniq, size=min(k, len(uniq)), replace=False)
    m = np.isin(groups, pick)
    avg = preds[m].mean(0)
    true = te_t[m][0]
    out["per_trait_mape"] = {n: round(float(abs(a - t) / max(abs(t), 1e-9)), 4)
                             for n, a, t in zip(names, avg, true)}

    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / f"T3_trait_recovery_{args.setting}.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(f"setting={args.setting}")
    print(f"{'k':>3s} {'MAPE':>8s} {'sd':>7s} {'rho':>7s}")
    for k_, mape, rho in rows:
        print(f"{k_:3d} {mape:8.4f} {out['curves'][str(k_)]['mape_sd']:7.4f} {rho:7.3f}")
    print("per-trait MAPE @k=%d: %s" % (k, out["per_trait_mape"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
