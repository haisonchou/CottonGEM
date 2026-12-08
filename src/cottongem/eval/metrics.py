"""Metrics used by the CottonGEM benchmark (pure numpy; no scipy dependency)."""
from __future__ import annotations

import numpy as np


def rmse(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.sqrt(np.mean((yhat - y) ** 2)))


def mae(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.mean(np.abs(yhat - y)))


def nrmse(y, yhat) -> float:
    y = np.asarray(y, float)
    return rmse(y, yhat) / float(np.mean(y))


def r2(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    ss_res = float(((yhat - y) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def bias(y, yhat) -> float:
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.mean(yhat - y))


def ccc(y, yhat) -> float:
    """Lin's concordance correlation coefficient — penalises bias and scale, not just rank."""
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    if y.var() < 1e-12 or yhat.var() < 1e-12:
        return float("nan")
    cov = float(np.cov(y, yhat, ddof=0)[0, 1])
    return 2 * cov / (y.var() + yhat.var() + (y.mean() - yhat.mean()) ** 2)


def spearman(y, yhat) -> float:
    """Spearman rho without scipy: Pearson on ranks (average ranks for ties)."""
    def rank(a):
        a = np.asarray(a, float)
        order = a.argsort()
        r = np.empty(len(a), float)
        r[order] = np.arange(len(a), dtype=float)
        # average ranks over ties
        _, inv, counts = np.unique(a, return_inverse=True, return_counts=True)
        sums = np.zeros(len(counts))
        np.add.at(sums, inv, r)
        return (sums / counts)[inv]
    ry, rh = rank(y), rank(yhat)
    if np.std(ry) < 1e-12 or np.std(rh) < 1e-12:   # constant predictions (e.g. the mean baseline)
        return float("nan")
    return float(np.corrcoef(ry, rh)[0, 1])


def regret(y, yhat, groups) -> float:
    """Mean relative regret of picking the predicted-best option within each group."""
    y, yhat, groups = np.asarray(y, float), np.asarray(yhat, float), np.asarray(groups)
    out = []
    for g in np.unique(groups):
        m = groups == g
        if m.sum() < 2:
            continue
        best = y[m].max()
        if abs(best) < 1e-9:
            continue
        pick = y[m][int(np.argmax(yhat[m]))]
        out.append((best - pick) / best)
    return float(np.mean(out)) if out else float("nan")


def param_relative_error(true, pred) -> np.ndarray:
    true, pred = np.asarray(true, float), np.asarray(pred, float)
    return np.abs(pred - true) / np.maximum(np.abs(true), 1e-9)


def picp(y, lo, hi) -> float:
    y, lo, hi = np.asarray(y, float), np.asarray(lo, float), np.asarray(hi, float)
    return float(np.mean((y >= lo) & (y <= hi)))


def bootstrap_ci(values, groups, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Environment-level bootstrap CI for the mean of `values` grouped by `groups`."""
    rng = np.random.default_rng(seed)
    values, groups = np.asarray(values, float), np.asarray(groups)
    uniq = np.unique(groups)
    means = []
    for _ in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        means.append(np.mean(np.concatenate([values[groups == g] for g in pick])))
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def score(y, yhat, groups=None) -> dict:
    out = {"n": int(len(y)), "rmse": rmse(y, yhat), "nrmse": nrmse(y, yhat),
           "mae": mae(y, yhat), "r2": r2(y, yhat), "bias": bias(y, yhat),
           "ccc": ccc(y, yhat), "spearman": spearman(y, yhat)}
    if groups is not None:
        out["regret"] = regret(y, yhat, groups)
    return out
