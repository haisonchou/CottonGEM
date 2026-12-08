"""Season-level features shared by the T3/T4 baselines.

Everything here is computed from the *observed* tensors (`y`, `p`, `yf`) plus `meta`, i.e. exactly
what a model would see at test time — no `g_traits`, no generating parameters.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .load import feature_names, load_split


def season_features(data_dir, axis: str, part: str) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """-> (features, targets g_traits, meta rows)"""
    tens, meta = load_split(data_dir, axis, part)
    names = feature_names(data_dir)
    yi = {n: i for i, n in enumerate(names["y"])}
    pi = {n: i for i, n in enumerate(names["p"])}
    yf_names = names["yf"]

    y = tens["y"]
    p = tens["p"]
    mask = tens["y_mask"][..., 0].astype(bool)

    def masked_max(arr, i):
        v = np.where(mask, arr[:, :, i], -np.inf)
        return v.max(1)

    def masked_sum(arr, i):
        return np.where(mask, arr[:, :, i], 0.0).sum(1)

    f = pd.DataFrame({
        # phenology / terminal sizes
        "lai_max": masked_max(y, yi["LAI"]),
        "agw_max": masked_max(y, yi["AGW"]),
        "boll_max": masked_max(y, yi["Boll"]),
        "dvs_end": np.where(mask, y[:, :, yi["dvs"]], np.nan).max(1),
        "theta_mean": masked_sum(y, yi["theta"]) / np.maximum(mask.sum(1), 1),
        # mechanism layer: season totals
        "fassim_sum": masked_sum(p, pi["Fassim"]),
        "tr_sum": masked_sum(p, pi["Tr"]),
        "trpot_sum": masked_sum(p, pi["Tr_pot"]),
        "radn_sum": masked_sum(p, pi["RadnInt"]),
        "rue_mean": masked_sum(p, pi["RueAct"]) / np.maximum(mask.sum(1), 1),
        "cover_max": masked_max(p, pi["CoverGreen"]),
        "fw_min": np.where(mask, p[:, :, pi["Fw"]], np.inf).min(1),
        # terminal table
        **{f"yf_{n}": tens["yf"][:, i] for i, n in enumerate(yf_names)},
        "season_len": mask.sum(1),
    })
    # static context (no genotype identity: T3 is a trait-recovery task, not a lookup)
    for c in ("site", "soil", "year", "mgmt"):
        f[c] = meta[c].to_numpy()
    f["lat"] = meta["lat"].to_numpy()
    f["lon"] = meta["lon"].to_numpy()
    f["alt"] = meta["alt"].to_numpy()
    return f, tens["g_traits"], meta
