"""Load CottonGEM splits and decode the standardized tensors back to physical units."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

TENSOR_KEYS = ("gid", "env", "envm", "mgmt", "sowing_day", "harvest_day",
               "y_mask", "p_mask", "x0", "c", "s", "g_traits", "row", "t_rel",
               "stage_daily", "crop_alive")


def decode(arr: np.ndarray, spec: dict) -> np.ndarray:
    """Invert the per-column standardization (and log1p where it was applied)."""
    out = arr.astype(np.float64) * np.asarray(spec["std"]) + np.asarray(spec["mean"])
    for c in spec.get("log1p_cols", []):
        out[..., c] = np.sign(out[..., c]) * np.expm1(np.abs(out[..., c]))
    return out


def load_norms(data_dir: str | Path) -> dict:
    data_dir = Path(data_dir)
    return {p.stem: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted((data_dir / "norms").glob("*.json"))}


def load_split(data_dir: str | Path, axis: str, part: str) -> tuple[dict, pd.DataFrame]:
    """One released split -> (decoded tensors, the matching rows of meta.parquet)."""
    data_dir = Path(data_dir)
    z = np.load(data_dir / "splits" / f"{axis}_{part}.npz", allow_pickle=False)
    norms = load_norms(data_dir).get(axis, {})
    out = {k: z[k] for k in TENSOR_KEYS if k in z.files}
    for k in ("u", "y", "p", "yf", "s", "g_traits"):
        if k not in z.files:
            continue
        out[k] = decode(z[k], norms[k]) if k in norms else z[k]
    meta = pd.read_parquet(data_dir / "meta.parquet").iloc[z["row"]].reset_index(drop=True)
    return out, meta


def feature_names(data_dir: str | Path) -> dict:
    return json.loads((Path(data_dir) / "feature_names.json").read_text(encoding="utf-8"))


def weather_summary(u: np.ndarray, names: list[str]) -> pd.DataFrame:
    """Season-level aggregates of the driver tensor (u is already decoded)."""
    idx = {n: i for i, n in enumerate(names)}
    cols = {
        "tmax_mean": u[:, :, idx["tmax"]].mean(1),
        "tmin_mean": u[:, :, idx["tmin"]].mean(1),
        "srad_mean": u[:, :, idx["srad"]].mean(1),
        "rain_sum": u[:, :, idx["rain"]].sum(1),
        "et0_sum": u[:, :, idx["et0"]].sum(1),
        "irrig_sum": u[:, :, idx["irrigation"]].sum(1),
        "n_sum": u[:, :, idx["N_applied"]].sum(1),
        "density_mean": u[:, :, idx["density"]].mean(1),
        "taw_mean": u[:, :, idx["taw"]].mean(1),
    }
    return pd.DataFrame(cols)
