r"""tensors_v6: the v5 tensor schema with the soil profile CROSSED with the site.

v5 had soil == f(site), so `site` and `soil` were collinear and there was no genuine soil-OOD axis.
v6 runs every site under every profile (12 G x 8 sites x 5 soils x 5 years x 6 management = 14,400)
and indexes

    env  = (site, soil, year)          8 x 5 x 5 = 200
    envm = env x mgmt                            1,200

Everything else (channels, units, normalization, log1p columns, masks) is inherited from
`build_tensors_v5`, so a v5-trained loader runs unchanged apart from the index cardinalities.

Usage:
    python -m cpm.pipeline.build_tensors_v6                 # full 14,400
    python -m cpm.pipeline.build_tensors_v6 --limit 40      # smoke
    python -m cpm.pipeline.build_tensors_v6 --verify-only   # re-run the acceptance table
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .build_tensors_v5 import (  # noqa: F401  (re-exported for downstream)
    C_NAMES, DEFAULT_APSIM, G_TRAIT_NAMES, LOG1P_COLS, P_NAMES, S_NAMES, U_BASE,
    X0_NAMES, YF_NAMES, Y_NAMES, _decode, build_run, make_norm, stack_mat, stack_seq,
    standardize, write_npz,
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = ROOT / "data" / "tensors_v6"
SEED = 0
SPLIT_AXES = ("id", "year", "site", "soil", "genotype", "mgmt")


# --------------------------------------------------------------------------- #
# terminal table from the run log
# --------------------------------------------------------------------------- #
def load_table(jsonl: Path) -> pd.DataFrame:
    """`gxe_runs_*.jsonl` -> the per-tag terminal table v5 expects from gxe_table.csv."""
    rows = []
    for line in jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if not r.get("ok"):
            continue
        ph = r.get("phenology") or {}
        last = r.get("last") or {}
        peaks = r.get("peaks") or {}
        rows.append({
            "tag": r["tag"],
            "emergence": ph.get("emergence"), "squaring": ph.get("squaring"),
            "flowering": ph.get("flowering"), "cutout": ph.get("cutout"),
            "maturity": ph.get("maturity"),
            "emergence_das": last.get("em_das"), "squaring_das": last.get("sq_das"),
            "flowering_das": last.get("fl_das"), "maturity_das": last.get("mat_das"),
            "seed_cotton_kg": r.get("seed_cotton_kg"), "lint_kg": r.get("lint_kg"),
            "lint_pct": r.get("lint_pct"),
            "lai_max": peaks.get("lai_max"),
            # APSIM reports Plant.Height in mm; the tensor schema documents cm (tools/analyse.py /10)
            "height_cm": (peaks.get("height_max") or 0.0) / 10.0,
        })
    return pd.DataFrame(rows).set_index("tag")


# --------------------------------------------------------------------------- #
# splits
# --------------------------------------------------------------------------- #
def make_splits(meta: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """6 axes; `id` is grouped by envm so one environment never straddles folds."""
    n = len(meta)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)

    envm = meta["envm"].to_numpy()
    blocks = rng.permutation(np.unique(envm))
    n_tr = int(round(0.70 * len(blocks)))
    n_va = int(round(0.15 * len(blocks)))
    tr_b, va_b, te_b = blocks[:n_tr], blocks[n_tr:n_tr + n_va], blocks[n_tr + n_va:]

    soil = meta["soil"].to_numpy()
    splits: dict[str, dict[str, np.ndarray]] = {
        "id": {"train": idx[np.isin(envm, tr_b)],
               "val": idx[np.isin(envm, va_b)],
               "test": idx[np.isin(envm, te_b)]},
        "year": {"train": idx[meta["year"] <= 2022],
                 "val": idx[meta["year"] == 2023],
                 "test": idx[meta["year"] == 2024]},
        "site": {"train": idx[~meta["site"].isin(["SHZ", "KASH"])],
                 "val": idx[meta["site"] == "KASH"],
                 "test": idx[meta["site"] == "SHZ"]},
        # soil is now independent of site: every profile appears at every site
        "soil": {"train": idx[np.isin(soil, ["AKSU", "CHAN", "SHZ"])],
                 "val": idx[soil == "TUMX"],
                 "test": idx[soil == "BQZ"]},
        "genotype": {"train": idx[meta["genotype"] != "XLZ63"],
                     "val": None, "test": idx[meta["genotype"] == "XLZ63"]},
        "mgmt": {"train": idx[meta["management"].isin(["M1_d12_n100", "M2_d12_n450",
                                                       "M3_d18_n250", "M4_d24_n100"])],
                 "val": idx[meta["management"] == "M6_d18_n250_irr300"],
                 "test": idx[meta["management"] == "M5_d24_n450"]},
    }
    gtrain = splits["genotype"]["train"]
    pick = rng.choice(len(gtrain), size=int(round(0.15 * len(gtrain))), replace=False)
    pick = np.sort(pick)
    splits["genotype"]["val"] = np.sort(gtrain[pick])
    splits["genotype"]["train"] = np.sort(np.delete(gtrain, pick))
    return splits


# --------------------------------------------------------------------------- #
# variance decomposition (4 factors + residual, sequential SS)
# --------------------------------------------------------------------------- #
def anova(meta: pd.DataFrame, value: np.ndarray) -> dict:
    """Sequential (Type I) sums of squares for G, site, soil, year, mgmt."""
    y = np.asarray(value, np.float64)
    y = y - y.mean()

    def dummies(col: str) -> np.ndarray | None:
        cats = sorted(meta[col].unique())
        if len(cats) < 2:
            return None
        return np.stack([(meta[col].to_numpy() == c).astype(np.float64) for c in cats[1:]], 1)

    blocks = [("G", dummies("gid")), ("S", dummies("site")), ("Soil", dummies("soil")),
              ("Y", dummies("year")), ("M", dummies("mgmt"))]
    X = np.ones((len(meta), 1))
    ss_tot = float((y ** 2).sum())
    ss_prev = ss_tot          # residual SS of the intercept-only model (y is centred)
    out: dict[str, float] = {}
    for name, D in blocks:
        if D is None:           # single-level factor (smoke runs): no variance to explain
            out[name] = 0.0
            continue
        X = np.hstack([X, D])
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        ss_res = float((resid ** 2).sum())
        out[name] = round(100.0 * (ss_prev - ss_res) / ss_tot, 2)
        ss_prev = ss_res
    out["residual"] = round(100.0 * ss_prev / ss_tot, 2)
    out["R2"] = round(100.0 * (1.0 - ss_prev / ss_tot), 2)
    return out


def anova_env_r2(meta: pd.DataFrame, value: np.ndarray) -> float:
    """R² of a two-way fixed-effects model G + env + M (comparable with the v5 report)."""
    y = np.asarray(value, np.float64)
    y = y - y.mean()
    cols = [np.ones((len(meta), 1))]
    for col in ("gid", "env", "mgmt"):
        cats = sorted(meta[col].unique())[1:]
        cols.append(np.stack([(meta[col].to_numpy() == c).astype(np.float64) for c in cats], 1))
    X = np.hstack(cols)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    ss_res = float(((y - X @ beta) ** 2).sum())
    ss_tot = float((y ** 2).sum())
    return round(100.0 * (1.0 - ss_res / ss_tot), 2)


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def _resolve(root: Path, p: str) -> Path:
    """Absolute paths win; otherwise prefer CWD (if it exists there) over the APSIM root."""
    q = Path(p)
    if q.is_absolute():
        return q
    return q if q.exists() else root / q


def main() -> int:
    ap = argparse.ArgumentParser(description="APSIM GxE v6 (site x soil) -> tensors")
    ap.add_argument("--apsim-root", default=str(DEFAULT_APSIM))
    ap.add_argument("--design", default="configs/design_v6.json")
    ap.add_argument("--runs-dir", default="build/runs_v6")
    ap.add_argument("--runs-jsonl", default="results/gxe_runs_v6.jsonl")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args()

    root = Path(args.apsim_root)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.verify_only:
        meta = pd.read_parquet(out_dir / "meta.parquet")
        df = verify(out_dir, meta)
        print(df.to_string(index=False))
        return 0 if (df["verdict"] != "FAIL").all() else 1

    t0 = time.time()
    design = json.loads((root / args.design).read_text(encoding="utf-8-sig"))
    runs = design["runs"]
    if args.limit:
        runs = runs[:args.limit]
    table = load_table(_resolve(root, args.runs_jsonl))
    missing = [r["tag"] for r in runs if r["tag"] not in table.index]
    if missing:
        raise SystemExit(f"{len(missing)} runs missing from {args.runs_jsonl}, "
                         f"e.g. {missing[:3]} -- finish the simulation first")
    runs_dir = _resolve(root, args.runs_dir)
    from . import build_tensors_v5 as _v5
    _v5.RUNS_DIR = runs_dir          # build_run resolves <RUNS_DIR>/<tag>.db

    geno_order = list(dict.fromkeys(r["genotype"] for r in runs))
    site_order = list(dict.fromkeys(r["site"] for r in runs))
    soil_order = list(dict.fromkeys(r["soil"] for r in runs))
    year_order = sorted({r["year"] for r in runs})
    mgmt_order = list(dict.fromkeys(r["management"] for r in runs))
    GID = {g: i for i, g in enumerate(geno_order)}
    SI = {s: i for i, s in enumerate(site_order)}
    SO = {s: i for i, s in enumerate(soil_order)}
    from . import build_tensors_v5 as _v5
    _v5.SITE_INDEX = dict(SI)         # build_run reads the module-level site index
    MGMT = {m: i for i, m in enumerate(mgmt_order)}

    env_key = {(r["site"], r["soil"], r["year"]) for r in runs}
    env_order = sorted(env_key, key=lambda k: (SI[k[0]], SO[k[1]], k[2]))
    ENV = {k: i for i, k in enumerate(env_order)}

    met_cache: dict = {}
    soil_cache: dict = {}
    tensors, meta_rows = [], []
    for i, rec in enumerate(runs):
        gid, mgmt = GID[rec["genotype"]], MGMT[rec["management"]]
        env = ENV[(rec["site"], rec["soil"], rec["year"])]
        tens, _audit = build_run(rec, table, met_cache, soil_cache, gid, env,
                                 env * len(MGMT) + mgmt, mgmt, len(MGMT))
        tensors.append(tens)
        row = table.loc[rec["tag"]]
        meta_rows.append({
            "tag": rec["tag"], "genotype": rec["genotype"], "kind": rec["kind"],
            "gid": gid, "site": rec["site"], "site_index": SI[rec["site"]],
            "region": rec["region"], "soil": rec["soil"], "soil_index": SO[rec["soil"]],
            "native_soil": bool(rec.get("native_soil", False)),
            "plausible": bool(rec.get("plausible", True)),
            "year": rec["year"], "management": rec["management"], "mgmt": mgmt,
            "env": env, "envm": env * len(MGMT) + mgmt,
            "lat": rec["lat"], "lon": rec["lon"], "alt": rec["alt"],
            "sowing": rec["cfg"]["sowing_date"],
            "emergence": row["emergence"], "squaring": row["squaring"],
            "flowering": row["flowering"], "cutout": row["cutout"],
            "maturity": row["maturity"],
            "seed_cotton_kg": row["seed_cotton_kg"], "lint_kg": row["lint_kg"],
            "lint_pct": row["lint_pct"], "lai_max": row["lai_max"],
            "height_cm": row["height_cm"],
        })
        if (i + 1) % 500 == 0:
            print(f"  read {i + 1}/{len(runs)} ({time.time() - t0:.0f}s)", flush=True)

    meta = pd.DataFrame(meta_rows)
    T = max(t["u"].shape[0] for t in tensors)
    raw = {k: stack_seq([t[k] for t in tensors], T, bool if k == "crop_alive" else np.float32)
           for k in ("u", "y", "y_mask", "p", "p_mask", "t_rel", "stage_daily", "crop_alive")}
    for k in ("x0", "yf", "s", "c", "g_traits"):
        raw[k] = stack_mat([t[k] for t in tensors])
    for k in ("gid", "env", "envm", "mgmt", "sowing_day", "harvest_day"):
        raw[k] = np.asarray([int(t[k]) for t in tensors], np.int64)
    print(f"read {len(tensors)} runs in {time.time() - t0:.0f}s; T={T}")

    names = {"u": U_BASE + [f"mgmt_{m}" for m in mgmt_order], "y": Y_NAMES, "p": P_NAMES,
             "x0": X0_NAMES, "yf": YF_NAMES, "s": S_NAMES, "c": C_NAMES,
             "g_traits": G_TRAIT_NAMES}
    meta.to_parquet(out_dir / "meta.parquet", index=False)
    (out_dir / "feature_names_v6.json").write_text(json.dumps({
        **names, "genotypes": geno_order, "sites": site_order, "soils": soil_order,
        "years": year_order, "management": mgmt_order,
        "normalized": ["u", "y", "p", "s", "g_traits", "yf"],
        "raw": ["x0", "c", "y_mask", "p_mask", "gid", "env", "envm", "mgmt",
                "sowing_day", "harvest_day", "t_rel", "stage_daily", "crop_alive", "row"],
        "indexing": {"env": "(site, soil, year)", "envm": "env * len(management) + mgmt"},
        "note": "v6 = v5 schema with soil crossed with site; see schema/tensors_v6_spec.md",
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "design.json").write_text((root / args.design).read_text(encoding="utf-8"),
                                         encoding="utf-8")

    splits = make_splits(meta)
    norm_id = None
    for exp, parts in splits.items():
        train = parts["train"]
        if len(train) == 0:
            print(f"skip {exp}: empty train split")
            continue
        norm = {"u": make_norm(raw["u"][train], names["u"], LOG1P_COLS["u"]),
                "y": make_norm(raw["y"][train], names["y"], LOG1P_COLS["y"]),
                "p": make_norm(raw["p"][train], names["p"], LOG1P_COLS["p"]),
                "s": make_norm(raw["s"][train], names["s"], LOG1P_COLS["s"]),
                "yf": make_norm(raw["yf"][train], names["yf"], []),
                "g_traits": make_norm(raw["g_traits"][train], names["g_traits"],
                                      LOG1P_COLS["g_traits"])}
        if exp == "id":
            norm_id = norm
        (out_dir / f"norm_{exp}.json").write_text(json.dumps(norm, ensure_ascii=False),
                                                  encoding="utf-8")
        arrs = dict(raw)
        for k, spec in norm.items():
            arrs[k] = standardize(raw[k], spec, LOG1P_COLS.get(k, []))
        arrs["row"] = np.arange(len(meta), dtype=np.int64)
        for part in ("train", "val", "test"):
            sel = parts[part]
            if sel is None or len(sel) == 0:
                continue
            write_npz(out_dir / f"{exp}_{part}.npz",
                      {k: v[sel] for k, v in arrs.items()},
                      {"split": part, "axis": exp, "n_total": len(meta)})
    for name, sel in (("genotype_zero", splits["genotype"]["test"]),
                      ("genotype_full", np.arange(len(meta)))):
        arrs = dict(raw)
        for k, spec in norm_id.items():
            arrs[k] = standardize(raw[k], spec, LOG1P_COLS.get(k, []))
        arrs["row"] = np.arange(len(meta), dtype=np.int64)
        write_npz(out_dir / f"{name}.npz", {k: v[sel] for k, v in arrs.items()},
                  {"split": name, "n_total": len(meta)})

    df = verify(out_dir, meta)
    df.to_csv(out_dir / "acceptance_v6.csv", index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s -> {out_dir}")
    return 0 if (df["verdict"] != "FAIL").all() else 1


# --------------------------------------------------------------------------- #
# verification
# --------------------------------------------------------------------------- #
def verify(out_dir: Path, meta: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(item: str, target, measured, verdict):
        rows.append({"item": item, "target": str(target), "measured": str(measured),
                     "verdict": "PASS" if verdict else "FAIL"})

    npzs = sorted(out_dir.glob("*.npz"))
    add("npz 文件数", 20, len(npzs), len(npzs) == 20)

    full = np.load(out_dir / "genotype_full.npz")
    n = int(full["gid"].shape[0])
    add("条数 = design n", len(meta), n, n == len(meta))
    add("u 形状", "(N,275,17)", full["u"].shape, full["u"].shape[1:] == (275, 17))
    add("y 形状", "(N,275,8)", full["y"].shape, full["y"].shape[1:] == (275, 8))
    add("p 形状", "(N,275,16)", full["p"].shape, full["p"].shape[1:] == (275, 16))

    cov = {"gid": 12, "env": 200, "envm": 1200, "mgmt": 6}
    got = {k: int(len(np.unique(full[k]))) for k in cov}
    add("索引覆盖", cov, got, got == cov)
    add("site x soil", 40, len({(s, q) for s, q in
                                zip(meta["site"], meta["soil"])}),
        len({(s, q) for s, q in zip(meta["site"], meta["soil"])}) == 40)
    add("plausible 条数", int(meta["plausible"].sum()), int(meta["plausible"].sum()),
        int(meta["plausible"].sum()) == 6840)

    span = (full["harvest_day"] - full["sowing_day"] + 1)
    mask_days = full["y_mask"][..., 0].sum(axis=1)
    add("y_mask = 轨迹长度", True, bool(np.array_equal(mask_days, span)),
        np.array_equal(mask_days, span))

    # decode roundtrip on seed cotton (needs a norm spec: any fold's is equivalent here)
    spec = json.loads((out_dir / "norm_id.json").read_text(encoding="utf-8"))["yf"]
    yf = _decode(full["yf"], spec)
    err = float(np.abs(yf[:, 0] - meta["seed_cotton_kg"].to_numpy()).max())
    add("归一化可逆（籽棉 kg/ha）", "< 0.01", f"{err:.2e}", err < 0.01)

    dec = anova(meta, meta["seed_cotton_kg"].to_numpy())
    add("方差分解 G/S/Soil/Y/M（主效应，顺序平方和）", "—", dec, True)
    env_r2 = anova_env_r2(meta, meta["seed_cotton_kg"].to_numpy())
    # Not a quality target: the residual is the G x env interaction the benchmark is about.
    # v5 reported 98.4 % under soil-site confounding; crossing soil exposes ~7 % G x E.
    add("固定效应 R²（G + env + M）", ">= 0.90（残差=G×E，非缺陷）", env_r2, env_r2 >= 90.0)

    # no trajectory may appear in two parts of the same axis
    overlaps = {}
    for axis in SPLIT_AXES:
        seen: dict[int, str] = {}
        for part in ("train", "val", "test"):
            p = out_dir / f"{axis}_{part}.npz"
            if not p.exists():
                continue
            for r in np.load(p)["row"].tolist():
                if r in seen and seen[r] != part:
                    overlaps.setdefault(axis, 0)
                    overlaps[axis] += 1
                seen[r] = part
    add("划分无跨折重叠", "0", overlaps or 0, not overlaps)

    for axis in SPLIT_AXES:
        for part in ("train", "val", "test"):
            p = out_dir / f"{axis}_{part}.npz"
            if not p.exists():
                continue
            z = np.load(p)
            m = int(z["gid"].shape[0])
            add(f"{axis}_{part} 条数", ">= 240", m, m >= 240)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    raise SystemExit(main())
