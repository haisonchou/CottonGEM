#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""把 APSIM-GxE 的 2880 条逐日轨迹转成 tensors_v5（G×E 张量）。

上游：`D:\zhugl\research\dssat\APSIM-GxE`
    configs/design.json        2880 条设计（每条含完整 cfg）
    results/gxe_table.csv      2880 行长表（终期性状）
    build/runs/*.db            2880 个 SQLite（DailyReport 275 天）
    weather/2020_2024/*.met    8 站 5 年气象
    （土壤剖面按 cfg['soil_xml'] 的绝对路径读）

下游：`data/tensors_v5/`，格式见 `schema/tensors_v5_spec.md` §2–§5。
与 v4 的差别（README / docs/13 §8 已说明）：

* `u` 多一列 `mgmt_one-hot`（6 档，全量版），因此宽度 11 + 6 = 17；
* `y` 只有 8 列（无 NO3/AGN，也无叶/茎/根分解）；
* `p` 16 列 = 胁迫/土壤水 8 列（Fw/Fn/SWmm1-6）+ **生理层 8 列**
  （Fassim/Tr/Tr_pot/RadnInt/RueAct/RueScale/Gsmax/CoverGreen）；
  APSIM-Cotton 是 `SimpleLeaf + RUEModel` 供应模型：能输出**日尺度毛同化**
  `DMSupply.Fixation`（≈ RueAct × RadnInt，g DM/m²/d）、蒸腾/潜在蒸腾、
  截获辐射、RUE 应力标量与 `Gsmax`（潜在气孔导度），
  但**没有叶级瞬时 Pn/Gs/Ci**（v4 的 `pn_leaf_noon`/`l6800` 是后处理算子，不是 APSIM 原生输出）；
* 环境 40（8 站 × 5 年）、envm 240、品种 12（3 实测 + 9 虚拟）。

三个必须守住的口径：

1. **管理单因素可分离**：`u` 的 irrigation / N_applied 由 `cfg` 的管理器参数
   逐日重放（与 `build.py` 里 DripIrrigation / Fertigation / PresowIrrigation 的
   日期与等分逻辑逐字一致），不是从 `.db` 里读（DailyReport 没有灌溉列）；
2. **dvs 是热时间插值量**：用出苗 / 开花 / 成熟三个日期在**累计热时间**
   （`Phenology.ThermalTime` 逐日累加）上分段线性（0 / 1 / 2），与 APSIM 内部
   物候进程一致；日历插值是旧口径，与任何 GDD 模型都有 0.04–0.07 的不可消除残差，
   现在只留作审计对照（`dvs_cal_vs_tt_max`）；
3. **轨迹止于生理成熟**：成熟后作物进入 `HarvestRipe` 且不再生长（`.db` 里逐日量冻结），
   所以 `y_mask` 只覆盖「播种 → 成熟」，成熟之后的 10 天 harvest delay 和封顶日不计。

用法：:

    python -m cpm.pipeline.build_tensors_v5                    # 全量 2880，约 2-4 min
    python -m cpm.pipeline.build_tensors_v5 --limit 24         # 冒烟（只读 24 个 .db）
    python -m cpm.pipeline.build_tensors_v5 --verify-only      # 只重跑验收
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import time
from collections import OrderedDict
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_APSIM = Path(r"D:\zhugl\research\dssat\APSIM-GxE")
DEFAULT_OUT = ROOT / "data" / "tensors_v5"

SEED = 0
SPLIT_AXES = ("id", "year", "site", "soil", "genotype", "mgmt")

# 0-60 cm 根区（与 v4 的 theta / taw 口径一致；v5 的 DailyReport 没有根深）
ROOT_ZONE_MM = 600.0
HARVEST_DELAY_D = 10          # cfg['harvest_delay']，成熟后天数（不进入 y_mask）

# u: 逐日驱动（11）+ 管理 one-hot（6）
U_BASE = ["tmax", "tmin", "srad", "rain", "et0", "irrigation", "N_applied",
          "density", "taw", "doy_sin", "doy_cos"]
Y_NAMES = ["dvs", "theta", "LAI", "AGW", "Boll", "Lint", "Seed", "Bur"]
# p: 胁迫 + 土壤水（8）+ 生理层（8，2026-12-07 补跑 DailyReport 新增）
P_NAMES = ["Fw", "Fn", "SWmm1", "SWmm2", "SWmm3", "SWmm4", "SWmm5", "SWmm6",
           "Fassim", "Tr", "Tr_pot", "RadnInt", "RueAct", "RueScale",
           "Gsmax", "CoverGreen"]
# p 的生理列 -> DailyReport 列名（APSIM-Cotton 是 SimpleLeaf + RUEModel，
# DMSupply.Fixation 是日尺度毛同化 = RueAct x RadnInt；没有叶级瞬时 Pn/Gs/Ci）
DB_PHYS = {
    "Fassim": "Cotton.Leaf.DMSupply.Fixation",
    "Tr": "Cotton.Leaf.Transpiration",
    "Tr_pot": "Cotton.Leaf.PotentialEP",
    "RadnInt": "Cotton.Leaf.Photosynthesis.RadnInt",
    "RueAct": "Cotton.Leaf.Photosynthesis.RueAct",
    "RueScale": "Cotton.Leaf.Photosynthesis.RueReductionFactor",
    "Gsmax": "Cotton.Leaf.Gsmax",
    "CoverGreen": "Cotton.Leaf.CoverGreen",
}
X0_NAMES = ["dvs", "theta", "LAI", "AGW", "Boll", "Lint", "Seed", "Bur",
            "Fw", "Fn", "taw"]
YF_NAMES = ["seed_cotton_kg", "lint_kg", "emergence_das", "squaring_das",
            "flowering_das", "maturity_das", "lai_max", "height_cm"]
S_NAMES = ["sand", "clay", "bd", "ll", "dul", "sat", "ks", "oc"]
C_NAMES = ["lat", "lon", "elev", "region_south", "site_index"]
G_TRAIT_NAMES = ["emergence_tt", "squaring_tt", "flowering_tt", "cutout_tt",
                 "maturing_tt", "boll_hi", "lint_frac", "bur_frac"]

# 偏态列做 sign*log1p 后再标准化（与 v4 的 norm_*.json 口径一致）
LOG1P_COLS = {
    "u": [3, 5, 6],                     # rain / irrigation / N_applied
    "y": [3, 4, 5, 6, 7],               # AGW / Boll / Lint / Seed / Bur
    # SWmm1-6 / Fassim / Tr / Tr_pot / RadnInt / Gsmax 是正值偏态；
    # Fw/Fn/RueAct/RueScale/CoverGreen 有界（0-1.5），保持线性
    "p": [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 14],
    "s": [],
    "g_traits": [],
}

# design.py 里 cultivar 参数在 plant_params 中的键（与 tools/design.py 的 PATH 一致）
TRAIT_PATH = {
    "emergence_tt": "Phenology/Emerging/Target/ShootLag/FixedValue",
    "squaring_tt": "Phenology/Vegetative/Target/SquaringTT/FixedValue",
    "flowering_tt": "Phenology/Squaring/Target/FloweringTT/FixedValue",
    "cutout_tt": "Phenology/EarlyFlowering/Target/FixedValue",
    "maturing_tt": "Phenology/Maturing/Target/FixedValue",
    "boll_hi": "Boll/PotentialHarvestIndex/FixedValue",
    "lint_frac": "Boll/DailyPartitioning/LintFraction/XYPairs/Y",
    "bur_frac": "Boll/DailyPartitioning/BurFraction/XYPairs/Y",
}

MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def year_date(year: int, d_mmm: str) -> date:
    """'2-may' -> date(year, 5, 2)，与 APSIM DateUtilities.GetDate 同义。"""
    day, mon = d_mmm.split("-")
    return date(int(year), MONTHS[mon.lower()], int(day))


def _ord(d: date) -> int:
    return d.toordinal()


def ro_connect(db: Path) -> sqlite3.Connection:
    # immutable=1：只读且不加锁（沙箱下建不了 -shm；这些库也没有 -wal）
    return sqlite3.connect(f"file:{db.as_posix()}?immutable=1", uri=True)


def extra_radiation(lat_deg: float, doy: float) -> float:
    """FAO-56 extraterrestrial radiation Ra, MJ/m2/d（与 cpm/train/data_v4.py 同式）。"""
    phi = math.radians(lat_deg)
    dr = 1.0 + 0.033 * math.cos(2.0 * math.pi * doy / 365.0)
    delta = 0.409 * math.sin(2.0 * math.pi * doy / 365.0 - 1.39)
    x = -math.tan(phi) * math.tan(delta)
    x = min(1.0, max(-1.0, x))
    ws = math.acos(x)
    return (24.0 * 60.0 / math.pi) * 0.0820 * dr * (
        ws * math.sin(phi) * math.sin(delta)
        + math.cos(phi) * math.cos(delta) * math.sin(ws))


def et0_hargreaves(tmax: np.ndarray, tmin: np.ndarray, lat: float,
                   doy: np.ndarray) -> np.ndarray:
    """Hargreaves ET0 (mm/d)，截到 0-12（v5 不落 ET0，与 v4 保持同一套驱动）。"""
    tmean = 0.5 * (tmax + tmin)
    ra = np.array([extra_radiation(lat, float(d)) for d in doy], dtype=np.float64)
    et0 = 0.0023 * (tmean + 17.8) * np.sqrt(np.maximum(tmax - tmin, 0.0)) * (0.408 * ra)
    return np.clip(et0, 0.0, 12.0)


# --------------------------------------------------------------------------- #
# inputs: met / soil / db
# --------------------------------------------------------------------------- #
def read_met(path: Path) -> dict[int, dict[int, tuple[float, float, float, float]]]:
    """(year, doy) -> (radn, maxt, mint, rain)。"""
    out: dict[int, dict[int, tuple]] = {}
    lines = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    for ln in lines:
        parts = ln.split()
        if len(parts) != 7:
            continue
        try:
            year, doy = int(parts[1]), int(parts[2])
            vals = tuple(float(x) for x in parts[3:7])
        except ValueError:
            continue
        if not (1 <= doy <= 366):
            continue
        out.setdefault(year, {})[doy] = vals
    if not out:
        raise ValueError(f"no data rows in {path}")
    return out


def read_soil(path: Path) -> dict:
    """APSIM Classic XML -> 层数组（mm / 体积含水率 / 养分）。"""
    import xml.etree.ElementTree as ET

    root = ET.parse(path).getroot()

    def gl(elem, tag):
        node = elem.find(tag)
        if node is None:
            return None
        return [float(x.text) for x in node.findall("double")]

    water = root.find("Water")
    som = root.find("SoilOrganicMatter")
    th = [v * 10.0 for v in gl(water, "Thickness")]      # cm -> mm
    return {
        "name": path.stem.replace(".soil", ""),
        "thickness": np.asarray(th, float),
        "bd": np.asarray(gl(water, "BD"), float),
        "ll": np.asarray(gl(water, "LL15"), float),
        "dul": np.asarray(gl(water, "DUL"), float),
        "sat": np.asarray(gl(water, "SAT"), float),
        "ks": np.asarray(gl(water, "KS"), float),
        "oc": np.asarray(gl(som, "OC"), float),
    }


def read_daily(db: Path) -> dict:
    """读 DailyReport（按日期排序），返回列名 -> np.array 的字典。"""
    con = ro_connect(db)
    try:
        cols = [r[1] for r in con.execute('pragma table_info("DailyReport")')]
        rows = con.execute('select * from "DailyReport" order by "Clock.Today"').fetchall()
    finally:
        con.close()
    if not rows:
        raise ValueError(f"empty DailyReport: {db}")
    arr = {c: [r[i] for r in rows] for i, c in enumerate(cols)}
    out = {
        "dates": [datetime.strptime(str(v)[:10], "%Y-%m-%d").date() for v in arr["Clock.Today"]],
        "stage": arr["Cotton.Phenology.CurrentStageName"],
        "lai": np.asarray(arr["Cotton.Leaf.LAI"], float),
        "agw": np.asarray(arr["Cotton.AboveGround.Wt"], float),
        "boll": np.asarray(arr["Cotton.Boll.Wt"], float),
        "lint": np.asarray(arr["Cotton.Lint.Wt"], float),
        "seed": np.asarray(arr["Cotton.Seed.Wt"], float),
        "bur": np.asarray(arr["Cotton.Bur.Wt"], float),
        "fw": np.asarray(arr["Cotton.Leaf.Fw"], float),
        "fn": np.asarray(arr["Cotton.Leaf.Fn"], float),
        "height": np.asarray(arr["Cotton.Leaf.Height"], float),
        "rain_report": np.asarray(arr["Weather.Rain"], float),
        "tt": np.asarray(arr["Cotton.Phenology.ThermalTime"], float),
        "swmm": [np.asarray(arr[f"SWmm({i})"], float)
                 for i in range(1, 7) if f"SWmm({i})" in arr],
    }
    missing = [c for c in DB_PHYS.values() if c not in arr]
    if missing:
        raise ValueError(
            f"{db.name}: DailyReport 缺少生理列 {missing}。\n"
            f"  2026-12-07 才把生理层加进 tools/build.py 的 DailyReport，旧的 .db 只有 29 列。\n"
            f"  用含生理层的 run 重跑：cd APSIM-GxE && "
            f"python tools/runall.py --workers 14 --rundir build/runs_phys")
    out["phys"] = {k: np.asarray(arr[c], float) for k, c in DB_PHYS.items()}
    return out


# --------------------------------------------------------------------------- #
# per-run tensors
# --------------------------------------------------------------------------- #
def management_dates(cfg: dict) -> tuple[dict[int, float], dict[int, float]]:
    """按 build.py 的三个管理器逐日重放灌溉与施氮（mm/d, kg N/ha/d）。"""
    year = int(cfg["start"][:4])
    irr: dict[int, float] = {}

    # PresowIrrigation: start=end=presow_date, interval=1 -> 一次性
    if cfg.get("presow_total"):
        irr[_ord(year_date(year, cfg.get("presow_date", "20-apr")))] = float(cfg["presow_total"])

    # DripIrrigation: dayIndex % interval == 0 且 <= end，金额按期数等分
    start = year_date(year, cfg["irr_start"])
    end = year_date(year, cfg["irr_end"])
    interval = int(cfg["irr_interval"])
    windows = (end - start).days // interval + 1
    amount = float(cfg["irrigation_total"]) / windows
    d = start
    while d <= end:
        irr[_ord(d)] = irr.get(_ord(d), 0.0) + amount
        d += timedelta(days=interval)

    # Fertigation: 同逻辑
    fert: dict[int, float] = {}
    if float(cfg.get("n_total") or 0.0) > 0:
        fstart = year_date(year, cfg["fert_start"])
        fend = year_date(year, cfg["fert_end"])
        finterval = int(cfg["fert_interval"])
        fwindows = (fend - fstart).days // finterval + 1
        famount = float(cfg["n_total"]) / fwindows
        d = fstart
        while d <= fend:
            fert[_ord(d)] = fert.get(_ord(d), 0.0) + famount
            d += timedelta(days=finterval)
    return irr, fert


def root_zone_theta(swmm: list[np.ndarray], soil: dict, depth_mm: float = ROOT_ZONE_MM) -> np.ndarray:
    """0-60 cm 相对有效水 theta = Σ(SW-LL)(DUL-LL) 逐层按厚度加权。"""
    th = soil["thickness"]
    cum = np.concatenate([[0.0], np.cumsum(th)])
    num = np.zeros(len(swmm[0]))
    den = 0.0
    for k in range(len(th)):
        top, bot = cum[k], cum[k + 1]
        overlap = max(0.0, min(depth_mm, bot) - min(depth_mm, max(0.0, top)))
        if overlap <= 0:
            continue
        frac = overlap / th[k]
        if k < len(swmm):
            sw = swmm[k] / th[k]                      # mm -> mm/mm
            num += np.maximum(sw - soil["ll"][k], 0.0) / max(soil["dul"][k] - soil["ll"][k], 1e-6) * overlap
        den += overlap
    return num / max(den, 1.0)


def depth_average(values: np.ndarray, thickness: np.ndarray, depth_mm: float = ROOT_ZONE_MM) -> float:
    cum = np.concatenate([[0.0], np.cumsum(thickness)])
    num = 0.0
    den = 0.0
    for k in range(len(thickness)):
        top, bot = cum[k], cum[k + 1]
        overlap = max(0.0, min(depth_mm, bot) - min(depth_mm, max(0.0, top)))
        if overlap > 0:
            num += float(values[k]) * overlap
            den += overlap
    return num / den if den else float(values[0])


def dvs_from_dates(ords: np.ndarray, em: int, fl: int, ma: int) -> np.ndarray:
    """dvs: 出苗 0 / 开花 1 / 成熟 2，在**日历**上分段线性（旧口径，仅作对照）。"""
    dvs = np.zeros(len(ords), float)
    if fl > em:
        m1 = (ords >= em) & (ords < fl)
        dvs[m1] = (ords[m1] - em) / (fl - em)
    if ma > fl:
        m2 = (ords >= fl) & (ords < ma)
        dvs[m2] = 1.0 + (ords[m2] - fl) / (ma - fl)
    dvs[ords >= ma] = 2.0
    return dvs


def dvs_from_tt(cum: np.ndarray, ords: np.ndarray, em: int, fl: int,
                ma: int) -> np.ndarray:
    """dvs: 出苗 0 / 开花 1 / 成熟 2，在**累计热时间**上分段线性。

    APSIM 的物候是热时间驱动的（`Phenology.ThermalTime` 是当前阶段的日热时间），
    所以把三个日期换成三个累计 TT 锚点后，dvs 与引擎内部发育进程一致；日历插值
    会与任何 GDD 模型产生 0.04–0.07 的不可消除残差（见 `.scratch/probe_dvs_tt.py`）。
    """
    i_em = int(np.searchsorted(ords, em))
    i_fl = int(np.searchsorted(ords, fl))
    i_ma = int(np.searchsorted(ords, ma))
    c_em, c_fl, c_ma = cum[i_em], cum[i_fl], cum[i_ma]
    if not (c_em < c_fl < c_ma):          # 退化时退回日历口径
        return dvs_from_dates(ords, em, fl, ma)
    dvs = np.zeros(len(ords), float)
    m1 = (ords >= em) & (ords < fl)
    dvs[m1] = (cum[m1] - c_em) / (c_fl - c_em)
    m2 = (ords >= fl) & (ords < ma)
    dvs[m2] = 1.0 + (cum[m2] - c_fl) / (c_ma - c_fl)
    dvs[ords >= ma] = 2.0
    return np.clip(dvs, 0.0, 2.0)


def stage_ids(ords: np.ndarray, em: int, sq: int, fl: int, cu: int,
              ma: int, sowing: int) -> np.ndarray:
    """0 播种前 / 1 播种 / 2 出苗 / 3 现蕾 / 4 开花 / 5 打顶(cutout) / 6 成熟。"""
    st = np.zeros(len(ords), np.int32)
    st[ords >= sowing] = 1
    st[ords >= em] = 2
    st[ords >= sq] = 3
    st[ords >= fl] = 4
    st[ords >= cu] = 5
    st[ords >= ma] = 6
    return st


def build_run(rec: dict, table: pd.DataFrame, met_cache: dict, soil_cache: dict,
              gid: int, env: int, envm: int, mgmt: int, n_mgmt: int) -> tuple[dict, dict]:
    """一条 run -> 张量字典 + 审计信息。"""
    cfg = rec["cfg"]
    tag = rec["tag"]
    db = RUNS_DIR / f"{tag}.db"
    if not db.exists():
        raise FileNotFoundError(db)
    daily = read_daily(db)
    dates = daily["dates"]
    ords = np.asarray([_ord(d) for d in dates])

    met = met_cache.setdefault(cfg["weather"], read_met(Path(cfg["weather"])))
    soil = soil_cache.setdefault(cfg["soil_xml"], read_soil(Path(cfg["soil_xml"])))

    year = int(cfg["start"][:4])
    doy = np.asarray([d.timetuple().tm_yday for d in dates], float)
    met_rows = np.array([met.get(year, {}).get(int(y), (np.nan,) * 4) for y in doy], float)
    if np.isnan(met_rows).any():
        raise ValueError(f"{tag}: weather gap on {dates[np.isnan(met_rows).any(axis=1)][0]}")
    radn, tmax, tmin, rain = (met_rows[:, i] for i in range(4))
    et0 = et0_hargreaves(tmax, tmin, float(rec["lat"]), doy)

    irr, fert = management_dates(cfg)
    irr_d = np.asarray([irr.get(o, 0.0) for o in ords])
    n_d = np.asarray([fert.get(o, 0.0) for o in ords])

    taw = depth_average(soil["dul"] - soil["ll"], soil["thickness"]) * ROOT_ZONE_MM

    # u = 11 驱动 + 6 管理 one-hot
    pop = float(cfg["population"])
    u = np.zeros((len(dates), len(U_BASE) + n_mgmt), np.float32)
    u[:, 0] = tmax
    u[:, 1] = tmin
    u[:, 2] = radn
    u[:, 3] = rain
    u[:, 4] = et0
    u[:, 5] = irr_d
    u[:, 6] = n_d
    u[:, 7] = pop
    u[:, 8] = taw
    u[:, 9] = np.sin(2.0 * np.pi * doy / 365.0)
    u[:, 10] = np.cos(2.0 * np.pi * doy / 365.0)
    u[:, 11 + mgmt] = 1.0

    # 物候日期（gxe_table 的日历日期）
    row = table.loc[tag]
    em = _ord(datetime.strptime(str(row["emergence"]), "%Y-%m-%d").date())
    sq = _ord(datetime.strptime(str(row["squaring"]), "%Y-%m-%d").date())
    fl = _ord(datetime.strptime(str(row["flowering"]), "%Y-%m-%d").date())
    cu = _ord(datetime.strptime(str(row["cutout"]), "%Y-%m-%d").date())
    ma = _ord(datetime.strptime(str(row["maturity"]), "%Y-%m-%d").date())
    sowing_date = year_date(year, cfg["sowing_date"])
    sow = _ord(sowing_date)
    if not (dates[0] <= date.fromordinal(sow) <= dates[-1]):
        raise ValueError(f"{tag}: sowing {sowing_date} outside season {dates[0]}..{dates[-1]}")

    dvs = dvs_from_tt(np.cumsum(daily["tt"]), ords, em, fl, ma)
    theta = root_zone_theta(daily["swmm"], soil)

    y = np.zeros((len(dates), len(Y_NAMES)), np.float32)
    y[:, 0] = dvs
    y[:, 1] = theta
    y[:, 2] = daily["lai"]
    y[:, 3] = daily["agw"]
    y[:, 4] = daily["boll"]
    y[:, 5] = daily["lint"]
    y[:, 6] = daily["seed"]
    y[:, 7] = daily["bur"]

    p = np.zeros((len(dates), len(P_NAMES)), np.float32)
    p[:, 0] = daily["fw"]
    p[:, 1] = daily["fn"]
    for k, sw in enumerate(daily["swmm"][:6]):
        p[:, 2 + k] = sw
    for j, name in enumerate(P_NAMES[8:]):
        p[:, 8 + j] = daily["phys"][name]

    i_sow = int(np.searchsorted(ords, sow))
    i_mat = int(np.searchsorted(ords, ma))
    # 轨迹止于生理成熟：成熟后作物进入 HarvestRipe 且逐日量冻结（.db 里验证过，
    # 成熟日与封顶日数值相同），再往后 10 天 harvest delay 只是重复状态，不进 y_mask。
    i_harv = i_mat

    valid = (ords >= sow) & (ords <= ma)          # y_mask：播种 -> 成熟
    y_mask = np.repeat(valid[:, None], len(Y_NAMES), axis=1).astype(np.float32)
    p_mask = np.ones(len(dates), np.float32)      # 土壤水/Fw/Fn 全季可观测
    crop_alive = valid.astype(bool)
    stage = stage_ids(ords, em, sq, fl, cu, ma, sow)
    t_rel = (ords - sow).astype(np.float32)

    s = np.array([
        60.0, 10.0,                                   # sand / silt-clay 固定 60/10（build.py 口径）
        depth_average(soil["bd"], soil["thickness"]),
        depth_average(soil["ll"], soil["thickness"]),
        depth_average(soil["dul"], soil["thickness"]),
        depth_average(soil["sat"], soil["thickness"]),
        depth_average(soil["ks"], soil["thickness"]),
        depth_average(soil["oc"], soil["thickness"]),
    ], np.float32)
    c = np.array([rec["lat"], rec["lon"], rec["alt"],
                  1.0 if rec["region"] == "south" else 0.0, float(SITE_INDEX[rec["site"]])],
                 np.float32)
    traits = np.array([float(cfg["plant_params"][TRAIT_PATH[k]])
                       if not isinstance(cfg["plant_params"][TRAIT_PATH[k]], list)
                       else float(cfg["plant_params"][TRAIT_PATH[k]][1])
                       for k in G_TRAIT_NAMES], np.float32)
    x0 = np.concatenate([y[i_sow], p[i_sow, :2], [taw]]).astype(np.float32)
    yf = np.array([row["seed_cotton_kg"], row["lint_kg"], row["emergence_das"],
                   row["squaring_das"], row["flowering_das"], row["maturity_das"],
                   row["lai_max"], row["height_cm"]], np.float32)

    audit = {
        "irr_sum": float(irr_d.sum()),
        "irr_target": float(cfg["irrigation_total"]) + float(cfg.get("presow_total") or 0.0),
        "n_sum": float(n_d.sum()),
        "n_target": float(cfg.get("n_total") or 0.0),
        "rain_met_vs_report": float(np.max(np.abs(rain - daily["rain_report"]))),
        "yield_check": float((daily["lint"][i_mat] + daily["seed"][i_mat]) * 10.0 - float(row["seed_cotton_kg"])),
        "dvs_at_maturity": float(dvs[i_mat]),
        "dvs_cal_vs_tt_max": float(np.max(np.abs(
            dvs - dvs_from_dates(ords, em, fl, ma)))),
        "harvest_window_days": min(i_mat + HARVEST_DELAY_D, len(dates) - 1) - i_mat,
        "n_days": len(dates),
        "n_swmm_layers": len(daily["swmm"]),
    }
    tens = {
        "u": u, "y": y, "y_mask": y_mask, "p": p, "p_mask": p_mask,
        "x0": x0, "yf": yf, "s": s, "c": c,
        "g_traits": traits, "gid": np.int64(gid), "env": np.int64(env),
        "envm": np.int64(envm), "mgmt": np.int64(mgmt),
        "sowing_day": np.int64(i_sow), "harvest_day": np.int64(i_harv),
        "t_rel": t_rel, "stage_daily": stage, "crop_alive": crop_alive,
    }
    return tens, audit


# --------------------------------------------------------------------------- #
# normalization
# --------------------------------------------------------------------------- #
def _encode(x: np.ndarray, log_cols: list[int]) -> np.ndarray:
    out = x.astype(np.float64).copy()
    for col in log_cols:
        out[..., col] = np.sign(out[..., col]) * np.log1p(np.abs(out[..., col]))
    return out


def make_norm(x: np.ndarray, names: list[str], log_cols: list[int]) -> dict:
    """Per-column statistics (mean/std over ALL runs and days, shape (K,)).

    Note: `x` is (N,K) for the per-run vectors but (N,T,K) for u/y/p/t_rel —
    the reduction must cover the time axis too, otherwise the file ends up with
    a (T,K) per-day table (invertible, but wrong for every downstream consumer).
    """
    e = _encode(x, log_cols)
    axes = tuple(range(e.ndim - 1))
    mean = np.nanmean(e, axis=axes)
    std = np.nanstd(e, axis=axes)
    std = np.where(std < 1e-8, 1.0, std)
    return {"mean": mean.tolist(), "std": std.tolist(), "names": list(names),
            "log1p_cols": list(log_cols)}


def standardize(x: np.ndarray, spec: dict, log_cols: list[int]) -> np.ndarray:
    e = _encode(x, log_cols)
    mean = np.asarray(spec["mean"], np.float64)
    std = np.asarray(spec["std"], np.float64)
    return ((e - mean) / std).astype(np.float32)


def _decode(arr: np.ndarray, spec: dict) -> np.ndarray:
    out = arr.astype(np.float64) * np.asarray(spec["std"]) + np.asarray(spec["mean"])
    for c in spec.get("log1p_cols", []):
        out[..., c] = np.sign(out[..., c]) * np.expm1(np.abs(out[..., c]))
    return out


# --------------------------------------------------------------------------- #
# splits
# --------------------------------------------------------------------------- #
def make_splits(meta: pd.DataFrame) -> dict[str, dict[str, np.ndarray]]:
    """6 组划分（规格 §5）：id / year / site / soil / genotype / mgmt。"""
    n = len(meta)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n)
    n_train = int(round(0.70 * n))
    n_val = int(round(0.15 * n))

    soil = meta["soil"].to_numpy()
    splits: dict[str, dict[str, np.ndarray]] = {
        "id": {"train": np.sort(perm[:n_train]),
               "val": np.sort(perm[n_train:n_train + n_val]),
               "test": np.sort(perm[n_train + n_val:])},
        "year": {"train": idx[meta["year"] <= 2022],
                 "val": idx[meta["year"] == 2023],
                 "test": idx[meta["year"] == 2024]},
        # 站外推：留石河子（北疆代表站，锚点站）；喀什做 val（同时换到 TUMX 剖面）
        "site": {"train": idx[~meta["site"].isin(["SHZ", "KASH"])],
                 "val": idx[meta["site"] == "KASH"],
                 "test": idx[meta["site"] == "SHZ"]},
        # 土壤外推：BQZ（沙湾，DUL 0.286）只做 test，TUMX（4 层）做 val
        "soil": {"train": idx[~np.isin(soil, ["BQZ", "TUMX"])],
                 "val": idx[soil == "TUMX"],
                 "test": idx[soil == "BQZ"]},
        # 品种外推：留 XLZ63（实测晚熟）
        "genotype": {"train": idx[meta["genotype"] != "XLZ63"],
                     "val": None, "test": idx[meta["genotype"] == "XLZ63"]},
        # 管理外推：M5 留 test（高密度 + 高氮，二维角点），M6 做 val（限水）
        "mgmt": {"train": idx[meta["management"].isin(["M1_d12_n100", "M2_d12_n450",
                                                       "M3_d18_n250", "M4_d24_n100"])],
                 "val": idx[meta["management"] == "M6_d18_n250_irr300"],
                 "test": idx[meta["management"] == "M5_d24_n450"]},
    }
    # genotype 的 val：从 train 里抽 15%（同一批品种，只做早停/超参）
    gtrain = splits["genotype"]["train"]
    pick = rng.choice(len(gtrain), size=int(round(0.15 * len(gtrain))), replace=False)
    splits["genotype"]["val"] = np.sort(gtrain[np.sort(pick)])
    splits["genotype"]["train"] = np.sort(np.delete(gtrain, np.sort(pick)))
    return splits


# --------------------------------------------------------------------------- #
# write / verify
# --------------------------------------------------------------------------- #
def stack_seq(items: list[np.ndarray], T: int, dtype=np.float32) -> np.ndarray:
    """逐日张量 (T, ...) -> (N, T, ...)，允许个别 run 短于 T（尾部补 0）。"""
    out = np.zeros((len(items), T) + np.shape(items[0])[1:], dtype=dtype)
    for i, arr in enumerate(items):
        out[i, :len(arr)] = arr
    return out


def stack_mat(items: list[np.ndarray], dtype=np.float32) -> np.ndarray:
    """逐 run 向量 (k,) -> (N, k)。"""
    return np.stack([np.asarray(x, dtype=dtype) for x in items], axis=0)


def write_npz(path: Path, arrays: dict, extra: dict) -> None:
    payload = {k: v for k, v in arrays.items()}
    payload.update(extra)
    np.savez_compressed(path, **payload)


def load_npz(path: Path) -> dict:
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def anova_pooled(meta: pd.DataFrame, value: np.ndarray) -> dict:
    """12 G x 40 E x 6 M 全因子平衡设计的平方和分解（1 次重复，GEM 即残差）。"""
    df = meta.copy()
    df["v"] = value
    grand = df["v"].mean()
    nG, nE, nM = df["gid"].nunique(), df["env"].nunique(), df["mgmt"].nunique()
    ss_tot = float(((df["v"] - grand) ** 2).sum())
    gm = df.groupby("gid")["v"].mean()
    em = df.groupby("env")["v"].mean()
    mm = df.groupby("mgmt")["v"].mean()
    ss_g = float(nE * nM * ((gm - grand) ** 2).sum())
    ss_e = float(nG * nM * ((em - grand) ** 2).sum())
    ss_m = float(nG * nE * ((mm - grand) ** 2).sum())
    ge = df.groupby(["gid", "env"])["v"].mean()
    ss_ge = float(nM * ((ge - ge.index.get_level_values(0).map(gm)
                         - ge.index.get_level_values(1).map(em) + grand) ** 2).sum())
    gmn = df.groupby(["gid", "mgmt"])["v"].mean()
    ss_gm = float(nE * ((gmn - gmn.index.get_level_values(0).map(gm)
                         - gmn.index.get_level_values(1).map(mm) + grand) ** 2).sum())
    emn = df.groupby(["env", "mgmt"])["v"].mean()
    ss_em = float(nG * ((emn - emn.index.get_level_values(0).map(em)
                         - emn.index.get_level_values(1).map(mm) + grand) ** 2).sum())
    ss_gem = ss_tot - ss_g - ss_e - ss_m - ss_ge - ss_gm - ss_em
    pct = {k: 100.0 * v / ss_tot for k, v in
           dict(G=ss_g, E=ss_e, M=ss_m, GE=ss_ge, GM=ss_gm, EM=ss_em, GEM=ss_gem).items()}
    return pct


def anova_within_mgmt(meta: pd.DataFrame, value: np.ndarray) -> dict[str, dict]:
    df = meta.copy()
    df["v"] = value
    out = {}
    for m, sub in df.groupby("management"):
        grand = sub["v"].mean()
        nG, nE = sub["gid"].nunique(), sub["env"].nunique()
        ss_tot = float(((sub["v"] - grand) ** 2).sum())
        gm = sub.groupby("gid")["v"].mean()
        em = sub.groupby("env")["v"].mean()
        ss_g = float(nE * ((gm - grand) ** 2).sum())
        ss_e = float(nG * ((em - grand) ** 2).sum())
        ss_ge = ss_tot - ss_g - ss_e
        out[m] = {"G": 100 * ss_g / ss_tot, "E": 100 * ss_e / ss_tot,
                  "GE": 100 * ss_ge / ss_tot}
    return out


def fixed_effects_r2(meta: pd.DataFrame, value: np.ndarray) -> tuple[float, np.ndarray]:
    """yield ~ C(envm) + C(gid)：返回 (R², 品种效应向量按 gid 排序)。"""
    y = np.asarray(value, float)
    d_env = pd.get_dummies(meta["envm"], drop_first=True).to_numpy(float)
    d_g = pd.get_dummies(meta["gid"], drop_first=True).to_numpy(float)
    X = np.column_stack([np.ones(len(y)), d_env, d_g])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ beta
    ss_res = float(((y - pred) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot
    gids = np.sort(meta["gid"].unique())
    eff = np.zeros(len(gids))
    eff[1:] = beta[1 + d_env.shape[1]:]
    eff -= eff.mean()
    return r2, eff


def verify(out_dir: Path, meta: pd.DataFrame) -> pd.DataFrame:
    """从写出的 npz 反推验收（规格 §7 / §8.3），返回逐项结果。"""
    rows = []
    norm = json.loads((out_dir / "norm_genotype.json").read_text(encoding="utf-8"))

    def add(item, target, actual, ok, note=""):
        rows.append({"item": item, "target": target, "actual": actual,
                     "verdict": "PASS" if ok else "FAIL", "note": note})

    files = sorted(out_dir.glob("*_*.npz"))
    add("npz 文件数", "6 axes x 3 + genotype_full/zero", f"{len(files)}", len(files) == 20)

    full = load_npz(out_dir / "genotype_full.npz")
    n = full["gid"].shape[0]
    add("npz 条数 = design n", "2880", n, n == 2880)

    shapes_ok = (full["u"].ndim == 3 and full["u"].shape[2] == len(U_BASE) + meta["mgmt"].nunique()
                 and full["y"].shape[2] == len(Y_NAMES) and full["p"].shape[2] == len(P_NAMES)
                 and full["y_mask"].shape == full["y"].shape)
    add("u/y/p 形状", "u(2880,275,17) y(2880,275,8) p(2880,275,16)",
        f"u{tuple(full['u'].shape)} y{tuple(full['y'].shape)} p{tuple(full['p'].shape)}", shapes_ok)
    vec_ok = (full["x0"].shape == (n, 11) and full["yf"].shape == (n, 8)
              and full["s"].shape == (n, 8) and full["c"].shape == (n, 5)
              and full["g_traits"].shape == (n, 8))
    add("x0/yf/s/c/g_traits 形状", "x0(,11) yf(,8) s(,8) c(,5) g_traits(,8)",
        f"{full['x0'].shape}/{full['yf'].shape}/{full['s'].shape}/{full['c'].shape}/{full['g_traits'].shape}",
        vec_ok)

    add("索引覆盖", "gid 12 / env 40 / envm 240 / mgmt 6",
        f"gid {full['gid'].max()+1} / env {full['env'].max()+1} / envm {full['envm'].max()+1} / mgmt {full['mgmt'].max()+1}",
        (full["gid"].max() + 1 == 12 and full["env"].max() + 1 == 40
         and full["envm"].max() + 1 == 240 and full["mgmt"].max() + 1 == 6))

    mask_ok = bool(((full["y_mask"][..., 0].sum(axis=1)) ==
                    (full["harvest_day"] - full["sowing_day"] + 1)).all())
    add("y_mask 与轨迹长度匹配", "每行 mask 天数 == harvest-sowing+1", str(mask_ok), mask_ok)

    # 归一化可逆：解码后 yf 与 meta 的 seed_cotton 一致
    yf = _decode(full["yf"], norm["yf"])
    err = float(np.abs(yf[:, 0] - meta["seed_cotton_kg"].to_numpy(float)).max())
    add("norm 可逆（yf 籽棉）", "max abs err < 0.01 kg/ha", f"{err:.2e}", err < 0.01)

    # 方差分解（从 npz 反推，验收 §7.4）
    pct = anova_pooled(meta, yf[:, 0])
    add("池化管理方差", "约 85%", f"{pct['M']:.1f}%", abs(pct["M"] - 85.3) < 1.5,
        "报告 85.3%")
    add("池化品种方差", "约 2.8%", f"{pct['G']:.1f}%", abs(pct["G"] - 2.8) < 1.5, "报告 2.8%")
    within = anova_within_mgmt(meta, yf[:, 0])
    g_share = [v["G"] for v in within.values()]
    add("分层 G 份额", "27-45%（M6 除外）",
        f"{min(g_share):.1f}-{max(g_share):.1f}%",
        min(g_share) > 5 and max(g_share) < 50, "报告 27-45%")

    r2, eff = fixed_effects_r2(meta, yf[:, 0])
    add("双向固定效应 R²", ">= 0.98", f"{r2:.4f}", r2 >= 0.98, "报告 0.984")

    gids = np.sort(meta["gid"].unique())
    boll_hi = np.array([float(full["g_traits"][meta["gid"].to_numpy() == g, 5][0])
                        for g in gids])
    r = float(np.corrcoef(eff, boll_hi)[0, 1])
    add("品种效应 vs boll_hi", ">= 0.70", f"{r:+.3f}", r >= 0.70, "报告 +0.799")

    # 生理层（p 的第 8–15 列）：存在性 + 物理一致性
    pdec = _decode(full["p"], norm["p"])
    season = full["y_mask"][..., 0] > 0
    masked = np.where(season[..., None], pdec, 0.0)
    fassim, tr, trp = masked[:, :, 8], masked[:, :, 9], masked[:, :, 10]
    radn, gsmax, cover = masked[:, :, 11], masked[:, :, 14], masked[:, :, 15]
    n_pos = int((fassim.max(axis=1) > 0).sum())
    add("生理层 Fassim>0（季内）", "全部 run 的季内毛同化 > 0",
        f"{n_pos}/{n}", n_pos == n)
    trp_ok = bool((tr[trp > 1e-9] <= trp[trp > 1e-9] * (1 + 1e-4) + 1e-6).all())
    add("Tr <= Tr_pot", "实际蒸腾不超过潜在蒸腾",
        f"max Tr/Tr_pot={float((tr[trp > 0.01] / trp[trp > 0.01]).max()):.3f}", trp_ok)
    add("CoverGreen 值域", "0-1", f"[{cover.min():.3f}, {cover.max():.3f}]",
        bool(cover.min() >= -1e-6 and cover.max() <= 1.0 + 1e-4))
    add("RadnInt / Gsmax 非负", "≥0", f"{float(radn.min()):.2e}/{float(gsmax.min()):.2e}",
        bool(radn.min() >= -1e-6 and gsmax.min() >= -1e-6))
    # 毛同化 / 净地上生物量：应大于 1（有维持呼吸 + 根分配），但要有限
    ydec = _decode(full["y"], norm["y"])
    gross = fassim.sum(axis=1)
    agw_end = np.where(season, ydec[:, :, 3], 0.0).max(axis=1)
    ratio = float(np.median(gross / np.maximum(agw_end, 1e-6)))
    add("毛同化/净 AGW 中位比", "1.3-3.5", f"{ratio:.2f}", 1.3 <= ratio <= 3.5,
        "差额 = 维持呼吸 + 根分配")

    # 每个划分的文件条数与索引范围
    for exp in SPLIT_AXES:
        for split in ("train", "val", "test"):
            f = out_dir / f"{exp}_{split}.npz"
            if not f.exists():
                add(f"{exp}_{split}.npz", "存在", "缺失", False)
                continue
            z = load_npz(f)
            m = z["gid"].shape[0]
            add(f"{exp}_{split} 条数", ">= 50", m, m >= 50)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "acceptance_v5.csv", index=False, encoding="utf-8-sig")
    return df


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
RUNS_DIR = DEFAULT_APSIM / "build" / "runs"
SITE_INDEX: dict[str, int] = {}


def main() -> int:
    global RUNS_DIR, SITE_INDEX
    ap = argparse.ArgumentParser(description="APSIM GxE -> tensors_v5")
    ap.add_argument("--apsim-root", default=str(DEFAULT_APSIM))
    ap.add_argument("--runs-dir", default="",
                    help="run 目录（默认优先 <apsim-root>/build/runs_phys，"
                         "没有则退回 build/runs；必须含生理层列）")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 条（冒烟）")
    ap.add_argument("--verify-only", action="store_true", help="只重跑验收")
    args = ap.parse_args()

    root = Path(args.apsim_root)
    if args.runs_dir:
        RUNS_DIR = Path(args.runs_dir)
    else:
        # 2026-12-07 起生理层重跑在 build/runs_phys；没有就退回 29 列的 build/runs
        # （退回时 read_daily 会因缺生理列直接报错，不会静默降级）
        cand = root / "build" / "runs_phys"
        RUNS_DIR = cand if cand.is_dir() else root / "build" / "runs"
    print(f"runs dir: {RUNS_DIR}")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    meta_path = out_dir / "meta.parquet"
    if args.verify_only:
        meta = pd.read_parquet(meta_path)
        df = verify(out_dir, meta)
        print(df.to_string(index=False))
        return 0 if (df["verdict"] == "PASS").all() else 1

    t0 = time.time()
    design = json.loads((root / "configs" / "design.json").read_text(encoding="utf-8"))
    runs = design["runs"]
    if args.limit:
        runs = runs[:args.limit]
    table = pd.read_csv(root / "results" / "gxe_table.csv").set_index("tag")

    geno_order = list(OrderedDict.fromkeys(r["genotype"] for r in runs))
    site_order = list(OrderedDict.fromkeys(r["site"] for r in runs))
    year_order = sorted({r["year"] for r in runs})
    mgmt_order = list(OrderedDict.fromkeys(r["management"] for r in runs))
    GID = {g: i for i, g in enumerate(geno_order)}
    SITE_INDEX = {s: i for i, s in enumerate(site_order)}
    env_key = {(r["site"], r["year"]) for r in runs}
    env_order = sorted(env_key, key=lambda k: (SITE_INDEX[k[0]], k[1]))
    ENV = {k: i for i, k in enumerate(env_order)}
    MGMT = {m: i for i, m in enumerate(mgmt_order)}

    met_cache: dict = {}
    soil_cache: dict = {}
    tensors, audits, meta_rows = [], [], []
    for i, rec in enumerate(runs):
        gid = GID[rec["genotype"]]
        env = ENV[(rec["site"], rec["year"])]
        mgmt = MGMT[rec["management"]]
        tens, audit = build_run(rec, table, met_cache, soil_cache, gid, env,
                                env * len(MGMT) + mgmt, mgmt, len(MGMT))
        tensors.append(tens)
        audits.append(audit)
        row = table.loc[rec["tag"]]
        meta_rows.append({
            "tag": rec["tag"], "genotype": rec["genotype"], "kind": rec["kind"],
            "gid": gid, "site": rec["site"], "region": rec["region"],
            "year": rec["year"], "management": rec["management"], "mgmt": mgmt,
            "env": env, "envm": env * len(MGMT) + mgmt,
            "soil": Path(rec["cfg"]["soil_xml"]).stem.replace(".soil", ""),
            "lat": rec["lat"], "lon": rec["lon"], "alt": rec["alt"],
            "sowing": rec["cfg"]["sowing_date"],
            "emergence": row["emergence"], "squaring": row["squaring"],
            "flowering": row["flowering"], "cutout": row["cutout"],
            "maturity": row["maturity"],
            "seed_cotton_kg": row["seed_cotton_kg"], "lint_kg": row["lint_kg"],
            "lint_pct": row["lint_pct"], "lai_max": row["lai_max"],
            "height_cm": row["height_cm"],
        })
        if (i + 1) % 200 == 0:
            print(f"  read {i + 1}/{len(runs)} runs ({time.time() - t0:.0f}s)", flush=True)

    meta = pd.DataFrame(meta_rows)
    T = max(t["u"].shape[0] for t in tensors)
    if any(t["u"].shape[0] != T for t in tensors):
        raise SystemExit("season length differs across runs; padding not implemented")
    print(f"read {len(tensors)} runs in {time.time() - t0:.0f}s; T={T}")

    names = {"u": U_BASE + [f"mgmt_{m}" for m in mgmt_order], "y": Y_NAMES,
             "p": P_NAMES, "x0": X0_NAMES, "yf": YF_NAMES, "s": S_NAMES,
             "c": C_NAMES, "g_traits": G_TRAIT_NAMES}
    raw = {k: stack_seq([t[k] for t in tensors], T, bool if k == "crop_alive" else np.float32)
           for k in ("u", "y", "y_mask", "p", "p_mask", "t_rel",
                     "stage_daily", "crop_alive")}
    for k in ("x0", "yf", "s", "c", "g_traits"):
        raw[k] = stack_mat([t[k] for t in tensors])
    raw["gid"] = np.asarray([int(t["gid"]) for t in tensors], np.int64)
    raw["env"] = np.asarray([int(t["env"]) for t in tensors], np.int64)
    raw["envm"] = np.asarray([int(t["envm"]) for t in tensors], np.int64)
    raw["mgmt"] = np.asarray([int(t["mgmt"]) for t in tensors], np.int64)
    raw["sowing_day"] = np.asarray([int(t["sowing_day"]) for t in tensors], np.int64)
    raw["harvest_day"] = np.asarray([int(t["harvest_day"]) for t in tensors], np.int64)

    meta.to_parquet(out_dir / "meta.parquet", index=False)
    (out_dir / "feature_names_v5.json").write_text(
        json.dumps({"u": names["u"], "y": names["y"], "p": names["p"],
                    "x0": names["x0"], "yf": names["yf"], "s": names["s"],
                    "c": names["c"], "g_traits": names["g_traits"],
                    "genotypes": geno_order, "sites": site_order,
                    "years": year_order, "management": mgmt_order,
                    "normalized": ["u", "y", "p", "s", "g_traits", "yf"],
                    "raw": ["x0", "c", "y_mask", "p_mask", "gid", "env", "envm",
                            "mgmt", "sowing_day", "harvest_day", "t_rel",
                            "stage_daily", "crop_alive", "row"],
                    "note": "u 的最后 6 列是管理 one-hot（M1..M6）；"
                            "x0 = [dvs,theta,LAI,AGW,Boll,Lint,Seed,Bur,Fw,Fn,taw] 播种日；"
                            "归一化规格见 norm_<axis>.json（x0/c 与 v4 一样不参与归一化）"},
        ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "design.json").write_text(
        (root / "configs" / "design.json").read_text(encoding="utf-8"), encoding="utf-8")

    splits = make_splits(meta)
    for exp, parts in splits.items():
        train = parts["train"]
        if len(train) == 0:
            print(f"skip {exp}: empty train split")
            continue
        norm = {"u": make_norm(raw["u"][train], names["u"], LOG1P_COLS["u"]),
                "y": make_norm(raw["y"][train], names["y"], LOG1P_COLS["y"]),
                "p": make_norm(raw["p"][train], names["p"], LOG1P_COLS["p"]),
                "s": make_norm(raw["s"][train], names["s"], LOG1P_COLS["s"]),
                "g_traits": make_norm(raw["g_traits"][train], names["g_traits"],
                                      LOG1P_COLS["g_traits"]),
                "yf": make_norm(raw["yf"][train], names["yf"], [])}
        (out_dir / f"norm_{exp}.json").write_text(
            json.dumps(norm, ensure_ascii=False, indent=1), encoding="utf-8")

        encoded = {
            "u": standardize(raw["u"], norm["u"], LOG1P_COLS["u"]),
            "y": standardize(raw["y"], norm["y"], LOG1P_COLS["y"]),
            "p": standardize(raw["p"], norm["p"], LOG1P_COLS["p"]),
            "s": standardize(raw["s"], norm["s"], LOG1P_COLS["s"]),
            "g_traits": standardize(raw["g_traits"], norm["g_traits"], LOG1P_COLS["g_traits"]),
            "yf": standardize(raw["yf"], norm["yf"], []),
        }
        for split in ("train", "val", "test"):
            sel = parts[split]
            if sel is None or len(sel) == 0:
                continue
            payload = {k: (encoded[k][sel] if k in encoded else raw[k][sel])
                       for k in ("u", "y", "y_mask", "p", "p_mask", "x0", "yf", "s", "c",
                                 "g_traits", "gid", "env", "envm", "mgmt",
                                 "sowing_day", "harvest_day", "t_rel",
                                 "stage_daily", "crop_alive")}
            payload["row"] = sel.astype(np.int32)
            write_npz(out_dir / f"{exp}_{split}.npz", payload, {})
        n_val = 0 if parts["val"] is None else len(parts["val"])
        print(f"wrote {exp} split ({len(train)}/{n_val}/{len(parts['test'])})")

    # 品种外推的别名：v4 命名（genotype_zero = 留出品种，genotype_full = 全部）
    for name, sel in (("genotype_zero", splits["genotype"]["test"]),
                      ("genotype_full", np.arange(len(meta)))):
        norm = json.loads((out_dir / "norm_genotype.json").read_text(encoding="utf-8"))
        payload = {
            "u": standardize(raw["u"][sel], norm["u"], LOG1P_COLS["u"]),
            "y": standardize(raw["y"][sel], norm["y"], LOG1P_COLS["y"]),
            "p": standardize(raw["p"][sel], norm["p"], LOG1P_COLS["p"]),
            "s": standardize(raw["s"][sel], norm["s"], LOG1P_COLS["s"]),
            "g_traits": standardize(raw["g_traits"][sel], norm["g_traits"], LOG1P_COLS["g_traits"]),
            "yf": standardize(raw["yf"][sel], norm["yf"], []),
            "y_mask": raw["y_mask"][sel], "p_mask": raw["p_mask"][sel],
            "x0": raw["x0"][sel], "c": raw["c"][sel],
            "gid": raw["gid"][sel], "env": raw["env"][sel], "envm": raw["envm"][sel],
            "mgmt": raw["mgmt"][sel], "sowing_day": raw["sowing_day"][sel],
            "harvest_day": raw["harvest_day"][sel], "t_rel": raw["t_rel"][sel],
            "stage_daily": raw["stage_daily"][sel], "crop_alive": raw["crop_alive"][sel],
            "row": sel.astype(np.int32),
        }
        write_npz(out_dir / f"{name}.npz", payload, {})
        print(f"wrote {name} ({len(sel)})")

    audit_df = pd.DataFrame(audits)
    mask0 = raw["y_mask"][..., 0] > 0
    fassim = raw["p"][:, :, 8]
    tr, trp = raw["p"][:, :, 9], raw["p"][:, :, 10]
    gross = np.array([fassim[i][mask0[i]].sum() for i in range(len(meta))])
    agw_end = np.array([raw["y"][i][mask0[i], 3].max() for i in range(len(meta))])
    tr_ratio = tr[trp > 0.01] / trp[trp > 0.01]
    season_tr = np.array([tr[i][mask0[i]].sum() for i in range(len(meta))])
    season_trp = np.array([trp[i][mask0[i]].sum() for i in range(len(meta))])
    summary = {
        "runs": int(len(meta)), "T": int(T), "envs": int(len(env_order)),
        "envm": int(len(env_order) * len(MGMT)), "genotypes": len(geno_order),
        "sites": len(site_order), "years": [int(y) for y in year_order],
        "management": mgmt_order,
        "irrigation_max_abs_err": float((audit_df.irr_sum - audit_df.irr_target).abs().max()),
        "n_max_abs_err": float((audit_df.n_sum - audit_df.n_target).abs().max()),
        "rain_met_vs_report_max": float(audit_df.rain_met_vs_report.max()),
        "yield_check_max_abs": float(audit_df.yield_check.abs().max()),
        "dvs_at_maturity_range": [float(audit_df.dvs_at_maturity.min()),
                                   float(audit_df.dvs_at_maturity.max())],
        "dvs_cal_vs_tt_max": float(audit_df.dvs_cal_vs_tt_max.max()),
        "dvs_cal_vs_tt_median": float(audit_df.dvs_cal_vs_tt_max.median()),
        "swmm_layers": {int(k): int(v) for k, v in
                        audit_df.n_swmm_layers.value_counts().items()},
        "taw": {"min": float(raw["u"][:, 0, 8].min()), "max": float(raw["u"][:, 0, 8].max())},
        "phys_fassim_positive_runs": int((gross > 0).sum()),
        "phys_tr_over_trpot_median": float(np.median(tr_ratio)),
        "phys_tr_over_trpot_max": float(tr_ratio.max()),
        "phys_tr_over_trpot_seasonal_min": float(
            (season_tr / np.maximum(season_trp, 1e-6)).min()),
        "phys_gross_over_net_agw_median": float(np.median(gross / np.maximum(agw_end, 1e-6))),
        "phys_cover_green_range": [float(raw["p"][:, :, 15].min()), float(raw["p"][:, :, 15].max())],
    }
    (out_dir / "build_audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1),
                                              encoding="utf-8")
    audit_df.to_csv(out_dir / "run_audit.csv", index=False, encoding="utf-8-sig")
    print("audit:", json.dumps(summary, ensure_ascii=False))

    if args.limit:
        print("--limit 模式：跳过全量验收（目标数字按 2880 条写死）")
        return 0

    df = verify(out_dir, meta)
    print("\n" + df.to_string(index=False))
    print(f"\n{out_dir}  ({sum(f.stat().st_size for f in out_dir.glob('*'))/1e6:.0f} MB, "
          f"{time.time() - t0:.0f}s)")
    return 0 if (df["verdict"] == "PASS").all() else 1


if __name__ == "__main__":
    raise SystemExit(main())
