# tensors_v5 标准（G×E 数据集张量格式）

> **来源**：`D:\zhugl\research\dssat\APSIM-GxE` 的产出（`results/gxe_table.csv` + `build/runs/*.db`）。
> **目标**：把 288 条 G×E 模拟转成与 `tensors_v4` 同构的张量格式，供品种层训练。
> **本文件只定义格式**；生成脚本见 §9，下游用法见 §8。

---

## 1. 设计矩阵（已生成）

```
288  = 8 品种 × 6 站点 × 2 年 × 3 管理     （v1，2023–2024，results/v1_288/）
2880 = 12 品种 × 8 站点 × 5 年 × 6 管理    （v2 全量，2020–2024，2026-12-07 已跑通）
```

> **全量版（2880 条）已于 2026-12-07 生成**：12 品种 / 40 env（8 站 × 5 年）/ 240 envm / 6 管理，
> 结果与验收见 `D:\zhugl\research\dssat\APSIM-GxE\REPORT-full-GxE-2026-12-07.md`，
> 规格见 `docs/13-GxE全量生成规格.md`。本标准的张量结构对两版通用，只换维度
> （`u` 的 `mgmt_one-hot` 全量版为 6 列，`gid/env/envm/mgmt` 为 12/40/240/6）。
> **tensors_v5 的 npz 已于 2026-12-07 生成**（`data/tensors_v5/`，20 个 npz / 311 MB，`p` 16 列含生理层），
> 生成脚本 `cpm/pipeline/build_tensors_v5.py`，验收与复核见
> `reports/01-data/DATA-gxe-tensors-v5-2026-12-07.md`。

下表是 **v1（288 条）** 的轴，全量版见 `docs/13` §1：

| 轴（v1） | 水平 |
|---|---|
| 品种（8） | `ZM113 / ZM1003 / XLZ63`（3 实测）+ `V_early_hi / V_early_lo / V_mid_hi / V_late_hi / V_late_lo`（5 虚拟，参数交叉，**必须标 `kind`**） |
| 站点（6） | SHZ / CHAN（北疆）、AKSU / ARAL / KASH / KORL（南疆） |
| 年份（2） | 2023 / 2024 |
| 管理（3） | M1_low（密度12 / N100 / 灌300）、M2_mid（18/250/450）、M3_high（24/450/600） |

- v1：`env` = 站点×年 = **12**；`envm` = 站点×年×管理 = **36**。
- 全量：12 品种（3 实测 + 9 虚拟 `V_{early,mid,late}_{055,065,072}`）/ 8 站 / 5 年 / 6 管理，
  `env` = 40、`envm` = 240。

---

## 2. 张量结构（下表是**单条记录**的形状；每个 npz 是 N 条一批）

| 张量 | 形状 | 含义 |
|---|---|---|
| `u` | (T, 17) | 逐日驱动（11）+ 管理 one-hot（6） |
| `y` | (T, 8) | 逐日目标（可观测） |
| `y_mask` | (T, 8) | 目标掩码（播种 → 成熟） |
| `p` | (T, 16) | 胁迫/土壤水 8 列（Fw/Fn/SWmm1-6）+ 生理层 8 列（见 §3.3） |
| `p_mask` | (T,) | p 层掩码 |
| `x0` | (11,) | 初始状态（播种日） |
| `yf` | (8,) | 终期（产量/生育期/衣分/Lint） |
| `s` | (8,) | 土壤静态（0–60 cm 加权） |
| `c` | (5,) | 站点静态（lat/lon/elev/region/site_index） |
| `gid` | int | 品种索引 0–11 |
| `env` | int | 环境索引 0–39 |
| `envm` | int | 环境×管理索引 0–239 |
| `mgmt` | int | 管理档 0–5 |
| `g_traits` | (8,) | 品种性状（校准参数） |
| `sowing_day` / `harvest_day` | int | 切片边界（数组下标） |
| `t_rel` | (T,) | 相对时间（距播种天数） |

> 另有 `stage_daily (T,)`（0 播前 / 1 播种 / 2 出苗 / 3 现蕾 / 4 开花 / 5 cutout / 6 成熟）、
> `crop_alive (T,)` 和 `row (N,)`（指向 `meta.parquet` 的行号），便于回溯。

---

## 3. 字段清单

### 3.1 `u`（17 列 = 11 驱动 + 6 管理 one-hot）

| # | 列 | 单位 | 来源 |
|---|---|---|---|
| 0 | `tmax` | °C | `.met` |
| 1 | `tmin` | °C | `.met` |
| 2 | `srad` | MJ/m²/d | `.met` |
| 3 | `rain` | mm/d | `.met` |
| 4 | `et0` | mm/d | Hargreaves（同 v4） |
| 5 | `irrigation` | mm/d | 按 `cfg` 的管理器参数逐日重放（`.db` 无此列） |
| 6 | `N_applied` | kg N/ha/d | 同上（随水滴施） |
| 7 | `density` | 万株/ha | 管理档 |
| 8 | `taw` | mm | 土壤（0–60 cm） |
| 9 | `doy_sin` | — | DOY 三角 |
| 10 | `doy_cos` | — | DOY 三角 |
| 11–16 | `mgmt_M1 … mgmt_M6` | — | **管理 one-hot（关键：管理作为显式输入）** |

> **注意**：v5 **没有 film（覆膜）**。管理方差占 85.3%（全量版，`APSIM-GxE` §6），
> 若只靠 `density/N/irrigation` 数值，管理档的「组合效应」可能学不到，
> 所以额外给 6 列 `mgmt_one-hot`，或下游按 `mgmt` 分层训练。
> v1（288 条）版管理只有 3 档，one-hot 为 3 列、`u` 宽 14。

### 3.2 `y`（8 列，目标）

| # | 列 | 单位 | 来源 |
|---|---|---|---|
| 0 | `dvs` | — | **出苗 0 / 开花 1 / 成熟 2，在 APSIM 的累计热时间上分段线性**（三个日期做锚点；日热时间取 `Phenology.ThermalTime`）。日历插值是旧口径，只留作审计对照（`build_audit.json` 的 `dvs_cal_vs_tt_*`） |
| 1 | `theta` | — | `SWmm(1-6)` 转体积含水率后按 0–60 cm 层厚加权除以 TAW（DailyReport 无根深） |
| 2 | `LAI` | — | `Cotton.Leaf.LAI` |
| 3 | `AGW` | g/m² | `Cotton.AboveGround.Wt` |
| 4 | `Boll` | g/m² | `Cotton.Boll.Wt` |
| 5 | `Lint` | g/m² | `Cotton.Lint.Wt` |
| 6 | `Seed` | g/m² | `Cotton.Seed.Wt` |
| 7 | `Bur` | g/m² | `Cotton.Bur.Wt` |

> **与 v4 的差异**：v5 **没有叶/茎/根分解**（APSIM DailyReport 只给 AboveGround 整体），
> **没有 NO3/AGN**（氮状态），所以 y 从 v4 的 10 列改为 8 列。

### 3.3 `p`（16 列 = 胁迫/土壤水 8 + 生理层 8）

| # | 列 | 单位 | 来源 |
|---|---|---|---|
| 0 | `Fw` | — | `Cotton.Leaf.Fw`（水分胁迫因子） |
| 1 | `Fn` | — | `Cotton.Leaf.Fn`（氮胁迫因子） |
| 2–7 | `SWmm1..6` | mm | 6 层土壤水（TUMX 剖面只有 4 层，后两列恒 0） |
| 8 | `Fassim` | g DM/m²/d | `Cotton.Leaf.DMSupply.Fixation`（日毛同化，≈ `RueAct × RadnInt`） |
| 9 | `Tr` | mm/d | `Cotton.Leaf.Transpiration`（实际蒸腾） |
| 10 | `Tr_pot` | mm/d | `Cotton.Leaf.PotentialEP`（潜在蒸腾） |
| 11 | `RadnInt` | MJ/m²/d | `Cotton.Leaf.Photosynthesis.RadnInt`（截获短波辐射） |
| 12 | `RueAct` | g DM/MJ | `Cotton.Leaf.Photosynthesis.RueAct`（当日实际光能利用率） |
| 13 | `RueScale` | — | `Cotton.Leaf.Photosynthesis.RueReductionFactor`（温度/氮/VPD 综合应力） |
| 14 | `Gsmax` | m/s | `Cotton.Leaf.Gsmax`（潜在气孔导度） |
| 15 | `CoverGreen` | — | `Cotton.Leaf.CoverGreen`（绿色覆盖度） |

> **口径（2026-12-07 更正）**：APSIM-Cotton 是 `SimpleLeaf + RUEModel` 的 **RUE 供应模型**，
> 输出的是**日尺度冠层**量：毛同化 `DMSupply.Fixation`、蒸腾/潜在蒸腾、截获辐射、RUE 应力标量、
> 潜在导度 `Gsmax`、覆盖度。它**没有叶级瞬时气体交换**——没有 Pn（µmol CO₂ m⁻² s⁻¹）、
> 没有实际 Gs、没有 Ci。v4 里的 `pn_leaf_noon / gs_leaf_noon / ci_leaf_noon / *l6800`
> 是 `D:\APSIM` 数据仓用后处理算子算出来的，不是 APSIM 原生输出。
>
> 生理层需要 `APSIM-GxE/tools/build.py` 的 DailyReport（2026-12-07 起 37 列）与对应的重跑；
> 旧 `.db`（29 列）只能在 `p` 里给前 8 列。

### 3.4 `yf`（8 列，终期）

| # | 列 | 单位 | 来源 |
|---|---|---|---|
| 0 | `seed_cotton` | kg/ha | `gxe_table.csv` |
| 1 | `lint` | kg/ha | `gxe_table.csv` |
| 2–5 | `emergence_das / squaring_das / flowering_das / maturity_das` | d | `gxe_table.csv` |
| 6 | `lai_max` | — | `gxe_table.csv` |
| 7 | `height_cm` | cm | `gxe_table.csv` |

### 3.5 `g_traits`（8 列，品种性状）

来自 `APSIM-GxE/configs/design.json` 每条的 `cfg['plant_params']`（9 个虚拟品种不在
`genotypes.json` 里，只有 3 个实测品种在）：
`emergence_tt / squaring_tt / flowering_tt / cutout_tt / maturing_tt / boll_hi / lint_frac / bur_frac`。

> 这是**校准后的 APSIM 参数**，属于「模拟器内部参数」，**只能做事后对照**（同 v4 红线：
> `g_traits` 不进模型输入）。

---

## 4. 文件布局

```
data/tensors_v5/                 # 不入库，用 build_tensors_v5.py 重建
  feature_names_v5.json          # 上述列名 + 品种/站点/管理顺序
  design.json                    # 2880 条设计（直接从 APSIM-GxE 复制）
  meta.parquet                   # tag/genotype/kind/site/region/year/management/gid/env/envm/mgmt/soil/lat/lon/alt/物候/终期性状
  norm_id.json  norm_year.json  norm_site.json  norm_soil.json  norm_genotype.json  norm_mgmt.json
  {id,year,site,soil,genotype,mgmt}_{train,val,test}.npz     # 18 个
  genotype_zero.npz              # 留出品种（= XLZ63 的 240 条）
  genotype_full.npz              # 全部 2880 条（验收/统计用）
  build_audit.json               # 转换期对账（灌溉/氮/气象/截断点）
  run_audit.csv                  # 逐 run 对账明细
  acceptance_v5.csv              # 验收结果（§7）
```

每个 npz 是**一批轨迹**（不是一条）：`u` 形状 `(N, 275, 17)`，`gid` 形状 `(N,)` 等，与 v4 一致。
`T = 275`（03-01 … 11-30），轨迹有效区间由 `sowing_day` / `harvest_day`（数组下标）与
`y_mask` 给出。

> **归一化**：`u/y/p/s/g_traits/yf` 存的是标准化值（规格见 `norm_<axis>.json`，`_decode` 还原），
> `x0` 与 `c` 与 v4 一样存原始值；`feature_names_v5.json` 的 `normalized` / `raw` 两个清单是权威。

---

## 5. 划分（6 组，命名沿用 v4；下表为全量版实际值）

| 轴 | train | val | test | 说明 |
|---|---|---|---|---|
| `id` | 2016 | 432 | 432 | 随机 70/15/15（仅供跑通，不用于结论） |
| `year` | 2020–2022（1728） | 2023（576） | 2024（576） | 年外推 |
| `site` | 6 站（2160） | KASH（360） | SHZ（360） | 站外推，留锚点站石河子 |
| `soil` | SHZ/CHAN/AKSU（1800） | TUMX 剖面（720） | BQZ 剖面（360） | 5 套剖面已全部用上；BQZ 的 DUL 0.286 唯一不同 |
| `genotype` | 11 品种（2244） | train 内 15 %（396） | XLZ63（240） | 品种外推（**关键**），`genotype_zero` = 同一批 |
| `mgmt` | M1–M4（1920） | M6 限水（480） | M5 高密高氮（480） | 管理外推 |

> 每折测试集 ≥240 条，满足 `docs/04` §6.4 的「≥50 条」。
> v1（288 条）版沿用旧口径：`year` 2023→2024、`site` 5 站/1 站、管理 2 档/1 档。

---

## 6. 与 tensors_v4 的差异（务必知道）

| 项 | v4 | v5（全量版） |
|---|---|---|
| 条数 / 环境 | 1360 / 26 | **2880 / 40（envm 240）** |
| 品种 | 12（全实测/率定） | **12（3 实测 + 9 虚拟）** |
| 管理 | T1–T12（12 处理） | **M1–M6（6 档，用 one-hot）** |
| `y` | 10 列（含 NO3/AGN，4 器官） | **8 列（无氮，只有 AGW+Boll/Lint/Seed/Bur）** |
| `p` | 12 列（Pn/Gs/Ci/Tr/GPP） | **16 列（Fw/Fn/SWmm1-6 + Fassim/Tr/Tr_pot/RadnInt/RueAct/RueScale/Gsmax/CoverGreen）** |
| 管理方差 | 未单独报告 | **85.3 %（分层后 G 8.0–44.7 %）** |
| 品种信号 | G 13% / E 71% | **分层后 G 27–45 % / G×E 4.5–9.8 %（M6 除外）** |

---

## 7. 验收

1. 2880 条全部 `ok=True`（无失败/缺成熟）——上游 §6 已验，本层再查一次 `yf` 与 `gxe_table.csv` 一致；
2. 每个 npz 的 `u/y/p/x0/yf/s/c/g_traits` 形状一致、`y_mask` 与 `sowing_day/harvest_day` 匹配；
3. `env` 40 个、`envm` 240 个、`gid` 12 个、`mgmt` 6 个，覆盖完整；
4. 方差分解复现：池化 M 85.3 % / G 2.8 %，分层 G 8.0–44.7 %（与上游报告逐位一致）；
5. 双向固定效应 R²≥0.98（实测 0.9836）、品种效应 vs `boll_hi` r≥0.70（实测 +0.799）；
6. 生理层可用：季内 `Fassim > 0`、`Tr ≤ Tr_pot`、`CoverGreen ∈ [0,1]`、
   毛同化/净 AGW 中位比落在 1.3–3.5（差额是维持呼吸与根分配）。

> 机器可读结果：`data/tensors_v5/acceptance_v5.csv`；完整结论见
> `reports/01-data/DATA-gxe-tensors-v5-2026-12-07.md`。

---

## 8. 下游用法

```python
# 训练（管理显式输入）
python -m cpm.train.train_mgmt --exp genotype --use-cultivar \
    --phys-loss          # v5 的 p 第 8/9 列就是 Fassim/Tr，可直接接 phys-loss
    --yield-weight 0 --integrator rk2 --batch 256 --device cuda \
    --data data/tensors_v5 --out data/runs/cult_v5

# 秩相关（品种层 z_g vs boll_hi / 熟性）
python -m cpm.train.eval_cultivar_ranks --ckpt ... --train-split genotype_train
```

**关键**：
- **管理必须显式输入**（`u` 的 6 列 `mgmt_one-hot` 或按 `mgmt` 分层），否则 85.3 % 的管理方差会淹没品种；
- `--phys-loss` 现在**可以复用**：v4 用 gpp/tr，v5 用 `p[:,8]`（Fassim，g DM/m²/d）与 `p[:,9]`（Tr，mm/d）；
  注意 Fassim 是毛同化（含根分配与呼吸），v4 的 GPP 是碳同化，量纲要先换算（×0.42 g C/g DM 量级）；
- 9 个虚拟品种**只能用于训练/验证**，不能当实测品种报告；
- `model_mgmt.py` 是 11 状态（含 N 与表层水），**不能直接吃 v5 的 8 列目标**，需要 8 列版本或去掉 N 支路。

---

## 9. 实现（已落地）

脚本：`cpm/pipeline/build_tensors_v5.py`

1. 读 `APSIM-GxE/configs/design.json`（2880 条）+ `results/gxe_table.csv`（终期性状）+ `build/runs/*.db`（日轨迹）；
2. 对每条：读 DailyReport（**37 列**，2026-12-07 起含生理层）→ 填 `y`（8 列）/`p`（16 列）/`x0`；
3. 从 `cfg` 重放灌溉/施氮（`build.py` 的三个管理器）→ 填 `u` 的第 5/6 列与 6 列 one-hot；
4. 从 `.soil.xml` 读层参数 → 0–60 cm 加权填 `s`（8 维）；
5. 从 `cfg['plant_params']` 读 8 个品种参数 → 填 `g_traits`；
6. 按 §5 生成 6 组划分；
7. 用各折 train 统计量写 `norm_*.json`（`log1p_cols` 见 `build_tensors_v5.py` 的 `LOG1P_COLS`）；
8. 验收（§7）并写 `acceptance_v5.csv` / `build_audit.json`。

> DailyReport 只有 29 列的旧 `.db` 会在读入时**直接报错**并提示重跑命令
> （`python tools/runall.py --workers 14 --rundir build/runs_phys`），不会静默给一个没有生理层的 `p`。

> 参考 `cpm/train/data_v4.py` 的 `V4Dataset`（张量→样本切片、`_decode` 归一化、`collate`），
> v5 的 loader 可直接复用其结构，只改列名与维度（下一步，见报告 §7）。
