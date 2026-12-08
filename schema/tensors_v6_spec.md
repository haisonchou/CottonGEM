# tensors_v6 标准（v5 的 schema + 土壤与站点交叉）

> 与 `tensors_v5_spec.md` 的**唯一结构差异**是索引的语义与基数：v5 里土壤是站点的函数
> （8 站只有 5 套剖面，`soil == f(site)`），所以没有独立的土壤外推轴；v6 把每个站放到每套剖面上跑。

## 1. 设计

```
14,400 = 12 品种 × 8 站点 × 5 土壤剖面 × 5 年（2020–2024）× 6 管理
         其中 6,840 条 plausible（本站剖面或同区域剖面），7,560 条为跨区域反事实
```

| 轴 | 基数 | 说明 |
|---|---|---|
| `gid` | 12 | 3 实测（ZM113/ZM1003/XLZ63）+ 9 虚拟（`V_{early,mid,late}_{055,065,072}`） |
| `site` | 8 | SHZ/CHAN/SHAW（北疆）、AKSU/ARAL/KASH/KORL/TUMX（南疆） |
| `soil` | 5 | AKSU/CHAN/SHZ/TUMX/BQZ，与 `site` **独立** |
| `year` | 5 | 2020–2024 |
| `mgmt` | 6 | M1–M6 |

## 2. 索引语义（**与 v5 不同**）

| 索引 | v5 | v6 |
|---|---|---|
| `env` | `(site, year)` = 40 | **`(site, soil, year)` = 200** |
| `envm` | `env × 6 + mgmt` = 240 | **`env × 6 + mgmt` = 1,200** |

排序：`env` 按 `(site_index, soil_index, year)`；`site_index`/`soil_index` 见 `meta.parquet`。

## 3. 张量与列（与 v5 完全一致）

`u (N,275,17)`、`y (N,275,8)`、`p (N,275,16)`、`y_mask`、`p_mask`、`x0 (11)`、`yf (8)`、`s (8)`、
`c (5)`、`g_traits (8)`，列名与单位见 `tensors_v5_spec.md` §3 与 `feature_names_v6.json`。
归一化、`log1p` 列、`x0`/`c` 存原始值等口径全部沿用 v5（见 `DATA-gxe-tensors-v5` 报告 §2）。

## 4. `meta.parquet` 新增列

| 列 | 含义 |
|---|---|
| `soil_index` | 剖面索引 0–4 |
| `native_soil` | 该剖面是否为本站的原生剖面 |
| `plausible` | 本站 + 本剖面是否生态合理（本站或同区域）；**论文主表只用 `plausible=True` 的子集** |

## 5. 划分（6 组）

| 轴 | train | val | test | 语义 |
|---|---|---|---|---|
| `id` | 70 % 的 `envm` 整组 | 15 % | 15 % | 同分布（**按 `envm` 分组**，v5 的按轨迹随机已废） |
| `year` | 2020–2022 | 2023 | 2024 | 气象年外推 |
| `site` | 6 站 | KASH | SHZ | 站点外推（每站含全部 5 套剖面） |
| `soil` | AKSU/CHAN/SHZ | TUMX | BQZ | **土壤外推（现在与站点独立）** |
| `genotype` | 11 品种 | train 内 15 % | XLZ63 | 品种零样本 |
| `mgmt` | M1–M4 | M6 | M5 | 管理外推 |

## 6. 验收

`acceptance_v6.csv` 覆盖：文件数/条数/三个主形状/索引基数/`site×soil`=40/`plausible`=6,840/
`y_mask` 与轨迹长度一致/归一化可逆/五因子方差分解/固定效应 R²/每折条数。

方差分解用**顺序（Type I）平方和**：G → site → soil → year → mgmt → 残差，报告各因子占总平方和的百分比
与 `R²`。注意这与 v5 的 G/E/M 三项分解**不可直接比较**（v5 的"环境"把站点、土壤、年份混在一起）。

## 7. 生成

```powershell
cd D:\zhugl\research\dssat\APSIM-GxE
python tools\design_v6.py                     # configs/design_v6.json
python tools\runall.py --design configs\design_v6.json --rundir build\runs_v6 `
    --out results\gxe_runs_v6.jsonl --workers 14 --skip-existing

cd D:\zhugl\research\cotton-process-model
python -m cpm.pipeline.build_tensors_v6        # -> data/tensors_v6
python -m cpm.pipeline.build_tensors_v6 --verify-only
```
