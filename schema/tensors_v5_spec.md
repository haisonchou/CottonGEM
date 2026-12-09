# Tensor specification — `core-2880` (core design)

> Version 1.0.0 · 2026-12-08. This document defines the layout of `data/core-2880/`.
> The extended version (`full-14400`) uses the same channels and differs only in its indices —
> see `tensors_v6_spec.md`.

## 1. Design matrix

```
2,880 = 12 genotypes × 40 environments × 6 management regimes
        environment = 8 sites × 5 years (2020–2024);  envm = env × 6 = 240
```

| Axis | Levels |
|---|---|
| Genotype (12) | 3 field cultivars (`ZM113`, `ZM1003`, `XLZ63`) + 9 synthetic (`V_{early,mid,late}_{055,065,072}`) |
| Environment (40) | SHZ, CHAN, SHAW (north) · AKSU, ARAL, KASH, KORL, TUMX (south) × 2020–2024 |
| Management (6) | M1–M6: density 12/18/24 plants m⁻², N 100/250/450 kg N ha⁻¹, irrigation 300/450/600 mm |

**In this version the soil profile is a function of the site** (each site uses one profile), so the
`soil` axis is not independent of `site`. Use `full-14400` for anything involving soil extrapolation.

## 2. Tensors

Each `.npz` holds a batch of `N` trajectories over a fixed 275-day window (1 March – 30 November).
`T = 275` in the released files.

| Key | Shape | Content | Stored as |
|---|---|---|---|
| `u` | (N, T, 17) | 11 daily drivers + 6 management one-hot | standardized |
| `y` | (N, T, 8) | 8 observed states | standardized |
| `y_mask` | (N, T, 8) | 1 from sowing to maturity | raw |
| `p` | (N, T, 16) | 8 stress/soil-water channels + 8 physiological channels | standardized |
| `p_mask` | (N, T) | 1 where `p` is defined | raw |
| `x0` | (N, 11) | state at sowing | **raw** |
| `yf` | (N, 8) | terminal table (yield, phenology, peak LAI, height) | standardized |
| `s` | (N, 8) | soil, 0–60 cm thickness-weighted | standardized |
| `c` | (N, 5) | site static vector | **raw** |
| `g_traits` | (N, 8) | generating genotype traits — **labels, never inputs** | standardized |
| `gid`, `env`, `envm`, `mgmt` | (N,) | 0-based indices | raw |
| `sowing_day`, `harvest_day` | (N,) | indices into the 275-day window | raw |
| `t_rel` | (N, T) | days since sowing | raw |
| `stage_daily` | (N, T) | 0 pre-sow · 1 sowing · 2 emergence · 3 squaring · 4 flowering · 5 cutout · 6 maturity | raw |
| `crop_alive` | (N, T) | 1 while the crop is alive | raw |
| `row` | (N,) | row index into `meta.parquet` | raw |

`envm = env * n_mgmt + mgmt`.

## 3. Channels

### 3.1 `u` — drivers (17)

| # | Column | Unit | Source |
|---|---|---|---|
| 0 | `tmax` | °C | `.met` |
| 1 | `tmin` | °C | `.met` |
| 2 | `srad` | MJ m⁻² d⁻¹ | `.met` |
| 3 | `rain` | mm d⁻¹ | `.met` |
| 4 | `et0` | mm d⁻¹ | Hargreaves, computed from the `.met` record |
| 5 | `irrigation` | mm d⁻¹ | replayed from the management schedule in `design.json` (the APSIM DailyReport has no irrigation column) |
| 6 | `N_applied` | kg N ha⁻¹ d⁻¹ | replayed the same way |
| 7 | `density` | plants m⁻² | management regime |
| 8 | `taw` | mm | soil, 0–60 cm |
| 9–10 | `doy_sin`, `doy_cos` | — | day-of-year encoding |
| 11–16 | `mgmt_M1 … mgmt_M6` | — | management one-hot |

### 3.2 `y` — observed states (8)

| # | Column | Unit | Source |
|---|---|---|---|
| 0 | `dvs` | — | 0 at emergence, 1 at flowering, 2 at maturity; piecewise-linear on **cumulative thermal time**, anchored at the three APSIM stage dates (calendar interpolation is kept only as an audit series) |
| 1 | `theta` | — | root-zone volumetric water, `SWmm(1–6)` weighted by layer thickness and divided by TAW |
| 2 | `LAI` | m² m⁻² | `Cotton.Leaf.LAI` |
| 3 | `AGW` | g m⁻² | `Cotton.AboveGround.Wt` |
| 4–7 | `Boll`, `Lint`, `Seed`, `Bur` | g m⁻² | the corresponding APSIM pools |

### 3.3 `p` — mechanism layer (16)

| # | Column | Unit | Meaning |
|---|---|---|---|
| 0–1 | `Fw`, `Fn` | — | water and nitrogen stress factors |
| 2–7 | `SWmm1 … SWmm6` | mm | soil water by layer |
| 8 | `Fassim` | g DM m⁻² d⁻¹ | daily gross assimilation (`DMSupply.Fixation`) |
| 9–10 | `Tr`, `Tr_pot` | mm d⁻¹ | actual and potential transpiration |
| 11 | `RadnInt` | MJ m⁻² d⁻¹ | intercepted radiation |
| 12–13 | `RueAct`, `RueScale` | — | realized RUE and its stress reduction factor |
| 14 | `Gsmax` | mm s⁻¹ | maximum stomatal conductance |
| 15 | `CoverGreen` | — | green cover fraction |

The simulator exposes no instantaneous leaf-level photosynthesis, stomatal conductance or intercellular
CO₂, so `p` stops at the daily gross-assimilation level.

### 3.4 Terminal and static vectors

| Key | Columns |
|---|---|
| `x0` | `dvs`, `theta`, `LAI`, `AGW`, `Boll`, `Lint`, `Seed`, `Bur`, `Fw`, `Fn`, `taw` at sowing |
| `yf` | seed cotton (kg ha⁻¹), lint (kg ha⁻¹), emergence / squaring / flowering / maturity (days after sowing), peak LAI, plant height (cm) |
| `s` | `sand`, `clay`, `bd`, `ll`, `dul`, `sat`, `ks`, `oc` (0–60 cm weighted) |
| `c` | `lat`, `lon`, `elev`, `region_south` (0/1), `site_index` |
| `g_traits` | `emergence_tt`, `squaring_tt`, `flowering_tt`, `cutout_tt`, `maturing_tt`, `boll_hi`, `lint_frac`, `bur_frac` |

## 4. Normalization

- Per-column statistics (`mean`, `std`, one value per channel), computed **on the training rows of the
  split only** — never a per-day table and never on test rows.
- `u`, `y`, `p`, `s`, `g_traits`, `yf` are standardized; `x0` and `c` are stored raw.
- `log1p` is applied before standardization to: `rain`, `irrigation`, `N_applied`; `AGW`, `Boll`,
  `Lint`, `Seed`, `Bur`; `SWmm1–6`, `Fassim`, `Tr`, `Tr_pot`, `RadnInt`, `Gsmax`.
- `feature_names.json` lists the `normalized` and `raw` keys and is the authority; `norms/<axis>.json`
  holds the per-split statistics (`mean`, `std`, `names`, `log1p_cols`).
- Decoding: `x * std + mean`, then `sign(x) * expm1(|x|)` for the `log1p` columns.

## 5. Splits

| Axis | train | val | test | Meaning |
|---|---|---|---|---|
| `id` | 2,016 | 432 | 432 | in-distribution, grouped by `envm` block |
| `year` | 2020–2022 (1,728) | 2023 (576) | 2024 (576) | weather-year extrapolation |
| `site` | 6 sites (2,160) | KASH (360) | SHZ (360) | spatial extrapolation |
| `soil` | — | — | — | **not usable in this version**: soil is a function of site |
| `genotype` | 11 genotypes (2,244) | 396 | XLZ63 (240) | unseen genotype, zero-shot |
| `mgmt` | M1–M4 (1,920) | M6 (480) | M5 (480) | unseen management regime |

`genotype_zero.npz` is the 240-trajectory held-out cultivar; `genotype_full.npz` holds all 2,880.

## 6. Acceptance

`data/core-2880/audit/acceptance.csv` records 17 checks: file count, row count, the three main shapes, index
coverage, `y_mask` equal to the season length, decode round-trip on yield (<0.01 kg ha⁻¹),
`plausible` index coverage, and the per-split minimum size.

## 7. Rebuilding

```bash
python code/build_tensors.py --design meta/design_core-2880.json \
       --runs-dir <apsim runs dir> --runs-jsonl <runs log> --out data/core-2880
```

Requires APSIM Next Gen 2026.11.8146.0 (not redistributed) and the 2880 SQLite DailyReport files.
Weather (`meta/weather/*.met`) and soil (`meta/soils/*.soil.xml`) inputs ship with this release.

## 8. Known limitations

1. `soil == f(site)` — no independent soil axis (fixed in `full-14400`).
2. No nitrogen state (only the stress factor `Fn`); no leaf/stem/root decomposition.
3. Management is six discrete irrigated regimes: no rainfed or zero-N case.
4. Nine of the twelve genotypes are synthetic and must not be reported as cultivars.
5. Weather is NASA POWER reanalysis, with a warm bias in this region; absolute dates are not
   comparable to field records.
