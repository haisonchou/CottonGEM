# Tensor specification — `full-14400` (full design)

> Version 1.0.0 · 2026-12-08. Same channels, units, normalization and masks as
> `tensors_v5_spec.md`; **only the indices and the design change**, because the soil profile is now
> crossed with the site instead of being a property of it.

## 1. Design matrix

```
14,400 = 12 genotypes × 200 environments × 6 management regimes
         environment = 8 sites × 5 soil profiles × 5 years (2020–2024)
         envm = env × 6 = 1,200
```

| Axis | Cardinality | Note |
|---|---|---|
| `gid` | 12 | same genotype set as `core-2880` |
| `site` | 8 | SHZ, CHAN, SHAW (north) · AKSU, ARAL, KASH, KORL, TUMX (south) |
| `soil` | 5 | AKSU, CHAN, SHZ, TUMX, BQZ — **independent of `site`** |
| `year` | 5 | 2020–2024 |
| `mgmt` | 6 | M1–M6 |

Of the 40 site × soil cells, 19 are flagged `plausible = true` (the profile belongs to the site or to
its region), giving 6,840 trajectories; the remaining 7,560 are cross-region counterfactuals and carry
`plausible = false`. The main results table uses the plausible subset; the appendix reports the full
crossing.

## 2. What differs from the core design

| Item | core (`core-2880`) | full (`full-14400`) |
|---|---|---|
| Soil | `soil == f(site)` | each site under all 5 profiles |
| `env` | `(site, year)` = 40 | **`(site, soil, year)` = 200** |
| `envm` | 240 | **1,200** |
| `meta.parquet` | 21 columns | adds `soil_index`, `native_soil`, `plausible` |
| `soil` split | unusable (collinear with site) | train AKSU/CHAN/SHZ · val TUMX · test BQZ |
| `id` split | grouped by `envm` | same rule |
| Acceptance | 17 checks | 31 checks (adds index coverage, cross-fold overlap, four-way variance decomposition) |

All tensor keys, shapes (T = 275), units, `log1p` columns and the standardization scheme are identical
to the core design — a loader written for `core-2880` runs on `full-14400` unchanged apart from the index
cardinalities.

## 3. Indices

- `env` sorts by `(site_index, soil_index, year)`; both indices are columns of `meta.parquet`.
- `envm = env * 6 + mgmt`.
- `row` points at the matching row of `meta.parquet`, so any tensor can be joined back to its metadata.

## 4. Splits

| Axis | train | val | test |
|---|---|---|---|
| `id` | 10,080 | 2,160 | 2,160 |
| `year` | 8,640 (2020–22) | 2,880 (2023) | 2,880 (2024) |
| `site` | 10,800 (6 sites) | 1,800 (KASH) | 1,800 (SHZ) |
| `soil` | 8,640 (AKSU/CHAN/SHZ) | 2,880 (TUMX) | 2,880 (BQZ) |
| `genotype` | 11,220 (11 genotypes) | 1,980 | 1,200 (XLZ63) |
| `mgmt` | 9,600 (M1–M4) | 2,400 (M6) | 2,400 (M5) |

No trajectory appears in two parts of the same axis (`verify` asserts this).

## 5. Acceptance and what the variance decomposition shows

`data/full-14400/audit/acceptance.csv` records 31 checks, all `PASS`: file count, 14,400 rows, the three main
shapes, index coverage (12 / 200 / 1,200 / 6), 40 site × soil cells, 6,840 plausible rows, mask equals
season length, decode round-trip (<0.01 kg ha⁻¹), no cross-fold overlap, and a minimum of 240
trajectories per split part.

Yield sums of squares over the 14,400 rows (sequential, main effects):

| G | site | soil | year | mgmt | residual |
|---|---|---|---|---|---|
| 2.73 % | 0.77 % | 2.04 % | 0.45 % | **86.30 %** | 7.71 % |

The 7.7 % residual is almost entirely genotype × environment interaction: adding an explicit
genotype × soil interaction term to the additive model raises R² by only 0.02 points. In
`core-2880` the same additive model reaches R² = 98.4 % because soil–site confounding pushes the
interaction into the environment main effect. **Crossing soil with site is therefore what makes the
interaction visible**, and that is the reason `full-14400` exists.

## 6. Rebuilding

```bash
python code/build_tensors.py --design meta/design_full-14400.json \
       --runs-dir <apsim runs dir> --runs-jsonl <runs log> --out data/full-14400
```

The 14,400 SQLite DailyReport files come from the simulation repository (its `design_v6.py` and
`runall.py`; 14 workers, ~0.9 s per run, 3.5 h in total).

## 7. Known limitations

1. Cross-region soil swaps are counterfactuals; filter with `plausible = true` for the main table.
2. Three of the five profiles use texture-class midpoints for bulk density and hydraulic parameters;
   the soil axis measures sensitivity to profile perturbation, not real soil variability.
3. Everything else listed in `tensors_v5_spec.md` §8 still applies (single simulator, no nitrogen
   state, six irrigated regimes, nine synthetic genotypes, NASA POWER bias).
