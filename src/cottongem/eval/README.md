# Evaluation protocol: submission format, checks and statistics

> Companion to the paper's Appendix B.3. This file and `schema/` are the authority for implementation
> details; the paper cites them instead of restating them. The same text ships in the dataset package
> as `code/eval/README.md`.

## 1. Submission format

Two kinds of submission, kept separate:

- **Reproduction record (JSON)**: `{task, axis, model, seed, n_traj, n_daystep, metrics:{...}, runtime_s, git_sha}`;
  `metrics` is split by channel or by axis.
- **Prediction file (npz)**: `row` plus predicted `y` (`(N, 275, 8)`) or `yf` (`(N, 8)`); the server aligns
  labels by `row`, computes the metrics and writes `metrics` back. For T3, also give the number of
  calibration environments `k` and their list.

## 2. Schema checks

These are the "schema complete" checks of §4.2 and the leakage rules of the Table 2 note in §3.2:

- input columns contain no `g_traits`;
- `y` has shape `(N, 275, 8)` and `yf` has shape `(N, 8)`;
- `row` aligns one-to-one with the labels;
- predicted values are finite;
- day-steps with `y_mask = 0` are excluded from evaluation.

## 3. Split checkpoints

`code/split_checker.py` asserts three things: no `row` crosses parts; the test levels of
`climate / site / soil / genotype` never occur in the train part (`climate` is still `year` in the
script); every part holds at least 240 trajectories. Whole-`envm` sampling is guaranteed by the
construction in `code/build_tensors_v6.py`; that the `mgmt` axis trains on M1–M4 only is guaranteed by
`train_mask` in `src/cottongem/eval/run_t4.py`. For T3 the calibration levels are k ∈ {0, 1, 2, 4, 8};
the server takes the first k environments in ascending `env` order, while the paper's baseline averages
20 random draws (§5.2).

## 4. Baseline training budgets

- T2 (trajectories): per axis, trained on that axis' own train part, 2,000 randomly drawn trajectories × 6 epochs.
- T1 (yield) B1: the full train part of that axis (8,640–11,220 rows), fixed hyper-parameters.
- B2a: 1,500 trajectories × 8 epochs. B2b: 1,000 × 6 epochs.
- T3/T4: the full train part of the axis, fixed hyper-parameters.

Comparisons across model families are indicative only and are not used for strong "who is better" claims.

## 5. Statistical conventions

At least 3 seeds (5 recommended) per (task, axis, model); report mean ± SD and the worst axis.
Confidence intervals use an environment-level bootstrap (resampling `env` 1,000 times; never resampling
day-steps). Model comparisons use a paired Wilcoxon test with Holm correction, paired at the environment
level (each environment first aggregated into one error). The protocol suggests selecting hyper-parameters
on `val`, but the paper's reference baselines use fixed hyper-parameters (above), so the test part is only
touched at final evaluation — the only exception is the explicit calibration of T3.
