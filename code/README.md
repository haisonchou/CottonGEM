# code/

The generator that turns APSIM `.db` files into the released tensors, plus the acceptance checks.

## What is here and what is not

| File | State | Notes |
|---|---|---|
| `build_tensors_v5.py` | working, **not yet standalone** | builds `core-2880`; imports the private `cpm` package |
| `build_tensors_v6.py` | working, **not yet standalone** | builds `full-14400` (site × soil crossed); imports `cpm` |
| `verify.py` | planned | recompute `acceptance.csv` from a downloaded release |
| `split_checker.py` | planned | assert no `row` overlaps a fold boundary, factor coverage per split |

Until the refactor lands, running the builders requires the original working tree
(`cotton-process-model`) and the APSIM installation; the released tensors are produced by:

```bash
# 1) design + simulate (needs APSIM Next Gen 2026.11.8146.0)
python tools/design_v6.py
python tools/runall.py --design configs/design_v6.json --rundir build/runs_v6 \
    --out results/gxe_runs_v6.jsonl --workers 14 --skip-existing

# 2) tensorize + accept
python -m cpm.pipeline.build_tensors_v6
python -m cpm.pipeline.build_tensors_v6 --verify-only
```

## Independence checklist (definition of done for this directory)

1. `pip install -e .` alone is enough to run `build_tensors.py` on a directory of `.db` files;
2. no import of `cpm.*`; only `numpy`, `pandas`, `pyarrow`, `sqlite3` (+ `pytest` for tests);
3. `python -m cottongem.verify --data <release>` reproduces `data/full-14400/audit/acceptance.csv` byte-for-byte;
4. `python -m cottongem.split_checker --data <release>` exits non-zero on any leak;
5. a 24-run smoke fixture (< 5 MB) is committed so the pipeline can be tested without APSIM.
