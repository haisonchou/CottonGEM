"""T2 with sequence models: train a trajectory model on each axis' train split, then read the yield
off the predicted final day (seed cotton = 10 * (Lint + Seed), g/m2 -> kg/ha).

This is the sequence counterpart of `run_baseline` (GBDT), so §5 can compare a tabular and a sequence
model family on the same six shifts.

    python -m cottongem.eval.run_t2_seq --data <release>/data/full-14400 --model lstm
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import metrics
from .load import decode, load_norms
from .run_t1 import build_model, channel_bounds, get_split

TARGETS = ["dvs", "theta", "LAI", "AGW", "Boll", "Lint", "Seed", "Bur"]


def yield_from_pred(pred: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Seed cotton (kg/ha) from the predicted final day: 10 * (Lint + Seed)."""
    last = (mask.sum(axis=1) - 1).astype(int)
    rows = np.arange(len(pred))
    return 10.0 * (pred[rows, last, TARGETS.index("Lint")]
                   + pred[rows, last, TARGETS.index("Seed")])


def train_one(data_dir: Path, axis: str, kind: str, rows: int, epochs: int, hidden: int, seed: int):
    torch.manual_seed(seed)
    u, y, m, x0, _, _ = get_split(data_dir, axis, "train")
    if rows:
        u, y, m, x0 = u[:rows], y[:rows], m[:rows], x0[:rows]
    net = build_model(kind, u.shape[-1], x0.shape[-1], hidden)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    lossf = torch.nn.MSELoss(reduction="none")
    idx = np.arange(len(u))
    bs = 64
    T = m.shape[1]
    # yield is a late-season quantity: ramp the per-day weight so the tail is not drowned by zeros
    ramp = np.linspace(1.0, 4.0, T, dtype=np.float32)[None, :]
    for ep in range(epochs):
        net.train()
        np.random.default_rng(seed + ep).shuffle(idx)
        tot, nb = 0.0, 0
        for k in range(0, len(idx), bs):
            b = idx[k:k + bs]
            ub, yb = torch.from_numpy(u[b]), torch.from_numpy(y[b])
            mb = torch.from_numpy(m[b] * ramp).unsqueeze(-1)
            xb = torch.from_numpy(x0[b])
            pred = net(ub, xb)
            loss = (lossf(pred, yb) * mb).sum() / mb.sum().clamp(min=1.0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach())
            nb += 1
        print(f"  [{axis}] epoch {ep+1}/{epochs} loss {tot/nb:.4f}", flush=True)
    return net


def evaluate(net, data_dir: Path, axis: str, norms: dict, bounds: np.ndarray) -> dict:
    u, y, m, x0, raw, _ = get_split(data_dir, axis, "test")
    net.eval()
    with torch.no_grad():
        pred = net(torch.from_numpy(u), torch.from_numpy(x0)).numpy()
    yp = np.clip(decode(pred, norms[axis]["y"]), bounds[:, 0], bounds[:, 1])
    # ground truth from the terminal table (exact), predictions from the final predicted day
    yt_yield = decode(raw["yf"], norms[axis]["yf"])[:, 0]
    yp_yield = yield_from_pred(yp, m)
    return {"nrmse": round(float(metrics.nrmse(yt_yield, yp_yield)), 4),
            "r2": round(float(metrics.r2(yt_yield, yp_yield)), 4),
            "bias": round(float(metrics.bias(yt_yield, yp_yield)), 1),
            "spearman": round(float(metrics.spearman(yt_yield, yp_yield)), 4),
            "n": int(len(yt_yield))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--axis", default="all")
    ap.add_argument("--model", default="lstm", choices=["lstm", "transformer"])
    ap.add_argument("--rows", type=int, default=800)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    data_dir = Path(args.data)
    norms = load_norms(data_dir)
    bounds = channel_bounds(data_dir, norms)
    axes = ["id", "year", "site", "soil", "genotype", "mgmt"] if args.axis == "all" else [args.axis]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for axis in axes:
        t0 = time.time()
        net = train_one(data_dir, axis, args.model, args.rows, args.epochs, args.hidden, args.seed)
        res = evaluate(net, data_dir, axis, norms, bounds)
        rec = {"task": "T2", "model": f"{args.model}-seq", "axis": axis, "seed": args.seed,
               "rows": args.rows, "epochs": args.epochs, "hidden": args.hidden,
               "metrics": res, "runtime_s": round(time.time() - t0, 1)}
        (out_dir / f"T2_{axis}_{args.model}_seq.json").write_text(
            json.dumps(rec, indent=2), encoding="utf-8")
        rows.append((axis, res["nrmse"], res["r2"], res["bias"], res["spearman"]))
    print(f"\n{'axis':10s} {'NRMSE':>7s} {'R2':>7s} {'bias':>9s} {'rho':>6s}")
    for r in rows:
        print(f"{r[0]:10s} {r[1]:7.4f} {r[2]:7.3f} {r[3]:9.1f} {r[4]:6.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
