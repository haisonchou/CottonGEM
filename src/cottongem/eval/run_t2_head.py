"""T2 with a sequence encoder and an explicit yield head.

Trains on the terminal table (`yf[:, 0]`, seed cotton) rather than reconstructing yield from the
predicted final day — the trajectory loss is dominated by early-season zeros and under-predicts the
terminal values by ~3x (see `work/T2-seq-diagnosis`), so a pooled head is the honest baseline.

    python -m cottongem.eval.run_t2_seq --data <release>/data/full-14400 --model lstm
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import metrics
from .load import decode, load_norms
from .run_t1 import TransformerNet, get_split


class YieldSeq(nn.Module):
    """Encoder over u (17) + x0 (11), pooled at the last valid day, linear head -> seed cotton."""

    def __init__(self, kind: str, n_u: int, n_x0: int, hidden: int):
        super().__init__()
        self.kind = kind
        if kind == "lstm":
            self.enc = nn.LSTM(n_u + n_x0, hidden, batch_first=True)
        else:
            self.enc = TransformerNet(n_u=n_u, n_x0=n_x0, hidden=hidden, n_out=hidden)
        self.head = nn.Linear(hidden, 1)

    def forward(self, u: torch.Tensor, x0: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
        B, T, _ = u.shape
        inp = torch.cat([u, x0.unsqueeze(1).expand(B, T, -1)], dim=-1)
        if self.kind == "lstm":
            h, _ = self.enc(inp)
        else:
            h = self.enc.enc(self.enc.inp(inp) + self.enc.pos[:, :T])
        pooled = h[torch.arange(B), last]
        return self.head(pooled).squeeze(-1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--axis", default="all")
    ap.add_argument("--model", default="lstm", choices=["lstm", "transformer"])
    ap.add_argument("--rows", type=int, default=1500)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    data_dir = Path(args.data)
    norms = load_norms(data_dir)
    axes = ["id", "year", "site", "soil", "genotype", "mgmt"] if args.axis == "all" else [args.axis]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []

    for axis in axes:
        torch.manual_seed(args.seed)
        u, y, m, x0, raw, _ = get_split(data_dir, axis, "train")
        yf = raw["yf"].astype(np.float32)[:, 0]           # standardized seed cotton
        n = min(args.rows, len(u)) if args.rows else len(u)
        u, x0, yf, m = u[:n], x0[:n], yf[:n], m[:n]
        last = torch.from_numpy((m.sum(axis=1) - 1).astype(np.int64))

        net = YieldSeq(args.model, u.shape[-1], x0.shape[-1], args.hidden)
        opt = torch.optim.Adam(net.parameters(), lr=3e-3)
        t0 = time.time()
        idx = np.arange(len(u))
        for ep in range(args.epochs):
            net.train()
            np.random.default_rng(args.seed + ep).shuffle(idx)
            tot, nb = 0.0, 0
            for k in range(0, len(idx), 64):
                b = idx[k:k + 64]
                pred = net(torch.from_numpy(u[b]), torch.from_numpy(x0[b]), last[b])
                loss = torch.mean((pred - torch.from_numpy(yf[b])) ** 2)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                tot += float(loss.detach())
                nb += 1
            print(f"  [{axis}] {ep+1}/{args.epochs} loss {tot/nb:.4f}", flush=True)

        # evaluate on the axis' test split
        u2, _, m2, x02, raw2, _ = get_split(data_dir, axis, "test")
        last2 = torch.from_numpy((m2.sum(axis=1) - 1).astype(np.int64)).clamp(min=0)
        net.eval()
        with torch.no_grad():
            pred_std = net(torch.from_numpy(u2), torch.from_numpy(x02), last2).numpy()
        yp = decode(pred_std[:, None], norms[axis]["yf"])[:, 0]
        yt = decode(raw2["yf"][:, :1], norms[axis]["yf"])[:, 0]
        res = {"nrmse": round(float(metrics.nrmse(yt, yp)), 4),
               "r2": round(float(metrics.r2(yt, yp)), 4),
               "bias": round(float(metrics.bias(yt, yp)), 1),
               "spearman": round(float(metrics.spearman(yt, yp)), 4),
               "n": int(len(yt))}
        rec = {"task": "T2", "model": f"{args.model}-yieldhead", "axis": axis, "seed": args.seed,
               "rows": int(n), "epochs": args.epochs, "metrics": res,
               "runtime_s": round(time.time() - t0, 1)}
        (out_dir / f"T2_{axis}_{args.model}_head.json").write_text(
            json.dumps(rec, indent=2), encoding="utf-8")
        rows.append((axis, res["nrmse"], res["r2"], res["bias"], res["spearman"]))

    print(f"\n{'axis':10s} {'NRMSE':>7s} {'R2':>7s} {'bias':>9s} {'rho':>6s}")
    for r in rows:
        print(f"{r[0]:10s} {r[1]:7.4f} {r[2]:7.3f} {r[3]:9.1f} {r[4]:6.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
