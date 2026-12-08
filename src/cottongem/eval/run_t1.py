"""T1 reference baseline: a deliberately small LSTM over the daily trajectory.

Purpose: give the benchmark a *target*, not a leaderboard entry. It is intentionally simple
(one layer, hidden 96, no tuning); if your model cannot beat this on the OOD axes, something is off.

    python -m cottongem.eval.run_t1 --data <release>/data/full-14400 --epochs 4 --limit 1500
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
from .load import feature_names, load_norms, load_split

TARGET_NAMES = ["dvs", "theta", "LAI", "AGW", "Boll", "Lint", "Seed", "Bur"]
CHANNEL_TOL = {"dvs": 0.12, "theta": 0.12, "LAI": 0.25, "AGW": 0.20,
               "Boll": 0.20, "Lint": 0.20, "Seed": 0.20, "Bur": 0.20}


class LSTMNet(nn.Module):
    """u_t (17) + x0 (11) -> one hidden state -> y_t (8). No attention, no tricks."""

    def __init__(self, n_u: int = 17, n_x0: int = 11, hidden: int = 96, n_out: int = 8):
        super().__init__()
        self.enc = nn.LSTM(n_u + n_x0, hidden, num_layers=1, batch_first=True)
        self.head = nn.Linear(hidden, n_out)
        self.x0_proj = nn.Linear(n_x0, hidden)

    def forward(self, u: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        B, T, _ = u.shape
        h0 = torch.tanh(self.x0_proj(x0)).unsqueeze(0)
        c0 = torch.zeros_like(h0)
        inp = torch.cat([u, x0.unsqueeze(1).expand(B, T, -1)], dim=-1)
        out, _ = self.enc(inp, (h0, c0))
        # standardized targets rarely leave +-6 sigma; clamping keeps log1p channels from exploding
        return torch.clamp(self.head(out), -6.0, 6.0)


class TransformerNet(nn.Module):
    """Encoder-only Transformer over the whole season (drivers are known in advance).

    Same interface as LSTMNet; 2 layers, 4 heads, d_model = hidden. No causal mask: this is state
    reconstruction with exogenous drivers, not open-loop forecasting.
    """

    def __init__(self, n_u: int = 17, n_x0: int = 11, hidden: int = 96, n_out: int = 8,
                 n_layers: int = 2, n_heads: int = 4, max_len: int = 400):
        super().__init__()
        self.inp = nn.Linear(n_u + n_x0, hidden)
        self.pos = nn.Parameter(torch.zeros(1, max_len, hidden))
        layer = nn.TransformerEncoderLayer(d_model=hidden, nhead=n_heads, dim_feedforward=hidden * 2,
                                           dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Linear(hidden, n_out)

    def forward(self, u: torch.Tensor, x0: torch.Tensor) -> torch.Tensor:
        B, T, _ = u.shape
        inp = torch.cat([u, x0.unsqueeze(1).expand(B, T, -1)], dim=-1)
        h = self.inp(inp) + self.pos[:, :T]
        h = self.enc(h)
        return torch.clamp(self.head(h), -6.0, 6.0)


def build_model(kind: str, n_u: int, n_x0: int, hidden: int) -> nn.Module:
    if kind == "lstm":
        return LSTMNet(n_u=n_u, n_x0=n_x0, hidden=hidden)
    if kind == "transformer":
        return TransformerNet(n_u=n_u, n_x0=n_x0, hidden=hidden)
    raise ValueError(f"unknown model kind: {kind}")


def get_split(data_dir: Path, axis: str, part: str):
    """Raw npz (standardized u/y, raw x0) — the network works in standardized space."""
    z = np.load(Path(data_dir) / "splits" / f"{axis}_{part}.npz", allow_pickle=False)
    return (z["u"].astype(np.float32), z["y"].astype(np.float32),
            z["y_mask"][..., 0].astype(np.float32), z["x0"].astype(np.float32),
            {k: z[k] for k in z.files}, None)


def train(data_dir: Path, epochs: int, limit: int, seed: int, hidden: int, kind: str = "lstm"):
    torch.manual_seed(seed)
    u, y, m, x0, tens, meta = get_split(data_dir, "id", "train")
    if limit:
        u, y, m, x0 = u[:limit], y[:limit], m[:limit], x0[:limit]
    net = build_model(kind, u.shape[-1], x0.shape[-1], hidden)
    opt = torch.optim.Adam(net.parameters(), lr=2e-3)
    lossf = nn.MSELoss(reduction="none")

    n = len(u)
    idx = np.arange(n)
    bs = 64
    for ep in range(epochs):
        net.train()
        np.random.default_rng(seed + ep).shuffle(idx)
        tot, nb = 0.0, 0
        for k in range(0, n, bs):
            b = idx[k:k + bs]
            ub = torch.from_numpy(u[b])
            yb = torch.from_numpy(y[b])
            mb = torch.from_numpy(m[b]).unsqueeze(-1)
            xb = torch.from_numpy(x0[b])
            pred = net(ub, xb)
            loss = (lossf(pred, yb) * mb).sum() / mb.sum().clamp(min=1.0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach())
            nb += 1
        print(f"  epoch {ep+1}/{epochs}  loss {tot/nb:.4f}", flush=True)
    return net


def channel_bounds(data_dir: Path, norms: dict) -> np.ndarray:
    """Per-channel raw min/max on the training split; predictions are clipped to this range."""
    u, y, m, x0, tens, meta = get_split(data_dir, "id", "train")
    yt = metrics_decode(y, norms["id"]["y"])
    mask = m.astype(bool)
    bounds = []
    for i in range(yt.shape[-1]):
        v = yt[:, :, i][mask]
        bounds.append((float(np.nanmin(v)), float(np.nanmax(v))))
    return np.asarray(bounds)


def evaluate(net, data_dir: Path, axis: str, norms: dict, bounds: np.ndarray):
    u, y, m, x0, tens, meta = get_split(data_dir, axis, "test")
    net.eval()
    with torch.no_grad():
        pred = net(torch.from_numpy(u), torch.from_numpy(x0)).numpy()
    yt = metrics_decode(y, norms[axis]["y"])
    yp = np.clip(metrics_decode(pred, norms[axis]["y"]), bounds[:, 0], bounds[:, 1])
    mask = m.astype(bool)
    out = {}
    for i, name in enumerate(TARGET_NAMES):
        a, b, k = yt[:, :, i][mask], yp[:, :, i][mask], mask.sum()
        out[name] = {"nrmse": round(float(metrics.nrmse(a, b)), 4),
                     "mae": round(float(metrics.mae(a, b)), 4),
                     "rmse": round(float(metrics.rmse(a, b)), 4)}
    # a coarse "yield" proxy: final Boll (g/m2) -> seed cotton (kg/ha), as in the tensor schema
    # last valid day = maturity; the mask is contiguous from sowing, so sum-1 is exact
    last = (mask.sum(axis=1) - 1).astype(int)
    rows = np.arange(len(y))
    boll_t = yt[rows, last, TARGET_NAMES.index("Boll")]
    boll_p = yp[rows, last, TARGET_NAMES.index("Boll")]
    out["boll_final"] = {"nrmse": round(float(metrics.nrmse(boll_t, boll_p)), 4),
                         "r2": round(float(metrics.r2(boll_t, boll_p)), 4)}
    out["n_rows"] = int(len(y))
    out["_pred"] = yp.astype(np.float32)
    out["_truth"] = yt.astype(np.float32)
    out["_mask"] = mask
    return out


def metrics_decode(arr: np.ndarray, spec: dict) -> np.ndarray:
    from .load import decode
    return decode(arr, spec)


def git_sha() -> str:
    try:
        import subprocess
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=Path(__file__).resolve().parents[3],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--axis", default="all")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=1500, help="training rows (0 = all)")
    ap.add_argument("--hidden", type=int, default=96)
    ap.add_argument("--model", default="lstm", choices=["lstm", "transformer"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--save-pred", default="", help="dump per-axis predictions as npz for T5")
    args = ap.parse_args()

    data_dir = Path(args.data)
    norms = load_norms(data_dir)
    bounds = channel_bounds(data_dir, norms)
    t0 = time.time()
    net = train(data_dir, args.epochs, args.limit, args.seed, args.hidden, args.model)
    axes = ["id", "year", "site", "soil", "genotype", "mgmt"] if args.axis == "all" else [args.axis]
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for axis in axes:
        res = evaluate(net, data_dir, axis, norms, bounds)
        if args.save_pred:
            pd_dir = Path(args.save_pred)
            pd_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(pd_dir / f"T1_{axis}_{args.model}.npz",
                                pred=res.pop("_pred"), truth=res.pop("_truth"),
                                mask=res.pop("_mask"))
        rec = {"task": "T1", "model": f"{args.model}-ref", "axis": axis, "seed": args.seed,
               "hidden": args.hidden, "train_limit": args.limit, "epochs": args.epochs,
               "metrics": res, "runtime_s": round(time.time() - t0, 1), "git_sha": git_sha()}
        (out_dir / f"T1_{axis}_{args.model}.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
        rows.append((axis, res["dvs"]["nrmse"], res["LAI"]["nrmse"], res["AGW"]["nrmse"],
                     res["Boll"]["nrmse"], res["boll_final"]["r2"]))
    print(f"\n{'axis':10s} {'dvs':>7s} {'LAI':>7s} {'AGW':>7s} {'Boll':>7s} {'R2_boll':>8s}")
    for r in rows:
        print(f"{r[0]:10s} {r[1]:7.3f} {r[2]:7.3f} {r[3]:7.3f} {r[4]:7.3f} {r[5]:8.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
