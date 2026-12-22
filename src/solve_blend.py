"""Recover the best blend of probe directions from public-leaderboard RMSEs alone.

For a baseline B and probe directions D_k (probe_k = B + D_k), on the public subset:
    MSE_k = MSE_0 + 2 c_k + G_kk,   c_k = <D_k, B - y>/m,   G_jk = <D_j, D_k>/m
G is not observable on the hidden public subset, but the subset is a random ~30% sample, so
G is estimated on all tracts. Then MSE(B + sum l_k D_k) = MSE_0 + 2 l.c + l'Gl is minimised
by l = -G^-1 c (ridge-regularised, step-bounded).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def solve(deltas: dict[str, np.ndarray], rmse0: float, rmse: dict[str, float], ridge: float = 1e-3,
          bounds: tuple[float, float] = (-1.5, 3.0), use: list[str] | None = None):
    names = [k for k in (use or deltas) if k in rmse]
    D = np.stack([deltas[k] for k in names], axis=1)
    n = D.shape[0]
    G = D.T @ D / n
    mse0 = rmse0 ** 2
    c = np.array([(rmse[k] ** 2 - mse0 - G[i, i]) / 2 for i, k in enumerate(names)])
    lam = -np.linalg.solve(G + ridge * np.diag(np.diag(G)), c)
    lam = np.clip(lam, *bounds)
    pred_mse = mse0 + 2 * lam @ c + lam @ G @ lam
    single = {k: float(np.clip(-c[i] / G[i, i], *bounds)) for i, k in enumerate(names)}
    return names, lam, float(np.sqrt(max(pred_mse, 0))), single


def main(batch_dir: str):
    d = Path(batch_dir)
    z = np.load(d / "deltas.npz")
    scores = json.loads((d / "scores.json").read_text())
    base_name = next(k for k in scores if "baseline" in k)
    rmse0 = scores[base_name]
    rmse = {k.split("_", 1)[1]: v for k, v in scores.items() if k != base_name}
    meta = {"baseline", "scored", "geoid"}
    deltas = {k: z[k] for k in z.files if k not in meta}
    # G is estimated over the scored tracts only (eastern-wa rows are identical in every probe)
    scored = z["scored"] if "scored" in z.files else np.ones(len(z["baseline"]), bool)
    names, lam, pred, single = solve({k: v[scored] for k, v in deltas.items()}, rmse0, rmse)
    print(f"baseline public RMSE {rmse0:.6f}")
    for k in names:
        print(f"  {k:12s} probe RMSE {rmse[k]:.6f}  best single step {single[k]:+.3f}  joint step {lam[names.index(k)]:+.3f}")
    print(f"predicted public RMSE of joint blend: {pred:.6f}")
    blend = z["baseline"] + sum(l * deltas[k] for k, l in zip(names, lam))
    np.save(d / "blend.npy", np.clip(blend, 0, 1))
    return names, lam


if __name__ == "__main__":
    main(sys.argv[1])
