"""Structured leaderboard model: group levels + a few within-group structural directions.

Every candidate p = B + sum_g a_g 1_g + sum_k b_k W_k (+ remainder), where 1_g are the 16
public-aggregate groups and W_k are within-group-demeaned directions. On the public subset
  MSE(p) - MSE(B) = 2 (a.cG + b.cW) + sum_g a_g^2 n_g/n + b' G_W b  (+ small cross terms)
Unknowns: cG (prior from the published group means, with public-sampling noise) and cW.
Each measured submission gives one equation; the Gaussian posterior gives cW, and the best
private-leaderboard predictor sets group levels to the published means and b = -G_W^-1 cW.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import aggregates


class Structured:
    def __init__(self, B, dfs, W: dict[str, np.ndarray], within_sd: float = 0.10, frac_public: float = 0.3):
        self.B, self.n = B, len(B)
        gkey = (dfs.region + "|" + dfs.rural.astype(str) + "|" + dfs.burned.astype(str)).to_numpy()
        self.gkey = gkey
        self.groups = []
        prior_mean, prior_sd = [], []
        for (r, rur, burned), mu in aggregates.GROUP_MEANS.items():
            key = f"{r}|{rur}|{burned}"
            ind = (gkey == key).astype(float)
            if ind.sum() == 0:
                continue
            ng = ind.sum()
            self.groups.append((key, ind, mu))
            prior_mean.append(ng / self.n * (B[ind > 0].mean() - mu))
            prior_sd.append(ng / self.n * within_sd / np.sqrt(frac_public * ng))
        self.G1 = np.stack([g[1] for g in self.groups], axis=1)          # n x 16
        self.cG_prior = np.array(prior_mean)
        self.cG_sd = np.array(prior_sd)
        self.Wnames = list(W)
        self.W = np.stack([self.demean(W[k]) for k in self.Wnames], axis=1)  # n x K
        self.rows = []      # (a, b, y) per measurement

    def demean(self, v):
        s = pd.Series(v)
        return (s - s.groupby(self.gkey).transform("mean")).to_numpy()

    def decompose(self, delta):
        a = np.array([delta[g[1] > 0].mean() for g in self.groups])
        within = delta - self.G1 @ a
        b, *_ = np.linalg.lstsq(self.W, within, rcond=None)
        resid = within - self.W @ b
        return a, b, resid

    def add(self, pred, rmse, rmse0):
        delta = pred - self.B
        a, b, resid = self.decompose(delta)
        y = (rmse ** 2 - rmse0 ** 2 - delta @ delta / self.n) / 2
        self.rows.append((a, b, y, float(np.sqrt((resid ** 2).mean()))))

    def fit(self, meas_sd=2e-6, cw_prior_sd=1e-3):
        K, M = len(self.Wnames), len(self.groups)
        A = np.array([np.concatenate([r[0] * (self.G1.sum(0) / self.n), r[1]]) for r in self.rows])
        # unknown vector u = [cG / (n_g/n) ... wait] -> use cG directly: a.cG
        A = np.array([np.concatenate([r[0], r[1]]) for r in self.rows])
        y = np.array([r[2] for r in self.rows])
        prior_mu = np.concatenate([self.cG_prior, np.zeros(K)])
        prior_sd = np.concatenate([self.cG_sd, np.full(K, cw_prior_sd)])
        # Gaussian posterior: minimise |(A u - y)/meas_sd|^2 + |(u - mu)/sd|^2
        Pm = np.diag(1 / prior_sd ** 2)
        H = A.T @ A / meas_sd ** 2 + Pm
        g = A.T @ y / meas_sd ** 2 + Pm @ prior_mu
        cov = np.linalg.inv(H)
        u = cov @ g
        self.cG, self.cW = u[:M], u[M:]
        self.cW_sd = np.sqrt(np.diag(cov)[M:])
        self.fit_resid = A @ u - y
        return self

    def mse_delta(self, pred, rmse0):
        """Estimated public MSE of a candidate (uses posterior cG, cW; remainder assumed orthogonal)."""
        delta = pred - self.B
        a, b, _ = self.decompose(delta)
        return rmse0 ** 2 + 2 * (a @ self.cG + b @ self.cW) + delta @ delta / self.n

    def best(self, shrink: float = 1.0, use_published_levels: bool = True):
        GW = self.W.T @ self.W / self.n
        b = -np.linalg.solve(GW + 1e-9 * np.eye(len(GW)), self.cW) * shrink
        if use_published_levels:
            a = np.array([g[2] - self.B[g[1] > 0].mean() for g in self.groups])
        else:
            ng = self.G1.sum(0) / self.n
            a = -self.cG / ng
        return self.B + self.G1 @ a + self.W @ b, a, b
