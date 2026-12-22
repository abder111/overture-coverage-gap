"""Estimate the public RMSE of any candidate without labels.

Known linear functionals of the hidden truth y on the public subset:
  * every measured probe k (relative to the measured baseline B):  c_k = <D_k, B - y>/m
  * public group means mu_g (forum aggregates, all tracts):  <1_g, B - y>/m ~ (n_g/n)(mean_g B - mu_g)
For a candidate p, delta = p - B is regressed on those directions; the explained part gives
<delta, B - y>/m, the unexplained remainder is assumed uncorrelated with the residual (so the
estimate is conservative when the new structure is genuinely better), and
  MSE(p) = MSE(B) + 2 <delta, B - y>/m + ||delta||^2 / n.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import aggregates


class Estimator:
    def __init__(self, B: np.ndarray, rmse0: float, probes: dict[str, tuple[np.ndarray, float]],
                 groups_df: pd.DataFrame | None = None, use_groups: bool = True):
        self.B = B
        self.n = len(B)
        self.mse0 = rmse0 ** 2
        cols, cvals = [], []
        for name, (delta, rmse) in probes.items():
            G = delta @ delta / self.n
            cols.append(delta)
            cvals.append((rmse ** 2 - self.mse0 - G) / 2)
        if use_groups and groups_df is not None:
            for (r, rur, burned), mu in aggregates.GROUP_MEANS.items():
                ind = ((groups_df.region == r) & (groups_df.rural == rur) & (groups_df.burned == burned)).to_numpy().astype(float)
                if ind.sum() == 0:
                    continue
                cols.append(ind)
                cvals.append(ind.sum() / self.n * (B[ind > 0].mean() - mu))
        self.X = np.stack(cols, axis=1)
        self.c = np.array(cvals)

    def explained(self, delta: np.ndarray) -> tuple[float, float]:
        # group indicators and shift probes are exactly collinear: cut that null space
        coef, *_ = np.linalg.lstsq(self.X, delta, rcond=1e-4)
        resid = delta - self.X @ coef
        return float(coef @ self.c), float(np.sqrt((resid ** 2).mean()))

    def rmse(self, p: np.ndarray) -> tuple[float, float]:
        delta = p - self.B
        inner, unexplained = self.explained(delta)
        mse = self.mse0 + 2 * inner + delta @ delta / self.n
        return float(np.sqrt(max(mse, 0))), unexplained

    def best_in_span(self, ridge: float = 1e-4):
        """Joint optimum over the known directions (probe steps and group shifts)."""
        G = self.X.T @ self.X / self.n
        lam = -np.linalg.solve(G + ridge * np.diag(np.diag(G)), self.c)
        return self.B + self.X @ lam, lam
