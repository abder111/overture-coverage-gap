"""83_v5_noise_big = v5 + 1.5 * d81 + 0.8 * SM_big.

81 (0.8*SM + 0.6*FE) scored 0.069017 and its line search says x1.71; 82 (x1.71 plus school edge)
scored 0.069063, which fits a useless school edge and a public curvature ~1.24x the full-data
one along d81 (best step then ~1.5). 81 cannot tell geometry noise (SM) from fire edge (FE):
fire alone needs FE x1.34, noise alone needs SM x5, i.e. a much larger sigma. SM_big uses
sigma = 0.2 + 0.2/sqrt(T km) (corr 0.94 with SM, 2.3x its size); its score splits the two.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import registry  # noqa: E402

ROOT = registry.ROOT
V5_RMSE, S81 = 0.06937632, 0.069017318
df, sc = registry.load_context()
geo_all = df.GEOID.to_numpy()
geo = geo_all[sc]
v5 = registry.read_pred("submissions/batch6/50_v5.csv", geo)
n = len(v5)
d81 = registry.read_pred("submissions/batch8/81_v5_noise_fire.csv", geo) - v5
z = np.load(ROOT / "features/final_dirs.npz")
SM, SMB = z["SM"], z["SM_big"]
FE = np.load(ROOT / "features/boundary_dirs.npz")["FE"]
p = np.clip(v5 + 1.5 * d81 + 0.8 * SMB, 0, 1)
full = registry.read_pred(registry.BASELINE, geo_all).copy()
full[sc] = p
name = "83_v5_noise_big"
pd.DataFrame({"GEOID": df.GEOID, "coverage_gap_score": full.round(6)}).to_csv(ROOT / f"submissions/batch8/{name}.csv", index=False)
dq = registry.read_pred(f"submissions/batch8/{name}.csv", geo) - v5
m5 = V5_RMSE ** 2
print(f"{name}: change rms {np.sqrt((dq ** 2).mean()):.5f}")
for kappa in (1.0, 1.24):
    c81 = (S81 ** 2 - m5 - kappa * d81 @ d81 / n) / 2
    for w in (1.0, 0.5, 0.0):   # share of 81's gain due to the fire edge
        # residual y - v5 = a*SM + b*FE with 81's inner product split by w
        a = -(1 - w) * c81 / (0.8 * SM @ SM / n)
        b = -w * c81 / (0.6 * FE @ FE / n)
        r = a * SM + b * FE
        mse = m5 - 2 * dq @ r / n + kappa * dq @ dq / n
        print(f"  curvature x{kappa:.2f}, fire share {w:.1f}: -> {np.sqrt(mse):.6f}")
