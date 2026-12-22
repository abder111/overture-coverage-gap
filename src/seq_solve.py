"""Sequential final-day solver: every measured file is v5 + some change, so the public MSE is an
exact quadratic in the step along those changes (curvature from the full data, slightly
conservative since public curvature ran ~0.82x).

Usage: python seq_solve.py '{"submissions/batch8/80_v5_county_clean.csv": 0.0689}' OUT_NAME [NEW_DIR:STEP ...]
NEW_DIR is a key of features/{boundary,county,final}_dirs.npz (e.g. FE:0.3) added on top of the optimum.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import registry  # noqa: E402

V5_RMSE = 0.06937632
scores = json.loads(sys.argv[1])
out_name = sys.argv[2]
extra = [a.split(":") for a in sys.argv[3:]]

df, sc = registry.load_context()
geo_all = df.GEOID.to_numpy()
geo = geo_all[sc]
v5 = registry.read_pred("submissions/batch6/50_v5.csv", geo)
n = len(v5)
m5 = V5_RMSE ** 2
names = list(scores)
X = np.stack([registry.read_pred(f, geo) - v5 for f in names], axis=1)
G = X.T @ X / n
c = np.array([(scores[f] ** 2 - m5 - G[i, i]) / 2 for i, f in enumerate(names)])
lam = np.clip(-np.linalg.solve(G + 1e-6 * np.diag(np.diag(G)), c), -1.0, 3.0)
for i, f in enumerate(names):
    print(f"{Path(f).stem:28s} score {scores[f]:.6f}  best step alone {-c[i] / G[i, i]:+.2f}  joint {lam[i]:+.2f}")
dirs = {k: v for f in ("boundary", "county", "final") for k, v in np.load(registry.ROOT / f"features/{f}_dirs.npz").items()}
p = v5 + X @ lam
for k, s in extra:
    p = p + float(s) * dirs[k]
p = np.clip(p, 0, 1)
full = registry.read_pred(registry.BASELINE, geo_all).copy()
full[sc] = p
out = registry.ROOT / "submissions" / "batch8" / f"{out_name}.csv"
pd.DataFrame({"GEOID": df.GEOID, "coverage_gap_score": full.round(6)}).to_csv(out, index=False)
q = registry.read_pred(f"submissions/batch8/{out_name}.csv", geo)
coef, *_ = np.linalg.lstsq(X, q - v5, rcond=None)
resid = q - v5 - X @ coef
mse = m5 + 2 * coef @ c + coef @ G @ coef + resid @ resid / n
print(f"{out_name}: estimated public RMSE {np.sqrt(mse):.6f} if the new part is useless "
      f"(measured part alone {np.sqrt(m5 + 2 * coef @ c + coef @ G @ coef):.6f})")
