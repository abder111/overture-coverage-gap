"""Batch 8 (final day): one strong candidate at a time, each = previous best + new directions.

80_v5_county_clean = v5 + 0.5 * NC_perp + 0.5 * C
  NC_perp  county roads dropped outside Oklahoma (README undefined rate: CA 38.4% without them
           vs 37% published, 28.8% with them), minus the part v5 already tuned via co_rest.
           co_rest's measured optimum (-0.404) vs NC's projection on it (-0.661) puts the
           full-strength step at ~0.61.
  C        crossing-artefact cleanup of the 50 m edge highways: 0.753*DC50 - 0.636*D50, the
           optimum if the artefacts carry no signal (D50's measured step 0.637 then implies 0.753
           on the cleaned direction).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import registry  # noqa: E402

ROOT = registry.ROOT
OUT = ROOT / "submissions" / "batch8"
V5_RMSE = 0.06937632

df, sc = registry.load_context()
geo_all = df.GEOID.to_numpy()
geo = geo_all[sc]
v5 = registry.read_pred("submissions/batch6/50_v5.csv", geo)
n = len(v5)
zb, zc = np.load(ROOT / "features/boundary_dirs.npz"), np.load(ROOT / "features/county_dirs.npz")
NC_perp = zc["NC_perp"]
C = 0.753 * zb["DC50"] - 0.636 * zb["D50"]
U = {"NC_perp": (NC_perp, 0.61), "C": (C, 1.0)}   # direction, step if the idea holds
steps = {"NC_perp": 0.5, "C": 0.5}

delta = sum(steps[k] * U[k][0] for k in U)
p = np.clip(v5 + delta, 0, 1)
full = registry.read_pred(registry.BASELINE, geo_all).copy()
full[sc] = p
name = "80_v5_county_clean"
pd.DataFrame({"GEOID": df.GEOID, "coverage_gap_score": full.round(6)}).to_csv(OUT / f"{name}.csv", index=False)
q = registry.read_pred(f"submissions/batch8/{name}.csv", geo)
dq = q - v5
np.savez(OUT / f"{name}_delta.npz", delta=dq, **{k: v[0] for k, v in U.items()})

m5 = V5_RMSE ** 2
print(f"{name}: rms change {np.sqrt((dq ** 2).mean()):.5f}, tracts moved >0.005: {(np.abs(dq) > 0.005).sum()}")
for label, holds in [("both ideas hold", {"NC_perp", "C"}), ("only county roads", {"NC_perp"}),
                     ("only cleanup", {"C"}), ("neither", set())]:
    r = sum(U[k][1] * U[k][0] for k in holds) if holds else np.zeros(n)   # residual part along U
    mse = m5 - 2 * dq @ r / n + dq @ dq / n
    print(f"  {label:18s} -> {np.sqrt(mse):.6f}")
est, B, _ = registry.build_estimator(df, sc)
print("  registry estimate (unexplained part assumed useless): %.6f" % est.rmse(q)[0])
