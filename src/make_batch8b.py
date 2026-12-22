"""81_v5_noise_fire = v5 + 0.8 * SM + 0.6 * FE  (80_v5_county_clean scored 0.069753: county roads and
the crossing cleanup carry no signal, so this goes back to v5).

  SM  TIGER-vs-OSM geometry mismatch: the true length ratio is O/T * exp(sigma z), sigma = 0.1 +
      0.1/sqrt(T km); the gap's kink at 1 turns that noise into a positive expected gap.
  FE  fire stations within 30 m of a tract edge: the reference point may sit in the neighbour.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import model  # noqa: E402
import registry  # noqa: E402

ROOT = registry.ROOT
V5_RMSE = 0.06937632
df, sc = registry.load_context()
d = df[sc].reset_index(drop=True)
geo_all = df.GEOID.to_numpy()
geo = geo_all[sc]
gkey = (d.region + "|" + d.rural.astype(str) + "|" + d.burned.astype(str)).to_numpy()
demean = lambda v: (pd.Series(v) - pd.Series(v).groupby(gkey).transform("mean")).to_numpy()  # noqa: E731
pred = lambda **kw: model.expected_score(d, {**json.loads(json.dumps(model.DEFAULT)), **kw}).coverage_gap_score.to_numpy()  # noqa: E731
m0 = pred()
SM = demean(pred(t_sigma=(0.1, 0.1)) - m0)
FE = np.load(ROOT / "features/boundary_dirs.npz")["FE"]
z = dict(np.load(ROOT / "features/final_dirs.npz"))
np.savez(ROOT / "features/final_dirs.npz", **z, SM=SM)
v5 = registry.read_pred("submissions/batch6/50_v5.csv", geo)
n = len(v5)
steps = {"SM": 0.8, "FE": 0.6}
U = {"SM": SM, "FE": FE}
p = np.clip(v5 + sum(steps[k] * U[k] for k in U), 0, 1)
full = registry.read_pred(registry.BASELINE, geo_all).copy()
full[sc] = p
name = "81_v5_noise_fire"
pd.DataFrame({"GEOID": df.GEOID, "coverage_gap_score": full.round(6)}).to_csv(ROOT / f"submissions/batch8/{name}.csv", index=False)
q = registry.read_pred(f"submissions/batch8/{name}.csv", geo)
dq = q - v5
m5 = V5_RMSE ** 2
print(f"{name}: SM rms {np.sqrt((SM ** 2).mean()):.4f}, corr(SM, FE) {np.corrcoef(SM, FE)[0, 1]:+.2f}; change rms {np.sqrt((dq ** 2).mean()):.5f}, tracts moved >0.005: {(np.abs(dq) > 0.005).sum()}")
for label, a in [("both right (full strength)", {"SM": 1.0, "FE": 1.0}), ("both right (60%)", {"SM": 0.6, "FE": 0.6}),
                 ("only SM right (full)", {"SM": 1.0}), ("only FE right (full)", {"FE": 1.0}), ("neither", {})]:
    r = sum(a[k] * U[k] for k in a) if a else np.zeros(n)
    print(f"  {label:28s} -> {np.sqrt(m5 - 2 * dq @ r / n + dq @ dq / n):.6f}")
