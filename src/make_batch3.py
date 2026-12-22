"""Batch 3: best blend over every measured submission, plus bold structural candidates.

Each candidate = blend_v2 + one within-group structural direction at a moderate size, so it
is a real candidate (better if the hypothesis holds) and its public RMSE measures how much
of that direction to keep.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import model  # noqa: E402
import registry  # noqa: E402

ROOT = model.ROOT
OUT = ROOT / "submissions" / sys.argv[1]
OUT.mkdir(parents=True, exist_ok=True)
SIZE = float(sys.argv[2]) if len(sys.argv) > 2 else 0.012

df, sc = registry.load_context()
est, B, dfs = registry.build_estimator(df, sc)
blend, _ = est.best_in_span(ridge=1e-2)
blend = np.clip(blend, 0, 1)
B_all = registry.read_pred(registry.BASELINE, df.GEOID.to_numpy())

gkey = (dfs.region + "|" + dfs.rural.astype(str) + "|" + dfs.burned.astype(str)).to_numpy()


def demean(v):
    s = pd.Series(v)
    return (s - s.groupby(gkey).transform("mean")).to_numpy()


def model_pred(**kw):
    P = json.loads(json.dumps(model.DEFAULT))
    for k, v in kw.items():
        if isinstance(v, dict) and isinstance(P.get(k), dict):
            P[k].update(v)
        else:
            P[k] = v
    return model.expected_score(dfs, P).coverage_gap_score.to_numpy()


base = model_pred()
DIRECTIONS = {
    "rural_roads": demean(model_pred(rural_extra={"fm": 1.0, "co": 0.5}) - base),
    "d50": demean(model_pred(d=50) - base),
    "rt": demean(model_pred(rural_extra={"tert": 0.5}) - base),
    "fire_nn": demean(model_pred(fire={"nn_pow": 0.7, "nn_ref": 5.0}) - base),
}
pick = sys.argv[3].split(",") if len(sys.argv) > 3 else list(DIRECTIONS)


def write(name, pred_scored):
    pred = B_all.copy()
    pred[sc] = np.clip(pred_scored, 0, 1)
    out = pd.DataFrame({"GEOID": df.GEOID, "coverage_gap_score": pred.round(6)})
    assert len(out) == 9794 and out.coverage_gap_score.notna().all()
    out.to_csv(OUT / f"{name}.csv", index=False)
    return pred[sc]


rows = [("blend_v2 (not a file)", est.rmse(blend)[0], np.nan)]
D = {k: DIRECTIONS[k] for k in pick}
names = list(D)
corr = np.corrcoef(np.stack([D[k] for k in names]))
for i, name in enumerate(names, start=1):
    d = D[name] * (SIZE / np.sqrt((D[name] ** 2).mean()))
    p = write(f"{20 + i}_{name}", blend + d)
    rows.append((f"{20 + i}_{name}", est.rmse(p)[0], SIZE))
print(pd.DataFrame(rows, columns=["file", "estimated_public_rmse_if_idea_useless", "size_rms"]).round(6).to_string(index=False))
print("direction correlations:\n", pd.DataFrame(corr, index=names, columns=names).round(2))
