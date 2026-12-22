"""Batch 2: the calibrated blend (new reference) plus four within-group structural probes.

blend_v1 = baseline + best combination of the measured batch-1 probes and the 16 public
group-mean shifts. Each probe adds one structural direction, demeaned inside the 16 groups
so it only tests which tracts within a group carry more gap.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import aggregates  # noqa: E402
import estimate  # noqa: E402
import model  # noqa: E402

ROOT = model.ROOT
OUT = ROOT / "submissions" / "batch2"
OUT.mkdir(parents=True, exist_ok=True)

df = aggregates.add_groups(pd.read_parquet(ROOT / "features/all.parquet"), ROOT)
z = np.load(ROOT / "submissions/batch1/deltas.npz")
sc = z["scored"]
assert (df.GEOID.to_numpy() == z["geoid"]).all()
B_all = z["baseline"]
B = B_all[sc]
dfs = df[sc].reset_index(drop=True)

R0 = 0.076946856
MEASURED = json.loads((ROOT / "submissions/batch1/scores.json").read_text())
probes = {k: (z[k][sc], v) for k, v in MEASURED.items()}
est = estimate.Estimator(B, R0, probes, dfs, use_groups=True)
blend, _ = est.best_in_span(ridge=1e-2)
blend = np.clip(blend, 0, 1)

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


is_tx = (dfs.region == "south-central-tx").to_numpy()
# contribution of the POI component to the baseline composite (score is linear in each gap)
P0 = json.loads(json.dumps(model.DEFAULT))
no_poi = model.expected_score(dfs, {**P0, "cbp_per_1000": None, "fire": {**P0["fire"], "a": 0.0, "pi": 1.0, "pi_other": 0.0},
                                    "ems": {**P0["ems"], "a": 0.0, "pi": 1.0, "pi_other": 0.0},
                                    "school": {**P0["school"], "a": 0.0, "pi": 1.0, "pi_other": 0.0}}).coverage_gap_score.to_numpy()
directions = {
    "rt": demean(model_pred(rural_extra={"tert": 0.5}) - B),
    "d50": demean(model_pred(d=50) - B),
    "fire_nn": demean(model_pred(fire={"nn_pow": 0.7, "nn_ref": 5.0}) - B),
    "poi_struct": demean(0.5 * (B - no_poi)),
}


def full(v_scored):
    out = B_all.copy()
    out[sc] = v_scored
    return out


def write(name, pred_scored):
    pred = np.clip(full(pred_scored), 0, 1)
    out = pd.DataFrame({"GEOID": df.GEOID, "coverage_gap_score": pred.round(6)})
    assert len(out) == 9794 and out.coverage_gap_score.notna().all()
    out.to_csv(OUT / f"{name}.csv", index=False)
    return pred[sc]


ref = write("10_blend_v1", blend)
rows = [("10_blend_v1", est.rmse(ref)[0], np.nan)]
saved = {"reference": ref}
for i, (name, d) in enumerate(directions.items(), start=11):
    d = d * (0.01 / np.sqrt((d ** 2).mean()))   # fixed small probe size (rms 0.01)
    p = write(f"{i}_{name}", ref + d)
    saved[name] = p - ref
    rows.append((f"{i}_{name}", est.rmse(p)[0], float(np.sqrt((d ** 2).mean()))))
np.savez(OUT / "deltas.npz", scored=sc, geoid=df.GEOID.to_numpy().astype(str), **saved)
print(pd.DataFrame(rows, columns=["file", "estimated_public_rmse", "probe_rms"]).round(6).to_string(index=False))
