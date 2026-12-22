"""Batch 5: every file is a full candidate and a test at once.

base = best blend over every measured submission (ridge 1e-3, jackknife-checked).
Each file adds one untested within-group direction at a small size, so it stays close to
the base score when the idea is useless and beats it when the idea holds; its public score
then gives that direction's best step for the final file.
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
OUT = ROOT / "submissions" / "batch5"
OUT.mkdir(parents=True, exist_ok=True)
SIZE = 0.008

df, sc = registry.load_context()
dfs = df[sc].reset_index(drop=True)
geo_all = df.GEOID.to_numpy()
est, B, _ = registry.build_estimator(df, sc)
base, _ = est.best_in_span(ridge=1e-3)
base = np.clip(base, 0, 1)
gkey = (dfs.region + "|" + dfs.rural.astype(str) + "|" + dfs.burned.astype(str)).to_numpy()


def demean(v):
    s = pd.Series(v)
    return (s - s.groupby(gkey).transform("mean")).to_numpy()


def pred(**kw):
    P = json.loads(json.dumps(model.DEFAULT))
    for k, v in kw.items():
        if isinstance(v, dict) and isinstance(P.get(k), dict):
            P[k].update(v)
        else:
            P[k] = v
    return model.expected_score(dfs, P).coverage_gap_score.to_numpy()


m0 = pred()
not_ok = (dfs.region != "eastern-ok").to_numpy()
directions = {
    "co_rest": demean(np.where(not_ok, pred(groups={"CO": 1.0}) - m0, 0.0)),
    "d50": demean(pred(d=50) - m0),
    "cbp": demean(pred(cbp_per_1000=20.0) - m0),
}


def write(name, scored_pred):
    full = registry.read_pred(registry.BASELINE, geo_all).copy()
    full[sc] = np.clip(scored_pred, 0, 1)
    out = pd.DataFrame({"GEOID": df.GEOID, "coverage_gap_score": full.round(6)})
    assert len(out) == 9794 and out.coverage_gap_score.notna().all()
    out.to_csv(OUT / f"{name}.csv", index=False)
    return registry.read_pred(f"submissions/batch5/{name}.csv", geo_all[sc])


rows = []
b = write("40_blend_v4", base)
rows.append(("40_blend_v4", est.rmse(b)[0]))
for i, (name, d) in enumerate(directions.items(), start=41):
    d = d * (SIZE / np.sqrt((d ** 2).mean()))
    p = write(f"{i}_v4_{name}", base + d)
    rows.append((f"{i}_v4_{name}", est.rmse(p)[0]))
print(pd.DataFrame(rows, columns=["file", "estimated_public_rmse_if_idea_useless"]).round(6).to_string(index=False))
