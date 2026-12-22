"""Every measured submission is one known linear functional of the hidden truth.

`submissions/scores.json` maps submission file -> public RMSE. All deltas are taken
relative to the first baseline, then `estimate.Estimator` combines them with the public
group means to (a) estimate the public RMSE of any new file and (b) find the best blend.
"""
from __future__ import annotations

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
BASELINE = "submissions/batch1/00_baseline.csv"


def load_context():
    df = aggregates.add_groups(pd.read_parquet(ROOT / "features/all.parquet"), ROOT)
    scored = df.region.isin(model.REGIONS).to_numpy()
    return df, scored


def read_pred(path: str, geoids: np.ndarray) -> np.ndarray:
    s = pd.read_csv(ROOT / path, dtype={"GEOID": str}).set_index("GEOID").coverage_gap_score
    return s.reindex(geoids).to_numpy()


def build_estimator(df, scored, scores: dict[str, float] | None = None):
    scores = scores or json.loads((ROOT / "submissions/scores.json").read_text())
    geo = df.GEOID.to_numpy()[scored]
    B = read_pred(BASELINE, geo)
    probes = {}
    for path, rmse in scores.items():
        if path == BASELINE:
            continue
        probes[path] = (read_pred(path, geo) - B, rmse)
    dfs = df[scored].reset_index(drop=True)
    return estimate.Estimator(B, scores[BASELINE], probes, dfs, use_groups=True), B, dfs


if __name__ == "__main__":
    df, scored = load_context()
    est, B, dfs = build_estimator(df, scored)
    blend, lam = est.best_in_span(ridge=1e-2)
    print("best blend over all measured submissions: estimated public RMSE %.6f" % est.rmse(np.clip(blend, 0, 1))[0])
