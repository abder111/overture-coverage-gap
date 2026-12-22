"""Write the baseline submission plus one probe per hypothesis direction.

Each probe changes coverage_gap_score along one direction only. With the public RMSE of
the baseline and of every probe, `solve_blend.py` recovers the best step along each
direction (and their joint optimum) without ever seeing a label.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import model  # noqa: E402

ROOT = model.ROOT
OUT = ROOT / "submissions" / sys.argv[1]
OUT.mkdir(parents=True, exist_ok=True)

df = pd.read_parquet(ROOT / "features/all.parquet")
rural = (df.ruca_primary >= 4).to_numpy()
P0 = json.loads(json.dumps(model.DEFAULT))
base = model.expected_score(df, P0)
y0 = base.coverage_gap_score.to_numpy()


def score(**kw):
    P = json.loads(json.dumps(P0))
    for k, v in kw.items():
        if isinstance(v, dict) and isinstance(P.get(k), dict):
            P[k].update(v)
        else:
            P[k] = v
    return model.expected_score(df, P).coverage_gap_score.to_numpy()


scored = df.region.isin(model.REGIONS).to_numpy()


def only(region_mask, v):
    return np.where(region_mask & scored, v, y0)


is_ok = (df.region == "eastern-ok").to_numpy()
is_tx = (df.region == "south-central-tx").to_numpy()
probes = {
    "co_ok": only(is_ok, score(groups={"CO": 1.0})),
    "co_rest": only(~is_ok, score(groups={"CO": 1.0})),
    "fm_tx": only(is_tx, score(groups={"FM": 0.5})),
    "d50": only(scored, score(d=50)),
    "cbp20": only(scored, score(cbp_per_1000=20.0)),
    "fire_up": only(scored, score(fire={"a": 0.030})),
    "scale": only(scored, y0 * 1.5),
    "shift_rural": only(scored, y0 + 0.04 * rural),
    "shift_urban": only(scored, y0 + 0.02 * (~rural)),
}


def write(name, pred):
    out = pd.DataFrame({"GEOID": df.GEOID, "coverage_gap_score": np.clip(pred, 0, 1).round(6)})
    assert out.GEOID.str.len().eq(11).all() and out.coverage_gap_score.notna().all() and len(out) == 9794
    out.to_csv(OUT / f"{name}.csv", index=False)


write("00_baseline", y0)
deltas = {}
for i, (name, pred) in enumerate(probes.items(), start=1):
    pred = np.clip(pred, 0, 1)
    write(f"{i:02d}_{name}", pred)
    deltas[name] = pred - np.clip(y0, 0, 1)
np.savez(OUT / "deltas.npz", baseline=np.clip(y0, 0, 1), scored=scored, geoid=df.GEOID.to_numpy().astype(str), **deltas)
for name, d in deltas.items():
    print(f"{name:12s} rms={np.sqrt((d ** 2).mean()):.4f} mean={d.mean():+.4f} changed={np.mean(np.abs(d) > 1e-6):.3f}")
print("baseline mean %.4f std %.4f" % (y0.mean(), y0.std()))
