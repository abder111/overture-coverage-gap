"""Public aggregate statistics (forum writeup 34910, pre-removal reconstruction) used as soft targets.

Region x RUCA-rural x MTBS-ever-burned composite means, and pooled component means.
Only coarse group means are used; no per-tract values.
"""
import numpy as np
import pandas as pd

GROUP_MEANS = {  # (region, rural, burned) -> mean coverage_gap_score
    ("eastern-ok", True, True): 0.176, ("eastern-ok", True, False): 0.191,
    ("eastern-ok", False, True): 0.176, ("eastern-ok", False, False): 0.081,
    ("maricopa-az", True, True): 0.122, ("maricopa-az", True, False): 0.136,
    ("maricopa-az", False, True): 0.096, ("maricopa-az", False, False): 0.029,
    ("northern-ca", True, True): 0.122, ("northern-ca", True, False): 0.120,
    ("northern-ca", False, True): 0.096, ("northern-ca", False, False): 0.039,
    ("south-central-tx", True, True): 0.076, ("south-central-tx", True, False): 0.111,
    ("south-central-tx", False, True): 0.069, ("south-central-tx", False, False): 0.040,
}
COMPONENT_MEANS = {  # burned -> (transport, poi, building)
    True: (0.194, 0.146, 0.008), False: (0.104, 0.043, 0.005),
}


def add_groups(df: pd.DataFrame, root) -> pd.DataFrame:
    regions = df.region.unique()
    burn = pd.concat([pd.read_parquet(f"{root}/data/strata/{r}/{r}-strata-tract-table.parquet",
                                      columns=["GEOID", "mtbs_wildfire_ever"]) for r in regions])
    out = df.merge(burn, on="GEOID", how="left")
    out["burned"] = out.mtbs_wildfire_ever.fillna(False).astype(bool)
    out["rural"] = out.ruca_primary >= 4
    return out


def group_error(df: pd.DataFrame, pred: pd.DataFrame) -> tuple[float, pd.DataFrame]:
    rows = []
    for (r, rur, burned), target in GROUP_MEANS.items():
        m = ((df.region == r) & (df.rural == rur) & (df.burned == burned)).to_numpy()
        rows.append({"region": r, "rural": rur, "burned": burned, "n": int(m.sum()),
                     "pred": pred.coverage_gap_score.to_numpy()[m].mean(), "target": target})
    g = pd.DataFrame(rows)
    err = float(np.sqrt(np.average((g.pred - g.target) ** 2, weights=g.n)))
    return err, g
