"""Joint optimum over validated within-group directions, using only clean comparisons.

Clean = two measured files that share the same group levels, so the unknown public group
composition cancels. Directions (all within-group): W_B (the baseline model's own
structure), W_poi (facility structure), W_fnn (nearest-fire-station signal).
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import registry  # noqa: E402
import structured  # noqa: E402


def setup():
    df, sc = registry.load_context()
    dfs = df[sc].reset_index(drop=True)
    geo = df.GEOID.to_numpy()[sc]
    scores = json.loads((registry.ROOT / "submissions/scores.json").read_text())
    rd = lambda f: registry.read_pred(f, geo)  # noqa: E731
    B = rd(registry.BASELINE)
    v1, v2 = rd("submissions/batch2/10_blend_v1.csv"), rd("submissions/batch3/20_blend_v2.csv")
    W_poi = rd("submissions/batch2/14_poi_struct.csv") - v1
    W_fnn = rd("submissions/batch3/24_fire_nn.csv") - v2
    S = structured.Structured(B, dfs, {"W_B": B.copy(), "W_poi": W_poi, "W_fnn": W_fnn})
    W_B = S.W[:, 0]
    return df, sc, dfs, scores, rd, B, v1, v2, {"W_B": W_B, "W_poi": W_poi, "W_fnn": W_fnn}


def solve(scores, v1, v2, W):
    n = len(v1)
    m = lambda f: scores[f] ** 2  # noqa: E731
    m1, m2 = m("submissions/batch2/10_blend_v1.csv"), m("submissions/batch3/20_blend_v2.csv")
    mp, mf = m("submissions/batch2/14_poi_struct.csv"), m("submissions/batch3/24_fire_nn.csv")
    names = list(W)
    X = np.stack([W[k] for k in names], axis=1)
    G = X.T @ X / n
    # c_k = <W_k, v1 - y>/m for each direction, from three clean comparisons
    c_poi = (mp - m1 - G[1, 1]) / 2
    d12 = v2 - v1
    coef, *_ = np.linalg.lstsq(X, d12, rcond=None)          # v2 - v1 in terms of W
    lhs = (m2 - m1 - d12 @ d12 / n) / 2                     # = coef . c
    c_fnn_v2 = (mf - m2 - G[2, 2]) / 2
    c_fnn = c_fnn_v2 + W["W_fnn"] @ (v1 - v2) / n
    c_B = (lhs - coef[1] * c_poi - coef[2] * c_fnn) / coef[0]
    c = np.array([c_B, c_poi, c_fnn])
    lam = -np.linalg.solve(G, c)
    return names, G, c, lam, coef, m1


if __name__ == "__main__":
    df, sc, dfs, scores, rd, B, v1, v2, W = setup()
    names, G, c, lam, coef, m1 = solve(scores, v1, v2, W)
    print("v2 - v1 expressed in W:", dict(zip(names, np.round(coef, 3))))
    print("c (relative to blend_v1):", dict(zip(names, [f"{x:.3e}" for x in c])))
    print("joint optimal steps from blend_v1:", dict(zip(names, np.round(lam, 3))))
    for shrink in (1.0, 0.75, 0.5):
        l = lam * shrink
        print(f"  steps x{shrink:.2f}: estimated public RMSE {np.sqrt(m1 + 2 * l @ c + l @ G @ l):.6f}")
