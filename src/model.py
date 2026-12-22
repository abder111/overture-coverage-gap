"""Label-free expected coverage-gap model.

Every component of the organiser score is a ratio `1 - min(1, overture / reference)`, and
the composite is the mean over the components that are defined. The Overture numerators are
computed exactly from the provided extracts (features/*.parquet). The references were removed
from the package, so each one is replaced by a proxy built from Overture and strata data only:

  transport  TIGER S1100+S1200 length  ~  Overture road length on Interstate / US / State
             routes inside the tract buffered by `d` metres (TIGER lines on a tract edge
             count in both tracts).
  building   Microsoft footprint count  ~  Overture count (the gap is ~0 almost everywhere).
  poi        per-type facility presence is uncertain, so each type carries a probability of
             being defined and an expected gap; the CBP half uses a population-allocated
             establishment proxy.

The score is the expectation over every defined/undefined pattern of the components,
which is exact for this composite when the gaps are known given the pattern.
"""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REGIONS = ["eastern-ok", "maricopa-az", "northern-ca", "south-central-tx"]   # scored
ALL_REGIONS = REGIONS + ["eastern-wa"]   # in the Zindi file, not scored per the challenge page
COUNTED = ("motorway", "trunk", "primary", "secondary")


def load_region(region: str) -> pd.DataFrame:
    sub = pd.read_csv(ROOT / f"data/reference/{region}/{region}-sample-submission.csv", dtype={"GEOID": str})
    df = sub[["GEOID"]].copy()
    df["region"] = region

    clip = pd.read_parquet(ROOT / f"features/{region}-roads-clip.parquet")
    counted = clip["class"].isin(COUNTED)
    df = df.merge(clip[counted].groupby("GEOID").km.sum().rename("O"), on="GEOID", how="left")
    df = df.merge(clip[counted & (clip.subclass == "link")].groupby("GEOID").km.sum().rename("O_link"),
                  on="GEOID", how="left")
    df = df.merge(clip.groupby("GEOID").km.sum().rename("road_km_all"), on="GEOID", how="left")
    cg = clip.pivot_table(index="GEOID", columns="grp", values="km", aggfunc="sum")
    cg.columns = [f"clip_{c}" for c in cg.columns]
    df = df.merge(cg, on="GEOID", how="left")

    buf = pd.read_parquet(ROOT / f"features/{region}-roads-buf.parquet")
    bg = buf.pivot_table(index="GEOID", columns=["d", "grp"], values="km", aggfunc="sum")
    bg.columns = [f"buf{d}_{g}" for d, g in bg.columns]
    df = df.merge(bg, on="GEOID", how="left")

    pois = pd.read_parquet(ROOT / f"features/{region}-pois.parquet")
    df = df.merge(pois, on="GEOID", how="left")

    strata = pd.read_parquet(
        ROOT / f"data/strata/{region}/{region}-strata-tract-table.parquet",
        columns=["GEOID", "STATEFP", "COUNTYFP", "ALAND", "pop_total", "ur_class", "ruca_primary", "tribal_any"])
    df = df.merge(strata, on="GEOID", how="left")
    acs = pd.read_parquet(ROOT / f"data/reference/{region}/{region}-census-acs-housing.parquet",
                          columns=["GEOID", "housing_units"])
    df = df.merge(acs, on="GEOID", how="left")
    num = df.select_dtypes("number").columns
    df[num] = df[num].fillna(0)
    df["county"] = df.STATEFP + df.COUNTYFP
    return df


def load_all() -> pd.DataFrame:
    df = pd.concat([load_region(r) for r in ALL_REGIONS], ignore_index=True)
    num = df.select_dtypes("number").columns
    df[num] = df[num].fillna(0)
    df["ur_class"] = df["ur_class"].fillna("Unknown").astype(str)
    return df


DEFAULT = {
    # transport
    "d": 15,                                   # buffer (m) that captures edge-running highways
    "groups": {"I": 1.0, "US": 1.0, "ST": 1.0, "STX": 1.0, "USX": 1.0, "MW": 1.0, "CO": 0.5},
    "region_groups": {},                       # e.g. {"eastern-ok": {"CO": 1.0}}
    "t_scale": {},                             # per-region multiplier on the TIGER proxy
    "t_min_km": 0.0,                           # proxy below this counts as "no highway"
    # building
    "b_gap": 0.005,
    # facilities: reference count H = Binom(F, pi) + Binom(other, pi_other) + Poisson(mu),
    # mu = a * area_km2 ** g (stations Overture missed entirely)
    "fire": {"pi": 0.80, "pi_other": 0.15, "a": 0.015, "g": 0.70, "cap": 4.0},
    "ems": {"pi": 0.60, "pi_other": 0.20, "a": 0.012, "g": 0.45, "cap": 1.0},
    "school": {"pi": 0.60, "pi_other": 0.20, "a": 0.010, "g": 0.20, "cap": 3.0},
    "fac_scale": 1.0,                          # multiplier on every mu
    # CBP establishments per 1000 residents, allocated by population (None: gap 0, defined)
    "cbp_per_1000": None,
    "cbp_p_def": 1.0,
}

HMAX = 16


def _binom_pmf(n: np.ndarray, p: float, kmax: int) -> np.ndarray:
    """pmf[i, k] of Binomial(n_i, p) for k = 0..kmax (n clipped to kmax)."""
    from scipy.stats import binom
    k = np.arange(kmax + 1)
    return binom.pmf(k[None, :], np.minimum(n, kmax)[:, None], p)


def _poisson_pmf(mu: np.ndarray, kmax: int) -> np.ndarray:
    from scipy.stats import poisson
    k = np.arange(kmax + 1)
    pmf = poisson.pmf(k[None, :], mu[:, None])
    pmf[:, -1] += 1 - pmf.sum(axis=1)
    return pmf


def _convolve_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.zeros_like(a)
    for k in range(a.shape[1]):
        out[:, k:] += a[:, [k]] * b[:, : a.shape[1] - k]
    return out


def facility_type(F: np.ndarray, other: np.ndarray, area_km2: np.ndarray, cfg: dict, scale: float,
                  edge_in: np.ndarray | None = None, edge_out: np.ndarray | None = None):
    """P(reference count >= 1) and E[gap | defined] for one facility type.

    With edge counts, an Overture facility within a few metres of the tract edge has a
    chance `edge_q` that its reference point sits in the neighbouring tract, and one just
    outside the edge has the same chance of being inside.
    """
    mu = np.minimum(cfg["a"] * np.power(np.maximum(area_km2, 0.01), cfg["g"]), cfg["cap"]) * scale
    q = cfg.get("edge_q", 0.0)
    if q and edge_in is not None:
        edge_in = np.minimum(edge_in, F)
        own = _convolve_rows(_binom_pmf(F - edge_in, cfg["pi"], HMAX), _binom_pmf(edge_in, cfg["pi"] * (1 - q), HMAX))
        own = _convolve_rows(own, _binom_pmf(edge_out, cfg["pi"] * q, HMAX))
    else:
        own = _binom_pmf(F, cfg["pi"], HMAX)
    pmf = _convolve_rows(_convolve_rows(own, _binom_pmf(other, cfg["pi_other"], HMAX)), _poisson_pmf(mu, HMAX))
    h = np.arange(HMAX + 1)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        gap_h = np.where(h > 0, 1 - np.minimum(1, F[:, None] / np.maximum(h, 1)), 0.0)
    p_def = 1 - pmf[:, 0]
    e_gap = np.where(p_def > 0, (pmf * gap_h).sum(axis=1) / np.maximum(p_def, 1e-12), 0.0)
    return p_def, e_gap


def transport(df: pd.DataFrame, P: dict) -> tuple[np.ndarray, np.ndarray]:
    d = P["d"]
    T = np.zeros(len(df))
    for region in df.region.unique():
        m = (df.region == region).to_numpy()
        groups = dict(P["groups"])
        groups.update(P["region_groups"].get(region, {}))
        t = np.zeros(m.sum())
        for g, w in groups.items():
            col = f"buf{d}_{g}" if d else f"clip_{g}"
            if col in df.columns and w:
                L = df.loc[m, col].to_numpy()
                if P.get("xcorr") and d and f"cross_{g}" in df.columns and f"clip_{g}" in df.columns:
                    # keep only edge-running road: drop ~d metres per boundary crossing
                    inside = df.loc[m, f"clip_{g}"].to_numpy()
                    ring = np.maximum(L - inside - d / 1000 * df.loc[m, f"cross_{g}"].to_numpy(), 0)
                    L = inside + ring
                t += w * L
        T[m] = t * P["t_scale"].get(region, 1.0)
    # rural minor highways: TIGER S1200 may carry rural roads OSM tags tertiary / unclassified
    # (FM, county roads); adding them only in rural tracts leaves defined-ness unchanged
    rx = P.get("rural_extra", {})
    if rx:
        if rx.get("soft"):   # share of the tract outside Census urban areas, instead of a RUCA cut
            rural = 1 - df.pct_urban.to_numpy()
        else:
            rural = (df.ruca_primary >= 4).to_numpy().astype(float)
        T = T + rural * (rx.get("tert", 0) * df.clip_cls_tertiary.to_numpy()
                         + rx.get("uncl", 0) * df.clip_cls_unclassified.to_numpy()
                         + rx.get("fm", 0) * df[f"buf{d}_FM"].to_numpy()
                         + rx.get("co", 0) * df[f"buf{d}_CO"].to_numpy())
    O = df["O"].to_numpy()
    defined = (T > max(P["t_min_km"], 1e-9)).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        rho = np.where(T > 0, O / np.where(T > 0, T, 1), 0.0)
    sigma = P.get("t_sigma", 0.0)
    if sigma:
        # TIGER and OSM trace the same highway with different geometry, so the true ratio is
        # rho * exp(sigma * z); the gap's kink at 1 turns that noise into a positive mean gap.
        # A (s0, s1) pair makes short highway pieces noisier: sigma = s0 + s1 / sqrt(T km)
        if isinstance(sigma, (list, tuple)):
            sigma = np.minimum(0.6, sigma[0] + sigma[1] / np.sqrt(np.maximum(T, 0.05)))
        sigma = np.broadcast_to(sigma, T.shape)
        z, w = np.polynomial.hermite_e.hermegauss(24)
        w = w / w.sum()
        gap = (np.maximum(0, 1 - rho[:, None] * np.exp(sigma[:, None] * z[None, :])) * w[None, :]).sum(axis=1)
        gap = np.where(T > 0, gap, 0.0)
    else:
        gap = np.where(T > 0, 1 - np.minimum(1, rho), 0.0)
    return defined, gap


def facilities(df: pd.DataFrame, P: dict) -> list[tuple[np.ndarray, np.ndarray]]:
    area = df.ALAND.to_numpy() / 1e6
    s = P["fac_scale"]
    cols = [("fire", "n_fire", "n_fire_other"), ("ems", "n_ems", "n_ems_other"), ("school", "n_school", "n_school_other")]
    out = []
    for k, f, o in cols:
        cfg = P[k]
        mult = 1.0
        # a tract far from every mapped facility of this type probably holds one Overture missed
        if cfg.get("nn_pow") and f"nn_{k}_km" in df:
            ratio = np.clip(df[f"nn_{k}_km"].to_numpy() / cfg.get("nn_ref", 5.0), 0.2, 5.0)
            mult = np.power(ratio, cfg["nn_pow"])
        e_in = e_out = None
        if cfg.get("edge_q") and f"edge_in{cfg.get('edge_m', 30)}_{k}" in df:
            e_in = df[f"edge_in{cfg.get('edge_m', 30)}_{k}"].to_numpy().astype(int)
            e_out = df[f"edge_out{cfg.get('edge_m', 30)}_{k}"].to_numpy().astype(int)
        out.append(facility_type(df[f].to_numpy().astype(int), df[o].to_numpy().astype(int), area, cfg, s * mult,
                                 e_in, e_out))
    return out


def cbp(df: pd.DataFrame, P: dict) -> tuple[np.ndarray, np.ndarray]:
    if P["cbp_per_1000"] is None:
        return np.ones(len(df)) * P["cbp_p_def"], np.zeros(len(df))
    ref = P["cbp_per_1000"] * df.pop_total.to_numpy() / 1000.0
    n = df.n_all.to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        gap = np.where(ref > 0, 1 - np.minimum(1, n / np.where(ref > 0, ref, 1)), 0.0)
    return np.where(ref > 0, P["cbp_p_def"], 0.0), gap


def expected_score(df: pd.DataFrame, P: dict) -> pd.DataFrame:
    t_def, t_gap = transport(df, P)
    b_gap = np.full(len(df), P["b_gap"])
    fac = facilities(df, P)
    c_def, c_gap = cbp(df, P)

    n = len(df)
    E = np.zeros(n)
    Et = np.zeros(n)
    Ep = np.zeros(n)
    for td in (0, 1):
        pt = t_def if td else 1 - t_def
        for pattern in itertools.product((0, 1), repeat=3):
            ph = np.ones(n)
            hsum = np.zeros(n)
            for on, (p, g) in zip(pattern, fac):
                ph = ph * (p if on else 1 - p)
                if on:
                    hsum = hsum + g
            k = sum(pattern)
            h_val = hsum / k if k else np.zeros(n)
            for cd in (0, 1):
                pc = c_def if cd else 1 - c_def
                prob = pt * ph * pc
                halves = (1 if k else 0) + cd
                poi = ((h_val if k else 0) + (c_gap if cd else 0)) / max(halves, 1)
                p_on = 1 if halves else 0
                score = (td * t_gap + b_gap + p_on * poi) / (td + 1 + p_on)
                E += prob * score
                Et += prob * td * t_gap
                Ep += prob * p_on * poi
    return pd.DataFrame({"GEOID": df.GEOID, "transport_gap": Et, "building_gap": b_gap,
                         "poi_gap": Ep, "coverage_gap_score": E})


def write_submission(pred: pd.DataFrame, path: Path) -> None:
    out = pred[["GEOID", "transport_gap", "building_gap", "poi_gap", "coverage_gap_score"]].copy()
    for c in out.columns[1:]:
        out[c] = out[c].clip(0, 1).round(6)
    assert out.notna().all().all() and out.GEOID.str.len().eq(11).all()
    out.to_csv(path, index=False)
