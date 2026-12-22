"""Per-tract distance to the nearest Overture facility of each scored type (km, EPSG:5070).

A tract with no Overture fire station and none nearby very likely holds a real station that
Overture missed; one surrounded by mapped stations probably does not.
"""
import sys

import duckdb
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

region, root, out = sys.argv[1], sys.argv[2], sys.argv[3]
con = duckdb.connect()
con.sql("LOAD spatial;")
X = "ST_Transform({g}, 'EPSG:4326', 'EPSG:5070', always_xy := true)"
tr = con.sql(f"""SELECT GEOID, ST_X(c) AS x, ST_Y(c) AS y FROM (
    SELECT GEOID, ST_PointOnSurface({X.format(g='geometry')}) AS c
    FROM '{root}/strata/{region}/{region}-census-tracts.parquet')""").df()
SCHOOLS = "('elementary_school','middle_school','high_school','school','private_school','public_school')"
pts = con.sql(f"""SELECT categories.primary AS cat, ST_X(p) AS x, ST_Y(p) AS y FROM (
    SELECT categories, {X.format(g='geometry')} AS p FROM '{root}/reference/{region}/{region}-overture-pois.parquet'
    WHERE categories.primary IN ('fire_department','ambulance_and_ems_services','post_office','town_hall') OR categories.primary IN {SCHOOLS})""").df()
xy = tr[["x", "y"]].to_numpy()
res = {"GEOID": tr.GEOID}
groups = {"fire": ["fire_department"], "ems": ["ambulance_and_ems_services"],
          "school": ["elementary_school", "middle_school", "high_school", "school", "private_school", "public_school"],
          "civic": ["post_office", "town_hall"]}
for name, cats in groups.items():
    p = pts[pts.cat.isin(cats)][["x", "y"]].to_numpy()
    if len(p) == 0:
        res[f"nn_{name}_km"] = np.full(len(xy), 200.0)
        continue
    tree = cKDTree(p)
    d, _ = tree.query(xy, k=1)
    res[f"nn_{name}_km"] = np.minimum(d / 1000.0, 200.0)
    res[f"n_{name}_10km"] = np.array([len(v) for v in tree.query_ball_point(xy, 10_000)])
pd.DataFrame(res).to_parquet(f"{out}/{region}-nearest.parquet")
print(region, len(tr), "tracts; median nn fire km %.1f" % np.median(res["nn_fire_km"]))
