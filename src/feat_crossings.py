"""Per-tract count of route-highway crossings of the tract boundary, by route group.

A buffered tract picks up ~d metres of road at every point where a highway merely crosses its
edge; those are artefacts (TIGER and OSM both clip the crossing road identically). Counting the
crossings lets the buffer feature keep only highways that run *along* the edge.
"""
import sys

import duckdb

region, root, out = sys.argv[1], sys.argv[2], sys.argv[3]
con = duckdb.connect()
con.sql("LOAD spatial; SET threads=10; SET memory_limit='20GB'; SET lambda_syntax='ENABLE_SINGLE_ARROW';")
X = "ST_Transform({g}, 'EPSG:4326', 'EPSG:5070', always_xy := true)"
con.sql(f"CREATE TABLE tb AS SELECT GEOID, ST_Boundary({X.format(g='geometry')}) AS b FROM '{root}/strata/{region}/{region}-census-tracts.parquet'")
con.sql(f"""CREATE TABLE r AS SELECT class, coalesce(subclass, '') AS subclass,
    coalesce(list_transform(routes, x -> x.network), []) AS nets, {X.format(g='geometry')} AS g
    FROM '{root}/reference/{region}/{region}-overture-roads.parquet' WHERE len(routes) > 0 OR class IN ('motorway', 'trunk')""")


def anynet(p):
    return f"len(list_filter(nets, x -> regexp_matches(x, '{p}'))) > 0"


con.sql(f"""CREATE TABLE rh AS SELECT g, CASE
   WHEN list_contains(nets, 'US:I') THEN 'I'
   WHEN list_contains(nets, 'US:US') THEN 'US'
   WHEN {anynet('^US:[A-Z]{2}$')} THEN 'ST'
   WHEN {anynet('^US:[A-Z]{2}:(Turnpike|Toll|Loop|Spur|Business|Truck|Bypass|Alternate|Beltway|Connector)')}
        OR {anynet('(NTTA|HCTRA|CTRMA|Tollway|FBGPTRA|FBCTRA|Toll)')} THEN 'STX'
   WHEN {anynet('^US:(US|I):(Business|Alternate|Bypass|Spur|Truck|Future|Express|Connector)')} THEN 'USX'
   WHEN {anynet('^US:TX:(FM|RM|PR|RE|NASA|Park|UR)')} THEN 'FM'
   WHEN {anynet('^US:BIA')} THEN 'BIA'
   WHEN class IN ('motorway', 'trunk') AND subclass = '' THEN 'MW'
   WHEN {anynet('^US:[A-Z]{2}:[A-Z][A-Za-z_ ]+$')} AND NOT {anynet('(Historic|Scenic|Byway|Old|Temporary)')} THEN 'CO'
   ELSE 'OVL' END AS grp FROM r""")
con.sql("DELETE FROM rh WHERE grp = 'OVL'")
con.sql(f"""COPY (
  SELECT tb.GEOID, rh.grp,
         sum(ST_NumGeometries(ST_CollectionExtract(ST_Intersection(rh.g, tb.b), 1))) AS n_cross
  FROM rh JOIN tb ON ST_Intersects(rh.g, tb.b)
  GROUP BY ALL) TO '{out}/{region}-crossings.parquet' (FORMAT parquet)""")
print(region, con.sql(f"SELECT grp, sum(n_cross) FROM '{out}/{region}-crossings.parquet' GROUP BY 1 ORDER BY 2 DESC").fetchall())
