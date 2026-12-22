"""Per-tract Overture road features.

clip: length (km, EPSG:5070) of each road clipped to the tract, by class / subclass / route group.
buf:  route-highway length inside the tract polygon buffered by d metres, by route group. A
      highway running along a tract edge is captured even when OSM draws it just outside;
      TIGER's own line sits on the shared boundary and is counted in both tracts.
"""
import sys
import duckdb

region, root, out = sys.argv[1], sys.argv[2], sys.argv[3]
con = duckdb.connect()
con.sql("LOAD spatial;")
con.sql("SET threads=10; SET memory_limit='20GB'; SET lambda_syntax='ENABLE_SINGLE_ARROW';")
roads = f"{root}/reference/{region}/{region}-overture-roads.parquet"
tracts = f"{root}/strata/{region}/{region}-census-tracts.parquet"
X = "ST_Transform({g}, 'EPSG:4326', 'EPSG:5070', always_xy := true)"

con.sql(f"CREATE TABLE t AS SELECT GEOID, {X.format(g='geometry')} AS g FROM '{tracts}'")
con.sql(f"""CREATE TABLE r AS
  SELECT id, class, coalesce(subclass, '') AS subclass,
         coalesce(list_transform(routes, x -> x.network), []) AS nets,
         {X.format(g='geometry')} AS g
  FROM '{roads}'""")


def anynet(pattern):
    return f"len(list_filter(nets, x -> regexp_matches(x, '{pattern}'))) > 0"


con.sql(f"""ALTER TABLE r ADD COLUMN grp VARCHAR""")
con.sql(f"""UPDATE r SET grp = CASE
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
   WHEN len(nets) > 0 THEN 'OVL'
   ELSE 'NONE' END""")
print(con.sql("SELECT grp, round(sum(ST_Length(g))/1000) km FROM r GROUP BY 1 ORDER BY 2 DESC").fetchall())

con.sql("""CREATE TABLE clip AS
  SELECT t.GEOID, r.class, r.subclass, r.grp,
         sum(ST_Length(ST_Intersection(r.g, t.g))) / 1000 AS km, count(*) AS nseg
  FROM r JOIN t ON ST_Intersects(r.g, t.g)
  GROUP BY ALL""")
con.sql(f"COPY clip TO '{out}/{region}-roads-clip.parquet' (FORMAT parquet)")

con.sql("CREATE TABLE rh AS SELECT * FROM r WHERE grp NOT IN ('NONE', 'OVL')")
parts = []
for d in (5, 10, 15, 25, 50):
    con.sql(f"CREATE OR REPLACE TABLE tb AS SELECT GEOID, ST_Buffer(g, {d}) AS g FROM t")
    con.sql(f"""CREATE OR REPLACE TABLE buf{d} AS
      SELECT tb.GEOID, rh.grp, rh.class IN ('motorway','trunk','primary','secondary') AS counted,
             rh.subclass = 'link' AS is_link, {d} AS d,
             sum(ST_Length(ST_Intersection(rh.g, tb.g))) / 1000 AS km
      FROM rh JOIN tb ON ST_Intersects(rh.g, tb.g)
      GROUP BY ALL""")
    parts.append(f"SELECT * FROM buf{d}")
con.sql(f"COPY ({' UNION ALL '.join(parts)}) TO '{out}/{region}-roads-buf.parquet' (FORMAT parquet)")
print(region, con.sql("SELECT count(DISTINCT GEOID), round(sum(km)) FROM clip").fetchall())
