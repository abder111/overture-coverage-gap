"""Per-tract counts of Overture facilities near the tract edge (inside / just outside).

Facilities sit on main roads, which are often tract boundaries, so the reference point and
the Overture point for the same station can land in neighbouring tracts.
"""
import sys

import duckdb

region, root, out = sys.argv[1], sys.argv[2], sys.argv[3]
con = duckdb.connect()
con.sql("LOAD spatial; SET threads=10;")
X = "ST_Transform({g}, 'EPSG:4326', 'EPSG:5070', always_xy := true)"
con.sql(f"CREATE TABLE t AS SELECT GEOID, {X.format(g='geometry')} AS g FROM '{root}/strata/{region}/{region}-census-tracts.parquet'")
SCH = "('elementary_school','middle_school','high_school','school','private_school','public_school')"
con.sql(f"""CREATE TABLE f AS SELECT row_number() OVER () AS fid,
    CASE WHEN categories.primary = 'fire_department' THEN 'fire'
         WHEN categories.primary = 'ambulance_and_ems_services' THEN 'ems' ELSE 'school' END AS kind,
    {X.format(g='geometry')} AS p
    FROM '{root}/reference/{region}/{region}-overture-pois.parquet'
    WHERE categories.primary IN ('fire_department', 'ambulance_and_ems_services') OR categories.primary IN {SCH}""")
con.sql("""CREATE TABLE pairs AS SELECT f.fid, f.kind, t.GEOID, ST_Within(f.p, t.g) AS inside,
       CASE WHEN ST_Within(f.p, t.g) THEN ST_Distance(f.p, ST_Boundary(t.g)) ELSE ST_Distance(f.p, t.g) END AS dist
    FROM f JOIN t ON ST_DWithin(f.p, t.g, 150)""")
con.sql(f"""COPY (SELECT GEOID, kind,
    count(*) FILTER (WHERE inside AND dist <= 30) AS in30, count(*) FILTER (WHERE inside AND dist <= 75) AS in75,
    count(*) FILTER (WHERE NOT inside AND dist <= 30) AS out30, count(*) FILTER (WHERE NOT inside AND dist <= 75) AS out75,
    count(*) FILTER (WHERE NOT inside AND dist <= 150) AS out150
  FROM pairs GROUP BY ALL) TO '{out}/{region}-facility-edge.parquet' (FORMAT parquet)""")
print(region, con.sql("""SELECT kind, count(DISTINCT fid) n,
    round(100.0 * count(DISTINCT fid) FILTER (WHERE inside AND dist <= 30) / count(DISTINCT fid), 1) AS pct_within30m_of_edge,
    round(100.0 * count(DISTINCT fid) FILTER (WHERE inside AND dist <= 75) / count(DISTINCT fid), 1) AS pct_within75m
  FROM pairs GROUP BY 1""").fetchall())
