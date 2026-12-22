"""Per-tract Overture building counts by upstream source and type (centroid-in-tract).

The building gap compares Overture counts with Microsoft footprint counts. Overture keeps
Microsoft ML footprints only where they do not overlap OpenStreetMap ones, so a tract built
mostly from OSM polygons (which often merge structures) can hold fewer buildings than
Microsoft's own layer; few buildings per housing unit is the warning sign.
"""
import sys

import duckdb

region, root, out = sys.argv[1], sys.argv[2], sys.argv[3]
con = duckdb.connect()
con.sql("LOAD spatial; SET threads=10; SET memory_limit='24GB';")
con.sql(f"CREATE TABLE t AS SELECT GEOID, geometry AS g FROM '{root}/strata/{region}/{region}-census-tracts.parquet'")
con.sql(f"""CREATE TABLE b AS SELECT ST_PointOnSurface(geometry) AS p, sources[1].dataset AS ds, class, subtype,
    lower(coalesce(names.primary, '')) AS lname, ST_Area(ST_Transform(geometry, 'EPSG:4326', 'EPSG:5070', always_xy := true)) AS area_m2
    FROM '{root}/reference/{region}/{region}-overture-buildings.parquet'""")
con.sql(f"""COPY (
  SELECT t.GEOID, count(*) AS n_bldg,
    count(*) FILTER (WHERE ds LIKE 'Microsoft%') AS n_bldg_ms,
    count(*) FILTER (WHERE ds = 'OpenStreetMap') AS n_bldg_osm,
    count(*) FILTER (WHERE ds LIKE 'Esri%') AS n_bldg_esri,
    count(*) FILTER (WHERE ds NOT LIKE 'Microsoft%' AND ds <> 'OpenStreetMap' AND ds NOT LIKE 'Esri%') AS n_bldg_other,
    count(*) FILTER (WHERE area_m2 < 40) AS n_bldg_small,
    count(*) FILTER (WHERE area_m2 > 1000) AS n_bldg_large,
    median(area_m2) AS bldg_area_med,
    count(*) FILTER (WHERE class = 'fire_station' OR regexp_matches(lname, '(fire (station|dept|department|house|hall)|firehouse|volunteer fire)')) AS n_bldg_fire,
    count(*) FILTER (WHERE class IN ('school', 'kindergarten') OR subtype = 'education') AS n_bldg_school,
    count(*) FILTER (WHERE class IN ('house', 'detached', 'residential', 'semidetached_house', 'terrace', 'apartments', 'static_caravan')) AS n_bldg_res
  FROM b JOIN t ON ST_Within(b.p, t.g) GROUP BY t.GEOID) TO '{out}/{region}-buildings.parquet' (FORMAT parquet)""")
print(region, con.sql(f"SELECT count(*), sum(n_bldg), sum(n_bldg_ms), sum(n_bldg_osm) FROM '{out}/{region}-buildings.parquet'").fetchall())
