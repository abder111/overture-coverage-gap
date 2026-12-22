"""Per-tract Overture POI features: the exact numerators of the POI gap plus evidence features.

Numerators follow the README: fire = fire_department; EMS = ambulance_and_ems_services;
schools = elementary/middle/high/school/private/public; all places = every row.
Evidence features (name patterns, related categories, sources) help estimate how many
reference facilities a tract probably has.
"""
import sys
import duckdb

region, root, out = sys.argv[1], sys.argv[2], sys.argv[3]
con = duckdb.connect()
con.sql("LOAD spatial; SET lambda_syntax='ENABLE_SINGLE_ARROW'; SET threads=10;")
pois = f"{root}/reference/{region}/{region}-overture-pois.parquet"
tracts = f"{root}/strata/{region}/{region}-census-tracts.parquet"

FIRE_NAME = r"(fire (station|dept|department|district|rescue|company|hall|house|authority|protection district|co\b|#|no\.?\s*\d|\d)|volunteer fire|\bv\.?f\.?d\b|fire ?& ?rescue|fire and rescue|fire-rescue|firehouse|\bfd\b|fire ems|fire/ems|fire/rescue|bomberos)"
NOT_FIRE_CAT = "('plumbing','contractor','home_improvement_store','industrial_equipment','security_systems_services','fire_protection_equipment_supplier','topic_publisher','kids_recreation_and_party','thrift_store','gas_station','restaurant','bar','museum','fireworks')"
SCHOOL_CATS = "('elementary_school','middle_school','high_school','school','private_school','public_school')"
SCHOOL_NAME = r"(elementary|middle school|high school|junior high|intermediate school|primary school|\bisd\b|independent school district|\bschool\b|academy|\bprep\b|montessori|charter)"
EMS_NAME = r"(\bems\b|ambulance|emergency medical|paramedic)"

con.sql(f"CREATE TABLE t AS SELECT GEOID, geometry AS g FROM '{tracts}'")
con.sql(f"""CREATE TABLE p AS SELECT
    categories.primary AS cat, coalesce(categories.alternate, []) AS alt,
    lower(coalesce(names.primary, '')) AS lname, operating_status AS status, confidence,
    list_transform(sources, x -> x.dataset) AS ds, geometry AS g
  FROM '{pois}'""")
con.sql(f"""CREATE TABLE pj AS SELECT t.GEOID, p.* FROM p JOIN t ON ST_Intersects(p.g, t.g)""")
con.sql(f"""CREATE TABLE f AS SELECT GEOID,
    count(*) AS n_all,
    count(*) FILTER (WHERE cat IS NOT NULL) AS n_all_cat,
    count(*) FILTER (WHERE status = 'open') AS n_open,
    count(*) FILTER (WHERE status = 'permanently_closed') AS n_closed,
    count(*) FILTER (WHERE confidence >= 0.5) AS n_conf50,
    count(*) FILTER (WHERE confidence >= 0.8) AS n_conf80,
    count(*) FILTER (WHERE ds[1] = 'meta') AS n_src_meta,
    count(*) FILTER (WHERE ds[1] = 'Microsoft') AS n_src_msft,
    count(*) FILTER (WHERE ds[1] = 'BrightQuery') AS n_src_bq,
    count(*) FILTER (WHERE ds[1] = 'Foursquare') AS n_src_fsq,
    count(*) FILTER (WHERE ds[1] NOT IN ('meta','Microsoft','BrightQuery','Foursquare')) AS n_src_other,
    count(*) FILTER (WHERE cat = 'fire_department') AS n_fire,
    count(*) FILTER (WHERE cat = 'ambulance_and_ems_services') AS n_ems,
    count(*) FILTER (WHERE cat IN {SCHOOL_CATS}) AS n_school,
    count(*) FILTER (WHERE cat = 'elementary_school') AS n_sch_elem,
    count(*) FILTER (WHERE cat = 'middle_school') AS n_sch_mid,
    count(*) FILTER (WHERE cat = 'high_school') AS n_sch_high,
    count(*) FILTER (WHERE cat IN ('school','private_school','public_school')) AS n_sch_other,
    count(*) FILTER (WHERE cat = 'hospital') AS n_hosp,
    count(*) FILTER (WHERE cat <> 'fire_department' AND (cat = 'fire_protection_service' OR list_contains(alt, 'fire_department')
        OR (regexp_matches(lname, '{FIRE_NAME}') AND coalesce(cat, '') NOT IN {NOT_FIRE_CAT}))) AS n_fire_other,
    count(*) FILTER (WHERE cat = 'fire_department' AND regexp_matches(lname, '{FIRE_NAME}')) AS n_fire_named,
    count(*) FILTER (WHERE cat = 'fire_department' AND regexp_matches(lname, '(station|\\bsta\\b|#\\s*\\d|no\\.?\\s*\\d|\\d)')) AS n_fire_station_numbered,
    count(*) FILTER (WHERE cat = 'fire_department' AND regexp_matches(lname, '(admin|headquarters|\\bhq\\b|marshal|training|academy|office|prevention|association|auxiliary|museum)')) AS n_fire_admin,
    count(*) FILTER (WHERE cat <> 'ambulance_and_ems_services' AND regexp_matches(lname, '{EMS_NAME}')) AS n_ems_other,
    count(*) FILTER (WHERE (cat IS NULL OR cat NOT IN {SCHOOL_CATS}) AND regexp_matches(lname, '{SCHOOL_NAME}')
        AND coalesce(cat, '') IN ('library','education','preschool','day_care_preschool','religious_school','specialty_school',
            'community_services_non_profits','home_service','college_university','charter_school','')) AS n_school_other,
    count(*) FILTER (WHERE cat IN ('education','preschool','day_care_preschool','college_university','vocational_and_technical_school','specialty_school','religious_school')) AS n_edu_other,
    count(*) FILTER (WHERE cat IN ('police_department','central_government_office','public_service_and_government','town_hall','courthouse','post_office')) AS n_gov,
    count(*) FILTER (WHERE cat IN ('church_cathedral','baptist_church','religious_organization','catholic_church','methodist_church','church')) AS n_church,
    count(*) FILTER (WHERE cat IN ('park','landmark_and_historical_building','farm','campground','lake','river','beach','mountain','national_park','state_park','hiking_trail')) AS n_outdoor
  FROM pj GROUP BY GEOID""")
con.sql(f"""COPY (SELECT t.GEOID, f.* EXCLUDE (GEOID) FROM t LEFT JOIN f USING (GEOID))
  TO '{out}/{region}-pois.parquet' (FORMAT parquet)""")
print(region, con.sql("SELECT count(*), sum(n_all), sum(n_fire), sum(n_fire_other), sum(n_ems), sum(n_school), sum(n_school_other) FROM f").fetchall())
