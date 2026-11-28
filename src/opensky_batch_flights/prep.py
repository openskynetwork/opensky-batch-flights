"""Read one day of state_vectors_data4, apply production's input filter, and split it into icao24 hash buckets.

Filter (as Flights.scala): baroAltitude set, lastPosUpdate set, time - lastPosUpdate < 1.
Output: <out>/b=<0..31>/*.parquet with the columns legs.py reads.
"""

import os

import duckdb

from .resources import cpu_limit

NBUCKETS = 256  # small buckets: legs needs ~12 GB per 1/32 of a day, so 1/256 keeps a worker near 2 GB


def connect(globs, memory_limit="24GB", threads=None, temp_dir=None):
    con = duckdb.connect(config={"memory_limit": memory_limit, "threads": threads or cpu_limit()})
    if temp_dir:
        con.execute(f"SET temp_directory='{temp_dir}'")
    if any(g.startswith("s3://") for g in globs):
        # credentials from the AWS credential chain (env vars / profile); S3_ENDPOINT for MinIO (host:port, https unless
        # S3_USE_SSL=false); S3_CA_CERT: CA bundle for a certificate signed by a private CA (cluster CA)
        con.sql("INSTALL httpfs; LOAD httpfs; INSTALL aws; LOAD aws")
        ep = os.environ.get("S3_ENDPOINT")
        ssl = os.environ.get("S3_USE_SSL", "true").lower() != "false"
        if os.environ.get("S3_CA_CERT"):
            con.execute("SET ca_cert_file = ?", [os.environ["S3_CA_CERT"]])
        con.sql(
            "CREATE SECRET (TYPE S3, PROVIDER credential_chain"
            + (f", ENDPOINT '{ep}', URL_STYLE 'path', USE_SSL {str(ssl).lower()}" if ep else "")
            + ")"
        )
    return con


def prep(globs, out_dir, only=None, **kw):
    """globs: state-vector parquet globs (the hours of one day). only: optional polars DataFrame (icao24, dep) that
    restricts the output to these aircraft from their departure time on (used for the carried-over flights of D-1).
    Returns the number of states written; no output directory is created when it is 0."""
    con = connect(globs, temp_dir=f"{out_dir}.tmp", **kw)
    join = extra = ""
    if only is not None:
        con.register("only_", only.select("icao24", "dep").to_arrow())
        join = "JOIN (SELECT icao24, min(dep) AS dep FROM only_ GROUP BY icao24) o USING (icao24)"  # legs.py re-applies dep
        extra = "AND lastPosUpdate >= o.dep"
    return con.execute(f"""
    COPY (
      SELECT icao24, time, lastPosUpdate AS lpu, lat, lon, baroAltitude AS alt,
             heading, onGround, callsign, serials, hash(icao24) % {NBUCKETS} AS b
      FROM read_parquet({globs}, union_by_name = true) {join}
      WHERE baroAltitude IS NOT NULL AND lastPosUpdate IS NOT NULL AND time - lastPosUpdate < 1 {extra}
    ) TO '{out_dir}' (FORMAT parquet, PARTITION_BY (b), OVERWRITE_OR_IGNORE)""").fetchone()[0]
