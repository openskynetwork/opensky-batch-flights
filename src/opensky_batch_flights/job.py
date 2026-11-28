"""Flights v5 daily job: state vectors of day D -> flights in the flights_data4 schema, plus the carry-over list.

    python -m opensky_batch_flights.job --day 2026-07-01 \
        --states-root s3://<bucket>/state_vectors_data4 \
        --ongoing-in  s3://<bucket>/flights_ongoing/1782864000 \
        --ourairports airports.csv --acdb aircraft-database.csv \
        --work /data/flights_work --out s3://<bucket>/flights --ongoing-out s3://<bucket>/flights_ongoing [--live --routes routes.parquet]

Steps: prep (bucket the day's states) -> legs (Flights.scala port + low-altitude gap split) -> airports -> write.
Output: <out>/day=<day(lastSeen)>/run-<YYYYMMDD>.parquet in the flights_data4 schema (one run writes day D and a
small part of day D-1, like the Spark job), and <ongoing-out>/<D+1 00:00 epoch>/part-0.parquet with columns _1
(icao24) and _2 (firstSeen), the format the Spark job uses. --ongoing-in accepts that format or (icao24, firstSeen).
"""

import argparse
import datetime as dt
import multiprocessing as mp
import os
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import polars as pl

from . import legs, prep  # airports (torch) is imported in run(), so the legs workers do not load it
from .resources import cpu_limit, worker_env, workers

TRACK = pl.List(
    pl.Struct(
        {
            "time": pl.Int32,
            "latitude": pl.Float64,
            "longitude": pl.Float64,
            "altitude": pl.Float64,
            "heading": pl.Float32,
            "onGround": pl.Boolean,
        }
    )
)
CAND = pl.List(pl.Struct({"icao": pl.String, "horizDistance": pl.Int32, "vertDistance": pl.Int32}))
TLI = pl.Struct(
    {
        "takeoffTime": pl.Int32,
        "takeoffLatitude": pl.Float64,
        "takeoffLongitude": pl.Float64,
        "landingTime": pl.Int32,
        "landingLatitude": pl.Float64,
        "landingLongitude": pl.Float64,
    }
)
DATA4 = [
    "icao24",
    "firstSeen",
    "estDepartureAirport",
    "lastSeen",
    "estArrivalAirport",
    "callsign",
    "track",
    "serials",
    "estDepartureAirportHorizDistance",
    "estDepartureAirportVertDistance",
    "estArrivalAirportHorizDistance",
    "estArrivalAirportVertDistance",
    "departureAirportCandidatesCount",
    "arrivalAirportCandidatesCount",
    "otherDepartureAirportCandidates",
    "otherArrivalAirportCandidates",
    "airportOfDeparture",
    "airportOfDestination",
    "takeoffLandingInfo",
]


def hour_globs(root, day_ts):
    return [f"{root.rstrip('/')}/hour={day_ts + h * 3600}/*.parquet" for h in range(24)]


def fetch(src, work):
    """http(s) inputs are downloaded to the work directory; local paths are used as they are."""
    if not src.startswith(("http://", "https://")):
        return src
    os.makedirs(work, exist_ok=True)
    dst = os.path.join(work, os.path.basename(src.split("?")[0]) or "download")
    urllib.request.urlretrieve(src, dst)
    return dst


def read_ongoing(path):
    if path is None:
        return None
    df = pl.read_parquet(path if path.endswith(".parquet") else f"{path.rstrip('/')}/*.parquet")
    if "_1" in df.columns:
        df = df.rename({"_1": "icao24", "_2": "firstSeen"})
    return df.select("icao24", pl.col("firstSeen").alias("dep"))


def write(df, path):
    if "://" not in path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
    df.write_parquet(path)


LEGS_WORKER_GB = 3.0  # peak memory of one legs worker at prep.NBUCKETS = 256 (measured ~1-2 GB on 2026-07-01)
LEGS_RESERVE_GB = 12.0  # parent process (collected flights) and page cache


_W = {}


def _legs_init(ourairports, sv, sv_prev, prev_dep, day_end):
    _W.update(gidx=legs.GroundIndex(ourairports), sv=sv, sv_prev=sv_prev, prev_dep=prev_dep, day_end=day_end)


def _legs_bucket(b):
    return legs.run_bucket(legs.load_bucket(_W["sv"], b, _W["sv_prev"], _W["prev_dep"]), _W["day_end"], _W["gidx"])


def run(a):
    t0 = time.time()
    day_ts = int(dt.datetime.strptime(a.day, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp())
    day_end = day_ts + 86400
    work = os.path.join(a.work, a.day)
    sv, sv_prev = f"{work}/sv", f"{work}/sv_prev"
    os.makedirs(work, exist_ok=True)
    prev_dep = read_ongoing(a.ongoing_in)
    a.ourairports, a.acdb = fetch(a.ourairports, work), fetch(a.acdb, work)
    if a.live and not a.routes:
        raise SystemExit("--live needs --routes")

    # 1. prep: the day's states, and the carried-over aircraft's states of D-1
    if not os.path.isdir(sv):
        print("prep:", prep.prep(hour_globs(a.states_root, day_ts), sv), "states", flush=True)
    if prev_dep is not None and prev_dep.height and not os.path.isdir(sv_prev):
        print("prep D-1 (carry-over):", prep.prep(hour_globs(a.states_root, day_ts - 86400), sv_prev, only=prev_dep), "states", flush=True)

    # 2. legs: the buckets are independent, one worker process per CPU (the kernels are single-threaded)
    buckets = [b for b in range(prep.NBUCKETS) if os.path.isdir(f"{sv}/b={b}")]
    n = min(a.workers or workers(LEGS_WORKER_GB, LEGS_RESERVE_GB), len(buckets))
    print(f"legs: {len(buckets)} buckets on {n} workers", flush=True)
    init = (a.ourairports, sv, sv_prev if os.path.isdir(sv_prev) else None, prev_dep, day_end)
    with worker_env(), ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"), initializer=_legs_init, initargs=init) as ex:
        parts = [fl for fl in ex.map(_legs_bucket, buckets) if fl is not None]  # map keeps bucket order: same output
    allf = pl.concat(parts, how="vertical_relaxed")
    flights = allf.filter(pl.col("lastSeen").is_not_null())
    ongoing = allf.filter(pl.col("lastSeen").is_null() & pl.col("firstSeen").is_not_null() & (pl.col("firstSeen") > day_ts))
    print(f"legs: {flights.height} flights, {ongoing.height} ongoing ({time.time() - t0:.0f} s)", flush=True)

    # 3. airports (states of D-1 and D)
    import torch

    from . import airports

    torch.set_num_threads(cpu_limit())  # also set by OMP_NUM_THREADS (resources.limit_threads); torch defaults to the node
    ap = airports.assign(
        flights,
        hour_globs(a.states_root, day_ts - 86400) + hour_globs(a.states_root, day_ts),
        a.ourairports,
        a.acdb,
        routes=a.routes if a.live else None,
        temp_dir=f"{work}/duckdb_tmp",
        n_workers=a.workers,
    )
    for e in ("departureSource", "arrivalSource"):
        print(e, dict(ap[e].value_counts(normalize=True).sort(e).iter_rows()), flush=True)
    print(f"airports done ({time.time() - t0:.0f} s)", flush=True)

    # 4. write in the flights_data4 schema
    out = (
        flights.join(
            ap.drop("departureSource", "arrivalSource", "departureConfidence", "arrivalConfidence"),
            on=["icao24", "firstSeen", "lastSeen"],
            how="left",
            nulls_equal=True,
        )
        .with_columns(
            pl.lit(0, pl.Int32).alias("departureAirportCandidatesCount"),
            pl.lit(0, pl.Int32).alias("arrivalAirportCandidatesCount"),
            pl.lit([], CAND).alias("otherDepartureAirportCandidates"),
            pl.lit([], CAND).alias("otherArrivalAirportCandidates"),
            pl.lit(None, pl.String).alias("airportOfDeparture"),
            pl.lit(None, pl.String).alias("airportOfDestination"),
            pl.lit(None, TLI).alias("takeoffLandingInfo"),
        )
        .with_columns(
            pl.col("track").cast(TRACK),
            pl.col("serials").cast(pl.List(pl.Int32)),
            *[
                pl.col(c).cast(pl.Int32)
                for c in (
                    "firstSeen",
                    "lastSeen",
                    "estDepartureAirportHorizDistance",
                    "estDepartureAirportVertDistance",
                    "estArrivalAirportHorizDistance",
                    "estArrivalAirportVertDistance",
                )
            ],
        )
        .select(DATA4)
        .with_columns((pl.col("lastSeen") - pl.col("lastSeen") % 86400).alias("_day"))
    )
    run_id = a.day.replace("-", "")
    for (d,), part in out.group_by("_day"):
        write(part.drop("_day"), f"{a.out.rstrip('/')}/day={d}/run-{run_id}.parquet")
        print(f"day={d}: {part.height} flights", flush=True)
    write(
        ongoing.select(pl.col("icao24").alias("_1"), pl.col("firstSeen").alias("_2")),
        f"{a.ongoing_out.rstrip('/')}/{day_end}/part-0.parquet",
    )
    print(f"done in {time.time() - t0:.0f} s", flush=True)


def main():
    p = argparse.ArgumentParser(description="Flights v5 daily job")
    p.add_argument("--day", required=True, help="YYYY-MM-DD (UTC)")
    p.add_argument("--states-root", required=True, help="state_vectors_data4 root (hour=<epoch> partitions), local or s3://")
    p.add_argument("--ongoing-in", help="carry-over list written by the previous day's run (dir or parquet)")
    p.add_argument("--ourairports", required=True, help="OurAirports airports.csv (path or http(s) URL)")
    p.add_argument("--acdb", required=True, help="OpenSky aircraft database CSV (path or http(s) URL; helicopter flag)")
    p.add_argument("--work", required=True, help="local scratch directory (about 20 GB per day)")
    p.add_argument("--out", required=True, help="flights table root")
    p.add_argument("--ongoing-out", required=True, help="carry-over list root")
    p.add_argument(
        "--workers", type=int, help="worker processes for legs and the airport network (default: the CPU limit, capped by the memory limit)"
    )
    p.add_argument("--live", action="store_true", help="current-day run: use flight routes where ADS-B gives no answer")
    p.add_argument("--routes", help="flightroutes snapshot parquet (callsign, airport_codes, plausible); only with --live")
    run(p.parse_args())


if __name__ == "__main__":
    main()
