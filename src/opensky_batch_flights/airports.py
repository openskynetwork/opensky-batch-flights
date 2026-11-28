"""Departure and arrival airports for one day of flights (v5).

Per flight end (departure = first position of the flight, arrival = last position), first rule that applies:
  observed  on the ground, or <= OBS_KM from an airport and < OBS_AGL_M above it        -> that airport
  cruise    position above CRUISE_M (coverage started or ended en route)                -> no airport
  inferred  helicopters: nearest open airport/heliport within HELI_KM; everyone else: top airport of the
            PlaneQuery network among fixed-wing airports within 200 km                -> that airport
  route     live (current-day) run only, where the answer is cruise, missing or below ROUTE_CONF:
            the callsign's flight-route airport, if within ROUTE_KM                    -> that airport
  none      no position at that end (also: departure of a flight without firstSeen)
Reads only the WINDOW_S seconds at each end of each flight from the raw state vectors of D-1 and D.
"""

import multiprocessing as mp
import os
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import polars as pl
from sklearn.neighbors import BallTree

from .nn import Catalog, load_model, predict, trajectories
from .prep import connect
from .resources import worker_env, workers

OBS_KM = 2.0
OBS_AGL_M = 300.0
CRUISE_M = 6000.0  # open decision: 3,000 m gives fewer guesses in sparse regions, ~0.5-1.7 points less on reference lists
HELI_KM = 10.0
ROUTE_CONF = 0.5
ROUTE_KM = 300.0
WINDOW_S = 600
R_KM = 6371.0088
FIXED_WING = ["small_airport", "medium_airport", "large_airport"]
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nn", "airport_nn_model.pt")


def hav_km(la0, lo0, la1, lo1):
    la0, lo0, la1, lo1 = map(np.radians, (la0, lo0, la1, lo1))
    return 2 * R_KM * np.arcsin(np.sqrt(np.sin((la1 - la0) / 2) ** 2 + np.cos(la0) * np.cos(la1) * np.sin((lo1 - lo0) / 2) ** 2))


class Nearest:
    def __init__(self, ap):
        self.ident, self.elev = ap["ident"].to_numpy(), ap["elev"].to_numpy()
        self.tree = BallTree(np.radians(ap.select("lat", "lon").to_numpy()), metric="haversine")

    def __call__(self, lat, lon):
        d, i = self.tree.query(np.radians(np.c_[lat, lon]), k=1)
        return d[:, 0] * R_KM, i[:, 0]


DOWNSAMPLE_S = 3  # one position per 3 s
EP_BUCKETS = 16


def endpoint_states(legs, globs, temp_dir=None):
    """Positions in the first and last WINDOW_S seconds of every flight, one per DOWNSAMPLE_S. legs: leg, icao24, fs, ls.

    Two passes, so that memory and spill stay small (one pass over two days of states spilled > 130 GB):
      1. streaming: keep only the states within the end windows of some leg, widened by DOWNSAMPLE_S, written to
         <temp_dir>/endpoints in icao24 hash buckets (no aggregation, so nothing to spill; ~4 GB per day);
      2. per bucket: one state per (icao24, lastPosUpdate) with the values of its earliest report (deterministic, unlike
         any_value), the first state per 3-s slot, ASOF-joined to the leg.
    The widening keeps every state that shares a 3-s slot with a state inside a window, so each slot picks the same
    state as one query over all states of the two days.
    """
    temp_dir = temp_dir or tempfile.mkdtemp()
    os.makedirs(temp_dir, exist_ok=True)
    con = connect(globs, temp_dir=f"{temp_dir}/duckdb")
    con.register("legs", legs.select("leg", "icao24", "fs", "ls").to_arrow())
    ep, m, w = f"{temp_dir}/endpoints", DOWNSAMPLE_S, WINDOW_S
    con.execute(f"""
    COPY (
      SELECT s.icao24, s.time, s.lastPosUpdate lpu, s.lat, s.lon, s.baroAltitude alt_m, s.velocity vel, s.heading hdg,
             s.vertRate vr, s.onGround gnd, hash(CAST(s.icao24 AS VARCHAR)) % {EP_BUCKETS} AS b
      FROM read_parquet({globs}, union_by_name = true) s JOIN legs l ON s.icao24 = l.icao24
      WHERE s.lat IS NOT NULL AND s.time - s.lastContact BETWEEN -1 AND 5 AND s.time - s.lastPosUpdate BETWEEN -1 AND 5
        AND s.lastPosUpdate BETWEEN l.fs - 1 - {m} AND l.ls + 1 + {m}
        AND (s.lastPosUpdate <= l.fs + {w + m} OR s.lastPosUpdate >= l.ls - {w + m})
    ) TO '{ep}' (FORMAT parquet, PARTITION_BY (b), OVERWRITE_OR_IGNORE)""")
    parts = []
    for b in range(EP_BUCKETS):
        if not os.path.isdir(f"{ep}/b={b}"):
            continue
        parts.append(
            con.sql(f"""
          WITH s AS (
            SELECT icao24, lpu, arg_min(lat, time) lat, arg_min(lon, time) lon, arg_min(alt_m, time) alt_m, arg_min(vel, time) vel,
                   arg_min(hdg, time) hdg, arg_min(vr, time) vr, arg_min(gnd, time) gnd
            FROM read_parquet('{ep}/b={b}/*.parquet') GROUP BY icao24, lpu),
          t AS (SELECT * FROM (SELECT *, row_number() OVER (PARTITION BY icao24, floor(lpu / {m}) ORDER BY lpu) rn FROM s) WHERE rn = 1),
          lb AS (SELECT * FROM legs WHERE hash(CAST(icao24 AS VARCHAR)) % {EP_BUCKETS} = {b})
          SELECT l.leg, t.* EXCLUDE (rn) FROM t ASOF JOIN lb l ON t.icao24 = l.icao24 AND t.lpu >= l.fs - 1
          WHERE t.lpu <= l.ls + 1 AND (t.lpu <= l.fs + {w} OR t.lpu >= l.ls - {w})""").pl()
        )
    con.close()
    shutil.rmtree(ep, ignore_errors=True)
    if not parts:  # no states near any flight end
        return pl.DataFrame(
            schema={
                "leg": pl.UInt32,
                "icao24": pl.String,
                "lpu": pl.Float64,
                "lat": pl.Float64,
                "lon": pl.Float64,
                "alt_m": pl.Float64,
                "vel": pl.Float64,
                "hdg": pl.Float64,
                "vr": pl.Float64,
                "gnd": pl.Boolean,
            }
        )
    return pl.concat(parts)


NN_WORKER_GB = 2.0  # one network worker: torch, the airport catalogue and one chunk of endpoint states
NN_RESERVE_GB = 20.0  # parent process (flights, endpoint states) and page cache
NN_CHUNKS_PER_WORKER = 4
_NN = {}


def _nn_init(ourairports, model_path):
    import torch

    torch.set_num_threads(1)
    _NN.update(catalog=Catalog(ourairports), model=load_model(model_path, device="cpu"))


def _nn_chunk(path):
    fl = pl.read_parquet(f"{path}/fl.parquet")
    mm = pl.read_parquet(f"{path}/mm.parquet")
    pr = predict(trajectories(fl.drop("leg"), mm, _NN["catalog"], include_nearest=False), _NN["model"])
    return pr.with_columns(fl["leg"].gather(pr["row"]).cast(pl.Int64).alias("row"))  # chunk position -> leg


def network(fl, mm, ourairports, model_path, temp_dir, n_workers=None):
    """predict(trajectories(...)) for every flight end, in worker processes over icao24 chunks.

    Feature building is per-endpoint Python and the model runs best single-threaded per process, so one process per
    CPU is ~10x faster than one process with a thread pool. fl: leg, icao, takeoff_time, landing_time. Returns
    row (= leg), endpoint, nn, conf.
    """
    n = n_workers or workers(NN_WORKER_GB, NN_RESERVE_GB)
    k = n * NN_CHUNKS_PER_WORKER
    d = f"{temp_dir}/nn"
    paths = []
    fl_parts = fl.with_columns((pl.col("icao").hash(seed=0) % k).alias("_c")).partition_by("_c", as_dict=True)
    mm_parts = mm.with_columns((pl.col("icao").hash(seed=0) % k).alias("_c")).partition_by("_c", as_dict=True)
    for (c,), part in fl_parts.items():
        p = f"{d}/{c}"
        os.makedirs(p, exist_ok=True)
        part.drop("_c").write_parquet(f"{p}/fl.parquet")
        mm_parts.get((c,), mm.clear()).drop("_c", strict=False).write_parquet(f"{p}/mm.parquet")
        paths.append(p)
    print(f"network: {fl.height} flights in {len(paths)} chunks on {n} workers", flush=True)
    with (
        worker_env(),
        ProcessPoolExecutor(n, mp_context=mp.get_context("spawn"), initializer=_nn_init, initargs=(ourairports, model_path)) as ex,
    ):
        parts = list(ex.map(_nn_chunk, paths))
    shutil.rmtree(d, ignore_errors=True)
    if not parts:  # no flights
        return pl.DataFrame(schema={"row": pl.Int64, "endpoint": pl.String, "nn": pl.String, "conf": pl.Float64})
    return pl.concat(parts)


def assign(flights, globs, ourairports, acdb, routes=None, model_path=MODEL, temp_dir=None, n_workers=None):
    """flights: icao24, firstSeen, lastSeen, callsign, track (legs.py output, landed flights only).
    Returns flights' keys plus estDeparture/ArrivalAirport, their Horiz/VertDistance, and the source/confidence per end."""
    # a flight without firstSeen has no departure; its states start at the first track point
    L = (
        flights.select(
            "icao24",
            "firstSeen",
            "lastSeen",
            pl.col("callsign").str.strip_chars(),
            pl.col("track").list.eval(pl.element().struct.field("time")).list.min().alias("t0"),
        )
        .with_columns(
            pl.coalesce("firstSeen", "t0", "lastSeen").cast(pl.Float64).alias("fs"),
            pl.col("lastSeen").cast(pl.Float64).alias("ls"),
            pl.col("firstSeen").is_null().alias("no_dep"),
        )
        .sort("icao24", "fs")
        .with_row_index("leg")
    )
    msgs = endpoint_states(L, globs, temp_dir)

    ap = pl.read_csv(ourairports, infer_schema_length=0).select(
        "ident",
        "type",
        pl.col("latitude_deg").cast(float).alias("lat"),
        pl.col("longitude_deg").cast(float).alias("lon"),
        (pl.col("elevation_ft").cast(float).fill_null(0) * 0.3048).alias("elev"),
    )
    near_fw = Nearest(ap.filter(pl.col("type").is_in(FIXED_WING)))
    near_all = Nearest(ap.filter(pl.col("type").is_in(FIXED_WING + ["heliport", "seaplane_base"])))
    pos = dict(zip(ap["ident"].to_list(), zip(ap["lat"].to_list(), ap["lon"].to_list(), ap["elev"].to_list())))
    heli = (
        pl.read_csv(acdb, infer_schema_length=0, columns=["icao24", "icaoaircrafttype"])
        .unique("icao24")
        .select("icao24", pl.col("icaoaircrafttype").fill_null("").str.starts_with("H").alias("heli"))
    )
    L = L.join(heli, on="icao24", how="left").with_columns(pl.col("heli").fill_null(False))

    # end positions
    m = msgs.sort("lpu")
    for e, agg in (("d", m.group_by("leg").first()), ("a", m.group_by("leg").last())):
        L = L.join(
            agg.select(
                "leg",
                pl.col("lat").alias(f"{e}_lat"),
                pl.col("lon").alias(f"{e}_lon"),
                pl.col("alt_m").alias(f"{e}_alt"),
                pl.col("gnd").alias(f"{e}_gnd"),
            ),
            on="leg",
            how="left",
        )
    # observed and helicopter answers
    for e in ("d", "a"):
        has = L[f"{e}_lat"].is_not_null().to_numpy()
        lat, lon = L[f"{e}_lat"].fill_null(0).to_numpy(), L[f"{e}_lon"].fill_null(0).to_numpy()
        hl = L["heli"].to_numpy()
        dfw, ifw = near_fw(lat, lon)
        dal, ial = near_all(lat, lon)
        dist = np.where(hl, dal, dfw)
        ident = np.where(hl, near_all.ident[ial], near_fw.ident[ifw])
        agl = L[f"{e}_alt"].fill_null(1e9).to_numpy() - np.where(hl, near_all.elev[ial], near_fw.elev[ifw])
        obs = has & (dist <= OBS_KM) & ((agl < OBS_AGL_M) | L[f"{e}_gnd"].fill_null(False).to_numpy())
        hk = hl & has & (dal <= HELI_KM)
        L = L.with_columns(
            pl.Series(f"{e}_obs", obs),
            pl.Series(f"{e}_obs_ap", [str(x) if o else None for x, o in zip(ident, obs)], pl.String),
            pl.Series(f"{e}_heli_ap", [str(x) if o else None for x, o in zip(near_all.ident[ial], hk)], pl.String),
        )

    # network on every end (trajectories() numbers flights by row position, so keep row == leg)
    L = L.sort("leg")
    fl = L.select(
        "leg",
        pl.col("icao24").alias("icao"),
        pl.from_epoch("fs", time_unit="s").cast(pl.Datetime("ms")).alias("takeoff_time"),
        pl.from_epoch("ls", time_unit="s").cast(pl.Datetime("ms")).alias("landing_time"),
    )
    mm = msgs.select(
        pl.col("icao24").alias("icao"),
        pl.from_epoch("lpu", time_unit="s").cast(pl.Datetime("ms")).alias("time"),
        "lat",
        "lon",
        (pl.col("alt_m") * 3.28084).alias("baro_altitude_ft"),
        (pl.col("vel") * 1.94384).alias("ground_speed_kt"),
        pl.col("hdg").alias("track_deg"),
        (pl.col("vr") * 196.850394).alias("baro_rate_fpm"),
        pl.col("gnd").alias("on_ground"),
    )
    pr = network(fl, mm, ourairports, model_path, temp_dir or tempfile.mkdtemp(), n_workers)
    for e, end in (("d", "takeoff"), ("a", "landing")):
        L = L.join(
            pr.filter(pl.col("endpoint") == end).select(
                pl.col("row").alias("leg"), pl.col("nn").alias(f"{e}_nn"), pl.col("conf").alias(f"{e}_conf")
            ),
            on="leg",
            how="left",
        )

    # rule per end
    for e in ("d", "a"):
        cruise = (
            ~pl.col(f"{e}_obs")
            & pl.col(f"{e}_heli_ap").is_null()
            & pl.col(f"{e}_nn").is_not_null()
            & (pl.col(f"{e}_alt").fill_null(0) > CRUISE_M)
        )
        src = (
            pl.when(pl.col(f"{e}_obs"))
            .then(pl.lit("observed"))
            .when(pl.col(f"{e}_heli_ap").is_not_null())
            .then(pl.lit("inferred"))
            .when(cruise)
            .then(pl.lit("cruise"))
            .when(pl.col(f"{e}_nn").is_not_null())
            .then(pl.lit("inferred"))
            .otherwise(pl.lit("none"))
        )
        if e == "d":
            src = pl.when(pl.col("no_dep")).then(pl.lit("none")).otherwise(src)
        L = L.with_columns(src.alias(f"{e}_src"))
        L = L.with_columns(
            pl.when(pl.col(f"{e}_src") == "observed")
            .then(pl.col(f"{e}_obs_ap"))
            .when((pl.col(f"{e}_src") == "inferred") & pl.col(f"{e}_heli_ap").is_not_null())
            .then(pl.col(f"{e}_heli_ap"))
            .when(pl.col(f"{e}_src") == "inferred")
            .then(pl.col(f"{e}_nn"))
            .alias(f"{e}_ap"),
            pl.when(pl.col(f"{e}_src") == "observed")
            .then(1.0)
            .when(pl.col(f"{e}_src") == "inferred")
            .then(pl.col(f"{e}_conf"))
            .alias(f"{e}_c"),
        )

    # live run only: flight route where ADS-B gives no usable answer
    if routes is not None:
        rt = (
            pl.read_parquet(routes)
            .filter(pl.col("plausible") == 1)
            .select("callsign", pl.col("airport_codes").str.split("-").alias("route"))
            .unique("callsign", keep="first")
        )
        L = L.join(rt, on="callsign", how="left").sort("leg")
        weak = lambda s, c: s in ("inferred", "none", "cruise") and (c is None or c < ROUTE_CONF)
        rd, ra = [], []
        for route, sd, sa, cd, ca, dla, dlo, ala, alo, nd in L.select(
            "route", "d_src", "a_src", "d_c", "a_c", "d_lat", "d_lon", "a_lat", "a_lon", "no_dep"
        ).iter_rows():
            x = y = None
            if route and len(route) >= 2 and dla is not None and ala is not None:
                pairs = [(route[i], route[i + 1]) for i in range(len(route) - 1) if route[i] in pos and route[i + 1] in pos]
                if pairs:
                    p, q = min(pairs, key=lambda r: float(hav_km(dla, dlo, *pos[r[0]][:2]) + hav_km(ala, alo, *pos[r[1]][:2])))
                    x = p if not nd and weak(sd, cd) and hav_km(dla, dlo, *pos[p][:2]) <= ROUTE_KM else None
                    y = q if weak(sa, ca) and hav_km(ala, alo, *pos[q][:2]) <= ROUTE_KM else None
            rd.append(x)
            ra.append(y)
        L = L.with_columns(pl.Series("d_rt", rd, pl.String), pl.Series("a_rt", ra, pl.String))
        for e in ("d", "a"):
            hit = pl.col(f"{e}_rt").is_not_null()
            L = L.with_columns(
                pl.when(hit).then(pl.col(f"{e}_rt")).otherwise(pl.col(f"{e}_ap")).alias(f"{e}_ap"),
                pl.when(hit).then(pl.lit("route")).otherwise(pl.col(f"{e}_src")).alias(f"{e}_src"),
                pl.when(hit).then(None).otherwise(pl.col(f"{e}_c")).alias(f"{e}_c"),
            )

    # distance from the end position to the chosen airport (flights_data4 meaning, metres)
    for e in ("d", "a"):
        aps = L[f"{e}_ap"].to_list()
        la, lo, al = L[f"{e}_lat"].to_list(), L[f"{e}_lon"].to_list(), L[f"{e}_alt"].to_list()
        h = [int(hav_km(y, x, *pos[c][:2]) * 1000) if c in pos and y is not None else None for c, y, x in zip(aps, la, lo)]
        v = [int(abs(z - pos[c][2])) if c in pos and z is not None and z == z else None for c, z in zip(aps, al)]
        L = L.with_columns(pl.Series(f"{e}_h", h, pl.Int32), pl.Series(f"{e}_v", v, pl.Int32))

    return L.select(
        "icao24",
        "firstSeen",
        "lastSeen",
        pl.col("d_ap").alias("estDepartureAirport"),
        pl.col("a_ap").alias("estArrivalAirport"),
        pl.col("d_h").alias("estDepartureAirportHorizDistance"),
        pl.col("d_v").alias("estDepartureAirportVertDistance"),
        pl.col("a_h").alias("estArrivalAirportHorizDistance"),
        pl.col("a_v").alias("estArrivalAirportVertDistance"),
        pl.col("d_src").alias("departureSource"),
        pl.col("a_src").alias("arrivalSource"),
        pl.col("d_c").alias("departureConfidence"),
        pl.col("a_c").alias("arrivalConfidence"),
    )
