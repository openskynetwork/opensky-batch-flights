"""Flight legs for one day: an exact port of opensky-lambda Flights.scala (d501babc) plus the low-altitude gap split.

Production behaviour is kept on purpose, including its quirks (marked QUIRK). With lowgap=None the legs are identical to
flights_data4 (checked on 2026-07-01, 2026-08-04 and 2026-11-07). Airports are not assigned here; see airports.py.

Input: the 32 icao24 buckets written by prep.py for day D (and for the carried-over aircraft of D-1).
Output per bucket: icao24, firstSeen, lastSeen, callsign, serials, track (flights_data4 types). Flights with
lastSeen null have not landed yet; the job keeps those that started on day D as the carry-over list.
"""

import numba as nb
import numpy as np
import polars as pl
from sklearn.neighbors import BallTree

# Low-altitude gap split: a gap of min_s..600 s where the aircraft was below agl_m above the same airport (nearest
# airport within km) before and after the gap is a landing and a takeoff.. Tuned on 2026-07-01.
LOWGAP = {"min_s": 240.0, "agl_m": 300.0, "km": 5.0}
MIN_DURATION_S = 600.0  # production: flights of 10 min or less are dropped
COLS = ["icao24", "time", "lpu", "lat", "lon", "alt", "heading", "onGround", "callsign", "serials"]


R_EARTH = 6371000.0  # libadsb Position.haversine


# ---------------------------------------------------------------- kernels ---


@nb.njit(cache=True, error_model="numpy")
def hav(lat0, lon0, lat1, lon1):
    lat0r = np.radians(lat0)
    lat1r = np.radians(lat1)
    a = np.sin((lat1r - lat0r) / 2.0) ** 2
    b = np.cos(lat0r) * np.cos(lat1r) * np.sin((np.radians(lon1) - np.radians(lon0)) / 2.0) ** 2
    return R_EARTH * 2 * np.arcsin(np.sqrt(a + b))


@nb.njit(cache=True)
def _med7(a, s):
    w = a[s : s + 7].copy()
    w.sort()
    return w[3]


@nb.njit(cache=True, error_model="numpy")
def median_filter(starts, lpu, lat, lon, alt):
    """Centred running median, window 7. Only indices 3..m-7 of each group can
    survive (loop runs i < m-3, compares element i-3 once i > 5).
    iat / v are relative to the previous *kept* state; the first kept state is
    compared with lastValid = (t=0, 0/0)  -> QUIRK: huge iat, near-zero v."""
    n = lpu.shape[0]
    keep = np.zeros(n, np.bool_)
    iat = np.zeros(n)
    v = np.zeros(n)
    for g in range(starts.shape[0] - 1):
        s = starts[g]
        m = starts[g + 1] - s
        lt = 0.0
        lla = 0.0
        llo = 0.0
        for j in range(3, m - 6):
            k = s + j
            if abs(_med7(alt, k - 3) - alt[k]) < 50.0 and abs(_med7(lat, k - 3) - lat[k]) < 0.5 and abs(_med7(lon, k - 3) - lon[k]) < 0.5:
                keep[k] = True
                d = lpu[k] - lt
                iat[k] = d
                v[k] = hav(lat[k], lon[k], lla, llo) / d
                lt = lpu[k]
                lla = lat[k]
                llo = lon[k]
    return keep, iat, v


@nb.njit(cache=True, error_model="numpy")
def iat_v(starts, lpu, lat, lon):
    """iat / v relative to the previous row of the (filtered) sequence; first row against
    lastValid = (t=0, 0/0), exactly as in median_filter. Used when ADS-C rows are merged in."""
    n = lpu.shape[0]
    iat = np.zeros(n)
    v = np.zeros(n)
    for g in range(starts.shape[0] - 1):
        lt = 0.0
        lla = 0.0
        llo = 0.0
        for k in range(starts[g], starts[g + 1]):
            d = lpu[k] - lt
            iat[k] = d
            v[k] = hav(lat[k], lon[k], lla, llo) / d
            lt = lpu[k]
            lla = lat[k]
            llo = lon[k]
    return iat, v


@nb.njit(cache=True)
def tau_per_group(starts, v):
    """commons-math Percentile(50), LEGACY estimation, NaNs removed."""
    out = np.full(starts.shape[0] - 1, np.nan)
    for g in range(starts.shape[0] - 1):
        x = v[starts[g] : starts[g + 1]]
        x = x[~np.isnan(x)]
        n = x.shape[0]
        if n == 0:
            continue
        x = np.sort(x)
        pos = 0.5 * (n + 1)
        if pos < 1:
            out[g] = x[0]
        elif pos >= n:
            out[g] = x[n - 1]
        else:
            fp = int(np.floor(pos))
            d = pos - fp
            lo = x[fp - 1]
            hi = x[fp]
            out[g] = lo + d * (hi - lo)
    return out / 4.0


@nb.njit(cache=True)
def flag_arrivals(starts, dep, lpu, alt, day_end):
    """Reverse pass: arrival if the next-later state is a departure, or if it is
    the latest state, > 600 s before day end and below 2500 m."""
    arr = np.zeros(dep.shape[0], np.bool_)
    for g in range(starts.shape[0] - 1):
        s = starts[g]
        e = starts[g + 1]
        if e == s:
            continue
        last = e - 1
        if day_end - lpu[last] > 600 and alt[last] < 2500:
            arr[last] = True
        for i in range(s, e - 1):
            if dep[i + 1]:
                arr[i] = True
    return arr


@nb.njit(cache=True)
def assemble(starts, dep, arr, has_ap):
    """Reverse-time assembly (Flights.scala 352-454). Returns one record per
    stored Flight object: group, dep_row, arr_row (row giving lastSeen),
    arr_ap_row (row whose airport fields stuck), cs_lo, cs_hi (rows counted for
    callsign/serials), trk_lo, trk_hi (rows fed to the TrackStreamer)."""
    cap = starts.shape[0] * 4 + 16
    out = np.full((cap, 8), -1, np.int64)
    nf = 0
    for g in range(starts.shape[0] - 1):
        s = starts[g]
        e = starts[g + 1]
        if e == s:
            continue
        arr_row = -1
        arr_ap = -1
        cs_hi = e - 1
        trk_hi = e - 1
        for t in range(e - 1, s - 1, -1):
            if arr[t]:
                # QUIRK: airport fields only overwritten when defined, so in an
                # arrival chain lastSeen and the airport can come from different states
                arr_row = t
                if has_ap[t]:
                    arr_ap = t
                cs_hi = t
                trk_hi = t - 1
            elif dep[t]:
                if nf + 1 >= out.shape[0]:
                    out2 = np.full((out.shape[0] * 2, 8), -1, np.int64)
                    out2[: out.shape[0]] = out
                    out = out2
                out[nf, 0] = g
                out[nf, 1] = t
                out[nf, 2] = arr_row
                out[nf, 3] = arr_ap
                out[nf, 4] = t
                out[nf, 5] = cs_hi
                out[nf, 6] = t
                out[nf, 7] = trk_hi
                nf += 1
                arr_row = -1
                arr_ap = -1
                cs_hi = t - 1
                trk_hi = t - 1
        if nf + 1 >= out.shape[0]:
            out2 = np.full((out.shape[0] * 2, 8), -1, np.int64)
            out2[: out.shape[0]] = out
            out = out2
        out[nf, 0] = g
        out[nf, 1] = -1
        out[nf, 2] = arr_row
        out[nf, 3] = arr_ap
        out[nf, 4] = s
        out[nf, 5] = cs_hi
        out[nf, 6] = s
        out[nf, 7] = trk_hi
        nf += 1
    return out[:nf]


@nb.njit(cache=True, error_model="numpy")
def _bearing(lat0, lon0, lat1, lon1):
    lat0r = np.radians(lat0)
    lat1r = np.radians(lat1)
    dlon = np.radians(lon1) - np.radians(lon0)
    y = np.sin(dlon) * np.cos(lat1r)
    x = np.cos(lat0r) * np.sin(lat1r) - np.sin(lat0r) * np.cos(lat1r) * np.cos(dlon)
    a = np.degrees(np.arctan2(y, x)) + 360.0
    return ((a % 360.0) + 360.0) % 360.0


MAX_TRACK_LENGTH = 2400


@nb.njit(cache=True, error_model="numpy")
def tracks(lo, hi, lpu, lat, lon, altf, hdg):
    """TrackStreamer.update(sv, split=false, ignoreOld=false) fed newest -> oldest
    (QUIRK: reverse time, so the 15-min rule never fires and the 2400 cap evicts the
    points nearest the arrival). Returns concatenated row indices of each path and offsets."""
    total = 0
    for f in range(lo.shape[0]):
        if hi[f] >= lo[f]:
            total += hi[f] - lo[f] + 1
    rows_out = np.empty(total, np.int64)
    offs = np.zeros(lo.shape[0] + 1, np.int64)
    n_out = 0
    buf = np.empty(max(total, 1), np.int64)  # path as ring: buf[h:t]
    ang = np.empty(max(total, 1))
    for f in range(lo.shape[0]):
        h = 0
        t = 0
        for r in range(hi[f], lo[f] - 1, -1):
            if t - h == 0:
                buf[t] = r
                ang[t] = np.nan
                t += 1
                continue
            last = buf[t - 1]
            a_cur = _bearing(lat[r], lon[r], lat[last], lon[last])
            if t - h < 2:
                buf[t] = r
                ang[t] = a_cur
                t += 1
                continue
            sl = buf[t - 2]
            add = False
            if (
                (not np.isnan(hdg[r]))
                and (not np.isnan(hdg[sl]))
                and hav(lat[r], lon[r], lat[sl], lon[sl]) > 0
                and abs(hdg[sl] - hdg[r]) > 2.5
            ):
                add = True
            elif (
                (np.isnan(hdg[r]) or np.isnan(hdg[sl]))
                and hav(lat[r], lon[r], lat[last], lon[last]) > 0
                and (np.isnan(ang[t - 2]) or abs(ang[t - 2] - a_cur) > 2.5)
            ):
                add = True
            elif abs(altf[last] - altf[r]) > 0:
                add = True
            elif lpu[r] - lpu[last] >= 900 or lpu[r] - lpu[sl] >= 900:
                add = True
            if add:
                if t - h > MAX_TRACK_LENGTH - 1:
                    h += 1
                buf[t] = r
                ang[t] = a_cur
                t += 1
            else:  # updateLast: replace last (path has >= 2 here)
                buf[t - 1] = r
                ang[t - 1] = a_cur
        for k in range(h, t):
            rows_out[n_out] = buf[k]
            n_out += 1
        offs[f + 1] = n_out
    return rows_out[:n_out], offs


@nb.njit(cache=True)
def fill_ranges(n, lo, hi, val):
    out = np.full(n, -1, np.int64)
    for i in range(lo.shape[0]):
        for r in range(lo[i], hi[i] + 1):
            out[r] = val[i]
    return out


# ---------------------------------------------------------------- driver ----


class GroundIndex:
    """Nearest open airport, heliport or seaplane base (OurAirports) and its elevation, for the gap split."""

    def __init__(self, ourairports_csv):
        ap = pl.read_csv(ourairports_csv, infer_schema_length=0).filter(
            pl.col("type").is_in(["small_airport", "medium_airport", "large_airport", "heliport", "seaplane_base"])
        )
        self.elev = ap["elevation_ft"].cast(float).fill_null(0).to_numpy() * 0.3048
        self.tree = BallTree(
            np.radians(np.c_[ap["latitude_deg"].cast(float).to_numpy(), ap["longitude_deg"].cast(float).to_numpy()]), metric="haversine"
        )

    def nearest(self, lat, lon):
        d, i = self.tree.query(np.radians(np.c_[lat, lon]), k=1)
        return d[:, 0] * 6371.0088, self.elev[i[:, 0]], i[:, 0]


def load_bucket(sv_dir, b, prev_dir=None, prev_dep=None):
    """States of bucket b for day D, plus the carried-over aircraft's states of D-1 from their departure on."""
    df = pl.read_parquet(f"{sv_dir}/b={b}/*.parquet", columns=COLS)
    if prev_dir is not None and prev_dep is not None and prev_dep.height:
        try:
            old = pl.read_parquet(f"{prev_dir}/b={b}/*.parquet", columns=COLS)
        except FileNotFoundError:
            old = None
        if old is not None:
            old = old.join(prev_dep, on="icao24", how="inner").filter(pl.col("lpu") >= pl.col("dep")).drop("dep")
            df = pl.concat([df, old])
    return df


def run_bucket(df, day_end, gidx=None, lowgap=LOWGAP, min_dur=MIN_DURATION_S):
    """Flights of one bucket: icao24, firstSeen, lastSeen, callsign, serials, track."""
    # sparse filter: (icao24, floor(lpu/30)) buckets with < 4 states are dropped
    df = (
        df.with_columns((pl.col("lpu") / 30).floor().alias("_b"))
        .filter(pl.len().over("icao24", "_b") >= 4)
        .drop("_b")
        .sort("icao24", "lpu")
    )
    if df.height == 0:
        return None
    icao = df["icao24"].to_numpy()
    lpu = df["lpu"].to_numpy()
    lat = df["lat"].to_numpy()
    lon = df["lon"].to_numpy()
    alt = df["alt"].to_numpy()
    brk = np.flatnonzero(icao[1:] != icao[:-1]) + 1
    starts = np.r_[0, brk, len(icao)].astype(np.int64)
    keep, _, _ = median_filter(starts, lpu, lat, lon, alt)
    df = df.filter(pl.Series(keep))
    if df.height == 0:
        return None
    icao = df["icao24"].to_numpy()
    lpu = df["lpu"].to_numpy()
    lat = df["lat"].to_numpy()
    lon = df["lon"].to_numpy()
    alt = df["alt"].to_numpy()
    brk = np.flatnonzero(icao[1:] != icao[:-1]) + 1
    starts = np.r_[0, brk, len(icao)].astype(np.int64)
    iat, v = iat_v(starts, lpu, lat, lon)
    gid = np.repeat(np.arange(len(starts) - 1), np.diff(starts))

    tau = tau_per_group(starts, v)
    dep = (iat > 600) & (v < tau[gid])
    if lowgap is not None:
        cand = np.flatnonzero((iat >= lowgap["min_s"]) & (iat <= 600) & (np.r_[0, np.diff(gid)] == 0))
        if len(cand):
            assert gidx is not None, "gidx is required when lowgap is set"
            prv = cand - 1
            both = np.r_[prv, cand]
            d_km, elev, aidx = gidx.nearest(lat[both], lon[both])
            m = len(cand)
            ok = (
                (d_km[:m] < lowgap["km"])
                & (d_km[m:] < lowgap["km"])
                & (aidx[:m] == aidx[m:])
                & (alt[prv] - elev[:m] < lowgap["agl_m"])
                & (alt[cand] - elev[m:] < lowgap["agl_m"])
            )
            dep[cand[ok]] = True
    arr = flag_arrivals(starts, dep, lpu, alt, float(day_end))

    rec = assemble(starts, dep, arr, np.zeros(len(lpu), np.bool_))  # no airports here: has_ap all False
    g, dep_row, arr_row, _, cs_lo, cs_hi = (rec[:, k] for k in range(6))
    fid = np.arange(len(rec))
    first_seen = np.where(dep_row >= 0, np.floor(lpu[np.maximum(dep_row, 0)]), np.nan)
    last_seen = np.where(arr_row >= 0, np.floor(lpu[np.maximum(arr_row, 0)]), np.nan)
    has_any = (dep_row >= 0) | (arr_row >= 0)
    incomplete = (dep_row < 0) | (arr_row < 0)
    keep_f = has_any & (incomplete | (last_seen - first_seen > min_dur))

    # callsign (most frequent non-null; ties: alphabetically first) and serials over the flight's states
    row_f = fill_ranges(len(lpu), cs_lo[keep_f], cs_hi[keep_f], fid[keep_f])
    rows = df.select("callsign", "serials").with_columns(pl.Series("fid", row_f)).filter(pl.col("fid") >= 0)
    cs = (
        rows.filter(pl.col("callsign").is_not_null())
        .group_by("fid", "callsign")
        .len()
        .sort(["fid", "len", "callsign"], descending=[False, True, False])
        .group_by("fid", maintain_order=True)
        .agg(pl.col("callsign").first())
    )
    ser = rows.select("fid", "serials").explode("serials").drop_nulls().group_by("fid").agg(pl.col("serials").unique().sort())

    # tracks (TrackStreamer, newest point first)
    altf = np.floor(alt / 304.8) * 304.8
    hd = df["heading"].cast(pl.Float32).cast(pl.Float64).fill_null(np.nan).to_numpy()
    trows, toffs = tracks(rec[keep_f, 6], rec[keep_f, 7], lpu, lat, lon, altf, hd)
    tfid = np.repeat(fid[keep_f], np.diff(toffs))
    trk = (
        df[trows]
        .select(
            pl.col("lpu").floor().cast(pl.Int32).alias("time"),
            pl.col("lat").alias("latitude"),
            pl.col("lon").alias("longitude"),
            pl.Series("altitude", altf[trows]),
            pl.col("heading").cast(pl.Float32),
            pl.col("onGround"),
        )
        .with_columns(pl.Series("fid", tfid))
        .group_by("fid", maintain_order=True)
        .agg(pl.struct("time", "latitude", "longitude", "altitude", "heading", "onGround").alias("track"))
    )

    fl = pl.DataFrame(
        {
            "fid": fid[keep_f],
            "icao24": icao[starts[g[keep_f]]],
            "firstSeen": pl.Series(first_seen[keep_f]).cast(pl.Int32, strict=False),
            "lastSeen": pl.Series(last_seen[keep_f]).cast(pl.Int32, strict=False),
        },
        strict=False,
    )
    return fl.join(cs, on="fid", how="left").join(ser, on="fid", how="left").join(trk, on="fid", how="left").sort("fid").drop("fid")
