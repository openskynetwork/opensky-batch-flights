"""PlaneQuery airport ranking network (vendored) and the batch inference around it."""

from dataclasses import dataclass

import numpy as np
import polars as pl
import torch
from sklearn.neighbors import BallTree

from .features import pack, trajectories  # noqa: F401
from .model import load_model  # noqa: F401

R_KM = 6371.0088


@dataclass(frozen=True)
class Airport:
    id: int
    ident: str
    lat: float
    lon: float
    elevation_ft: int | None


@dataclass(frozen=True)
class Match:
    id: int
    ident: str
    distance_km: float


class Matcher:
    """The airport-catalogue interface features.trajectories() expects."""

    def __init__(self, airports):
        self.a = airports
        self.tree = BallTree(np.radians([(x.lat, x.lon) for x in airports]), metric="haversine")

    def nearest(self, lat, lon):
        d, i = self.tree.query(np.radians([(lat, lon)]), k=1)
        x = self.a[int(i[0][0])]
        return Match(x.id, x.ident, float(d[0][0] * R_KM))

    def airports_within_radius(self, lat, lon, radius_km=15.0):
        i, d = self.tree.query_radius(np.radians([(lat, lon)]), r=radius_km / R_KM, return_distance=True, sort_results=True)
        return tuple((self.a[int(k)], float(v * R_KM)) for k, v in zip(i[0], d[0]))


class Catalog:
    """Fixed-wing airports of OurAirports airports.csv (the network's candidate set)."""

    def __init__(self, csv):
        ap = pl.read_csv(csv, infer_schema_length=0).filter(pl.col("type").is_in(["small_airport", "medium_airport", "large_airport"]))
        self.matcher = Matcher(
            [
                Airport(int(r[0]), r[1], float(r[2]), float(r[3]), int(float(r[4])) if r[4] else None)
                for r in ap.select("id", "ident", "latitude_deg", "longitude_deg", "elevation_ft").iter_rows()
            ]
        )


def predict(endpoints, model, batch_size=256):
    """Top airport and its softmax probability per endpoint (CPU). Rows: row, endpoint, nn, conf."""
    out, buf = [], []

    def flush():
        x, mask = pack(buf)
        with torch.inference_mode():
            scores = model(torch.from_numpy(x), torch.from_numpy(mask)).numpy()
        for e, logits in zip(buf, scores):
            row = {"row": e.row, "endpoint": e.endpoint, "nn": None, "conf": 0.0}
            if e.candidate_ids:
                lg = logits[: len(e.candidate_ids)]
                p = np.exp(lg - lg.max())
                p /= p.sum()
                k = int(p.argmax())
                row.update(nn=e.candidate_idents[k], conf=float(p[k]))
            out.append(row)
        buf.clear()

    for e in endpoints:
        buf.append(e)
        if len(buf) >= batch_size:
            flush()
    if buf:
        flush()
    return pl.DataFrame(out, schema={"row": pl.Int64, "endpoint": pl.String, "nn": pl.String, "conf": pl.Float64})
