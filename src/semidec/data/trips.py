"""Trip-level data (Track C): one row per taxi trip with times and coordinates (the 7 fields the paper lists).

Nothing is dropped silently: `clean_trips` returns a report with the number of rows removed by every rule.
"""
from __future__ import annotations
import re
import numpy as np
import pandas as pd

NYC_LAT, NYC_LON = (40.4, 41.0), (-74.3, -73.6)


def detect_columns(columns) -> dict:
    """Map our canonical names to the file's column names (BigQuery / TLC / Kaggle spellings)."""
    norm = {c: re.sub(r"[^a-z0-9]", "_", str(c).lower()) for c in columns}

    def find(a, b):
        for c, n in norm.items():
            if a in n and b in n:
                return c
        return None

    def find_time(a):
        for c, n in norm.items():
            if a in n and ("time" in n or "date" in n) and "lat" not in n and "lon" not in n:
                return c
        return None
    out = dict(pickup_time=find_time("pick"), dropoff_time=find_time("drop"),
               pickup_lon=find("pick", "lon"), pickup_lat=find("pick", "lat"),
               dropoff_lon=find("drop", "lon"), dropoff_lat=find("drop", "lat"),
               distance=next((c for c, n in norm.items() if "distance" in n), None))
    missing = [k for k, v in out.items() if v is None]
    if missing:
        raise ValueError(f"cannot find columns {missing} in {list(columns)}")
    return out


def clean_trips(df: pd.DataFrame, cols: dict, max_duration_min: float = 180.0):
    """-> (clean DataFrame with canonical columns, report).  Rules, applied in this order (A-36):
    bad time, coordinates missing/zero/outside the NYC box, drop-off not after pick-up, duration > max_duration_min."""
    d = pd.DataFrame({
        "pickup_time": pd.to_datetime(df[cols["pickup_time"]], errors="coerce"),
        "dropoff_time": pd.to_datetime(df[cols["dropoff_time"]], errors="coerce"),
        "plon": pd.to_numeric(df[cols["pickup_lon"]], errors="coerce"), "plat": pd.to_numeric(df[cols["pickup_lat"]], errors="coerce"),
        "dlon": pd.to_numeric(df[cols["dropoff_lon"]], errors="coerce"), "dlat": pd.to_numeric(df[cols["dropoff_lat"]], errors="coerce"),
        "distance": pd.to_numeric(df[cols["distance"]], errors="coerce")})
    rep = {"rows_in": int(len(d))}

    def apply(name, keep):
        nonlocal d
        rep[name] = int((~keep).sum())
        d = d[keep]
    apply("removed_bad_time", d.pickup_time.notna() & d.dropoff_time.notna())
    inside = (d.plat.between(*NYC_LAT) & d.dlat.between(*NYC_LAT) & d.plon.between(*NYC_LON) & d.dlon.between(*NYC_LON))
    apply("removed_bad_coordinates", inside)
    dur = (d.dropoff_time - d.pickup_time).dt.total_seconds() / 60.0
    apply("removed_dropoff_not_after_pickup", dur > 0)
    dur = (d.dropoff_time - d.pickup_time).dt.total_seconds() / 60.0
    apply("removed_too_long", dur <= max_duration_min)
    rep["rows_out"] = int(len(d))
    assert rep["rows_in"] - sum(v for k, v in rep.items() if k.startswith("removed")) == rep["rows_out"]
    return d.reset_index(drop=True), rep


def to_km(lat, lon, lat0: float, lon0: float):
    """Local flat frame in km about (lat0, lon0) using the exact length of a degree at lat0 (WGS-84 series)."""
    phi = np.radians(lat0)
    m_lat = 111132.954 - 559.822 * np.cos(2 * phi) + 1.175 * np.cos(4 * phi)
    m_lon = 111412.84 * np.cos(phi) - 93.5 * np.cos(3 * phi) + 0.118 * np.cos(5 * phi)
    return (np.asarray(lon, float) - lon0) * m_lon / 1000.0, (np.asarray(lat, float) - lat0) * m_lat / 1000.0


def select_slot(d: pd.DataFrame, start, minutes: int = 30) -> pd.DataFrame:
    start = pd.Timestamp(start)
    return d[(d.pickup_time >= start) & (d.pickup_time < start + pd.Timedelta(minutes=minutes))].reset_index(drop=True)


def busiest_slot(d: pd.DataFrame, minutes: int = 30):
    """Start of the 30-min slot (aligned to :00/:30) with most pick-ups."""
    s = d.pickup_time.dt.floor(f"{minutes}min").value_counts()
    return s.idxmax(), int(s.max())
