"""Acceptance test for a trip-level CSV (e.g. one day exported from BigQuery).  Does it contain the SAME trips as the official files?

    python scripts/check_trip_csv.py path/to/trips.csv
It prints: detected columns, null / zero / out-of-NYC coordinates, the cleaning report, and for every pick-up DATE in the file
the row count next to the official count from results/profile_yellow_tripdata_2016-0{4,5,6}.json (made by scripts/profile_tlc.py).
An EXACT match for a full day means the file is the same population of trips as the official release.
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from semidec.data.trips import detect_columns, clean_trips, NYC_LAT, NYC_LON

ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--profiles", default="results/profile_yellow_tripdata_2016-0*.json")
ap.add_argument("--max-duration", type=float, default=180.0)
a = ap.parse_args()

df = pd.read_csv(a.csv, low_memory=False)
print("rows:", len(df), "| columns:", list(df.columns))
cols = detect_columns(df.columns)
print("detected:", cols)
rep = {"rows": int(len(df)), "columns": cols}
num = lambda c: pd.to_numeric(df[cols[c]], errors="coerce")
rep["null_counts"] = {k: int(df[v].isna().sum()) for k, v in cols.items()}
for side in ("pickup", "dropoff"):
    lon, lat = num(f"{side}_lon"), num(f"{side}_lat")
    rep[f"{side}_zero_share"] = float(((lon == 0) | (lat == 0)).mean())
    rep[f"{side}_outside_nyc_box_share"] = float((~(lat.between(*NYC_LAT) & lon.between(*NYC_LON))).mean())
print("nulls:", rep["null_counts"]); print({k: round(v, 4) for k, v in rep.items() if k.endswith("share")})

clean, crep = clean_trips(df, cols, a.max_duration)
rep["cleaning"] = crep; print("cleaning:", crep)
dur = (clean.dropoff_time - clean.pickup_time).dt.total_seconds() / 60
rep["clean_stats"] = dict(duration_min_median=float(dur.median()), distance_median=float(clean.distance.median()),
                          zero_distance_share=float((clean.distance == 0).mean()))
print("clean stats:", rep["clean_stats"])

official = {}
for f in sorted(glob.glob(a.profiles)):
    official.update(json.load(open(f)).get("rows_per_day", {}))
days = pd.to_datetime(df[cols["pickup_time"]], errors="coerce").dt.strftime("%Y-%m-%d").value_counts().sort_index()
rep["per_day"] = {}
print(f"\n{'date':12s} {'csv rows':>10s} {'official':>10s} {'diff':>8s}  status")
for d, n in days.items():
    o = official.get(d)
    st = "no official count (profile json missing?)" if o is None else ("EXACT" if o == n else "partial/different")
    rep["per_day"][d] = dict(csv=int(n), official=o, status=st)
    print(f"{d:12s} {n:10d} {str(o):>10s} {'' if o is None else o - n:>8}  {st}")
os.makedirs("results", exist_ok=True)
json.dump(rep, open("results/trip_csv_check.json", "w"), indent=1, default=float)
print("\nwrote results/trip_csv_check.json")
