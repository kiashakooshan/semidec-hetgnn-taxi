"""Naive forecasters on the REAL test period: persistence, same-time-yesterday, train-only time-of-day profile.

    python scripts/naive_baselines.py
Targets: pick-ups and drop-offs of every station for the next Q=12 steps (30 min each), for every test sample
(split as in docs/ASSUMPTIONS.md A-16/A-28).  Metrics are on raw counts: RMSE, MAE, MAPE in percent (zero targets masked).
These are NOT the paper's baselines; they are the floor any trained model has to beat.
"""
import argparse, json, os, sys
import h5py
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from semidec.data.stations import split_bounds, sample_starts
from semidec.baselines.naive import persistence, seasonal_naive, slot_profile, profile_forecast, evaluate

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/raw/taxi_data.h5")
ap.add_argument("--P", type=int, default=12); ap.add_argument("--Q", type=int, default=12)
ap.add_argument("--val-steps", type=int, default=672); ap.add_argument("--test-steps", type=int, default=672)
a = ap.parse_args()
with h5py.File(a.data, "r") as hf:
    pick, drop = hf["taxi_pick"][:].astype(float), hf["taxi_drop"][:].astype(float)
T = pick.shape[0]
b = split_bounds(T, a.val_steps, a.test_steps)
starts = sample_starts(b["test"], a.P, a.Q)
prof = {id(pick): slot_profile(pick, b["train"]), id(drop): slot_profile(drop, b["train"])}
methods = {"persistence (repeat last step)": lambda s, t: persistence(s, t, a.Q),
           "same time yesterday": lambda s, t: seasonal_naive(s, t, a.Q),
           "train time-of-day profile": lambda s, t: profile_forecast(prof[id(s)], t, a.Q)}
res = {}
print(f"test samples: {len(starts)}  | stations: {pick.shape[1]} | targets per sample: {a.Q} steps x 2 channels")
print(f"{'method':34s} {'RMSE':>8s} {'MAE':>8s} {'MAPE %':>8s} {'MAPE cov':>9s}")
for name, fn in methods.items():
    r = evaluate(pick, drop, starts, a.Q, fn); res[name] = r
    print(f"{name:34s} {r['rmse']:8.3f} {r['mae']:8.3f} {r['mape_percent']:8.2f} {r['mape_coverage']:9.3f}")
os.makedirs("results", exist_ok=True)
json.dump(res, open("results/naive_baselines.json", "w"), indent=1)
