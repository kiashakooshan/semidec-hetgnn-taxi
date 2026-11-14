"""Naive forecasters: a real reference that any trained model must beat.  series [T, N] (counts)."""
from __future__ import annotations
import numpy as np
from ..metrics import rmse, mae, mape, mape_coverage


def persistence(series, t, Q):
    """Repeat the last observed step."""
    return np.repeat(series[t - 1][None, :], Q, axis=0)


def seasonal_naive(series, t, Q, period=48):
    """Same steps one period (one day) earlier."""
    if t - period < 0 or Q > period:
        raise ValueError("need t >= period and Q <= period")
    return series[t - period:t - period + Q]


def slot_profile(series, train_range, period=48):
    """Mean per phase of the day (and node) over TRAIN steps only."""
    lo, hi = train_range
    steps = np.arange(lo, hi)
    return np.stack([series[steps[steps % period == p]].mean(0) for p in range(period)])


def profile_forecast(profile, t, Q, period=48):
    return profile[(t + np.arange(Q)) % period]


def evaluate(pick, drop, starts, Q, predictor):
    """predictor(series, t) -> [Q, N]; applied to pick and drop; metrics over all samples, steps, nodes, both channels."""
    yt, yp = [], []
    for t in starts:
        for s in (pick, drop):
            yt.append(s[t:t + Q]); yp.append(predictor(s, t))
    yt, yp = np.stack(yt), np.stack(yp)
    return dict(rmse=rmse(yt, yp), mae=mae(yt, yp), mape_percent=mape(yt, yp, percent=True), mape_coverage=mape_coverage(yt))
