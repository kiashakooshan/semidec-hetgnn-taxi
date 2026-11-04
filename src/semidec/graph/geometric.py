"""Geometric graphs from station positions (km frame)."""
from __future__ import annotations
import numpy as np
from .neighborhood import Adj, build_adj


def radius_graph(positions_km: np.ndarray, radius_km: float) -> Adj:
    """Undirected graph joining every pair of nodes closer than `radius_km` (strictly)."""
    P = np.asarray(positions_km, float)
    if P.ndim != 2 or P.shape[1] != 2:
        raise ValueError("positions must be (n, 2)")
    if radius_km <= 0:
        raise ValueError("radius must be positive")
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    iu, ju = np.where(np.triu(D < radius_km, k=1))
    return build_adj(len(P), zip(iu.tolist(), ju.tolist()))
