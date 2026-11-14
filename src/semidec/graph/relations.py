"""Station-level relation matrices (docs/ASSUMPTIONS.md A-26, A-31..A-33).  Dense numpy; N is only 266.

Convention: M[i, j] > 0 means a message flows j -> i (PyG edge_index = [source j, target i]).
`trans_tt` is [destination, origin] (A-30), so it already has this orientation.
"""
from __future__ import annotations
import numpy as np
from ..data.graph_inspect import pearson_matrix


def clip_nonneg(M):
    return np.maximum(np.asarray(M, float), 0.0)


def topk_rows(M, k: int) -> np.ndarray:
    """Keep, per row, the k largest POSITIVE off-diagonal entries (ties -> lower column first); zero elsewhere."""
    M = np.asarray(M, float).copy()
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError("square matrix expected")
    if k < 1:
        raise ValueError("k >= 1")
    np.fill_diagonal(M, 0.0)
    out = np.zeros_like(M)
    order = np.argsort(-M, axis=1, kind="stable")[:, :k]
    for i in range(M.shape[0]):
        cols = order[i][M[i, order[i]] > 0]
        out[i, cols] = M[i, cols]
    return out


def cosine_columns(M) -> np.ndarray:
    """Cosine similarity between the columns of M (all-zero columns -> similarity 0)."""
    M = np.asarray(M, float)
    n = np.linalg.norm(M, axis=0)
    U = M / np.where(n == 0, 1.0, n)
    S = U.T @ U
    S[n == 0, :] = 0.0
    S[:, n == 0] = 0.0
    return S


def dense_to_edges(M):
    """-> (edge_index [2, E] = [source j; target i], weight [E]) for every M[i, j] > 0."""
    M = np.asarray(M, float)
    i, j = np.nonzero(M > 0)
    return np.stack([j, i]).astype(np.int64), M[i, j]


def build_station_relations(variant: str, dis_tt, trans_tt, pick_tn, train_range: tuple, k: int = 10) -> dict:
    """variant 'full'     : proximity (dis_tt), connectivity (top-k trips, binary), destination (cosine of destination profiles)
                            -> uses trans_tt computed over ALL 91 days (leakage, P21)
       variant 'leakfree' : proximity (dis_tt) + correlation (Pearson of TRAIN steps only, clipped >= 0, top-k)"""
    dis = np.asarray(dis_tt, float).copy()
    np.fill_diagonal(dis, 0.0)                                   # GCNConv adds its own self loops
    if variant == "full":
        conn = (topk_rows(trans_tt, k) > 0).astype(float)
        dest = topk_rows(cosine_columns(trans_tt), k)
        return {"connectivity": conn, "proximity": dis, "destination": dest}
    if variant == "leakfree":
        lo, hi = train_range
        corr = topk_rows(clip_nonneg(pearson_matrix(np.asarray(pick_tn, float)[lo:hi])), k)
        return {"proximity": dis, "correlation": corr}
    raise ValueError("variant must be 'full' or 'leakfree'")
