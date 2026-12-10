"""v2 task 1: the three inference scenarios of the paper as GRAPHS, so that their real differences can be measured.

SC1 centralized      : the server sees every edge.
SC2 fully decentral. : a node only hears nodes within its radio range (paper: 100 m).  Direct range, no relaying (A-39).
SC3 semi-decentral.  : full graph inside every CLN; across CLNs only between ADJACENT CLNs (A-40).  Edges that join non-adjacent
                       CLNs (typically the long-range connectivity / destination edges) are lost.
Relations are dense matrices; M[i, j] > 0 means a message flows j -> i.  Nothing here needs torch or a trained model.
"""
from __future__ import annotations
import numpy as np


def radio_mask(positions_km, radio_km: float) -> np.ndarray:
    """Boolean [N, N]: pairs within radio range (diagonal False)."""
    P = np.asarray(positions_km, float)
    if P.ndim != 2 or P.shape[1] != 2:
        raise ValueError("positions must be (n, 2)")
    if radio_km <= 0:
        raise ValueError("radio range must be positive")
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    m = D <= radio_km
    np.fill_diagonal(m, False)
    return m


def sc2_relations(rel: dict, positions_km, radio_km: float) -> dict:
    m = radio_mask(positions_km, radio_km)
    return {k: np.where(m, np.asarray(M, float), 0.0) for k, M in rel.items()}


def cln_adjacent_pairs(local_relation, assignment) -> set:
    """Two CLNs are adjacent if the LOCAL (proximity) relation has at least one edge between them (A-40)."""
    A, a = np.asarray(local_relation) > 0, np.asarray(assignment)
    ii, jj = np.nonzero(A & (a[:, None] != a[None, :]))
    return {tuple(sorted((int(a[i]), int(a[j])))) for i, j in zip(ii, jj)}


def sc3_relations(rel: dict, assignment, allowed_pairs: set) -> dict:
    a = np.asarray(assignment)
    keep = a[:, None] == a[None, :]
    for p, q in allowed_pairs:
        keep |= ((a[:, None] == p) & (a[None, :] == q)) | ((a[:, None] == q) & (a[None, :] == p))
    return {k: np.where(keep, np.asarray(M, float), 0.0) for k, M in rel.items()}


def edge_coverage(rel_full: dict, rel_sc: dict) -> dict:
    out = {}
    for k, M in rel_full.items():
        base = np.asarray(M) > 0
        tot = int(base.sum())
        kept = int((base & (np.asarray(rel_sc[k]) > 0)).sum())
        out[k] = dict(total=tot, kept=kept, share=(kept / tot if tot else 1.0))
    return out


def union_adjacency(rel: dict) -> np.ndarray:
    return np.any([np.asarray(M) > 0 for M in rel.values()], axis=0)


def decentralized_messages_per_layer(rel: dict) -> int:
    """Every directed edge carries one embedding per GNN layer (a node sends once to each neighbour, whatever the relation)."""
    return int(union_adjacency(rel).sum())


def halo_messages_per_layer(rel: dict, assignment) -> int:
    """Embeddings a CLN must RECEIVE per layer: distinct (CLN of the receiver, sender node) pairs across CLN borders."""
    U, a = union_adjacency(rel), np.asarray(assignment)
    ii, jj = np.nonzero(U & (a[:, None] != a[None, :]))
    return len({(int(a[i]), int(j)) for i, j in zip(ii, jj)})


def nodes_without_incoming(rel: dict) -> int:
    return int((~union_adjacency(rel).any(axis=1)).sum())
