"""Taxi-level (trip-level) graph for ONE time slot from real trips: the object the paper actually describes.

    python scripts/trip_graph_prototype.py path/to/trips.csv                 # busiest 30-min slot of the file
    python scripts/trip_graph_prototype.py trips.csv --slot-start "2016-04-12 18:00"
Nodes = trips that start in the slot (position = pick-up, destination = drop-off).  Relations built here:
  proximity (pick-ups closer than thp) and destination similarity (drop-offs closer than thd).  Road connectivity needs a road
  network (OpenStreetMap) and is NOT built.  thp / thd are not given by the paper: a small grid is reported, nothing is claimed.
Then the semi-decentralized part: CLN assignment (fixed grid, k-means Algorithm 2, our edge-aware refinement), cross-CLN edges,
load balance, and messages per GNN layer (semi-decentralized halo vs fully decentralized 2E).
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from semidec.data.trips import detect_columns, clean_trips, to_km, select_slot, busiest_slot
from semidec.graph.neighborhood import build_adj
from semidec.partition.assignment import (grid_assignment, adaptive_assignment_all_pairs, refine_assignment,
                                          cross_edge_count, load_balance)

ap = argparse.ArgumentParser()
ap.add_argument("csv"); ap.add_argument("--slot-start", default=None); ap.add_argument("--slot-minutes", type=int, default=30)
ap.add_argument("--thp-grid", type=float, nargs="+", default=[0.1, 0.2, 0.5])
ap.add_argument("--thd-grid", type=float, nargs="+", default=[0.25, 0.5, 1.0])
ap.add_argument("--thp", type=float, default=0.2); ap.add_argument("--thd", type=float, default=0.5)
ap.add_argument("--grid", type=int, nargs=2, default=[5, 2]); ap.add_argument("--max-nodes", type=int, default=20000)
a = ap.parse_args()

df = pd.read_csv(a.csv, low_memory=False)
d, crep = clean_trips(df, detect_columns(df.columns))
print("cleaning:", crep)
start, n_busy = (pd.Timestamp(a.slot_start), None) if a.slot_start else busiest_slot(d, a.slot_minutes)
S = select_slot(d, start, a.slot_minutes)
N = len(S)
print(f"slot {start} (+{a.slot_minutes} min): {N} trips" + (" (busiest slot of the file)" if n_busy else ""))
if N < 10 or N > a.max_nodes:
    sys.exit(f"need 10 <= nodes <= {a.max_nodes}, got {N}")
lat0, lon0 = S.plat.mean(), S.plon.mean()
P = np.c_[to_km(S.plat, S.plon, lat0, lon0)]; D = np.c_[to_km(S.dlat, S.dlon, lat0, lon0)]
pairs = lambda X, r: cKDTree(X).query_pairs(r, output_type="ndarray")
rep = {"slot_start": str(start), "nodes": N, "cleaning": crep, "proximity": {}, "destination": {}}
print("\nrelation sizes (a sweep, because the paper gives no thp / thd):")
for kind, X, grid in (("proximity", P, a.thp_grid), ("destination", D, a.thd_grid)):
    for r in grid:
        e = pairs(X, r); iso = N - len(np.unique(e)) if len(e) else N
        rep[kind][str(r)] = dict(edges=int(len(e)), mean_degree=float(2 * len(e) / N), isolated=int(iso))
        print(f"  {kind:11s} radius {r:5.2f} km: edges={len(e):9d} mean degree={2*len(e)/N:7.1f} isolated={iso}")
Ep, Ed = pairs(P, a.thp), pairs(D, a.thd)
U = np.unique(np.sort(np.concatenate([Ep, Ed]), axis=1), axis=0)
E = len(U)
adj = build_adj(N, map(tuple, U.tolist()))
print(f"\nchosen thp={a.thp} km, thd={a.thd} km -> union graph: {N} nodes, {E} edges")
fixed = grid_assignment(P, *a.grid)
asg = {"fixed grid": fixed, "k-means (Algorithm 2)": adaptive_assignment_all_pairs(adj, P, fixed, hops=1, method="kmeans")}
asg["fixed + edge-aware refinement"] = refine_assignment(adj, fixed)
asg["k-means + edge-aware refinement"] = refine_assignment(adj, asg["k-means (Algorithm 2)"])

def halo_messages(a_):                      # embeddings a CLN must receive per GNN layer
    return len({(int(a_[u]), w) for u in range(N) for w in adj[u] if a_[w] != a_[u]})
rep["messages_per_layer"] = {"centralized_uploads": N, "fully_decentralized_2E": 2 * E}
rep["partitions"] = {}
print(f"\n{'assignment':36s} {'cross edges':>11s} {'share':>7s} {'balance':>8s} {'msgs/layer':>11s}")
for k, v in asg.items():
    ce, bl, hm = cross_edge_count(adj, v), load_balance(v), halo_messages(v)
    rep["partitions"][k] = dict(cross_edges=ce, share=ce / E, balance=bl, halo_messages_per_layer=hm, nodes_per_cln=np.bincount(v).tolist())
    print(f"{k:36s} {ce:11d} {ce/E:7.1%} {bl:8.2f} {hm:11d}")
print(f"\nfor comparison, messages per layer: fully decentralized = 2E = {2*E}; centralized = {N} uploads (+{N} downloads)")
os.makedirs("results", exist_ok=True)
json.dump(rep, open("results/trip_graph_prototype.json", "w"), indent=1, default=float)
print("wrote results/trip_graph_prototype.json")
