"""v2 task 1: how different are SC1 / SC2 / SC3 on the REAL station graphs?

    python scripts/v2_compare_scenarios.py                 # edge coverage + messages per layer
    python scripts/v2_compare_scenarios.py --discrepancy   # also the model-output difference to SC1 (needs torch + station_dataset.npz)

SC1 sees every edge.  SC2: a station hears only stations within the radio range (sweep, paper: 0.1 km).  SC3: full graph inside a CLN, across CLNs only
between ADJACENT CLNs (CLNs touching in the proximity graph).  The discrepancy uses an UNTRAINED model with identical weights, so it shows only the structural
effect of the lost edges; rerun it with trained weights to get the accuracy cost.
"""
import argparse, json, os, sys
import h5py
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from semidec.data.station_coords import load_taxi_coords
from semidec.data.stations import split_bounds, window
from semidec.graph.relations import build_station_relations
from semidec.graph.geometric import radius_graph
from semidec.partition.assignment import (grid_assignment, adaptive_assignment_all_pairs, refine_assignment, cross_edge_count, load_balance)
from semidec.v2.scenarios import (sc2_relations, cln_adjacent_pairs, sc3_relations, edge_coverage, decentralized_messages_per_layer,
                                  halo_messages_per_layer, nodes_without_incoming)

ap = argparse.ArgumentParser()
ap.add_argument("--taxi", default="data/external/station_coordinates_taxi266.csv"); ap.add_argument("--n-stations", type=int, default=266)
ap.add_argument("--graph", default="data/raw/all_graph.h5"); ap.add_argument("--data", default="data/raw/taxi_data.h5")
ap.add_argument("--dataset", default="data/processed/station_dataset.npz")
ap.add_argument("--k", type=int, default=10); ap.add_argument("--val-steps", type=int, default=672); ap.add_argument("--test-steps", type=int, default=672)
ap.add_argument("--radio-km", type=float, nargs="+", default=[0.1, 0.2, 0.5, 1.0, 2.0])
ap.add_argument("--grid", type=int, nargs=2, default=[5, 2]); ap.add_argument("--partition-radius", type=float, default=0.5)
ap.add_argument("--sweep-grids", nargs="+", default=["3x3", "5x5", "8x8"]); ap.add_argument("--discrepancy", action="store_true"); ap.add_argument("--out", default="results/v2_scenarios.json")
a = ap.parse_args()

P = load_taxi_coords(a.taxi, n_expected=a.n_stations)[["x_km", "y_km"]].values
with h5py.File(a.graph, "r") as hf:
    dis, trans = hf["dis_tt"][:], hf["trans_tt"][:]
with h5py.File(a.data, "r") as hf:
    pick = hf["taxi_pick"][:].astype(float)
bounds = split_bounds(pick.shape[0], a.val_steps, a.test_steps)
variants = {v: build_station_relations(v, dis, trans, pick, bounds["train"], a.k) for v in ("full", "leakfree")}
adj = radius_graph(P, a.partition_radius)
fixed = grid_assignment(P, *a.grid)
km = adaptive_assignment_all_pairs(adj, P, fixed, hops=1, method="kmeans")
assigns = {"fixed grid": fixed, "k-means": km, "k-means+refine": refine_assignment(adj, km)}

model = x = None
if a.discrepancy:
    import torch
    from semidec.model.hetgnn_lstm import HetGNNLSTM
    from semidec.v2.scenarios_torch import output_discrepancy, embedding_discrepancy, input_sensitivity
    x, _ = window(np.load(a.dataset)["F"], bounds["test"][0], 12, 12)
shares = lambda cov: " ".join(f"{k}={v['share']:.1%}" for k, v in cov.items())
fmt = lambda r: f" | embedding diff {r['embedding']['relative_l2']:.3f} ({r['embedding']['share_of_max']:.0%} of the no-edge effect), final output diff {r['discrepancy']['relative_l2']:.4f}"
def disc(rec, rel, out):
    rec["discrepancy"] = output_discrepancy(model, x, rel, out); rec["embedding"] = embedding_discrepancy(model, x, rel, out)
report = {}
for vname, rel in variants.items():
    N = len(P); rep = report[vname] = {"relations": list(rel), "SC2": {}, "SC3": {}}
    if a.discrepancy:
        torch.manual_seed(0); model = HetGNNLSTM(relations=tuple(rel)).eval()
        rep["input_sensitivity_10pct"] = input_sensitivity(model, x, rel)
        print(f"(untrained model: final output changes by {rep['input_sensitivity_10pct']:.2e} (relative) when the input changes by 10%; near 0 means the final output ignores the graph, use the embedding column)")
    print(f"\n===== graph variant '{vname}' ({', '.join(rel)}), {N} stations =====")
    print(f"SC1 centralized: 100% of edges; {N} uploads + {N} downloads per inference; no per-layer messages")
    print("SC2 fully decentralized (direct radio range):")
    for r in a.radio_km:
        out = sc2_relations(rel, P, r); cov = edge_coverage(rel, out)
        rec = dict(coverage=cov, messages_per_layer=decentralized_messages_per_layer(out), stations_without_incoming=nodes_without_incoming(out))
        if a.discrepancy: disc(rec, rel, out)
        rep["SC2"][str(r)] = rec
        print(f"  range {r:4.1f} km: kept {shares(cov)} | msgs/layer {rec['messages_per_layer']} | stations hearing nobody {rec['stations_without_incoming']}"
              + (fmt(rec) if a.discrepancy else ""))
    print("SC3 semi-decentralized (adjacent CLNs only):")
    for name, A in assigns.items():
        pairs = cln_adjacent_pairs(rel["proximity"], A); out = sc3_relations(rel, A, pairs); cov = edge_coverage(rel, out)
        rec = dict(clns=int(len(np.unique(A))), adjacent_pairs=len(pairs), balance=load_balance(A), coverage=cov,
                   halo_messages_per_layer_adjacent_only=halo_messages_per_layer(out, A), halo_messages_per_layer_if_all_pairs_talk=halo_messages_per_layer(rel, A))
        if a.discrepancy: disc(rec, rel, out)
        rep["SC3"][name] = rec
        print(f"  {name:15s}: {rec['clns']} CLNs, {len(pairs)} adjacent pairs, balance {rec['balance']:.2f} | kept {shares(cov)} | "
              f"msgs/layer {rec['halo_messages_per_layer_adjacent_only']} (exact partitioned inference would need {rec['halo_messages_per_layer_if_all_pairs_talk']})"
              + (fmt(rec) if a.discrepancy else ""))
    print("SC3 grid-size sweep (more, smaller CLNs): fixed grid and k-means")
    rep["SC3_sweep"] = {}
    for g in a.sweep_grids:
        r_, c_ = (int(t) for t in g.split("x"))
        fx = grid_assignment(P, r_, c_)
        for nm, A in (("fixed", fx), ("k-means", adaptive_assignment_all_pairs(adj, P, fx, hops=1, method="kmeans"))):
            pairs = cln_adjacent_pairs(rel["proximity"], A); out = sc3_relations(rel, A, pairs); cov = edge_coverage(rel, out)
            rec = dict(clns=int(len(np.unique(A))), adjacent_pairs=len(pairs), balance=load_balance(A), coverage=cov,
                       msgs_adjacent_only=halo_messages_per_layer(out, A), msgs_if_all_pairs_talk=halo_messages_per_layer(rel, A))
            if a.discrepancy: disc(rec, rel, out)
            rep["SC3_sweep"][f"{g}/{nm}"] = rec
            print(f"  {g:4s} {nm:8s}: {rec['clns']:2d} CLNs, {len(pairs):3d} adjacent pairs, balance {rec['balance']:.2f} | kept {shares(cov)} | msgs/layer {rec['msgs_adjacent_only']} (all pairs: {rec['msgs_if_all_pairs_talk']})"
                  + (fmt(rec) if a.discrepancy else ""))
os.makedirs("results", exist_ok=True)
json.dump(report, open(a.out, "w"), indent=1, default=float)
print("\nwrote", a.out)
