"""Build the station-level relation graphs (two variants) from all_graph.h5 + taxi_data.h5.

    python scripts/build_station_graphs.py            # statistics + saves data/processed/station_graphs.npz
    python scripts/build_station_graphs.py --smoke    # additionally ONE forward pass of the model on a real test window

variants: 'full' (3 relations, uses trans_tt over all 91 days = leakage, P21) and 'leakfree' (proximity + train-only correlation).
"""
import argparse, json, os, sys, time
import h5py
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from semidec.data.stations import split_bounds, window
from semidec.graph.relations import build_station_relations, dense_to_edges

ap = argparse.ArgumentParser()
ap.add_argument("--graph", default="data/raw/all_graph.h5"); ap.add_argument("--data", default="data/raw/taxi_data.h5")
ap.add_argument("--dataset", default="data/processed/station_dataset.npz")
ap.add_argument("--k", type=int, default=10)
ap.add_argument("--val-steps", type=int, default=672); ap.add_argument("--test-steps", type=int, default=672)
ap.add_argument("--out", default="data/processed/station_graphs.npz")
ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()

with h5py.File(a.graph, "r") as hf:
    dis, trans = hf["dis_tt"][:], hf["trans_tt"][:]
with h5py.File(a.data, "r") as hf:
    pick = hf["taxi_pick"][:].astype(float)
T, N = pick.shape
bounds = split_bounds(T, a.val_steps, a.test_steps)
arrays, rep, names = {}, {}, {}
for variant in ("full", "leakfree"):
    rel = build_station_relations(variant, dis, trans, pick, bounds["train"], a.k)
    names[variant] = tuple(rel)
    rep[variant] = {}
    for name, M in rel.items():
        ei, w = dense_to_edges(M)
        indeg = np.bincount(ei[1], minlength=N)
        rep[variant][name] = dict(edges=int(ei.shape[1]), in_degree_min=int(indeg.min()), in_degree_mean=float(indeg.mean()),
                                  in_degree_max=int(indeg.max()), nodes_without_incoming=int((indeg == 0).sum()),
                                  weight_min=float(w.min()), weight_max=float(w.max()),
                                  all_finite=bool(np.isfinite(w).all()), any_negative=bool((w < 0).any()))
        arrays[f"{variant}__{name}__ei"], arrays[f"{variant}__{name}__w"] = ei, w
        print(variant, name, rep[variant][name])
os.makedirs(os.path.dirname(a.out), exist_ok=True)
np.savez_compressed(a.out, **arrays)
os.makedirs("results", exist_ok=True)
json.dump(rep, open("results/station_graphs_report.json", "w"), indent=1)
print("wrote", a.out)

if a.smoke:
    import torch
    from semidec.model.hetgnn_lstm import HetGNNLSTM
    F = np.load(a.dataset)["F"]
    t = bounds["test"][0]
    x, y = window(F, t, 12, 12)
    for variant in ("full", "leakfree"):
        model = HetGNNLSTM(relations=names[variant]).eval()
        ei = {n: torch.from_numpy(arrays[f"{variant}__{n}__ei"]) for n in names[variant]}
        ew = {n: torch.from_numpy(arrays[f"{variant}__{n}__w"]).float() for n in names[variant]}
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model(torch.from_numpy(x).float(), ei, ew)
        ok = tuple(out.shape) == (N, 216) and bool(torch.isfinite(out).all())
        print(f"[smoke:{variant}] output {tuple(out.shape)} finite={bool(torch.isfinite(out).all())} mean={out.mean():.4f} std={out.std():.4f} "
              f"time={1000*(time.perf_counter()-t0):.0f} ms  -> {'OK' if ok else 'PROBLEM'}")
