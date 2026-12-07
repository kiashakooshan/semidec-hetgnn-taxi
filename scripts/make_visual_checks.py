"""Visual sanity checks (PNG) that unit tests cannot give.  Run on the full data:

    python scripts/make_visual_checks.py
Writes results/figures/*.png and prints the numbers behind them.  Each figure answers one question:
 fig1  Do the recovered stations sit on the right streets/zones?          (needs taxi_zones.zip)
 fig2  Does the station file follow the real TLC pick-up curve over time? (needs zone_counts_30min.npz)
 fig3  What do fixed and adaptive CLN assignments look like (Fig. 10 analogue) and how many edges cross?  + Fig. 11 numbers
 fig4  What do the three relation matrices look like?
 fig5  Does the Theorem-1 delay bound grow like L^2 (paper) or L^3 (its own formula)?
Illustration graph for fig3/fig5: stations closer than --radius-km (default 0.5) are linked (a proximity graph).
"""
import argparse, os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from semidec.data.station_coords import load_taxi_coords
from semidec.graph.geometric import radius_graph
from semidec.partition.assignment import (grid_assignment, adaptive_assignment_all_pairs, cross_edge_count,
                                          refine_assignment, load_balance)
from semidec.delay.theorem1 import theorem1_bounds

ap = argparse.ArgumentParser()
ap.add_argument("--taxi", default="data/external/station_coordinates_taxi266.csv")
ap.add_argument("--graph", default="data/raw/all_graph.h5")
ap.add_argument("--data", default="data/raw/taxi_data.h5")
ap.add_argument("--zones", default="data/raw/taxi_zones.zip")
ap.add_argument("--counts", default="data/processed/zone_counts_30min.npz")
ap.add_argument("--zone-check", default="results/station_zone_check.csv")
ap.add_argument("--n-stations", type=int, default=266)
ap.add_argument("--radius-km", type=float, default=0.5)
ap.add_argument("--grid", type=int, nargs=2, default=[5, 2], help="rows cols of the fixed CLN grid (5x2 = 10 CLNs; the station cloud is taller than wide)")
ap.add_argument("--out", default="results/figures")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
taxi = load_taxi_coords(a.taxi, n_expected=a.n_stations)
P = taxi[["x_km", "y_km"]].values
done = {}

def guard(name, fn):
    try:
        fn(); print(f"[ok] {name}")
    except Exception as e:                                   # one failing figure must not stop the others
        print(f"[skipped] {name}: {type(e).__name__}: {e}")

def fig1():
    import geopandas as gpd
    from semidec.data.zones import load_zones
    z = load_zones(a.zones).to_crs(4326)
    fig, ax = plt.subplots(figsize=(7, 10))
    z.boundary.plot(ax=ax, linewidth=0.4, color="#999999")
    col, lab = "#1f77b4", "stations"
    if os.path.exists(a.zone_check):
        r = pd.read_csv(a.zone_check).set_index("station_id").own_zone_rank.reindex(taxi.station_id).values
        for lo, hi, c, l in ((1, 3, "#2ca02c", "own zone in top 3"), (4, 10, "#ff9f0e", "rank 4-10"), (11, 10**6, "#d62728", "rank > 10")):
            m = (r >= lo) & (r <= hi); ax.scatter(taxi.lon[m], taxi.lat[m], s=14, c=c, label=l)
    else:
        ax.scatter(taxi.lon, taxi.lat, s=14, c=col, label=lab)
    ax.set_xlim(taxi.lon.min() - .01, taxi.lon.max() + .01); ax.set_ylim(taxi.lat.min() - .01, taxi.lat.max() + .01)
    ax.set_title("Recovered station positions on TLC zones"); ax.legend(); fig.savefig(f"{a.out}/fig1_stations_on_zones.png", dpi=150, bbox_inches="tight"); plt.close(fig)

def fig2():
    import h5py
    with h5py.File(a.data, "r") as hf: th = hf["taxi_pick"][:].sum(1).astype(float)
    ou = np.load(a.counts)["pickup"].sum(1).astype(float)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
    n = 48 * 14
    ax[0].plot(ou[:n], label="ours (all TLC zones)"); ax[0].plot(th[:n], label="station file", alpha=.8)
    ax[0].set_title("Pick-ups per 30 min, first 14 days"); ax[0].legend(); ax[0].set_xlabel("slot")
    ax[1].scatter(ou, th, s=3, alpha=.4); ax[1].set_xlabel("ours"); ax[1].set_ylabel("station file")
    ax[1].set_title("Per-slot totals (r = %.4f, share kept = %.3f)" % (np.corrcoef(ou, th)[0, 1], th.sum() / ou.sum()))
    fig.savefig(f"{a.out}/fig2_series_vs_station_file.png", dpi=150, bbox_inches="tight"); plt.close(fig)

adj = radius_graph(P, a.radius_km)
print("illustration graph: radius %.2f km, %d nodes, %d edges, mean degree %.2f" % (a.radius_km, len(adj), sum(map(len, adj.values())) // 2, np.mean([len(v) for v in adj.values()])))

def fig3():
    rows, cols = a.grid
    fixed = grid_assignment(P, rows, cols)
    assigns = {"fixed": fixed}
    for m in ("kmeans", "kmedoids", "fcm"):
        assigns[m] = adaptive_assignment_all_pairs(adj, P, fixed, hops=1, method=m)
    assigns["fixed+refine"] = refine_assignment(adj, fixed)
    assigns["kmeans+refine"] = refine_assignment(adj, assigns["kmeans"])
    res = {k: cross_edge_count(adj, v) for k, v in assigns.items()}
    bal = {k: round(load_balance(v), 2) for k, v in assigns.items()}
    print("cross-CLN edges (lower = fewer messages):", res, "| nodes per CLN (fixed):", np.bincount(fixed).tolist())
    print("load balance (max/mean nodes per non-empty CLN; 1 = perfect):", bal)
    json.dump(dict(cross_edges=res, balance=bal), open(f"{a.out}/fig3_cross_edges.json", "w"))
    titles = {"fixed": "Fixed grid", "kmeans": "Adaptive (k-means, Algorithm 2)", "kmeans+refine": "k-means + edge-aware refinement (ours)"}
    fig, axs = plt.subplots(1, 3, figsize=(21, 9))
    for ax, key in zip(axs, titles):
        A = assigns[key]
        for u, nb in adj.items():
            for w in nb:
                if u < w:
                    ax.plot(P[[u, w], 0], P[[u, w], 1], lw=.6, c="red" if A[u] != A[w] else "#cccccc", zorder=1)
        ax.scatter(P[:, 0], P[:, 1], c=A, cmap="tab10", s=22, zorder=2)
        ax.set_title(f"{titles[key]}: {res[key]} cross edges (red), balance {bal[key]}"); ax.set_aspect("equal")
    fig.savefig(f"{a.out}/fig3_partition_fixed_vs_adaptive.png", dpi=150, bbox_inches="tight"); plt.close(fig)

def fig4():
    import h5py
    with h5py.File(a.graph, "r") as hf: M = {k: hf[k][:] for k in ("dis_tt", "pcc_tt", "trans_tt")}
    fig, axs = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, (k, v) in zip(axs, M.items()):
        im = ax.imshow(np.log1p(v) if k == "trans_tt" else v, cmap="viridis"); ax.set_title(k + (" (log1p)" if k == "trans_tt" else "")); plt.colorbar(im, ax=ax, fraction=.046)
    fig.savefig(f"{a.out}/fig4_relation_matrices.png", dpi=150, bbox_inches="tight"); plt.close(fig)

def fig5():
    i = max(adj, key=lambda x: len(adj[x])); Ls = np.arange(1, 6)
    lo = np.array([theorem1_bounds(adj, i, int(L), 1.0, 0.0).lower for L in Ls]); up = np.array([theorem1_bounds(adj, i, int(L), 1.0, 0.0).upper for L in Ls])
    print("Theorem-1 bounds (t_r = 1, t_p = 0) for the highest-degree node", i, "(degree %d): lower %s upper %s" % (len(adj[i]), lo.round(1).tolist(), up.round(1).tolist()))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(Ls, lo, "o-", label="lower bound"); ax.plot(Ls, up, "s-", label="upper bound")
    ax.plot(Ls, lo[0] * Ls ** 2, "--", c="gray", label="~ L^2 (paper's claim)"); ax.plot(Ls, lo[0] * Ls ** 3, ":", c="black", label="~ L^3")
    ax.set_yscale("log"); ax.set_xlabel("hops L"); ax.set_ylabel("delay (units of t_r)"); ax.legend(); ax.set_title("Theorem 1 on the station graph")
    fig.savefig(f"{a.out}/fig5_theorem1_growth.png", dpi=150, bbox_inches="tight"); plt.close(fig)

def sweep():
    rows = []
    for r, c in ((3, 3), (5, 5), (8, 8)):                       # 9, 25, 64 cells as in the paper's Fig. 10
        fx = grid_assignment(P, r, c)
        rec = dict(grid=f"{r}x{c}", nonempty_cells=int(len(np.unique(fx))), max_nodes_in_a_cell=int(np.bincount(fx).max()), fixed=cross_edge_count(adj, fx))
        km = None
        for m in ("kmeans", "kmedoids", "fcm"):
            asg_m = adaptive_assignment_all_pairs(adj, P, fx, hops=1, method=m)
            rec[m] = cross_edge_count(adj, asg_m)
            km = asg_m if m == "kmeans" else km
        rf, rk = refine_assignment(adj, fx), refine_assignment(adj, km)
        rec.update({"fixed+refine": cross_edge_count(adj, rf), "kmeans+refine": cross_edge_count(adj, rk),
                    "balance_fixed": round(load_balance(fx), 2), "balance_kmeans+refine": round(load_balance(rk), 2)})
        rows.append(rec); print("[sweep]", rec)
    json.dump(rows, open(f"{a.out}/sweep_cross_edges.json", "w"))

guard("fig1 stations on zones", fig1); guard("fig2 series vs station file", fig2)
guard("fig3 partitions + Fig.11 numbers", fig3); guard("sweep of grid sizes (Fig.10/11 numbers)", sweep); guard("fig4 relation matrices", fig4); guard("fig5 Theorem 1 growth", fig5)
print("figures in", a.out)
