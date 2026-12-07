# Assumptions log
Status: OPEN = needs TA/paper confirmation, SET = decided and implemented.

| ID | Assumption | Status |
|----|------------|--------|
| A-01 | Node = a taxi trip that *starts* in the time slot. BLOCKED by data: the real files have NO coordinates and NO taxi ID, only zone ids (see P12). Needs TA meeting. | OPEN |
| A-02 | Demand = pick-ups per cell, supply = drop-offs per cell (as in CCRNN data), because vacant taxis are not observable. | OPEN |
| A-03 | From Table II: Adam, GNN lr 0.005, wd 0.001, L=3, LSTM lr 1e-4, LSTM layers 10, GCNConv, MSE. STILL MISSING: hidden sizes, batch, epochs, time slot, thp, thd, split. | PARTLY SET |
| A-04 | `A_p`, `A_d` weights: paper stores raw distance; we will decide (binary or inverse-distance) after TA input. | OPEN |
| A-05 | Table III reports MAPE in percent -> report with `percent=True`. MAPE ignores entries with y_true = 0 and reports the used fraction (`mape_coverage`). | SET |
| A-06 | Theorem 1: both printed forms (`inside`) and proof form (`outside`) are implemented; N_l = exact-l-hop shell. | SET |
| A-07 | Shared region V_b of a CLN pair = nodes of those two CLNs within `hops` hops of an endpoint of an a-b cross edge (paper says "2-L region", unclear). Default hops=1, configurable. | SET |
| A-08 | Algorithm 2 clustering: 2-means (`n_init=10`, fixed seed) on V_b positions; clusters are mapped to CLNs to minimize moved nodes. | SET |
| A-09 | CLN pairs are visited once in sorted order. | SET |
| A-10 | P = 12 input steps: CONFIRMED by the authors' notebook (12-step blocks, cells 7-8). Q = 12 is only inferred from output dim 216 (the notebook builds input blocks only). | P: SET, Q: OPEN |
| A-11 | TA decision: implement the paper's TEXT, not the authors' notebooks. | SET |
| A-12 | Vicinity of a node = the 9 nodes with the largest weights in its row of `adj_mx_taxi.pkl[2]` (the node itself + 8 nearest); authors' notebook cell 12 (`(-arr).argsort()[:9]`). The weights are similarities in [0,1] with non-zero diagonal, so 'largest' = nearest. | SET (station level) |
| A-13 | Time slot = 30 min. EVIDENCE (user's run of compare_with_ccrnn.py): per-slot totals of the 4368-step file vs our own TLC counts correlate 0.9973 at lag 0 for both pick-ups and drop-offs, and lag 0 is the best of +-4 slots. | SET |
| A-14 | Events outside [2016-04-01, 2016-07-01) or with zone id outside 1..n_zones are excluded and counted in the report; drop-offs earlier than their pick-up are kept and counted in the report. | SET |
| A-15 | n_zones = 265 (TLC ids 1..265; 264/265 are 'Unknown'). CCRNN's 266 nodes are virtual stations (P14), so zone-level and CCRNN-level results are not directly comparable. | OPEN |
| A-16 | Split (CCRNN setup, not stated by this paper): last 672 steps = test (2 weeks), previous 672 = validation, rest = train; see A-28 for the sample rule. | OPEN |
| A-17 | Aggregator f in Eq. (7) = SUM of the three relation outputs (GCNConv per relation, self-loops included by GCNConv). The paper only says 'some aggregation operator'. | OPEN |
| A-18 | Input 216-d vector goes through the hetGNN as one vector; its output is reshaped to (P=12, 18) and fed to the LSTM; last LSTM output -> Linear -> 216-d. Paper does not say how time enters the LSTM. | OPEN |
| A-19 | Hidden sizes not in Table II: GNN hidden = 216, LSTM hidden = 64. ReLU between GNN layers. | OPEN |
| A-20 | Table II 'coefficient decay 0.001' = weight decay of the GNN parameter group only; LSTM/head have none. | OPEN |
| A-21 | Centralized/semi-decentralized upload and download cost ONE ITS-G5 packet time (3.3 ms) each (all taxis transmit concurrently). The paper only says 'time for nodes to upload'. `n_serial_uplinks` makes the alternative explicit. | OPEN |
| A-22 | The decentralized delay is reported as the Theorem-1 bounds, not an 'actual' value: the relaying protocol behind Fig. 7's 'actual' is not specified. t_r must be chosen explicitly (source 23.55 ms vs relay 18.65 ms). | OPEN |
| A-23 | The inter-cloudlet delay t_cln is NOT given by the paper. It is an explicit argument; results are shown as a sensitivity sweep over t_cln, never as a single claimed value. Link is half-duplex, one node-message per packet. | OPEN |
| A-24 | GNN-layer and message-passing-by-computation times are measured on the user's machine with the real model code (reference = 'cloud'); cloudlet x10 and device x100 as stated in the paper. | SET |
| A-25 | Feature layout: ours is time-major, per step [demand of the 9 vicinity nodes, supply of the 9] (18 values) x 12 steps = 216, so that the model's reshape to (12, 18) (A-18) is meaningful. The authors' notebook uses node-major [9 nodes x (12 demand + 12 supply)]; reshaping that to (12, 18) would mix time and space. | SET |
| A-26 | Station-level relations from all_graph.h5 (meaning verified in results/graph_inspect.json): A_p <- dis_tt (distance similarity); A_c <- trans_tt (observed trips between stations) as the stand-in for road connectivity; A_d <- similarity of destination profiles (rows of trans_tt). NOT the paper's definitions (road network, destination coordinates). Proposal, needs TA/user approval. | OPEN |
| A-27 | Normalization: per-channel (pick, drop) z-score with mean/std from TRAIN steps only; metrics are computed after inverse transform, in counts. | SET |
| A-28 | A sample (input P=12 steps, target Q=12 steps) belongs to the split containing its whole TARGET window; inputs may reach into the previous split. | SET |
| A-29 | Station coordinates (data/external/station_coordinates_taxi266.csv), recovered by a third-party assistant. ACCEPTED after our own checks on the full data: kernel agreement (real bike coordinates reproduce dis_bb: all 19,756 pairs, error median 1.5 m, max 2.2 m; taxi: dis_tt median 1.1 m, max 10.7 m); 266/266 inside TLC zones and OUR point-in-polygon zones agree 100% with the external mapping; the station cloud forms the tilted Manhattan street grid and avoids the rivers (results/figures/fig1); station vs raw-TLC totals r = 0.9973 (fig2). Caveat: for the 56 stations whose own zone ranks > 10 by demand correlation, the best-correlated zone is median 3.1 km away (25% within 1.5 km): read as demand-pattern similarity, not as misplacement, but it shows the correlation test is a weak locator. Weakly constrained: stations 1, 179, 257. Accuracy ~10 m. | ACCEPTED |
| A-30 | trans_tt is oriented [destination, origin]: row sums track drop-offs (corr 1.0000), column sums track pick-ups (1.0000); its total equals the pick-up total exactly. For origin->destination flows use trans_tt.T. | SET |
| A-31 | Sparsification: the connectivity, destination and correlation relations keep the k = 10 strongest incoming edges per node (the paper's relations are threshold based; k is not in the paper). | OPEN |
| A-32 | Connectivity (Eq. 1 stand-in): top-k ORIGINS per destination by trip count in trans_tt, binary weight. Not road connectivity. | OPEN |
| A-33 | Destination similarity (Eq. 3 stand-in): cosine similarity between the destination profiles (columns of trans_tt) of two stations, top-k per node, weighted by the cosine. | OPEN |
| A-34 | Leak-free variant = proximity (dis_tt) + correlation (Pearson of TRAIN steps only, clipped >= 0, top-k); two relations, because trans_tt cannot be recomputed on the training period. | OPEN |
| A-35 | Partition experiments use an illustration graph: stations closer than 0.5 km are linked (thp unknown); fixed grid 5x2 = 10 CLNs by default (the 2x5 default we first used gave loads from 1 to 56 nodes). Results depend on radius and grid; sweep before concluding. | OPEN |
| A-36 | Trip cleaning (Track C): remove rows with unparsable times; missing/zero/out-of-NYC-box coordinates (lat 40.4-41.0, lon -74.3 to -73.6) at either end; drop-off not after pick-up; duration > 180 min. Every rule's count is reported (check_trip_csv.py). | OPEN |
| A-37 | Trip-level prototype: node = a trip starting in the slot, position = pick-up, destination = drop-off; relations = proximity (pick-ups < thp) and destination similarity (drop-offs < thd); no road relation (needs OpenStreetMap). thp, thd are not in the paper: reported as a sweep. | OPEN |
| A-38 | EXTENSION BEYOND THE PAPER: edge-aware refinement of the CLN assignment (assignment.refine_assignment): boundary nodes move to an adjacent CLN when that strictly lowers cross-CLN edges, with load cap ceil(1.5 N/K) and floor max(1, floor(N/K/1.5)). Always reported next to the paper's k-means, never instead of it. | OPEN |
