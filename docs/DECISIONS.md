# Decisions
## D1 Dataset (proposed, pending TA)
Primary: raw NYC TLC Yellow Taxi, April-June 2016 (the paper's text: 35M trips; ref [13]).
Reason: only raw trips give coordinates for `A_p`, `A_d` and a taxi-level graph, which is the paper's claim.
Gate: after download, check that the files contain pickup/dropoff longitude+latitude. If they contain only zone IDs,
use taxi-zone centroids (TLC taxi-zone shapefile) and document it.
Secondary: CCRNN's `taxi_data.h5` only if the TA has it (region-level baselines). Otherwise region series are
aggregated from the same raw data, so all models share one source.
## D2 Compute
Laptop has Intel Iris Xe (no CUDA). Delay simulation, partitioning, preprocessing: CPU. Model training: Colab/Kaggle GPU or university GPU.

## Update after TA answers
- D1: TA has no dataset -> use raw TLC Yellow Apr-Jun 2016 (official PARQUET). Check with `scripts/profile_tlc.py`.
- D3: Implement the TEXT of the paper, not the authors' notebooks (TA).
- D4: Scope (which figures/tables, FL) decided at the end (TA). Build in this order: data -> graph -> model -> delay -> assignment -> baselines -> FL.
- D5: TA can provide a GPU -> ask for access type (SSH / Jupyter / cluster), GPU model, VRAM.
- D6 (open, meeting with TA): node identity. TA thinks an ID is probably necessary. We will keep trips at EVENT level
  (time, pick-up, drop-off) so that either 'node = trip' or an ID-based definition can be built later.
  The profile script reports whether any taxi/driver/vehicle ID column exists in the real file.

## Update after profiling the real files (3 months, 34,891,690 trips, 91 days)
- Verified: NO lat/lon, NO taxi/driver/vehicle ID. Only zone ids (`PULocationID`, `DOLocationID`).
- D7: Phase 1 builds what the data really supports: pick-up / drop-off counts per zone and 30-min slot
  (`scripts/build_zone_counts.py`) and zone centroids from the official shapefile (`scripts/build_zone_centroids.py`).
  These are needed in every scenario (region-level baselines, Table III region-region, demand/supply features).
- D8 (MEETING WITH TA): the taxi-level graph needs positions and identity. Options:
  (a) accept zone-level resolution: node = trip, position = zone centroid (all trips of a zone share one position;
      100 m radio range and thp/thd thresholds then have coarse meaning);
  (b) find another source that really has coordinates for Apr-Jun 2016 (availability NOT verified);
  (c) a different dataset with taxi ids (then it is no longer the paper's dataset).
  Do not invent positions inside zones (that would be synthetic data).

## D9 The 'Chinese' (Baidu) files
CCRNN publishes `taxi_data.h5` / graph files on Baidu. According to both repos' code they hold AGGREGATED counts
(taxi_pick, taxi_drop for 266 virtual stations) and adjacency matrices: no coordinates, no taxi ids. They do not solve the
taxi-level problem (D8). Possible use: validate our pipeline and the CCRNN/DCRNN/Graph WaveNet baselines against the
published numbers. Action: list the files/sizes inside the Baidu share before deciding.
Another route for D8: the paper says its code AND datasets are on GitHub, but the repo contains no data -> ask the authors.

## D10 Third-party mirrors of the CCRNN files (reported by an external assistant, not yet verified here)
Claimed sources: taxi_data.h5 / bike_data.h5 from the ESG repo (Google Drive), all_graph.h5 from Hugging Face
`bjdwh/FlashST-DATA`, adj_mx_*.pkl from `Essaim/CGCDemandPrediction`. We did not receive the files in this project,
and mirrors have no checksum from the original authors. Acceptance test = `scripts/compare_with_ccrnn.py`
(per-slot totals vs our own TLC counts) + `scripts/inspect_all_graph.py`. Only after both pass is the file used.
## D11 Two tracks (proposal)
Track A (the paper's own data): station level on `taxi_data.h5` (266 stations, 4368 x 30 min), features per A-12/A-25,
relations from `all_graph.h5` once their meaning is verified (P18). Track B: zone level from raw TLC (already built).
Neither is taxi level; both are labelled as such.

## Result of the acceptance test for the mirrored taxi_data.h5 (user's run)
Shape (4368, 266) x2; per-slot totals vs our raw-TLC counts: corr 0.9973 at lag 0 (best lag 0) for pick-ups and drop-offs;
kept share of trips 0.881 (their pick-up total 30,735,780 vs our 34,891,690), consistent with CCRNN's 8.42 x 14.45 km box;
their pick-drop gap 3,901 vs ours 5,569. => The file is consistent with the real TLC trips. This is evidence of provenance,
not a byte-identity proof with the Baidu original.
## Meaning of all_graph.h5 matrices (user's run, results/graph_inspect.json)
dis_tt: symmetric, [0,1], diag 1, 27.8% non-zero -> thresholded distance similarity (identical statistics to adj_mx_taxi.pkl[2]).
pcc_tt: correlation with our Pearson matrix of taxi_pick = 1.0000 -> it IS the Pearson correlation of the pick-up series (has negatives, P20).
trans_tt: integer, asymmetric, diag non-zero -> trip counts between stations (direction check pending, scripts/inspect_all_graph.py).
## D12 Two tracks, different jobs
Track A (stations, taxi_data.h5): forecasting accuracy, Table III, baselines.
Track B (TLC zones, real centroids and flows): everything that needs POSITIONS - CLN assignment, boundary nodes, delay (Figs 7-11),
because the 266 stations have no coordinates. Neither is taxi level.

## D13 Status after recovering station coordinates
Track A now has: series (taxi_data.h5), vicinity/features (stations.py), three relation matrices with verified meaning,
and (pending validation, A-29) positions. Everything position-dependent (CLN assignment, boundary nodes, delay Figs 7-11)
can therefore run at STATION level. Still impossible: a per-taxi graph (no taxi ids/positions anywhere in the public data).
See docs/ROADMAP.md for the remaining steps.

## D14 What we decided about the data (summary for the report)
1. Official TLC Apr-Jun 2016 has zone ids only (no coordinates, no taxi id) -> a per-taxi graph is impossible with public data.
2. The authors' own code used a processed file with 266 'virtual stations'; we obtained it from public mirrors and checked it against raw TLC (corr 0.9973, 88.1% of trips inside CCRNN's box).
3. Meaning of the three matrices established from the data (dis = distance kernel, pcc = Pearson of pick-ups, trans = trip counts [destination, origin]).
4. Station coordinates recovered and validated (A-29). Track A (stations) is the main branch; Track B (TLC zones) is kept as a cross-check.
5. Honest label everywhere: results are STATION level, not taxi level.

## D15 Results of the first real-data visual checks (user's run)
Cross-CLN edges on the 0.5 km station graph (934 edges), 2x5 grid (badly balanced: 1 to 56 nodes per cell): fixed 200, k-means 158 (-21%), k-medoids 167 (-16.5%), FCM 174 (-13%). The ordering k-means < k-medoids < FCM and the moderate gain are first indications only; rerun with the 5x2 grid and the size sweep (A-35).
## D16 Order of work from here
(1) build both station graphs + one real forward pass (build_station_graphs.py --smoke); (2) naive baselines on the real test period (floor to beat);
(3) training loop; (4) trained baselines; (5) SC1/SC2/SC3; (6) partition + delay experiments on real positions; (7) Fig. 12 analogue, FL; (8) report.
## D17 Trip-level data (Track C) - open feasibility check
If Apr-Jun 2016 trips WITH coordinates can be obtained (BigQuery public TLC dataset, or archived CSVs), a trip-level graph (node = trip, position = pick-up, destination = drop-off) becomes possible. First test: monthly row counts must equal our profile of the official files (11,927,996 / 11,832,049 / 11,131,645) and most rows must have non-null, non-zero coordinates inside NYC. Until verified, Track A stays the main branch.

## D18 Decision on the data (summary)
Main branch = Track A (266 stations): data complete and verified; nothing more is needed to train, compare baselines, partition, and time.
Track C (trips with coordinates) is now plausible: the user holds a one-day CSV (391,282 rows, the 7 fields the paper lists). Acceptance test = scripts/check_trip_csv.py: the per-date row count must EQUAL the official count (profile JSONs). If it does, scripts/trip_graph_prototype.py builds the paper's taxi-level graph for one time slot and measures the semi-decentralized quantities on it.
TA decision already taken: implement the paper's TEXT (not the authors' notebooks). Advice from other assistants to 'reproduce the authors' station numbers only' or 'fetch Baidu data' is superseded by what we have verified.
## D19 Real-data results so far (user's runs)
Graphs (k=10): connectivity 2,660 edges, proximity 19,596 (in-degree mean 73.7, max 119), destination 2,660, correlation 2,660; no node without incoming edges; weights finite and non-negative. One real forward pass of the untrained model: output (266, 216), finite, 140-218 ms on a laptop CPU (=> roughly 20-35 min per training epoch on CPU; GPU needed). Naive baselines: see P27. Partition numbers: see P26.

## D20 TA meeting: directions for version 2 (v1 frozen at tag v1-paper-baseline, see V1_FREEZE.md)
- Temporal model: replace the LSTM by a Transformer; always compare against an LSTM with the SAME features (time-of-day, day-of-week, longer context).
- Mobility: taxis follow routes. OD-flow forecasting (zone level, from the 34.9 M real trips) is accepted as a START but is considered incomplete. The purpose is to use
  mobility to REDUCE INFERENCE COST and to improve the semi-decentralized scheme (e.g. predictive node-to-cloudlet assignment, anticipating boundary crossings / handovers).
- Spatial model: HetSAGE (SAGEConv per relation). The environment evolves in two ways: new node TYPES (e.g. bikes, buses) and new node COUNTS (e.g. new cars).
- CORRECTION of our earlier wording: Algorithm 1 equals centralized inference exactly only if all cross-CLN messages are delivered each layer. The paper's SC3 (adjacent CLNs only)
  and SC2 (radio range only) differ from SC1 in output AND cost. The real SC1/SC2/SC3 comparison is the first v2 task.
- Improvement target: 'more than 100%' is read as 'at least 2x better' and is defined per benchmark (see the proposal): realistic on weak benchmarks, not on strong ones.

## D21 v2 task 1 started (SC1 / SC2 / SC3 compared as graphs)
Measured without a trained model: share of edges kept per relation, messages per GNN layer, stations left without incoming edges, and the output discrepancy to SC1 (same weights).
Reading guide: SC2 at the paper's 0.1 km is expected to keep almost no edges (P23); SC3 loses only edges between non-adjacent CLNs; the gap between 'adjacent only' and 'if all pairs talk'
message counts is exactly the cost / accuracy trade-off that exact partitioned inference (v1) hides.

## D22 v2 task 1: first real results (user's run, 266 stations, 9 CLNs from the 5x2 grid)
- SC2 (direct radio range) is almost empty at 0.1 km and needs 1-2 km to be useful (P28).
- SC3 (adjacent CLNs) keeps 95-100% of local edges and 82-87% of the long-range correlation edges; saves 5% (full graph) to 21% (leak-free graph) of the messages that exact partitioned inference would send (P29).
- The CLNs are badly balanced (max/mean 2.3-2.8): the fixed grid over Manhattan is a weak baseline and the edge-aware refinement does not rebalance. A load-aware assignment is part of task 5.
- The previous 'output diff 0.000' was a metric failure (P30), fixed.
Next: rerun with --discrepancy (embedding column + grid sweep), then HetSAGE (task 2).
