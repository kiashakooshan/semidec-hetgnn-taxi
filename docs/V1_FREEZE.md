# Version 1 (paper baseline) - frozen state

Tag: `v1-paper-baseline`.  Everything below is the state of the repository when the TA asked for the extensions (Transformer, HetSAGE, evolving graphs).
Do not edit these files in the v2 work; v2 goes to branch `v2-extensions` in NEW modules (`model/v2_*`, `graph/v2_*`, ...).

## Restore v1 at any time
    git checkout v1-paper-baseline          # read-only view of v1
    git checkout -b v1-hotfix v1-paper-baseline   # if a v1 fix is ever needed

## What v1 contains (all tested; expected `pytest`: 102 passed on the user's machine, 89 passed + 3 skipped without torch)
- metrics, Theorem 1 bounds (both printed forms), partitions (grid, Algorithm 2 with k-means / k-medoids / FCM, edge-aware refinement [extension]),
  Algorithm 1 (partitioned inference), hetGNN-LSTM (Table II), server-free FedAvg, delay scenarios + benchmark timings.
- Real data: zone counts (34,891,690 trips), 266-station dataset (3001 / 661 / 661 samples), recovered + validated station coordinates,
  two station graph variants (full, leak-free), naive baselines, trip-level CSV tools, visual checks.

## Key numbers frozen in v1
- Naive baselines on the real test split: persistence RMSE 26.54 / MAE 13.52; same time yesterday 16.19 / 8.06; time-of-day profile 14.46 / 7.43.
- Real forward pass of the untrained model: (266, 216), finite, 140-218 ms per sample on a laptop CPU.
- Partition (0.5 km graph, 934 edges): cross-CLN edges fixed vs k-means: 5x2 153 -> 118; 3x3 119 -> 100; 5x5 231 -> 228; 8x8 363 -> 351.

## Not in v1
No trained model, no trained baselines, no SC1/SC2/SC3 accuracy table, no trip-level results, no Transformer, no GraphSAGE.

## Known wording correction (v1 docs)
Algorithm 1 equals centralized inference EXACTLY only when every cross-CLN message is delivered at every layer. The paper's SC3 exchanges messages only between
ADJACENT CLNs and its SC2 only within radio range, so SC1 / SC2 / SC3 differ in output and cost (see D20 and `test_three_cloudlets_and_pruned_non_adjacent_edges`).
