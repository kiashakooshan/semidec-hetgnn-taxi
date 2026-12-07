# Roadmap (v1 frozen; v2 directions in DECISIONS D20)

| # | Step | Needs | Status |
|---|------|-------|--------|
| 0 | Metrics, Theorem 1 bounds, delay accounting, partition (grid/k-means/k-medoids/FCM), Algorithm 1 (exact), hetGNN-LSTM, FedAvg | - | DONE, 76+ tests |
| 1 | Real data: raw TLC zone counts (Track B), station series + features + splits (Track A) | - | DONE |
| 2 | Meaning of dis_tt / pcc_tt / trans_tt (+ orientation) | - | DONE (P18, P20-P22) |
| 3 | Station coordinates validated | scripts/validate_station_coordinates.py | DONE (accepted, A-29) |
| 3b | Visual checks | scripts/make_visual_checks.py | DONE; rerun with 5x2 grid + sweep |
| 3c | Conformance audit paper -> code | docs/CONFORMANCE.md | DONE |
| 4 | Station graph builder (A-26, A-31..A-34) + one real forward pass | scripts/build_station_graphs.py --smoke | DONE (both variants OK) |
| 4b | Naive baselines on the real test period | scripts/naive_baselines.py | DONE (P27) |
| 4c | Trip-level data check + one-slot taxi graph prototype | scripts/check_trip_csv.py, trip_graph_prototype.py | CODE READY, waiting for user run |
| 4d | Edge-aware refinement of the assignment (extension) | assignment.refine_assignment | DONE, measured on real graph by make_visual_checks.py |
| 5 | Training/eval loop: batches, MSE, Adam (Table II), early stopping, RMSE/MAE/MAPE(%) in counts | GPU for speed | TODO |
| 6 | Baselines DCRNN / Graph WaveNet / CCRNN on the same splits | reference code (GitHub) | TODO |
| 7 | Table III analogue: SC1 full graph, SC2 100 m, SC3 CLN partition | steps 4-5 | TODO |
| 8 | Delay Figs 7-11 with real positions, measured timings, t_cln sweep | step 3 | TODO |
| 9 | Fig 12 analogue (train on subsets of stations, test on all), FL Figs 13-14 | step 5 | TODO |
| 10 | Report: every deviation from the paper (docs/PAPER_ISSUES.md, ASSUMPTIONS.md) | all | TODO |

Not possible with public data: a taxi-level graph (individual taxis with positions/destinations).
