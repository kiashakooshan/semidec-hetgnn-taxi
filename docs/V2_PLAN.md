# Version 2 plan (branch v2-extensions; v1 frozen at tag v1-paper-baseline)

Directions from the TA meeting: Transformer instead of LSTM; mobility (OD flows as a start) used to cut inference cost and improve the semi-decentralized
scheme; HetSAGE for an evolving environment (new node TYPES and new node COUNTS); fair comparison with ablations; target 'at least 2x' defined per benchmark.

| # | Task | New modules | Status |
|---|------|-------------|--------|
| 1 | SC1 / SC2 / SC3 as graphs: edge coverage, messages per layer, output discrepancy | `v2/scenarios.py`, `v2/scenarios_torch.py`, `scripts/v2_compare_scenarios.py` | RESULTS IN (structural, D22); embedding discrepancy + grid sweep added; trained-weights rerun pending |
| 2 | HetSAGE layer (SAGEConv per relation) + inductive tests (unseen nodes, new node counts) | `v2/hetsage.py` | next |
| 3 | Transformer temporal module with time-of-day / day-of-week features and a longer context; ablation vs LSTM with the SAME features | `v2/temporal_transformer.py` | next |
| 4 | OD-flow tensors per 30-min slot at zone level (34.9 M real trips) + OD forecasting model | `v2/od.py` | planned |
| 5 | Predictive node-to-CLN assignment using mobility (anticipate boundary crossings, fewer handovers / messages) | `v2/predictive_assignment.py` | planned |
| 6 | Evolving-environment protocol: S1 unseen stations, S2 churn over time, S4 new node type (bikes) | `v2/evolving.py` | planned |
| 7 | Training loop, 3 seeds, strong classical baseline (gradient boosting), trained baselines | shared | needs GPU |

Rule: v1 files are not edited; every v2 result is labelled with the version and compared against the v1 hetGNN-LSTM and the naive baselines.
