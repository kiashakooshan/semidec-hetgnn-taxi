# Conformance: paper item -> our code -> status

Status key: **F** faithful | **F+A** faithful with an assumption the paper leaves open (see ASSUMPTIONS.md) |
**D** deliberate deviation (forced by data) | **N** not implemented yet | **X** outside the paper (our addition).
"Check" says what verifies it today; unit tests verify OUR reading of the paper, not the paper's results.

| Paper item | Code | Status | Check |
|---|---|---|---|
| Sec. III-A: centralized / decentralized / semi-decentralized (Fig. 2) | `inference/partitioned.py` (centralized, partitioned) | F for centralized + semi; N for per-taxi decentralized protocol | exactness tests; real torch model equals partitioned (1e-10) |
| Eq. (1) A_c road connectivity | - | D: no road data per station; proxy `trans_tt` (A-26) | not built yet (N) |
| Eq. (2) A_p proximity (dist < thp) | `dis_tt` (2 km kernel) | D: thp not given by the paper | meaning verified on data |
| Eq. (3) A_d destination similarity | planned from rows of `trans_tt` | D / N | - |
| Eq. (4) mapping F, features of Fig. 4 (demand block then supply block) | `data/stations.py` | F+A: vicinity = 9 nearest stations (A-12), P=Q=12 (A-10) | hand tests on layout, windows, splits |
| Eq. (5)-(7), Fig. 5 hetGNN-LSTM, Table II | `model/hetgnn_lstm.py` | F+A: sum aggregator, time handling, hidden sizes (A-17..A-20) | shape, gradient, formula tests vs dense math |
| Theorem 1, Eq. (8), Appendix | `delay/theorem1.py` | F (both printed forms) - paper inconsistent (P1-P4) | hand values on Fig. 15 graph; cubic sum test |
| Algorithm 1 | `inference/partitioned.py` | F | exact equality with centralized; message counts by hand |
| Eq. (9), Algorithm 2, k-means on the boundary region | `partition/assignment.py` | F+A: region definition (A-07..A-09) | invariants + toy graph; Fig. 3 visual |
| Fig. 11 clustering criteria (k-medoids, FCM) | `partition/clustering.py` | F | hand tests; failure case documented (P15) |
| Sec. III-C-3 complexity analysis | - | N (analytic); P17 notes L^2 vs linear | - |
| Sec. IV-B / Fig. 7 delay vs hops | bounds only | F+A: no 'actual' curve (A-22) | `make_visual_checks.py` fig5 |
| Sec. IV-D / Fig. 8-9 inference time | `delay/scenarios.py`, `benchmark.py` | F+A: A-21..A-24; t_cln swept | hand-computed delays |
| Table III accuracy, baselines | - | N | needs training + baselines |
| Fig. 12 generalizability | - | N (planned analogue on subsets of stations) | - |
| Fig. 13-14 federated training | `federated/fedavg.py` | F for averaging; N for training loop | hand tests |
| Metrics RMSE / MAE / MAPE | `metrics.py` | F+A: MAPE ignores zero targets (A-05) | hand tests |

| Fig. 3 / Sec. III: taxi-level graph (nodes = taxis) | `data/trips.py`, `scripts/trip_graph_prototype.py` | F+A for one slot (node = trip; thp, thd swept; no road relation) | waits for trip CSV check |
| (extension) edge-aware refinement of Algorithm 2 | `assignment.refine_assignment` | X | hand tests + real-graph measurement |

## Outside the paper (our additions, all labelled)
Track B zone pipeline (`data/aggregate.py`, `data/zones.py`); checks of the mirrored station file (`compare.py`);
meaning of the 3 matrices (`graph_inspect.py`); recovered station coordinates + validation (`station_coords.py`,
`validate_station_coordinates.py`); split / normalization rules (A-27, A-28); leakage-free ablation plan (P21);
visual checks (`make_visual_checks.py`); documentation of every paper inconsistency (PAPER_ISSUES.md).

## What the tests do NOT show
That the model predicts well, that the paper's numbers are right, that our assumptions are what the authors did,
or that code behaves on real-size data. These need the visual checks, the real-data runs and the trained model.
