# June mixed-fleet pilot

Extract at project root after the fleet IPC updates. The archive contains a compatible dispatcher, both trained CPU checkpoints and the two replay bundles. Use the existing NumPy, torch and torch-geometric environment. Reference environment: Python 3.12, torch 2.8.0 CPU, PyG 2.8.1. Run from the directory containing pyproject.toml.

    python -m pytest -q tests/test_mixed_fleet.py tests/test_fleet_pilot.py tests/test_fleet_ipc.py
    python scripts/v2_mixed_fleet.py --verify --out results/mixed_fleet/windows.json
    python scripts/v2_mixed_fleet.py --compare-cache --out results/mixed_fleet/cache_windows.json
    python scripts/v2_mixed_fleet.py --compact --verify --out results/mixed_fleet/compact_windows.json

--train retrains both checkpoints in place, then runs replay. Default replay uses supplied weights. To regenerate both bundles from the official June 2016 TLC Yellow parquet with PyArrow, call scripts.v2_fleet_pilot.prepare(raw_path, requests_path, pretest_path) with pathlib.Path arguments. It requires the OD pilot pair list and hashes in results/od_pilot/pilot.json and the original station-to-zone CSV. Verify reads each dispatcher's ordered decisions against the greedy reference outside the timer. Each total_ms, dispatch_ms and forecast_ms array gives [median, 95th percentile] for 672 rounds per seed. Total is timed directly.

## What the comparison measures

The same 32 directed OD pairs selected before the test supply June pickup requests. June 1–13 supply training data after 55 warmup slots, 14–16 select the best of 20 epochs by pickup RMSE, and 17–30 supply test requests. The historical slot baseline uses all 16 pretest days as in the pilot. Each prediction reads only previous pickups, aligned prior-day counts, calendar features and current idle state. The simulated system observes all incoming requests including missed ones. Training states come from a prior-day dispatch policy and seed 7. The learned models share the temporal design and use one training seed each. Replay seeds 7, 19 and 31 change vehicle assignment and starting locations. They are not independent model fits. Test replays start with fresh fleets.

Each center starts with 42 taxis, 6 bikes and 12 buses. Type is fixed per simulated vehicle. Assumed empty speeds in km/h are 20, 15 and 17. A rider can use any available vehicle in the zone. Each request uses one vehicle for the recorded taxi duration. This is a synthetic type experiment without bus schedules, bicycle-specific trips, actual empty trajectories or multi-passenger pooling. Estimated empty km use straight-line distances. The score applies to the selected OD subset.

The Transformer is shared across zones. The hybrid adds a residual HetSAGE block over three nearest zones and dynamic idle vehicle edges per type. Counts enter as separate node features. This comparison changes both model architecture and available information. Forecasting runs once in the parent on one CPU thread. The single dispatcher and five proposal workers share one adjacency policy. IPC, graph construction and prediction are included in total time. No physical network delay is modeled. These are local decision times.

The compact implementation caches the learned message of each vehicle type because vehicles of the same type have identical source features under mean aggregation. Counts and presence are updated every round. Per-vehicle input changes require rethinking this optimization. --compare-cache alternates forward order on each identical snapshot and records all rounds with changed rounded forecasts. Check this count and the service outcomes before interpreting speed. Small floating-point discrepancies are possible. --compact measures the complete optimized pipeline in a separate replay.
