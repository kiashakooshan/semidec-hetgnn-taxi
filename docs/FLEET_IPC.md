# Fleet dispatch with operating-system pipes

Extract at project root beside pyproject.toml. The ZIP supplies the matching fleet pilot helper and the compact June replay. A project with only Task 1b can run this benchmark without the previous pilot ZIP. If you have edited scripts/v2_fleet_pilot.py locally, keep a copy and merge your changes. No raw HDF5, GPU, or internet download is needed for replay. Activate the existing project environment; the replay uses Python and NumPy, and pytest runs the tests.

Run these commands in PowerShell or Git Bash from the project root:

    python -m pytest -q tests/test_fleet_pilot.py tests/test_fleet_ipc.py
    python -m pytest -q
    python scripts/v2_fleet_ipc.py --verify --out results/fleet_pilot/ipc_verified.json
    python scripts/v2_fleet_ipc.py --out results/fleet_pilot/ipc_windows.json

The first command should pass five tests. The complete suite depends on which version of the project you extracted into. The third command checks the complete ordered list of (vehicle, destination) pairs at every half-hour against the original in-process dispatch for the corresponding policy. The last command times the same runs without reference checks. Send ipc_windows.json and the pytest summary. Machine-dependent timings do not have a fixed pass threshold.

Both policies use one state router. The central policy has one persistent spawned worker. The adjacent policy has five persistent workers, a separate pipe to each adjacent worker, and one pipe per worker to the router. Each state snapshot is split by current vehicle territory. Workers exchange initial zone surpluses with immediate neighbors. In fixed owner order, each sends the updated overlaps downstream, so two owners cannot reserve the same deficit twice. No fleet-wide deficit vector is shared between processes. Fixed order preserves the pilot's reservation decisions but introduces waiting. All workers run on the same host. This benchmark times state routing, serialization, interprocess transfers, reservation/decision computation and return of the last action. It excludes worker startup, trip simulation, learned-model inference, physical network delay and vehicle travel. Forecasts are historical slot means. Each run covers 672 dispatch rounds on 317,473 observed rides over 32 OD pairs. Values in the supplied Linux reports are reference observations, not Windows acceptance thresholds.
