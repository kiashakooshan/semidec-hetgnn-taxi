"""One-machine zone-level dispatch benchmark. Time is seconds since June 1, 2016."""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter_ns
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/fleet_pilot"
STEP = 1800
TEST = 16 * 48
END = 30 * 48


def prepare(raw, bundle, training_bundle=None):
    import pyarrow.parquet as pq
    old = json.loads((ROOT / "results/od_pilot/pilot.json").read_text())
    if hashlib.file_digest(raw.open("rb"), "sha256").hexdigest() != old["inputs_sha256"]["nyc-06.parquet"]:
        raise ValueError("Expected the June 2016 TLC Yellow parquet from the OD pilot")
    pairs = np.array(old["pairs"])
    zones = np.unique(pairs)
    allowed = np.zeros((266, 266), bool)
    allowed[pairs[:, 0], pairs[:, 1]] = True
    records = []
    for batch in pq.ParquetFile(raw).iter_batches(columns=["tpep_pickup_datetime", "tpep_dropoff_datetime", "PULocationID", "DOLocationID"]):
        start, finish = [(batch.column(j).to_numpy().astype("datetime64[s]") - np.datetime64("2016-06-01", "s")).astype(int) for j in (0, 1)]
        src, dst = [batch.column(j).to_numpy() for j in (2, 3)]
        ok = (start >= 0) & (start < END*STEP) & (finish > start) & allowed[src, dst]
        records.append(np.column_stack((start[ok], finish[ok], np.searchsorted(zones, src[ok]), np.searchsorted(zones, dst[ok]))).astype("int32"))
    trips = np.concatenate(records)
    trips = trips[np.argsort(trips[:, 0], kind="stable")]
    train = trips[trips[:, 0] < TEST*STEP]
    if training_bundle is not None:
        np.savez_compressed(training_bundle, trips=train, zones=zones)
    profile = np.zeros((48, len(zones)))
    np.add.at(profile, (train[:, 0] // STEP % 48, train[:, 2]), 1)
    profile /= TEST // 48
    with (ROOT / "data/external/station_to_tlc_zone_external.csv").open() as f:
        rows = list(csv.DictReader(f))
    coords = np.array([np.mean([[float(r["lat"]), float(r["lon"])] for r in rows if int(r["LocationID"]) == z], axis=0) for z in zones])
    north, east = coords.T * np.array([[111.2], [111.2 * np.cos(np.deg2rad(coords[:, 0].mean()))]])
    km = np.hypot(north[:,None]-north, east[:,None]-east)
    owner = np.empty(len(zones), int)
    for group, members in enumerate(np.array_split(np.argsort(north), 5)):
        owner[members] = group
    np.savez_compressed(bundle, trips=trips[trips[:, 0] >= TEST*STEP], profile=profile, km=km, owner=owner, zones=zones)


def decide(position, ready, now, expected, km, groups, destinations=None):
    """Each dispatcher assigns its surplus idle cars to deficits within its territory."""
    idle = np.flatnonzero(ready <= now)
    balance = np.bincount(position[idle], minlength=len(expected)) - np.rint(expected).astype(int)
    return assign_surplus(position, idle, balance, km, groups, destinations)


def assign_surplus(position, idle, balance, km, groups, destinations=None):
    chosen = []
    for idx, members in enumerate(groups):
        targets = members if destinations is None else destinations[idx]
        for origin in members[balance[members] > 0]:
            cars = idle[position[idle] == origin]
            near = targets[np.argsort(km[origin, targets])]
            available = min(len(cars), balance[origin])
            for dest in near[balance[near] < 0]:
                count = min(available, -balance[dest])
                chosen.extend((int(car), int(dest)) for car in cars[available-count:available])
                available -= count
                balance[dest] += count
                if not available:
                    break
    return chosen


def simulate(data, policy, seed, dispatcher=None, verify=False):
    trips, profile, km, owner = (data[k] for k in ("trips", "profile", "km", "owner"))
    rng = np.random.default_rng(seed)
    position = np.concatenate([rng.choice(np.flatnonzero(owner == g), 60) for g in range(5)])
    ready = np.zeros(len(position), dtype=int)
    groups = [np.arange(len(owner))] if policy == "central" else [np.flatnonzero(owner == g) for g in range(5)]
    destinations = [np.flatnonzero(np.abs(owner - g) <= 1) for g in range(5)] if policy == "adjacent" else None
    starts = np.searchsorted(trips[:,0], np.arange(TEST,END+1)*STEP)
    elapsed, served, empty_km, moves = [], 0, 0., 0
    for i, slot in enumerate(range(TEST, END)):
        now = slot * STEP
        tic = perf_counter_ns()
        expected = profile[slot % 48]
        if dispatcher is None:
            chosen = [] if policy == "stay" else decide(position, ready, now, expected, km, groups, destinations)
        else:
            chosen = dispatcher(position, ready, now, expected)
        elapsed.append((perf_counter_ns()-tic)/1e6)
        if verify and chosen != decide(position, ready, now, expected, km, groups, destinations):
            raise AssertionError(f"Action mismatch, {policy=} {seed=} {slot=}")
        for car, dest in chosen:
            dist = km[position[car], dest]
            ready[car] = now + int(np.ceil(dist / 20 * 3600))
            position[car] = dest
            empty_km += dist
        moves += len(chosen)
        for start, finish, src, dst in trips[starts[i]:starts[i+1]]:
            free = np.flatnonzero((position == src) & (ready <= start))
            if len(free):
                car = free[0]
                position[car], ready[car] = dst, finish
                served += 1
    return dict(seed=seed, requests=len(trips), served=served, served_pct=100*served/len(trips), repositionings=moves, empty_km_proxy=round(empty_km,2), decision_ms_p50=round(float(np.median(elapsed)),4), decision_ms_p95=round(float(np.percentile(elapsed,95)),4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", type=Path)
    parser.add_argument("--dir", type=Path, default=OUT)
    args = parser.parse_args()
    args.dir.mkdir(parents=True, exist_ok=True)
    bundle = args.dir / "requests.npz"
    if args.prepare:
        prepare(args.prepare, bundle)
    with np.load(bundle) as f:
        data = dict(f)
    results = {p: [] for p in ("stay", "central", "local", "adjacent")}
    for i, seed in enumerate((7,19,31)):
        for p in np.roll(list(results), i):
            results[p].append(simulate(data, p, seed))
    report = dict(platform=platform.platform(), numpy=np.__version__, seeds=[7,19,31], per_policy=results)
    (args.dir/"timing.json").write_text(json.dumps(report,indent=2))
    for p, records in results.items():
        print(p, {key: round(np.mean([r[key] for r in records]),4) for key in records[0] if key != "seed"})
