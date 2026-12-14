"""Mixed fleet demand training and timed dispatch replay on CPU."""
import argparse
import json
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

import numpy as np

if __package__:
    from . import v2_fleet_pilot as pilot
    from .v2_fleet_ipc import DispatchPool
else:
    import v2_fleet_pilot as pilot
    from v2_fleet_ipc import DispatchPool

sys.path.insert(0, str(pilot.ROOT / "src"))
TRAIN_END = 13 * 48
SPEED = np.array([20., 15., 17.])
OUT = pilot.ROOT / "results/mixed_fleet"


def fleet(owner, seed):
    rng = np.random.default_rng(seed)
    position = np.concatenate([rng.choice(np.flatnonzero(owner == g), 60) for g in range(5)])
    kinds = np.concatenate([rng.permutation(np.repeat([0, 1, 2], [42, 6, 12])) for _ in range(5)])
    return position, kinds


def load_data():
    with np.load(pilot.OUT / "requests.npz") as bundle:
        data = dict(bundle)
    with np.load(pilot.OUT / "pretest.npz") as prior:
        np.testing.assert_array_equal(prior["zones"], data["zones"])
        data["trips"] = np.concatenate([prior["trips"], data["trips"]])
    data["starts"] = np.searchsorted(data["trips"][:, 0], np.arange(pilot.END+1) * pilot.STEP)
    demand = np.zeros((pilot.END, len(data["zones"])), np.float32)
    np.add.at(demand, (data["trips"][:, 0] // pilot.STEP, data["trips"][:, 2]), 1)
    data["demand"] = demand
    return data


def history(demand, slot):
    # Eight past observations paired with the prior day's aligned targets.
    from semidec.v2.fleet_model import HISTORY, SCALE
    steps = np.arange(slot-HISTORY, slot)
    phase = (steps + 1) * (2*np.pi/48)
    result = np.empty((demand.shape[1], HISTORY, 4), np.float32)
    result[:, :, 0] = demand[steps].T / SCALE
    result[:, :, 1] = demand[steps + 1 - 48].T / SCALE
    result[:, :, 2] = np.sin(phase)
    result[:, :, 3] = np.cos(phase)
    return result


def replay(data, seed, forecast, dispatch, training=False, verify=False):
    owner, km = data["owner"], data["km"]
    position, kinds = fleet(owner, seed)
    ready = np.zeros(len(position), dtype=np.int64)
    groups = [np.flatnonzero(owner == g) for g in range(5)]
    targets = [np.flatnonzero(abs(owner - g) <= 1) for g in range(5)]
    slots = range(pilot.TEST) if training else range(pilot.TEST, pilot.END)
    snapshots, timings, errors = [], [], []
    served = np.zeros(3, dtype=int)
    distance = np.zeros(3)
    total, moves = 0, 0
    for slot in slots:
        now = slot * pilot.STEP
        start = perf_counter_ns()
        idle_zone = np.where(ready <= now, position, -1)
        if training:
            snapshots.append(idle_zone)
            predicted = data["demand"][slot-48] if slot >= 48 else np.zeros(len(owner))
        else:
            predicted = forecast(slot, idle_zone, kinds)
        predicted_at = perf_counter_ns()
        if training:
            chosen = pilot.decide(position, ready, now, predicted, km, groups, targets)
        else:
            chosen = dispatch(position, ready, now, predicted)
        end = perf_counter_ns()
        if verify and chosen != pilot.decide(position, ready, now, predicted, km, groups, targets):
            raise AssertionError(f"Dispatch mismatch at slot {slot}")
        timings.append((predicted_at-start, end-predicted_at, end-start))
        errors.append(predicted-data["demand"][slot])
        for car, dest in chosen:
            kind = kinds[car]
            length = km[position[car], dest]
            ready[car] = now + int(np.ceil(length / SPEED[kind] * 3600))
            position[car] = dest
            distance[kind] += length
        moves += len(chosen)
        lo, hi = data["starts"][slot:slot+2]
        total += int(hi-lo)
        for pickup, finish, origin, dest in data["trips"][lo:hi]:
            free = np.flatnonzero((position == origin) & (ready <= pickup))
            if free.size:
                car = free[0]
                ready[car], position[car] = finish, dest
                served[kinds[car]] += 1
    if training:
        return np.stack(snapshots), kinds
    error = np.asarray(errors, dtype=float)
    result = dict(requests=total, served=int(served.sum()), served_pct=float(100*served.sum()/total),
                  served_by_type=served.tolist(), moves=moves, empty_km=float(distance.sum()),
                  rmse=float(np.sqrt(np.mean(error**2))), mae=float(np.abs(error).mean()))
    for name, values in zip(("forecast", "dispatch", "total"), np.asarray(timings).T):
        result[name + "_ms"] = np.percentile(values / 1e6, [50, 95]).tolist()
    return result


def train(data, out, epochs):
    import torch
    from semidec.v2.fleet_model import FleetDemand, SCALE
    snapshots, kinds = replay(data, 7, None, None, training=True)
    slots = np.arange(55, pilot.TEST)
    inputs = torch.from_numpy(np.stack([history(data["demand"], t) for t in slots]))
    states = torch.tensor(snapshots[slots], dtype=torch.long)
    types = torch.tensor(kinds, dtype=torch.long).expand(len(slots), -1)
    labels = torch.from_numpy(data["demand"][slots]) / SCALE
    n = int((slots < TRAIN_END).sum())
    for name in ("transformer", "hybrid"):
        torch.manual_seed(7)
        model = FleetDemand(data["km"], name == "hybrid")
        optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
        best = float("inf")
        generator = torch.Generator().manual_seed(19)
        for epoch in range(epochs):
            model.train()
            for idx in torch.randperm(n, generator=generator).split(32):
                optimizer.zero_grad()
                loss = (model(inputs[idx], states[idx], types[idx])-labels[idx]).square().mean()
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                val = model(inputs[n:], states[n:], types[n:]).clamp_min(0)
                rmse = float((val-labels[n:]).square().mean().sqrt() * SCALE)
            if rmse < best:
                best = rmse
                torch.save(dict(weights=model.state_dict(), epoch=epoch+1, validation_rmse=best),
                           out / (name + ".pt"))
        print(name, "validation RMSE", best, flush=True)


def make_forecast(data, name, out):
    import torch
    from semidec.v2.fleet_model import FleetDemand, SCALE
    if name == "profile":
        return lambda slot, idle, kinds: data["profile"][slot % 48]
    model = FleetDemand(data["km"], name in ("hybrid", "compact"))
    compact = name == "compact"
    if compact:
        name = "hybrid"
    checkpoint = torch.load(out / (name + ".pt"), map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["weights"])
    model.eval()

    if compact:
        model.cache_messages()

    @torch.inference_mode()
    def forecast(slot, idle, kinds):
        seq = torch.from_numpy(history(data["demand"], slot))[None]
        pred = model(seq, torch.as_tensor(idle, dtype=torch.long)[None],
                     torch.as_tensor(kinds, dtype=torch.long)[None])
        return (pred[0].clamp_min(0) * SCALE).numpy()
    return forecast


def compare_cache(data, seed):
    models = [make_forecast(data, name, OUT) for name in ("hybrid", "compact")]
    samples = [[], []]
    max_error = 0.
    changed = 0

    def paired(slot, idle, kinds):
        nonlocal max_error, changed
        outputs = [None, None]
        for i in ((0, 1) if slot % 2 else (1, 0)):
            start = perf_counter_ns()
            outputs[i] = models[i](slot, idle, kinds)
            samples[i].append((perf_counter_ns() - start) / 1e6)
        max_error = max(max_error, float(np.max(np.abs(outputs[0] - outputs[1]))))
        changed += int(np.any(np.rint(outputs[0]) != np.rint(outputs[1])))
        return outputs[0]

    with DispatchPool("adjacent_one", data["owner"], data["km"]) as pool:
        replay(data, seed, paired, pool)
    return dict(seed=seed, rounds=len(samples[0]), max_abs_error=max_error,
                changed_rounded_rounds=changed,
                hybrid_ms=np.percentile(samples[0], [50, 95]).tolist(),
                compact_ms=np.percentile(samples[1], [50, 95]).tolist())


def main():
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", action="store_true", help="Replay only the compact model on both dispatchers")
    parser.add_argument("--compare-cache", action="store_true", help="Pair graph inference on identical states")
    parser.add_argument("--train", action="store_true", help="Retrain both models before replay")
    parser.add_argument("--verify", action="store_true", help="Check all decisions outside the timer")
    parser.add_argument("--out", type=Path, default=OUT / "mixed_run.json")
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 19, 31])
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = load_data()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.train:
        train(data, OUT, 20)
    if args.compare_cache:
        runs = [compare_cache(data, seed) for seed in args.seeds]
        path = args.out if args.out != OUT / "mixed_run.json" else OUT / "cache_run.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(runs, indent=2), encoding="utf-8")
        print(runs)
        return
    names = ("compact",) if args.compact else ("profile", "transformer", "hybrid")
    models = {name: make_forecast(data, name, OUT) for name in names}
    scenarios = [(name, "adjacent_one") for name in models] + [(names[-1], "proposals")]
    report = dict(platform=platform.platform(), torch=str(torch.__version__), numpy=np.__version__,
                  verified=args.verify, type_order=["taxi","bike","bus"], percentiles=[50,95], runs=[])
    for i, seed in enumerate(args.seeds):
        rotation = i % len(scenarios)
        for name, mode in scenarios[rotation:] + scenarios[:rotation]:
            with DispatchPool(mode, data["owner"], data["km"]) as pool:
                run = replay(data, seed, models[name], pool, verify=args.verify)
            report["runs"].append(dict(model=name, mode=mode, seed=seed, **run))
            print(seed, name, mode, run, flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
