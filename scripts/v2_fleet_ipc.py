"""Time a dispatcher from state routing through receipt of its last action on one host."""
import argparse
from contextlib import ExitStack
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

import numpy as np

if __package__:
    from . import v2_fleet_pilot as pilot
else:
    import v2_fleet_pilot as pilot


def worker(channel, left, right, group, owner, km, profile=False):
    samples = []
    members = np.flatnonzero(owner == group)
    targets = np.flatnonzero(np.abs(owner - group) <= 1)
    neighbors = [(link, idx) for link, idx in ((left, group-1), (right, group+1)) if link is not None]
    channel.send("ready")
    while True:
        state = channel.recv()
        if state is None:
            break
        if isinstance(state, str) and state == "profile":
            channel.send(samples)
            continue
        ids, positions, ready, now, expected = state
        idle = np.flatnonzero(ready <= now)
        balance = np.bincount(positions[idle], minlength=len(owner))
        balance[members] -= np.rint(expected).astype(int)
        if profile:
            t0 = perf_counter_ns()
        for link, _ in neighbors:
            link.send(balance[members])
        for link, neighbor in neighbors:
            balance[owner == neighbor] = link.recv()
        if profile:
            t1 = perf_counter_ns()
        # The preceding owner passes updated deficits for overlapping targets.
        if left is not None:
            indices, updated = left.recv()
            balance[indices] = updated
        if profile:
            t2 = perf_counter_ns()
        moves = pilot.assign_surplus(positions, idle, balance, km, [members], [targets])
        if profile:
            t3 = perf_counter_ns()
        if right is not None:
            shared = targets[owner[targets] >= group]
            right.send((shared, balance[shared]))
        if profile:
            samples.append((t1-t0,t2-t1,t3-t2,perf_counter_ns()-t3))
        channel.send([(int(ids[car]), zone) for car, zone in moves])


def single_adjacent_worker(channel, owner, km, profile=False):
    samples = []
    groups = [np.flatnonzero(owner == g) for g in np.unique(owner)]
    targets = [np.flatnonzero(abs(owner - g) <= 1) for g in np.unique(owner)]
    channel.send("ready")
    while True:
        state = channel.recv()
        if state is None:
            return
        if isinstance(state, str) and state == "profile":
            channel.send(samples)
            continue
        ids, positions, ready, now, expected = state
        if profile:
            start = perf_counter_ns()
        moves = pilot.decide(positions, ready, now, expected, km, groups, targets)
        if profile:
            samples.append((0,0,perf_counter_ns()-start,0))
        channel.send([(int(ids[car]), zone) for car, zone in moves])


def proposal_worker(channel, members, targets, km):
    channel.send("ready")
    while True:
        state = channel.recv()
        if state is None:
            return
        ids, origins, deficits = state
        balance = np.zeros(len(km), dtype=int)
        balance[targets] = deficits
        idle = np.arange(len(ids))
        moves = pilot.assign_surplus(np.asarray(origins, dtype=int), idle, balance, km, [members], [targets])
        channel.send([(ids[car], dest) for car, dest in moves])


class DispatchPool:
    def __init__(self, mode, owner, km, profile=False):
        self.profile = profile
        self.router_samples = []
        self.parallel = mode == "proposals"
        if self.parallel and profile:
            raise ValueError("The proposal benchmark uses its own conflict counters")
        self.replans = 0
        self.rounds = 0
        self.single_adjacent = mode == "adjacent_one"
        self.zone_owner = owner
        self.owner = np.zeros_like(owner) if mode == "central" or self.single_adjacent else owner
        self.groups = np.unique(self.owner)
        self.stack = ExitStack()
        self.channels = []
        self.processes = []
        self.km = km
        if self.parallel:
            self.members = [np.flatnonzero(owner == g) for g in self.groups]
            self.targets = [np.flatnonzero(abs(owner - g) <= 1) for g in self.groups]

    def __enter__(self):
        ctx = mp.get_context("spawn")
        def pipe():
            ends = ctx.Pipe()
            for end in ends:
                self.stack.callback(end.close)
            return ends
        try:
            links = [] if self.parallel else [pipe() for _ in self.groups[1:]]
            for idx in self.groups:
                parent, child = pipe()
                left = links[idx-1][1] if idx and links else None
                right = links[idx][0] if idx < len(links) else None
                if self.parallel:
                    process = ctx.Process(target=proposal_worker,
                                          args=(child, self.members[idx], self.targets[idx], self.km))
                elif self.single_adjacent:
                    process = ctx.Process(target=single_adjacent_worker, args=(child,self.zone_owner,self.km,self.profile))
                else:
                    process = ctx.Process(target=worker, args=(child,left,right,idx,self.owner,self.km,self.profile))
                process.start()
                self.processes.append(process)
                self.channels.append(parent)
                child.close()
            for ends in links:
                for end in ends:
                    end.close()
            for channel in self.channels:
                if self.receive(channel) != "ready":
                    raise RuntimeError("Worker failed to initialize")
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    @staticmethod
    def receive(channel):
        if not channel.poll(60):
            raise TimeoutError("Fleet worker did not respond within 60 seconds")
        return channel.recv()

    def proposals(self, position, ready, now, expected):
        idle = np.flatnonzero(ready <= now)
        balance = np.bincount(position[idle], minlength=len(expected)) - np.rint(expected).astype(int)
        owners = self.owner[position[idle]]
        for group, channel in enumerate(self.channels):
            ids = idle[owners == group]
            channel.send((ids.tolist(), position[ids].tolist(), balance[self.targets[group]].tolist()))

        # Earlier owners can only reduce deficits. A proposal that still fits
        # therefore has the exact same greedy choices as a sequential run.
        self.rounds += 1
        actions = []
        for group, channel in enumerate(self.channels):
            proposed = self.receive(channel)
            trial = balance.copy()
            for _, dest in proposed:
                trial[dest] += 1
                if trial[dest] > 0:
                    self.replans += 1
                    proposed = pilot.assign_surplus(position, idle, balance, self.km,
                                                    [self.members[group]], [self.targets[group]])
                    break
            else:
                balance = trial
            actions.extend(proposed)
        return actions

    def __call__(self, position, ready, now, expected):
        if self.parallel:
            return self.proposals(position, ready, now, expected)
        if self.profile:
            start = perf_counter_ns()
        territory = self.owner[position]
        for group, channel in zip(self.groups, self.channels):
            ids = np.flatnonzero(territory == group)
            channel.send((ids,position[ids],ready[ids],now,expected[self.owner == group]))
        if self.profile:
            sent = perf_counter_ns()
        moves = [move for channel in self.channels for move in self.receive(channel)]
        if self.profile:
            done = perf_counter_ns()
            self.router_samples.append((sent-start, done-sent))
        return moves

    def profile_report(self):
        def summarize(rows, names):
            values = np.asarray(rows) / 1e6
            return {name: dict(mean_ms=float(column.mean()), p50_ms=float(np.median(column)),
                               p95_ms=float(np.percentile(column, 95)))
                    for name, column in zip(names, values.T)}
        workers = []
        for channel in self.channels:
            channel.send("profile")
            rows = self.receive(channel)
            if len(rows) != len(self.router_samples):
                raise RuntimeError("Incomplete profile")
            workers.append(summarize(rows, ("neighbor_exchange","reservation_receive","assignment","reservation_send")))
        return dict(rounds=len(self.router_samples), router=summarize(self.router_samples, ("route_and_send","receive_actions")), workers=workers)


    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                for channel in self.channels:
                    channel.send(None)
        finally:
            for process in self.processes:
                if exc_type is None:
                    process.join(3)
                if process.is_alive():
                    process.terminate()
                process.join()
                process.close()
            self.stack.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Compare every action list with the single-process pilot outside the timed section")
    parser.add_argument("--out", type=Path, default=pilot.OUT/"ipc.json")
    parser.add_argument("--control", action="store_true", help="Compare one and five workers under the same adjacent policy")
    parser.add_argument("--profile", action="store_true", help="Collect per-worker phase times outside the response payload")
    parser.add_argument("--compare-proposals", action="store_true",
                        help="Compare one worker, ordered IPC and simultaneous proposals")
    args = parser.parse_args()
    if args.compare_proposals and (args.profile or args.control):
        parser.error("Run --compare-proposals separately from --control and --profile")
    bundle = pilot.OUT/"requests.npz"
    with np.load(bundle) as archive:
        data = dict(archive)
    report = dict(platform=platform.platform(), python=platform.python_version(), numpy=np.__version__,
                  cpu_count=os.cpu_count(), start_method="spawn", verified=args.verify, runs=[])
    for n, seed in enumerate([7,19,31]):
        modes = ["adjacent_one" if args.control else "central", "adjacent"]
        if args.compare_proposals:
            modes = ["adjacent_one", "adjacent", "proposals"]
            modes = modes[n:] + modes[:n]
        elif n % 2:
            modes.reverse()
        for mode in modes:
            with DispatchPool(mode,data["owner"],data["km"],profile=args.profile) as pool:
                policy = "central" if mode == "central" else "adjacent"
                record = pilot.simulate(data,policy,seed,dispatcher=pool,verify=args.verify)
                if pool.parallel:
                    record.update(replans=pool.replans, proposals=pool.rounds * len(pool.groups))
                if args.profile:
                    record["profile"] = pool.profile_report()
                report["runs"].append(dict(policy=mode,**record))
                print(mode, {k: v for k, v in record.items() if k != "profile"}, flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()
