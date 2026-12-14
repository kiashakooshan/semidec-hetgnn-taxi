import unittest

import numpy as np

from scripts.v2_fleet_ipc import DispatchPool
from scripts.v2_fleet_pilot import decide


class DispatchPoolTest(unittest.TestCase):
    def check_mode(self, mode):
        owner = np.arange(10) // 2
        km = np.abs(np.arange(10)[:, None] - np.arange(10))
        position = np.array([0, 0, 4, 4, 4, 8, 8, 9])
        ready = np.array([0, 0, 0, 0, 20, 0, 1, 0])
        groups = [np.arange(10)] if mode == "central" else [np.flatnonzero(owner == g) for g in range(5)]
        targets = None if mode == "central" else [np.flatnonzero(abs(owner-g) <= 1) for g in range(5)]
        with DispatchPool(mode, owner, km) as pool:
            for now, demand in [(0, [0,0,0,2,0,0,0,2,0,0]), (30, [0,1,0,1,0,3,0,1,0,0]), (31, [0]*10)]:
                expected = np.array(demand)
                moves = pool(position, ready, now, expected)
                self.assertEqual(moves, decide(position, ready, now, expected, km, groups, targets))
                self.assertEqual(len(moves), len({car for car, _ in moves}))

    def test_central_spawn(self):
        self.check_mode("central")

    def test_adjacent_reservations_and_empty_territories(self):
        self.check_mode("adjacent")

    def test_adjacent_policy_single_worker(self):
        self.check_mode("adjacent_one")

    def test_parallel_proposals(self):
        self.check_mode("proposals")

    def test_conflicting_proposals_preserve_car_ids_and_redirect(self):
        owner = np.arange(5)
        km = np.abs(owner[:, None] - owner)
        position = np.array([0, 2, 2])
        ready = np.zeros(3)
        expected = np.array([0, 1, 0, 2, 0])
        with DispatchPool("proposals", owner, km) as pool:
            self.assertEqual(pool(position, ready, 0, expected), [(0, 1), (1, 3), (2, 3)])
            self.assertEqual(pool.replans, 1)
            self.assertEqual(pool(position, ready + 1, 0, expected), [])
            self.assertEqual(pool.rounds, 2)
