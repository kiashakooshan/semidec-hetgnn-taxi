import unittest
import numpy as np
from scripts.v2_fleet_pilot import decide


class FleetDecisionTest(unittest.TestCase):
    def test_available_surplus_and_local_boundary(self):
        positions = np.array([0, 0, 0, 1])
        ready = np.array([0, 0, 100, 0])
        demand = np.array([1, 1, 2])
        km = np.array([[0, 1, 2], [1, 0, 1], [2, 1, 0]])
        inputs = positions, ready, 0, demand, km
        moves = decide(*inputs, [np.arange(3)])
        self.assertEqual(len(moves), 1)
        car, zone = moves[0]
        self.assertIn(car, (0, 1))
        self.assertEqual(zone, 2)
        self.assertEqual(decide(*inputs, [np.array([0, 1]), np.array([2])]), [])

    def test_two_sources_do_not_fill_the_same_deficit_twice(self):
        positions = np.array([0, 1])
        actions = decide(positions, np.zeros(2), 0, np.array([0, 0, 1]),
                         np.ones((3, 3)), [np.arange(3)])
        self.assertEqual(len(actions), 1)

    def test_adjacent_reservations_are_shared(self):
        positions = np.array([0, 2])
        groups = [np.array([0]), np.array([1]), np.array([2])]
        targets = [np.array([0, 1]), np.arange(3), np.array([1, 2])]
        actions = decide(positions, np.zeros(2), 0, np.array([0, 1, 0]),
                         np.ones((3, 3)), groups, targets)
        self.assertEqual(actions, [(0, 1)])
