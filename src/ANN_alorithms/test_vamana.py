import unittest
from unittest.mock import patch

import numpy as np

from vamana import SimpleVamana


class VamanaSearchTest(unittest.TestCase):
    def setUp(self):
        self.index = SimpleVamana(L_search=2)
        self.index.X = np.array([[4.0], [1.0], [2.0], [5.0], [0.0]])
        self.index.entry = 0
        self.index.graph = [[1, 2, 3], [3, 2], [1], [], []]

    def test_only_score_discovered_nodes_once(self):
        # 3 在第一次截断时被剔除，之后再次遇到。4 虽然最近，但不可达。
        with patch.object(np.linalg, "norm", wraps=np.linalg.norm) as norm:
            result = self.index.greedy_search([0.0])

        self.assertEqual(result, ([1, 2], {0, 1, 2}, [0, 1, 2]))
        scored = sum(np.atleast_2d(call.args[0]).shape[0] for call in norm.call_args_list)
        self.assertEqual(scored, 4)

    def test_distances_are_local_to_each_query(self):
        self.assertEqual(self.index.search([0.0], k=2)[0], [1, 2])
        self.assertEqual(self.index.search([5.0], k=2)[0], [3, 0])

    def test_distance_ties_keep_neighbor_order(self):
        self.index.graph[0] = [2, 1, 3]
        self.assertEqual(self.index.greedy_search([1.5], L=1), ([2], {0, 2}, [0, 2]))


if __name__ == "__main__":
    unittest.main()
