import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec('cupy'), 'CuPy required')
class PassProbe(unittest.TestCase):
    def test_packet_order_and_duplicates(self):
        from tools.pass_test import summarize
        rows = np.zeros((3, 36), dtype='i')
        rows[:, 3] = 24
        rows[:, 28:32] = [0, 0, 8, 9]
        rows[:, 32:36] = [[8, 9, 0, 0], [0, 8, 8, 9], [0, 0, 1, 2]]
        stats = summarize(rows)
        self.assertEqual(stats['order_only'], 1)
        self.assertEqual(stats['changed'], 2)
        self.assertEqual(stats['replacements'], [1, 1, 1, 0, 0])
        self.assertEqual((stats['more_trump'], stats['fewer_trump']), (1, 1))

    def test_known_response_and_blind_control(self):
        from gpu import Network, cp
        from house import RULES
        from tools.pass_test import Probe, summarize
        w = Network(32, 42, 16).frozen()
        for layer in w:
            layer.fill(0)
        w[7][28] = 5  # Everyone passes after the mandatory opening.
        w[2][0, 0] = w[4][0, 0] = 1
        w[6][0, :24] = cp.arange(24)
        for responsive in (False, True):
            # At 275 prefer the largest card IDs. Otherwise break ties low.
            w[0][438, 0] = int(responsive)
            arena = Probe(12, 4, RULES)
            results, _, _ = arena.play_games(w, 100, mode=3, other=w, prior=0)
            rows = np.concatenate(arena.samples_seen)
            self.assertEqual(len(rows), int(results[::2, 2].sum()))
            self.assertEqual(summarize(rows)['changed'], len(rows) if responsive else 0)
            for row in rows:
                cards = np.repeat(np.arange(24), row[4:28])
                np.testing.assert_array_equal(row[28:32], cards[:4])
                np.testing.assert_array_equal(row[32:36], cards[::-1][:4] if responsive else cards[:4])
