import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec('cupy'), 'CuPy required')
class TestSeatPanel(unittest.TestCase):
    def test_deal_is_unit_of_comparison(self):
        from tools.adaptation import scores, report
        w = np.full((2, 2, 2, 3, 2), -1, dtype=int)
        w[0, 0, 0, 0] = [0, 1]
        w[1, 1, 0, 1] = [1, 0]
        np.testing.assert_equal(scores(w)[0, 0], [75, 50, 50])
        np.testing.assert_equal(scores(w)[1, 0], [50, 25, 50])
        self.assertAlmostEqual(report(w)['difference'][0], 16.667)

    def test_routing_preserves_seats_and_private_history_after_compaction(self):
        from tools.adaptation import SeatPanel
        from gpu import Network, cp
        panel = SeatPanel(16, 0)
        nets = [Network(64, i, 8).frozen() for i in range(4)]
        for i, w in enumerate(nets):
            for x in w:
                x.fill(0)
            w[7].fill(i+1)
            w[8][0, 0] = i+1
        panel.setup_memory(*nets[:2])
        panel.styles = nets[2:]
        panel.history[:, 0, :] = 0
        panel.history[:, 0, 0] = cp.arange(128, dtype='e')
        ids = cp.array([1, 8, 19, 24], 'i')
        panel.flags[1, ids//2] = cp.array([0, 1, 0, 1], 'i')
        for partner, target in [(True, [3, 0, 3, 0]), (False, [2, 3, 0, 1])]:
            panel.partner = partner
            for panel.hide in [False, True]:
                addresses = panel.project(ids, 1, [w[8] for w in nets[:2]])
                np.testing.assert_equal(panel.student.get(), target)
                np.testing.assert_equal(panel.focal.get(), [1, 2, 1, 2])
                for i, context in enumerate([panel.context, panel.other_context, *panel.extra]):
                    scale = 0 if i == 0 and panel.hide else i + 1
                    np.testing.assert_equal(context[:16, 0].get(), scale*addresses.get())
                for seat in range(4):
                    logits, second = panel.duel_logits(cp.zeros((4, 768), 'e'),
                                                        cp.full(4, seat, 'i'), *nets[:2])
                    expected = np.where(np.array(target) == seat, [3, 4, 3, 4],
                                        np.where(np.array([1, 2, 1, 2]) == seat, 1, 2))
                    self.assertIs(logits, second)
                    np.testing.assert_equal(logits[:, 0].get(), expected)


    def test_lead_probe_compares_only_matching_decisions(self):
        from tools.lead_probe import report
        public = np.array([[0, 1, 0, 0], [2, 2, 1, 2], [1, 1, 1, 0]])
        data = dict(shown=np.zeros(3), natural=np.array([0, 1, 4]),
                    reply0=np.zeros((3, 3), dtype=int),
                    reply1=np.array([[1, 1, 1], [0, 1, 1], [0, 0, 1]]),
                    net=np.array([5, 10, 900]), net0=np.array([5, 5, 0]),
                    net1=np.array([0, 10, 0]), net01=np.zeros(3), net10=np.ones(3))
        out = report(data, public, 1)
        self.assertEqual(out['first_changed_counts'], [1, 1, 1])
        self.assertEqual(out['no_trump_ace_visible']['ten'], dict(leads=2, double=1))
        self.assertEqual(out['picked'], 2)
        self.assertEqual(out['picked_vs_ace'][0], 2.5)
        self.assertEqual(out['picked_vs_lower'][0], 2.5)
        self.assertEqual(out['both_orders_net'][0], 1.)

    def test_lead_probe_replays_both_orders_on_the_same_deals(self):
        from tools.lead_probe import LeadProbe, report
        from house import CAP, RULES
        from gpu import Network
        probe = LeadProbe(4096, CAP, rules=RULES)
        probe.unguided = probe.unguided_opponent = True
        w, other = [Network(64, i, 8).frozen() for i in range(2)]
        seen = None
        for gap, partner in [(1, False), (1, True), (2, False)]:
            probe.substitute_partner = partner
            data, public = probe.collect(w, other, 1234, gap)
            if seen is None:
                seen = public
            np.testing.assert_equal(seen, public)
            out = report(data, public, gap)
            self.assertGreater(out['eligible'], 0)
            self.assertEqual(out['deals'], 2048)
