import random
import unittest
from collections import Counter

from game import DECK, Deal, PASS, OFFSET, TRUMP, playable, winner, score, meld


class Rules(unittest.TestCase):
    def test_deck(self):
        self.assertEqual(Counter(DECK), {i: 2 for i in range(24)})
        self.assertEqual(len(DECK), 48)

    def test_meld(self):
        self.assertEqual(meld([20, 7] * 2, 0), (30, (7, 7, 20, 20)))
        self.assertEqual(meld([1, 2, 3, 4, 5], 0)[0], 15)
        self.assertEqual(meld([1, 2, 3, 4, 5] * 2, 0)[0], 150)
        self.assertEqual(meld([1, 2, 3, 4, 5, 2, 3, 0, 0], 0)[0], 21)
        self.assertEqual(meld([5, 11, 17, 23] * 2, 1)[0], 100)
        self.assertEqual(meld([20, 21, 7, 2, 8, 14], 0), (12, (2, 7, 8, 14, 20, 21)))
        self.assertEqual(meld([4, 10, 16, 22], 0), (0, ()))

    def test_auction(self):
        g = Deal(421, 3)
        for _ in range(3):
            g.step(PASS)
        self.assertNotIn(PASS, g.legal())
        with self.assertRaises(ValueError):
            g.step(PASS)
        g.step(OFFSET+20)
        self.assertEqual((g.bidder, g.phase), (3, "Trump"))
        g = Deal(1, 3)
        for a in [OFFSET+20, PASS, OFFSET+23, PASS, OFFSET+24]:
            g.step(a)
        self.assertEqual(g.seat, 2)
        self.assertNotIn(OFFSET+24, g.legal())
        g.step(PASS)
        self.assertEqual((g.bidder, g.bid), (0, 24))

    def test_envelopes(self):
        g = Deal(87, 3)
        g.step(OFFSET+50)
        g.step(TRUMP)
        original = g.hands[2][:4]
        for c in reversed(original):
            g.step(c)
        self.assertEqual(g.view().received, tuple(original))
        self.assertEqual(len(g.view().hand), 16)
        for c in original:
            g.step(c)
        self.assertEqual(g.seat, 0)
        self.assertEqual(g.phase, "Play")
        self.assertEqual(len(g.history), 2)
        g.step(g.legal()[0])
        self.assertFalse(g.view().received or g.view().sent)
        self.assertTrue(all(a >= TRUMP for _, a in g.view().history[:-1]))

    def test_trick_obligations(self):
        self.assertEqual(playable([1, 2, 3, 11], [(0, 2)], 1), [3])
        self.assertEqual(playable([1, 2, 3, 11], [(0, 2), (1, 6)], 1), [1, 2, 3])
        self.assertEqual(playable([6, 9, 11, 14], [(0, 2), (1, 9)], 1), [11])
        self.assertEqual(playable([6, 14], [(0, 2), (1, 9)], 1), [6])
        self.assertEqual(playable([14, 17], [(0, 2)], 1), [14, 17])
        self.assertEqual(winner([(2, 4), (3, 4), (0, 3), (1, 17)], 1), (2, 4))

    def test_scoring(self):
        self.assertEqual(score([16, 9], [7, 5], [2, 2, 2, 3], 2, 20), [20, 14])
        self.assertEqual(score([16, 9], [7, 5], [2, 2, 2, 3], 2, 21), [-21, 14])
        self.assertEqual(score([25, 0], [12, 0], [0, 20, 0, 20], 3, 25), [25, -25])

    def test_random_deals(self):
        rng = random.Random(11)
        for i in range(200):
            g = Deal(i, i % 4)
            while g.scores is None:
                g.step(rng.choice(g.legal()))
            self.assertEqual(sum(g.points), 25)
            self.assertEqual(sum(g.tricks), 12)
            self.assertEqual(Counter(a for _, a in g.history if a < TRUMP), Counter(DECK))
            self.assertEqual(g.legal(), [])
            self.assertFalse(any(g.hands))
