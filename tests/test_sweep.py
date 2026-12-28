import importlib.util
import random
import unittest

import numpy as np

from game import DECK, winner
from house import Hand


def always_wins(hand, trick=()):
    """Exhaust every legal order in a short endgame with seat zero leading."""
    if len(trick) == 4:
        if winner(trick, hand.trump)[0] != 0:
            return False
        return not hand.hands[0] or always_wins(hand)
    seat = len(trick)
    hand.seat, hand.trick = seat, trick
    for card in hand.legal():
        hand.hands[seat].remove(card)
        won = always_wins(hand, trick+((seat, card),))
        hand.hands[seat].append(card)
        if not won:
            return False
    return True


@unittest.skipUnless(importlib.util.find_spec('cupy'), 'CuPy required')
class Sweep(unittest.TestCase):
    def test_against_all_legal_orders(self):
        from tools.sweep_test import unbeatable
        rng = random.Random(42)
        hand = Hand(42, 0)
        hand.phase = 'Play'
        cases = [
            # Equal aces favor the leader. The trump holder must follow twice.
            ([[5, 5, 23], [0, 1, 22], [2, 3, 4], [6, 7, 8]], 3),
            # Leading clubs twice now permits a ruff on the second trick.
            ([[5, 5, 23], [0, 6, 22], [2, 3, 4], [6, 7, 8]], 3),
            # A partner can also break a single-player sweep.
            ([[4], [3], [5], [2]], 3),
        ]
        for _ in range(400):
            cards = rng.sample(DECK, 4*rng.randint(1, 3))
            cases.append(([cards[i::4] for i in range(4)], rng.randrange(4)))
        counts = np.zeros((len(cases), 4, 4, 6), dtype='B')
        expected = []
        for i, (hands, trump) in enumerate(cases):
            hand.hands, hand.trump = hands, trump
            for seat, cards in enumerate(hands):
                for card in cards:
                    counts[i, seat, card//6, card%6] += 1
            expected.append(always_wins(hand))
        self.assertEqual(expected[:3], [True, False, False])
        np.testing.assert_array_equal(unbeatable(counts, np.array([t for _, t in cases])), expected)
