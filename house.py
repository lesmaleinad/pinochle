"""Reference engine for the family's single-auction, bid-to-go-out game."""
import random
from game import Deal, label

LEGACY_RULES = 'single-48-match-v2'
HIGH_TRUMP_RULES = 'single-48-match-v3'
ANY_TRUMP_RULES = 'single-48-match-v4'
RULES = 'single-48-match-v5'
MATCH_RULES = (LEGACY_RULES, HIGH_TRUMP_RULES, ANY_TRUMP_RULES, RULES)
CAP = 64
TARGET = 2000
FLOOR = -2000


class Hand(Deal):
    house = True
    head_led_suit = True
    counters = (0, 0, 5, 5, 10, 10)
    last = 10


def describe(action):
    return str(250 + 25*(action-29)) if action >= 29 else label(action)


class Match:
    def __init__(self, seed, dealer=0, limit=CAP, *, rules=RULES):
        if rules not in MATCH_RULES:
            raise ValueError('Unknown match rules')
        self.rules = rules
        if limit < 1:
            raise ValueError('Nonpositive hand limit')
        self.limit = limit
        self.random = random.Random(seed)
        self.scores = [0, 0]
        self.winner = None
        self.count = 0
        self.hand = self.deal(dealer)

    def deal(self, dealer):
        hand = Hand(self.random.getrandbits(64), dealer)
        hand.highest_trump = self.rules in (LEGACY_RULES, HIGH_TRUMP_RULES)
        hand.head_led_suit = self.rules == RULES
        return hand

    @property
    def done(self):
        return self.winner is not None or self.count >= self.limit

    def rewards(self, timeout_loss=0.1):
        if not self.done:
            raise ValueError("Match has not ended")
        if self.winner is not None:
            return [1 if team == self.winner else -1 for team in (0, 1)]
        return [.1 if v > other else -timeout_loss if v < other else 0.
                for v, other in (self.scores, self.scores[::-1])]

    def step(self, action):
        if self.done:
            raise ValueError('Match ended')
        self.hand.step(action)
        if self.hand.phase == 'Done':
            self.settle()

    def settle(self):
        hand = self.hand
        if self.done or hand.phase != 'Done':
            raise ValueError('Expected a newly finished hand')
        self.scores = [max(FLOOR, score + earned)
                       for score, earned in zip(self.scores, hand.scores)]
        self.count += 1
        owner = hand.bidder % 2
        if self.rules != LEGACY_RULES and self.scores[owner] <= FLOOR:
            self.winner = 1 - owner
        elif hand.scores[owner] >= hand.bid and self.scores[owner] >= TARGET:
            self.winner = owner
        if not self.done:
            self.hand = self.deal((hand.dealer+1) % 4)
