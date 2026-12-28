"""One deal of four-seat, single-deck partnership Pinochle. Seats run clockwise."""
from collections import Counter
from dataclasses import dataclass
import random

SUITS = "♣♦♥♠"
RANKS = ("9", "J", "Q", "K", "10", "A")
CARDS = tuple(range(24))
DECK = CARDS * 2
TRUMP = 24  # actions 24..27
PASS = 28
MIN_BID, MAX_BID = 20, 50
OFFSET = PASS + 1 - MIN_BID
ACTIONS = MAX_BID + OFFSET + 1
PHASES = ("Auction", "Trump", "Send", "Return", "Play")


def label(a):
    if a < TRUMP:
        return RANKS[a % 6] + SUITS[a // 6]
    if a < PASS:
        return SUITS[a - TRUMP]
    return "Pass" if a == PASS else str(a - OFFSET)


def meld(hand, trump):
    """Return points and the smallest public multiset demonstrating them."""
    counts, shown = Counter(hand), Counter()

    def show(cards, points):
        n = min(counts[c] for c in cards)
        if n:
            for c in cards:
                shown[c] = max(shown[c], n)
            return points[n - 1]
        return 0

    base = 6 * trump
    score = show([base], (1, 2))
    score += show([20, 7], (4, 30))  # Q spades + J diamonds
    for rank, value in ((5, 10), (3, 8), (2, 6), (1, 4)):
        score += show(range(rank, 24, 6), (value, 10 * value))
    for suit in range(4):
        k = 6 * suit + 3
        v = 4 if suit == trump else 2
        score += show([k - 1, k], (v, v * 2))
    # Replace the royal marriage already scored in each run.
    score += show(range(base + 1, base + 6), (15 - 4, 150 - 8))
    return score, tuple(sorted(shown.elements()))


def strength(card, lead, trump):
    suit = card // 6
    return (2 if suit == trump else int(suit == lead), card % 6)


def winner(trick, trump):
    lead = trick[0][1] // 6
    return max(trick, key=lambda play: strength(play[1], lead, trump))


def playable(hand, trick, trump, *, head_led_suit=False):
    options = sorted(set(hand))
    if not trick:
        return options
    lead = trick[0][1] // 6
    follow = [c for c in options if c // 6 == lead]
    if follow and head_led_suit:
        high = max(c for _, c in trick if c // 6 == lead)
        return [c for c in follow if c > high] or follow
    required = follow or [c for c in options if c // 6 == trump]
    best = strength(winner(trick, trump)[1], lead, trump)
    return [c for c in required if strength(c, lead, trump) > best] or required or options


@dataclass(frozen=True)
class View:
    seat: int
    dealer: int
    phase: str
    hand: tuple
    sent: tuple
    received: tuple
    history: tuple
    bid: int
    bidder: int | None
    trump: int | None
    melds: tuple
    shown: tuple
    trick: tuple
    points: tuple
    legal: tuple


class Deal:
    house = False
    highest_trump = False
    head_led_suit = False
    counters = (0, 0, 0, 1, 1, 1)
    last = 1

    def __init__(self, seed, dealer):
        deck = list(DECK)
        random.Random(seed).shuffle(deck)
        self.hands = [sorted(deck[i::4]) for i in range(4)]
        self.dealer = dealer
        self.seat = (dealer + 1) % 4
        self.phase = "Auction"
        self.bid, self.bidder, self.trump = 0, None, None
        self.out = set()
        self.sent = [[] for _ in range(4)]
        self.history, self.trick = [], []
        self.melds, self.shown = (0,) * 4, ((),) * 4
        self.points, self.tricks = [0, 0], [0, 0]
        self.scores = None

    def legal(self):
        if self.phase == "Auction":
            if self.house:
                bids = list(range(29 if not self.bid else 30 + (self.bid - 250)//25, 60))
                return bids if not self.history else [PASS] + bids
            bids = list(range(max(MIN_BID, self.bid + 1) + OFFSET, ACTIONS))
            return bids if len(self.out) == 3 else [PASS] + bids
        if self.phase == "Trump":
            return list(range(TRUMP, PASS))
        if self.phase in ("Send", "Return"):
            return sorted(set(self.hands[self.seat]))
        if self.phase == "Play":
            choices = playable(self.hands[self.seat], self.trick, self.trump,
                               head_led_suit=self.head_led_suit)
            if self.highest_trump and self.trick:
                lead = self.trick[0][1] // 6
                if (lead != self.trump and choices[-1] // 6 == self.trump and
                        strength(choices[-1], lead, self.trump) >
                        strength(winner(self.trick, self.trump)[1], lead, self.trump)):
                    return [choices[-1]]
            return choices
        return []

    def view(self):
        s = self.seat
        incoming = self.sent[s ^ 2]
        return View(s, self.dealer, self.phase, tuple(self.hands[s]),
                    tuple(sorted(self.sent[s])), tuple(sorted(incoming)) if len(incoming) == 4 else (),
                    tuple(self.history), self.bid, self.bidder, self.trump, self.melds,
                    self.shown, tuple(self.trick), tuple(self.points), tuple(self.legal()))

    def step(self, action):
        if action not in self.legal():
            raise ValueError(f"Illegal {self.phase} action {action}")
        s = self.seat
        if self.phase in ("Send", "Return"):
            # Treat the four choices as one unordered envelope at delivery.
            self.hands[s].remove(action)
            self.sent[s].append(action)
            if len(self.sent[s]) == 4:
                self.hands[s ^ 2].extend(self.sent[s])
                self.hands[s ^ 2].sort()
                if self.phase == "Send":
                    self.phase, self.seat = "Return", self.bidder
                else:
                    result = [meld(h, self.trump) for h in self.hands]
                    self.melds, self.shown = zip(*result)
                    if self.house:
                        self.melds = tuple(10*m for m in self.melds)
                    self.phase = "Play"
            return

        self.history.append((s, action))
        if self.phase == "Auction":
            if action == PASS:
                self.out.add(s)
            else:
                self.bid = 250 + (action-29)*25 if self.house else action - OFFSET
                self.bidder = s
            closed = len(self.history)==4 if self.house else (len(self.out)==3 or self.bid==MAX_BID)
            if self.bidder is not None and closed:
                self.phase, self.seat = "Trump", self.bidder
            else:
                self.seat = (s + 1) % 4
                while self.seat in self.out:
                    self.seat = (self.seat + 1) % 4
        elif self.phase == "Trump":
            self.trump = action - TRUMP
            self.phase, self.seat = "Send", s ^ 2
        else:
            self.hands[s].remove(action)
            self.trick.append((s, action))
            self.seat = (s + 1) % 4
            if len(self.trick) == 4:
                self.seat = winner(self.trick, self.trump)[0]
                side = self.seat % 2
                self.tricks[side] += 1
                self.points[side] += sum(self.counters[c % 6] for _, c in self.trick)
                self.trick.clear()
                if sum(self.tricks) == 12:
                    self.points[side] += self.last
                    self.scores = score(self.points, self.tricks, self.melds, self.bidder, self.bid)
                    self.phase = "Done"


def score(points, tricks, melds, bidder, bid):
    result = [points[i] + (sum(melds[i::2]) if tricks[i] else 0) for i in (0, 1)]
    side = bidder % 2
    if result[side] < bid:
        result[side] = -bid
    return result
