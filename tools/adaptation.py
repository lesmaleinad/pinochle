"""Seat-level history test for unguided v5 match policies. Evaluation only."""
import argparse
import json
from pathlib import Path

import numpy as np

from gpu import HAND_FEATURES, I, Network, cp
from gpu_train import stream
from house import CAP, RULES
from match_gpu import Matches, READ_HISTORY


def load(path):
    with np.load(path, allow_pickle=False) as z:
        net = Network(z['arr_0'].shape[1], 0, z['arr_8'].shape[1])
    net.load(path)
    return net.frozen()


class SeatPanel(Matches):
    """One candidate, one student and two fixed seats on each table."""

    def __init__(self, pairs, trial):
        if pairs < 16 or pairs % 16:
            raise ValueError('Use multiples of 16 deal pairs for balanced seats')
        super().__init__(2*pairs, CAP, rules=RULES)
        self.unguided = self.unguided_opponent = True
        self.seed = stream(f'players/v2/{trial}')
        rng = np.random.default_rng(stream(f'players/change/v2/{trial}'))
        self.flags = cp.asarray(rng.integers(0, 2, (CAP, pairs), dtype='i'))
        self.flags[0] = 0

    def project(self, ids, turn, projections):
        seats = super().project(ids, turn, projections)
        # Index the original table, even after finished games leave the batch.
        self.focal = (ids & 1) + 2*((ids//8) & 1)
        offset = 2 if self.partner else 1 + 2*((ids//16) & 1)
        self.student = (self.focal + offset) % 4
        self.switch = self.flags[turn, ids//2]
        # A switching seat always sees the history of that seat in this match.
        self.extra = []
        if turn:
            prior = cp.empty((len(seats), turn*HAND_FEATURES), 'e')
            READ_HISTORY(self.history, seats*64+turn, I(prior.shape[1]), I(0), prior)
        for policy in self.styles:
            w = policy[8]
            self.extra.append(prior @ w[:prior.shape[1]] if turn else
                              cp.zeros((len(seats), w.shape[1]), 'e'))
        if self.hide:
            self.context[:len(seats)].fill(0)
        return seats

    def duel_logits(self, h, seats, weights, other):
        candidate, anchor = super().duel_logits(h, seats, weights, other)
        student = Network.forward(h, self.styles[0], context=self.extra[0], seats=seats)
        if len(self.styles) == 2:
            alt = Network.forward(h, self.styles[1], context=self.extra[1], seats=seats)
            student = cp.where(self.switch[:, None], alt, student)
        # Mode 3 chooses a head by team. Both receive the acting seat's logits.
        action = cp.where((seats == self.student)[:, None], student,
                          cp.where((seats == self.focal)[:, None], candidate, anchor))
        return action, action

    def evaluate(self, candidate, anchor, styles, partner, *, stable_only=False):
        if len(styles) != 2:
            raise ValueError('Choose two student policies')
        self.partner = partner
        rows = []
        for order in (styles, styles[::-1]):
            for switched in range(1 if stable_only else 2):
                self.styles = order[:1+switched]
                for self.hide in (False, True):
                    result, _, _ = self.play_games(candidate, self.seed, mode=3, prior=0.,
                                                   other=anchor, other_prior=0.)
                    rows.append(result[:, 8].get().copy())
        return np.stack(rows).reshape(2, -1, 2, self.n//2, 2)


def scores(winners):
    """Average both seating orientations and both style assignments per deal."""
    return ((winners == [0, 1]) + .5*(winners == -1)).mean(axis=(0, 4))*100


def estimate(samples):
    return [round(float(x), 3) for x in
            (samples.mean(), 1.96*samples.std(ddof=1)/np.sqrt(samples.size))]


def report(winners):
    stable, switching = scores(winners)
    a, b = stable[0]-stable[1], switching[0]-switching[1]
    return dict(stable_full=estimate(stable[0]), stable_hidden=estimate(stable[1]),
                switched_full=estimate(switching[0]), switched_hidden=estimate(switching[1]),
                stable_gain=estimate(a), switched_gain=estimate(b), difference=estimate(a-b))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('anchor', type=Path)
    parser.add_argument('styles', type=Path, nargs=2)
    parser.add_argument('--pairs', type=int, default=8192)
    parser.add_argument('--trial', type=int, default=0)
    args = parser.parse_args()
    panel = SeatPanel(args.pairs, args.trial)
    models = load(args.candidate), load(args.anchor), list(map(load, args.styles))
    for role in ('partner', 'opponent'):
        print(json.dumps(dict(role=role, pairs=args.pairs, seed=panel.seed,
                              **report(panel.evaluate(*models, role == 'partner')))), flush=True)
