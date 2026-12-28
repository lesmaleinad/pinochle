"""Does changing only the winning opener from 250 to 275 change the partner's pass?"""
import argparse
import json
from pathlib import Path

import numpy as np

from game import label
from gpu import Arena, Network, cp, F, I, U, Y
from gpu_train import MEMORY_OBS, checkpoint_spec, read, stream
from match_gpu import Matches


def send(arena, weights, context, seed, start, match, opening, trump):
    """Re-deal the same rows in a scratch arena. Force only the auction and trump."""
    rows, scores, turn, cap = match
    n = len(rows)
    grid = ((n+127)//128,)
    arena.tables[:n].fill(0)
    arena.live.fill(0)
    arena.deal(grid, (128,), (arena.tables, arena.decks, U(seed), I(n), I(1), I(start),
                              rows, scores, I(turn), I(cap), I(n), F(0), arena.deal_flags(3)))
    forced = cp.zeros((n, Y), 'f')
    seats = arena.seats[0, :n]
    for j in range(9):
        if j < 5:
            forced.fill(0)
            if j == 4:
                forced[cp.arange(n), trump] = 10
            else:
                forced[:, opening if j == 0 else 28] = 10
            y = forced
        else:
            arena.observe(((n+3)//4,), (128,), (arena.tables, arena.x, I(n), I(0), seats))
            x = arena.x[:n].astype('e')
            if j == 5:
                initial = x
            y = Network.forward(x, weights, context=context, seats=seats)
        arena.advance(grid, (128,), (arena.tables, y, y, arena.records, arena.moves,
                      arena.estimate, arena.live, arena.diagnostic, I(n), I(j), I(3),
                      F(0), F(0), I(0), I(start), I(0)))
    if int(arena.live[1]):
        raise RuntimeError('Invalid action during pass test')
    return initial, arena.moves[:n, :9].copy()


class Probe(Matches):
    def __init__(self, n, cap, rules):
        super().__init__(n, cap, rules=rules)
        self.unguided = self.unguided_opponent = True
        self.scratch = Arena(n, train=False)
        self.scratch.rules = self.rules
        self.samples_seen = []

    def play(self, weights, seed, mode, mask, prior, other, other_prior, start, *, match):
        info = super().play(weights, seed, mode, mask, prior, other, other_prior, start, match=match)
        rows, _, turn, _ = match
        natural = self.moves[:len(rows), :9]
        # Identical greedy policies in both orientations. Count each match once.
        keep = ((rows % 2 == 0) & ((natural[:, 0] == 29) | (natural[:, 0] == 30))
                & (natural[:, 1:4] == 28).all(1))
        if not bool(keep.any()):
            return info
        # Reuse the exact compact batch and pre-hand memory for both branches.
        args = self.scratch, weights, self.context, seed, start, match
        low, a = send(*args, 29, natural[:, 4])
        high, b = send(*args, 30, natural[:, 4])
        # Partner's two possible auction entries and the resulting contract price.
        fields = [434, 438, 577]
        if not (bool((low[:, fields] == cp.asarray([1, 0, .250], 'e')).all())
                and bool((high[:, fields] == cp.asarray([0, 1, .275], 'e')).all())):
            raise RuntimeError('Wrong opening or sender')
        low[:, fields] = high[:, fields]
        if not bool((low == high).all()) or not bool((a[:, 1:5] == b[:, 1:5]).all()):
            raise RuntimeError('Unexpected intervention')
        actual = cp.where(natural[:, :1] == 29, a, b)
        if not bool((actual[keep] == natural[keep]).all()):
            raise RuntimeError('Failed to reproduce original pass')
        self.samples_seen.append(cp.column_stack((
            start+rows//2, cp.full_like(rows, turn+1), natural[:, 0], natural[:, 4],
            low[:, :24].astype('i'), a[:, 5:9], b[:, 5:9]))[keep].get())
        return info


def summarize(data):
    if not len(data):
        return dict(hands=0)
    a, b = data[:, 28:32], data[:, 32:36]
    # Two copies of each card. Selection order is invisible to the bidder.
    counts = np.eye(24, dtype=np.int8)
    delta = counts[b].sum(1) - counts[a].sum(1)
    swaps = np.maximum(delta, 0).sum(1)
    trumps = (delta * (np.arange(24)//6 == data[:, 3:4]-24)).sum(1)
    out = dict(hands=len(data), changed=int((swaps > 0).sum()),
               order_only=int(((swaps == 0) & (a != b).any(1)).sum()),
               replacements=np.bincount(swaps, minlength=5).tolist(),
               more_trump=int((trumps > 0).sum()), fewer_trump=int((trumps < 0).sum()))
    if out['changed']:
        i = np.flatnonzero(swaps)[0]
        row = data[i]
        out['example'] = dict(match=int(row[0]), hand=int(row[1]), trump=label(int(row[3])),
                              holding=[label(c) for c in np.repeat(np.arange(24), row[4:28])],
                              low=sorted(map(label, a[i])), high=sorted(map(label, b[i])))
    return out


def compare(folder, checkpoint, games):
    cfg = read(folder/'config.json')
    spec = checkpoint_spec(folder, cfg, checkpoint)
    if cfg['observation'] != MEMORY_OBS or not spec.get('unguided') or games < 1:
        raise ValueError('Use a state-only memory checkpoint and a positive match count')
    net = Network(spec['width'], 0, spec['memory'])
    net.load(folder/f'model-{checkpoint:04}.npz')
    weights = net.frozen()
    seed = stream(f"pass-test/{cfg['plan']['eval_seed']}")
    arena = Probe(min(2*games, 8192), cfg['plan']['match_cap'], spec['rules'])
    for start in range(0, games, arena.n//2):
        arena.play_games(weights, seed, mode=3, prior=0, other=weights, other_prior=0,
                         start=start, count=min(arena.n, 2*(games-start)))
    data = np.concatenate(arena.samples_seen) if arena.samples_seen else np.empty((0, 36), 'i')
    return dict(run=folder.name, checkpoint=checkpoint, seed=seed, games=games,
                overall=summarize(data), opened250=summarize(data[data[:, 2] == 29]),
                opened275=summarize(data[data[:, 2] == 30]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('checkpoint', type=int)
    parser.add_argument('--games', type=int, default=4096)
    args = parser.parse_args()
    print(json.dumps(compare(args.folder, args.checkpoint, args.games)))
