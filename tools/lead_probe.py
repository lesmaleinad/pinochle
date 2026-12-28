"""Compare guaranteed trump winners or count natural opening leads. First hand of v5."""
import argparse
import json
from pathlib import Path

import numpy as np

from gpu import cp
from gpu_train import stream
from house import CAP, RULES
from match_gpu import Matches
from tools.adaptation import estimate, load


class LeadProbe(Matches):
    substitute_partner = False

    def duel_logits(self, h, seats, weights, other):
        home, away = super().duel_logits(h, seats, weights, other)
        step = self.step
        self.step += 1
        if step < 13:
            # Identical auction and exchange even when swapping in new defenders.
            return home, home
        if step == 13:
            row = cp.arange(self.n)
            ace = 6*h[:, 568:572].argmax(axis=1)+5
            owner = (seats % 2 == row % 2)
            self.ace = ace
            self.owner = seats.copy()
            if not self.order:
                self.initial = h.copy()
                self.bidder = cp.flatnonzero(owner)
                self.held = h[row, ace].astype('i')
                self.shown = h[row, 72+ace].astype('i')
                self.table = sum(h[row, 72+24*j+ace].astype('i') for j in range(4))
                valid = owner & (self.held == 2) & (h[row, ace-self.gap] > 0)
                if self.gap == 2:
                    valid &= h[row, ace-1] == 2
                self.rows = cp.flatnonzero(valid)
            else:
                assert cp.array_equal(self.initial, h)
        if 14 <= step <= 16:
            self.legal.append(h[self.rows, 336:360].copy())
        if self.order and (step == 13 or (step == 17 and len(self.order) == 2)):
            i = self.rows
            card = self.ace[i] - self.gap*self.order[(step-13)//4]
            assert cp.all(seats[i] == self.owner[i]) and cp.all(h[i, 336+card])
            home[i] = -40.
            home[i, card] = 40.
        if self.substitute_partner:
            home = cp.where((seats == (self.owner ^ 2))[:, None], away, home)
            return home, home
        return home, away

    def collect(self, policy, alternate, seed, gap, *, natural=None):
        self.gap = gap
        self.setup_memory(policy, alternate)
        self.context.fill(0)
        self.other_context.fill(0)
        match = (cp.arange(self.n, dtype='i'), cp.zeros((self.n, 2), 'i'), 0, CAP)
        data = {}
        orders = ((),) if natural else ((), (0,), (1,), (0, 1), (1, 0))
        for order in orders:
            self.order, self.step, self.legal = order, 0, []
            mode = 7 if natural == 'sampled' else 3
            info = self.play(policy, seed, mode=mode, prior=0., other=alternate,
                             other_prior=0., match=match)
            i = self.rows
            if not order:
                # One bidder per underlying deal, before filtering on their cards.
                b = self.bidder
                assert cp.array_equal(b//2, cp.arange(self.n//2))
                public = cp.stack([self.table[b], self.held[b], self.ace[b]-self.moves[b, 13]])
                if natural:
                    return {}, public.get()
                auction = self.moves[:, :13].copy()
                data['shown'] = self.shown[i].get()
                data['natural'] = (self.ace[i]-self.moves[i, 13]).get()
            else:
                assert cp.array_equal(auction, self.moves[:, :13])
                for j, rank in enumerate(order):
                    assert cp.all(self.moves[i, 13+4*j] == self.ace[i]-gap*rank)
                if order == (0,):
                    masks = cp.stack(self.legal)
                if order == (1,):
                    assert cp.array_equal(masks, cp.stack(self.legal))
                if len(order) == 1:
                    data['reply'+str(order[0])] = self.moves[i, 14:17].get()
            assert cp.all(info[i, 6])
            data['net'+''.join(map(str, order))] = (info[i, i%2]-info[i, 1-i%2]).get()
        return data, public.get()


def report(data, public, gap):
    shown, held, lead = public
    evidence = {}
    for rank, name in enumerate(('ace', 'ten', 'king')):
        mask = (shown == 0) & (lead == rank)
        evidence[name] = dict(leads=int(mask.sum()), double=int((held[mask] == 2).sum()))
    counts = dict(deals=len(shown), no_trump_ace_visible=evidence)
    if not data:
        return counts

    def rate(mask):
        return round(100*float(mask.mean()), 3) if mask.size else None

    def ci(values):
        return estimate(values) if values.size > 1 else None

    a, b = data['reply0'], data['reply1']
    changed = a != b
    first = [int((changed[:, j] & ~changed[:, :j].any(1)).sum()) for j in range(3)]
    points = np.array([0, 0, 5, 5, 10, 10])
    swing = points[b % 6]-points[a % 6]
    d = data['net1']-data['net0']
    natural = data['natural']
    picked = (natural == 0) | (natural == gap)
    assert np.array_equal(data['net'][picked], np.where(
        natural == gap, data['net1'], data['net0'])[picked])
    return dict(**counts, eligible=len(a), first_changed_counts=first,
                natural_pct=[rate(natural == j) for j in (0, gap)],
                reply_change_pct=rate(changed.any(1)),
                defender_change_pct=rate(changed[:, [0, 2]].any(1)),
                by_aces_shown=[[int(m.sum()), rate(changed[m].any(1))]
                               for j in range(3) for m in [data['shown'] == j]],
                reply_points=[ci(x) for x in swing.T],
                net=ci(d), both_orders_net=ci(data['net10']-data['net01']),
                better_pct=rate(d > 0), worse_pct=rate(d < 0),
                picked=int(picked.sum()),
                picked_vs_ace=ci((data['net']-data['net0'])[picked]),
                picked_vs_lower=ci((data['net']-data['net1'])[picked]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--defenders', type=Path)
    group.add_argument('--partner', type=Path)
    group.add_argument('--natural', choices=('greedy', 'sampled'))
    parser.add_argument('--king', action='store_true')
    parser.add_argument('--batches', type=int, default=12)
    parser.add_argument('--start', type=int, default=0)
    args = parser.parse_args()
    policy = load(args.model)
    if args.batches < 1:
        parser.error('Use at least one batch')
    alternate = args.defenders or args.partner
    alternate = load(alternate) if alternate else policy
    probe = LeadProbe(16384, CAP, rules=RULES)
    probe.substitute_partner = args.partner is not None
    probe.unguided = probe.unguided_opponent = True
    gap = 2 if args.king else 1
    rows, public = zip(*(probe.collect(policy, alternate, stream(f'top-trump/{b}'), gap,
                                       natural=args.natural)
                         for b in range(args.start, args.start+args.batches)))
    data = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    print(json.dumps(report(data, np.concatenate(public, axis=1), gap), indent=2))
