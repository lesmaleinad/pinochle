"""Generate fixed, GPU-resident policy variants for the population experiment."""
import random

from gpu import cp
from gpu_train import stream

FAMILIES = ('blend', 'extend', 'layers', 'directions', 'dropout', 'shuffle', 'rank', 'q1', 'q2')
MATRICES = (0, 2, 4, 6, 8)


def quantized(w, bits):
    """Shared scale per output and block of 32 inputs, stored as FP16."""
    x = w.reshape(-1, 32, w.shape[1]).astype('f')
    if bits == 1:
        scale = cp.abs(x).mean(1, keepdims=True)
        q = cp.where(x < 0, -scale, scale)
    else:
        lo = x.min(1, keepdims=True)
        step = cp.maximum((x.max(1, keepdims=True) - lo) / 3, cp.float32(1e-12))
        q = lo + cp.rint((x-lo)/step)*step
    return q.reshape(w.shape).astype('e')


def variant(base, history, family, index, *, generation=0):
    """Return a frozen policy. Keep weights read-only as some arrays are shared.

    Index selects one of ten settings. History runs oldest to newest from
    the same training lineage. Generation rotates stochastic masks and directions.
    """
    if family not in FAMILIES or not 0 <= index < 10:
        raise ValueError('Invalid family or index')
    if len(base) != 9 or not history or any(
            [x.shape for x in model] != [x.shape for x in base] for model in history):
        raise ValueError('Expected compatible history and base policies')
    key = f'offspring/v1/{family}/{index}'
    seed = stream(f'{key}/{generation}' if generation else key)
    rng = random.Random(seed)
    gpu = cp.random.RandomState(seed & 0xffffffff)
    out = list(base)
    rate = index / 9
    if family in ('blend', 'extend', 'layers', 'directions'):
        old = history[(index+generation) % len(history)]
        alpha = [(.2+.6*rate) if family == 'blend' else -(.12+.50*rate)]*5
        if family == 'layers':
            alpha = [rng.uniform(-.5, 1.) for _ in range(5)]
        elif generation and family in ('blend', 'extend'):
            alpha = [alpha[0]*rng.uniform(.95, 1.05)]*5
        coeff = [rng.gauss(0, .15+.45*rate) for _ in history]
        for k, w in enumerate(base):
            x = w.astype('f')
            if family == 'directions':
                for a, b, c in zip(history, [*history[1:], base], coeff):
                    x += c*(b[k].astype('f')-a[k].astype('f'))
            else:
                x += alpha[k//2]*(old[k].astype('f')-x)
            out[k] = x.astype('e')
    elif family in ('dropout', 'shuffle'):
        for k in (2, 4, 6):
            # Alter outgoing connections only. A matched permutation of both
            # adjacent layers would preserve the entire policy.
            w = base[k]
            n = max(2, int(len(w)*(.005+.075*rate)))
            ix = gpu.permutation(len(w))[:n]
            out[k] = w.copy()
            out[k][ix] = 0 if family == 'dropout' else w[cp.roll(ix, 1)]
    elif family == 'rank':
        for k in (0, 2, 4, 6):
            x = base[k].astype('f')
            r = (2, 4, 8)[index % 3]
            u = gpu.standard_normal((len(x), r), dtype='f')
            v = gpu.standard_normal((r, x.shape[1]), dtype='f')
            out[k] = (x + (u @ v)*x.std()*(.015+.155*rate)/r**.5).astype('e')
    else:
        for k in MATRICES:
            w = base[k]
            changed = quantized(w, int(family[-1]))
            fraction = (.04+.29*rate) if family == 'q1' else (.10+.67*rate)
            out[k] = cp.where(gpu.random_sample(w.shape, dtype='f') < fraction, changed, w)
    return out


def screen(base, candidates, seed, pairs=1024):
    """Yield two arrays of paired scores per policy against a team of base models.

    Group one plays two copies of the candidate. Group two replaces one with
    base. Both groups balance dealer, swap teams and average by original deal.
    """
    import numpy as np
    from house import CAP, RULES
    from match_gpu import Matches

    class Tables(Matches):
        def project(self, ids, turn, projections):
            addresses = super().project(ids, turn, projections)
            self.single = ((ids//8) & 1) != 0
            self.seat = (ids & 1) + 2*((ids//16) & 1)
            return addresses

        def duel_logits(self, h, seats, weights, other):
            home, away = super().duel_logits(h, seats, weights, other)
            use_base = self.single & (seats != self.seat)
            return cp.where(use_base[:, None], away, home), away

    if pairs <= 0 or pairs % 8:
        raise ValueError('Use a positive multiple of eight pairs')
    table = Tables(4*pairs, CAP, rules=RULES)
    table.unguided = table.unguided_opponent = True
    for name, w in candidates:
        result, _, _ = table.play_games(w, seed, mode=3, prior=0., other=base, other_prior=0.)
        winner = result[:, 8].get()
        score = (winner == np.arange(len(winner)) % 2) + .5*(winner == -1)
        groups = score.reshape(-1, 2, 4, 2).mean(-1).transpose(1, 0, 2)
        yield name, groups.reshape(2, pairs)*100
