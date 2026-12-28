"""Measure guaranteed sweeps without changing Echo's sampled self-play."""
import argparse
import json
from pathlib import Path

import numpy as np

from gpu import Network, X, cp, I, U
from gpu_train import MEMORY_OBS, checkpoint_spec, read, stream
from match_gpu import Matches


def unbeatable(hands, trump):
    """Hands in play order, shape (positions, seats, suits, ranks). Test every lead order."""
    ranks = np.arange(6, dtype='i1')
    lead, others = hands[:, 0], hands[:, 1:]
    low = np.where(lead, ranks, 6).min(axis=2)
    high = np.where(others, ranks, -1).max(axis=3)
    # The first identical card wins. Include the partner as a potential winner.
    higher = (high > low[:, None, :]).any(axis=2)
    lengths = hands.sum(axis=3, dtype='i1')
    side = np.arange(4) != trump[:, None]
    short = ((lengths[:, 1:] < lengths[:, :1]) & side[:, None, :]).any(axis=2)
    can_trump = lengths[np.arange(len(hands)), :, trump][:, 1:] > 0
    return ~(higher | (short & can_trump)).any(axis=1)


class Census(Matches):
    def __init__(self, n, cap, samples, rules):
        super().__init__(n, cap, samples, rules=rules)
        self.unguided = True
        self.enable_memory_graphs()
        self.samples_by_hand = []

    def collect(self, ids, seed, turn):
        # Only inspect a completed hand. Each seat's first 24 features are
        # its own cards, unchanged between the lead and its turn to play.
        n = len(ids)
        shape = (12, 4, self.stride)
        x = self.xs.reshape(-1, X)[13*self.stride:61*self.stride]
        hands = x[:, :24].reshape(*shape, 24)[:, :, :n].astype('B').get()
        hands = hands.transpose(2, 0, 1, 3).reshape(n, 12, 4, 4, 6)
        seats = self.seats.ravel()[13*self.stride:61*self.stride].reshape(shape)
        leads = seats[:, 0, :n].get().T
        trump = self.info[:n, 15].get()
        locked = unbeatable(hands.reshape(-1, 4, 4, 6), trump.repeat(12)).reshape(n, 12)
        left = np.arange(12, 0, -1)
        if not (hands.sum((3, 4)) == left[None, :, None]).all():
            raise RuntimeError('Invalid hand reconstruction')

        # Next lead identifies the previous winner. Resolve the last trick
        # separately to bound any sweep shortcut using perfect hindsight.
        last = hands[:, -1].reshape(n, 4, 24).argmax(2)
        suits = last//6
        power = last%6 + np.where(suits == trump[:, None], 12, 6*(suits == suits[:, :1]))
        final = (leads[:, -1] + power.argmax(1)) % 4
        winners = np.column_stack((leads[:, 1:], final))
        def streak(same):
            return np.cumprod(same[:, ::-1], axis=1).sum(1)
        single = streak(winners == final[:, None])
        team = streak(winners%2 == final[:, None]%2)
        sweep = (locked*left).max(1)
        if np.any(sweep > single) or np.any(locked & (leads != final[:, None])):
            raise RuntimeError('Guaranteed sweep contradicted by play')
        legal = self.records.reshape(-1, 40)[13*self.stride:61*self.stride, :8]
        masks = legal.copy().view('Q').reshape(*shape)[:, :, :n].get()
        if not masks.all():
            raise RuntimeError('Missing action mask')
        forced = ((masks & (masks-1)) == 0).all(1).T
        # Reproduce the training sampler's original (unpadded) turn indices.
        indices = cp.empty(n*self.samples, 'i')
        self.choose(((len(indices)+127)//128,), (128,),
                    (self.tables, indices, U(seed), I(n), I(len(indices))))
        last_sample = indices.get().reshape(self.samples, n).max(0)//n
        self.samples_by_hand.append(np.column_stack(
            (sweep, single, team, streak(forced), ids.get(), last_sample)))
        super().collect(ids, seed, turn)


def compare(folder, checkpoint, games):
    cfg = read(folder/'config.json')
    spec = checkpoint_spec(folder, cfg, checkpoint)
    if cfg['observation'] != MEMORY_OBS or not spec.get('unguided') or games < 2 or games%2:
        raise ValueError('Use an unguided memory checkpoint and a positive even match count')
    net = Network(spec['width'], 0, spec['memory'])
    net.load(folder/f'model-{checkpoint:04}.npz')
    arena = Census(games, cfg['plan']['match_cap'], spec['samples'], spec['rules'])
    seed = stream(f"sweep-test/{cfg['plan']['eval_seed']}")
    result = arena.play_games(net.frozen(), seed)[0].get()
    data = np.concatenate(arena.samples_by_hand)
    if int(result[:, 2].sum()) != len(data):
        raise RuntimeError('Missing hands')
    def stats(tricks):
        # Last trick already skips inference for all four seats. Count live
        # decision rows only. A padded CUDA graph still pays for every row.
        extra = np.maximum(tricks-1, 0)
        return dict(hands_before_last_trick=int((extra > 0).sum()),
                    tricks_left=np.bincount(tricks, minlength=13).tolist(),
                    all_plays_fraction=float(tricks.mean()/12),
                    remaining_plays_fraction=float(extra.mean()/11),
                    remaining_inference_fraction=float(4*extra.mean()/57))
    sweep, single, team, forced, ids, last_sample = data.T
    # A final hand cannot affect any later hand through memory. Still count
    # its training samples, even when the winner is already certain.
    terminal = np.concatenate([result[batch[:, 4], 2] == turn
                               for turn, batch in enumerate(arena.samples_by_hand, 1)])
    if terminal.sum() != games or len(np.unique(ids[terminal])) != games:
        raise RuntimeError('Expected one last hand per match')
    # Only consider the tail after the last sampled decision and after the
    # sweep is guaranteed. The last four plays already need no prediction.
    first_unused = np.maximum(61-4*sweep, last_sample+1)
    safe_tail = np.maximum(57-first_unused, 0)*terminal
    return dict(checkpoint=checkpoint, seed=seed, games=games, hands=len(data),
                terminal_unsampled_rows=int(safe_tail.sum()),
                terminal_unsampled_fraction=float(safe_tail.mean()/57),
                guaranteed=stats(sweep), forced_guaranteed=stats(np.minimum(sweep, forced)),
                terminal_guaranteed=stats(sweep*terminal),
                hindsight_player=stats(single), hindsight_team=stats(team))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('checkpoint', type=int)
    parser.add_argument('--games', type=int, default=8000)
    args = parser.parse_args()
    print(json.dumps(compare(args.folder, args.checkpoint, args.games)))
