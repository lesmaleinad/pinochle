"""Offline Echo comparisons on common held-out deals. Never modifies a run.

Reproduce the 1.5B comparison from the Pinochle root with the retained checkpoints:
python -m tools.checkpoint_league .cache/fixed screen-v1 758 719 726 761 749 760 711 661 611 596 561 --variants --styles
python -m tools.checkpoint_league .cache/direct duels-v1 758 --pairs 16384 --versus 719 726 760 761
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from gpu import cp
from gpu_train import frozen_benchmarks, read, stream
from house import RULES
from match_gpu import Matches, evaluate
from tools.perturb import SEEDS, perturb
from tools.quantize import DecisionProbe, policy
from tools.random_bits import roster

ROOT = Path('runs/Echo')
FIXED = ['Wild', 'Guide', 'Drift', 'Echo 500M', 'Echo 1B']


def weights(k, panels):
    file = ROOT / f'model-{k:04}.npz'
    if not file.exists():
        file = ROOT/'benchmarks'/file.name
    p = panels[k]
    with np.load(file, allow_pickle=False) as z:
        if p['rules'] != RULES or not p['unguided'] or int(z['updates']) != p['step']:
            raise ValueError(f'Incompatible checkpoint {k}')
        return [z[f'arr_{i}'].astype('e') for i in range(9)]


def variants(panels):
    # Include both original policies as controls for the modified ones.
    old = [cp.asarray(w) for w in weights(306, panels)]
    yield '590M', old
    for name, seed in [('A2', SEEDS[0]), ('D2', SEEDS[3])]:
        yield '590M '+name, perturb(old, seed, 3.)[0]
    base = weights(450, panels)
    yield '878M', [cp.asarray(w) for w in base]
    for bits in (4, 3):
        yield f'878M Q{bits}', policy(base, bits)[0]
    for label, player in roster(base):
        if label in ('q2_25_B', 'q1_10_E'):
            yield '878M '+label, player


def measure(games):
    """Count outright wins across all games and swaps only across completed pairs."""
    result = games[:, 8].reshape(-1, 2)
    if not np.isin(result, [-1, 0, 1]).all():
        raise ValueError('Invalid winner')
    wins = result == [0, 1]
    valid = wins[(result >= 0).all(axis=1)]
    return dict(games=result.size, wins=int(wins.sum()), timeouts=int((result < 0).sum()),
                pairs=len(valid), both=int(valid.all(axis=1).sum()),
                neither=int((~valid).all(axis=1).sum()))


class StylePositions(DecisionProbe):
    def reference_features(self, ids, states, legal, values):
        # Keep deal, pass option, both scores, lead, ace, partner high, current bid.
        self.meta.append(cp.column_stack((ids//2, legal[:, 28], states[:, 765], states[:, 766],
            states[:, 756], states[:, 5:24:6].sum(1)>0, states[:, 566], states[:, 577])).get())


def style_probe(folder, checkpoints, panels, opponents):
    # Use the same #761 positions, private history and legal moves for every player.
    players = {str(k): [cp.asarray(w) for w in weights(k, panels)]
               for k in dict.fromkeys([761, *checkpoints, 511])}
    players.update((name[3:], w) for name, w, _, _ in opponents[len(FIXED):])
    arena = StylePositions(1024, 64, 1, rules=RULES)
    arena.players = list(players.values())
    arena.parts, arena.meta = [], []
    arena.unguided = arena.unguided_opponent = True
    base = arena.players[0]
    games = arena.play_games(base, stream('echo-league/style-v1'), mode=3, prior=0.,
                             other=base, other_prior=0.)[0].get()
    np.testing.assert_array_equal(games[::2, :3], games[1::2, :3])
    phase, original, *actions = np.concatenate(arena.parts, axis=1)
    print('Decisions', len(phase), 'FP16 batch differences', int((original != actions[0]).sum()))
    np.savez_compressed(folder/'positions.npz', names=list(players), actions=np.stack(actions),
                        phase=phase, features=np.concatenate(arena.meta))


def run(folder, checkpoints, groups, key, extra, versus=None, styles=False):
    with (ROOT/'evals.jsonl').open() as f:
        panels = {p['checkpoint']: p for p in map(json.loads, f)}
    plan = read(ROOT/'config.json')['plan']
    if versus:
        opponents = [(f'Vs #{k}', [cp.asarray(w) for w in weights(k, panels)], 0., True)
                     for k in versus]
    else:
        opponents = frozen_benchmarks(plan)
        if [x[0] for x in opponents] != ['Vs '+n for n in FIXED]:
            raise ValueError('Expected the five fixed post-1B opponents')
        if extra:
            opponents.extend(('Vs '+name, w, 0., True) for name, w in variants(panels))
    seed = stream('echo-league/'+key)
    if seed in {p['eval_seed'] for p in panels.values()}:
        raise ValueError('Choose a new deal stream')
    arena = Matches(min(8192, 2*groups), 64, rules=RULES)
    # As in gpu_train.run, raw inputs for Echo, published meld prior for Guide.
    arena.unguided, arena.guided = True, bool(plan.get('meld_guide'))
    folder.mkdir(parents=True, exist_ok=False)
    if styles:
        style_probe(folder, checkpoints, panels, opponents)
    with (folder/'matches.csv').open('x', newline='') as report:
        writer = None
        for k in checkpoints:
            player = [cp.asarray(w) for w in weights(k, panels)]
            raw = {}
            rows, _ = evaluate(arena, player, seed, groups, 0., opponents, raw,
                               compact=True, rules_bot=False)
            np.savez_compressed(folder/f'{k}.npz', **{n:g[:, 8].astype('i1') for n,g in raw.items()})
            for row in rows:
                counts = measure(raw[row['name']])
                if counts['wins'] != row['wins'] or counts['games'] != 2*groups:
                    raise ValueError('Inconsistent game counts')
                data = dict(checkpoint=k, trained_games=panels[k]['matches'], stream=key,
                            seed=seed, opponent=row['name'][3:], **counts)
                if writer is None:
                    writer = csv.DictWriter(report, fieldnames=list(data))
                    writer.writeheader()
                writer.writerow(data)
            report.flush()
            print(k, [round(100*r['wins']/r['matches'], 2) for r in rows], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('key')
    parser.add_argument('checkpoints', type=int, nargs='+')
    parser.add_argument('--pairs', type=int, default=4096)
    parser.add_argument('--styles', action='store_true', help='Probe common positions from #761')
    panel = parser.add_mutually_exclusive_group()
    panel.add_argument('--variants', action='store_true')
    panel.add_argument('--versus', type=int, nargs='+')
    args = parser.parse_args()
    if args.pairs < 4 or args.pairs % 4:
        parser.error('Choose a positive multiple of four pairs')
    if args.styles and args.versus:
        parser.error('Use --styles with the benchmark panel')
    if len(set(args.checkpoints)) != len(args.checkpoints) or (
            args.versus and len(set(args.versus)) != len(args.versus)):
        parser.error('Repeated checkpoint in a lineup')
    run(args.folder, args.checkpoints, args.pairs, args.key, args.variants, args.versus, args.styles)
