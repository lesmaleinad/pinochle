"""Export observed checkpoint summaries, verifying paired head-to-head reversals."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from serve import RUNS,listing,panels,read
from storage import write


def verify(pair,reverse):
    columns=[0,1,2,8] if pair.shape[1]==9 else [0,1,2,8,9,10,11,12,13,14,15]
    for a,b in ((pair[::2],reverse[1::2]),(pair[1::2],reverse[::2])):
        if not np.array_equal(a[:,columns], b[:,columns]):
            raise RuntimeError("Head-to-head seat reversal mismatch")


def verify_benchmarks(folder,benchmarks,panel,*,rules_bot=True,previous=False):
    names=(['Full history'] if rules_bot else [])+[
        'Vs '+b['label'] for b in benchmarks if panel['checkpoint']>b.get('after',-1)]
    if previous and panel['checkpoint']:
        names.append('Vs previous')
    if [row['name'] for row in panel['rows']]!=names:
        raise ValueError('Unexpected benchmark lineup')
    path=folder/f"paired-{panel['checkpoint']:04}.npz"
    with np.load(path) as raw:
        for row in panel['rows']:
            games=raw[row['name']]
            n=2*panel['groups']
            if games.shape!=(n,9) or n!=row['matches']:
                raise ValueError(f'Incomplete benchmark {path}')
            wins=games[:,8]==np.arange(n)%2
            labels=('voluntary_bids','opportunities','jumps','contracts','made')
            if (wins.sum()!=row['wins'] or (games[:,8]<0).sum()!=row['cutoffs']
                    or any(games[:,j].sum()!=row['auction'][key] for j,key in enumerate(labels,3))):
                raise ValueError(f'Benchmark tally mismatch {path}')
    return n*len(names)


def export(matches_only=False):
    suites=defaultdict(dict)
    hands=tests=checked=benchmarked=0
    for name in listing():
        folder=RUNS/name
        cfg=read(folder/'config.json')
        if not cfg.get('architecture') or (matches_only and 'match_cap' not in cfg['plan']):
            continue
        state=read(folder/'status.json')
        history=panels(folder)
        if cfg['plan'].get('benchmarks'):
            for panel in history:
                plan=cfg['plan']
                benchmarked+=verify_benchmarks(folder,plan['benchmarks'],panel,
                    rules_bot=plan.get('rules_bot',True),previous=plan.get('previous',False))
        hands+=state['hands']
        tests+=state['evaluated']
        suites[cfg['plan']['start']][name]=dict(config=cfg,status=state,history=history)
    for suite in suites.values():
        names=sorted(suite)
        for j,a in enumerate(names):
            for b in names[j+1:]:
                for x,y in zip(suite[a]['history'],suite[b]['history']):
                    if x['eval_seed']!=y['eval_seed'] or x.get('matches',x['hands'])!=y.get('matches',y['hands']):
                        raise ValueError(f'Unmatched panels {a} and {b}')
                    path=f"paired-{x['checkpoint']:04}.npz"
                    with np.load(RUNS/a/path) as first,np.load(RUNS/b/path) as second:
                        data=first['Vs '+b]
                        verify(data,second['Vs '+a])
                        checked+=len(data)
                        if 'Sampled Vs '+b in first:
                            verify(first['Sampled Vs '+b],second['Sampled Vs '+a])
                            checked+=len(data)
    return dict(self_play=hands,panel_hands=tests,verified_reversals=checked,verified_benchmarks=benchmarked,
                suites=[v for k,v in sorted(suites.items())])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path)
    p.add_argument('--matches-only',action='store_true')
    args=p.parse_args()
    data=export(args.matches_only)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        write(args.output,data)
    print('Self-play',data['self_play'],'panels',data['panel_hands'],'reversals',data['verified_reversals'],
          'benchmarks',data['verified_benchmarks'])
    for suite in data['suites']:
        for name,t in suite.items():
            if t['history']:
                r=t['history'][-1]
                if t['config']['plan'].get('benchmarks'):
                    print(name,t['status']['state'],r['panel'],r['matches'],'games',
                          ' '.join(f"{x['name']} {x['wins']/x['matches']:.2%}" for x in r['rows']))
                    continue
                print(name,t['status']['state'],r['panel'],r['hands'],
                      ' '.join(f"{x['name']} {x['share']:.2%} ({x['margin']:+.2f})"
                               for x in r['rows'] if x['name']=='Full history' or x['name'][3:] in suite))
