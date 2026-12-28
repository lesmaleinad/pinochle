"""Aggregate sparse-league results by independent deal sequence, keeping both seat orders."""
import argparse
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np


def interval(values):
    return round(float(196*values.std(ddof=1)/np.sqrt(len(values))),3)


def summarize(folder):
    data=json.loads((folder/'manifest.json').read_text())
    names=data['labels']
    n=data['pairs']
    pool={name:[] for name in names}
    matrix={name:{} for name in names}
    results=[]
    for a,b in combinations(names,2):
        with np.load(folder/f'{a}-{b}.npz') as saved:
            keys=saved['keys'].tolist()
            rows=saved['data']
        assert rows.shape==(2,2*n,len(keys))
        def field(key):
            return rows[:,:,keys.index(key)]
        assert np.all(field('wins').sum(0)+field('timeout')[0]==1)
        assert np.array_equal(*field('timeout')) and np.array_equal(*field('hands'))
        assert np.all(field('margin').sum(0)==0)
        for metric,factor in [('points',250),('tricks',12),('contracts',1),('leads',12)]:
            assert np.all(field(metric).sum(0)==field('hands')[0]*factor)
        assert np.all(field('made')+field('sets')==field('contracts'))
        for player,rival,row in [(a,b,rows[0]),(b,a,rows[1])]:
            pool[player].append(row)
            wins=row[:,keys.index('wins')].reshape(-1,2).mean(1)
            matrix[player][rival]=dict(win=round(100*wins.mean(),3),ci=interval(wins))
            for block,blockrow in enumerate(np.split(row,2),1):
                results.append(dict(player=player,opponent=rival,block=block,games=len(blockrow),
                                    **dict(zip(keys,blockrow.sum(0).tolist()))))
    data['games']=len(results)*n//2
    data['hands']=sum(r['hands'] for r in results)//2
    data['matrix']=matrix
    data['players']={}
    for name,group in pool.items():
        sums=np.sum(group,axis=0)
        stats=dict(zip(keys,sums.sum(0).tolist()))
        wins=sums[:,keys.index('wins')].reshape(-1,2).mean(1)/len(group)
        data['players'][name]=dict(games=len(group)*2*n,ci=interval(wins),
            split=[round(100*x.mean(),3) for x in np.split(wins,2)],**stats)
    data['tests']=[json.loads((folder/f'probe-{k}.json').read_text()) for k in (1,2)]
    for test in data['tests']:
        assert [row['player'] for row in test]==names
    with (folder/'league.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    (folder/'summary.json').write_text(json.dumps(data,allow_nan=False))
    return data


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    data=summarize(parser.parse_args().folder)
    print(data['games'],'games',data['hands'],'hands')
    for name,t in data['players'].items():
        print(name,round(100*t['wins']/t['games'],2),t['ci'],t['split'],
              {k:round(t[k]/t[d]*m,3) for k,d,m in [('allBids','allChances',100),('made','contracts',100),
                ('price','contracts',1),('sendTrump','contracts',1),('sendA','contracts',1),
                ('firstAce','contracts',100),('floor','games',100),('points','hands',1)]})
