"""Paired match test against the same policy with some or all prior inputs hidden."""
import argparse
import json
from pathlib import Path

import numpy as np

from gpu import HAND_FEATURES, Network
from gpu_eval import ci
from gpu_train import MEMORY_OBS, checkpoint_spec, read, stream
from match_gpu import Matches


FIELDS={'all':slice(None),'packets':slice(32,48),'tricks':slice(48,160),'bids':slice(0,4)}


def compare(folder, checkpoint, pairs=1024, hide='all'):
    cfg=read(folder/'config.json')
    spec=checkpoint_spec(folder,cfg,checkpoint)
    if cfg['observation']!=MEMORY_OBS or not spec.get('unguided') or pairs<2:
        raise ValueError('Use a state-only memory checkpoint and at least two pairs')
    net=Network(spec['width'],0,spec['memory'])
    net.load(folder/f'model-{checkpoint:04}.npz')
    full=net.frozen()
    blind=full[:8]+[full[8].copy()]
    blind[8].reshape(-1,HAND_FEATURES,spec['memory'])[:,FIELDS[hide],:]=0
    arena=Matches(min(2*pairs,2048),cfg['plan']['match_cap'],rules=spec['rules'])
    arena.unguided=arena.unguided_opponent=True
    seed=stream(f"memory-test/{cfg['plan']['eval_seed']}/{checkpoint}")
    games=[]
    for start in range(0,pairs,arena.n//2):
        result,_,_=arena.play_games(full,seed,mode=3,prior=0,other=blind,other_prior=0,
                                    start=start,count=min(arena.n,2*(pairs-start)))
        games.append(result.get())
    games=np.concatenate(games)
    wins=games[:,8]==np.arange(2*pairs)%2
    timeout=games[:,8]<0
    share=(wins+.5*timeout).reshape(-1,2).mean(1)
    return dict(run=folder.name,checkpoint=checkpoint,hidden=hide,seed=seed,pairs=pairs,
                wins=int(wins.sum()),losses=int((~wins & ~timeout).sum()),
                timeouts=int(timeout.sum()),share=float(share.mean()),ci95=ci(share))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('checkpoint',type=int)
    parser.add_argument('--pairs',type=int,default=1024)
    parser.add_argument('--hide',choices=FIELDS,default='all')
    args=parser.parse_args()
    print(json.dumps(compare(args.folder,args.checkpoint,args.pairs,args.hide)))
