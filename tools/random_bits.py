"""Frozen v5 self-play opponents with persistent random low-precision weights."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np

from gpu import cp, HAND_FEATURES
from gpu_train import stream
from house import RULES
from match_gpu import Matches
from tools.perturb import perturb, SEEDS
from tools.quantize import DecisionProbe, roundtrip, stats

FRACTIONS=(10,25,50)
MATRICES=(0,2,4,6,8)


def binary(w):
    """One sign bit and shared mean absolute weight per 32 inputs per output."""
    blocks=w.reshape(-1,32,w.shape[1])
    scale=np.abs(blocks.astype('f')).mean(1,keepdims=True)
    return np.where(blocks<0,-scale,scale).reshape(w.shape).astype('e')


def roster(arrays):
    base=[cp.asarray(a) for a in arrays]
    rounded={b:{i:cp.asarray(binary(arrays[i]) if b==1 else roundtrip(arrays[i],2)[0])
                for i in MATRICES} for b in (1,2)}
    yield 'base',base
    for letter,seed in zip('ABCDE',SEEDS):
        rng=cp.random.RandomState(seed)
        selectors={i:rng.random_sample(base[i].shape,dtype='f') for i in MATRICES}
        gaussian={i:rng.standard_normal(base[i].shape,dtype='f') for i in MATRICES}
        for b in (2,1):
            for pct in FRACTIONS:
                player=base.copy()
                noise=base.copy()
                column=base.copy()
                for i in MATRICES:
                    x=base[i]
                    take=selectors[i]<pct*.01
                    player[i]=cp.where(take,rounded[b][i],x)
                    if pct==25 or (b==2 and pct==10):
                        # Match the squared perturbation per layer on the identical mask.
                        diff=player[i].astype('f')-x
                        z=cp.where(take,gaussian[i],cp.float32(0))
                        scale=cp.sqrt((diff*diff).sum()/cp.maximum((z*z).sum(),cp.float32(1e-30)))
                        noise[i]=(x+z*scale).astype('e')
                        # Separate policy and auxiliary outputs, and match each lag.
                        shape=(-1,HAND_FEATURES if i==8 else len(x),x.shape[1])
                        num=(diff*diff).reshape(shape).sum(1,keepdims=True)
                        den=(z*z).reshape(shape).sum(1,keepdims=True)
                        factor=cp.sqrt(num/cp.maximum(den,cp.float32(1e-30)))
                        column[i]=(x+(z.reshape(shape)*factor).reshape(x.shape)).astype('e')
                yield f'q{b}_{pct}_{letter}',player
                if pct==25 or (b==2 and pct==10):
                    yield f'noise{b}_{pct}_{letter}',noise
                    yield f'column{b}_{pct}_{letter}',column
        yield 'sparse3_'+letter,perturb(base,seed,3.)[0]


def matchups(players,folder,pairs,seed):
    base=players['base']
    arena=Matches(2*pairs,64)
    arena.unguided=arena.unguided_opponent=True
    for name,weights in players.items():
        if name=='base':
            continue
        file=folder/(name+'.npy')
        start=monotonic()
        if not file.exists():
            g=arena.play_games(weights,seed,mode=3,prior=0.,other=base,other_prior=0.,
                               capture=True)[0].get()
            assert g.shape==(2*pairs,9)
            tmp=file.with_suffix('.tmp.npy')
            np.save(tmp,g)
            tmp.replace(file)
        g=np.load(file)
        print(name,round(100*stats(g)['share'],2),round(monotonic()-start,2),'s',flush=True)


class StyleProbe(DecisionProbe):
    def reference_features(self,ids,states,legal,values):
        # Difference between Echo's best two legal policy scores. Not game equity.
        top=cp.sort(values,axis=1)[:,-2:]
        self.features.append(cp.column_stack((
            ids//2,top[:,1]-top[:,0],legal[:,28],states[:,756],
            cp.argmax(states[:,568:572],axis=1),states[:,5:24:6].sum(1)>0,
            states[:,566])).get())


def probe(players,folder,seed):
    arena=StyleProbe(1024,64,1)
    arena.players=list(players.values())
    arena.features=[]
    arena.parts=[]
    arena.unguided=arena.unguided_opponent=True
    base=players['base']
    games=arena.play_games(base,seed,mode=3,prior=0.,other=base,other_prior=0.)[0].get()
    assert np.array_equal(games[::2,:3],games[1::2,:3])
    phase,original,*actions=np.concatenate(arena.parts,axis=1)
    deal,gap,canpass,leading,trump,hasace,partner=np.concatenate(arena.features).T
    assert np.isfinite(gap).all() and (gap>=0).all()
    assert len(players)==len(actions)
    print(len(phase),'choices, batch control',int((original!=actions[0]).sum()),flush=True)
    np.savez_compressed(folder/'decisions.npz',names=list(players),phase=phase,actions=np.stack(actions),
                        deal=deal,gap=gap,canpass=canpass,leading=leading,trump=trump,
                        hasace=hasace,partner=partner)


def signal(players,folder,seed):
    """On actual first-hand opener wins, change 250 to 275 with the same trump."""
    from gpu import Arena
    from tools.pass_test import send
    n=8192
    arena=Arena(n,train=False)
    arena.rules=RULES
    arena.unguided=arena.unguided_opponent=True
    arena.context=arena.other_context=cp.zeros((4*n,1024),'e')
    base=players['base']
    rows=cp.arange(0,2*n,2,dtype='i')
    total=64*n
    scores=cp.zeros((2*total,2),'i')
    chosen=[]
    for start in range(0,total,n):
        arena.play(base,seed,mode=3,prior=0.,other=base,other_prior=0.,start=start,
                   match=(rows,scores,0,64))
        actual=arena.moves[:,:9].copy()
        keep=((actual[:,0]>=29)&(actual[:,0]<=30)&(actual[:,1:4]==28).all(1))
        chosen.append(cp.column_stack((rows[keep]+2*start,actual[keep])))
    sample=cp.concatenate(chosen)[:n]
    assert len(sample)>0
    active=sample[:,0].astype('i',copy=True)
    natural=sample[:,1:]
    selected=[]
    for name,w in players.items():
        args=arena,w,arena.context,seed,0,(active,scores,0,64)
        x,a=send(*args,29,natural[:,4])
        y,b=send(*args,30,natural[:,4])
        if name=='base':
            diff=cp.where((x!=y).any(0))[0].get()
            assert list(diff)==[434,438,577]
            ok=cp.where(natural[:,:1]==29,a,b)
            assert bool((cp.sort(ok[:,5:9],axis=1)==cp.sort(natural[:,5:9],axis=1)).all())
        selected.append(cp.stack((a[:,5:9],b[:,5:9])))
    pairs=np.sort(cp.stack(selected).get(),axis=-1)
    print('Pass tests',pairs.shape[2],flush=True)
    np.savez_compressed(folder/'signal.npz',names=list(players),packets=pairs)


def margins(phase,gap):
    close=np.zeros(len(phase),bool)
    clear=close.copy()
    for p in np.unique(phase):
        rows=phase==p
        low,high=np.quantile(gap[rows],[.25,.75])
        close|=rows&(gap<=low)
        clear|=rows&(gap>=high)
    return close,clear


def report(k,folder):
    meta=json.loads((folder/'manifest.json').read_text())
    assert meta['checkpoint']==k
    with np.load(folder/'decisions.npz') as d,np.load(folder/'signal.npz') as s:
        names,actions,phase=d['names'],d['actions'],d['phase']
        assert names[0]=='base' and np.array_equal(names,s['names'])
        packets=s['packets']
        close,clear=margins(phase,d['gap'])
        bid=(phase==0)&(d['canpass']>0)
        over_partner=bid&(d['partner']>0)
        lead=(phase==4)&(d['leading']>0)
        ace=lead&(d['hasace']>0)
        early=d['deal']<256
        trump=d['trump']
    def pct(mask):
        return round(100*mask.mean(),4)
    rows=[]
    for name,a,(low,high) in zip(names,actions,packets,strict=True):
        diff=a!=actions[0]
        row=dict(checkpoint=k,player=name,choices=len(a),changed_pct=pct(diff),
                 close_pct=pct(diff[close]),clear_pct=pct(diff[clear]),
                 changed_bid_pct=pct(diff[bid]),changed_play_pct=pct(diff[phase==4]),
                 raise_pct=pct(a[bid]>28),raise_first_pct=pct(a[bid&early]>28),
                 raise_second_pct=pct(a[bid&~early]>28),over_partner_pct=pct(a[over_partner]>28),
                 ace_lead_pct=pct(a[ace]%6==5),
                 trump_lead_pct=pct(a[lead]//6==trump[lead]),pass_tests=len(low),
                 pass_changed=int((low!=high).any(1).sum()))
        if name!='base':
            group=name.rsplit('_',1)[0]
            peers=[i for i,key in enumerate(names) if key!=name and key.rsplit('_',1)[0]==group]
            row['peer_disagreement_pct']=pct(actions[peers]!=a)
            g=np.load(folder/(name+'.npy'))
            assert g.shape==(2*meta['pairs'],9)
            r=stats(g)
            row.update(games=len(g),wins=r['wins'],timeouts=r['timeouts'],
                       score_pct=round(100*r['share'],4),ci95_pp=round(100*r['ci95'],4),
                       both=r['both'],neither=r['neither'],hands=r['hands'],
                       voluntary_bids=g[:,3].sum(),opportunities=g[:,4].sum(),
                       contracts=g[:,6].sum(),made=g[:,7].sum())
        rows.append(row)
    with (folder/'players.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[-1],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def run(k,folder,pairs,mode):
    if mode=='report':
        return report(k,folder)
    path=Path('runs/Echo')/f'model-{k:04d}.npz'
    with (path.parent/'evals.jsonl').open() as f:
        panel=next(p for p in map(json.loads,f) if p['checkpoint']==k)
    assert panel['rules']==RULES and panel['unguided'] and pairs>1
    with np.load(path,allow_pickle=False) as z:
        assert int(z['updates'])==panel['step']
        arrays=[z[f'arr_{i}'].astype('e') for i in range(9)]
    seed=stream(f'echo-random-bits/{k}/games/v1')
    meta=dict(checkpoint=k,matches=panel['matches'],rules=RULES,pairs=pairs,
              seed=seed,seeds=list(SEEDS),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    folder.mkdir(parents=True,exist_ok=True)
    file=folder/'manifest.json'
    if file.exists() and json.loads(file.read_text())!=meta:
        raise ValueError('Choose an empty output directory')
    file.write_text(json.dumps(meta,indent=2))
    players=dict(roster(arrays))
    print(k,len(players)-1,'opponents',flush=True)
    if mode=='games':
        matchups(players,folder,pairs,seed)
    elif mode=='signal':
        signal(players,folder,stream(f'echo-random-bits/{k}/signal/v1'))
    else:
        probe(players,folder,stream(f'echo-random-bits/{k}/moves/v1'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=int)
    parser.add_argument('folder',type=Path)
    parser.add_argument('mode',choices=['games','probe','signal','report'])
    parser.add_argument('--pairs',type=int,default=1024)
    args=parser.parse_args()
    run(args.checkpoint,args.folder,args.pairs,args.mode)
