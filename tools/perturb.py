"""Frozen Echo sparse-noise tournament. Offline only, with no training or room writes."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np

from gpu import Network, cp
from gpu_train import stream
from house import RULES
from match_gpu import Matches

SEEDS = (51041, 51042, 51043, 51044, 51045)
SCALES = (0.75, 3.)
LABELS = ['Echo']+[c+level for c in 'ABCDE' for level in ('1','2')]


def perturb(base,seed,scale,count=4096):
    """Same positions and standard normal draws within each pair. No action labels."""
    rng=np.random.default_rng(seed)
    out=list(base)
    changes=0
    for i,take in [(0,count//4),(2,count//4),(4,count//4),(6,count//8),(8,count//8)]:
        w=base[i]
        cols=60 if i==6 else w.shape[1]
        flat=rng.choice(w.shape[0]*cols,take,replace=False)
        row,col=cp.asarray(flat//cols),cp.asarray(flat%cols)
        sd=float(cp.std(w[:,:cols].astype('f')))
        noise=cp.asarray(rng.standard_normal(take)*sd*scale,'f')
        out[i]=w.copy()
        before=w[row,col]
        after=(before.astype('f')+noise).astype('e')
        out[i][row,col]=after
        changes+=int((before!=after).sum())
    return out,changes


def roster(checkpoint):
    net = Network(1024,0,1024)
    net.load(checkpoint)
    base = net.frozen()
    players = [base]
    counts = [0]
    for seed in SEEDS:
        for scale in SCALES:
            w,count = perturb(base,seed,scale)
            players.append(w)
            counts.append(count)
    return players,counts


class League(Matches):
    """Retain traces through compaction to tally the two partnerships separately."""
    def play(self,*args,match,**kw):
        info = super().play(*args,match=match,**kw)
        ids,scores,turn,_ = match
        self.parts.append(cp.column_stack((ids,cp.full_like(ids,turn),scores[ids],
                                           self.moves[:len(ids),:61],info)))
        return info


def telemetry(h,result):
    ids,turn = h[:,:2].T
    scores,moves,info = h[:,2:4],h[:,4:65],h[:,65:]
    bids = moves[:,:4]
    first = (ids//2+turn+1)%4
    bidder = (first+bids.argmax(1))%4
    owner = bidder%2
    k = np.arange(len(ids))
    price,trump = info[:,14:16].T
    assert np.array_equal(info[:,6],owner==ids%2)
    assert np.array_equal(price,250+25*(bids.max(1)-29))
    assert np.array_equal(trump,moves[:,4]-24)
    assert np.array_equal(np.bincount(ids),result[:,2])
    sent,back = moves[:,5:9],moves[:,9:13]
    same = (np.sort(sent,axis=1)==np.sort(back,axis=1)).all(1)
    returned = sum(np.minimum((sent==c).sum(1),(back==c).sum(1)) for c in range(24))
    made = info[k,owner]>=price
    leader = bidder
    leads,winners,points = [],[],[]
    for trick in moves[:,13:].reshape(len(ids),12,4).transpose(1,0,2):
        leads.append(leader%2)
        power = (trick%6)+np.where(trick//6==trump[:,None],12,
                                    np.where(trick//6==trick[:,:1]//6,6,0))
        leader = (leader+power.argmax(1))%4
        winners.append(leader%2)
        points.append(np.array([0,0,5,5,10,10])[trick%6].sum(1))
    points[-1] += 10
    leads,winners,points = map(np.column_stack,(leads,winners,points))
    assert np.array_equal((points*(winners==0)).sum(1),info[:,8])
    out = []
    for side in (0,1):
        team = (ids%2)^side
        own = owner==team
        def total(x):
            return np.bincount(ids,weights=x,minlength=len(result)).astype(np.int32)
        def contracts(x):
            return total(own*x)
        def team_tricks(x):
            return total(((leads==team[:,None])*x).sum(1))
        leading = moves[:,13::4]
        meld = info[k,10+team]+info[k,12+team]
        ownlead = first%2==team
        stats = dict(hands=total(np.ones(len(ids))),openings=total(ownlead),
            above250=total(ownlead&(bids[:,0]>29)),contracts=total(own),price=contracts(price),
            made=contracts(made),big=contracts(price>=350),sets=contracts(~made),
            points=total(info[k,8+team]),tricks=total((winners==team[:,None]).sum(1)),
            shutouts=total((winners!=team[:,None]).all(1)),meld=total(meld),net=total(info[k,team]),
            bidderPoints=contracts(info[k,8+team]),bidderMeld=contracts(meld),
            firstTrump=contracts(leading[:,0]//6==trump),firstAce=contracts(leading[:,0]%6==5),
            leads=team_tricks(leading>=0),trumpLeads=team_tricks(leading//6==trump[:,None]),
            aceLeads=team_tricks(leading%6==5),lowLeads=team_tricks(leading%6<2),
            holdLead=team_tricks(winners==leads),last=total(winners[:,-1]==team),
            returned=contracts(returned),allBack=contracts(same))
        for suit,name in enumerate(('clubs','diamonds','hearts','spades')):
            stats[name]=contracts(trump==suit)
        for prefix,packet in [('send',sent),('back',back)]:
            stats[prefix+'Trump']=contracts((packet//6==trump[:,None]).sum(1))
            for r,label in enumerate(('9','J','Q','K','10','A')):
                stats[prefix+label]=contracts((packet%6==r).sum(1))
        for j in (1,2,3):
            prior = bids[:,:j]
            price_code = prior.max(1)
            can = ((first+j)%2==team)&(price_code<59)
            bid = bids[:,j]>28
            partner = ((first+prior.argmax(1))%2==team)
            for name,eligible in [('all',can),('partner',can&partner),('rival',can&~partner),
                                  ('early',can&(turn==0)),('finish',can&(scores[k,team]>=1700)),
                                  ('behind',can&(scores[k,team]<scores[k,1-team])),
                                  ('seat'+str(j+1),can)]:
                for suffix,mask in [('Chances',eligible),('Bids',eligible&bid),
                                    ('Jumps',eligible&(bids[:,j]>price_code+1))]:
                    key=name+suffix
                    stats[key]=stats.get(key,0)+total(mask)
        t = np.arange(len(result))%2 ^ side
        stats.update(wins=(result[:,8]==t).astype(int),timeout=(result[:,8]<0).astype(int),
                     floor=(result[np.arange(len(result)),t]<=-2000).astype(int),
                     margin=(result[:,0]-result[:,1])*(1-2*t))
        if not side:
            for col,name in enumerate(('allBids','allChances','allJumps','contracts','made'),3):
                assert np.array_equal(stats[name],result[:,col]), name
        out.append(stats)
    return out


def run(folder,checkpoint,pairs):
    path=Path('runs/Echo')/f'model-{checkpoint:04d}.npz'
    panel=next(p for p in map(json.loads,open(path.parent/'evals.jsonl')) if p['checkpoint']==checkpoint)
    assert panel['rules']==RULES and panel['unguided'] and pairs%8==0
    with np.load(path) as saved:
        assert int(saved['updates'])==panel['step']
    players,counts=roster(path)
    seed=stream(f'echo-sparse-round-robin/{checkpoint}/v1')
    meta=dict(checkpoint=checkpoint,matches=panel['matches'],rules=RULES,pairs=pairs,
              labels=LABELS,scales=SCALES,seeds=SEEDS,deal_seed=seed,changed=counts,
              source_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    folder.mkdir(parents=True,exist_ok=True)
    manifest=folder/'manifest.json'
    text=json.dumps(meta,indent=2)
    if manifest.exists() and manifest.read_text()!=text:
        raise ValueError('Use a new output directory')
    manifest.write_text(text)
    print(text,flush=True)
    arena=League(2*pairs,64)
    arena.unguided=arena.unguided_opponent=True
    for i,j in combinations(range(len(players)),2):
        stem=folder/f'{LABELS[i]}-{LABELS[j]}'
        target=stem.with_suffix('.npz')
        if target.exists():
            continue
        started=time.monotonic()
        arena.parts=[]
        r=arena.play_games(players[i],seed,mode=3,prior=0.,other=players[j],other_prior=0.,
                           capture=True)[0].get()
        data=telemetry(cp.concatenate(arena.parts).get(),r)
        keys=list(data[0])
        matrix=np.stack([np.column_stack([team[k] for k in keys]) for team in data]).astype(np.int32)
        tmp=stem.with_suffix('.new.npz')
        np.savez_compressed(tmp,data=matrix,keys=keys)
        tmp.replace(target)
        print(stem.name,round(data[0]['wins'].mean()*100,2),int(r[:,2].sum()),'hands',
              round(time.monotonic()-started,2),'s',flush=True)


def probe(folder):
    """Score all policies on identical held-out, non-forced Echo positions."""
    meta=json.loads((folder/'manifest.json').read_text())
    path=Path('runs/Echo')/f"model-{meta['checkpoint']:04d}.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==meta['source_sha256']
    players,counts=roster(path)
    assert counts==meta['changed'] and RULES==meta['rules']
    arena=Matches(2048,64,4)
    arena.unguided=True
    for block in (1,2):
        seed=stream(f"echo-sparse-decisions/{meta['checkpoint']}/{block}")
        arena.play_games(players[0],seed,prior=0.)
        records=arena.actions[:arena.used].get()
        legal=records[:,:8].copy().view(np.uint64).ravel()
        take=np.flatnonzero((legal&(legal-1))!=0)
        phase=records[take,36:].copy().view(np.int32).ravel()
        shift=records[take,28:32].copy().view(np.int32)
        actions=np.arange(60)[None,:]
        cols=actions-(actions>28)*shift
        ok=((legal[take,None]>>np.arange(60,dtype=np.uint64))&1).astype(bool)
        states=arena.states
        trump=cp.argmax(states[take,568:572],axis=1).get()
        lead=(states[take,756].get()==1)&(phase==4)
        bid=ok[:,28]&(phase==0)
        partner=states[take,566].get()==1
        groups=dict(all=phase>=0,bid=phase==0,optional=bid,partner=bid&partner,
                    name=phase==1,send=phase==2,back=phase==3,play=phase==4,lead=lead)
        outputs=[]
        for label,w in zip(LABELS,players):
            ys=[]
            for row in range(0,len(take),4096):
                ids=cp.asarray(take[row:row+4096])
                previous=arena.prior_hands(ids,stop=63).astype('e')
                # Each gathered history already belongs to the actor.
                ctx=cp.repeat(previous@w[8],4,axis=0)
                y=Network.forward(states[ids],w,context=ctx,seats=cp.zeros(len(ids),'i'))
                ys.append(y[:,:60].get())
            z=np.take_along_axis(np.concatenate(ys),cols,axis=1)
            z=np.where(ok,5*np.tanh(z/5),-np.inf)
            c=z.argmax(1)
            p=np.exp(z-z.max(1,keepdims=True))
            p/=p.sum(1,keepdims=True)
            assert np.isfinite(p).all() and ok[np.arange(len(c)),c].all()
            if label=='Echo':
                ref,p0=c,p
            item=dict(player=label,block=block,tv=float(np.abs(p-p0).sum(1).mean()/2))
            for key,mask in groups.items():
                item[key+'N']=int(mask.sum())
                item[key+'Changed']=float((c[mask]!=ref[mask]).mean())
            item.update(raiseRate=float((c[bid]>28).mean()),
                        jumpRate=float((c[bid]>29+shift[bid,0]).mean()),
                        leadAce=float((c[lead]%6==5).mean()),
                        leadTrump=float((c[lead]//6==trump[lead]).mean()))
            for key in ('send','back','play'):
                mask=groups[key]
                item[key+'Trump']=float((c[mask]//6==trump[mask]).mean())
                item[key+'Ace']=float((c[mask]%6==5).mean())
            outputs.append(item)
            print(block,label,len(c),round(item['allChanged'],4),flush=True)
        (folder/f'probe-{block}.json').write_text(json.dumps(outputs,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=int)
    parser.add_argument('output',type=Path)
    parser.add_argument('--pairs',type=int,default=1024)
    args=parser.parse_args()
    run(args.output,args.checkpoint,args.pairs)
    probe(args.output)
