"""Duplicate deal panels and replay checks against the independent Python game."""
import numpy as np
from game import Deal, DECK, label


def reconstruct(deck,dealer):
    assert sorted(deck)==sorted(DECK)
    g=Deal(0,dealer)
    g.hands=[sorted(map(int,deck[s::4])) for s in range(4)]
    return g


def replay(deck,actions,estimates,info,side,dealer,match=None):
    g=reconstruct(deck,dealer)
    describe=label
    if match is not None:
        from house import describe
        if match.done or match.hand.dealer!=dealer:
            raise RuntimeError("Unexpected match continuation")
        match.hand.hands=g.hands
        g=match.hand
    frames=[]
    for j in range(info[2]):
        v=g.view()
        a=int(actions[j])
        data=vars(v).copy()
        data.update(action=a,text=describe(a))
        if estimates[j,0]>=0:
            data['expected']=estimates[j].reshape(4,6).sum(1).astype(float).round(2).tolist()
            data['actual']=[sum(c//6==k for c in g.hands[v.seat^2]) for k in range(4)]
        frames.append(data)
        g.step(a)
    if (g.scores!=info[:2].tolist() or g.points!=info[8:10].tolist()
            or list(g.melds)!=info[10:14].tolist() or g.trump!=info[15] or g.bid!=info[14]):
        raise RuntimeError("GPU replay disagrees with CPU oracle")
    return dict(side=side,scores=g.scores,points=g.points,dealer=dealer,frames=frames)


def ci(x):
    return float(1.96*x.std(ddof=1)/np.sqrt(len(x))) if len(x)>1 else None


def evaluate(arena,weights,seed,groups,prior,opponents=(),raw=None):
    # First two rows are paired views of the same policy against the same bot.
    matches=[('Full history',1,0,None,None),('Partner bids hidden',1,1,None,None),
             ('Varied raises',2,0,None,None),('Varied masked',2,1,None,None)]
    matches.extend((name,3,0,other,p) for name,other,p in opponents)
    rows,games=[],{}
    for name,mode,mask,other,other_prior in matches:
        panels=[]
        beliefs=np.zeros(3)
        for start in range(0,groups,arena.n//2):
            size=min(groups-start,arena.n//2)*2
            info=arena.play(weights,seed,mode,mask,prior,other,other_prior,start=start)[:size].get()
            panels.append(info)
            beliefs+=arena.diagnostic[:size].sum(axis=0,dtype='d').get()
            if not start:
                games[name]=[replay(arena.decks[i].get(),arena.moves[i].get(),arena.estimate[i].get(),
                                    info[i],i,0) for i in (0,1)]
        results=np.concatenate(panels)
        if raw is not None:
            raw[name]=results
        delta=(results[:,0]-results[:,1]).astype(float)
        delta[1::2]*=-1
        margins=delta.reshape(-1,2).mean(1)
        shares=((np.sign(delta)+1)/2).reshape(-1,2).mean(1)
        counts=results[:,3:8].sum(0)
        auction=dict(zip(('voluntary_bids','opportunities','jumps','contracts','made'),map(int,counts)))
        row=dict(name=name,share=float(shares.mean()),ci=ci(shares),margin=float(margins.mean()),
                 margin_ci=ci(margins),hands=groups*2,auction=auction,
                 auction_loss=float(beliefs[0]/max(1,beliefs[2])),
                 count_loss=float(beliefs[1]/max(1,beliefs[2])),decisions=int(beliefs[2]))
        if mask:
            effect=normal-margins
            row.update(lift=float(effect.mean()),lift_ci=ci(effect))
        else:
            normal=margins
        rows.append(row)
    return rows,games
