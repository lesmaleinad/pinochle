"""Offline, weight-only quantization of one published Echo policy."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from gpu import cp, Network
from gpu_train import stream
from house import RULES
from match_gpu import Matches

BITS = (8,6,5,4,3,2)


def roundtrip(w, bits, group=32, *, sink=None):
    """Affine blocks along the input axis per output. Store FP16 min and step."""
    if w.ndim == 1 or bits==16:
        if sink is not None:
            sink.write(w.astype('<f2',copy=False).tobytes())
        return w,w.nbytes
    assert w.shape[0]%group==0 and group%8==0 and w.dtype==np.float16
    blocks = w.T.reshape(-1,group).astype('f')
    low = blocks.min(1,keepdims=True).astype('e')
    step = ((blocks.max(1,keepdims=True)-low)/((1<<bits)-1)).astype('e')
    safe = np.where(step==0,1,step).astype('f')
    code = np.rint((blocks-low)/safe).clip(0,(1<<bits)-1).astype('B')
    # Each plane is packed separately. Measure the actual packed payload.
    packed = [np.packbits((code>>i)&1) for i in range(bits)]
    if sink is not None:
        # Same codes and metadata, ordered for contiguous browser expansion.
        for a in (low,step):
            sink.write(a.reshape(w.shape[1],-1).T.astype('<f2',copy=False).tobytes())
        ordered = code.reshape(w.T.shape).T
        for i in range(bits):
            sink.write(np.packbits((ordered>>i)&1).tobytes())
    decoded = np.zeros(code.size,'B')
    for i,plane in enumerate(packed):
        decoded |= np.unpackbits(plane)<<i
    assert np.array_equal(code.ravel(),decoded)
    out = decoded.reshape(code.shape)*step.astype('f')+low
    size = low.nbytes+step.nbytes+sum(p.nbytes for p in packed)
    return np.ascontiguousarray(out.reshape(w.T.shape).T,dtype='e'),size


def policy(arrays, bits, body=None):
    layers = [roundtrip(w,body if body and i<8 else bits) for i,w in enumerate(arrays)]
    return [cp.asarray(w) for w,_ in layers],sum(n for _,n in layers)


def stats(games):
    won = games[:,8]==np.arange(len(games))%2
    timeout = games[:,8]<0
    pair = (won+.5*timeout).reshape(-1,2).mean(1)
    return dict(games=len(games),wins=int(won.sum()),timeouts=int(timeout.sum()),
                share=float(pair.mean()),ci95=float(1.96*pair.std(ddof=1)/np.sqrt(len(pair))),
                both=int((pair==1).sum()),neither=int((pair==0).sum()),
                hands=int(games[:,2].sum()))


class DecisionProbe(Matches):
    """Teacher-forced single decisions from the uncompressed greedy policy."""
    def reference_features(self,ids,states,legal,values):
        """Optional extra diagnostics for the first policy in the batch."""

    def play(self,*args,match,**kw):
        info=super().play(*args,match=match,audit=True,**kw)
        ids,_,turn,_=match
        n=len(ids)
        # Identical FP16 sides give duplicate rows. Keep only one per game.
        rec=self.records.reshape(-1,40)[:61*n].view(cp.uint32)
        mask=rec[:,:2].copy().view(cp.uint64).ravel()
        selected=cp.flatnonzero(((mask&(mask-1))!=0) & ((ids[cp.arange(61*n)%n]%2)==0))
        if not len(selected):
            return info
        legal=(mask[selected,None]>>cp.arange(60,dtype=cp.uint64))&1
        phase=rec[selected,9]
        reference=rec[selected,5]
        assert bool(cp.all(rec[selected,6]==0xffffffff))
        assert bool(cp.all(legal[cp.arange(len(selected)),reference]))
        actions=cp.arange(60,dtype=cp.int32)[None,:]
        shift=rec[selected,7:8].astype(cp.int32)
        cols=cp.maximum(0,actions-shift*(actions>28))
        states=self.xs.reshape(-1,768)[selected]
        actor=4*(selected%n)+self.seats.ravel()[selected]
        seats=cp.zeros(len(selected),'i')
        rows=[phase,reference]
        for j,w in enumerate(self.players):
            self.project(ids,turn,[w[8]])
            context=cp.repeat(self.context[actor],4,axis=0)
            scores=Network.forward(states,w,context=context,seats=seats)
            logits=cp.take_along_axis(scores,cols,axis=1)
            values=cp.where(legal,5*cp.tanh(logits*.2),-cp.inf)
            if not j:
                self.reference_features(ids[selected%n],states,legal,values)
            choice=cp.argmax(values,axis=1)
            rows.append(choice)
        self.parts.append(cp.stack(rows).astype('B').get())
        return info


def probe(arrays,folder,k,levels,body):
    arena=DecisionProbe(1024,64,1)
    arena.players=[policy(arrays,16)[0]]+[policy(arrays,b,body)[0] for b in levels]
    arena.parts=[]
    arena.unguided=arena.unguided_opponent=True
    base=arena.players[0]
    results=arena.play_games(base,stream(f'echo-quant-moves/{k}/v1'),mode=3,prior=0.,
                             other=base,other_prior=0.)[0].get()
    assert np.array_equal(results[::2,:3],results[1::2,:3])
    phase,original,reference,*choices=np.concatenate(arena.parts,axis=1)
    groups={name:phase==i for i,name in enumerate(('bid','trump','send','return','play'))}
    groups['all']=phase<5
    # All comparisons use the same matrix shapes, including the FP16 reference.
    output=dict(batch_control_changes=int((reference!=original).sum()))
    for bits,choice in zip(levels,choices):
        out={name:dict(count=int(mask.sum()),same=int(((choice==reference)&mask).sum()))
             for name,mask in groups.items()}
        output[bits]=out
        print(bits,{name:round(100*r['same']/r['count'],3) for name,r in out.items()},flush=True)
    (folder/'moves.json').write_text(json.dumps(output,indent=2))


def run(k,folder,pairs,probe_only=False,hybrid=False):
    path=Path('runs/Echo')/f'model-{k:04d}.npz'
    panel=next(p for p in map(json.loads,open(path.parent/'evals.jsonl')) if p['checkpoint']==k)
    assert panel['rules']==RULES and panel['unguided'] and pairs>1
    with np.load(path,allow_pickle=False) as z:
        assert int(z['updates'])==panel['step']
        arrays=[z[f'arr_{i}'] for i in range(9)]
    assert all(w.dtype==np.float16 for w in arrays)
    levels,body=((3,2),8) if hybrid else (BITS,None)
    seed=stream(f'echo-quant-duel/{k}/v1')
    meta=dict(checkpoint=k,training_games=panel['matches'],rules=RULES,pairs=pairs,
              seed=seed,group=32,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if body:
        meta['body_bits']=body
    folder.mkdir(parents=True,exist_ok=True)
    file=folder/'manifest.json'
    if file.exists() and json.loads(file.read_text())!=meta:
        raise ValueError('Choose a fresh output folder')
    file.write_text(json.dumps(meta,indent=2))
    if probe_only:
        return probe(arrays,folder,k,levels,body)
    arena=Matches(min(8192,pairs*2),64)
    arena.unguided=arena.unguided_opponent=True
    base,size=policy(arrays,16)
    print('FP16',size,'bytes',meta,flush=True)
    rows={}
    for bits in levels:
        t=time.monotonic()
        weights,nbytes=policy(arrays,bits,body)
        raw=folder/f'q{bits}.npy'
        if not raw.exists():
            batches=[]
            for start in range(0,pairs,arena.n//2):
                result=arena.play_games(weights,seed,mode=3,prior=0.,other=base,other_prior=0.,
                        start=start,capture=start==0,count=min(arena.n,2*(pairs-start)))[0]
                batches.append(result.get())
            np.save(raw,np.concatenate(batches))
        games=np.load(raw)
        assert games.shape==(2*pairs,9)
        rows[bits]=dict(bytes=nbytes,**stats(games))
        print(bits,rows[bits],round(time.monotonic()-t,2),'s',flush=True)
    (folder/'matches.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=int)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--pairs',type=int,default=32768)
    parser.add_argument('--probe',action='store_true',help='Compare identical non-forced decisions only')
    parser.add_argument('--hybrid',action='store_true',help='Use 8-bit layers with 3- or 2-bit history')
    args=parser.parse_args()
    run(args.checkpoint,args.folder,args.pairs,args.probe,args.hybrid)
