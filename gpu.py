"""GPU-resident single-deck Pinochle and a history-aware residual policy."""
import os
from pathlib import Path
import sys
import time
import numpy as np
import house

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("CUPY_TF32", "1")
os.environ.setdefault("CUPY_CACHE_DIR", str(ROOT/".cache"))
blas = Path(sys.prefix)/"Lib/site-packages/nvidia/cublas/bin"
if blas.exists():
    os.environ["PATH"] = str(blas)+os.pathsep+os.environ["PATH"]
import cupy as cp

X, Y, LIMIT = 768, 144, 92
I, U, F = np.int32, np.uint64, np.float32
CUDA = cp.RawModule(code=(ROOT/"gpu_game.cu").read_text(), options=("--std=c++17",))
ADAM = cp.ElementwiseKernel("float32 grad, float32 rate", "float32 w, float32 m, float32 v",
    """float g=fmaxf(-.1f,fminf(.1f,grad));
    m=.9f*m+.1f*g; v=.999f*v+.001f*g*g;
    w-=rate*(m/(sqrtf(v)+1.e-7f)+.0001f*w);""","pino_adam")
BIAS = cp.ElementwiseKernel("float16 b","float16 a","a=max(a+b,half(0.f));","pino_bias")
MEMORY_BIAS = cp.ElementwiseKernel(
    "float16 b, raw float16 history, raw int32 seat, int32 width, int32 channels","float16 a",
    """int r=i/width, c=i%width;
    float h=c<channels ? float(history[(4*r+seat[r])*channels+c]) : 0.f;
    a=fmaxf(float(a)+float(b)+h,0.f);""","pino_memory_bias")
HAND_FEATURES, MAX_PRIOR = 256, 63


def sync():
    cp.cuda.get_current_stream().synchronize()


class Network:
    def __init__(self, width, seed, memory=0):
        rng = np.random.default_rng(seed)
        self.weights = []
        self.width = width
        for layer,(a,b) in enumerate(zip((X,width,width,width),(width,width,width,Y))):
            std = (2/a)**.5 if layer<3 else .01/(a**.5)
            self.weights.extend([cp.asarray(rng.standard_normal((a,b),dtype='f')*F(std)),cp.zeros(b,'f')])
        if memory:
            if not 0<memory<=width:
                raise ValueError('Memory channels must fit the first hidden layer')
            self.weights.append(cp.zeros((MAX_PRIOR*HAND_FEATURES,memory),'f'))
        self.m = [cp.zeros_like(w) for w in self.weights]
        self.v = [cp.zeros_like(w) for w in self.weights]
        self.t = 0
        self.size = sum(w.size for w in self.weights)

    def frozen(self):
        return [w.astype('e') for w in self.weights]

    def save(self, path, resume=False, *, evaluation=False):
        tmp = path.with_suffix('.writing.npz')
        if resume and evaluation:
            raise ValueError('Optimizer checkpoints require full precision')
        data = self.weights + (self.m + self.v if resume else [])
        if evaluation:
            data = self.frozen()
        np.savez(tmp, *[w.get() for w in data], updates=self.t)
        from storage import replace
        replace(tmp,path)

    def load(self,path,resume=False):
        with np.load(path) as z:
            if sum(key.startswith('arr_') for key in z) not in (len(self.weights),3*len(self.weights)):
                raise ValueError('Incompatible history architecture')
            for j,w in enumerate(self.weights + (self.m + self.v if resume else [])):
                a=z[f'arr_{j}']
                if w.shape!=a.shape:
                    raise ValueError('Incompatible network size')
                if resume and a.dtype!=w.dtype:
                    raise ValueError('Incompatible optimizer precision')
                w.set(a.astype(w.dtype,copy=False))
            if resume:
                self.t=int(z['updates'])

    @staticmethod
    def forward(x, weights, cache=None, context=None, seats=None):
        if (len(weights)==9)!=(context is not None):
            raise ValueError('Memory policy requires the acting seat history')
        for j in range(0,8,2):
            if cache is not None:
                cache.append(x)
            x=x@weights[j]
            if not j and context is not None and cache is None:
                MEMORY_BIAS(weights[1],context,seats,I(x.shape[1]),I(context.shape[1]),x)
            elif j<6 and cache is None:
                BIAS(weights[j+1],x)
            else:
                x+=weights[j+1]
                if not j and context is not None:
                    x[:,:context.shape[1]]+=context
                if j<6:
                    cp.maximum(x,0,out=x)
        return x.astype('f',copy=False)

    def history_context(self,history):
        prefix,rows,older=history
        w=self.weights[8]
        cut=prefix.shape[1]
        context=prefix@w[:cut]
        if older is not None:
            context[rows]+=older@w[cut:cut+older.shape[1]]
        return context

    def step(self,cache,g,rate,history=None):
        self.t+=1
        lr=F(rate*(1-.999**self.t)**.5/(1-.9**self.t))
        for j in (6,4,2,0):
            h=cache[j//2]
            dw,db=h.T@g,g.sum(0)
            if j:
                g=(g@self.weights[j].T)*(h>0)
            for k,grad in ((j,dw),(j+1,db)):
                ADAM(grad,lr,self.weights[k],self.m[k],self.v[k])
        if history is not None:
            # g is the derivative at the first preactivation, after ReLU masking.
            w=self.weights[8]
            prefix,rows,older=history
            grad=cp.empty_like(w)
            used=prefix.shape[1]
            cp.matmul(prefix.T,g[:,:w.shape[1]],out=grad[:used])
            if older is not None:
                end=used+older.shape[1]
                cp.matmul(older.T,g[rows,:w.shape[1]],out=grad[used:end])
                used=end
            grad[used:].fill(0)
            ADAM(grad,lr,w,self.m[8],self.v[8])


class Arena:
    """Reuses the same device allocations for all model sizes and opponents."""
    rules=house.RULES
    pairs_per_deal=1

    def deal_flags(self, raw):
        high_trump=self.rules in (house.LEGACY_RULES,house.HIGH_TRUMP_RULES)
        return I(raw | (4 if high_trump else 0) | (8 if self.rules==house.RULES else 0))

    def __init__(self,n,train=True):
        self.n=n
        self.guided=False
        self.unguided=False
        self.unguided_opponent=False
        if n%2:
            raise ValueError('Use even table counts for paired play')
        self.grid=((n+127)//128,)
        self.tables=cp.empty((n,1024),'B')
        self.decks=cp.empty((n,48),'B')
        self.info=cp.empty((n,16),'i')
        self.moves=cp.empty((n,LIMIT),'i')
        self.estimate=cp.empty((2,LIMIT,24),'f')
        self.diagnostic=cp.empty((n,3),'f')
        self.live=cp.empty(2,'i')
        self.x=cp.empty((n,X),'f')
        cap=LIMIT if train else 1
        self.xs=cp.empty((cap,n,X),'e')
        self.records=cp.empty((cap,n,40),'B')
        self.seats=cp.empty((cap,n),'i')
        self.context=self.other_context=None
        self.deal,self.observe,self.advance,self.summarize,self.choose,self.gradient=[
            CUDA.get_function(k) for k in ('deal','observe','advance','summarize','choose','gradient')]

    def duel_logits(self,h,seats,weights,other):
        return (Network.forward(h,weights,context=self.context,seats=seats),
                Network.forward(h,other,context=self.other_context,seats=seats))

    def play(self,weights,seed,mode=0,mask=0,prior=1.6,other=None,other_prior=None,start=0,audit=False,
             match=None):
        rows,scores,round_id,limit=match or (self.live,self.live,0,0)
        n=len(rows) if limit else self.n
        grid=((n+127)//128,)
        if (mode==0 or audit) and len(self.xs)!=LIMIT:
            raise ValueError("Training storage required")
        two_policies=mode in (3,5,6,7) or 64<=mode<128
        if mode==7 and not limit:
            raise ValueError("Sampled paired play is for match policies")
        if mode not in range(7) and not two_policies and not (limit and 8<=mode<24):
            raise ValueError("Unknown play mode")
        if two_policies and other is None:
            raise ValueError("Missing opponent")
        self.stride=n
        self.tables[:n].fill(0)
        self.live.fill(0)
        self.diagnostic[:n].fill(0)
        self.estimate.fill(-1)
        raw=int(self.unguided and mode!=4)
        if (not mode and self.unguided) or (two_policies and self.unguided_opponent):
            raw|=2
        self.deal(grid,(128,),(self.tables,self.decks,U(seed),I(n),I(self.pairs_per_deal if mode else 0),I(start),
                               rows,scores,I(round_id),I(limit),I(n),F(prior),self.deal_flags(raw)))
        states=self.xs.reshape(-1,X)[:len(self.xs)*n].reshape(-1,n,X)
        actors=self.seats.ravel()[:len(self.xs)*n].reshape(-1,n)
        for j in range(LIMIT):
            slot=j if not mode or audit else 0
            seats=actors[slot]
            self.observe(((n+3)//4,),(128,),(self.tables,self.x,I(n),I(mask),seats))
            h=states[slot]
            h[:]=self.x[:n]
            if two_policies:
                y,opponent=self.duel_logits(h,seats,weights,other)
            else:
                y=opponent=Network.forward(h,weights,context=self.context,seats=seats) if mode!=4 else self.x[:n]
            self.advance(grid,(128,),(self.tables,y,opponent,self.records,self.moves,
                self.estimate,self.live,self.diagnostic,I(n),I(j),I(mode),F(prior),
                F(prior if other_prior is None else other_prior),I(audit),I(start),I(self.guided)))
            if (j>=60 and (j-60)%5==0) or j==LIMIT-1:
                done,bad=self.live.get()
                if bad:
                    raise RuntimeError('Invalid GPU action')
                if done==n:
                    break
        else:
            raise RuntimeError("Deal failed to terminate")
        self.summarize(grid,(128,),(self.tables,self.info,I(n)))
        return self.info[:n]

    def learn(self,model,seed,rate,prior=1.6,samples=16,mini=8192,aux=.25,entropy=.025,win_weight=0.):
        count=samples*self.n
        indices=cp.empty(count,'i')
        self.choose(((count+127)//128,),(128,),(self.tables,indices,U(seed),I(self.n),I(count)))
        return self.update(model,indices,self.xs,self.records,rate,prior,mini,aux,entropy,win_weight)

    def update(self,model,indices,states,records,rate,prior,mini,aux,entropy,win_weight=0.,outcomes=None,bid_anchor=0.):
        count=len(indices)
        stats=cp.empty((count,4),'f')
        batches=self.history_batches(indices,mini) if len(model.weights)==9 else None
        for i in range(0,count,mini):
            idx=indices[i:i+mini]
            x=states.reshape(-1,X)[idx].astype('f')
            cache=[]
            history=context=None
            if batches is not None:
                history=next(batches)
                context=model.history_context(history)
            y=model.forward(x,model.weights,cache,context)
            g=cp.zeros_like(y)
            self.gradient(((len(idx)+127)//128,),(128,),(self.tables,records,idx,x,y,g,
                          stats[i:],I(self.n if outcomes is None else 0),I(len(idx)),F(prior),
                          F(aux),F(entropy),F(.025),F(win_weight),stats if outcomes is None else outcomes,F(bid_anchor)))
            model.step(cache,g,rate,history)
            if batches is not None:
                del history
        values=stats.mean(0).get()
        if not np.isfinite(values).all():
            raise FloatingPointError('Nonfinite training loss')
        return dict(zip(('policy','value','belief','entropy'),map(float,values)))


def benchmark(width,tables,repeat=3):
    arena=Arena(tables)
    model=Network(width,1701)
    def iteration(i):
        t=time.perf_counter()
        info=arena.play(model.frozen(),8000000+i,mask=2)
        sync()
        mid=time.perf_counter()
        metrics=arena.learn(model,8000000+i,5e-5)
        end=time.perf_counter()
        return mid-t,end-mid,int(info[:,2].sum()),metrics
    iteration(0)
    trials=[iteration(i+1) for i in range(repeat)]
    sim=sum(a for a,_,_,_ in trials)
    learn=sum(b for _,b,_,_ in trials)
    return dict(width=width,parameters=model.size,tables=tables,repeat=repeat,
                handsSec=round(tables*repeat/(sim+learn)),decisionsSec=round(sum(t[2] for t in trials)/(sim+learn)),
                simulationSec=round(sim,4),updateSec=round(learn,4),
                poolMiB=round(cp.get_default_memory_pool().total_bytes()/2**20),**trials[-1][3])
