"""Time full GPU games and optimizer steps on disposable copies of a checkpoint."""
import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
from time import perf_counter

from gpu import CUDA, MAX_PRIOR, Network, cp, sync
from gpu_train import checkpoint_spec, read, stream
from match_gpu import Matches


class TimedMatches(Matches):
    """Record stream intervals without inserting a synchronization per stage."""
    def timed(self, label, method, *args, **kw):
        start,end=cp.cuda.Event(),cp.cuda.Event()
        start.record()
        value=method(*args,**kw)
        end.record()
        self.events[label].append((start,end))
        if label=='play':
            self.rows.append((len(value),self.stride))
        return value

    def seconds(self,label):
        return [cp.cuda.get_elapsed_time(a,b)*.001 for a,b in self.events[label]]

    def graph_hand(self,*args,**kw):
        return self.timed('play',super().graph_hand,*args,**kw)

    def play(self,*args,**kw):
        return self.timed('play',super().play,*args,**kw)

    def project(self,*args,**kw):
        return self.timed('project',super().project,*args,**kw)

    def collect(self,*args,**kw):
        return self.timed('collect',super().collect,*args,**kw)

    def prior_hands(self,*args,**kw):
        return self.timed('gather',super().prior_hands,*args,**kw)

    def update(self,*args,**kw):
        return self.timed('update',super().update,*args,**kw)


MODES=('standard','reference','fused','forced','tight','optimized','split','compact','native','both')


def measure(folder, checkpoint, tables, repeat, modes, step=512, split=16):
    cfg = read(folder/'config.json')
    plan, spec = cfg['plan'], checkpoint_spec(folder,cfg,checkpoint)
    if set(modes) & {'native','both'} and not spec.get('memory'):
        raise ValueError('Native collection needs a match-memory checkpoint')
    model = Network(spec['width'], 0, spec.get('memory',0))
    model.load(folder/f'model-{checkpoint:04d}.npz')
    frozen = [w.copy() for w in model.weights]
    arena = TimedMatches(tables,plan['match_cap'],spec['samples'],rules=spec['rules'])
    arena.unguided = spec.get('unguided',False)
    arena.guided = plan.get('meld_guide',False) and not arena.unguided
    if any(mode!='standard' for mode in modes):
        arena.enable_graphs()
    graphs = arena.graphs
    def batch(i, mode):
        for dest, src in zip(model.weights,frozen):
            dest[:] = src
        for moment in model.m + model.v:
            moment.fill(0)
        model.t = 0
        arena.graphs = None if mode=='standard' else graphs
        arena.native=mode in ('native','both')
        arena.compact=mode in ('compact','both')
        arena.split_history=split if mode=='split' or arena.native or arena.compact else 0
        arena.skip_last=mode in ('forced','optimized') or bool(arena.split_history)
        arena.observe_half=CUDA.get_function('observeHalf') if mode=='fused' or arena.skip_last else None
        arena.graph_step=step if mode in ('tight','optimized') or arena.split_history else 0
        graph_count=len(graphs or {})
        arena.events=defaultdict(list)
        arena.rows=[]
        sync()
        t = perf_counter()
        hands, cutoffs, metrics = arena.train_games(model,stream(f'profile/{i}'),spec['lr'],spec['prior'],
            plan['mini'],spec.get('aux',.25),spec['entropy'],2 if spec.get('mask',True) else 0,
            spec.get('timeout_loss',.1),spec.get('bid_anchor',0.))
        sync()
        end = perf_counter()
        captured=len(graphs or {})-graph_count
        if i and captured:
            # Exclude first-time captures from steady-state comparisons.
            return batch(i,mode)
        play=arena.seconds('play')
        small=[(n,s) for (n,_),s in zip(arena.rows,play) if n<tables//4]
        assert hands == sum(n for n,_ in arena.rows)
        padded=sum(n for _,n in arena.rows)
        row = dict(run=folder.name,checkpoint=checkpoint,tables=tables,iteration=i,
            mode=mode,graphs=mode!='standard',graph_step=arena.graph_step,split=arena.split_history,
            hands=hands,cutoffs=cutoffs,floor_ends=metrics.get('floor_ends'),seconds=round(end-t,5),
            play=round(sum(play),5),rounds=len(play),padded_rows=padded-hands,
            row_utilization=round(hands/padded,5),decisions_per_second=round(61*hands/(end-t)),
            project=round(sum(arena.seconds('project')),5),collect=round(sum(arena.seconds('collect')),5),
            update=round(sum(arena.seconds('update')),5),updates=model.t,
            history_gather=round(sum(arena.seconds('gather')),5),
            history_depth=arena.depth if spec.get('memory') else 0,
            small_rounds=len(small),small_hands=sum(n for n,_ in small),
            small_seconds=round(sum(s for _,s in small),5),games_per_second=round(tables/(end-t)),
            hands_per_second=round(hands/(end-t)),
            # Process-wide cache shared across the selected modes, not a per-mode peak.
            pool_mib=round(cp.get_default_memory_pool().total_bytes()/2**20))
        print(json.dumps(row),flush=True)
    for i in range(repeat+1):
        # Rotate the first variant and share each iteration's deal stream.
        offset=i%len(modes)
        for mode in modes[offset:]+modes[:offset]:
            batch(i,mode)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('checkpoint',type=int)
    parser.add_argument('tables',type=int,nargs='+')
    parser.add_argument('--repeat',type=int,default=3)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--graphs',action='store_true',help='Pair ordinary play with reference graphs')
    group.add_argument('--modes',nargs='+',choices=MODES)
    parser.add_argument('--step',type=int,default=512,help='Graph size increment for tight and optimized')
    parser.add_argument('--split',type=int,default=16,help='Recent hands per dense row in split mode')
    args = parser.parse_args()
    if args.step<=0 or args.step%128 or args.repeat<1:
        parser.error('Use a positive multiple of 128 for step and at least one repeat')
    if not 0<args.split<MAX_PRIOR:
        parser.error(f'Choose a history threshold from 1 through {MAX_PRIOR-1}')
    modes=args.modes or (['standard','reference'] if args.graphs else ['standard'])
    for n in args.tables:
        gc.collect()
        cp.get_default_memory_pool().free_all_blocks()
        measure(args.run,args.checkpoint,n,args.repeat,modes,args.step,args.split)
