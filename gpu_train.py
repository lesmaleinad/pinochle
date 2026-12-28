"""Run a matched CUDA experiment. Each variant has an independent dashboard URL."""
import argparse
from collections import deque
import ctypes
import json
from pathlib import Path
import random
import re
import shutil
import sys
import time
import traceback
import numpy as np
from gpu import Arena,Network,cp,sync
from gpu_eval import evaluate
import house
import match_gpu
from storage import write,append

RUNS=Path('runs')
RULES='single-48-pass4-v1'
OBS='relative-public-history-768-v1'
MATCH_OBS='relative-match-768-v2'
RAW_OBS='relative-match-768-state-only-v1'
MEMORY_OBS='relative-match-768-plus-63x256-v1'
RULE_CHANGES=('floor_change','trump_change','follow_change')


def match_observation(spec):
    if spec.get('memory'):
        return MEMORY_OBS
    return RAW_OBS if spec.get('unguided') else MATCH_OBS


def stream(key):
    return random.Random(key).getrandbits(63)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def guidance(spec,progress):
    def weight(key,default):
        fade=spec.get(key+'_fade')
        return spec.get(key,default)*(max(0.,1-progress/fade) if fade else 1.)
    return weight('prior',3.4),weight('bid_anchor',0.)


def checkpoint_spec(folder, config, checkpoint):
    """Replay the guidance in effect at publication, including the fade schedule."""
    spec=config['spec'].copy()
    with (folder/'evals.jsonl').open('rb') as history:
        for line in history:
            if not line.endswith(b'\n'):
                continue
            panel=json.loads(line)
            if panel['checkpoint']==checkpoint:
                transition=config['plan'].get('unguided_change')
                if transition and checkpoint<=transition['checkpoint']:
                    spec=transition['before'].copy()
                spec['rules']=checkpoint_rules(config,checkpoint)
                change=config.get('plan',{}).get('timeout_change')
                if change and checkpoint<=change['checkpoint']:
                    spec['timeout_loss']=change['before']
                spec.update({k:panel[k] for k in ('prior','bid_anchor') if k in panel})
                return spec
    raise ValueError(f'No published checkpoint {checkpoint} in {folder}')


def checkpoint_rules(config,checkpoint):
    for key in RULE_CHANGES:
        change=config['plan'].get(key)
        if change and checkpoint<=change['checkpoint']:
            return change['before']
    return config['rules']


def source_rules(source,config):
    """A rolling optimizer archive can still belong to the previous rules."""
    if not any(config['plan'].get(k) for k in RULE_CHANGES):
        return config['rules']
    with np.load(source) as archive:
        updates=int(archive['updates'])
    with (source.parent/'evals.jsonl').open('rb') as history:
        for line in history:
            if line.endswith(b'\n'):
                panel=json.loads(line)
                if panel['step']==updates:
                    return checkpoint_rules(config,panel['checkpoint'])
    raise ValueError(f'Unpublished source {source}')


def last_record(path):
    with path.open('rb') as log:
        line=next(iter(deque(log,maxlen=1)),b'')
    if not line.endswith(b'\n'):
        raise ValueError(f'Unfinished log {path}')
    return json.loads(line)


def history_lineup(plan):
    """Branch a completed Echo optimizer into a matched pair of new runs."""
    pool = plan['history_trial']['train']
    tests = plan['history_trial']['test']
    a,b = plan['variants']
    varying = {'name','description','historical','display'}
    if (not pool or not tests or set(pool) & set(tests.values()) or
            not plan.get('cuda_graphs') or plan.get('match_cap')!=64 or plan['tables']%8 or
            plan.get('benchmarks') or not plan.get('compact_eval') or plan.get('rules_bot',True) or
            not a.get('historical') or b.get('historical') or
            any(a.get(k)!=b.get(k) for k in (a.keys()|b.keys())-varying) or
            not (a.get('restore_optimizer') and a.get('unguided') and a.get('memory'))):
        raise ValueError('Expected a matched, unguided historical-opponent trial')
    folder=RUNS/'Echo'
    cfg=read(folder/'config.json')
    last=last_record(folder/'evals.jsonl')
    resume=folder/f"resume-{last['checkpoint']%2}.npz"
    if (read(folder/'status.json')['state']!='Complete' or Path(a['source'])!=resume or
            last['checkpoint'] not in tests.values() or last['panel']!='Fresh'):
        raise ValueError('Expected the completed Echo optimizer and final baseline')
    with np.load(resume) as state, np.load(folder/f"model-{last['checkpoint']:04d}.npz") as final:
        if int(state['updates'])!=last['step'] or any(
                not np.array_equal(state[f'arr_{i}'],final[f'arr_{i}']) for i in range(9)):
            raise ValueError('Optimizer and Echo weights disagree')
    with (folder/'evals.jsonl').open() as log:
        records={p['checkpoint']:p for p in map(json.loads,log)}
    def snapshot(k):
        p=records[k]
        if not p['unguided'] or p['rules']!=house.RULES or cfg['observation']!=MEMORY_OBS:
            raise ValueError('Expected a v5 unguided Echo policy')
        with np.load(folder/f'model-{k:04d}.npz') as z:
            if int(z['updates'])!=p['step']:
                raise ValueError('Historical checkpoint mismatch')
            return [cp.asarray(z[f'arr_{i}'],dtype='e') for i in range(9)]
    return ([(k,snapshot(k)) for k in pool],
            [('Vs '+label,snapshot(k),0.,True) for label,k in tests.items()])


def frozen_benchmarks(plan):
    """Load evaluation-only opponents with their published guidance settings."""
    entries=plan.get('benchmarks',[])
    if not entries:
        return []
    if (len(plan['variants'])!=1 or 'match_cap' not in plan or not plan.get('compact_eval')
            or plan.get('sampled_duels') or len({e['label'] for e in entries})!=len(entries)):
        raise ValueError('Use distinct benchmarks with one compact match learner')
    rivals=[]
    for entry in entries:
        name,k=entry['run'],entry['checkpoint']
        if not re.fullmatch('[A-Za-z0-9_-]+',name) or not isinstance(k,int) or k<0:
            raise ValueError('Invalid benchmark source')
        folder=RUNS/name
        cfg=read(folder/'config.json')
        spec=checkpoint_spec(folder,cfg,k)
        # The boundary policy remains fixed even after later checkpoints publish.
        if name==plan['variants'][0]['name'] and k in (
                plan.get('follow_change',{}).get('checkpoint'),plan.get('milestone',{}).get('checkpoint')):
            with (folder/'evals.jsonl').open() as f:
                panel=next(p for p in map(json.loads,f) if p['checkpoint']==k)
        else:
            panel=last_record(folder/'evals.jsonl')
        if (spec['rules'] not in (house.RULES,house.ANY_TRUMP_RULES,house.HIGH_TRUMP_RULES)
                or cfg['observation']!=match_observation(spec)
                or cfg['plan']['match_cap']!=plan['match_cap']
                or bool(cfg['plan'].get('meld_guide'))!=bool(plan.get('meld_guide'))
                or read(folder/'status.json')['state'] not in ('Stopped','Complete')
                or panel['checkpoint']!=k or panel['panel']!='Fresh'):
            raise ValueError(f'Expected a compatible frozen final checkpoint for {name}')
        model=Network(spec['width'],0,spec.get('memory',0))
        path=folder/f'model-{k:04}.npz'
        with np.load(path) as saved:
            if int(saved['updates'])!=panel['step']:
                raise ValueError(f'Unexpected weights for {name}')
        model.load(path)
        rivals.append(('Vs '+entry['label'],model.frozen(),spec['prior'],spec.get('unguided',False)))
        print('Frozen',name,k,'prior',spec['prior'],flush=True)
    return rivals


def full_loss_boundary(plan,checkpoint,*,floor=False):
    """Require a shared, stopped final panel from this exact timed match plan."""
    if 'match_cap' not in plan or 'seconds' not in plan or 'batches' in plan:
        raise ValueError('Expected timed match training')
    previous_rules=house.LEGACY_RULES if floor else house.RULES
    if floor:
        saved=read(RUNS/plan['variants'][0]['name']/'config.json')['plan']
        if 'timeout_change' in saved:
            prior=saved['timeout_change']
            if prior['checkpoint']>=checkpoint or prior['after']!=1 or prior['before']!=.1:
                raise ValueError('Unexpected timeout history')
            plan['timeout_change']=prior
            for spec in plan['variants']:
                if spec['timeout_loss']!=prior['before']:
                    raise ValueError('Expected original timeout settings')
                spec['timeout_loss']=prior['after']
    elif any(spec['timeout_loss']!=.1 for spec in plan['variants']):
        raise ValueError('Expected original timeout settings')
    panels=stopped_panels(plan,checkpoint,previous_rules)
    boundary=next(iter(panels.values()))
    elapsed=max(p['seconds'] for p in panels.values())
    paused=plan.get('timeout_change',{}).get('pause',0)
    if elapsed-paused>=plan['seconds']-plan.get('reserve',30):
        raise ValueError('No training time left')
    change=dict(checkpoint=checkpoint,batches=boundary['batches'],matches=boundary['matches'],
                pause=max(0.,time.time()-plan['start']-elapsed))
    if floor:
        plan['floor_change']=dict(change,before=previous_rules,after=house.RULES)
    else:
        plan['timeout_change']=dict(change,before=.1,after=1.)
        for spec in plan['variants']:
            spec['timeout_loss']=1.
    return panels


def stopped_panels(plan,checkpoint,previous_rules,*,state='Stopped'):
    panels={}
    for spec in plan['variants']:
        folder=RUNS/spec['name']
        config=read(folder/'config.json')
        plan.setdefault('start',config['plan']['start'])
        expected=match_observation(spec)
        if (config['plan']!=plan or config['spec']!=spec
                or config['rules']!=previous_rules or config['observation']!=expected):
            raise ValueError(f'Incompatible continuation in {folder}')
        status=read(folder/'status.json')
        p=last_record(folder/'evals.jsonl')
        train=last_record(folder/'train.jsonl')
        if ((folder/'STOP').exists() or status['state']!=state or p['panel']!='Fresh'
                or p['checkpoint']!=checkpoint or p['matches']!=plan['tables']*p['batches']
                or any(p[k]!=status[k] or p[k]!=train[k] for k in ('matches','batches','step','hands','cutoffs'))
                or (folder/f'model-{checkpoint+1:04}.npz').exists()):
            raise ValueError(f'Expected a clean stop after #{checkpoint} in {folder}')
        panels[spec['name']]=p
    if len({(p['batches'],p['matches'],p['eval_seed'],p['groups']) for p in panels.values()})!=1:
        raise ValueError('Mismatched checkpoints')
    return panels


def remove_guidance(plan,panel):
    if len(plan['variants'])!=1 or not plan.get('benchmarks') or 'unguided_change' in plan:
        raise ValueError('Expected one previously guided learner and frozen benchmarks')
    spec=plan['variants'][0]
    plan['unguided_change']=dict(checkpoint=panel['checkpoint'],batches=panel['batches'],
                                 matches=panel['matches'],before=spec.copy())
    spec.update(unguided=True,prior=0.,bid_anchor=0.,aux=0.,mask=False)


def trump_boundary(plan,checkpoint):
    """Switch a stopped v3 match run without restarting its training schedule."""
    if 'match_cap' not in plan or not plan.get('batches') or 'seconds' in plan or 'until' in plan:
        raise ValueError('Expected a fixed game target')
    panels=stopped_panels(plan,checkpoint,house.HIGH_TRUMP_RULES)
    p=next(iter(panels.values()))
    if not 0<p['batches']<plan['batches']:
        raise ValueError('Expected an in-progress schedule')
    plan['trump_change']=dict(checkpoint=checkpoint,batches=p['batches'],matches=p['matches'],
                              before=house.HIGH_TRUMP_RULES,after=house.RULES)
    return panels


def add_follow_change(plan,change):
    plan['follow_change']=change
    name=plan['variants'][0]['name']
    label=f"{name} {change['matches']/1e6:g}M"
    plan['benchmarks'].append(dict(run=name,checkpoint=change['checkpoint'],label=label,
                                   after=change['checkpoint']))


def add_milestone(plan,boundary):
    plan['milestone']=boundary
    name=plan['variants'][0]['name']
    label=f"{name} {boundary['matches']/1e9:g}B"
    k=boundary['checkpoint']
    plan['benchmarks'].append(dict(run=name,checkpoint=k,label=label,after=k))


def extend_budget(plan,checkpoint,games,unguided=False,*,follow=False):
    """Resume a clean stop or extend a completed, fixed-rate v5 continuation."""
    if ('match_cap' not in plan or not plan.get('batches') or 'seconds' in plan or 'until' in plan
            or games%plan['tables'] or games<plan['tables']*plan['batches']):
        raise ValueError('Expected a whole-batch target at least as large as the original')
    saved=read(RUNS/plan['variants'][0]['name']/'config.json')['plan']
    if 'trump_change' in saved:
        if checkpoint<=saved['trump_change']['checkpoint']:
            raise ValueError('Expected a checkpoint after the trump change')
        plan['trump_change']=saved['trump_change']
    if follow:
        if ('extension' in saved or len(plan['variants'])!=1 or not plan.get('benchmarks')
                or not plan['variants'][0].get('unguided') or unguided
                or games<=plan['tables']*plan['batches']):
            raise ValueError('Expected a completed unguided match plan and a larger target')
        panels=stopped_panels(plan,checkpoint,house.ANY_TRUMP_RULES,state='Complete')
        p=next(iter(panels.values()))
        if p['batches']!=plan['batches'] or p['rules']!=house.ANY_TRUMP_RULES:
            raise ValueError('Expected the final v4 checkpoint')
        boundary=dict(checkpoint=checkpoint,batches=p['batches'],matches=p['matches'])
        add_follow_change(plan,dict(boundary,before=house.ANY_TRUMP_RULES,after=house.RULES,
                                    pause=max(0.,time.time()-plan['start']-p['seconds'])))
        # The original schedule reached its endpoint. Hold the terminal LR and entropy.
        plan['extension']=dict(boundary,original_batches=plan['batches'])
        plan['batches']=games//plan['tables']
        return panels
    if 'extension' in saved:
        ext=saved['extension']
        if (ext['original_batches']!=plan['batches'] or saved['batches']*plan['tables']>games
                or checkpoint<=ext['checkpoint']):
            raise ValueError('Use the original plan and existing extended target')
        plan.update(extension=ext,batches=saved['batches'])
        if 'follow_change' in saved:
            add_follow_change(plan,saved['follow_change'])
        if 'unguided_change' in saved:
            remove_guidance(plan,saved['unguided_change'])
        if 'milestone' in saved:
            add_milestone(plan,saved['milestone'])
        if games>plan['batches']*plan['tables']:
            if ('follow_change' not in plan or 'milestone' in plan or unguided
                    or ext['batches']!=ext['original_batches'] or len(plan['variants'])!=1
                    or not plan['variants'][0].get('unguided')):
                raise ValueError('Expected the completed fixed-rate v5 continuation')
            panels=stopped_panels(plan,checkpoint,house.RULES,state='Complete')
            p=next(iter(panels.values()))
            if p['batches']!=plan['batches'] or p['rules']!=house.RULES or not p['unguided']:
                raise ValueError('Expected the completed v5 target')
            add_milestone(plan,dict(checkpoint=checkpoint,batches=p['batches'],matches=p['matches']))
            plan['batches']=games//plan['tables']
            return panels
        panels=stopped_panels(plan,checkpoint,house.RULES)
        if not ext['batches']<next(iter(panels.values()))['batches']<plan['batches']:
            raise ValueError('No remaining extended schedule')
        if unguided and 'unguided_change' not in plan:
            remove_guidance(plan,next(iter(panels.values())))
        return panels
    panels=stopped_panels(plan,checkpoint,house.RULES)
    boundary=next(iter(panels.values()))
    if not 0<boundary['batches']<plan['batches']:
        raise ValueError('Expected an in-progress schedule')
    if games==plan['tables']*plan['batches']:
        if unguided:
            raise ValueError('Cannot change guidance on same-budget resume')
        return panels
    plan['extension']=dict(checkpoint=checkpoint,batches=boundary['batches'],
                           matches=boundary['matches'],original_batches=plan['batches'])
    plan['batches']=games//plan['tables']
    if unguided:
        remove_guidance(plan,boundary)
    return panels


def batch_progress(plan,step):
    extension=plan.get('extension')
    if not extension:
        return step/plan['batches']
    cut=extension['batches']
    if step<=cut:
        return step/extension['original_batches']
    start=cut/extension['original_batches']
    return start+(1-start)*(step-cut)/(plan['batches']-cut)


class Trial:
    def __init__(self,plan,spec,panel=None):
        self.spec=spec
        self.games='match_cap' in plan
        self.matches=self.cutoffs=self.floor_ends=0
        rules=house.RULES if self.games else RULES
        obs=match_observation(spec) if self.games else OBS
        self.name=spec['name']
        self.folder=RUNS/self.name
        self.model=Network(spec['width'],spec.get('init_seed',plan['seed']),spec.get('memory',0))
        self.prior=spec.get('prior',1.6)
        self.initial_prior=self.prior
        self.bid_anchor=spec.get('bid_anchor',0.)
        self.aux=spec.get('aux',.25)
        self.mask=spec.get('mask',True)
        self.samples=spec.get('samples',16)
        self.initial=spec.get('source')
        if panel is not None:
            self.model.load(self.folder/'model-0000.npz')
        elif self.initial:
            source=Path(self.initial)
            cfg=read(source.parent/'config.json')
            if (source_rules(source,cfg),cfg['observation'])!=(rules,obs):
                raise ValueError('Incompatible source')
            if bool(cfg['plan'].get('meld_guide'))!=bool(plan.get('meld_guide')):
                raise ValueError('Incompatible auction and passing guide')
            self.model.load(source,resume=spec.get('restore_optimizer',False))
        self.anchor=self.model.frozen()
        self.previous=None
        self.seconds=0.
        self.decisions=0
        self.hands=self.step=self.evaluated=self.panel=0
        self.metrics={}
        self.eval_time=0.
        self.cfg=dict(name=self.name,device='cuda',rules=rules,observation=obs,
                      parameters=self.model.size,architecture='History MLP',batch=plan['tables'],
                      updates_per_batch='variable' if self.games else plan['tables']*self.samples//plan['mini'],spec=spec,
                      mask_rate=.25 if self.mask else 0.,seed=plan['seed'],plan=plan,
                      streams=2,gpu=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),cupy=cp.__version__)
        if panel is not None:
            self.restore(panel)
        else:
            self.folder.mkdir(parents=True,exist_ok=False)
            self.start()

    def restore(self,p):
        cp_id=p['checkpoint']
        self.model.load(self.folder/f'resume-{cp_id%2}.npz',resume=True)
        with np.load(self.folder/f'model-{cp_id:04}.npz') as saved:
            # Memory validation panels store the FP16 policy. Always restore
            # training weights and moments from the matching FP32 archive.
            dtype='e' if self.spec.get('memory') and cp_id and p['panel']=='Validation' else 'f'
            if (self.model.t!=p['step'] or int(saved['updates'])!=self.model.t
                    or any(saved[f'arr_{i}'].dtype!=np.dtype(dtype) or
                           not np.array_equal(w.get().astype(dtype),saved[f'arr_{i}'])
                           for i,w in enumerate(self.model.weights))
                    or any(not cp.isfinite(a).all() for a in self.model.weights+self.model.m+self.model.v)):
                raise ValueError(f'Invalid optimizer snapshot in {self.folder}')
        self.previous=self.model.frozen()
        self.previous_prior=p['prior']
        if not self.spec.get('unguided'):
            self.prior=p['prior']
            self.bid_anchor=p['bid_anchor']
        self.step,self.panel=p['batches'],cp_id+1
        self.seconds,self.eval_time=p['active'],p['evaluation_seconds']
        self.hands,self.decisions,self.evaluated=p['hands'],p['decisions'],p['evaluated']
        self.matches,self.cutoffs=p['matches'],p['cutoffs']
        self.floor_ends=p.get('floor_ends',0)
        self.metrics={k:p[k] for k in ('policy','value','belief','entropy','rate') if k in p}

    def start(self):
        write(self.folder/'config.json',self.cfg)
        self.status('Starting')

    def report(self):
        plan=self.cfg['plan']
        elapsed=time.time()-plan['start']-plan.get('follow_change',{}).get('pause',0)
        return dict(step=self.model.t,batches=self.step,hands=self.hands,seconds=round(elapsed,2),
                    **(dict(matches=self.matches,cutoffs=self.cutoffs,prior=self.prior,
                            unguided=self.spec.get('unguided',False),
                            floor_ends=self.floor_ends,rules=self.cfg['rules'],
                            bid_anchor=self.bid_anchor,timeout_loss=self.spec['timeout_loss']) if self.games else {}),
                    wall_speed=self.hands/max(.001,elapsed),speed=self.hands/max(.001,self.seconds),
                    decisions=self.decisions,active=round(self.seconds,3),evaluated=self.evaluated,
                    evaluation_seconds=round(self.eval_time,3),**self.metrics)

    def status(self,state):
        write(self.folder/'status.json',dict(state=state,now=time.time(),**self.report()))

    def train(self,arena,seed,progress,mini,pool=None):
        rate=self.spec.get('lr',.00006)*(1-.82*progress)
        entropy=self.spec.get('entropy',.025)*(1-.65*progress)
        before=time.perf_counter()
        if self.games:
            self.prior,self.bid_anchor=guidance(self.spec,progress)
            # The matched control also learns from just one side on these batches.
            one_team=bool(pool and self.step%2)
            opponent=None
            if one_team and self.spec.get('historical'):
                opponent=pool[(self.step//2)%len(pool)]
            options = {}
            if one_team:
                options = dict(rival=opponent[1] if opponent else None, one_team=True)
            hands,cutoffs,metrics=arena.train_games(self.model,seed,rate,self.prior,mini,self.aux,
                                                   entropy,2 if self.mask else 0,self.spec['timeout_loss'],
                                                   self.bid_anchor,**options)
            if opponent:
                metrics['historical_checkpoint']=opponent[0]
            self.matches+=arena.n
            self.cutoffs+=cutoffs
            self.floor_ends+=metrics.pop('floor_ends',0)
            self.decisions+=61*hands
        else:
            hands=arena.n
            info=arena.play(self.model.frozen(),seed,mask=2 if self.mask else 0,prior=self.prior)
            metrics=arena.learn(self.model,seed,rate,self.prior,self.samples,mini,self.aux,entropy,
                                self.spec.get('win_weight',0.))
            self.decisions+=int(info[:,2].sum())
        self.seconds+=time.perf_counter()-before
        self.hands+=hands
        self.step+=1
        self.metrics=dict(metrics,rate=rate)

    def log_training(self):
        if self.games or self.step%10==0 or self.step==1:
            append(self.folder/'train.jsonl',self.report())
            self.status('Training')

    def publish(self,arena,weights,rivals,seed,groups,final,student_arena=None,*,report_only=False):
        self.status('Evaluating')
        before=time.perf_counter()
        opponents=[]
        compact=self.games and self.cfg['plan'].get('compact_eval',False)
        settings=(self.spec.get('unguided',False),) if self.games else ()
        if self.previous is not None and not self.cfg['plan'].get('benchmarks') and not self.cfg['plan'].get('history_trial'):
            if not compact:
                opponents.append(('Vs previous',self.previous,self.previous_prior,*settings))
            opponents.append(('Vs initial',self.anchor,self.initial_prior,*settings))
        opponents.extend(rivals)
        if self.previous is not None and self.cfg['plan'].get('previous'):
            opponents.append(('Vs previous',self.previous,self.previous_prior,self.spec.get('unguided',False)))
        raw={}
        evaluate_panel=match_gpu.evaluate if self.games else evaluate
        extra={}
        if compact:
            extra['compact']=True
            extra['rules_bot']=self.cfg['plan'].get('rules_bot',True)
        if self.games and self.cfg['plan'].get('sampled_duels'):
            extra['sampled']=rivals
        rows,replays=evaluate_panel(arena,weights,seed,groups,self.prior,opponents,raw,**extra)
        self.evaluated+=sum(r['hands'] for r in rows)
        cp_id=self.panel
        # Keep the exact FP16 policy used on the GPU in intermediate archives.
        # Both rotating training snapshots and stop boundaries stay FP32.
        compact_weights=bool(self.spec.get('memory') and cp_id and not final)
        if not report_only:
            self.model.save(self.folder/f'model-{cp_id:04}.npz',evaluation=compact_weights)
            # Two generations keep the last committed optimizer state through interrupted writes.
            self.model.save(self.folder/f'resume-{cp_id%2}.npz',resume=True)
        write(self.folder/f'replay-{cp_id:04}.json',replays)
        np.savez_compressed(self.folder/f'paired-{cp_id:04}.npz',**raw)
        if student_arena is not None:
            from students import generate
            plan=self.cfg['plan']
            student_seed=stream(f"students/{plan['seed']}/{self.name}/{cp_id}")
            cohort=generate(student_arena,weights,plan['students_per_eval'],
                            student_seed,self.folder/'students',cp_id)
        self.eval_time+=time.perf_counter()-before
        report=dict(checkpoint=cp_id,panel='Fresh' if final else 'Validation',groups=groups,rows=rows,
                    eval_seed=seed,**self.report())
        if student_arena is not None:
            report['students']=cohort
        append(self.folder/'evals.jsonl',report)
        self.previous=weights
        self.previous_prior=self.prior
        print(self.name,'#'+str(cp_id),self.hands,'hands',round(report['speed']),'hands/s',
              ' '.join(f"{r['name']}={r['share']:.3%}({r['margin']:+.2f})" for r in rows if 'masked' not in r['name']),flush=True)
        self.panel+=1
        self.status('Training' if not final else 'Complete')


def commit_change(active):
    """Publish the new settings only after every model completes its first batch."""
    original={t.folder/'config.json':read(t.folder/'config.json') for t in active}
    try:
        for t in active:
            write(t.folder/'config.json',t.cfg)
    except BaseException:
        for path,cfg in original.items():
            if read(path)!=cfg:
                write(path,cfg)
        raise


def main(plan,full_loss_after=None,*,floor_loss_after=None,extend_after=None,games=None,unguided=False,
         trump_after=None,follow_after=None):
    checkpoints=[c for c in (full_loss_after,floor_loss_after,extend_after,trump_after,follow_after) if c is not None]
    if len(checkpoints)>1:
        raise ValueError('Choose one change per checkpoint')
    if (extend_after is None and follow_after is None)!=(games is None):
        raise ValueError('Use --games with --extend-after or --follow-after')
    if unguided and extend_after is None:
        raise ValueError('Use --unguided with a stopped match continuation')
    floor=floor_loss_after is not None
    checkpoint=checkpoints[0] if checkpoints else None
    if (RUNS/'STOP-GPU').exists():
        raise RuntimeError('Global training stop flag present')
    if not plan['variants'] or len(set(s['name'].lower() for s in plan['variants']))!=len(plan['variants']):
        raise ValueError('Use distinct variants')
    if not all(0<=s.get('win_weight',0)<=1 and s.get('samples',16)>0 for s in plan['variants']):
        raise ValueError('Invalid reward or sample settings')
    if any(not re.fullmatch('[A-Za-z0-9_-]+',s['name']) or s['name'].lower()=='runs'
           or (checkpoint is None and (RUNS/s['name']).exists()) for s in plan['variants']):
        raise ValueError('Choose unique new run names.')
    if plan['tables']%4 or plan['tables']<4 or plan['groups']<2:
        raise ValueError('Invalid experiment sizes')
    students=plan.get('students_per_eval',0)
    if type(students) is not int or students<0:
        raise ValueError('students_per_eval must be a nonnegative integer')
    if students and (plan.get('match_cap')!=64 or not plan.get('cuda_graphs')
                     or not all(s.get('unguided') and s.get('memory') for s in plan['variants'])):
        raise ValueError('Student generation needs unguided 64-hand memory graphs')
    if 'match_cap' in plan:
        if len({bool(s.get('unguided')) for s in plan['variants']})>1:
            raise ValueError('Use one observation mode per training suite')
        if not 1<=plan['match_cap']<=128 or plan['mini']<1:
            raise ValueError('Invalid match cap or batch size')
        for s in plan['variants']:
            if s.get('memory') and (plan['match_cap']>64 or not s.get('unguided')):
                raise ValueError('Use a state-only memory policy with up to 64 hands')
            if s.get('unguided'):
                s.update(prior=0.,bid_anchor=0.,mask=False,aux=0.)
            s.setdefault('samples',4)
            s.setdefault('prior',3.4)
            s.setdefault('timeout_loss',.1)
            if any(not 0<s[k]<=1 for k in ('prior_fade','bid_anchor_fade') if k in s):
                raise ValueError('Fade endpoints must be fractions in (0, 1]')
            if not 0<=s['timeout_loss']<=1:
                raise ValueError('Invalid timeout loss')
            if 'win_weight' in s or s['samples']!=plan['variants'][0]['samples']:
                raise ValueError('Use the same sample count and match outcome for every variant')
        if (plan.get('previous') or not plan.get('rules_bot',True)) and not (plan.get('benchmarks') or plan.get('history_trial')):
            raise ValueError('Use a frozen benchmark panel for custom opponents')
    elif any(plan['tables']*s.get('samples',16)%plan['mini'] for s in plan['variants']):
        raise ValueError('Use a whole number of optimizer updates per batch')
    if any(k in plan for k in ('timeout_change','extension','milestone','unguided_change','start',*RULE_CHANGES)):
        raise ValueError('Use the original input plan')
    if checkpoint is None:
        return run(plan,{})
    # Concurrent continuations must serialize before reading the stopped metadata.
    lock=RUNS/plan['variants'][0]['name']/'.continuing'
    lock.touch(exist_ok=False)
    try:
        if trump_after is not None:
            return run(plan,trump_boundary(plan,checkpoint))
        if games is not None:
            return run(plan,extend_budget(plan,checkpoint,games,unguided,follow=follow_after is not None))
        return run(plan,full_loss_boundary(plan,checkpoint,floor=floor))
    finally:
        lock.unlink()


def run(plan,panels):
    changes=[plan[k] for k in ('timeout_change','floor_change') if k in plan]
    resuming=bool(panels)
    resumed_at=next(iter(panels.values()))['checkpoint'] if panels else None
    plan.setdefault('start',time.time())
    schedule_start=plan['start']+sum(c['pause'] for c in changes)
    end=schedule_start+plan['seconds'] if 'seconds' in plan else plan.get('until')
    limit=plan.get('batches')
    if not end and not limit:
        raise ValueError('Specify a finite budget')
    active=[]
    if sys.platform=='win32':
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        pool,benchmarks=history_lineup(plan) if plan.get('history_trial') else (None,frozen_benchmarks(plan))
        for spec in plan['variants']:
            active.append(Trial(plan,spec,panels.get(spec['name'])))
        if 'match_cap' in plan:
            arena=match_gpu.Matches(plan['tables'],plan['match_cap'],active[0].samples)
            evaluation=match_gpu.Matches(min(8192,2*plan.get('final_groups',plan['groups']*2)),plan['match_cap'])
            arena.guided=evaluation.guided=bool(plan.get('meld_guide'))
            arena.unguided=evaluation.unguided=bool(plan['variants'][0].get('unguided'))
            if arena.unguided:
                arena.guided=False
            if plan.get('cuda_graphs'):
                if arena.unguided and all(t.spec.get('memory') for t in active):
                    arena.enable_memory_graphs()
                    arena.profile=True
                    print('Memory graphs: native rounds, compact policy, 512-row steps, fused observations, forced last trick, '
                          '16-hand dense prefix; per-batch profile in train.jsonl',flush=True)
                else:
                    arena.enable_graphs()
        else:
            arena=Arena(plan['tables'])
            evaluation=Arena(min(8192,2*plan['groups']),train=False)
        sync()
        step=active[0].step
        if panels:
            for trial in active:
                trial.model.save(trial.folder/f'boundary-{resumed_at:04}.npz',resume=True)
        next_check=time.time()+min(60,plan.get('interval',0))
        train_until=end-plan.get('reserve',30) if end else None
        while True:
            halt=any((t.folder/'STOP').exists() for t in active) or (RUNS/'STOP-GPU').exists()
            if (resuming or step%64==0) and shutil.disk_usage(RUNS).free<4*1024**3:
                print('Finishing early due to low disk space',flush=True)
                halt=True
            final=bool(halt or (limit and step>=limit) or (train_until and time.time()>=train_until))
            due=step in plan.get('checks',[]) or (plan.get('every') and step%plan['every']==0)
            if resuming:
                if final:
                    raise RuntimeError('Continuation stopped before first batch')
            elif not step or final or due or (plan.get('interval') and time.time()>=next_check):
                fresh=f'fresh-after-{resumed_at}' if panels else 'fresh'
                seed=stream(f"eval/{plan['eval_seed']}/"+(fresh if final else 'validation'))
                groups=plan.get('final_groups',plan['groups']*2) if final else plan['groups']
                snapshots={t.name:t.model.frozen() for t in active}
                for trial in active:
                    rivals=[] if pool else benchmarks
                    rivals=rivals or [('Vs '+t.name,snapshots[t.name],t.prior,
                        *((t.spec.get('unguided',False),) if t.games else ())) for t in active if t!=trial]
                    if pool:
                        rivals.extend(benchmarks)
                    students=arena if plan.get('students_per_eval') and not halt else None
                    trial.publish(evaluation,snapshots[trial.name],rivals,seed,groups,final,students)
                    if halt:
                        trial.status('Stopped')
                if final:
                    break
                next_check=time.time()+plan.get('interval',0)
            progress=batch_progress(plan,step) if limit else min(1.,(time.time()-schedule_start)/max(1,train_until-schedule_start))
            if pool:
                progress=1.  # Keep the completed source's learning and entropy rates.
            seed=stream(f"train/{plan['seed']}/{step}")
            for trial in active:
                trial.train(arena,seed,progress,plan['mini'],pool)
                if not resuming:
                    trial.log_training()
            if resuming:
                commit_change(active)
                resuming=False
                for trial in active:
                    trial.log_training()
                print('Resumed after',resumed_at,'at batch',step,'of',limit or 'timed run',flush=True)
            step+=1
    except BaseException:
        traceback.print_exc()
        if not resuming:
            for trial in active:
                trial.status('Failed')
        raise
    finally:
        if sys.platform=='win32':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan',type=Path)
    parser.add_argument('--full-loss-after',type=int,metavar='CHECKPOINT',
                        help='Resume a stopped timed match suite with a full loss for trailing at timeout')
    parser.add_argument('--floor-loss-after',type=int,metavar='CHECKPOINT',
                        help='Resume a stopped v2 suite with immediate defeat at -2000')
    parser.add_argument('--extend-after',type=int,metavar='CHECKPOINT',
                        help='Resume a stopped suite or extend a completed v5 run at this checkpoint')
    parser.add_argument('--trump-after',type=int,metavar='CHECKPOINT',
                        help='Upgrade a stopped v3 match checkpoint to current rules')
    parser.add_argument('--follow-after',type=int,metavar='CHECKPOINT',
                        help='Extend a completed v4 match run under the corrected follow-suit rule')
    parser.add_argument('--games',type=int,help='Total self-play games per model, including prior batches')
    parser.add_argument('--unguided',action='store_true',help='Remove strategic inputs, action biases and partner supervision')
    args=parser.parse_args()
    main(read(args.plan),args.full_loss_after,floor_loss_after=args.floor_loss_after,
         extend_after=args.extend_after,games=args.games,unguided=args.unguided,trump_after=args.trump_after,
         follow_after=args.follow_after)
