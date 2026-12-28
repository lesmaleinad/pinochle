"""Run the matched Pure / Population / Shuffled continuation from Echo 1.5B."""
import argparse
import copy
import ctypes
import json
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np

from gpu import cp, Network, I, HAND_FEATURES
import gpu_train as gt
from house import RULES, CAP
from match_gpu import Matches, READ_HISTORY
from storage import write
from tools.adaptation import load
from tools.offspring import variant
from tools import retain_echo

BASE = 761
START = 187500
STEPS = 31250
BRANCHES = ('Pure', 'Population', 'Shuffled')
TESTS = retain_echo.POP_TESTS


def guest_count(step, seed):
    return 1 + gt.stream(f'population/count/{seed}') % 3 if step % 2 else 0


def table_schedule(plan):
    # Independent recipe streams by composition. A two-guest batch must
    # never shuffle a recipe into a batch where its second seat is absent.
    seen = [0]*4
    for step in range(plan['guest_start'], plan['batches']):
        seed = gt.stream(f"train/{plan['seed']}/{START+step}")
        count = guest_count(step, seed)
        yield step, seed, count, seen[count]
        seen[count] += 1


def guests(model, batch, shuffled, slot=0):
    """Four consecutive mixed batches balance the same mask recipes at every depth."""
    # Disjoint streams of recipes, permutations and quantization masks per seat.
    batch += slot*4*STEPS
    group, position = divmod(batch, 4)
    rng = random.Random(gt.stream(f'population/v1/{group}'))
    bits = ['q1', 'q2'] * 2
    rng.shuffle(bits)
    recipes = [(kind, rng.randrange(1, 6) if kind == 'q1' else rng.randrange(2, 9))
               for kind in bits]
    schedule = [position]
    for _ in range(1, CAP):
        order = list(range(4))
        rng.shuffle(order)
        schedule.append(order[position] if shuffled else position)
    base = model.frozen()
    bank = {}

    def at(turn):
        i = schedule[turn]
        if i not in bank:
            family, strength = recipes[i]
            bank[i] = variant(base, [base], family, strength, generation=4*group+i+1)
        return bank[i]

    return at, dict(draw=group*4+position+1, family=bits[position], intensity=recipes[position][1])


class Panel(Matches):
    """Place the held-out policy in one seat, with Prime in the two spare seats."""
    def configure(self, prime, student, shuffle):
        self.anchor = prime
        self.mixed = {}
        # Distinct references for the same policy in the two different roles.
        for w in (student, shuffle):
            self.mixed[id(w)] = (w, True)
            copy_w = list(w)
            self.mixed[id(copy_w)] = (copy_w, False)
        return [w for w, _ in self.mixed.values()]

    def setup_memory(self, weights, other):
        self.special = self.mixed.get(id(other))
        return super().setup_memory(weights, other)

    def project(self, ids, turn, projections):
        keys = super().project(ids, turn, projections)
        if self.special:
            self.focal = (ids & 1) + 2*((ids//8) & 1)
            offset = 2 if self.special[1] else 1 + 2*((ids//16) & 1)
            self.alt = (self.focal+offset) % 4
            w = self.anchor[8]
            if turn:
                h = cp.empty((len(keys), turn*HAND_FEATURES), 'e')
                READ_HISTORY(self.history, keys*64+turn, I(h.shape[1]), I(0), h)
                self.extra = h @ w[:h.shape[1]]
            else:
                self.extra = cp.zeros((len(keys), w.shape[1]), 'e')
        return keys

    def duel_logits(self, h, seats, weights, other):
        a, b = super().duel_logits(h, seats, weights, other)
        if not self.special:
            return a, b
        z = Network.forward(h, self.anchor, context=self.extra, seats=seats)
        y = cp.where((seats == self.focal)[:, None], a, cp.where((seats == self.alt)[:, None], b, z))
        return y, y


def experiment_keep(panels, available):
    eligible = [p for p in panels if p['checkpoint'] in available]
    best = retain_echo.population_ranking(eligible)[:retain_echo.POP_TOP]
    return set(best) | {p['checkpoint'] for p in panels[-2:]} | {
        p['checkpoint'] for p in panels if p['matches'] % 100_000_000 == 0}


def rotate(t):
    folder = t.folder.resolve()
    if folder != (gt.RUNS.resolve()/t.name) or t.name not in ('Echo', 'Population', 'Shuffled'):
        raise ValueError('Unexpected run directory')
    panels = [json.loads(s) for s in (folder/'evals.jsonl').read_bytes().splitlines()]
    if [p['checkpoint'] for p in panels] != list(range(t.panel)):
        raise ValueError('Incomplete publication history')
    available = {i for i in range(t.panel) if (folder/f'model-{i:04}.npz').is_file()}
    if t.name == 'Echo':
        keep = retain_echo.select(panels, available, top=10)
        keep.update(i for i in available if i <= BASE)
        pure = [json.loads(s) for s in (gt.RUNS/'Pure'/'evals.jsonl').read_bytes().splitlines()]
        by_batch = {p['batches']-START:p['checkpoint'] for p in panels}
        linked = {p['checkpoint']:by_batch[p['batches']] for p in pure}
        keep.update(linked[i] for i in experiment_keep(pure, set(linked)))
    else:
        keep = experiment_keep(panels, available)
    if not keep <= available:
        raise ValueError('Missing protected weights')
    victims = [retain_echo.check_file(folder, panels[i]) for i in sorted(available-keep)]
    for path in victims:
        path.unlink()


def pure_view(pure, echo, initial):
    for key in ('matches','cutoffs','floor_ends','hands','decisions','step','seconds'):
        src = dict(step='batches', seconds='active').get(key, key)
        setattr(pure, key, getattr(echo, key)-initial[src])
    pure.metrics = echo.metrics.copy()


def plan_for(main, start, batches):
    specs = []
    source = 'runs/Echo/boundary-0761.npz'
    for name, desc in zip(BRANCHES, ('Self-play', '1–3 fixed guests', '1–3 guests, redraw each hand')):
        specs.append(dict(main['variants'][0], name=name, description=desc,
                          source=source, restore_optimizer=True))
    return dict(start=start, variants=specs, batches=batches, seed=main['seed'],
                match_cap=CAP, tables=main['tables'], mini=main['mini'], meld_guide=True,
                compact_eval=True, rules_bot=False, groups=1024, final_groups=4096,
                history_trial=dict(population=True, test=dict.fromkeys(TESTS)),
                every=625, checks=[250], eval_seed=193759, cuda_graphs=True, guest_start=0)


def checkpoints_due(main, plan, step, final=False):
    # Pure has no duplicate weights. Every comparison needs an Echo checkpoint
    # at the same batch, including 5M, 15M, ... between regular 2M evaluations.
    shared = final or step % plan['every'] == 0 or step in plan['checks']
    return shared or (START+step) % main['every'] == 0, shared


PURE_LIMIT = 100_000_000 // 8000


def stage_plan(original, freeze, solo):
    if not 0 < freeze < PURE_LIMIT:
        raise ValueError('Expected the first freeze before 100M')
    plan = copy.deepcopy(original)
    plan['freeze'] = {'Shuffled':freeze, 'Pure':PURE_LIMIT}
    plan['variants'] = plan['variants'][1:2] if solo else plan['variants'][:2]
    plan['history_trial']['test']['Shuffled'] = None
    if solo:
        plan['history_trial']['test']['Pure'] = None
        plan['dashboard'] = True
    return plan


def stopped_run(main):
    """Only continue a jointly published stop with no uncheckpointed batches."""
    cfg = gt.read(gt.RUNS/'Shuffled'/'config.json')
    old = cfg['plan']
    plan = plan_for(main, old['start'], STEPS)
    expected = copy.deepcopy(plan)
    if 'guest_start' not in old:
        del expected['guest_start']
        expected['variants'][1]['description'] = 'Fixed guest'
        expected['variants'][2]['description'] = 'Redraw each hand'
    else:
        expected['guest_start'] = old['guest_start']
    if (old['every'] not in (625, 1250) or dict(old, every=plan['every']) != expected
            or main['batches'] != START+STEPS or main['tables'] != 8000):
        raise ValueError('Mismatched population run')
    active = gt.read(gt.RUNS/'Population'/'config.json')['plan']
    freeze = active.get('freeze',{}).get('Shuffled')
    plans = dict.fromkeys(BRANCHES, old)
    plans['Echo'] = main
    if freeze is not None:
        plans['Pure'] = stage_plan(old, freeze, False)
        plans['Population'] = stage_plan(old, freeze, bool(active.get('dashboard')))
    panels = {}
    for name in ('Echo', *BRANCHES):
        folder = gt.RUNS/name
        config = gt.read(folder/'config.json')
        spec = main['variants'][0] if name=='Echo' else old['variants'][BRANCHES.index(name)]
        status = gt.read(folder/'status.json')
        train = gt.last_record(folder/'train.jsonl')
        p = panels[name] = gt.last_record(folder/'evals.jsonl')
        if (status['state'] != 'Stopped' or (folder/'STOP').exists()
                or config['plan'] != plans[name]
                or config['spec'] != spec or config['rules'] != RULES
                or p['matches'] != p['batches']*plan['tables']
                or any(status[k] != p[k] or train[k] != p[k]
                       for k in ('matches','step','batches','hands','cutoffs'))
                or (folder/f"model-{p['checkpoint']+1:04}.npz").exists()):
            raise ValueError(f'Unclean stop for {name}')
    echo, pure = panels['Echo'], panels['Pure']
    plan['guest_start'] = old.get('guest_start', pure['batches'])
    compare = BRANCHES
    if freeze is not None:
        pop = panels['Population']
        solo = active.get('dashboard')
        if (panels['Shuffled']['batches'] != freeze or not freeze <= pure['batches'] <= PURE_LIMIT
                or not pure['batches'] <= pop['batches'] < STEPS
                or (solo and pure['batches'] != PURE_LIMIT)):
            raise ValueError('Unexpected staged checkpoint')
        compare = ('Population',) if solo else ('Pure','Population')
        plan = active
    if (not 0 <= plan['guest_start'] <= pure['batches'] or not 0 < pure['batches'] < STEPS
            or echo['batches'] != START+pure['batches']
            or echo['step'] != pure['step']
            or any(len({panels[n][k] for n in compare}) != 1 for k in
                   ('checkpoint','batches','eval_seed','groups','panel'))):
        raise ValueError('Unaligned experiment checkpoints')
    with (gt.RUNS/'Echo'/'evals.jsonl').open('rb') as history:
        initial = next(p for p in map(json.loads, history) if p['checkpoint']==BASE)
    return initial, plan, panels


def restore_view(echo, initial, plan, p):
    pure = copy.copy(echo)
    pure.name = 'Pure'
    pure.folder = gt.RUNS/pure.name
    pure.spec = plan['variants'][0]
    pure.cfg = dict(gt.read(pure.folder/'config.json'), plan=plan)
    pure.panel = p['checkpoint']+1
    pure.evaluated = p['evaluated']
    pure.eval_time = p['evaluation_seconds']
    pure_view(pure, echo, initial)
    if (pure.step, pure.matches, pure.hands, pure.cutoffs) != (
            p['batches'], p['matches'], p['hands'], p['cutoffs']):
        raise ValueError('Pure counters do not match Echo')
    return pure


def train_batch(arena, trial, seed, mini, count, draw):
    info = {}
    if trial.name in BRANCHES[1:]:
        draws = [guests(trial.model, draw, trial.name=='Shuffled', 3*(count-1)+slot)
                 for slot in range(count)]
        arena.guests = tuple(policy for policy, _ in draws)
        if draws:
            info.update(draws[0][1])
        info.update(guest_count=count, guest_recipes=[meta for _, meta in draws])
    try:
        trial.train(arena, seed, 1., mini)
    finally:
        arena.guests = ()
    trial.metrics.update(info)


def panel_eval(evaluation, branches, fixed, final):
    plan = branches[0].cfg['plan']
    group = plan['final_groups' if final else 'groups']
    key = 'fresh-250m' if final else 'validation'
    seed = gt.stream(f"eval/{plan['eval_seed']}/{key}")
    models = {t.name:t.model.frozen() for t in branches}
    for t in branches:
        t.status('Evaluating')
    for t in branches:
        rivals = list(fixed)
        rivals += [('Vs '+name, w, 0., True) for name, w in models.items() if name!=t.name]
        t.publish(evaluation, models[t.name], rivals, seed, group, final, report_only=t.name=='Pure')
        if t.name!='Pure':
            rotate(t)


def run(student=None, *, finish=False):
    lock = gt.RUNS/'Echo'/'.continuing'
    lock.touch(exist_ok=False)
    try:
        return _run(student, finish)
    finally:
        lock.unlink()


def _run(student, finish):
    main = gt.RUNS/'Echo'
    cfg = gt.read(main/'config.json')
    original = cfg['plan']
    resume = student is None
    if finish and not resume:
        raise ValueError('A staged finish requires a joint stop')
    if resume:
        initial, plan, panels = stopped_run(original)
        student = gt.RUNS/'Pure'/'held-student.npz'
    else:
        initial = gt.stopped_panels(original, BASE, RULES, state='Complete')['Echo']
        plan = plan_for(original, time.time(), STEPS)
        panels = {'Echo': initial}
    if (initial['matches'] != 1_500_000_000 or initial['batches'] != START
            or original['tables'] != 8000 or (not resume and original['batches'] != START)
            or not cfg['spec']['unguided'] or cfg['spec']['samples'] != 4
            or (not resume and any((gt.RUNS/name).exists() for name in BRANCHES))
            or (gt.RUNS/'STOP-GPU').exists() or shutil.disk_usage(main).free < 10*1024**3):
        raise ValueError('Expected a clean Echo 1.5B boundary and new experiment folders')
    if finish and 'freeze' not in plan:
        plan = stage_plan(plan, panels['Shuffled']['batches'], False)
    solo = bool(plan.get('dashboard'))
    main_rivals = gt.frozen_benchmarks(original) if not solo else []
    prime = load(main/'model-0758.npz')
    history = [load(main/f'model-{k:04}.npz') for k in (306,511,596,661,711)]
    shuffled = variant(prime, history, 'shuffle', 6)
    student_w = load(student)
    changed = copy.deepcopy(original)
    changed['batches'] = START + STEPS
    if not resume:
        changed['follow_change']['pause'] = plan['start']-changed['start']-initial['seconds']
    echo = gt.Trial(changed, cfg['spec'], panels['Echo'])
    boundary = main/f'boundary-{BASE:04}.npz'
    if not resume and not boundary.exists():
        echo.model.save(boundary, resume=True)
    evaluation = Panel(8192, CAP, rules=RULES)
    evaluation.unguided = True
    evaluation.guided = bool(original.get('meld_guide'))
    held = evaluation.configure(prime, student_w, shuffled)
    base = load(main/f'model-{BASE:04}.npz')
    fixed = [('Vs '+name, w, 0., True) for name,w in zip(TESTS,[prime, base, *held])]
    if 'freeze' in plan:
        k = panels['Shuffled']['checkpoint']
        fixed.append(('Vs Shuffled',load(gt.RUNS/'Shuffled'/f'model-{k:04}.npz'),0.,True))
    if solo:
        fixed.append(('Vs Pure',echo.model.frozen(),0.,True))
    arena = Matches(original['tables'], CAP, 4, rules=RULES)
    arena.unguided = True
    arena.enable_memory_graphs()
    arena.pack_guests = True
    arena.profile = True
    branches = [restore_view(echo, initial, plan, panels['Pure'])] if resume and not solo else []
    committed = False
    try:
        for spec in plan['variants'][len(branches):]:
            t = gt.Trial(plan, spec, panels.get(spec['name']))
            branches.append(t)
            if not resume and (t.model.t!=echo.model.t or any(not bool(cp.array_equal(a,b))
                    for a,b in zip(t.model.weights+t.model.m+t.model.v,
                                   echo.model.weights+echo.model.m+echo.model.v))):
                raise ValueError('Source weights or optimizer mismatch')
        if not solo:
            pure = branches[0]
            pure.model = echo.model
        population = next(t for t in branches if t.name=='Population')
        if resume:
            print('Restored at',population.matches,'games, optimizer steps',
                  [t.model.t for t in branches],flush=True)
        else:
            shutil.copyfile(student, pure.folder/'held-student.npz')
            print('Verified all three optimizers at step',echo.model.t,flush=True)
            panel_eval(evaluation, branches, fixed, False)
        for step, seed, count, draw in table_schedule(plan):
            if step < population.step:
                continue
            active = branches if solo else [echo,*branches]
            stop = ((gt.RUNS/'STOP-GPU').exists() or any((t.folder/'STOP').exists() for t in active)
                    or (step%64==0 and shutil.disk_usage(main).free<4*1024**3))
            if not stop and 'freeze' in plan and not solo and step == PURE_LIMIT:
                if (pure.step != population.step or echo.step != START+step or
                        any(gt.last_record(t.folder/'evals.jsonl')['batches'] != t.step
                            for t in [echo,pure,population])):
                    raise ValueError('Missing 100M comparison')
                fixed.append(('Vs Pure',echo.model.frozen(),0.,True))
                plan = stage_plan(gt.read(gt.RUNS/'Shuffled'/'config.json')['plan'],
                                  plan['freeze']['Shuffled'],True)
                population.cfg['plan'] = plan
                gt.commit_change([population])
                echo.status('Stopped')
                pure.status('Stopped')
                branches = [population]
                solo = True
                print('Frozen Pure at',pure.matches,flush=True)
                active = branches
            if not stop:
                for t in (branches if solo else [echo, *branches[1:]]):
                    train_batch(arena, t, seed, plan['mini'], count, draw)
                if not solo:
                    pure_view(pure, echo, initial)
                if not committed:
                    gt.commit_change(branches if resume else [echo])
                    committed = True
                for t in active:
                    t.log_training()
                if step<3 or (step+1)%100==0:
                    print('Per branch',population.matches,'games',flush=True)
            if not committed:
                raise RuntimeError('Stopped before continuation')
            final = population.step == STEPS
            main_due, shared_due = checkpoints_due(changed, plan, population.step, final or stop)
            if main_due and not solo:
                if gt.last_record(main/'evals.jsonl')['batches']!=echo.step:
                    seed = gt.stream(f"eval/{changed['eval_seed']}/" + ('fresh-1750m' if final else 'validation'))
                    groups = changed['final_groups' if final else 'groups']
                    echo.publish(evaluation,echo.model.frozen(),main_rivals,seed,groups,final)
                    rotate(echo)
            if shared_due:
                if gt.last_record(population.folder/'evals.jsonl')['batches']!=population.step:
                    panel_eval(evaluation, branches, fixed, final)
            if stop:
                for t in active:
                    t.status('Stopped')
            if final or stop:
                break
    except BaseException:
        for t in ([echo] if committed and not solo else [])+(branches if committed or not resume else []):
            t.status('Failed')
        raise


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--student',type=Path)
    source.add_argument('--resume', action='store_true', help='Continue a clean joint stop')
    source.add_argument('--finish', action='store_true', help='Freeze Shuffled now, then Pure at 100M')
    args = parser.parse_args()
    if sys.platform=='win32':
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        run(args.student, finish=args.finish)
    finally:
        if sys.platform=='win32':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
