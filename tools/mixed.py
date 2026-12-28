"""Evaluate one of each policy at the same table, rotating all four seats."""
import argparse
from itertools import permutations
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from house import CAP, RULES
from storage import write

FOLDER = Path('runs/Population')
REPORT = FOLDER/'mixed.json'
PLAYERS = ('Pop','Echo Prime','Student','Echo 500M')
# Each row maps absolute N/E/S/W seats to policies. Eight arrangements per partnership.
ORDERS = np.array(list(permutations(range(4))),dtype='i')
DEALS = 512


def summarize(winners):
    w = np.asarray(winners).reshape(-1,len(ORDERS))
    if not np.isin(w,[-1,0,1]).all() or not (w>=0).any():
        raise ValueError('Invalid mixed-table results')
    # Count each winning seat. Drop the whole game on timeout.
    seats = ORDERS.argsort(axis=1)
    scores = (w[:,:,None] == seats%2).sum(axis=1)
    played = int((w>=0).sum())
    return dict(deals=len(w), games=played, timeouts=w.size-played,
                wins=dict(zip(PLAYERS,scores.sum(axis=0).tolist())))


def make_table(chunk,student,echo):
    from gpu import Network, cp
    from match_gpu import Matches

    class Table(Matches):
        pairs_per_deal = len(ORDERS)//2

        def project(self, ids, turn, projections):
            # ids refer to the original games even after completed games leave.
            self.order = orders[ids % len(ORDERS)]
            self.rival_contexts = [self.other_context,*extra]
            return super().project(ids,turn,[*projections,student[8],echo[8]])

        def duel_logits(self, h, seats, weights, other):
            actor = self.order[cp.arange(len(seats)),seats]
            output = Network.forward(h,weights,context=self.context,seats=seats)
            for slot,(policy,ctx) in enumerate(zip((other,student,echo),self.rival_contexts),1):
                y = Network.forward(h,policy,context=ctx,seats=seats)
                output = cp.where((actor==slot)[:,None],y,output)
            return output,output

    orders = cp.asarray(ORDERS)
    arena = Table(chunk*len(ORDERS),CAP,rules=RULES)
    arena.unguided = arena.unguided_opponent = True
    extra = [cp.empty((4*arena.n,w[8].shape[1]),'e') for w in (student,echo)]
    return arena


def measure(todo, report):
    from gpu_train import stream
    from tools.adaptation import load

    prime = load(Path('runs/Echo/model-0758.npz'))
    student = load(Path('runs/Pure/held-student.npz'))
    echo = load(Path('runs/Echo/model-0261.npz'))
    chunk = 256
    arena = make_table(chunk,student,echo)
    for panel in todo:
        k = panel['checkpoint']
        path = FOLDER/f'model-{k:04}.npz'
        try:
            with np.load(path) as z:
                if int(z['updates'])!=panel['step']:
                    raise ValueError('Wrong Population optimizer step')
            pop = load(path)
        except FileNotFoundError:
            continue  # Checkpoint retired during backfill.
        seed = stream('mixed/v1/'+panel['panel'])
        outcomes = []
        for start in range(0,DEALS,chunk):
            games = arena.play_games(pop,seed,mode=3,prior=0.,other=prime,
                                     other_prior=0.,start=start,capture=start==0)[0]
            outcomes.append(games[:,8].get())
        row = summarize(np.concatenate(outcomes))
        row.update(step=panel['step'],matches=panel['matches'],seed=seed)
        report[str(k)] = row
        write(REPORT, report)
        print(k,row,flush=True)


def pending():
    panels = [json.loads(line) for line in (FOLDER/'evals.jsonl').read_bytes().splitlines(True)
              if line.endswith(b'\n')]
    report = json.loads(REPORT.read_bytes()) if REPORT.exists() else {}
    todo = [p for p in reversed(panels) if (FOLDER/f"model-{p['checkpoint']:04}.npz").exists()
            and report.get(str(p['checkpoint']),{}).get('step')!=p['step']]
    return todo, report


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--watch',action='store_true')
    parser.add_argument('--latest',action='store_true')
    args = parser.parse_args()
    if json.loads((FOLDER/'config.json').read_bytes())['rules']!=RULES:
        raise ValueError('Expected current match rules')
    if args.watch:
        while True:
            state = json.loads((FOLDER/'status.json').read_bytes())
            if pending()[0]:
                # Free the evaluation GPU context between published checkpoints.
                subprocess.run([sys.executable,'-B','-u','-m','tools.mixed'],check=True)
            if state['state'] in ('Stopped','Complete','Failed') or time.time()-state['now']>1800:
                break
            time.sleep(20)
    else:
        todo, report = pending()
        if todo:
            measure(todo[:1] if args.latest else todo,report)
