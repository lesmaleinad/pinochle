"""Keep Echo's five best available policies, latest two, milestones and references."""
import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT/'runs'/'Echo'
# Initialization, 102M, 300M, 400M, frozen benchmark, sparse experiment.
PINS = {0:0, 61:102000000, 161:300000000, 211:400000000, 261:500000000, 306:590000000}
TOP = 5
PRIME = 758
FIXED = ('Wild','Guide','Drift','Echo 500M','Echo 1B')
POP_TESTS = ('Echo Prime','Echo 1.5B','Student partner','Student rival','Shuffle partner','Shuffle rival')
POP_TOP = 10


def population_ranking(panels):
    """Play and retention use the same six fixed tests and newest-first tie break."""
    def rank(p):
        rows = {r['name']:r for r in p['rows']}
        fixed = [rows['Vs '+k] for k in POP_TESTS]
        return sum(r['wins']/r['matches'] for r in fixed), p['checkpoint']
    return [p['checkpoint'] for p in sorted(panels,key=rank,reverse=True)]


@lru_cache(maxsize=1)
def league_scores():
    """Only the five fixed opponents on the common 1.5B replay panel."""
    file=ROOT/'results/gpu/echo-1500m-league.csv'
    if not file.exists():
        return {}
    scores={}
    with file.open(newline='') as f:
        for row in csv.DictReader(f):
            name=row['opponent']
            if row['stream']!='screen-v1' or name not in FIXED:
                continue
            key=int(row['checkpoint']),int(row['trained_games'])
            group=scores.setdefault(key,{})
            if name in group or int(row['games'])!=8192 or not 0<=int(row['wins'])<=8192:
                raise ValueError('Invalid Echo comparison')
            group[name]=int(row['wins'])
    if any(len(group)!=len(FIXED) for group in scores.values()):
        raise ValueError('Incomplete Echo comparison')
    return {key:sum(group.values())/(8192*len(FIXED)) for key,group in scores.items()}


def ranking(panels):
    """Equal opponents. Prefer common deals, then published results, then recency."""
    ranked,legacy = [],[]
    for p in panels:
        k=p['checkpoint']
        if k<=261:
            continue
        rows={r['name']:r for r in p['rows']}
        if k>511 and all('Vs '+n in rows for n in FIXED):
            fixed=[rows['Vs '+n] for n in FIXED]
            published=sum(r['wins']/r['matches'] for r in fixed)/len(fixed)
            score=league_scores().get((k,p['matches']),published)
            ranked.append((score,published,k))
        elif 'Vs Echo 500M' in rows:
            row=rows['Vs Echo 500M']
            legacy.append((row['wins']/row['matches'],k))
    return [row[-1] for row in sorted(ranked or legacy,reverse=True)]


def select(panels, available=None, *, top=TOP):
    by_id = {p['checkpoint']:p for p in panels}
    if list(by_id)!=list(range(len(panels))) or len(panels)<308:
        raise ValueError('Incomplete Echo publication history')
    if any(by_id[k]['matches']!=n for k,n in PINS.items()):
        raise ValueError('Different run or checkpoint sequence')
    keep = set(PINS) | {p['checkpoint'] for p in panels[-2:]}
    if PRIME in by_id and by_id[PRIME]['matches']==1_494_000_000:
        keep.add(PRIME)
    keep.update(p['checkpoint'] for p in panels
                if p['matches']>=1_000_000_000 and p['matches']%100_000_000==0)
    # Previous retention may already have retired high-scoring files.
    candidates = panels if available is None else [p for p in panels if p['checkpoint'] in available]
    keep.update(ranking(candidates)[:top])
    return keep


def check_file(folder,panel,full=False):
    k=panel['checkpoint']
    file=folder/f'model-{k:04d}.npz'
    if file.is_symlink() or not file.is_file() or file.resolve().parent!=folder:
        raise ValueError(f'Unexpected path {file}')
    with np.load(file,allow_pickle=False) as z:
        if (set(z.files)!={'updates',*(f'arr_{i}' for i in range(9))}
                or int(z['updates'])!=panel['step']):
            raise ValueError(f'Unrecognized weights {file}')
        if full:
            for i,shape in enumerate(((768,1024),(1024,),(1024,1024),(1024,),(1024,1024),
                                      (1024,),(1024,144),(144,),(16128,1024))):
                arr=z[f'arr_{i}']
                if arr.shape!=shape or not np.isfinite(arr.astype('f')).all():
                    raise ValueError(f'Bad retained weights {file}')
    return file


def prune(apply=False):
    if FOLDER.resolve()!=FOLDER:
        raise ValueError('Echo run directory redirected')
    cfg=json.loads((FOLDER/'config.json').read_bytes())
    if (cfg['name']!='Echo' or cfg['seed']!=963731 or cfg['parameters']!=19549328
            or cfg['plan']['follow_change']['checkpoint']!=261 or cfg['plan']['batches'] not in (125000,187500)):
        raise ValueError('Expected the 1B or 1.5B Echo continuation')
    if cfg['plan']['batches']==187500 and cfg['plan'].get('milestone',{}).get('matches')!=1_000_000_000:
        raise ValueError('Expected the frozen 1B benchmark')
    panels=[json.loads(line) for line in (FOLDER/'evals.jsonl').read_bytes().splitlines(keepends=True)
            if line.endswith(b'\n')]
    # Use the same complete directory listing for selection and deletion.
    # Path.glob can suppress permission failures on Windows.
    names={path.name for path in FOLDER.iterdir()}
    available={k for k in range(len(panels)) if f'model-{k:04d}.npz' in names}
    keep=select(panels,available)
    # Only published IDs in this read are candidates. A concurrent new save is excluded.
    victims=[check_file(FOLDER,panels[k]) for k in sorted(available-keep)]
    for k in sorted(keep):
        check_file(FOLDER,panels[k],full=True)
    size=sum(f.stat().st_size for f in victims)
    print('keep',sorted(keep),'remove' if apply else 'would remove',len(victims),
          f'{size/2**30:.3f} GiB',flush=True)
    if apply:
        for file in victims:
            file.unlink()


def monitor(apply,watch):
    seen=None
    attempts=0
    while True:
        try:
            # Windows can briefly lock status.json during the trainer's atomic replacement.
            state=json.loads((FOLDER/'status.json').read_bytes())
            size=(FOLDER/'evals.jsonl').stat().st_size
            if seen!=size:
                prune(apply)
                seen=size
            attempts=0
        except PermissionError:
            attempts+=1
            if not watch or attempts>=6:
                raise
            print('Temporary file lock, retrying',flush=True)
            time.sleep(5)
            continue
        if (not watch or state['state'] in ('Complete','Stopped','Failed')
                or time.time()-state['now']>1800):
            break
        time.sleep(10)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply',action='store_true')
    parser.add_argument('--watch',action='store_true',help='Follow this active run until it ends')
    args=parser.parse_args()
    monitor(args.apply,args.watch)
