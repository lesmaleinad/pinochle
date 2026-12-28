"""Build and serve an isolated Echo Web Worker test on loopback only."""
import argparse
from copy import deepcopy
from functools import partial
import hashlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from time import monotonic, perf_counter

os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np

from echo_player import Echo, archive, observation
from house import Match, RULES
from tools.quantize import roundtrip

ROOT=Path(__file__).resolve().parents[1]
SITE=ROOT/'tools'/'browser'
FORMATS={'fp16':(16,16),'q4':(4,4),'q83':(8,3)}


def generate(k,folder):
    path=ROOT/'runs'/'Echo'/f'model-{k:04d}.npz'
    with (path.parent/'evals.jsonl').open() as f:
        panel=next(p for p in map(json.loads,f) if p['checkpoint']==k)
    assert panel['rules']==RULES and panel['unguided']
    folder.mkdir(parents=True,exist_ok=True)
    base=Echo(path)
    bots={}
    with np.load(path,allow_pickle=False) as z:
        assert int(z['updates'])==panel['step']
        for label,(body,memory) in FORMATS.items():
            bot=deepcopy(base)
            with (folder/f'{label}.bin').open('wb') as sink:
                for i in range(9):
                    layer,_=roundtrip(z[f'arr_{i}'],memory if i==8 else body,sink=sink)
                    bot.w[i]=layer.astype('f')
            bots[label]=bot
    # Identical synthetic, seat-relative inputs. No rooms or recorded users.
    cases=[]
    timings={name:{'single':[],'packet':[]} for name in bots}
    with (folder/'states.bin').open('wb') as data:
        def save(x):
            offset=data.tell()//2
            data.write(x.astype('<f2',copy=False).tobytes())
            return offset
        for seed in (170531,170532):
            game=Match(seed,seed%4)
            history=[]
            while not game.done:
                hand=game.hand
                before=game.scores.copy()
                contexts={name:[bot.project(history,s) for s in range(4)] for name,bot in bots.items()}
                priors=[save(np.stack([r[s] for r in history])) if history else 0 for s in range(4)]
                pending=set(range(4))
                while hand.phase!='Done':
                    s=hand.seat
                    legal=hand.legal()
                    if len(legal)==1:
                        game.step(legal[0])
                        continue
                    packet=hand.phase in ('Send','Return')
                    row=dict(x=save(observation(game)),seat=s,turn=game.count,phase=hand.phase,
                             legal=legal,shift=(hand.bid-250)//25+1 if hand.phase=='Auction' and hand.bid else 0)
                    if s in pending:
                        row['history']=priors[s]
                        pending.remove(s)
                    for name,bot in bots.items():
                        view=deepcopy(game) if packet else game
                        actions=[]
                        start=perf_counter()
                        for _ in range(4 if packet else 1):
                            a=bot.choose(view,contexts[name][s])
                            actions.append(a)
                            if packet:
                                view.step(a)
                        timings[name]['packet' if packet else 'single'].append((perf_counter()-start)*1000)
                        row[name]=actions
                    cases.append(row)
                    for a in row['fp16']:
                        game.step(a)
                history.append(archive(hand,before))
    summary={name:{key:np.percentile(arr,[50,95]).round(4).tolist() for key,arr in values.items()}
             for name,values in timings.items()}
    digests={}
    for name,bot in bots.items():
        check=hashlib.sha256()
        for w in bot.w:
            check.update(w.astype('<f4',copy=False))
        digests[name]=check.hexdigest()
    meta=dict(checkpoint=k,games=panel['matches'],rules=RULES,formats=FORMATS,digests=digests,
              cpu_ms=summary,inputs=cases)
    (folder/'cases.json').write_text(json.dumps(meta,separators=(',',':')))
    print('Requests',len(cases),'packets',len(timings['fp16']['packet']),'CPU ms',summary,flush=True)


class Handler(SimpleHTTPRequestHandler):
    def do_GET(self):
        name=self.path.split('?')[0].lstrip('/') or 'index.html'
        if self.headers.get('Host')!=f'127.0.0.1:{self.server.server_port}':
            return self.send_error(403)
        if name in ('index.html','worker.js','bench.js'):
            path=SITE/name
        elif name=='matvec.wasm':
            path=ROOT/'.cache'/name
        elif name in ('cases.json','states.bin',*(key+'.bin' for key in FORMATS)):
            path=Path(self.directory)/name
        else:
            return self.send_error(404)
        data=path.read_bytes()
        self.send_response(200)
        self.send_header('Content-Type',self.guess_type(str(path)))
        self.send_header('Cross-Origin-Resource-Policy','same-origin')
        self.send_header('Cache-Control','private, max-age=600' if name.endswith('.bin') else 'no-store')
        self.send_header('Content-Length',str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_HEAD(self):
        self.send_error(405)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint',type=int)
    parser.add_argument('--serve',action='store_true',help='Serve an existing build locally for ten minutes')
    args=parser.parse_args()
    folder=ROOT/'.cache'/f'browser-{args.checkpoint}'
    if args.serve:
        with ThreadingHTTPServer(('127.0.0.1',0),partial(Handler,directory=folder)) as http:
            http.timeout=1
            print(f'http://127.0.0.1:{http.server_port}/',flush=True)
            until=monotonic()+600
            while monotonic()<until:
                http.handle_request()
    else:
        generate(args.checkpoint,folder)
