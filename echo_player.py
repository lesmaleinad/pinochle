"""Read-only CPU inference for Echo and its frozen match opponents."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from game import PASS, meld, strength, winner
from house import RULES, HIGH_TRUMP_RULES, ANY_TRUMP_RULES
from tools.retain_echo import PRIME, TOP, POP_TOP, population_ranking, ranking

RUNS = Path(__file__).resolve().parent/'runs'
# Frozen opponents and their benchmark checkpoint and prior.
RIVALS = {'Wild': ('Wild20M', 27, 0.), 'Guide': ('Guide', 15, 3.1), 'Drift': ('Drift', 15, 0.)}


def observation(match, guided=False):
    """Seat-relative input used by observeRow in gpu_game.cu."""
    h = match.hand
    s, phase = h.seat, h.phase
    x = np.zeros(768, 'f')
    for offset, cards in [(0, h.hands[s]), (24, h.sent[s]), (48, h.sent[s ^ 2])]:
        for c in cards:
            x[offset+c] += 1
    for i in range(4):
        p = (s+i) % 4
        for c in h.shown[p]:
            x[72+24*i+c] += 1
        x[556+i] = p in h.out
        x[560+i] = h.dealer == p
        x[564+i] = h.bidder == p
        x[578+i] = h.melds[p]/300
    for p, a in h.history[:4]:
        if a > PASS:
            x[432+4*(a-29)+(p-s)%4] = 1
    plays = h.history[5:]
    for j, (p, c) in enumerate(plays):
        i = (p-s) % 4
        x[168+24*i+c] += 1
        pos = 640+24*i+2*(j//4)
        x[pos:pos+2] = (c//6+1)/4, (c%6+1)/6
        if j%4 == 0:
            lead = c//6
            x[736+j//4] = (i+1)/4
        elif c//6 != lead:
            x[600+4*i+lead] = 1
            if c//6 != h.trump:
                x[600+4*i+h.trump] = 1
    for i, (_, c) in enumerate(h.trick):
        x[264+24*i+c] = 1
    for c in h.legal():
        if c < 24:
            x[336+c] = 1
    if h.trump is not None:
        x[408+6*h.trump:414+6*h.trump] = 1
        x[568+h.trump] = 1
    x[572+('Auction','Trump','Send','Return','Play').index(phase)] = 1
    x[577] = h.bid/1000
    x[748+(len(h.sent[s]) if phase in ('Send','Return') else 0)] = 1
    if h.trick:
        x[596+(winner(h.trick, h.trump)[0]-s)%4] = 1
        x[752+h.trick[0][1]//6] = 1
    x[756+len(h.trick)] = 1
    x[760] = bool(h.bid)
    for i in (0, 1):
        team = (s+i)%2
        x[582+i] = h.points[team]/250
        x[761+i] = h.tricks[team] > 0
        x[763+i] = h.tricks[team]/12
        x[765+i] = match.scores[team]/2000
    x[767] = (match.limit-match.count)/match.limit
    if guided:
        # The original Guide and Drift policies saw these features in observeRow.
        unseen = 2-x[:24]-x[168:264].reshape(4,24).sum(axis=0)
        x[384:408] = unseen
        for c in range(24):
            x[616+c] = .1*sum(unseen[c+1:c//6*6+6])
        if h.trick:
            lead = h.trick[0][1]//6
            high = strength(winner(h.trick,h.trump)[1],lead,h.trump)
            x[360:384] = [strength(c,lead,h.trump)>high for c in range(24)]
        x[584:588] = .2*x[:24].reshape(4,6).sum(axis=1)
        if phase in ('Auction','Trump'):
            potential, quality = suit_values(h)
            x[588:592] = potential/20
            x[592:596] = (130+10*quality-max(250,h.bid+25))*.01
    return x.astype('e')


def suit_values(h):
    cards = h.hands[h.seat]
    potential = np.array([meld(cards,i)[0] for i in range(4)])
    lengths = np.bincount([c//6 for c in cards],minlength=4)
    return potential, potential+lengths+sum(c%6==5 for c in cards)


def guide_action(h, legal):
    """Mirror the meld-guided bonus in GPU evaluation for Guide only."""
    if h.phase in ('Auction','Trump'):
        _, quality = suit_values(h)
        if h.phase=='Trump':
            return 24+int(quality.argmax())
        if not h.bid or (h.bidder!=(h.seat^2) and h.bid+25<=min(1000,220+5*max(quality))):
            return legal[1] if h.bid else legal[0]
        return PASS
    if h.phase in ('Send','Return'):
        def exchange(c):
            cards = h.hands[h.seat].copy()
            cards.remove(c)
            power = 16*(c//6==h.trump)+(9 if c%6==5 else c%6)
            return 3*meld(cards,h.trump)[0]+(power if h.phase=='Send' else -power)
        return max(legal,key=exchange)
    if not h.trick:
        return max(legal,key=lambda c: 2*(c%6)-(c//6==h.trump))
    seat, high = winner(h.trick,h.trump)
    lead = h.trick[0][1]//6
    feed = seat==h.seat^2 and all(strength(c,lead,h.trump)<=strength(high,lead,h.trump) for c in legal)
    return max(legal,key=lambda c: 6*(feed and c%6>=3)-c%6)


def archive(hand, before):
    """One private 256-feature memory per observer, in finish order."""
    rows = np.zeros((4, 256), 'e')
    for s, row in enumerate(rows):
        for p, a in hand.history[:4]:
            if a > PASS:
                row[(p-s)%4] = (250+25*(a-29))/1000
        row[4+(hand.dealer-s)%4] = 1
        row[8+(hand.bidder-s)%4] = 1
        row[12+hand.trump] = 1
        for i in range(4):
            p = (i+s)%4
            row[16+i] = hand.melds[p]/300
            for c in hand.shown[p]:
                row[160+24*i+c] += 1
        for i in (0, 1):
            team = (s+i)%2
            row[20+i] = hand.points[team]/250
            row[22+i] = hand.scores[team]/1000
            row[24+i] = before[team]/2000
            row[26+i] = hand.tricks[team]/12
            for j, c in enumerate(sorted(hand.sent[s ^ (2*i)])):
                k = 32+8*i+2*j
                row[k:k+2] = (c//6+1)/4, (c%6+1)/6
        for j, (p, c) in enumerate(hand.history[5:]):
            k = 48+24*((p-s)%4)+2*(j//4)
            row[k:k+2] = (c//6+1)/4, (c%6+1)/6
            if j%4 == 0:
                row[144+j//4] = ((p-s)%4+1)/4
        row[156+(hand.seat-s)%4] = 1
    return rows


def half(x):
    return x.astype('e').astype('f')


class Echo:
    def __init__(self, path, name='Echo'):
        self.name = name
        self.guided = name in ('Guide','Drift')
        self.checkpoint = int(path.stem.split('-')[-1])
        self.prior = RIVALS[name][2] if self.guided else 0.
        with np.load(path, allow_pickle=False) as z:
            self.w = [half(z[f'arr_{i}']) for i in range(8 if name in RIVALS else 9)]

    def project(self, history, seat):
        if not history or len(self.w)==8:
            return 0
        prev = half(np.concatenate([r[seat] for r in reversed(history)]).astype('f')/np.sqrt(len(history)))
        return half(prev @ self.w[8][:len(prev)])

    def choose(self, match, context):
        h = match.hand
        legal = h.legal()
        if len(legal) == 1:
            return legal[0]
        x = observation(match,self.guided).astype('f')
        for k in (0, 2, 4, 6):
            x = half(x @ self.w[k]) + self.w[k+1]
            if k == 0 and len(self.w)==9:
                x[:self.w[8].shape[1]] += context
            x = half(np.maximum(x, 0) if k < 6 else x)
        # Bid outputs are relative to the lowest legal raise.
        shift = (h.bid-250)//25+1 if h.phase == 'Auction' and h.bid else 0
        if self.guided:
            x = 5*np.tanh(x*.2)
            x[29:60] -= .8*np.minimum(7,np.arange(31))
            if self.prior:
                a = guide_action(h,legal)
                x[a-shift if a>PASS else a] += self.prior
        return max(legal, key=lambda a: x[a-shift if a > PASS else a])


@lru_cache(maxsize=4)
def load(path, name='Echo'):
    return Echo(path,name)


def reports(folder):
    with (folder/'evals.jsonl').open('rb') as f:
        return [json.loads(line) for line in f if line.endswith(b'\n')]


def publications(folder):
    cfg = json.loads((folder/'config.json').read_bytes())
    if folder.name!='Echo' and cfg.get('name')!=folder.name:
        raise ValueError('Unexpected bot run.')
    if (cfg['rules'] not in (RULES, ANY_TRUMP_RULES, HIGH_TRUMP_RULES) or cfg['observation'] != 'relative-match-768-plus-63x256-v1'
            or not cfg['spec']['unguided'] or cfg['plan']['match_cap'] != 64):
        raise ValueError(f'{folder.name} needs a compatible checkpoint.')
    files = {int(p.stem[6:]):p for p in folder.glob('model-*.npz') if p.stem[6:].isdigit()}
    return [p for p in reports(folder) if p['checkpoint'] in files and p['matches']>0], files


def bot_family(key):
    # Call only after a lookup in published(). Preserve the original lobby keys.
    prefix = key.partition('-')[0].lower()
    return next((name for name in ('Pop','Shuffled',*RIVALS) if name.lower()==prefix),'Echo')


def catalog():
    items = {}
    for name,run in [('Echo','Echo'),('Pop','Population'),('Shuffled','Shuffled')]:
        try:
            panels,files = publications(RUNS/run)
            if not panels:
                raise ValueError('Waiting for the first evaluation.')
            if name=='Echo':
                ranked = ranking(panels)
            else:
                ranked = population_ranking([p for p in panels if p.get('rows')])
        except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError):
            if name=='Echo':
                raise
            continue
        prefix = '' if name=='Echo' else name.lower()+'-'
        best = ranked[0] if ranked else panels[-1]['checkpoint']
        title = 'Echo Prime' if name=='Echo' and best==PRIME else name
        items[prefix+'best'] = (title+' · Best',files[best])
        latest = 'Pop' if name=='Pop' else prefix+'latest'
        items[latest] = (name+' · Latest',files[panels[-1]['checkpoint']])
        if len(panels)>1:
            items[prefix+'previous'] = (name+' · Previous',files[panels[-2]['checkpoint']])
        ranks = {k:i for i,k in enumerate(ranked[:TOP if name=='Echo' else POP_TOP],1)}
        for p in sorted(reversed(panels),key=lambda p:ranks.get(p['checkpoint'],len(ranks)+1)):
            k = p['checkpoint']
            title = 'Echo Prime' if name=='Echo' and k==PRIME else name
            rank = f"{ranks[k]}. " if k in ranks else ""
            items[f'{name.lower()}-{k}'] = (f"{title} · {rank}{p['matches']/1e6:g}M",files[k])
    for name,(run,k,_) in RIVALS.items():
        folder = RUNS/run
        path = folder/f'model-{k:04}.npz'
        if path.is_file():
            items[name] = (name+' · Benchmark',path)
        # Only the frozen Drift benchmark uses the settings above throughout Play.
        if name!='Drift' and (folder/'evals.jsonl').is_file():
            for p in reversed(reports(folder)):
                j = p['checkpoint']
                path = folder/f'model-{j:04}.npz'
                if j!=k and p['matches'] and path.is_file():
                    count = p['matches']
                    size = f'{count/1e6:.2f}M' if count>=1e6 else f'{count/1000:.0f}k'
                    items[f'{name.lower()}-{j}'] = (f'{name} · {size}',path)
    return items


def play_options():
    for key,(label,path) in catalog().items():
        number = int(path.stem.split('-')[-1])
        short = label.partition(' · ')[2]
        if label.startswith('Echo Prime') and key!='best':
            short = 'Prime'
        yield key,label,bot_family(key),f'{short} · #{number}'


def published():
    return {key:path for key,(_,path) in catalog().items()}
