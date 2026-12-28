"""Pinochle rooms. Only a seat's owner gets its cards."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import re
import secrets
from threading import Lock
from time import time

from echo_player import archive, bot_family, load, published, PRIME
from game import winner
from house import Match
from room_store import RoomStore, MAX_IDLE

SEATS = ('North', 'East', 'South', 'West')
ALPHABET = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789'


def require(ok, message='That action is unavailable.'):
    if not ok:
        raise ValueError(message)


def player_name(body):
    name = body.get('name')
    require(isinstance(name, str) and re.fullmatch(r"[\w .'-]{1,16}", name.strip())
            and any(c.isalnum() for c in name), 'Enter a name of 1–16 characters.')
    return name.strip()


class Room:
    def __init__(self, code, host, body, now):
        self.code, self.host, self.touched = code, host, now
        self.revision = 0
        self.private = body['op'] != 'create'
        self.owners = [None]*4
        self.names = ['']*4
        if body['op'] != 'watch':
            self.owners[2] = host
            self.names[2] = player_name(body)
        self.default = body.get('model', 'best')
        require(isinstance(self.default,str))
        if not self.private:
            require(self.default in published(), 'That checkpoint is unavailable.')
        self.overrides = ['']*4
        self.game = None
        self.ready = set()
        self.speed = 1
        self.paused = False

    def start(self, now, store=None):
        paths = published()
        models = [key or self.default for key in self.overrides]
        require(all(k in paths for k in models), 'That checkpoint is unavailable.')
        bots = {}
        for key in set(models):
            name = bot_family(key)
            path = store.pin(paths[key],name) if store else paths[key]
            bots[key] = load(path,name)
        self.begin(now, [bots[k] for k in models], secrets.randbits(64), secrets.randbelow(4))

    def begin(self, now, bots, seed, dealer):
        self.bots = bots
        self.seed, self.dealer = seed, dealer
        self.game = Match(seed, dealer)
        self.game_id, self.started = secrets.token_hex(16), now
        self.moves, self.results = [], []
        self.history = []
        self.score_path = [(0, 0)]
        self.contexts = {}
        self.hint = None
        self.phase = 'Auction'
        self.hand = self.game.hand
        self.ready = set()
        self.round_id = self.revision
        self.undo_since = self.revision
        self.last = []
        self.due = now + 1
        self.paused = False

    def snapshot(self):
        data = {key: getattr(self, key) for key in (
            'code','host','revision','private','owners','names','default','overrides','speed','paused')}
        if self.game:
            data.update(seed=self.seed, dealer=self.dealer, game_id=self.game_id, started=self.started,
                        bot_names=[bot.name for bot in self.bots],
                        moves=self.moves, phase=self.phase, ready=sorted(self.ready), round_id=self.round_id,
                        checkpoints=[bot.checkpoint for bot in self.bots], rules=self.game.rules,
                        result_names=self.result_names if self.game.done else None)
        return data

    @classmethod
    def restore(cls, data, touched, store, *, bots=None):
        room = cls(data['code'], data['host'], {'op':'watch'}, touched)
        for key in ('revision','private','owners','names','default','overrides','speed'):
            setattr(room, key, data[key])
        if 'moves' in data:
            now = time()
            if bots is None:
                names = data.get('bot_names',['Echo']*4)
                bots = [load(store.model(k,name),name) for k,name in zip(data['checkpoints'],names,strict=True)]
            room.begin(now, bots, data['seed'], data['dealer'])
            require(room.game.rules == data['rules'], 'Room rules changed.')
            room.game_id, room.started = data['game_id'], data['started']
            room.round_id = data['round_id']
            # Replay actual decisions, never ask the current model to reconstruct them.
            for hand, phase, seat, checkpoint, name, choices in data['moves']:
                while room.phase in ('Meld','Trick','Result') and not room.game.done:
                    room.advance(now)
                require((room.game.count+1,room.phase,room.hand.seat) == (hand,phase,seat))
                room.act(choices, now)
                room.moves[-1] = (hand, phase, seat, checkpoint, name, choices)
            while room.phase != data['phase']:
                require(room.phase in ('Meld','Trick','Result'))
                room.advance(now)
            require(room.phase == data['phase'])
            room.ready = set(data['ready'])
            room.result_names = data['result_names']
            room.due = now + 1/room.speed
        room.paused = data['paused']
        return room

    def undo_index(self):
        if self.game and self.private and self.owners[2] == self.host and self.host:
            for i in range(len(self.moves)-1, -1, -1):
                if self.moves[i][3] is None:  # Human choice, including an entire exchange.
                    return i
        return None

    def undo(self, who, rev, now):
        index = self.undo_index()
        require(who == self.host and index is not None)
        # An in-flight poll may have played a bot card since the click. Accept
        # that race, but never rewind a different human decision or undo twice.
        require(type(rev) is int and self.undo_since <= rev <= self.revision,
                'Table updated. Check the current turn.')
        # Rebuild only the accepted prefix, including prior hands and bot memory.
        # A new gate prevents a delayed Continue from skipping a repeated reveal.
        data = self.snapshot()
        data.update(moves=self.moves[:index], phase=self.moves[index][1], ready=[],
                    revision=self.revision+1, round_id=self.revision+1, result_names=None)
        return self.restore(data, now, None, bots=self.bots)

    def echo_choice(self, game):
        s = game.hand.seat
        if s not in self.contexts:
            self.contexts[s] = self.bots[s].project(self.history, s)
        return self.bots[s].choose(game, self.contexts[s])

    def suggest(self):
        if self.hint is None:
            if self.phase in ('Send', 'Return'):
                # Echo chooses the packet one card at a time, observing its prior picks.
                preview = deepcopy(self.game)
                cards = []
                for _ in range(4):
                    cards.append(self.echo_choice(preview))
                    preview.step(cards[-1])
                self.hint = cards
            else:
                self.hint = [self.echo_choice(self.game)]
        return self.hint.copy()

    def act(self, choices, now):
        h = self.hand
        s = h.seat
        exchange = h.phase in ('Send','Return')
        if choices is not None:
            require(isinstance(choices, list) and all(type(c) is int for c in choices))
            if exchange:
                require(len(choices) == 4 and Counter(choices) <= Counter(h.hands[s]),
                        'Choose four cards from your hand.')
            else:
                require(len(choices) == 1 and choices[0] in h.legal(), 'Choose a legal move.')
        self.hint = None
        before = self.game.scores.copy()
        actions = []
        self.moves.append((self.game.count+1,h.phase,s,
                           self.bots[s].checkpoint if choices is None else None,self.names[s] or self.bots[s].name,actions))
        for j in range(4 if exchange else 1):
            a = choices[j] if choices is not None else self.echo_choice(self.game)
            actions.append(a)
            complete = h.phase == 'Play' and len(h.trick) == 3
            if complete:
                self.last = h.trick + [(s, a)]
            self.game.step(a)
        self.phase = 'Trick' if complete else 'Meld' if exchange and h.phase == 'Play' else h.phase
        if h.phase == 'Done':
            self.score_path.append(tuple(self.game.scores))
            self.results.append((self.game.count,h.dealer,h.bidder,h.bid,h.trump,
                                 *h.points,*h.melds,*h.tricks,*h.scores,*self.game.scores))
            if self.game.done:
                self.result_names = self.names.copy()
            self.history.append(archive(h, before))
            self.contexts.clear()
        self.ready.clear()
        self.due = now + (2.1 if complete else 3.6 if self.phase == 'Meld' else 1.1 if exchange else .85)/self.speed

    def advance(self, now):
        if self.phase == 'Trick':
            self.phase = 'Result' if self.hand.phase == 'Done' else 'Play'
        elif self.phase == 'Result':
            self.hand = self.game.hand
            self.phase = 'Auction'
            self.last = []
        elif self.phase == 'Meld':
            self.phase = 'Play'
        else:
            self.act(None, now)
            return
        self.ready.clear()
        self.due = now + (3.2 if self.phase == 'Result' else .55)/self.speed

    def automatic(self):
        if self.phase in ('Meld','Result'):
            return not any(self.owners) and not self.game.done
        return self.phase == 'Trick' or not self.owners[self.hand.seat]

    def update(self, who, body, now, store=None):
        op, s = body['op'], body.get('seat')
        host = self.host == who
        if op == 'sync':
            if self.game and self.automatic() and not self.paused and now >= self.due:
                self.advance(now)
                self.revision += 1
            return
        if op == 'leave':
            for i, owner in enumerate(self.owners):
                if owner == who:
                    self.owners[i], self.names[i] = None, ''
            if host:
                self.host = next((o for o in self.owners if o), None)
            self.ready.discard(who)
            if (self.game and not self.game.done and self.phase in ('Meld','Result')
                    and all(not o or o in self.ready for o in self.owners)):
                self.advance(now)
            self.revision += 1
            return
        # Several devices can acknowledge the same reveal concurrently.
        same_gate = (op == 'ready' and self.game and self.phase in ('Meld','Result')
                     and body.get('gate') == [self.game.count, self.phase, self.round_id])
        require(same_gate or body.get('rev') == self.revision, 'Table updated. Check the current turn.')
        if op in ('claim','release','rename','replace') or (op == 'model' and s is not None):
            require(type(s) is int and 0 <= s < 4)
        if not self.game:
            if op == 'claim':
                require(not self.owners[s], 'Seat taken.')
                self.names[s] = player_name(body)
                self.owners[s] = who
            elif op == 'release':
                require(host or self.owners[s] == who)
                self.owners[s], self.names[s] = None, ''
            elif op == 'rename':
                require(self.owners[s] == who)
                self.names[s] = player_name(body)
            elif op == 'model' and host:
                key = body.get('model')
                require(isinstance(key,str) and ((s is not None and key == '') or key in published()),
                        'That checkpoint is unavailable.')
                if s is None:
                    self.default = key
                else:
                    self.overrides[s] = key
            elif op == 'start' and host:
                self.start(now, store)
            else:
                raise ValueError('Only the host can start the match.')
        elif op == 'move':
            require(self.phase in ('Auction','Trump','Send','Return','Play')
                    and self.owners[self.hand.seat] == who, 'Wait for your turn.')
            require(body.get('cards') is not None)
            self.act(body['cards'], now)
            self.undo_since = self.revision + 1
        elif op == 'ready':
            require(self.phase in ('Meld','Result') and who in self.owners and not self.game.done)
            self.ready.add(who)
            if all(not owner or owner in self.ready for owner in self.owners):
                self.advance(now)
        elif op == 'replace' and host:
            require(self.owners[s] and self.owners[s] != who and not self.game.done)
            self.owners[s], self.names[s] = None, ''
            if self.phase in ('Meld','Result') and all(not o or o in self.ready for o in self.owners):
                self.advance(now)
        elif op == 'lobby' and host and self.game.done and self.phase == 'Result':
            self.game = None
            self.bots = []
        elif op == 'pause' and host:
            self.paused = not self.paused
        elif op == 'speed' and host:
            speed = body.get('speed')
            require(type(speed) is int and speed in (1,2,4))
            self.speed = speed
        elif op == 'step' and host and self.automatic():
            self.advance(now)
        elif op == 'skip' and host and self.private:
            # Stop for meld and results even if the user asks for a fast turn.
            while self.phase not in ('Meld','Result') and self.automatic():
                self.advance(now)
        else:
            raise ValueError('That action is unavailable.')
        self.revision += 1

    def view(self, who):
        mine = [s for s in range(4) if self.owners[s] == who]
        state = dict(code=self.code, rev=self.revision, host=who == self.host,
                     mine=mine, names=self.names.copy(), private=self.private,
                     default=self.default, overrides=self.overrides.copy())
        if not self.game:
            return dict(state, phase='Lobby')
        if self.private and mine:
            state['canUndo'] = self.undo_index() is not None
        m, h = self.game, self.hand
        ended = self.phase == 'Result' and m.done
        if ended:
            state['scorePath'] = self.score_path.copy()
            state['resultNames'] = self.result_names.copy()
        if self.phase in ('Meld','Result'):
            state['gate'] = [m.count, self.phase, self.round_id]
        showing = self.phase in ('Trick','Meld','Result')
        active = None if showing else h.seat
        # On a shared screen only send the current human's private view.
        seat = mine[0] if len(mine) == 1 else active if active in mine else None
        done_hand = h.phase == 'Done'
        state.update(phase=self.phase, seat=seat, active=active,
                     botNames=['Echo Prime' if bot.name=='Echo' and bot.checkpoint==PRIME else bot.name
                               for bot in self.bots],
                     checkpoints=[bot.checkpoint for bot in self.bots],
                     paused=self.paused, speed=self.speed, automatic=self.automatic(),
                     ready=who in self.ready, ended=ended, winner=m.winner if ended else None,
                     handNo=m.count+int(not done_hand), dealer=h.dealer,
                     scores=m.scores.copy(), delta=h.scores if self.phase == 'Result' else None,
                     bid=h.bid, bidder=h.bidder, trump=h.trump,
                     auction=h.history[:4], points=h.points.copy(), tricks=h.tricks.copy(),
                     melds=h.melds, shown=h.shown, trick=self.last if self.phase == 'Trick' else h.trick.copy(),
                     last=self.last, trickWinner=winner(self.last,h.trump)[0] if self.last else None)
        if seat is not None:
            state.update(hand=h.hands[seat].copy(), sent=sorted(h.sent[seat]),
                         received=sorted(h.sent[seat ^ 2]), legal=h.legal() if seat == active else [])
            if len(state['legal']) > 1:
                state['suggestion'] = self.suggest()
        return state


class Rooms:
    def __init__(self, folder=None):
        self.instance = secrets.token_hex(8)
        self.lock = Lock()
        self.store = RoomStore(folder) if folder else None
        self.rooms = self.store.restore(Room.restore) if self.store else {}

    def remove(self, code):
        if self.store:
            self.store.remove(code)
        del self.rooms[code]

    def request(self, body):
        who, op = body.get('key'), body.get('op')
        require(isinstance(who, str) and re.fullmatch('[a-f0-9]{48}', who), 'Invalid device key.')
        require(isinstance(op, str))
        if self.store:
            who = sha256(who.encode()).hexdigest()
        with self.lock:
            now = time()
            for key, r in list(self.rooms.items()):
                if now-r.touched > MAX_IDLE:
                    self.remove(key)
            unavailable = self.store.unavailable if self.store else {}
            for key, touched in list(unavailable.items()):
                if now-touched > MAX_IDLE:
                    self.store.remove(key)
            if op in ('solo','watch','create'):
                require(len(self.rooms)+len(unavailable) < 64, 'All rooms are busy.')
                code = ''.join(secrets.choice(ALPHABET) for _ in range(6))
                while code in self.rooms or code in unavailable:
                    code = ''.join(secrets.choice(ALPHABET) for _ in range(6))
                room = Room(code, who, body, now)
                if room.private:
                    room.start(now, self.store)
                if self.store:
                    self.store.save(room, now)
                self.rooms[code] = room
            else:
                code = body.get('code')
                require(isinstance(code, str) and code not in unavailable, 'Room unavailable. Try again later.')
                require(isinstance(code, str) and code in self.rooms, 'Room closed or not found.')
                room = self.rooms[code]
                require(not room.private or who == room.host, 'Room closed or not found.')
                if op == 'close' and who == room.host:
                    self.remove(code)
                    return dict(closed=True)
                if op == 'undo':
                    restored = room.undo(who, body.get('rev'), now)
                    if self.store:
                        self.store.save(restored, now, reopen=room.game.done)
                    self.rooms[code] = restored
                    return restored.view(who)
                revision = room.revision
                room.update(who, body, now, self.store)
                try:
                    if op == 'leave' and not room.host:
                        self.remove(code)
                        return dict(closed=True)
                    if self.store and (room.revision != revision or now-room.saved >= 30):
                        self.store.save(room, now)
                except Exception:
                    if self.store:
                        self.rooms[code] = self.store.rollback(room)
                    raise
                room.touched = now
                if op == 'leave':
                    return dict(closed=True)
                if op == 'sync' and body.get('rev') == room.revision:
                    return dict(unchanged=True)
            return room.view(who)
