"""Local Play state and queryable, completed Pinochle games."""
import json
from pathlib import Path
import shutil
import sqlite3
import re
import sys
from time import time

MAX_IDLE = 6*3600

SCHEMA = """
CREATE TABLE IF NOT EXISTS rooms (
    code TEXT PRIMARY KEY, touched REAL NOT NULL, snapshot TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS games (
    game_id TEXT PRIMARY KEY, started REAL, finished REAL, rules TEXT, mode TEXT,
    north TEXT, east TEXT, south TEXT, west TEXT, winner INTEGER,
    reason TEXT, hand_count INTEGER, ns_score INTEGER, ew_score INTEGER
);
CREATE TABLE IF NOT EXISTS hands (
    game_id TEXT REFERENCES games, hand_no INTEGER, dealer INTEGER, bidder INTEGER,
    bid INTEGER, trump INTEGER, ns_points INTEGER, ew_points INTEGER,
    north_meld INTEGER, east_meld INTEGER, south_meld INTEGER, west_meld INTEGER,
    ns_tricks INTEGER, ew_tricks INTEGER, ns_delta INTEGER, ew_delta INTEGER,
    ns_score INTEGER, ew_score INTEGER, PRIMARY KEY (game_id, hand_no)
);
CREATE TABLE IF NOT EXISTS moves (
    game_id TEXT, hand_no INTEGER, move_no INTEGER, phase TEXT, seat INTEGER,
    player TEXT, echo_checkpoint INTEGER, action INTEGER, bid INTEGER, minimum INTEGER,
    PRIMARY KEY (game_id, hand_no, move_no),
    FOREIGN KEY (game_id, hand_no) REFERENCES hands
);
CREATE VIEW IF NOT EXISTS fourth_bids AS
    SELECT m.game_id, m.hand_no, m.seat, m.player, m.echo_checkpoint,
           m.minimum, m.bid, m.bid > m.minimum AS jumped,
           CASE WHEN m.seat % 2 = 0 THEN h.ns_delta ELSE h.ew_delta END >= m.bid AS made
    FROM moves m JOIN hands h USING (game_id, hand_no)
    WHERE m.phase = 'Auction' AND m.move_no = 4 AND m.bid IS NOT NULL;
"""


class RoomStore:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        # Both listeners and all request threads share the Rooms lock.
        self.db = sqlite3.connect(self.folder / "play.sqlite3", check_same_thread=False)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)
        self.unavailable = {}

    def model(self, k, name='Echo'):
        if name not in ('Echo','Pop','Shuffled','Wild','Guide','Drift'):
            raise ValueError('Unknown bot.')
        prefix = '' if name=='Echo' else name+'-'
        return self.folder / f"model-{prefix}{k:04d}.npz"

    def pin(self, path, name='Echo'):
        # Rotation can unlink the published name while a game is still active.
        link = self.model(int(path.stem.split('-')[-1]),name)
        if not link.exists():
            try:
                link.hardlink_to(path)
            except OSError:
                tmp = link.with_suffix(".tmp")
                shutil.copyfile(path, tmp)
                tmp.replace(link)
        return link

    def release_unused(self):
        rows = self.db.execute("SELECT snapshot FROM rooms")
        try:
            keep = set()
            for (data,) in rows:
                snapshot = json.loads(data)
                keys = snapshot.get('checkpoints', [])
                names = snapshot.get('bot_names',['Echo']*len(keys))
                keep.update(self.model(k,name) for k,name in zip(keys,names,strict=True))
        except (ValueError, AttributeError, TypeError):
            return  # An unreadable snapshot may still need its weights.
        for path in self.folder.glob("model-*.npz"):
            if path not in keep and re.fullmatch(r'model-(?:(?:Guide|Drift|Wild|Pop|Shuffled)-)?\d+',path.stem):
                try:
                    path.unlink(missing_ok=True)
                except PermissionError:
                    pass  # A subsequent cleanup can release it.

    def remove(self, code):
        with self.db:
            self.db.execute("DELETE FROM rooms WHERE code=?", (code,))
        self.unavailable.pop(code, None)
        self.release_unused()

    def read(self, code, restore):
        touched, data = self.db.execute("SELECT touched,snapshot FROM rooms WHERE code=?", (code,)).fetchone()
        room = restore(json.loads(data), touched, self)
        room.saved, room.committed = touched, data
        return room

    def rollback(self, room):
        old = room.restore(json.loads(room.committed), room.saved, self)
        old.saved, old.committed = room.saved, room.committed
        return old

    def restore(self, restore):
        with self.db:
            self.db.execute("DELETE FROM rooms WHERE touched < ?", (time()-MAX_IDLE,))
        self.release_unused()
        rooms = {}
        for code, touched in self.db.execute("SELECT code,touched FROM rooms"):
            try:
                rooms[code] = self.read(code, restore)
            except Exception as exc:
                # Keep an incompatible room recoverable without taking other tables offline.
                self.unavailable[code] = touched
                print(f"Play room unavailable on restore ({type(exc).__name__})", file=sys.stderr)
        return rooms

    def save(self, room, now, *, reopen=False):
        data = json.dumps(room.snapshot(), separators=(',', ':'))
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO rooms VALUES (?,?,?)",
                            (room.code, now, data))
            if reopen:
                # Undo of a finishing trick retracts just this solo result. The
                # corrected line will archive under the same ID when it ends.
                for table in ('moves','hands','games'):
                    self.db.execute(f"DELETE FROM {table} WHERE game_id=?", (room.game_id,))
            if room.game and room.game.done:
                self.archive(room, now)
        room.saved, room.committed = now, data
        if room.game is None:
            self.release_unused()

    def archive(self, room, now):
        from house import FLOOR
        game = room.game
        mode = 'room' if not room.private else 'solo' if any(room.result_names) else 'watch'
        reason = 'timeout' if game.winner is None else 'floor' if min(game.scores)<=FLOOR else 'target'
        names = [name or bot.name for name,bot in zip(room.result_names,room.bots)]
        inserted = self.db.execute("INSERT OR IGNORE INTO games VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                   (room.game_id,room.started,now,game.rules,mode,*names,game.winner,
                                    reason,game.count,*game.scores))
        if not inserted.rowcount:
            return
        self.db.executemany("INSERT INTO hands VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            ((room.game_id,*hand) for hand in room.results))
        self.db.executemany("INSERT INTO moves VALUES (?,?,?,?,?,?,?,?,?,?)", self.move_rows(room))

    @staticmethod
    def move_rows(room):
        hand = 0
        for number, phase, seat, checkpoint, name, choices in room.moves:
            if number != hand:
                hand, index, minimum = number, 0, 250
            for action in choices:
                index += 1
                auction = phase == 'Auction'
                bid = 250 + 25*(action-29) if auction and action>28 else None
                yield (room.game_id,hand,index,phase,seat,name,checkpoint,action,
                       bid,minimum if auction and minimum<=1000 else None)
                if bid is not None:
                    minimum = bid+25
