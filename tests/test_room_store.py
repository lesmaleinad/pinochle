import json
import sqlite3
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import rooms
import serve
from tests.test_rooms import Bot


class SeatSwaps(unittest.TestCase):
    def test_paired_outcomes(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            games = np.zeros((12,9), 'i')
            games[:,8] = [0,1, 0,0, 0,0, 1,1, 1,0, -1,1]
            np.savez(folder/'paired-0000.npz', Wild=games)
            row = dict(name="Wild", matches=12, wins=6, cutoffs=1)
            report = dict(checkpoint=0, rows=[row])
            serve.attach_pairs(folder, [report])
            self.assertEqual(row.pop('pairs'), dict(both=1,first=2,second=1,neither=1,excluded=1))
            row['wins'] = 5
            serve.attach_pairs(folder, [report])
            self.assertNotIn('pairs',row)


class PersistentRooms(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.folder = root / 'play'
        self.source = root / 'model-0001.npz'
        self.source.write_bytes(b'weight placeholder')
        self.enterContext(patch.object(rooms, 'published', return_value={'best':self.source,'latest':self.source}))
        def load(path,name):
            self.assertEqual(path.read_bytes(), b'pop weights' if name=='Pop' else b'weight placeholder')
            bot = Bot()
            bot.name = name
            return bot
        self.enterContext(patch.object(rooms, 'load', side_effect=load))
        self.host, self.guest = 'a'*48, 'b'*48
        self.service = rooms.Rooms(self.folder)
        self.addCleanup(lambda: self.service.store.db.close())
        self.state = self.service.request(dict(op='create', key=self.host, name='Sam'))

    def send(self, op, who=None, **fields):
        self.state = self.service.request(dict(op=op, key=who or self.host,
                                               code=self.state['code'], rev=None if op=='sync' else self.state['rev'], **fields))
        return self.state

    def restart(self, who=None):
        before = self.state
        self.service.store.db.close()
        self.service = rooms.Rooms(self.folder)
        self.state = self.service.request(dict(op='sync',key=who or self.host,code=before['code']))
        self.assertEqual(json.dumps(before,sort_keys=True),json.dumps(self.state,sort_keys=True))

    def test_pop_and_echo_same_checkpoint_remain_distinct(self):
        other = self.source.parent/'Population'/'model-0001.npz'
        other.parent.mkdir()
        other.write_bytes(b'pop weights')
        rooms.published.return_value['pop-1'] = other
        self.send('model',model='pop-1',seat=0)
        self.send('start')
        self.assertEqual(self.state['botNames'],['Pop','Echo','Echo','Echo'])
        self.assertEqual(self.service.store.model(1,'Pop').read_bytes(),other.read_bytes())
        self.assertEqual(self.service.store.model(1,'Echo').read_bytes(),self.source.read_bytes())
        other.unlink()
        self.restart()
        self.send('close')
        self.assertFalse(self.service.store.model(1,'Pop').exists())

    def test_restart_through_match_and_archive(self):
        self.send('claim',self.guest,seat=0,name='Lee')
        self.restart(self.guest)
        self.send('start')
        self.send('pause')
        self.source.unlink()
        seen = set()
        for _ in range(5000):
            v = self.state
            phase = v['phase']
            if v['ended']:
                self.restart()
                break
            if phase in ('Meld','Result'):
                self.send('ready',gate=v['gate'])
                if phase not in seen:
                    self.restart()
                self.send('ready',self.guest,gate=v['gate'])
                self.send('sync')
            else:
                if phase not in seen or (phase=='Auction' and v['handNo']==2):
                    self.restart()
                if v['automatic']:
                    self.send('step')
                else:
                    who = self.host if v['active']==2 else self.guest
                    view = self.send('sync',who)
                    packet = phase in ('Send','Return')
                    self.send('move',who,cards=view['hand'][:4] if packet else view['legal'][:1])
                    self.send('sync')
            seen.add(phase)
        self.assertTrue(self.state['ended'])
        self.assertTrue({'Auction','Trump','Send','Return','Meld','Play','Trick','Result'} <= seen)
        db = self.service.store.db
        n = self.state['handNo']
        self.assertEqual(db.execute('SELECT north,south,hand_count FROM games').fetchall(), [('Lee','Sam',n)])
        self.assertEqual(db.execute('SELECT COUNT(*) FROM hands').fetchone(),(n,))
        self.assertEqual(db.execute('SELECT COUNT(*) FROM moves').fetchone(),(61*n,))
        self.assertGreater(db.execute('SELECT COUNT(*) FROM moves WHERE echo_checkpoint IS NULL').fetchone()[0],0)
        self.assertNotIn(self.host,db.execute('SELECT snapshot FROM rooms').fetchone()[0])
        self.assertEqual(db.execute('PRAGMA foreign_key_check').fetchall(),[])
        self.send('lobby')
        self.assertFalse((self.folder/self.source.name).exists())
        self.restart()
        self.send('close')
        db=self.service.store.db
        self.assertEqual(db.execute('SELECT COUNT(*) FROM rooms').fetchone(),(0,))
        self.assertEqual(db.execute('SELECT COUNT(*) FROM games').fetchone(),(1,))

    def test_mixed_pins_survive_rotation_and_restart(self):
        self.assertEqual(self.state['default'],'best')
        sources = {'best':self.source}
        for name in ('Guide','Drift','Wild'):
            path = self.folder.parent/name/self.source.name
            path.parent.mkdir()
            path.write_bytes(self.source.read_bytes())
            sources[name] = path
        with patch.object(rooms,'published',return_value=sources):
            for seat,name in ((0,'Guide'),(1,'Drift'),(3,'Wild')):
                self.send('model',seat=seat,model=name)
            self.send('start')
        self.assertEqual(self.state['botNames'],['Guide','Drift','Echo','Wild'])
        self.send('pause')
        pins = list(self.folder.glob('model-*.npz'))
        self.assertEqual(len(pins),4)
        for path in sources.values():
            path.unlink()
        self.restart()
        self.send('close')
        self.assertFalse(any(path.exists() for path in pins))

    def test_solo_expiry_and_private_access(self):
        self.state=self.service.request(dict(op='solo',key=self.host,name='Pat'))
        self.send('pause')
        self.restart()
        with self.assertRaises(ValueError):
            self.send('sync',self.guest)
        db=self.service.store.db
        with db:
            db.execute('UPDATE rooms SET touched=0')
        db.close()
        self.service=rooms.Rooms(self.folder)
        self.assertFalse(self.service.rooms)
        self.assertFalse((self.folder/self.source.name).exists())

    def test_reopen_solo_finish_and_persist_undo(self):
        self.state = self.service.request(dict(op='solo',key=self.host,name='Pat'))
        self.send('pause')
        def finish():
            while not self.state['ended']:
                v = self.state
                if v['automatic']:
                    self.send('skip')
                elif v['phase'] in ('Meld','Result'):
                    self.send('ready',gate=v['gate'])
                else:
                    cards = v['hand'][:4] if v['phase'] in ('Send','Return') else v['legal'][-1:]
                    self.send('move',cards=cards)
            return self.state['scorePath']
        scores = finish()
        self.restart()
        db = self.service.store.db
        game_id = db.execute('SELECT game_id FROM games').fetchone()[0]
        # A failed archive write must leave the finished room intact.
        db.execute("CREATE TEMP TRIGGER fail BEFORE DELETE ON games BEGIN SELECT RAISE(ABORT,'busy'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            self.send('undo')
        db.execute('DROP TRIGGER fail')
        self.assertTrue(self.send('sync')['ended'])
        self.assertEqual(db.execute('SELECT COUNT(*) FROM moves').fetchone()[0],61*(len(scores)-1))
        self.send('undo')
        self.assertFalse(self.state['ended'])
        self.assertEqual(self.state['phase'],'Play')
        for table in ('games','hands','moves'):
            self.assertEqual(db.execute(f'SELECT COUNT(*) FROM {table}').fetchone()[0],0)
        self.restart()
        self.assertEqual(finish(),scores)
        db = self.service.store.db
        self.assertEqual(db.execute('SELECT game_id FROM games').fetchall(),[(game_id,)])
        self.assertEqual(db.execute('SELECT COUNT(*) FROM moves').fetchone()[0],61*(len(scores)-1))
        self.assertFalse(db.execute('PRAGMA foreign_key_check').fetchall())

    def test_missing_pin_isolated(self):
        broken = self.service.request(dict(op='watch',key=self.host))
        (self.folder/self.source.name).unlink()
        self.restart()
        self.assertIn(broken['code'],self.service.store.unavailable)
        self.assertEqual(self.state['phase'],'Lobby')
        self.assertEqual(self.service.store.db.execute('SELECT COUNT(*) FROM rooms').fetchone(),(2,))

    def test_database_busy(self):
        db=self.service.store.db
        db.execute('PRAGMA busy_timeout=10')
        writer=sqlite3.connect(self.folder/'play.sqlite3')
        self.addCleanup(writer.close)
        before=self.state
        with writer:
            writer.execute('BEGIN EXCLUSIVE')
            for op in ['rename','leave']:
                with self.assertRaises(sqlite3.OperationalError):
                    self.send(op,seat=2,name='Change')
                self.assertEqual(self.send('sync'),before)

    def test_fourth_bids(self):
        self.send('claim', seat=0, name='A')
        self.send('claim', seat=1, name='B')
        self.send('claim', seat=3, name='C')
        self.send('start')
        self.send('pause')
        for a in (32,28,28,34):
            self.send('move',cards=[a])
        self.restart()
        from room_store import RoomStore
        game=self.service.rooms[self.state['code']]
        self.assertEqual(list(RoomStore.move_rows(game))[-1][-2:],(375,350))
