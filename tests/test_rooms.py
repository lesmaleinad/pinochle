import importlib.util
import json
from pathlib import Path
import tempfile
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

import rooms
from echo_player import observation, archive, catalog, Echo
from house import Match


class Bot:
    name = 'Echo'
    checkpoint = 1

    def project(self, history, seat):
        return 0

    def choose(self, match, context):
        return match.hand.legal()[0]


class Catalog(unittest.TestCase):
    def test_best_available_published_checkpoint(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch('echo_player.RUNS',root))
        folder = root/'Echo'
        folder.mkdir()
        cfg = dict(rules=Match(1).rules,observation='relative-match-768-plus-63x256-v1',
                   spec=dict(unguided=True),plan=dict(match_cap=64))
        (folder/'config.json').write_text(json.dumps(cfg))
        with (folder/'evals.jsonl').open('w') as f:
            for k,wins in [(0,0),(261,0),(262,100),(263,57),(264,57),(265,53),(266,51)]:
                row = dict(name='Vs Echo 500M',wins=wins,matches=100)
                print(json.dumps(dict(checkpoint=k,matches=k*2_000_000,rows=[row])),file=f)
                if k!=262:
                    (folder/f'model-{k:04d}.npz').touch()
            f.write('{"checkpoint":267')
            (folder/'model-0267.npz').touch()
        items = catalog()
        for key,k in [('best',264),('latest',266),('previous',265)]:
            self.assertEqual(items[key][1],items[f'echo-{k}'][1])
        self.assertTrue({'echo-0','echo-262','echo-267'}.isdisjoint(items))
        pop = root/'Population'
        pop.mkdir()
        (pop/'config.json').write_text(json.dumps(cfg))
        self.assertNotIn('Pop', catalog())
        with (pop/'evals.jsonl').open('w') as f:
            for k in (20,21,22):
                print(json.dumps(dict(checkpoint=k,matches=k*5_000_000)),file=f)
            f.write('{"checkpoint":23')
        for k in (20,21,23):
            (pop/f'model-{k:04d}.npz').touch()
        (pop/'config.json').write_text(json.dumps(dict(cfg,name='Shuffled')))
        self.assertNotIn('Pop', catalog())
        (pop/'config.json').write_text(json.dumps(dict(cfg,name='Population')))
        self.assertEqual(catalog()['Pop'],('Pop · Latest',pop/'model-0021.npz'))
        self.assertEqual(catalog()['best'],items['best'])
        from tools.retain_echo import POP_TESTS
        from echo_player import play_options
        with (pop/'evals.jsonl').open('w') as f:
            for k in (20,21):
                rows = [dict(name='Vs '+v,wins=100-k,matches=100) for v in POP_TESTS]
                rows.append(dict(name='Vs Pure',wins=100 if k==21 else 0,matches=100))
                print(json.dumps(dict(checkpoint=k,matches=k*5_000_000,rows=rows)),file=f)
        items = catalog()
        self.assertEqual(items['pop-best'][1],items['pop-20'][1])
        self.assertEqual(items['pop-previous'][1],items['pop-20'][1])
        self.assertEqual(items['Pop'][1],items['pop-21'][1])
        self.assertNotIn('pop-23',items)
        pop_choices = [(k,short) for k,_,family,short in play_options() if family=='Pop']
        self.assertEqual(pop_choices[0],('pop-best','Best · #20'))
        self.assertIn(('Pop','Latest · #21'),pop_choices)


class RoomPlay(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(rooms, 'published', return_value={'best':1,'latest':1,'previous':0}))
        self.enterContext(patch.object(rooms, 'load', return_value=Bot()))
        self.service = rooms.Rooms()
        self.host = 'a'*48
        self.guest = 'b'*48
        self.g = self.service.request(dict(key=self.host, op='create', name='Player'))

    def send(self, op, who=None, **kw):
        self.g = self.service.request(dict(key=who or self.host, op=op, code=self.g['code'],
                                           rev=self.g['rev'], **kw))
        return self.g

    def test_bot_selection(self):
        self.assertEqual(self.g['default'],'best')
        with self.assertRaises(ValueError):
            self.send('model',self.guest,model='latest')
        for invalid in ('../runs',None,[], 'echo-99999'):
            with self.assertRaises(ValueError):
                self.send('model',model=invalid)
        self.send('model',model='previous',seat=0)
        self.send('start')
        self.assertCountEqual([c.args for c in rooms.load.call_args_list],[(0,'Echo'),(1,'Echo')])
        with self.assertRaises(ValueError):
            self.send('model',model='latest')

    def test_room_boundaries(self):
        self.send('claim', self.guest, seat=0, name='Other')
        with self.assertRaises(ValueError):
            self.send('start', self.guest)
        with self.assertRaises(ValueError):
            self.send('release', self.guest, seat=2)
        with self.assertRaises(ValueError):
            self.send('claim', seat=-1, name='Bad')
        r = self.send('start')
        with self.assertRaises(ValueError):
            self.send('move', 'c'*48, cards=[29])
        room = self.service.rooms[r['code']]
        for who in (self.host,self.guest):
            v = room.view(who)
            self.assertEqual(v['hand'], room.hand.hands[v['mine'][0]])
            self.assertNotIn(self.guest,str(v))
        with self.assertRaises(ValueError):
            self.service.request(dict(key=self.host, op='pause', code=r['code'],rev=r['rev']-1))
        self.send('close')
        self.assertFalse(self.service.rooms)

    def test_following_hearts_after_a_spade_trump(self):
        r = self.send('start')
        room = self.service.rooms[r['code']]
        h = room.hand
        room.phase = h.phase = 'Play'
        h.trump, h.seat, h.bidder = 3, 2, 0
        h.trick = [(0,13),(1,18)]
        h.hands[2] = [12,17]
        self.assertEqual(room.view(self.host)['legal'], [17])
        self.assertNotIn('suggestion',room.view(self.host))
        with self.assertRaisesRegex(ValueError, 'legal move'):
            self.send('move', cards=[12])
        self.send('move', cards=[17])
        self.assertEqual(h.trick[2], (2,17))

    def test_hint_matches_bot_without_playing_the_turn(self):
        self.send('claim', self.guest, seat=0, name='Partner')
        self.send('claim', self.guest, seat=1, name='Third')
        self.send('claim', seat=3, name='Fourth')
        self.send('start')
        room = self.service.rooms[self.g['code']]
        phases = set()
        while room.game.count < 2:
            if room.phase in ('Meld','Result','Trick'):
                self.assertNotIn('suggestion',room.view(self.host))
                room.advance(0)
                continue
            s = room.hand.seat
            who = room.owners[s]
            other = self.guest if who == self.host else self.host
            self.assertNotIn('suggestion',room.view(other))
            self.assertNotIn('suggestion',room.view('c'*48))
            before = deepcopy(vars(room.hand))
            view = room.view(who)
            self.assertEqual(before,vars(room.hand))
            self.assertEqual(view,room.view(who))
            if len(view['legal']) == 1:
                self.assertNotIn('suggestion',view)
                room.act(None,0)
                continue
            phases.add(room.phase)
            actual = deepcopy(room.game)
            for a in view['suggestion']:
                actual.step(a)
            room.act(None,0)
            self.assertEqual(vars(actual.hand),vars(room.game.hand))
            self.assertEqual(actual.scores,room.game.scores)
        self.assertEqual(phases,{'Auction','Trump','Send','Return','Play'})

    def test_human_match(self):
        self.send('claim', self.guest, seat=0, name='Other')
        self.send('claim', self.guest, seat=1, name='Third')
        self.send('claim', seat=3, name='Fourth')
        self.send('start')
        room = self.service.rooms[self.g['code']]
        melds = tricks = results = 0
        path = [(0,0)]
        for _ in range(5000):
            view = room.view('c'*48)
            if not view['ended']:
                self.assertNotIn('scorePath',view)
            for k in ['hand','legal','received','sent']:
                self.assertNotIn(k, view)
            if self.g['phase'] in ('Meld','Result'):
                if self.g['phase'] == 'Meld':
                    melds += 1
                    self.assertEqual(view['shown'], room.hand.shown)
                    self.assertEqual(view['melds'], room.hand.melds)
                    self.assertFalse(view['trick'])
                else:
                    results += 1
                    path.append(tuple(view['scores']))
                    if self.g['ended']:
                        self.assertEqual(view['scorePath'],path)
                        self.assertEqual(self.g['scorePath'],path)
                        reload=self.service.request(dict(op='sync',key=self.guest,code=view['code']))
                        self.assertEqual(reload['scorePath'],path)
                        break
                # Two phones can press Continue from the same table revision.
                ack = dict(op='ready', code=view['code'], rev=view['rev'], gate=view['gate'])
                self.send('ready', gate=view['gate'])
                self.assertTrue(self.g['ready'])
                with self.assertRaises(ValueError):
                    self.service.request(dict(ack, key=self.guest, gate=[-1,'Meld',0]))
                self.g = self.service.request(dict(ack, key=self.guest))
            elif self.g['phase'] == 'Trick':
                tricks += 1
                self.assertEqual(len(view['trick']),4)
                self.send('step')
            else:
                seat = room.hand.seat
                who = room.owners[seat]
                v = room.view(who)
                self.assertEqual(v['seat'],seat)
                self.assertNotIn('hand',room.view(self.host if who == self.guest else self.guest))
                if v['phase'] in ('Send','Return'):
                    with self.assertRaises(ValueError):
                        self.send('move',who,cards=[v['hand'][0]]*4)
                    self.assertEqual(room.hand.hands[seat],v['hand'])
                    cards = v['hand'][:4]
                else:
                    cards = [v['legal'][0]]
                self.send('move',who,cards=cards)
        self.assertTrue(self.g['ended'])
        self.assertEqual(melds,results)
        self.assertEqual(tricks,results*12)
        self.assertEqual(len(room.history),results)
        self.assertEqual(self.send('lobby')['phase'],'Lobby')
        self.send('start')
        self.assertEqual(room.score_path,[(0,0)])

    def test_solo_and_watch(self):
        solo = self.service.request(dict(key=self.host, op='solo', name='Me'))
        self.g = solo
        with self.assertRaises(ValueError):
            self.send('sync', self.guest)
        self.g = self.service.request(dict(key=self.host,op='watch'))
        self.send('pause')
        self.send('skip')
        self.assertEqual(self.g['phase'],'Meld')
        self.send('step')
        self.assertEqual(self.g['phase'],'Play')
        self.send('skip')
        self.assertEqual(self.g['phase'],'Result')

    def test_solo_undo_replays_only_the_kept_decisions(self):
        with patch('rooms.secrets.randbelow',return_value=3), patch('rooms.secrets.randbits',return_value=42):
            self.g = self.service.request(dict(key=self.host,op='solo',name='Me'))
        self.send('pause')
        self.send('speed',speed=4)
        self.send('skip')
        self.assertFalse(self.g['canUndo'])
        decisions = []
        while self.g['handNo'] <= 2:
            v = self.g
            if v['phase'] in ('Meld','Result'):
                self.send('ready',gate=v['gate'])
            elif v['automatic']:
                self.send('skip')
            else:
                decisions.append(deepcopy(v))
                if v['phase']=='Auction':
                    # Pass to North on hand one; win the bid on hand two.
                    cards = [28 if v['handNo']==1 else 35]
                else:
                    cards = v['hand'][:4] if v['phase'] in ('Send','Return') else v['legal'][:1]
                self.send('move',cards=cards)
        self.assertEqual({v['phase'] for v in decisions},{'Auction','Trump','Send','Return','Play'})
        with self.assertRaises(ValueError):
            self.send('undo', self.guest)
        stale = self.g['rev']
        for expected in reversed(decisions):
            rev = self.g['rev']
            actual = self.send('undo')
            self.assertEqual(actual,dict(expected,rev=rev+1))
            room = self.service.rooms[actual['code']]
            self.assertEqual(len(room.history),actual['handNo']-1)
            self.assertEqual(len(room.score_path),actual['handNo'])
            if rev == stale:
                with self.assertRaises(ValueError):
                    self.service.request(dict(op='undo',key=self.host,code=actual['code'],rev=stale))
        with self.assertRaises(ValueError):
            self.send('undo')
        self.send('move',cards=[35])
        self.assertEqual(self.g['bid'],400)

    def test_undo_during_bot_poll_targets_one_human_decision(self):
        with patch('rooms.secrets.randbelow',return_value=1):
            self.g = self.service.request(dict(key=self.host,op='solo',name='Me'))
        start = self.g
        self.send('move',cards=[35])
        click = dict(op='undo',key=self.host,code=self.g['code'],rev=self.g['rev'])
        self.service.rooms[self.g['code']].due = 0
        advanced = self.send('sync')
        self.assertEqual(len(advanced['auction']),2)
        self.g = self.service.request(click)
        self.assertEqual(self.g,dict(start,rev=advanced['rev']+1))
        self.send('move',cards=[36])
        with self.assertRaises(ValueError):
            self.service.request(click)

    def test_shared_and_watch_cannot_undo(self):
        self.send('start')
        while self.g['automatic']:
            self.send('step')
        self.send('move',cards=self.g['legal'][:1])
        self.assertNotIn('canUndo',self.g)
        with self.assertRaises(ValueError):
            self.send('undo')
        self.g = self.service.request(dict(key=self.host,op='watch'))
        self.send('skip')
        self.assertNotIn('canUndo',self.g)
        with self.assertRaises(ValueError):
            self.send('undo')

    def test_host_leaves_during_meld(self):
        self.send('claim', self.guest, seat=0, name='Other')
        self.send('start')
        room = self.service.rooms[self.g['code']]
        while room.phase != 'Meld':
            owner = room.owners[room.hand.seat]
            if owner:
                choices = room.hand.hands[room.hand.seat][:4] if room.phase in ('Send','Return') else room.hand.legal()[:1]
                self.send('move', owner, cards=choices)
            else:
                self.send('step')
        self.send('ready', self.guest)
        self.send('leave')
        self.assertTrue(room.view(self.guest)['host'])
        self.assertIsNone(room.owners[2])
        self.assertEqual(room.phase,'Play')


@unittest.skipUnless(importlib.util.find_spec('cupy'), 'CuPy required')
class EchoInputs(unittest.TestCase):
    def test_guided_play_matches_cuda(self):
        from gpu import Network, cp
        from match_gpu import Matches
        arena = Matches(8,64,4)
        arena.guided = True
        model = Network(32,2)
        path = Path(self.enterContext(tempfile.TemporaryDirectory()))/'model-0015.npz'
        model.save(path,evaluation=True)
        weights = model.frozen()
        for name in ('Guide','Drift'):
            bot = Echo(path,name)
            arena.play(weights,49,mode=3,other=weights,prior=bot.prior,audit=True,
                       match=(cp.arange(8,dtype='i'),cp.zeros((8,2),'i'),0,64))
            x, moves, decks = arena.xs[:61].get(),arena.moves.get(),arena.decks.get()
            for i in range(8):
                m = Match(1,i//2)
                m.hand.hands = [sorted(map(int,decks[i,s::4])) for s in range(4)]
                for j in range(61):
                    np.testing.assert_array_equal(observation(m,True),x[j,i])
                    self.assertEqual(bot.choose(m,0),moves[i,j],(name,i,j))
                    m.hand.step(int(moves[i,j]))

    def test_gpu_inputs_and_archive(self):
        from gpu import Network, cp
        from match_gpu import Matches
        a = Matches(8,64,4)
        a.unguided = True
        w = Network(32,2,16).frozen()
        a.setup_memory(w,None)
        a.context.fill(0)
        scores = cp.tile(cp.array([1500,-500],dtype='i'),(8,1))
        a.play(w,49,audit=True,match=(cp.arange(8,dtype='i'),scores,0,64))
        a.archive((8,),(128,),(a.tables,a.hand_rows,np.int32(8)))
        bank = a.hand_rows[:32].get().astype('e').reshape(8,4,256)
        x, moves, decks = a.xs[:61].get(), a.moves.get(), a.decks.get()
        for i in range(8):
            m = Match(1,i%4)
            h = m.hand
            h.hands = [sorted(map(int,decks[i,s::4])) for s in range(4)]
            m.scores = [1500,-500]
            for j in range(61):
                np.testing.assert_array_equal(observation(m), x[j,i],err_msg=f'{i} {j}')
                h.step(int(moves[i,j]))
            np.testing.assert_array_equal(bank[i],archive(h,m.scores))
