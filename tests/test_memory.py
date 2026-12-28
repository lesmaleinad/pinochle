import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


def cards(pairs):
    return [6*(round(4*float(s))-1)+round(6*float(r))-1
            for s,r in pairs.reshape(-1,2) if s]


@unittest.skipUnless(importlib.util.find_spec('cupy'), 'CuPy required')
class MatchMemory(unittest.TestCase):
    def test_every_seat_against_cpu_replay(self):
        from gpu import Network
        from match_gpu import Matches
        a=Matches(16,64)
        a.unguided=a.unguided_opponent=True
        w=Network(64,42,32).frozen()
        w[8].fill(.0002)
        _,_,logs=a.play_games(w,44,mode=3,other=w,capture=True)
        bank=a.history[:8].get()
        for side,game in enumerate(logs):
            for turn,hand in enumerate(game['hands'][:-1]):
                frames=hand['frames']
                lead=frames[13]
                plays=frames[13:]
                for seat in range(4):
                    h=bank[4*side+seat,turn]
                    self.assertEqual(h[4:8].argmax(),(hand['dealer']-seat)%4)
                    self.assertEqual(h[8:12].argmax(),(lead['bidder']-seat)%4)
                    self.assertEqual(h[12:16].argmax(),lead['trump'])
                    for f in frames[:4]:
                        bid=0 if f['action']==28 else 250+(f['action']-29)*25
                        self.assertAlmostEqual(float(h[(f['seat']-seat)%4])*1000,bid,delta=.5)
                    view=next(p for p in plays if p['seat']==seat)
                    self.assertEqual(cards(h[32:40]),sorted(view['sent']))
                    self.assertEqual(cards(h[40:48]),sorted(view['received']))
                    for j in range(4):
                        player=(seat+j)%4
                        seq=[p['action'] for p in plays if p['seat']==player]
                        self.assertEqual(cards(h[48+24*j:72+24*j]),seq)
                        np.testing.assert_array_equal(h[160+24*j:184+24*j],
                            np.bincount(lead['shown'][player],minlength=24))
                    np.testing.assert_array_equal(h[144:156]*4,
                        [(f['seat']-seat)%4+1 for f in plays[::4]])

    def test_no_future_or_previous_game_and_full_horizon(self):
        from gpu import Network, cp
        from match_gpu import Matches
        a=Matches(4,64,4)
        w=Network(32,42,16).frozen()
        a.setup_memory(w,None)
        a.history.fill(cp.nan)
        a.history[11,:,0:256]=cp.arange(1,64,dtype='e')[:,None]
        a.memory_keys[:3]=cp.asarray([0,11*64+2,11*64+63],dtype='i')
        rows=a.prior_hands(cp.arange(3,dtype='i')).get().reshape(3,63,256)
        self.assertFalse(rows[0].any() or rows[1,2:].any())
        np.testing.assert_allclose(rows[1,:2,0],[2,1]/np.sqrt(2),rtol=1e-5)
        np.testing.assert_allclose(rows[2,:,0],np.arange(63,0,-1)/np.sqrt(63),rtol=1e-5)
        w[8].fill(0)
        w[8][-1,0]=1
        a.project(cp.asarray([2],dtype='i'),63,[w[8],None])
        self.assertAlmostEqual(float(a.context[3,0]),1/np.sqrt(63),places=3)
        a.project(cp.asarray([2],dtype='i'),0,[w[8],None])
        self.assertFalse(a.context[:4].any())

    def test_compaction_graph_and_training(self):
        from gpu import Network, blas, cp
        from match_gpu import Matches
        if not (blas/'cublas64_12.dll').is_file():
            self.skipTest('Windows CUDA graph runner')
        m=Network(64,31,32)
        a=Matches(256,64,4)
        a.unguided=True
        a.enable_graphs()
        a.train_games(m,12,4e-5,0,1024,0,.012,0,1)
        self.assertTrue(cp.isfinite(m.weights[8]).all() and m.weights[8].any())
        w=m.frozen()
        fast=a.play_games(w,88)[0].get()
        keys=a.memory_keys[:a.used].get()
        np.testing.assert_array_equal(keys//256,a.origins[:a.used].get())
        np.testing.assert_array_equal((keys//64)%2,a.actions[:a.used,16].get())
        np.testing.assert_array_equal(keys%64,64-a.states[:a.used,767].get()*64)
        dealer=(keys//256+keys%64)%4
        relative=a.states[:a.used,560:564].argmax(axis=1).get()
        np.testing.assert_array_equal((keys//64)%4,(dealer-relative)%4)
        plain=Matches(256,64,4)
        plain.unguided=True
        slow=plain.play_games(w,88)[0].get()
        np.testing.assert_array_equal(fast,slow)
        np.testing.assert_array_equal(keys,plain.memory_keys[:plain.used].get())

    def test_sparse_history_and_optimizer(self):
        from gpu import Network, cp
        from match_gpu import Matches
        a=Matches(8,64,4)
        net=Network(32,42,16)
        a.setup_memory(net.frozen(),None)
        a.history.fill(0.75)
        a.split_history=16
        turns=[0,1,16,17,31,32,33,47,62,63]
        a.memory_keys[:10]=cp.asarray([i*64+t for i,t in enumerate(turns)],dtype='i')
        for order in ([0,1,2],[8,9],[2,5,0,1,7,3,9,6,8,4]):
            indices=cp.asarray(order,dtype='i')
            for i,(prefix,rows,older) in enumerate(a.history_batches(indices,3)):
                ref=a.prior_hands(indices[3*i:3*i+3])
                actual=cp.zeros_like(ref)
                actual[:,:prefix.shape[1]]=prefix
                if older is not None:
                    actual[rows,prefix.shape[1]:]=older
                np.testing.assert_array_equal(actual.get(),ref.get())
        # Same fixed self-play stream, shuffle, minibatches and nonzero memory.
        a.unguided=True
        a.split_history=2
        b=Matches(8,64,4)
        b.unguided=True
        other=Network(32,42,16)
        for arena,m in ((a,net),(b,other)):
            m.weights[8].fill(.0001)
            arena.train_games(m,75,.00004,0,64,0,.012,0,1)
        self.assertEqual(net.t,other.t)
        np.testing.assert_array_equal(a.actions[:a.used].get(),b.actions[:b.used].get())
        self.assertTrue(net.m[8][512:].any())
        for x,y in zip(net.m,other.m):
            np.testing.assert_allclose(x.get(),y.get(),atol=1e-6,rtol=1e-3)

    def test_fast_graph_retains_forced_actions(self):
        from gpu import Network, blas
        from match_gpu import Matches,graph_rows
        if not (blas/'cublas64_12.dll').is_file():
            self.skipTest('Windows CUDA graph runner')
        self.assertEqual(graph_rows(4129,8000,512),4608)
        self.assertEqual(graph_rows(7977,8000,512),8000)
        self.assertEqual(graph_rows(1,8000,512),128)
        # Sample every move so the last trick cannot escape the comparison.
        w=Network(64,42,32).frozen()
        w[8].fill(.0002)
        a,b=Matches(128,3,61),Matches(128,3,61)
        a.unguided=b.unguided=True
        a.enable_graphs()
        b.enable_memory_graphs()
        expected=a.play_games(w,271)[0].get()
        np.testing.assert_array_equal(expected,b.play_games(w,271)[0].get())
        for key in ('states','origins','memory_keys'):
            np.testing.assert_array_equal(getattr(a,key)[:a.used].get(),getattr(b,key)[:b.used].get())
        x,y=a.actions[:a.used].get(),b.actions[:b.used].get()
        np.testing.assert_allclose(x[:,32:36].copy().view('f'),y[:,32:36].copy().view('f'),atol=2e-7)
        x[:,32:36]=y[:,32:36]=0
        np.testing.assert_array_equal(x,y)
        b.profile=True
        m=Network(64,42,32)
        hands,_,stats=b.train_games(m,272,.00004,0,2048,0,.012,0,1)
        profile=stats['profile']
        self.assertEqual(profile['updates'],m.t)
        self.assertAlmostEqual(profile['row_utilization'],hands/(hands+profile['padded_rows']),places=5)
        self.assertGreater(profile['games_per_second'],0)

    def test_historical_opponents(self):
        from gpu import Network, blas
        from match_gpu import Matches
        if not (blas/'cublas64_12.dll').is_file():
            self.skipTest('Windows CUDA graph runner')
        arena=Matches(128,16,61)
        arena.unguided=True
        arena.enable_memory_graphs()
        net=Network(64,42,32)
        net.weights[8].fill(.0002)
        w=net.frozen()
        expected=arena.play_games(w,271)[0].get()
        actions=arena.actions[:arena.used].get()
        np.testing.assert_array_equal(expected,arena.play_games(w,271,other=w,prior=0)[0].get())
        np.testing.assert_array_equal(actions,arena.actions[:arena.used].get())
        rival=Network(64,21,32).frozen()
        rival[8].fill(-.0003)
        before=[p.get() for p in rival]
        original=arena.update
        def checked(model,order,*args,**kw):
            records=arena.actions[:arena.used].get().copy().view('i')
            teams=records[:,4]
            expected=(arena.origins[:arena.used].get()>>2)&1
            np.testing.assert_array_equal(np.sort(order.get()), np.flatnonzero(teams==expected))
            self.assertTrue((records[:,6]==-1).all())
            return original(model,order,*args,**kw)
        with patch.object(arena,'update',checked):
            _,_,stats=arena.train_games(net,271,.0000072,0,4096,0,.0042,0,1,rival=rival)
        self.assertLess(stats['learner_samples'],arena.used)
        self.assertTrue(net.t>0)
        self.assertFalse(np.array_equal(actions,arena.actions[:arena.used].get()))
        for p,old in zip(rival,before):
            np.testing.assert_array_equal(p.get(),old)
        # Switching back to the first graph must restore pure self-play.
        np.testing.assert_array_equal(expected,arena.play_games(w,271)[0].get())

    def test_native_matches_keep_training_samples(self):
        from gpu import Network, blas, cp
        from match_gpu import Matches
        if not (blas/'cublas64_12.dll').is_file():
            self.skipTest('Windows CUDA graph runner')
        # Odd active counts, all 61 decisions, live rows disappearing mid-match.
        net=Network(64,42,32)
        net.weights[8].fill(.0002)
        net.weights[7][:]=cp.arange(len(net.weights[7]),dtype='f')*.001
        w=net.frozen()
        def run(native):
            arena=Matches(130,16,61)
            arena.unguided=True
            arena.enable_memory_graphs()
            arena.native=arena.compact=native
            arena.states.fill(cp.nan)
            arena.actions.fill(255)
            arena.origins.fill(-1)
            arena.setup_memory(w,None)
            arena.memory_keys.fill(-1)
            result=arena.play_games(w,271,count=129)[0].get()
            self.assertEqual(arena.native_round,native)
            self.assertLess(result[:,2].min(),16)
            return [result]+[getattr(arena,k)[:arena.used].get()
                             for k in ('states','actions','origins','memory_keys')]
        for ref,actual in zip(run(False),run(True)):
            np.testing.assert_array_equal(actual,ref)

    def test_panel_and_resume_snapshot(self):
        import gpu_train as g
        from tools.report_gpu import verify_benchmarks
        root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(g,'RUNS',root))
        plan=dict(tables=8,mini=32,match_cap=4,compact_eval=True,groups=2,final_groups=4,
                  seed=31,eval_seed=17,batches=2,every=1)
        g.main(dict(plan,variants=[dict(name='Wild',width=32,unguided=True)]))
        solo=dict(plan,seed=97,variants=[dict(name='Echo',width=32,memory=16,unguided=True)],
                  rules_bot=False,previous=True,benchmarks=[dict(run='Wild',checkpoint=2,label='Wild')])
        self.assertTrue(g.frozen_benchmarks(solo)[0][3])
        g.main(solo)
        folder=root/'Echo'
        # No history parameters have changed at checkpoint zero. Reversing
        # seats must give the unmasked team exactly half the match points.
        from tools.memory_test import compare
        null=compare(folder,0,4)
        self.assertEqual((null['share'],null['ci95']),(.5,0))
        for line in (folder/'evals.jsonl').read_text().splitlines():
            p=json.loads(line)
            verify_benchmarks(folder,solo['benchmarks'],p,rules_bot=False,previous=True)
            self.assertTrue(all(r['decisions']==0 for r in p['rows']))
        m=g.Network(32,6,16)
        with np.load(folder/'model-0001.npz') as f, np.load(folder/'resume-1.npz') as r:
            m.load(folder/'model-0001.npz')
            for i,w in enumerate(m.frozen()):
                self.assertEqual(f[f'arr_{i}'].dtype,np.float16)
                self.assertEqual(r[f'arr_{i}'].dtype,np.float32)
                np.testing.assert_array_equal(w.get(),r[f'arr_{i}'].astype('e'))
        m.load(folder/'resume-0.npz',resume=True)
        self.assertTrue(m.m[8].any())
        with self.assertRaises(ValueError):
            g.Network(32,6).load(folder/'model-0002.npz')
