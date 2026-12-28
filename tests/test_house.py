import importlib.util
import unittest

import numpy as np

from game import PASS, score
from house import Hand, Match, describe, LEGACY_RULES, HIGH_TRUMP_RULES, ANY_TRUMP_RULES, RULES


class Rules(unittest.TestCase):
    def test_one_round(self):
        h = Hand(3, 3)
        self.assertEqual(h.legal(), list(range(29, 60)))
        for a, bid in [(29, 250), (30, 275), (33, 350)]:
            self.assertIn(a, h.legal())
            h.step(a)
            self.assertEqual(h.bid, bid)
            self.assertNotIn(a, h.legal())
        h.step(PASS)
        self.assertEqual((h.phase, h.bidder, h.seat), ('Trump', 2, 2))
        self.assertEqual(h.legal(), [24, 25, 26, 27])
        self.assertEqual(describe(59), '1000')

    def test_cap_and_return(self):
        h = Hand(9, 0)
        h.step(59)
        for _ in range(3):
            self.assertEqual(h.legal(), [PASS])
            h.step(PASS)
        h.step(26)
        before = [a[:] for a in h.hands]
        packet = h.hands[3][:4]
        for c in packet * 2:
            h.step(c)
        self.assertEqual(h.hands, before)
        self.assertEqual((h.phase, h.seat, h.bid), ('Play', 1, 1000))

    def test_beating(self):
        h = Hand(5, 2)
        h.phase, h.trump = 'Play', 3
        h.trick = [(0, 12), (1, 19)]
        h.hands[h.seat] = [12, 13, 21, 23]
        self.assertEqual(h.legal(), [13])  # beat the nine even under trump
        h.hands[h.seat] = [18, 21, 23]
        self.assertEqual(h.legal(), [21, 23])  # either winning overtrump
        h.trick = [(0, 12), (1, 23)]
        h.hands[h.seat] = [18, 21]
        self.assertEqual(h.legal(), [18, 21])
        h.hands[h.seat] = [18, 21, 22]
        h.trick = [(0, 19)]
        self.assertEqual(h.legal(), [21, 22])  # trump led, normal follow rule

    def test_head_led_suit_under_trump(self):
        for rules in (LEGACY_RULES, HIGH_TRUMP_RULES, ANY_TRUMP_RULES, RULES):
            m = Match(0, rules=rules)
            for h in (m.hand, m.deal(2)):
                h.phase, h.trump, h.seat = 'Play', 3, 3
                h.trick = [(0,13), (1,15), (2,18)]
                h.hands[3] = [12,14,15,23]
                self.assertEqual(h.legal(), [12,14,15])
                h.hands[3] += [16,17]
                self.assertEqual(h.legal(), [16,17] if rules == RULES else [12,14,15,16,17])
                h.trick = [(0,13), (1,18), (2,15)]
                self.assertEqual(h.legal(), [16,17] if rules == RULES else [12,14,15,16,17])
                h.step(17)
                self.assertEqual(h.seat, 1)  # the trump still wins

    def test_south_can_save_the_ten(self):
        for m, highest in ((Match(0),False), (Match(0,rules=ANY_TRUMP_RULES),False),
                           (Match(0,rules=HIGH_TRUMP_RULES),True),
                           (Match(0,rules=LEGACY_RULES),True)):
            for h in (m.hand, m.deal(1)):
                h.phase, h.trump, h.seat = 'Play', 2, 2
                h.hands[2] = [1,13,14,14,15,15,16]
                for north, legal in [(6,[13,14,15,16]), (12,[13,14,15,16]),
                                     (14,[15,16]), (15,[16]), (17,[13,14,15,16])]:
                    h.trick = [(3,23),(0,north),(1,22)]
                    self.assertEqual(h.legal(), [16] if highest and north != 17 else legal)

    def test_zero_point_trick(self):
        self.assertEqual(Hand.counters, (0, 0, 5, 5, 10, 10))
        self.assertEqual(sum(Hand.counters)*8 + Hand.last, 250)
        self.assertEqual(score([250,0], [11,1], [20,40,60,80], 0, 325), [330,120])
        self.assertEqual(score([250,0], [12,0], [20,40,60,80], 0, 350), [-350,0])

    def test_bid_to_go_out(self):
        m = Match(0, 3, limit=3)
        def finish(bidder, earned):
            h = m.hand
            h.bidder, h.bid, h.scores, h.phase = bidder, 250, earned, 'Done'
            m.settle()
        m.scores = [1950, -1745]
        finish(1, [400, -250])
        self.assertEqual(m.scores, [2350, -1995])
        self.assertFalse(m.done)
        self.assertEqual(m.hand.seat, 1)
        finish(0, [-250, 300])
        self.assertEqual(m.scores[0], 2100)
        self.assertFalse(m.done)
        m.scores[1] = 1750
        finish(3, [100, 250])
        self.assertEqual(m.winner, 1)
        self.assertEqual(m.rewards(), [-1,1])

    def test_floor_awards_defenders_the_match(self):
        for owner,start,count in [(0,-1750,0),(1,-1900,63),(0,-1750,63)]:
            m = Match(4)
            m.count = count
            m.scores[owner] = start
            h = m.hand
            h.bidder, h.bid, h.scores, h.phase = owner+2, 250, [100,100], 'Done'
            h.scores[owner] = -250
            m.settle()
            self.assertEqual(m.scores[owner], -2000)
            self.assertEqual(m.scores[1-owner], 100)
            self.assertEqual(m.winner, 1-owner)
            self.assertEqual(m.rewards()[1-owner], 1)
            self.assertEqual(m.rewards()[owner], -1)
            self.assertIs(m.hand, h)
        m = Match(4,rules=LEGACY_RULES)
        m.scores = [-1750,0]
        m.hand.bidder, m.hand.bid, m.hand.scores, m.hand.phase = 0,250,[-250,100],'Done'
        m.settle()
        self.assertFalse(m.done)

    def test_timeout(self):
        m = Match(45, limit=1)
        m.hand.bidder, m.hand.bid, m.hand.scores, m.hand.phase = 0, 250, [-250,330], 'Done'
        m.settle()
        self.assertIsNone(m.winner)
        self.assertEqual(m.rewards(), [-.1,.1])
        self.assertEqual(m.rewards(1), [-1,.1])


@unittest.skipUnless(importlib.util.find_spec('cupy'), 'optional CuPy installation required')
class Device(unittest.TestCase):
    def test_head_led_suit_masks(self):
        from gpu import cp, ROOT
        from match_gpu import Matches
        source = (ROOT/'gpu_game.cu').read_text()+"""
        extern "C" __global__ void check(int flags,U* masks){
            int i=blockIdx.x*blockDim.x+threadIdx.x;
            if(i>=4*6*6*64) return;
            Table t={};
            int base=(i/(6*6*64))*6;
            t.phase=PLAY; t.cap=64; t.unguided=flags;
            t.lead=base/6; t.suit=(t.lead+1)%4;
            t.pos=3; t.high=12; t.cards[0]=base+i/64%6;
            t.cards[1]=6*t.suit; t.cards[2]=base+i/(6*64)%6;
            for(int k=0;k<6;k++) t.hand[0][base+k]=(i>>k)&1;
            t.hand[0][6*t.suit+5]=1;
            prepare(t); masks[i]=t.legal;
        }"""
        kernel=cp.RawModule(code=source,options=('--std=c++17',)).get_function('check')
        masks=cp.empty(4*6*6*64,'Q')
        for rules in (ANY_TRUMP_RULES, RULES):
            arena=Matches(2,64,rules=rules)
            h=Match(0,rules=rules).hand
            h.seat,h.phase=0,'Play'
            for raw in (0,3):
                kernel((masks.size//128,),(128,),(arena.deal_flags(raw),masks))
                for i,mask in enumerate(masks.get()):
                    base=i//(6*6*64)*6
                    h.trump=(base//6+1)%4
                    h.trick=[(1,base+i//64%6),(2,h.trump*6),(3,base+i//384%6)]
                    h.hands[0]=[base+k for k in range(6) if i>>k&1]+[h.trump*6+5]
                    self.assertEqual(int(mask),sum(1<<c for c in h.legal()))

    def test_floor_compacted_tables(self):
        from gpu import cp
        from match_gpu import settle, rewards
        ids=cp.array([1,4,6,9],dtype='i')
        scores=cp.zeros((10,2),dtype='i')
        scores[ids]=cp.array([[0,-1750],[-1950,0],[0,-1745],[1750,0]])
        info=cp.zeros((4,16),dtype='i')
        info[:,:2]=cp.array([[30,-250],[-250,30],[30,-250],[250,30]])
        info[:,6]=cp.array([1,1,0,0])
        info[:,14]=250
        results=cp.zeros((10,9),dtype='i')
        remaining=settle(info,ids,scores,results)
        np.testing.assert_array_equal(remaining.get(),[False,False,True,False])
        np.testing.assert_array_equal(results[ids,8].get(),[0,1,-1,0])
        np.testing.assert_array_equal(rewards(results[ids][:2],1).get(),[[1,-1],[-1,1]])

    def test_guidance_schedule(self):
        from gpu_train import guidance
        fixed=dict(prior=3.1,bid_anchor=.55)
        fading=dict(fixed,prior_fade=.6,bid_anchor_fade=.3)
        self.assertEqual(guidance(fixed,1),(3.1,.55))
        self.assertEqual(guidance(fading,0),(3.1,.55))
        self.assertEqual(guidance(fading,.3),(1.55,0))
        self.assertEqual(guidance(fading,.6),(0,0))
        self.assertEqual(guidance(fading,1),(0,0))
        self.assertEqual(guidance(dict(prior=0),0),(0,0))

    def test_graph_tracks_changing_guidance(self):
        from gpu import Network, blas
        from match_gpu import Matches
        if not (blas/'cublas64_12.dll').is_file():
            self.skipTest('Windows CUDA graph runner')
        w = Network(128,7).frozen()
        fast = Matches(128,1,4)
        reference = Matches(128,1,4)
        fast.guided = reference.guided = True
        fast.enable_graphs()
        for bonus in (3.1,2.94,0.0,3.1):
            a=fast.play_games(w, 32, prior=bonus)[0].get()
            b=reference.play_games(w, 32, prior=bonus)[0].get()
            np.testing.assert_array_equal(a,b)
            np.testing.assert_array_equal(fast.actions[:fast.used].get(),reference.actions[:reference.used].get())
        self.assertEqual(len(fast.graphs),1)

    def test_capture_recovery(self):
        from gpu import Network, blas
        from match_gpu import Matches
        if not (blas/'cublas64_12.dll').is_file():
            self.skipTest('Windows CUDA graph runner')
        arena = Matches(32,1,4)
        arena.enable_graphs()
        original = arena.matmul
        def fail_during_capture(*args):
            if arena.capture_stream.is_capturing():
                raise RuntimeError('injected capture failure')
            original(*args)
        arena.matmul = fail_during_capture
        weights = Network(128,7).frozen()
        with self.assertRaisesRegex(RuntimeError,'injected capture failure'):
            arena.play_games(weights,18)
        self.assertFalse(arena.capture_stream.is_capturing())
        self.assertFalse(arena.graphs)
        arena.matmul = original
        arena.play_games(weights,18)
        self.assertEqual(arena.used,128)

    def test_captured_self_play(self):
        from gpu import Network, blas
        from match_gpu import Matches
        if not (blas/'cublas64_12.dll').is_file():
            self.skipTest('Windows CUDA graph runner')
        normal = Matches(512, 24, 4)
        fast = Matches(512, 24, 4)
        fast.enable_graphs()
        fast.guided = normal.guided = True
        for width, seed, count in [(128,519,512),(128,932,243),(256,121,257)]:
            w = Network(width,seed).frozen()
            expected = normal.play_games(w, seed, mask=2, prior=3.1, count=count)[0]
            actual = fast.play_games(w, seed, mask=2, prior=3.1, count=count)[0]
            np.testing.assert_array_equal(expected.get(),actual.get())
            self.assertEqual(normal.used,fast.used)
            for field in ('origins','states','actions'):
                a = getattr(normal,field)[:normal.used].get()
                b = getattr(fast,field)[:fast.used].get()
                if field == 'actions':
                    # FP16 GEMM can round differently for different batch shapes.
                    np.testing.assert_allclose(a[:,32:36].copy().view('f'),
                                               b[:,32:36].copy().view('f'),atol=1e-4)
                    a[:,32:36] = b[:,32:36] = 0
                np.testing.assert_array_equal(a,b)

    def test_training_rewards(self):
        from gpu import cp
        from match_gpu import rewards
        data = cp.zeros((5,9),'i')
        data[:,8] = cp.array([0,1,-1,-1,-1])
        data[:,0] = cp.array([-500,2150,0,250,-200])
        np.testing.assert_allclose(rewards(data,1).get(),
                                   [[1,-1],[-1,1],[0,0],[.1,-1],[-1,.1]])
        np.testing.assert_allclose(rewards(data).get(),
                                   [[1,-1],[-1,1],[0,0],[.1,-.1],[-.1,.1]])

    def test_limit_forces_pass_even_with_eight_aces(self):
        from gpu import Network
        from match_gpu import Matches
        w = Network(128,42).frozen()
        w[-1][28:60] = -100
        w[-1][59] = 100
        a = Matches(2,1)
        a.play_games(w,1108192,mode=1,prior=3.4)
        self.assertEqual(a.moves[1,:4].get().tolist(), [59,28,28,28])
        self.assertEqual(int(a.info[1,4]),0)

    def test_guided_bids_and_exchange_controls(self):
        from gpu import Arena, Network, cp
        from game import meld
        n = 128
        arena = Arena(n, train=False)
        w = Network(128, 42).frozen()
        state = (cp.arange(n, dtype='i'), cp.zeros((n, 2), 'i'), 0, 64)
        arena.guided = True
        # With an overwhelming bonus the action is the guide's choice.
        arena.play(w, 392, mode=3, other=w, prior=100., match=state)
        actions, decks = arena.moves.get(), arena.decks.get()
        for i, deck in enumerate(decks):
            owner, code = None, 28
            for j in range(4):
                seat = (i//2+1+j)%4
                hand = list(map(int, deck[seat::4]))
                strength = max(meld(hand, tr)[0]+sum(c//6==tr for c in hand)
                               for tr in range(4))+sum(c%6==5 for c in hand)
                raise_bid = not j or (owner != seat^2 and strength >= 11+5*(code-29))
                self.assertEqual(actions[i,j], code+1 if raise_bid else 28)
                if raise_bid:
                    owner, code = seat, code+1
        for mode in (11, 15, 19, 23):
            info = arena.play(w, 392, mode=mode, prior=3.1, match=state).get()
            np.testing.assert_array_equal(info[:,14], 325)
            np.testing.assert_array_equal(decks, arena.decks.get())
            if mode == 15:
                for row in arena.moves.get():
                    self.assertEqual(sorted(row[5:9]), sorted(row[9:13]))

    def test_all_actions(self):
        from gpu import Network, cp
        from match_gpu import Matches
        n = 128
        a = Matches(n, 48, 4)
        w = Network(128, 55).frozen()
        ids = cp.arange(n, dtype='i')
        scores = cp.tile(cp.array([2100,-500], dtype='i'), (n,1))
        info = a.play(w, 839, prior=2.1, audit=True, match=(ids, scores, 2, 48)).get()
        decks, moves = a.decks.get(), a.moves.get()
        states = a.xs[:61].get()
        legal = a.records[:61,:,:8].get().copy().view(np.uint64).reshape(61,n)
        for i in range(n):
            h = Hand(4, (i+2)%4)
            h.hands = [sorted(map(int,decks[i,s::4])) for s in range(4)]
            for j in range(61):
                self.assertEqual(int(legal[j,i]), sum(1<<x for x in h.legal()))
                self.assertAlmostEqual(float(states[j,i,765]), (-.25 if h.seat%2 else 1.05), places=3)
                h.step(int(moves[i,j]))
            self.assertEqual(h.scores, info[i,:2].tolist())
            self.assertEqual(h.points, info[i,8:10].tolist())
            self.assertEqual(sum(h.points), 250)
            self.assertEqual(list(h.melds), info[i,10:14].tolist())
            self.assertEqual(h.bid, info[i,14])

    def test_games(self):
        from gpu import Network
        from match_gpu import Matches
        net = Network(128, 7)
        w = net.frozen()
        a = Matches(64,48,4)
        results, _, logs = a.play_games(w, 19, 3, other=w, capture=True)
        data = results.get()
        np.testing.assert_array_equal(data[::2,:3], data[1::2,:3])
        np.testing.assert_array_equal(data[::2,8], data[1::2,8])
        self.assertEqual(len(logs[0]['hands']), data[0,2])
        self.assertTrue((data[:,8]>=0).any())
        sample, _, _ = a.play_games(w,19,7,prior=3.4,other=w,capture=True)
        sample = sample.get()
        np.testing.assert_array_equal(sample[::2,:3], sample[1::2,:3])
        np.testing.assert_array_equal(sample[::2,8], sample[1::2,8])
        self.assertFalse(np.array_equal(sample[:,:3], data[:,:3]))
        hands, _, metrics = a.train_games(net,19,.00005,3.4,512,.25,.01,2)
        self.assertEqual(a.used, 4*hands)
        self.assertTrue(np.isfinite(list(metrics.values())).all())
        self.assertGreater(net.t, 0)
        cutoff = Matches(64, 1)
        result, _, _ = cutoff.play_games(w, 44, 1)
        self.assertTrue((result[:,8].get()==-1).all())
