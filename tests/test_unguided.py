import importlib.util
import unittest
import numpy as np

from house import Hand


@unittest.skipUnless(importlib.util.find_spec('cupy'), 'CuPy required')
class StateOnly(unittest.TestCase):
    def test_actions_and_public_history(self):
        from gpu import Network, cp
        from match_gpu import Matches
        n=32
        arena=Matches(n,64,4)
        arena.unguided=True
        weights=Network(64,12).frozen()
        for w in weights:
            w.fill(0)
        scores=cp.tile(cp.array([1500,-500],dtype='i'),(n,1))
        arena.play(weights,42,prior=100,audit=True,match=(cp.arange(n,dtype='i'),scores,0,64))
        x=arena.xs[:61].get()
        records=arena.records[:61].get()
        meta=records[:,:,16:].copy().view('i')
        self.assertTrue((meta[:,:,2]==-1).all())
        self.assertFalse(records[:,:,8:16].any())
        self.assertFalse(x[:,:,360:408].any() or x[:,:,584:596].any() or x[:,:,616:640].any())
        # Equal neural logits must sample even a 1000 opener at 1/31.
        np.testing.assert_allclose(records[0,:,32:36].copy().view('f'),-np.log(31),atol=1e-5)
        decks=arena.decks.get()
        moves=arena.moves.get()
        legal=records[:,:,:8].copy().view(np.uint64).reshape(61,n)
        for i in range(n):
            h=Hand(1,i%4)
            h.hands=[sorted(map(int,decks[i,s::4])) for s in range(4)]
            plays=[]
            bids=[]
            for j in range(61):
                seat=h.seat
                state=x[j,i]
                self.assertEqual(int(legal[j,i]),sum(1<<a for a in h.legal()))
                self.assertEqual(state[560+(i-seat)%4],1)
                self.assertEqual(state[765],-.25 if seat%2 else .75)
                self.assertEqual(state[766],.75 if seat%2 else -.25)
                for player,action in bids:
                    offset=(player-seat)%4
                    slot=556+offset if action==28 else 432+4*(action-29)+offset
                    self.assertEqual(state[slot],1)
                if h.bidder is not None:
                    self.assertEqual(state[564+(h.bidder-seat)%4],1)
                for k,(player,card) in enumerate(plays):
                    trick=k//4
                    offset=(player-seat)%4
                    if k%4==0:
                        self.assertEqual(state[736+trick],(offset+1)/4)
                    slot=640+24*offset+2*trick
                    self.assertEqual(state[slot],(card//6+1)/4)
                    self.assertAlmostEqual(state[slot+1],(card%6+1)/6,places=5)
                action=int(moves[i,j])
                if j<4:
                    bids.append((seat,action))
                if j>=13:
                    plays.append((seat,action))
                h.step(action)

    def test_frozen_seats_keep_their_features_and_jump_cost(self):
        from gpu import Network, cp
        from match_gpu import Matches
        arena=Matches(8,64,4)
        arena.unguided=True
        w=Network(64,1).frozen()
        for layer in w:
            layer.fill(0)
        w[-1][30]=.3
        ids=cp.array([0,1,3,4,6,9,10,13],dtype='i')
        arena.play(w,28,mode=3,prior=0,other=w,other_prior=0,audit=True,
                   match=(ids,cp.zeros((14,2),'i'),0,64))
        ours=((ids.get()//2+1)%2)==ids.get()%2
        np.testing.assert_array_equal(arena.moves[:,0].get(),np.where(ours,30,29))
        np.testing.assert_array_equal(arena.xs[0,:,584:588].get().sum(1)==0,ours)

    def test_training_graph_and_loss(self):
        from gpu import Network, blas
        from match_gpu import Matches
        if not (blas/'cublas64_12.dll').is_file():
            self.skipTest('Windows CUDA graph runner')
        normal,fast=Matches(128,4,4),Matches(128,4,4)
        normal.unguided=fast.unguided=True
        fast.enable_graphs()
        net=Network(64,42)
        w=net.frozen()
        expected=normal.play_games(w,37,prior=0)[0].get()
        actual=fast.play_games(w,37,prior=0)[0].get()
        np.testing.assert_array_equal(actual,expected)
        self.assertFalse(fast.actions[:fast.used,8:16].any())
        _,_,metrics=fast.train_games(net,40,.00004,2,1024,.25,.01,2,1,.55)
        self.assertNotIn('belief',metrics)
        self.assertFalse(net.m[-1][64:].any())
        self.assertTrue(net.m[-1][:61].any())
