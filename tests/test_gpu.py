import importlib.util
import unittest
import numpy as np
from gpu_eval import reconstruct
from game import MIN_BID, OFFSET, PASS, meld, strength, winner


def rule_action(v):
    """A fixed, intentionally simple opponent using the same seat view."""
    if v.phase in ("Auction", "Trump"):
        def quality(t):
            return (meld(v.hand, t)[0] + sum(c // 6 == t for c in v.hand)
                    + sum(c % 6 == 5 for c in v.hand))
        trump = max(range(4), key=quality)
        if v.phase == "Trump":
            return 24 + trump
        low = max(MIN_BID, v.bid + 1)
        willing = v.bidder != v.seat ^ 2 and low <= 13 + quality(trump)
        return low + OFFSET if willing or PASS not in v.legal else PASS
    if v.phase in ("Send", "Return"):
        pick = max if v.phase == "Send" else min
        return pick(v.legal, key=lambda c: (c // 6 == v.trump, c % 6))
    if not v.trick:
        return max(v.legal, key=lambda c: (c % 6, c // 6 != v.trump))
    leader, best = winner(v.trick, v.trump)
    lead = v.trick[0][1] // 6
    wins = [c for c in v.legal if strength(c, lead, v.trump) > strength(best, lead, v.trump)]
    if not wins and leader == v.seat ^ 2:
        return min(v.legal, key=lambda c: (c % 6 < 3, c % 6))
    return min(wins or v.legal, key=lambda c: c % 6)


@unittest.skipUnless(importlib.util.find_spec('cupy'), 'optional CuPy installation required')
class GPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu import Arena,Network
        cls.arena=Arena(128)
        cls.model=Network(128,172)
        cls.weights=cls.model.frozen()

    def test_parity(self):
        a=self.arena
        fmt=np.dtype([('legal','u8'),('partner','u8'),('team','i4'),('action','i4'),
                      ('rule','i4'),('shift','i4'),('oldlog','f4'),('phase','i4')])
        for mode in (0,4,2):
            info=a.play(self.weights,8376+mode,mode=mode,audit=True).get()
            decks=a.decks.get()
            actions=a.moves.get()
            records=a.records.get().view(fmt).reshape(-1,a.n)
            states=a.xs.get()
            for i in range(a.n):
                g=reconstruct(decks[i],(i//2 if mode else i)%4)
                if mode and i%2:
                    self.assertTrue((decks[i]==decks[i-1]).all())
                for j in range(info[i,2]):
                    r=records[j,i]
                    v=g.view()
                    self.assertEqual(sum(1<<c for c in v.legal),int(r['legal']))
                    self.assertEqual(rule_action(v),r['rule'])
                    self.assertEqual(int(r['partner']),sum(1<<(2*c) for c in g.hands[v.seat^2]))
                    self.assertEqual(v.seat%2,r['team'])
                    x=states[j,i]
                    for k,hand in enumerate((v.hand,v.sent,v.received)):
                        self.assertTrue((np.bincount(hand,minlength=24)==x[k*24:k*24+24]).all())
                    self.assertEqual(x[572+int(r['phase'])],1.)
                    g.step(int(actions[i,j]))
                self.assertEqual(g.scores,info[i,:2].tolist())
                self.assertEqual(g.points,info[i,8:10].tolist())
                self.assertEqual(list(g.melds),info[i,10:14].tolist())
                self.assertEqual(g.bid,info[i,14])
                self.assertEqual(g.trump,info[i,15])

    def test_learn(self):
        m=self.model
        before=m.weights[0].get()
        self.arena.play(self.weights,15)
        row=self.arena.learn(m,15,.0001)
        self.assertTrue(np.isfinite(list(row.values())).all())
        self.assertFalse(np.array_equal(before,m.weights[0].get()))

    def test_paired(self):
        from gpu_eval import evaluate
        rows,games=evaluate(self.arena,self.weights,991,71,1.6,[('Twin',self.weights,1.6)])
        self.assertEqual(rows[-1]['share'],.5)
        self.assertEqual(rows[-1]['margin'],0)
        self.assertTrue(all(len(pair)==2 for pair in games.values()))

    def test_eval_chunking(self):
        from gpu import Arena
        part=Arena(64,train=False)
        whole=self.arena.play(self.weights,711,mode=2).get()
        tail=part.play(self.weights,711,mode=2,start=32).get()
        np.testing.assert_array_equal(whole[64:],tail)

    def test_partner_identity(self):
        args=(self.weights,1952)
        base=self.arena.play(*args,1,0,1.6).get()
        for mode in (5,6):
            paired=self.arena.play(*args,mode,0,1.6,self.weights,1.6).get()
            np.testing.assert_array_equal(paired[:,:2],base[:,:2])

    def test_phase_selection(self):
        from gpu import Network
        a=self.arena
        b=Network(128,118).frozen()
        for mode,code in [(5,56),(6,7)]:
            ref=a.play(self.weights,189,mode,0,0,b,0).get()
            other=a.play(self.weights,189,64+code,0,0,b,0).get()
            np.testing.assert_array_equal(ref,other)

    def test_optimizer_restore(self):
        from gpu import Network
        import tempfile
        from pathlib import Path
        model=Network(128,98)
        self.arena.play(model.frozen(),855)
        self.arena.learn(model,855,.0001,win_weight=.5)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'state.npz'
            model.save(path,resume=True)
            copy=Network(128,67)
            copy.load(path,resume=True)
            self.assertEqual(model.t,copy.t)
            for trial in (model,copy):
                self.arena.play(trial.frozen(),856)
                self.arena.learn(trial,856,.0001,win_weight=1.)
            for a,b in zip(model.weights,copy.weights):
                np.testing.assert_array_equal(a.get(),b.get())

if __name__=='__main__':
    unittest.main()
