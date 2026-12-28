import contextlib
import copy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


class SoloPlan(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('cupy'), 'CuPy required')
    def test_league_swaps_and_timeouts(self):
        from tools.checkpoint_league import measure
        games = np.zeros((10, 9), dtype='i')
        games[:, 8] = [0, 1, 0, 0, 1, 1, 1, 0, -1, 1]
        self.assertEqual(measure(games), dict(games=10, wins=5, timeouts=1,
                                              pairs=4, both=1, neither=1))
        games[1, 8] = 2
        with self.assertRaises(ValueError):
            measure(games)

    def test_full_match_plans(self):
        for name in ('echo','history50'):
            plan=json.loads(Path(f'plans/{name}.json').read_text())
            self.assertEqual(plan['match_cap'],64)
            self.assertNotEqual(plan['seed'],plan['eval_seed'])
            self.assertTrue(all(v['unguided'] and v['timeout_loss']==1 for v in plan['variants']))

    @unittest.skipUnless(importlib.util.find_spec('cupy'), 'CuPy required')
    def test_frozen_opponents_only_affect_evaluation(self):
        import gpu_train as g
        root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(g,'RUNS',root))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        plan=dict(tables=8,mini=32,match_cap=2,compact_eval=True,groups=2,final_groups=4,
                  seed=31,eval_seed=17,batches=2,every=1)
        base=dict(plan,variants=[dict(name='Frozen',width=32,prior=3.,prior_fade=1.)])
        g.main(base)
        files={p:p.read_bytes() for p in (root/'Frozen').iterdir()}
        solo=dict(plan,seed=37,variants=[dict(name='Solo',width=32,prior=0.)],
                  benchmarks=[dict(run='Frozen',checkpoint=2,label='Old Wild')])
        opponents=g.frozen_benchmarks(solo)
        self.assertEqual(opponents[0][2],1.5)
        bad=copy.deepcopy(solo)
        bad['benchmarks'][0]['checkpoint']=1
        with self.assertRaises(ValueError):
            g.frozen_benchmarks(bad)
        g.main(solo)
        g.main(dict(plan,seed=37,variants=[dict(name='Control',width=32,prior=0.)]))
        self.assertEqual(files,{p:p.read_bytes() for p in (root/'Frozen').iterdir()})
        rows=list(map(json.loads,(root/'Solo'/'evals.jsonl').read_text().splitlines()))
        from tools.report_gpu import verify_benchmarks
        self.assertEqual([p['matches'] for p in rows],[0,8,16])
        self.assertNotEqual(rows[0]['eval_seed'],rows[-1]['eval_seed'])
        for p in rows:
            self.assertEqual([r['name'] for r in p['rows']],['Full history','Vs Old Wild'])
            self.assertTrue(all(r['matches']==2*p['groups'] for r in p['rows']))
            self.assertEqual(verify_benchmarks(root/'Solo',solo['benchmarks'],p),4*p['groups'])
        later=solo['benchmarks']+[dict(label='New',after=1)]
        for p in rows[:2]:
            self.assertEqual(verify_benchmarks(root/'Solo',later,p),4*p['groups'])
        with self.assertRaisesRegex(ValueError,'lineup'):
            verify_benchmarks(root/'Solo',later,rows[2])
        rows[0]['rows'][1]['wins']+=1
        with self.assertRaisesRegex(ValueError,'tally mismatch'):
            verify_benchmarks(root/'Solo',solo['benchmarks'],rows[0])
        with np.load(root/'Solo'/'resume-0.npz') as a, np.load(root/'Control'/'resume-0.npz') as b:
            for key in a.files:
                np.testing.assert_array_equal(a[key],b[key])
