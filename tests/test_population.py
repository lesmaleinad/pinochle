import importlib.util
import unittest
import numpy as np


@unittest.skipUnless(importlib.util.find_spec('cupy'), 'CuPy required')
class Population(unittest.TestCase):
    def test_mixed_tables(self):
        from tools.mixed import ORDERS, PLAYERS, summarize, make_table
        from gpu import Network
        self.assertEqual(len(set(map(tuple,ORDERS))),24)
        # If the same partnership always wins, everyone wins half.
        self.assertEqual(summarize([0]*24)['wins'],dict.fromkeys(PLAYERS,12))
        # If Pop always wins, each other model wins only when partnered with Pop.
        winners = [list(order).index(0)%2 for order in ORDERS]
        self.assertEqual(summarize(winners)['wins'],dict(zip(PLAYERS,[24,8,8,8])))
        winners[0]=-1
        row = summarize(winners)
        self.assertEqual((row['games'],row['timeouts'],sum(row['wins'].values())),(23,1,46))

        # Two copies each of A and B. Each arrangement that pits A+A
        # against B+B must agree with a standard two-way seat swap.
        from match_gpu import Matches
        a,b = [Network(64,i,8).frozen() for i in (5,8)]
        arena = make_table(16,a,b)
        ref = Matches(32,arena.cap)
        ref.unguided = ref.unguided_opponent = True
        def play(table):
            return table.play_games(a,73,mode=3,prior=0.,other=b,other_prior=0.,start=4)[0].get()
        expected = play(ref).reshape(16,2,9)
        actual = play(arena).reshape(16,24,9)
        for i,order in enumerate(ORDERS):
            if order[0]%2==order[2]%2:
                np.testing.assert_array_equal(actual[:,i,:3],expected[:,order[0]%2,:3])
                np.testing.assert_array_equal(actual[:,i,8],expected[:,order[0]%2,8])

    def test_every_comparison_has_an_echo_checkpoint(self):
        from tools.population import plan_for, checkpoints_due, STEPS
        main = dict(variants=[{}], tables=8000, every=250, mini=8192, seed=1)
        plan = plan_for(main, 0, STEPS)
        echo, trial = set(), set()
        for step in range(1, STEPS+1):
            save, compare = checkpoints_due(main, plan, step, step==STEPS)
            if save:
                echo.add(step*8000)
            if compare:
                trial.add(step*8000)
        self.assertEqual(trial, {2_000_000} | set(range(5_000_000, 250_000_001, 5_000_000)))
        self.assertEqual(echo, trial | set(range(2_000_000, 250_000_001, 2_000_000)))
        self.assertEqual(checkpoints_due(main, plan, 11, True), (True, True))

    def test_resume_migrates_only_joint_stops(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from storage import append, write
        from tools.population import BASE, START, STEPS, RULES, gt, plan_for, stopped_run, run, stage_plan, PURE_LIMIT
        main = dict(variants=[dict(name='Echo',unguided=True,samples=4)], tables=8000, every=250,
                    extension=dict(batches=62500,original_batches=62500),
                    batches=START+STEPS, mini=8192, seed=1)
        old = dict(plan_for(main, 0, STEPS), every=1250)
        del old['guest_start']
        old['variants'][1]['description'] = 'Fixed guest'
        old['variants'][2]['description'] = 'Redraw each hand'
        with TemporaryDirectory() as root, patch.object(gt, 'RUNS', Path(root)):
            for spec in main['variants'] + old['variants']:
                folder = gt.RUNS/spec['name']
                folder.mkdir()
                echo = spec['name'] == 'Echo'
                write(folder/'config.json', dict(plan=main if echo else old, spec=spec, rules=RULES))
                if echo:
                    append(folder/'evals.jsonl', dict(checkpoint=BASE,batches=START,matches=1_500_000_000))
                batches = (START if echo else 0) + 250
                panel = dict(checkpoint=BASE+1 if echo else 1, batches=batches,
                             matches=batches*8000, step=900, hands=100, cutoffs=0,
                             eval_seed=42, groups=1024, panel='Validation')
                append(folder/'evals.jsonl', panel)
                append(folder/'train.jsonl', panel)
                write(folder/'status.json', dict(panel, state='Stopped'))
            initial, plan, _ = stopped_run(main)
            self.assertEqual(initial['checkpoint'], BASE)
            self.assertEqual(plan, dict(plan_for(main, 0, STEPS), guest_start=250))
            for spec in plan['variants']:
                write(gt.RUNS/spec['name']/'config.json', dict(plan=plan, spec=spec, rules=RULES))
            _, restored, panels = stopped_run(main)
            self.assertEqual(restored, plan)
            lock=gt.RUNS/'Echo'/'.continuing'
            lock.touch(exist_ok=False)
            with self.assertRaises(FileExistsError):
                run(finish=True)
            staged = stage_plan(plan, 250, False)
            self.assertEqual([v['name'] for v in staged['variants']], ['Pure','Population'])
            for spec in staged['variants']:
                write(gt.RUNS/spec['name']/'config.json', dict(plan=staged, spec=spec, rules=RULES))
            self.assertEqual(stopped_run(main)[1], staged)
            solo = stage_plan(plan, 250, True)
            self.assertEqual([v['name'] for v in solo['variants']], ['Population'])
            self.assertEqual(solo['freeze'],{'Shuffled':250,'Pure':PURE_LIMIT})
            write(gt.RUNS/'Population'/'config.json',dict(plan=solo,spec=solo['variants'][0],rules=RULES))
            with self.assertRaisesRegex(ValueError,'Unexpected staged checkpoint'):
                stopped_run(main)
            for name,batches in [('Echo',START+PURE_LIMIT),('Pure',PURE_LIMIT),('Population',PURE_LIMIT+625)]:
                d = gt.RUNS/name
                end=dict(panels[name], batches=batches, matches=batches*8000, checkpoint=panels[name]['checkpoint']+1)
                append(d/'evals.jsonl',end)
                append(d/'train.jsonl',end)
                write(d/'status.json',dict(end,state='Stopped'))
            self.assertEqual(stopped_run(main)[1],solo)
            append(gt.RUNS/'Population'/'train.jsonl', dict(panel, step=901))
            with self.assertRaisesRegex(ValueError, 'Unclean stop for Population'):
                stopped_run(main)

    def test_balanced_recipes(self):
        from tools.population import guests, Network
        model = Network(64, 21, 8)
        for slot in (0, 3, 4, 6, 7, 8):
            fixed = [guests(model, i, False, slot)[0] for i in range(4)]
            shuffled = [guests(model, i, True, slot)[0] for i in range(4)]
            def fingerprints(group, turn):
                return [f(turn)[0].get().tobytes() for f in group]
            ref = fingerprints(fixed, 0)
            self.assertEqual(ref, fingerprints(shuffled, 0))
            self.assertEqual(ref, fingerprints(fixed, 63))
            self.assertEqual(len(set(ref)), 4)
            self.assertTrue(any(ref != fingerprints(shuffled, i) for i in range(1, 5)))
            for i in (1, 4, 24, 63):
                self.assertCountEqual(ref, fingerprints(shuffled, i))

    def test_seeded_tables(self):
        from collections import Counter
        from tools.population import guests, table_schedule, Network, STEPS
        counts = Counter()
        for step, seed, n, draw in table_schedule(dict(seed=963731, guest_start=366, batches=STEPS)):
            self.assertEqual(step%2, int(n>0))
            self.assertEqual(counts[n], draw)
            counts[n] += 1
        self.assertEqual(counts[0], (STEPS-366)//2)
        for n in (1,2,3):
            self.assertAlmostEqual(counts[n]/(STEPS-366), 1/6, delta=.01)
        model = Network(64, 21, 8)
        fixed = [guests(model, 127, False, i)[0] for i in range(3)]
        shuffled = [guests(model, 127, True, i)[0] for i in range(3)]
        def fingerprints(group, turn):
            return [f(turn)[0].get().tobytes() for f in group]
        ref = fingerprints(fixed, 0)
        self.assertEqual(len(set(ref)), 3)
        self.assertEqual(ref, fingerprints(shuffled, 0))
        self.assertEqual(ref, fingerprints(fixed, 63))
        for turn in (1, 5, 30, 63):
            self.assertEqual(len(set(fingerprints(shuffled, turn))), 3)

    def test_guest_excluded_after_compaction(self):
        from tools.population import Matches, Network, CAP, RULES, cp
        a = Matches(128, CAP, 4, rules=RULES)
        a.unguided = True
        a.enable_memory_graphs()
        w = Network(64, 16, 8).frozen()
        ref = a.play_games(w, 33, prior=0.)[0].get()
        other = Network(64, 17, 8).frozen()
        for n in (1,2,3):
            a.guests = (lambda _: w,)*n
            result = a.play_games(w, 33, prior=0.)[0].get()
            np.testing.assert_array_equal(ref, result)
            self.assertEqual(a.used, result[:, 2].sum()*4)
            ids = a.origins[:a.used]
            seat = (a.memory_keys[:a.used] >> 6) & 3
            first = (ids >> 2) & 3
            self.assertFalse(bool(cp.any(seat == first)))
            for i in range(n-1):
                self.assertFalse(bool(cp.any(seat == (first+1+((ids>>4)+i)%3)%4)))
            self.assertTrue((result[:, 2] != result[0, 2]).any())
            # Only the newest seat changes after the first hand.
            a.guests = a.guests[:-1] + (lambda turn: other if turn else w,)
            changed = a.play_games(w, 33, prior=0.)[0].get()
            self.assertFalse(np.array_equal(ref, changed))
        a.guests = ()
        np.testing.assert_array_equal(ref, a.play_games(w, 33, prior=0.)[0].get())

    def test_packed_gemm_production_shapes(self):
        # cuBLAS can change reduction order with shape. Check every row
        # count used by the production graphs, including compaction.
        from match_gpu import CapturedGemm, packed_rows, cp, X
        stream = cp.cuda.Stream(non_blocking=True)
        gemm = CapturedGemm(stream)
        sizes = {*range(2048,8000,512),8000}
        sizes |= {size for n in sizes for g in (1,2,3) for size in packed_rows(n,g)}
        with stream:
            rng = cp.random.RandomState(123)
            for k,cols in ((X,1024),(1024,1024),(1024,80)):
                x = rng.standard_normal((8000,k),dtype='f').astype('e')
                w = rng.standard_normal((k,cols),dtype='f').astype('e')
                ref = cp.empty((8000,cols),'e')
                dest = cp.empty_like(ref)
                gemm(x,w,ref)
                rev = cp.ascontiguousarray(x[::-1])
                for n in sorted(sizes):
                    gemm(rev[:n],w,dest[:n])
                    self.assertTrue(bool(cp.array_equal(ref[::-1][:n],dest[:n])),(k,cols,n))

    def test_packed_policy_matches_dense_and_retries(self):
        from unittest.mock import patch
        from tools.population import Matches, Network, RULES
        a = Matches(2052, 5, 4, rules=RULES)
        a.unguided = True
        a.enable_memory_graphs()

        def policy(seed):
            w = Network(64, seed, 8).frozen()
            w[-1][:] = w[0][0, :8] * .05
            return w

        learner = policy(15)
        rivals = [policy(i) for i in range(3)]

        def play(packed):
            a.pack_guests = packed
            result = a.play_games(learner, 33, prior=0.)[0].get()
            return (result, *(x[:a.used].get() for x in
                    (a.origins, a.memory_keys, a.actions, a.states)))

        for n in (1,2,3):
            a.guests = tuple(lambda turn, i=i: rivals[(i+turn)%3] for i in range(n))
            ref = play(False)
            for expected, actual in zip(ref,play(True)):
                np.testing.assert_array_equal(expected,actual)
            self.assertEqual(a.pack_fallbacks,0)
        with patch('match_gpu.packed_rows',return_value=(256,256)):
            for expected, actual in zip(ref,play(True)):
                np.testing.assert_array_equal(expected,actual)
        self.assertGreater(a.pack_fallbacks,0)

    def test_retention_excludes_moving_rivals(self):
        from tools.population import TESTS, experiment_keep
        panels = []
        for i in range(51):
            rows = [dict(name='Vs '+name, wins=100-i, matches=100) for name in TESTS]
            rows.append(dict(name='Vs Pure', wins=i, matches=100))
            panels.append(dict(checkpoint=i, matches=i*5_000_000, rows=rows))
        self.assertEqual(experiment_keep(panels, set(range(51))),
                         set(range(10)) | {20, 40, 49, 50})
