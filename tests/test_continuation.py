import copy
import contextlib
import importlib.util
import io
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
from storage import append, write


@unittest.skipUnless(importlib.util.find_spec('cupy'), 'optional CuPy installation required')
class Continuation(unittest.TestCase):
    def setUp(self):
        import gpu_train as trainer
        self.trainer=trainer
        self.root=Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(trainer,'RUNS',self.root))
        self.plan=dict(seed=3,eval_seed=7,match_cap=64,tables=4,mini=8,seconds=300,groups=2,
                       variants=[dict(name=name,width=32,prior=3.1,samples=4,timeout_loss=.1)
                                 for name in ('A','B')])
        plan=dict(self.plan,start=time.time()-10)
        for spec in plan['variants']:
            t=trainer.Trial(plan,spec)
            t.model.save(t.folder/'model-0000.npz')
            t.model.weights[0].fill(2)
            t.model.m[0].fill(3)
            t.model.v[0].fill(4)
            t.model.t=42
            t.model.save(t.folder/'model-0001.npz')
            t.model.save(t.folder/'resume-1.npz',resume=True)
            t.step,t.matches,t.cutoffs,t.hands,t.prior=7,28,2,400,.5
            report=t.report()
            report.pop('timeout_loss')  # Older logs predate per-batch rewards.
            append(t.folder/'train.jsonl',report)
            append(t.folder/'evals.jsonl',dict(report,checkpoint=1,panel='Fresh',groups=4,eval_seed=99))
            t.status('Stopped')

    def test_restore(self):
        g=self.trainer
        panels=g.full_loss_boundary(self.plan,1)
        for spec in self.plan['variants']:
            t=g.Trial(self.plan,spec,panels[spec['name']])
            self.assertEqual((t.panel,t.step,t.matches,t.cutoffs,t.model.t),(2,7,28,2,42))
            self.assertEqual((t.initial_prior,t.previous_prior,t.prior),(3.1,.5,.5))
            self.assertFalse(np.array_equal(t.anchor[0].get(),t.previous[0].get()))
            for data,value in zip((t.previous,t.model.m,t.model.v),(2,3,4)):
                np.testing.assert_array_equal(data[0].get(),value)
            self.assertEqual(g.checkpoint_spec(t.folder,t.cfg,1)['timeout_loss'],.1)
            self.assertEqual(t.report()['timeout_loss'],1.)

    def test_reject_stale_or_unmatched_checkpoints_before_writing(self):
        g=self.trainer
        with self.assertRaises(ValueError):
            g.full_loss_boundary(copy.deepcopy(self.plan),0)
        (self.root/'B'/'STOP').touch()
        with self.assertRaises(ValueError):
            g.full_loss_boundary(copy.deepcopy(self.plan),1)
        self.assertEqual(g.read(self.root/'A'/'status.json')['state'],'Stopped')
        self.assertEqual(g.read(self.root/'A'/'config.json')['spec']['timeout_loss'],.1)

    def test_reject_stale_optimizer(self):
        g=self.trainer
        panels=g.full_loss_boundary(self.plan,1)
        g.Network(32,3).save(self.root/'A'/'resume-1.npz',resume=True)
        with self.assertRaises(ValueError):
            g.Trial(self.plan,self.plan['variants'][0],panels['A'])

    def test_extend_game_target(self):
        g=self.trainer
        self.plan.pop('seconds')
        self.plan['batches']=10
        original=copy.deepcopy(self.plan)
        for name in ('A','B'):
            path=self.root/name/'config.json'
            cfg=g.read(path)
            cfg['plan']=dict(self.plan,start=cfg['plan']['start'])
            write(path,cfg)
        for invalid in (36,101):
            with self.assertRaises(ValueError):
                g.extend_budget(copy.deepcopy(self.plan),1,invalid)
        resume=copy.deepcopy(self.plan)
        self.assertEqual(g.extend_budget(resume,1,40)['A']['matches'],28)
        self.assertNotIn('extension',resume)
        with self.assertRaises(ValueError):
            g.extend_budget(copy.deepcopy(self.plan),0,100)
        panels=g.extend_budget(self.plan,1,100)
        self.assertEqual(self.plan['batches'],25)
        self.assertEqual(self.plan['extension']['matches'],28)
        self.assertEqual(self.plan['extension']['original_batches'],10)
        for step,progress in [(6,.6),(7,.7),(16,.85),(25,1.)]:
            self.assertAlmostEqual(g.batch_progress(self.plan,step),progress)
        t=g.Trial(self.plan,self.plan['variants'][0],panels['A'])
        self.assertEqual((t.step,t.model.t,t.panel,t.spec['timeout_loss']),(7,42,2,.1))
        for spec in self.plan['variants']:
            t=g.Trial(self.plan,spec,panels[spec['name']])
            t.step,t.matches=16,64
            g.commit_change([t])
            append(t.folder/'train.jsonl',t.report())
            append(t.folder/'evals.jsonl',dict(t.report(),checkpoint=2,panel='Fresh',groups=4,eval_seed=100))
            t.status('Stopped')
        with self.assertRaises(ValueError):
            g.extend_budget(copy.deepcopy(original),2,104)
        g.extend_budget(original,2,100)
        self.assertEqual(original,self.plan)
        self.assertAlmostEqual(g.batch_progress(original,16),.85)

    def test_unguided_extension_keeps_old_checkpoint_settings(self):
        g=self.trainer
        self.plan.pop('seconds')
        self.plan.update(batches=10,benchmarks=[dict(run='B',label='Old',checkpoint=1)])
        self.plan['variants']=self.plan['variants'][:1]
        original=copy.deepcopy(self.plan)
        cfg=g.read(self.root/'A'/'config.json')
        cfg['plan']=dict(self.plan,start=cfg['plan']['start'],batches=25,
                         extension=dict(checkpoint=0,batches=2,matches=8,original_batches=10))
        write(self.root/'A'/'config.json',cfg)
        panels=g.extend_budget(self.plan,1,100,unguided=True)
        t=g.Trial(self.plan,self.plan['variants'][0],panels['A'])
        self.assertEqual((t.prior,t.bid_anchor,t.mask,t.aux),(0,0,False,0))
        self.assertEqual((t.step,t.model.t,t.panel),(7,42,2))
        self.assertEqual(t.cfg['observation'],g.RAW_OBS)
        self.assertFalse(g.checkpoint_spec(t.folder,t.cfg,1).get('unguided'))
        t.step,t.matches=8,32
        g.commit_change([t])
        append(t.folder/'train.jsonl',t.report())
        append(t.folder/'evals.jsonl',dict(t.report(),checkpoint=2,panel='Fresh',groups=4,eval_seed=100))
        t.status('Stopped')
        self.assertTrue(g.checkpoint_spec(t.folder,t.cfg,2)['unguided'])
        g.extend_budget(original,2,100)
        self.assertEqual(original,self.plan)

    def test_floor_change_after_timeout_change(self):
        g=self.trainer
        prior=dict(checkpoint=0,batches=0,matches=0,before=.1,after=1.,pause=2)
        for name in ('A','B'):
            path=self.root/name/'config.json'
            cfg=g.read(path)
            cfg['rules']=g.house.LEGACY_RULES
            cfg['plan']['timeout_change']=prior
            cfg['spec']['timeout_loss']=1.
            for spec in cfg['plan']['variants']:
                spec['timeout_loss']=1.
            write(path,cfg)
        panels=g.full_loss_boundary(self.plan,1,floor=True)
        self.assertEqual(self.plan['timeout_change'],prior)
        self.assertEqual(self.plan['floor_change']['matches'],28)
        t=g.Trial(self.plan,self.plan['variants'][0],panels['A'])
        self.assertEqual(t.report()['timeout_loss'],1.)
        self.assertEqual(t.report()['rules'],g.house.RULES)
        self.assertEqual(g.checkpoint_spec(t.folder,t.cfg,1)['rules'],g.house.LEGACY_RULES)
        self.assertEqual(g.checkpoint_rules(t.cfg,2),g.house.RULES)
        g.commit_change([t])
        source=t.folder/'resume-1.npz'
        spec=dict(t.spec,name='C',source=str(source),restore_optimizer=True)
        with self.assertRaisesRegex(ValueError,'Incompatible source'):
            g.Trial(self.plan,spec)
        t.model.t+=1
        t.model.save(source,resume=True)
        append(t.folder/'evals.jsonl',dict(t.report(),checkpoint=2))
        seeded=g.Trial(self.plan,spec)
        self.assertEqual((seeded.model.t,seeded.step,seeded.panel),(43,0,0))

    def test_restore_compact_validation(self):
        g=self.trainer
        self.plan['start']=time.time()
        spec=dict(self.plan['variants'][0],name='Memory',memory=16,unguided=True)
        t=g.Trial(self.plan,spec)
        t.model.save(t.folder/'model-0000.npz')
        t.model.weights[0].fill(1.0001)
        t.model.m[0].fill(0.25)
        t.model.t=17
        t.model.save(t.folder/'model-0001.npz',evaluation=True)
        t.model.save(t.folder/'resume-1.npz',resume=True)
        panel=dict(t.report(),checkpoint=1,panel='Validation')
        recovered=g.Trial(self.plan,spec,panel)
        np.testing.assert_array_equal(recovered.model.weights[0].get(),t.model.weights[0].get())
        np.testing.assert_array_equal(recovered.model.m[0].get(),0.25)
        t.model.weights[0].fill(2)
        t.model.save(t.folder/'model-0001.npz',evaluation=True)
        with self.assertRaisesRegex(ValueError,'Invalid optimizer snapshot'):
            g.Trial(self.plan,spec,panel)

    def test_trump_boundary_keeps_optimizer_and_version_history(self):
        g=self.trainer
        self.plan.pop('seconds')
        self.plan['batches']=10
        original=copy.deepcopy(self.plan)
        for name in ('A','B'):
            path=self.root/name/'config.json'
            cfg=g.read(path)
            cfg['plan']=dict(self.plan,start=cfg['plan']['start'])
            cfg['rules']=g.house.HIGH_TRUMP_RULES
            write(path,cfg)
        panels=g.trump_boundary(self.plan,1)
        self.assertEqual(self.plan['trump_change']['matches'],28)
        self.assertEqual(self.plan['batches'],10)
        for spec in self.plan['variants']:
            t=g.Trial(self.plan,spec,panels[spec['name']])
            self.assertEqual((t.step,t.model.t,t.panel),(7,42,2))
            for data,value in zip((t.model.weights,t.model.m,t.model.v),(2,3,4)):
                np.testing.assert_array_equal(data[0].get(),value)
            self.assertEqual(g.checkpoint_rules(t.cfg,1),g.house.HIGH_TRUMP_RULES)
            self.assertEqual(g.checkpoint_rules(t.cfg,2),g.house.RULES)
            self.assertEqual(g.source_rules(t.folder/'resume-1.npz',t.cfg),g.house.HIGH_TRUMP_RULES)
            t.step,t.matches=8,32
            g.commit_change([t])
            append(t.folder/'train.jsonl',t.report())
            append(t.folder/'evals.jsonl',dict(t.report(),checkpoint=2,panel='Fresh',groups=4,eval_seed=100))
            t.status('Stopped')
        g.extend_budget(original,2,40)
        self.assertEqual(original,self.plan)

    def test_completed_follow_extension_and_later_resume(self):
        g=self.trainer
        plan=self.plan
        plan.pop('seconds')
        plan.update(batches=7,compact_eval=True,benchmarks=[dict(run='B',checkpoint=1,label='Old')])
        plan['variants']=plan['variants'][:1]
        spec=plan['variants'][0]
        spec.update(unguided=True,prior=0.,bid_anchor=0.,mask=False,aux=0.)
        original=copy.deepcopy(plan)
        a=self.root/'A'
        cfg=g.read(a/'config.json')
        cfg.update(spec=spec,observation=g.match_observation(spec),rules=g.house.ANY_TRUMP_RULES,
                   plan=dict(plan,start=cfg['plan']['start'],trump_change=dict(
                       checkpoint=0,before=g.house.HIGH_TRUMP_RULES,after=g.house.ANY_TRUMP_RULES)))
        write(a/'config.json',cfg)
        for name in ('A','B'):
            folder=self.root/name
            state=g.read(folder/'status.json')
            state.update(state='Complete',rules=g.house.ANY_TRUMP_RULES,prior=0.)
            write(folder/'status.json',state)
            # Replace the original synthetic panel with a v4 final publication.
            (folder/'evals.jsonl').write_text('')
            append(folder/'evals.jsonl',dict(state,checkpoint=1,panel='Fresh',groups=4,eval_seed=99))
        for cp,games in ((1,28),(1,55),(0,56)):
            with self.assertRaises(ValueError):
                g.extend_budget(copy.deepcopy(original),cp,games,follow=True)
        panels=g.extend_budget(plan,1,56,follow=True)
        self.assertEqual([g.batch_progress(plan,i) for i in (7,8,13,14)],[1.]*4)
        t=g.Trial(plan,spec,panels['A'])
        self.assertEqual((t.step,t.matches,t.model.t,t.panel),(7,28,42,2))
        for data,value in zip((t.model.weights,t.model.m,t.model.v),(2,3,4)):
            np.testing.assert_array_equal(data[0].get(),value)
        self.assertEqual([g.checkpoint_rules(t.cfg,i) for i in range(3)],
                         [g.house.HIGH_TRUMP_RULES,g.house.ANY_TRUMP_RULES,g.house.RULES])
        self.assertEqual(plan['benchmarks'][-1]['checkpoint'],1)
        t.step,t.matches,t.model.t=8,32,43
        t.model.weights[0].fill(5)
        t.model.save(a/'model-0002.npz')
        g.commit_change([t])
        append(a/'train.jsonl',t.report())
        append(a/'evals.jsonl',dict(t.report(),checkpoint=2,panel='Fresh',groups=4,eval_seed=100))
        t.status('Stopped')
        g.extend_budget(original,2,56)
        self.assertEqual(original,plan)
        rivals=g.frozen_benchmarks(original)
        np.testing.assert_array_equal(rivals[-1][1][0].get(),2)

        # A larger target must wait for the full v5 run and a final optimizer save.
        source={k:v for k,v in copy.deepcopy(self.plan).items() if k not in
                ('start','extension','follow_change','trump_change')}
        source.update(batches=7,benchmarks=source['benchmarks'][:1])
        with self.assertRaises(ValueError):
            g.extend_budget(copy.deepcopy(source),2,84)
        t.status('Complete')
        with self.assertRaises(ValueError):
            g.extend_budget(copy.deepcopy(source),2,84)
        t.step,t.matches,t.model.t=14,56,54
        t.model.save(a/'model-0003.npz')
        t.model.save(a/'resume-1.npz',resume=True)
        append(a/'train.jsonl',t.report())
        append(a/'evals.jsonl',dict(t.report(),checkpoint=3,panel='Fresh',groups=4,eval_seed=101))
        t.status('Complete')
        longer=copy.deepcopy(source)
        panels=g.extend_budget(longer,3,84)
        self.assertEqual([g.batch_progress(longer,i) for i in (14,15,21)],[1.]*3)
        self.assertEqual(longer['batches'],21)
        self.assertEqual([b['checkpoint'] for b in longer['benchmarks']],[1,1,3])
        self.assertEqual(longer['benchmarks'][-1]['after'],3)
        restored=g.Trial(longer,longer['variants'][0],panels['A'])
        self.assertEqual((restored.step,restored.matches,restored.model.t,restored.panel),(14,56,54,4))
        for data,value in zip((restored.model.weights,restored.model.m,restored.model.v),(5,3,4)):
            np.testing.assert_array_equal(data[0].get(),value)
        g.commit_change([restored])
        restored.step,restored.matches=15,60
        append(a/'train.jsonl',restored.report())
        append(a/'evals.jsonl',dict(restored.report(),checkpoint=4,panel='Fresh',groups=4,eval_seed=102))
        restored.status('Stopped')
        g.extend_budget(source,4,84)
        self.assertEqual(source,longer)
        old,new=g.frozen_benchmarks(source)[-2:]
        np.testing.assert_array_equal(old[1][0].get(),2)
        np.testing.assert_array_equal(new[1][0].get(),5)

    def test_interrupted_first_batch_can_retry(self):
        g=self.trainer
        a,b=self.root/'A',self.root/'B'
        before={path:path.read_bytes() for folder in (a,b) for path in folder.glob('*.json*')}
        with (patch.object(g.match_gpu,'Matches'),contextlib.redirect_stderr(io.StringIO()),
              patch.object(g.Trial,'train',side_effect=[None,RuntimeError('interrupted')])):
            with self.assertRaisesRegex(RuntimeError,'interrupted'):
                g.main(copy.deepcopy(self.plan),1)
        self.assertEqual(before,{path:path.read_bytes() for path in before})
        self.assertFalse((a/'.continuing').exists())
        with (patch.object(g.match_gpu,'Matches') as matches,patch.object(g.Trial,'publish') as publish,
              contextlib.redirect_stdout(io.StringIO())):
            def train(*args):
                (a/'STOP').touch(exist_ok=True)
                self.assertEqual(args[1],g.stream('train/3/7'))
                self.assertEqual(args[8],1.)
                return 60,1,{}
            matches.return_value.n=4
            matches.return_value.train_games.side_effect=train
            g.main(copy.deepcopy(self.plan),1)
            self.assertEqual(publish.call_count,2)
            self.assertEqual(publish.call_args.args[3],g.stream('eval/7/fresh-after-1'))
        for folder in (a,b):
            data=g.last_record(folder/'train.jsonl')
            self.assertEqual((data['batches'],data['matches'],data['timeout_loss']),(8,32,1.))
            self.assertEqual(g.read(folder/'config.json')['plan']['timeout_change']['checkpoint'],1)
