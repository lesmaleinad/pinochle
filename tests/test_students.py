import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np


@unittest.skipUnless(importlib.util.find_spec('cupy'), 'CuPy required')
class Students(unittest.TestCase):
    def test_hidden_layers_can_match_output_width(self):
        from gpu import Network, Y
        model = Network(Y, 123, 8)
        for w in model.weights[:6:2]:
            self.assertAlmostEqual(float(w.std()) * np.sqrt(w.shape[0]),
                                   np.sqrt(2), delta=.05)
        self.assertAlmostEqual(float(model.weights[6].std()) * np.sqrt(Y),
                               .01, delta=.001)

    def test_failed_save_after_skipped_checkpoint_preserves_published_students(self):
        from students import publish
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        def player(data):
            model = Mock()
            model.save.side_effect = lambda path, evaluation: path.write_bytes(data)
            return model
        publish(folder, [player(b'a'), player(b'b')], dict(checkpoint=0))
        original = {p: p.read_bytes() for p in folder.rglob('*') if p.is_file()}
        broken = Mock()
        broken.save.side_effect = OSError('interrupted')
        with self.assertRaises(OSError):
            publish(folder, [player(b'c'), broken], dict(checkpoint=2))
        for path, data in original.items():
            self.assertEqual(path.read_bytes(), data)

    def test_relative_raises_and_mask(self):
        from students import cp, legal_columns, policy
        records = np.zeros((2, 40), 'B')
        records.view(np.uint64)[:, 0] = [1 << 7, (1 << 28) | (1 << 58) | (1 << 59)]
        records.view(np.int32)[1, 7] = 29
        legal = legal_columns(cp.asarray(records))
        np.testing.assert_array_equal(cp.flatnonzero(legal[0]).get(), [7])
        np.testing.assert_array_equal(cp.flatnonzero(legal[1]).get(), [28, 29, 30])
        p, _ = policy(cp.zeros((2, 144), 'f'), legal)
        np.testing.assert_allclose(p.sum(1).get(), 1)
        self.assertTrue(bool((p[~legal] == 0).all()))

    def test_generation_keeps_teacher_and_deals_unchanged(self):
        import gpu_train as trainer
        from gpu import Network, blas
        if not (blas/'cublas64_12.dll').is_file():
            self.skipTest('Windows CUDA graph runner')
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(trainer, 'RUNS', root))
        plan = dict(tables=128, mini=2048, match_cap=64, cuda_graphs=True, compact_eval=True,
                    seed=42, eval_seed=17, groups=2, batches=2, every=1)
        for name, count in [('Control', 0), ('Cohort', 2)]:
            trainer.main(dict(plan, students_per_eval=count, variants=[
                dict(name=name, width=64, memory=32, samples=4, unguided=True, timeout_loss=1.)]))
        folder = root/'Cohort'
        for file in ['resume-0.npz', 'resume-1.npz', 'paired-0002.npz']:
            with np.load(root/'Control'/file) as a, np.load(folder/file) as b:
                for k in a.files:
                    np.testing.assert_array_equal(a[k], b[k])
        self.assertFalse((root/'Control'/'students').exists())
        panels = list(map(json.loads, (folder/'evals.jsonl').read_text().splitlines()))
        self.assertEqual([p['students']['count'] for p in panels], [2, 2, 2])
        target = folder/'students'
        latest = json.loads((target/'latest.json').read_text())
        self.assertEqual(latest['checkpoint'], 2)
        self.assertEqual(len(list(target.glob('*/*.npz'))), 4)
        self.assertEqual(len(latest['files']), 2)
        players = []
        for path in latest['files']:
            net = Network(384, 0, 32)
            net.load(target/path)
            players.append(net.weights[6].get())
        self.assertFalse(np.array_equal(*players))
