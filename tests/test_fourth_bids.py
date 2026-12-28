import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import serve
from tools import fourth_bids
from tools.fourth_bids import counts


class FourthBids(unittest.TestCase):
    def test_skip_incomplete_publish(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / 'model-0001.npz').touch()
            (path / 'model-0002.writing.npz').touch()
            panels = [dict(checkpoint=k, matches=k*100) for k in (1,2)]
            (path / 'evals.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in panels))
            with patch.multiple(fourth_bids, FOLDER=path, REPORT=path/'fourth-bids.json'):
                self.assertEqual(fourth_bids.pending(), (panels[:1], {}))

    def test_final_raise_only(self):
        # 28 passes, 29 opens at 250. A previous jump or pass is not a fourth-seat jump.
        bids = np.array([[29, 28, 32, 34],  # 325 -> 375
                         [29, 32, 28, 33],  # 325 -> 350
                         [32, 28, 28, 34],  # 325 -> 375
                         [29, 28, 32, 28],
                         [59, 28, 28, 28]])
        self.assertEqual(counts(bids), dict(hands=5, won=3, jumps=2))
        self.assertEqual(counts(bids[-2:]), dict(hands=2, won=0, jumps=0))
        with self.assertRaises(ValueError):
            counts(np.array([[32, 28, 28, 32]]))

    def test_attach_only_matching_reports(self):
        with TemporaryDirectory() as tmp, patch.object(serve, 'RUNS', Path(tmp)):
            path = Path(tmp) / 'Echo'
            path.mkdir()
            (path / 'config.json').write_text('{}')
            panels = [dict(checkpoint=k, step=k, matches=k*100, panel='Validation') for k in (1,2,3)]
            (path / 'evals.jsonl').write_text(''.join(json.dumps(p)+'\n' for p in panels))
            self.assertEqual(serve.api('/api/Echo', None)['evals'], panels)
            data = {'1':dict(step=1, matches=100), '2':dict(step=200, matches=200)}
            (path / 'fourth-bids.json').write_text(json.dumps(data))
            panels[0]['fourth'] = data['1']
            self.assertEqual(serve.api('/api/Echo', None)['evals'], panels)
