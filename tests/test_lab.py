import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import serve
from echo_player import observation
from house import Match


class Lab(unittest.TestCase):
    def test_lan_boundary(self):
        from types import SimpleNamespace
        server = SimpleNamespace(network=serve.lan_interface("10.23.45.2/24").network)
        for address in ("0.0.0.0/0", "8.8.8.8/24", "127.0.0.1/24", "10.23.45.2/12"):
            with self.assertRaises(ValueError):
                serve.lan_interface(address)
        allowed = serve.Dashboard.verify_request
        self.assertTrue(allowed(server, None, ("10.23.45.102", 54000)))
        self.assertFalse(allowed(server, None, ("10.23.46.102", 54000)))
        self.assertFalse(allowed(server, None, ("100.70.0.3", 54000)))

    def test_hidden_swap_does_not_change_policy(self):
        match=Match(12, dealer=3)
        hand=match.hand
        before=observation(match)
        a,b=hand.hands[hand.seat ^ 1],hand.hands[hand.seat ^ 2]
        a[0],b[-1]=b[-1],a[0]
        np.testing.assert_array_equal(observation(match),before)

    def test_listing_skips_evaluation_logs(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(serve,'RUNS',Path(folder)):
            run=Path(folder)/'Echo'
            run.mkdir()
            (run/'config.json').write_text('{"architecture":"MLP","parameters":5,"plan":{"start":1}}')
            (run/'status.json').write_text('{"state":"Training","now":2}')
            with patch.object(serve,'panels',side_effect=AssertionError):
                data=serve.api('/api/runs',None)
            self.assertEqual(set(data),{'runs','summary','default'})
            self.assertEqual(data['summary'][0]['name'],'Echo')

    def test_status_lock(self):
        from storage import write
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"status.json"
            with patch.object(Path,"replace",side_effect=PermissionError("busy")), patch("storage.time.sleep"):
                with patch("sys.stderr"):
                    write(path,{"state":"Training"})
                with self.assertRaises(PermissionError):
                    write(Path(d)/"config.json",{})
            write(path,{"state":"Complete"})
            self.assertEqual(serve.read(path)["state"],"Complete")

    def test_publish_boundary(self):
        with tempfile.TemporaryDirectory() as d, patch.object(serve, "RUNS", Path(d)):
            run = Path(d) / "test"
            run.mkdir()
            (run / "config.json").write_text("{}")
            (run / "evals.jsonl").write_bytes(b'{"checkpoint":0,"panel":"Validation"}\n{"checkpoint":1')
            (run / "replay-0000.json").write_text("[]")
            (run / "replay-0001.json").write_text("[]")
            self.assertEqual(len(serve.api("/api/test", None)["evals"]), 1)
            self.assertEqual(serve.api("/api/test/0", None), [])
            for path in ("/api/test/1", "/api/../train.py", "/api/test/model-0000.pt"):
                with self.assertRaises(FileNotFoundError):
                    serve.api(path, None)
