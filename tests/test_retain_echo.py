import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import retain_echo as policy


class Retention(unittest.TestCase):
    def test_shared_deals_and_all_five_benchmarks(self):
        def panel(k, other, echo):
            rows=[dict(name='Vs '+n,wins=(echo if n=='Echo 500M' else other)*i,matches=100*i)
                  for i,n in enumerate(policy.FIXED,1)]
            rows.append(dict(name='Vs previous',wins=100-other,matches=100))
            return dict(checkpoint=k,matches=(k-11)*2_000_000,rows=rows)
        rows=[panel(511,100,100),panel(515,70,70),panel(516,60,95),panel(517,70,70)]
        self.assertEqual(policy.ranking(rows),[517,515,516])
        # The common-deal rematch outranks the original evaluation.
        with patch.object(policy,'league_scores',return_value={(516,1010000000):.80}):
            self.assertEqual(policy.ranking(rows),[516,517,515])

    def test_completed_league(self):
        scores=policy.league_scores()
        self.assertEqual(len(scores),11)
        self.assertEqual(max(scores,key=scores.get),(policy.PRIME,1494000000))

    def test_milestones_survive_rotation(self):
        panels=[dict(checkpoint=k,matches=policy.PINS.get(k,max(0,k-11)*2_000_000),
                     rows=[dict(name='Vs Echo 500M',wins=k,matches=2048)]) for k in range(762)]
        available=set(policy.PINS)|set(range(505,511))
        for k in range(511,762):
            available.add(k)
            available=policy.select(panels[:k+1],available)
            self.assertEqual(available,set(policy.PINS)|set(range(511,k+1,50))|set(range(k-4,k+1)))

    def test_stream(self):
        panels=[]
        old=set()
        for k in range(512):
            panels.append(dict(checkpoint=k,matches=policy.PINS.get(k,0),
                               rows=[dict(name='Vs Echo 500M',wins=(k*17)%41,matches=100)]))
            if k>=307:
                keep=policy.select(panels)
                top=sorted(range(262,k+1),key=lambda x:((x*17)%41,x),reverse=True)[:5]
                self.assertEqual(keep,set(policy.PINS)|{k-1,k}|set(top))
                self.assertLessEqual(len(keep),13)
                self.assertTrue(policy.PINS.keys()<=keep)
                self.assertTrue({k-1,k}<=keep)
                self.assertIn(max(range(262,k+1),key=lambda x:((x*17)%41,x)),keep)
                if old:
                    self.assertTrue(keep<=old|{k})
                old=keep
        available={275,286,317,320,340,350,510,511}
        self.assertEqual(policy.select(panels,available), set(policy.PINS)|{510,511}|
                         set(sorted(available,key=lambda x:((x*17)%41,x),reverse=True)[:5]))
        with self.assertRaises(ValueError):
            policy.select(panels[1:])
        panels[261]['matches']=1
        with self.assertRaises(ValueError):
            policy.select(panels)

    def test_directory_lock_aborts_before_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp).resolve()
            config=dict(name='Echo',seed=963731,parameters=19549328,
                        plan=dict(follow_change=dict(checkpoint=261),batches=125000))
            (folder/'config.json').write_text(json.dumps(config))
            (folder/'evals.jsonl').touch()
            with (patch.object(policy,'FOLDER',folder),patch.object(policy,'select') as select,
                  patch.object(Path,'iterdir',side_effect=PermissionError())):
                with self.assertRaises(PermissionError):
                    policy.prune()
                select.assert_not_called()

    def test_terminal_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/'status.json').write_text(json.dumps(dict(state='Complete')))
            (folder/'evals.jsonl').touch()
            with (patch.object(policy,'FOLDER',folder),patch.object(policy.time,'sleep'),
                  patch.object(policy,'prune',side_effect=[PermissionError(),None]) as work):
                policy.monitor(True,True)
                self.assertEqual(work.call_count,2)

    def test_status_replacement_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            (folder/'evals.jsonl').touch()
            with (patch.object(policy,'FOLDER',folder),patch.object(policy.time,'sleep'),
                  patch.object(Path,'read_bytes',side_effect=[PermissionError(),b'{"state":"Complete"}']),
                  patch.object(policy,'prune') as work):
                policy.monitor(True,True)
                work.assert_called_once_with(True)
