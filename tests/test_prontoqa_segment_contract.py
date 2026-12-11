from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
import prontoqa_epoch_journal as journal
import prontoqa_segment_contract as segment
import run_prontoqa_scientific_epochs as runner
import select_prontoqa_checkpoint as select
from test_prontoqa_scientific_epochs import ExecutorFixture


class SegmentContractTest(unittest.TestCase):
    def test_three_fresh_controllers_share_exact_checkpoint_lineage(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            pin = select.write_once(path / 'protocol.json', runner.protocol('a' * 64))
            prior = prior_sha = None
            for index, (start, stop) in enumerate(segment.RANGES):
                exe = ExecutorFixture()
                j = journal.Journal(path, pin, exe.gold).recover()
                segment.validate_start(j, index, prior)
                with self.assertRaises(ValueError):
                    segment.complete(j, index, 'offline', prior_sha)
                if prior is not None:
                    for k, v in [('test_read', True), ('latest_checkpoint_sha256', '0'*64),
                                 ('journal_sha256', 'f'*64), ('stop_epoch_exclusive', start - 1)]:
                        with self.assertRaises(ValueError):
                            segment.validate_start(j, index, dict(prior, **{k:v}))
                list(runner.train_loop(j, stop, exe, prune=True))
                self.assertEqual(exe.trained, list(range(start, stop)))
                self.assertEqual(exe.loaded, [start - 1] if start else [])
                prior = segment.complete(j, index, f'fixture{index}', prior_sha)
                prior_sha = select.write_once(path / f'segment-{index}.json', prior)
                self.assertFalse(prior['test_read'])
            self.assertEqual(prior['committed_epochs'], 50)

    def test_bad_bounds_and_false_start(self):
        for value in [False, -1, 4, '0']:
            with self.assertRaises(ValueError):
                segment.Boundary.get(value)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            pin = select.write_once(path / 'protocol.json', runner.protocol('a' * 64))
            exe = ExecutorFixture()
            j = journal.Journal(path, pin, exe.gold).recover()
            with self.assertRaises(ValueError):
                segment.validate_start(j, 0, {'pretend': True})
