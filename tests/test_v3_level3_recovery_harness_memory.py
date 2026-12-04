from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from evolveengine.journal import Journal
from evolveengine.v3_level3_lifecycle import Checkpoint, Lifecycle, QualifiedEngine
from evolveengine.v3_level3_run import Run


class RecoveryHarnessMemoryTest(unittest.TestCase):
    def test_recovery_rebinds_memory_to_activated_snapshot(self):
        with TemporaryDirectory() as tmp, Journal(Path(tmp) / 'run.sqlite3') as journal:
            before, after = '1' * 64, '2' * 64
            engine = QualifiedEngine('3' * 64, '4' * 64, '5' * 64)
            old_ref = journal.put('level3_harness_memory', {'path': 'memory/notes.md', 'value': 'old'})
            state = Checkpoint(engine, before, '6' * 64, harness_memory=(old_ref,))
            updated = SimpleNamespace(items=(('memory/notes.md', b'new'),),
                                      manifest={'load': {'memory': ['memory/notes.md']}})
            lifecycle = Lifecycle(journal, max_recoveries=1,
                                  verify_artifact=lambda *args: True, verify_quality=lambda *args: True,
                                  verify_measure=lambda *args: True, verify_wip=lambda *args: True)
            lifecycle.record_quality_pass(engine)
            start = lifecycle.save(state)
            fixture = SimpleNamespace(
                continuous=True, journal=journal, lifecycle=lifecycle,
                lineage=SimpleNamespace(get={after: updated}.__getitem__), research=None,
                latest_submitted_engine=None, scoring=None, audit_candidate=lambda *args, **kwargs: None,
            )
            if hasattr(Run, '_record_harness_memory'):
                fixture._record_harness_memory = Run._record_harness_memory.__get__(fixture)
            recovered = Run._recovery_checkpoint(fixture, start, after)
            result = lifecycle.load(recovered)
            self.assertEqual(result.harness, after)
            self.assertEqual(len(result.harness_memory), 1)
            self.assertEqual(journal.get('level3_harness_memory', result.harness_memory[0])['value'], 'new')
            self.assertEqual(Run._recovery_checkpoint(fixture, recovered, after), recovered)
