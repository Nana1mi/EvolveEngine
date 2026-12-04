"""Exercise fresh-run History and Research through the agent's RPC router."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from evolveengine.journal import Journal
from evolveengine.v3_harness import canonical
from evolveengine.v3_level3_history import HistoricalArchive
from evolveengine.v3_level3_run import CORE, Run
from evolveengine.v3_level3_source import SourceContract
from evolveengine.v3_level3_web_research import WebResearch


class FreshRunIsolationTests(TestCase):
    def test_manual_archive_and_research_page_are_out_of_scope(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manual = root / 'manual-experiment'
            manual.mkdir()
            (manual / 'registration.json').write_bytes(canonical(dict(
                scope='one_engineering_exploration_without_holdout',
                full_acceptance=False,
                holdout_review_sha256=None,
            )))
            (manual / 'result.json').write_bytes(canonical(dict(events=[
                dict(operation='external_infrastructure_update', summary='manual-only canary'),
            ])))
            manual_research = WebResearch(None, manual / 'web-research')
            manual_page = manual_research._save_page('https://example.com/manual', 'manual-only canary', 'private result')
            self.assertEqual(manual_research.read(manual_page)['text'], 'private result')

            contract = SourceContract({'python/example.py': b'pass\n'})
            e0 = contract.from_args({'files': {}})
            manual_history = HistoricalArchive(contract=contract, prior_run_roots=(manual,))
            archived_event, = manual_history.history_list({'kind': 'events'})['items']

            current = root / 'fresh-rsi'
            current.mkdir()
            research = WebResearch(None, current / 'web-research')
            own_page = research._save_page('https://example.com/current', 'own reference', 'own research')
            with Journal(current / 'trajectory.sqlite3') as journal:
                state = Run(journal, contract, None, None, None,
                            node_ms=None, calls=None, reservations=dict.fromkeys(CORE, 1),
                            research=research, current_run_id=current.name)
                ctx = SimpleNamespace(wip=None, engine=SimpleNamespace(engine=e0.digest))
                with state.handler(1, ctx) as rpc:
                    status, runs = rpc('history_list', {'kind': 'runs'})
                    self.assertEqual(status, 200)
                    self.assertEqual([row['run_id'] for row in runs['items']], [current.name])
                    status, search = rpc('history_search', {'query': 'manual-only canary'})
                    self.assertEqual((status, search['total']), (200, 0))
                    self.assertEqual(rpc('history_read', {'kind': 'event', 'id': archived_event['id'],
                                                         'run_id': manual.name})[0], 400)
                    self.assertEqual(rpc('history_artifact_read', {'identity': manual_page,
                                                                  'run_id': manual.name})[0], 400)
                    self.assertEqual(rpc('research_read', {'identity': manual_page})[0], 400)

                state._event('external_infrastructure_update', segment=1, summary='own-history canary')
                with state.handler(2, ctx) as rpc:
                    status, events = rpc('history_list', {'kind': 'events', 'run_id': current.name})
                    self.assertEqual(status, 200)
                    own_event, = events['items']
                    status, event = rpc('history_read', {'kind': 'event', 'id': own_event['id']})
                    self.assertEqual(status, 200)
                    self.assertIn('own-history canary', event['text'])
                    status, page = rpc('research_read', {'identity': own_page})
                    self.assertEqual((status, page['text']), (200, 'own research'))
