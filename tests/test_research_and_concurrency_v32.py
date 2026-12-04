"""Tests for multi-provider WebResearch, GPU-concurrent host/research RPCs, seed harness override, and v3.2 prompt sync."""
from __future__ import annotations

from io import BytesIO
import json
import os
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evolveengine.v3_harness import Snapshot, canonical, digest
from evolveengine.v3_level3_artifacts import HarnessAssets
from evolveengine import v3_level3_scoring as business
from evolveengine.v3_level3_run import Run, WorkerResult
from evolveengine.v3_level3_source import SourceContract
from evolveengine.v3_level3_web_research import WebResearch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments' / 'spark26_gguf' / 'level3'))
import launch_live


def _make_targz(files: dict[str, bytes]) -> bytes:
    buf = BytesIO()
    with tarfile.open(fileobj=buf, mode='w:gz') as tf:
        for name, data in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, BytesIO(data))
    return buf.getvalue()


class MultiProviderWebResearchTests(unittest.TestCase):
    def test_exa_github_arxiv_and_repo_ref_resolution(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            assets = HarnessAssets(root / 'assets')
            wr = WebResearch(SimpleNamespace(), root / 'wr')

            # 1. Exa search with include_text persists page and returns identity
            exa_resp = json.dumps({
                'results': [{
                    'url': 'https://example.org/spec-decode',
                    'title': 'Fast Speculative Decoding',
                    'highlights': ['Multi-token verification amortizes weight reads.'],
                    'text': 'Full paper body on speculative decoding and tree attention.',
                    'publishedDate': '2026-01-15',
                }]
            }).encode()
            with patch.dict(os.environ, {'EXA_API_KEY': 'test-exa-key-12345'}), \
                 patch('evolveengine.v3_level3_web_research._direct_https_get', return_value=(exa_resp, 'application/json')):
                res = wr.search('speculative decoding gb10', count=5, provider='auto', include_text=True)
            self.assertEqual(res['provider'], 'exa')
            self.assertEqual(len(res['results']), 1)
            ident = res['results'][0]['identity']
            page = wr.read(ident, 0)
            self.assertIn('Full paper body', page['text'])

            # 2. GitHub code search
            gh_resp = json.dumps({
                'total_count': 1,
                'items': [{
                    'html_url': 'https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/speculative/ngram_worker.py',
                    'path': 'python/sglang/srt/speculative/ngram_worker.py',
                    'repository': {'full_name': 'sgl-project/sglang'},
                    'text_matches': [{'fragment': 'def forward_batch_speculative_generation'}],
                }]
            }).encode()
            with patch('evolveengine.v3_level3_web_research._direct_https_get', return_value=(gh_resp, 'application/json')):
                gres = wr.search('forward_batch_speculative_generation repo:sgl-project/sglang', provider='github', github_type='code')
            self.assertEqual(gres['provider'], 'github:code')
            self.assertEqual(gres['results'][0]['repo'], 'sgl-project/sglang')

            # 3. arXiv Atom XML search
            arxiv_xml = b'''<?xml version="1.0" encoding="UTF-8"?>
            <feed xmlns="http://www.w3.org/2005/Atom">
              <entry>
                <id>http://arxiv.org/abs/2501.01234v1</id>
                <title>EAGLE-3: Scaling Speculative Sampling</title>
                <summary>Direct feature prediction improves acceptance length.</summary>
                <published>2025-01-03T00:00:00Z</published>
                <author><name>Alice Researcher</name></author>
              </entry>
            </feed>'''
            with patch('evolveengine.v3_level3_web_research._direct_https_get', return_value=(arxiv_xml, 'application/atom+xml')):
                ares = wr.search('EAGLE speculative sampling', provider='arxiv', count=3)
            self.assertEqual(ares['provider'], 'arxiv')
            self.assertEqual(ares['results'][0]['arxiv_id'], '2501.01234v1')

            # 4. research_repo resolving branch ref -> 40-hex commit SHA
            sha = 'a' * 40
            gh_tar = _make_targz({f'owner-repo-{sha}/src/demo.py': b'print(1)\n'})
            calls = []
            def _fake_get(url, max_bytes, **kwargs):
                calls.append(url)
                if 'api.github.com/repos/' in url:
                    return json.dumps({'sha': sha}).encode(), 'application/json'
                return gh_tar, 'application/gzip'
            with patch('evolveengine.v3_level3_web_research._direct_https_get', side_effect=_fake_get):
                meta = wr.repo('owner/repo', ref='main', artifact_store=assets)
            self.assertEqual(meta['commit'], sha)
            self.assertEqual(meta['file_count'], 1)
            self.assertTrue(any('commits/main' in u for u in calls))

    def test_fetch_fallback_exa_to_direct(self):
        with TemporaryDirectory() as tmp:
            wr = WebResearch(SimpleNamespace(), Path(tmp) / 'wr')
            html = b'<html><head><title>Doc Title</title></head><body><p>Useful kernel notes.</p></body></html>'
            def _fake_get(url, max_bytes, **kwargs):
                if 'api.exa.ai/contents' in url:
                    raise ValueError('simulated exa miss')
                return html, 'text/html; charset=utf-8'
            with patch.dict(os.environ, {'EXA_API_KEY': 'test-exa-key-12345', 'EE_RESEARCH_PROXY': 'http://127.0.0.1:7890'}), \
                 patch('evolveengine.v3_level3_web_research._direct_https_get', side_effect=_fake_get):
                page = wr.fetch('https://docs.example.org/kernels')
            self.assertEqual(page['provider'], 'direct')
            self.assertIn('Useful kernel notes.', page['text'])


class ConcurrentResearchAndPromptTests(unittest.TestCase):
    def test_research_and_host_ops_do_not_hit_worker_busy_during_gpu_job(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            contract = SourceContract({'python/sglang/srt/engine.py': b'x = 1\n'})
            e0 = contract.from_args({'files': {}})
            runtime = dict(pi_image='a' * 64, package_lock_sha='b' * 64, runner_sha='c' * 64,
                           base_config_sha='d' * 64, node_version='24.13.0', pi_version='1.5.2')
            pol_v3 = business.natural_policy(
                'a' * 64, 'b' * 64,
                dict.fromkeys(business.WORKBUDDY_V2_WEIGHTS, 0.02),
                chat_corpus='c' * 64,
                version=business.WORKBUDDY_V3_2_VERSION,
                scene_precision_targets=dict.fromkeys(business.WORKBUDDY_V2_PRIMARY_SCENES, 1.02),
                guardrail_envelope=dict.fromkeys(business.GUARDRAIL_KEYS_V3, 0.05),
            )
            started = Event()
            release = Event()

            class _SlowWorker:
                def __call__(self, operation, engine, build, cap):
                    started.set()
                    release.wait(5)
                    return WorkerResult(engine=engine.digest, operation=operation, status='built',
                                        node_ms=100, build=None, evidence='e' * 64,
                                        data={'deployment': 'd' * 64, 'environment_sha256': '1' * 64,
                                              'build_mode': 'incremental', 'runtime': {'argv': []}})
                def verify(self, result):
                    return True

            wr = WebResearch(SimpleNamespace(), root / 'wr')
            from evolveengine.journal import Journal
            from evolveengine.v3_harness import Lineage
            with Journal(root / 'run' / 'trajectory.sqlite3', external_serialization=True) as journal:
                lineage = Lineage(root / 'run' / 'harness-lineage', runtime)
                lineage.initialize(Snapshot.make({}, {'prompts': [], 'skills': [], 'extensions': [], 'workflows': [], 'memory': []}, runtime))
                l3 = Run(
                    journal, contract, lineage, _SlowWorker(), None,
                    node_ms=100000, calls=20,
                    reservations={'develop_build': 10000, 'develop_quality': 10000, 'develop_measure': 10000},
                    research=wr, scoring=pol_v3, paired_timing=True,
                )
                l3.e0 = e0
                l3.engines[e0.digest] = e0
                state = SimpleNamespace(engine=SimpleNamespace(engine=e0.digest), wip=None)
                with l3.handler(1, state) as dispatch:
                    code, job = dispatch('submit_job', {'operation': 'develop_build', 'arguments': {'engine': e0.digest}})
                    self.assertEqual(code, 202)
                    self.assertTrue(started.wait(2))

                    # Concurrent non-GPU host & research RPCs succeed while GPU job is running
                    exa_resp = json.dumps({'results': [{'url': 'https://example.org/a', 'title': 'A', 'highlights': ['hi']}]}).encode()
                    with patch.dict(os.environ, {'EXA_API_KEY': 'test-exa-key-12345'}), \
                         patch('evolveengine.v3_level3_web_research._direct_https_get', return_value=(exa_resp, 'application/json')):
                        sc, sres = dispatch('research_search', {'query': 'fa4 sm120', 'count': 3})
                    self.assertEqual(sc, 200)
                    self.assertEqual(sres['provider'], 'exa')

                    fc, fres = dispatch('facts', {})
                    self.assertEqual(fc, 200)
                    self.assertTrue(fres['research_guide']['concurrent_with_gpu_jobs'])

                    pc, pres = dispatch('python_syntax_check', {'files': {'a.py': 'x = 1\n'}})
                    self.assertEqual(pc, 200)
                    self.assertTrue(pres['ok'])

                    # GPU worker ops and state transitions remain serialized
                    bc, bres = dispatch('develop_build', {'engine': e0.digest})
                    self.assertEqual((bc, bres['status']), (409, 'worker_busy'))
                    hc, hres = dispatch('save_checkpoint', {'engine': e0.digest})
                    self.assertEqual((hc, hres['status']), (409, 'worker_busy'))

                    release.set()
                    wc, wres = dispatch('job_wait', {'job': job['job'], 'timeout_seconds': 5})
                    self.assertEqual((wc, wres['status']), (200, 'settled'), f'wres={wres}')

    def test_v32_system_prompt_is_natural_and_synchronized(self):
        cfg = {
            'policy': 'objective_v1',
            'scoring': business.WORKBUDDY_V3_2_VERSION,
            'research': launch_live.OPEN_RESEARCH,
            'weight_audit': launch_live.weights.BF16_POLICY,
            'termination': {'continuous_exploration': True},
            'registered_scoring': business.natural_policy(
                'a' * 64, 'b' * 64,
                dict.fromkeys(business.WORKBUDDY_V2_WEIGHTS, 0.02),
                chat_corpus='c' * 64,
                version=business.WORKBUDDY_V3_2_VERSION,
                scene_precision_targets=dict.fromkeys(business.WORKBUDDY_V2_PRIMARY_SCENES, 1.02),
                guardrail_envelope=dict.fromkeys(business.GUARDRAIL_KEYS_V3, 0.05),
            ),
        }
        prompt = launch_live.system_for(cfg)
        self.assertIn('W1–W5', prompt)
        self.assertIn('research_search', prompt)
        self.assertIn('research_read', prompt)
        self.assertIn('research_paper', prompt)
        self.assertIn('research_repo', prompt)
        self.assertIn('asset_fetch', prompt)
        self.assertIn('native internet tools', prompt)
        self.assertIn('Research tools and GPU experiments operate independently', prompt)
        self.assertIn('Worker and GPU scoring containers remain strictly network-isolated', prompt)
        for stale in ('W1–W4', 'fresh E0 timing arm', 'GGUF Q8_0', 'mismatched greedy',
                      'All containers remain network-isolated; only the host broker',
                      'upgraded', 'previously broken'):
            self.assertNotIn(stale, prompt)

    def test_stalled_tool_no_false_positive_after_long_worker_job_wait(self):
        from evolveengine.v3_runner import Gateway

        worker_running = [True]
        def handler(op, args):
            return 200, {}
        handler.worker_active = lambda: worker_running[0]
        gw = Gateway(provider=None, handler=handler)
        gw.active_tool = (1, 100.0)

        # While worker is active for 756s (>360s watchdog), stalled_tool stays False
        with patch('evolveengine.v3_runner.time.monotonic', return_value=855.0):
            self.assertFalse(gw.stalled_tool(360))

        # The millisecond worker finishes (before job_wait clears active_tool), must NOT false-positive
        worker_running[0] = False
        with patch('evolveengine.v3_runner.time.monotonic', return_value=856.0):
            self.assertFalse(gw.stalled_tool(360))

        # If the tool genuinely hangs for 360s *after* the worker finished, watchdog still fires
        with patch('evolveengine.v3_runner.time.monotonic', return_value=1216.0):
            self.assertTrue(gw.stalled_tool(360))


if __name__ == '__main__':
    unittest.main()
