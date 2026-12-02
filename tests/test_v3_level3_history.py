"""Tests for generic, immutable, redacted HistoricalArchive and cross-run chaining."""
from base64 import b64encode
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from evolveengine import observatory_data, v3_level3_scoring as business
from evolveengine.v3_harness import canonical, digest
from evolveengine.v3_level3_history import (
    HistoricalArchive,
    discover_ancestor_runs,
    is_archive_eligible,
    sanitize_obj,
    sanitize_text,
)
from evolveengine.v3_level3_run import CORE, EMPTY, WorkerResult, explore
from evolveengine.v3_level3_source import SourceContract
from evolveengine.v3_level3_trace import TraceRecorder
from evolveengine.v3_provider import MeteredLimits
from tests.test_v3_level3_wbv3 import WorkBuddyV31NormalizedW4E2ETests


def _l3_launch_live():
    l3_dir = Path(__file__).resolve().parents[1] / 'experiments/spark26_gguf/level3'
    if str(l3_dir) not in sys.path:
        sys.path.insert(0, str(l3_dir))
    import launch_live
    return launch_live


class HistoricalArchiveSecurityAndLifecycleTests(TestCase):
    def test_redaction_scrubs_secrets_host_paths_ips_and_judge_internals(self):
        raw = (
            'DEEPSEEK_API_KEY=sk-1234567890abcdefghij Bearer tok_abcdefghijklmnopqrst '
            'host=/home/tier/.local/share/EvolveEngine/runs/wbv3-current '
            'tmp=/var/tmp/ee-worker-01 ip=192.168.31.216 win=C:\\Users\\rog\\secret.txt '
            'keep=/scratch/harness/NOTES.md model=/model/config.json src=python/sglang/srt/engine.py'
        )
        cleaned = sanitize_text(raw)
        for forbidden in ('sk-1234567890', 'tok_abcdef', '/home/tier', '/var/tmp/ee', '192.168.31.216', 'C:\\Users\\rog'):
            self.assertNotIn(forbidden, cleaned)
        for preserved in ('/scratch/harness/NOTES.md', '/model/config.json', 'python/sglang/srt/engine.py'):
            self.assertIn(preserved, cleaned)

        obj = sanitize_obj({
            'ok': 'value',
            '_private_replay': {'secret_tokens': [1, 2, 3]},
            'password': 'supersecretpassword',
            'nested': {'authorization': 'Bearer xyz1234567890123456', 'safe': 42},
        })
        self.assertNotIn('_private_replay', obj)
        self.assertNotIn('password', obj)
        self.assertNotIn('authorization', obj['nested'])
        self.assertEqual(obj['nested']['safe'], 42)

    def test_holdout_and_sealed_runs_are_refused_fail_closed(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. Eligible engineering run
            ok_run = root / 'eng-ok'
            ok_run.mkdir()
            (ok_run / 'registration.json').write_bytes(canonical(dict(
                scope='one_engineering_exploration_without_holdout',
                full_acceptance=False,
                holdout_review_sha256=None,
            )))
            self.assertTrue(is_archive_eligible(ok_run))

            # 2. Full acceptance / holdout run -> REFUSED
            hold_run = root / 'holdout-run'
            hold_run.mkdir()
            (hold_run / 'registration.json').write_bytes(canonical(dict(
                scope='one_exploration_not_w_or_b0_b2',
                full_acceptance=True,
                holdout_review_sha256='a' * 64,
            )))
            self.assertFalse(is_archive_eligible(hold_run))

            # 3. Released holdout settlement -> REFUSED
            rel_run = root / 'released-run'
            rel_run.mkdir()
            (rel_run / 'registration.json').write_bytes(canonical(dict(
                scope='one_engineering_exploration_without_holdout',
                full_acceptance=False,
                holdout_review_sha256=None,
            )))
            (rel_run / 'settlement.json').write_bytes(canonical(dict(holdout_released=True)))
            self.assertFalse(is_archive_eligible(rel_run))

    def test_multi_run_chain_search_diff_v3_vs_v31_and_external_infra_provenance(self):
        launch_live = _l3_launch_live()
        source = SourceContract({
            'python/sglang/srt/engine.py': b'def run():\n    return 0\n',
        })
        e0 = source.from_args({'files': {}})
        runtime = dict(pi_image='a' * 64, package_lock_sha='b' * 64, runner_sha='c' * 64,
                       base_config_sha='d' * 64, node_version='24.13.0', pi_version='1.5.2')
        pol_v3 = business.natural_policy(
            '1' * 64, 'b' * 64,
            dict.fromkeys(business.WORKBUDDY_V2_WEIGHTS, 0.02),
            chat_corpus='c' * 64,
            version=business.WORKBUDDY_V3_VERSION,
            scene_precision_targets=dict.fromkeys(business.WORKBUDDY_V2_PRIMARY_SCENES, 1.02),
            guardrail_envelope=dict(w4_cold_e2e=0.12, g64k_ttft=0.05, g64k_decode=0.05, chunk_p95=0.05),
        )
        pol_v3_1 = business.natural_policy(
            '2' * 64, 'b' * 64,
            dict.fromkeys(business.WORKBUDDY_V2_WEIGHTS, 0.02),
            chat_corpus='c' * 64,
            version=business.WORKBUDDY_V3_1_VERSION,
            scene_precision_targets=dict.fromkeys(business.WORKBUDDY_V2_PRIMARY_SCENES, 1.02),
            guardrail_envelope=dict(w4_cold_e2e=0.015, g64k_ttft=0.05, g64k_decode=0.05, chunk_p95=0.05),
        )
        e0_p1 = WorkBuddyV31NormalizedW4E2ETests._make_w4_arm(
            [
                [(120.0, 20.0, 1400, 'stop'), (122.0, 20.0, 1400, 'stop')],
                [(121.0, 20.0, 1400, 'stop'), (119.0, 20.0, 1400, 'stop')],
                [(120.0, 20.0, 1400, 'stop'), (121.0, 20.0, 1400, 'stop')],
            ],
            pair=1,
        )
        e0_p2 = WorkBuddyV31NormalizedW4E2ETests._make_w4_arm(
            [
                [(120.0, 20.0, 2048, 'length'), (122.0, 20.0, 2048, 'length')],
                [(121.0, 20.0, 2048, 'length'), (119.0, 20.0, 2048, 'length')],
                [(120.0, 20.0, 2048, 'length'), (121.0, 20.0, 2048, 'length')],
            ],
            pair=2,
        )
        frozen_refs = {
            1: WorkerResult(engine=e0.digest, operation='develop_measure', status='observed',
                            node_ms=10, build=None, evidence='1' * 64, data=e0_p1),
            2: WorkerResult(engine=e0.digest, operation='develop_measure', status='observed',
                            node_ms=10, build=None, evidence='2' * 64, data=e0_p2),
        }

        class StubWorker:
            verify = staticmethod(lambda _: True)

            def __call__(self, op, engine, build, cap):
                if op == 'develop_build':
                    return WorkerResult(engine=engine.digest, operation=op, status='built', node_ms=10,
                                        build=None, evidence=digest(f'b-{engine.digest}'.encode()),
                                        data={'build_mode': 'independent_cold'})
                if op == 'develop_quality':
                    return WorkerResult(engine=engine.digest, operation=op, status='valid', node_ms=10,
                                        build=build.evidence, evidence=digest(f'q-{engine.digest}'.encode()),
                                        data={'case_outcomes': {'numeric_32': 'pass'}})
                raise AssertionError(op)

            def diagnose(self, engine, build, source_code, cap):
                out = 'NGRAM_MICROBENCH_RESULT: accept_rate=0.61 speedup=1.52x\n'
                return WorkerResult(
                    engine=engine.digest, operation='develop_diagnostic', status='completed_non_scoring',
                    node_ms=10, build=build.evidence, evidence=digest(f'd-{engine.digest}'.encode()),
                    data={
                        'stdout': out,
                        'stdout_bytes': len(out),
                        'stdout_sha256': digest(out.encode()),
                        'script_sha256': digest(source_code.encode()),
                        'non_scoring': True,
                    },
                )

            def profile(self, engine, build, cap, workload):
                return WorkerResult(
                    engine=engine.digest, operation='develop_profile', status='completed_non_scoring',
                    node_ms=10, build=build.evidence, evidence=digest(f'p-{engine.digest}'.encode()),
                    data={
                        'non_scoring': True,
                        'wave_summary': {'scenes': {'W3': {'active_decode_mean': 7.5, 'chunk_p95_ms': 28.4}}},
                        'artifacts': [{'kind': 'nsys_sqlite', 'name': 'trace.sqlite', 'bytes': 1000, 'sha256': 'a' * 64}],
                    },
                )

            def measure(self, engine, build, cap, pair_index, *, verify_replay=True):
                # Pair 1 outputs 2048 vs E0 1400 (raw E2E 0.68x < floor 0.886 -> v3 fails/inconclusive, v3.1 normalized ~1.02x!)
                # Pair 2 outputs 1400 vs E0 2048 (raw E2E 1.46x -> huge raw spread, tight normalized ~1.02x!)
                toks = 2048 if pair_index == 1 else 1400
                fin = 'length' if toks == 2048 else 'stop'
                arm = WorkBuddyV31NormalizedW4E2ETests._make_w4_arm(
                    [
                        [(118.0, 19.6, toks, fin), (120.0, 19.6, toks, fin)],
                        [(119.0, 19.6, toks, fin), (118.0, 19.6, toks, fin)],
                        [(118.0, 19.6, toks, fin), (119.0, 19.6, toks, fin)],
                    ],
                    pair=pair_index,
                    scale=1.02,
                )
                arm['_private_replay'] = {'leaked_judge_secret': 'MUST_NEVER_APPEAR'}
                if not verify_replay:
                    arm['output_authentication'] = {'method': 'independent_same_engine_replay', 'status': 'deferred_to_confirmation'}
                return WorkerResult(
                    engine=engine.digest, operation='develop_measure', status='observed',
                    node_ms=10, build=build.evidence,
                    evidence=digest(f'm-{engine.digest}-{pair_index}-{verify_replay}'.encode()),
                    data=arm,
                )

            independent_build = lambda self, engine, cap: self('develop_build', engine, None, cap)

        proofs = dict(isolated_state_removed=True, socket_removed=True, unchanged_install=True,
                      relay_settled=True, pi_reader_settled=True)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # === RUN 1 (legacy v3) ===
            run1_root = root / 'wbv3-run1'
            run1_root.mkdir()
            (run1_root / 'registration.json').write_bytes(canonical(dict(
                scope='one_engineering_exploration_without_holdout',
                full_acceptance=False,
                holdout_review_sha256=None,
                business_scoring=pol_v3,
                frozen_e0_references={str(k): {
                    'engine': v.engine, 'operation': v.operation, 'status': v.status,
                    'node_ms': v.node_ms, 'build': v.build, 'evidence': v.evidence, 'data': v.data,
                } for k, v in frozen_refs.items()},
            )))
            trace1 = TraceRecorder(run1_root / 'trace', started_utc_ns=1_000_000_000)
            cand_ids = {}

            def launcher_run1(engine, snapshot, prompt, gate, **_):
                # Record a system message (must NEVER appear in history) + a scratch note write + Nsight artifact_query + handoff stop summary
                trace1.record_pi_event(segment=1, utc_ns=1_000_001_000, row={
                    'type': 'message_end', 'message': {'role': 'system', 'content': [{'type': 'text', 'text': 'INTERNAL_SYSTEM_SECRET_XYZ'}]},
                })
                trace1.record_pi_event(segment=1, utc_ns=1_000_002_000, row={
                    'type': 'tool_execution_start', 'toolName': 'write', 'toolCallId': 't_note_1',
                    'args': {'path': '/scratch/harness/NOTES.md', 'content': '# NGRAM Research Notes\nNGRAM weight-free decoding gave +50% on W1.\nHost leak test: /home/tier/secret sk-secretkey1234567890\n'},
                })
                trace1.record_pi_event(segment=1, utc_ns=1_000_003_000, row={
                    'type': 'tool_execution_start', 'toolName': 'ee_rpc', 'toolCallId': 't_aq_1',
                    'args': {'operation': 'artifact_query', 'arguments': {'view': 'kernels', 'identity': 'a' * 64, 'limit': 20}},
                })
                trace1.record_pi_event(segment=1, utc_ns=1_000_004_000, row={
                    'type': 'tool_execution_end', 'toolName': 'ee_rpc', 'toolCallId': 't_aq_1', 'isError': False,
                    'result': {'content': [{'type': 'text', 'text': json.dumps({
                        'status': 200,
                        'result': {'identity': 'a' * 64, 'offset': 0, 'kernels': [{'name': 'gemv_bf16_kernel', 'calls': 1024, 'device_ns': 999999}]},
                    })}]},
                })
                trace1.record_pi_event(segment=1, utc_ns=1_000_005_000, row={
                    'type': 'message_end',
                    'message': {'role': 'assistant', 'stopReason': 'stop', 'content': [{'type': 'text', 'text': 'Segment 1 complete: tested GEMV and weight-free NGRAM speculative decoding with full measurements and profiling.'}]},
                })

                # Submit candidate 1 (GEMV), build, quality, confirm (2 pairs under v3 -> wide raw E2E)
                st, b = gate.dispatch('/rpc/candidate_submit', canonical({
                    'files': {'ee_runtime.json': '{\n  "bf16-gemm-backend": "gemv"\n}\n'},
                }), None)[::2]
                self.assertEqual(st, 200)
                c_gemv = json.loads(b)['engine']
                cand_ids['gemv'] = c_gemv
                self.assertEqual(gate.dispatch('/rpc/develop_build', canonical({'engine': c_gemv}), None)[0], 200)
                self.assertEqual(gate.dispatch('/rpc/develop_quality', canonical({'engine': c_gemv}), None)[0], 200)
                self.assertEqual(gate.dispatch('/rpc/confirm_performance', canonical({'engine': c_gemv}), None)[0], 200)
                self.assertEqual(gate.dispatch('/rpc/develop_profile', canonical({'engine': c_gemv, 'scenes': ['W3']}), None)[0], 200)

                # Submit candidate 2 (NGRAM child of GEMV) with Python code edit + diagnostic
                st2, b2 = gate.dispatch('/rpc/candidate_submit', canonical({
                    'parent': c_gemv,
                    'files': {
                        'ee_runtime.json': '{\n  "bf16-gemm-backend": "gemv",\n  "speculative-algorithm": "NGRAM"\n}\n',
                        'python/sglang/srt/engine.py': 'def run():\n    return 42  # ngram tweak\n',
                    },
                }), None)[::2]
                self.assertEqual(st2, 200)
                c_ngram = json.loads(b2)['engine']
                cand_ids['ngram'] = c_ngram
                self.assertEqual(gate.dispatch('/rpc/develop_build', canonical({'engine': c_ngram}), None)[0], 200)
                self.assertEqual(gate.dispatch('/rpc/develop_quality', canonical({'engine': c_ngram}), None)[0], 200)
                self.assertEqual(gate.dispatch('/rpc/diagnostic_submit', canonical({'engine': c_ngram, 'source': 'print("ngram")'}), None)[0], 200)

                self.assertEqual(gate.dispatch('/rpc/save_checkpoint', canonical({'engine': c_gemv, 'wip': c_ngram}), None)[0], 200)
                return dict(proofs, pi_exit=1, pi_errors=0)

            lease_stub = lambda limits, seg, frags: SimpleNamespace(rows=[], rejections=[], latest_rejection=None, spent_input=0, spent_output=0)
            explore(
                run1_root / 'run', source, StubWorker(), launcher_run1, lease_stub, runtime, 'prompt',
                MeteredLimits(None, None, None, None, 393216), node_ms=None, calls=None,
                reservations=dict.fromkeys(CORE | {'develop_profile', 'develop_diagnostic'}, 100),
                bootstrap_measure=True, paired_timing=True, scoring=pol_v3, continuous=True,
                frozen_e0_references=frozen_refs, trace_dir=run1_root / 'trace', current_run_id='wbv3-run1',
            )
            trace1.close(timeout=2.0)

            # === RUN 2 (resumed under v3.1 with external infrastructure notice!) ===
            cp1_name = (run1_root / 'run/checkpoint-exports/latest').read_text().strip()
            cp1_path = run1_root / 'run/checkpoint-exports' / cp1_name
            seed1, resume1 = launch_live.load_seed(
                {'checkpoint': {'path': str(cp1_path), 'sha256': digest(cp1_path.read_bytes())}, 'engine': cand_ids['gemv']},
                source, runtime,
            )
            self.assertEqual([p.name for p in resume1['history_roots']], ['wbv3-run1'])

            notice = dict(
                actor='operator_protocol_update',
                summary_text='Upgraded to v3.1 and added read-only Historical Archive.',
                infrastructure_updates=dict(
                    actor='operator_infrastructure_update',
                    provenance='external_operator_not_agent_harness',
                    changes=['harness_submit docs & errors', 'read-only Historical Archive RPCs'],
                ),
            )
            run2_root = root / 'wbv3-run2'
            run2_root.mkdir()
            (run2_root / 'worker-operations').mkdir()
            (run2_root / 'registration.json').write_bytes(canonical(dict(
                scope='one_engineering_exploration_without_holdout',
                full_acceptance=False,
                holdout_review_sha256=None,
                business_scoring=pol_v3_1,
                frozen_e0_references={str(k): {
                    'engine': v.engine, 'operation': v.operation, 'status': v.status,
                    'node_ms': v.node_ms, 'build': v.build, 'evidence': v.evidence, 'data': v.data,
                } for k, v in frozen_refs.items()},
            )))
            checked = {}

            def launcher_run2(engine, snapshot, prompt, gate, **_):
                # 1. facts includes compact history_archive summary
                st, bf = gate.dispatch('/rpc/facts', b'{}', None)[::2]
                self.assertEqual(st, 200)
                f = json.loads(bf)
                self.assertIn('history_archive', f)
                self.assertGreaterEqual(f['history_archive']['total_jobs'], 10)

                # 2. history_list(runs) and history_list(jobs) cover ALL prior Run 1 jobs
                st, b_runs = gate.dispatch('/rpc/history_list', canonical({'kind': 'runs'}), None)[::2]
                self.assertEqual(st, 200)
                runs_data = json.loads(b_runs)
                self.assertEqual([r['run_id'] for r in runs_data['items']], ['wbv3-run1', 'wbv3-run2'])

                st, b_jobs = gate.dispatch('/rpc/history_list', canonical({'kind': 'jobs', 'run_id': 'wbv3-run1', 'operation': 'develop_measure'}), None)[::2]
                self.assertEqual(st, 200)
                mjobs = json.loads(b_jobs)['items']
                self.assertEqual(len(mjobs), 2)
                # Strict v3 vs v3.1 separation!
                for mj in mjobs:
                    self.assertEqual(mj['recorded_protocol_version'], business.WORKBUDDY_V3_VERSION)
                    self.assertEqual(mj['recorded_build_summary']['recorded_protocol_version'], business.WORKBUDDY_V3_VERSION)
                    self.assertIn('current_protocol_rescore', mj)
                    rescore = mj['current_protocol_rescore']
                    self.assertEqual(rescore['protocol_version'], business.WORKBUDDY_V3_1_VERSION)
                    self.assertTrue(rescore['derived_offline_from_archived_receipts'])
                    self.assertTrue(rescore['does_not_overwrite_recorded_verdict'])
                    self.assertEqual(rescore['build_summary']['status'], 'eligible')

                # 3. history_read(job) must strip _private_replay!
                st, b_jread = gate.dispatch('/rpc/history_read', canonical({'kind': 'job', 'id': mjobs[0]['job_id']}), None)[::2]
                self.assertEqual(st, 200)
                jread = json.loads(b_jread)
                self.assertNotIn('MUST_NEVER_APPEAR', jread['text'])
                self.assertNotIn('_private_replay', jread['text'])

                # 4. history_search("NGRAM") finds scratch notes, engine, diagnostic stdout, and handoff summary — with secrets/host paths redacted!
                st, b_srch = gate.dispatch('/rpc/history_search', canonical({'query': 'NGRAM', 'scope': 'all'}), None)[::2]
                self.assertEqual(st, 200)
                srch = json.loads(b_srch)
                hit_kinds = {h['kind'] for h in srch['hits']}
                self.assertTrue({'note', 'engine', 'artifact'} <= hit_kinds, f'missing kinds: {hit_kinds}')
                note_hit = next(h for h in srch['hits'] if h['kind'] == 'note')
                st, b_nread = gate.dispatch('/rpc/history_read', canonical({'kind': 'note', 'id': note_hit['id']}), None)[::2]
                self.assertEqual(st, 200)
                nread = json.loads(b_nread)
                self.assertIn('NGRAM', nread['text'])
                self.assertNotIn('/home/tier', nread['text'])
                self.assertNotIn('sk-secretkey', nread['text'])

                # 5. System prompt secrets must NEVER appear in search!
                st, b_sys = gate.dispatch('/rpc/history_search', canonical({'query': 'INTERNAL_SYSTEM_SECRET_XYZ'}), None)[::2]
                self.assertEqual(st, 200)
                self.assertEqual(json.loads(b_sys)['total'], 0)

                # 6. engine_diff with 8-char prefix (vs parent and vs E0)
                st, b_diff = gate.dispatch('/rpc/engine_diff', canonical({'engine': cand_ids['ngram'][:10]}), None)[::2]
                self.assertEqual(st, 200)
                diff_doc = json.loads(b_diff)
                self.assertEqual(diff_doc['engine'], cand_ids['ngram'])
                self.assertEqual(diff_doc['base'], cand_ids['gemv'])
                self.assertIn('python/sglang/srt/engine.py', diff_doc['changed_files'])
                self.assertIn('return 42  # ngram tweak', diff_doc['diff'])
                self.assertEqual(diff_doc['ee_runtime']['speculative-algorithm'], 'NGRAM')

                # 7. history_artifact_read retrieves diagnostic stdout, profile wave_summary, and archived Nsight kernels!
                st, b_arts = gate.dispatch('/rpc/history_list', canonical({'kind': 'artifacts', 'run_id': 'wbv3-run1'}), None)[::2]
                self.assertEqual(st, 200)
                arts = json.loads(b_arts)['items']
                art_kinds = {a['kind'] for a in arts}
                self.assertTrue({'diagnostic_stdout', 'profile_wave_summary', 'trace_artifact_kernels'} <= art_kinds, art_kinds)

                kern_art = next(a for a in arts if a['kind'] == 'trace_artifact_kernels')
                st, b_k = gate.dispatch('/rpc/history_artifact_read', canonical({'identity': kern_art['identity']}), None)[::2]
                self.assertEqual(st, 200)
                self.assertIn('gemv_bf16_kernel', json.loads(b_k)['content'])

                ws_art = next(a for a in arts if a['kind'] == 'profile_wave_summary')
                st, b_w = gate.dispatch('/rpc/history_artifact_read', canonical({'identity': ws_art['identity']}), None)[::2]
                self.assertEqual(st, 200)
                self.assertIn('active_decode_mean', json.loads(b_w)['content'])

                # Save a Run 2 checkpoint so we can verify 3-generation chaining!
                self.assertEqual(gate.dispatch('/rpc/save_checkpoint', canonical({'engine': cand_ids['gemv']}), None)[0], 200)
                checked['ok'] = True
                return dict(proofs, pi_exit=1, pi_errors=0)

            res2 = explore(
                run2_root / 'run', source, StubWorker(), launcher_run2, lease_stub, runtime, 'prompt',
                MeteredLimits(None, None, None, None, 393216), node_ms=None, calls=None,
                reservations=dict.fromkeys(CORE | {'develop_profile', 'develop_diagnostic'}, 100),
                bootstrap_measure=True, paired_timing=True, scoring=pol_v3_1, continuous=True,
                seed_engine=seed1, resume=resume1, frozen_e0_references=frozen_refs,
                protocol_change_notice=notice, trace_dir=run2_root / 'trace', current_run_id='wbv3-run2',
            )
            self.assertTrue(checked.get('ok'))

            # Verify external_infrastructure_update event logged separately from agent harness & projected in Observatory
            infra_evs = [e for e in res2['events'] if e['operation'] == 'external_infrastructure_update']
            self.assertEqual(len(infra_evs), 1)
            self.assertEqual(infra_evs[0]['actor'], 'operator_infrastructure_update')
            self.assertEqual(infra_evs[0]['provenance'], 'external_operator_not_agent_harness')
            obs = observatory_data.local_run(run2_root, 'wbv3-run2')
            self.assertTrue(any(ev['kind'] == 'external_infrastructure_update' for ev in obs['events']))

            # === RUN 3 ancestor discovery: automatically inherits BOTH wbv3-run1 AND wbv3-run2! ===
            cp2_name = (run2_root / 'run/checkpoint-exports/latest').read_text().strip()
            cp2_path = run2_root / 'run/checkpoint-exports' / cp2_name
            ancestors = discover_ancestor_runs(cp2_path)
            self.assertEqual([p.name for p in ancestors], ['wbv3-run1', 'wbv3-run2'])
