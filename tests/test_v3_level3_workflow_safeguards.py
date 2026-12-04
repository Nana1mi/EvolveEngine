"""Verification & negative-control suite for:
- P0: No-op candidate_submit detection (changed_files_vs_parent, identical_to_parent, unreferenced new file warning)
- P0: Parent-relative vs_parent delta reporting in develop_screen / develop_measure / confirm_performance / observatory_data
- P0: Event-driven job_wait RPC (terminal-only wakeup, non-blocking concurrent RPCs, timeout, cancel, segment close)
- P0: Synchronized tool descriptions (v3_level3_rpc.mjs), system_for (launch_live.py), and facts (environment_facts)
- P1: Cross-Worker certified independent_cold build restoration via WorkerChannel + NativeWorker,
      preserved certified_runtime_reuse for pure ee_runtime.json children, and negative-control fallback
"""
from contextlib import closing
from dataclasses import asdict
import json
from pathlib import Path
from socket import socketpair
import sys
from tempfile import TemporaryDirectory
from threading import Event, Lock, Thread
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import patch
import unittest

from evolveengine import (
    observatory_data as obs_data,
    v3_level3_delivery as delivery,
    v3_level3_inherit as inherit,
    v3_level3_policy as conf_policy,
    v3_level3_scoring as business,
)
from evolveengine.v3_harness import canonical, digest
from evolveengine.v3_level3_build import NativeBuildBackend, SGLANG_ARCHIVE_SHA256, SGLANG_REVISION
from evolveengine.v3_level3_deploy import ServiceSpec
from evolveengine.v3_level3_run import WorkerResult, explore
from evolveengine.v3_level3_source import SourceContract
from evolveengine.v3_level3_worker import NativeWorker
from evolveengine.v3_level3_worker_channel import (
    ChannelIO,
    WorkerClient,
    WorkerLease,
    serve,
)
from evolveengine.v3_provider import MeteredLimits

_tests_dir = str(Path(__file__).resolve().parent)
if _tests_dir not in sys.path:
    sys.path.insert(0, _tests_dir)

from test_v3_level3_build import FILES, FakeExecutor, IMAGE, SMALL
from test_v3_level3_v32_inheritance import (
    CORPUS_SHA,
    ENV_A,
    ENV_B,
    FakeWorker,
    WORKLOAD_SHA,
    _frozen_e0_refs,
    _policy,
    _run_scripted_explore,
)


def _pipe_worker_client(contract, worker, e0, lease, lease_pin):
    client_sock, server_sock = socketpair()
    srv_io = ChannelIO(server_sock)

    srv_thread = Thread(
        target=serve,
        args=(srv_io, srv_io, contract, worker, lease_pin, lease),
        daemon=True,
    )
    srv_thread.start()
    client = WorkerClient.from_channel(client_sock, contract, lease_pin)

    def _cleanup():
        try:
            client.close()
        except Exception:
            pass
        for sock in (client_sock, server_sock):
            try:
                sock.close()
            except Exception:
                pass
        srv_thread.join(timeout=2)

    return client, _cleanup


class CandidateNoopAndVsParentTests(unittest.TestCase):
    def test_candidate_submit_noop_and_unreferenced_file_warnings(self):
        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            contract = SourceContract({
                'python/sglang/ops/existing_caller.py': b'def run():\n    return 1\n',
            })
            e0 = contract.from_args({'files': {}})
            parent_p1 = contract.from_args({'files': {'ee_runtime.json': '{"chunked-prefill-size": 2048}\n'}})
            w = FakeWorker(contract, env_sha=ENV_A, measure_profiles={
                parent_p1.digest: ({'W1': 1.19, 'W2': 1.55, 'W3': 1.01, 'W4_hot': 1.04, 'W4_cold': 1.54, 'W5': 0.994}, {'g64k_ttft': 1.29}),
            })
            frozen_refs = _frozen_e0_refs(e0.digest)
            results = {}

            def script(gateway, _engine):
                code, sub_p1 = gateway.dispatch('candidate_submit', {
                    'parent': e0.digest,
                    'files': {'ee_runtime.json': '{"chunked-prefill-size": 2048}\n'},
                })
                assert code == 200
                results['p1'] = sub_p1

                # Case 1: Exact duplicate submission -> identical_to_parent warning
                code, sub_dup = gateway.dispatch('candidate_submit', {
                    'parent': parent_p1.digest,
                    'files': {},
                })
                assert code == 200
                results['dup'] = sub_dup

                # Case 2: Reproduces 34a82594cba3 dead-code pattern (only a brand-new .py helper, zero caller/config edits)
                code, sub_unref = gateway.dispatch('candidate_submit', {
                    'parent': parent_p1.digest,
                    'files': {'python/sglang/kernels/ops/gemm/hopper_bf16_gemv_batched.py': 'def unused(): pass\n'},
                })
                assert code == 200
                results['unref'] = sub_unref

                # Case 3: Genuine modification to existing caller -> no warning
                code, sub_real = gateway.dispatch('candidate_submit', {
                    'parent': parent_p1.digest,
                    'files': {'python/sglang/ops/existing_caller.py': 'def run():\n    return 2\n'},
                })
                assert code == 200
                results['real'] = sub_real

                (root / 'run-noop' / 'run' / 'pause-after-segment').write_text('pause\n', encoding='utf-8')

            _run_scripted_explore(
                root / 'run-noop', contract, w,
                scoring=_policy(business.WORKBUDDY_V3_2_VERSION),
                confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
                frozen_refs=frozen_refs,
                script_fn=script,
            )

            # ee_runtime.json alone from E0 is a valid entrypoint (not flagged as dead helper file)
            self.assertEqual(results['p1']['changed_file_count_vs_parent'], 1)
            self.assertFalse(results['p1']['identical_to_parent'])
            self.assertNotIn('warning', results['p1'])

            self.assertTrue(results['dup']['identical_to_parent'])
            self.assertEqual(results['dup']['changed_file_count_vs_parent'], 0)
            self.assertIn('warning', results['dup'])
            self.assertIn('identical to parent', results['dup']['warning'].lower())

            self.assertFalse(results['unref']['identical_to_parent'])
            self.assertEqual(results['unref']['changed_files_vs_parent'],
                             ['python/sglang/kernels/ops/gemm/hopper_bf16_gemv_batched.py'])
            self.assertIn('warning', results['unref'])
            self.assertIn('zero modifications to existing callers', results['unref']['warning'].lower())

            self.assertFalse(results['real']['identical_to_parent'])
            self.assertEqual(results['real']['changed_files_vs_parent'], ['python/sglang/ops/existing_caller.py'])
            self.assertNotIn('warning', results['real'])

    def test_vs_parent_reported_across_screen_measure_confirm_and_observatory_preserving_delivery_parity(self):
        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            contract = SourceContract({'python/sglang/ops/a.py': b'X = 1\n'})
            e0 = contract.from_args({'files': {}})
            p1 = contract.from_args({'files': {'ee_runtime.json': '{"chunked-prefill-size": 2048}\n'}})
            c_noop = contract.from_args({
                'files': {'ee_runtime.json': '{"chunked-prefill-size": 2048}\n', 'python/sglang/ops/unused.py': 'Y = 1\n'},
            })
            profiles = {
                p1.digest: ({'W1': 1.19, 'W2': 1.55, 'W3': 1.01, 'W4_hot': 1.04, 'W4_cold': 1.55, 'W5': 0.994}, {'g64k_ttft': 1.29}),
                c_noop.digest: ({'W1': 1.192, 'W2': 1.56, 'W3': 1.01, 'W4_hot': 1.04, 'W4_cold': 1.55, 'W5': 0.996}, {'g64k_ttft': 1.29}),
            }
            w = FakeWorker(contract, env_sha=ENV_A, measure_profiles=profiles, sampling_decisions={
                (p1.digest, 'final_nomination'): 'pass',
                (c_noop.digest, 'final_nomination'): 'pass',
            })
            w.screen = lambda eng, build, cap, pair=1: w.measure(eng, build, cap, pair, verify_replay=False)
            # Adjust screen FakeWorker helper cleanly using WorkerResult completed_non_scoring
            def fake_screen(engine, build, cap, pair=1):
                sm, gm = profiles[engine.digest]
                from test_v3_level3_v32_inheritance import _make_measure_data, INPUTS_P1
                data = _make_measure_data(pair, INPUTS_P1, scene_mults=sm, g_mults=gm, verified_replay=False)
                data['non_scoring'] = True
                data['screen_mode'] = True
                ev = w._next_ev(('screen', engine.digest, build.evidence))
                wr = WorkerResult(engine=engine.digest, operation='develop_measure', status='completed_non_scoring',
                                  node_ms=50, build=build.evidence, evidence=ev, data=data)
                w.records[ev] = wr
                return wr
            w.screen = fake_screen

            frozen_refs = _frozen_e0_refs(e0.digest)
            captured = {}
            run_dir = root / 'run-vsparent'

            def script(gateway, _engine):
                gateway.dispatch('candidate_submit', {'parent': e0.digest, 'files': {'ee_runtime.json': '{"chunked-prefill-size": 2048}\n'}})
                gateway.dispatch('develop_build', {'engine': p1.digest})
                gateway.dispatch('develop_quality', {'engine': p1.digest})
                code, conf_p1 = gateway.dispatch('confirm_performance', {'engine': p1.digest})
                assert code == 200 and conf_p1['status'] == 'eligible'
                captured['conf_p1'] = conf_p1

                gateway.dispatch('candidate_submit', {'parent': p1.digest, 'files': {'python/sglang/ops/unused.py': 'Y = 1\n'}})
                gateway.dispatch('develop_build', {'engine': c_noop.digest})
                gateway.dispatch('develop_quality', {'engine': c_noop.digest})
                code, scr = gateway.dispatch('develop_screen', {'engine': c_noop.digest})
                assert code == 200
                captured['screen'] = scr
                code, meas = gateway.dispatch('develop_measure', {'engine': c_noop.digest})
                assert code == 200
                captured['measure'] = meas
                code, conf_c = gateway.dispatch('confirm_performance', {'engine': c_noop.digest})
                assert code == 200 and conf_c['status'] == 'eligible'
                captured['conf_c'] = conf_c

                code, fin = gateway.dispatch('finish_exploration', {'engine': c_noop.digest})
                assert code == 200, (code, fin)
                captured['finish'] = fin
                (run_dir / 'run' / 'pause-after-segment').write_text('pause\n', encoding='utf-8')

            res = _run_scripted_explore(
                run_dir, contract, w,
                scoring=_policy(business.WORKBUDDY_V3_2_VERSION),
                confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
                frozen_refs=frozen_refs,
                script_fn=script,
            )
            self.assertEqual(captured['conf_p1']['vs_parent']['parent_engine'], e0.digest)
            self.assertAlmostEqual(captured['conf_p1']['vs_parent']['weighted_score_vs_parent'],
                                   captured['conf_p1']['weighted_score'], places=6)

            for label, vp in (
                ('screen', captured['screen']['screen_vs_frozen_e0']['vs_parent']),
                ('measure', captured['measure']['performance']['vs_parent']),
                ('confirm', captured['conf_c']['vs_parent']),
            ):
                self.assertEqual(vp['parent_engine'], p1.digest, label)
                self.assertAlmostEqual(vp['weighted_score_vs_parent'],
                                       captured['conf_c']['weighted_score'] / captured['conf_p1']['weighted_score'],
                                       places=3, msg=label)
                # Near-0% true delta despite +17% vs E0!
                self.assertLess(abs(vp['delta_pct_vs_parent']), 1.0, label)

            # Observatory local_run() & stitch_runs() both project vs_parent onto build_summaries & points
            (run_dir / 'registration.json').write_text(json.dumps({
                'full_acceptance': False,
                'holdout_review_sha256': None,
                'scope': 'one_engineering_exploration_without_holdout',
                'approval_sha256': 'a' * 64,
                'business_scoring': _policy(business.WORKBUDDY_V3_2_VERSION),
                'confirmation_policy': conf_policy.resolve_confirmation_policy(conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1),
            }), encoding='utf-8')
            proj = obs_data.local_run(run_dir, 'run-vsparent')
            c_sum = next(s for s in proj['build_summaries'] if s['engine'] == c_noop.digest)
            self.assertEqual(c_sum['parent_engine'], p1.digest)
            self.assertIn('delta_pct_vs_parent', c_sum)
            self.assertLess(abs(c_sum['delta_pct_vs_parent']), 1.0)
            stitched = obs_data.stitch_runs([proj])
            s_c_sum = next(s for s in stitched['build_summaries'] if s['engine'] == c_noop.digest)
            self.assertAlmostEqual(s_c_sum['delta_pct_vs_parent'], c_sum['delta_pct_vs_parent'], places=6)

            # Export delivery parity (_same_measurement) stays strictly intact on stage_proposal score!
            self.assertEqual(len(res['stage_proposals']), 1)
            self.assertNotIn('vs_parent', res['stage_proposals'][0]['score'])


class EventDrivenJobWaitAndDocsTests(unittest.TestCase):
    def test_job_wait_wakes_only_on_terminal_completion_and_allows_concurrent_rpcs(self):
        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            contract = SourceContract({'python/sglang/ops/a.py': b'X = 1\n'})
            e0 = contract.from_args({'files': {}})
            c1 = contract.from_args({'files': {'ee_runtime.json': '{"chunked-prefill-size": 2048}\n'}})
            w = FakeWorker(contract, env_sha=ENV_A, measure_profiles={
                c1.digest: ({'W1': 1.15, 'W2': 1.40, 'W3': 1.01, 'W4_hot': 1.03, 'W4_cold': 1.40, 'W5': 0.995}, {'g64k_ttft': 1.20}),
            }, sampling_decisions={(c1.digest, 'final_nomination'): 'pass'})

            pair1_done = Event()
            allow_pair2 = Event()
            orig_measure = w.measure

            def gated_measure(engine, build, cap, pair_index, *, verify_replay=True):
                res = orig_measure(engine, build, cap, pair_index, verify_replay=verify_replay)
                if engine.digest == c1.digest and pair_index == 1:
                    pair1_done.set()
                    assert allow_pair2.wait(timeout=5)
                return res

            w.measure = gated_measure
            frozen_refs = _frozen_e0_refs(e0.digest)
            observed = {}

            def script(gateway, _engine):
                gateway.dispatch('candidate_submit', {'parent': e0.digest, 'files': {'ee_runtime.json': '{"chunked-prefill-size": 2048}\n'}})
                gateway.dispatch('develop_build', {'engine': c1.digest})
                gateway.dispatch('develop_quality', {'engine': c1.digest})

                code, sub = gateway.dispatch('submit_job', {'operation': 'confirm_performance', 'arguments': {'engine': c1.digest}})
                assert code == 202
                job_id = sub['job']

                # Start job_wait in another client thread before Pair 1 completes
                wait_holder = {}
                def run_wait():
                    t0 = monotonic()
                    c_w, r_w = gateway.dispatch('job_wait', {'job': job_id, 'timeout_seconds': 10})
                    wait_holder['elapsed'] = monotonic() - t0
                    wait_holder['code'] = c_w
                    wait_holder['resp'] = r_w

                wt = Thread(target=run_wait)
                wt.start()

                # Wait until Pair 1 has settled (worker_settled fired cleanly inside confirm_performance)
                assert pair1_done.wait(timeout=5)
                sleep(0.05)
                # CRITICAL CHECK 1: Intermediate worker_settled did NOT wake job_wait prematurely!
                assert wt.is_alive()
                # CRITICAL CHECK 2: Concurrent non-worker RPCs remain responsive (dispatch lock NOT held by job_wait!)
                t_conc = monotonic()
                c_h, _ = gateway.dispatch('history_list', {})
                c_sub, _ = gateway.dispatch('candidate_submit', {'parent': e0.digest, 'files': {'ee_runtime.json': '{"max-running-requests": 32}\n'}})
                c_j, j_st = gateway.dispatch('job_status', {'job': job_id})
                observed['concurrent_latency'] = monotonic() - t_conc
                assert c_h == 200 and c_sub == 200 and c_j == 200 and j_st['status'] == 'running'

                # Release Pair 2 so confirm_performance finishes -> job_wait must wake immediately
                allow_pair2.set()
                wt.join(timeout=5)
                assert not wt.is_alive()
                observed['wait'] = wait_holder

                # Test timeout expiry while another background job runs
                c2 = contract.from_args({'files': {'ee_runtime.json': '{"chunked-prefill-size": 4096}\n'}})
                orig_build = FakeWorker.__call__
                slow_release = Event()
                def slow_build(self_w, op, engine, build, cap):
                    if op == 'develop_build' and engine.digest == c2.digest:
                        slow_release.wait(timeout=5)
                    return orig_build(self_w, op, engine, build, cap)
                gateway.dispatch('candidate_submit', {'parent': e0.digest, 'files': {'ee_runtime.json': '{"chunked-prefill-size": 4096}\n'}})
                with patch.object(FakeWorker, '__call__', slow_build):
                    c_s2, sub2 = gateway.dispatch('submit_job', {'operation': 'develop_build', 'arguments': {'engine': c2.digest}})
                    assert c_s2 == 202
                    c_to, r_to = gateway.dispatch('job_wait', {'job': sub2['job'], 'timeout_seconds': 0.05})
                    observed['timeout'] = (c_to, r_to)
                    slow_release.set()
                    c_fin_wait, r_fin_wait = gateway.dispatch('job_wait', {'job': sub2['job'], 'timeout_seconds': 5})
                    observed['after_timeout_wait'] = (c_fin_wait, r_fin_wait)

                (root / 'run-jobwait' / 'run' / 'pause-after-segment').write_text('pause\n', encoding='utf-8')

            _run_scripted_explore(
                root / 'run-jobwait', contract, w,
                scoring=_policy(business.WORKBUDDY_V3_2_VERSION),
                confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
                frozen_refs=frozen_refs,
                script_fn=script,
            )
            self.assertLess(observed['concurrent_latency'], 0.25)
            self.assertEqual(observed['wait']['code'], 200)
            self.assertEqual(observed['wait']['resp']['status'], 'settled')
            self.assertFalse(observed['wait']['resp']['timed_out'])
            self.assertFalse(observed['wait']['resp']['segment_closed'])
            self.assertEqual(observed['wait']['resp']['result']['status'], 'eligible')

            self.assertEqual(observed['timeout'][0], 200)
            self.assertEqual(observed['timeout'][1]['status'], 'running')
            self.assertTrue(observed['timeout'][1]['timed_out'])
            self.assertFalse(observed['timeout'][1]['segment_closed'])

            self.assertEqual(observed['after_timeout_wait'][1]['status'], 'settled')
            self.assertFalse(observed['after_timeout_wait'][1]['timed_out'])

    def test_job_wait_wakes_on_cancel_and_segment_close(self):
        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            contract = SourceContract({'python/sglang/ops/a.py': b'X = 1\n'})
            e0 = contract.from_args({'files': {}})
            c1 = contract.from_args({'files': {'ee_runtime.json': '{"chunked-prefill-size": 2048}\n'}})
            w = FakeWorker(contract, env_sha=ENV_A, measure_profiles={
                c1.digest: ({'W1': 1.15, 'W2': 1.40, 'W3': 1.01, 'W4_hot': 1.03, 'W4_cold': 1.40, 'W5': 0.995}, {'g64k_ttft': 1.20}),
            })
            started = Event()
            allow_pair1 = Event()
            orig_measure = w.measure

            def slow_measure(engine, build, cap, pair_index, *, verify_replay=True):
                if engine.digest == c1.digest and pair_index == 1:
                    started.set()
                    allow_pair1.wait(timeout=5)
                return orig_measure(engine, build, cap, pair_index, verify_replay=verify_replay)
            w.measure = slow_measure
            frozen_refs = _frozen_e0_refs(e0.digest)
            res_holder = {}

            def script(gateway, _engine):
                gateway.dispatch('candidate_submit', {'parent': e0.digest, 'files': {'ee_runtime.json': '{"chunked-prefill-size": 2048}\n'}})
                gateway.dispatch('develop_build', {'engine': c1.digest})
                gateway.dispatch('develop_quality', {'engine': c1.digest})
                _, sub = gateway.dispatch('submit_job', {'operation': 'confirm_performance', 'arguments': {'engine': c1.digest}})
                jid = sub['job']

                def waiter():
                    res_holder['cancel_wait'] = gateway.dispatch('job_wait', {'job': jid, 'timeout_seconds': 10})

                wt = Thread(target=waiter)
                wt.start()
                assert started.wait(timeout=5)
                c_can, r_can = gateway.dispatch('job_cancel', {'job': jid})
                assert c_can == 200
                allow_pair1.set()
                wt.join(timeout=5)
                assert not wt.is_alive()
                # Also pause cleanly after segment so run ends without deliver
                (root / 'run-cancel' / 'run' / 'pause-after-segment').write_text('pause\n', encoding='utf-8')

            _run_scripted_explore(
                root / 'run-cancel', contract, w,
                scoring=_policy(business.WORKBUDDY_V3_2_VERSION),
                confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
                frozen_refs=frozen_refs,
                script_fn=script,
            )
            self.assertEqual(res_holder['cancel_wait'][0], 200)
            self.assertEqual(res_holder['cancel_wait'][1]['status'], 'settled')
            self.assertTrue(res_holder['cancel_wait'][1]['stop_requested'])

    def test_tool_descriptions_system_prompt_and_facts_reflect_active_policy_and_job_wait(self):
        l3_dir = str(Path(__file__).resolve().parents[1] / 'experiments/spark26_gguf/level3')
        if l3_dir not in sys.path:
            sys.path.insert(0, l3_dir)
        import launch_live

        rpc_mjs = (Path(__file__).resolve().parents[1] / 'evolveengine/v3_level3_rpc.mjs').read_text(encoding='utf-8')
        self.assertIn("'job_wait'", rpc_mjs)
        self.assertIn("'workspace_status'", rpc_mjs)
        self.assertIn('job_wait: {job, timeout_seconds?}', rpc_mjs)
        self.assertIn('dry_run?:boolean', rpc_mjs)
        self.assertIn('omitted_dirty_files', rpc_mjs)
        self.assertNotIn('any v3.1 offline rescore', rpc_mjs)
        self.assertIn('changed_files_vs_parent', rpc_mjs)

        pol = _policy(business.WORKBUDDY_V3_2_VERSION)
        base_cfg = {
            'policy': 'objective_v1',
            'scoring': business.WORKBUDDY_V3_2_VERSION,
            'registered_scoring': pol,
            'research': launch_live.OPEN_RESEARCH,
            'termination': {'continuous_exploration': True},
        }
        sys_cert = launch_live.system_for({**base_cfg, 'registered_confirmation_policy': conf_policy.resolve_confirmation_policy(conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1)})
        self.assertIn('job_wait', sys_cert)
        self.assertIn('workspace_status', sys_cert)
        self.assertIn('dry_run:true', sys_cert)
        self.assertIn('ee_runtime.json', sys_cert)
        self.assertIn('final nomination', sys_cert)
        sys_legacy = launch_live.system_for({**base_cfg, 'registered_confirmation_policy': conf_policy.resolve_confirmation_policy(conf_policy.LEGACY_CONFIRMATION_POLICY)})
        self.assertIn('independent_cold build', sys_legacy)
        self.assertIn('historical_best', sys_legacy)

        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            contract = SourceContract({'python/sglang/ops/a.py': b'X = 1\n'})
            e0 = contract.from_args({'files': {}})
            w = FakeWorker(contract, env_sha=ENV_A)
            facts_box = {}

            def script(gateway, _engine):
                code, f = gateway.dispatch('facts', {})
                assert code == 200
                facts_box.update(f)
                (root / 'run-noop' / 'run' / 'pause-after-segment').write_text('pause\n', encoding='utf-8')

            _run_scripted_explore(
                root / 'run-facts', contract, w,
                scoring=pol,
                confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
                frozen_refs=_frozen_e0_refs(e0.digest),
                script_fn=script,
            )
            env_facts = facts_box['environment_facts']
            self.assertIn('job_wait', env_facts['background_jobs']['wait'])
            self.assertIn('ee_runtime.json', env_facts['evaluation_tiers']['tier3_confirmation'])
            self.assertIn('vs_parent', env_facts['evaluation_tiers']['tier2_exploration'])
            self.assertIn('final_nomination', env_facts['evaluation_tiers']['tier3_confirmation'])
            helpers_text = ' '.join(env_facts['local_helpers'])
            self.assertIn('workspace_status', helpers_text)
            self.assertIn('dry_run:true', helpers_text)

    def test_finish_exploration_marks_worker_active_for_tool_watchdog(self):
        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            contract = SourceContract({'python/sglang/ops/a.py': b'X = 1\n'})
            e0 = contract.from_args({'files': {}})
            eng = contract.from_args({'files': {'ee_runtime.json': '{"chunked-prefill-size": 2048}\n'}})
            w = FakeWorker(contract, env_sha=ENV_A, measure_profiles={
                eng.digest: ({'W1': 1.19, 'W2': 1.55, 'W3': 1.01, 'W4_hot': 1.04, 'W4_cold': 1.54, 'W5': 0.994}, {'g64k_ttft': 1.29}),
            }, sampling_decisions={(eng.digest, 'final_nomination'): 'pass'})
            orig_sampling = w.sampling
            observed_active = []
            stalled_results = []
            holder = {}

            def wrapped_sampling(engine, *a, **kw):
                res = orig_sampling(engine, *a, **kw)
                gw = holder.get('gateway')
                if gw is not None:
                    observed_active.append(gw.handler.worker_active())
                    stalled_results.append(gw.stalled_tool(0))
                return res

            w.sampling = wrapped_sampling
            runtime = dict(pi_version='1.0.0', pi_image='a' * 64, node_version='20.0.0',
                           package_lock_sha='b' * 64, runner_sha='c' * 64, base_config_sha='d' * 64)
            limits = MeteredLimits(None, None, None, None, 32768, 1 << 20)
            reservations = {'develop_build': 10000, 'develop_quality': 10000, 'develop_measure': 10000}

            def launcher(engine, current, prompt, gateway, *, seconds, draft):
                holder['gateway'] = gateway
                def call(op, args):
                    code, _ctype, raw = gateway.dispatch(f'/rpc/{op}', json.dumps(args).encode('utf-8'), f'Bearer {gateway.token}')
                    return code, json.loads(raw.decode('utf-8'))
                code, _rej = call('submit_job', {'operation': 'finish_exploration', 'arguments': {'engine': eng.digest}})
                self.assertEqual(code, 400)
                call('candidate_submit', {'files': {'ee_runtime.json': '{"chunked-prefill-size": 2048}\n'}})
                call('develop_build', {'engine': eng.digest})
                call('develop_quality', {'engine': eng.digest})
                call('confirm_performance', {'engine': eng.digest})
                observed_active.clear()
                stalled_results.clear()
                code, fin = call('finish_exploration', {'engine': eng.digest})
                self.assertEqual(code, 200)
                self.assertEqual(fin['status'], 'proposal_then_continue')
                (root / 'run-watchdog' / 'run' / 'pause-after-segment').write_text('pause\n', encoding='utf-8')
                return dict(isolated_state_removed=True, socket_removed=True, unchanged_install=True,
                            relay_settled=True, pi_reader_settled=True, timed_out=False, pi_exit=0, pi_errors=0,
                            provider_rows=[], gateway_events=[])

            (root / 'run-watchdog').mkdir(parents=True, exist_ok=True)
            from test_v3_level3_v32_inheritance import FakeLease
            explore(
                root / 'run-watchdog' / 'run', contract, w, launcher, lambda *a, **kw: FakeLease(), runtime,
                'Explore', limits, node_ms=None, calls=None, reservations=reservations,
                bootstrap_measure=True, paired_timing=True, scoring=_policy(business.WORKBUDDY_V3_2_VERSION),
                continuous=True, weight_audit='bf16-external-review-v1',
                frozen_e0_references=_frozen_e0_refs(e0.digest),
                confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
                current_run_id='run-watchdog',
            )
            self.assertTrue(observed_active, 'expected final_nomination sampling calls inside finish_exploration')
            self.assertTrue(all(observed_active), f'worker_active must be True during finish_exploration: {observed_active}')
            self.assertEqual(stalled_results, [False] * len(stalled_results))
            self.assertFalse(holder['gateway'].handler.worker_active())


class CrossWorkerCertifiedBuildRestoreTests(unittest.TestCase):
    @staticmethod
    def _dummy_service(root: Path):
        model = root / 'model'
        model.mkdir(exist_ok=True)
        weight = root / 'weight.gguf'
        weight.write_bytes(b'w')
        return SimpleNamespace(
            spec=ServiceSpec(IMAGE, IMAGE, model, (), weight, digest(b'w'), 'GPU-' + '0' * 32, 'graph_defaults'),
        )

    def test_cross_worker_restore_preserves_certification_and_rejects_tampered_artifacts(self):
        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            contract = SourceContract(FILES, provenance={'revision': SGLANG_REVISION, 'archive_sha256': SGLANG_ARCHIVE_SHA256})
            e0 = contract.from_args({'files': {}})
            parent_eng = contract.from_args({'files': {'python/sglang/srt/layers/quantization/gguf.py': 'OPT_LEVEL = 1  # parent gguf opt\n'}})
            child_rt = contract.from_args({
                'files': {
                    'python/sglang/srt/layers/quantization/gguf.py': 'OPT_LEVEL = 1  # parent gguf opt\n',
                    'ee_runtime.json': '{"chunked-prefill-size": 4096}\n',
                },
            })

            svc = self._dummy_service(root)
            exec1 = FakeExecutor()
            w1_dir = root / 'live-worker-01'
            native1 = NativeBuildBackend(w1_dir / 'build-store', image=IMAGE, limits=SMALL, executor=exec1)

            def noop_collect(op, *a, **kw):
                raise AssertionError('not expected in build-only test')

            w1 = NativeWorker(
                w1_dir / 'development', contract, native1, svc,
                exclusive=lambda _d: closing(open(__file__, 'rb')),  # unused dummy context
                collect=noop_collect,
            )
            from contextlib import contextmanager
            @contextmanager
            def dummy_excl(_deadline):
                yield
            w1.exclusive = dummy_excl

            # Run 1 builds parent_eng with independent_cold on live-worker-01
            built_parent = w1.independent_build(parent_eng, 60_000)
            self.assertEqual(built_parent.status, 'built')
            self.assertEqual(built_parent.data['build_mode'], 'independent_cold')

            # Worker 2 starts in sibling dir live-worker-02/development with fresh build-store & FakeExecutor
            exec2 = FakeExecutor()
            w2_dir = root / 'live-worker-02'
            native2 = NativeBuildBackend(w2_dir / 'build-store', image=IMAGE, limits=SMALL, executor=exec2)
            w2 = NativeWorker(
                w2_dir / 'development', contract, native2, svc,
                exclusive=dummy_excl, collect=noop_collect,
            )
            w2.component_builds = True
            lease = WorkerLease(
                node_ms=None,
                jobs=None,
                max_per_op={'develop_build': 60_000, 'develop_quality': 60_000, 'develop_measure': 60_000},
            )
            client, cleanup = _pipe_worker_client(contract, w2, e0.digest, lease, digest(b'pin'))
            self.addCleanup(cleanup)

            # 1. Happy path: restore parent_eng's independent_cold build over WorkerChannel WITHOUT executing FakeExecutor!
            restored = client.restore_build(parent_eng, built_parent.evidence, 60_000)
            self.assertIsNotNone(restored)
            self.assertEqual(len(exec2.calls), 0, 'restore_build must NOT compile when prior independent_cold artifacts verify')
            self.assertEqual(restored.data['build_mode'], 'independent_cold')
            self.assertEqual(restored.data['artifact_reuse'], 'verified_certified_reuse')
            self.assertEqual(restored.data['restored_from_build'], built_parent.evidence)
            self.assertTrue(client.verify(restored))
            self.assertTrue(w2.verify(restored))

            # Build certification preserves independent_cold & propagates certified_runtime_reuse to pure ee_runtime.json child!
            cert_parent = conf_policy.evaluate_build_certification(
                parent_eng.digest, restored,
                receipts={restored.evidence: restored},
                engines={parent_eng.digest: parent_eng},
                contract=contract,
                confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
            )
            self.assertTrue(cert_parent['certified'])
            self.assertEqual(cert_parent['kind'], 'independent_cold')
            self.assertEqual(cert_parent['artifact_reuse'], 'verified_certified_reuse')
            self.assertEqual(cert_parent['restored_from_build'], built_parent.evidence)

            # Build child_rt on top of restored parent via component build (0 native compiles!)
            built_child = client('develop_build', child_rt, restored, 60_000)
            self.assertEqual(built_child.status, 'built')
            self.assertEqual(built_child.data['build_mode'], 'component_source_only')
            self.assertEqual(len(exec2.calls), 0)
            cert_child = conf_policy.evaluate_build_certification(
                child_rt.digest, built_child,
                receipts={restored.evidence: restored, built_child.evidence: built_child},
                engines={parent_eng.digest: parent_eng, child_rt.digest: child_rt},
                contract=contract,
                confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
            )
            self.assertTrue(cert_child['certified'])
            self.assertEqual(cert_child['kind'], 'certified_runtime_reuse')

            # 2. Negative control A: unknown / missing archived_build -> returns None cleanly, Worker stays healthy!
            self.assertIsNone(client.restore_build(parent_eng, 'f' * 64, 60_000))
            self.assertFalse(w2.quarantined)

            # 3. Negative control B: non-independent_cold (mode='cold') prior build -> rejected
            cold_eng = contract.from_args({'files': {'python/sglang/srt/layers/quantization/gguf.py': '# non-ind cold\n'}})
            w1.independent_cold = False
            built_non_ind = w1('develop_build', cold_eng, None, 60_000)
            self.assertEqual(built_non_ind.data['build_mode'], 'cold')
            self.assertIsNone(client.restore_build(cold_eng, built_non_ind.evidence, 60_000))

            # 4. Negative control C: wrong engine digest -> rejected
            self.assertIsNone(client.restore_build(cold_eng, built_parent.evidence, 60_000))

            # 5. Negative control D: tampered native-build.json limits/source -> rejected on fresh check
            prior_nb_dir = next(
                p.parent for p in (w1_dir / 'development').glob('job-*/native-build.json')
                if (p.parent / 'result.json').is_file()
                and digest((p.parent / 'result.json').read_bytes()) == built_parent.evidence
            )
            nb_path = prior_nb_dir / 'native-build.json'
            orig_nb = nb_path.read_bytes()
            try:
                nb_doc = json.loads(orig_nb)
                nb_doc['image'] = 'evil/image:tampered'
                nb_path.write_text(json.dumps(nb_doc), encoding='utf-8')
                self.assertIsNone(client.restore_build(parent_eng, built_parent.evidence, 60_000))
            finally:
                nb_path.write_bytes(orig_nb)

            # 6. Negative control E: tampered wheel bytes on disk under build-store/artifacts -> rejected by verify_artifacts!
            nb_doc = json.loads(orig_nb)
            art_dir = w1_dir / 'build-store' / 'artifacts' / nb_doc['job']
            wheel_file = next(art_dir.rglob('*.whl'))
            orig_whl = wheel_file.read_bytes()
            try:
                wheel_file.chmod(0o644)
                wheel_file.write_bytes(b'X' * len(orig_whl))
                self.assertIsNone(client.restore_build(parent_eng, built_parent.evidence, 60_000))
            finally:
                wheel_file.chmod(0o644)
                wheel_file.write_bytes(orig_whl)

            # 7. Run-level auto-restore & safe independent_cold fallback integration:
            # Using Run with inherited independent_cold parent:
            # - When worker.restore_build succeeds -> child ee_runtime.json gets certified_runtime_reuse with 0 cold builds!
            # - When worker.restore_build returns None (artifact missing) -> confirm_performance / _ensure_live_worker_build falls back to independent_cold!
            run1_snap_dir = root / 'run-prev'
            w_prev = FakeWorker(contract, env_sha=ENV_A, measure_profiles={
                parent_eng.digest: ({'W1': 1.15, 'W2': 1.50, 'W3': 1.01, 'W4_hot': 1.03, 'W4_cold': 1.50, 'W5': 0.995}, {'g64k_ttft': 1.25}),
            })
            frozen_refs = _frozen_e0_refs(e0.digest)

            def s_prev(gateway, _eng):
                gateway.dispatch('candidate_submit', {'parent': e0.digest, 'files': {'python/sglang/srt/layers/quantization/gguf.py': 'OPT_LEVEL = 1  # parent gguf opt\n'}})
                gateway.dispatch('develop_build', {'engine': parent_eng.digest})
                gateway.dispatch('develop_quality', {'engine': parent_eng.digest})
                gateway.dispatch('confirm_performance', {'engine': parent_eng.digest})
                (run1_snap_dir / 'run' / 'pause-after-segment').write_text('pause\n', encoding='utf-8')

            _run_scripted_explore(
                run1_snap_dir, contract, w_prev,
                scoring=_policy(business.WORKBUDDY_V3_2_VERSION),
                confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
                frozen_refs=frozen_refs,
                script_fn=s_prev,
            )

            # Child run WITH successful restore_build
            w_restore = FakeWorker(contract, env_sha=ENV_A, measure_profiles={
                child_rt.digest: ({'W1': 1.18, 'W2': 1.58, 'W3': 1.02, 'W4_hot': 1.05, 'W4_cold': 1.58, 'W5': 0.996}, {'g64k_ttft': 1.30}),
            }, sampling_decisions={(child_rt.digest, 'final_nomination'): 'pass'})

            def ok_restore(engine, archived_ev, cap):
                w_restore.calls.append(('restore_build', engine.digest, archived_ev, 'restored'))
                ev = w_restore._next_ev(('restored', engine.digest, archived_ev))
                dep = digest(canonical(('dep-cold-restored', engine.digest)))
                data = dict(build_mode='independent_cold', build_ms=15, environment_sha256=ENV_A,
                            deployment=dep, wheels={'sglang': '7' * 64, 'sgl_kernel': '8' * 64},
                            artifact_reuse='verified_certified_reuse', restored_from_build=archived_ev)
                wr = WorkerResult(engine=engine.digest, operation='develop_build', status='built',
                                  node_ms=15, build=None, evidence=ev, data=data)
                w_restore.records[ev] = wr
                w_restore.deployments[ev] = dict(engine=engine, deployment=dep)
                return wr

            w_restore.restore_build = ok_restore
            out_restore = {}

            def s_next_restore(gateway, _eng):
                gateway.dispatch('candidate_submit', {'parent': parent_eng.digest, 'files': {'ee_runtime.json': '{"chunked-prefill-size": 4096}\n'}})
                code, b = gateway.dispatch('develop_build', {'engine': child_rt.digest})
                assert code == 200
                out_restore['child_build'] = b
                gateway.dispatch('develop_quality', {'engine': child_rt.digest})
                code, conf = gateway.dispatch('confirm_performance', {'engine': child_rt.digest})
                assert code == 200
                out_restore['child_conf'] = conf
                gateway.dispatch('finish_exploration', {'engine': child_rt.digest})
                (run2_dir / 'run' / 'pause-after-segment').write_text('pause\n', encoding='utf-8')

            run2_dir = root / 'run-restored'
            res2 = _run_scripted_explore(
                run2_dir, contract, w_restore,
                scoring=_policy(business.WORKBUDDY_V3_2_VERSION),
                confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
                frozen_refs=frozen_refs,
                script_fn=s_next_restore,
                history_roots=[run1_snap_dir],
                inherit_prior_evidence=True,
            )
            self.assertEqual(out_restore['child_conf']['build_certification']['kind'], 'certified_runtime_reuse')
            self.assertEqual(out_restore['child_conf']['build_certification']['cold_ancestor_engine'], parent_eng.digest)
            self.assertEqual(out_restore['child_conf']['status'], 'eligible')
            self.assertFalse(any(c[0] == 'develop_build' and c[3] == 'independent_cold' for c in w_restore.calls))
            self.assertTrue(any(c[0] == 'restore_build' for c in w_restore.calls))

            # Fallback run when restore_build returns None (missing/tampered) -> MUST fall back to independent_cold (never broken 'cold')!
            w_fallback = FakeWorker(contract, env_sha=ENV_A, measure_profiles={
                child_rt.digest: ({'W1': 1.18, 'W2': 1.58, 'W3': 1.02, 'W4_hot': 1.05, 'W4_cold': 1.58, 'W5': 0.996}, {'g64k_ttft': 1.30}),
            }, sampling_decisions={(child_rt.digest, 'final_nomination'): 'pass'})
            w_fallback.restore_build = lambda engine, archived_ev, cap: None
            out_fb = {}

            def s_next_fallback(gateway, _eng):
                gateway.dispatch('candidate_submit', {'parent': parent_eng.digest, 'files': {'ee_runtime.json': '{"chunked-prefill-size": 4096}\n'}})
                code, b = gateway.dispatch('develop_build', {'engine': child_rt.digest})
                assert code == 200
                out_fb['child_build'] = b
                gateway.dispatch('develop_quality', {'engine': child_rt.digest})
                code, conf = gateway.dispatch('confirm_performance', {'engine': child_rt.digest})
                assert code == 200
                out_fb['child_conf'] = conf
                gateway.dispatch('finish_exploration', {'engine': child_rt.digest})
                (run3_dir / 'run' / 'pause-after-segment').write_text('pause\n', encoding='utf-8')

            run3_dir = root / 'run-fallback'
            _run_scripted_explore(
                run3_dir, contract, w_fallback,
                scoring=_policy(business.WORKBUDDY_V3_2_VERSION),
                confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
                frozen_refs=frozen_refs,
                script_fn=s_next_fallback,
                history_roots=[run1_snap_dir],
                inherit_prior_evidence=True,
            )
            self.assertTrue(any(c[0] == 'develop_build' and c[1] == parent_eng.digest and c[3] == 'independent_cold'
                                for c in w_fallback.calls))
            self.assertEqual(out_fb['child_conf']['build_certification']['kind'], 'certified_runtime_reuse')
            self.assertEqual(out_fb['child_conf']['build_certification']['cold_ancestor_engine'], parent_eng.digest)
            self.assertEqual(out_fb['child_conf']['status'], 'eligible')

    def test_timed_worker_forwards_restore_build_and_reconciles_trajectory(self):
        l3_dir = str(Path(__file__).resolve().parents[1] / 'experiments/spark26_gguf/level3')
        if l3_dir not in sys.path:
            sys.path.insert(0, l3_dir)
        import launch_live
        from test_v3_level3_v32_inheritance import FakeLease

        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            op_dir = root / 'worker-operations'
            op_dir.mkdir()
            contract = SourceContract({'python/sglang/ops/a.py': b'X = 1\n'})
            eng = contract.from_args({'files': {'python/sglang/ops/a.py': 'X = 2\n'}})
            w = FakeWorker(contract, env_sha=ENV_A)
            archived_ev = 'a' * 64
            w.last_restore_reason = None

            def ok_restore(engine, ev, cap):
                res_ev = w._next_ev(('tw-restore', engine.digest, ev))
                wr = WorkerResult(
                    engine=engine.digest, operation='develop_build', status='built',
                    node_ms=42, build=None, evidence=res_ev,
                    data=dict(build_mode='independent_cold', build_ms=42, environment_sha256=ENV_A,
                              deployment=digest(canonical(('dep', res_ev))), wheels={'sglang': '7' * 64},
                              artifact_reuse='verified_certified_reuse', restored_from_build=ev),
                )
                w.records[res_ev] = wr
                return wr

            w.restore_build = ok_restore
            tw = launch_live.TimedWorker(w, op_dir, monotonic(), [FakeLease()], launch_live.cfg.UsageLedger())
            res = tw.restore_build(eng, archived_ev, 5400000)
            self.assertIsNotNone(res)
            self.assertEqual(res.node_ms, 42)
            self.assertTrue((op_dir / '00001-reserved.json').is_file())
            self.assertTrue((op_dir / '00001-transport.json').is_file())
            traj = launch_live.trajectory(
                dict(
                    development_reference=dict(engine='0' * 64),
                    node_ms=42,
                    jobs=[dict(operation='develop_build', engine=eng.digest, reserved_ms=42, node_ms=42)],
                ),
                op_dir,
            )
            self.assertEqual(traj['charged_node_ms'], 42)

            # None result must forward last_restore_reason without emitting spurious operation records.
            w.restore_build = lambda *_a, **_kw: None
            w.last_restore_reason = 'prior_build_not_found'
            self.assertIsNone(tw.restore_build(eng, archived_ev, 5400000))
            self.assertEqual(tw.last_restore_reason, 'prior_build_not_found')
            self.assertFalse((op_dir / '00002-reserved.json').exists())


class WorkspaceStatusDryRunAndOmittedDirtyFilesTests(unittest.TestCase):
    def test_dry_run_and_parent_relative_omitted_dirty_files_across_all_cases(self):
        from evolveengine.journal import Journal

        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            contract = SourceContract({
                'python/sglang/ops/caller.py': b'def call():\n    return 1\n',
                'python/sglang/ops/other.py': b'X = 1\n',
                'python/sglang/ops/old.py': b'LEGACY = True\n',
            })
            e0 = contract.from_args({'files': {}})
            w = FakeWorker(contract, env_sha=ENV_A)
            frozen_refs = _frozen_e0_refs(e0.digest)
            out = {}
            run_dir = root / 'run-ws'

            c1_kernel = 'template<typename T> void k(){}\n'
            c1_caller = 'def call():\n    return 2\n'
            c2_other = 'X = 2\n'
            c2_new = 'EXTRA = 1\n'

            def script(gateway, _eng):
                # 1. workspace_status starts clean
                code, st0 = gateway.dispatch('workspace_status', {})
                assert code == 200
                out['st0'] = st0

                # 2. Submit C1 = {added k.cuh, modified caller.py, deleted old.py} against E0
                c1_changes = {
                    'changed': {
                        'python/sglang/jit/k.cuh': digest(c1_kernel.encode()),
                        'python/sglang/ops/caller.py': digest(c1_caller.encode()),
                    },
                    'deleted': ['python/sglang/ops/old.py'],
                }
                # 2a. dry_run=True MUST NOT register engine or mutate journal
                code, dry1 = gateway.dispatch('candidate_submit', {
                    'parent': e0.digest,
                    'dry_run': True,
                    'work_changes': c1_changes,
                    'files': {'python/sglang/ops/caller.py': c1_caller},
                })
                assert code == 200
                out['dry1'] = dry1

                code, f_after_dry = gateway.dispatch('facts', {})
                assert code == 200
                out['facts_after_dry'] = f_after_dry
                # Attempting develop_build on unsubmitted dry_run digest must be refused
                code_unreg, _ = gateway.dispatch('develop_build', {'engine': dry1['would_register_engine']})
                out['build_dry_code'] = code_unreg

                # 2b. Real C1 submission (including added + modified + deleted) -> zero omitted files
                code, sub_c1 = gateway.dispatch('candidate_submit', {
                    'parent': e0.digest,
                    'work_changes': c1_changes,
                    'files': {
                        'python/sglang/jit/k.cuh': c1_kernel,
                        'python/sglang/ops/caller.py': c1_caller,
                    },
                    'deleted': ['python/sglang/ops/old.py'],
                })
                assert code == 200
                out['sub_c1'] = sub_c1
                c1_id = sub_c1['engine']

                # 3. Now /scratch/work ALSO modifies other.py and adds new.py on top of C1 changes.
                c1_plus_work = {
                    'changed': {
                        **c1_changes['changed'],
                        'python/sglang/ops/other.py': digest(c2_other.encode()),
                        'python/sglang/ops/new.py': digest(c2_new.encode()),
                    },
                    'deleted': ['python/sglang/ops/old.py'],
                }
                # 3a. workspace_status relative to selected parent C1:
                # C1's edits (k.cuh, caller.py, deleted old.py) MUST NOT be false-positived as dirty!
                code, ws_c1 = gateway.dispatch('workspace_status', {'parent': c1_id, 'work_changes': c1_plus_work})
                assert code == 200
                out['ws_c1'] = ws_c1

                # 3b. workspace_status relative to sibling/E0 parent MUST report all 5 dirty files vs E0!
                code, ws_e0 = gateway.dispatch('workspace_status', {'parent': e0.digest, 'work_changes': c1_plus_work})
                assert code == 200
                out['ws_e0'] = ws_e0

                # 3c. Submit C2 with parent=C1, files={'other.py': c2_other} (omitting new.py only, NOT C1's files!)
                code, sub_c2 = gateway.dispatch('candidate_submit', {
                    'parent': c1_id,
                    'work_changes': c1_plus_work,
                    'files': {'python/sglang/ops/other.py': c2_other},
                })
                assert code == 200
                out['sub_c2'] = sub_c2

                # 3d. Intentional sibling split: submit C_sib with parent=E0, files={'other.py': c2_other}
                # Must succeed (status=200), NOT auto-merge C1 files, and flag C1+new.py as omitted vs E0!
                code, sub_sib = gateway.dispatch('candidate_submit', {
                    'parent': e0.digest,
                    'work_changes': c1_plus_work,
                    'files': {'python/sglang/ops/other.py': c2_other},
                })
                assert code == 200
                out['sub_sib'] = sub_sib

                # 3e. Omitted deletion check: submit C_keep_old with parent=E0, work deleted old.py without deleted=[]
                code, dry_del = gateway.dispatch('candidate_submit', {
                    'parent': e0.digest,
                    'dry_run': True,
                    'work_changes': {'changed': {}, 'deleted': ['python/sglang/ops/old.py']},
                    'files': {'python/sglang/ops/other.py': c2_other},
                })
                assert code == 200
                out['dry_del'] = dry_del

                # 4. Deliberate revert on disk back to C1: revert other.py back to X=1 and delete new.py
                reverted_work = dict(c1_changes)
                code, ws_rev = gateway.dispatch('workspace_status', {'parent': c1_id, 'work_changes': reverted_work})
                assert code == 200
                out['ws_rev'] = ws_rev

                # 5. Explicitly reverting caller.py relative to parent=C1 back to E0's caller.py
                reverted_caller = 'def call():\n    return 1\n'
                code, sub_rev_caller = gateway.dispatch('candidate_submit', {
                    'parent': c1_id,
                    'work_changes': {
                        'changed': {
                            'python/sglang/jit/k.cuh': digest(c1_kernel.encode()),
                            # caller.py matches E0 (workspace_base), so not in work_changes['changed']
                        },
                        'deleted': ['python/sglang/ops/old.py'],
                    },
                    'files': {'python/sglang/ops/caller.py': reverted_caller},
                })
                assert code == 200
                out['sub_rev_caller'] = sub_rev_caller

                # 6. Verify workspace_status remains responsive while a background job is running
                code_b, _ = gateway.dispatch('develop_build', {'engine': c1_id})
                assert code_b == 200
                gate_hold = Event()
                orig_call = w.__call__
                def slow_q(op, eng, bld, cap, **kw):
                    if op == 'develop_quality':
                        gate_hold.wait(timeout=5)
                    return orig_call(op, eng, bld, cap, **kw)
                w.__call__ = slow_q
                code_j, job = gateway.dispatch('submit_job', {'operation': 'develop_quality', 'arguments': {'engine': c1_id}})
                assert code_j == 202
                code_busy, ws_busy = gateway.dispatch('workspace_status', {'parent': c1_id, 'work_changes': c1_plus_work})
                out['ws_busy'] = (code_busy, ws_busy)
                gate_hold.set()
                code_w, waited = gateway.dispatch('job_wait', {'job': job['job'], 'timeout_seconds': 5})
                assert code_w == 200 and waited['status'] == 'settled'
                w.__call__ = orig_call

                (run_dir / 'run' / 'pause-after-segment').write_text('pause\n', encoding='utf-8')

            _run_scripted_explore(
                run_dir, contract, w,
                scoring=_policy(business.WORKBUDDY_V3_2_VERSION),
                confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
                frozen_refs=frozen_refs,
                script_fn=script,
            )

            self.assertTrue(out['st0']['clean_vs_parent'])
            self.assertEqual(out['st0']['dirty_file_count_vs_parent'], 0)

            # dry_run assertions: accurate preview + ZERO side effects
            self.assertTrue(out['dry1']['dry_run'])
            self.assertFalse(out['dry1']['already_registered'])
            self.assertEqual(out['dry1']['changed_files_vs_parent'], ['python/sglang/ops/caller.py'])
            self.assertEqual(
                out['dry1']['omitted_dirty_files'],
                [
                    {'path': 'python/sglang/jit/k.cuh', 'kind': 'added'},
                    {'path': 'python/sglang/ops/old.py', 'kind': 'deleted'},
                ],
            )
            self.assertIn('omitted from this submission', out['dry1']['warning'])
            self.assertNotEqual(out['build_dry_code'], 200)
            self.assertEqual([c['engine'] for c in out['facts_after_dry']['registered_candidates']], [e0.digest])

            with Journal(run_dir / 'run' / 'trajectory.sqlite3') as j:
                # dry1's engine ID must NEVER exist in journal level3_engine objects or engine_registered events!
                reg_events = [ev for ev in j.events('dispatch/') if ev.get('operation') == 'engine_registered']
                self.assertFalse(any(ev.get('engine') == out['dry1']['would_register_engine'] for ev in reg_events))

            # Complete C1 submission had 0 omitted dirty files
            self.assertEqual(out['sub_c1']['omitted_dirty_files'], [])
            self.assertNotIn('warning', out['sub_c1'])

            # Relative to parent=C1: C1's 3 edits are already_in_parent (not dirty!); only new.py + other.py are dirty
            self.assertFalse(out['ws_c1']['clean_vs_parent'])
            self.assertEqual(out['ws_c1']['already_in_parent_file_count'], 3)
            self.assertEqual(
                out['ws_c1']['dirty_files_vs_parent'],
                [
                    {'path': 'python/sglang/ops/new.py', 'kind': 'added'},
                    {'path': 'python/sglang/ops/other.py', 'kind': 'modified'},
                ],
            )
            # Relative to E0: all 5 edits are dirty vs parent=E0
            self.assertEqual(out['ws_e0']['dirty_file_count_vs_parent'], 5)

            # C2 submitted other.py on parent=C1 -> ONLY new.py is omitted (not C1's 3 edits!)
            self.assertEqual(out['sub_c2']['already_in_parent_file_count'], 3)
            self.assertEqual(out['sub_c2']['omitted_dirty_files'], [{'path': 'python/sglang/ops/new.py', 'kind': 'added'}])

            # Sibling split on parent=E0 is NOT blocked, did NOT auto-merge C1 edits, and flagged all omitted vs E0
            self.assertEqual(out['sub_sib']['parent'], e0.digest)
            self.assertEqual(out['sub_sib']['changed_files_vs_parent'], ['python/sglang/ops/other.py'])
            self.assertEqual(
                [x['path'] for x in out['sub_sib']['omitted_dirty_files']],
                ['python/sglang/jit/k.cuh', 'python/sglang/ops/caller.py', 'python/sglang/ops/new.py', 'python/sglang/ops/old.py'],
            )
            c_sib_files = contract.effective(contract.from_args(
                {'files': {'python/sglang/ops/other.py': c2_other}}
            ))
            self.assertIn('python/sglang/ops/old.py', c_sib_files)
            self.assertNotIn('python/sglang/jit/k.cuh', c_sib_files)

            # Omitted deletion caught cleanly
            self.assertEqual(out['dry_del']['omitted_dirty_files'], [{'path': 'python/sglang/ops/old.py', 'kind': 'deleted'}])

            # Deliberate revert back to C1 leaves workspace clean vs C1
            self.assertTrue(out['ws_rev']['clean_vs_parent'])
            self.assertEqual(out['ws_rev']['dirty_file_count_vs_parent'], 0)
            self.assertEqual(out['ws_rev']['already_in_parent_file_count'], 3)

            # Explicit revert of caller.py relative to C1 shows in changed_files_vs_parent and parent_differs matches C1
            self.assertEqual(out['sub_rev_caller']['changed_files_vs_parent'], ['python/sglang/ops/caller.py'])
            self.assertEqual(out['sub_rev_caller']['omitted_dirty_files'], [])
            self.assertEqual(out['sub_rev_caller']['parent_differs_from_workspace_base_count'], 1)

            # workspace_status stayed responsive during running background job
            self.assertEqual(out['ws_busy'][0], 200)
            self.assertEqual(out['ws_busy'][1]['dirty_file_count_vs_parent'], 2)

    def test_workspace_base_is_parent_candidate_detects_revert_and_already_in_parent(self):
        # Segment resumed where workspace_base IS C1 (e.g. saved draft or seed checkpoint C1)
        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            contract = SourceContract({
                'python/sglang/ops/caller.py': b'def call():\n    return 1\n',
                'python/sglang/ops/old.py': b'LEGACY = True\n',
            })
            e0 = contract.from_args({'files': {}})
            c1 = contract.from_args({
                'files': {
                    'python/sglang/ops/caller.py': 'def call():\n    return 2\n',
                    'python/sglang/jit/k.cuh': 'void k(){}\n',
                },
                'deleted': ['python/sglang/ops/old.py'],
            })
            w = FakeWorker(contract, env_sha=ENV_A, measure_profiles={
                c1.digest: ({'W1': 1.1, 'W2': 1.1, 'W3': 1.1, 'W4_hot': 1.1, 'W4_cold': 1.1, 'W5': 1.1}, {'g64k_ttft': 1.1}),
            })
            frozen_refs = _frozen_e0_refs(e0.digest)
            out = {}
            run_dir = root / 'run-ws-c1'

            def script(gateway, _eng):
                if 'c1_ready' not in out:
                    gateway.dispatch('candidate_submit', {
                        'parent': e0.digest,
                        'files': {
                            'python/sglang/ops/caller.py': 'def call():\n    return 2\n',
                            'python/sglang/jit/k.cuh': 'void k(){}\n',
                        },
                        'deleted': ['python/sglang/ops/old.py'],
                    })
                    gateway.dispatch('develop_build', {'engine': c1.digest})
                    gateway.dispatch('develop_quality', {'engine': c1.digest})
                    code, cp = gateway.dispatch('save_checkpoint', {'engine': c1.digest})
                    assert code == 200
                    out['c1_ready'] = cp['checkpoint']
                    gateway.dispatch('continue_session', {'checkpoint': cp['checkpoint']})
                    return
                # In Segment 2, workspace_base IS c1!
                # Simulate reverting caller.py back to E0, deleting jit/k.cuh, and restoring old.py on /scratch/work
                rev_changes = {
                    'changed': {
                        'python/sglang/ops/caller.py': digest(b'def call():\n    return 1\n'),
                        'python/sglang/ops/old.py': digest(b'LEGACY = True\n'),
                    },
                    'deleted': ['python/sglang/jit/k.cuh'],
                }
                code, ws = gateway.dispatch('workspace_status', {'work_changes': rev_changes})
                assert code == 200
                out['ws'] = ws
                # Submitting against parent=e0 -> ALL 3 match E0 already, so clean vs E0!
                code, dry_e0 = gateway.dispatch('candidate_submit', {
                    'parent': e0.digest,
                    'dry_run': True,
                    'work_changes': rev_changes,
                    'files': {},
                })
                assert code == 200
                out['dry_e0'] = dry_e0
                # Submitting against parent=c1 with only caller.py -> omitted deleted k.cuh & recreated old.py!
                code, dry_c1 = gateway.dispatch('candidate_submit', {
                    'parent': c1.digest,
                    'dry_run': True,
                    'work_changes': rev_changes,
                    'files': {'python/sglang/ops/caller.py': 'def call():\n    return 1\n'},
                })
                assert code == 200
                out['dry_c1'] = dry_c1
                (run_dir / 'run' / 'pause-after-segment').write_text('pause\n', encoding='utf-8')

            _run_scripted_explore(
                run_dir, contract, w,
                scoring=_policy(business.WORKBUDDY_V3_2_VERSION),
                confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
                frozen_refs=frozen_refs,
                script_fn=script,
            )
            self.assertEqual(out['ws']['workspace_base'], c1.digest)
            self.assertEqual(
                out['ws']['dirty_files_vs_parent'],
                [
                    {'path': 'python/sglang/jit/k.cuh', 'kind': 'deleted'},
                    {'path': 'python/sglang/ops/caller.py', 'kind': 'modified'},
                    {'path': 'python/sglang/ops/old.py', 'kind': 'added'},
                ],
            )
            # Reverted /scratch/work matches E0 -> 0 dirty/omitted vs parent=E0!
            self.assertEqual(out['dry_e0']['already_in_parent_file_count'], 3)
            self.assertEqual(out['dry_e0']['omitted_dirty_files'], [])
            # Against parent=C1, k.cuh deletion & old.py restoration were omitted!
            self.assertEqual(
                out['dry_c1']['omitted_dirty_files'],
                [
                    {'path': 'python/sglang/jit/k.cuh', 'kind': 'deleted'},
                    {'path': 'python/sglang/ops/old.py', 'kind': 'added'},
                ],
            )

    def test_guest_rpc_mjs_collect_work_changes_with_real_node(self):
        import shutil
        import subprocess
        if shutil.which('node') is None:
            self.skipTest('node not available')
        rpc_path = (Path(__file__).resolve().parents[1] / 'evolveengine/v3_level3_rpc.mjs').resolve()
        with TemporaryDirectory() as td:
            root = Path(td).resolve()
            base_dir = root / 'base'
            work_dir = root / 'work'
            for rel, raw in {
                'python/sglang/ops/a.py': b'X = 1\n',
                'python/sglang/ops/unchanged.py': b'U = 1\n',
                'python/sglang/ops/deleted.py': b'DEL = 1\n',
            }.items():
                for d in (base_dir, work_dir):
                    p = d / rel
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(raw)
            # Mutate work_dir: modify a.py, add new.cuh, delete deleted.py, add __pycache__/x.pyc (must be ignored)
            (work_dir / 'python/sglang/ops/a.py').write_bytes(b'X = 2\n')
            (work_dir / 'python/sglang/jit/new.cuh').parent.mkdir(parents=True, exist_ok=True)
            (work_dir / 'python/sglang/jit/new.cuh').write_bytes(b'void k(){}\n')
            (work_dir / 'python/sglang/ops/deleted.py').unlink()
            (work_dir / 'python/sglang/ops/__pycache__/a.cpython-312.pyc').parent.mkdir(parents=True, exist_ok=True)
            (work_dir / 'python/sglang/ops/__pycache__/a.cpython-312.pyc').write_bytes(b'\x00pyc')

            js = (
                f"import {{collectWorkChanges}} from {json.dumps(rpc_path.as_uri())};"
                f"const res = await collectWorkChanges({json.dumps(str(base_dir))}, {json.dumps(str(work_dir))});"
                "console.log(JSON.stringify(res));"
            )
            proc = subprocess.run(['node', '--input-type=module', '-e', js], capture_output=True, text=True, check=True)
            wc = json.loads(proc.stdout)
            self.assertEqual(
                wc,
                {
                    'changed': {
                        'python/sglang/jit/new.cuh': digest(b'void k(){}\n'),
                        'python/sglang/ops/a.py': digest(b'X = 2\n'),
                    },
                    'deleted': ['python/sglang/ops/deleted.py'],
                },
            )


if __name__ == '__main__':
    unittest.main()
