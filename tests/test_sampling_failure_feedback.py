"""Tests for sanitized sampling failure diagnostics, controller feedback, history indexing, and inheritance."""
from base64 import b64decode
from contextlib import contextmanager
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from evolveengine.journal import Journal
from evolveengine.v3_harness import Lineage, Snapshot, canonical, digest
from evolveengine.v3_level3_artifacts import DevelopmentArtifacts
from evolveengine.v3_level3_history import HistoricalArchive
from evolveengine.v3_level3_inherit import (
    InheritedEvidenceTamperError,
    SUPPLEMENTAL_DIAGNOSTICS_SCHEMA,
    load_inherited_evidence,
)
from evolveengine.v3_level3_run import EMPTY, Run, WorkerResult
from evolveengine.v3_level3_sampling import CASES, SAMPLES, VERSION as SAMPLING_VERSION
from evolveengine.v3_level3_sampling_lane import SamplingLane, sanitize_sampling_failure
from evolveengine.v3_level3_source import SourceContract
from evolveengine.v3_level3_scoring import WORKBUDDY_V3_2_VERSION, natural_policy


def _runtime_lock():
    return {
        'pi_version': '1.0.0',
        'pi_image': _hex('1'),
        'node_version': '22.0.0',
        'package_lock_sha': _hex('2'),
        'runner_sha': _hex('3'),
        'base_config_sha': _hex('4'),
    }
from evolveengine.v3_level3_worker import ObservationUnavailable


def _hex(ch: str) -> str:
    return ch * 64


class _FakeService:
    def __init__(self, diagnostics: Path, *, fail_start=None, log_text: str = ''):
        self.diagnostics = diagnostics
        self.diagnostics.mkdir(parents=True, exist_ok=True)
        self.fail_start = fail_start
        self.log_text = log_text
        self.started = 0

    @contextmanager
    def start(self, dep, service_name, deadline):
        self.started += 1
        try:
            if self.fail_start is not None:
                raise self.fail_start
            yield SimpleNamespace(service_id=f'{service_name}-{self.started}', name=service_name)
        finally:
            if self.log_text:
                (self.diagnostics / f'{service_name}.log').write_text(self.log_text, encoding='utf-8')


class _FakeWorker:
    def __init__(self, root: Path, service: _FakeService, engine_digest: str, build_ev: str):
        self.root = root
        self.service = service
        self.quarantined = False
        self.trajectory_e0 = SimpleNamespace(identity=_hex('1'), candidate=_hex('0'))
        self.deployments = {build_ev: SimpleNamespace(identity=_hex('2'), candidate=engine_digest)}
        self._valid_build = build_ev

    @contextmanager
    def exclusive(self, deadline):
        yield

    def verify(self, build):
        return build.evidence == self._valid_build


class _FakeQuality:
    def __init__(self, observer_fn):
        self.files = {'observe_quality.py': b'# obs\n', 'numeric.py': b'# num\n'}
        self.host = SimpleNamespace()
        self.service_spec = SimpleNamespace()
        self.policy = SimpleNamespace()
        self.variant = 'sm100'
        self._observer_fn = observer_fn

    def observer(self, live, inputs, root, deadline, *, script, output_cap):
        return self._observer_fn(live, inputs, root, deadline)


def _valid_sampling_stdout(token_id: int = 42) -> bytes:
    rows = []
    for case in CASES:
        rows.append(json.dumps(dict(case=case, kind='sampling', sequences=[[token_id, token_id]] * SAMPLES)))
    return ('\n'.join(rows) + '\n').encode('utf-8')


class TestSanitizeSamplingFailure(unittest.TestCase):
    def test_request_timeout_scrubs_secrets_and_preserves_objective_facts(self):
        stderr = (
            'Traceback (most recent call last):\n'
            '  File "/work/observe_quality.py", line 22, in main\n'
            '    resp = post("/generate", payload, timeout=40)\n'
            '  File "/work/numeric.py", line 18, in post\n'
            '    with urlopen(req, timeout=40) as r:\n'
            'TimeoutError: timed out\n'
            'Host path /var/tmp/ee-l3-bf16-wbv3-20261130/secret-dir/file.json\n'
            'Authorization: Bearer super-secret-token-123\n'
            '{"prompt": "HIDDEN_PROMPT_TEXT", "sequences": [[1, 2, 3]], "sampling_seed": 99991}\n'
        ).encode('utf-8')
        svc_log = (
            '2026-12-03 15:26:59 INFO server_args=ServerArgs(model_path="/var/tmp/secret/model", port=30000)\n'
            'Loading safetensors checkpoint shards: 100%|██████████| 2/2 [00:01<00:00]\n'
            '2026-12-03 15:27:12 INFO The server is fired up and ready to roll!\n'
            '2026-12-03 15:27:13 WARNING sampling_seed is ignored with speculative decoding unless --enable-deterministic-inference is set.\n'
        ).encode('utf-8')

        fields, public_bytes = sanitize_sampling_failure(
            role='trial',
            exc=ObservationUnavailable('observer failed'),
            observer_stdout=b'',
            observer_stderr=stderr,
            service_log=svc_log,
        )
        public_text = public_bytes.decode('utf-8')

        self.assertEqual(fields['phase'], 'sampling_trial')
        self.assertEqual(fields['failure_type'], 'request_timeout')
        self.assertEqual(fields['timeout_seconds'], 40)
        self.assertEqual(fields['observed_samples'], 0)
        self.assertEqual(fields['error_artifact'], digest(public_bytes))
        self.assertIn('TimeoutError: timed out', public_text)
        self.assertIn('sampling_seed is ignored with speculative decoding', public_text)
        # Strict anti-leakage checks
        self.assertNotIn('/var/tmp/', public_text)
        self.assertNotIn('super-secret-token-123', public_text)
        self.assertNotIn('HIDDEN_PROMPT_TEXT', public_text)
        self.assertNotIn('[1, 2, 3]', public_text)
        self.assertNotIn('99991', public_text)
        self.assertNotIn('ServerArgs(', public_text)
        self.assertNotIn('Loading safetensors', public_text)
        self.assertIn('<host-path>', public_text)

    def test_partial_stdout_counts_samples_without_leaking_sequences(self):
        partial = (
            json.dumps(dict(case=0, kind='sampling', sequences=[[111, 222]] * 1024)) + '\n'
            + json.dumps(dict(case=9, kind='sampling', sequences=[[333, 444]] * 512)) + '\n'
        ).encode('utf-8')
        fields, public_bytes = sanitize_sampling_failure(
            role='reference',
            exc=ObservationUnavailable('observer timed out'),
            observer_stdout=partial,
            observer_stderr=b'TimeoutError: timed out\n',
        )
        self.assertEqual(fields['phase'], 'sampling_reference')
        self.assertEqual(fields['observed_samples'], 1536)
        self.assertNotIn('111', public_bytes.decode('utf-8'))
        self.assertNotIn('333', public_bytes.decode('utf-8'))


class TestSamplingLaneControls(unittest.TestCase):
    def _make_lane(self, tmp: Path, observer_fn, *, fail_start=None, log_text=''):
        eng_digest = _hex('a')
        build_ev = _hex('b')
        engine = SimpleNamespace(digest=eng_digest)
        build = WorkerResult(
            engine=eng_digest, operation='develop_build', status='built',
            node_ms=100, build=None, evidence=build_ev, data={'build_mode': 'independent_cold'},
        )
        service = _FakeService(tmp / 'svc-diag', fail_start=fail_start, log_text=log_text)
        worker = _FakeWorker(tmp / 'worker', service, eng_digest, build_ev)
        worker.root.mkdir(parents=True, exist_ok=True)
        quality = _FakeQuality(observer_fn)
        lane = SamplingLane(worker, quality)
        return lane, worker, engine, build

    def test_positive_control_passing_trial(self):
        with TemporaryDirectory() as td:
            tmp = Path(td)
            ns = [100]

            def obs(live, inputs, root, deadline):
                (root / 'observer.stdout').write_bytes(_valid_sampling_stdout(77))
                (root / 'observer.stderr').write_bytes(b'')

            def fake_identity(host, live, spec, root, op, policy, deadline, variant):
                ns[0] += 10
                return {}, {'service_id': live.service_id, 'start_ns': ns[0], 'end_ns': ns[0] + 5}

            lane, _, engine, build = self._make_lane(tmp, obs)
            with patch('evolveengine.v3_level3_sampling_lane.identity', side_effect=fake_identity), \
                 patch('evolveengine.v3_level3_sampling_lane._external_identity', return_value=False):
                ref = lane.run(engine, build, 60000, dict(milestone='final_nomination', stage=1, role='reference'))
                trial = lane.run(engine, build, 60000, dict(milestone='final_nomination', stage=1, role='trial'))

            self.assertEqual(ref.status, 'sampled')
            self.assertEqual(trial.status, 'sampled')
            self.assertEqual(trial.data['decision'], 'pass')
            self.assertTrue(lane.verify(ref))
            self.assertTrue(lane.verify(trial))
            self.assertEqual(lane.error_logs, {})

    def test_negative_control_request_timeout_and_artifact_publish(self):
        with TemporaryDirectory() as td:
            tmp = Path(td)
            ns = [100]
            call_count = [0]

            def obs(live, inputs, root, deadline):
                call_count[0] += 1
                if call_count[0] == 1:
                    (root / 'observer.stdout').write_bytes(_valid_sampling_stdout(77))
                    (root / 'observer.stderr').write_bytes(b'')
                    return
                (root / 'observer.stdout').write_bytes(b'')
                (root / 'observer.stderr').write_bytes(
                    b'Traceback (most recent call last):\n'
                    b'  File "/work/numeric.py", line 18, in post\n'
                    b'    with urlopen(req, timeout=40) as resp:\n'
                    b'TimeoutError: timed out\n'
                )
                raise ObservationUnavailable('observer exited with status 1')

            def fake_identity(host, live, spec, root, op, policy, deadline, variant):
                ns[0] += 10
                return {}, {'service_id': live.service_id, 'start_ns': ns[0], 'end_ns': ns[0] + 5}

            svc_log = (
                'INFO The server is fired up and ready to roll!\n'
                'WARNING sampling_seed is ignored with speculative decoding unless --enable-deterministic-inference is set.\n'
            )
            lane, _, engine, build = self._make_lane(tmp, obs, log_text=svc_log)
            with patch('evolveengine.v3_level3_sampling_lane.identity', side_effect=fake_identity), \
                 patch('evolveengine.v3_level3_sampling_lane._external_identity', return_value=False):
                ref = lane.run(engine, build, 60000, dict(milestone='final_nomination', stage=1, role='reference'))
                trial = lane.run(engine, build, 60000, dict(milestone='final_nomination', stage=1, role='trial'))

            self.assertEqual(ref.status, 'sampled')
            self.assertEqual(trial.status, 'insufficient_evidence')
            self.assertEqual(trial.data['decision'], 'incomplete')
            self.assertEqual(trial.data['phase'], 'sampling_trial')
            self.assertEqual(trial.data['failure_type'], 'request_timeout')
            self.assertEqual(trial.data['timeout_seconds'], 40)
            self.assertEqual(trial.data['observed_samples'], 0)
            self.assertIn('TimeoutError: timed out', trial.data['error_summary'])
            self.assertIn('sampling_seed is ignored', trial.data['error_summary'])
            self.assertTrue(lane.verify(trial))
            self.assertIn(trial.evidence, lane.error_logs)

            # Verify publication via DevelopmentArtifacts
            log_path, expected_sha = lane.error_logs[trial.evidence]
            self.assertEqual(expected_sha, trial.data['error_artifact'])
            artifacts = DevelopmentArtifacts()
            pin = artifacts.publish(log_path, kind='sampling_error_log', label='sampling test log', expected=expected_sha)
            self.assertEqual(pin, expected_sha)
            page = artifacts.query('read', identity=pin, offset=0)
            text = b64decode(page['data_b64']).decode('utf-8')
            self.assertIn('failure_type: request_timeout', text)
            self.assertIn('timeout_seconds: 40', text)

            # Tampering with sampling.public-log.txt fails lane.verify
            if log_path.exists():
                log_path.chmod(0o644)
                log_path.write_text('tampered\n', encoding='utf-8')
            self.assertFalse(lane.verify(trial))

    def test_negative_control_service_crash_and_missing_samples(self):
        with TemporaryDirectory() as td:
            tmp = Path(td)
            # 1. Service fails during start
            lane, _, engine, build = self._make_lane(
                tmp / 'crash',
                lambda *a, **kw: None,
                fail_start=ObservationUnavailable('service exited before healthy'),
                log_text='RuntimeError: CUDA out of memory\n',
            )
            res = lane.run(engine, build, 60000, dict(milestone='final_nomination', stage=1, role='reference'))
            self.assertEqual(res.status, 'insufficient_evidence')
            self.assertEqual(res.data['phase'], 'sampling_reference')
            self.assertEqual(res.data['failure_type'], 'service_unavailable')
            self.assertEqual(res.data['observed_samples'], 0)
            self.assertIn('CUDA out of memory', res.data['error_summary'])
            self.assertTrue(lane.verify(res))

            # 2. Missing samples (empty stdout)
            def empty_obs(live, inputs, root, deadline):
                (root / 'observer.stdout').write_bytes(b'')
                (root / 'observer.stderr').write_bytes(b'')

            lane2, _, engine2, build2 = self._make_lane(tmp / 'empty', empty_obs)
            with patch('evolveengine.v3_level3_sampling_lane.identity',
                       return_value=({}, {'service_id': 's1', 'start_ns': 10, 'end_ns': 20})), \
                 patch('evolveengine.v3_level3_sampling_lane._external_identity', return_value=False):
                res2 = lane2.run(engine2, build2, 60000, dict(milestone='final_nomination', stage=1, role='reference'))
            self.assertEqual(res2.status, 'insufficient_evidence')
            self.assertEqual(res2.data['failure_type'], 'missing_samples')
            self.assertEqual(res2.data['observed_samples'], 0)
            self.assertTrue(lane2.verify(res2))


class TestControllerInheritanceAndHistory(unittest.TestCase):
    def _make_contract(self):
        return SourceContract({'a.py': b'x = 1\n'})

    def _make_policy_and_e0(self, contract):
        e0 = contract.from_args({'files': {}})
        env = {'W1': 0.01, 'W2': 0.0107, 'W3': 0.0131, 'W4_hot': 0.0153, 'W4_cold': 0.01, 'W5': 0.01}
        g_env = {'w4_cold_e2e': 0.014, 'g64k_ttft': 0.01, 'g64k_decode': 0.0105, 'chunk_p95': 0.02}
        prec = {'W3': 1.025, 'W4_hot': 1.015, 'W4_cold': 1.015, 'W5': 1.015}
        replay = {'W1': 0.90, 'W2': 0.90, 'W3': 0.90, 'W4': 0.90, 'W5': 0.90}
        policy = natural_policy(
            _hex('0'), _hex('1'), env,
            chat_corpus=_hex('c'), replay_floors=replay, version=WORKBUDDY_V3_2_VERSION,
            scene_precision_targets=prec, guardrail_envelope=g_env,
        )
        e0_ref = WorkerResult(
            engine=e0.digest, operation='develop_measure', status='observed', node_ms=1000,
            build=_hex('e'), evidence=_hex('f'),
            data={
                'measurement_pair': 1,
                'measurement_inputs_sha256': _hex('9'),
                'timed_outputs_sha256': _hex('8'),
                'timing_mode': 'natural_eos',
                'timing_workload_sha256': policy['timing_workload_sha256'],
                'chat_corpus_sha256': policy['chat_corpus_sha256'],
                'output_authentication': {'status': 'verified'},
                'scenes': {},
            },
        )
        return e0, policy, {1: e0_ref}

    def test_milestone_screen_persists_incomplete_event_and_facts(self):
        with TemporaryDirectory() as td:
            tmp = Path(td)
            contract = self._make_contract()
            e0 = contract.from_args({'files': {}})
            cand = contract.from_args({'files': {'a.py': 'x = 2\n'}})
            rt = _runtime_lock()
            lineage = Lineage(tmp / 'lineage', rt)
            lineage.initialize(Snapshot.make({}, EMPTY, rt))

            build_ev = _hex('2')
            qual_ev = _hex('3')
            ref_ev = _hex('4')
            trial_ev = _hex('5')
            err_art = _hex('6')

            class _StubWorker:
                def verify(self, result):
                    return True

                def sampling(self, engine, build, cap, spec):
                    if spec['role'] == 'reference':
                        return WorkerResult(
                            engine=engine.digest, operation='develop_quality', status='sampled',
                            node_ms=500, build=build.evidence, evidence=ref_ev,
                            data={'protocol': SAMPLING_VERSION, 'challenge': spec, 'decision': 'reference'},
                        )
                    return WorkerResult(
                        engine=engine.digest, operation='develop_quality', status='insufficient_evidence',
                        node_ms=42000, build=build.evidence, evidence=trial_ev,
                        data={
                            'protocol': SAMPLING_VERSION,
                            'challenge': spec,
                            'decision': 'incomplete',
                            'phase': 'sampling_trial',
                            'failure_type': 'request_timeout',
                            'timeout_seconds': 40,
                            'observed_samples': 0,
                            'error_summary': 'sampling_trial request_timeout (observed_samples=0, timeout_seconds=40)',
                            'error_artifact': err_art,
                        },
                    )

            _, policy, _ = self._make_policy_and_e0(contract)
            with Journal(tmp / 'trajectory.sqlite3', external_serialization=True) as journal:
                run = Run(
                    journal, contract, lineage, _StubWorker(), deadline=None,
                    node_ms=None, calls=None,
                    reservations={'develop_build': 100000, 'develop_quality': 100000, 'develop_measure': 100000},
                    scoring=policy, paired_timing=True, weight_audit='bf16-external-review-v1',
                )
                run.e0 = e0
                run.add_engine(e0)
                run.add_engine(cand, e0.digest)
                b_wr = WorkerResult(
                    engine=cand.digest, operation='develop_build', status='built',
                    node_ms=100, build=None, evidence=build_ev, data={'build_mode': 'independent_cold'},
                )
                q_wr = WorkerResult(
                    engine=cand.digest, operation='develop_quality', status='valid',
                    node_ms=100, build=build_ev, evidence=qual_ev, data={'weight_observation': {'ok': True}},
                )
                run.receipts[build_ev] = b_wr
                run.receipts[qual_ev] = q_wr
                run.builds[cand.digest] = b_wr
                chosen = SimpleNamespace(engine=cand.digest, build=build_ev, quality=qual_ev)
                run.qualified[cand.digest] = chosen
                run.qualified_builds[(cand.digest, build_ev)] = chosen

                report = run.milestone_screen(chosen, 'final_nomination')
                self.assertEqual(report['status'], 'insufficient_evidence')
                self.assertEqual(report['decision'], 'incomplete')
                self.assertEqual(report['phase'], 'sampling_trial')
                self.assertEqual(report['failure_type'], 'request_timeout')
                self.assertEqual(report['timeout_seconds'], 40)
                self.assertEqual(report['observed_samples'], 0)
                self.assertEqual(report['error_artifact'], err_art)

                # milestone_sampling event persisted!
                ms_events = [ev for ev in run.events if ev.get('operation') == 'milestone_sampling']
                self.assertEqual(len(ms_events), 1)
                self.assertEqual(ms_events[0]['failure_type'], 'request_timeout')
                self.assertEqual(ms_events[0]['error_artifact'], err_art)

                # No free redraws: second call returns cached report without invoking worker again
                report2 = run.milestone_screen(chosen, 'final_nomination')
                self.assertEqual(report2, report)
                self.assertEqual(len(run.jobs), 2)

                # Facts & business_summary expose the sampling failure
                code, facts = run._rpc('facts', {}, 1, cand.digest)
                self.assertEqual(code, 200)
                self.assertIn('sampling_screens', facts)
                self.assertEqual(len(facts['sampling_screens']), 1)
                self.assertEqual(facts['sampling_screens'][0]['failure_type'], 'request_timeout')
                self.assertEqual(facts['sampling_screens'][0]['error_artifact'], err_art)

    def test_cross_run_inheritance_and_supplemental_diagnostics(self):
        with TemporaryDirectory() as td:
            tmp = Path(td)
            contract = self._make_contract()
            e0, policy, frozen_e0 = self._make_policy_and_e0(contract)
            cand = contract.from_args({'files': {'a.py': 'x = 3\n'}})

            prior_root = tmp / 'wbv3-v32-seg7'
            prior_run_dir = prior_root / 'run'
            prior_run_dir.mkdir(parents=True)

            build_ev = _hex('1')
            qual_ev = _hex('2')
            ref_ev = _hex('3')
            trial_ev = _hex('4')
            env_sha = _hex('a')

            b_wr = WorkerResult(
                engine=cand.digest, operation='develop_build', status='built',
                node_ms=100, build=None, evidence=build_ev,
                data={'build_mode': 'independent_cold', 'environment_sha256': env_sha},
            )
            q_wr = WorkerResult(
                engine=cand.digest, operation='develop_quality', status='valid',
                node_ms=200, build=build_ev, evidence=qual_ev,
                data={'weight_observation': {'ok': True}},
            )
            ref_wr = WorkerResult(
                engine=cand.digest, operation='develop_quality', status='sampled',
                node_ms=500, build=build_ev, evidence=ref_ev,
                data={
                    'protocol': SAMPLING_VERSION,
                    'challenge': {'milestone': 'final_nomination', 'stage': 1, 'role': 'reference'},
                    'decision': 'reference',
                },
            )
            # Legacy insufficient_evidence receipt WITHOUT diagnostic fields & WITHOUT milestone_sampling event
            trial_wr = WorkerResult(
                engine=cand.digest, operation='develop_quality', status='insufficient_evidence',
                node_ms=42000, build=build_ev, evidence=trial_ev,
                data={
                    'protocol': SAMPLING_VERSION,
                    'challenge': {'milestone': 'final_nomination', 'stage': 1, 'role': 'trial'},
                    'decision': 'incomplete',
                },
            )

            with Journal(prior_run_dir / 'trajectory.sqlite3', external_serialization=True) as j:
                j.event('business_scoring/policy', policy)
                src_e0 = j.put('level3_engine', contract.to_args(e0))
                j.event('dispatch/000001', dict(operation='engine_registered', engine=e0.digest, parent=None, source_object=src_e0))
                src_c = j.put('level3_engine', contract.to_args(cand))
                j.event('dispatch/000002', dict(operation='engine_registered', engine=cand.digest, parent=e0.digest, source_object=src_c))
                ord_n = 3
                for wr in (b_wr, q_wr, ref_wr, trial_wr):
                    oid = j.put('level3_worker_result', asdict(wr))
                    j.event(f'dispatch/{ord_n:06}', dict(operation='worker_settled', evidence=wr.evidence, result_object=oid))
                    ord_n += 1

            # 1. Even WITHOUT supplemental-diagnostics.json, incomplete sampling receipt is inherited!
            bundle_plain = load_inherited_evidence(
                [prior_root], contract=contract, frozen_e0_references=frozen_e0,
                target_score_policy=policy, expected_environment_sha256=env_sha,
            )
            key = (cand.digest, build_ev, 'final_nomination')
            self.assertIn(trial_ev, bundle_plain.receipts)
            self.assertIn(key, bundle_plain.sample_screens)
            self.assertEqual(bundle_plain.sample_screens[key]['decision'], 'incomplete')
            self.assertEqual(bundle_plain.sample_screens[key]['receipts'], [ref_ev, trial_ev])

            # 2. Add valid cryptographically bound supplemental-diagnostics.json
            diag_fields, pub_bytes = sanitize_sampling_failure(
                role='trial',
                exc=ObservationUnavailable('observer failed'),
                observer_stderr=b'File "/work/numeric.py", line 18, timeout=40\nTimeoutError: timed out\n',
                service_log=b'WARNING sampling_seed is ignored with speculative decoding.\n',
            )
            orig_trial_sha = digest(canonical(asdict(trial_wr)))
            sup_doc = {
                'schema': SUPPLEMENTAL_DIAGNOSTICS_SCHEMA,
                'entries': [{
                    'evidence': trial_ev,
                    'original_receipt_sha256': orig_trial_sha,
                    'engine': cand.digest,
                    'build': build_ev,
                    'milestone': 'final_nomination',
                    **diag_fields,
                    'public_log_text': pub_bytes.decode('utf-8'),
                }],
            }
            sup_path = prior_run_dir / 'supplemental-diagnostics.json'
            sup_path.write_bytes(canonical(sup_doc) + b'\n')

            bundle = load_inherited_evidence(
                [prior_root], contract=contract, frozen_e0_references=frozen_e0,
                target_score_policy=policy, expected_environment_sha256=env_sha,
            )
            self.assertEqual(len(bundle.supplemental_diagnostics), 1)
            # Original receipt remains 100% immutable
            self.assertEqual(bundle.receipts[trial_ev], trial_wr)
            screen = bundle.sample_screens[key]
            self.assertEqual(screen['decision'], 'incomplete')
            self.assertEqual(screen['failure_type'], 'request_timeout')
            self.assertEqual(screen['timeout_seconds'], 40)
            self.assertEqual(screen['observed_samples'], 0)
            self.assertEqual(screen['error_artifact'], diag_fields['error_artifact'])
            self.assertTrue(screen['supplemental_diagnostic'])

            # Import into a fresh Run and verify facts + history_search + history_artifact_read
            rt = _runtime_lock()
            lineage = Lineage(tmp / 'new-lineage', rt)
            lineage.initialize(Snapshot.make({}, EMPTY, rt))
            with Journal(tmp / 'new-run' / 'trajectory.sqlite3', external_serialization=True) as nj:
                new_run = Run(
                    nj, contract, lineage, SimpleNamespace(verify=lambda r: True), deadline=None,
                    node_ms=None, calls=None,
                    reservations={'develop_build': 100000, 'develop_quality': 100000, 'develop_measure': 100000},
                    scoring=policy, paired_timing=True, weight_audit='bf16-external-review-v1',
                    frozen_e0_references=frozen_e0, history_roots=[prior_root],
                )
                new_run.e0 = e0
                new_run.add_engine(e0)
                new_run.import_inherited_evidence(bundle)

                code, facts = new_run._rpc('facts', {}, 1, cand.digest)
                self.assertEqual(code, 200)
                self.assertEqual(facts['sampling_screens'][0]['failure_type'], 'request_timeout')
                self.assertEqual(facts['sampling_screens'][0]['timeout_seconds'], 40)
                self.assertTrue(facts['sampling_screens'][0]['supplemental_diagnostic'])

                # No free redraws across run boundary!
                chosen = SimpleNamespace(engine=cand.digest, build=build_ev, quality=qual_ev)
                cached = new_run.milestone_screen(chosen, 'final_nomination')
                self.assertEqual(cached['decision'], 'incomplete')
                self.assertEqual(cached['failure_type'], 'request_timeout')

                # History archive indexes supplemental error log & makes it searchable and readable
                archive = HistoricalArchive(
                    contract=contract, current_run_state=new_run, current_run_id='wbv3-v32-seg8',
                    prior_run_roots=[prior_root], current_scoring_policy=policy,
                )
                search_res = archive.history_search({'query': 'request_timeout'})
                self.assertTrue(search_res['hits'], 'expected request_timeout to be searchable in history')
                art_read = archive.history_artifact_read({'identity': diag_fields['error_artifact']})
                self.assertIn('TimeoutError: timed out', art_read['content'])
                self.assertIn('sampling_seed is ignored', art_read['content'])
                # Also readable directly by the original trial receipt evidence SHA
                by_ev = archive.history_artifact_read({'identity': trial_ev})
                self.assertEqual(by_ev['identity'], diag_fields['error_artifact'])
                self.assertIn('TimeoutError: timed out', by_ev['content'])
                # And history_read(kind='job', id=<short_prefix>) attaches supplemental_diagnostics while preserving immutable data
                job_read = archive.history_read({'kind': 'job', 'id': trial_ev[:12]})
                self.assertEqual(job_read['evidence'], trial_ev)
                self.assertEqual(len(job_read['supplemental_diagnostics']), 1)
                sup_entry = job_read['supplemental_diagnostics'][0]
                self.assertEqual(sup_entry['failure_type'], 'request_timeout')
                self.assertEqual(sup_entry['timeout_seconds'], 40)
                self.assertEqual(sup_entry['observed_samples'], 0)
                self.assertEqual(sup_entry['error_artifact'], diag_fields['error_artifact'])
                self.assertEqual(sup_entry['read_hint']['operation'], 'history_artifact_read')

            # 3. Tamper detection tests
            tampered_doc = json.loads(sup_path.read_text(encoding='utf-8'))
            tampered_doc['entries'][0]['public_log_text'] += 'tampered'
            sup_path.write_bytes(canonical(tampered_doc) + b'\n')
            with self.assertRaises(InheritedEvidenceTamperError):
                load_inherited_evidence(
                    [prior_root], contract=contract, frozen_e0_references=frozen_e0,
                    target_score_policy=policy, expected_environment_sha256=env_sha,
                )

            tampered_doc2 = json.loads(canonical(sup_doc).decode('utf-8'))
            tampered_doc2['entries'][0]['original_receipt_sha256'] = _hex('0')
            sup_path.write_bytes(canonical(tampered_doc2) + b'\n')
            with self.assertRaises(InheritedEvidenceTamperError):
                load_inherited_evidence(
                    [prior_root], contract=contract, frozen_e0_references=frozen_e0,
                    target_score_policy=policy, expected_environment_sha256=env_sha,
                )


if __name__ == '__main__':
    unittest.main()
