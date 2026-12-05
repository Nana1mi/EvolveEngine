"""FP8 control-host admission with synthetic, fully pinned replay artifacts."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json

from evolveengine.v3_harness import canonical, digest
from evolveengine.v3_level3_collect import QUALITY_CASES
from evolveengine.v3_level3_deploy import FP8_256K, FP8_SAFETENSORS
from evolveengine.v3_level3_evidence import FP8_FIXED_TIMING
from evolveengine.v3_level3_scoring import FP8_FIXED_VERSION, resolve_policy, weighted_score
from evolveengine.v3_level3_run import CORE
from experiments.spark26_gguf.level3 import control_run, launch_live as live, repeat_e0


def frozen(path, data):
    raw = canonical(data) + b'\n'
    path.write_bytes(raw)
    return dict(path=str(path), sha256=digest(raw))


def fixture(root):
    engine, workload = digest(b'e0'), digest(b'workload')
    sampling = dict(temperature=0.8, min_p=0, top_p=0.9, top_k=20,
                    repetition_penalty=1, presence_penalty=0, frequency_penalty=0)
    settings = dict(launch_profile=FP8_256K, model_format=FP8_SAFETENSORS,
                    measure_workload_sha256=workload, timing_text=dict(sampling=sampling))
    quality_data = dict(engine=engine, observed_peak_sample_bytes=5 << 30,
                        case_outcomes=dict.fromkeys(QUALITY_CASES, 'pass'))
    scores = {k: dict(dev_score=1) for k in ('W1', 'W2', 'W3', 'W4')}
    scores['W4']['common_decode_toks_per_s'] = 1

    def timing(index, arm):
        return dict(scenes=scores, measurement_pair=index, timing_protocol=FP8_FIXED_TIMING,
                    streaming_timing_workload_sha256=workload,
                    measurement_inputs_sha256=digest(f'pair-{index}'.encode()),
                    timed_outputs_sha256=digest(f'out-{index}-{arm}'.encode()))

    evidence = {
        'fp8_registration': frozen(root / 'reg.json', settings),
        'fp8_e0_replay': frozen(root / 'replay.json', dict(
            kind='trusted_engineering_replay_not_E0_E0_pair', profile=FP8_256K, engine=engine,
            verdicts=dict(develop_quality=dict(status='valid', data=quality_data), develop_measure=dict(
                status='observed', data=dict(timing(0, 'e0a'), engine=engine, profiler_enabled=False))))),
        'fp8_sampling_policy': frozen(root / 'sample.json', dict(
            schema='fp8-service-sampling-v1', cases={'0': [1], '9': [2], '18': [3], '27': [4]}, batch_size=4)),
    }
    registration_pin = evidence['fp8_registration']['sha256']
    cold_receipts, cold_pins, deployments = [], {}, {}
    for arm in ('e0a', 'e0b'):
        build, quality, measure, deployment = (digest(f'{arm}-{kind}'.encode()) for kind in ('build', 'quality', 'measure', 'dep'))
        cold_receipts.extend((build, quality, measure))
        deployments[arm] = deployment
        cold_pins[arm] = {
            'develop_build': frozen(root / f'{arm}-develop_build.json', dict(
                engine=engine, evidence=build, operation='develop_build', status='built',
                data=dict(build_mode='independent_cold', deployment=deployment)))['sha256'],
            'develop_quality': frozen(root / f'{arm}-develop_quality.json', dict(
                engine=engine, evidence=quality, build=build, operation='develop_quality', status='valid'))['sha256'],
        }
    evidence['fp8_cold_baseline'] = frozen(root / 'pair.json', dict(
        kind=control_run.PAIR_KIND, engine=engine, receipts=cold_receipts))
    spec = dict(baseline_sha256=evidence['fp8_cold_baseline']['sha256'], registration_sha256=registration_pin,
                timed_output_comparison='fixed_work_stochastic', execution_order=repeat_e0.ORDER,
                build_quality_measure_pins=cold_pins)
    plan_pin = digest(canonical(spec) + b'\n')
    frozen(root / 'noise-plan.json', dict(sha256=plan_pin, plan=spec))
    pairs = []
    for index, order in enumerate(repeat_e0.ORDER, 1):
        pair = []
        for arm in order:
            data = timing(index, arm)
            obs = digest(f'{arm}-observation-{index}'.encode())
            result = dict(status='observed', data=dict(data, engine=engine, receipt_id=obs))
            ref = frozen(root / f'pair-{index}-{arm}.json', dict(
                arm=arm, engine=engine, deployment=deployments[arm], node_ms=1, observation_sha256=obs, result=result))
            pair.append(dict(data, arm=arm, receipt=ref['sha256'], node_ms=1))
        pairs.append(pair)
    evidence['fp8_repeatability'] = frozen(root / 'result.json', dict(
        plan_sha256=plan_pin, registration_sha256=registration_pin, timing_workload_sha256=workload,
        receipts=pairs, **repeat_e0.summarize(pairs)))
    lease = dict(schema=live.WORKER_SCHEMA, engine_scope=live.ENGINEERING_EXPLORATION,
                 baseline_sha256=registration_pin, node_ms=None, jobs=None,
                 max_per_op=dict.fromkeys(CORE | {'develop_diagnostic'}, 120000), controls=dict(
                     replay='/var/tmp/fp8/replay.json', replay_sha256=evidence['fp8_e0_replay']['sha256'],
                     fp8_sampling_policy=dict(path='/var/tmp/fp8/sample.json', sha256=evidence['fp8_sampling_policy']['sha256'])))
    return engine, evidence, lease


class Fp8LiveAdmissionTests(TestCase):
    def test_fp8_sampling_refuses_identical_arms(self):
        from evolveengine.v3_level3_sampling_lane import SamplingLane

        reference = {'0': [[17], [18]]}
        self.assertFalse(SamplingLane(None, None, fp8_inputs=()).independent_draws(reference, reference.copy()))
        self.assertTrue(SamplingLane(None, None, fp8_inputs=()).independent_draws(reference, {'0': [[18], [17]]}))
        self.assertTrue(SamplingLane(None, None).independent_draws(reference, reference.copy()))

    def test_audit_admits_only_fresh_fp8_and_binds_calibration(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            engine, evidence, lease = fixture(root)
            config = json.loads((live.HERE / 'objective-exploration-fp8.json').read_bytes())
            config_ref = frozen(root / 'config.json', config)
            runtime = {'fixture': True}
            plan = dict(schema=live.SCHEMA, scope=live.ENGINEERING_SCOPE, acceptance_sha256=live.ACCEPTANCE_SHA,
                        controller_sha256=live.controller_pins(), config_sha256=config_ref['sha256'],
                        runtime_sha256=digest(canonical(runtime)), evidence=evidence, holdout=None, corpus_sha256=None,
                        allowed_resources=dict(server='spark-c3bc', paid_deepseek=True, paid_research=False,
                                               formal_w=False, holdout_disclosure=False),
                        worker=dict(entry='/var/tmp/fp8/experiments/spark26_gguf/level3/worker_stdio.py',
                                    judge_deps='/var/tmp/fp8/deps', report='/var/tmp/fp8/report',
                                    registration='/var/tmp/fp8/registration.json', authorization='/var/tmp/fp8/lease.json',
                                    lease=frozen(root / 'lease.json', lease)))
            approval_path = root / 'admission.json'
            with patch.object(live, 'profile_and_runtime', return_value=({}, runtime)):
                _, admitted, *_ = live.audit(frozen(approval_path, plan), config_path=Path(config_ref['path']))
                self.assertEqual(admitted['fp8_e0_engine'], engine)
                policy = resolve_policy(admitted['registered_scoring'])
                self.assertEqual(weighted_score(dict(W1=0.99, W2=1, W3=1, W4=1.2), policy['weight_percent']), 1.2)
                self.assertEqual(policy['sampling_policy_sha256'], evidence['fp8_sampling_policy']['sha256'])
                prompt = live.system_for(admitted)
                self.assertIn('Spark-X2.6-1.7B FP8 safetensors checkpoint', prompt)
                self.assertIn('20 concurrent requests of 12,288 input tokens and 128 generated tokens', prompt)
                self.assertIn('independent sampling quality check', prompt)
                self.assertIn('empty H0, with fresh Memory, History and Research', prompt)
                self.assertNotIn('BF16', prompt)
                self.assertNotIn('GGUF', prompt)
                self.assertNotIn('all prior and current runs', prompt)
                self.assertIn('External research is disabled', prompt)
                self.assertIn('Use the pinned E0 source and evidence collected within this run.', prompt)
                self.assertNotIn('reviewed public reference cache', prompt)
                with self.assertRaisesRegex(ValueError, 'fresh E0/H0'):
                    open_config = frozen(root / 'open.json', config | {'research': live.OPEN_RESEARCH})
                    live.audit(frozen(approval_path, plan | {'config_sha256': open_config['sha256']}),
                               config_path=Path(open_config['path']))
                with self.assertRaisesRegex(ValueError, 'fresh E0/H0'):
                    live.audit(frozen(approval_path, plan | {'seed_candidate': {}}), config_path=Path(config_ref['path']))
                (root / 'pair-3-e0a.json').write_bytes(b'bad')
                with self.assertRaisesRegex(ValueError, 'fingerprint mismatch'):
                    live.audit(frozen(approval_path, plan), config_path=Path(config_ref['path']))
