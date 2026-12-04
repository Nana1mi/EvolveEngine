import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from evolveengine.v3_level3_build import BuildLimits, BuildRequest, BuildError
from evolveengine.v3_level3_deploy import FP8_256K, FP8_SAFETENSORS
from evolveengine.v3_level3_source import (
    FP8_SGLANG_ARCHIVE_SHA256, FP8_SGLANG_REVISION, SGLANG_REVISION, SourceContract,
)
from experiments.spark26_gguf.level3 import node_preflight as node, replay_e0
from experiments.spark26_gguf.level3.observe_fp8_timing import SamplingClient
from experiments.spark26_gguf.level3.observe_text_timing import request


SAMPLING = dict(temperature=1, top_p=.95, top_k=-1, min_p=0,
                repetition_penalty=1, presence_penalty=0, frequency_penalty=0)


class Fp8RegistrationTest(unittest.TestCase):
    def test_registration_binds_fp8_profile_and_requires_new_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            registration = root / 'registration.json'
            corpus = root / 'corpus.jsonl'
            corpus.touch()
            pin = 'a' * 64
            settings = dict.fromkeys(('lock', 'archive', 'model_dir', 'anchor_d3', 'anchor_r1', 'memory_calibration'), str(root))
            settings.update(schema=node.SCHEMA, boot_id='test', gpu_uuid='test', model_format=FP8_SAFETENSORS,
                            launch_profile=FP8_256K, eos_contract=node.eos.PROTOCOL,
                            build_image='sha256:' + pin, build_image_id='sha256:' + pin,
                            runtime_image='sha256:' + pin, runtime_image_id='sha256:' + pin,
                            limits=asdict(BuildLimits()), node_ms=dict.fromkeys(
                                ('develop_build', 'develop_quality', 'develop_measure'), 120000),
                            timing_text={'path': str(corpus), 'corpus_sha256': pin, 'seed': pin, 'sampling': SAMPLING},
                            anchor_d3_sha256=pin, anchor_r1_sha256=pin,
                            observer_sha256={}, quality_rule_sha256=pin, measure_workload_sha256=pin,
                            memory_calibration_sha256=pin, native_backend_sha256=node.digest(
                                (node.ROOT / 'evolveengine/v3_level3_build.py').read_bytes()),
                            model_manifest={'model.safetensors': pin}, implementation_sha256={})

            def checked(value):
                raw = node.canonical(value) + b'\n'
                registration.write_bytes(raw)
                return node.checked_inputs(registration, node.digest(raw))

            with patch.object(node, 'implementation_pins', return_value={}):
                self.assertEqual(checked(settings), settings)
                with self.assertRaisesRegex(ValueError, 'registered together'):
                    checked(settings | {'launch_profile': 'diagnostic_eager'})
                without_timing = settings.copy()
                without_timing.pop('timing_text')
                with self.assertRaisesRegex(ValueError, 'real-text timing'):
                    checked(without_timing)
                with self.assertRaisesRegex(ValueError, 'same source contract'):
                    replay_e0.check_build_compatibility(settings, settings | {'model_format': 'bf16_safetensors'})

    def test_fp8_timing_uses_registered_values(self):
        seed = 'a' * 64
        text = {'corpus_sha256': seed, 'seed': seed, 'sampling': SAMPLING}
        _, first = node.collector_pins(text, launch_profile=FP8_256K)
        changed = text | {'sampling': SAMPLING | {'top_p': .9}}
        _, second = node.collector_pins(changed, launch_profile=FP8_256K)
        self.assertEqual(first['input_plan']['sampling'], SAMPLING)
        self.assertEqual(first['scenes']['W4'], ((12288, 128),) * 20)
        self.assertEqual(first['timed_waves'], 3)
        self.assertEqual(first['score_rule']['W4'], 'common_decode_tokens_per_s')
        self.assertNotEqual(node.digest(node.canonical(first)), node.digest(node.canonical(second)))
        with self.assertRaisesRegex(ValueError, 'stochastic'):
            node.collector_pins(text | {'sampling': SAMPLING | {'top_k': 1}}, launch_profile=FP8_256K)

        from json import loads
        from threading import Barrier
        client = SamplingClient(SAMPLING)
        with patch.object(client.client, 'open', side_effect=RuntimeError('test seam')) as send:
            with self.assertRaisesRegex(RuntimeError, 'test seam'):
                request([10, 11, 12], 24, Barrier(1), client=client, natural_eos=True)
        body = loads(send.call_args.args[0].data)
        self.assertEqual(body['sampling_params'], SAMPLING | {'max_new_tokens': 24, 'ignore_eos': False})

    def test_fp8_source_routing_and_build_pins(self):
        with patch.object(SourceContract, 'acquire_spark26_fp8_e0', return_value='fp8') as acquire:
            self.assertEqual(node.source_contract({'archive': '/fixture', 'model_format': FP8_SAFETENSORS}), 'fp8')
            acquire.assert_called_once_with(Path('/fixture'))
        self.assertTrue(node.native_sm100({'launch_profile': FP8_256K}))
        contract = SourceContract({'python/model.py': b''}, provenance={
            'revision': FP8_SGLANG_REVISION, 'archive_sha256': FP8_SGLANG_ARCHIVE_SHA256, 'target_precision': 'fp8',
        })
        build = BuildRequest.from_contract(contract, contract.from_args({'files': {}}), mode='independent_cold')
        self.assertEqual((build.revision, build.archive_sha256), (FP8_SGLANG_REVISION, FP8_SGLANG_ARCHIVE_SHA256))
        with self.assertRaises(BuildError):
            BuildRequest(build.candidate_id, {}, {}, revision=SGLANG_REVISION, archive_sha256=build.archive_sha256)

    def test_stochastic_calibration_requires_same_verified_workload(self):
        from evolveengine.v3_level3_evidence import FP8_FIXED_TIMING
        from experiments.spark26_gguf.level3.repeat_e0 import check_timing_pair

        pin = 'a' * 64
        settings = dict(launch_profile=FP8_256K, measure_workload_sha256=pin)
        scenes = {name: {'dev_score': 1} for name in ('W1', 'W2', 'W3', 'W4')}
        scenes['W4']['common_decode_toks_per_s'] = 1
        arm = dict(measurement_pair=3, measurement_inputs_sha256='b' * 64,
                   timed_outputs_sha256='c' * 64, streaming_timing_workload_sha256=pin,
                   timing_protocol=FP8_FIXED_TIMING, scenes=scenes)
        other = arm | {'timed_outputs_sha256': 'd' * 64}
        plan = {'timed_output_comparison': 'fixed_work_stochastic'}
        check_timing_pair(settings, plan, 3, [arm, other])
        with self.assertRaisesRegex(ValueError, 'differ in timed outputs'):
            check_timing_pair(settings, {}, 3, [arm, other])
        with self.assertRaisesRegex(ValueError, 'differ in timing requests'):
            check_timing_pair(settings, plan, 3, [arm, other | {'measurement_inputs_sha256': 'e' * 64}])
        with self.assertRaisesRegex(ValueError, 'lacks? the registered FP8 stochastic workload'):
            check_timing_pair(settings, plan, 3, [arm, other | {'streaming_timing_workload_sha256': 'f' * 64}])
        with self.assertRaisesRegex(ValueError, 'lacks? the registered FP8 stochastic workload'):
            check_timing_pair(settings, plan, 3, [arm, other | {'timing_mode': 'natural_eos'}])
        with self.assertRaisesRegex(ValueError, 'expected pair or timing fingerprints'):
            check_timing_pair(settings, plan, 3, [arm, other | {'timed_outputs_sha256': None}])
        with self.assertRaisesRegex(ValueError, 'differs from the common decode throughput'):
            wrong_score = scenes | {'W4': {'dev_score': 1, 'common_decode_toks_per_s': 2}}
            check_timing_pair(settings, plan, 3, [arm, other | {'scenes': wrong_score}])

    def test_common_decode_window_counts_deliveries_after_latest_first_token(self):
        from evolveengine.v3_level3_evidence import EvidenceError, _streaming_metrics

        first = dict(first_ns=1_000_000_000, last_ns=4_000_000_000, output=5,
                     chunk_progress=[[1_000_000_000, 1], [2_000_000_000, 2], [4_000_000_000, 5]])
        second = dict(first_ns=2_000_000_000, last_ns=6_000_000_000, output=6,
                      chunk_progress=[[2_000_000_000, 1], [3_000_000_000, 2], [6_000_000_000, 6]])
        got = _streaming_metrics([first, second])
        self.assertEqual(got['common_decode_seconds'], 2)
        self.assertEqual(got['common_decode_toks_per_s'], 2)
        self.assertEqual(got['common_decode_p20_lane_toks_per_s'], .5)
        self.assertEqual(got['p95_chunk_interval_ms'], 3000)
        stale = dict(first_ns=4_000_000_000, last_ns=5_000_000_000, output=2,
                     chunk_progress=[[4_000_000_000, 1], [5_000_000_000, 2]])
        self.assertIsNone(_streaming_metrics([first, stale])['common_decode_toks_per_s'])
        with self.assertRaisesRegex(EvidenceError, 'does not match stream bounds'):
            _streaming_metrics([first | {'output': 6}])
        with self.assertRaisesRegex(EvidenceError, 'must strictly advance'):
            invalid = first | {'chunk_progress': [[1_000_000_000, 1], [2_000_000_000, 1], [4_000_000_000, 5]]}
            _streaming_metrics([invalid])
