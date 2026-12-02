"""Modular acceptance & negative-control tests for:
- P0: workbuddy-agent-serving-v3.2 (uniform 0.975 six-scene floor, all other gates unchanged)
- P0: Cross-run lossless receipt inheritance, offline rescoring, tamper rejection, anti-laundering
- P1: Separately versioned confirmation_policy (pure ee_runtime.json certified reuse, Pair 1 promotion,
      JIT-CUDA negative controls, final_nomination_only sampling trigger with preserved no-free-redraws)
- P1: Observatory cross-run continuous lineage, transition markers, and zero resource double-counting
"""
from dataclasses import asdict
import json
from math import exp, log
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from evolveengine import (
    observatory as obs_api,
    observatory_data as obs_data,
    v3_level3_inherit as inherit,
    v3_level3_policy as conf_policy,
    v3_level3_scoring as business,
    v3_level3_weight_audit as weights,
)
from evolveengine.v3_harness import canonical, digest
from evolveengine.v3_level3_evidence import BOUND_REPLAY
from evolveengine.v3_level3_run import WorkerResult, explore
from evolveengine.v3_level3_source import SourceContract
from evolveengine.v3_provider import MeteredLimits


ENV_A = 'a' * 64
ENV_B = 'b' * 64
WORKLOAD_SHA = '1' * 64
CORPUS_SHA = '2' * 64
CAL_SHA = '3' * 64
INPUTS_P1 = '4' * 64
INPUTS_P2 = '5' * 64
INPUTS_OTHER = '6' * 64
WHEELS_BASE = {'sglang': '7' * 64, 'sgl_kernel': '8' * 64}
WHEELS_TAMPER = {'sglang': '7' * 64, 'sgl_kernel': '9' * 64}
DEP_E0 = 'd' * 64
DEP_C1 = 'e' * 64
DEP_C2 = 'f' * 64


def _make_contract(tmp: Path) -> SourceContract:
    base = {
        'python/sglang/kernels/ops/attention/extend_attention.py': b'BLOCK_M = 64\n',
        'python/sglang/jit_kernel/custom_op.cu': b'__global__ void f() {}\n',
        'sgl-kernel/csrc/gemm.cu': b'void gemm() {}\n',
    }
    return SourceContract(base)


def _policy(version: str):
    env = {'W1': 0.01, 'W2': 0.0107, 'W3': 0.0131, 'W4_hot': 0.0153, 'W4_cold': 0.01, 'W5': 0.01}
    g_env = {'w4_cold_e2e': 0.014, 'g64k_ttft': 0.01, 'g64k_decode': 0.0105, 'chunk_p95': 0.02}
    prec = {'W3': 1.025, 'W4_hot': 1.015, 'W4_cold': 1.015, 'W5': 1.015}
    replay = {'W1': 0.90, 'W2': 0.90, 'W3': 0.90, 'W4': 0.90, 'W5': 0.90}
    return business.natural_policy(
        CAL_SHA, WORKLOAD_SHA, env,
        chat_corpus=CORPUS_SHA, replay_floors=replay, version=version,
        scene_precision_targets=prec, guardrail_envelope=g_env,
    )


def _make_measure_data(pair_idx: int, inputs_sha: str, *, scene_mults=None, g_mults=None,
                       verified_replay: bool = True):
    sm = dict(W1=1.0, W2=1.0, W3=1.0, W4_hot=1.0, W4_cold=1.0, W5=1.0)
    if scene_mults:
        sm.update(scene_mults)
    gm = dict(w4_cold_e2e=1.0, g64k_ttft=1.0, g64k_decode=1.0, chunk_p95=1.0)
    if g_mults:
        gm.update(g_mults)
    # Positive ratio = candidate faster than E0 (higher TPS, lower TTFT/E2E/chunk_p95)
    w4_cold_ttft = 2000.0 / sm['W4_cold']
    # Normalized E2E = ttft + 2047 * tpot -> choose tpot so normalized_e2e = 50000 / gm['w4_cold_e2e']
    target_norm = 50000.0 / gm['w4_cold_e2e']
    w4_cold_tpot = max(1.0, (target_norm - w4_cold_ttft) / 2047.0)
    scenes = {
        'W1': {'dev_score': 50.0 * sm['W1'], 'output_toks_per_s': 50.0 * sm['W1'], 'chunk_p95_ms': 20.0 / gm['chunk_p95']},
        'W2': {'dev_score': 0.65 * sm['W2'], 'ttft_ms': 1500.0 / sm['W2'], 'chunk_p95_ms': 22.0 / gm['chunk_p95']},
        'W3': {'dev_score': 41.0 * sm['W3'], 'output_toks_per_s': 285.0 * sm['W3'], 'chunk_p95_ms': 25.0 / gm['chunk_p95']},
        'W4': {
            'dev_score': 4.0 * sm['W4_hot'],
            'w4_hot_decode_tps': 38.0 * sm['W4_hot'],
            'w4_cold_ttft_ms': w4_cold_ttft,
            'w4_cold_e2e_ms': target_norm,
            'chunk_p95_ms': 26.0 / gm['chunk_p95'],
        },
        'W5': {'dev_score': 28.8 * sm['W5'], 'output_toks_per_s': 508.0 * sm['W5'], 'chunk_p95_ms': 36.0 / gm['chunk_p95']},
    }
    concurrent_requests = [
        {'scene': 'W4', 'wave': 1, 'lane': 6, 'ttft_ms': w4_cold_ttft, 'tpot_ms': w4_cold_tpot, 'completed_ms': target_norm, 'tokens': 2048, 'finish_reason': 'stop'},
        {'scene': 'W4', 'wave': 1, 'lane': 7, 'ttft_ms': w4_cold_ttft, 'tpot_ms': w4_cold_tpot, 'completed_ms': target_norm, 'tokens': 2048, 'finish_reason': 'stop'},
    ]
    req_key = 'a' * 64
    out_sha = digest(canonical(dict(pair=pair_idx, sm=sm)))
    timed_outputs = {s: {req_key: {'sha256': out_sha, 'tokens': 512, 'finish_reason': 'stop'}} for s in ('W1', 'W2', 'W3', 'W4', 'W5')}
    outputs_map = {req_key: [out_sha, 512, 'stop']}
    auth = (
        dict(method=BOUND_REPLAY, status='verified', replay_receipt=digest(canonical(('rep', pair_idx, out_sha))),
             agreement={s: {'requests': 1, 'exact': 1, 'same_positions': 512, 'positions': 512, 'rate': 1.0}
                        for s in ('W1', 'W2', 'W3', 'W4', 'W5')})
        if verified_replay else dict(method=BOUND_REPLAY, status='deferred_to_confirmation')
    )
    return dict(
        timing_mode='natural_eos',
        timing_workload_sha256=WORKLOAD_SHA,
        chat_corpus_sha256=CORPUS_SHA,
        replay_protocol=BOUND_REPLAY,
        measurement_pair=pair_idx,
        measurement_inputs_sha256=inputs_sha,
        timed_outputs_sha256=digest(canonical(outputs_map)),
        timed_request_outputs=timed_outputs,
        scenes=scenes,
        guardrails={'G64K': {'ttft_ms': 10000.0 / gm['g64k_ttft'], 'decode_tokens_per_s': 35.5 * gm['g64k_decode']}},
        concurrent_requests=concurrent_requests,
        unfinished_count=0,
        output_authentication=auth,
    )


def _frozen_e0_refs(e0_digest: str, inputs_p1=INPUTS_P1, inputs_p2=INPUTS_P2):
    refs = {}
    for p, inp in ((1, inputs_p1), (2, inputs_p2)):
        data = _make_measure_data(p, inp, verified_replay=True)
        ev = digest(canonical(('e0-ref', e0_digest, p, inp)))
        refs[p] = WorkerResult(engine=e0_digest, operation='develop_measure', status='observed',
                               node_ms=1000, build=None, evidence=ev, data=data)
    return refs


class FakeWorker:
    """Deterministic fake Worker recording every operation call and issuing verifiable WorkerResults."""
    def __init__(self, contract, *, env_sha=ENV_A, measure_profiles=None, sampling_decisions=None):
        self.contract = contract
        self.env_sha = env_sha
        self.measure_profiles = dict(measure_profiles or {})  # engine_digest -> (scene_mults, g_mults)
        self.sampling_decisions = dict(sampling_decisions or {})  # (engine_digest, milestone) -> 'pass'|'different'
        self.calls = []
        self.records = {}
        self.deployments = {}
        self._seq = 0

    def verify(self, result):
        return self.records.get(result.evidence) == result

    def _next_ev(self, tag):
        self._seq += 1
        return digest(canonical((tag, self._seq, self.env_sha)))

    def __call__(self, op, engine, build, cap):
        self.calls.append((op, engine.digest, build.evidence if build else None, 'normal'))
        if op == 'develop_build':
            if build is None:
                mode = 'independent_cold'
                dep = digest(canonical(('dep-cold', engine.digest, self._seq)))
                data = dict(build_mode=mode, build_ms=100, environment_sha256=self.env_sha,
                            deployment=dep, wheels=dict(WHEELS_BASE))
            else:
                parent_eng = self.deployments[build.evidence]['engine']
                impact = conf_policy.classify_build_impact(engine, parent_eng, self.contract)
                mode = 'component_source_only' if (impact['runtime_only_reusable'] or impact['identical_source']) else 'component_python'
                dep = digest(canonical(('dep-comp', engine.digest, build.evidence, self._seq)))
                data = dict(build_mode=mode, build_ms=10, environment_sha256=self.env_sha,
                            parent_build=build.evidence, parent_deployment=build.data['deployment'],
                            deployment=dep, base_wheels=dict(WHEELS_BASE))
            ev = self._next_ev(('build', engine.digest, mode))
            wr = WorkerResult(engine=engine.digest, operation='develop_build', status='built',
                              node_ms=50 if mode != 'independent_cold' else 500, build=None, evidence=ev, data=data)
            self.records[ev] = wr
            self.deployments[ev] = dict(engine=engine, deployment=data['deployment'])
            return wr
        if op == 'develop_quality':
            ev = self._next_ev(('qual', engine.digest, build.evidence))
            data = dict(
                case_outcomes={'numeric_32': 'pass', 'natural_eos_4': 'pass', 'autoregressive_full_vocab': 'pass',
                               'mixed_tail_absolute': 'pass', 'paired_cancel_numeric': 'pass',
                               'long_context_logprob_16k_64k': 'pass'},
                weight_observation=dict(policy='bf16-external-review-v1', observed_sha256='c' * 64),
            )
            wr = WorkerResult(engine=engine.digest, operation='develop_quality', status='valid',
                              node_ms=100, build=build.evidence, evidence=ev, data=data)
            self.records[ev] = wr
            return wr
        raise AssertionError(f'unexpected op {op}')

    def independent_build(self, engine, cap):
        self.calls.append(('develop_build', engine.digest, None, 'independent_cold'))
        dep = digest(canonical(('dep-indep', engine.digest, self._seq)))
        ev = self._next_ev(('indep-build', engine.digest))
        data = dict(build_mode='independent_cold', build_ms=500, environment_sha256=self.env_sha,
                    deployment=dep, wheels=dict(WHEELS_BASE))
        wr = WorkerResult(engine=engine.digest, operation='develop_build', status='built',
                          node_ms=500, build=None, evidence=ev, data=data)
        self.records[ev] = wr
        self.deployments[ev] = dict(engine=engine, deployment=dep)
        return wr

    def measure(self, engine, build, cap, pair_index, *, verify_replay=True):
        self.calls.append(('develop_measure', engine.digest, build.evidence, f'pair{pair_index}:rep={verify_replay}'))
        assert build.evidence in self.deployments, 'live Worker called with unmounted build!'
        inp = INPUTS_P1 if pair_index == 1 else INPUTS_P2
        sm, gm = self.measure_profiles.get(engine.digest, ({}, {}))
        data = _make_measure_data(pair_index, inp, scene_mults=sm, g_mults=gm, verified_replay=verify_replay)
        ev = self._next_ev(('measure', engine.digest, build.evidence, pair_index))
        wr = WorkerResult(engine=engine.digest, operation='develop_measure', status='observed',
                          node_ms=400 if verify_replay else 200, build=build.evidence, evidence=ev, data=data)
        self.records[ev] = wr
        return wr

    def sampling(self, engine, build, cap, challenge):
        self.calls.append(('develop_quality_sample', engine.digest, build.evidence, f"{challenge['milestone']}:{challenge['role']}"))
        assert build.evidence in self.deployments, 'live Worker sampling called with unmounted build!'
        ev = self._next_ev(('sample', engine.digest, build.evidence, challenge))
        data = dict(challenge=challenge)
        if challenge['role'] == 'reference':
            self._last_ref = ev
        else:
            decision = self.sampling_decisions.get((engine.digest, challenge['milestone']), 'pass')
            data['reference'] = self._last_ref
            data['decision'] = decision
        wr = WorkerResult(engine=engine.digest, operation='develop_quality', status='sampled',
                          node_ms=80, build=build.evidence, evidence=ev, data=data)
        self.records[ev] = wr
        return wr


class FakeLease:
    def __init__(self):
        self.spent_input = 100
        self.spent_output = 50
        self.rows = []
        self.rejections = []
        self.deadline = None


def _run_scripted_explore(run_dir: Path, contract: SourceContract, worker: FakeWorker, *,
                          scoring, confirmation_policy=None, frozen_refs=None, seed_engine=None,
                          history_roots=None, inherit_prior_evidence=False, script_fn=None):
    run_dir.mkdir(parents=True, exist_ok=True)
    runtime = dict(pi_version='1.0.0', pi_image='a' * 64, node_version='20.0.0',
                   package_lock_sha='b' * 64, runner_sha='c' * 64, base_config_sha='d' * 64)
    limits = MeteredLimits(None, None, None, None, 32768, 1 << 20)
    reservations = {'develop_build': 10000, 'develop_quality': 10000, 'develop_measure': 10000}

    def launcher(engine, current, prompt, gateway, *, seconds, draft):
        class _RpcClient:
            @staticmethod
            def dispatch(op, args):
                code, _ctype, raw = gateway.dispatch(f'/rpc/{op}', json.dumps(args).encode('utf-8'), f'Bearer {gateway.token}')
                return code, json.loads(raw.decode('utf-8'))
        if script_fn is not None:
            script_fn(_RpcClient(), engine)
        return dict(isolated_state_removed=True, socket_removed=True, unchanged_install=True,
                    relay_settled=True, pi_reader_settled=True, timed_out=False, pi_exit=0, pi_errors=0,
                    provider_rows=[], gateway_events=[])

    def lease_factory(*_args, **_kwargs):
        return FakeLease()

    return explore(
        run_dir / 'run', contract, worker, launcher, lease_factory, runtime,
        'Explore', limits, node_ms=None, calls=None, reservations=reservations,
        bootstrap_measure=True, paired_timing=True, scoring=scoring,
        seed_engine=seed_engine, continuous=True, weight_audit='bf16-external-review-v1',
        frozen_e0_references=frozen_refs, history_roots=history_roots,
        confirmation_policy=confirmation_policy, inherit_prior_evidence=inherit_prior_evidence,
        current_run_id=run_dir.name,
    )


class V32ScoringProtocolTests(unittest.TestCase):
    def test_v32_only_changes_six_scene_floors_to_0975(self):
        p31 = _policy(business.WORKBUDDY_V3_1_VERSION)
        p32 = _policy(business.WORKBUDDY_V3_2_VERSION)
        self.assertEqual(p32['version'], 'workbuddy-agent-serving-v3.2')
        self.assertEqual(p32['scene_floor_mode'], 'uniform_0.975')
        self.assertEqual(p32['scene_floors'], {k: 0.975 for k in business.WORKBUDDY_V2_WEIGHTS})
        # Every other rule is byte-for-byte identical to v3.1
        for k in ('weight_percent', 'guardrail_floors', 'guardrail_log_envelope', 'scene_log_envelope',
                  'scene_precision_targets', 'minimum_pairs', 'chunk_p95_ceiling_ms', 'w4_cold_e2e_mode',
                  'w4_cold_e2e_target_tokens', 'replay_audit_floors', 'sla_targets_tps'):
            self.assertEqual(p32[k], p31[k], f'v3.2 unexpectedly diverged on {k}')
        self.assertEqual(business.resolve_policy(p32), p32)

    def test_v32_accepts_w5_0985_but_rejects_w5_0974_and_keeps_guardrails_strict(self):
        p31 = _policy(business.WORKBUDDY_V3_1_VERSION)
        p32 = _policy(business.WORKBUDDY_V3_2_VERSION)
        e0 = '0' * 64
        eng = 'a' * 64
        bld = 'b' * 64
        ref1 = {'evidence': '1' * 64, 'engine': e0, 'operation': 'develop_measure', 'status': 'observed', 'frozen_e0': True}
        ref2 = {'evidence': '2' * 64, 'engine': e0, 'operation': 'develop_measure', 'status': 'observed', 'frozen_e0': True}

        def jobs_for(w5_ratio: float, g64k_dec: float = 1.03):
            b_row = {'operation': 'develop_build', 'engine': eng, 'evidence': bld, 'status': 'built',
                     'data': {'build_mode': 'independent_cold'}}
            m1 = {
                'operation': 'develop_measure', 'engine': eng, 'build': bld, 'evidence': 'c' * 64, 'status': 'observed',
                'data': {'measurement_pair': 1, 'measurement_inputs_sha256': INPUTS_P1,
                         'output_authentication': {'status': 'not_run'}},
                'performance': {
                    'reference': ref1['evidence'],
                    'scene_ratios': {'W1': 1.05, 'W2': 1.55, 'W3': 1.01, 'W4_hot': 1.04, 'W4_cold': 1.54, 'W5': w5_ratio},
                    'guardrail_ratios': {'w4_cold_e2e': 1.03, 'g64k_ttft': 1.28, 'g64k_decode': g64k_dec, 'chunk_p95': 0.99},
                    'unfinished_count': 0, 'candidate_chunk_p95_ms': 38.0,
                },
            }
            m2 = {
                'operation': 'develop_measure', 'engine': eng, 'build': bld, 'evidence': 'd' * 64, 'status': 'observed',
                'data': {'measurement_pair': 2, 'measurement_inputs_sha256': INPUTS_P2,
                         'output_authentication': {'status': 'verified'}},
                'performance': {
                    'reference': ref2['evidence'],
                    'scene_ratios': {'W1': 1.05, 'W2': 1.55, 'W3': 1.01, 'W4_hot': 1.04, 'W4_cold': 1.54, 'W5': w5_ratio},
                    'guardrail_ratios': {'w4_cold_e2e': 1.03, 'g64k_ttft': 1.28, 'g64k_decode': g64k_dec, 'chunk_p95': 0.99},
                    'unfinished_count': 0, 'candidate_chunk_p95_ms': 38.0,
                },
            }
            return [ref1, ref2, b_row, m1, m2]

        # W5=0.985: regression under v3.1 (0.990 floor), eligible under v3.2 (0.975 floor)
        s31 = business.summarize_build(jobs_for(0.985), eng, bld, p31)
        s32 = business.summarize_build(jobs_for(0.985), eng, bld, p32)
        self.assertEqual(s31['status'], 'regression')
        self.assertEqual(s31['below_floor'], ['W5'])
        self.assertEqual(s32['status'], 'eligible')
        self.assertTrue(s32['eligible_for_delivery'])
        self.assertEqual(s32['below_floor'], [])

        # W5=0.974: still regression under v3.2!
        s32_low = business.summarize_build(jobs_for(0.974), eng, bld, p32)
        self.assertEqual(s32_low['status'], 'regression')
        self.assertEqual(s32_low['below_floor'], ['W5'])

        # Guardrail g64k_decode=0.980: STILL regression under v3.2 (guardrails untouched!)
        s32_guard = business.summarize_build(jobs_for(0.995, g64k_dec=0.980), eng, bld, p32)
        self.assertEqual(s32_guard['status'], 'regression')
        self.assertEqual(s32_guard['below_floor'], ['g64k_decode'])

    def test_v32_objective_config_separates_scoring_and_confirmation_policy(self):
        root = Path(__file__).resolve().parents[1]
        v31_cfg = json.loads((root / 'experiments/spark26_gguf/level3/objective-exploration-bf16-workbuddy-v3.1.json').read_text('utf-8'))
        v32_cfg = json.loads((root / 'experiments/spark26_gguf/level3/objective-exploration-bf16-workbuddy-v3.2.json').read_text('utf-8'))
        self.assertEqual(v31_cfg['scoring'], business.WORKBUDDY_V3_1_VERSION)
        self.assertNotIn('confirmation_policy', v31_cfg)  # Legacy rollback config untouched
        self.assertEqual(v32_cfg['scoring'], business.WORKBUDDY_V3_2_VERSION)
        self.assertEqual(v32_cfg['confirmation_policy'], conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1)
        self.assertTrue(v32_cfg['inherit_prior_evidence'])


class BuildImpactAndCertificationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.contract = _make_contract(Path(self.tmp.name))
        self.e0 = self.contract.from_args({'files': {}})

    def tearDown(self):
        self.tmp.cleanup()

    def test_jit_cuda_never_misclassified_as_python_and_cannot_bypass_cold_build(self):
        jit_cand = self.contract.from_args({
            'files': {'python/sglang/jit_kernel/custom_op.cu': '__global__ void f() { /* fast */ }\n'}
        })
        impact = conf_policy.classify_build_impact(jit_cand, self.e0, self.contract)
        self.assertEqual(impact['changed_files']['python/sglang/jit_kernel/custom_op.cu'], 'jit_native')
        self.assertFalse(impact['runtime_only_reusable'])
        self.assertTrue(impact['requires_independent_cold'])

        # Even pure Python file edit is NOT exempted in v1
        py_cand = self.contract.from_args({
            'files': {'python/sglang/kernels/ops/attention/extend_attention.py': 'BLOCK_M = 32\n'}
        })
        py_impact = conf_policy.classify_build_impact(py_cand, self.e0, self.contract)
        self.assertEqual(py_impact['changed_files']['python/sglang/kernels/ops/attention/extend_attention.py'], 'python_source')
        self.assertFalse(py_impact['runtime_only_reusable'])
        self.assertTrue(py_impact['requires_independent_cold'])

        # Pure ee_runtime.json edit IS runtime_only_reusable
        rt_cand = self.contract.from_args({'files': {'ee_runtime.json': '{"chunked-prefill-size": 16384}\n'}})
        rt_impact = conf_policy.classify_build_impact(rt_cand, self.e0, self.contract)
        self.assertEqual(rt_impact['changed_files'], {'ee_runtime.json': 'runtime_config'})
        self.assertTrue(rt_impact['runtime_only_reusable'])
        self.assertFalse(rt_impact['requires_independent_cold'])

    def test_certification_negative_controls_for_build_identity_and_policy_separation(self):
        rt_cand = self.contract.from_args({'files': {'ee_runtime.json': '{"chunked-prefill-size": 16384}\n'}})
        cold_e0 = WorkerResult(
            engine=self.e0.digest, operation='develop_build', status='built', node_ms=500, build=None,
            evidence='1' * 64,
            data={'build_mode': 'independent_cold', 'environment_sha256': ENV_A, 'deployment': DEP_E0, 'wheels': WHEELS_BASE},
        )
        valid_rt_build = WorkerResult(
            engine=rt_cand.digest, operation='develop_build', status='built', node_ms=10, build=None,
            evidence='2' * 64,
            data={
                'build_mode': 'component_source_only', 'environment_sha256': ENV_A,
                'parent_build': cold_e0.evidence, 'parent_deployment': DEP_E0,
                'deployment': DEP_C1, 'base_wheels': WHEELS_BASE,
            },
        )
        engines = {self.e0.digest: self.e0, rt_cand.digest: rt_cand}
        receipts = {cold_e0.evidence: cold_e0, valid_rt_build.evidence: valid_rt_build}

        # Under legacy policy: rejected!
        leg = conf_policy.evaluate_build_certification(
            rt_cand.digest, valid_rt_build, receipts=receipts, engines=engines, contract=self.contract,
            confirmation_policy=conf_policy.LEGACY_CONFIRMATION_POLICY,
        )
        self.assertFalse(leg['certified'])

        # Under layered v1 policy: certified!
        ok = conf_policy.evaluate_build_certification(
            rt_cand.digest, valid_rt_build, receipts=receipts, engines=engines, contract=self.contract,
            confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
        )
        self.assertTrue(ok['certified'])
        self.assertEqual(ok['kind'], 'certified_runtime_reuse')
        self.assertEqual(ok['cold_ancestor_build'], cold_e0.evidence)

        # Negative control 1: wheel hash mismatch
        bad_wheels = WorkerResult(
            engine=rt_cand.digest, operation='develop_build', status='built', node_ms=10, build=None,
            evidence='3' * 64,
            data={**valid_rt_build.data, 'base_wheels': WHEELS_TAMPER},
        )
        r_bad_w = conf_policy.evaluate_build_certification(
            rt_cand.digest, bad_wheels, receipts={**receipts, bad_wheels.evidence: bad_wheels},
            engines=engines, contract=self.contract,
            confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
        )
        self.assertFalse(r_bad_w['certified'])
        self.assertEqual(r_bad_w['reason'], 'wheel_hashes_mismatch')

        # Negative control 2: environment_sha256 mismatch
        bad_env = WorkerResult(
            engine=rt_cand.digest, operation='develop_build', status='built', node_ms=10, build=None,
            evidence='4' * 64,
            data={**valid_rt_build.data, 'environment_sha256': ENV_B},
        )
        r_bad_e = conf_policy.evaluate_build_certification(
            rt_cand.digest, bad_env, receipts={**receipts, bad_env.evidence: bad_env},
            engines=engines, contract=self.contract,
            confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
        )
        self.assertFalse(r_bad_e['certified'])
        self.assertEqual(r_bad_e['reason'], 'environment_sha256_mismatch')

        # Negative control 3: parent_deployment mismatch
        bad_dep = WorkerResult(
            engine=rt_cand.digest, operation='develop_build', status='built', node_ms=10, build=None,
            evidence='5' * 64,
            data={**valid_rt_build.data, 'parent_deployment': DEP_C2},
        )
        r_bad_d = conf_policy.evaluate_build_certification(
            rt_cand.digest, bad_dep, receipts={**receipts, bad_dep.evidence: bad_dep},
            engines=engines, contract=self.contract,
            confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
        )
        self.assertFalse(r_bad_d['certified'])
        self.assertEqual(r_bad_d['reason'], 'parent_deployment_mismatch')

        # Negative control 4: uncertified parent (component_python, not independent_cold)
        non_cold_parent = WorkerResult(
            engine=self.e0.digest, operation='develop_build', status='built', node_ms=20, build=None,
            evidence='6' * 64,
            data={'build_mode': 'component_python', 'environment_sha256': ENV_A, 'deployment': DEP_E0, 'base_wheels': WHEELS_BASE},
        )
        child_of_non_cold = WorkerResult(
            engine=rt_cand.digest, operation='develop_build', status='built', node_ms=10, build=None,
            evidence='7' * 64,
            data={**valid_rt_build.data, 'parent_build': non_cold_parent.evidence},
        )
        r_bad_p = conf_policy.evaluate_build_certification(
            rt_cand.digest, child_of_non_cold,
            receipts={non_cold_parent.evidence: non_cold_parent, child_of_non_cold.evidence: child_of_non_cold},
            engines=engines, contract=self.contract,
            confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
        )
        self.assertFalse(r_bad_p['certified'])
        self.assertIn('uncertified_parent', r_bad_p['reason'])


class CrossRunInheritanceAndConfirmationTests(unittest.TestCase):
    def test_end_to_end_v31_to_v32_inheritance_rescore_anti_laundering_and_pair1_promotion(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            contract = _make_contract(root)
            e0 = contract.from_args({'files': {}})
            frozen_refs = _frozen_e0_refs(e0.digest)

            cand_a = contract.from_args({'files': {'python/sglang/kernels/ops/attention/extend_attention.py': 'BLOCK_M = 32\n'}})
            cand_b = contract.from_args({'files': {
                'python/sglang/kernels/ops/attention/extend_attention.py': 'BLOCK_M = 32\n',
                'ee_runtime.json': '{"chunked-prefill-size": 16384}\n',
            }})
            cand_c_samp_fail = contract.from_args({'files': {'ee_runtime.json': '{"bf16-gemm-backend": "gemv"}\n'}})
            cand_d_weight_rej = contract.from_args({'files': {'ee_runtime.json': '{"chunked-prefill-size": 4096}\n'}})

            profiles = {
                cand_a.digest: ({'W1': 1.05, 'W2': 1.36, 'W3': 1.01, 'W4_hot': 1.04, 'W4_cold': 1.38, 'W5': 0.996}, {'g64k_ttft': 1.20}),
                # cand_b has W5=0.985 -> regression under v3.1 (0.990 floor), eligible under v3.2 (0.975 floor)!
                cand_b.digest: ({'W1': 1.05, 'W2': 1.56, 'W3': 1.01, 'W4_hot': 1.04, 'W4_cold': 1.55, 'W5': 0.985}, {'g64k_ttft': 1.29}),
                cand_c_samp_fail.digest: ({'W1': 1.06, 'W2': 1.40, 'W3': 1.02, 'W4_hot': 1.05, 'W4_cold': 1.40, 'W5': 0.998}, {'g64k_ttft': 1.22}),
                cand_d_weight_rej.digest: ({'W1': 1.05, 'W2': 1.30, 'W3': 1.01, 'W4_hot': 1.03, 'W4_cold': 1.30, 'W5': 0.996}, {'g64k_ttft': 1.15}),
            }
            sampling_dec = {
                (cand_a.digest, 'historical_best'): 'pass',
                (cand_c_samp_fail.digest, 'historical_best'): 'different',  # Sampling failure!
                (cand_d_weight_rej.digest, 'historical_best'): 'pass',
            }

            run1_dir = root / 'run-v31'
            w1 = FakeWorker(contract, env_sha=ENV_A, measure_profiles=profiles, sampling_decisions=sampling_dec)

            def script_run1(gateway, _engine):
                # Build, qualify, and cold-confirm A (eligible under v3.1), B (2 cold pairs + replay, W5=0.985 -> regression under v3.1),
                # C (sampling_different), and D (later marked weight_audit_rejected)
                for eng_obj, parent_id in (
                    (cand_a, e0.digest),
                    (cand_b, cand_a.digest),
                    (cand_c_samp_fail, e0.digest),
                    (cand_d_weight_rej, e0.digest),
                ):
                    code, sub = gateway.dispatch('candidate_submit', {'parent': parent_id, 'files': {k: v.decode() for k, v in dict(eng_obj.edits).items()}})
                    assert code == 200 and sub['engine'] == eng_obj.digest
                    code, _ = gateway.dispatch('develop_build', {'engine': eng_obj.digest})
                    assert code == 200
                    code, _ = gateway.dispatch('develop_quality', {'engine': eng_obj.digest})
                    assert code == 200
                    if eng_obj is cand_b:
                        # Cold build + quality + Pair 1 + Pair 2 with replay explicitly so v3.2 has complete cold evidence
                        code, _ = gateway.dispatch('confirm_cold_build', {'engine': eng_obj.digest})
                        assert code == 200
                        code, _ = gateway.dispatch('develop_quality', {'engine': eng_obj.digest})
                        assert code == 200
                        code, m1 = gateway.dispatch('develop_measure', {'engine': eng_obj.digest})
                        assert code == 200
                        code, m2 = gateway.dispatch('develop_measure', {'engine': eng_obj.digest})
                        assert code == 200
                        # Also mark verified replay on cand_b pair 2 directly via worker call? confirm_performance stops after pair1 regression,
                        # so let's verify cand_b's 2 pairs were recorded cleanly; we'll test replay too via cand_b pair2 below.
                    else:
                        code, conf = gateway.dispatch('confirm_performance', {'engine': eng_obj.digest})
                        assert code == 200
                # Save pause marker so Run 1 pauses cleanly after segment 0
                (run1_dir / 'run' / 'pause-after-segment').write_text('pause\n', encoding='utf-8')

            # Force verified_replay=True on cand_b's Pair 2 in FakeWorker for full cold+replay rescoring check
            orig_measure = w1.measure
            def measure_with_replay_on_p2(engine, build, cap, pair_index, *, verify_replay=True):
                if engine.digest == cand_b.digest and pair_index == 2:
                    verify_replay = True
                return orig_measure(engine, build, cap, pair_index, verify_replay=verify_replay)
            w1.measure = measure_with_replay_on_p2

            res1 = _run_scripted_explore(
                run1_dir, contract, w1,
                scoring=_policy(business.WORKBUDDY_V3_1_VERSION),
                confirmation_policy=conf_policy.LEGACY_CONFIRMATION_POLICY,
                frozen_refs=frozen_refs,
                script_fn=script_run1,
            )
            self.assertEqual(res1['stop_cause'], 'operator_pause_after_segment')
            # Mark Candidate D's cold build as weight_audit_rejected in Run 1
            d_cold_ev = next(j['evidence'] for j in res1['jobs']
                             if j.get('operation') == 'develop_build' and j.get('engine') == cand_d_weight_rej.digest
                             and (j.get('data') or {}).get('build_mode') == 'independent_cold')
            rej_file = run1_dir / 'run' / 'weight-audit' / 'rejections' / cand_d_weight_rej.digest / d_cold_ev
            rej_file.parent.mkdir(parents=True, exist_ok=True)
            rej_file.write_text('rejected\n', encoding='utf-8')

            # Hash Run 1's immutable SQLite ledger before Run 2 reads it
            run1_db_sha_before = digest((run1_dir / 'run' / 'trajectory.sqlite3').read_bytes())

            # Now launch Run 2 under v3.2 + certified-overlay-final-sampling-v1 + inherit_prior_evidence=True!
            cand_e_runtime = contract.from_args({'files': {'ee_runtime.json': '{"chunked-prefill-size": 8192}\n'}})
            profiles[cand_e_runtime.digest] = ({'W1': 1.07, 'W2': 1.62, 'W3': 1.03, 'W4_hot': 1.06, 'W4_cold': 1.60, 'W5': 0.992}, {'g64k_ttft': 1.32})
            sampling_dec[(cand_e_runtime.digest, 'final_nomination')] = 'pass'

            run2_dir = root / 'run-v32'
            w2 = FakeWorker(contract, env_sha=ENV_A, measure_profiles=profiles, sampling_decisions=sampling_dec)
            observed_facts = {}
            observed_responses = {}

            def script_run2(gateway, _engine):
                code, f = gateway.dispatch('facts', {})
                assert code == 200
                observed_facts.update(f)

                # 1. Confirming inherited eligible cand_a does 0 Worker calls!
                calls_before_a = len(w2.calls)
                code, conf_a = gateway.dispatch('confirm_performance', {'engine': cand_a.digest})
                assert code == 200 and conf_a['status'] == 'eligible'
                observed_responses['calls_for_inherited_a'] = len(w2.calls) - calls_before_a

                # 2. Confirming inherited cand_b (W5=0.985) is NOW eligible under v3.2 with 0 Worker calls!
                calls_before_b = len(w2.calls)
                code, conf_b = gateway.dispatch('confirm_performance', {'engine': cand_b.digest})
                assert code == 200 and conf_b['status'] == 'eligible'
                observed_responses['calls_for_inherited_b'] = len(w2.calls) - calls_before_b

                # 3. Anti-laundering: cand_c (sampling_different in Run 1) CANNOT finish even if rebuilt!
                code, fin_c = gateway.dispatch('finish_exploration', {'engine': cand_c_samp_fail.digest})
                observed_responses['fin_c'] = (code, fin_c)

                # 4. Anti-laundering: cand_d (weight_audit_rejected in Run 1) CANNOT finish!
                code, fin_d = gateway.dispatch('finish_exploration', {'engine': cand_d_weight_rej.digest})
                observed_responses['fin_d'] = (code, fin_d)

                # 5. Pure ee_runtime.json child cand_e over live cold E0:
                #    develop_build (component_source_only -> CERTIFIED!) -> develop_quality -> develop_measure (Pair 1)
                #    -> confirm_performance SKIPS cold rebuild, SKIPS duplicate quality, PROMOTES Pair 1, runs ONLY Pair 2 + Replay!
                #    -> historical_best does NOT burn sampling; finish_exploration runs independent final_nomination sampling!
                code, sub_e = gateway.dispatch('candidate_submit', {'parent': e0.digest, 'files': {'ee_runtime.json': '{"chunked-prefill-size": 8192}\n'}})
                assert code == 200 and sub_e['engine'] == cand_e_runtime.digest
                code, b_e = gateway.dispatch('develop_build', {'engine': cand_e_runtime.digest})
                assert code == 200 and b_e['data']['build_mode'] == 'component_source_only'
                code, q_e = gateway.dispatch('develop_quality', {'engine': cand_e_runtime.digest})
                assert code == 200
                code, m1_e = gateway.dispatch('develop_measure', {'engine': cand_e_runtime.digest})
                assert code == 200

                calls_before_confirm_e = list(w2.calls)
                code, conf_e = gateway.dispatch('confirm_performance', {'engine': cand_e_runtime.digest})
                assert code == 200 and conf_e['status'] == 'eligible'
                calls_during_confirm_e = w2.calls[len(calls_before_confirm_e):]
                observed_responses['confirm_e_calls'] = calls_during_confirm_e
                observed_responses['conf_e'] = conf_e

                # Nominate cand_e -> triggers ONE independent final_nomination sampling challenge!
                calls_before_fin_e = list(w2.calls)
                code, fin_e = gateway.dispatch('finish_exploration', {'engine': cand_e_runtime.digest})
                assert code == 200 and fin_e['status'] == 'proposal_then_continue'
                observed_responses['fin_e_calls'] = w2.calls[len(calls_before_fin_e):]

                (run2_dir / 'run' / 'pause-after-segment').write_text('pause\n', encoding='utf-8')

            res2 = _run_scripted_explore(
                run2_dir, contract, w2,
                scoring=_policy(business.WORKBUDDY_V3_2_VERSION),
                confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
                frozen_refs=frozen_refs,
                seed_engine=cand_a,
                history_roots=[run1_dir],
                inherit_prior_evidence=True,
                script_fn=script_run2,
            )

            # Verify Run 1 ledger was NEVER modified
            self.assertEqual(digest((run1_dir / 'run' / 'trajectory.sqlite3').read_bytes()), run1_db_sha_before)
            # Verify seed_engine cand_a was inherited with ZERO re-build/re-quality/re-measure calls!
            self.assertTrue(any(ev.get('operation') == 'seed_candidate_inherited' and ev.get('seed') == cand_a.digest for ev in res2['events']))
            self.assertFalse(any(c[1] == cand_a.digest for c in w2.calls))
            self.assertEqual(observed_responses['calls_for_inherited_a'], 0)
            self.assertEqual(observed_responses['calls_for_inherited_b'], 0)
            # Verify cand_b was rescored from v3.1 regression -> v3.2 eligible and surfaced as inherited best!
            self.assertEqual(observed_facts['best_eligible']['engine'], cand_b.digest)
            # Verify anti-laundering blocks both cand_c and cand_d
            self.assertEqual(observed_responses['fin_c'][0], 409)
            self.assertEqual(observed_responses['fin_c'][1]['qualification']['status'], 'sampling_different')
            self.assertEqual(observed_responses['fin_d'][0], 409)
            self.assertEqual(observed_responses['fin_d'][1]['qualification']['status'], 'weight_audit_rejected')
            # Verify pure ee_runtime.json confirm_performance executed ONLY Pair 2 with replay (NO cold build, NO duplicate quality, NO duplicate Pair 1, NO historical_best sampling!)
            self.assertEqual(len(observed_responses['confirm_e_calls']), 1)
            self.assertEqual(observed_responses['confirm_e_calls'][0][0], 'develop_measure')
            self.assertEqual(observed_responses['confirm_e_calls'][0][3], 'pair2:rep=True')
            self.assertEqual(observed_responses['conf_e']['build_certification']['kind'], 'certified_runtime_reuse')
            # Verify historical_best did NOT run sampling, while final_nomination DID run independent reference+trial sampling!
            self.assertTrue(any(ev.get('operation') == 'historical_best_recorded' and ev.get('engine') == cand_e_runtime.digest for ev in res2['events']))
            self.assertEqual([c[3] for c in observed_responses['fin_e_calls']], ['final_nomination:reference', 'final_nomination:trial'])
            # Verify Run 2 node_ms ONLY counts Run 2's live Worker jobs (ZERO double-counting from Run 1!)
            live_node_ms = sum(j['node_ms'] for j in res2['jobs'] if not j.get('inherited'))
            self.assertEqual(res2['node_ms'], live_node_ms)
            self.assertTrue(all(j['node_ms'] == 0 for j in res2['jobs'] if j.get('inherited')))
            # Verify stage_proposal recorded certified build & confirmation_policy
            self.assertEqual(len(res2['stage_proposals']), 1)
            self.assertTrue(res2['stage_proposals'][0]['cold_verified'])
            self.assertEqual(res2['confirmation_policy']['version'], conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1)
            prop_ev = next(ev for ev in res2['events'] if ev.get('operation') == 'stage_proposal')
            self.assertEqual(prop_ev['confirmation_policy'], conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1)
            self.assertEqual(prop_ev['build_certification']['kind'], 'certified_runtime_reuse')

    def test_tamper_environment_mismatch_e0_mismatch_and_crash_recovery(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            contract = _make_contract(root)
            e0 = contract.from_args({'files': {}})
            frozen_refs = _frozen_e0_refs(e0.digest)
            cand_a = contract.from_args({'files': {'ee_runtime.json': '{"chunked-prefill-size": 16384}\n'}})
            profiles = {cand_a.digest: ({'W1': 1.05, 'W2': 1.40, 'W3': 1.01, 'W4_hot': 1.03, 'W4_cold': 1.40, 'W5': 0.996}, {'g64k_ttft': 1.2})}

            run1_dir = root / 'run-crashed'
            w1 = FakeWorker(contract, env_sha=ENV_A, measure_profiles=profiles)

            def script_run1(gateway, _engine):
                gateway.dispatch('candidate_submit', {'parent': e0.digest, 'files': {'ee_runtime.json': '{"chunked-prefill-size": 16384}\n'}})
                gateway.dispatch('develop_build', {'engine': cand_a.digest})
                gateway.dispatch('develop_quality', {'engine': cand_a.digest})
                gateway.dispatch('confirm_performance', {'engine': cand_a.digest})
                (run1_dir / 'run' / 'pause-after-segment').write_text('pause\n', encoding='utf-8')

            _run_scripted_explore(run1_dir, contract, w1, scoring=_policy(business.WORKBUDDY_V3_1_VERSION),
                                  frozen_refs=frozen_refs, script_fn=script_run1)

            # Simulate mid-run crash: remove result.json so only durable trajectory.sqlite3 remains!
            (run1_dir / 'run' / 'result.json').unlink()
            bundle_crash = inherit.load_inherited_evidence(
                [run1_dir], contract=contract, frozen_e0_references=frozen_refs,
                target_score_policy=_policy(business.WORKBUDDY_V3_2_VERSION),
                expected_environment_sha256=ENV_A, weight_audit='bf16-external-review-v1',
            )
            self.assertEqual(len(bundle_crash.rescore_summary), 1)
            self.assertEqual(bundle_crash.rescore_summary[0]['status'], 'eligible')

            # Negative control A: environment_sha256 mismatch skips builds & measures!
            bundle_env_mismatch = inherit.load_inherited_evidence(
                [run1_dir], contract=contract, frozen_e0_references=frozen_refs,
                target_score_policy=_policy(business.WORKBUDDY_V3_2_VERSION),
                expected_environment_sha256=ENV_B, weight_audit='bf16-external-review-v1',
            )
            self.assertEqual(bundle_env_mismatch.rescore_summary, [])
            self.assertTrue(any(s['reason'] == 'environment_sha256_mismatch' for s in bundle_env_mismatch.skipped_receipts))

            # Negative control B: frozen E0 inputs mismatch skips measures!
            other_refs = _frozen_e0_refs(e0.digest, inputs_p1=INPUTS_OTHER, inputs_p2=INPUTS_OTHER)
            bundle_e0_mismatch = inherit.load_inherited_evidence(
                [run1_dir], contract=contract, frozen_e0_references=other_refs,
                target_score_policy=_policy(business.WORKBUDDY_V3_2_VERSION),
                expected_environment_sha256=ENV_A, weight_audit='bf16-external-review-v1',
            )
            self.assertEqual(bundle_e0_mismatch.rescore_summary, [])
            self.assertTrue(any(s['reason'] == 'e0_inputs_mismatch' for s in bundle_e0_mismatch.skipped_receipts))

            # Negative control C: Tampering with SQLite WorkerResult content triggers InheritedEvidenceTamperError!
            db_path = run1_dir / 'run' / 'trajectory.sqlite3'
            conn = sqlite3.connect(db_path)
            oid, content = conn.execute("SELECT id, content FROM objects WHERE kind = 'level3_worker_result' LIMIT 1").fetchone()
            tampered = content.replace('"observed"', '"observed" ')  # even subtle tamper or score edit
            doc = json.loads(content)
            doc['node_ms'] = doc['node_ms'] + 1
            conn.execute("UPDATE objects SET content = ? WHERE id = ?", (canonical(doc).decode(), oid))
            conn.commit()
            conn.close()

            with self.assertRaises(inherit.InheritedEvidenceTamperError):
                inherit.load_inherited_evidence(
                    [run1_dir], contract=contract, frozen_e0_references=frozen_refs,
                    target_score_policy=_policy(business.WORKBUDDY_V3_2_VERSION),
                    expected_environment_sha256=ENV_A, weight_audit='bf16-external-review-v1',
                    strict_tamper=True,
                )

    def test_python_and_jit_cuda_still_require_independent_cold_and_final_sampling_never_reuses_historical(self):
        with TemporaryDirectory() as td:
            root = Path(td)
            contract = _make_contract(root)
            e0 = contract.from_args({'files': {}})
            frozen_refs = _frozen_e0_refs(e0.digest)

            jit_cand = contract.from_args({'files': {'python/sglang/jit_kernel/custom_op.cu': '__global__ void f() { int x=1; }\n'}})
            py_cand = contract.from_args({'files': {'python/sglang/kernels/ops/attention/extend_attention.py': 'BLOCK_M = 32\n'}})
            profiles = {
                jit_cand.digest: ({'W1': 1.05, 'W2': 1.30, 'W3': 1.01, 'W4_hot': 1.03, 'W4_cold': 1.30, 'W5': 0.995}, {'g64k_ttft': 1.15}),
                py_cand.digest: ({'W1': 1.05, 'W2': 1.35, 'W3': 1.01, 'W4_hot': 1.04, 'W4_cold': 1.35, 'W5': 0.996}, {'g64k_ttft': 1.20}),
            }
            # Final nomination fails ('different') on py_cand; verify rebuild cannot redraw!
            sampling_dec = {
                (jit_cand.digest, 'final_nomination'): 'pass',
                (py_cand.digest, 'final_nomination'): 'different',
            }
            run_dir = root / 'run-v32-controls'
            w = FakeWorker(contract, env_sha=ENV_A, measure_profiles=profiles, sampling_decisions=sampling_dec)
            observed = {}

            def script(gateway, _engine):
                # 1. JIT CUDA edit must still trigger independent_cold on confirm_performance
                gateway.dispatch('candidate_submit', {'parent': e0.digest, 'files': {'python/sglang/jit_kernel/custom_op.cu': '__global__ void f() { int x=1; }\n'}})
                gateway.dispatch('develop_build', {'engine': jit_cand.digest})
                gateway.dispatch('develop_quality', {'engine': jit_cand.digest})
                gateway.dispatch('develop_measure', {'engine': jit_cand.digest})
                calls_before = len(w.calls)
                code, conf_jit = gateway.dispatch('confirm_performance', {'engine': jit_cand.digest})
                assert code == 200 and conf_jit['status'] == 'eligible'
                observed['jit_confirm_calls'] = w.calls[calls_before:]

                # 2. Pure .py edit must ALSO still trigger independent_cold on confirm_performance
                gateway.dispatch('candidate_submit', {'parent': e0.digest, 'files': {'python/sglang/kernels/ops/attention/extend_attention.py': 'BLOCK_M = 32\n'}})
                gateway.dispatch('develop_build', {'engine': py_cand.digest})
                gateway.dispatch('develop_quality', {'engine': py_cand.digest})
                calls_before_py = len(w.calls)
                code, conf_py = gateway.dispatch('confirm_performance', {'engine': py_cand.digest})
                assert code == 200 and conf_py['status'] == 'eligible'
                observed['py_confirm_calls'] = w.calls[calls_before_py:]

                # 3. Attempting finish_exploration on py_cand triggers final_nomination -> 'different' -> 409!
                code1, fin1 = gateway.dispatch('finish_exploration', {'engine': py_cand.digest})
                observed['fin_py_1'] = (code1, fin1)
                # Rebuilding py_cand cold again MUST NOT grant a free redraw!
                gateway.dispatch('confirm_cold_build', {'engine': py_cand.digest})
                gateway.dispatch('develop_quality', {'engine': py_cand.digest})
                code2, fin2 = gateway.dispatch('finish_exploration', {'engine': py_cand.digest})
                observed['fin_py_2'] = (code2, fin2)

                (run_dir / 'run' / 'pause-after-segment').write_text('pause\n', encoding='utf-8')

            _run_scripted_explore(
                run_dir, contract, w,
                scoring=_policy(business.WORKBUDDY_V3_2_VERSION),
                confirmation_policy=conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
                frozen_refs=frozen_refs, script_fn=script,
            )
            # Both JIT CUDA and Python edits forced independent_cold build!
            self.assertTrue(any(c[0] == 'develop_build' and c[3] == 'independent_cold' for c in observed['jit_confirm_calls']))
            self.assertTrue(any(c[0] == 'develop_build' and c[3] == 'independent_cold' for c in observed['py_confirm_calls']))
            # Final nomination rejection blocked both first attempt and rebuild attempt (no free redraws)
            self.assertEqual(observed['fin_py_1'][0], 409)
            self.assertEqual(observed['fin_py_1'][1]['status'], 'final_sampling_not_passed')
            self.assertEqual(observed['fin_py_2'][0], 409)
            self.assertEqual(observed['fin_py_2'][1]['qualification']['status'], 'sampling_different')


class ObservatoryContinuousLineageTests(unittest.TestCase):
    def test_stitch_runs_deduplicates_points_and_resources_and_marks_protocol_switches(self):
        p_e0 = '0' * 64
        eng1 = '1' * 64
        eng2 = '2' * 64
        pt1_id = 'a' * 64
        pt2_id = 'b' * 64
        pt3_id = 'c' * 64

        snap1 = obs_data.empty('run-v3', 'RUN V3', 'controller')
        snap1.update(
            status='paused', baseline=p_e0,
            scoring={'version': 'workbuddy-agent-serving-v3', 'weight_percent': business.WORKBUDDY_V2_WEIGHTS,
                     'scene_floors': {k: 0.99 for k in business.WORKBUDDY_V2_WEIGHTS}, 'guardrail_floors': {},
                     'scene_precision_targets': {}, 'minimum_pairs': 2, 'sla_targets_tps': [40.0, 50.0]},
            confirmation_policy={'version': conf_policy.LEGACY_CONFIRMATION_POLICY},
            versions=[{'id': p_e0, 'iteration': 0}, {'id': eng1, 'iteration': 1, 'parent': p_e0}],
            points=[{'id': pt1_id, 'engine': eng1, 'iteration': 1, 'index': 1, 'pair': 1, 'aggregate': 1.015,
                     'aggregate_kind': 'weighted_score', 'ratios': {k: 1.015 for k in business.WORKBUDDY_V2_WEIGHTS},
                     'scenes': {}, 'reference_scenes': {}, 'resources': {'wall_ms': 1000, 'node_ms': 500}, 'known_quality': True}],
            resources={'wall_ms': 2000, 'node_ms': 1000, 'input_tokens': 10000, 'output_tokens': 500, 'requests': 10, 'ledger_rmb': 1.25},
        )
        snap2 = obs_data.empty('run-v31', 'RUN V31', 'controller')
        snap2.update(
            status='paused', baseline=p_e0,
            scoring={'version': 'workbuddy-agent-serving-v3.1', 'weight_percent': business.WORKBUDDY_V2_WEIGHTS,
                     'scene_floors': {k: 0.99 for k in business.WORKBUDDY_V2_WEIGHTS}, 'guardrail_floors': {},
                     'scene_precision_targets': {}, 'minimum_pairs': 2, 'sla_targets_tps': [40.0, 50.0]},
            confirmation_policy={'version': conf_policy.LEGACY_CONFIRMATION_POLICY},
            versions=[{'id': p_e0, 'iteration': 0}, {'id': eng1, 'iteration': 1, 'parent': p_e0}, {'id': eng2, 'iteration': 2, 'parent': eng1}],
            points=[
                # Duplicate pt1_id simulates inherited receipt; must NOT be plotted twice!
                dict(snap1['points'][0]),
                {'id': pt2_id, 'engine': eng2, 'iteration': 2, 'index': 2, 'pair': 1, 'aggregate': 1.113,
                 'aggregate_kind': 'weighted_score', 'ratios': {k: 1.113 for k in business.WORKBUDDY_V2_WEIGHTS},
                 'scenes': {}, 'reference_scenes': {}, 'resources': {'wall_ms': 1500, 'node_ms': 800}, 'known_quality': True},
            ],
            resources={'wall_ms': 3000, 'node_ms': 1500, 'input_tokens': 20000, 'output_tokens': 1000, 'requests': 20, 'ledger_rmb': 2.50},
        )
        snap3 = obs_data.empty('run-v32', 'RUN V32', 'controller')
        snap3.update(
            status='no_terminal_receipt', baseline=p_e0,
            scoring={'version': 'workbuddy-agent-serving-v3.2', 'weight_percent': business.WORKBUDDY_V2_WEIGHTS,
                     'scene_floors': {k: 0.975 for k in business.WORKBUDDY_V2_WEIGHTS}, 'guardrail_floors': {},
                     'scene_precision_targets': {}, 'minimum_pairs': 2, 'sla_targets_tps': [40.0, 50.0]},
            confirmation_policy={'version': conf_policy.CERTIFIED_OVERLAY_FINAL_SAMPLING_V1},
            versions=[{'id': p_e0, 'iteration': 0}, {'id': eng2, 'iteration': 1, 'parent': eng1}],
            points=[
                {'id': pt3_id, 'engine': eng2, 'iteration': 1, 'index': 1, 'pair': 2, 'aggregate': 1.152,
                 'aggregate_kind': 'weighted_score', 'ratios': {k: 1.152 for k in business.WORKBUDDY_V2_WEIGHTS},
                 'scenes': {}, 'reference_scenes': {}, 'resources': {'wall_ms': 1200, 'node_ms': 600}, 'known_quality': True},
            ],
            resources={'wall_ms': 2500, 'node_ms': 1200, 'input_tokens': 15000, 'output_tokens': 800, 'requests': 15, 'ledger_rmb': 1.75},
        )

        stitched = obs_data.stitch_runs([snap1, snap2, snap3])
        self.assertTrue(stitched['is_continuous_lineage'])
        self.assertEqual(stitched['lineage_runs'], ['run-v3', 'run-v31', 'run-v32'])
        # Deduplicated points: 3 unique measurements, NOT 4!
        self.assertEqual([p['id'] for p in stitched['points']], [pt1_id, pt2_id, pt3_id])
        self.assertEqual([p['index'] for p in stitched['points']], [1, 2, 3])
        # Deduplicated versions: E0, eng1, eng2
        self.assertEqual([v['id'] for v in stitched['versions']], [p_e0, eng1, eng2])
        # Cumulative resources equal exact sum of each run's fresh resources (ZERO double-counting!)
        self.assertEqual(stitched['resources']['wall_ms'], 7500)
        self.assertEqual(stitched['resources']['node_ms'], 3700)
        self.assertEqual(stitched['resources']['input_tokens'], 45000)
        self.assertEqual(stitched['resources']['output_tokens'], 2300)
        self.assertAlmostEqual(stitched['resources']['ledger_rmb'], 5.50, places=6)
        # Transition markers explicitly capture BOTH protocol switches!
        self.assertEqual(len(stitched['transitions']), 2)
        self.assertEqual(stitched['transitions'][0]['kind'], 'protocol_switch')
        self.assertIn('v3 → v3.1', stitched['transitions'][0]['label'])
        self.assertEqual(stitched['transitions'][1]['kind'], 'protocol_switch')
        self.assertIn('v3.1 → v3.2', stitched['transitions'][1]['label'])
        self.assertIn('layered-cert-v1', stitched['transitions'][1]['label'])
        # Store preserves backward-compatible runs() while exposing all-lineage snapshot
        # AND excludes unrelated legacy published runs from the active WorkBuddy lineage!
        with TemporaryDirectory() as td:
            p1 = Path(td) / 'r1.json'
            p2 = Path(td) / 'r2.json'
            p_legacy = Path(td) / 'legacy-01.json'
            snap_legacy = obs_data.empty('legacy-01', 'LEGACY 01', 'controller')
            snap_legacy.update(status='delivered', baseline='9' * 64, scoring={'version': 'legacy'})
            p1.write_text(json.dumps(snap1), encoding='utf-8')
            p2.write_text(json.dumps(snap2), encoding='utf-8')
            p_legacy.write_text(json.dumps(snap_legacy), encoding='utf-8')
            store = obs_api.Store({}, archive=None, published={'run-v3': p1, 'run-v31': p2, 'legacy-01': p_legacy})
            self.assertEqual([r['id'] for r in store.runs()], ['run-v3', 'run-v31', 'legacy-01'])
            self.assertTrue(store.has_lineage())
            self.assertTrue(store.contains(obs_api.ALL_LINEAGE_ID))
            _, raw = store.snapshot(obs_api.ALL_LINEAGE_ID)
            doc = json.loads(raw)
            self.assertEqual(doc['id'], obs_api.ALL_LINEAGE_ID)
            self.assertEqual(doc['lineage_runs'], ['run-v3', 'run-v31'])
            self.assertEqual(len(doc['transitions']), 1)

    def test_launch_live_trajectory_timeline_and_pins_handle_inherited_jobs(self):
        import sys as _sys
        l3_dir = str(Path(__file__).resolve().parents[1] / 'experiments/spark26_gguf/level3')
        if l3_dir not in _sys.path:
            _sys.path.insert(0, l3_dir)
        import launch_live
        import render_timeline

        pins = launch_live.controller_pins()
        self.assertIn('evolveengine/v3_level3_inherit.py', pins)
        self.assertIn('evolveengine/v3_level3_policy.py', pins)

        eng = 'a' * 64
        ev_inh = 'b' * 64
        ev_live = 'c' * 64
        with TemporaryDirectory() as td:
            root = Path(td)
            wo = root / 'worker-operations'
            wo.mkdir()
            (wo / '00001-reserved.json').write_text(json.dumps({
                'operation': 'develop_build', 'engine': eng, 'cap_ms': 120000, 'elapsed_ms': 1000,
            }), encoding='utf-8')
            (wo / '00001-transport.json').write_text(json.dumps({
                'evidence': ev_live, 'elapsed_ms': 6000,
            }), encoding='utf-8')
            result = {
                'development_reference': 'd' * 64,
                'node_ms': 4200,
                'segments': [],
                'jobs': [
                    {'operation': 'develop_build', 'engine': eng, 'status': 'built', 'evidence': ev_inh,
                     'reserved_ms': 0, 'node_ms': 0, 'original_node_ms': 99000, 'inherited': True, 'data': {}},
                    {'operation': 'develop_build', 'engine': eng, 'status': 'built', 'evidence': ev_live,
                     'reserved_ms': 120000, 'node_ms': 4200, 'data': {}},
                ],
            }
            traj = launch_live.trajectory(result, wo)
            self.assertEqual(traj['charged_node_ms'], 4200)
            self.assertEqual(traj['settled_node_ms'], 4200)
            wc = launch_live.worker_cost(result, root / 'missing.sqlite3')
            self.assertEqual(wc['charged_node_ms'], 4200)
            self.assertEqual(wc['reserved_operations'], 1)
            tl = render_timeline.execution_timeline(root, result, started_utc_ns=1_000_000_000_000)
            self.assertEqual(len(tl['spans']), 1)
            self.assertEqual(tl['spans'][0]['lane'], 'Build')


if __name__ == '__main__':
    unittest.main()
