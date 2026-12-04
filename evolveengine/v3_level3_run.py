"""Level 3 exploration driver: trusted worker dispatch and durable Pi handoff."""
import ast
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from math import exp, isfinite, log
import os
from pathlib import Path
from subprocess import SubprocessError
from threading import Condition, Event, Lock, RLock, Thread
from time import monotonic, sleep

from .journal import Journal
from .v3_level3_artifacts import HarnessAssets, validate_artifact_query
from .v3_level3_evidence import check_fp8_fixed_timing
from .v3_harness import Lineage, Snapshot, canonical, digest, relative as harness_relative
from .v3_level3_history import HistoricalArchive, is_archive_eligible
from .v3_level3_holdout import register_review
from .v3_level3_lifecycle import Checkpoint, Lifecycle, QualifiedEngine, RECOVERABLE
from .v3_level3_upload import Upload
from .v3_level3_web_research import SCOPE as WEB_SCOPE, WebResearch
from . import (
    v3_level3_deploy as deploy,
    v3_level3_inherit as inherit,
    v3_level3_policy as conf_policy,
    v3_level3_scoring as business,
    v3_level3_startup as startup,
    v3_level3_weight_audit as weights,
)
from .v3_level3_workload import FIRST_LIVE_PAIR
from .v3_provider import GENERATION_TRUNCATED, SSE_EOF_BEFORE_DONE
from .v3_runner import Gateway, MAX_REPLY, RpcAudit, exception_details, need

EMPTY = dict(prompts=[], skills=[], extensions=[], workflows=[], memory=[])
OPS = frozenset({'develop_build', 'develop_quality', 'develop_measure', 'develop_profile', 'develop_diagnostic'})
HISTORY_OPS = frozenset({'history_list', 'history_search', 'history_read', 'engine_diff', 'history_artifact_read'})
CORE = OPS - {'develop_profile', 'develop_diagnostic'}
SCENES = ('W1', 'W2', 'W3', 'W4')
MODE = 'evolving_train'
CONFIRM_TERMINAL_STATUSES = frozenset({'eligible','regression','timed_output_mismatch',
                                      'workload_drift','weight_audit_rejected','sampling_different'})


@dataclass(frozen=True)
class WorkerResult:
    engine: str
    operation: str
    status: str
    node_ms: int
    build: str | None
    evidence: str
    data: dict


def _digest(value):
    return type(value) is str and len(value) == 64 and all(ch in '0123456789abcdef' for ch in value)


def _strip_python_inert_strings(node):
    """Remove bare constant-string expression statements (docstrings / inert string tickets) from AST."""
    for attr in ('body', 'orelse', 'finalbody'):
        stmts = getattr(node, attr, None)
        if not isinstance(stmts, list):
            continue
        cleaned = []
        for stmt in stmts:
            if (isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str)):
                continue
            _strip_python_inert_strings(stmt)
            cleaned.append(stmt)
        if not cleaned and attr == 'body' and not isinstance(node, ast.Module):
            cleaned = [ast.Pass()]
        setattr(node, attr, cleaned)
    for handler in getattr(node, 'handlers', ()) or ():
        _strip_python_inert_strings(handler)
    for case in getattr(node, 'cases', ()) or ():
        _strip_python_inert_strings(case)


def _semantic_python_digest(raw: bytes) -> str:
    """Hash a Python source file after normalizing whitespace, comments, line numbers, and bare string literals."""
    try:
        text = raw.decode('utf-8')
        tree = ast.parse(text)
    except (UnicodeDecodeError, SyntaxError, ValueError, RecursionError):
        return digest(raw)
    _strip_python_inert_strings(tree)
    return digest(ast.dump(tree, include_attributes=False).encode('utf-8'))


def compare_dev(reference, candidate, *, replay_floors=None, scoring_version=None, require_candidate_replay=None):
    """Ratio of verified W1–W4 (or WorkBuddy v2/v3) scores. This is not a significance test."""
    need(reference.operation == candidate.operation == 'develop_measure'
         and reference.status == candidate.status == 'observed', 'comparison requires measured evidence')
    pair_keys = {'measurement_inputs_sha256', 'measurement_pair'}
    for key in ('timing_mode', 'timing_workload_sha256', 'chat_corpus_sha256', 'replay_protocol',
                'timing_protocol', 'streaming_timing_workload_sha256'):
        need(reference.data.get(key) == candidate.data.get(key), 'comparison uses different timing protocols')
    if pair_keys & (reference.data.keys() | candidate.data.keys()):
        need(pair_keys <= reference.data.keys() & candidate.data.keys() and
             _digest(reference.data['measurement_inputs_sha256']) and
             all(reference.data[key] == candidate.data[key] for key in pair_keys),
             'paired timing must use the same independently frozen requests')
    a, b = (r.data.get('scenes') for r in (reference, candidate))
    wb_v2 = (type(a) is dict and set(a) == set(business.WORKBUDDY_V2_REPLAY_SCENES)
             and type(b) is dict and set(b) == set(business.WORKBUDDY_V2_REPLAY_SCENES))
    wb_v3 = wb_v2 and scoring_version in business.WORKBUDDY_V3_VERSIONS
    wb_v3_1 = wb_v2 and scoring_version in business.WORKBUDDY_V3_1_PLUS_VERSIONS
    candidate_chunk_p95_ms = None
    w4_cold_observational = None
    w4_cold_e2e_unobservable = False
    if wb_v2:
        ratios = {}
        for scene in ('W1', 'W2', 'W3', 'W5'):
            x, y = a[scene].get('dev_score'), b[scene].get('dev_score')
            need(all(type(v) in (int, float) and isfinite(v) and v > 0 for v in (x, y)), 'invalid scene score')
            ratios[scene] = y / x
        x_hot, y_hot = a['W4'].get('w4_hot_decode_tps'), b['W4'].get('w4_hot_decode_tps')
        x_cold, y_cold = a['W4'].get('w4_cold_ttft_ms'), b['W4'].get('w4_cold_ttft_ms')
        need(all(type(v) in (int, float) and isfinite(v) and v > 0 for v in (x_hot, y_hot, x_cold, y_cold)),
             'invalid W4 v2 sub-metrics')
        ratios['W4_hot'] = y_hot / x_hot
        ratios['W4_cold'] = x_cold / y_cold
        a_g = (reference.data.get('guardrails') or {}).get('G64K') or {}
        b_g = (candidate.data.get('guardrails') or {}).get('G64K') or {}
        x_e2e, y_e2e = a['W4'].get('w4_cold_e2e_ms'), b['W4'].get('w4_cold_e2e_ms')
        x_gt, y_gt = a_g.get('ttft_ms'), b_g.get('ttft_ms')
        x_gd, y_gd = a_g.get('decode_tokens_per_s'), b_g.get('decode_tokens_per_s')
        if wb_v3:
            x_chunk = max(a[s].get('chunk_p95_ms', 0.0) for s in ('W3', 'W4', 'W5'))
            y_chunk = max(b[s].get('chunk_p95_ms', 0.0) for s in ('W3', 'W4', 'W5'))
            need(all(type(v) in (int, float) and isfinite(v) and v > 0
                     for v in (x_e2e, y_e2e, x_gt, y_gt, x_gd, y_gd, x_chunk, y_chunk)),
                 'invalid workbuddy v3 guardrail metrics')
            if wb_v3_1:
                ref_cold = business.w4_cold_e2e_metrics(reference.data)
                cand_cold = business.w4_cold_e2e_metrics(candidate.data)
                need(ref_cold['valid'], 'reference E0 missing observable per-request W4 cold decode')
                w4_cold_e2e_unobservable = not cand_cold['valid']
                w4_e2e_ratio = (None if w4_cold_e2e_unobservable
                                else ref_cold['w4_cold_normalized_e2e_ms'] / cand_cold['w4_cold_normalized_e2e_ms'])
                w4_cold_observational = dict(
                    formula=f'ttft_ms + ({business.W4_COLD_NORM_TARGET_TOKENS} - 1) * tpot_ms',
                    aggregation='median_over_waves(max_over_cold_lanes)',
                    target_tokens=business.W4_COLD_NORM_TARGET_TOKENS,
                    e0_w4_cold_normalized_e2e_ms=ref_cold['w4_cold_normalized_e2e_ms'],
                    candidate_w4_cold_normalized_e2e_ms=cand_cold['w4_cold_normalized_e2e_ms'],
                    e0_w4_cold_e2e_raw_ms=x_e2e,
                    candidate_w4_cold_e2e_raw_ms=y_e2e,
                    w4_cold_e2e_raw_ratio=x_e2e / y_e2e,
                    e0_w4_cold_tpot_ms=ref_cold['w4_cold_tpot_ms'],
                    candidate_w4_cold_tpot_ms=cand_cold['w4_cold_tpot_ms'],
                    candidate_w4_cold_output_tokens_median=cand_cold['w4_cold_output_tokens_median'],
                    candidate_w4_cold_output_tokens_min=cand_cold['w4_cold_output_tokens_min'],
                    candidate_w4_cold_output_tokens_max=cand_cold['w4_cold_output_tokens_max'],
                    candidate_w4_cold_eos_counts=cand_cold['w4_cold_eos_counts'],
                    candidate_w4_cold_unobservable_lanes=cand_cold['unobservable_lanes'],
                    candidate_w4_cold_requests=cand_cold['w4_cold_requests'],
                )
            else:
                w4_e2e_ratio = x_e2e / y_e2e
            guardrail_ratios = dict(
                w4_cold_e2e=w4_e2e_ratio,
                g64k_ttft=x_gt / y_gt,
                g64k_decode=y_gd / x_gd,
                chunk_p95=x_chunk / y_chunk,
            )
            candidate_chunk_p95_ms = y_chunk
        else:
            x_itl = max(a[s].get('p95_itl_ms', 0.0) for s in ('W3', 'W4', 'W5'))
            y_itl = max(b[s].get('p95_itl_ms', 0.0) for s in ('W3', 'W4', 'W5'))
            need(all(type(v) in (int, float) and isfinite(v) and v > 0
                     for v in (x_e2e, y_e2e, x_gt, y_gt, x_gd, y_gd, x_itl, y_itl)),
                 'invalid workbuddy v2 guardrail metrics')
            guardrail_ratios = dict(
                w4_cold_e2e=x_e2e / y_e2e,
                g64k_ttft=x_gt / y_gt,
                g64k_decode=y_gd / x_gd,
                p95_itl=x_itl / y_itl,
            )
        unfinished = sum(int(b[s].get('unfinished_count', 0)) for s in business.WORKBUDDY_V2_REPLAY_SCENES) + int(b_g.get('unfinished_count', 0))
    else:
        need(type(a) is dict and type(b) is dict and set(a) == set(b) == set(SCENES),
             'comparison requires the same four workloads')
        ratios = {}
        for scene in SCENES:
            need(type(a[scene]) is dict and type(b[scene]) is dict, 'invalid scene metrics')
            x, y = a[scene].get('dev_score'), b[scene].get('dev_score')
            need(all(type(v) in (int, float) and isfinite(v) and v > 0 for v in (x, y)), 'invalid scene score')
            ratios[scene] = y / x
            need(isfinite(ratios[scene]) and ratios[scene] > 0, 'invalid scene ratio')
        guardrail_ratios = None
        unfinished = 0
    w3 = None
    if not wb_v2 and reference.data.get('chat_corpus_sha256') and 'w3_requests' in reference.data:
        ratios['W3'],w3 = business.paired_w3_ttft(reference.data['w3_requests'],candidate.data['w3_requests'])
    result = dict(reference=reference.evidence, receipt=candidate.evidence, scene_ratios=ratios,
                  equal_scene_geomean=exp(sum(log(v) for v in ratios.values()) / len(ratios)),
                  interpretation='descriptive_development_comparison')
    if guardrail_ratios is not None:
        result['guardrail_ratios'] = guardrail_ratios
        result['unfinished_count'] = unfinished
    if candidate_chunk_p95_ms is not None:
        result['candidate_chunk_p95_ms'] = candidate_chunk_p95_ms
    if w4_cold_observational is not None:
        result['w4_cold_observational'] = w4_cold_observational
    if w4_cold_e2e_unobservable:
        result['w4_cold_e2e_unobservable'] = True
    if reference.data.get('timing_mode') == 'natural_eos':
        from .v3_level3_evidence import BOUND_REPLAY
        expected_replay = set(business.WORKBUDDY_V2_REPLAY_SCENES) if wb_v2 else set(business.WEIGHTS)
        if require_candidate_replay is None:
            require_candidate_replay = scoring_version not in business.WORKBUDDY_V3_VERSIONS
        for is_cand, arm in ((False, reference), (True, candidate)):
            proof = arm.data.get('output_authentication', {})
            method = arm.data.get('replay_protocol', 'independent_same_engine_replay')
            need(method in ('independent_same_engine_replay', BOUND_REPLAY) and proof.get('method') == method,
                 'missing timing-output authentication method')
            if is_cand and not require_candidate_replay and proof.get('status') == 'deferred_to_confirmation':
                continue
            need(proof.get('status') == 'verified' and _digest(proof.get('replay_receipt')),
                 'missing independent timing-output replay')
            if method == BOUND_REPLAY:
                detail = proof.get('agreement', {})
                need(type(detail) is dict and set(detail) == expected_replay, 'missing bound replay coverage')
                for scene, d in detail.items():
                    need(all(type(d.get(k)) is int for k in ('requests','exact','same_positions','positions')) and
                         0 <= d['exact'] <= d['requests'] == len(arm.data['timed_request_outputs'][scene]) and
                         0 <= d['same_positions'] <= d['positions'] and d['positions'] >= d['requests'] > 0 and
                         d.get('rate') == d['same_positions']/d['positions'], 'invalid replay agreement accounting')
        cand_verified = (candidate.data.get('output_authentication') or {}).get('status') == 'verified'
        if wb_v3:
            result['candidate_replay_verified'] = cand_verified
        if replay_floors is not None and cand_verified:
            rates={s:d['rate'] for s,d in candidate.data['output_authentication']['agreement'].items()}
            result['replay_audit']=dict(floors=replay_floors,rates=rates,below=[s for s in rates if rates[s]<replay_floors[s]],
                                         scoring_effect='none')
        result['output_work'] = business.compare_output_work(reference.data, candidate.data, scoring_version=scoring_version)
    if w3 is not None:
        result['w3_paired_ttft'] = w3
    return result


def _screen_estimate(reference, screen_result, weights):
    """Non-scoring rate/TTFT comparison of a 1-wave fast screen against frozen E0."""
    a = reference.data.get('scenes') or {}
    b = screen_result.data.get('scenes') or {}
    if set(a) != set(business.WORKBUDDY_V2_REPLAY_SCENES) or set(b) != set(business.WORKBUDDY_V2_REPLAY_SCENES):
        return None
    ratios = {}
    for scene in ('W1', 'W2', 'W3', 'W5'):
        x, y = a[scene].get('dev_score'), b[scene].get('dev_score')
        if not all(type(v) in (int, float) and isfinite(v) and v > 0 for v in (x, y)):
            return None
        ratios[scene] = y / x
    x_hot, y_hot = a['W4'].get('w4_hot_decode_tps'), b['W4'].get('w4_hot_decode_tps')
    x_cold, y_cold = a['W4'].get('w4_cold_ttft_ms'), b['W4'].get('w4_cold_ttft_ms')
    w1_reqs = [r for r in (reference.data.get('concurrent_requests') or ()) if r.get('wave') == 1]
    if len(w1_reqs) == 8 and all(type(w1_reqs[j].get('ttft_ms')) in (int, float) for j in (6, 7)):
        x_cold = 0.5 * (w1_reqs[6]['ttft_ms'] + w1_reqs[7]['ttft_ms'])
        w1_hot_tpots = sorted(r['tpot_ms'] for r in w1_reqs[:6] if type(r.get('tpot_ms')) in (int, float) and r['tpot_ms'] > 0)
        if len(w1_hot_tpots) == 6:
            x_hot = 1000.0 / w1_hot_tpots[-2]
    if not all(type(v) in (int, float) and isfinite(v) and v > 0 for v in (x_hot, y_hot, x_cold, y_cold)):
        return None
    ratios['W4_hot'] = y_hot / x_hot
    ratios['W4_cold'] = x_cold / y_cold
    a_g = (reference.data.get('guardrails') or {}).get('G64K') or {}
    b_g = (screen_result.data.get('guardrails') or {}).get('G64K') or {}
    x_gt, y_gt = a_g.get('ttft_ms'), b_g.get('ttft_ms')
    x_gd, y_gd = a_g.get('decode_tokens_per_s'), b_g.get('decode_tokens_per_s')
    x_chunk = max(a[s].get('chunk_p95_ms', 0.0) for s in ('W3', 'W4', 'W5'))
    y_chunk = max(b[s].get('chunk_p95_ms', 0.0) for s in ('W3', 'W4', 'W5'))
    unfinished = (sum(int(b[s].get('unfinished_count', 0)) for s in business.WORKBUDDY_V2_REPLAY_SCENES)
                  + int(b_g.get('unfinished_count', 0)))
    est_guardrails = dict(unfinished_count=unfinished, candidate_chunk_p95_ms=y_chunk,
                          w4_cold_e2e_ms_at_screen_cap=b['W4'].get('w4_cold_e2e_ms'))
    try:
        ref_w1 = dict(reference.data, concurrent_requests=w1_reqs) if len(w1_reqs) == 8 else reference.data
        ref_cold = business.w4_cold_e2e_metrics(ref_w1)
        cand_cold = business.w4_cold_e2e_metrics(screen_result.data)
        est_guardrails['w4_cold_normalized_e2e_ms'] = cand_cold['w4_cold_normalized_e2e_ms']
        est_guardrails['w4_cold_tpot_ms'] = cand_cold['w4_cold_tpot_ms']
        est_guardrails['w4_cold_output_tokens_median'] = cand_cold['w4_cold_output_tokens_median']
        est_guardrails['w4_cold_eos_counts'] = cand_cold['w4_cold_eos_counts']
        if ref_cold['valid'] and cand_cold['valid']:
            est_guardrails['w4_cold_e2e'] = (
                ref_cold['w4_cold_normalized_e2e_ms'] / cand_cold['w4_cold_normalized_e2e_ms']
            )
    except ValueError:
        pass
    if all(type(v) in (int, float) and isfinite(v) and v > 0 for v in (x_gt, y_gt, x_gd, y_gd, x_chunk, y_chunk)):
        est_guardrails.update(g64k_ttft=x_gt / y_gt, g64k_decode=y_gd / x_gd, chunk_p95=x_chunk / y_chunk)
    return dict(
        reference=reference.evidence,
        non_scoring=True,
        estimated_scene_ratios=ratios,
        estimated_weighted_score=business.weighted_score(ratios, weights),
        estimated_guardrails=est_guardrails,
        note='1-wave capped fast screen vs frozen E0 pair 1; use develop_measure for full B+ provisional score',
    )


class Run:
    """Only host-provided, artifact-verifying Worker implementations can issue receipts.

    The worker callable runs one frozen operation and exposes verify(result); the latter
    must revalidate saved artifacts, not just validate the Python receipt's shape.
    """
    frozen_e0_references = {}
    protocol_change_notice = None

    def __init__(self, journal, contract, lineage, worker, deadline, *, node_ms, calls, reservations, research=None,
                 require_measurement=False, paired_timing=False, scoring=None, continuous=False, notify=None,
                 weight_audit=None, frozen_e0_references=None, protocol_change_notice=None,
                 history_roots=None, current_trace_dir=None, current_run_id='current',
                 confirmation_policy=None, base_launch_argv=None):
        need(CORE <= reservations.keys() <= OPS and all(type(v) is int and v > 0 for v in reservations.values()),
             'worker reservations must cover build, quality and measurement')
        self.reference = None
        self.score_policy = business.resolve_policy(scoring) if scoring else None
        need(self.score_policy is None or paired_timing, 'unsupported scoring or unpaired timing')
        self.scoring = self.score_policy['version'] if self.score_policy else None
        self.confirmation_policy = conf_policy.resolve_confirmation_policy(confirmation_policy)
        need(weight_audit is None or weight_audit in weights.POLICIES and scoring, 'invalid engineering weight audit')
        self.weight_audit = weight_audit
        self.protocol_change_notice = protocol_change_notice
        self.frozen_e0_references = {}
        if frozen_e0_references is not None:
            need(type(frozen_e0_references) is dict and bool(frozen_e0_references),
                 'frozen_e0_references must be a non-empty pair-indexed mapping')
            for raw_k, ref_wr in frozen_e0_references.items():
                p_idx = int(raw_k) if type(raw_k) in (int, str) and str(raw_k).isdigit() else -1
                need(p_idx >= 1 and type(ref_wr) is WorkerResult
                     and ref_wr.operation == 'develop_measure' and ref_wr.status == 'observed'
                     and _digest(ref_wr.evidence) and ref_wr.data.get('measurement_pair') == p_idx
                     and _digest(ref_wr.data.get('measurement_inputs_sha256'))
                     and (ref_wr.data.get('output_authentication') or {}).get('status') == 'verified',
                     'invalid frozen E0 reference receipt')
                self.frozen_e0_references[p_idx] = ref_wr
            need(1 in self.frozen_e0_references, 'frozen_e0_references must include pair 1')
        self.audit_source_cache = {}
        self.sample_screens = {}
        self.tiered_sampling = (self.scoring == business.FP8_FIXED_VERSION or
                                bool((self.score_policy or {}).get('replay_audit_floors')))
        self.audited_best_scores = {}
        self.recorded_best = None
        self.continuous = continuous
        self.notify = notify
        self.stage_proposals = []
        self.segment_checkpoint = None
        self.latest_checkpoint = None
        self.historical_facts = None
        self.assets = HarnessAssets(journal.path.parent / 'harness-assets') if scoring else None
        self.require_measurement = require_measurement
        self.paired_timing, self.next_timing_pair, self.e0 = paired_timing, FIRST_LIVE_PAIR, None
        self.measurements = {}
        self.kernel_pages = OrderedDict()
        self.journal, self.contract, self.lineage, self.worker = journal, contract, lineage, worker
        self.research = research
        self.deadline, self.left, self.calls, self.reservations = deadline, node_ms, calls, reservations
        self.engines, self.qualified, self.parents = {}, {}, {}
        self.engine_order = []
        self.latest_submitted_engine = None
        self._server_arg_defaults = startup.extract_server_arg_defaults(getattr(contract, 'base', {}) or {})
        self._base_launch_argv = self._resolve_base_launch_argv(worker, base_launch_argv)
        self._base_py_semantic_cache = {}
        self.semantic_engines = {}
        self.engine_semantic_fingerprints = {}
        self.qualified_builds = {}
        self.receipts, self.builds, self.facts, self.drafts = {}, {}, {}, {}
        self.live_worker_builds = {}
        self.inherited_receipts = {}
        self.inherited_weight_rejections = set()
        self.inherited_evidence_summary = None
        self.supplemental_sampling_diagnostics = []
        self.jobs, self.events = [], []
        self._record_lock = RLock()
        self.worker_invalid, self.pending = False, None
        self.rpc_unsettled = False
        self.lifecycle = Lifecycle(journal, verify_artifact=self._artifact, verify_quality=self._quality,
                                   verify_measure=self._measure, verify_wip=self._wip, max_recoveries=None if deadline is None else 1)
        self.history = HistoricalArchive(
            contract=contract,
            current_run_state=self,
            current_run_id=current_run_id or 'current',
            current_trace_dir=current_trace_dir,
            prior_run_roots=history_roots or (),
            current_scoring_policy=self.score_policy,
        )

    def _event(self, op, **data):
        with self._record_lock:
            self._record_event(op, **data)

    def _record_event(self, op, **data):
        row = dict(operation=op, **data)
        self.events.append(row)
        self.journal.event(f'dispatch/{len(self.events):06}', row)
        if self.continuous and op in {'segment_started','segment_settled','worker_reserved','worker_settled',
                                     'checkpoint_saved','business_best_updated','stage_proposal','exploration_paused',
                                     'infrastructure_backoff','stagnation_notice','operator_interrupted'}:
            report = self.journal.path.parent / 'status.json'
            temporary = report.with_suffix('.tmp')
            temporary.write_bytes(canonical(dict(event=row, last_checkpoint=self.latest_checkpoint,
                                                  phase_proposals=len(self.stage_proposals),
                                                  latest_proposal=self.stage_proposals[-1] if self.stage_proposals else None,
                                                  closed_jobs=sum(j.get('node_ms') is not None for j in self.jobs)))+b'\n')
            temporary.replace(report)

    def _verify_receipt(self, result):
        if result is None:
            return False
        meta = self.inherited_receipts.get(result.evidence)
        if meta is not None:
            return meta.get('sha256') == digest(canonical(asdict(result)))
        return self.worker.verify(result) is True

    def is_certified_build(self, engine_id, build_result=None):
        target = build_result if build_result is not None else self.builds.get(engine_id)
        return conf_policy.evaluate_build_certification(
            engine_id, target,
            receipts=self.receipts, engines=self.engines, contract=self.contract,
            confirmation_policy=self.confirmation_policy,
        )

    def import_inherited_evidence(self, bundle):
        """Import host-verified prior run receipts into this Run without double-counting resources."""
        need(isinstance(bundle, inherit.InheritedEvidenceBundle), 'invalid inherited evidence bundle')
        e0_id = self.e0.digest if self.e0 is not None else None
        imported_engines = 0
        for eid in bundle.engine_order:
            if eid == e0_id:
                continue
            eng_obj = bundle.engines[eid]
            parents = bundle.parents.get(eid) or [e0_id]
            for p_id in parents:
                if eid not in self.engines:
                    imported_engines += 1
                self.add_engine(eng_obj, p_id if p_id in self.engines else e0_id)

        imported_builds = imported_qualities = imported_measures = 0
        for ev, wr in bundle.receipts.items():
            meta = bundle.receipt_meta[ev]
            prior = self.receipts.get(ev)
            need(prior is None or prior == wr, 'conflicting inherited receipt identity')
            self.receipts[ev] = wr
            self.inherited_receipts[ev] = dict(meta)
            with self._record_lock:
                self.journal.put('level3_worker_result', asdict(wr))

        self.inherited_weight_rejections.update(bundle.weight_rejections)
        for key, report in bundle.sample_screens.items():
            inherit._merge_sample_screen(self.sample_screens, key, report)
        for sup in bundle.supplemental_diagnostics:
            self.supplemental_sampling_diagnostics.append(dict(sup))
            sup_meta = {k: v for k, v in sup.items() if k != 'public_log_text'}
            self._event('sampling_diagnostic_supplement_imported', **sup_meta)

        for raw_row in bundle.job_rows:
            row = dict(raw_row)
            row['node_ms'] = 0
            row['reserved_ms'] = 0
            row['inherited'] = True
            op = row.get('operation')
            eng_id = row.get('engine')
            ev = row.get('evidence')
            if op == 'develop_build' and row.get('status') == 'built':
                imported_builds += 1
                cert = self.is_certified_build(eng_id, self.receipts.get(ev))
                if cert['certified']:
                    row['build_certification'] = cert
                else:
                    row.pop('build_certification', None)
            elif op == 'develop_quality' and row.get('status') == 'valid':
                imported_qualities += 1
                artifact = QualifiedEngine(eng_id, row['build'], ev)
                with self._record_lock:
                    self.lifecycle.record_quality_pass(artifact)
                self.qualified_builds[eng_id, row['build']] = artifact
                self.qualified[eng_id] = artifact
            elif op == 'develop_measure':
                imported_measures += 1
                if row.get('performance') is not None and (eng_id, row['build']) in self.qualified_builds:
                    with self._record_lock:
                        self.lifecycle.record_measure(self.qualified_builds[eng_id, row['build']], ev)
                    self.measurements[eng_id, row['build']] = ev
            self.jobs.append(row)

        for eng_id, pref_build in bundle.preferred_builds.items():
            self.builds[eng_id] = pref_build
            if (eng_id, pref_build.evidence) in self.qualified_builds:
                self.qualified[eng_id] = self.qualified_builds[eng_id, pref_build.evidence]

        # Seed recorded_best and audited_best_scores from inherited eligible builds so
        # already-proven historical bests are recognized immediately without redundant audits.
        for eng_id, pref_build in bundle.preferred_builds.items():
            if (eng_id, pref_build.evidence) not in self.qualified_builds:
                continue
            summary = self.business_summary(eng_id)
            if summary and summary.get('eligible_for_delivery') and summary.get('weighted_score') is not None:
                self.audited_best_scores[eng_id, pref_build.evidence] = summary['weighted_score']
        self.recorded_best = self.business_best()

        self.inherited_evidence_summary = dict(
            prior_runs=list(bundle.prior_runs),
            target_scoring_version=self.scoring,
            target_confirmation_policy=self.confirmation_policy['version'],
            imported_engines=imported_engines,
            imported_builds=imported_builds,
            imported_qualities=imported_qualities,
            imported_measures=imported_measures,
            imported_samples=len(bundle.sample_screens),
            imported_supplemental_diagnostics=len(bundle.supplemental_diagnostics),
            imported_weight_rejections=len(bundle.weight_rejections),
            skipped_receipts=list(bundle.skipped_receipts),
            rescore_summary=list(bundle.rescore_summary),
            inherited_best_eligible=self.recorded_best,
        )
        self._event('inherited_evidence_imported', **self.inherited_evidence_summary)
        return self.inherited_evidence_summary

    def _artifact(self, kind, identity):
        if kind == 'harness':
            return self.lineage.get(identity).identity == identity
        if kind == 'engine':
            candidate = self.engines.get(identity)
            return candidate is not None and self.contract.from_args(self.contract.to_args(candidate)).digest == identity
        if kind in {'build', 'quality'}:
            result = self.receipts.get(identity)
            operation = 'develop_build' if kind == 'build' else 'develop_quality'
            return result is not None and result.operation == operation and self._verify_receipt(result)
        if kind == 'trusted_facts':
            return identity in self.facts and digest(canonical(self.facts[identity])) == identity
        if kind == 'harness_memory':
            return self.journal.get('level3_harness_memory', identity) is not None
        if kind == 'research' and isinstance(self.research, WebResearch):
            return self.research.read(identity).get('identity') == identity
        if kind == 'wip':
            return identity in self.drafts and self._artifact('engine', self.drafts[identity][1])
        return False

    def _quality(self, artifact):
        r = self.receipts.get(artifact.quality)
        return (r is not None and (r.engine, r.build, r.operation, r.status) ==
                (artifact.engine, artifact.build, 'develop_quality', 'valid'))

    def _measure(self, artifact, identity):
        r = self.receipts.get(identity)
        return (r is not None and (r.engine, r.build, r.operation, r.status) ==
                (artifact.engine, artifact.build, 'develop_measure', 'observed') and self._verify_receipt(r))

    def _wip(self, reference, parent):
        return reference in self.drafts and self.drafts[reference][0] == parent

    def _has_ancestor(self, candidate_id, ancestor_id):
        if candidate_id == ancestor_id or candidate_id not in self.engines:
            return False
        frontier = set(self.parents.get(candidate_id, ())) - {None}
        seen = {candidate_id}
        while frontier:
            if ancestor_id in frontier:
                return True
            seen.update(frontier)
            frontier = set().union(*(self.parents.get(node, ()) for node in frontier)) - {None} - seen
        return False

    def _resolve_base_launch_argv(self, worker, explicit_base_argv=None):
        if explicit_base_argv is not None:
            return tuple(explicit_base_argv)
        worker_argv = getattr(worker, 'base_launch_argv', None)
        if worker_argv:
            return tuple(worker_argv)
        spec = getattr(worker, 'spec', None) or getattr(getattr(worker, 'service', None), 'spec', None)
        if spec is not None and hasattr(spec, 'launch_profile'):
            try:
                return deploy.launch_args(spec)
            except Exception:
                pass
        if self.scoring in business.WORKBUDDY_VERSIONS:
            return deploy.LAUNCH_BF16_WORKBUDDY_64K
        return ()

    def _base_py_semantic_digest(self, path, raw):
        cached = self._base_py_semantic_cache.get(path)
        if cached is None:
            cached = _semantic_python_digest(raw)
            self._base_py_semantic_cache[path] = cached
        return cached

    def _semantic_fingerprint(self, engine, *, parent_engine=None):
        """Compute canonical semantic fingerprint for an Engine, independent of no-op config/comment edits."""
        base_files = getattr(self.contract, 'base', {}) or {}
        raw_edits = getattr(engine, 'edits', None)
        engine_files = dict(raw_edits) if raw_edits is not None else dict(getattr(engine, 'files', ()) or ())
        engine_deleted = tuple(sorted(getattr(engine, 'deleted', ()) or ()))

        if startup.PATH in engine_deleted:
            raw_rt = None
        elif startup.PATH in engine_files:
            raw_rt = engine_files[startup.PATH]
        else:
            raw_rt = base_files.get(startup.PATH)
        effective_rt, stripped_rt = startup.canonical_runtime_options(
            raw_rt,
            base_argv=self._base_launch_argv,
            server_defaults=self._server_arg_defaults,
        )

        semantic_files = {}
        cosmetic_only = set()
        for path, content in sorted(engine_files.items()):
            if path == startup.PATH:
                continue
            base_content = base_files.get(path)
            if path.endswith('.py'):
                sem_h = _semantic_python_digest(content)
                if base_content is not None and sem_h == self._base_py_semantic_digest(path, base_content):
                    if content != base_content:
                        cosmetic_only.add(path)
                    continue
                semantic_files[path] = ('py_ast', sem_h)
            else:
                if base_content is not None and content == base_content:
                    continue
                semantic_files[path] = ('raw', digest(content))

        if parent_engine is not None:
            parent_files = conf_policy._effective_files(parent_engine, base_files)
            cand_files = conf_policy._effective_files(engine, base_files)
            for path in sorted(set(cand_files) & set(parent_files)):
                if path.endswith('.py') and cand_files[path] != parent_files[path]:
                    if _semantic_python_digest(cand_files[path]) == _semantic_python_digest(parent_files[path]):
                        cosmetic_only.add(path)

        semantic_deleted = [p for p in engine_deleted if p != startup.PATH and p in base_files]
        payload = dict(
            schema=startup.SEMANTIC_VERSION,
            runtime=effective_rt,
            files=semantic_files,
            deleted=semantic_deleted,
            build_args=dict(getattr(engine, 'build_args', {}) or {}),
            assets=dict(getattr(engine, 'assets', {}) or {}),
            python_deps=list(getattr(engine, 'python_deps', ()) or ()),
        )
        sem_fp = digest(canonical(payload))
        return sem_fp, dict(
            semantic_fingerprint=sem_fp,
            canonical_runtime_options=effective_rt,
            stripped_runtime_options=stripped_rt,
            cosmetic_only_files=sorted(cosmetic_only),
        )

    def add_engine(self, engine, parent=None, *, diff_summary=None, semantic_fp=None):
        if engine.digest not in self.engines:
            self.engine_order.append(engine.digest)
        self.engines[engine.digest] = engine
        self.parents.setdefault(engine.digest, set()).add(parent)
        if semantic_fp is None:
            semantic_fp, _ = self._semantic_fingerprint(engine)
        self.engine_semantic_fingerprints[engine.digest] = semantic_fp
        self.semantic_engines.setdefault(semantic_fp, engine.digest)
        extra = dict(diff_summary) if diff_summary else {}
        with self._record_lock:
            source = self.journal.put('level3_engine', self.contract.to_args(engine))
            self._event('engine_registered', engine=engine.digest, parent=parent, source_object=source, **extra)
        return engine.digest

    @staticmethod
    def _validate_work_changes(work_changes):
        if work_changes is None:
            return None
        need(type(work_changes) is dict and set(work_changes) <= {'changed', 'deleted'},
             'invalid workspace diff payload')
        changed = work_changes.get('changed', {})
        deleted = work_changes.get('deleted', [])
        need(type(changed) is dict and type(deleted) is list and len(changed) + len(deleted) <= 4000,
             'invalid workspace diff entries')

        def _rel(p):
            return (type(p) is str and 0 < len(p) <= 512 and '\\' not in p and not p.startswith('/')
                    and all(seg not in ('', '.', '..') for seg in p.split('/')))

        clean_changed = {}
        for p, h in changed.items():
            need(_rel(p) and _digest(h), 'invalid changed workspace entry')
            clean_changed[p] = h
        for p in deleted:
            need(_rel(p) and p not in clean_changed, 'invalid deleted workspace entry')
        clean_deleted = sorted(set(deleted))
        need(len(clean_deleted) == len(deleted), 'duplicate deleted workspace entry')
        return dict(changed=clean_changed, deleted=clean_deleted)

    def _inspect_workspace_vs_parent(self, workspace_base_id, parent_engine, work_changes, *, candidate=None):
        wc = self._validate_work_changes(work_changes)
        base_files = getattr(self.contract, 'base', {}) or {}
        ws_files = conf_policy._effective_files(self.engines[workspace_base_id], base_files)
        parent_files = conf_policy._effective_files(parent_engine, base_files)
        changed_map = wc['changed'] if wc is not None else {}
        deleted_set = set(wc['deleted']) if wc is not None else set()

        dirty_vs_ws = []
        dirty_vs_parent = {}
        already_in_parent = []
        for p, w_sha in sorted(changed_map.items()):
            dirty_vs_ws.append(dict(path=p, kind='added' if p not in ws_files else 'modified'))
            p_raw = parent_files.get(p)
            p_sha = digest(p_raw) if p_raw is not None else None
            if w_sha == p_sha:
                already_in_parent.append(p)
            else:
                dirty_vs_parent[p] = ('added' if p_sha is None else 'modified', w_sha)
        for p in sorted(deleted_set):
            dirty_vs_ws.append(dict(path=p, kind='deleted'))
            if p not in parent_files:
                already_in_parent.append(p)
            else:
                dirty_vs_parent[p] = ('deleted', None)
        dirty_vs_ws.sort(key=lambda item: item['path'])

        parent_differs = []
        for p in sorted((set(parent_files) | set(ws_files)) - set(changed_map) - deleted_set):
            if parent_files.get(p) != ws_files.get(p):
                kind = ('added_in_parent' if p not in ws_files
                        else 'deleted_in_parent' if p not in parent_files
                        else 'modified_in_parent')
                parent_differs.append(dict(path=p, kind=kind))

        omitted = None
        if candidate is not None and wc is not None:
            cand_files = conf_policy._effective_files(candidate, base_files)
            omitted = []
            for p, (kind, w_sha) in sorted(dirty_vs_parent.items()):
                c_raw = cand_files.get(p)
                c_sha = digest(c_raw) if c_raw is not None else None
                if c_sha != w_sha:
                    omitted.append(dict(path=p, kind=kind))

        return dict(
            workspace_base=workspace_base_id,
            selected_parent=parent_engine.digest,
            clean_vs_parent=(len(dirty_vs_parent) == 0),
            dirty_files_vs_workspace_base=dirty_vs_ws[:64],
            dirty_file_count_vs_workspace_base=len(dirty_vs_ws),
            dirty_files_vs_parent=[dict(path=p, kind=k) for p, (k, _) in sorted(dirty_vs_parent.items())][:64],
            dirty_file_count_vs_parent=len(dirty_vs_parent),
            already_in_parent_files=sorted(already_in_parent)[:64],
            already_in_parent_file_count=len(already_in_parent),
            parent_differs_from_workspace_base=parent_differs[:64],
            parent_differs_from_workspace_base_count=len(parent_differs),
            omitted=omitted,
        )

    def _inspect_candidate_vs_parent(self, candidate, parent_engine, *, workspace_base_id=None, work_changes=None):
        base_files = getattr(self.contract, 'base', {}) or {}
        cand_files = conf_policy._effective_files(candidate, base_files)
        parent_files = conf_policy._effective_files(parent_engine, base_files)
        changed = sorted(p for p in (set(cand_files) | set(parent_files)) if cand_files.get(p) != parent_files.get(p))
        added = [p for p in changed if p not in parent_files]
        modified_existing = [p for p in changed if p in parent_files and p in cand_files]
        deleted = [p for p in changed if p not in cand_files]
        meta_changed = (
            (getattr(candidate, 'build_args', {}) or {}) != (getattr(parent_engine, 'build_args', {}) or {})
            or tuple(getattr(candidate, 'python_deps', ()) or ()) != tuple(getattr(parent_engine, 'python_deps', ()) or ())
            or dict(getattr(candidate, 'assets', {}) or {}) != dict(getattr(parent_engine, 'assets', {}) or {})
        )
        identical = (not changed) and (not meta_changed)
        warnings = []
        if identical:
            warnings.append(
                f'Candidate is identical to parent {parent_engine.digest[:12]} (0 effective file or metadata differences). '
                'Verify that edited files in /scratch/work were included in candidate_submit paths or parent was set accurately.'
            )
        elif added and not modified_existing and not deleted and not meta_changed:
            if not any(Path(p).name == 'ee_runtime.json' or p.endswith('.pth') or Path(p).name == 'sitecustomize.py'
                       for p in added):
                warnings.append(
                    f'Candidate only adds {len(added)} new file(s) not present in parent {parent_engine.digest[:12]} '
                    'with zero modifications to existing callers, imports, or runtime config. Verify whether modified caller files '
                    'in /scratch/work (or an intended parent candidate) were omitted from candidate_submit.'
                )
        summary = dict(
            changed_files_vs_parent=changed[:64],
            changed_file_count_vs_parent=len(changed),
            identical_to_parent=identical,
        )
        if work_changes is not None and workspace_base_id is not None:
            ws_info = self._inspect_workspace_vs_parent(
                workspace_base_id, parent_engine, work_changes, candidate=candidate,
            )
            omitted = ws_info['omitted'] or []
            summary['omitted_dirty_files'] = omitted[:64]
            summary['omitted_dirty_file_count'] = len(omitted)
            summary['already_in_parent_file_count'] = ws_info['already_in_parent_file_count']
            summary['parent_differs_from_workspace_base_count'] = ws_info['parent_differs_from_workspace_base_count']
            if omitted:
                sample = ', '.join(f"{item['path']} ({item['kind']})" for item in omitted[:8])
                if len(omitted) > 8:
                    sample += f', +{len(omitted) - 8} more'
                warnings.append(
                    f"{len(omitted)} dirty file(s) in /scratch/work vs selected parent {parent_engine.digest[:12]} "
                    f"were omitted from this submission ({sample}). Intentional splits remain allowed; "
                    'inspect with workspace_status or candidate_submit dry_run:true, include them in paths/deleted, or set parent explicitly.'
                )
        if warnings:
            summary['warning'] = ' '.join(warnings)
            if len(warnings) > 1:
                summary['warnings'] = warnings
        return summary

    def _parent_comparison_summary(self, engine_id, candidate_scene_ratios, candidate_weighted_score):
        if not self.scoring or not candidate_scene_ratios or candidate_weighted_score is None:
            return None
        e0_id = self.e0.digest if self.e0 is not None else None
        raw_parents = [p for p in sorted(self.parents.get(engine_id, ())) if p is not None and p in self.engines]
        if not raw_parents:
            return None
        non_e0 = [p for p in raw_parents if p != e0_id]
        parent_id = non_e0[0] if non_e0 else raw_parents[0]
        if parent_id == e0_id:
            parent_ws = 1.0
            parent_ratios = {k: 1.0 for k in candidate_scene_ratios}
            parent_build_obj = self.builds.get(e0_id)
            parent_build = parent_build_obj.evidence if parent_build_obj is not None else None
            parent_pairs = len(self.frozen_e0_references) if self.frozen_e0_references else 1
        else:
            parent_build_obj = self.builds.get(parent_id)
            if parent_build_obj is None:
                return None
            parent_build = parent_build_obj.evidence
            summary_jobs = [*self._frozen_job_rows(), *self.jobs] if self.frozen_e0_references else self.jobs
            p_sum = business.summarize_build(
                summary_jobs, parent_id, parent_build,
                self.score_policy,
                confirmation_policy=self.confirmation_policy,
            )
            parent_ws = p_sum.get('weighted_score')
            parent_ratios = p_sum.get('scene_ratios') or {}
            parent_pairs = p_sum.get('pairs', 0)
            if not parent_ws or parent_ws <= 0 or not parent_ratios:
                return None
        ws_vs_parent = candidate_weighted_score / parent_ws
        ratios_vs_parent = {
            k: candidate_scene_ratios[k] / parent_ratios[k]
            for k in candidate_scene_ratios
            if parent_ratios.get(k) and parent_ratios[k] > 0
        }
        return dict(
            parent_engine=parent_id,
            parent_build=parent_build,
            parent_pairs=parent_pairs,
            parent_weighted_score=parent_ws,
            weighted_score_vs_parent=ws_vs_parent,
            delta_pct_vs_parent=(ws_vs_parent - 1.0) * 100.0,
            scene_ratios_vs_parent=ratios_vs_parent,
        )

    def _can_dispatch(self, cap, count=1):
        return ((self.calls is None or self.calls >= count) and
                (self.left is None or self.left >= cap * count) and
                (self.deadline is None or (self.deadline-monotonic())*1000 >= cap * count))

    def _sync_candidate_assets(self, engine):
        if not (getattr(engine, 'assets', None) or getattr(engine, 'python_deps', ())):
            return ()
        need(self.assets is not None, 'controlled candidate assets require interactive exploration')
        from .v3_level3_assets import validate_candidate_bindings
        bindings = validate_candidate_bindings(self.assets.root, engine)
        if not bindings:
            return ()
        sync_fn = getattr(self.worker, 'sync_asset_blob', None)
        if callable(sync_fn):
            for sha, sidecar in bindings:
                sync_fn(sha, self.assets.root / sha, sidecar=sidecar)
        elif getattr(self.worker, 'asset_store', None) is not None:
            from base64 import b64encode
            from .v3_level3_assets import SYNC_CHUNK_BYTES
            store = self.worker.asset_store
            for sha, sidecar in bindings:
                if store.has_blob(sha, need_sidecar=sidecar is not None):
                    continue
                blob_path = self.assets.root / sha
                size = blob_path.stat().st_size
                if store.has_blob(sha) and sidecar is not None:
                    store.put_chunk(sha, size, size, '', sidecar=sidecar)
                    continue
                offset = 0
                with blob_path.open('rb') as stream:
                    while offset < size:
                        chunk = stream.read(SYNC_CHUNK_BYTES)
                        next_off = offset + len(chunk)
                        store.put_chunk(sha, size, offset, b64encode(chunk).decode('ascii'),
                                        sidecar=sidecar if next_off == size else None)
                        offset = next_off
        return bindings

    def _restore_live_worker_build(self, engine, target_build, *, _preserve_authoritative=True):
        restore_fn = getattr(self.worker, 'restore_build', None)
        if not callable(restore_fn) or target_build is None or self.worker_invalid:
            return None
        target_data = target_build.data or {}
        if target_data.get('build_mode') != 'independent_cold':
            return None
        cap = self.reservations.get('develop_build')
        if not cap or not self._can_dispatch(cap):
            return None
        self._sync_candidate_assets(engine)
        ev_candidates = [target_build.evidence]
        orig_ev = target_data.get('restored_from_build')
        if _digest(orig_ev) and orig_ev not in ev_candidates:
            ev_candidates.append(orig_ev)
        restored = None
        for ev in ev_candidates:
            try:
                cand_res = restore_fn(engine, ev, cap)
            except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
                self._event('certified_build_restore_fallback', engine=engine.digest,
                            target_build=ev, error=type(exc).__name__)
                cand_res = None
            if cand_res is not None:
                restored = cand_res
                break
        if restored is None:
            reason = getattr(self.worker, 'last_restore_reason', None) or 'restore_rejected_or_unavailable'
            self._event('certified_build_restore_fallback', engine=engine.digest,
                        target_build=target_build.evidence, reason=reason)
            return None
        if not (type(restored) is WorkerResult and (restored.engine, restored.operation) == (engine.digest, 'develop_build')
                and restored.status == 'built' and restored.build is None
                and type(restored.node_ms) is int and 0 <= restored.node_ms <= cap and _digest(restored.evidence)
                and (restored.data or {}).get('build_mode') == 'independent_cold'
                and (restored.data or {}).get('artifact_reuse') == 'verified_certified_reuse'
                and self.worker.verify(restored) is True):
            self._event('certified_build_restore_fallback', engine=engine.digest,
                        target_build=target_build.evidence, reason='invalid_restored_receipt')
            return None
        if self.left is not None:
            self.left -= restored.node_ms
        if self.calls is not None:
            self.calls -= 1
        row = dict(operation='develop_build', engine=engine.digest, reserved_ms=restored.node_ms, status='unsettled')
        self.jobs.append(row)
        self._event('worker_reserved', engine=engine.digest, reserved_ms=restored.node_ms,
                    status='unsettled', worker_operation='develop_build')
        prior = self.receipts.get(restored.evidence)
        need(prior is None or prior == restored, 'worker reused a receipt identity with different contents')
        self.receipts[restored.evidence] = restored
        row.update(asdict(restored))
        with self._record_lock:
            saved = self.journal.put('level3_worker_result', asdict(restored))
            self._event('worker_settled', evidence=restored.evidence, result_object=saved)
        self.live_worker_builds[engine.digest] = restored
        cert = self.is_certified_build(engine.digest, restored)
        if cert['certified']:
            row['build_certification'] = cert
            self._event('build_certified', engine=engine.digest, build=restored.evidence, **cert)
        if not _preserve_authoritative or engine.digest not in self.builds:
            self.builds[engine.digest] = restored
        return restored

    def _ensure_live_worker_build(self, engine, *, independent=False, _preserve_authoritative=True):
        """Stage a live build on the current Worker without clobbering an authoritative inherited build."""
        live = self.live_worker_builds.get(engine.digest)
        if live is not None and (not independent or (live.data or {}).get('build_mode') == 'independent_cold'):
            if not _preserve_authoritative:
                self.builds[engine.digest] = live
            return live
        authoritative = self.builds.get(engine.digest)
        is_authoritative_cold = (authoritative is not None
                                 and (authoritative.data or {}).get('build_mode') == 'independent_cold')
        if is_authoritative_cold:
            restored = self._restore_live_worker_build(engine, authoritative,
                                                       _preserve_authoritative=_preserve_authoritative)
            if restored is not None:
                return restored
        res = self.develop('develop_build', engine, independent=independent or is_authoritative_cold,
                           _preserve_authoritative=_preserve_authoritative)
        need(res.get('status') == 'built', 'unable to stage live Worker build for inherited engine')
        return self.live_worker_builds[engine.digest]

    def develop(self, op, engine, *, diagnostic_source=None, timing_pair=None, reference=None, independent=False,
                profile_workload=None, stress=False, sample=None, sample_build=None, verify_replay=True, screen=False,
                _preserve_authoritative=False):
        need(op in self.reservations, 'operation not available in this run')
        need((op == 'develop_diagnostic') == (type(diagnostic_source) is str),
             'diagnostic source is required only for a diagnostic run')
        need((op == 'develop_profile') == (type(profile_workload) is dict), 'profiling requires a workload')
        need((timing_pair is not None) == (self.paired_timing and op == 'develop_measure'), 'invalid timing pair request')
        need(not screen or (op == 'develop_measure' and timing_pair is not None and not stress and not verify_replay),
             'invalid screen request')
        cap = self.reservations[op]
        need(not self.worker_invalid and self._can_dispatch(cap), 'worker lease unavailable')
        if op == 'develop_build':
            build = self.live_worker_builds.get(engine.digest)
        else:
            build = self.builds.get(engine.digest)
        if sample is not None:
            need(op=='develop_quality' and self.tiered_sampling and sample_build is not None,'sampling is a trusted milestone operation')
            build=self.receipts[sample_build]
            need(build.engine==engine.digest and build.operation=='develop_build' and build.status=='built','unbound milestone build')
            if build.evidence in self.inherited_receipts:
                build = self._ensure_live_worker_build(engine)
        if independent:
            need(op == 'develop_build' and self.scoring, 'independent verification requires interactive exploration')
            build = None
        elif op == 'develop_build' and build is None and self.scoring:
            ancestors, visited = self.parents.get(engine.digest, set()) - {None}, {engine.digest}
            while ancestors - visited:
                level = sorted(ancestors - visited)
                build = next((self.live_worker_builds[item] for item in level if item in self.live_worker_builds), None)
                if build is not None:
                    break
                # Check this same closest ancestor level for an inherited certified/built ancestor
                # before walking further up toward grandparent E0 (which is always in live_worker_builds).
                cold_anc = next((item for item in level
                                 if item in self.builds and item in self.engines
                                 and (self.builds[item].data or {}).get('build_mode') == 'independent_cold'), None)
                chosen_anc = cold_anc or next((item for item in level if item in self.builds and item in self.engines), None)
                if chosen_anc is not None:
                    build = self._ensure_live_worker_build(
                        self.engines[chosen_anc],
                        independent=((self.builds[chosen_anc].data or {}).get('build_mode') == 'independent_cold'),
                    )
                    break
                visited.update(level)
                ancestors = set().union(*(self.parents.get(item, set()) for item in level)) - {None}
        need(op == 'develop_build' or build is not None, 'candidate must be built before this operation')
        if op in {'develop_diagnostic', 'develop_profile'} and build.evidence in self.inherited_receipts:
            build = self._ensure_live_worker_build(engine)
        elif screen and build.evidence in self.inherited_receipts:
            build = self._ensure_live_worker_build(engine)
        qualified = self.qualified.get(engine.digest)
        need(op != 'develop_measure' or stress or screen or qualified is not None and qualified.build == build.evidence,
             'scoring requires quality acceptance for the loaded build')
        bindings = self._sync_candidate_assets(engine) if op == 'develop_build' else ()
        if self.left is not None:
            self.left -= cap
            self.calls -= 1
        row = dict(operation=op, engine=engine.digest, reserved_ms=cap, status='unsettled')
        if timing_pair is not None:
            row['measurement_pair'] = timing_pair
        if sample is not None: row['sampling_challenge']=sample
        if stress:
            row['fixed_output_stress'] = True
        if screen:
            row['screen_mode'] = True
        elif timing_pair is not None and not verify_replay:
            row['verify_replay'] = False
        self.jobs.append(row)
        self._event('worker_reserved', **{k:v for k,v in row.items() if k != 'operation'}, worker_operation=op)
        try:
            if bindings:
                pass  # synced in _sync_candidate_assets above before leasing cap
            if sample is not None:
                result=self.worker.sampling(engine,build,cap,sample)
                need(result.data.get('challenge')==sample and result.status in ('sampled','insufficient_evidence'),'unbound milestone draw')
            elif op == 'develop_diagnostic':
                diagnose = getattr(self.worker, 'diagnose', None)
                need(callable(diagnose), 'Worker has no registered non-scoring diagnostic lane')
                result = diagnose(engine, build, diagnostic_source, cap)
            elif op == 'develop_profile':
                result = self.worker.profile(engine, build, cap, profile_workload)
            elif screen:
                screen_fn = getattr(self.worker, 'screen', None)
                need(callable(screen_fn), 'Worker has no registered fast screen lane')
                result = screen_fn(engine, build, cap, timing_pair)
            elif stress:
                result = self.worker.stress(engine, build, cap, timing_pair)
            elif timing_pair is not None:
                result = (self.worker.measure(engine, build, cap, timing_pair)
                          if verify_replay
                          else self.worker.measure(engine, build, cap, timing_pair, verify_replay=False))
            elif independent:
                result = self.worker.independent_build(engine, cap)
            else:
                result = self.worker(op, engine, build, cap)
            need(type(result) is WorkerResult and (result.engine, result.operation) == (engine.digest, op)
                 and type(result.node_ms) is int and 0 <= result.node_ms <= cap and _digest(result.evidence)
                 and (op == 'develop_build' and result.build is None or op != 'develop_build' and result.build == build.evidence)
                 and self.worker.verify(result) is True, 'invalid or unverified worker result')
            if independent and result.status == 'built':
                need(result.data.get('build_mode') == 'independent_cold', 'independent verification reused a build')
            if screen:
                need(result.status in ('completed_non_scoring', 'insufficient_evidence')
                     and (result.status != 'completed_non_scoring'
                          or (result.data.get('non_scoring') is True and result.data.get('screen_mode') is True)),
                     'invalid fast screen verdict')
            elif timing_pair is not None and result.status == 'observed':
                need(result.data.get('measurement_pair') == timing_pair and
                     _digest(result.data.get('measurement_inputs_sha256')) and
                     _digest(result.data.get('timed_outputs_sha256')), 'missing frozen timing inputs or outputs')
                if self.scoring in business.NATURAL_VERSIONS and not stress:
                    need(result.data.get('timing_mode') == 'natural_eos' and
                         result.data.get('timing_workload_sha256') == self.score_policy['timing_workload_sha256'],
                         'timing does not use the calibrated natural-EOS workload')
                if self.scoring == business.FP8_FIXED_VERSION:
                    check_fp8_fixed_timing(result.data, workload=self.score_policy['timing_workload_sha256'],
                                           pair=timing_pair)
        except Exception as e:
            row['error'] = type(e).__name__
            self.worker_invalid = True
            self._event('worker_uncertain', engine=engine.digest, worker_operation=op, error=type(e).__name__)
            raise RuntimeError('worker evidence unavailable; reserved charge retained') from e
        prior = self.receipts.get(result.evidence)
        need(prior is None or prior == result, 'worker reused a receipt identity with different contents')
        if self.left is not None:
            self.left += cap - result.node_ms
        self.receipts[result.evidence] = result
        row.update(asdict(result))
        with self._record_lock:
            saved = self.journal.put('level3_worker_result', asdict(result))
            self._event('worker_settled', evidence=result.evidence, result_object=saved)
        if op == 'develop_build' and result.status == 'built':
            self.live_worker_builds[engine.digest] = result
            cert = self.is_certified_build(engine.digest, result)
            if cert['certified']:
                row['build_certification'] = cert
                if cert['kind'] == 'certified_runtime_reuse':
                    self._event('build_certified', engine=engine.digest, build=result.evidence, **cert)
            if not _preserve_authoritative or engine.digest not in self.builds:
                self.builds[engine.digest] = result
        if op == 'develop_quality' and result.status == 'valid':
            if self.weight_audit:
                need(bool(result.data.get('weight_observation')), 'Worker did not collect registered weight telemetry')
            artifact = QualifiedEngine(engine.digest, result.build, result.evidence)
            with self._record_lock:
                self.lifecycle.record_quality_pass(artifact)
            self.qualified[engine.digest] = artifact
            self.qualified_builds[engine.digest, result.build] = artifact
        if op == 'develop_measure' and result.status == 'observed' and not stress:
            comparison_base = reference if self.paired_timing else self.reference
            if reference is not None and result.data['measurement_inputs_sha256'] != reference.data['measurement_inputs_sha256']:
                self.worker_invalid = True
                self._event('development_timing_input_mismatch', engine=engine.digest,
                            reference=reference.evidence, candidate=result.evidence)
                raise RuntimeError('Worker compared different timing requests')
            if (reference is not None and self.scoring not in business.NATURAL_VERSIONS
                    and self.scoring != business.FP8_FIXED_VERSION and
                    result.data['timed_outputs_sha256'] != reference.data['timed_outputs_sha256']):
                row['scoring_status'] = 'timed_output_mismatch'
                self._event('development_timed_output_mismatch', engine=engine.digest,
                            reference=reference.evidence, candidate=result.evidence)
                self.measurements.pop((engine.digest, result.build), None)
                return dict(status='timed_output_mismatch', engine=engine.digest,
                            evidence=result.evidence, reference=reference.evidence)
            comparison = (compare_dev(comparison_base, result,
                                      replay_floors=(self.score_policy or {}).get('replay_audit_floors'),
                                      scoring_version=self.scoring)
                          if comparison_base is not None else None)
            with self._record_lock:
                self.lifecycle.record_measure(qualified, result.evidence)
            self.measurements[engine.digest, result.build] = result.evidence
            if comparison is not None:
                row['performance'] = comparison
                self._event('development_comparison', engine=engine.digest, **row['performance'])
        if screen:
            base = self.frozen_e0_references.get(timing_pair) or self.reference
            est = (_screen_estimate(base, result, self.score_policy['weight_percent'])
                   if base is not None and self.score_policy and result.status == 'completed_non_scoring'
                   else None)
            out = dict(asdict(result), scoring=False)
            if est is not None:
                vs_parent = self._parent_comparison_summary(
                    engine.digest, est.get('estimated_scene_ratios'), est.get('estimated_weighted_score'),
                )
                if vs_parent is not None:
                    est['vs_parent'] = vs_parent
                row['screen_vs_frozen_e0'] = est
                out['screen_vs_frozen_e0'] = est
            return out
        return asdict(result) | ({'performance': row['performance']} if 'performance' in row else {})

    def _frozen_job_rows(self):
        return [dict(asdict(wr), frozen_e0=True) for _, wr in sorted(self.frozen_e0_references.items())]

    def develop_screen(self, engine):
        need(self.scoring in business.WORKBUDDY_MULTI_VERSIONS, 'fast screen requires WorkBuddy v2/v3 scoring')
        return self.develop('develop_measure', engine, timing_pair=1, verify_replay=False, screen=True)

    def _measure_against_frozen(self, engine, *, pair=None, verify_replay=False):
        op = 'develop_measure'
        cap = self.reservations[op]
        build, qualified = self.builds.get(engine.digest), self.qualified.get(engine.digest)
        need(build is not None and qualified is not None and qualified.build == build.evidence,
             'scoring requires quality acceptance for the loaded build')
        need(self._can_dispatch(cap, count=1), 'worker lease unavailable')
        need(self.e0.digest in self.qualified, 'frozen reference has no verified quality')
        used_pairs = {
            r['data']['measurement_pair'] for r in self.jobs
            if (r.get('engine'), r.get('build')) == (engine.digest, build.evidence)
            and (r.get('performance') is not None or r.get('scoring_status') in {'timed_output_mismatch', 'output_replay_mismatch', 'workload_drift'})
        }
        if pair is None:
            pair = next((p for p in sorted(self.frozen_e0_references) if p not in used_pairs), None)
            need(pair is not None, 'all frozen E0 pairs already measured on this build; use confirm_performance')
        else:
            need(pair in self.frozen_e0_references and pair not in used_pairs,
                 'requested frozen E0 pair unavailable or already measured on this build')
        base = self.frozen_e0_references[pair]
        observed = self.develop(op, engine, timing_pair=pair, verify_replay=verify_replay)
        if observed['status'] != 'observed':
            if observed['status'] == 'output_replay_mismatch':
                self.jobs[-1]['scoring_status'] = 'output_replay_mismatch'
                self._event('development_output_replay_mismatch', engine=engine.digest, candidate=observed['evidence'])
                return dict(status='output_replay_mismatch', evidence=observed['evidence'])
            return dict(status='insufficient_evidence', evidence=observed['evidence'])
        candidate = self.jobs[-1]
        trial = self.receipts[candidate['evidence']]
        if base.data['measurement_inputs_sha256'] != trial.data['measurement_inputs_sha256']:
            self.worker_invalid = True
            self._event('development_timing_input_mismatch', engine=engine.digest,
                        reference=base.evidence, candidate=trial.evidence)
            raise RuntimeError('Worker compared different timing requests')
        comparison = compare_dev(
            base, trial,
            replay_floors=(self.score_policy or {}).get('replay_audit_floors'),
            scoring_version=self.scoring,
            require_candidate_replay=verify_replay,
        )
        if self.scoring in business.NATURAL_VERSIONS:
            if not all(scene['comparable'] for scene in comparison['output_work'].values()):
                candidate['scoring_status'] = 'workload_drift'
                self._event('development_workload_drift', engine=engine.digest, candidate=trial.evidence,
                            reference=base.evidence, output_work=comparison['output_work'])
                return dict(status='workload_drift', evidence=trial.evidence, output_work=comparison['output_work'])
        comparison.update(
            scoring_version=self.scoring,
            weighted_score=business.weighted_score(comparison['scene_ratios'], self.score_policy['weight_percent']),
        )
        vs_parent = self._parent_comparison_summary(engine.digest, comparison['scene_ratios'], comparison['weighted_score'])
        if self.scoring in business.WORKBUDDY_VERSIONS:
            sla = business.workbuddy_sla_summary(trial.data.get('scenes') or {}, trial.data.get('guardrails'))
            if sla:
                comparison['workbuddy_sla'] = sla
        if self.weight_audit:
            comparison['gain_status'] = weights.PROVISIONAL
        candidate['performance'] = comparison
        with self._record_lock:
            self.lifecycle.record_measure(qualified, trial.evidence)
        self.measurements[engine.digest, trial.build] = trial.evidence
        self._event('development_comparison', engine=engine.digest, **comparison,
                    **({'vs_parent': vs_parent} if vs_parent is not None else {}))
        if self.weight_audit:
            record = self.historical_best()
            if record and record['weighted_score'] > self.audited_best_scores.get((record['engine'], record['build']), float('-inf')):
                if self.confirmation_policy['sampling_trigger'] == 'historical_and_final':
                    self.audit_candidate('historical_best', self.qualified_builds[record['engine'], record['build']],
                                         score=record['weighted_score'])
                else:
                    self._event('historical_best_recorded',
                                engine=record['engine'], build=record['build'],
                                weighted_score=record['weighted_score'],
                                sampling_deferred_to='final_nomination',
                                confirmation_policy=self.confirmation_policy['version'])
                self.audited_best_scores[record['engine'], record['build']] = record['weighted_score']
        best = self.business_best()
        if best != self.recorded_best:
            self._event('business_best_updated', best=best)
            self.recorded_best = best
        perf_out = dict(comparison, vs_parent=vs_parent) if vs_parent is not None else comparison
        return dict(**asdict(trial), performance=perf_out, qualification=self.business_summary(engine.digest))

    def measure_pair(self, engine):
        if self.scoring and self.frozen_e0_references:
            return self._measure_against_frozen(engine, pair=None, verify_replay=False)
        op = 'develop_measure'
        cap = self.reservations[op]
        build, qualified = self.builds.get(engine.digest), self.qualified.get(engine.digest)
        need(build is not None and qualified is not None and qualified.build == build.evidence,
             'scoring requires quality acceptance for the loaded build')
        need(self._can_dispatch(cap, count=2),
             'node, wall or call lease cannot cover both runs in the comparison')
        pair = self.next_timing_pair
        self.next_timing_pair += 1
        need(self.e0.digest in self.qualified, 'paired reference has no verified quality')
        if self.scoring:
            summary = self.business_summary(engine.digest)
            candidate_first = summary['candidate_first'] * 2 < summary['pairs']
            arms = (engine, self.e0) if candidate_first else (self.e0, engine)
            rows = []
            for arm in arms:
                observed = self.develop(op, arm, timing_pair=pair)
                if observed['status'] != 'observed':
                    if observed['status'] == 'output_replay_mismatch':
                        self.jobs[-1]['scoring_status'] = 'output_replay_mismatch'
                        self._event('development_output_replay_mismatch', engine=arm.digest, candidate=observed['evidence'])
                        return dict(status='output_replay_mismatch', evidence=observed['evidence'])
                    return dict(status='insufficient_evidence', evidence=observed['evidence'])
                rows.append(self.jobs[-1])
            baseline, candidate = reversed(rows) if candidate_first else rows
            base, trial = (self.receipts[r['evidence']] for r in (baseline, candidate))
            if base.data['measurement_inputs_sha256'] != trial.data['measurement_inputs_sha256']:
                self.worker_invalid = True
                self._event('development_timing_input_mismatch', engine=engine.digest,
                            reference=base.evidence, candidate=trial.evidence)
                raise RuntimeError('Worker compared different timing requests')
            comparison = compare_dev(base, trial,
                                     replay_floors=(self.score_policy or {}).get('replay_audit_floors'),
                                     scoring_version=self.scoring)
            if self.scoring in business.NATURAL_VERSIONS:
                if not all(scene['comparable'] for scene in comparison['output_work'].values()):
                    candidate['scoring_status'] = 'workload_drift'
                    self._event('development_workload_drift', engine=engine.digest, candidate=trial.evidence,
                                reference=base.evidence, output_work=comparison['output_work'])
                    return dict(status='workload_drift', evidence=trial.evidence, output_work=comparison['output_work'])
            elif (self.scoring != business.FP8_FIXED_VERSION and
                  base.data['timed_outputs_sha256'] != trial.data['timed_outputs_sha256']):
                candidate['scoring_status'] = 'timed_output_mismatch'
                self.measurements.pop((engine.digest, trial.build), None)
                self._event('development_timed_output_mismatch', engine=engine.digest,
                            reference=base.evidence, candidate=trial.evidence)
                return dict(status='timed_output_mismatch', evidence=trial.evidence, reference=base.evidence)
            comparison.update(
                scoring_version=self.scoring,
                weighted_score=business.weighted_score(comparison['scene_ratios'], self.score_policy['weight_percent']),
            )
            vs_parent = self._parent_comparison_summary(engine.digest, comparison['scene_ratios'], comparison['weighted_score'])
            if self.scoring in business.WORKBUDDY_VERSIONS:
                sla = business.workbuddy_sla_summary(trial.data.get('scenes') or {}, trial.data.get('guardrails'))
                if sla:
                    comparison['workbuddy_sla'] = sla
            if self.weight_audit:
                comparison['gain_status'] = weights.PROVISIONAL
            candidate['performance'] = comparison
            self.measurements[engine.digest, trial.build] = trial.evidence
            self._event('development_comparison', engine=engine.digest, **comparison,
                        **({'vs_parent': vs_parent} if vs_parent is not None else {}))
            if self.weight_audit:
                record = self.historical_best()
                if record and record['weighted_score'] > self.audited_best_scores.get((record['engine'], record['build']), float('-inf')):
                    if self.confirmation_policy['sampling_trigger'] == 'historical_and_final':
                        self.audit_candidate('historical_best', self.qualified_builds[record['engine'], record['build']],
                                             score=record['weighted_score'])
                    else:
                        self._event('historical_best_recorded',
                                    engine=record['engine'], build=record['build'],
                                    weighted_score=record['weighted_score'],
                                    sampling_deferred_to='final_nomination',
                                    confirmation_policy=self.confirmation_policy['version'])
                    self.audited_best_scores[record['engine'],record['build']] = record['weighted_score']
            best = self.business_best()
            if best != self.recorded_best:
                self._event('business_best_updated', best=best)
                self.recorded_best = best
            perf_out = dict(comparison, vs_parent=vs_parent) if vs_parent is not None else comparison
            return dict(**asdict(trial), performance=perf_out, qualification=self.business_summary(engine.digest))
        baseline = self.develop(op, self.e0, timing_pair=pair)
        if baseline['status'] != 'observed':
            return dict(status='insufficient_evidence', reason='paired_reference_not_observed', reference=baseline['evidence'])
        return self.develop(op, engine, timing_pair=pair, reference=self.receipts[baseline['evidence']])

    def confirm_performance(self, engine, cancelled=None):
        summary = self.business_summary(engine.digest)
        if summary['status'] in CONFIRM_TERMINAL_STATUSES:
            return summary
        if self.scoring and self.frozen_e0_references:
            summary_jobs = [*self._frozen_job_rows(), *self.jobs]
            prior_provisional = None
            prior_provisional_build = None
            for r in reversed(self.jobs):
                if (r.get('operation') == 'develop_build' and r.get('engine') == engine.digest
                        and r.get('status') == 'built' and (r.get('data') or {}).get('build_mode') != 'independent_cold'):
                    s_inc = business.summarize_build(summary_jobs, engine.digest, r['evidence'], self.score_policy,
                                                     confirmation_policy=self.confirmation_policy)
                    if s_inc.get('weighted_score') is not None:
                        prior_provisional = s_inc['weighted_score']
                        prior_provisional_build = r['evidence']
                        break
            build = self.builds.get(engine.digest)
            need(build is not None, 'candidate must be built before confirmation')
            cert = self.is_certified_build(engine.digest, build)
            mounted_live = build.evidence not in self.inherited_receipts
            if not (cert['certified'] and mounted_live):
                if cancelled is not None and cancelled.is_set():
                    return self.business_summary(engine.digest)
                if cert['certified'] and (build.data or {}).get('build_mode') == 'independent_cold':
                    self._ensure_live_worker_build(engine, independent=True, _preserve_authoritative=False)
                    build = self.builds[engine.digest]
                    cert = self.is_certified_build(engine.digest, build)
                else:
                    cold = self.develop('develop_build', engine, independent=True)
                    if cold['status'] != 'built':
                        return dict(self.business_summary(engine.digest), status='cold_build_failed', cold_build=cold)
                    build = self.builds[engine.digest]
                    cert = self.is_certified_build(engine.digest, build)
            qualified = self.qualified.get(engine.digest)
            if qualified is None or qualified.build != build.evidence:
                if cancelled is not None and cancelled.is_set():
                    return self.business_summary(engine.digest)
                qual = self.develop('develop_quality', engine)
                if qual['status'] != 'valid':
                    return dict(self.business_summary(engine.digest), status='cold_quality_failed', cold_quality=qual)
            all_frozen_pairs = sorted(self.frozen_e0_references)
            target_pairs = all_frozen_pairs[:business.CONFIRM_PAIRS_V3]
            for p in target_pairs:
                if cancelled is not None and cancelled.is_set():
                    break
                cur_rows = [
                    r for r in self.jobs
                    if (r.get('engine'), r.get('build')) == (engine.digest, build.evidence) and r.get('performance') is not None
                ]
                done_pairs = {r['data']['measurement_pair'] for r in cur_rows}
                has_replay = any(((r.get('data') or {}).get('output_authentication') or {}).get('status') == 'verified'
                                 for r in cur_rows)
                if p in done_pairs:
                    continue
                do_replay = (not has_replay) and (p == target_pairs[-1])
                response = self._measure_against_frozen(engine, pair=p, verify_replay=do_replay)
                if response['status'] != 'observed':
                    break
            summary = self.business_summary(engine.digest)
            if summary['status'] in ('needs_authenticity_replay', 'inconclusive') and (cancelled is None or not cancelled.is_set()):
                cur_rows = [
                    r for r in self.jobs
                    if (r.get('engine'), r.get('build')) == (engine.digest, build.evidence) and r.get('performance') is not None
                ]
                done_pairs = {r['data']['measurement_pair'] for r in cur_rows}
                extra = [p for p in all_frozen_pairs if p not in done_pairs]
                if extra:
                    need_rep = summary.get('verified_replays', 0) < 1
                    self._measure_against_frozen(engine, pair=extra[0], verify_replay=need_rep)
                    summary = self.business_summary(engine.digest)
            if (prior_provisional is not None and prior_provisional_build != build.evidence
                    and summary.get('weighted_score') is not None):
                ratio_vs_inc = summary['weighted_score'] / prior_provisional
                self._event('confirm_cold_consistency', engine=engine.digest, build=build.evidence,
                            incremental_provisional_score=prior_provisional,
                            cold_confirmed_score=summary['weighted_score'],
                            cold_over_incremental=ratio_vs_inc)
                summary = dict(summary, incremental_provisional_score=prior_provisional,
                               cold_over_incremental=ratio_vs_inc)
            if cert.get('certified'):
                summary = dict(summary, build_certification=cert)
            vs_parent = self._parent_comparison_summary(engine.digest, summary.get('scene_ratios'), summary.get('weighted_score'))
            if vs_parent is not None:
                summary = dict(summary, vs_parent=vs_parent)
            return summary
        count = max(0, business.MIN_PAIRS - summary['pairs'])
        if count == 0:
            count = 1 if summary['pairs'] % 2 else 2
        for _ in range(count):
            if cancelled is not None and cancelled.is_set():
                break
            response = self.measure_pair(engine)
            if response['status'] != 'observed':
                break
        return self.business_summary(engine.digest)

    def business_summary(self, engine):
        if not self.scoring:
            return None
        build = self.builds.get(engine)
        summary_jobs = [*self._frozen_job_rows(), *self.jobs] if self.frozen_e0_references else self.jobs
        summary=business.summarize_build(summary_jobs, engine, build.evidence if build else '',
                                         self.score_policy,
                                         confirmation_policy=self.confirmation_policy)
        if self.weight_audit:
            summary['gain_status']=weights.PROVISIONAL
            if build and (screen:=self.sample_screens.get((engine,build.evidence,'historical_best'))):
                summary['historical_sampling']=screen
            if self.sampling_rejected(engine): summary.update(status='sampling_different',eligible_for_delivery=False)
            if build and self.weight_rejected(engine,build.evidence):
                summary.update(status='weight_audit_rejected',eligible_for_delivery=False,gain_status='rejected')
        return summary

    def sampling_rejected(self, engine):
        # A fresh binary is not a fresh hypothesis about the same submitted Engine.
        return any(k[0] == engine and r['decision'] == 'different' for k,r in self.sample_screens.items())

    def weight_rejected(self, engine, build):
        return bool(
            self.weight_audit and (
                (engine, build) in self.inherited_weight_rejections
                or (self.journal.path.parent/'weight-audit/rejections'/engine/build).is_file()
            )
        )

    def business_best(self):
        eligible = []
        for engine, quality in self.qualified.items():
            if self.builds[engine].evidence != quality.build:
                continue
            summary = self.business_summary(engine)
            if summary and summary['eligible_for_delivery']:
                eligible.append((summary['weighted_score'], engine))
        if eligible:
            score, engine = max(eligible)
            return dict(**({'gain_status': weights.PROVISIONAL} if self.weight_audit else {}),
                        engine=engine, build=self.builds[engine].evidence,
                        quality=self.qualified[engine].quality, weighted_score=score)
        return None

    def milestone_screen(self, chosen, mark):
        """No free redraws after failure or across segments. Final gets fresh draws, even on a sampled best."""
        from .v3_level3_sampling import VERSION
        if not self.tiered_sampling: return None
        key=(chosen.engine,chosen.build,mark)
        if key in self.sample_screens: return self.sample_screens[key]
        # A rebuilt byte-identical source cannot fish for a pass by repeating the same milestone.
        if any(k[0]==chosen.engine and k[2]==mark for k in self.sample_screens):
            return dict(protocol=VERSION,decision='already_attempted_other_build',receipts=[])
        report=dict(protocol=VERSION,decision='incomplete',receipts=[])
        self.sample_screens[key]=report
        for stage in (1,2):
            reference=None
            for role in ('reference','trial'):
                challenge=dict(milestone=mark,stage=stage,role=role)
                obs=self.develop('develop_quality',self.engines[chosen.engine],sample=challenge,sample_build=chosen.build)
                report['receipts'].append(obs['evidence']);data=obs['data']
                if obs['status']!='sampled':
                    report['status']=obs['status']
                    for diag_key in ('phase','failure_type','timeout_seconds','observed_samples','error_summary','error_artifact'):
                        if diag_key in data and data[diag_key] is not None:
                            report[diag_key]=data[diag_key]
                    self._event('milestone_sampling',engine=chosen.engine,build=chosen.build,milestone=mark,**report)
                    return report
                if self.scoring == business.FP8_FIXED_VERSION:
                    expected_engine = self.e0.digest if role == 'reference' else chosen.engine
                    need(data.get('sampling_policy_sha256') == self.score_policy['sampling_policy_sha256']
                         and data.get('observed_engine') == expected_engine,
                         'sampling result uses a different FP8 sampling policy or engine')
                if role=='reference': reference=obs['evidence']
                else:
                    need(data['reference']==reference and data['decision'] in ('pass','inconclusive','different'),
                         'milestone trial not bound to independent reference')
                    report['decision']=data['decision']
            if report['decision']!='inconclusive': break
            if stage==1: report['decision']='incomplete'
        self._event('milestone_sampling',engine=chosen.engine,build=chosen.build,milestone=mark,**report)
        return report

    def audit_candidate(self, trigger, chosen, **context):
        if not self.weight_audit:
            return None
        if self.tiered_sampling and trigger in ('historical_best','final_nomination'):
            context['sampling']=self.milestone_screen(chosen,trigger)
            if trigger=='final_nomination': need(context['sampling']['decision']=='pass','independent final sampling not passed')
        base = self.qualified[self.e0.digest]
        jobs = [row for row in self.jobs if row.get('build') == chosen.build and row['engine'] == chosen.engine and row.get('performance')]
        key = weights.packet(self.journal.path.parent/'weight-audit', self.contract, self.engines[chosen.engine],
                             asdict(chosen), asdict(self.receipts[chosen.build]), asdict(self.receipts[chosen.quality]),
                             asdict(self.receipts[base.quality]), jobs, trigger=trigger, context=context,
                             source_cache=self.audit_source_cache, policy=self.weight_audit)
        self._event('weight_audit_requested', trigger=trigger, packet=key, chosen=asdict(chosen), **context)
        return key

    def historical_best(self):
        if not self.scoring:
            return None
        eligible = []
        summary_jobs = [*self._frozen_job_rows(), *self.jobs] if self.frozen_e0_references else self.jobs
        for (engine, build), quality in self.qualified_builds.items():
            if self.weight_rejected(engine,build) or self.sampling_rejected(engine): continue
            summary = business.summarize_build(summary_jobs, engine, build, self.score_policy,
                                               confirmation_policy=self.confirmation_policy)
            if summary['eligible_for_delivery']:
                eligible.append((summary['weighted_score'], engine, build, quality.quality))
        if eligible:
            score, engine, build, quality = max(eligible)
            return dict(engine=engine, build=build, quality=quality, weighted_score=score,
                        **({'gain_status': weights.PROVISIONAL} if self.weight_audit else {}))
        return None

    @staticmethod
    def _public_job(row):
        return {key: row[key] for key in ('operation', 'engine', 'status', 'evidence', 'performance') if key in row}

    def checkpoint(self, engine, wip=None):
        need(engine in self.qualified, 'checkpoint requires quality-approved Engine')
        if wip is not None:
            need(wip in self.engines and self._has_ancestor(wip, engine),
                 'draft must be submitted against the checkpoint Engine')
            draft = dict(base=engine, candidate=wip)
            ref = self.journal.put('level3_wip', draft)
            self.drafts[ref] = engine, wip
        else:
            ref = None
        rows = [self._public_job(row) for row in self.jobs]
        if self.assets and self.assets.assets.files:
            rows.append(dict(operation='harness_asset_catalogue', identities=sorted(self.assets.assets.files)))
        address = digest(canonical(rows))
        self.facts[address] = rows
        self.journal.put('level3_facts', rows)
        harness = self.lineage.active()
        memory = self._record_harness_memory(harness)
        research = self.research.page_refs() if self.continuous and isinstance(self.research, WebResearch) else ()
        state = Checkpoint(self.qualified[engine], harness.identity, address, harness_memory=memory, research=research, wip=ref)
        cp = self.lifecycle.save(state)
        if self.scoring:
            self._export_checkpoint(cp, state, rows)
        self.audit_candidate('checkpoint', state.engine, checkpoint=cp, wip=wip)
        self.latest_checkpoint = cp
        self._event('checkpoint_saved', checkpoint=cp, engine=engine, wip=wip)
        return cp

    def _record_harness_memory(self, harness):
        if not self.continuous:
            return ()
        files = dict(harness.items)
        return tuple(self.journal.put('level3_harness_memory',
                                      dict(path=name, value=files[name].decode('utf-8')))
                     for name in harness.manifest['load']['memory'])

    def continuation_checkpoint(self, fallback):
        state = self.lifecycle.load(self.segment_checkpoint or fallback)
        wip = self.drafts[state.wip][1] if state.wip else None
        if wip is None and self.latest_submitted_engine and self._has_ancestor(self.latest_submitted_engine, state.engine.engine):
            wip = self.latest_submitted_engine
        return self.checkpoint(state.engine.engine, wip)

    def _recovery_checkpoint(self, base_cp_id, active_harness):
        """Preserve all registered candidates, Harness drafts, and latest base-bound WIP without promoting unverified candidates."""
        cp = self.lifecycle.load(base_cp_id)
        base_engine_id = cp.engine.engine
        cur_wip_engine = self.drafts[cp.wip][1] if cp.wip else None
        new_wip_engine = cur_wip_engine
        if (self.latest_submitted_engine is not None
                and self.latest_submitted_engine != base_engine_id
                and self._has_ancestor(self.latest_submitted_engine, base_engine_id)):
            new_wip_engine = self.latest_submitted_engine
        wip_ref = cp.wip
        if new_wip_engine != cur_wip_engine and new_wip_engine is not None:
            draft = dict(base=base_engine_id, candidate=new_wip_engine)
            wip_ref = self.journal.put('level3_wip', draft)
            self.drafts[wip_ref] = base_engine_id, new_wip_engine
        research = self.research.page_refs() if self.continuous and isinstance(self.research, WebResearch) else cp.research
        memory = self._record_harness_memory(self.lineage.get(active_harness))
        changed = (cp.harness != active_harness or wip_ref != cp.wip or tuple(research) != tuple(cp.research)
                   or memory != cp.harness_memory)
        if changed:
            next_cp = replace(cp, harness=active_harness, harness_memory=memory,
                              wip=wip_ref, research=research)
            updated = self.lifecycle.save(next_cp)
            if self.scoring:
                self._export_checkpoint(updated, next_cp, self.facts[next_cp.trusted_facts], overwrite=True)
            self.audit_candidate('checkpoint', cp.engine, checkpoint=updated, wip=new_wip_engine, recovery=True)
            self.latest_checkpoint = updated
            return updated
        if self.scoring:
            self._export_checkpoint(base_cp_id, cp, self.facts[cp.trusted_facts], overwrite=True)
        return base_cp_id

    def _export_checkpoint(self, identity, state, facts, *, overwrite=False):
        """Portable resume input. The next Worker independently qualifies these source bytes."""
        folder = self.journal.path.parent / 'checkpoint-exports'
        folder.mkdir(exist_ok=True)
        path = folder / (identity + '.json')
        harness = self.lineage.get(state.harness)
        e0_id = self.e0.digest if self.e0 is not None else None
        registered_engines = [
            dict(
                engine=eid,
                parents=sorted(p for p in self.parents.get(eid, ()) if p is not None),
                args=self.contract.to_args(self.engines[eid]),
            )
            for eid in self.engine_order
            if eid != e0_id and eid in self.engines
        ]
        harness_versions = []
        for vid in self.lineage.catalogue():
            snap = self.lineage.get(vid)
            if snap.items:
                harness_versions.append(dict(
                    version=vid,
                    files={k: v.decode('utf-8') for k, v in snap.items},
                    load=snap.manifest['load'],
                ))
        payload = dict(schema='level3-resume-checkpoint-v1', checkpoint=identity,
                       engine=self.contract.to_args(self.engines[state.engine.engine]),
                       engine_id=state.engine.engine,
                       harness=dict(files={k: v.decode('utf-8') for k, v in harness.items},
                                    load=harness.manifest['load']),
                       wip=self.contract.to_args(self.engines[self.drafts[state.wip][1]]) if state.wip else None,
                       registered_engines=registered_engines,
                       harness_versions=harness_versions,
                       asset_identities=sorted(self.assets.assets.files), research_identities=list(state.research),
                       recent_facts=facts[-16:])
        if overwrite or not path.exists():
            temporary = path.with_suffix('.tmp')
            with temporary.open('wb') as out:
                out.write(canonical(payload) + b'\n')
                out.flush()
                os.fsync(out.fileno())
            temporary.replace(path)
        pointer = folder / 'latest.tmp'
        pointer.write_text(path.name + '\n', encoding='ascii')
        pointer.replace(folder/'latest')

    def _reusable_develop_build(self, engine_id):
        build = self.builds.get(engine_id)
        if build is None:
            return None
        if self.paired_timing and engine_id == self.e0.digest:
            return build
        if not self.scoring or not getattr(self, 'frozen_e0_references', False):
            return None
        qualification = self.qualified.get(engine_id)
        if qualification is None or qualification.build != build.evidence:
            return None
        if not self.is_certified_build(engine_id, build)['certified']:
            return None
        if self.business_summary(engine_id)['eligible_for_delivery']:
            return build
        return None

    def _preflight_background(self, operation, args):
        fields = {'engine','scenes','windows','warm_waves','inputs','synthetic'} if operation == 'develop_profile' else {'engine'}
        need('engine' in args and args.keys() <= fields, f'{operation} requires an engine digest and supported arguments')
        identity = args['engine']
        need(type(identity) is str and identity in self.engines, 'unknown Engine digest')
        op = {'confirm_cold_build':'develop_build', 'confirm_performance':'develop_measure',
              'develop_stress':'develop_measure', 'develop_screen':'develop_measure'}.get(operation, operation)
        need(op in self.reservations, 'operation not available in this run')
        need(operation != 'develop_stress' or self.scoring in business.NATURAL_VERSIONS,
             'non-scoring stress is unavailable for this workload')
        need(operation != 'develop_screen' or self.scoring in business.WORKBUDDY_MULTI_VERSIONS,
             'fast screen is unavailable for this workload')
        build = self.builds.get(identity)
        need(op == 'develop_build' or build is not None, 'candidate must be built before this operation')
        if op == 'develop_measure' and operation != 'develop_stress':
            qualified = self.qualified.get(identity)
            if operation == 'confirm_performance' and self.frozen_e0_references:
                need(qualified is not None, 'confirmation requires prior quality acceptance')
            else:
                need(qualified is not None and qualified.build == build.evidence,
                     'scoring requires quality acceptance for the loaded build')
        if operation == 'confirm_cold_build':
            need(build is not None, 'candidate must be built before independent verification')
        if operation == 'develop_profile':
            scenes = args.get('scenes')
            windows = args.get('windows', 1)
            warm_waves = args.get('warm_waves')
            need('scenes' not in args or type(scenes) is list and scenes and all(type(s) is str for s in scenes),
                 'profile scenes must be a nonempty list of scene names')
            need(type(windows) is int and windows >= 1, 'profile windows must be a positive integer')
            need(warm_waves is None or (type(warm_waves) is int and 0 <= warm_waves <= 4),
                 'profile warm_waves must be an integer between 0 and 4')
            need(not ('inputs' in args and 'synthetic' in args), 'specify at most one of inputs or synthetic')
            need('inputs' not in args or type(args['inputs']) is dict, 'profile inputs must map scene names to waves')
            need('synthetic' not in args or type(args['synthetic']) is dict, 'profile synthetic must be a descriptor object')
        if operation == 'develop_build' and self._reusable_develop_build(identity) is not None:
            return
        if operation == 'confirm_cold_build' and (build.data.get('build_mode') == 'independent_cold'
                                                  or (not self.frozen_e0_references
                                                      and not self.business_summary(identity)['eligible_for_delivery'])):
            return  # Cached response or qualification refusal; no Worker dispatch.
        finite_lease = self.left is not None or self.calls is not None or self.deadline is not None
        if finite_lease and operation == 'confirm_performance' and self.business_summary(identity)['status'] in CONFIRM_TERMINAL_STATUSES:
            return
        paired = self.paired_timing and not self.frozen_e0_references and operation in {'develop_measure','confirm_performance'}
        need(self._can_dispatch(self.reservations[op], count=2 if paired else 1),
             'node, wall or call lease cannot cover both runs in the comparison' if paired else 'worker lease unavailable')

    @contextmanager
    def handler(self, segment, state, *, audit=None):
        parent = self.drafts[state.wip][1] if state.wip else state.engine.engine
        jobs = {}
        active = None
        background = None
        synchronous_worker = Event()
        worker_last_done = 0.0
        worker_routes = OPS | {'develop_screen','develop_stress','confirm_performance','confirm_cold_build','diagnostic_submit'}
        sync_worker_routes = worker_routes | {'finish_exploration'}

        def _public_job_view(job_row):
            return {k: v for k, v in job_row.items() if k not in {'lock', 'cond', 'cancel'}}

        def execute(op, args):
            nonlocal active, background, worker_last_done
            if op in {'job_status','job_cancel'} and self.scoring:
                need(set(args) == {'job'} and type(args['job']) is str and args['job'] in jobs, 'unknown segment job')
                job = jobs[args['job']]
                with job['lock']:
                    if op == 'job_cancel' and job['status'] == 'running':
                        if job['operation'] != 'confirm_performance':
                            return 409, dict(status='single_worker_operation_in_flight')
                        job['cancel'].set()
                    return 200, _public_job_view(job)
            need(self.pending is None and not self.worker_invalid and (self.deadline is None or monotonic() < self.deadline), 'segment ended or unavailable')
            busy = background is not None and background.is_alive()
            if busy and op == 'artifact_query':
                cached = self._artifact_page(args, cache_only=True)
                if cached is not None:
                    return 200, cached
                return 409, dict(status='worker_busy', job=active,
                                 error='uncached artifact reads share the Worker channel; retry after the active job settles')
            concurrent_host_ops = {
                'candidate_submit', 'workspace_status', 'python_syntax_check',
                'facts', 'harness_status', 'harness_asset_read',
                'research_search', 'research_fetch', 'research_paper',
                'research_repo', 'research_read', 'research_reuse',
                'asset_fetch', 'dependency_fetch',
            }
            if busy and op not in concurrent_host_ops and op not in HISTORY_OPS:
                return 409, dict(status='worker_busy', job=active)
            if op == 'submit_job' and self.scoring:
                need(set(args) == {'operation','arguments'} and type(args['operation']) is str and args['operation'] in
                     (worker_routes - {'develop_diagnostic', 'diagnostic_submit'})
                     and type(args['arguments']) is dict, 'unsupported background job')
                name, values = args['operation'], args['arguments']
                self._preflight_background(name, values)
                active = f'{segment}-{len(jobs)+1}'
                job_lock = Lock()
                job = dict(job=active, operation=name, status='running', lock=job_lock,
                           cond=Condition(job_lock), cancel=Event())
                jobs[active] = job

                def execute_job():
                    start = monotonic()
                    status, result = 500, dict(error='BackgroundJobAborted')
                    detail = {}
                    try:
                        if audit is not None:
                            audit(event='background_started',tool=name,job=job['job'])
                        code, reply = self._rpc(name, values, segment, parent, cancelled=job['cancel'])
                        if type(code) is not int or not 100 <= code <= 599 or len(canonical(reply)) > MAX_REPLY-1024:
                            raise RuntimeError('invalid background job response envelope')
                        status, result = code, reply
                    except (ValueError, KeyError, TypeError, PermissionError) as exc:
                        status, result = 400, dict(error=str(exc)[:240] if type(exc) is ValueError else type(exc).__name__)
                    except Exception as exc:
                        status, result = 500, dict(error=type(exc).__name__)
                        detail = exception_details(exc)
                    finally:
                        nonlocal worker_last_done
                        worker_last_done = monotonic()
                        with job['cond']:
                            job.update(status='settled' if 200 <= status < 300 else 'failed', http_status=status,
                                       result=result, stop_requested=job['cancel'].is_set())
                            job['cond'].notify_all()
                        if audit is not None:
                            audit(event='background_finished',tool=name,job=job['job'],status=status,
                                  duration_ms=round((monotonic()-start)*1000),**detail)
                        worker_last_done = monotonic()

                background = Thread(target=execute_job, name=f'level3-worker-{active}')
                try:
                    background.start()
                except Exception as exc:
                    with job['cond']:
                        job.update(status='failed', http_status=500, result=dict(error=type(exc).__name__))
                        job['cond'].notify_all()
                    background = None
                    raise
                return 202, dict(job=active, operation=name, status='running')
            if op in sync_worker_routes:
                synchronous_worker.set()
            try:
                return self._rpc(op, args, segment, parent)
            finally:
                if op in sync_worker_routes:
                    worker_last_done = monotonic()
                synchronous_worker.clear()
        def refused(op, exc):
            self._event('tool_refused', tool=op, error=type(exc).__name__)
            return 400, dict(status='denied', error=str(exc)[:240] if type(exc) is ValueError else type(exc).__name__)

        def process(op, args):
            # A decoded upload is now a logical RPC; name that operation in the audit.
            try:
                return execute(op, args)
            except (ValueError, KeyError, TypeError, PermissionError) as exc:
                return refused(op, exc)

        upload = Upload(process, objective=bool(self.scoring))
        lock = Lock()
        closed = Event()

        def dispatch(op, args):
            if op == 'job_wait':
                timeout = None
                with lock:
                    try:
                        need(not closed.is_set() and self.pending is None
                             and (self.deadline is None or monotonic() < self.deadline),
                             'segment ended or unavailable')
                        need(bool(self.scoring), 'unsupported job operation')
                        need(type(args) is dict and {'job'} <= set(args) <= {'job', 'timeout_seconds'}
                             and type(args['job']) is str and args['job'] in jobs,
                             'unknown segment job')
                        if args.get('timeout_seconds') is not None:
                            timeout = args['timeout_seconds']
                            need(type(timeout) in (int, float) and not isinstance(timeout, bool)
                                 and isfinite(timeout) and 0 < timeout <= 7200,
                                 'invalid job_wait timeout_seconds')
                        job = jobs[args['job']]
                    except (ValueError, KeyError, TypeError, PermissionError) as exc:
                        return refused(op, exc)
                wait_until = monotonic() + float(timeout) if timeout is not None else None
                if self.deadline is not None:
                    wait_until = self.deadline if wait_until is None else min(wait_until, self.deadline)
                with job['cond']:
                    while job['status'] == 'running' and not closed.is_set():
                        if wait_until is None:
                            job['cond'].wait(timeout=0.5)
                        else:
                            rem = wait_until - monotonic()
                            if rem <= 0:
                                break
                            job['cond'].wait(timeout=min(0.5, rem))
                    view = _public_job_view(job)
                    seg_closed = closed.is_set()
                    timed_out = view['status'] == 'running' and not seg_closed
                    return 200, dict(view, timed_out=timed_out, segment_closed=seg_closed)
            with lock:
                need(not closed.is_set() and self.pending is None and (not self.worker_invalid or op == 'job_status')
                     and (self.deadline is None or monotonic() < self.deadline), 'segment ended or unavailable')
                try:
                    return upload(op, args)
                except (ValueError, KeyError, TypeError, PermissionError) as exc:
                    return refused(op, exc)

        def worker_active():
            job_thread = background
            return synchronous_worker.is_set() or (job_thread is not None and job_thread.is_alive())

        dispatch.worker_active = worker_active
        dispatch.worker_last_done = lambda: worker_last_done
        try:
            yield dispatch
        finally:
            # Revoke new calls immediately. An arbitrary stuck host callback
            # cannot be killed in-process; report uncertainty instead of hanging
            # here or handing off while it can still mutate the old segment.
            closed.set()
            for pending_job in list(jobs.values()):
                with pending_job['cond']:
                    pending_job['cond'].notify_all()
            if lock.acquire(timeout=1):
                try:
                    upload.close()
                finally:
                    lock.release()
            else:
                self.rpc_unsettled = True
            if background is not None:
                background.join()

    def _artifact_page(self, args, *, cache_only=False):
        need('view' in args and set(args) <= {'view','identity','offset','limit'}, 'invalid artifact query')
        identity, offset, limit = validate_artifact_query(**args)
        view = args['view']
        key = (identity, offset, limit)
        cached = cache_only and view == 'kernels' and key in self.kernel_pages
        if cached:
            response = self.kernel_pages[key]
            self.kernel_pages.move_to_end(key)
        elif cache_only:
            return None
        else:
            response = self.worker.artifact_query(view=view, identity=identity, offset=offset, limit=limit)
            if view == 'kernels':
                self.kernel_pages[key] = response
                if len(self.kernel_pages) > 128:
                    self.kernel_pages.popitem(last=False)
        self._event('artifact_query', view=view, identity=identity, cached=cached,
                    response_sha256=digest(canonical(response)))
        return response

    @staticmethod
    def _host_asset_cache():
        override = os.environ.get('EE_L3_HOST_ASSET_CACHE')
        if override:
            candidate = Path(override)
            return candidate if candidate.is_dir() else None
        from .v3_level3_assets import default_state_dir
        candidate = default_state_dir() / 'host-asset-cache'
        return candidate if candidate.is_dir() else None

    def _rpc(self, op, args, segment, parent, *, cancelled=None):
        if self.scoring == business.FP8_FIXED_VERSION and op in {'dependency_fetch', 'asset_fetch'}:
            raise ValueError('External assets are disabled for the offline FP8 evaluation domain')
        if op == 'dependency_fetch':
            need(self.continuous and set(args) == {'name','version'}, 'pinned npm dependencies require objective mode')
            from .v3_level3_dependencies import fetch
            receipt = fetch(self.assets,**args)
            self._event('dependency_fetch', **receipt)
            return 200, receipt
        if op == 'asset_fetch':
            need(bool(self.scoring) and self.assets is not None and type(args) is dict and 'kind' in args,
                 'controlled asset fetch requires interactive exploration and a kind')
            from .v3_level3_assets import PROTECTED_PYPI_PACKAGES, fetch_huggingface, fetch_pypi
            cache_dir = self._host_asset_cache()
            kind = args['kind']
            if kind == 'pypi':
                need(set(args) == {'kind', 'name', 'version'}, 'pypi asset_fetch requires {kind, name, version}')
                receipt = fetch_pypi(
                    self.assets, args['name'], args['version'],
                    preinstalled={pkg: 'installed' for pkg in PROTECTED_PYPI_PACKAGES},
                    host_cache=cache_dir,
                )
            elif kind == 'huggingface':
                need({'kind', 'repo'} <= set(args) <= {'kind', 'repo', 'revision', 'paths'},
                     'huggingface asset_fetch requires {kind, repo, revision?, paths?}')
                receipt = fetch_huggingface(
                    self.assets, args['repo'], args.get('revision', 'main'), args.get('paths'),
                    host_cache=cache_dir,
                )
            else:
                raise ValueError('asset_fetch kind must be pypi or huggingface')
            self._event('asset_fetch', asset_kind=receipt['kind'], identity=receipt['identity'],
                        size=receipt.get('size') or receipt.get('total_bytes'))
            return 200, receipt
        if op == 'python_syntax_check':
            need(type(args) is dict and set(args) in ({'engine'}, {'files'}),
                 'python_syntax_check requires either {engine} or {files}')
            if 'engine' in args:
                cand = self.engines[args['engine']]
                sources = {k: v.decode('utf-8', 'replace') for k, v in cand.edits if k.endswith('.py')}
            else:
                raw_files = args['files']
                need(type(raw_files) is dict and 0 < len(raw_files) <= 64
                     and all(type(k) is str and type(v) is str for k, v in raw_files.items()),
                     'python_syntax_check files must map 1..64 paths to source strings')
                need(sum(len(v.encode('utf-8')) for v in raw_files.values()) <= (4 << 20),
                     'python_syntax_check payload exceeds 4 MiB')
                sources = raw_files
            errors = []
            for rel_path, text in sorted(sources.items()):
                try:
                    compile(text, rel_path, 'exec')
                except SyntaxError as exc:
                    errors.append(dict(path=rel_path, line=exc.lineno, offset=exc.offset, message=exc.msg))
            return 200, dict(ok=not errors, checked=len(sources), errors=errors)
        if op in {'harness_asset_put','harness_asset_read'}:
            need(self.assets is not None, 'assets require interactive exploration')
            if op == 'harness_asset_read':
                need({'identity'} <= args.keys() <= {'identity','offset','limit'},
                     'harness_asset_read takes identity (SHA-256), optional offset and limit')
                return 200, self.assets.read(**args)
            result = self.assets.put(**args)
            if result['committed']:
                self._event('harness_asset_saved', identity=result['identity'], size=result['size'])
            return 200, result
        if op == 'confirm_cold_build':
            need(self.scoring and set(args) == {'engine'}, 'independent verification requires an interactive candidate digest')
            engine = self.engines[args['engine']]
            build = self.builds[engine.digest]
            if build.data.get('build_mode') == 'independent_cold':
                return 200, asdict(build)
            summary = self.business_summary(engine.digest)
            if self.frozen_e0_references:
                if engine.digest not in self.qualified or summary['status'] in CONFIRM_TERMINAL_STATUSES - {'eligible'}:
                    return 409, dict(status='business_qualification_required', qualification=summary)
            elif not summary['eligible_for_delivery']:
                return 409, dict(status='business_qualification_required', qualification=summary)
            return 200, self.develop('develop_build', engine, independent=True)
        if op == 'confirm_performance':
            need(self.scoring and set(args) == {'engine'}, 'confirmation requires an interactive candidate digest')
            return 200, self.confirm_performance(self.engines[args['engine']], cancelled)
        if op == 'develop_screen':
            need(self.scoring in business.WORKBUDDY_MULTI_VERSIONS and set(args) == {'engine'}, 'invalid fast screen request')
            return 200, self.develop_screen(self.engines[args['engine']])
        if op == 'artifact_query':
            return 200, self._artifact_page(args)
        if op in HISTORY_OPS:
            handler_fn = {
                'history_list': self.history.history_list,
                'history_search': self.history.history_search,
                'history_read': self.history.history_read,
                'engine_diff': self.history.engine_diff,
                'history_artifact_read': self.history.history_artifact_read,
            }[op]
            response = handler_fn(args)
            self._event(op, request_sha256=digest(canonical(args)), response_sha256=digest(canonical(response)))
            return 200, response
        if op == 'diagnostic_submit':
            diagnostic_max = 2 << 20 if self.scoring else 24 << 10
            need(set(args) == {'engine', 'source'} and type(args['engine']) is str
                 and type(args['source']) is str and 0 < len(args['source'].encode('utf-8')) <= diagnostic_max
                 and '\0' not in args['source'], 'diagnostic requires one built Engine and one bounded script')
            try:
                compile(args['source'].encode('utf-8'), '<diagnostic>', 'exec')
            except SyntaxError as exc:
                loc = f' line {exc.lineno}' if exc.lineno else ''
                raise ValueError(f'diagnostic Python syntax error{loc}: {exc.msg}'[:240]) from None
            except (ValueError, RecursionError):
                raise ValueError('diagnostic is not a single valid Python source file') from None
            return 200, self.develop('develop_diagnostic', self.engines[args['engine']],
                                     diagnostic_source=args['source'])
        if op == 'develop_profile':
            need({'engine'} <= args.keys() <= {'engine','scenes','windows','warm_waves','inputs','synthetic'},
                 'invalid profile request')
            need(not ('inputs' in args and 'synthetic' in args), 'specify at most one of inputs or synthetic')
            return 200, self.develop(op, self.engines[args['engine']],
                                     profile_workload={k:v for k,v in args.items() if k != 'engine'})
        if op == 'develop_stress':
            need(self.scoring in business.NATURAL_VERSIONS and set(args) == {'engine'}, 'invalid stress request')
            index = self.next_timing_pair
            self.next_timing_pair += 1
            return 200, dict(**self.develop('develop_measure', self.engines[args['engine']],
                                            timing_pair=index, stress=True), scoring=False)
        if op in OPS:
            need(set(args) == {'engine'}, 'development requires an engine digest')
            candidate = self.engines[args['engine']]
            if op == 'develop_build':
                reusable = self._reusable_develop_build(candidate.digest)
                if reusable is not None:
                    return 200, asdict(reusable)
            if op == 'develop_measure' and self.paired_timing:
                return 200, self.measure_pair(candidate)
            return 200, self.develop(op, candidate)
        if op == 'workspace_status':
            need(type(args) is dict and set(args) <= {'parent', 'work_changes'},
                 'workspace_status accepts optional parent and work_changes')
            base = args.get('parent', parent)
            need(type(base) is str and base in self.engines, 'unknown parent Engine digest')
            ws_info = self._inspect_workspace_vs_parent(parent, self.engines[base], args.get('work_changes'))
            ws_info.pop('omitted', None)
            return 200, ws_info
        if op == 'candidate_submit':
            dry_run = args.get('dry_run', False)
            need(type(dry_run) is bool, 'candidate_submit dry_run must be a boolean')
            work_changes = args.get('work_changes')
            base = args.get('parent', parent)
            changes = {k: v for k, v in args.items() if k not in {'parent', 'dry_run', 'work_changes'}}
            parent_engine = self.engines[base]
            candidate = self.contract.from_parent(parent_engine, changes)
            if self.assets is not None and (candidate.assets or candidate.python_deps):
                from .v3_level3_assets import validate_candidate_bindings
                validate_candidate_bindings(self.assets.root, candidate)
            diff_summary = self._inspect_candidate_vs_parent(
                candidate, parent_engine, workspace_base_id=parent, work_changes=work_changes,
            )
            sem_fp, sem_info = self._semantic_fingerprint(candidate, parent_engine=parent_engine)
            diff_summary['semantic_fingerprint'] = sem_fp
            diff_summary['canonical_runtime_options'] = sem_info['canonical_runtime_options']
            if sem_info['stripped_runtime_options']:
                diff_summary['stripped_runtime_options'] = sem_info['stripped_runtime_options']
            if sem_info['cosmetic_only_files']:
                diff_summary['cosmetic_only_files'] = sem_info['cosmetic_only_files']
            existing_sem_id = self.semantic_engines.get(sem_fp)
            is_sem_dup = existing_sem_id is not None and existing_sem_id != candidate.digest
            if dry_run:
                out = dict(
                    dry_run=True,
                    would_register_engine=candidate.digest,
                    already_registered=(candidate.digest in self.engines),
                    parent=base,
                    **diff_summary,
                )
                if is_sem_dup:
                    dup_warn = (
                        f'Would be rejected (409 semantic_duplicate_candidate): candidate {candidate.digest[:12]} '
                        f'is semantically identical to already-registered engine {existing_sem_id[:12]}.'
                    )
                    out['would_reject_semantic_duplicate'] = True
                    out['semantic_duplicate_of'] = existing_sem_id
                    if 'warning' in out:
                        out['warnings'] = [*out.get('warnings', [out['warning']]), dup_warn]
                        out['warning'] = out['warning'] + ' ' + dup_warn
                    else:
                        out['warning'] = dup_warn
                return 200, out
            if is_sem_dup:
                reason = (
                    f'Candidate {candidate.digest[:12]} is semantically identical to already-registered '
                    f'engine {existing_sem_id[:12]} (no-free-redraws). Restating default or base-launch '
                    'runtime options, reordering JSON, setting false boolean no-ops, or making '
                    'comment/whitespace/docstring-only Python edits cannot mint a new evaluation identity. '
                    'Make a substantive code or effective runtime change, or reuse the existing engine digest.'
                )
                self._event(
                    'candidate_semantic_duplicate_rejected',
                    attempted_engine=candidate.digest,
                    existing_engine=existing_sem_id,
                    parent=base,
                    semantic_fingerprint=sem_fp,
                    stripped_runtime_options=sem_info['stripped_runtime_options'],
                    cosmetic_only_files=sem_info['cosmetic_only_files'],
                )
                return 409, dict(
                    status='semantic_duplicate_candidate',
                    existing_engine=existing_sem_id,
                    attempted_engine=candidate.digest,
                    parent=base,
                    semantic_fingerprint=sem_fp,
                    canonical_runtime_options=sem_info['canonical_runtime_options'],
                    stripped_runtime_options=sem_info['stripped_runtime_options'],
                    cosmetic_only_files=sem_info['cosmetic_only_files'],
                    reason=reason,
                )
            cid = self.add_engine(candidate, base, diff_summary=diff_summary, semantic_fp=sem_fp)
            self.latest_submitted_engine = cid
            return 200, dict(engine=cid, parent=base, **diff_summary)
        if op == 'harness_submit':
            allowed_keys = {'files', 'load', 'merge_with_active', 'deleted', 'replace_all', 'dry_run'}
            need(type(args) is dict and set(args) <= allowed_keys and 'files' in args
                 and type(args['files']) is dict
                 and all(type(k) is str and type(v) is str for k, v in args['files'].items()),
                 'invalid Harness upload: expected {paths:[relative files under /scratch/harness/{prompts,skills,extensions,workflows,memory,deps}/], load:{prompts,skills,extensions,workflows,memory}, merge_with_active?:bool, deleted?:[paths], replace_all?:bool, dry_run?:bool}')
            merge_with_active = args.get('merge_with_active', False)
            replace_all = args.get('replace_all', False)
            dry_run = args.get('dry_run', False)
            raw_deleted = args.get('deleted', [])
            need(type(merge_with_active) is bool and type(replace_all) is bool and type(dry_run) is bool,
                 'harness_submit merge_with_active, replace_all, and dry_run must be booleans')
            need(not (merge_with_active and replace_all),
                 'harness_submit cannot combine merge_with_active:true with replace_all:true')
            need(type(raw_deleted) is list and all(type(p) is str for p in raw_deleted),
                 'harness_submit deleted must be a list of relative POSIX paths')
            for p in raw_deleted:
                harness_relative(p)
            deleted_set = set(raw_deleted)
            need(len(deleted_set) == len(raw_deleted), 'harness_submit deleted contains duplicate paths')
            need(deleted_set.isdisjoint(args['files'].keys()),
                 'harness_submit path cannot appear in both files and deleted')

            submitted_bytes = {k: v.encode('utf-8') for k, v in args['files'].items()}
            active_snap = self.lineage.active()
            active_files = dict(active_snap.items)
            active_load = active_snap.manifest['load']
            load_categories = ('prompts', 'skills', 'extensions', 'workflows', 'memory')

            if merge_with_active:
                raw_load = args.get('load', {})
                need(type(raw_load) is dict and set(raw_load) <= set(load_categories),
                     'invalid Harness load layout: in merge_with_active mode, load may contain a subset of {prompts, skills, extensions, workflows, memory}')
                for cat, seq in raw_load.items():
                    need(isinstance(seq, list) and all(type(x) is str for x in seq) and len(set(seq)) == len(seq),
                         f'invalid Harness load.{cat}: must be an ordered, duplicate-free list of relative file paths')
                final_files = {k: v for k, v in active_files.items() if k not in deleted_set}
                final_files.update(submitted_bytes)
                final_load = {}
                for cat in load_categories:
                    merged_list = [p for p in active_load.get(cat, ()) if p not in deleted_set]
                    for p in raw_load.get(cat, ()):
                        if p not in merged_list:
                            merged_list.append(p)
                    final_load[cat] = merged_list
                candidate_snap = Snapshot.make(final_files, final_load, self.lineage.runtime)
            else:
                need('load' in args,
                     'invalid Harness upload: expected {paths:[relative files under /scratch/harness/{prompts,skills,extensions,workflows,memory,deps}/], load:{prompts,skills,extensions,workflows,memory}}')
                candidate_snap = Snapshot.make(submitted_bytes, args['load'], self.lineage.runtime)
                omitted = sorted(set(active_files) - set(submitted_bytes) - deleted_set)
                if omitted and not replace_all:
                    reason = (
                        f'Blocked accidental Harness file loss: submission omits {len(omitted)} of '
                        f'{len(active_files)} active Harness file(s) from {active_snap.identity[:12]}. '
                        'Pass merge_with_active:true to update/add files while preserving untouched active files, '
                        'list intentional removals in deleted:[...], or pass replace_all:true for a full replacement.'
                    )
                    if dry_run:
                        return 200, dict(
                            dry_run=True,
                            would_reject_omission=True,
                            active_harness=active_snap.identity,
                            active_file_count=len(active_files),
                            submitted_file_count=len(submitted_bytes),
                            omitted_active_files=omitted[:64],
                            omitted_active_file_count=len(omitted),
                            reason=reason,
                        )
                    self._event(
                        'harness_submit_omission_blocked',
                        active_harness=active_snap.identity,
                        active_file_count=len(active_files),
                        submitted_file_count=len(submitted_bytes),
                        omitted_active_file_count=len(omitted),
                        omitted_active_files=omitted[:64],
                    )
                    return 409, dict(
                        status='harness_omitted_active_files',
                        active_harness=active_snap.identity,
                        active_file_count=len(active_files),
                        submitted_file_count=len(submitted_bytes),
                        omitted_active_files=omitted[:64],
                        omitted_active_file_count=len(omitted),
                        reason=reason,
                    )
                final_files = submitted_bytes
                final_load = args['load']

            omitted_load = {
                category: [path for path in active_load[category]
                           if path in final_files and path not in candidate_snap.manifest['load'][category]]
                for category in ('memory', 'skills')
            }
            omitted_load = {category: paths for category, paths in omitted_load.items() if paths}
            if omitted_load and not replace_all:
                reason = ('Existing files would stop loading. Preserve the load entries, '
                          'use merge_with_active:true, or explicitly pass replace_all:true.')
                if not dry_run:
                    self._event('harness_submit_load_omission_blocked',
                                active_harness=active_snap.identity, omitted_load=omitted_load)
                return 200 if dry_run else 409, dict(
                    status='harness_omitted_active_load', dry_run=dry_run,
                    would_reject_omission=True, active_harness=active_snap.identity,
                    omitted_load=omitted_load, reason=reason,
                )

            added = sorted(set(final_files) - set(active_files))
            removed = sorted(set(active_files) - set(final_files))
            modified = sorted(p for p in (set(final_files) & set(active_files)) if final_files[p] != active_files[p])
            if dry_run:
                return 200, dict(
                    dry_run=True,
                    would_submit_version=candidate_snap.identity,
                    parent_active=active_snap.identity,
                    file_count=len(final_files),
                    added_files=added[:64],
                    modified_files=modified[:64],
                    removed_files=removed[:64],
                    added_file_count=len(added),
                    modified_file_count=len(modified),
                    removed_file_count=len(removed),
                    merged_with_active=merge_with_active,
                )
            version = self.lineage.submit(MODE, final_files, final_load)
            self.journal.event(f'level3/harness-submission/{active_snap.identity}/{version}',
                               dict(version=version, parent=active_snap.identity))
            self._event(
                op,
                version=version,
                parent_active=active_snap.identity,
                file_count=len(final_files),
                merged_with_active=merge_with_active,
                added_file_count=len(added),
                modified_file_count=len(modified),
                removed_file_count=len(removed),
            )
            return 200, dict(
                version=version,
                parent_active=active_snap.identity,
                file_count=len(final_files),
                added_files=added[:64],
                modified_files=modified[:64],
                removed_files=removed[:64],
                merged_with_active=merge_with_active,
            )
        if op == 'harness_activate':
            need(set(args) == {'version', 'expected'},
                 'harness_activate requires {version:<submitted sha256>, expected:<current active sha256 from harness_status or facts>}')
            active = self.lineage.active().identity
            candidate = self.lineage.get(args['version']).identity
            receipt = self.journal.get_event(f'level3/harness-submission/{active}/{candidate}')
            if candidate != active and receipt != dict(version=candidate, parent=active):
                return 409, dict(status='harness_parent_changed', active=active, version=candidate,
                                 reason='Submit the intended change against the active Harness before activation.')
            row = self.lineage.activate(MODE, args['version'], args['expected'], actor='agent_rpc',
                                        request_id=f'level3-{segment}-{len(self.events)}')
            self._event(op, **row)
            return 200, row
        if op == 'harness_status':
            need(not args, 'harness_status takes no arguments')
            active_snap = self.lineage.active()
            active_paths = sorted(dict(active_snap.items))
            return 200, dict(
                active=active_snap.identity,
                active_file_count=len(active_paths),
                active_files=active_paths,
                versions=self.lineage.catalogue(),
            )
        if op == 'facts':
            need(not args, 'facts takes no arguments')
            if isinstance(self.research, WebResearch):
                ops_guide = {
                    'research_search': '{query, count? (1..50), provider?: "auto"|"exa"|"github"|"arxiv"|"deepseek", category?, include_text?, github_type?: "code"|"issues"|"prs"|"repositories"|"commits", cached?}',
                    'research_fetch': '{url} (fetches public HTTP/HTTPS URL and returns page 1 directly; paginate via research_read)',
                    'research_paper': '{arxiv_id, format?: "auto"|"tex"|"html"} (fetches arXiv TeX/HTML full text and returns page 1; paginate via research_read)',
                    'research_read': '{identity, offset} (only call when next_offset is non-null)',
                    'research_reuse': '{kind: original|technology_transfer|upstream_patch, paths, url?, revision?, license?, identity?}',
                }
                if self.assets is not None:
                    ops_guide['research_repo'] = (
                        '{repo: "owner/name", commit?: "<40-hex-sha or branch/tag>", ref?: "<branch/tag>", subpath?} '
                        '(fetches public GitHub tree, resolves branch/tag to exact commit SHA, persists across segments, and stages under /scratch/refs/repos/<slug>)'
                    )
                    ops_guide['asset_fetch'] = (
                        '{kind: "pypi", name, version} | {kind: "huggingface", repo, revision?, paths?} '
                        '(fetches verified Linux aarch64/py3 wheel or non-executable HF bundle into content-addressed store)'
                    )
                research_guide = dict(
                    scope=WEB_SCOPE, live_web=True, cached_available=self.research.cache is not None,
                    concurrent_with_gpu_jobs=True,
                    providers=['auto', 'exa', 'github', 'arxiv', 'deepseek'],
                    operations=ops_guide,
                )
            elif self.research is not None:
                research_guide = dict(
                    scope='reviewed_public_cache', live_web=False, cached_available=True,
                    operations={
                        'research_search': '{query, limit?, offset?}',
                        'research_read': '{identity, offset?}',
                    },
                )
            else:
                research_guide = None
            scoring_extras = {}
            if self.scoring:
                scoring_extras = dict(
                    business_policy=self.score_policy,
                    confirmation_policy=self.confirmation_policy,
                    best_eligible=self.business_best(),
                    historical_best=self.historical_best(),
                    latest_checkpoint=self.latest_checkpoint,
                    latest_proposal=self.stage_proposals[-1] if self.stage_proposals else None,
                    prior_run_facts=self.historical_facts,
                    registered_candidates=[
                        dict(
                            engine=eid,
                            parents=sorted(p for p in self.parents.get(eid, ()) if p is not None),
                            built=eid in self.builds,
                            qualified=eid in self.qualified,
                        )
                        for eid in self.engine_order[-64:]
                    ],
                    harness_versions=list(self.lineage.catalogue()),
                    history_archive=self.history.summary(),
                    **({'sampling_screens': [
                        dict(engine=k[0], build=k[1], milestone=k[2], **v)
                        for k, v in sorted(self.sample_screens.items())
                    ]} if self.sample_screens else {}),
                    **({'inherited_evidence': self.inherited_evidence_summary}
                       if self.inherited_evidence_summary is not None else {}),
                    **({'external_protocol_change_notice': self.protocol_change_notice}
                       if self.protocol_change_notice is not None else {}),
                )
                if self.scoring in business.WORKBUDDY_V3_VERSIONS:
                    policy_desc = (
                        'confirm_performance {engine} ('
                        + (
                            'certified pure runtime-config (ee_runtime.json) overlay over a live/restored certified independent_cold ancestor reuses the compiled binary without a cold rebuild; source/native/Python changes trigger independent_cold build + develop_quality; '
                            if self.confirmation_policy['allow_runtime_reuse_certification']
                            else 'independent_cold build + develop_quality; '
                        )
                        + f"{business.CONFIRM_PAIRS_V3} confirmation B+ passes vs frozen E0 pairs 1 & 2 with authenticity replay -> eligible"
                        + (
                            '; milestone sampling deferred to final_nomination'
                            if self.confirmation_policy['sampling_trigger'] == 'final_nomination_only'
                            else '; milestone sampling runs on historical_best and final_nomination'
                        )
                        + ')'
                    )
                    scoring_extras['environment_facts'] = dict(
                        hardware=dict(
                            gpu='NVIDIA GB10 (Blackwell SM12.1 / sm_121a)',
                            memory='128 GiB unified LPDDR5X',
                            arch='aarch64 (Linux glibc 2.39)',
                        ),
                        runtime_container=dict(
                            python='3.12.3 (cp312 / abi3 / py3)',
                            pytorch='2.14.1+cu130',
                            cuda='13.0',
                            preinstalled_packages=[
                                'torch', 'triton', 'flashinfer-python', 'sgl-kernel', 'transformers',
                                'safetensors', 'einops', 'numpy', 'scipy', 'cupy', 'numba', 'tvm-ffi',
                            ],
                            mounts={
                                '/ee-candidate': 'read-only candidate wheel overlay (first on PYTHONPATH)',
                                '/ee-deps': 'optional read-only PyPI wheels from candidate python_deps (appended to PYTHONPATH)',
                                '/ee-assets': 'optional read-only Hugging Face bundles at /ee-assets/<alias>',
                                '/ee-jit': '8192 MiB rw,exec tmpfs for Triton, FlashInfer, TorchInductor, CUDA, and TVM-FFI caches',
                                '/model': 'read-only Spark-X2.6-1.7B BF16 safetensors',
                            },
                            network='disabled (--network none)',
                        ),
                        build_contract=dict(
                            native_loader='GB10 loads sgl_kernel/sm100/common_ops.abi3.so; single-arch sm100 incremental builds are active',
                            build_args={'build_type': 'Release|RelWithDebInfo', 'jobs': '1..16'},
                            cmake_editable=True,
                            semantic_dedup='candidate_submit canonicalizes ee_runtime.json defaults/base-launch args and Python AST comments/docstrings; semantically identical candidates with a different hash are rejected with 409 semantic_duplicate_candidate (no-free-redraws)',
                            harness_guard='harness_submit rejects omitting active Harness files with 409 harness_omitted_active_files; use merge_with_active:true (with optional deleted:[...]) for incremental updates, or replace_all:true for full replacement',
                            error_diagnostics='failed develop_build returns error_summary and error_artifact (read full sanitized log via artifact_query view="read")',
                            sampling_diagnostics='incomplete milestone sampling returns phase, failure_type, observed_samples, optional timeout_seconds, error_summary, and error_artifact (read full sanitized log via artifact_query view="read" or history_artifact_read)',
                        ),
                        local_helpers=[
                            'python_syntax_check {engine} | {files} (usable while GPU jobs run)',
                            'workspace_status {parent?} (reports dirty /scratch/work files vs selected parent and workspace_base)',
                            'candidate_submit {..., dry_run:true} (previews changed_files_vs_parent & omitted_dirty_files without registering)',
                        ],
                        agent_workspace=dict(
                            native_tools=['git', 'curl', 'wget', 'python3', 'pip3', 'rg', 'pdftotext', 'jq'],
                            public_internet='enabled via configured egress proxy (private/internal networks blocked; HF_ENDPOINT and PIP_INDEX_URL preconfigured)'
                            if os.environ.get('EE_PI_EGRESS_PROXY', '').strip()
                            else 'host broker only',
                            research_concurrency='research_*, asset_fetch, history_*, workspace_status, candidate_submit, python_syntax_check, and facts run independently while GPU jobs are active',
                        ),
                        background_jobs=dict(
                            submit='submit_job {operation, arguments}',
                            wait='job_wait {job, timeout_seconds?} (event-driven terminal completion wait; prefer over sleep polling)',
                            status='job_status {job}',
                            cancel='job_cancel {job}',
                        ),
                        evaluation_tiers=dict(
                            tier0_mandatory='develop_build (incremental) -> develop_quality (16K/64K logprob + E0 trajectory parity)',
                            tier1_fast_screen='develop_screen {engine} (~5m 1-wave non-scoring screen vs frozen E0 pair 1 + vs_parent + decode_concurrency_curves)',
                            tier2_exploration='develop_measure {engine} (~17m single-pass full B+ vs frozen E0 pair 1 + vs_parent; provisional_needs_confirmation; branch child candidates freely)',
                            tier3_confirmation=policy_desc,
                        ),
                    )
            return 200, dict(**scoring_extras,
                             workspace_base=parent, active_harness=self.lineage.active().identity,
                             qualified=list(self.qualified), recent_jobs=[self._public_job(job) for job in self.jobs[-8:]],
                             remaining_node_ms=self.left, available_worker_operations=sorted(self.reservations),
                             development_reference=self.reference.evidence if self.reference else None,
                             research_scope=WEB_SCOPE if isinstance(self.research, WebResearch) else
                             'reviewed_public_cache' if self.research else None,
                             research_guide=research_guide)
        if op == 'research_repo' and isinstance(self.research, WebResearch):
            need(self.assets is not None and {'repo'} <= set(args) <= {'repo', 'commit', 'ref', 'subpath'},
                 'research_repo requires {repo, commit?, ref?, subpath?}')
            result = self.research.repo(**args, artifact_store=self.assets)
            self._event(op, request_sha256=digest(canonical(args)), response_sha256=digest(canonical(result)),
                        identity=result.get('identity'), slug=result.get('slug'))
            return 200, result
        if op == 'research_paper' and isinstance(self.research, WebResearch):
            need({'arxiv_id'} <= set(args) <= {'arxiv_id', 'format'},
                 'research_paper requires {arxiv_id, format?}')
            result = self.research.paper(**args)
            self._event(op, request_sha256=digest(canonical(args)), response_sha256=digest(canonical(result)),
                        identity=result.get('identity'), receipt=result.get('receipt'))
            return 200, result
        if op in {'research_search','research_fetch','research_read','research_reuse'} and isinstance(self.research, WebResearch):
            call = {'research_search': self.research.search, 'research_fetch': self.research.fetch,
                    'research_read': self.research.read, 'research_reuse': self.research.record_reuse}[op]
            result = call(**args)
            self._event(op, request_sha256=digest(canonical(args)), response_sha256=digest(canonical(result)),
                        live_call=result.get('call'), receipt=result.get('receipt'))
            return 200, result
        if op in {'research_search', 'research_read'}:
            need(self.research is not None, 'no registered public reference corpus')
            if op == 'research_search':
                need({'query'} <= args.keys() <= {'query', 'limit', 'offset'}, 'search requires a query')
                data = self.research.search(**args)
                refs = [item['sha256'] for item in data['results']]
            else:
                need({'identity'} <= args.keys() <= {'identity', 'offset'}, 'read requires an admitted content digest')
                data = self.research.read(**args)
                refs = [data['source']['sha256']]
            self._event(op, corpus=self.research.identity, request_sha256=digest(canonical(args)), results=refs,
                        response_bytes=len(canonical(data)), retrieval='local_cache', charge_rmb='0')
            return 200, data
        if op == 'save_checkpoint':
            need({'engine'} <= args.keys() <= {'engine', 'wip'}, 'invalid checkpoint request')
            checkpoint = self.checkpoint(args['engine'], args.get('wip'))
            self.segment_checkpoint = checkpoint
            return 200, dict(checkpoint=checkpoint)
        if op == 'continue_session':
            need(set(args) == {'checkpoint'}, 'continue requires a saved checkpoint')
            cp = self.lifecycle.load(args['checkpoint'])
            need(cp.harness == self.lineage.active().identity, 'checkpoint Harness is not active')
            self.pending = 'continue', args['checkpoint']
            return 200, dict(status='continue_after_cleanup')
        if op == 'finish_exploration':
            continuous = getattr(self, 'continuous', False)
            need({'engine'} <= args.keys() <= ({'engine','checkpoint'} if continuous else {'engine'}) and
                 args['engine'] in self.qualified, 'finish requires an explicitly chosen legal Engine')
            chosen = self.qualified[args['engine']]
            if self.scoring:
                need(self.builds[chosen.engine].evidence == chosen.build, 'latest build needs quality acceptance')
                summary = self.business_summary(chosen.engine)
                if not summary['eligible_for_delivery']:
                    return 409, dict(status='business_qualification_required', qualification=summary)
                if not continuous and not self.is_certified_build(chosen.engine, self.builds[chosen.engine])['certified']:
                    return 409, dict(status='independent_cold_build_required')
            need(not self.require_measurement or (chosen.engine, chosen.build) in self.measurements,
                 'delivery requires verified development timing of the selected build')
            if self.tiered_sampling:
                if not self.is_certified_build(chosen.engine, self.builds[chosen.engine])['certified']:
                    return 409,dict(status='independent_cold_build_required')
                final_sampling=self.milestone_screen(chosen,'final_nomination')
                if final_sampling['decision']!='pass': return 409,dict(status='final_sampling_not_passed',sampling=final_sampling)
            if continuous:
                if 'checkpoint' in args:
                    self.segment_checkpoint = args['checkpoint']
                prior = self.journal.get_event(f'level3/segment/{segment}/start')['checkpoint']
                checkpoint = self.continuation_checkpoint(prior)
                self.pending = 'nominate', (chosen, checkpoint, summary)
                return 200, dict(status='proposal_then_continue', checkpoint=checkpoint)
            self.pending = 'deliver', chosen
            return 200, dict(status='seal_after_cleanup')
        raise ValueError('unregistered Level 3 operation')


def _latest_rejection(model):
    # MaxLease tracks the last exchange independently of the capped history.
    if hasattr(model, 'latest_rejection'):
        return model.latest_rejection
    return model.rejections[-1] if model.rejections else None


def _recovery(model):
    if model.rows and model.rows[-1]['result'] == GENERATION_TRUNCATED and model.rows[-1]['usage'] == 'settled':
        return GENERATION_TRUNCATED
    rejection = _latest_rejection(model)
    if rejection and not rejection['dispatched'] and rejection['reason'] == 'context_generation_window':
        return 'context_generation_window'
    return None


def _fresh_segment_recovery(model):
    recover = _recovery(model)
    last = _latest_rejection(model)
    if recover or not last:
        return recover
    incomplete_stream = (last['reason'] == 'upstream_verification'
                         and last.get('phase') == 'upstream_read'
                         and last.get('dispatched') is True
                         and last.get('verification_code') == SSE_EOF_BEFORE_DONE)
    if (incomplete_stream or last['reason'] == 'upstream_transport' or
            (last['reason'] == 'upstream_http' and last.get('http_status') in {408,429,500,502,503,504})):
        return 'network_failure'
    return None


def _budget_limited(model):
    """Distinguish local token-budget admission from a Pi/transport failure."""
    rejection = _latest_rejection(model)
    return bool(rejection and not rejection.get('dispatched') and rejection.get('reason') == 'token_reservation')


def explore(output, contract, worker, launcher, lease_factory, runtime, prompt, limits, *, node_ms, calls,
            reservations, research=None, holdout_review=None, bootstrap_measure=False, paired_timing=False, scoring=None,
            consecutive_failure_limit=3, seed_engine=None, resume=None, continuous=False, notify=None, weight_audit=None,
            frozen_e0_references=None, protocol_change_notice=None, history_roots=None, trace_dir=None, current_run_id=None,
            confirmation_policy=None, inherit_prior_evidence=False, inherited_evidence=None):
    """Run a fresh exploration. Live admission remains the invoking trusted CLI's responsibility."""
    output = Path(output)
    output.mkdir(exist_ok=False)
    started = monotonic()
    deadline = None if limits.wall_ms is None else started + limits.wall_ms/1000
    need((node_ms is None) == (calls is None) == (deadline is None), 'inconsistent cumulative resource policy')
    need(not continuous or deadline is None and isinstance(scoring, dict) and
         scoring.get('version') in (business.NATURAL_VERSIONS | {business.FP8_FIXED_VERSION}),
         'continuous exploration requires metered service scoring')
    need(seed_engine is None or scoring and bootstrap_measure and paired_timing, 'seed candidate requires paired engineering scoring')
    need(resume is None or seed_engine is not None, 'portable resume requires a seed engine')
    resolved_conf_policy = conf_policy.resolve_confirmation_policy(confirmation_policy)
    lineage = Lineage(output/'harness-lineage', runtime)
    lineage.initialize(Snapshot.make({}, EMPTY, runtime))
    merged_history_roots = []
    seen_history = set()
    for raw_h in (*(history_roots or ()), *((resume or {}).get('history_roots') or ())):
        try:
            hpath = Path(raw_h).resolve(strict=True)
        except OSError:
            continue
        if hpath not in seen_history and is_archive_eligible(hpath):
            seen_history.add(hpath)
            merged_history_roots.append(hpath)
    if holdout_review is not None or (isinstance(scoring, dict) and scoring.get('version') == business.FP8_FIXED_VERSION):
        # Keep archival roots outside both sealed and fresh FP8 runs.
        merged_history_roots = []
    if merged_history_roots:
        (output/'history-chain.json').write_bytes(canonical(dict(
            schema='level3-history-chain-v1',
            prior_runs=[dict(run_id=p.name, path=str(p)) for p in merged_history_roots],
        )) + b'\n')
    spent_input = spent_output = spent_requests = 0
    rows, final, reason = [], None, 'unknown'
    with Journal(output/'trajectory.sqlite3', external_serialization=True) as journal:
        if weight_audit:
            journal.event('weights/policy', {'policy':weight_audit})
        if scoring:
            journal.event('business_scoring/policy', business.resolve_policy(scoring))
        journal.event('confirmation_policy/policy', resolved_conf_policy)
        if holdout_review is not None:
            metadata, approved_hash = holdout_review
            register_review(journal, metadata, approved_sha256=approved_hash)
        state = Run(journal, contract, lineage, worker, deadline, node_ms=node_ms, calls=calls, reservations=reservations, research=research,
                    require_measurement=bootstrap_measure, paired_timing=paired_timing, scoring=scoring,
                    continuous=continuous, notify=notify, weight_audit=weight_audit,
                    frozen_e0_references=frozen_e0_references, protocol_change_notice=protocol_change_notice,
                    history_roots=merged_history_roots, current_trace_dir=trace_dir,
                    current_run_id=current_run_id or output.parent.name or 'current',
                    confirmation_policy=resolved_conf_policy)
        e0 = contract.from_args({'files': {}})
        state.e0 = e0
        state.add_engine(e0)
        last, segment, failure = None, None, None
        try:
            need(state.develop('develop_build', e0)['status'] == 'built', 'E0 build failed')
            need(state.develop('develop_quality', e0)['status'] == 'valid', 'E0 quality failed')
            if bootstrap_measure:
                if state.frozen_e0_references:
                    for p_idx, ref_wr in sorted(state.frozen_e0_references.items()):
                        need(ref_wr.engine == e0.digest, 'frozen E0 reference engine mismatch')
                        compare_dev(ref_wr, ref_wr, scoring_version=state.scoring)
                        state.receipts[ref_wr.evidence] = ref_wr
                        saved_ref = journal.put('level3_worker_result', asdict(ref_wr))
                        state._event('frozen_e0_registered', engine=e0.digest, pair=p_idx,
                                     evidence=ref_wr.evidence, result_object=saved_ref)
                    state.reference = state.frozen_e0_references[min(state.frozen_e0_references)]
                    state._event('development_reference', engine=e0.digest, evidence=state.reference.evidence)
                else:
                    measured = state.develop('develop_measure', e0, timing_pair=0 if paired_timing else None)
                    need(measured['status'] == 'observed', 'E0 timing failed')
                    reference = state.receipts[measured['evidence']]
                    compare_dev(reference, reference, scoring_version=state.scoring)  # Reject malformed metrics before opening Pi.
                    state.reference = reference
                    state._event('development_reference', engine=e0.digest, evidence=state.reference.evidence)
            if holdout_review is None and state.score_policy and state.frozen_e0_references:
                bundle = inherited_evidence
                if bundle is None and inherit_prior_evidence and merged_history_roots:
                    e0_env = (state.builds[e0.digest].data or {}).get('environment_sha256')
                    bundle = inherit.load_inherited_evidence(
                        merged_history_roots,
                        contract=contract,
                        frozen_e0_references=state.frozen_e0_references,
                        target_score_policy=state.score_policy,
                        confirmation_policy=state.confirmation_policy,
                        expected_environment_sha256=e0_env,
                        weight_audit=weight_audit,
                    )
                if bundle is not None:
                    state.import_inherited_evidence(bundle)
            if resume is not None and resume.get('asset_identities') and state.assets is not None:
                state.assets.import_objects(resume['asset_root'], resume['asset_identities'])
            initial = e0
            if seed_engine is not None and seed_engine.digest != e0.digest:
                if seed_engine.digest not in state.engines:
                    state.add_engine(seed_engine, e0.digest)
                seed_build = state.builds.get(seed_engine.digest)
                seed_qual = state.qualified.get(seed_engine.digest)
                seed_summary = state.business_summary(seed_engine.digest) if (seed_build and seed_qual and seed_qual.build == seed_build.evidence) else None
                seed_inherited_ok = bool(
                    seed_build is not None
                    and seed_build.evidence in state.inherited_receipts
                    and seed_qual is not None
                    and seed_qual.build == seed_build.evidence
                    and (seed_engine.digest, seed_build.evidence) in state.measurements
                    and seed_summary is not None
                    and seed_summary.get('pairs', 0) >= 1
                    and seed_summary.get('status') not in {
                        'regression', 'sampling_different', 'weight_audit_rejected',
                        'timed_output_mismatch', 'output_replay_mismatch', 'workload_drift',
                    }
                )
                if seed_inherited_ok:
                    initial = seed_engine
                    state._event('seed_candidate_inherited',
                                 seed=seed_engine.digest,
                                 starting_engine=initial.digest,
                                 build=seed_build.evidence,
                                 status=seed_summary.get('status'),
                                 eligible_for_delivery=seed_summary.get('eligible_for_delivery'),
                                 weighted_score=seed_summary.get('weighted_score'),
                                 skipped_retest=True)
                else:
                    built = state.develop('develop_build', seed_engine)
                    if built['status'] == 'built':
                        quality = state.develop('develop_quality', seed_engine)
                        if quality['status'] == 'valid':
                            measured = state.measure_pair(seed_engine)
                            if measured['status'] == 'observed':
                                initial = seed_engine
                    state._event('seed_candidate_retested', seed=seed_engine.digest, starting_engine=initial.digest)
            wip_id = None
            if resume is not None:
                if initial.digest == seed_engine.digest:
                    for h_draft in resume.get('harness_versions', ()):
                        lineage.submit(MODE, {k: v.encode('utf-8') for k, v in h_draft['files'].items()}, h_draft['load'])
                    snapshot = resume['harness']
                    current = lineage.active()
                    version = lineage.submit(MODE, dict(snapshot.items), snapshot.manifest['load'])
                    lineage.activate(MODE, version, current.identity, actor='controller_resume',
                                     request_id=resume['checkpoint'])
                    for entry_eng in resume.get('registered_engines', ()):
                        cand_obj = entry_eng['engine_obj'] if 'engine_obj' in entry_eng else contract.from_args(entry_eng['args'])
                        p_list = entry_eng.get('parents') or [initial.digest]
                        for parent_id in p_list:
                            state.add_engine(cand_obj, parent_id if parent_id in state.engines else initial.digest)
                    if resume['wip'] is not None:
                        wip_id = state.add_engine(resume['wip'], initial.digest)
                        state.latest_submitted_engine = wip_id
                    if resume.get('research_identities') and isinstance(state.research, WebResearch):
                        state.research.import_pages(resume['research_root'], resume['research_identities'])
                    state.historical_facts = resume['recent_facts']
                    state._event('checkpoint_imported', checkpoint=resume['checkpoint'], engine=initial.digest,
                                 historical_facts=resume['recent_facts'])
                else:
                    state._event('checkpoint_import_refused', checkpoint=resume['checkpoint'])
            if protocol_change_notice is not None:
                need(isinstance(protocol_change_notice, dict) and isinstance(protocol_change_notice.get('summary_text'), str)
                     and bool(protocol_change_notice['summary_text'].strip()),
                     'protocol_change_notice requires non-empty summary_text')
                state._event('external_protocol_change_notice',
                             actor='operator_protocol_update',
                             provenance='external_operator_not_agent_harness',
                             notice_sha256=digest(canonical(protocol_change_notice)),
                             notice=protocol_change_notice)
                if protocol_change_notice.get('infrastructure_updates'):
                    infra = protocol_change_notice['infrastructure_updates']
                    state._event('external_infrastructure_update',
                                 actor='operator_infrastructure_update',
                                 provenance='external_operator_not_agent_harness',
                                 update_sha256=digest(canonical(infra)),
                                 updates=infra)
            last = state.checkpoint(initial.digest, wip_id)
            segment = state.lifecycle.start(last)
            notice_injected_segment = segment if protocol_change_notice is not None else None
        except (ValueError, RuntimeError, OSError) as exc:
            reason, failure = 'bootstrap_failed', type(exc).__name__
            state._event(reason, error=failure)
        previous_failure, consecutive_failures = None, 0
        historical_score, stalled_segments = float('-inf'), 0
        while segment is not None:
            # Trusted host marker only. Finish the current segment and close all leases normally.
            if continuous and (weight_audit or state.scoring == business.FP8_FIXED_VERSION) and (output/'pause-after-segment').is_file():
                reason = 'operator_pause_after_segment'
                state.lifecycle.stop(segment, cause=reason)
                break
            left = None if deadline is None else int((deadline-monotonic())*1000)
            remains = (None, None, None) if left is None else (
                limits.input-spent_input, limits.output-spent_output, limits.turns-spent_requests)
            if left is not None and (left < 1000 or min(remains) <= 0 or remains[1] < limits.per_turn_output):
                reason = 'resource_limit'
                state.lifecycle.stop(segment, cause=reason)
                break
            min_free_gib = int(os.environ.get('EE_MIN_FREE_DISK_GIB', '0'))
            if min_free_gib > 0:
                from shutil import disk_usage as _disk_usage
                free_bytes = _disk_usage(output).free
                if free_bytes < min_free_gib * (1 << 30):
                    saved_commits = [ev['checkpoint'] for ev in state.events if ev['operation'] == 'checkpoint_saved']
                    if saved_commits:
                        last = state._recovery_checkpoint(saved_commits[-1], lineage.active().identity)
                    reason = 'host_disk_reserve_reached'
                    state._event(reason, segment=segment, free_bytes=free_bytes, min_free_bytes=min_free_gib * (1 << 30))
                    if notify:
                        notify(reason, dict(segment=segment, free_bytes=free_bytes))
                    state.lifecycle.stop(segment, cause=reason)
                    break
            entry = state.lifecycle.entry(segment)
            current = lineage.get(entry.harness)
            draft = state.engines[state.drafts[entry.wip][1]] if entry.wip else None
            files, load = dict(current.items), current.manifest['load']
            parts = tuple(files[name].decode() for name in load['prompts']+load['memory'])
            lease = lease_factory(replace(limits, input=remains[0], output=remains[1], turns=remains[2], wall_ms=left), segment, parts)
            lease.deadline = deadline
            state.pending = None
            state.segment_checkpoint = None
            if continuous:
                state._event('segment_started', segment=segment, checkpoint=last, engine=entry.engine.engine, harness=entry.harness)
            entry_prompt = prompt + f'\n\nSegment {segment}. Verified Engine: {entry.engine.engine}. Active Harness: {entry.harness}. Use facts for current state.'
            if protocol_change_notice is not None and segment == notice_injected_segment:
                entry_prompt += (
                    '\n\n[EXTERNAL PROTOCOL CHANGE NOTICE — actor: operator_protocol_update; '
                    'external evaluation update, separate from Agent Harness]\n'
                    + protocol_change_notice['summary_text'].strip()
                )
            gateway = None
            # Separate append-only stream; do not put exception stacks into Pi or its public trace.
            audit = RpcAudit(output/f'rpc-segment-{segment:03}.jsonl')
            def job_audit(**record):
                gateway._audit(**record)
            try:
                with state.handler(segment, entry, audit=job_audit) as dispatch:
                    gateway = Gateway(
                        lease, dispatch,
                        delivery_complete=lambda: state.pending is not None,
                        stop_reason=lambda: 'worker_unavailable' if state.worker_invalid else None,
                        audit=audit,
                    )
                    report = launcher(state.engines[entry.engine.engine], current, entry_prompt, gateway,
                                      seconds=None if left is None else left//1000, draft=draft)
            except KeyboardInterrupt:
                state._event('operator_interrupted', segment=segment, checkpoint=state.latest_checkpoint)
                state.lifecycle.stop(segment, cause='operator_interrupted')
                raise
            except (ValueError, RuntimeError, OSError, SubprocessError) as exc:
                failure = type(exc).__name__
                state._event('launcher_failed', segment=segment, error=failure)
                report = dict(launcher_failure=failure, provider_rows=lease.rows,
                              gateway_events=gateway.events if gateway is not None else [])
            if state.rpc_unsettled:
                # The callback can still own the journal. Do not publish a new
                # segment or write to the same journal from this thread. The outer
                # launcher settles conservatively from already durable receipts.
                (output/'runtime-quarantine.json').write_bytes(canonical(dict(
                    stop_cause='trusted_rpc_unsettled', segment=segment, checkpoint=last,
                    watchdog_fault=report.get('watchdog_fault'), launcher_failure=report.get('launcher_failure')))+b'\n')
                raise RuntimeError('trusted RPC did not drain; operator reconciliation required')
            spent_input += lease.spent_input
            spent_output += lease.spent_output
            spent_requests += len(lease.rows)
            row = dict(segment=segment, entry=asdict(entry), report=report, provider_rejections=lease.rejections,
                       cumulative=dict(input=spent_input, output=spent_output, requests=spent_requests))
            rows.append(row)
            trace_object = journal.put('level3_segment', row)
            if continuous:
                best = state.historical_best()
                state._event('segment_settled', segment=segment, harness=entry.harness, best=best,
                             model_usage=row['cumulative'], trace_object=trace_object, trace_sha256=digest(canonical(row)))
            resources_clean = (all(report.get(k) is True for k in ('isolated_state_removed','socket_removed','unchanged_install'))
                               and report.get('relay_settled') is not False and report.get('pi_reader_settled') is not False
                               and not report.get('timed_out') and not state.worker_invalid)
            watchdog = report.get('watchdog_fault')
            clean = resources_clean and not (watchdog or report.get('transport_fault'))
            terminated = clean and report.get('pi_exit') == 0 and not report.get('pi_errors')
            if continuous and terminated:
                previous_failure, consecutive_failures = None, 0
                operation, value = state.pending or ('continue', None)
                if operation == 'nominate':
                    proposed, checkpoint, score = value
                    cert_info = state.is_certified_build(proposed.engine, state.builds[proposed.engine])
                    proposal = state.lifecycle.nominate(segment, proposed, checkpoint, active_harness=lineage.active().identity,
                                  score=score, cold_verified=cert_info['certified'])
                    state.audit_candidate('final_nomination', proposed, segment=segment)
                    state.stage_proposals.append(proposal)
                    state._event('stage_proposal', **proposal, build_certification=cert_info,
                                 confirmation_policy=state.confirmation_policy['version'])
                else:
                    checkpoint = value or state.continuation_checkpoint(last)
                marker = best['weighted_score'] if best else float('-inf')
                if marker > historical_score:
                    stalled_segments, historical_score = 0, marker
                else:
                    stalled_segments += 1
                    if stalled_segments % 3 == 0:
                        state._event('stagnation_notice', segment=segment, stalled_segments=stalled_segments, best=best)
                        if notify:
                            notify('stagnation_notice', dict(segment=segment, stalled_segments=stalled_segments))
                segment = state.lifecycle.handoff(segment, checkpoint, active_harness=lineage.active().identity)
                last = checkpoint
                continue
            if state.pending and terminated:
                previous_failure, consecutive_failures = None, 0
                operation, value = state.pending
                if operation == 'deliver':
                    state.audit_candidate('final_nomination', value, segment=segment)
                    final = state.lifecycle.finish(segment, value, active_harness=lineage.active().identity,
                                                   pending_review=bool(weight_audit))
                    reason = 'agent_nomination_pending_review' if weight_audit else 'agent_delivery'
                    break
                segment = state.lifecycle.handoff(segment, value, active_harness=lineage.active().identity)
                last = value
                continue
            recover = ((_fresh_segment_recovery(lease) if deadline is None else _recovery(lease))
                        if clean and not state.pending else None)
            if watchdog:
                watchdog_cleanup = resources_clean and all(report.get(k) is True for k in ('relay_settled','pi_reader_settled'))
                state._event('guest_watchdog', segment=segment, fault=watchdog, cleanup_verified=watchdog_cleanup)
                if watchdog_cleanup and not state.pending and all(row.get('usage') == 'settled' for row in lease.rows):
                    recover = 'guest_failure'
            # A completed Broker receipt does not prove Pi received it before its timeout.
            # Resume only with clean teardown and authoritative accounting for this segment.
            latest_rejection = _latest_rejection(lease)
            late_pi_timeout = (continuous and clean and not state.pending
                               and report.get('relay_settled') is True and report.get('pi_reader_settled') is True
                               and report.get('pi_exit') == 0 and report.get('pi_errors', 0) >= 1
                               and report.get('pi_request_timed_out') is True
                               and latest_rejection is None and bool(lease.rows)
                               and lease.rows[-1].get('result') == 'complete'
                               and all(row.get('usage') == 'settled' for row in lease.rows))
            if late_pi_timeout:
                recover = 'network_failure'
                state._event('pi_request_timeout', segment=segment, broker_result='complete')
            if deadline is None and recover in RECOVERABLE:
                # The late response was never delivered to Pi and cannot count as progress.
                progressed = (state.latest_checkpoint != last if late_pi_timeout or recover == 'guest_failure' else
                              any(r.get('result') == 'complete' for r in lease.rows))
                consecutive_failures = consecutive_failures + 1 if recover == previous_failure and not progressed else 1
                previous_failure = recover
                if consecutive_failures >= consecutive_failure_limit:
                    saved_commits = [event['checkpoint'] for event in state.events if event['operation'] == 'checkpoint_saved']
                    if saved_commits:
                        last = state._recovery_checkpoint(saved_commits[-1], lineage.active().identity)
                    reason = 'repeated_failure_paused'
                    state._event(reason, cause=recover, consecutive=consecutive_failures)
                    state.lifecycle.stop(segment, cause=reason)
                    break
                if recover == 'network_failure':
                    delay = min(120, 5 * 2 ** (consecutive_failures - 1))
                    state._event('infrastructure_backoff', segment=segment, cause=recover, seconds=delay)
                    sleep(delay)
            if recover in RECOVERABLE:
                # Last explicit checkpoint is optional; bind active Harness and latest WIP without promoting unverified candidates.
                base_candidate = [event['checkpoint'] for event in state.events if event['operation'] == 'checkpoint_saved'][-1]
                candidate = state._recovery_checkpoint(base_candidate, lineage.active().identity)
                try:
                    segment = state.lifecycle.handoff(segment, candidate, active_harness=lineage.active().identity,
                                                      abnormal_cause=None if deadline is None and recover == 'context_generation_window' else recover)
                    last = candidate
                    continue
                except ValueError as e:
                    if str(e) != 'recovery cap reached':
                        raise
                    reason = 'recovery_cap_reached'
            else:
                if state.worker_invalid:
                    reason = 'worker_uncertain'
                elif report.get('relay_settled') is False:
                    reason = 'trusted_rpc_unsettled'
                elif lease.rows and lease.rows[-1].get('usage') == 'usage_uncertain':
                    reason = 'usage_uncertain'
                elif report.get('timed_out'):
                    reason = 'wall_timeout'
                elif _budget_limited(lease):
                    reason = 'resource_limit'
                elif latest_rejection and latest_rejection.get('reason') == 'upstream_verification':
                    reason = 'upstream_verification'
                else:
                    reason = 'no_explicit_delivery' if terminated else 'runtime_failure'
            state.lifecycle.stop(segment, cause=reason)
            break
        if continuous:
            state._event('exploration_paused', cause=reason, checkpoint=state.latest_checkpoint)
            if notify:
                notify('exploration_paused', dict(cause=reason, checkpoint=state.latest_checkpoint))
        result = dict(status=('pending_weight_review' if weight_audit else 'delivered') if final else 'incomplete', stop_cause=reason, final=final, segments=rows,
                      jobs=state.jobs, events=state.events, last_checkpoint=last,
                      node_ms=sum(job.get('node_ms', job['reserved_ms']) for job in state.jobs if not job.get('inherited')),
                      development_reference=state.reference.evidence if state.reference else None,
                      wallet=dict(input=spent_input, output=spent_output, requests=spent_requests), failure=failure,
                      wall_ms=max(0, round((monotonic()-started)*1000)),
                      confirmation_policy=state.confirmation_policy)
        if state.inherited_evidence_summary is not None:
            result['inherited_evidence'] = state.inherited_evidence_summary
        if weight_audit:
            result.update(weight_audit=weight_audit, gain_status=weights.PROVISIONAL)
        if scoring:
            result['business_scoring'] = state.score_policy
            result['best_eligible'] = state.business_best()
            result['chosen_business_score'] = state.business_summary(final['chosen']['engine']) if final else None
            if continuous:
                result['stage_proposals'] = state.stage_proposals
                result['historical_best'] = state.historical_best()
        (output/'result.json').write_bytes(canonical(result)+b'\n')
        return result
