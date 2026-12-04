"""Allowlisted projection of trusted controller receipts for RSI Observatory."""
from contextlib import closing
from datetime import datetime
from hashlib import sha256
import json
from math import exp, isclose, isfinite, log, sqrt
from pathlib import Path
import re
import sqlite3
from statistics import mean, stdev

from .schema import canonical, digest as object_digest
from .v3_level3_scoring import (
    CHUNK_P95_CEILING_MS, CHUNK_P95_RELAXED_FLOOR, CONFIRM_PAIRS_V3, GUARDRAIL_KEYS, GUARDRAIL_KEYS_V3,
    MIN_PAIRS, P95_ITL_RELAXED_FLOOR, PRECISION_TARGET, T95_DF5, WORKBUDDY_MULTI_VERSIONS,
    WORKBUDDY_V2_PRIMARY_SCENES, WORKBUDDY_V2_VERSION, WORKBUDDY_V3_VERSION, WORKBUDDY_V3_VERSIONS,
    guardrails_for, weighted_score, weights_for,
)

ALL_GUARDRAIL_KEYS = tuple(dict.fromkeys((*GUARDRAIL_KEYS, *GUARDRAIL_KEYS_V3)))
SCENES = ('W1', 'W2', 'W3', 'W4')
ALL_SCENES = ('W1', 'W2', 'W3', 'W4', 'W5')
ALL_RATIO_KEYS = ('W1', 'W2', 'W3', 'W4', 'W4_hot', 'W4_cold', 'W5')
METRICS = (
    'output_toks_per_s', 'tpot_ms', 'ttft_ms', 'e2e_ms', 'dev_score',
    'share_ge_40_tps', 'share_ge_50_tps', 'p95_itl_ms', 'chunk_p95_ms', 'chunk_p99_ms',
    'first_chunk_tokens_max', 'unfinished_count',
    'cached_tokens_min', 'cached_tokens_mean',
    'w4_hot_decode_tps', 'w4_cold_ttft_ms', 'w4_cold_e2e_ms', 'w4_cold_normalized_e2e_ms',
    'w4_cold_tpot_ms', 'hot_cached_tokens_min',
    'active_decode_mean', 'full_batch_per_lane_tps', 'tail_batch_per_lane_tps',
    'truncation_rate', 'output_tokens_median',
)
G64K_METRICS = (
    'ttft_ms', 'decode_tokens_per_s', 'tpot_ms', 'e2e_ms', 'unfinished_count', 'cached_tokens_min',
    'active_decode_mean', 'full_batch_per_lane_tps', 'truncation_rate', 'output_tokens_median',
)
WORKER_OPS = frozenset('develop_build develop_quality develop_measure develop_profile develop_diagnostic'.split())
STATUSES = frozenset('''built valid observed violation insufficient_evidence build_failed
    cleanup_uncertain timeout timed_out uncertain completed_non_scoring incomplete_non_scoring
    output_replay_mismatch timed_output_mismatch workload_drift insufficient_budget
    delivered incomplete stopped paused failed_or_interrupted operator_interrupted
    sampled non_scoring pending pending_review provisional_pending_weight_review
    candidate_server_reported_not_verified not_run pass fail active settled reserved
    confirmed rejected succeeded cancelled admitted ready registered imported started
    complete tool_calls stop length content_filter generation_truncated upstream_transport
    upstream_http_error upstream_verification usage_uncertain input_reservation_rejected request_rejected
    worker_transport agent_delivery runtime_failure process_exit launcher_failed
    exhausted consecutive_failures lease_overrun wall_clock resource_exhausted
    repeated_failure_paused infrastructure_repair worker_fault operator_pause operator_pause_after_segment unplanned_outage
    context_generation_window network_failure guest_failure worker_failure worker_uncertain
    eligible regression inconclusive needs_repeats needs_balanced_order reference nominated
    provisional_needs_confirmation provisional_needs_cold_confirmation needs_authenticity_replay'''.split())
FAILURES = STATUSES & frozenset('''violation insufficient_evidence build_failed cleanup_uncertain
    timeout timed_out uncertain output_replay_mismatch timed_output_mismatch workload_drift
    incomplete_non_scoring insufficient_budget generation_truncated length upstream_transport
    upstream_http_error upstream_verification usage_uncertain input_reservation_rejected request_rejected
    failed_or_interrupted operator_interrupted runtime_failure process_exit launcher_failed
    lease_overrun wall_clock resource_exhausted rejected repeated_failure_paused context_generation_window
    network_failure guest_failure worker_failure worker_uncertain regression'''.split())
REPLAY_CASES = frozenset('numeric_32 natural_eos_4 autoregressive_full_vocab mixed_tail_absolute paired_cancel_numeric'.split())
LONG_CTX_CASES = frozenset(('long_context_logprob_16k_64k',))
OPAQUE_QUALITY_CASES = ('numeric_32', 'natural_eos_4', 'long_context_logprob_16k_64k')
CASES = REPLAY_CASES | {'sampling_three_bin'} | LONG_CTX_CASES
TOOLS = frozenset('''read write edit bash grep find ls ee_rpc
    develop_build develop_quality develop_screen develop_measure develop_profile develop_diagnostic develop_stress
    diagnostic_submit confirm_performance confirm_cold_build submit_job job_status job_wait job_cancel
    candidate_submit workspace_status harness_submit harness_activate harness_status harness_asset_save
    harness_asset_put harness_asset_read harness_asset_restore dependency_fetch asset_fetch python_syntax_check
    artifact_query checkpoint_save save_checkpoint continue_session finish_exploration facts
    history_list history_search history_read engine_diff history_artifact_read
    research_search research_read research_fetch research_paper research_repo research_reuse deliver handoff'''.split())
CONTINUATIONS = frozenset(('initial', 'ordinary', 'recovery', 'stopped', 'delivered', 'nominated'))
PINS = re.compile(r'[0-9a-f]{64}\Z')
RUN_ID = re.compile(r'[a-z0-9][a-z0-9_-]{0,47}\Z')
MAX_EVENTS, MAX_MODEL_ROWS = 25_000, 10_000
MAX_EPOCH_MS = 8_640_000_000_000_000  # ECMAScript Date domain.
BASE = '25003e6439f1aee05315b9b166c4bd4407b0e1ae2466ea6e653f4777981cab9f'


def mapping(value):
    return value if isinstance(value, dict) else {}


def pin(value):
    return value if isinstance(value, str) and PINS.fullmatch(value) else None


def status(value):
    return value if isinstance(value, str) and value in STATUSES else None


def allowed(value, whitelist):
    return value if isinstance(value, str) and value in whitelist else None


def num(value):
    # Decimal strings are used by the budget ledger. Reject arbitrary strings.
    if isinstance(value, str) and len(value) <= 36 and re.fullmatch(r'\d+(?:\.\d+)?', value):
        value = float(value)
    if type(value) is int:
        return value if 0 <= value <= 10**20 else None
    return value if type(value) is float and isfinite(value) and 0 <= value <= 10**20 else None


def ts(value):
    if not isinstance(value, str) or not re.fullmatch(r'\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,9})?(?:Z|[+-]\d\d:\d\d)', value):
        return None
    try:
        return datetime.fromisoformat(value).timestamp() * 1000
    except (ValueError, OSError, OverflowError):
        return None


def safe(root, *parts):
    path = root.joinpath(*parts)
    # Refuse symlinks/junctions, including an alias inside the same root.
    if path.resolve() != path or any(p.is_symlink() for p in (path, *path.parents) if p != root and root in p.parents):
        raise ValueError('aliased data path')
    return path


def read_json(path, cap=4 << 20):
    try:
        with path.open('rb') as src:
            data = src.read(cap + 1)
        if len(data) > cap:
            return {}
        return mapping(json.loads(data))
    except (OSError, ValueError, RecursionError):
        # The controller may be halfway through writing an exclusive receipt.
        return {}


def is_eligible_run(root):
    """True only for explicitly non-holdout engineering exploration runs."""
    registration = read_json(safe(root, 'registration.json'))
    if not registration:
        return False, registration, {}
    settlement = read_json(safe(root, 'settlement.json'))
    if (registration.get('full_acceptance') is not False or
            registration.get('holdout_review_sha256') is not None or
            registration.get('scope') != 'one_engineering_exploration_without_holdout' or
            settlement.get('holdout_released') is True):
        return False, registration, settlement
    return True, registration, settlement


def metrics(value):
    v = mapping(value)
    return {s: {k: val for k in METRICS if (val := num(mapping(v.get(s)).get(k))) is not None}
            for s in ALL_SCENES if isinstance(v.get(s), dict)}


def ratios(value):
    v = mapping(value)
    return {s: x for s in ALL_RATIO_KEYS if (x := num(v.get(s))) is not None}


def guardrail_ratios_proj(value):
    v = mapping(value)
    out = {k: x for k in ALL_GUARDRAIL_KEYS if (x := num(v.get(k))) is not None}
    return out or None


def guardrails_proj(value):
    v = mapping(value)
    g64 = mapping(v.get('G64K'))
    if not g64:
        return None
    out = {k: val for k in G64K_METRICS if (val := num(g64.get(k))) is not None}
    return {'G64K': out} if out else None


def quality_detail_proj(data, cases):
    """Project allowlisted quality metrics/verdicts without leaking raw outputs."""
    detail = {}
    traj = mapping(data.get('trajectory_screen'))
    if traj:
        maxima = {k: v for k, raw in mapping(traj.get('maxima')).items()
                  if isinstance(k, str) and len(k) <= 48 and (v := num(raw)) is not None}
        failed = [k for k in (traj.get('failed') or []) if isinstance(k, str) and len(k) <= 48]
        limits = {k: v for k, raw in mapping(traj.get('limits')).items()
                  if isinstance(k, str) and len(k) <= 48 and (v := num(raw)) is not None}
        detail['trajectory_screen'] = {
            'status': status(traj.get('status')),
            'maxima': maxima,
            'failed': failed,
            **({'limits': limits} if limits else {}),
        }
    samp = mapping(data.get('sampling_screen'))
    if samp:
        samp_out = {'status': status(samp.get('status'))}
        for k in ('max_tv', 'threshold', 'p_value', 'delta', 'statistic'):
            if (v := num(samp.get(k))) is not None:
                samp_out[k] = v
        detail['sampling_screen'] = samp_out
    opaque = [k for k in OPAQUE_QUALITY_CASES if k in cases]
    if opaque:
        detail['verdict_only_cases'] = opaque
    return detail or None


def scoring_policy_proj(raw):
    cfg = mapping(raw)
    if not cfg:
        return None
    version = cfg.get('version')
    if not isinstance(version, str) or len(version) > 64:
        return None
    wp = {k: v for k, raw_v in mapping(cfg.get('weight_percent')).items()
          if k in ALL_RATIO_KEYS and (v := num(raw_v)) is not None}
    sf = {k: v for k, raw_v in mapping(cfg.get('scene_floors')).items()
          if k in ALL_RATIO_KEYS and (v := num(raw_v)) is not None}
    gf = {k: v for k, raw_v in mapping(cfg.get('guardrail_floors')).items()
          if k in ALL_GUARDRAIL_KEYS and (v := num(raw_v)) is not None}
    pt = {k: v for k, raw_v in mapping(cfg.get('scene_precision_targets')).items()
          if k in ALL_RATIO_KEYS and (v := num(raw_v)) is not None}
    sla = [v for raw_v in (cfg.get('sla_targets_tps') or []) if (v := num(raw_v)) is not None]
    return {
        'version': version,
        'weight_percent': wp or dict(weights_for(version)),
        'scene_floors': sf,
        'guardrail_floors': gf,
        'scene_precision_targets': pt,
        'minimum_pairs': num(cfg.get('minimum_pairs')) or MIN_PAIRS,
        'sla_targets_tps': sla,
    }


def event(identity, kind, source='host', **kw):
    return dict(id=identity, kind=kind, source=source, **{k: v for k, v in kw.items() if v is not None})


def sha_bytes(blob):
    return sha256(blob).hexdigest()


def empty(run_id, label, mode):
    return dict(schema_version=1, id=run_id, label=label, mode=mode, status='awaiting_receipts',
                delivery=None, baseline=None, active_harness=None, loaded_harness=None,
                scoring=None, has_trace_content=False, build_summaries=[],
                points=[], events=[], versions=[], resources={}, limits={}, notices=[], source_ref=None)


def archive_runs(path):
    payload = path.read_bytes()
    doc = json.loads(payload)
    if doc.get('schema') != 'spark26-level3-exploration-observation-v1':
        raise ValueError('wrong Observatory archive schema')
    result = {}
    for n, row in enumerate(doc['runs'], 1):
        run_id = f'archive-{n:02}'
        out = empty(run_id, f'Level 3 archive / {n:02}', 'archive')
        out.update(status=status(row.get('terminal_status')) or 'settlement_recorded',
                   stop_cause=status(row.get('stop_cause')), source_ref=sha_bytes(payload),
                   active_harness=pin(row.get('active_harness')), baseline=BASE,
                   has_trace_content=False)
        r, m = mapping(row.get('resources')), mapping(row.get('model'))
        out['resources'] = dict(wall_ms=times(r.get('wall_minutes'), 60000), node_ms=times(r.get('gpu_node_minutes'), 60000),
            ledger_rmb=num(r.get('local_api_worst_case_reservation_ledger_rmb')), input_tokens=num(m.get('input_tokens')),
            output_tokens=num(m.get('output_tokens_including_reasoning')), reasoning_tokens=num(m.get('reported_reasoning_tokens')),
            cache_hit_tokens=num(m.get('reported_cache_hit_tokens')), cache_miss_tokens=num(m.get('reported_cache_miss_tokens')),
            requests=num(m.get('settled_requests')), fee_idle=num(r.get('usage_fee_estimate_idle_rmb')),
            fee_peak=num(r.get('usage_fee_estimate_peak_rmb')), invoice_verified=False)
        seen = {}
        for reading in row.get('quality_passing_development_points', []):
            eng, ref = pin(reading.get('engine')), pin(reading.get('candidate_timing_evidence'))
            if eng is None or ref is None or ref in {p['id'] for p in out['points']}:
                continue
            identity = engine_version(out, seen, eng)
            index = len(out['points']) + 1
            out['points'].append(dict(id=ref, engine=eng, iteration=identity, index=index,
                 build=pin(reading.get('build')), pair=num(reading.get('measurement_pair')), reference=None,
                 aggregate=num(reading.get('equal_scene_geomean_vs_paired_e0')), aggregate_kind='equal_scene_geomean',
                 ratios=ratios(reading.get('scene_ratios')), scenes={}, reference_scenes={}, known_quality=True))
            out['events'].append(event('measurement/'+ref, 'comparison', 'verified', engine=eng, evidence=ref,
                                       point_id=ref, iteration=identity, point_index=index, status='observed'))
        delivered = pin(row.get('explicitly_delivered_engine'))
        if delivered:
            out['delivery'] = dict(engine=delivered, evidence=None, point_id=None, disposition='delivered')
            out['events'].append(event('run/delivery', 'delivery', 'agent', engine=delivered, status='delivered'))
        else:
            cause = status(row.get('stop_cause'))
            out['events'].append(event('run/settlement', 'run_settlement', status=out['status'], cause=cause,
                                       failure=cause in FAILURES))
        _annotate_certification_tiers(
            out,
            nominated_engines={delivered} if delivered else set(),
        )
        out['notices'] = ['Archive summary only: trace content not recorded (per-point clocks, failed candidates, tool trace and load evidence are unavailable).']
        result[run_id] = out
    return result


def times(value, mult):
    n = num(value)
    return n * mult if n is not None else None


def engine_version(out, seen, engine, parent=None):
    if engine is None:
        return None
    if engine not in seen:
        seen[engine] = len(seen)
        out['versions'].append(dict(id=engine, iteration=seen[engine], parent=parent))
    return seen[engine]


def journal(path):
    rows, objects = [], {}
    if not path.is_file():
        return rows, objects, False
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True, timeout=0.7)) as db:
        db.execute('PRAGMA query_only=ON')
        db.execute('BEGIN')
        if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='events'").fetchone() is None:
            return rows, objects, False
        for ordinal, key, raw in db.execute('SELECT ordinal,id,CASE WHEN length(content)<=? THEN content END FROM events ORDER BY ordinal LIMIT ?',
                                            (1 << 20, MAX_EVENTS+1)):
            if len(rows) == MAX_EVENTS:
                return rows, objects, True
            try:
                doc = mapping(json.loads(raw)) if raw is not None else {}
            except (ValueError, RecursionError):
                doc = {}
            rows.append((ordinal, key, doc))
            address = pin(doc.get('result_object')) if doc.get('operation') in ('worker_settled', 'frozen_e0_registered') else None
            if not address or address in objects:
                continue
            saved = db.execute('SELECT content FROM objects WHERE id=? AND kind=? AND length(content)<=?',
                               (address, 'level3_worker_result', 4 << 20)).fetchone()
            if saved:
                try:
                    row = mapping(json.loads(saved[0]))
                    if object_digest(dict(kind='level3_worker_result', content=row)) == address:
                        objects[address] = row
                except (ValueError, RecursionError):
                    pass
    return rows, objects, False


def worker_clocks(root, order, evidence=None):
    prefix = f'{order:05}'
    start = read_json(safe(root, 'worker-operations', prefix+'-reserved.json'))
    end = read_json(safe(root, 'worker-operations', prefix+'-transport.json'))
    return start, end if evidence is None or evidence == pin(end.get('evidence')) else {}


def bound_start(start, pending):
    _, engine, operation, reservation, pair = pending
    return (start if pin(start.get('engine')) == engine and start.get('operation') == operation
            and num(start.get('cap_ms')) == reservation and num(start.get('measurement_pair')) == pair else {})


def clock(start, end, node):
    ledger = mapping(start.get('api_cost_reservation_ledger'))
    return {k: v for k, v in dict(wall_ms=num(end.get('elapsed_ms')), dispatch_ms=num(start.get('elapsed_ms')),
        input_tokens=num(start.get('settled_input')), output_tokens=num(start.get('settled_output')),
        ledger_rmb=num(ledger.get('total_charged_rmb')), node_ms=node).items() if v is not None}


def compute_build_summaries(points, scoring_cfg, *, build_meta=None,
                            confirmed_builds=None, nominated_engines=None, nominated_builds=None):
    """Aggregate repeated matched pairs per (engine, build) using Controller certification rules."""
    if not points:
        return []
    policy = mapping(scoring_cfg)
    version = policy.get('version')
    wb_v2 = version in WORKBUDDY_MULTI_VERSIONS
    wb_v3 = version in WORKBUDDY_V3_VERSIONS
    g_keys = guardrails_for(version) if wb_v2 else ALL_GUARDRAIL_KEYS
    weights = policy.get('weight_percent') or (weights_for(version) if version else None)
    floors = mapping(policy.get('scene_floors'))
    g_floors = mapping(policy.get('guardrail_floors'))
    prec_targets = mapping(policy.get('scene_precision_targets'))
    min_pairs = int(policy.get('minimum_pairs') or (CONFIRM_PAIRS_V3 if wb_v3 else MIN_PAIRS))
    primary_scenes = WORKBUDDY_V2_PRIMARY_SCENES if wb_v2 else ('W3', 'W4') if version == 'workbuddy-agent-serving-v1' else ('W1', 'W2')

    grouped = {}
    for pt in points:
        if pt.get('origin') == 'operator_replay' or not pt.get('engine'):
            continue
        key = (pt['engine'], pt.get('build') or '')
        grouped.setdefault(key, []).append(pt)

    summaries = []
    for (eng, bld), pts in grouped.items():
        seen_pairs = set()
        valid_pts = []
        for pt in pts:
            pr = pt.get('pair')
            if pr is not None and pr in seen_pairs:
                continue
            if pr is not None:
                seen_pairs.add(pr)
            valid_pts.append(pt)
        count = len(valid_pts)
        ratio_keys = list(weights.keys()) if weights else sorted({k for pt in valid_pts for k in pt.get('ratios', {})})
        scene_ratios = {}
        intervals = {}
        below_floor = []
        uncertain = []
        for k in ratio_keys:
            vals = [pt['ratios'][k] for pt in valid_pts if isinstance(pt.get('ratios'), dict) and (pt['ratios'].get(k) or 0) > 0]
            if not vals:
                continue
            logs = [log(v) for v in vals]
            center = mean(logs)
            scene_ratios[k] = exp(center)
            if len(logs) >= MIN_PAIRS:
                half = T95_DF5 * stdev(logs) / sqrt(len(logs))
                lo, hi = exp(center - half), exp(center + half)
                intervals[k] = [lo, hi]
                fl = floors.get(k)
                target = prec_targets.get(k, PRECISION_TARGET)
                if fl is not None:
                    if hi < fl:
                        below_floor.append(k)
                    elif lo < fl or (k in primary_scenes and half > log(target)):
                        uncertain.append(k)
            elif version in WORKBUDDY_V3_VERSIONS and len(logs) >= CONFIRM_PAIRS_V3:
                lo, hi = exp(min(logs)), exp(max(logs))
                intervals[k] = [lo, hi]
                fl = floors.get(k)
                target = prec_targets.get(k, PRECISION_TARGET)
                if fl is not None:
                    if exp(center) < fl:
                        below_floor.append(k)
                    elif lo < fl * exp(-0.015) or (k in primary_scenes and (max(logs) - min(logs)) / 2.0 > log(target) * 1.6):
                        uncertain.append(k)
            elif version in WORKBUDDY_V3_VERSIONS and len(logs) == 1:
                fl = floors.get(k)
                if fl is not None and exp(center) < fl:
                    below_floor.append(k)

        g_ratios = {}
        g_intervals = {}
        unfinished_any = any((pt.get('unfinished_count') or 0) > 0 for pt in valid_pts)
        w4_unobs_any = any(bool(pt.get('w4_cold_e2e_unobservable')) for pt in valid_pts)
        if wb_v2 or any(pt.get('guardrail_ratios') for pt in valid_pts):
            if unfinished_any:
                below_floor.append('unfinished_count')
            if wb_v3 and any((pt.get('candidate_chunk_p95_ms') or 0) > CHUNK_P95_CEILING_MS for pt in valid_pts):
                below_floor.append('chunk_p95_ceiling_exceeded')
            if w4_unobs_any:
                below_floor.append('w4_cold_e2e_unobservable')
            for gk in g_keys:
                vals = [pt['guardrail_ratios'][gk] for pt in valid_pts
                        if isinstance(pt.get('guardrail_ratios'), dict) and (pt['guardrail_ratios'].get(gk) or 0) > 0]
                if not vals:
                    continue
                logs = [log(v) for v in vals]
                center = mean(logs)
                g_ratios[gk] = exp(center)
                if len(logs) >= MIN_PAIRS:
                    half = T95_DF5 * stdev(logs) / sqrt(len(logs))
                    lo, hi = exp(center - half), exp(center + half)
                    g_intervals[gk] = [lo, hi]
                    default_fl = (P95_ITL_RELAXED_FLOOR if gk == 'p95_itl'
                                  else CHUNK_P95_RELAXED_FLOOR if gk == 'chunk_p95' else None)
                    fl = g_floors.get(gk, default_fl)
                    if fl is not None:
                        if hi < fl:
                            below_floor.append(gk)
                        elif lo < fl:
                            uncertain.append(gk)
                elif version in WORKBUDDY_V3_VERSIONS and len(logs) >= CONFIRM_PAIRS_V3:
                    lo, hi = exp(min(logs)), exp(max(logs))
                    g_intervals[gk] = [lo, hi]
                    default_fl = CHUNK_P95_RELAXED_FLOOR if gk == 'chunk_p95' else None
                    fl = g_floors.get(gk, default_fl)
                    if fl is not None:
                        if exp(center) < fl:
                            below_floor.append(gk)
                        elif lo < fl * exp(-0.025):
                            uncertain.append(gk)
                elif version in WORKBUDDY_V3_VERSIONS and len(logs) == 1:
                    default_fl = CHUNK_P95_RELAXED_FLOOR if gk == 'chunk_p95' else None
                    fl = g_floors.get(gk, default_fl)
                    if fl is not None and exp(center) < fl:
                        below_floor.append(gk)

        agg = None
        if weights and set(scene_ratios) == set(weights):
            agg = weighted_score(scene_ratios, weights)
        elif scene_ratios:
            agg = exp(sum(log(v) for v in scene_ratios.values()) / len(scene_ratios))

        bm = ((build_meta or {}).get(bld) or {}) if bld else {}
        has_bmeta = bool(build_meta and bld and bld in build_meta)
        auth_confirmed = bool(confirmed_builds and ((eng, bld) in confirmed_builds or (eng, None) in confirmed_builds))
        auth_nominated = bool(
            (nominated_builds and ((eng, bld) in nominated_builds or (eng, None) in nominated_builds))
            or (nominated_engines and eng in nominated_engines and (auth_confirmed or not nominated_builds))
        )
        cold_verified = bool(
            bm.get('build_mode') == 'independent_cold'
            or bm.get('build_certified') is True
            or auth_confirmed
        )
        verified_replays = sum(1 for pt in valid_pts if pt.get('replay_verified') is True)
        any_replay_recorded = any('replay_verified' in pt for pt in valid_pts)

        if wb_v3:
            if below_floor:
                st = 'regression'
            elif count < CONFIRM_PAIRS_V3:
                st = 'provisional_needs_confirmation'
            elif has_bmeta and not cold_verified:
                st = 'provisional_needs_cold_confirmation'
            elif (any_replay_recorded or has_bmeta) and verified_replays < 1 and not auth_confirmed:
                st = 'needs_authenticity_replay'
            elif uncertain:
                st = 'inconclusive'
            else:
                st = 'eligible'
        else:
            if count < min_pairs:
                st = 'needs_repeats'
            elif below_floor:
                st = 'regression'
            elif uncertain:
                st = 'inconclusive'
            else:
                st = 'eligible'

        ci_available = count >= MIN_PAIRS
        interval_kind = 'ci95' if count >= MIN_PAIRS else ('range' if (wb_v3 and count >= CONFIRM_PAIRS_V3) else None)
        if st == 'eligible' and auth_nominated:
            cert_tier = 'nominated'
        elif st == 'eligible' or (auth_confirmed and st != 'regression'):
            cert_tier = 'confirmed'
        else:
            cert_tier = 'provisional'

        row_sum = {
            'engine': eng,
            'iteration': valid_pts[0].get('iteration'),
            'build': bld or None,
            'pairs': count,
            'minimum_pairs': min_pairs,
            'ci_available': ci_available,
            'interval_kind': interval_kind,
            'status': st,
            'certification_tier': cert_tier,
            'weighted_score': agg,
            'scene_ratios': scene_ratios,
            'intervals': intervals if interval_kind else {},
            'guardrail_ratios': g_ratios or None,
            'guardrail_intervals': g_intervals if (interval_kind and g_intervals) else {},
            'below_floor': below_floor,
            'uncertain_scenes': uncertain,
        }
        if wb_v3:
            row_sum['cold_build_verified'] = cold_verified
            row_sum['verified_replays'] = verified_replays
        if auth_confirmed:
            row_sum['controller_certified'] = True
        summaries.append(row_sum)
    return summaries


def _annotate_certification_tiers(out, *, confirmed_builds=None, nominated_engines=None, nominated_builds=None):
    """Attach authoritative 4-state certification_tier onto versions and chronological points."""
    summaries = out.get('build_summaries') or []
    sum_by_key = {(s.get('engine'), s.get('build') or ''): s for s in summaries if isinstance(s, dict)}
    sums_by_eng = {}
    for s in summaries:
        if isinstance(s, dict) and s.get('engine'):
            sums_by_eng.setdefault(s['engine'], []).append(s)

    nom_engines = set(nominated_engines or ())
    deliv = mapping(out.get('delivery'))
    if pin(deliv.get('engine')):
        nom_engines.add(pin(deliv.get('engine')))

    seen_pairs_by_key = {}
    obs_count_by_key = {}
    for pt in (out.get('points') or []):
        if pt.get('origin') == 'operator_replay':
            pt['certification_tier'] = 'provisional'
            pt['is_regression'] = False
            continue
        key = (pt.get('engine'), pt.get('build') or '')
        s = sum_by_key.get(key)
        pr = pt.get('pair')
        if pr is not None:
            pset = seen_pairs_by_key.setdefault(key, set())
            pset.add(pr)
            seen_cnt = len(pset)
        else:
            obs_count_by_key[key] = obs_count_by_key.get(key, 0) + 1
            seen_cnt = obs_count_by_key[key]
        is_reg = bool(s and s.get('status') == 'regression')
        pt['is_regression'] = is_reg
        s_tier = s.get('certification_tier') if s else None
        if s and s_tier in ('confirmed', 'nominated') and not is_reg:
            threshold = min(int(s.get('minimum_pairs') or 1), int(s.get('pairs') or 1))
            if seen_cnt >= max(1, threshold):
                pt['certification_tier'] = s_tier
                if s.get('weighted_score') is not None:
                    pt['confirmed_aggregate'] = s['weighted_score']
                if s.get('scene_ratios'):
                    pt['confirmed_ratios'] = dict(s['scene_ratios'])
            else:
                pt['certification_tier'] = 'provisional'
        elif out.get('mode') == 'archive' and pt.get('engine') in nom_engines and not is_reg:
            pt['certification_tier'] = 'nominated'
            if pt.get('aggregate') is not None:
                pt['confirmed_aggregate'] = pt['aggregate']
            if pt.get('ratios'):
                pt['confirmed_ratios'] = dict(pt['ratios'])
        else:
            pt['certification_tier'] = 'provisional'

    pts_by_eng = {}
    for pt in (out.get('points') or []):
        if pt.get('engine'):
            pts_by_eng.setdefault(pt['engine'], []).append(pt)

    baseline = out.get('baseline')
    for v in (out.get('versions') or []):
        eid = v.get('id')
        if not eid:
            continue
        if eid == baseline:
            v['certification_tier'] = 'confirmed'
            continue
        esums = sums_by_eng.get(eid) or []
        epts = pts_by_eng.get(eid) or []
        if any(s.get('certification_tier') == 'nominated' for s in esums) or (out.get('mode') == 'archive' and eid in nom_engines and epts):
            v['certification_tier'] = 'nominated'
        elif any(s.get('certification_tier') == 'confirmed' for s in esums):
            v['certification_tier'] = 'confirmed'
        elif epts:
            v['certification_tier'] = 'provisional'
            if esums and all(s.get('status') == 'regression' for s in esums):
                v['is_regression'] = True
        else:
            v['certification_tier'] = 'unmeasured'


def _extract_snapshot_authority(snap):
    """Extract authoritative build metadata and Controller verdicts from an existing snapshot dict."""
    bmeta = {}
    confirmed_builds = set()
    nominated_engines = set()
    nominated_builds = set()
    for bs in (snap.get('build_summaries') or []):
        if not isinstance(bs, dict):
            continue
        eng = pin(bs.get('engine'))
        bld = pin(bs.get('build'))
        if bld:
            bm = {}
            for mk in ('build_mode', 'artifact_reuse', 'restored_from_build', 'build_certified'):
                if bs.get(mk) is not None:
                    bm[mk] = bs[mk]
            if bm:
                bmeta[bld] = bm
        if eng and bs.get('controller_certified'):
            confirmed_builds.add((eng, bld or ''))
        if eng and bs.get('certification_tier') == 'nominated':
            nominated_engines.add(eng)
            nominated_builds.add((eng, bld or ''))
    deliv = mapping(snap.get('delivery'))
    d_eng, d_bld = pin(deliv.get('engine')), pin(deliv.get('build'))
    if d_eng:
        nominated_engines.add(d_eng)
        confirmed_builds.add((d_eng, d_bld or ''))
        nominated_builds.add((d_eng, d_bld or ''))
    for ev in (snap.get('events') or []):
        if not isinstance(ev, dict):
            continue
        kind = ev.get('kind')
        eng, bld = pin(ev.get('engine')), pin(ev.get('build'))
        if kind == 'build_certified' and bld:
            bmeta.setdefault(bld, {})['build_certified'] = True
        elif kind in ('historical_best_recorded', 'business_best_updated') and eng:
            confirmed_builds.add((eng, bld or ''))
        elif kind in ('stage_proposal', 'delivery') and eng:
            nominated_engines.add(eng)
            confirmed_builds.add((eng, bld or ''))
            nominated_builds.add((eng, bld or ''))
    return bmeta, confirmed_builds, nominated_engines, nominated_builds


def upgrade_snapshot(doc):
    """Recompute authoritative summaries and 4-state certification tiers on a loaded snapshot without mutating files."""
    if not isinstance(doc, dict) or doc.get('status') == 'scope_not_supported':
        return doc
    out = dict(doc)
    out['points'] = [dict(p) for p in (doc.get('points') or []) if isinstance(p, dict)]
    out['versions'] = [dict(v) for v in (doc.get('versions') or []) if isinstance(v, dict)]
    bmeta, confirmed_builds, nominated_engines, nominated_builds = _extract_snapshot_authority(out)
    if out.get('points'):
        out['build_summaries'] = compute_build_summaries(
            out['points'], out.get('scoring'),
            build_meta=bmeta, confirmed_builds=confirmed_builds,
            nominated_engines=nominated_engines, nominated_builds=nominated_builds,
        )
        _attach_parent_deltas(out, bmeta)
    _annotate_certification_tiers(
        out, confirmed_builds=confirmed_builds,
        nominated_engines=nominated_engines, nominated_builds=nominated_builds,
    )
    return out


def _attach_parent_deltas(out, build_meta=None):
    """Attach parent-relative score deltas and build provenance metadata onto build_summaries & points."""
    summaries = out.get('build_summaries') or []
    versions = out.get('versions') or []
    parent_by_engine = {}
    version_by_engine = {}
    for v in versions:
        if not isinstance(v, dict) or not v.get('id'):
            continue
        version_by_engine[v['id']] = v
        if v.get('parent'):
            parent_by_engine[v['id']] = v['parent']
    baseline = out.get('baseline')
    best_by_engine = {}
    for s in summaries:
        eng = s.get('engine')
        ws = s.get('weighted_score')
        if not eng or ws is None or ws <= 0:
            continue
        rank = (
            1 if s.get('status') == 'eligible' else 0,
            0 if s.get('status') == 'regression' else 1,
            s.get('pairs') or 0,
            ws,
        )
        prev = best_by_engine.get(eng)
        if prev is None or rank > prev[0]:
            best_by_engine[eng] = (rank, s)
    bmeta = build_meta or {}
    for s in summaries:
        bld = s.get('build')
        if bld and bld in bmeta:
            for mk in ('build_mode', 'artifact_reuse', 'restored_from_build', 'build_certified'):
                if bmeta[bld].get(mk) is not None:
                    s[mk] = bmeta[bld][mk]
        eng = s.get('engine')
        v_info = version_by_engine.get(eng) or {}
        if 'identical_to_parent' in v_info:
            s['identical_to_parent'] = v_info['identical_to_parent']
        if 'changed_file_count_vs_parent' in v_info:
            s['changed_file_count_vs_parent'] = v_info['changed_file_count_vs_parent']
        parent_id = parent_by_engine.get(eng)
        ws = s.get('weighted_score')
        if not parent_id or ws is None or ws <= 0:
            continue
        if parent_id == baseline:
            p_ws = 1.0
            p_ratios = {k: 1.0 for k in (s.get('scene_ratios') or {})}
            p_build = None
            p_pairs = None
        else:
            p_entry = best_by_engine.get(parent_id)
            if p_entry is None:
                continue
            p_sum = p_entry[1]
            p_ws = p_sum.get('weighted_score')
            p_ratios = p_sum.get('scene_ratios') or {}
            p_build = p_sum.get('build')
            p_pairs = p_sum.get('pairs')
        if not p_ws or p_ws <= 0:
            continue
        ws_rel = ws / p_ws
        s['parent_engine'] = parent_id
        if p_build:
            s['parent_build'] = p_build
        if p_pairs is not None:
            s['parent_pairs'] = p_pairs
        s['parent_weighted_score'] = p_ws
        s['weighted_score_vs_parent'] = ws_rel
        s['delta_pct_vs_parent'] = (ws_rel - 1.0) * 100.0
        s['scene_ratios_vs_parent'] = {
            k: sr / p_ratios[k]
            for k, sr in (s.get('scene_ratios') or {}).items()
            if p_ratios.get(k) and p_ratios[k] > 0
        }
    for pt in (out.get('points') or []):
        if pt.get('vs_parent'):
            continue
        eng = pt.get('engine')
        agg = num(pt.get('aggregate'))
        parent_id = parent_by_engine.get(eng)
        if not parent_id or agg is None or agg <= 0:
            continue
        if parent_id == baseline:
            p_ws = 1.0
            p_ratios = {k: 1.0 for k in (pt.get('ratios') or {})}
        else:
            p_entry = best_by_engine.get(parent_id)
            if p_entry is None:
                continue
            p_sum = p_entry[1]
            p_ws = p_sum.get('weighted_score')
            p_ratios = p_sum.get('scene_ratios') or {}
        if not p_ws or p_ws <= 0:
            continue
        rel = agg / p_ws
        pt['vs_parent'] = {
            'parent_engine': parent_id,
            'parent_weighted_score': p_ws,
            'weighted_score_vs_parent': rel,
            'delta_pct_vs_parent': (rel - 1.0) * 100.0,
            'scene_ratios_vs_parent': {
                k: sr / p_ratios[k]
                for k, sr in (pt.get('ratios') or {}).items()
                if p_ratios.get(k) and p_ratios[k] > 0
            },
        }


def _has_live_trace(root):
    trace_dir = root / 'trace'
    try:
        trace_dir = safe(root, 'trace')
    except ValueError:
        return False
    if not trace_dir.is_dir():
        return False
    return any(trace_dir.glob('segment-*.jsonl'))


def _collect_live_pi_tools(out, root):
    """Read live Pi tool spans from trace/segment-*.jsonl when result.json has none."""
    if any(e.get('kind') == 'pi_tool' for e in out['events']):
        return
    try:
        trace_dir = safe(root, 'trace')
    except ValueError:
        return
    if not trace_dir.is_dir():
        return
    opened = {}
    count = 0
    for seg_file in sorted(trace_dir.glob('segment-*.jsonl')):
        if not re.fullmatch(r'segment-\d{4,6}\.jsonl', seg_file.name):
            continue
        try:
            raw_lines = seg_file.read_bytes().splitlines()
        except OSError:
            continue
        for idx, raw in enumerate(raw_lines):
            if count >= 4000:
                return
            try:
                rec = mapping(json.loads(raw))
            except (ValueError, RecursionError):
                continue
            kind = rec.get('kind')
            tool = rec.get('tool')
            hashed = pin(rec.get('call_sha256'))
            stamp = num(rec.get('utc_ns'))
            seg = num(rec.get('segment'))
            if not allowed(tool, TOOLS) or not hashed or stamp is None or stamp / 1e6 > MAX_EPOCH_MS:
                continue
            if kind == 'pi_tool_start':
                opened[(seg, hashed)] = (stamp, rec.get('rpc_operation'))
            elif kind == 'pi_tool_end':
                st_info = opened.pop((seg, hashed), None)
                start_ns = st_info[0] if st_info else None
                dur = num(rec.get('duration_ms'))
                if dur is None and start_ns is not None and stamp >= start_ns:
                    dur = (stamp - start_ns) / 1e6
                op = rec.get('rpc_operation') if isinstance(rec.get('rpc_operation'), str) and rec['rpc_operation'] in TOOLS else tool
                out['events'].append(event(
                    f'pi-live/{int(seg or 0)}/{idx}', 'pi_tool', session=int(seg) if seg is not None else None,
                    operation=op, at_ms=(start_ns or stamp) / 1e6, duration_ms=dur,
                    evidence=hashed, engine=pin(rec.get('engine')),
                    failure=bool(rec.get('is_error')) or None,
                    wall_ms=num(rec.get('elapsed_ms')),
                ))
                count += 1


def local_run(root, run_id):
    out = empty(run_id, run_id.replace('-', ' ').upper(), 'controller')
    registration = read_json(safe(root, 'registration.json'))
    # A reviewed holdout run is deliberately never projected, even by explicit path.
    settlement = read_json(safe(root, 'settlement.json')) if registration else {}
    if registration and (registration.get('full_acceptance') is not False or
                         registration.get('holdout_review_sha256') is not None or
                         registration.get('scope') != 'one_engineering_exploration_without_holdout' or
                         settlement.get('holdout_released') is True):
        out['status'] = 'scope_not_supported'
        out['notices'].append('Only engineering runs with no holdout are eligible.')
        return out
    if not registration:
        out['notices'].append('Waiting for an eligible run registration.')
        return out
    out['status'] = 'no_terminal_receipt'
    out['source_ref'] = pin(registration.get('approval_sha256'))
    out['scoring'] = scoring_policy_proj(registration.get('business_scoring'))
    out['confirmation_policy'] = confirmation_policy_proj(registration.get('confirmation_policy'))
    out['has_trace_content'] = _has_live_trace(root)
    limit = mapping(registration.get('limits'))
    out['limits'] = {k: v for k in ('input', 'output', 'per_turn_output', 'turns', 'wall_ms') if (v := num(limit.get(k))) is not None}
    rows, objects, clipped = journal(safe(root, 'run', 'trajectory.sqlite3'))
    if clipped:
        out['notices'].append(f'Projection capped at the first {MAX_EVENTS:,} journal rows.')
    seen, measured, comparison, pending, build_meta = {}, {}, {}, None, {}
    confirmed_builds, nominated_engines, nominated_builds = set(), set(), set()
    session, node, node_known, order, reserved = None, 0, True, 0, 0
    unknown = 0
    for ordinal, key, row in rows:
        identity = f'journal/{ordinal}'
        op = row.get('operation')
        engine, pair = pin(row.get('engine')), num(row.get('measurement_pair'))
        e = None
        if key == 'business_scoring/policy' and out['scoring'] is None:
            out['scoring'] = scoring_policy_proj(row)
        elif key == 'confirmation_policy/policy' and out.get('confirmation_policy') is None:
            out['confirmation_policy'] = confirmation_policy_proj(row)
        elif op == 'engine_registered' and engine:
            iteration = engine_version(out, seen, engine, pin(row.get('parent')))
            reg_extra = {}
            if isinstance(row.get('identical_to_parent'), bool):
                reg_extra['identical_to_parent'] = row['identical_to_parent']
                if out['versions'] and out['versions'][-1]['id'] == engine:
                    out['versions'][-1]['identical_to_parent'] = row['identical_to_parent']
            if isinstance(row.get('changed_file_count_vs_parent'), int):
                reg_extra['changed_file_count_vs_parent'] = row['changed_file_count_vs_parent']
                if out['versions'] and out['versions'][-1]['id'] == engine:
                    out['versions'][-1]['changed_file_count_vs_parent'] = row['changed_file_count_vs_parent']
            e = event(identity, 'engine_registered', engine=engine, parent=pin(row.get('parent')), iteration=iteration, **reg_extra)
        elif op == 'worker_reserved' and allowed(row.get('worker_operation'), WORKER_OPS) and engine:
            order += 1
            start, _ = worker_clocks(root, order)
            pending = (order, engine, row['worker_operation'], num(row.get('reserved_ms')), pair)
            reserved = pending[3] or 0
            start = bound_start(start, pending)
            e = event(identity, 'worker_reserved', engine=engine, operation=pending[2], pair=pair,
                      status='reserved', duration_ms=pending[3], wall_ms=num(start.get('elapsed_ms')))
        elif op == 'worker_settled':
            receipt = pin(row.get('evidence'))
            result = objects.get(pin(row.get('result_object')), {})
            typ, state, eng = result.get('operation'), status(result.get('status')), pin(result.get('engine'))
            # An independently linked object can be shown; resource time additionally requires a matching dispatch.
            if receipt and receipt == pin(result.get('evidence')) and allowed(typ, WORKER_OPS) and eng:
                runtime = num(result.get('node_ms'))
                if runtime is not None:
                    node += runtime
                else:
                    node_known = False
                data = mapping(result.get('data'))
                start, end = worker_clocks(root, pending[0], receipt) if pending and pending[1:3] == (eng, typ) else ({}, {})
                if pending:
                    start = bound_start(start, pending)
                if not start or pin(end.get('result_sha256')) != sha_bytes(canonical(result).encode('utf-8')):
                    end = {}
                info = clock(start, end, node if node_known else None)
                q = {k: v for k, v in mapping(data.get('case_outcomes')).items() if k in CASES and status(v)}
                q_detail = quality_detail_proj(data, q) if typ == 'develop_quality' else None
                e = event(identity, 'worker_settled', 'verified', engine=eng, operation=typ, status=state,
                          duration_ms=runtime, evidence=receipt, build=pin(result.get('build')),
                          pair=num(data.get('measurement_pair')), wall_ms=info.get('wall_ms'),
                          failure=state in FAILURES, cases=q or None, quality_detail=q_detail)
                if typ == 'develop_measure' and state == 'observed':
                    rep_ok = mapping(data.get('output_authentication')).get('status') == 'verified'
                    measured[receipt] = (e, metrics(data.get('scenes')), guardrails_proj(data.get('guardrails')), info, rep_ok)
                elif typ == 'develop_build' and state == 'built':
                    bm = build_meta.setdefault(receipt, {})
                    if isinstance(data.get('build_mode'), str):
                        bm['build_mode'] = data['build_mode']
                    if isinstance(data.get('artifact_reuse'), str):
                        bm['artifact_reuse'] = data['artifact_reuse']
                    if pin(data.get('restored_from_build')):
                        bm['restored_from_build'] = pin(data.get('restored_from_build'))
            else:
                unknown += 1
                node_known = False
            pending, reserved = None, 0
        elif op == 'worker_uncertain':
            operation = allowed(row.get('worker_operation'), WORKER_OPS)
            start, end = worker_clocks(root, pending[0]) if pending and pending[1:3] == (engine, operation) else ({}, {})
            elapsed = num(end.get('elapsed_ms')) if pending and bound_start(start, pending) and end.get('settlement') == 'uncertain' else None
            e = event(identity, 'worker_uncertain', engine=engine, status='uncertain', failure=True,
                      wall_ms=elapsed, operation=operation)
            if pending and pending[3] is not None:
                out['resources']['unresolved_node_ms'] = out['resources'].get('unresolved_node_ms', 0) + pending[3]
                node_known = False
            pending, reserved = None, 0
        elif op == 'frozen_e0_registered':
            receipt = pin(row.get('evidence'))
            result = objects.get(pin(row.get('result_object')), {})
            typ, state, eng = result.get('operation'), status(result.get('status')), pin(result.get('engine'))
            if receipt and receipt == pin(result.get('evidence')) and typ == 'develop_measure' and state == 'observed' and eng == engine:
                data = mapping(result.get('data'))
                ref_ev = event(identity, 'reference', 'verified', engine=eng, evidence=receipt,
                               pair=num(data.get('measurement_pair')), status='reference')
                measured[receipt] = (ref_ev, metrics(data.get('scenes')), guardrails_proj(data.get('guardrails')), {}, False)
        elif op == 'development_reference':
            ref = pin(row.get('evidence'))
            if ref in measured and measured[ref][0]['engine'] == engine:
                out['baseline'] = engine
                e = event(identity, 'reference', 'verified', engine=engine, evidence=ref)
        elif op == 'development_comparison':
            ref, receipt = pin(row.get('reference')), pin(row.get('receipt'))
            if receipt and ref and receipt not in comparison and receipt in measured and ref in measured:
                completed, scenes, cand_guardrails, info, replay_ok = measured[receipt]
                base, baseline_scenes, base_guardrails, _, _ = measured[ref]
                if engine and completed['engine'] == engine and out['baseline'] == base['engine']:
                    aggregate = num(row.get('weighted_score'))
                    method = 'weighted_score' if aggregate is not None else 'equal_scene_geomean'
                    if aggregate is None:
                        aggregate = num(row.get('equal_scene_geomean'))
                    g_ratios = guardrail_ratios_proj(row.get('guardrail_ratios'))
                    unfinished = num(row.get('unfinished_count'))
                    point = dict(id=receipt, engine=engine, reference=ref, iteration=engine_version(out, seen, engine),
                                 index=len(out['points'])+1, session=session, build=completed.get('build'),
                                 pair=completed.get('pair'), aggregate=aggregate, aggregate_kind=method,
                                 ratios=ratios(row.get('scene_ratios')), scenes=scenes, reference_scenes=baseline_scenes,
                                 resources=info, provisional=row.get('gain_status')=='provisional_pending_weight_review',
                                 known_quality=True, replay_verified=bool(replay_ok))
                    if g_ratios:
                        point['guardrail_ratios'] = g_ratios
                    if cand_guardrails:
                        point['guardrails'] = cand_guardrails
                    if base_guardrails:
                        point['reference_guardrails'] = base_guardrails
                    if unfinished is not None:
                        point['unfinished_count'] = int(unfinished)
                    if (cp95 := num(row.get('candidate_chunk_p95_ms'))) is not None:
                        point['candidate_chunk_p95_ms'] = cp95
                    if row.get('w4_cold_e2e_unobservable'):
                        point['w4_cold_e2e_unobservable'] = True
                    if isinstance(row.get('vs_parent'), dict):
                        point['vs_parent'] = dict(row['vs_parent'])
                    out['points'].append(point)
                    comparison[receipt] = point
                    e = event(identity, 'comparison', 'verified', engine=engine, evidence=receipt, point_id=receipt,
                              point_index=point['index'], wall_ms=info.get('wall_ms'), status='observed')
        elif op in ('development_timing_input_mismatch', 'development_workload_drift', 'development_timed_output_mismatch', 'development_output_replay_mismatch'):
            evidence = pin(row.get('candidate'))
            e = event(identity, op, 'verified', engine=engine, evidence=evidence, status='violation', failure=True,
                      wall_ms=measured[evidence][3].get('wall_ms') if evidence in measured else None)
        elif op in ('checkpoint_saved', 'checkpoint_imported', 'checkpoint_import_refused'):
            e = event(identity, op, engine=engine, evidence=pin(row.get('checkpoint')), failure=op.endswith('refused'))
        elif op == 'external_protocol_change_notice':
            notice = mapping(row.get('notice'))
            e = event(identity, 'external_protocol_change_notice', 'verified', evidence=pin(row.get('notice_sha256')),
                      status='admitted',
                      from_scoring=notice.get('from_scoring_version') if isinstance(notice.get('from_scoring_version'), str) else None,
                      to_scoring=notice.get('to_scoring_version') if isinstance(notice.get('to_scoring_version'), str) else None,
                      to_confirmation_policy=notice.get('to_confirmation_policy') if isinstance(notice.get('to_confirmation_policy'), str) else None)
        elif op == 'external_infrastructure_update':
            e = event(identity, 'external_infrastructure_update', 'verified', evidence=pin(row.get('update_sha256')), status='admitted')
        elif op == 'inherited_evidence_imported':
            out['inherited_evidence'] = {
                'prior_runs': [r for r in (row.get('prior_runs') or []) if isinstance(r, str)][:32],
                'target_scoring_version': row.get('target_scoring_version') if isinstance(row.get('target_scoring_version'), str) else None,
                'target_confirmation_policy': row.get('target_confirmation_policy') if isinstance(row.get('target_confirmation_policy'), str) else None,
                'imported_engines': num(row.get('imported_engines')) or 0,
                'imported_builds': num(row.get('imported_builds')) or 0,
                'imported_qualities': num(row.get('imported_qualities')) or 0,
                'imported_measures': num(row.get('imported_measures')) or 0,
                'imported_samples': num(row.get('imported_samples')) or 0,
                'imported_weight_rejections': num(row.get('imported_weight_rejections')) or 0,
            }
            e = event(identity, 'inherited_evidence_imported', 'host', status='imported')
        elif op == 'seed_candidate_inherited':
            e = event(identity, 'seed_candidate_inherited', 'host', engine=pin(row.get('seed')),
                      build=pin(row.get('build')), status='imported')
        elif op == 'build_certified':
            b_pin = pin(row.get('build'))
            if b_pin and row.get('certified') is not False:
                build_meta.setdefault(b_pin, {})['build_certified'] = True
            e = event(identity, 'build_certified', 'verified', engine=engine,
                      build=b_pin, status='confirmed')
        elif op == 'historical_best_recorded':
            b_pin = pin(row.get('build'))
            if engine:
                confirmed_builds.add((engine, b_pin or ''))
            e = event(identity, 'historical_best_recorded', 'verified', engine=engine,
                      build=b_pin, status='admitted')
        elif op == 'business_best_updated':
            best = mapping(row.get('best'))
            b_eng, b_bld = pin(best.get('engine')), pin(best.get('build'))
            if b_eng and best.get('status') in (None, 'eligible'):
                confirmed_builds.add((b_eng, b_bld or ''))
                e = event(identity, 'business_best_updated', 'verified', engine=b_eng,
                          build=b_bld, status='confirmed')
        elif op == 'stage_proposal' or (isinstance(key, str) and re.fullmatch(r'level3/segment/\d{1,6}/proposal', key)):
            chosen_prop = mapping(row.get('chosen'))
            p_eng = pin(chosen_prop.get('engine')) or pin(row.get('engine'))
            p_bld = pin(chosen_prop.get('build')) or pin(row.get('build'))
            p_qual = pin(chosen_prop.get('quality')) or pin(row.get('quality'))
            if p_eng:
                nominated_engines.add(p_eng)
                confirmed_builds.add((p_eng, p_bld or ''))
                nominated_builds.add((p_eng, p_bld or ''))
                out['delivery'] = dict(engine=p_eng, build=p_bld, evidence=p_qual,
                                       disposition='nominated', point_id=None)
                e = event(identity, 'stage_proposal', 'verified', engine=p_eng, build=p_bld,
                          evidence=pin(row.get('checkpoint')) or p_qual, status='nominated')
        elif op in ('research_search', 'research_fetch', 'research_read', 'research_reuse'):
            e = event(identity, 'research', operation=op, evidence=pin(row.get('response_sha256') or row.get('receipt')),
                      request=pin(row.get('request_sha256')), bytes=num(row.get('response_bytes')), cost_rmb=num(row.get('charge_rmb')))
        elif op == 'harness_submit':
            if h := pin(row.get('version')):
                e = event(identity, op, 'agent', harness=h)
        elif op == 'harness_activate':
            if (h := pin(row.get('new'))) and (old := pin(row.get('old'))):
                out['active_harness'] = h
                e = event(identity, op, 'agent', harness=h, previous_harness=old, status='active')
        elif op in ('segment_started', 'segment_settled', 'launcher_failed', 'operator_interrupted', 'exploration_paused'):
            if num(row.get('segment')) is not None:
                session = num(row['segment'])
            h = pin(row.get('harness'))
            if h and op == 'segment_started':
                out['active_harness'] = h
            e = event(identity, op, engine=engine, harness=h, evidence=pin(row.get('checkpoint')),
                      cause=status(row.get('cause')), failure=op in ('launcher_failed', 'operator_interrupted'))
        elif op == 'tool_refused':
            tool = row.get('tool')
            e = event(identity, 'tool_refused', operation=allowed(tool, TOOLS), status='rejected', failure=True)
        elif isinstance(key, str) and (match := re.fullmatch(r'level3/segment/(\d{1,6})/(start|end)', key)):
            session = int(match[1])
            continuation = allowed(row.get('kind'), CONTINUATIONS)
            cause = status(row.get('cause'))
            e = event(identity, f'session_{match[2]}', evidence=pin(row.get('checkpoint')), cause=cause,
                      continuation=continuation, next_session=num(row.get('next_segment')),
                      failure=match[2] == 'end' and cause in FAILURES)
        elif key in ('level3/delivery', 'level3/weight_review_nomination'):
            chosen = mapping(row.get('chosen'))
            final_engine = pin(chosen.get('engine'))
            state = 'delivered' if key.endswith('/delivery') else 'pending_review'
            h = pin(row.get('active_harness'))
            if h:
                out['active_harness'] = h
            if final_engine:
                quality = pin(chosen.get('quality'))
                final_build = pin(chosen.get('build'))
                nominated_engines.add(final_engine)
                confirmed_builds.add((final_engine, final_build or ''))
                nominated_builds.add((final_engine, final_build or ''))
                # Delivery names an engine, build and quality evidence, not a timing reading.
                out['delivery'] = dict(engine=final_engine, build=final_build, evidence=quality, disposition=state, point_id=None)
                e = event(identity, 'delivery', 'agent', engine=final_engine, build=final_build,
                          evidence=quality, harness=h, status=state)
        if e:
            e.update(sequence=ordinal)
            if session is not None:
                e['session'] = session
            if e.get('engine') in seen:
                e['iteration'] = seen[e['engine']]
            out['events'].append(e)
    if unknown:
        out['notices'].append(f'{unknown} unbound Worker settlements omitted.')
    if not rows:
        out['notices'].append('No controller Journal events yet.')
    out['resources'].update(settled_node_ms=node if order else None, reserved_node_ms=reserved if order else None,
                            node_ms=node if order and node_known and not reserved else None)
    model_rows = collect_model(out, root)
    collect_terminal(out, root, settlement)
    _collect_live_pi_tools(out, root)
    collect_operator_measurements(out, root, seen)
    annotate_elapsed(out, root)
    out['build_summaries'] = compute_build_summaries(
        out['points'], out['scoring'],
        build_meta=build_meta, confirmed_builds=confirmed_builds,
        nominated_engines=nominated_engines, nominated_builds=nominated_builds,
    )
    _attach_parent_deltas(out, build_meta)
    _annotate_certification_tiers(
        out, confirmed_builds=confirmed_builds,
        nominated_engines=nominated_engines, nominated_builds=nominated_builds,
    )
    if not out['has_trace_content'] and (rows or model_rows):
        out['notices'].append('Trace content not recorded for this run (metadata only).')
    if not model_rows:
        out['notices'].append('No projected model receipts yet.')
    return out


def collect_model(out, root):
    totals = {k: 0 for k in ('input_tokens', 'output_tokens', 'reasoning_tokens', 'cache_hit_tokens', 'cache_miss_tokens')}
    coverage = {k: 0 for k in totals}
    count = settled = unresolved = start_only = 0
    # Numeric filenames and a single directory level form the collection allowlist.
    dirs = sorted((p for p in root.glob('model-segment-*') if re.fullmatch(r'model-segment-\d{4,6}', p.name)),
                  key=lambda p: int(p.name.split('-')[-1]))
    for d in dirs:
        d = safe(root, d.name)
        session = int(d.name.split('-')[-1])
        for n in sorted({int(m[1]) for p in d.glob('*.json') if (m := re.fullmatch(r'(\d{4,8})-(?:result|start)\.json', p.name))}):
            if count >= MAX_MODEL_ROWS:
                out['notices'].append(f'Model receipt projection capped at {MAX_MODEL_ROWS:,} rows.')
                break
            start = read_json(safe(root, d.name, f'{n:04}-start.json'))
            result = read_json(safe(root, d.name, f'{n:04}-result.json'))
            if not (start or result):
                continue
            count += 1
            u = mapping(result.get('usage'))
            cache = mapping(u.get('reported_cache_usage'))
            stamp = ts(result.get('started_utc')) or ts(start.get('started_utc'))
            actual = {k: num(v) for k, v in dict(input_tokens=u.get('input_tokens'), output_tokens=u.get('output_including_reasoning'),
                      reasoning_tokens=u.get('reasoning_tokens'), cache_hit_tokens=cache.get('hit'), cache_miss_tokens=cache.get('miss')).items()}
            outcome = (status(u.get('result')) or status(result.get('rejection')) or
                       ('started' if not result else 'settled'))
            settlement = status(u.get('usage'))
            if settlement == 'settled':
                settled += 1
                for k, v in actual.items():
                    if v is not None:
                        totals[k] += v
                        coverage[k] += 1
            elif not result:
                start_only += 1
            elif not result.get('rejection'):
                unresolved += 1
            reject = mapping(result.get('rejection'))
            outcome = status(reject.get('reason')) or status(reject.get('cause')) or (outcome if not reject else 'request_rejected')
            finish = status(u.get('finish'))
            generation = mapping(u.get('generation_timing'))
            out['events'].append(event(f'model/{session}/{n}', 'model_request', session=session, attempt=n, status=outcome,
                 at_ms=stamp, duration_ms=num(u.get('wall_ms')), finish=finish, usage_status=settlement,
                 failure=outcome in FAILURES or finish == 'length' or settlement == 'usage_uncertain',
                 first_delta_ms=num(generation.get('first_delta_ms')), last_delta_ms=num(generation.get('last_delta_ms')),
                 input_reserved=num(u.get('input_reserved')), output_reserved=num(u.get('output_reserved')),
                 ledger_rmb=num(mapping(u.get('api_cost')).get('total_charged_rmb')), **actual))
        if count >= MAX_MODEL_ROWS:
            break
    if count:
        out['resources'].update(requests=settled, model_records=count, unresolved_requests=unresolved, requests_without_result=start_only,
                                usage_coverage=coverage,
                                **{k: totals[k] if coverage[k] else None for k in totals})
    return count


def collect_terminal(out, root, settlement):
    if settlement:
        out['status'] = status(settlement.get('status')) or 'settlement_recorded'
        usage = mapping(settlement.get('model_usage'))
        settled = mapping(usage.get('settled'))
        costs = mapping(settled.get('fee_estimate_rmb'))
        node = mapping(settlement.get('worker_cost'))
        ledger = mapping(settlement.get('api_cost'))
        resources = dict(wall_ms=settlement.get('elapsed_ms'), node_ms=node.get('charged_node_ms', settlement.get('node_ms')),
                         settled_node_ms=node.get('settled_node_ms'), reserved_node_ms=node.get('unsettled_node_reservation_ms'),
                         ledger_rmb=ledger.get('total_charged_rmb'), ledger_limit_rmb=ledger.get('limit_rmb'),
                         ledger_outstanding_rmb=ledger.get('outstanding_reservation_rmb'), input_tokens=settled.get('input_tokens'),
                         output_tokens=settled.get('output_tokens'), reasoning_tokens=settled.get('reported_reasoning_tokens'),
                         cache_hit_tokens=settled.get('reported_cache_hit_tokens'), cache_miss_tokens=settled.get('reported_cache_miss_tokens'),
                         requests=settled.get('requests'), unresolved_requests=mapping(usage.get('unresolved')).get('requests'),
                         fee_idle=mapping(costs.get('idle')).get('lower'), fee_peak=mapping(costs.get('peak')).get('upper'))
        out['resources'].update({k: v for k, raw in resources.items() if (v := num(raw)) is not None}, invoice_verified=False)
    terminal = read_json(safe(root, 'run', 'result.json'), cap=16 << 20)
    out['stop_cause'] = status(terminal.get('stop_cause'))
    if out['status'] == 'incomplete' and out['stop_cause'] == 'operator_pause_after_segment':
        out['status'] = 'paused'
    if settlement:
        out['events'].append(event('run/settlement', 'run_settlement', status=out['status'], cause=out['stop_cause'],
                                   wall_ms=num(settlement.get('elapsed_ms')),
                                   failure=(out['stop_cause'] in FAILURES or out['status'] in FAILURES or out['status'] == 'incomplete')))
    for segment in terminal.get('segments', []) if isinstance(terminal.get('segments'), list) else []:
        if not isinstance(segment, dict) or (session := num(segment.get('segment'))) is None:
            continue
        report = mapping(segment.get('report'))
        h = pin(report.get('snapshot'))
        if h:
            out['events'].append(event(f'pi/{session}/attachment', 'session_harness_attached', session=session, harness=h))
        pi_rows = report.get('pi_tool_events')
        if not isinstance(pi_rows, list):
            continue
        if len(pi_rows) > 2000:
            out['notices'].append(f'Pi tool spans for session {session} capped at 2,000 boundaries.')
        opened = {}
        for index, record in enumerate(pi_rows[:2000]):
            record = mapping(record)
            tool, name, hashed = record.get('tool'), record.get('event'), pin(record.get('call_sha256'))
            if (not allowed(tool, TOOLS) or not hashed or (stamp := num(record.get('utc_ns'))) is None
                    or stamp / 1e6 > MAX_EPOCH_MS):
                continue
            if name == 'tool_execution_start':
                opened[hashed] = stamp
            elif name == 'tool_execution_end' and (start := opened.pop(hashed, None)) is not None and stamp >= start:
                out['events'].append(event(f'pi/{session}/{index}', 'pi_tool', session=session, operation=tool, at_ms=start/1e6,
                                           duration_ms=(stamp-start)/1e6, evidence=hashed))


def collect_operator_measurements(out, root, seen):
    """Project the host operator's optional sidecar, bound to this approval.

    The sidecar lives next to the run root and never inherits its resource clock.
    """
    sidecar = read_json(safe(root.parent, root.name + '.observatory-operator.json'), cap=1 << 20)
    records = sidecar.get('measurements')
    if (sidecar.get('schema') != 'ee-observatory-operator-v1' or sidecar.get('run') != out['id']
            or not out['source_ref'] or sidecar.get('approval_sha256') != out['source_ref']
            or not out['baseline'] or not isinstance(records, list) or len(records) > 100):
        return
    reg_doc = read_json(safe(root, 'registration.json'))
    scoring_cfg = mapping(reg_doc.get('business_scoring'))
    run_weights = scoring_cfg.get('weight_percent') or weights_for(scoring_cfg.get('version'))
    expected_keys = set(run_weights)
    published = {point['id'] for point in out['points']}
    for row in map(mapping, records):
        engine, receipt, build, quality, ref = (pin(row.get(key)) for key in ('engine', 'timing', 'build', 'quality', 'reference'))
        case_results = mapping(row.get('cases'))
        if (not all((engine, receipt, build, quality, ref)) or receipt in published or receipt == ref
                or engine not in seen or engine == out['baseline'] or row.get('reference_engine') != out['baseline']
                or row.get('evidence_origin') != 'operator_replay' or row.get('verdict') != 'measured'
                or row.get('weight_audit') != 'pending_if_gain'
                or not REPLAY_CASES <= case_results.keys() or any(v != 'pass' for v in case_results.values())):
            continue
        scene_ratios = ratios(row.get('ratios'))
        reported = num(row.get('weighted_score'))
        if set(scene_ratios) != expected_keys or min(scene_ratios.values()) <= 0 or reported is None:
            continue
        score = weighted_score(scene_ratios, run_weights)
        if not isclose(score, reported, rel_tol=1e-9):
            continue
        index = len(out['points']) + 1
        out['points'].append(dict(id=receipt, engine=engine, reference=ref, iteration=seen[engine], index=index,
                                  build=build, aggregate=score, aggregate_kind='weighted_score', ratios=scene_ratios,
                                  scenes={}, reference_scenes={}, provisional=True, known_quality=True, quality=quality,
                                  origin='operator_replay'))
        out['events'].append(event(f'operator/{receipt}', 'operator_measurement', 'verified', engine=engine,
                                   evidence=receipt, point_id=receipt, point_index=index, iteration=seen[engine],
                                   build=build, status='observed'))
        published.add(receipt)


TIMELINE_KINDS = frozenset(('pause', 'resume', 'infrastructure_change', 'infrastructure_fault'))
TIMELINE_REASONS = frozenset(('infrastructure_repair', 'worker_fault', 'operator_pause', 'unplanned_outage',
                              'generation_truncated', 'transport_failure', 'network_failure'))


def annotate_elapsed(out, root):
    """Optional trusted operator ledger, outside the controller's output directory.

    Ordinary checkpoint handoffs and unstamped incidents are never assumed to be
    pauses. Missing/invalid ledgers leave the effective-time axis unavailable.
    """
    path = safe(root.parent, root.name + '.observatory-timing.json')
    source = read_json(path, cap=1 << 20)
    rows = source.get('events')
    if (source.get('schema') != 'ee-observatory-timing-v1' or not isinstance(rows, list)
            or len(rows) > 4096 or not out['source_ref'] or source.get('approval_sha256') != out['source_ref']):
        return
    start, previous = None, -1
    ranges, projected = [], []
    for index, raw in enumerate(rows, 1):
        row = mapping(raw)
        kind, wall, reason = allowed(row.get('kind'), TIMELINE_KINDS), num(row.get('wall_ms')), allowed(row.get('cause'), TIMELINE_REASONS)
        infra = pin(row.get('infrastructure_sha256'))
        if kind is None or type(wall) is not int or wall < previous or (kind == 'infrastructure_change' and infra is None):
            return
        if kind == 'pause':
            if start is not None or reason is None:
                return
            start = wall
        elif kind == 'resume':
            if start is None:
                return
            ranges.append((start, wall))
            start = None
        previous = wall
        projected.append(event(f'annotations/{index}', kind, wall_ms=wall, cause=reason,
                               evidence=infra, failure=kind == 'infrastructure_fault'))
    if start is not None:
        ranges.append((start, None))

    def adjusted(wall):
        return wall - sum(max(0, (min(wall, end) if end is not None else wall)-begin) for begin, end in ranges)

    out['events'].extend(projected)
    for reading in out['points'] + out['events']:
        values = reading.get('resources', reading)
        if (wall := values.get('wall_ms')) is not None:
            values['effective_ms'] = adjusted(wall)
    if (wall := out['resources'].get('wall_ms')) is not None:
        out['resources']['effective_ms'] = adjusted(wall)
    out['notices'].append('Effective time excludes only explicitly recorded pause intervals; unpaused faults remain included.')


_CONF_VERSIONS = frozenset(('legacy-independent-cold-v1', 'certified-overlay-final-sampling-v1'))
_CONF_CERTS = frozenset(('independent_cold_only', 'runtime_reuse_over_certified_cold'))
_CONF_SAMPLING = frozenset(('historical_and_final', 'final_nomination_only'))
_CONF_REPLAY = frozenset(('full',))


def confirmation_policy_proj(raw):
    cfg = mapping(raw)
    ver = allowed(cfg.get('version'), _CONF_VERSIONS)
    if not ver:
        return None
    out = {'version': ver}
    if (bc := allowed(cfg.get('build_certification'), _CONF_CERTS)):
        out['build_certification'] = bc
    if (st := allowed(cfg.get('sampling_trigger'), _CONF_SAMPLING)):
        out['sampling_trigger'] = st
    if (rm := allowed(cfg.get('replay_mode'), _CONF_REPLAY)):
        out['replay_mode'] = rm
    return out


def _short_proto(ver):
    if not isinstance(ver, str) or not ver:
        return 'legacy'
    if ver.startswith('workbuddy-agent-serving-'):
        return ver.removeprefix('workbuddy-agent-serving-')
    return ver


def _short_conf(ver):
    if ver == 'certified-overlay-final-sampling-v1':
        return 'layered-cert-v1'
    if ver == 'legacy-independent-cold-v1':
        return 'legacy-cold-v1'
    return ver or 'legacy-cold-v1'


def stitch_runs(snapshots, *, lineage_id='all-lineage', label='ALL RUNS (CONTINUOUS LINEAGE)'):
    """Build a continuous, deduplicated cross-run snapshot with protocol/policy switch markers.

    Guarantees:
    - Never double-counts inherited measurements or GPU/token/cost resources across runs.
    - Deduplicates Engine versions across runs while preserving parent lineage.
    - Explicitly marks scoring protocol switches (e.g. v3 -> v3.1 -> v3.2) and
      confirmation/sampling policy switches on all numeric x-axes.
    """
    out = empty(lineage_id, label, 'controller')
    valid = [s for s in snapshots if isinstance(s, dict) and s.get('status') != 'scope_not_supported']
    if not valid:
        out['notices'].append('No eligible controller runs to stitch.')
        return out

    out['is_continuous_lineage'] = True
    out['lineage_runs'] = [s['id'] for s in valid]
    out['transitions'] = []
    out['run_breakdown'] = []

    seen_engines = {}  # engine_id -> global iteration
    seen_points = set()
    sum_keys = (
        'wall_ms', 'effective_ms', 'settled_node_ms', 'node_ms', 'reserved_node_ms',
        'input_tokens', 'output_tokens', 'reasoning_tokens', 'cache_hit_tokens', 'cache_miss_tokens',
        'requests', 'unresolved_requests', 'ledger_rmb', 'fee_idle', 'fee_peak', 'model_records',
    )
    totals = {k: 0.0 for k in sum_keys}
    known = {k: False for k in sum_keys}
    offsets = {k: 0.0 for k in ('wall_ms', 'effective_ms', 'node_ms', 'input_tokens', 'output_tokens', 'ledger_rmb')}
    prev_snap = None
    event_seq = 0
    build_meta = {}
    confirmed_builds, nominated_engines, nominated_builds = set(), set(), set()
    latest_delivery = None

    for run_idx, snap in enumerate(valid):
        rid = snap['id']
        scoring_ver = (mapping(snap.get('scoring')).get('version')) or None
        conf_ver = (mapping(snap.get('confirmation_policy')).get('version')) or 'legacy-independent-cold-v1'
        res = mapping(snap.get('resources'))

        # Emit transition marker between consecutive runs before adding next run's points
        if prev_snap is not None:
            prev_rid = prev_snap['id']
            prev_scoring = (mapping(prev_snap.get('scoring')).get('version')) or None
            prev_conf = (mapping(prev_snap.get('confirmation_policy')).get('version')) or 'legacy-independent-cold-v1'
            scoring_changed = prev_scoring != scoring_ver
            conf_changed = prev_conf != conf_ver
            parts = []
            if scoring_changed:
                parts.append(f'{_short_proto(prev_scoring)} → {_short_proto(scoring_ver)}')
            if conf_changed:
                parts.append(f'{_short_conf(prev_conf)} → {_short_conf(conf_ver)}')
            if not parts:
                parts.append(f'Resume: {rid}')
            t_kind = 'protocol_switch' if (scoring_changed or conf_changed) else 'run_handoff'
            # Place index transition halfway between last point of previous run and first point of next run
            next_index_x = len(out['points']) + 0.5
            marker = {
                'id': f'transition/{run_idx}',
                'kind': t_kind,
                'label': ' · '.join(parts),
                'from_run': prev_rid,
                'to_run': rid,
                'from_scoring': prev_scoring,
                'to_scoring': scoring_ver,
                'from_confirmation_policy': prev_conf,
                'to_confirmation_policy': conf_ver,
                'index': next_index_x,
                'wall_ms': offsets['wall_ms'],
                'effective_ms': offsets['effective_ms'] if known['effective_ms'] else None,
                'node_ms': offsets['node_ms'],
                'input_tokens': offsets['input_tokens'],
                'output_tokens': offsets['output_tokens'],
                'ledger_rmb': offsets['ledger_rmb'],
            }
            out['transitions'].append(marker)
            event_seq += 1
            out['events'].append(event(
                f'lineage/transition/{run_idx}', 'protocol_transition', 'verified',
                status='admitted', sequence=event_seq, wall_ms=offsets['wall_ms'],
                from_scoring=prev_scoring, to_scoring=scoring_ver,
                to_confirmation_policy=conf_ver, source_run=rid,
            ))

        if snap.get('baseline') and out['baseline'] is None:
            out['baseline'] = snap['baseline']

        new_engines = 0
        for v in (snap.get('versions') or []):
            eid = pin(v.get('id'))
            if not eid:
                continue
            parent = pin(v.get('parent'))
            is_new = eid not in seen_engines
            if is_new:
                new_engines += 1
            idx_v = engine_version(out, seen_engines, eid, parent)
            if is_new and idx_v is not None and idx_v < len(out['versions']):
                for mk in ('identical_to_parent', 'changed_file_count_vs_parent'):
                    if mk in v:
                        out['versions'][idx_v][mk] = v[mk]
        snap_bm, snap_conf, snap_nom_eng, snap_nom_bld = _extract_snapshot_authority(snap)
        for bld_k, bm_v in snap_bm.items():
            build_meta.setdefault(bld_k, {}).update(bm_v)
        confirmed_builds.update(snap_conf)
        nominated_engines.update(snap_nom_eng)
        nominated_builds.update(snap_nom_bld)
        if snap.get('delivery'):
            latest_delivery = snap['delivery']

        new_points = 0
        for pt in (snap.get('points') or []):
            pid = pt.get('id')
            if not pid or pid in seen_points:
                continue
            seen_points.add(pid)
            new_points += 1
            eid = pt['engine']
            global_iter = engine_version(out, seen_engines, eid)
            pt_res = dict(mapping(pt.get('resources')))
            adj_res = dict(pt_res)
            for rk in ('wall_ms', 'effective_ms', 'node_ms', 'input_tokens', 'output_tokens', 'ledger_rmb'):
                val = num(pt_res.get(rk))
                if val is not None:
                    adj_res[rk] = offsets[rk] + val
            stitched_pt = dict(
                pt,
                index=len(out['points']) + 1,
                iteration=global_iter,
                resources=adj_res,
                source_run=rid,
                recorded_scoring=scoring_ver,
                recorded_confirmation_policy=conf_ver,
            )
            out['points'].append(stitched_pt)
            event_seq += 1
            out['events'].append(event(
                f'lineage/{rid}/{pid[:12]}', 'comparison', 'verified',
                engine=eid, evidence=pid, build=pt.get('build'), pair=pt.get('pair'),
                point_id=pid, point_index=stitched_pt['index'], iteration=global_iter,
                wall_ms=adj_res.get('wall_ms'), status='observed', sequence=event_seq,
                source_run=rid,
            ))

        # Accumulate per-run fresh resource totals (each run only counts its own worker_settled/model rows)
        run_wall = num(res.get('wall_ms'))
        if run_wall is None:
            pt_walls = [num(mapping(p.get('resources')).get('wall_ms')) for p in (snap.get('points') or [])]
            pt_walls = [w for w in pt_walls if w is not None]
            run_wall = max(pt_walls) if pt_walls else 0.0
        run_node = num(res.get('node_ms'))
        if run_node is None:
            run_node = num(res.get('settled_node_ms')) or 0.0

        for k in sum_keys:
            val = num(res.get(k))
            if val is not None:
                totals[k] += val
                known[k] = True
        offsets['wall_ms'] += run_wall or 0.0
        offsets['effective_ms'] += (num(res.get('effective_ms')) if num(res.get('effective_ms')) is not None else (run_wall or 0.0))
        offsets['node_ms'] += run_node or 0.0
        offsets['input_tokens'] += num(res.get('input_tokens')) or 0.0
        offsets['output_tokens'] += num(res.get('output_tokens')) or 0.0
        offsets['ledger_rmb'] += num(res.get('ledger_rmb')) or 0.0

        out['run_breakdown'].append({
            'id': rid,
            'status': snap.get('status'),
            'scoring_version': scoring_ver,
            'confirmation_policy': conf_ver,
            'wall_ms': run_wall,
            'node_ms': run_node,
            'input_tokens': num(res.get('input_tokens')),
            'output_tokens': num(res.get('output_tokens')),
            'requests': num(res.get('requests')),
            'ledger_rmb': num(res.get('ledger_rmb')),
            'points_count': new_points,
            'new_engines_count': new_engines,
        })
        prev_snap = snap

    latest = valid[-1]
    out['status'] = latest.get('status', 'no_terminal_receipt')
    out['stop_cause'] = latest.get('stop_cause')
    out['source_ref'] = latest.get('source_ref')
    out['scoring'] = latest.get('scoring')
    out['confirmation_policy'] = latest.get('confirmation_policy')
    out['active_harness'] = latest.get('active_harness')
    out['loaded_harness'] = latest.get('loaded_harness')
    out['delivery'] = latest.get('delivery') or latest_delivery
    out['has_trace_content'] = any(s.get('has_trace_content') for s in valid)
    out['limits'] = dict(mapping(latest.get('limits')))
    for k in sum_keys:
        if known[k]:
            val = totals[k]
            out['resources'][k] = int(round(val)) if k not in ('ledger_rmb', 'fee_idle', 'fee_peak') else round(val, 6)
    if offsets['wall_ms'] > 0:
        out['resources']['wall_ms'] = int(round(offsets['wall_ms']))
    if offsets['node_ms'] > 0:
        out['resources']['node_ms'] = int(round(offsets['node_ms']))
    out['build_summaries'] = compute_build_summaries(
        out['points'], out['scoring'],
        build_meta=build_meta, confirmed_builds=confirmed_builds,
        nominated_engines=nominated_engines, nominated_builds=nominated_builds,
    )
    _attach_parent_deltas(out, build_meta)
    _annotate_certification_tiers(
        out, confirmed_builds=confirmed_builds,
        nominated_engines=nominated_engines, nominated_builds=nominated_builds,
    )
    out['notices'].append(
        f'Continuous lineage stitched across {len(valid)} runs ({", ".join(s["id"] for s in valid)}); '
        'duplicate inherited receipts and resources are excluded.'
    )
    return out
