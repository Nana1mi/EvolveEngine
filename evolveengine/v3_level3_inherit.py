"""Trusted-host cross-run receipt verification, inheritance, and offline rescoring.

Reads archived prior runs strictly read-only (`trajectory.sqlite3` + `weight-audit/rejections`),
cryptographically verifies every content-addressed engine and WorkerResult object, validates
frozen E0 / workload / environment bindings, recomputes comparisons from raw WorkerResult data
under the target scoring protocol, preserves all negative outcomes (sampling rejections, weight
rejections, workload drift, replay mismatches), and never mutates prior run ledgers.
"""
from contextlib import closing
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import sqlite3
from urllib.parse import quote

from . import v3_level3_policy as conf_policy
from . import v3_level3_scoring as business
from . import v3_level3_weight_audit as weights
from .schema import digest as journal_digest
from .v3_harness import canonical, digest


class InheritedEvidenceTamperError(ValueError):
    """Raised when an archived prior run contains tampered or conflicting cryptographic evidence."""


SUPPLEMENTAL_DIAGNOSTICS_SCHEMA = 'level3-supplemental-sampling-diagnostics-v1'
_SAMPLING_DIAG_KEYS = (
    'status',
    'phase',
    'failure_type',
    'timeout_seconds',
    'observed_samples',
    'error_summary',
    'error_artifact',
    'supplemental_diagnostic',
    'supplemental_from_run',
    'supplemental_sha256',
)
_MAX_SUPPLEMENTAL_FILE_BYTES = 1 << 20
_MAX_SUPPLEMENTAL_LOG_BYTES = 32 * 1024


def _merge_sample_screen(screens: dict, key: tuple, report: dict) -> None:
    """Merge sampling screen records without ever downgrading a rejection or laundering an attempt."""
    existing = screens.get(key)
    if existing is None:
        screens[key] = dict(report)
        return
    old_dec = existing.get('decision')
    new_dec = report.get('decision')
    if old_dec == 'different':
        return
    if new_dec == 'different':
        screens[key] = dict(report)
        return
    if old_dec == 'incomplete' and new_dec == 'incomplete':
        merged = dict(existing)
        receipts = list(existing.get('receipts') or [])
        for r in report.get('receipts') or []:
            if r not in receipts:
                receipts.append(r)
        merged['receipts'] = receipts
        for k in _SAMPLING_DIAG_KEYS:
            if k in report and report[k] is not None and (k not in merged or merged[k] is None or report.get('supplemental_diagnostic')):
                merged[k] = report[k]
        screens[key] = merged
        return
    if old_dec in (None, 'incomplete') and new_dec in ('pass', 'inconclusive'):
        screens[key] = dict(report)


def _load_supplemental_diagnostics(root: Path, run_id: str, run_receipts: dict, *, strict_tamper: bool = True) -> list[dict]:
    """Verify optional read-only supplemental sampling diagnostics bound to immutable historical receipts."""
    candidates = [_run_subdir(root) / 'supplemental-diagnostics.json']
    if candidates[0].parent != root:
        candidates.append(root / 'supplemental-diagnostics.json')
    target = None
    for cand in candidates:
        if cand.is_symlink():
            if strict_tamper:
                raise InheritedEvidenceTamperError(f'{run_id}: supplemental-diagnostics.json is a symlink')
            return []
        if cand.is_file():
            target = cand
            break
    if target is None:
        return []
    try:
        raw = target.read_bytes()
    except OSError as exc:
        if strict_tamper:
            raise InheritedEvidenceTamperError(f'{run_id}: unreadable supplemental-diagnostics.json') from exc
        return []
    if len(raw) > _MAX_SUPPLEMENTAL_FILE_BYTES:
        if strict_tamper:
            raise InheritedEvidenceTamperError(f'{run_id}: supplemental-diagnostics.json exceeds size cap')
        return []
    try:
        doc = json.loads(raw.decode('utf-8'))
    except (UnicodeDecodeError, ValueError) as exc:
        if strict_tamper:
            raise InheritedEvidenceTamperError(f'{run_id}: invalid JSON in supplemental-diagnostics.json') from exc
        return []
    if not isinstance(doc, dict) or doc.get('schema') != SUPPLEMENTAL_DIAGNOSTICS_SCHEMA or not isinstance(doc.get('entries'), list):
        if strict_tamper:
            raise InheritedEvidenceTamperError(f'{run_id}: invalid supplemental-diagnostics.json schema')
        return []

    verified: list[dict] = []
    for idx, entry in enumerate(doc['entries']):
        def _fail(msg: str):
            if strict_tamper:
                raise InheritedEvidenceTamperError(f'{run_id}: supplemental diagnostic #{idx}: {msg}')
        if not isinstance(entry, dict):
            _fail('entry is not a dict')
            continue
        ev = entry.get('evidence')
        orig_sha = entry.get('original_receipt_sha256')
        if not (_is_hex64(ev) and _is_hex64(orig_sha)):
            _fail('invalid evidence or original_receipt_sha256')
            continue
        wr = run_receipts.get(ev)
        if wr is None:
            _fail(f'evidence {ev} not found in immutable trajectory')
            continue
        actual_sha = digest(canonical(asdict(wr)))
        if actual_sha != orig_sha:
            _fail(f'original_receipt_sha256 mismatch for {ev}')
            continue
        ch = wr.data.get('challenge') if isinstance(wr.data, dict) else None
        if wr.operation != 'develop_quality' or wr.status != 'insufficient_evidence' or not isinstance(ch, dict) or wr.build is None:
            _fail(f'receipt {ev} is not an insufficient_evidence sampling receipt')
            continue
        if entry.get('engine') != wr.engine or entry.get('build') != wr.build or entry.get('milestone') != ch.get('milestone'):
            _fail(f'engine/build/milestone mismatch for {ev}')
            continue
        pub_text = entry.get('public_log_text')
        err_art = entry.get('error_artifact')
        if not isinstance(pub_text, str) or len(pub_text.encode('utf-8')) > _MAX_SUPPLEMENTAL_LOG_BYTES or not _is_hex64(err_art):
            _fail(f'invalid public_log_text or error_artifact for {ev}')
            continue
        if digest(pub_text.encode('utf-8')) != err_art:
            _fail(f'public_log_text digest does not match error_artifact for {ev}')
            continue
        phase = entry.get('phase')
        failure_type = entry.get('failure_type')
        observed_samples = entry.get('observed_samples')
        error_summary = entry.get('error_summary')
        timeout_seconds = entry.get('timeout_seconds')
        if (not isinstance(phase, str) or not phase
                or not isinstance(failure_type, str) or not failure_type
                or type(observed_samples) is not int or observed_samples < 0
                or not isinstance(error_summary, str) or not error_summary
                or (timeout_seconds is not None and (type(timeout_seconds) is not int or timeout_seconds <= 0))):
            _fail(f'malformed diagnostic fields for {ev}')
            continue
        norm = dict(
            evidence=ev,
            original_receipt_sha256=orig_sha,
            engine=wr.engine,
            build=wr.build,
            milestone=ch['milestone'],
            status='insufficient_evidence',
            phase=phase,
            failure_type=failure_type,
            observed_samples=observed_samples,
            error_summary=error_summary,
            error_artifact=err_art,
            public_log_text=pub_text,
            from_run=run_id,
            entry_sha256=digest(canonical(entry)),
        )
        if timeout_seconds is not None:
            norm['timeout_seconds'] = timeout_seconds
        verified.append(norm)
    return verified


def _is_hex64(value) -> bool:
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _open_ro_sqlite(path: Path) -> sqlite3.Connection | None:
    if not path.is_file() or path.is_symlink():
        return None
    try:
        uri = f"file:{quote(str(path.resolve()))}?mode=ro&immutable=0"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.execute('PRAGMA query_only = ON')
        return conn
    except sqlite3.Error:
        return None


def _run_subdir(root: Path) -> Path:
    sub = root / 'run'
    return sub if sub.is_dir() and not sub.is_symlink() else root


def _read_weight_rejections(root: Path) -> set[tuple[str, str]]:
    rejected: set[tuple[str, str]] = set()
    for base in (root / 'weight-audit' / 'rejections', _run_subdir(root) / 'weight-audit' / 'rejections'):
        if not base.is_dir() or base.is_symlink():
            continue
        for eng_dir in sorted(base.iterdir()):
            if not eng_dir.is_dir() or eng_dir.is_symlink() or not _is_hex64(eng_dir.name):
                continue
            for bfile in sorted(eng_dir.iterdir()):
                if bfile.is_file() and not bfile.is_symlink() and _is_hex64(bfile.name):
                    rejected.add((eng_dir.name, bfile.name))
    return rejected


@dataclass
class InheritedEvidenceBundle:
    prior_runs: list[str] = field(default_factory=list)
    target_scoring_version: str = ''
    target_confirmation_policy: str = conf_policy.LEGACY_CONFIRMATION_POLICY
    engines: dict = field(default_factory=dict)  # engine_id -> engine obj
    engine_order: list[str] = field(default_factory=list)
    parents: dict = field(default_factory=dict)  # engine_id -> list[parent_id]
    receipts: dict = field(default_factory=dict)  # evidence -> WorkerResult
    receipt_meta: dict = field(default_factory=dict)  # evidence -> {from_run, original_scoring, sha256}
    job_rows: list[dict] = field(default_factory=list)  # chronological inherited job rows (node_ms=0)
    sample_screens: dict = field(default_factory=dict)  # (engine, build, milestone) -> report dict
    weight_rejections: set = field(default_factory=set)  # {(engine, build), ...}
    skipped_receipts: list[dict] = field(default_factory=list)
    rescore_summary: list[dict] = field(default_factory=list)
    preferred_builds: dict = field(default_factory=dict)  # engine_id -> build WorkerResult
    supplemental_diagnostics: list[dict] = field(default_factory=list)


def _reconstruct_worker_result(obj: dict):
    from .v3_level3_run import WorkerResult
    required = {'engine', 'operation', 'status', 'node_ms', 'build', 'evidence', 'data'}
    if not isinstance(obj, dict) or not required <= obj.keys():
        raise InheritedEvidenceTamperError('malformed level3_worker_result object')
    if not _is_hex64(obj['engine']) or not _is_hex64(obj['evidence']):
        raise InheritedEvidenceTamperError('invalid engine or evidence digest in archived WorkerResult')
    if type(obj['node_ms']) is not int or obj['node_ms'] < 0:
        raise InheritedEvidenceTamperError('invalid node_ms in archived WorkerResult')
    if obj['build'] is not None and not _is_hex64(obj['build']):
        raise InheritedEvidenceTamperError('invalid build digest in archived WorkerResult')
    if not isinstance(obj['data'], dict):
        raise InheritedEvidenceTamperError('invalid data payload in archived WorkerResult')
    return WorkerResult(
        engine=obj['engine'],
        operation=obj['operation'],
        status=obj['status'],
        node_ms=obj['node_ms'],
        build=obj['build'],
        evidence=obj['evidence'],
        data=obj['data'],
    )


def load_inherited_evidence(
    prior_run_roots,
    *,
    contract,
    frozen_e0_references: dict,
    target_score_policy: dict,
    confirmation_policy=None,
    expected_environment_sha256: str | None = None,
    weight_audit: str | None = None,
    strict_tamper: bool = True,
) -> InheritedEvidenceBundle:
    """Verify and import valid receipts across an ordered chain of prior runs and rescore offline."""
    from .v3_level3_run import compare_dev

    policy = business.resolve_policy(target_score_policy)
    cpolicy = conf_policy.resolve_confirmation_policy(confirmation_policy)
    target_ver = policy['version']
    expected_workload = policy.get('timing_workload_sha256')
    expected_corpus = policy.get('chat_corpus_sha256')
    replay_floors = policy.get('replay_audit_floors')

    bundle = InheritedEvidenceBundle(
        target_scoring_version=target_ver,
        target_confirmation_policy=cpolicy['version'],
    )
    e0_obj = contract.from_args({'files': {}})
    bundle.engines[e0_obj.digest] = e0_obj
    bundle.engine_order.append(e0_obj.digest)
    bundle.parents[e0_obj.digest] = []

    valid_builds: dict[tuple[str, str], object] = {}  # (engine, build_ev) -> WorkerResult
    valid_qualities: dict[tuple[str, str], object] = {}  # (engine, build_ev) -> WorkerResult
    seen_measure_pairs: set[tuple[str, str, int]] = set()
    # Track original recorded summaries per (run_id, engine, build) for auditability
    orig_policies_by_run: dict[str, dict | None] = {}
    raw_jobs_by_run: dict[str, list[dict]] = {}
    frozen_rows = [dict(asdict(wr), frozen_e0=True) for _, wr in sorted(frozen_e0_references.items())]

    for raw_root in prior_run_roots or ():
        root = Path(raw_root).resolve()
        run_id = root.name
        rdir = _run_subdir(root)
        db_path = rdir / 'trajectory.sqlite3'
        if not db_path.is_file() or db_path.is_symlink():
            bundle.skipped_receipts.append(dict(run_id=run_id, reason='missing_trajectory_sqlite'))
            continue

        bundle.prior_runs.append(run_id)
        bundle.weight_rejections.update(_read_weight_rejections(root))
        run_orig_jobs: list[dict] = []
        run_receipts: dict[str, object] = {}
        run_sampling_refs: dict[tuple, str] = {}

        with closing(_open_ro_sqlite(db_path)) as db:
            if db is None:
                bundle.skipped_receipts.append(dict(run_id=run_id, reason='unreadable_trajectory_sqlite'))
                continue

            # 1. Read & cryptographically verify all relevant content-addressed objects
            objects: dict[str, dict] = {}
            for oid, kind, content_raw in db.execute(
                "SELECT id, kind, content FROM objects WHERE kind IN ('level3_engine', 'level3_worker_result')"
            ):
                try:
                    content = json.loads(content_raw)
                except ValueError as exc:
                    if strict_tamper:
                        raise InheritedEvidenceTamperError(f'{run_id}: corrupt JSON in object {oid}') from exc
                    continue
                if journal_digest({'kind': kind, 'content': content}) != oid:
                    if strict_tamper:
                        raise InheritedEvidenceTamperError(f'{run_id}: content hash mismatch on {kind} {oid}')
                    bundle.skipped_receipts.append(dict(run_id=run_id, object_id=oid, kind=kind, reason='object_hash_mismatch'))
                    continue
                objects[oid] = content

            # 2. Read ordered events
            orig_policy = None
            dispatch_events: list[dict] = []
            for _, ev_id, content_raw in db.execute("SELECT ordinal, id, content FROM events ORDER BY ordinal"):
                try:
                    ev = json.loads(content_raw)
                except ValueError as exc:
                    if strict_tamper:
                        raise InheritedEvidenceTamperError(f'{run_id}: corrupt event JSON {ev_id}') from exc
                    continue
                if ev_id == 'business_scoring/policy' and isinstance(ev, dict):
                    orig_policy = ev
                elif ev_id.startswith('dispatch/') and isinstance(ev, dict):
                    dispatch_events.append(ev)

            orig_scoring_ver = (orig_policy or {}).get('version')
            orig_policies_by_run[run_id] = orig_policy

            # 3. Pass 1: Verify & register engines in chronological order
            for ev in dispatch_events:
                if ev.get('operation') != 'engine_registered':
                    continue
                eid = ev.get('engine')
                src_oid = ev.get('source_object')
                parent = ev.get('parent')
                if src_oid not in objects:
                    if strict_tamper:
                        raise InheritedEvidenceTamperError(f'{run_id}: missing source object {src_oid} for engine {eid}')
                    continue
                eng_obj = contract.from_args(objects[src_oid])
                if eng_obj.digest != eid:
                    if strict_tamper:
                        raise InheritedEvidenceTamperError(f'{run_id}: engine digest mismatch {eid} != {eng_obj.digest}')
                    continue
                if eid not in bundle.engines:
                    bundle.engines[eid] = eng_obj
                    bundle.engine_order.append(eid)
                p_list = bundle.parents.setdefault(eid, [])
                if isinstance(parent, str) and parent not in p_list:
                    p_list.append(parent)

            # 4. Pass 2: Extract settled WorkerResult receipts + negative scoring statuses + milestone sampling
            settled_order: list[tuple[object, dict]] = []
            mismatch_by_ev: dict[str, str] = {}
            for ev in dispatch_events:
                op = ev.get('operation')
                if op == 'worker_settled':
                    res_oid = ev.get('result_object')
                    ev_id = ev.get('evidence')
                    if res_oid not in objects:
                        if strict_tamper:
                            raise InheritedEvidenceTamperError(f'{run_id}: missing result object {res_oid} for receipt {ev_id}')
                        continue
                    wr = _reconstruct_worker_result(objects[res_oid])
                    if ev_id is not None and wr.evidence != ev_id:
                        if strict_tamper:
                            raise InheritedEvidenceTamperError(f'{run_id}: worker_settled evidence mismatch {ev_id} != {wr.evidence}')
                        continue
                    settled_order.append((wr, ev))
                elif op == 'development_output_replay_mismatch' and isinstance(ev.get('candidate'), str):
                    mismatch_by_ev[ev['candidate']] = 'output_replay_mismatch'
                elif op == 'development_workload_drift' and isinstance(ev.get('candidate'), str):
                    mismatch_by_ev[ev['candidate']] = 'workload_drift'
                elif op == 'development_timed_output_mismatch' and isinstance(ev.get('candidate'), str):
                    mismatch_by_ev[ev['candidate']] = 'timed_output_mismatch'
                elif op == 'milestone_sampling':
                    eng = ev.get('engine')
                    bld = ev.get('build')
                    mark = ev.get('milestone')
                    decision = ev.get('decision')
                    if _is_hex64(eng) and _is_hex64(bld) and isinstance(mark, str) and isinstance(decision, str):
                        key = (eng, bld, mark)
                        report = dict(
                            protocol=ev.get('protocol'),
                            decision=decision,
                            receipts=list(ev.get('receipts') or []),
                            inherited_from_run=run_id,
                        )
                        for dk in _SAMPLING_DIAG_KEYS:
                            if dk in ev and ev[dk] is not None:
                                report[dk] = ev[dk]
                        _merge_sample_screen(bundle.sample_screens, key, report)

            # 5. Validate & import each settled WorkerResult
            for wr, _ev in settled_order:
                if wr.engine == e0_obj.digest:
                    # Live E0 is bootstrapped cleanly in the new run; skip prior E0 build/quality duplicates
                    continue
                if wr.engine not in bundle.engines:
                    bundle.skipped_receipts.append(dict(run_id=run_id, evidence=wr.evidence, operation=wr.operation, reason='unknown_engine'))
                    continue

                wr_sha = digest(canonical(asdict(wr)))
                existing_wr = bundle.receipts.get(wr.evidence)
                if existing_wr is not None:
                    if digest(canonical(asdict(existing_wr))) != wr_sha:
                        raise InheritedEvidenceTamperError(f'{run_id}: conflicting duplicate receipt identity {wr.evidence}')
                    # Exact duplicate receipt already imported from an earlier run; skip silently (no double-count)
                    continue

                if wr.operation == 'develop_build':
                    if wr.status != 'built' or wr.build is not None:
                        continue
                    env_sha = wr.data.get('environment_sha256')
                    if not _is_hex64(env_sha):
                        bundle.skipped_receipts.append(dict(run_id=run_id, evidence=wr.evidence, operation=wr.operation, reason='missing_environment_sha256'))
                        continue
                    if expected_environment_sha256 is not None and env_sha != expected_environment_sha256:
                        bundle.skipped_receipts.append(dict(
                            run_id=run_id, evidence=wr.evidence, operation=wr.operation,
                            reason='environment_sha256_mismatch',
                            observed_env=env_sha, expected_env=expected_environment_sha256,
                        ))
                        continue
                    bundle.receipts[wr.evidence] = wr
                    bundle.receipt_meta[wr.evidence] = dict(from_run=run_id, original_scoring=orig_scoring_ver, sha256=wr_sha)
                    valid_builds[(wr.engine, wr.evidence)] = wr
                    cert = conf_policy.evaluate_build_certification(
                        wr.engine, wr,
                        receipts=bundle.receipts, engines=bundle.engines, contract=contract,
                        confirmation_policy=cpolicy,
                    )
                    job_row = dict(
                        asdict(wr),
                        node_ms=0,
                        reserved_ms=0,
                        original_node_ms=wr.node_ms,
                        inherited=True,
                        inherited_from_run=run_id,
                        original_scoring_version=orig_scoring_ver,
                    )
                    if cert['certified']:
                        job_row['build_certification'] = cert
                    bundle.job_rows.append(job_row)
                    run_orig_jobs.append(dict(asdict(wr)))

                elif wr.operation == 'develop_quality':
                    # Preserve standalone milestone sampling receipts (challenge != None),
                    # including insufficient_evidence failures so incomplete looks are never lost or laundered.
                    if wr.data.get('challenge') is not None:
                        if wr.status in ('sampled', 'insufficient_evidence') and wr.build is not None:
                            bundle.receipts[wr.evidence] = wr
                            bundle.receipt_meta[wr.evidence] = dict(from_run=run_id, original_scoring=orig_scoring_ver, sha256=wr_sha)
                            run_receipts[wr.evidence] = wr
                            ch = wr.data['challenge']
                            bundle.job_rows.append(dict(
                                asdict(wr),
                                node_ms=0,
                                reserved_ms=0,
                                original_node_ms=wr.node_ms,
                                sampling_challenge=ch,
                                inherited=True,
                                inherited_from_run=run_id,
                                original_scoring_version=orig_scoring_ver,
                            ))
                            run_orig_jobs.append(dict(asdict(wr)))
                            mark = ch.get('milestone') if isinstance(ch, dict) else None
                            stage = ch.get('stage') if isinstance(ch, dict) else None
                            role = ch.get('role') if isinstance(ch, dict) else None
                            if wr.status == 'sampled' and role == 'reference' and isinstance(mark, str):
                                run_sampling_refs[(wr.engine, wr.build, mark, stage)] = wr.evidence
                            elif (wr.status == 'sampled' and role == 'trial' and isinstance(mark, str)
                                    and wr.data.get('decision') in ('pass', 'inconclusive', 'different')):
                                key = (wr.engine, wr.build, mark)
                                _merge_sample_screen(bundle.sample_screens, key, dict(
                                    protocol=wr.data.get('protocol') or 'milestone-sampling-two-look-v1',
                                    status='sampled',
                                    decision=wr.data['decision'],
                                    receipts=[r for r in (wr.data.get('reference'), wr.evidence) if isinstance(r, str)],
                                    inherited_from_run=run_id,
                                ))
                            elif wr.status == 'insufficient_evidence' and isinstance(mark, str):
                                key = (wr.engine, wr.build, mark)
                                ref_ev = run_sampling_refs.get((wr.engine, wr.build, mark, stage))
                                report = dict(
                                    protocol=wr.data.get('protocol') or 'milestone-sampling-two-look-v1',
                                    status='insufficient_evidence',
                                    decision='incomplete',
                                    receipts=[r for r in (ref_ev, wr.evidence) if isinstance(r, str)],
                                    inherited_from_run=run_id,
                                )
                                for dk in _SAMPLING_DIAG_KEYS:
                                    if dk in wr.data and wr.data[dk] is not None:
                                        report[dk] = wr.data[dk]
                                _merge_sample_screen(bundle.sample_screens, key, report)
                        continue
                    if wr.status != 'valid' or wr.build is None:
                        continue
                    if (wr.engine, wr.build) not in valid_builds:
                        bundle.skipped_receipts.append(dict(run_id=run_id, evidence=wr.evidence, operation=wr.operation, reason='unverified_parent_build'))
                        continue
                    if weight_audit and not wr.data.get('weight_observation'):
                        bundle.skipped_receipts.append(dict(run_id=run_id, evidence=wr.evidence, operation=wr.operation, reason='missing_weight_observation'))
                        continue
                    bundle.receipts[wr.evidence] = wr
                    bundle.receipt_meta[wr.evidence] = dict(from_run=run_id, original_scoring=orig_scoring_ver, sha256=wr_sha)
                    valid_qualities[(wr.engine, wr.build)] = wr
                    bundle.job_rows.append(dict(
                        asdict(wr),
                        node_ms=0,
                        reserved_ms=0,
                        original_node_ms=wr.node_ms,
                        inherited=True,
                        inherited_from_run=run_id,
                        original_scoring_version=orig_scoring_ver,
                    ))
                    run_orig_jobs.append(dict(asdict(wr)))

                elif wr.operation == 'develop_measure':
                    # Ignore non-scoring fast screens & stress tests
                    if wr.data.get('non_scoring') is True or wr.data.get('screen_mode') is True or wr.status == 'completed_non_scoring':
                        continue
                    if wr.build is None or (wr.engine, wr.build) not in valid_builds:
                        bundle.skipped_receipts.append(dict(run_id=run_id, evidence=wr.evidence, operation=wr.operation, reason='unverified_build'))
                        continue
                    if (wr.engine, wr.build) not in valid_qualities:
                        bundle.skipped_receipts.append(dict(run_id=run_id, evidence=wr.evidence, operation=wr.operation, reason='missing_quality'))
                        continue

                    # Preserve output replay mismatch failures so failed builds cannot be laundered!
                    if wr.status == 'output_replay_mismatch' or mismatch_by_ev.get(wr.evidence) == 'output_replay_mismatch':
                        bundle.receipts[wr.evidence] = wr
                        bundle.receipt_meta[wr.evidence] = dict(from_run=run_id, original_scoring=orig_scoring_ver, sha256=wr_sha)
                        bundle.job_rows.append(dict(
                            asdict(wr),
                            node_ms=0,
                            reserved_ms=0,
                            original_node_ms=wr.node_ms,
                            scoring_status='output_replay_mismatch',
                            inherited=True,
                            inherited_from_run=run_id,
                            original_scoring_version=orig_scoring_ver,
                        ))
                        continue

                    if wr.status != 'observed':
                        continue
                    if wr.data.get('timing_mode') != 'natural_eos' or wr.data.get('timing_workload_sha256') != expected_workload:
                        bundle.skipped_receipts.append(dict(run_id=run_id, evidence=wr.evidence, operation=wr.operation, reason='workload_mismatch'))
                        continue
                    if expected_corpus is not None and wr.data.get('chat_corpus_sha256') != expected_corpus:
                        bundle.skipped_receipts.append(dict(run_id=run_id, evidence=wr.evidence, operation=wr.operation, reason='chat_corpus_mismatch'))
                        continue

                    pair_idx = wr.data.get('measurement_pair')
                    if type(pair_idx) is not int or pair_idx not in frozen_e0_references:
                        bundle.skipped_receipts.append(dict(run_id=run_id, evidence=wr.evidence, operation=wr.operation, reason='unmatched_frozen_pair'))
                        continue
                    ref_wr = frozen_e0_references[pair_idx]
                    if wr.data.get('measurement_inputs_sha256') != ref_wr.data.get('measurement_inputs_sha256'):
                        bundle.skipped_receipts.append(dict(run_id=run_id, evidence=wr.evidence, operation=wr.operation, reason='e0_inputs_mismatch'))
                        continue

                    pair_key = (wr.engine, wr.build, pair_idx)
                    if pair_key in seen_measure_pairs:
                        bundle.skipped_receipts.append(dict(run_id=run_id, evidence=wr.evidence, operation=wr.operation, reason='duplicate_build_pair'))
                        continue

                    # Recompute comparison directly from raw frozen E0 + raw candidate WorkerResult (anti-tamper!)
                    try:
                        comparison = compare_dev(
                            ref_wr, wr,
                            replay_floors=replay_floors,
                            scoring_version=target_ver,
                        )
                    except ValueError as exc:
                        bundle.skipped_receipts.append(dict(run_id=run_id, evidence=wr.evidence, operation=wr.operation, reason=f'compare_failed:{exc}'))
                        continue

                    scoring_status = mismatch_by_ev.get(wr.evidence)
                    if not all(scene.get('comparable') for scene in (comparison.get('output_work') or {}).values()):
                        scoring_status = 'workload_drift'

                    bundle.receipts[wr.evidence] = wr
                    bundle.receipt_meta[wr.evidence] = dict(from_run=run_id, original_scoring=orig_scoring_ver, sha256=wr_sha)
                    seen_measure_pairs.add(pair_key)

                    job_row = dict(
                        asdict(wr),
                        node_ms=0,
                        reserved_ms=0,
                        original_node_ms=wr.node_ms,
                        inherited=True,
                        inherited_from_run=run_id,
                        original_scoring_version=orig_scoring_ver,
                    )
                    if scoring_status in {'timed_output_mismatch', 'output_replay_mismatch', 'workload_drift'}:
                        job_row['scoring_status'] = scoring_status
                    else:
                        comparison.update(
                            scoring_version=target_ver,
                            weighted_score=business.weighted_score(comparison['scene_ratios'], policy['weight_percent']),
                        )
                        if target_ver in business.WORKBUDDY_VERSIONS:
                            sla = business.workbuddy_sla_summary(wr.data.get('scenes') or {}, wr.data.get('guardrails'))
                            if sla:
                                comparison['workbuddy_sla'] = sla
                        if weight_audit:
                            comparison['gain_status'] = weights.PROVISIONAL
                        job_row['performance'] = comparison
                    bundle.job_rows.append(job_row)
                    run_orig_jobs.append(dict(job_row))

        for sup in _load_supplemental_diagnostics(root, run_id, run_receipts, strict_tamper=strict_tamper):
            bundle.supplemental_diagnostics.append(sup)
            key = (sup['engine'], sup['build'], sup['milestone'])
            sup_report = dict(
                protocol='milestone-sampling-two-look-v1',
                status='insufficient_evidence',
                decision='incomplete',
                receipts=[sup['evidence']],
                inherited_from_run=run_id,
                phase=sup['phase'],
                failure_type=sup['failure_type'],
                observed_samples=sup['observed_samples'],
                error_summary=sup['error_summary'],
                error_artifact=sup['error_artifact'],
                supplemental_diagnostic=True,
                supplemental_from_run=run_id,
                supplemental_sha256=sup['entry_sha256'],
            )
            if 'timeout_seconds' in sup:
                sup_report['timeout_seconds'] = sup['timeout_seconds']
            _merge_sample_screen(bundle.sample_screens, key, sup_report)

        raw_jobs_by_run[run_id] = run_orig_jobs

    # 6. Offline rescore every (engine, build) under target_score_policy + confirmation_policy
    summary_jobs = [*frozen_rows, *bundle.job_rows]
    builds_by_engine: dict[str, list[tuple[tuple, object, dict]]] = {}
    for (eng_id, build_ev), b_wr in valid_builds.items():
        if (eng_id, build_ev) not in valid_qualities:
            # Still keep built-only engines available if needed, though unmeasured
            builds_by_engine.setdefault(eng_id, []).append(((0, 0, 0, 0.0), b_wr, {}))
            continue
        new_sum = business.summarize_build(
            summary_jobs, eng_id, build_ev, policy,
            confirmation_policy=cpolicy,
        )
        # Apply preserved sampling / weight audit rejections (anti-laundering!)
        sampling_rejected = any(
            k[0] == eng_id and r.get('decision') == 'different'
            for k, r in bundle.sample_screens.items()
        )
        if sampling_rejected:
            new_sum['status'] = 'sampling_different'
            new_sum['eligible_for_delivery'] = False
        if (eng_id, build_ev) in bundle.weight_rejections:
            new_sum['status'] = 'weight_audit_rejected'
            new_sum['eligible_for_delivery'] = False
            new_sum['gain_status'] = 'rejected'
        hist_screen = bundle.sample_screens.get((eng_id, build_ev, 'historical_best'))
        if hist_screen:
            new_sum['historical_sampling'] = hist_screen
        final_screen = bundle.sample_screens.get((eng_id, build_ev, 'final_nomination'))
        if final_screen:
            new_sum['final_sampling'] = final_screen

        if new_sum.get('pairs', 0) > 0:
            meta = bundle.receipt_meta[build_ev]
            bundle.rescore_summary.append(dict(
                engine=eng_id,
                build=build_ev,
                inherited_from_run=meta['from_run'],
                original_scoring_version=meta['original_scoring'],
                target_scoring_version=target_ver,
                confirmation_policy=cpolicy['version'],
                build_mode=b_wr.data.get('build_mode'),
                cold_build_verified=new_sum.get('cold_build_verified'),
                pairs=new_sum.get('pairs'),
                verified_replays=new_sum.get('verified_replays'),
                weighted_score=new_sum.get('weighted_score'),
                status=new_sum.get('status'),
                eligible_for_delivery=new_sum.get('eligible_for_delivery'),
                below_floor=new_sum.get('below_floor'),
                uncertain_scenes=new_sum.get('uncertain_scenes'),
                scene_ratios=new_sum.get('scene_ratios'),
                guardrail_ratios=new_sum.get('guardrail_ratios'),
            ))

        # Rank builds per engine: prefer eligible > certified cold > more pairs > higher weighted_score
        rank = (
            1 if new_sum.get('eligible_for_delivery') else 0,
            1 if new_sum.get('cold_build_verified') else 0,
            int(new_sum.get('pairs') or 0),
            float(new_sum.get('weighted_score') or 0.0),
        )
        builds_by_engine.setdefault(eng_id, []).append((rank, b_wr, new_sum))

    for eng_id, entries in builds_by_engine.items():
        entries.sort(key=lambda item: item[0])
        bundle.preferred_builds[eng_id] = entries[-1][1]

    return bundle
