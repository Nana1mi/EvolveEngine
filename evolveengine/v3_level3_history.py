"""Host-owned, immutable, redacted Historical Archive for Level 3 RSI exploration.

Provides generic, continuously accumulating, cross-segment and cross-run read-only
retrieval over:
  - All historical & live Jobs (build, quality, screen, measure, diagnostic, profile),
  - Candidate Engine lineage, source unified diffs, ee_runtime.json, and build_args,
  - Archived & live diagnostic stdout, profiling wave summaries, build error logs,
    saved Harness snapshots, and trace-captured artifact_query kernel/log outputs,
  - Redacted historical Trace entries and original research notes (e.g. NOTES.md,
    README.md, Harness memory files, and segment handoff summaries).

Security & scientific integrity invariants:
  - Strictly read-only: never mutates archived runs, receipts, or verdicts.
  - Fail-closed eligibility: refuses holdout / sealed / full-acceptance runs.
  - Defense-in-depth redaction: strips API keys, tokens, credentials, host paths,
    private LAN IPs, `_private_replay`, raw system prompts, and Judge internals.
  - Explicit protocol provenance: every measurement labels its original
    `recorded_protocol_version` (e.g. v3 vs v3.1); optional offline v3.1 re-scores
    are returned in a separate `current_protocol_rescore` field and never overwrite
    archived verdicts.
  - Bounded pagination: never dumps full archives into Agent context.
"""
from __future__ import annotations

from base64 import b64decode
from contextlib import closing
import difflib
import json
from math import isfinite
from pathlib import Path
import re
import sqlite3
from typing import Any

from .v3_harness import canonical, digest
from . import v3_level3_scoring as business
from .v3_level3_trace import redact_text

_HEX_PREFIX = re.compile(r'^[0-9a-f]{8,64}\Z')
_HEX64 = re.compile(r'^[0-9a-f]{64}\Z')
_SAFE_RUN_ID = re.compile(r'[^A-Za-z0-9._-]+')

# Host-path & LAN IP scrubbers (preserve container paths like /scratch/..., /input/..., /model/..., /ee-*).
_HOST_SCRUB_PATTERNS = (
    (re.compile(r'/home/[A-Za-z0-9._-]+(?:/[^\s\'"`}\]),;:]*)?'), '[HOST_PATH]'),
    (re.compile(r'/root(?:/[^\s\'"`}\]),;:]*)?'), '[HOST_PATH]'),
    (re.compile(r'/var/tmp/[^\s\'"`}\]),;:]*'), '[HOST_PATH]'),
    (re.compile(r'/run/user/[^\s\'"`}\]),;:]*'), '[HOST_PATH]'),
    (re.compile(r'[A-Za-z]:\\Users\\[^\s\'"`}\]),;:]*'), '[HOST_PATH]'),
    (re.compile(r'\b(?:192\.168\.\d{1,3}\.\d{1,3}|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})\b'), '[HOST_IP]'),
)

# Fields that must never be projected from archived receipts/events into Agent RPC replies.
_STRIPPED_KEYS = frozenset({
    '_private_replay', 'api_cost', 'api_cost_reservation_ledger', 'authorization',
    'credential', 'deepseek_api_key', 'deployment', 'environment_sha256',
    'holdout', 'holdout_review_sha256', 'password', 'passwd', 'secret', 'token',
    'worker_password', 'raw_prompts', 'sealed_inputs',
})

MAX_LIST_LIMIT = 50
DEFAULT_LIST_LIMIT = 20
MAX_SEARCH_LIMIT = 40
DEFAULT_SEARCH_LIMIT = 15
MAX_READ_CHARS = 32768
DEFAULT_READ_CHARS = 8192
MAX_DIFF_CHARS = 32768
DEFAULT_DIFF_CHARS = 16384
MAX_SEGMENT_WINDOW = 50


def _need(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def sanitize_text(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Apply secret + host-path + LAN-IP redaction to any string leaving the archive."""
    if not isinstance(text, str):
        text = str(text)
    out = redact_text(text, extra_secrets)
    for pattern, repl in _HOST_SCRUB_PATTERNS:
        out = pattern.sub(repl, out)
    return out


def sanitize_obj(value: Any, extra_secrets: tuple[str, ...] = (), _depth: int = 0) -> Any:
    if _depth > 24:
        return '[TRUNCATED_DEPTH]'
    if isinstance(value, str):
        return sanitize_text(value, extra_secrets)
    if isinstance(value, list):
        return [sanitize_obj(item, extra_secrets, _depth + 1) for item in value]
    if isinstance(value, tuple):
        return [sanitize_obj(item, extra_secrets, _depth + 1) for item in value]
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            ks = str(k)
            if ks.lower() in _STRIPPED_KEYS:
                continue
            out[ks] = sanitize_obj(v, extra_secrets, _depth + 1)
        return out
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if isfinite(value) else None
    return sanitize_text(str(value), extra_secrets)


def _safe_run_id(name: str, fallback: str) -> str:
    cleaned = _SAFE_RUN_ID.sub('-', (name or '').strip()).strip('.-')[:64]
    return cleaned or fallback


def _read_json_capped(path: Path, cap: int = 32 << 20) -> dict | None:
    try:
        if not path.is_file() or path.is_symlink():
            return None
        with path.open('rb') as src:
            raw = src.read(cap + 1)
        if len(raw) > cap:
            return None
        doc = json.loads(raw)
        return doc if isinstance(doc, dict) else None
    except (OSError, ValueError, RecursionError):
        return None


def _open_ro_sqlite(db_path: Path):
    if not db_path.is_file() or db_path.is_symlink():
        return None
    uri = db_path.resolve().as_uri() + '?mode=ro&immutable=1'
    try:
        conn = sqlite3.connect(uri, uri=True)
    except sqlite3.OperationalError:
        # Fallback without immutable=1 when WAL may still be active on an in-flight DB
        conn = sqlite3.connect(db_path.resolve().as_uri() + '?mode=ro', uri=True)
    conn.execute('PRAGMA query_only=ON')
    conn.execute('PRAGMA trusted_schema=OFF')
    return conn


def is_archive_eligible(run_root: Path) -> bool:
    """Fail-closed eligibility check: admit ONLY non-holdout engineering exploration runs."""
    try:
        root = Path(run_root)
        if root.is_symlink() or not root.is_dir():
            return False
        resolved = root.resolve(strict=True)
        reg_path = resolved / 'registration.json'
        if reg_path.exists():
            if reg_path.is_symlink():
                return False
            reg = _read_json_capped(reg_path, cap=16 << 20)
            if not reg:
                return False
            if (reg.get('full_acceptance') is not False
                    or reg.get('holdout_review_sha256') is not None
                    or reg.get('scope') != 'one_engineering_exploration_without_holdout'):
                return False
        settle_path = resolved / 'settlement.json'
        if settle_path.exists():
            if settle_path.is_symlink():
                return False
            settle = _read_json_capped(settle_path, cap=4 << 20)
            if settle is None or settle.get('holdout_released') is True:
                return False
        # Check journal for holdout registration even in standalone tests without registration.json
        for db_cand in (resolved / 'run' / 'trajectory.sqlite3', resolved / 'trajectory.sqlite3'):
            if db_cand.is_file() and not db_cand.is_symlink():
                with closing(_open_ro_sqlite(db_cand)) as db:
                    if db is not None:
                        row = db.execute(
                            "SELECT 1 FROM events WHERE id LIKE 'holdout/%' LIMIT 1"
                        ).fetchone()
                        if row is not None:
                            return False
                break
        return True
    except (OSError, sqlite3.Error, ValueError):
        return False


def discover_ancestor_runs(checkpoint_path: Path) -> list[Path]:
    """Walk the pinned checkpoint's owning run and any chained history-chain.json ancestors."""
    cp = Path(checkpoint_path).resolve()
    if cp.parent.name == 'checkpoint-exports':
        run_subdir = cp.parent.parent
    else:
        run_subdir = cp.parent
    launch_dir = run_subdir.parent if run_subdir.name == 'run' else run_subdir
    chain_roots: list[Path] = []
    seen: set[Path] = set()

    def _add(candidate: Path) -> None:
        try:
            resolved = candidate.resolve(strict=True)
        except OSError:
            return
        if resolved in seen:
            return
        if is_archive_eligible(resolved):
            seen.add(resolved)
            chain_roots.append(resolved)

    chain_file = run_subdir / 'history-chain.json'
    doc = _read_json_capped(chain_file, cap=1 << 20)
    if doc and isinstance(doc.get('prior_runs'), list):
        for entry in doc['prior_runs']:
            raw_path = entry.get('path') if isinstance(entry, dict) else (entry if isinstance(entry, str) else None)
            if isinstance(raw_path, str) and raw_path:
                _add(Path(raw_path))
    _add(launch_dir)
    return chain_roots


def _compact_snippet(text: str, terms: list[str], radius: int = 140) -> str:
    flat = ' '.join(text.split())
    if len(flat) <= 2 * radius:
        return flat
    low = flat.lower()
    pos = -1
    for t in terms:
        idx = low.find(t)
        if idx >= 0 and (pos < 0 or idx < pos):
            pos = idx
    if pos < 0:
        return flat[:2 * radius - 1] + '…'
    start = max(0, pos - radius)
    end = min(len(flat), start + 2 * radius)
    prefix = '…' if start > 0 else ''
    suffix = '…' if end < len(flat) else ''
    return prefix + flat[start:end] + suffix


def _paginate_text(text: str, offset: int, limit: int) -> dict:
    total = len(text)
    if offset > total:
        offset = total
    chunk = text[offset:offset + limit]
    end = offset + len(chunk)
    return dict(
        text=chunk,
        offset=offset,
        total_chars=total,
        next_offset=end if end < total else None,
    )


def _extract_blob_text(trace_dir: Path, blob_id: str | None) -> str | None:
    if not isinstance(blob_id, str) or not _HEX64.fullmatch(blob_id):
        return None
    for cand in (
        trace_dir / 'blobs' / f'{blob_id}.json',
        trace_dir / 'blobs' / blob_id[:2] / blob_id,
        trace_dir / 'blobs' / blob_id,
    ):
        if cand.is_file() and not cand.is_symlink():
            try:
                return cand.read_text(encoding='utf-8', errors='replace')
            except OSError:
                return None
    return None


def _parse_bash_heredocs(command: str) -> list[tuple[str, str]]:
    """Extract (target_path, body) from bash writes like `cat > /scratch/harness/NOTES.md <<'EOF'`."""
    out: list[tuple[str, str]] = []
    pattern = re.compile(
        r'''cat\s+(>>?)\s*([^\s'"]+)(?:\s*<<\s*['"]?([A-Za-z0-9_]+)['"]?)\r?\n([\s\S]*?)\r?\n\3(?:\s|$)'''
    )
    for m in pattern.finditer(command):
        target = m.group(2).strip()
        body = m.group(4)
        out.append((target, body))
    return out


def _job_compact_performance(job: dict, recorded_version: str | None) -> dict | None:
    perf = job.get('performance')
    screen = job.get('screen_vs_frozen_e0')
    if isinstance(perf, dict):
        return dict(
            recorded_protocol_version=perf.get('scoring_version') or recorded_version,
            weighted_score=perf.get('weighted_score'),
            equal_scene_geomean=perf.get('equal_scene_geomean'),
            scene_ratios=perf.get('scene_ratios'),
            guardrail_ratios=perf.get('guardrail_ratios'),
            candidate_chunk_p95_ms=perf.get('candidate_chunk_p95_ms'),
            unfinished_count=perf.get('unfinished_count'),
            candidate_replay_verified=perf.get('candidate_replay_verified'),
            w4_cold_observational=perf.get('w4_cold_observational'),
            w4_cold_e2e_unobservable=perf.get('w4_cold_e2e_unobservable'),
        )
    if isinstance(screen, dict):
        return dict(
            recorded_protocol_version=recorded_version,
            non_scoring_screen=True,
            estimated_weighted_score=screen.get('estimated_weighted_score'),
            estimated_scene_ratios=screen.get('estimated_scene_ratios'),
            estimated_guardrails=screen.get('estimated_guardrails'),
        )
    return None


def _v3_1_rescore_single_job(job: dict, frozen_e0_by_ev: dict, current_policy: dict | None) -> dict | None:
    """Compute a clearly labeled offline v3.1+ preview for a legacy v3/v3.1 measure job."""
    if not current_policy or current_policy.get('version') not in business.WORKBUDDY_V3_1_PLUS_VERSIONS:
        return None
    target_ver = current_policy['version']
    perf = job.get('performance')
    if not isinstance(perf, dict):
        return None
    rec_ver = perf.get('scoring_version')
    if rec_ver == target_ver:
        return None
    # Legacy v3 -> v3.1+ requires recomputing normalized w4_cold_e2e from per-request telemetry.
    if rec_ver == business.WORKBUDDY_V3_1_VERSION and target_ver == business.WORKBUDDY_V3_2_VERSION:
        gr = perf.get('guardrail_ratios') or {}
        return dict(
            protocol_version=target_ver,
            derived_offline_from_archived_receipts=True,
            does_not_overwrite_recorded_verdict=True,
            formula=f'uniform scene floor {business.WORKBUDDY_V3_2_SCENE_FLOOR} on recorded v3.1 ratios',
            w4_cold_e2e_ratio_v3_1=gr.get('w4_cold_e2e'),
            w4_cold_e2e_unobservable=bool(perf.get('w4_cold_e2e_unobservable')),
        )
    ref_ev = perf.get('reference')
    ref_row = frozen_e0_by_ev.get(ref_ev) if isinstance(ref_ev, str) else None
    cand_data = job.get('data') or {}
    if not ref_row or not isinstance(cand_data.get('concurrent_requests'), list):
        return None
    try:
        ref_cold = business.w4_cold_e2e_metrics(ref_row.get('data') or {})
        cand_cold = business.w4_cold_e2e_metrics(cand_data)
    except ValueError:
        return None
    if not ref_cold.get('valid'):
        return None
    ratio = (
        None if not cand_cold.get('valid')
        else ref_cold['w4_cold_normalized_e2e_ms'] / cand_cold['w4_cold_normalized_e2e_ms']
    )
    return dict(
        protocol_version=target_ver,
        derived_offline_from_archived_receipts=True,
        does_not_overwrite_recorded_verdict=True,
        formula=f'ttft_ms + ({business.W4_COLD_NORM_TARGET_TOKENS} - 1) * tpot_ms',
        w4_cold_e2e_ratio_v3_1=ratio,
        w4_cold_e2e_unobservable=not cand_cold.get('valid'),
        e0_w4_cold_normalized_e2e_ms=ref_cold.get('w4_cold_normalized_e2e_ms'),
        candidate_w4_cold_normalized_e2e_ms=cand_cold.get('w4_cold_normalized_e2e_ms'),
        candidate_w4_cold_tpot_ms=cand_cold.get('w4_cold_tpot_ms'),
        candidate_w4_cold_output_tokens_median=cand_cold.get('w4_cold_output_tokens_median'),
        candidate_w4_cold_eos_counts=cand_cold.get('w4_cold_eos_counts'),
    )


def _v3_1_rescore_build(jobs: list[dict], frozen_e0_rows: list[dict], frozen_e0_by_ev: dict,
                        engine_id: str, build_ev: str, current_policy: dict | None) -> dict | None:
    if not current_policy or current_policy.get('version') not in business.WORKBUDDY_V3_1_PLUS_VERSIONS or not build_ev:
        return None
    target_ver = current_policy['version']
    rebuilt_jobs = [*frozen_e0_rows]
    has_prior_measure = False
    for j in jobs:
        if (j.get('engine'), j.get('build')) == (engine_id, build_ev) and isinstance(j.get('performance'), dict):
            rescore = _v3_1_rescore_single_job(j, frozen_e0_by_ev, current_policy)
            if rescore is not None:
                has_prior_measure = True
                jp = dict(j)
                p = dict(j['performance'])
                gr = dict(p.get('guardrail_ratios') or {})
                gr['w4_cold_e2e'] = rescore['w4_cold_e2e_ratio_v3_1']
                p['guardrail_ratios'] = gr
                if rescore['w4_cold_e2e_unobservable']:
                    p['w4_cold_e2e_unobservable'] = True
                p['scoring_version'] = target_ver
                jp['performance'] = p
                rebuilt_jobs.append(jp)
                continue
        rebuilt_jobs.append(j)
    if not has_prior_measure:
        return None
    try:
        summary = business.summarize_build(rebuilt_jobs, engine_id, build_ev, current_policy)
    except ValueError:
        return None
    return dict(
        protocol_version=target_ver,
        derived_offline_from_archived_receipts=True,
        does_not_overwrite_recorded_verdict=True,
        status=summary.get('status'),
        eligible_for_delivery=summary.get('eligible_for_delivery'),
        weighted_score=summary.get('weighted_score'),
        pairs=summary.get('pairs'),
        verified_replays=summary.get('verified_replays'),
        below_floor=summary.get('below_floor'),
        uncertain_scenes=summary.get('uncertain_scenes'),
        guardrails=summary.get('guardrails'),
    )


class _RunIndex:
    """Read-only indexed view of a single run (archived on disk or live in-memory)."""

    def __init__(self, run_id: str, *, root: Path | None = None, live_state=None,
                 live_trace_dir: Path | None = None, current_policy: dict | None = None,
                 extra_secrets: tuple[str, ...] = ()):
        self.run_id = run_id
        self.root = root
        self.live_state = live_state
        self.live_trace_dir = live_trace_dir
        self.current_policy = current_policy
        self.extra_secrets = extra_secrets

        self.scoring_version: str | None = None
        self.scoring_policy: dict | None = None
        self.frozen_e0_rows: list[dict] = []
        self.frozen_e0_by_ev: dict[str, dict] = {}
        self.engines: dict[str, dict] = {}  # engine_id -> {engine, parents, args, run_id, order}
        self.jobs: list[dict] = []
        self.job_by_id: dict[str, dict] = {}
        self.job_by_ev: dict[str, dict] = {}
        self.build_summaries: dict[tuple[str, str], dict] = {}
        self.build_v31_rescores: dict[tuple[str, str], dict] = {}
        self.artifacts: dict[str, dict] = {}  # identity -> metadata + loader info
        self.artifact_order: list[str] = []
        self.notes: list[dict] = []
        self.note_by_id: dict[str, dict] = {}
        self.events: list[dict] = []
        self.supplemental_by_ev: dict[str, list[dict]] = {}
        self.segments: list[dict] = []
        self.trace_entries: dict[str, dict] = {}  # f"{run_id}:seg{s}:seq{q}" -> compact record
        self.trace_by_seg: dict[int, list[dict]] = {}
        self._trace_dir: Path | None = None
        self._build()

    def _add_artifact(self, ident: str, record: dict) -> None:
        if ident not in self.artifacts:
            self.artifact_order.append(ident)
            self.artifacts[ident] = record
        else:
            # Prefer richer content when merging trace reads or duplicate keys
            old = self.artifacts[ident]
            if (not old.get('_text') and record.get('_text')) or (
                old.get('kind') == 'sampling_error_summary'
                and record.get('kind') == 'sampling_error_log'
                and record.get('_text')
            ):
                self.artifacts[ident] = record

    def _build(self) -> None:
        if self.live_state is not None:
            self._build_from_live()
        elif self.root is not None:
            self._build_from_disk()
        self._compute_build_summaries()
        if self._trace_dir is not None and self._trace_dir.is_dir():
            self._index_trace(self._trace_dir)
        self._index_harness_lineage()

    def _build_from_live(self) -> None:
        st = self.live_state
        with st._record_lock:
            self.scoring_policy = dict(st.score_policy) if isinstance(st.score_policy, dict) else None
            self.scoring_version = st.scoring
            if st.frozen_e0_references:
                for p_idx, ref_wr in sorted(st.frozen_e0_references.items()):
                    row = dict(
                        engine=ref_wr.engine, operation=ref_wr.operation, status=ref_wr.status,
                        node_ms=ref_wr.node_ms, build=ref_wr.build, evidence=ref_wr.evidence,
                        data=ref_wr.data, frozen_e0=True,
                    )
                    self.frozen_e0_rows.append(row)
                    self.frozen_e0_by_ev[ref_wr.evidence] = row
            for order, eid in enumerate(list(st.engine_order), 1):
                eng_obj = st.engines.get(eid)
                if eng_obj is None:
                    continue
                self.engines[eid] = dict(
                    engine=eid,
                    parents=sorted(p for p in st.parents.get(eid, ()) if p is not None),
                    args=st.contract.to_args(eng_obj),
                    run_id=self.run_id,
                    order=order,
                )
            raw_jobs = [dict(j) for j in st.jobs]
            raw_events = [dict(ev) for ev in st.events]
            sup_diags = [dict(s) for s in getattr(st, 'supplemental_sampling_diagnostics', ())]
        self._ingest_jobs_and_events(raw_jobs, raw_events)
        self._index_supplemental_diagnostics(sup_diags)
        if self.live_trace_dir is not None and self.live_trace_dir.is_dir():
            self._trace_dir = self.live_trace_dir

    def _build_from_disk(self) -> None:
        assert self.root is not None
        reg = _read_json_capped(self.root / 'registration.json', cap=16 << 20) or {}
        if isinstance(reg.get('business_scoring'), dict):
            self.scoring_policy = reg['business_scoring']
            self.scoring_version = self.scoring_policy.get('version')
        frefs = reg.get('frozen_e0_references')
        if isinstance(frefs, dict):
            for _, frow in sorted(frefs.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 0):
                if isinstance(frow, dict) and isinstance(frow.get('evidence'), str):
                    row = dict(frow, frozen_e0=True)
                    self.frozen_e0_rows.append(row)
                    self.frozen_e0_by_ev[frow['evidence']] = row

        run_dir = self.root / 'run' if (self.root / 'run').is_dir() else self.root
        db_path = run_dir / 'trajectory.sqlite3'
        res_doc = _read_json_capped(run_dir / 'result.json', cap=64 << 20)
        if res_doc and not self.scoring_policy and isinstance(res_doc.get('business_scoring'), dict):
            self.scoring_policy = res_doc['business_scoring']
            self.scoring_version = self.scoring_policy.get('version')

        raw_events: list[dict] = []
        raw_jobs: list[dict] = []
        if db_path.is_file() and not db_path.is_symlink():
            with closing(_open_ro_sqlite(db_path)) as db:
                if db is not None:
                    objects: dict[str, dict] = {}
                    for oid, kind, content in db.execute(
                        "SELECT id, kind, content FROM objects WHERE kind IN ('level3_engine', 'level3_worker_result', 'level3_harness_memory')"
                    ):
                        try:
                            objects[oid] = json.loads(content)
                        except ValueError:
                            continue
                    for _, ev_id, content in db.execute("SELECT ordinal, id, content FROM events ORDER BY ordinal"):
                        try:
                            ev = json.loads(content)
                        except ValueError:
                            continue
                        if ev_id == 'business_scoring/policy' and not self.scoring_policy and isinstance(ev, dict):
                            self.scoring_policy = ev
                            self.scoring_version = ev.get('version')
                        elif ev_id.startswith('dispatch/') and isinstance(ev, dict):
                            raw_events.append(ev)
                    order = 0
                    for ev in raw_events:
                        if ev.get('operation') == 'engine_registered':
                            eid = ev.get('engine')
                            src_id = ev.get('source_object')
                            parent = ev.get('parent')
                            if isinstance(eid, str) and src_id in objects:
                                if eid not in self.engines:
                                    order += 1
                                    self.engines[eid] = dict(
                                        engine=eid,
                                        parents=[],
                                        args=objects[src_id],
                                        run_id=self.run_id,
                                        order=order,
                                    )
                                if isinstance(parent, str) and parent not in self.engines[eid]['parents']:
                                    self.engines[eid]['parents'].append(parent)
                    # Fallback if result.json does not exist (e.g. interrupted run): reconstruct jobs from journal
                    if not (res_doc and isinstance(res_doc.get('jobs'), list)):
                        for ev in raw_events:
                            op = ev.get('operation')
                            if op == 'worker_reserved':
                                row = {k: v for k, v in ev.items() if k not in ('operation', 'worker_operation')}
                                row['operation'] = ev.get('worker_operation')
                                raw_jobs.append(row)
                            elif op == 'worker_settled' and raw_jobs:
                                obj = objects.get(ev.get('result_object'))
                                if isinstance(obj, dict):
                                    raw_jobs[-1].update(
                                        status=obj.get('status'),
                                        node_ms=obj.get('node_ms'),
                                        build=obj.get('build'),
                                        evidence=obj.get('evidence'),
                                        data=obj.get('data'),
                                    )

        if res_doc and isinstance(res_doc.get('jobs'), list):
            raw_jobs = res_doc['jobs']
        if res_doc and isinstance(res_doc.get('events'), list) and not raw_events:
            raw_events = res_doc['events']

        self._ingest_jobs_and_events(raw_jobs, raw_events)
        sup_doc = _read_json_capped(run_dir / 'supplemental-diagnostics.json', cap=1 << 20)
        if sup_doc is None and run_dir != self.root:
            sup_doc = _read_json_capped(self.root / 'supplemental-diagnostics.json', cap=1 << 20)
        if isinstance(sup_doc, dict) and sup_doc.get('schema') == 'level3-supplemental-sampling-diagnostics-v1' and isinstance(sup_doc.get('entries'), list):
            self._index_supplemental_diagnostics(sup_doc['entries'])
        for cand_trace in (self.root / 'trace', run_dir / 'trace'):
            if cand_trace.is_dir() and not cand_trace.is_symlink():
                self._trace_dir = cand_trace
                break

    def _ingest_jobs_and_events(self, raw_jobs: list[dict], raw_events: list[dict]) -> None:
        # Map each worker_reserved order (1-based) to segment number using segment_started events
        cur_seg = 0
        job_segments: list[int] = []
        interesting_ops = frozenset({
            'segment_started', 'segment_settled', 'checkpoint_saved', 'checkpoint_imported',
            'harness_submit', 'harness_activate', 'stage_proposal', 'exploration_paused',
            'external_protocol_change_notice', 'external_infrastructure_update',
            'business_best_updated', 'stagnation_notice',
            'milestone_sampling', 'sampling_diagnostic_supplement_imported',
        })
        ev_idx = 0
        for ev in raw_events:
            op = ev.get('operation')
            if op == 'segment_started' and isinstance(ev.get('segment'), int):
                cur_seg = ev['segment']
            if op == 'worker_reserved':
                job_segments.append(cur_seg)
            if op in interesting_ops:
                ev_idx += 1
                self.events.append(dict(
                    id=f'{self.run_id}:event:{ev_idx}',
                    run_id=self.run_id,
                    segment=ev.get('segment', cur_seg),
                    operation=op,
                    data=sanitize_obj(ev, self.extra_secrets),
                ))

        for idx, raw_j in enumerate(raw_jobs, 1):
            j = dict(raw_j)
            seg = job_segments[idx - 1] if idx - 1 < len(job_segments) else 0
            jid = f'{self.run_id}:job:{idx}'
            j['_job_id'] = jid
            j['_job_index'] = idx
            j['_run_id'] = self.run_id
            j['_segment'] = seg
            j['_recorded_protocol_version'] = (
                (j.get('performance') or {}).get('scoring_version')
                if isinstance(j.get('performance'), dict) else None
            ) or self.scoring_version
            self.jobs.append(j)
            self.job_by_id[jid] = j
            ev_sha = j.get('evidence')
            if isinstance(ev_sha, str) and ev_sha:
                self.job_by_ev[ev_sha] = j

            # Index job-embedded artifacts (diagnostic stdout, profile wave_summary, build error logs)
            data = j.get('data') if isinstance(j.get('data'), dict) else {}
            op = j.get('operation')
            if op == 'develop_diagnostic' and isinstance(data.get('stdout'), str) and data['stdout']:
                aid = data.get('stdout_sha256') if isinstance(data.get('stdout_sha256'), str) else f'{jid}:stdout'
                self._add_artifact(aid, dict(
                    identity=aid,
                    kind='diagnostic_stdout',
                    run_id=self.run_id,
                    segment=seg,
                    job_id=jid,
                    engine=j.get('engine'),
                    evidence=ev_sha,
                    label=f'diagnostic stdout ({jid}, engine {str(j.get("engine"))[:10]})',
                    bytes=len(data['stdout'].encode('utf-8')),
                    _text=sanitize_text(data['stdout'], self.extra_secrets),
                ))
            if op == 'develop_profile' and isinstance(data.get('wave_summary'), dict):
                aid = f'{jid}:wave_summary'
                ws_text = json.dumps(sanitize_obj(data['wave_summary'], self.extra_secrets), indent=2, ensure_ascii=False)
                self._add_artifact(aid, dict(
                    identity=aid,
                    kind='profile_wave_summary',
                    run_id=self.run_id,
                    segment=seg,
                    job_id=jid,
                    engine=j.get('engine'),
                    evidence=ev_sha,
                    label=f'profile wave_summary ({jid}, engine {str(j.get("engine"))[:10]})',
                    bytes=len(ws_text.encode('utf-8')),
                    _text=ws_text,
                ))
            if op == 'develop_build' and (data.get('error_summary') or data.get('error_artifact')):
                err_text = str(data.get('error_summary') or '')
                if err_text:
                    aid = data.get('error_artifact') if isinstance(data.get('error_artifact'), str) else f'{jid}:build_error'
                    self._add_artifact(aid, dict(
                        identity=aid,
                        kind='build_error_summary',
                        run_id=self.run_id,
                        segment=seg,
                        job_id=jid,
                        engine=j.get('engine'),
                        evidence=ev_sha,
                        label=f'build error summary ({jid}, engine {str(j.get("engine"))[:10]})',
                        bytes=len(err_text.encode('utf-8')),
                        _text=sanitize_text(err_text, self.extra_secrets),
                    ))
            if op == 'develop_quality' and isinstance(data.get('challenge'), dict) and (
                data.get('error_summary') or data.get('error_artifact') or j.get('status') == 'insufficient_evidence'
            ):
                err_text = str(data.get('error_summary') or '')
                if not err_text and j.get('status') == 'insufficient_evidence':
                    ch = data.get('challenge') or {}
                    err_text = (
                        f"milestone={ch.get('milestone')} stage={ch.get('stage')} role={ch.get('role')} "
                        f"status=insufficient_evidence decision={data.get('decision')}"
                    )
                if err_text:
                    aid = data.get('error_artifact') if isinstance(data.get('error_artifact'), str) else f'{jid}:sampling_error'
                    self._add_artifact(aid, dict(
                        identity=aid,
                        kind='sampling_error_summary',
                        run_id=self.run_id,
                        segment=seg,
                        job_id=jid,
                        engine=j.get('engine'),
                        evidence=ev_sha,
                        label=f'sampling error summary ({jid}, engine {str(j.get("engine"))[:10]})',
                        bytes=len(err_text.encode('utf-8')),
                        _text=sanitize_text(err_text, self.extra_secrets),
                    ))

    def _index_supplemental_diagnostics(self, entries: list[dict]) -> None:
        if not entries:
            return
        for idx, entry in enumerate(entries, 1):
            if not isinstance(entry, dict):
                continue
            pub_text = entry.get('public_log_text')
            aid = entry.get('error_artifact')
            if not isinstance(pub_text, str) or not isinstance(aid, str) or not _HEX64.fullmatch(aid):
                continue
            if digest(pub_text.encode('utf-8')) != aid:
                continue
            clean_text = sanitize_text(pub_text, self.extra_secrets)
            eng = entry.get('engine')
            ev = entry.get('evidence')
            mark = entry.get('milestone') or 'sampling'
            self._add_artifact(aid, dict(
                identity=aid,
                kind='sampling_error_log',
                run_id=self.run_id,
                segment=0,
                engine=eng,
                evidence=ev,
                label=f'sampling error log ({mark}, engine {str(eng)[:10]}, supplemental)',
                bytes=len(clean_text.encode('utf-8')),
                _text=clean_text,
            ))
            ev_meta = {k: v for k, v in entry.items() if k != 'public_log_text'}
            if isinstance(ev, str) and ev:
                bucket = self.supplemental_by_ev.setdefault(ev, [])
                if not any(existing.get('error_artifact') == aid for existing in bucket):
                    bucket.append(sanitize_obj(dict(
                        **ev_meta,
                        read_hint={'operation': 'history_artifact_read', 'arguments': {'identity': aid}},
                    ), self.extra_secrets))
            self.events.append(dict(
                id=f'{self.run_id}:supplement:{idx}',
                run_id=self.run_id,
                segment=0,
                operation='sampling_diagnostic_supplement',
                data=sanitize_obj(ev_meta, self.extra_secrets),
            ))

    def _compute_build_summaries(self) -> None:
        if not self.scoring_policy:
            return
        summary_jobs = [*self.frozen_e0_rows, *self.jobs] if self.frozen_e0_rows else self.jobs
        seen_pairs: set[tuple[str, str]] = set()
        for j in self.jobs:
            eng = j.get('engine')
            bld = j.get('build')
            if isinstance(eng, str) and isinstance(bld, str) and bld and isinstance(j.get('performance'), dict):
                seen_pairs.add((eng, bld))
        for eng, bld in sorted(seen_pairs):
            try:
                s = business.summarize_build(summary_jobs, eng, bld, self.scoring_policy)
                s_clean = sanitize_obj(dict(
                    recorded_protocol_version=self.scoring_version,
                    status=s.get('status'),
                    eligible_for_delivery=s.get('eligible_for_delivery'),
                    weighted_score=s.get('weighted_score'),
                    pairs=s.get('pairs'),
                    verified_replays=s.get('verified_replays'),
                    below_floor=s.get('below_floor'),
                    uncertain_scenes=s.get('uncertain_scenes'),
                    guardrails=s.get('guardrails'),
                ), self.extra_secrets)
                self.build_summaries[(eng, bld)] = s_clean
            except ValueError:
                pass
            rescore = _v3_1_rescore_build(
                self.jobs, self.frozen_e0_rows, self.frozen_e0_by_ev, eng, bld, self.current_policy
            )
            if rescore is not None:
                self.build_v31_rescores[(eng, bld)] = sanitize_obj(rescore, self.extra_secrets)

    def _index_harness_lineage(self) -> None:
        if self.live_state is not None:
            try:
                lineage = self.live_state.lineage
                vids = lineage.catalogue()
            except Exception:
                return
            for vid in vids:
                try:
                    snap = lineage.get(vid)
                except Exception:
                    continue
                for rel, raw_bytes in snap.items:
                    text = sanitize_text(raw_bytes.decode('utf-8', errors='replace'), self.extra_secrets)
                    aid = f'{self.run_id}:harness:{vid[:12]}:{rel}'
                    self._add_artifact(aid, dict(
                        identity=aid, kind='harness_file', run_id=self.run_id, segment=0,
                        label=f'harness {vid[:12]} {rel}', path=rel, version=vid,
                        bytes=len(text.encode('utf-8')), _text=text,
                    ))
                    if rel.startswith(('memory/', 'prompts/', 'skills/', 'workflows/')):
                        note = dict(
                            id=aid, run_id=self.run_id, segment=0, seq=0,
                            kind='harness_' + rel.split('/', 1)[0], path=rel, version=vid,
                            bytes=len(text.encode('utf-8')),
                            preview=_compact_snippet(text, [], radius=110), _text=text,
                        )
                        self.notes.append(note)
                        self.note_by_id[aid] = note
            return
        if self.root is None:
            return
        run_dir = self.root / 'run' if (self.root / 'run').is_dir() else self.root
        versions_dir = run_dir / 'harness-lineage' / 'versions'
        if not versions_dir.is_dir() or versions_dir.is_symlink():
            return
        for vdir in sorted(versions_dir.iterdir()):
            if not vdir.is_dir() or vdir.is_symlink() or not _HEX64.fullmatch(vdir.name):
                continue
            froot = vdir / 'files'
            if not froot.is_dir() or froot.is_symlink():
                continue
            for p in sorted(froot.rglob('*')):
                if not p.is_file() or p.is_symlink():
                    continue
                rel = p.relative_to(froot).as_posix()
                try:
                    text = sanitize_text(p.read_text(encoding='utf-8', errors='replace'), self.extra_secrets)
                except OSError:
                    continue
                aid = f'{self.run_id}:harness:{vdir.name[:12]}:{rel}'
                self._add_artifact(aid, dict(
                    identity=aid,
                    kind='harness_file',
                    run_id=self.run_id,
                    segment=0,
                    label=f'harness {vdir.name[:12]} {rel}',
                    path=rel,
                    version=vdir.name,
                    bytes=len(text.encode('utf-8')),
                    _text=text,
                ))
                if rel.startswith(('memory/', 'prompts/', 'skills/', 'workflows/')):
                    note = dict(
                        id=aid,
                        run_id=self.run_id,
                        segment=0,
                        seq=0,
                        kind='harness_' + rel.split('/', 1)[0],
                        path=rel,
                        version=vdir.name,
                        bytes=len(text.encode('utf-8')),
                        preview=_compact_snippet(text, [], radius=110),
                        _text=text,
                    )
                    self.notes.append(note)
                    self.note_by_id[aid] = note

    def _index_trace(self, trace_dir: Path) -> None:
        # Track stitched artifact_query read/kernels outputs captured during earlier runs
        stitched_reads: dict[str, dict[int, bytes]] = {}
        stitched_kernels: dict[str, dict[int, list[dict]]] = {}
        pending_aq: dict[str, dict] = {}  # tool_call_id -> args

        for seg_file in sorted(trace_dir.glob('segment-*.jsonl')):
            if seg_file.is_symlink():
                continue
            m = re.fullmatch(r'segment-(\d+)\.jsonl', seg_file.name)
            if not m:
                continue
            seg_num = int(m.group(1))
            entries: list[dict] = []
            try:
                lines = seg_file.read_text(encoding='utf-8', errors='replace').splitlines()
            except OSError:
                continue
            for line_no, raw in enumerate(lines, 1):
                try:
                    row = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(row, dict):
                    continue
                kind = row.get('kind')
                # Security boundary: never index model_exchange or system-role messages.
                if kind == 'model_exchange':
                    continue
                if kind == 'pi_message' and row.get('role') == 'system':
                    continue
                if kind not in ('pi_message', 'pi_tool_start', 'pi_tool_end', 'worker_reserved', 'worker_settled'):
                    continue
                seq = row.get('seq') if isinstance(row.get('seq'), int) else line_no
                tid = f'{self.run_id}:seg{seg_num}:seq{seq}'

                # Compact entry metadata + searchable preview
                preview = ''
                blob_id = None
                if kind == 'pi_tool_start':
                    preview = sanitize_text(str(row.get('args_preview') or ''), self.extra_secrets)
                    blob_id = row.get('args_blob')
                elif kind == 'pi_tool_end':
                    preview = sanitize_text(str(row.get('result_preview') or ''), self.extra_secrets)
                    blob_id = row.get('result_blob')
                elif kind == 'pi_message':
                    blob_id = row.get('message_blob')
                    preview = f'role={row.get("role")} stop={row.get("stop_reason")}'
                elif kind in ('worker_reserved', 'worker_settled'):
                    preview = f"{row.get('operation')} engine={str(row.get('engine') or '')[:12]} status={row.get('status')}"

                entry = dict(
                    id=tid,
                    run_id=self.run_id,
                    segment=seg_num,
                    seq=seq,
                    kind=kind,
                    role=row.get('role'),
                    tool=row.get('tool'),
                    rpc_operation=row.get('rpc_operation'),
                    rpc_status=row.get('rpc_status'),
                    op_status=row.get('op_status'),
                    engine=row.get('engine'),
                    stop_reason=row.get('stop_reason'),
                    elapsed_ms=row.get('elapsed_ms'),
                    preview=preview[:300],
                    _blob=blob_id,
                )
                entries.append(entry)
                self.trace_entries[tid] = entry

                # Inspect blobs for: (a) research notes, (b) diagnostic scripts, (c) artifact_query outputs, (d) assistant stop summaries
                if kind == 'pi_tool_start' and isinstance(blob_id, str):
                    tool_name = row.get('tool')
                    rpc_op = row.get('rpc_operation')
                    if rpc_op == 'artifact_query' and isinstance(row.get('tool_call_id'), str):
                        raw_blob = _extract_blob_text(trace_dir, blob_id)
                        if raw_blob:
                            try:
                                parsed = json.loads(raw_blob)
                                pending_aq[row['tool_call_id']] = (parsed.get('args') or {}).get('arguments') or {}
                            except ValueError:
                                pass
                    elif tool_name == 'write' and any(
                        tok in preview for tok in ('/scratch/harness', 'NOTES.md', 'README.md', '.md')
                    ):
                        raw_blob = _extract_blob_text(trace_dir, blob_id)
                        if raw_blob:
                            try:
                                parsed = json.loads(raw_blob)
                                wargs = parsed.get('args') or {}
                                wpath = str(wargs.get('path') or wargs.get('file_path') or '')
                                wcontent = wargs.get('content')
                                if isinstance(wcontent, str) and wcontent.strip() and (
                                    '/scratch/harness' in wpath or wpath.endswith(('NOTES.md', 'README.md'))
                                ):
                                    clean_txt = sanitize_text(wcontent, self.extra_secrets)
                                    note = dict(
                                        id=tid, run_id=self.run_id, segment=seg_num, seq=seq,
                                        kind='scratch_note', path=sanitize_text(wpath, self.extra_secrets),
                                        bytes=len(clean_txt.encode('utf-8')),
                                        preview=_compact_snippet(clean_txt, [], radius=110),
                                        _text=clean_txt,
                                    )
                                    self.notes.append(note)
                                    self.note_by_id[tid] = note
                            except ValueError:
                                pass
                    elif tool_name == 'bash' and any(
                        tok in preview for tok in ('NOTES.md', 'README.md', '/scratch/harness/diagnostics/', '/scratch/harness/memory/')
                    ):
                        raw_blob = _extract_blob_text(trace_dir, blob_id)
                        if raw_blob:
                            try:
                                parsed = json.loads(raw_blob)
                                cmd = str((parsed.get('args') or {}).get('command') or '')
                            except ValueError:
                                cmd = ''
                            for h_idx, (target, body) in enumerate(_parse_bash_heredocs(cmd)):
                                clean_body = sanitize_text(body, self.extra_secrets)
                                if not clean_body.strip():
                                    continue
                                if 'diagnostics/' in target and target.endswith('.py'):
                                    script_name = target.rsplit('/', 1)[-1]
                                    aid = f'{self.run_id}:script:{seg_num}:{seq}:{script_name}'
                                    self._add_artifact(aid, dict(
                                        identity=aid, kind='diagnostic_script', run_id=self.run_id,
                                        segment=seg_num, seq=seq,
                                        label=f'diagnostic script {script_name} (seg {seg_num} seq {seq})',
                                        path=sanitize_text(target, self.extra_secrets),
                                        bytes=len(clean_body.encode('utf-8')),
                                        _text=clean_body,
                                    ))
                                elif any(tok in target for tok in ('NOTES.md', 'README.md', 'memory/', 'skills/', 'workflows/')):
                                    nid = tid if h_idx == 0 else f'{tid}:h{h_idx}'
                                    note = dict(
                                        id=nid, run_id=self.run_id, segment=seg_num, seq=seq,
                                        kind='scratch_note', path=sanitize_text(target, self.extra_secrets),
                                        bytes=len(clean_body.encode('utf-8')),
                                        preview=_compact_snippet(clean_body, [], radius=110),
                                        _text=clean_body,
                                    )
                                    self.notes.append(note)
                                    self.note_by_id[nid] = note

                elif kind == 'pi_tool_end' and row.get('rpc_operation') == 'artifact_query' and isinstance(blob_id, str):
                    req_args = pending_aq.pop(str(row.get('tool_call_id') or ''), {})
                    if row.get('rpc_status') == 200:
                        raw_blob = _extract_blob_text(trace_dir, blob_id)
                        if raw_blob:
                            try:
                                outer = json.loads(raw_blob)
                                txt = ((outer.get('result') or {}).get('content') or [{}])[0].get('text', '')
                                payload = json.loads(txt)
                                body = payload.get('result') if isinstance(payload, dict) else None
                            except (ValueError, IndexError, TypeError):
                                body = None
                            if isinstance(body, dict):
                                ident = body.get('identity') or req_args.get('identity')
                                if isinstance(ident, str) and _HEX64.fullmatch(ident):
                                    if isinstance(body.get('kernels'), list):
                                        off = int(body.get('offset') or 0)
                                        stitched_kernels.setdefault(ident, {})[off] = body['kernels']
                                    elif isinstance(body.get('data_b64'), str):
                                        off = int(body.get('offset') or 0)
                                        try:
                                            stitched_reads.setdefault(ident, {})[off] = b64decode(body['data_b64'])
                                        except ValueError:
                                            pass

                elif kind == 'pi_message' and row.get('role') == 'assistant' and row.get('stop_reason') == 'stop' and isinstance(blob_id, str):
                    raw_blob = _extract_blob_text(trace_dir, blob_id)
                    if raw_blob:
                        try:
                            msg = json.loads(raw_blob)
                            texts = [
                                part.get('text', '')
                                for part in (msg.get('content') or ())
                                if isinstance(part, dict) and part.get('type') == 'text' and isinstance(part.get('text'), str)
                            ]
                            joined = '\n'.join(t for t in texts if t.strip()).strip()
                        except ValueError:
                            joined = ''
                        if len(joined) >= 80:
                            clean_txt = sanitize_text(joined, self.extra_secrets)
                            note = dict(
                                id=tid, run_id=self.run_id, segment=seg_num, seq=seq,
                                kind='handoff_summary', path=f'segment-{seg_num:04d}-summary',
                                bytes=len(clean_txt.encode('utf-8')),
                                preview=_compact_snippet(clean_txt, [], radius=110),
                                _text=clean_txt,
                            )
                            self.notes.append(note)
                            self.note_by_id[tid] = note

            self.trace_by_seg[seg_num] = entries
            self.segments.append(dict(
                id=f'{self.run_id}:seg{seg_num}',
                run_id=self.run_id,
                segment=seg_num,
                entries=len(entries),
            ))

        # Finalize stitched trace-captured artifact_query artifacts (Nsight kernels & logs)
        for ident, pages in sorted(stitched_kernels.items()):
            merged: list[dict] = []
            for off in sorted(pages):
                merged.extend(pages[off])
            k_text = json.dumps(sanitize_obj(dict(identity=ident, kernels=merged), self.extra_secrets), indent=2, ensure_ascii=False)
            self._add_artifact(ident, dict(
                identity=ident,
                kind='trace_artifact_kernels',
                run_id=self.run_id,
                segment=0,
                label=f'archived Nsight kernels ({ident[:12]}, {len(merged)} rows)',
                bytes=len(k_text.encode('utf-8')),
                _text=k_text,
            ))
        for ident, pages in sorted(stitched_reads.items()):
            raw_bytes = b''.join(pages[off] for off in sorted(pages))
            text = sanitize_text(raw_bytes.decode('utf-8', errors='replace'), self.extra_secrets)
            self._add_artifact(ident, dict(
                identity=ident,
                kind='trace_artifact_read',
                run_id=self.run_id,
                segment=0,
                label=f'archived artifact_query log ({ident[:12]}, {len(raw_bytes)} bytes)',
                bytes=len(raw_bytes),
                _text=text,
            ))

    def read_trace_entry_text(self, entry: dict) -> str:
        blob_id = entry.get('_blob')
        if self._trace_dir is None or not isinstance(blob_id, str):
            return json.dumps(sanitize_obj({k: v for k, v in entry.items() if not k.startswith('_')}, self.extra_secrets),
                              indent=2, ensure_ascii=False)
        raw = _extract_blob_text(self._trace_dir, blob_id)
        if not raw:
            return entry.get('preview', '')
        try:
            doc = json.loads(raw)
        except ValueError:
            return sanitize_text(raw, self.extra_secrets)
        if entry['kind'] == 'pi_message' and isinstance(doc, dict):
            parts = []
            for item in doc.get('content') or ():
                if not isinstance(item, dict):
                    continue
                t = item.get('type')
                if t == 'thinking' and isinstance(item.get('thinking'), str):
                    parts.append('[thinking]\n' + item['thinking'])
                elif t == 'text' and isinstance(item.get('text'), str):
                    parts.append('[text]\n' + item['text'])
                elif t == 'toolCall':
                    parts.append(f"[toolCall {item.get('name')}]\n" + json.dumps(item.get('arguments'), ensure_ascii=False))
            if parts:
                return sanitize_text('\n\n'.join(parts), self.extra_secrets)
        return sanitize_text(json.dumps(sanitize_obj(doc, self.extra_secrets), indent=2, ensure_ascii=False), self.extra_secrets)


class HistoricalArchive:
    """Unified, continuously accumulating read-only archive across ancestor runs and live run."""

    def __init__(self, *, contract, current_run_state=None, current_run_id: str = 'current',
                 current_trace_dir: Path | None = None, prior_run_roots: list[Path] | tuple[Path, ...] = (),
                 current_scoring_policy: dict | None = None, extra_secrets: tuple[str, ...] = ()):
        self.contract = contract
        self.current_run_state = current_run_state
        self.current_run_id = _safe_run_id(current_run_id, 'current')
        self.current_trace_dir = Path(current_trace_dir) if current_trace_dir is not None else None
        self.current_scoring_policy = current_scoring_policy
        self.extra_secrets = tuple(s for s in extra_secrets if isinstance(s, str) and len(s) >= 8)

        # Immutable prior runs are parsed once and cached for fast queries.
        self._prior_runs: list[_RunIndex] = []
        used_ids: set[str] = {self.current_run_id}
        for idx, raw_root in enumerate(prior_run_roots or (), 1):
            root = Path(raw_root)
            if not is_archive_eligible(root):
                continue
            rid = _safe_run_id(root.name, f'prior-{idx:02d}')
            if rid in used_ids:
                rid = f'{rid}-{idx}'
            used_ids.add(rid)
            self._prior_runs.append(_RunIndex(
                rid, root=root, current_policy=self.current_scoring_policy,
                extra_secrets=self.extra_secrets,
            ))

    def _runs(self) -> list[_RunIndex]:
        runs = list(self._prior_runs)
        if self.current_run_state is not None:
            runs.append(_RunIndex(
                self.current_run_id,
                live_state=self.current_run_state,
                live_trace_dir=self.current_trace_dir,
                current_policy=self.current_scoring_policy,
                extra_secrets=self.extra_secrets,
            ))
        return runs

    def summary(self) -> dict:
        runs = self._runs()
        return dict(
            schema='level3-historical-archive-v1',
            immutable_read_only=True,
            runs=[
                dict(
                    run_id=r.run_id,
                    scoring_version=r.scoring_version,
                    jobs=len(r.jobs),
                    engines=len(r.engines),
                    segments=len(r.segments),
                    notes=len(r.notes),
                    artifacts=len(r.artifact_order),
                )
                for r in runs
            ],
            total_jobs=sum(len(r.jobs) for r in runs),
            total_engines=len({eid for r in runs for eid in r.engines}),
            total_notes=sum(len(r.notes) for r in runs),
            total_artifacts=sum(len(r.artifact_order) for r in runs),
            operations=['history_list', 'history_search', 'history_read', 'engine_diff', 'history_artifact_read'],
        )

    def _resolve_engine(self, prefix: str, runs: list[_RunIndex]) -> dict:
        _need(type(prefix) is str and _HEX_PREFIX.fullmatch(prefix.lower()) is not None,
              'engine identifier must be an 8..64 lowercase hex digest or prefix')
        low = prefix.lower()
        matches: dict[str, dict] = {}
        for r in runs:
            for eid, rec in r.engines.items():
                if eid.startswith(low):
                    matches[eid] = rec
        _need(bool(matches), f'unknown Engine identifier: {prefix!r}')
        _need(len(matches) == 1, f'ambiguous Engine prefix {prefix!r}: matches {len(matches)} engines, provide more hex chars')
        return next(iter(matches.values()))

    def _job_summary_row(self, r: _RunIndex, j: dict) -> dict:
        eng = j.get('engine')
        bld = j.get('build')
        rec_ver = j.get('_recorded_protocol_version')
        row = dict(
            job_id=j['_job_id'],
            run_id=r.run_id,
            segment=j['_segment'],
            engine=eng,
            build=bld,
            operation=j.get('operation'),
            status=j.get('status'),
            screen_mode=bool(j.get('screen_mode')),
            measurement_pair=j.get('measurement_pair'),
            node_ms=j.get('node_ms'),
            evidence=j.get('evidence'),
            recorded_protocol_version=rec_ver,
        )
        perf = _job_compact_performance(j, rec_ver)
        if perf is not None:
            row['performance'] = perf
        if isinstance(eng, str) and isinstance(bld, str) and (eng, bld) in r.build_summaries:
            row['recorded_build_summary'] = r.build_summaries[(eng, bld)]
        rescore = _v3_1_rescore_single_job(j, r.frozen_e0_by_ev, self.current_scoring_policy)
        if rescore is not None:
            if isinstance(eng, str) and isinstance(bld, str) and (eng, bld) in r.build_v31_rescores:
                rescore = dict(rescore, build_summary=r.build_v31_rescores[(eng, bld)])
            row['current_protocol_rescore'] = rescore
        data = j.get('data') if isinstance(j.get('data'), dict) else {}
        if j.get('operation') == 'develop_quality':
            row['case_outcomes'] = data.get('case_outcomes')
            if data.get('failure'):
                row['failure'] = data.get('failure')
        elif j.get('operation') == 'develop_diagnostic':
            row['stdout_bytes'] = data.get('stdout_bytes')
            row['stdout_artifact'] = data.get('stdout_sha256') or f"{j['_job_id']}:stdout"
        elif j.get('operation') == 'develop_profile':
            row['wave_summary_artifact'] = f"{j['_job_id']}:wave_summary" if isinstance(data.get('wave_summary'), dict) else None
            row['artifacts'] = data.get('artifacts')
        elif j.get('operation') == 'develop_build' and data.get('error_summary'):
            row['error_summary'] = str(data['error_summary'])[:240]
        return sanitize_obj(row, self.extra_secrets)

    def history_list(self, args: dict) -> dict:
        _need(type(args) is dict and set(args) <= {'kind', 'run_id', 'segment', 'engine', 'operation', 'status', 'offset', 'limit'},
              'history_list accepts {kind?, run_id?, segment?, engine?, operation?, status?, offset?, limit?}')
        kind = args.get('kind', 'jobs')
        _need(kind in ('runs', 'jobs', 'engines', 'segments', 'artifacts', 'notes', 'events'),
              'history_list kind must be one of: runs, jobs, engines, segments, artifacts, notes, events')
        offset = args.get('offset', 0)
        limit = args.get('limit', DEFAULT_LIST_LIMIT)
        _need(type(offset) is int and offset >= 0, 'offset must be a non-negative integer')
        _need(type(limit) is int and 1 <= limit <= MAX_LIST_LIMIT, f'limit must be 1..{MAX_LIST_LIMIT}')
        run_filter = args.get('run_id')
        seg_filter = args.get('segment')
        eng_filter = args.get('engine')
        op_filter = args.get('operation')
        st_filter = args.get('status')
        if eng_filter is not None:
            _need(type(eng_filter) is str and _HEX_PREFIX.fullmatch(eng_filter.lower()) is not None,
                  'engine filter must be an 8..64 lowercase hex digest or prefix')
            eng_filter = eng_filter.lower()
        if seg_filter is not None:
            _need(type(seg_filter) is int and seg_filter >= 0, 'segment filter must be a non-negative integer')

        runs = [r for r in self._runs() if run_filter is None or r.run_id == run_filter]
        items: list[dict] = []

        if kind == 'runs':
            for r in runs:
                items.append(dict(
                    run_id=r.run_id,
                    scoring_version=r.scoring_version,
                    jobs=len(r.jobs),
                    engines=len(r.engines),
                    segments=len(r.segments),
                    notes=len(r.notes),
                    artifacts=len(r.artifact_order),
                ))
        elif kind == 'jobs':
            for r in runs:
                for j in r.jobs:
                    if seg_filter is not None and j['_segment'] != seg_filter:
                        continue
                    if eng_filter is not None and not str(j.get('engine') or '').startswith(eng_filter):
                        continue
                    if op_filter is not None and j.get('operation') != op_filter:
                        continue
                    if st_filter is not None and j.get('status') != st_filter:
                        continue
                    items.append(self._job_summary_row(r, j))
        elif kind == 'engines':
            merged: dict[str, dict] = {}
            order_list: list[str] = []
            for r in runs:
                for eid, rec in r.engines.items():
                    if eng_filter is not None and not eid.startswith(eng_filter):
                        continue
                    files = rec['args'].get('files') or {}
                    ee_rt = None
                    if 'ee_runtime.json' in files:
                        try:
                            ee_rt = json.loads(files['ee_runtime.json'])
                        except ValueError:
                            ee_rt = files['ee_runtime.json'][:240]
                    if eid not in merged:
                        order_list.append(eid)
                        merged[eid] = dict(
                            engine=eid,
                            first_run_id=r.run_id,
                            parents=list(rec['parents']),
                            changed_files=sorted(files.keys()),
                            deleted_files=list(rec['args'].get('deleted') or ()),
                            ee_runtime=ee_rt,
                            build_args=rec['args'].get('build_args') or {},
                            job_counts={},
                            recorded_build_summaries=[],
                            v3_1_rescores=[],
                        )
                    else:
                        for p in rec['parents']:
                            if p not in merged[eid]['parents']:
                                merged[eid]['parents'].append(p)
                    # Aggregate job counts and build summaries across runs
                    for j in r.jobs:
                        if j.get('engine') == eid:
                            key = f"{j.get('operation')}:{j.get('status')}"
                            merged[eid]['job_counts'][key] = merged[eid]['job_counts'].get(key, 0) + 1
                    for (beng, bbld), bsum in r.build_summaries.items():
                        if beng == eid:
                            merged[eid]['recorded_build_summaries'].append(dict(run_id=r.run_id, build=bbld, **bsum))
                    for (beng, bbld), rsum in r.build_v31_rescores.items():
                        if beng == eid:
                            merged[eid]['v3_1_rescores'].append(dict(run_id=r.run_id, build=bbld, **rsum))
            items = [sanitize_obj(merged[eid], self.extra_secrets) for eid in order_list]
        elif kind == 'segments':
            for r in runs:
                for seg in r.segments:
                    if seg_filter is not None and seg['segment'] != seg_filter:
                        continue
                    items.append(seg)
        elif kind == 'artifacts':
            for r in runs:
                for aid in r.artifact_order:
                    art = r.artifacts[aid]
                    if seg_filter is not None and art.get('segment') != seg_filter:
                        continue
                    if eng_filter is not None and not str(art.get('engine') or '').startswith(eng_filter):
                        continue
                    if op_filter is not None and art.get('kind') != op_filter:
                        continue
                    items.append(sanitize_obj({k: v for k, v in art.items() if not k.startswith('_')}, self.extra_secrets))
        elif kind == 'notes':
            for r in runs:
                for note in r.notes:
                    if seg_filter is not None and note.get('segment') != seg_filter:
                        continue
                    items.append(sanitize_obj({k: v for k, v in note.items() if not k.startswith('_')}, self.extra_secrets))
        elif kind == 'events':
            for r in runs:
                for ev in r.events:
                    if seg_filter is not None and ev.get('segment') != seg_filter:
                        continue
                    if op_filter is not None and ev.get('operation') != op_filter:
                        continue
                    items.append(dict(id=ev['id'], run_id=ev['run_id'], segment=ev['segment'], operation=ev['operation']))

        page = items[offset:offset + limit]
        return dict(
            kind=kind,
            total=len(items),
            offset=offset,
            limit=limit,
            next_offset=offset + len(page) if offset + len(page) < len(items) else None,
            items=page,
        )

    def history_search(self, args: dict) -> dict:
        _need(type(args) is dict and 'query' in args
              and set(args) <= {'query', 'scope', 'run_id', 'segment', 'engine', 'offset', 'limit'},
              'history_search requires {query, scope?, run_id?, segment?, engine?, offset?, limit?}')
        query = args['query']
        _need(type(query) is str and 1 <= len(query.strip()) <= 200, 'query must be 1..200 non-empty characters')
        scope = args.get('scope', 'all')
        _need(scope in ('all', 'trace', 'notes', 'jobs', 'engines', 'artifacts'),
              'scope must be one of: all, trace, notes, jobs, engines, artifacts')
        offset = args.get('offset', 0)
        limit = args.get('limit', DEFAULT_SEARCH_LIMIT)
        _need(type(offset) is int and offset >= 0, 'offset must be a non-negative integer')
        _need(type(limit) is int and 1 <= limit <= MAX_SEARCH_LIMIT, f'limit must be 1..{MAX_SEARCH_LIMIT}')
        run_filter = args.get('run_id')
        seg_filter = args.get('segment')
        eng_filter = args.get('engine')
        if eng_filter is not None:
            _need(type(eng_filter) is str and _HEX_PREFIX.fullmatch(eng_filter.lower()) is not None,
                  'engine filter must be an 8..64 lowercase hex digest or prefix')
            eng_filter = eng_filter.lower()
        if seg_filter is not None:
            _need(type(seg_filter) is int and seg_filter >= 0, 'segment filter must be a non-negative integer')

        q_low = query.strip().lower()
        terms = [t for t in q_low.split() if t]
        runs = [r for r in self._runs() if run_filter is None or r.run_id == run_filter]

        hits: list[tuple[int, dict]] = []  # (priority, hit_dict)

        def _matches(text: str) -> int:
            low = text.lower()
            if q_low in low:
                return 0  # exact phrase highest priority
            if all(t in low for t in terms):
                return 1
            return -1

        if scope in ('all', 'notes'):
            for r in runs:
                for note in r.notes:
                    if seg_filter is not None and note.get('segment') != seg_filter:
                        continue
                    hay = f"{note.get('path', '')}\n{note.get('_text', '')}"
                    rank = _matches(hay)
                    if rank >= 0:
                        hits.append((rank, dict(
                            kind='note',
                            note_kind=note['kind'],
                            id=note['id'],
                            run_id=r.run_id,
                            segment=note['segment'],
                            seq=note['seq'],
                            path=note['path'],
                            snippet=_compact_snippet(note['_text'], terms),
                            read_hint={'operation': 'history_read', 'arguments': {'kind': 'note', 'id': note['id']}},
                        )))

        if scope in ('all', 'engines'):
            for r in runs:
                for eid, rec in r.engines.items():
                    if eng_filter is not None and not eid.startswith(eng_filter):
                        continue
                    files = rec['args'].get('files') or {}
                    hay_parts = [eid, json.dumps(rec['args'].get('build_args') or {})]
                    for fpath, ftext in files.items():
                        hay_parts.append(fpath)
                        hay_parts.append(ftext[:4096])
                    hay = sanitize_text('\n'.join(hay_parts), self.extra_secrets)
                    rank = _matches(hay)
                    if rank >= 0:
                        hits.append((rank, dict(
                            kind='engine',
                            id=eid,
                            run_id=r.run_id,
                            engine=eid,
                            changed_files=sorted(files.keys()),
                            snippet=_compact_snippet(hay, terms),
                            read_hint={'operation': 'engine_diff', 'arguments': {'engine': eid}},
                        )))

        if scope in ('all', 'jobs'):
            for r in runs:
                for j in r.jobs:
                    if seg_filter is not None and j['_segment'] != seg_filter:
                        continue
                    if eng_filter is not None and not str(j.get('engine') or '').startswith(eng_filter):
                        continue
                    summary = self._job_summary_row(r, j)
                    hay = json.dumps(summary, ensure_ascii=False)
                    rank = _matches(hay)
                    if rank >= 0:
                        hits.append((rank, dict(
                            kind='job',
                            id=j['_job_id'],
                            run_id=r.run_id,
                            segment=j['_segment'],
                            engine=j.get('engine'),
                            operation=j.get('operation'),
                            status=j.get('status'),
                            recorded_protocol_version=j.get('_recorded_protocol_version'),
                            snippet=_compact_snippet(hay, terms),
                            read_hint={'operation': 'history_read', 'arguments': {'kind': 'job', 'id': j['_job_id']}},
                        )))

        if scope in ('all', 'artifacts'):
            for r in runs:
                for aid in r.artifact_order:
                    art = r.artifacts[aid]
                    if seg_filter is not None and art.get('segment') != seg_filter:
                        continue
                    if eng_filter is not None and not str(art.get('engine') or '').startswith(eng_filter):
                        continue
                    text = art.get('_text') or ''
                    hay = f"{art.get('label', '')}\n{text}"
                    rank = _matches(hay)
                    if rank >= 0:
                        hits.append((rank, dict(
                            kind='artifact',
                            artifact_kind=art.get('kind'),
                            id=aid,
                            run_id=r.run_id,
                            segment=art.get('segment'),
                            engine=art.get('engine'),
                            label=art.get('label'),
                            snippet=_compact_snippet(text or art.get('label', ''), terms),
                            read_hint={'operation': 'history_artifact_read', 'arguments': {'identity': aid}},
                        )))

        if scope in ('all', 'trace'):
            for r in runs:
                for seg_num, entries in sorted(r.trace_by_seg.items()):
                    if seg_filter is not None and seg_num != seg_filter:
                        continue
                    for entry in entries:
                        if eng_filter is not None and entry.get('engine') and not str(entry['engine']).startswith(eng_filter):
                            continue
                        # Search preview first, then full redacted blob text if needed
                        hay = entry.get('preview') or ''
                        rank = _matches(hay)
                        matched_text = hay
                        if rank < 0 and entry.get('_blob') and entry['kind'] in ('pi_message', 'pi_tool_start', 'pi_tool_end'):
                            full = r.read_trace_entry_text(entry)
                            rank = _matches(full)
                            if rank >= 0:
                                matched_text = full
                        if rank >= 0:
                            hits.append((rank + 2, dict(
                                kind='trace_entry',
                                trace_kind=entry['kind'],
                                id=entry['id'],
                                run_id=r.run_id,
                                segment=seg_num,
                                seq=entry['seq'],
                                tool=entry.get('tool'),
                                rpc_operation=entry.get('rpc_operation'),
                                engine=entry.get('engine'),
                                snippet=_compact_snippet(matched_text, terms),
                                read_hint={'operation': 'history_read', 'arguments': {'kind': 'trace_entry', 'id': entry['id']}},
                            )))

        hits.sort(key=lambda item: item[0])
        ordered = [h for _, h in hits]
        page = ordered[offset:offset + limit]
        return dict(
            query=query,
            scope=scope,
            total=len(ordered),
            offset=offset,
            limit=limit,
            next_offset=offset + len(page) if offset + len(page) < len(ordered) else None,
            hits=sanitize_obj(page, self.extra_secrets),
        )

    def history_read(self, args: dict) -> dict:
        _need(type(args) is dict and {'kind', 'id'} <= set(args) <= {'kind', 'id', 'run_id', 'offset', 'limit'},
              'history_read requires {kind, id, run_id?, offset?, limit?}')
        kind = args['kind']
        ident = args['id']
        _need(kind in ('job', 'trace_entry', 'trace_segment', 'note', 'event'),
              'history_read kind must be one of: job, trace_entry, trace_segment, note, event')
        _need(type(ident) is str and 1 <= len(ident) <= 200, 'id must be a non-empty string')
        offset = args.get('offset', 0)
        limit = args.get('limit', MAX_SEGMENT_WINDOW if kind == 'trace_segment' else DEFAULT_READ_CHARS)
        _need(type(offset) is int and offset >= 0, 'offset must be a non-negative integer')
        max_lim = MAX_SEGMENT_WINDOW if kind == 'trace_segment' else MAX_READ_CHARS
        _need(type(limit) is int and 1 <= limit <= max_lim, f'limit must be 1..{max_lim}')
        run_filter = args.get('run_id')
        runs = [r for r in self._runs() if run_filter is None or r.run_id == run_filter]

        if kind == 'job':
            found = None
            for r in runs:
                if ident in r.job_by_id:
                    found = (r, r.job_by_id[ident])
                    break
                if ident in r.job_by_ev:
                    found = (r, r.job_by_ev[ident])
                    break
                # Allow short form "job:39" or "39" when unambiguous
                if ident.isdigit() or ident.startswith('job:'):
                    cand_id = f'{r.run_id}:job:{ident.removeprefix("job:")}'
                    if cand_id in r.job_by_id:
                        found = (r, r.job_by_id[cand_id])
                        break
                # Allow >=8-char hex prefix match on receipt evidence SHA-256
                if _HEX_PREFIX.fullmatch(ident.lower()):
                    low = ident.lower()
                    cands = [r.job_by_ev[ev] for ev in r.job_by_ev if ev.startswith(low)]
                    if len(cands) == 1:
                        found = (r, cands[0])
                        break
                    _need(len(cands) <= 1, f'ambiguous job evidence prefix {ident!r}: provide more hex chars')
            _need(found is not None, f'historical job not found: {ident!r}')
            r, j = found
            rec_build_sum = r.build_summaries.get((j.get('engine'), j.get('build')))
            single_rescore = _v3_1_rescore_single_job(j, r.frozen_e0_by_ev, self.current_scoring_policy)
            cur_rescore = (
                dict(
                    **single_rescore,
                    build_summary=r.build_v31_rescores.get((j.get('engine'), j.get('build'))),
                )
                if single_rescore is not None else None
            )
            ev_sha = j.get('evidence')
            matched_sups: list[dict] = []
            if isinstance(ev_sha, str) and ev_sha:
                seen_art: set[str] = set()
                for run_idx in (r, *runs):
                    for sup in run_idx.supplemental_by_ev.get(ev_sha, ()):
                        s_aid = sup.get('error_artifact')
                        if s_aid not in seen_art:
                            seen_art.add(s_aid)
                            matched_sups.append(sup)
            full_doc = dict(
                immutable_archive=True,
                job_id=j['_job_id'],
                run_id=r.run_id,
                segment=j['_segment'],
                engine=j.get('engine'),
                build=j.get('build'),
                operation=j.get('operation'),
                status=j.get('status'),
                screen_mode=bool(j.get('screen_mode')),
                measurement_pair=j.get('measurement_pair'),
                node_ms=j.get('node_ms'),
                evidence=ev_sha,
                recorded_protocol_version=j.get('_recorded_protocol_version'),
                performance=j.get('performance'),
                screen_vs_frozen_e0=j.get('screen_vs_frozen_e0'),
                recorded_build_summary=rec_build_sum,
                current_protocol_rescore=cur_rescore,
                data=sanitize_obj(j.get('data') or {}, self.extra_secrets),
                **({'supplemental_diagnostics': matched_sups} if matched_sups else {}),
            )
            text = json.dumps(sanitize_obj(full_doc, self.extra_secrets), indent=2, ensure_ascii=False)
            page = _paginate_text(text, offset, limit)
            return sanitize_obj(dict(
                kind='job', id=j['_job_id'], run_id=r.run_id, segment=j['_segment'],
                engine=j.get('engine'), build=j.get('build'), operation=j.get('operation'),
                status=j.get('status'), recorded_protocol_version=j.get('_recorded_protocol_version'),
                evidence=ev_sha,
                recorded_build_summary=rec_build_sum,
                current_protocol_rescore=cur_rescore,
                **({'supplemental_diagnostics': matched_sups} if matched_sups else {}),
                **page,
            ), self.extra_secrets)

        if kind == 'trace_entry':
            for r in runs:
                if ident in r.trace_entries:
                    entry = r.trace_entries[ident]
                    text = r.read_trace_entry_text(entry)
                    page = _paginate_text(text, offset, limit)
                    return dict(
                        kind='trace_entry', id=entry['id'], run_id=r.run_id, segment=entry['segment'],
                        seq=entry['seq'], trace_kind=entry['kind'], tool=entry.get('tool'),
                        rpc_operation=entry.get('rpc_operation'), engine=entry.get('engine'), **page,
                    )
            raise ValueError(f'historical trace entry not found: {ident!r}')

        if kind == 'trace_segment':
            for r in runs:
                for seg_num, entries in r.trace_by_seg.items():
                    seg_id = f'{r.run_id}:seg{seg_num}'
                    if ident in (seg_id, f'seg{seg_num}', str(seg_num)):
                        window = [
                            sanitize_obj({k: v for k, v in e.items() if not k.startswith('_')}, self.extra_secrets)
                            for e in entries[offset:offset + limit]
                        ]
                        return dict(
                            kind='trace_segment', id=seg_id, run_id=r.run_id, segment=seg_num,
                            total=len(entries), offset=offset, limit=limit,
                            next_offset=offset + len(window) if offset + len(window) < len(entries) else None,
                            entries=window,
                        )
            raise ValueError(f'historical trace segment not found: {ident!r}')

        if kind == 'note':
            for r in runs:
                if ident in r.note_by_id:
                    note = r.note_by_id[ident]
                    page = _paginate_text(note['_text'], offset, limit)
                    return dict(
                        kind='note', note_kind=note['kind'], id=note['id'], run_id=r.run_id,
                        segment=note['segment'], seq=note['seq'], path=note['path'], **page,
                    )
            raise ValueError(f'historical note not found: {ident!r}')

        if kind == 'event':
            for r in runs:
                for ev in r.events:
                    if ev['id'] == ident:
                        text = json.dumps(ev['data'], indent=2, ensure_ascii=False)
                        page = _paginate_text(text, offset, limit)
                        return dict(
                            kind='event', id=ev['id'], run_id=r.run_id, segment=ev['segment'],
                            operation=ev['operation'], **page,
                        )
            raise ValueError(f'historical event not found: {ident!r}')

        raise ValueError(f'unsupported history_read kind: {kind!r}')

    def _file_content_for(self, engine_rec: dict | None, path: str) -> str | None:
        if engine_rec is not None:
            deleted = set(engine_rec['args'].get('deleted') or ())
            if path in deleted:
                return None
            files = engine_rec['args'].get('files') or {}
            if path in files:
                return files[path]
        raw = self.contract.base.get(path)
        if raw is None:
            return None
        return raw.decode('utf-8', errors='replace')

    def engine_diff(self, args: dict) -> dict:
        _need(type(args) is dict and 'engine' in args
              and set(args) <= {'engine', 'base', 'path', 'offset', 'limit'},
              'engine_diff requires {engine, base?, path?, offset?, limit?}')
        offset = args.get('offset', 0)
        limit = args.get('limit', DEFAULT_DIFF_CHARS)
        _need(type(offset) is int and offset >= 0, 'offset must be a non-negative integer')
        _need(type(limit) is int and 1 <= limit <= MAX_DIFF_CHARS, f'limit must be 1..{MAX_DIFF_CHARS}')
        path_filter = args.get('path')
        if path_filter is not None:
            _need(type(path_filter) is str and 1 <= len(path_filter) <= 512, 'path filter must be a non-empty relative path')

        runs = self._runs()
        target = self._resolve_engine(args['engine'], runs)
        base_arg = args.get('base')
        if base_arg is None:
            parent_id = target['parents'][0] if target['parents'] else None
            base_rec = self._resolve_engine(parent_id, runs) if parent_id else None
        elif isinstance(base_arg, str) and base_arg.lower() == 'e0':
            base_rec = None
        else:
            base_rec = self._resolve_engine(base_arg, runs)

        target_files = target['args'].get('files') or {}
        base_files = (base_rec['args'].get('files') or {}) if base_rec is not None else {}
        target_del = set(target['args'].get('deleted') or ())
        base_del = set((base_rec['args'].get('deleted') or ())) if base_rec is not None else set()
        candidate_paths = sorted(set(target_files) | set(base_files) | target_del | base_del)
        if path_filter is not None:
            candidate_paths = [p for p in candidate_paths if p == path_filter or p.startswith(path_filter.rstrip('/') + '/')]

        diff_blocks: list[str] = []
        changed_paths: list[str] = []
        base_label = base_rec['engine'][:12] if base_rec is not None else 'E0'
        tgt_label = target['engine'][:12]
        for fpath in candidate_paths:
            old_txt = self._file_content_for(base_rec, fpath)
            new_txt = self._file_content_for(target, fpath)
            if old_txt == new_txt:
                continue
            changed_paths.append(fpath)
            old_lines = [] if old_txt is None else old_txt.splitlines(keepends=True)
            new_lines = [] if new_txt is None else new_txt.splitlines(keepends=True)
            ud = ''.join(difflib.unified_diff(
                old_lines, new_lines,
                fromfile=f'a/{fpath} ({base_label})',
                tofile=f'b/{fpath} ({tgt_label})',
                n=3,
            ))
            diff_blocks.append(ud)

        diff_text = sanitize_text('\n'.join(diff_blocks), self.extra_secrets)
        ee_rt = None
        if 'ee_runtime.json' in target_files:
            try:
                ee_rt = json.loads(target_files['ee_runtime.json'])
            except ValueError:
                ee_rt = target_files['ee_runtime.json'][:400]
        page = _paginate_text(diff_text, offset, limit)
        return sanitize_obj(dict(
            engine=target['engine'],
            base=base_rec['engine'] if base_rec is not None else 'E0',
            run_id=target['run_id'],
            parents=target['parents'],
            changed_files=changed_paths,
            deleted_files=sorted(target_del),
            ee_runtime=ee_rt,
            build_args=target['args'].get('build_args') or {},
            assets=target['args'].get('assets') or {},
            python_deps=list(target['args'].get('python_deps') or ()),
            diff=page['text'],
            offset=page['offset'],
            total_chars=page['total_chars'],
            next_offset=page['next_offset'],
        ), self.extra_secrets)

    def history_artifact_read(self, args: dict) -> dict:
        _need(type(args) is dict and 'identity' in args
              and set(args) <= {'identity', 'kind', 'run_id', 'offset', 'limit'},
              'history_artifact_read requires {identity, kind?, run_id?, offset?, limit?}')
        ident = args['identity']
        _need(type(ident) is str and 1 <= len(ident) <= 200, 'identity must be a non-empty string')
        offset = args.get('offset', 0)
        limit = args.get('limit', DEFAULT_DIFF_CHARS)
        _need(type(offset) is int and offset >= 0, 'offset must be a non-negative integer')
        _need(type(limit) is int and 1 <= limit <= MAX_READ_CHARS, f'limit must be 1..{MAX_READ_CHARS}')
        kind_filter = args.get('kind')
        run_filter = args.get('run_id')
        runs = [r for r in self._runs() if run_filter is None or r.run_id == run_filter]

        matched = None
        for r in runs:
            if ident in r.artifacts:
                art = r.artifacts[ident]
                if kind_filter is None or art.get('kind') == kind_filter:
                    matched = art
                    break
            # Allow >=8-char hex prefix match on SHA-256 artifact identities
            if _HEX_PREFIX.fullmatch(ident.lower()):
                low = ident.lower()
                cands = [
                    r.artifacts[aid] for aid in r.artifact_order
                    if aid.startswith(low) and (kind_filter is None or r.artifacts[aid].get('kind') == kind_filter)
                ]
                if len(cands) == 1:
                    matched = cands[0]
                    break
                _need(len(cands) <= 1, f'ambiguous artifact prefix {ident!r}: provide more hex chars')
            # Allow job evidence SHA-256 to fetch diagnostic stdout or profile wave_summary
            if ident in r.job_by_ev:
                j = r.job_by_ev[ident]
                for suffix in (f"{j['_job_id']}:wave_summary", f"{j['_job_id']}:stdout",
                               (j.get('data') or {}).get('stdout_sha256'),
                               (j.get('data') or {}).get('error_artifact')):
                    if isinstance(suffix, str) and suffix in r.artifacts:
                        art = r.artifacts[suffix]
                        if kind_filter is None or art.get('kind') == kind_filter:
                            matched = art
                            break
                if matched is None:
                    ev_cands = [
                        r.artifacts[aid] for aid in r.artifact_order
                        if r.artifacts[aid].get('evidence') == ident
                        and (kind_filter is None or r.artifacts[aid].get('kind') == kind_filter)
                    ]
                    if ev_cands:
                        ev_cands.sort(key=lambda a: 0 if a.get('kind') == 'sampling_error_log' else 1)
                        matched = ev_cands[0]
                if matched is not None:
                    break

        _need(matched is not None, f'historical artifact not found: {ident!r}')
        text = matched.get('_text') or ''
        page = _paginate_text(text, offset, limit)
        meta = {k: v for k, v in matched.items() if not k.startswith('_')}
        return sanitize_obj(dict(
            **meta,
            content=page['text'],
            offset=page['offset'],
            total_chars=page['total_chars'],
            next_offset=page['next_offset'],
        ), self.extra_secrets)
