"""Host-only sampling draws. One billable node operation per arm; no timing or Pi inputs."""
import json
import os
from pathlib import Path
import re
from secrets import token_hex
from time import monotonic

from .v3_harness import canonical, digest
from . import v3_level3_sampling as stats
from .v3_level3_collect import identity, need, stage_inputs, write
from .v3_level3_evidence import _external_identity, file_sha256
from .v3_level3_run import WorkerResult
from .v3_level3_worker import ObservationUnavailable

PUBLIC_SAMPLING_LOG_CAP = 32 * 1024
SAMPLING_ERROR_SUMMARY_CAP = 1500
SAMPLING_DIAGNOSTIC_KEYS = (
    'phase',
    'failure_type',
    'timeout_seconds',
    'observed_samples',
    'error_summary',
    'error_artifact',
)

_ANSI_RE = re.compile(r'\x1b\[[0-9;?]*[A-Za-z]')
_POSIX_PATH_RE = re.compile(r'/(?:var/tmp|home|root|run|tmp|etc|mnt|srv|opt)/[^\s:\'"<>|,)}\]]+')
_WIN_PATH_RE = re.compile(r'[A-Za-z]:\\[^\s:\'"<>|,)}\]]+')
_AUTH_RE = re.compile(r'(?i)(Authorization\s*:\s*Bearer\s+|Bearer\s+|(?:api[_-]?key|secret|password|(?:auth|access|refresh|api|bearer)[_-]?token)\s*[:=]\s*)[^\s,\'"<>]+')
_SENSITIVE_KV_RE = re.compile(r'("(?:prompt|prompts|text|input_ids|sequences|reference_draws|cases)"\s*:\s*)(\[[^\n]*\]|"[^"\n]*")')
_SEED_KV_RE = re.compile(r'(?i)("?(?:sampling_seed|seed)"?\s*[:=]\s*)(-?\d+|"[^"\n]*")')
_TIMEOUT_RE = re.compile(r'(?i)\btimeout\s*=\s*(\d+(?:\.\d+)?)\b')
_TQDM_LINE_RE = re.compile(r'(?:Loading safetensors checkpoint shards:|\d+%\|\s*[█▏▎▍▌▋▊▉ ]*\|)')
_SERVICE_SIGNAL_RE = re.compile(
    r'(?i)(error|warning|traceback|exception|cuda|assert|runtimeerror|oom|killed|timeout|timed out|ignored|abort|fatal|segfault|disconnect|refused)'
)


def _trim_utf8_tail(text: str, max_bytes: int) -> str:
    raw = text.encode('utf-8')
    if len(raw) <= max_bytes:
        return text
    return raw[-max_bytes:].decode('utf-8', errors='ignore')


def _trim_utf8_head(text: str, max_bytes: int) -> str:
    raw = text.encode('utf-8')
    if len(raw) <= max_bytes:
        return text
    return raw[:max_bytes].decode('utf-8', errors='ignore')


def _scrub_sampling_text(raw: bytes | str) -> str:
    text = raw.decode('utf-8', errors='replace') if isinstance(raw, (bytes, bytearray)) else str(raw)
    text = _ANSI_RE.sub('', text)
    lines = []
    for raw_line in text.splitlines():
        if '\r' in raw_line:
            parts = [p for p in raw_line.split('\r') if p.strip()]
            raw_line = parts[-1] if parts else ''
        cleaned = ''.join(ch if ch == '\t' or ord(ch) >= 32 else '?' for ch in raw_line)
        if 'server_args=' in cleaned:
            cleaned = '[server_args redacted]'
        elif _TQDM_LINE_RE.search(cleaned):
            continue
        cleaned = _POSIX_PATH_RE.sub('<host-path>', cleaned)
        cleaned = _WIN_PATH_RE.sub('<host-path>', cleaned)
        cleaned = _AUTH_RE.sub(r'\1<redacted>', cleaned)
        cleaned = _SENSITIVE_KV_RE.sub(r'\1<redacted>', cleaned)
        cleaned = _SEED_KV_RE.sub(r'\1<redacted>', cleaned)
        lines.append(cleaned)
    return '\n'.join(lines)


def _count_observed_samples(observer_stdout: bytes) -> int:
    if not observer_stdout:
        return 0
    count = 0
    for line in observer_stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get('sequences'), list):
            count += len(row['sequences'])
    return count


def _select_service_tail(service_text: str) -> str:
    if not service_text.strip():
        return ''
    lines = [ln for ln in service_text.splitlines() if ln.strip() and ln.strip() != '[server_args redacted]']
    if not lines:
        return ''
    ready_idx = None
    for idx, ln in enumerate(lines):
        if 'the server is fired up and ready to roll' in ln.lower():
            ready_idx = idx
    signal_lines = [ln for ln in lines if _SERVICE_SIGNAL_RE.search(ln)]
    post_ready = lines[ready_idx:] if ready_idx is not None else lines[-40:]
    picked = []
    seen = set()
    for ln in (*signal_lines[-24:], *post_ready[-48:]):
        if ln not in seen:
            seen.add(ln)
            picked.append(ln)
    return _trim_utf8_tail('\n'.join(picked), 16 * 1024)


def sanitize_sampling_failure(
    *,
    role: str,
    exc: BaseException | str,
    observer_stdout: bytes = b'',
    observer_stderr: bytes = b'',
    service_log: bytes = b'',
) -> tuple[dict, bytes]:
    """Build objective, sanitized failure diagnostics without exposing prompts, seeds, or sequences."""
    phase = 'sampling_trial' if role == 'trial' else 'sampling_reference'
    observed_samples = _count_observed_samples(observer_stdout)
    exc_clean = _scrub_sampling_text(str(exc)).strip() or 'observation unavailable'
    stderr_clean = _scrub_sampling_text(observer_stderr).strip()
    service_clean = _select_service_tail(_scrub_sampling_text(service_log))

    timeout_seconds = None
    for source in (stderr_clean, exc_clean):
        m = _TIMEOUT_RE.search(source)
        if m:
            try:
                val = int(round(float(m.group(1))))
                if val > 0:
                    timeout_seconds = val
                    break
            except ValueError:
                pass

    stderr_low = stderr_clean.lower()
    exc_low = exc_clean.lower()
    if 'timeouterror' in stderr_low or 'timed out' in stderr_low:
        failure_type = 'request_timeout'
    elif any(tok in stderr_low for tok in (
        'urlerror', 'httperror', 'connectionerror', 'connectionrefusederror',
        'connectionreseterror', 'remotedisconnected', 'brokenpipeerror', 'http.client',
    )):
        failure_type = 'http_or_connection_error'
    elif 'timed out' in exc_low or 'timeout' in exc_low:
        failure_type = 'observer_timeout'
    elif any(tok in exc_low for tok in (
        'missing sampled sequence', 'missing independent draws',
        'missing registered sampling', 'invalid independently observed',
    )):
        failure_type = 'missing_samples'
    elif any(tok in exc_low for tok in (
        'service', 'health', 'ready', 'exited', 'container', 'docker', 'oom', 'killed', 'cuda',
    )):
        failure_type = 'service_unavailable'
    elif stderr_clean:
        failure_type = 'observer_error'
    else:
        failure_type = 'observer_incomplete'

    header_lines = [
        '[sampling_failure_observation]',
        f'phase: {phase}',
        f'failure_type: {failure_type}',
        f'observed_samples: {observed_samples}',
    ]
    if timeout_seconds is not None:
        header_lines.append(f'timeout_seconds: {timeout_seconds}')
    header_lines.append(f'reason: {exc_clean[:240]}')

    sections = ['\n'.join(header_lines)]
    if stderr_clean:
        sections.append('[observer.stderr]\n' + _trim_utf8_tail(stderr_clean, 12 * 1024))
    if service_clean:
        sections.append('[service.log (sanitized tail)]\n' + service_clean)

    public_text = '\n\n'.join(sections) + '\n'
    if len(public_text.encode('utf-8')) > PUBLIC_SAMPLING_LOG_CAP:
        public_text = _trim_utf8_head(public_text, PUBLIC_SAMPLING_LOG_CAP - 1) + '\n'
    public_bytes = public_text.encode('utf-8')
    error_artifact = digest(public_bytes)

    summary_parts = [
        f'{phase} {failure_type} (observed_samples={observed_samples}'
        + (f', timeout_seconds={timeout_seconds}' if timeout_seconds is not None else '')
        + f'): {exc_clean[:180]}'
    ]
    if stderr_clean:
        err_tail = [ln.strip() for ln in stderr_clean.splitlines() if ln.strip()][-8:]
        if err_tail:
            summary_parts.append('observer.stderr:\n' + '\n'.join(err_tail))
    if service_clean:
        svc_tail = [ln.strip() for ln in service_clean.splitlines() if ln.strip()][-6:]
        if svc_tail:
            summary_parts.append('service.log:\n' + '\n'.join(svc_tail))
    error_summary = '\n'.join(summary_parts)[:SAMPLING_ERROR_SUMMARY_CAP]

    fields = dict(
        phase=phase,
        failure_type=failure_type,
        observed_samples=observed_samples,
        error_summary=error_summary,
        error_artifact=error_artifact,
    )
    if timeout_seconds is not None:
        fields['timeout_seconds'] = timeout_seconds
    return fields, public_bytes


def _read_tail_bytes(path: Path, max_bytes: int) -> bytes:
    try:
        if not path.is_file() or path.is_symlink():
            return b''
        size = path.stat().st_size
        with path.open('rb') as stream:
            if size > max_bytes:
                stream.seek(size - max_bytes)
            return stream.read(max_bytes)
    except OSError:
        return b''


class SamplingLane:
    def __init__(self, worker, quality, *, fp8_inputs=None):
        self.worker, self.quality = worker, quality
        self.fp8_inputs = fp8_inputs
        self.draws, self.records = {}, {}
        self.error_logs = {}

    def samples(self, root):
        rows = [json.loads(x) for x in (root / 'observer.stdout').read_bytes().splitlines()]
        need([r['case'] for r in rows] == list(stats.CASES) and all(r['kind'] == 'sampling' for r in rows), 'missing independent draws')
        return stats.checked_samples({str(r['case']): r['sequences'] for r in rows})

    def independent_draws(self, reference, trial):
        return self.fp8_inputs is None or reference != trial

    def _publish_failure(self, root, *, role, exc, service_name):
        observer_stdout = _read_tail_bytes(root / 'observer.stdout', 4 << 20)
        observer_stderr = _read_tail_bytes(root / 'observer.stderr', 256 << 10)
        service_log = b''
        diag_dir = getattr(getattr(self.worker, 'service', None), 'diagnostics', None)
        if diag_dir is not None and service_name:
            service_log = _read_tail_bytes(Path(diag_dir) / (service_name + '.log'), 256 << 10)
        fields, public_bytes = sanitize_sampling_failure(
            role=role,
            exc=exc,
            observer_stdout=observer_stdout,
            observer_stderr=observer_stderr,
            service_log=service_log,
        )
        pub_path = root / 'sampling.public-log.txt'
        with pub_path.open('xb') as out:
            out.write(public_bytes)
        if os.name != 'nt':
            pub_path.chmod(0o444)
        return fields, pub_path

    def run(self, engine, build, cap, spec):
        mark, stage, role = stats.challenge(spec); w = self.worker; q = self.quality
        need(not w.quarantined and build.status == 'built' and build.engine == engine.digest and w.verify(build), 'sampling requires verified build')
        key = (engine.digest, build.evidence, mark, stage, role); base = key[:3]
        need(key not in self.draws and (stage == 1 or self.draws[(*base, 1, 'trial')].data['decision'] == 'inconclusive'), 'unregistered or repeated sampling look')
        ref = None if role == 'reference' else self.draws[(*base, stage, 'reference')]
        if ref is not None:
            need(ref.status == 'sampled' and self.verify(ref), 'unverified E0 sampling reference')
        dep = w.trajectory_e0 if ref is None else w.deployments[build.evidence]
        need(dep is not None, 'no calibrated E0 deployment'); self.draws[key] = None  # claim before I/O
        started = monotonic(); deadline = started + cap / 1000; root = w.root / ('sample-' + token_hex(12)); root.mkdir(mode=0o700)
        write(root / 'reserved.json', dict(engine=engine.digest, build=build.evidence, protocol=stats.VERSION, challenge=spec, cap_ms=cap))
        script = 'observe_quality.py'
        plan = canonical(dict(cases=stats.CASES, samples=stats.SAMPLES))
        script_bytes = q.files[script]
        data = dict(protocol=stats.VERSION, challenge=dict(spec), deployment=dep.identity, observed_engine=dep.candidate)
        if self.fp8_inputs is not None:
            script = 'observe_fp8_sampling.py'
            script_bytes, plan, data['sampling_policy_sha256'] = self.fp8_inputs
        stage_inputs(root / 'inputs', {script: script_bytes, 'numeric.py': q.files['numeric.py'], 'sampling-only.json': plan})
        service_name = 'ee-l3-sample-' + token_hex(8)
        pending_error_log = None
        try:
            with w.exclusive(deadline), w.service.start(dep, service_name, deadline) as live:
                q.observer(live, root / 'inputs', root, deadline, script=script, output_cap=4 << 20)
                policy, binding = identity(q.host, live, q.service_spec, root, 'develop_quality', q.policy, deadline, q.variant)
                need(not _external_identity(binding, policy, root / 'external-identity.json'), 'sampling identity mismatch')
            try:
                draws = self.samples(root)
            except (KeyError, ValueError, TypeError) as exc:
                raise ObservationUnavailable('missing sampled sequence evidence') from exc
            if ref is None:
                data.update(decision='reference')
            else:
                refroot = self.records[ref.evidence][1]
                reference_draws = self.samples(refroot)
                if not self.independent_draws(reference_draws, draws):
                    raise ObservationUnavailable('identical FP8 sampling arms; independent draws not verified')
                test = stats.compare(reference_draws, draws, alpha=stats.ALPHA)
                need(binding['service_id'] != ref.data['service'] and binding['start_ns'] >= ref.data['end_ns'], 'sampling arms overlap')
                data.update(decision=stats.decision(test), reference=ref.evidence, test=test)
            data.update(service=binding['service_id'], end_ns=binding['end_ns']); status = 'sampled'
        except ObservationUnavailable as exc:
            diag_fields, pub_path = self._publish_failure(root, role=role, exc=exc, service_name=service_name)
            status = 'insufficient_evidence'
            data.update(decision='incomplete', **diag_fields)
            pending_error_log = (pub_path, diag_fields['error_artifact'])
        except BaseException:
            w.quarantined = True; raise
        files = {p.relative_to(root).as_posix(): file_sha256(p) for p in root.rglob('*') if p.is_file()}
        elapsed = round((monotonic() - started) * 1000); need(elapsed <= cap, 'sampling lease overrun')
        data['files_sha256'] = digest(canonical(files)); fields = dict(engine=engine.digest, build=build.evidence, operation='develop_quality',
            node_ms=elapsed, status=status, data=data); pin = write(root / 'result.json', dict(result=fields, files=files))
        result = WorkerResult(**fields, evidence=pin); self.records[pin] = (result, root, files); self.draws[key] = result
        if pending_error_log is not None:
            self.error_logs[pin] = pending_error_log
        return result

    def verify(self, result):
        saved, root, files = self.records[result.evidence]
        if saved != result or file_sha256(root / 'result.json') != result.evidence or any(file_sha256(root / k) != v for k, v in files.items()):
            return False
        if result.status == 'sampled' and result.data['challenge']['role'] == 'trial':
            ref = self.records[result.data['reference']]
            reference_draws, trial_draws = self.samples(ref[1]), self.samples(root)
            if not self.independent_draws(reference_draws, trial_draws):
                return False
            test = stats.compare(reference_draws, trial_draws, alpha=stats.ALPHA)
            return self.verify(ref[0]) and test == result.data['test'] and stats.decision(test) == result.data['decision']
        if result.status == 'insufficient_evidence' and 'error_artifact' in result.data:
            pub = root / 'sampling.public-log.txt'
            if files.get('sampling.public-log.txt') != result.data['error_artifact'] or not pub.is_file() or file_sha256(pub) != result.data['error_artifact']:
                return False
        return result.data['decision'] in ('incomplete', 'reference')
