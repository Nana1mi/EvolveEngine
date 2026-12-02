"""Join the verified Native build and hardware evidence lanes for the Level 3 Runner.

Collectors are trusted, controller-supplied host functions. Candidate processes
never receive the observation directory, evidence pins, or collector handles.
"""
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
import re
from secrets import token_hex
import shutil
from time import monotonic

from .v3_harness import canonical, digest
from .v3_level3_build import BuildError, BuildReceipt, BuildRequest, CleanupUncertain, FileHash, verify_artifacts
from .v3_level3_components import ComponentReceipt, build_components, changed_components
from .v3_level3_deploy import stage_deployment
from .v3_level3_evidence import EvidencePolicy, file_sha256, validate_evidence
from .v3_level3_run import OPS, WorkerResult
from .v3_level3_workload import MAX_PAIRS


@dataclass(frozen=True)
class Observation:
    policy: EvidencePolicy
    pin: str


class ObservationUnavailable(RuntimeError):
    """A workload failed without a verdict; lease cleanup remains mandatory."""


def need(ok, why):
    if not ok:
        raise ValueError(why)


def _hex(value):
    return type(value) is str and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def _diagnostic_text(raw):
    return ''.join(ch if ch in '\n\t' or ord(ch) >= 32 else '?' for ch in raw.decode('utf-8','replace'))[:16*1024]


_HOST_PATH_SCRUB = None


def _sanitize_build_log(raw):
    import re
    global _HOST_PATH_SCRUB
    if _HOST_PATH_SCRUB is None:
        _HOST_PATH_SCRUB = re.compile(r'/(?:var/tmp|home|root|run)/[^\s:\'"<>|]+')
    cleaned = ''.join(ch if ch in '\n\t' or ord(ch) >= 32 else '?' for ch in raw.decode('utf-8', 'replace'))
    cleaned = _HOST_PATH_SCRUB.sub('<host-path>', cleaned)
    all_lines = cleaned.splitlines()
    # Scan the full 128 KiB tail BEFORE truncating to 32 KiB so parallel Ninja ptxas
    # warnings printed after a failed compile unit cannot push the actual error out.
    err_indices = []
    for idx, ln in enumerate(all_lines):
        low = ln.lower()
        if any(tok in low for tok in ('error:', 'fatal error', 'undefined reference', 'failed:', '#error', 'traceback', 'error #')):
            err_indices.append(idx)
    extracted = []
    seen_idx = set()
    for idx in err_indices:
        for ctx in range(max(0, idx - 1), min(len(all_lines), idx + 3)):
            if ctx not in seen_idx and all_lines[ctx].strip():
                seen_idx.add(ctx)
                extracted.append(all_lines[ctx])
    non_empty = [ln for ln in all_lines if ln.strip()]
    picked = extracted[-24:] if extracted else non_empty[-16:]
    summary = '\n'.join(picked)[-2048:]
    encoded = cleaned.encode('utf-8')
    if len(encoded) > 32 * 1024:
        if extracted:
            err_block = ('=== EXTRACTED ERRORS ===\n' + '\n'.join(extracted) + '\n=== LOG TAIL ===\n').encode('utf-8')
            if len(err_block) > 16 * 1024:
                err_block = err_block[:16 * 1024].decode('utf-8', 'ignore').encode('utf-8') + b'\n=== LOG TAIL ===\n'
            tail_budget = max(4096, 32 * 1024 - len(err_block))
            tail_part = encoded[-tail_budget:].decode('utf-8', 'ignore').encode('utf-8')
            encoded = err_block + tail_part
        else:
            encoded = encoded[-(32 * 1024):].decode('utf-8', 'ignore').encode('utf-8')
    return encoded, summary


def _stdout_preview(archive):
    path = archive/'observer.stdout'
    if not path.is_file():
        return ''
    with path.open('rb') as stream:
        return _diagnostic_text(stream.read(16 << 10))


class NativeWorker:
    component_builds = False

    def __init__(self, root, contract, native, service, *, exclusive, collect, diagnostic=None,
                 native_variant='sm100', independent_cold=False, timing_max=MAX_PAIRS,
                 single_arch_sm100=False, asset_resolver=None, prior_worker_roots=None):
        root = Path(root).resolve()
        root.mkdir(mode=0o700,parents=False,exist_ok=False)
        need(native_variant in ('sm90','sm100'), 'unregistered Native variant')
        self.root,self.contract,self.native,self.service = root,contract,native,service
        self.exclusive,self.collect,self.variant = exclusive,collect,native_variant
        self.diagnostic = diagnostic
        self.independent_cold = independent_cold is True
        self.timing_max = timing_max
        self.single_arch_sm100 = bool(single_arch_sm100 or getattr(native, 'bf16_gb100', False) or getattr(native, 'bf16_gb10', False))
        self.asset_resolver = asset_resolver
        self.prior_worker_roots = tuple(Path(p).resolve() for p in prior_worker_roots) if prior_worker_roots else None
        self.records,self.deployments,self.diagnostics = {},{},{}
        self.build_logs = {}
        self.built_engines = {}
        self.trajectory_lane = self.trajectory_e0 = None
        self.sampling_reference = None
        self.timing_replays = {}
        self.measure_modes = {}
        self.quarantined = False

    def _save(self, path, payload):
        data = canonical(payload)+b'\n'
        with path.open('xb') as out:
            out.write(data)
        return digest(data)

    def _validate(self, op, archive, observation, expected_weights, deployment, *, check_replay=True,
                  include_private_replay=False, screen=False):
        need(type(observation) is Observation and type(observation.policy) is EvidencePolicy and _hex(observation.pin),
             'no controller-pinned hardware observation')
        p = observation.policy
        if hasattr(deployment, 'so_hashes'):
            all_sos = deployment.so_hashes()
            mappings_ok = (bool(p.loaded_artifacts) and set(p.loaded_artifacts) <= set(all_sos)
                           and dict(p.loaded_artifacts) == {k: all_sos[k] for k in p.loaded_artifacts})
        else:
            mappings_ok = dict(p.loaded_artifacts) == deployment.native_mapping(self.variant)[1]
        need(p.origin == 'hardware_collection' and p.engine == deployment.candidate
             and p.device_uuid == self.service.spec.gpu_uuid and dict(p.weights)==expected_weights
             and mappings_ok, 'collector policy not bound to hardware deployment')
        check = validate_evidence(archive,p,{op:observation.pin}).data['operations'][op]
        if check.status == 'insufficient_evidence' and 'case_outcomes' not in check.data:
            return check.status, {}
        need(check.status in ('observed','valid','violation','insufficient_evidence'), 'invalid hardware observation verdict')
        allowed = ('scenes','guardrails','decode_concurrency_curves','case_outcomes','observed_peak_sample_bytes','profiler_enabled','residency_limits',
                   'weight_observation','kernel_summary','trace_summary','counter_status','counters','measurement_pair',
                   'measurement_inputs_sha256','timed_outputs_sha256','timed_request_outputs',
                   'speculation','timing_mode','timing_workload_sha256','chat_corpus_sha256','replay_protocol','concurrent_requests','w3_requests')
        # This is the only data shown to Pi (never archive paths, stderr, or raw output).
        public = {key:check.data[key] for key in allowed if key in check.data}
        if op == 'develop_measure' and p.natural_eos and include_private_replay and p.replay_protocol:
            # Only the recursive host-side caller receives these; never include raw IDs in a WorkerResult.
            public['_private_replay'] = check.data['_private_replay']
        if op == 'develop_measure' and screen:
            if check.status == 'observed':
                return 'completed_non_scoring', dict(public, non_scoring=True, screen_mode=True)
            return check.status, public
        if op == 'develop_measure' and p.natural_eos and not check_replay and not include_private_replay:
            public['output_authentication'] = dict(
                method=p.replay_protocol or 'independent_same_engine_replay',
                status='deferred_to_confirmation',
            )
        if op == 'develop_measure' and p.natural_eos and check_replay:
            replay, replay_weights = self.timing_replays[archive.parent]
            status, witness = self._validate(op, archive.parent/'authenticity-replay', replay, replay_weights,
                                             deployment, check_replay=False, include_private_replay=True)
            matched = (status == check.status == 'observed' and replay_weights == expected_weights and
                       replay.pin != observation.pin and p.replay_protocol == replay.policy.replay_protocol and
                       witness.get('measurement_inputs_sha256') != public['measurement_inputs_sha256'] and
                       all(witness.get(k) == public[k] for k in ('timing_workload_sha256', 'measurement_pair')))
            proof = dict(method=p.replay_protocol or 'independent_same_engine_replay', replay_receipt=replay.pin)
            if p.replay_protocol and matched:
                primary, independent = check.data['_private_replay'], witness['_private_replay']
                left, right = primary['tokens'], independent['tokens']
                matched = (primary['service'] != independent['service'] and primary['run'] != independent['run'] and
                           set(primary['rids']).isdisjoint(independent['rids']) and
                           set(primary['warm']).isdisjoint(independent['warm']) and
                           left.keys() == right.keys() and all(left[k] and left[k].keys() == right[k].keys() for k in left))
                if matched:
                    from .v3_level3_scoring import replay_agreement
                    proof['agreement'] = replay_agreement(left,right)
            elif not p.replay_protocol and matched:
                matched = witness['timed_request_outputs'] == public['timed_request_outputs']
            public['output_authentication'] = dict(proof, status='verified' if matched else 'mismatch')
            if not matched:
                return 'output_replay_mismatch', public
        if op == 'develop_quality' and 'paired_cancel_numeric' in p.quality_cases:
            need(self.trajectory_lane is not None and self.trajectory_e0 is not None,'trajectory worker not activated')
            record = json.loads((archive/op/'trajectory-verdict.json').read_bytes())
            pins = (record['candidate_receipt'],record['teacher_receipt'])
            need(self.trajectory_lane.screened(archive.parent,pins,deployment,self.trajectory_e0)==record,
                 'stored trajectory verdict failed to replay')
            from .v3_level3_trajectory_lane import trajectory_cases
            outcomes=trajectory_cases(record,self.trajectory_lane.protocol)
            need(all(public['case_outcomes'][k]==v for k,v in outcomes.items()),'trajectory result and quality witnesses differ')
            public['trajectory_screen'] = record
        if op == 'develop_quality' and p.sampling_required and check.status!='insufficient_evidence':
            from .v3_level3_sampling import checked_samples, compare

            sample_file = archive/'develop_quality'/'sampling.json'
            observed = checked_samples(json.loads(sample_file.read_bytes()))
            observed_sha = file_sha256(sample_file)
            if p.engine == self.contract.from_args({'files': {}}).digest:
                if self.sampling_reference is None and check.status == 'valid':
                    self.sampling_reference = sample_file, observed_sha
                public['sampling_screen'] = dict(status='reference' if check.status == 'valid' else 'not_admitted', sample_sha256=observed_sha)
            else:
                need(self.sampling_reference is not None, 'missing independent E0 sampling reference')
                reference, reference_sha = self.sampling_reference
                need(file_sha256(reference) == reference_sha, 'E0 sampling reference changed')
                report = compare(json.loads(reference.read_bytes()), observed)
                public['sampling_screen'] = dict(report, reference_sha256=reference_sha, sample_sha256=observed_sha)
                if report['status'] != 'pass':
                    return 'violation', public
        return check.status, public

    def measure(self, engine, build, cap, pair_index, *, verify_replay=True):
        return self._execute('develop_measure', engine, build, cap, pair_index=pair_index, verify_replay=verify_replay)

    def screen(self, engine, build, cap, pair_index=1):
        return self._execute('develop_measure', engine, build, cap, pair_index=pair_index, verify_replay=False, screen=True)

    def stress(self, engine, build, cap, pair_index):
        return self._execute('develop_measure', engine, build, cap, pair_index=pair_index, stress=True)

    def __call__(self, op, engine, build, cap, *, pair_index=None):
        return self._execute(op,engine,build,cap,pair_index=pair_index)

    def independent_build(self, engine, cap):
        """Controller-only final verification. Bypass bootstrap, parent components and ccache."""
        return self._execute('develop_build',engine,None,cap,independent=True)

    def _candidate_prior_roots(self):
        current_root = self.root.parent
        roots = []
        if self.prior_worker_roots is not None:
            candidates = self.prior_worker_roots
        else:
            parent_dir = current_root.parent
            candidates = sorted(p.resolve() for p in parent_dir.iterdir() if p.is_dir()) if parent_dir.is_dir() else ()
        seen = set()
        for cand in candidates:
            if cand == current_root or cand in seen or not cand.is_dir():
                continue
            seen.add(cand)
            roots.append(cand)
        return roots

    def restore_certified_build(self, engine, archived_evidence, cap):
        """Cryptographically verify and stage a prior host-local independent_cold build without recompiling."""
        if self.quarantined or type(cap) is not int or cap <= 0 or not _hex(archived_evidence):
            return None, 'restore_unavailable_or_invalid_args'
        matches = []
        for prior_root in self._candidate_prior_roots():
            dev_dir = prior_root / 'development'
            search_dir = dev_dir if dev_dir.is_dir() else prior_root
            for res_path in sorted(search_dir.glob('job-*/result.json')):
                try:
                    if res_path.is_symlink() or not res_path.is_file() or res_path.stat().st_size > 262144:
                        continue
                    if file_sha256(res_path) == archived_evidence:
                        matches.append((prior_root, res_path))
                except OSError:
                    continue
        if len(matches) != 1:
            return None, 'prior_build_not_found' if not matches else 'ambiguous_prior_build'
        prior_root, res_path = matches[0]
        prior_job = res_path.parent
        dest_job = self.root / ('job-' + token_hex(12))
        began = monotonic()
        try:
            raw_row = json.loads(res_path.read_bytes())
            public = raw_row.get('data') or {}
            if (raw_row.get('operation') != 'develop_build'
                    or raw_row.get('engine') != engine.digest
                    or raw_row.get('status') != 'built'
                    or raw_row.get('build') is not None
                    or public.get('build_mode') != 'independent_cold'
                    or public.get('environment_sha256') != self.native.environment_sha256):
                return None, 'prior_receipt_metadata_mismatch'
            nb_path = prior_job / 'native-build.json'
            if nb_path.is_symlink() or not nb_path.is_file() or nb_path.stat().st_size > 4 * 1024 * 1024:
                return None, 'missing_native_build_metadata'
            metadata = json.loads(nb_path.read_bytes())
            job_name = metadata.get('job')
            if not (isinstance(job_name, str) and re.fullmatch(r'ee-native-[0-9a-f]{32}', job_name)):
                return None, 'invalid_native_job_name'
            request = BuildRequest.from_contract(self.contract, engine, mode='independent_cold')
            expected_source = (
                self.native._source_identity(request, monotonic() + 60)
                if hasattr(self.native, '_source_identity')
                else metadata.get('source')
            )
            expected_executor = getattr(self.native, 'executor_kind', 'local_docker')
            if (metadata.get('image') != self.native.image
                    or metadata.get('source') != expected_source
                    or metadata.get('status') != 'built'
                    or metadata.get('limits') != asdict(self.native.limits)
                    or metadata.get('recipe') != request.build_args_json.decode()
                    or metadata.get('executor') != expected_executor
                    or metadata.get('cache_in') is not None
                    or metadata.get('cache_out') is not None):
                return None, 'native_build_identity_mismatch'
            artifact_dir = prior_root / 'build-store' / 'artifacts' / job_name
            if not artifact_dir.is_dir() or artifact_dir.is_symlink() or artifact_dir.resolve(strict=True) != artifact_dir:
                return None, 'missing_or_redirected_artifact_dir'
            artifacts = tuple(FileHash(**item) for item in metadata['artifacts'])
            receipt = BuildReceipt(
                job_name, engine.digest, expected_source, self.native.environment_sha256,
                self.native.image, 'independent_cold', 'built', int(public.get('build_ms') or 0),
                None, None, artifacts=artifacts, artifact_dir=artifact_dir, limits=self.native.limits,
                source_revision=request.revision, source_archive_sha256=request.archive_sha256,
                build_args_json=request.build_args_json, executor_kind=expected_executor,
            )
            if receipt.artifact_hashes != public.get('wheels'):
                return None, 'wheel_hashes_mismatch'
            verify_artifacts(receipt)

            has_bound_assets = bool(getattr(engine, 'assets', None) or getattr(engine, 'python_deps', ()))
            if has_bound_assets and self.asset_resolver is None:
                return None, 'missing_asset_resolver'
            dest_job.mkdir(mode=0o700)
            deps_dir, python_deps, asset_mounts = (
                self.asset_resolver(engine, dest_job) if has_bound_assets else (None, (), ())
            )
            deployment = stage_deployment(
                receipt, dest_job / 'deployment', single_arch_sm100=self.single_arch_sm100,
                deps_dir=deps_dir, python_deps=python_deps, asset_mounts=asset_mounts,
            )
            from .v3_level3_startup import PATH, VERSION
            from .v3_level3_deploy import launch_args
            config = dict(engine.edits).get(PATH, b'')
            elapsed = max(0, int((monotonic() - began) * 1000))
            if elapsed > cap:
                shutil.rmtree(dest_job, ignore_errors=True)
                return None, 'restore_exceeded_cap'
            restored_public = dict(
                build_mode='independent_cold',
                build_ms=elapsed,
                archived_build_ms=public.get('build_ms'),
                environment_sha256=self.native.environment_sha256,
                deployment=deployment.identity,
                wheels=receipt.artifact_hashes,
                artifact_reuse='verified_certified_reuse',
                restored_from_build=archived_evidence,
                restored_from_node_ms=raw_row.get('node_ms'),
            )
            if deployment and config:
                deployment = replace(deployment, runtime_config=config)
                restored_public['runtime'] = dict(
                    protocol=VERSION, source_sha256=digest(config),
                    argv=list(launch_args(self.service.spec, deployment)),
                )
            if deployment.identity != public.get('deployment'):
                shutil.rmtree(dest_job, ignore_errors=True)
                return None, 'deployment_identity_mismatch'
            deployment.verify()
            self._save(dest_job / 'reservation.json',
                       dict(operation='develop_build', candidate=engine.digest, cap_ms=cap,
                            build=None, independent_cold=True, restored_from_build=archived_evidence))
            fields = dict(engine=engine.digest, operation='develop_build', status='built',
                          node_ms=elapsed, build=None, data=restored_public)
            record = dict(**fields, deployment=deployment.identity,
                          observation_pin=None, observation_unavailable=False)
            address = self._save(dest_job / 'result.json', record)
            result = WorkerResult(**fields, evidence=address)
            self.records[address] = (dest_job, result, receipt, deployment, None, None, False)
            self.deployments[address] = deployment
            self.built_engines[engine.digest] = engine
            return result, None
        except (BuildError, OSError, ValueError, KeyError, TypeError, RecursionError) as exc:
            shutil.rmtree(dest_job, ignore_errors=True)
            return None, f'restore_verification_failed:{type(exc).__name__}'

    def _execute(self, op, engine, build, cap, *, pair_index=None, independent=False, stress=False,
                 verify_replay=True, screen=False):
        need(op in OPS-{'develop_diagnostic'} and type(cap) is int and cap > 0 and not self.quarantined,
             'worker lease unavailable')
        need(type(verify_replay) is bool and type(screen) is bool
             and not (screen and (stress or verify_replay or op != 'develop_measure' or pair_index is None)),
             'invalid worker timing mode')
        need(pair_index is None or (op == 'develop_measure' and type(pair_index) is int and
                                    0 <= pair_index < self.timing_max), 'invalid worker timing pair')
        options = {} if pair_index is None else dict(pair_index=pair_index)
        if stress:
            options['stress'] = True
        if screen:
            options['screen'] = True
        if independent:
            options['independent_cold'] = True
        reserve_extra = dict(options)
        if op == 'develop_measure' and not stress and not screen and not verify_replay:
            reserve_extra['verify_replay'] = False
        began = monotonic()
        deadline = began + cap/1000
        job = self.root/('job-'+token_hex(12))
        job.mkdir(mode=0o700)
        self._save(job/'reservation.json',dict(operation=op, candidate=engine.digest, cap_ms=cap,
                                               build=build.evidence if build else None, **reserve_extra))
        native = deployment = observation = weights = None
        observation_unavailable = False
        try:
            with self.exclusive(deadline):
                if op == 'develop_build':
                    need(build is None or self.verify(build) and build.status == 'built' and build.operation == op,
                         'incremental build lacks its verified parent')
                    native, deployment, public = self._build(engine, build, job, deadline, independent=independent)
                    status = native.status
                    from .v3_level3_startup import PATH, VERSION
                    config = dict(engine.edits).get(PATH,b'')
                    if deployment and config:
                        from .v3_level3_deploy import launch_args
                        deployment=replace(deployment,runtime_config=config)
                        public['runtime']=dict(protocol=VERSION,source_sha256=digest(config),argv=list(launch_args(self.service.spec,deployment)))
                else:
                    need(build is not None and self.verify(build) and build.engine == engine.digest,
                         'job lacks its verified build')
                    deployment = self.deployments[build.evidence]
                    # Observer artifacts are written by a trusted host collector while the
                    # service runs. Only after its verified removal do we accept them.
                    try:
                        with self.service.start(deployment,'ee-l3-'+job.name,deadline) as service:
                            weights = service.model_hashes
                            observation = self.collect(op,service,job/'observation',deadline,**options)
                            if op=='develop_quality' and self.trajectory_lane is not None:
                                lane=self.trajectory_lane
                                need(self.trajectory_e0 is not None and callable(observation),'verified E0 teacher required')
                                cp=lane.collect(service,job/'trajectory-candidate',deadline)
                        if op=='develop_quality' and self.trajectory_lane is not None:
                            from .v3_level3_trajectory_lane import candidate_jobs
                            c,_=lane.read(job/'trajectory-candidate',cp,deployment)
                            tasks=candidate_jobs(c)
                            with self.service.start(self.trajectory_e0,'ee-l3-teacher-'+job.name,deadline) as teacher:
                                tp=lane.collect(teacher,job/'trajectory-teacher',deadline,jobs=tasks)
                            observation=observation(lane.screened(job,(cp,tp),deployment,self.trajectory_e0))
                        if op == 'develop_measure' and observation.policy.natural_eos and verify_replay and not screen:
                            with self.service.start(deployment,'ee-l3-replay-'+job.name,deadline) as replay_service:
                                replay = self.collect(op,replay_service,job/'authenticity-replay',deadline,
                                                      authenticity_replay=True,**options)
                                self.timing_replays[job] = replay, replay_service.model_hashes
                    except ObservationUnavailable as exc:
                        observation = None  # a deferred, unfinished collector is not signed evidence
                        self._save(job/'observer-failure.json',dict(kind=type(exc).__name__,reason=str(exc)[:400]))
                        observation_unavailable = True
                        status,public = 'insufficient_evidence', {'failure': 'observer_incomplete'}
                    else:
                        status,public = self._validate(op,job/'observation',observation,weights,deployment,
                                                       check_replay=verify_replay and not screen, screen=screen)
        except (Exception,KeyboardInterrupt):
            self.quarantined = True
            self._save(job/'uncertain.json',dict(status='uncertain',operation=op,charged_ms=cap))
            raise
        elapsed = int((monotonic()-began)*1000)
        if elapsed > cap:
            self.quarantined = True
            self._save(job/'uncertain.json',dict(status='lease_overrun',operation=op,observed_ms=elapsed,charged_ms=cap))
            raise TimeoutError('worker lease overrun')
        build_id = None if op == 'develop_build' else build.evidence
        fields = dict(engine=engine.digest,operation=op,status=status,node_ms=elapsed,build=build_id,data=public)
        record = dict(**fields,deployment=deployment.identity if deployment else None,
                      observation_pin=observation.pin if observation else None,
                      observation_unavailable=observation_unavailable)
        address = self._save(job/'result.json',record)
        result = WorkerResult(**fields,evidence=address)
        self.records[address] = (job,result,native,deployment,observation,weights,observation_unavailable)
        if op == 'develop_measure':
            self.measure_modes[address] = (verify_replay, screen)
        if op == 'develop_build':
            if status == 'built':
                self.deployments[address] = deployment
                self.built_engines[engine.digest] = engine
            elif 'error_artifact' in public and (job/'build.public-log.txt').is_file():
                self.build_logs[address] = (job/'build.public-log.txt', public['error_artifact'])
        return result

    def _publish_build_error(self, job, public):
        tail_path = job / 'build.stderr-tail'
        if not tail_path.is_file():
            return
        raw = tail_path.read_bytes()
        if not raw:
            return
        sanitized, summary = _sanitize_build_log(raw)
        if not sanitized:
            return
        pub_path = job / 'build.public-log.txt'
        with pub_path.open('xb') as out:
            out.write(sanitized)
        pub_path.chmod(0o444)
        public['error_artifact'] = digest(sanitized)
        if summary:
            public['error_summary'] = summary

    def _build(self, engine, parent, job, deadline, *, independent=False):
        same = parent is not None and parent.engine == engine.digest
        mode = 'independent_cold' if independent or self.independent_cold else 'incremental' if same else 'cold'
        request = BuildRequest.from_contract(self.contract, engine, mode=mode)
        has_bound_assets = bool(getattr(engine, 'assets', None) or getattr(engine, 'python_deps', ()))
        need(not has_bound_assets or self.asset_resolver is not None,
             'candidate binds external assets or python_deps without a registered Worker asset store')
        deps_dir, python_deps, asset_mounts = (self.asset_resolver(engine, job) if has_bound_assets else (None, (), ()))
        if self.component_builds and mode != 'independent_cold' and parent is not None:
            previous = self.built_engines.get(parent.engine)
            if previous is None:
                # The engineering bootstrap may have restored a registered independent E0 build.
                baseline = self.contract.from_args({'files': {}})
                need(parent.engine == baseline.digest, 'unknown parent Engine for component build')
                previous = baseline
            parent_native = self.records[parent.evidence][2]
            deployment = self.deployments[parent.evidence]
            previous = BuildRequest.from_contract(self.contract, previous)
            changes = changed_components(request, previous, self.contract, deployment)
            if changes is not None:
                native, deployment, public = build_components(
                    self.native, request, previous, parent_native, deployment, changes, job, deadline,
                    single_arch_sm100=self.single_arch_sm100,
                    deps_dir=deps_dir, python_deps=python_deps, asset_mounts=asset_mounts,
                )
                if native.status != 'built':
                    self._publish_build_error(job, public)
                public['parent_build'] = parent.evidence
                public['component_receipt'] = self._save(job/'component-build.json', dict(
                    candidate=engine.digest, source=native.source_sha256, status=native.status, **public))
                return native, deployment, public
        native = self.native.build(request, deadline=deadline)
        need(native.candidate_id == engine.digest, 'build bound to wrong source')
        if native.status == 'cleanup_uncertain':
            raise CleanupUncertain('build may not have released resources')
        public = dict(build_mode=native.mode, build_ms=native.elapsed_ms, environment_sha256=native.environment_sha256)
        deployment = None
        if native.status == 'built':
            started = monotonic()
            deployment = stage_deployment(native, job/'deployment', single_arch_sm100=self.single_arch_sm100,
                                          deps_dir=deps_dir, python_deps=python_deps, asset_mounts=asset_mounts)
            public.update(deployment=deployment.identity,wheels=native.artifact_hashes)
            if self.component_builds:
                public['host_phase_ms'] = dict(cold_recipe=native.elapsed_ms, deploy_and_verify=round(1000*(monotonic()-started)))
        self._save(job/'native-build.json',dict(job=native.job_id,source=native.source_sha256,
                   image=native.image,executor=native.executor_kind,recipe=native.build_args_json.decode(),
                   status=native.status,cache_in=native.cache_input_sha256,cache_out=native.cache_output_sha256,
                   limits=asdict(native.limits),artifacts=[asdict(item) for item in native.artifacts]))
        (job/'build.stderr-tail').write_bytes(native.log_tail)
        if native.status != 'built':
            self._publish_build_error(job, public)
        return native, deployment, public

    def diagnose(self, engine, build, source, cap):
        need(self.diagnostic is not None and type(cap) is int and cap > 0 and not self.quarantined
             and build is not None and self.verify(build) and build.engine == engine.digest
             and build.operation == 'develop_build' and build.status == 'built',
             'diagnostics require a registered lane and a verified Native build')
        from .v3_level3_diagnostic import request as validate_diagnostic_source
        max_script = getattr(self.diagnostic, 'maximum_script', None)
        if max_script is not None:
            validate_diagnostic_source(source, max_script=max_script)
        else:
            validate_diagnostic_source(source)
        started = monotonic()
        job = self.root/('job-'+token_hex(12))
        job.mkdir(mode=0o700)
        self._save(job/'reservation.json',dict(operation='develop_diagnostic',candidate=engine.digest,
                                               cap_ms=cap,build=build.evidence,scoring=False))
        deployment = self.deployments[build.evidence]
        try:
            observed,archive = self.diagnostic.launch(deployment,build.evidence,source,job,cap)
            elapsed = int((monotonic()-started)*1000)
            need(elapsed <= cap and observed.status in ('completed_non_scoring','incomplete_non_scoring'),
                 'diagnostic did not settle within its lease')
            text = _stdout_preview(archive)
            data = dict(script_sha256=observed.script,diagnostic_sha256=observed.evidence,
                        stdout_bytes=observed.stdout_bytes,stdout_sha256=observed.stdout_sha256,
                        stderr_sha256=observed.stderr_sha256,stdout=text,non_scoring=True,
                        verified_removed=True)
            fields = dict(engine=engine.digest,operation='develop_diagnostic',status=observed.status,
                          node_ms=elapsed,build=build.evidence,data=data)
            record = dict(**fields,diagnostic_archive=archive.name,diagnostic_result_sha256=observed.evidence)
            address = self._save(job/'result.json',record)
            result = WorkerResult(**fields,evidence=address)
            self.records[address] = (job,result,None,deployment,None,None,False)
            self.diagnostics[address] = observed,archive
            return result
        except (Exception,KeyboardInterrupt):
            self.quarantined = True
            self._save(job/'uncertain.json',dict(status='uncertain',operation='develop_diagnostic',charged_ms=cap))
            raise

    def verify(self, result):
        try:
            record = self.records.get(result.evidence)
            if not record:
                return False
            job, saved, native, deployment, observation, weights, observation_unavailable = record
            if saved != result or file_sha256(job/'result.json') != result.evidence:
                return False
            if deployment:
                deployment.verify()
                if getattr(deployment,'runtime_config',b''):
                    from .v3_level3_startup import PATH, VERSION
                    from .v3_level3_deploy import launch_args
                    config=dict(self.built_engines[deployment.candidate].edits)[PATH]
                    if config!=deployment.runtime_config: return False
                    if result.operation=='develop_build' and result.data.get('runtime')!=dict(protocol=VERSION,
                            source_sha256=digest(config),argv=list(launch_args(self.service.spec,deployment))): return False
            if isinstance(native, ComponentReceipt):
                if file_sha256(job/'component-build.json') != result.data.get('component_receipt'):
                    return False
                if deployment and deployment.identity != result.data.get('deployment'):
                    return False
            elif native and native.status == 'built':
                verify_artifacts(native)
            if observation:
                v_replay, is_screen = self.measure_modes.get(result.evidence, (True, False))
                status, data = self._validate(result.operation, job/'observation', observation, weights, deployment,
                                              check_replay=v_replay and not is_screen, screen=is_screen)
                return (status,data)==(result.status,result.data)
            if observation_unavailable:
                return result.status == 'insufficient_evidence' and result.data == {'failure': 'observer_incomplete'}
            if result.operation == 'develop_diagnostic':
                diagnostic = self.diagnostics.get(result.evidence)
                if not diagnostic:
                    return False
                observed,archive = diagnostic
                raw = (archive/'result.json').read_bytes()
                inner = json.loads(raw)
                expected = dict(script_sha256=observed.script,diagnostic_sha256=observed.evidence,
                                stdout_bytes=observed.stdout_bytes,stdout_sha256=observed.stdout_sha256,
                                stderr_sha256=observed.stderr_sha256,stdout=_stdout_preview(archive),
                                non_scoring=True,verified_removed=True)
                return (file_sha256(archive/'result.json') == observed.evidence
                        and inner.get('verified_removed') is True and inner.get('non_scoring') is True
                        and inner.get('engine') == result.engine and inner.get('build') == result.build
                        and inner.get('script') == result.data.get('script_sha256')
                        and observed.evidence == result.data.get('diagnostic_sha256')
                        and inner.get('stdout_sha256') == observed.stdout_sha256
                        and inner.get('stdout_bytes') == observed.stdout_bytes
                        and result.status == observed.status and result.data == expected)
            if 'error_artifact' in result.data:
                if result.operation != 'develop_build' or result.status == 'built':
                    return False
                if file_sha256(job/'build.public-log.txt') != result.data['error_artifact']:
                    return False
            return native is not None and native.status == result.status
        except (OSError,ValueError,KeyError,TypeError):
            return False
