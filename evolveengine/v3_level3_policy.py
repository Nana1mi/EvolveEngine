"""Separately versioned confirmation, build-certification, and sampling-trigger policies.

Kept strictly separate from business scoring protocols (e.g. workbuddy-agent-serving-v3.2)
so threshold changes and evaluation-machinery changes are registered, audited, and rolled
back independently.
"""
from pathlib import PurePosixPath

from . import v3_level3_startup as startup

LEGACY_CONFIRMATION_POLICY = 'legacy-independent-cold-v1'
CERTIFIED_OVERLAY_FINAL_SAMPLING_V1 = 'certified-overlay-final-sampling-v1'

CONFIRMATION_POLICIES = {
    LEGACY_CONFIRMATION_POLICY: {
        'version': LEGACY_CONFIRMATION_POLICY,
        'build_certification': 'independent_cold_only',
        'allow_runtime_reuse_certification': False,
        'promote_initial_certified_measure_as_pair1': False,
        'sampling_trigger': 'historical_and_final',
        'replay_mode': 'full',
        'description': 'Legacy confirmation: every candidate requires independent_cold build; sampling runs on historical_best and final_nomination.',
    },
    CERTIFIED_OVERLAY_FINAL_SAMPLING_V1: {
        'version': CERTIFIED_OVERLAY_FINAL_SAMPLING_V1,
        'build_certification': 'runtime_reuse_over_certified_cold',
        'allow_runtime_reuse_certification': True,
        'promote_initial_certified_measure_as_pair1': True,
        'sampling_trigger': 'final_nomination_only',
        'replay_mode': 'full',
        'description': (
            'Layered certification v1: pure ee_runtime.json changes over a certified independent_cold ancestor '
            'with verified identical wheels, deployment parent, and environment_sha256 reuse certified artifacts '
            '(promoting their initial full measurement directly to Pair 1); Python/Triton/JIT-CUDA/C++/Rust changes '
            'still require independent_cold build; milestone sampling runs as a full independent challenge at '
            'final_nomination while preserving all historical sampling outcomes and no-free-redraws.'
        ),
    },
}

_NATIVE_SUFFIXES = frozenset({
    '.cu', '.cuh', '.cc', '.cpp', '.cxx', '.c', '.h', '.hpp', '.hxx', '.inl',
    '.ptx', '.cubin', '.fatbin', '.so', '.a', '.o',
})
_BUILD_MANIFEST_NAMES = frozenset({
    'cmakelists.txt', 'setup.py', 'setup.cfg', 'pyproject.toml', 'cargo.toml', 'cargo.lock', 'build.rs',
})


def resolve_confirmation_policy(policy=None):
    """Resolve a confirmation/evaluation policy name or dict to its canonical definition."""
    if policy is None:
        return dict(CONFIRMATION_POLICIES[LEGACY_CONFIRMATION_POLICY])
    if isinstance(policy, str):
        if policy not in CONFIRMATION_POLICIES:
            raise ValueError(f'unknown confirmation policy: {policy}')
        return dict(CONFIRMATION_POLICIES[policy])
    if isinstance(policy, dict):
        ver = policy.get('version')
        if ver not in CONFIRMATION_POLICIES:
            raise ValueError(f'unknown confirmation policy: {ver}')
        expected = CONFIRMATION_POLICIES[ver]
        if policy != expected:
            raise ValueError('confirmation policy payload does not match registered definition')
        return dict(expected)
    raise ValueError('invalid confirmation policy specification')


def _classify_path(path: str) -> str:
    """Classify a changed file path by real compilation/runtime impact (never misclassifying JIT C++/CUDA as Python)."""
    if path == startup.PATH:
        return 'runtime_config'
    leaf = PurePosixPath(path)
    low_name = leaf.name.casefold()
    low_suffix = leaf.suffix.casefold()
    if low_name in _BUILD_MANIFEST_NAMES or low_name.startswith('requirements'):
        return 'build_manifest'
    if path.startswith('rust/') or low_suffix == '.rs':
        return 'rust_native'
    if path.startswith('sgl-kernel/') or low_suffix in _NATIVE_SUFFIXES:
        # Explicitly catches python/sglang/jit_kernel/*.cu, *.cuh, *.cpp, etc.
        if path.startswith('python/sglang/jit_kernel/'):
            return 'jit_native'
        return 'aot_native'
    if path.startswith('python/sglang/jit_kernel/'):
        return 'jit_python'
    if path.startswith('python/') and low_suffix in ('.py', '.pyi', '.triton'):
        return 'python_source'
    if path.startswith('python/') and low_suffix in ('.json', '.yaml', '.yml'):
        return 'python_config'
    if path.startswith('test/'):
        return 'test'
    if low_suffix in ('.md', '.rst'):
        return 'doc'
    return 'unknown'


def _effective_files(engine, base_files):
    out = dict(base_files)
    for path in getattr(engine, 'deleted', ()) or ():
        out.pop(path, None)
    edits = getattr(engine, 'edits', None)
    if edits is not None:
        out.update(dict(edits))
    elif hasattr(engine, 'files'):
        out.update(dict(getattr(engine, 'files') or {}))
    return out


def classify_build_impact(candidate, parent, contract=None):
    """Inspect real source, build_args, asset, and dependency differences between candidate and parent.

    Returns a structured dict explaining exact impact classes and whether pure runtime-artifact
    reuse is strictly permitted. Never relies on v3_level3_components._kind()'s broad 'python' bucket.
    """
    reasons = []
    changed_files = {}
    base_files = getattr(contract, 'base', {}) if contract is not None else {}
    cand_files = _effective_files(candidate, base_files)
    parent_files = _effective_files(parent, base_files)

    cand_args = getattr(candidate, 'build_args', {}) or {}
    parent_args = getattr(parent, 'build_args', {}) or {}
    if cand_args != parent_args:
        reasons.append('build_args_changed')

    cand_deps = tuple(getattr(candidate, 'python_deps', ()) or ())
    parent_deps = tuple(getattr(parent, 'python_deps', ()) or ())
    if cand_deps != parent_deps:
        reasons.append('python_deps_changed')

    cand_assets = dict(getattr(candidate, 'assets', {}) or {})
    parent_assets = dict(getattr(parent, 'assets', {}) or {})
    if cand_assets != parent_assets:
        reasons.append('assets_changed')

    all_paths = set(cand_files) | set(parent_files)
    for path in sorted(all_paths):
        old = parent_files.get(path)
        new = cand_files.get(path)
        if old == new:
            continue
        changed_files[path] = _classify_path(path)

    kinds = sorted(set(changed_files.values()))
    non_runtime_paths = [p for p, k in changed_files.items() if k != 'runtime_config']
    if non_runtime_paths:
        reasons.append('non_runtime_files_changed')

    runtime_only_reusable = (
        not reasons
        and bool(changed_files)
        and set(changed_files.values()) == {'runtime_config'}
    )
    identical_source = not reasons and not changed_files
    return dict(
        changed_files=changed_files,
        impact_kinds=kinds,
        identical_source=identical_source,
        runtime_only_reusable=runtime_only_reusable,
        requires_independent_cold=not (runtime_only_reusable or identical_source),
        blocking_reasons=reasons,
    )


def _is_hex64(value) -> bool:
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _wheel_map(build_data: dict) -> dict | None:
    if not isinstance(build_data, dict):
        return None
    raw = build_data.get('wheels')
    if raw is None:
        raw = build_data.get('base_wheels')
    if not isinstance(raw, dict) or not raw:
        return None
    if not all(isinstance(k, str) and _is_hex64(v) for k, v in raw.items()):
        return None
    return dict(raw)


def evaluate_build_certification(engine_id, build_result, *, receipts, engines, contract,
                                 confirmation_policy=None, _seen=None):
    """Verify whether a develop_build WorkerResult is certified under confirmation_policy.

    Returns dict(certified: bool, kind: str | None, cold_ancestor_build: str | None,
                 cold_ancestor_engine: str | None, reason: str, impact: dict | None).
    """
    policy = resolve_confirmation_policy(confirmation_policy)
    if build_result is None or getattr(build_result, 'operation', None) != 'develop_build':
        return dict(certified=False, kind=None, cold_ancestor_build=None, cold_ancestor_engine=None,
                    reason='missing_build', impact=None)
    if getattr(build_result, 'status', None) != 'built' or getattr(build_result, 'engine', None) != engine_id:
        return dict(certified=False, kind=None, cold_ancestor_build=None, cold_ancestor_engine=None,
                    reason='unbuilt_or_engine_mismatch', impact=None)
    data = getattr(build_result, 'data', None) or {}
    mode = data.get('build_mode')
    if mode == 'independent_cold':
        out = dict(
            certified=True,
            kind='independent_cold',
            policy=policy['version'],
            cold_ancestor_build=build_result.evidence,
            cold_ancestor_engine=engine_id,
            reason='independent_cold_build',
            impact=None,
        )
        if isinstance(data.get('artifact_reuse'), str):
            out['artifact_reuse'] = data['artifact_reuse']
        if _is_hex64(data.get('restored_from_build')):
            out['restored_from_build'] = data['restored_from_build']
        return out
    if not policy['allow_runtime_reuse_certification']:
        return dict(certified=False, kind=None, cold_ancestor_build=None, cold_ancestor_engine=None,
                    reason='policy_requires_independent_cold', impact=None)
    if mode != 'component_source_only':
        return dict(certified=False, kind=None, cold_ancestor_build=None, cold_ancestor_engine=None,
                    reason=f'build_mode_not_source_only:{mode}', impact=None)
    seen = set() if _seen is None else set(_seen)
    if build_result.evidence in seen:
        return dict(certified=False, kind=None, cold_ancestor_build=None, cold_ancestor_engine=None,
                    reason='parent_build_cycle', impact=None)
    seen.add(build_result.evidence)

    parent_ev = data.get('parent_build')
    parent_res = receipts.get(parent_ev) if isinstance(parent_ev, str) else None
    if parent_res is None or parent_res.operation != 'develop_build' or parent_res.status != 'built':
        return dict(certified=False, kind=None, cold_ancestor_build=None, cold_ancestor_engine=None,
                    reason='missing_parent_build_receipt', impact=None)
    cand_obj = engines.get(engine_id)
    parent_obj = engines.get(parent_res.engine)
    if cand_obj is None or parent_obj is None:
        return dict(certified=False, kind=None, cold_ancestor_build=None, cold_ancestor_engine=None,
                    reason='missing_engine_source_for_diff', impact=None)

    impact = classify_build_impact(cand_obj, parent_obj, contract)
    if not (impact['runtime_only_reusable'] or impact['identical_source']):
        return dict(certified=False, kind=None, cold_ancestor_build=None, cold_ancestor_engine=None,
                    reason='source_diff_not_pure_runtime', impact=impact)

    parent_data = parent_res.data or {}
    env_sha = data.get('environment_sha256')
    parent_env_sha = parent_data.get('environment_sha256')
    if not (_is_hex64(env_sha) and env_sha == parent_env_sha):
        return dict(certified=False, kind=None, cold_ancestor_build=None, cold_ancestor_engine=None,
                    reason='environment_sha256_mismatch', impact=impact)

    dep_parent = data.get('parent_deployment')
    parent_dep = parent_data.get('deployment')
    if not (_is_hex64(dep_parent) and _is_hex64(parent_dep) and dep_parent == parent_dep):
        return dict(certified=False, kind=None, cold_ancestor_build=None, cold_ancestor_engine=None,
                    reason='parent_deployment_mismatch', impact=impact)

    child_wheels = _wheel_map(data)
    parent_wheels = _wheel_map(parent_data)
    if child_wheels is None or parent_wheels is None or child_wheels != parent_wheels:
        return dict(certified=False, kind=None, cold_ancestor_build=None, cold_ancestor_engine=None,
                    reason='wheel_hashes_mismatch', impact=impact)

    parent_cert = evaluate_build_certification(
        parent_res.engine, parent_res,
        receipts=receipts, engines=engines, contract=contract,
        confirmation_policy=policy, _seen=seen,
    )
    if not parent_cert['certified']:
        return dict(certified=False, kind=None, cold_ancestor_build=None, cold_ancestor_engine=None,
                    reason=f"uncertified_parent:{parent_cert['reason']}", impact=impact)

    return dict(
        certified=True,
        kind='certified_runtime_reuse',
        policy=policy['version'],
        parent_build=parent_ev,
        parent_engine=parent_res.engine,
        cold_ancestor_build=parent_cert['cold_ancestor_build'],
        cold_ancestor_engine=parent_cert['cold_ancestor_engine'],
        environment_sha256=env_sha,
        parent_deployment=dep_parent,
        deployment=data.get('deployment'),
        reason='verified_pure_runtime_over_certified_parent',
        impact=impact,
    )
