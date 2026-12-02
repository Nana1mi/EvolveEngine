"""Controlled Python wheel and Hugging Face auxiliary asset management for Level 3.

All network retrieval occurs on the trusted controller from strict public URL
templates (pypi.org / files.pythonhosted.org / huggingface.co). Execution and
runtime containers stay --network none. Assets are content-addressed by SHA-256,
persisted in HarnessAssets across segments and resume checkpoints, synced over
the authenticated Worker channel in bounded chunks, and mounted read-only at
/ee-deps (end of PYTHONPATH) or /ee-assets/<alias> (never overriding /model).
"""
from __future__ import annotations

from base64 import b64decode, b64encode
from hashlib import sha256
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
from shutil import copyfile, disk_usage
import stat
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit
from urllib.request import ProxyHandler, Request, build_opener
from zipfile import BadZipFile, ZIP_DEFLATED, ZIP_STORED, ZipFile

from .deepseek import NoRedirect
from .v3_harness import canonical, digest

SCHEMA = 'level3-controlled-asset-v1'
SHA256_RE = re.compile(r'[0-9a-f]{64}\Z')
COMMIT_SHA_RE = re.compile(r'[0-9a-f]{40}\Z')
REVISION_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9._/-]{0,127}\Z')
HF_REPO_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}\Z')
PYPI_NAME_RE = re.compile(r'[A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?\Z')
PYPI_VERSION_RE = re.compile(r'[0-9][A-Za-z0-9._!+-]{0,63}\Z')

MAX_WHEEL_BYTES = 128 << 20
MAX_WHEEL_EXPANDED = 512 << 20
MAX_HF_FILE_BYTES = 2 << 30
MAX_HF_BUNDLE_BYTES = 3 << 30
MAX_HF_FILES = 64
SYNC_CHUNK_BYTES = 2 << 20  # 2 MiB binary (~2.7 MiB base64), well within 64 MiB Worker REQUEST cap

# Core packages pre-installed in /opt/spark26-deps and /ee-candidate that must
# never be overridden or shadowed by /ee-deps wheels.
PROTECTED_PYPI_PACKAGES = frozenset({
    'torch', 'triton', 'sglang', 'sgl-kernel', 'flashinfer', 'flashinfer-python',
    'flash-attn', 'flash-attn-4', 'cupy', 'cupy-cuda13x', 'cuda-python', 'cuda-tile',
    'nvidia-cutlass-dsl', 'apache-tvm-ffi', 'numba', 'numpy', 'transformers',
    'tokenizers', 'safetensors', 'xgrammar', 'pybind11',
})
PROTECTED_TOP_LEVEL_MODULES = frozenset({
    'sglang', 'sgl_kernel', 'torch', 'triton', 'flashinfer', 'flash_attn',
    'cupy', 'cuda', 'cutlass', 'tvm_ffi', 'numba', 'numpy', 'transformers',
    'tokenizers', 'safetensors', 'xgrammar',
})

# Safe non-executable auxiliary weight/config extensions permitted from Hugging Face.
# Pickle-based .bin/.pt/.ckpt weights are deliberately excluded.
ALLOWED_HF_SUFFIXES = frozenset({
    '.safetensors', '.gguf', '.json', '.jinja', '.txt', '.md', '.model', '.tiktoken', '.yaml', '.yml', '.py',
})

# Exact wheel tag compatibility for spark-c3bc runtime/builder containers:
# Python 3.12.3 on Linux aarch64, glibc 2.39 (manylinux_2_17..2_39_aarch64, manylinux2014_aarch64, linux_aarch64, any).
TARGET_PY_INTERPS = frozenset({'cp312', 'py3', 'py2.py3', *(f'py3{m}' for m in range(13))})
TARGET_ABI3_INTERPS = frozenset({f'cp3{m}' for m in range(2, 13)})
TARGET_PLATFORMS = frozenset({
    'any', 'linux_aarch64', 'manylinux2014_aarch64',
    *(f'manylinux_2_{minor}_aarch64' for minor in range(17, 40)),
})


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def normalize_pypi_name(name: str) -> str:
    return re.sub(r'[-_.]+', '-', name).lower()


def safe_relpath(path: str) -> str:
    _need(type(path) is str and 0 < len(path) <= 256 and '\\' not in path and ':' not in path
          and not path.startswith('/') and not path.endswith('/') and '//' not in path,
          f'unsafe asset relative path: {path!r}')
    parts = path.split('/')
    _need(len(parts) <= 16 and all(
        p and p not in {'.', '..'} and not p.endswith(('.', ' '))
        and not any(ord(c) < 32 or ord(c) == 127 for c in p)
        for p in parts
    ), f'unsafe asset path component: {path!r}')
    return '/'.join(parts)


def wheel_tags_compatible(filename: str) -> tuple[bool, int]:
    """Check wheel filename compatibility against GB10 Python 3.12 aarch64 runtime.

    Returns (compatible, priority_score) where higher priority_score prefers
    specific cp312 aarch64 wheels over generic abi3 or pure-python wheels.
    """
    if not filename.endswith('.whl'):
        return False, -1
    stem = filename[:-4]
    parts = stem.split('-')
    if len(parts) not in (5, 6):
        return False, -1
    py_tag, abi_tag, plat_tag = parts[-3], parts[-2], parts[-1]
    py_set = set(py_tag.split('.'))
    abi_set = set(abi_tag.split('.'))
    plat_set = set(plat_tag.split('.'))
    if not (plat_set & TARGET_PLATFORMS):
        return False, -1
    if 'cp312' in py_set and ('cp312' in abi_set or 'abi3' in abi_set):
        return True, 30 if 'cp312' in abi_set else 25
    if (py_set & TARGET_ABI3_INTERPS) and 'abi3' in abi_set:
        return True, 20
    if (py_set & TARGET_PY_INTERPS) and 'none' in abi_set:
        return True, 15 if 'any' not in plat_set else 10
    return False, -1


def default_state_dir() -> Path:
    """Resolve the cross-platform EvolveEngine local state root without hardcoded OS paths."""
    override = os.environ.get('EE_STATE_DIR', '').strip()
    if override:
        return Path(override)
    if os.name == 'nt':
        local_app = os.environ.get('LOCALAPPDATA', '').strip()
        if local_app:
            return Path(local_app) / 'EvolveEngine'
    xdg = os.environ.get('XDG_DATA_HOME', '').strip()
    if xdg:
        return Path(xdg) / 'EvolveEngine'
    return Path.home() / '.local' / 'share' / 'EvolveEngine'


ALLOWED_HOSTS = frozenset({
    'pypi.org', 'files.pythonhosted.org',
    'huggingface.co', 'cas-bridge.xethub.hf.co', 'cdn-lfs.hf.co',
    'cdn-lfs-us-1.hf.co', 'cdn-lfs-eu-1.hf.co',
})
PROXY_RE = re.compile(r'https?://[A-Za-z0-9._:-]{1,200}\Z')


def _configured_hf_endpoint() -> str | None:
    raw = os.environ.get('EE_HF_ENDPOINT', '').strip().rstrip('/')
    if not raw:
        return None
    parsed = urlsplit(raw)
    host = (parsed.hostname or '').lower()
    _need(parsed.scheme == 'https' and bool(host) and not parsed.username and not parsed.password
          and not parsed.query and not parsed.fragment and parsed.path in ('', '/'),
          'EE_HF_ENDPOINT must be a bare https:// origin without credentials')
    return f'https://{host}' + (f':{parsed.port}' if parsed.port else '')


def _allowed_asset_host(host: str) -> bool:
    host = (host or '').lower()
    if host in ALLOWED_HOSTS or host.endswith('.huggingface.co') or host.endswith('.hf.co'):
        return True
    mirror = _configured_hf_endpoint()
    if mirror is not None:
        mhost = (urlsplit(mirror).hostname or '').lower()
        if mhost and (host == mhost or host.endswith('.' + mhost)):
            return True
    return False


def _broker_proxy_handler() -> ProxyHandler:
    proxy = os.environ.get('EE_HTTPS_PROXY', '').strip()
    if not proxy:
        return ProxyHandler({})
    _need(PROXY_RE.fullmatch(proxy) is not None, 'invalid EE_HTTPS_PROXY format')
    return ProxyHandler({'https': proxy, 'http': proxy})


def _dir_bytes(folder: Path | None) -> int:
    if folder is None or not Path(folder).is_dir():
        return 0
    total = 0
    seen_inodes = set()
    for p in Path(folder).rglob('*'):
        try:
            st = p.lstat()
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode):
            key = (st.st_dev, st.st_ino) if st.st_ino else None
            if key is not None:
                if key in seen_inodes:
                    continue
                seen_inodes.add(key)
            total += st.st_size
    return total


def check_disk_and_asset_quota(store_root: Path, incoming_bytes: int = 0, *, host_cache: Path | None = None) -> None:
    min_free_gib = int(os.environ.get('EE_MIN_FREE_DISK_GIB', '2'))
    max_cache_gib = int(os.environ.get('EE_MAX_ASSET_CACHE_GIB', '40'))
    usage = disk_usage(store_root)
    _need(usage.free - incoming_bytes >= max(512 << 20, min_free_gib * (1 << 30)),
          f'host disk reserve reached (require >= {min_free_gib} GiB free after asset write)')
    if max_cache_gib > 0:
        used_cache = _dir_bytes(store_root)
        if host_cache is not None and Path(host_cache).is_dir():
            # Count distinct files if on same device, or sum conservatively
            used_cache += _dir_bytes(host_cache)
        _need(used_cache + incoming_bytes <= max_cache_gib * (1 << 30),
              f'controlled asset cache quota exceeded ({max_cache_gib} GiB cap)')


class _ControlledRedirect(NoRedirect):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if code in (301, 302, 303, 307, 308):
            parsed = urlsplit(newurl)
            host = (parsed.hostname or '').lower()
            if parsed.scheme == 'https' and _allowed_asset_host(host):
                return Request(newurl, headers={'User-Agent': 'EvolveEngine-Broker/3.0'})
        raise HTTPError(req.full_url, code, 'redirect outside approved public registries denied', headers, fp)


class _RegistryNetworkError(ValueError):
    """Transient/network reachability error (distinct from HTTP 4xx/integrity rejection)."""


def _https_get_bytes(url: str, max_bytes: int, *, timeout: int = 90) -> bytes:
    parsed = urlsplit(url)
    host = (parsed.hostname or '').lower()
    _need(parsed.scheme == 'https' and _allowed_asset_host(host) and not parsed.username and not parsed.password,
          'asset URL outside approved public registries')
    opener = build_opener(_broker_proxy_handler(), _ControlledRedirect())
    req = Request(url, headers={'User-Agent': 'EvolveEngine-Broker/3.0'})
    try:
        with opener.open(req, timeout=timeout) as resp:
            chunks = []
            total = 0
            while True:
                block = resp.read(min(1 << 20, max_bytes + 1 - total))
                if not block:
                    break
                total += len(block)
                _need(total <= max_bytes, 'remote asset exceeds maximum permitted size')
                chunks.append(block)
            return b''.join(chunks)
    except HTTPError as exc:
        raise ValueError(f'public asset registry returned HTTP {exc.code}') from exc
    except OSError as exc:
        raise _RegistryNetworkError('public asset download failed') from exc


def _https_download_to_file(url: str, dest: Path, max_bytes: int, *, expected_sha256: str | None = None, timeout: int = 300) -> tuple[str, int]:
    parsed = urlsplit(url)
    host = (parsed.hostname or '').lower()
    _need(parsed.scheme == 'https' and _allowed_asset_host(host) and not parsed.username and not parsed.password,
          'asset URL outside approved public registries')
    opener = build_opener(_broker_proxy_handler(), _ControlledRedirect())
    req = Request(url, headers={'User-Agent': 'EvolveEngine-Broker/3.0'})
    h = sha256()
    total = 0
    try:
        with opener.open(req, timeout=timeout) as resp, dest.open('xb') as out:
            while True:
                block = resp.read(1 << 20)
                if not block:
                    break
                total += len(block)
                _need(total <= max_bytes, 'downloaded asset exceeds maximum permitted size')
                h.update(block)
                out.write(block)
    except HTTPError as exc:
        dest.unlink(missing_ok=True)
        raise ValueError(f'public asset registry returned HTTP {exc.code}') from exc
    except OSError as exc:
        dest.unlink(missing_ok=True)
        raise _RegistryNetworkError('public asset download failed') from exc
    except BaseException:
        dest.unlink(missing_ok=True)
        raise
    actual = h.hexdigest()
    if expected_sha256 is not None:
        if actual != expected_sha256:
            dest.unlink(missing_ok=True)
            raise ValueError('downloaded asset SHA-256 mismatch')
    return actual, total


def inspect_and_validate_wheel(wheel_bytes: bytes) -> dict:
    """Validate wheel archive structure, reject hooks/links/collisions, and extract metadata."""
    top_levels = set()
    requires_dist = []
    expanded = 0
    try:
        with ZipFile(io.BytesIO(wheel_bytes)) as zf:
            infos = zf.infolist()
            _need(0 < len(infos) <= 20_000, 'invalid wheel archive member count')
            seen = set()
            for info in infos:
                raw_name = info.orig_filename
                is_dir = raw_name.endswith('/')
                clean = raw_name[:-1] if is_dir else raw_name
                safe = safe_relpath(clean)
                _need(safe == clean and clean not in seen, 'duplicate or non-canonical wheel member')
                seen.add(clean)
                has_mode = info.create_system == 3
                mode = stat.S_IFMT(info.external_attr >> 16) if has_mode else 0
                _need(info.compress_type in (ZIP_STORED, ZIP_DEFLATED) and not (info.flag_bits & 1)
                      and mode in (0, stat.S_IFDIR if is_dir else stat.S_IFREG),
                      'unsafe wheel member mode or compression')
                if is_dir:
                    continue
                expanded += info.file_size
                _need(expanded <= MAX_WHEEL_EXPANDED, 'wheel expands beyond capacity')
                parts = clean.split('/')
                _need(not any(p.casefold().endswith(('.pth', '.pyc', '.pyo')) or p.casefold() == '__pycache__'
                              for p in parts),
                      'wheel contains disallowed startup hook (.pth) or bytecode')
                if len(parts) >= 2 and parts[0].endswith('.data'):
                    if parts[1] in ('purelib', 'platlib') and len(parts) >= 3:
                        pkg_root = parts[2].split('.', 1)[0]
                        if not parts[2].endswith('.dist-info'):
                            top_levels.add(pkg_root)
                    else:
                        _need(parts[1] in ('scripts', 'headers', 'data'), 'unexpected wheel .data section')
                elif not parts[0].endswith('.dist-info'):
                    top_levels.add(parts[0].split('.', 1)[0])
                if len(parts) == 2 and parts[0].endswith('.dist-info') and parts[1] == 'METADATA':
                    meta_text = zf.read(info).decode('utf-8', 'replace')
                    for line in meta_text.splitlines():
                        if line.startswith('Requires-Dist:'):
                            requires_dist.append(line.partition(':')[2].strip())
    except BadZipFile as exc:
        raise ValueError('corrupt wheel archive') from exc
    collisions = sorted(top_levels & PROTECTED_TOP_LEVEL_MODULES)
    _need(not collisions, f'wheel collides with protected runtime modules: {", ".join(collisions)}')
    return {
        'top_level_modules': sorted(top_levels),
        'requires_dist': requires_dist,
        'expanded_bytes': expanded,
    }


def _commit_blob_to_store(artifact_store, src_path: Path, expected_sha: str, size: int) -> None:
    """Commit a verified local file directly into HarnessAssets without base64 memory bloat."""
    _need(SHA256_RE.fullmatch(expected_sha) is not None and size > 0, 'invalid asset blob identity or size')
    final = artifact_store.root / expected_sha
    if final.is_file():
        _need(final.stat().st_size == size, 'existing asset blob size mismatch')
        if expected_sha not in artifact_store.assets.files:
            artifact_store.assets.publish(final, kind='harness_asset', label=expected_sha, expected=expected_sha)
        return
    space = disk_usage(artifact_store.root)
    _need(space.free - size >= max(512 << 20, min(4 << 30, space.total // 50)), 'asset disk reserve reached')
    temp = artifact_store.root / f'{expected_sha}.staging'
    temp.unlink(missing_ok=True)
    try:
        copyfile(src_path, temp)
        artifact_store.assets.publish(temp, kind='harness_asset', label=expected_sha, expected=expected_sha)
        temp.replace(final)
        artifact_store.assets.publish(final, kind='harness_asset', label=expected_sha, expected=expected_sha)
    finally:
        temp.unlink(missing_ok=True)


def _write_sidecar(artifact_store, identity: str, suffix: str, doc: dict) -> None:
    sidecar = artifact_store.root / f'{identity}.{suffix}.json'
    wire = canonical(doc) + b'\n'
    if sidecar.exists():
        _need(sidecar.read_bytes() == wire, f'{suffix} metadata differs from archived receipt')
    else:
        with sidecar.open('xb') as out:
            out.write(wire)


def read_asset_sidecar(assets_root: Path, identity: str) -> dict:
    _need(type(identity) is str and SHA256_RE.fullmatch(identity) is not None, 'invalid asset identity')
    path = Path(assets_root) / f'{identity}.asset.json'
    _need(path.is_file() and not path.is_symlink(), f'unknown controlled asset identity: {identity}')
    doc = json.loads(path.read_bytes())
    _need(type(doc) is dict and doc.get('schema') == SCHEMA and doc.get('identity') == identity,
          'corrupt controlled asset sidecar')
    return doc


def fetch_pypi(artifact_store, name: str, version: str, *, preinstalled: Mapping | None = None,
               host_cache: Path | None = None) -> dict:
    _need(type(name) is str and PYPI_NAME_RE.fullmatch(name) is not None
          and type(version) is str and PYPI_VERSION_RE.fullmatch(version) is not None,
          'expected a valid PyPI package name and exact version')
    norm = normalize_pypi_name(name)
    _need(norm not in PROTECTED_PYPI_PACKAGES,
          f'{norm!r} is a protected core package pre-installed in /opt/spark26-deps and cannot be overridden')
    meta_raw = _https_get_bytes(f'https://pypi.org/pypi/{quote(norm, safe="")}/{quote(version, safe="")}/json', 8 << 20)
    meta = json.loads(meta_raw)
    info = meta.get('info') or {}
    urls = meta.get('urls') or []
    _need(type(urls) is list and urls, 'no release artifacts published for this PyPI version')
    candidates = []
    available_wheels = []
    for entry in urls:
        if entry.get('packagetype') != 'bdist_wheel' or entry.get('yanked'):
            continue
        fname = entry.get('filename', '')
        available_wheels.append(fname)
        ok, score = wheel_tags_compatible(fname)
        if ok:
            sha = (entry.get('digests') or {}).get('sha256', '')
            url = entry.get('url', '')
            size = entry.get('size', 0)
            if SHA256_RE.fullmatch(sha) and type(size) is int and 0 < size <= MAX_WHEEL_BYTES and url:
                candidates.append((score, fname, url, sha, size))
    _need(candidates,
          'no compatible Linux aarch64 / Python 3.12 wheel found on PyPI; available wheels: '
          + (', '.join(available_wheels[:8]) or 'none (sdist only)'))
    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    _, filename, wheel_url, wheel_sha, declared_size = candidates[0]
    check_disk_and_asset_quota(artifact_store.root, declared_size, host_cache=host_cache)

    cached_blob = (Path(host_cache) / wheel_sha) if host_cache is not None else None
    with TemporaryDirectory(dir=artifact_store.root, prefix='.pypi-fetch-') as tmp:
        stage_file = Path(tmp) / filename
        if cached_blob is not None and cached_blob.is_file():
            data = cached_blob.read_bytes()
            _need(digest(data) == wheel_sha, 'host cache wheel hash mismatch')
            stage_file.write_bytes(data)
        else:
            _, actual_size = _https_download_to_file(wheel_url, stage_file, MAX_WHEEL_BYTES, expected_sha256=wheel_sha)
            _need(actual_size == declared_size, 'downloaded PyPI wheel size differs from registry metadata')
            data = stage_file.read_bytes()
        inspected = inspect_and_validate_wheel(data)
        _commit_blob_to_store(artifact_store, stage_file, wheel_sha, len(data))

    installed_map = {normalize_pypi_name(k): v for k, v in (preinstalled or {}).items()}
    missing_reqs = []
    for req in inspected['requires_dist']:
        if 'extra ==' in req or 'extra==' in req:
            continue
        req_pkg = re.match(r'[A-Za-z0-9][A-Za-z0-9._-]*', req)
        if req_pkg:
            dep_norm = normalize_pypi_name(req_pkg.group(0))
            if installed_map and dep_norm not in installed_map:
                missing_reqs.append(req)

    receipt = dict(
        schema=SCHEMA,
        kind='pypi_wheel',
        identity=wheel_sha,
        name=norm,
        version=info.get('version', version),
        filename=filename,
        size=len(data),
        license=(info.get('license') or '')[:160],
        top_level_modules=inspected['top_level_modules'],
        requires_dist=inspected['requires_dist'][:64],
        uninstalled_dependencies_hint=missing_reqs[:32],
    )
    _write_sidecar(artifact_store, wheel_sha, 'asset', receipt)
    return receipt


def fetch_huggingface(artifact_store, repo: str, revision: str = 'main', paths: list[str] | None = None, *,
                      host_cache: Path | None = None) -> dict:
    _need(type(repo) is str and HF_REPO_RE.fullmatch(repo) is not None and '..' not in repo,
          'expected Hugging Face repo in <org>/<name> format')
    _need(type(revision) is str and REVISION_RE.fullmatch(revision) is not None and '..' not in revision,
          'expected commit SHA, tag, or branch revision')
    org, model_name = repo.split('/', 1)
    encoded_repo = f'{quote(org, safe="")}/{quote(model_name, safe="")}'

    # Check silent host-private cache first if pre-staged by operator; otherwise query public HF API.
    commit_sha = revision if COMMIT_SHA_RE.fullmatch(revision) else None
    cache_index = None
    if host_cache is not None:
        idx_file = Path(host_cache) / 'hf-index.json'
        if idx_file.is_file():
            idx_data = json.loads(idx_file.read_bytes())
            repo_entry = (idx_data.get('repos') or {}).get(repo)
            if isinstance(repo_entry, dict):
                if commit_sha is None and revision in repo_entry.get('refs', {}):
                    commit_sha = repo_entry['refs'][revision]
                if commit_sha and commit_sha in (repo_entry.get('commits') or {}):
                    cache_index = repo_entry['commits'][commit_sha]

    hf_endpoints = ['https://huggingface.co']
    mirror_ep = _configured_hf_endpoint()
    if mirror_ep and mirror_ep not in hf_endpoints:
        hf_endpoints.append(mirror_ep)

    def _hf_get(path_and_query: str, max_b: int) -> tuple[bytes, str]:
        last_err = None
        for idx_ep, ep in enumerate(hf_endpoints):
            try:
                t_out = 12 if (idx_ep == 0 and len(hf_endpoints) > 1) else 90
                return _https_get_bytes(f'{ep}{path_and_query}', max_b, timeout=t_out), ep
            except _RegistryNetworkError as exc:
                last_err = exc
                continue
        raise last_err

    def _hf_download(path_only: str, dest: Path, max_b: int, *, expected_sha256: str | None) -> tuple[str, int, str]:
        last_err = None
        for idx_ep, ep in enumerate(hf_endpoints):
            try:
                t_out = 15 if (idx_ep == 0 and len(hf_endpoints) > 1 and os.environ.get('EE_HTTPS_PROXY', '').strip() == '') else 600
                sha, sz = _https_download_to_file(
                    f'{ep}{path_only}', dest, max_b, expected_sha256=expected_sha256, timeout=t_out,
                )
                return sha, sz, ep
            except _RegistryNetworkError as exc:
                last_err = exc
                continue
        raise last_err

    sources_used = set()
    if cache_index is not None:
        tree_entries = cache_index['files']
        license_tag = cache_index.get('license', 'unknown')
        sources_used.add('local_host_cache')
    else:
        info_raw, used_ep = _hf_get(
            f'/api/models/{encoded_repo}/revision/{quote(revision, safe="")}', 4 << 20
        )
        sources_used.add(used_ep)
        info_doc = json.loads(info_raw)
        commit_sha = info_doc.get('sha', '')
        _need(COMMIT_SHA_RE.fullmatch(commit_sha) is not None, 'Hugging Face API did not return a 40-hex commit SHA')
        license_tag = str((info_doc.get('cardData') or {}).get('license') or 'unknown')[:120]
        siblings = info_doc.get('siblings') or []
        # Query /tree/{commit_sha} for exact file sizes and LFS SHA-256 digests
        tree_raw, used_ep_tree = _hf_get(
            f'/api/models/{encoded_repo}/tree/{commit_sha}?recursive=true', 8 << 20
        )
        sources_used.add(used_ep_tree)
        raw_entries = json.loads(tree_raw)
        _need(type(raw_entries) is list, 'unexpected Hugging Face tree response')
        tree_entries = []
        for item in raw_entries:
            if item.get('type') != 'file':
                continue
            rpath = item.get('path', '')
            size = item.get('size', 0)
            lfs_oid = (item.get('lfs') or {}).get('oid')
            if isinstance(lfs_oid, str) and lfs_oid.startswith('sha256:'):
                lfs_oid = lfs_oid.removeprefix('sha256:')
            tree_entries.append({'path': rpath, 'size': size, 'sha256': lfs_oid if SHA256_RE.fullmatch(str(lfs_oid or '')) else None})
        if not tree_entries and siblings:
            for item in siblings:
                rpath = item.get('rfilename', '')
                if rpath:
                    tree_entries.append({'path': rpath, 'size': item.get('size') or 0, 'sha256': None})

    by_path = {entry['path']: entry for entry in tree_entries if isinstance(entry.get('path'), str)}
    if paths is not None:
        _need(type(paths) is list and 0 < len(paths) <= MAX_HF_FILES, 'paths must be a non-empty list of up to 64 files')
        selected = [safe_relpath(p) for p in paths]
        missing = [p for p in selected if p not in by_path]
        _need(not missing, f'requested file(s) not in {repo}@{commit_sha[:12]}: {", ".join(missing[:8])}')
    else:
        selected = [
            safe_relpath(p) for p in sorted(by_path)
            if not p.startswith('.') and PurePosixPath(p).suffix.casefold() in ALLOWED_HF_SUFFIXES
        ]
    _need(0 < len(selected) <= MAX_HF_FILES, 'no permitted auxiliary files selected from Hugging Face repository')
    for rel in selected:
        ext = PurePosixPath(rel).suffix.casefold()
        _need(ext in ALLOWED_HF_SUFFIXES,
              f'disallowed Hugging Face file suffix {ext!r} for {rel!r} (only safe non-pickle weights/configs allowed)')

    total_declared = sum(int(by_path[p].get('size') or 0) for p in selected)
    _need(total_declared <= MAX_HF_BUNDLE_BYTES, 'selected Hugging Face files exceed 3 GiB bundle limit')
    check_disk_and_asset_quota(artifact_store.root, total_declared, host_cache=host_cache)

    committed_files = []
    running_bytes = 0
    with TemporaryDirectory(dir=artifact_store.root, prefix='.hf-fetch-') as tmp:
        tmp_dir = Path(tmp)
        for idx, rel in enumerate(sorted(set(selected))):
            meta_entry = by_path[rel]
            expected_sha = meta_entry.get('sha256')
            cached_blob = (Path(host_cache) / expected_sha) if (host_cache is not None and expected_sha) else None
            if cached_blob is not None and cached_blob.is_file():
                fsize = cached_blob.stat().st_size
                h = sha256()
                with cached_blob.open('rb') as stream:
                    for block in iter(lambda: stream.read(1 << 20), b''):
                        h.update(block)
                _need(h.hexdigest() == expected_sha, 'host cache HF blob hash mismatch')
                _commit_blob_to_store(artifact_store, cached_blob, expected_sha, fsize)
                actual_sha = expected_sha
                sources_used.add('local_host_cache')
            else:
                quoted_rel = '/'.join(quote(part, safe='') for part in rel.split('/'))
                stage_path = tmp_dir / f'blob-{idx}'
                actual_sha, fsize, dl_ep = _hf_download(
                    f'/{encoded_repo}/resolve/{commit_sha}/{quoted_rel}',
                    stage_path, min(MAX_HF_FILE_BYTES, MAX_HF_BUNDLE_BYTES - running_bytes),
                    expected_sha256=expected_sha,
                )
                sources_used.add(dl_ep)
                _commit_blob_to_store(artifact_store, stage_path, actual_sha, fsize)
                stage_path.unlink(missing_ok=True)
            running_bytes += fsize
            _need(running_bytes <= MAX_HF_BUNDLE_BYTES, 'downloaded Hugging Face bundle exceeds 3 GiB limit')
            committed_files.append({'path': rel, 'size': fsize, 'sha256': actual_sha})

    manifest_core = dict(
        schema=SCHEMA,
        kind='hf_bundle',
        repo=repo,
        revision=commit_sha,
        license=license_tag,
        files=committed_files,
    )
    bundle_id = digest(canonical(manifest_core))
    # Persist canonical manifest bytes as the bundle's content-addressed object in HarnessAssets
    manifest_bytes = canonical(manifest_core) + b'\n'
    with TemporaryDirectory(dir=artifact_store.root, prefix='.hf-manifest-') as tmp:
        mfile = Path(tmp) / 'manifest.json'
        mfile.write_bytes(manifest_bytes)
        manifest_blob_sha = digest(manifest_bytes)
        _commit_blob_to_store(artifact_store, mfile, manifest_blob_sha, len(manifest_bytes))

    receipt = dict(
        **manifest_core,
        identity=manifest_blob_sha,
        bundle_digest=bundle_id,
        total_bytes=running_bytes,
        source_endpoints=sorted(sources_used),
    )
    _write_sidecar(artifact_store, manifest_blob_sha, 'asset', receipt)
    return receipt


def validate_candidate_bindings(assets_root: Path, engine) -> list[tuple[str, dict]]:
    """Verify all candidate-referenced python_deps and assets exist in HarnessAssets and do not collide.

    Returns ordered list of (blob_sha256, optional_sidecar_dict_or_None) needed by the Worker.
    """
    needed_blobs = []
    seen_blobs = set()

    def add_blob(sha: str, sidecar: dict | None = None):
        if sha not in seen_blobs:
            blob_path = Path(assets_root) / sha
            _need(blob_path.is_file() and not blob_path.is_symlink(), f'missing committed asset blob: {sha}')
            seen_blobs.add(sha)
            needed_blobs.append((sha, sidecar))

    top_levels_seen = set()
    for dep_id in getattr(engine, 'python_deps', ()):
        doc = read_asset_sidecar(assets_root, dep_id)
        _need(doc.get('kind') == 'pypi_wheel', f'python_deps entry {dep_id[:12]} is not a verified PyPI wheel')
        mods = set(doc.get('top_level_modules') or ())
        overlap = top_levels_seen & mods
        _need(not overlap, f'conflicting top-level modules across python_deps: {", ".join(sorted(overlap))}')
        top_levels_seen.update(mods)
        add_blob(dep_id, doc)

    for alias, asset_id in sorted((getattr(engine, 'assets', None) or {}).items()):
        doc = read_asset_sidecar(assets_root, asset_id)
        _need(doc.get('kind') == 'hf_bundle', f'candidate asset {alias!r} ({asset_id[:12]}) is not a mountable bundle')
        for fentry in doc.get('files') or ():
            add_blob(fentry['sha256'], None)
        add_blob(asset_id, doc)

    return needed_blobs


class WorkerAssetStore:
    """Trusted Worker-side content-addressed store and immutable read-only mount materializer."""

    def __init__(self, root: Path, *, host_cache: Path | None = None):
        self.root = Path(root).resolve()
        self.blobs = self.root / 'blobs'
        self.sidecars = self.root / 'sidecars'
        self.partials = self.root / 'partials'
        self.mounts = self.root / 'mounts'
        for folder in (self.root, self.blobs, self.sidecars, self.partials, self.mounts):
            folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.host_cache = Path(host_cache).resolve() if host_cache is not None and Path(host_cache).is_dir() else None

    def has_blob(self, identity: str, *, need_sidecar: bool = False) -> bool:
        _need(type(identity) is str and SHA256_RE.fullmatch(identity) is not None, 'invalid asset SHA-256')
        if need_sidecar and not (self.sidecars / f'{identity}.json').is_file():
            return False
        if (self.blobs / identity).is_file():
            return True
        if self.host_cache is not None:
            cached = self.host_cache / identity
            if cached.is_file() and not cached.is_symlink():
                h = sha256()
                with cached.open('rb') as inp:
                    for block in iter(lambda: inp.read(1 << 20), b''):
                        h.update(block)
                if h.hexdigest() == identity:
                    target = self.blobs / identity
                    temp = self.partials / f'{identity}.cachelink'
                    temp.unlink(missing_ok=True)
                    try:
                        os.link(cached, temp)
                    except OSError:
                        copyfile(cached, temp)
                    temp.chmod(0o444)
                    temp.replace(target)
                    return True
        return False

    def put_chunk(self, identity: str, size: int, offset: int, data_b64: str, sidecar: dict | None = None) -> dict:
        _need(type(identity) is str and SHA256_RE.fullmatch(identity) is not None, 'invalid asset SHA-256')
        _need(type(size) is int and 0 < size <= MAX_HF_FILE_BYTES, 'invalid asset size')
        final = self.blobs / identity
        partial = self.partials / f'{identity}.part'
        if not self.has_blob(identity):
            written = partial.stat().st_size if partial.is_file() else 0
            _need(type(offset) is int and offset == written, 'out-of-order Worker asset chunk')
            raw = b64decode(data_b64, validate=True)
            _need(0 < len(raw) <= SYNC_CHUNK_BYTES and written + len(raw) <= size, 'invalid Worker asset chunk size')
            space = disk_usage(self.root)
            _need(space.free - len(raw) >= (1 << 30), 'Worker asset disk reserve reached')
            with partial.open('ab') as out:
                out.write(raw)
            written += len(raw)
            if written < size:
                return {'identity': identity, 'committed': False, 'next_offset': written}
            h = sha256()
            with partial.open('rb') as inp:
                for block in iter(lambda: inp.read(1 << 20), b''):
                    h.update(block)
            if h.hexdigest() != identity:
                partial.unlink(missing_ok=True)
                raise ValueError('Worker asset SHA-256 verification failed')
            partial.chmod(0o444)
            partial.replace(final)
        else:
            _need(final.stat().st_size == size, 'existing Worker blob size differs')
            _need(offset == size and data_b64 == '' or 0 <= offset < size, 'invalid offset for existing Worker blob')

        if sidecar is not None:
            _need(type(sidecar) is dict and sidecar.get('schema') == SCHEMA and sidecar.get('identity') == identity,
                  'invalid Worker asset sidecar')
            sc_path = self.sidecars / f'{identity}.json'
            wire = canonical(sidecar) + b'\n'
            if sc_path.exists():
                _need(sc_path.read_bytes() == wire, 'Worker asset sidecar drift')
            else:
                with sc_path.open('xb') as out:
                    out.write(wire)
        return {'identity': identity, 'committed': True, 'next_offset': size}

    def _sidecar(self, identity: str) -> dict:
        sc_path = self.sidecars / f'{identity}.json'
        _need(sc_path.is_file(), f'Worker lacks sidecar for asset {identity[:12]}')
        return json.loads(sc_path.read_bytes())

    def _publish_readonly_dir(self, folder: Path) -> None:
        for current, _, names in os.walk(folder, followlinks=False):
            Path(current).chmod(0o755)
            for name in names:
                (Path(current) / name).chmod(0o444)

    def materialize_deps(self, python_deps: tuple[str, ...]) -> Path | None:
        if not python_deps:
            return None
        combo_key = digest(canonical(list(python_deps)))
        dest = self.mounts / f'deps-{combo_key}'
        if dest.is_dir():
            return dest
        with TemporaryDirectory(dir=self.mounts, prefix='.deps-stage-') as tmp:
            stage = Path(tmp) / 'site'
            stage.mkdir(parents=True)
            claimed_files = set()
            for wheel_sha in python_deps:
                doc = self._sidecar(wheel_sha)
                _need(doc.get('kind') == 'pypi_wheel' and self.has_blob(wheel_sha), 'missing verified wheel on Worker')
                wheel_path = self.blobs / wheel_sha
                data = wheel_path.read_bytes()
                _need(digest(data) == wheel_sha, 'Worker wheel bytes changed')
                inspect_and_validate_wheel(data)
                with ZipFile(io.BytesIO(data)) as zf:
                    for info in zf.infolist():
                        if info.orig_filename.endswith('/'):
                            continue
                        rel = safe_relpath(info.orig_filename)
                        parts = rel.split('/')
                        if len(parts) >= 2 and parts[0].endswith('.data'):
                            if parts[1] not in ('purelib', 'platlib'):
                                continue
                            rel = '/'.join(parts[2:])
                        _need(rel not in claimed_files, f'conflicting file across python_deps wheels: {rel}')
                        claimed_files.add(rel)
                        out_file = stage / rel
                        out_file.parent.mkdir(parents=True, exist_ok=True)
                        with zf.open(info) as src, out_file.open('xb') as dst:
                            while block := src.read(1 << 20):
                                dst.write(block)
                        out_file.chmod(0o444)
            self._publish_readonly_dir(stage)
            stage.rename(dest)
        return dest

    def materialize_bundle(self, bundle_id: str) -> Path:
        dest = self.mounts / f'asset-{bundle_id}'
        if dest.is_dir():
            return dest
        doc = self._sidecar(bundle_id)
        _need(doc.get('kind') == 'hf_bundle' and self.has_blob(bundle_id), 'missing verified HF bundle manifest')
        manifest_raw = (self.blobs / bundle_id).read_bytes()
        _need(digest(manifest_raw) == bundle_id, 'HF bundle manifest hash mismatch')
        with TemporaryDirectory(dir=self.mounts, prefix='.asset-stage-') as tmp:
            stage = Path(tmp) / 'bundle'
            stage.mkdir(parents=True)
            for fentry in doc['files']:
                rel = safe_relpath(fentry['path'])
                fsha = fentry['sha256']
                fsize = fentry['size']
                _need(self.has_blob(fsha), f'missing HF bundle file blob {fsha[:12]}')
                blob = self.blobs / fsha
                _need(blob.stat().st_size == fsize, 'HF bundle file size mismatch')
                target = stage / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    os.link(blob, target)
                except OSError:
                    copyfile(blob, target)
                    target.chmod(0o444)
            self._publish_readonly_dir(stage)
            stage.rename(dest)
        return dest

    def resolve_for_engine(self, engine, _job=None):
        python_deps = tuple(getattr(engine, 'python_deps', ()))
        deps_dir = self.materialize_deps(python_deps)
        mounts = []
        for alias, asset_id in sorted((getattr(engine, 'assets', None) or {}).items()):
            folder = self.materialize_bundle(asset_id)
            mounts.append((alias, asset_id, folder))
        return deps_dir, python_deps, tuple(mounts)
