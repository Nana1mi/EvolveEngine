"""Fetch pinned public npm packages for read-only installation into the next Pi segment."""
from base64 import b64decode, b64encode
from hashlib import sha256, sha512
from io import BytesIO
import json
from pathlib import PurePosixPath
import re
import tarfile
from urllib.parse import quote, urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from .deepseek import NoRedirect
from .v3_harness import canonical, relative

REGISTRY = 'https://registry.npmjs.org'
NAME = re.compile(r'(?:@[a-z0-9][a-z0-9._-]*/)?[a-z0-9][a-z0-9._-]*\Z')
VERSION = re.compile(r'[0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.+-]+)?\Z')
SHA = re.compile(r'[a-f0-9]{64}\Z')
LOCK = 'deps/npm-lock.json'
MAX_PACKAGE = 64 << 20
MAX_EXPANDED = 256 << 20


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _get(url, maximum):
    view = urlsplit(url)
    _need(view.netloc == 'registry.npmjs.org' and view.scheme == 'https' and not view.fragment and not view.query,
          'npm dependency URL left the public registry')
    try:
        with build_opener(ProxyHandler({}), NoRedirect()).open(Request(url), timeout=45) as reply:
            data = reply.read(maximum+1)
    except OSError as exc:
        raise ValueError('public npm package could not be fetched') from exc
    _need(len(data) <= maximum, 'npm package exceeds per-file capacity')
    return data


def _semver_tuple(ver):
    m = re.match(r'^([0-9]+)\.([0-9]+)\.([0-9]+)', ver.strip())
    return tuple(int(g) for g in m.groups()) if m else None


def _satisfies_simple_range(version, spec):
    """Best-effort semver range compatibility check for clear lock conflict diagnostics."""
    v = _semver_tuple(version)
    if v is None or not isinstance(spec, str):
        return True
    s = spec.strip()
    if not s or s == '*' or s == 'latest' or '||' in s or ' - ' in s or s.startswith(('npm:', 'http:', 'https:', 'git', 'file:')):
        return True
    if s.startswith('^'):
        t = _semver_tuple(s[1:])
        if t is None:
            return True
        if t[0] > 0:
            return v[0] == t[0] and v >= t
        if t[1] > 0:
            return v[0] == 0 and v[1] == t[1] and v >= t
        return v == t
    if s.startswith('~'):
        t = _semver_tuple(s[1:])
        return True if t is None else (v[0] == t[0] and v[1] == t[1] and v >= t)
    if re.fullmatch(r'[0-9]+\.[0-9]+\.[0-9]+(?:[-+][A-Za-z0-9.+-]+)?', s):
        return version == s
    return True


def fetch(artifact_store, name, version):
    _need(type(name) is str and NAME.fullmatch(name) and type(version) is str and VERSION.fullmatch(version),
          'expected a public npm package and exact version')
    metadata = json.loads(_get(f'{REGISTRY}/{quote(name, safe="")}/{quote(version, safe="")}', 4<<20))
    _need((metadata['name'],metadata['version']) == (name,version), 'registry package identity differs')
    dist = metadata['dist']
    _need(dist['integrity'].startswith('sha512-'), 'npm release needs a published SHA-512 digest')
    package = _get(dist['tarball'], MAX_PACKAGE)
    _need(sha512(package).digest() == b64decode(dist['integrity'][7:], validate=True), 'npm tarball integrity differs')
    address = sha256(package).hexdigest()
    page = artifact_store.put(address,len(package))
    while not page['committed']:
        offset = page['next_offset']
        page = artifact_store.put(address,len(package),offset,b64encode(package[offset:offset+(192<<10)]).decode('ascii'))
    deps = metadata.get('dependencies', {}) or {}
    row = dict(name=name, version=version, identity=address, url=dist['tarball'],
               registry_integrity=dist['integrity'], license=metadata.get('license'),
               dependencies=deps)
    proof = artifact_store.root / f'{address}.npm.json'
    wire = canonical(row)+b'\n'
    if proof.exists():
        _need(proof.read_bytes() == wire, 'npm release metadata differs from archived receipt')
    else:
        with proof.open('xb') as out:
            out.write(wire)
    existing = {}
    for item in sorted(artifact_store.root.glob('*.npm.json')):
        try:
            doc = json.loads(item.read_bytes())
            existing.setdefault(doc['name'], []).append(doc['version'])
        except (OSError, ValueError, KeyError):
            continue
    unfetched = {dep: spec for dep, spec in deps.items() if dep not in existing}
    conflicts = {
        dep: {'required': spec, 'fetched_versions': sorted(set(existing[dep]))}
        for dep, spec in deps.items()
        if dep in existing and not any(_satisfies_simple_range(v, spec) for v in existing[dep])
    }
    enriched = dict(row)
    if unfetched:
        enriched['unfetched_dependencies'] = unfetched
    if conflicts:
        enriched['version_conflict_hints'] = conflicts
    return enriched


def stage(snapshot, destination, assets):
    lock = dict(snapshot.items).get(LOCK)
    if lock is None:
        return
    rows = json.loads(lock)
    _need(type(rows) is list and len(rows) == len({r['name'] for r in rows}), 'invalid npm lock inventory')
    locked = {r['name']: r['version'] for r in rows}
    for row in rows:
        _need(set(row) == {'name','version','identity'}, 'invalid npm lock entry')
        name, version, identity = row['name'],row['version'],row['identity']
        _need(type(name) is str and NAME.fullmatch(name) and type(version) is str and VERSION.fullmatch(version)
              and type(identity) is str and SHA.fullmatch(identity), 'invalid pinned npm package')
        source = assets / identity
        verified = json.loads((assets / f'{identity}.npm.json').read_bytes())
        _need((verified['name'],verified['version'],verified['identity']) == (name,version,identity),
              'npm lock does not match registry receipt')
        _need(source.is_file() and not source.is_symlink() and source.stat().st_size <= MAX_PACKAGE,
              'locked npm dependency is missing from the run store')
        data = source.read_bytes()
        _need(sha256(data).hexdigest() == identity, 'locked npm artifact changed')
        target = destination.joinpath('node_modules', *PurePosixPath(name).parts)
        target.mkdir(parents=True, exist_ok=False)
        total = 0
        with tarfile.open(fileobj=BytesIO(data), mode='r:gz') as archive:
            for entry in archive:
                if entry.isdir() and entry.name.rstrip('/') == 'package':
                    continue
                _need(entry.name.startswith('package/') and (entry.isfile() or entry.isdir()), 'invalid npm tar entry')
                safe = relative(entry.name.removeprefix('package/').rstrip('/'))
                out = target.joinpath(*safe.parts)
                if entry.isdir():
                    out.mkdir(parents=True,exist_ok=True)
                    continue
                total += entry.size
                _need(total <= MAX_EXPANDED, 'npm expansion exceeds per-package capacity')
                out.parent.mkdir(parents=True,exist_ok=True)
                with archive.extractfile(entry) as handle, out.open('xb') as dest:
                    while block := handle.read(1<<20):
                        dest.write(block)
        manifest = json.loads((target/'package.json').read_bytes())
        _need((manifest['name'],manifest['version']) == (name,version), 'locked npm manifest identity differs')
        req_deps = manifest.get('dependencies', {}) or {}
        missing_deps = {dep: spec for dep, spec in req_deps.items() if dep not in locked}
        _need(not missing_deps,
              'transitive npm dependency needs an explicit lock entry: '
              + ', '.join(f'{k}@{v}' for k, v in sorted(missing_deps.items()))[:180])
        bad_versions = [
            f'{dep} (locked {locked[dep]}, {name}@{version} requires {spec})'
            for dep, spec in sorted(req_deps.items())
            if not _satisfies_simple_range(locked[dep], spec)
        ]
        _need(not bad_versions, 'npm lock version conflict: ' + '; '.join(bad_versions)[:180])
