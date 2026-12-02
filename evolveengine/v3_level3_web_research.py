"""Host-owned DeepSeek Search/Fetch and an append-only evidence ledger."""
from datetime import datetime, timezone
from decimal import Decimal
import gzip
from html.parser import HTMLParser
import io
from ipaddress import ip_address
import json
import os
from pathlib import Path, PurePosixPath
import re
import tarfile
from time import monotonic
from urllib.error import HTTPError
from urllib.parse import quote, urlsplit
from urllib.request import ProxyHandler, Request, build_opener

from .deepseek import NoRedirect
from .v3_harness import canonical, digest


SCOPE = 'deepseek_open_v1'
USD_PER_SUCCESS = '0.00075'
PAGE = 8192
PAGE_BYTES = 32 << 20
KINDS = {'original', 'technology_transfer', 'upstream_patch'}
REPO_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,99}/[A-Za-z0-9][A-Za-z0-9._-]{0,99}\Z')
COMMIT_RE = re.compile(r'[0-9a-f]{40}\Z')
ARXIV_RE = re.compile(r'(?:[0-9]{4}\.[0-9]{4,5}|[a-z-]+/[0-9]{7})(?:v[1-9][0-9]*)?\Z')
MAX_REPO_ARCHIVE = 64 << 20
MAX_REPO_EXPANDED = 128 << 20
MAX_REPO_FILES = 5000
MAX_PAPER_ARCHIVE = 32 << 20
MAX_PAPER_TEXT = 8 << 20


class _HTMLTextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self._skip = 0
        self.parts = []
        self.title = ''
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t in ('script', 'style', 'noscript', 'svg'):
            self._skip += 1
        elif t == 'title':
            self._in_title = True
        elif t in ('p', 'div', 'section', 'article', 'h1', 'h2', 'h3', 'h4', 'li', 'tr', 'br', 'pre'):
            self.parts.append('\n')

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in ('script', 'style', 'noscript', 'svg') and self._skip > 0:
            self._skip -= 1
        elif t == 'title':
            self._in_title = False
        elif t in ('p', 'section', 'article', 'h1', 'h2', 'h3', 'h4', 'pre', 'table'):
            self.parts.append('\n')

    def handle_data(self, data):
        if self._in_title and not self.title:
            self.title = data.strip()[:240]
        if self._skip == 0 and data:
            self.parts.append(data)


class _ResearchRedirect(NoRedirect):
    ALLOWED = frozenset({'github.com', 'codeload.github.com', 'arxiv.org', 'export.arxiv.org'})

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if code in (301, 302, 303, 307, 308):
            parsed = urlsplit(newurl)
            host = (parsed.hostname or '').lower()
            if parsed.scheme == 'https' and host in self.ALLOWED:
                return Request(newurl, headers={'User-Agent': 'EvolveEngine-Research/3.0'})
        raise HTTPError(req.full_url, code, 'redirect outside approved research hosts denied', headers, fp)


def _direct_https_get(url, max_bytes, *, timeout=90):
    parsed = urlsplit(url)
    host = (parsed.hostname or '').lower()
    require(parsed.scheme == 'https' and host in _ResearchRedirect.ALLOWED,
            'direct research download left approved hosts')
    opener = build_opener(ProxyHandler({}), _ResearchRedirect())
    req = Request(url, headers={'User-Agent': 'EvolveEngine-Research/3.0'})
    try:
        with opener.open(req, timeout=timeout) as resp:
            chunks, total = [], 0
            ctype = (resp.headers.get('Content-Type') or '').lower()
            while True:
                block = resp.read(min(1 << 20, max_bytes + 1 - total))
                if not block:
                    break
                total += len(block)
                require(total <= max_bytes, 'research archive exceeds size limit')
                chunks.append(block)
            return b''.join(chunks), ctype
    except HTTPError as exc:
        raise ValueError(f'public research host returned HTTP {exc.code}') from exc
    except OSError as exc:
        raise ValueError('public research host download failed') from exc


def _safe_subpath(subpath):
    if subpath is None or subpath == '':
        return None
    require(type(subpath) is str and 0 < len(subpath) <= 240 and '\\' not in subpath and ':' not in subpath,
            'invalid repository subpath')
    clean = subpath.strip('/')
    require(bool(clean) and '//' not in clean, 'invalid repository subpath')
    parts = clean.split('/')
    require(all(p and p not in {'.', '..'} and not any(ord(c) < 32 or ord(c) == 127 for c in p) for p in parts),
            'unsafe repository subpath')
    return '/'.join(parts)


def _is_license_file(rel_path):
    parts = rel_path.split('/')
    if len(parts) > 2:
        return False
    base = parts[-1].upper()
    return base.startswith(('LICENSE', 'LICENCE', 'COPYING', 'NOTICE', 'COPYRIGHT'))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def public_url(url):
    require(type(url) is str and 0 < len(url) <= 8192 and url == url.strip()
            and not any(ord(c) < 32 or c == '\\' for c in url), 'invalid public URL')
    parsed = urlsplit(url)
    host = parsed.hostname
    require(parsed.scheme in {'http', 'https'} and host and not parsed.username and not parsed.password,
            'fetch requires a public HTTP(S) URL')
    try:
        address = ip_address(host)
    except ValueError:
        hostname = host.rstrip('.').lower()
        require('.' in hostname and not hostname.endswith(('.localhost', '.local', '.internal', '.test', '.onion')),
                'fetch requires a public DNS name')
    else:
        require(address.is_global, 'fetch requires a public network address')
    return url


class WebResearch:
    def __init__(self, provider, root, cache=None):
        self.provider, self.root, self.cache = provider, Path(root), cache
        self.root.mkdir(exist_ok=False)
        self.calls, self.billable = 0, 0

    def _write(self, file, value):
        data = canonical(value)
        with file.open('xb') as out:
            out.write(data + b'\n')
            out.flush()
            os.fsync(out.fileno())
        return digest(data)

    def _call(self, operation, payload):
        self.calls += 1
        number = self.calls
        started = monotonic()
        self._write(self.root / f'{number:06}-request.json',
                    dict(operation=operation, payload=payload, utc=datetime.now(timezone.utc).isoformat()))
        status = None
        charge = None
        response_pin = None
        error = None
        try:
            with self.provider.request(f'/v1/tools/{operation}', payload=canonical(payload), timeout=60) as response:
                status = response.status
                raw = response.read(PAGE_BYTES + 1)
            require(status == 200 and len(raw) <= PAGE_BYTES, 'research response exceeds parser bounds')
            data = json.loads(raw)
            field = 'content' if operation == 'fetch' else 'results'
            expected = str if operation == 'fetch' else list
            require(type(data) is dict and type(data.get(field)) is expected, 'invalid research response shape')
            charge = USD_PER_SUCCESS if data[field] else '0'
            self.billable += bool(data[field])
            response_pin = self._write(self.root / f'{number:06}-response.json', data)
            return number, data
        except (HTTPError, OSError, ValueError) as exc:
            error = type(exc).__name__
            if isinstance(exc, HTTPError):
                status = exc.code
                charge = '0'
            raise ValueError(f'DeepSeek {operation} failed' + (f' with HTTP {status}' if status else '')) from exc
        finally:
            self._write(self.root / f'{number:06}-settlement.json',
                        dict(operation=operation, status=status, estimated_usd=charge, response_sha256=response_pin,
                             failure=error, elapsed_ms=round((monotonic()-started)*1000),
                             ended_utc=datetime.now(timezone.utc).isoformat()))

    def search(self, query, count=None, *, limit=None, offset=0, cached=False):
        if count is not None and limit is not None:
            require(type(count) is int and type(limit) is int and count == limit,
                    'conflicting count and limit in research_search')
        effective = count if count is not None else (limit if limit is not None else 10)
        if cached:
            require(self.cache is not None, 'no optional reference cache')
            require(type(effective) is int and effective >= 1, 'invalid cached search count')
            return self.cache.search(query, limit=min(effective, 12), offset=offset)
        require(type(query) is str and 0 < len(query) <= 128 and query.strip(), 'invalid DeepSeek query')
        require(type(effective) is int and 1 <= effective <= 50 and offset == 0, 'search returns up to 50 live results')
        number, data = self._call('search', dict(query=query, count=effective, need_content=False))
        results = [{k: row.get(k) for k in ('url','title','snippet','date','site_name')} for row in data['results']]
        return dict(trust='untrusted_reference', source=SCOPE, call=number, results=results)

    def fetch(self, url):
        url = public_url(url)
        number, data = self._call('fetch', dict(url=url))
        content = data['content']
        require(bool(content), 'no page content')
        record = dict(url=url, title=data.get('title'), content=content)
        identity = digest(canonical(record))
        path = self.root / f'page-{identity}.json'
        if not path.exists():
            self._write(path, record)
        return dict(self.read(identity), call=number)

    def read(self, identity, offset=0):
        require(type(identity) is str and len(identity) == 64 and
                all(c in '0123456789abcdef' for c in identity), 'invalid research object')
        path = self.root / f'page-{identity}.json'
        if not path.is_file():
            require(self.cache is not None, 'unknown research object')
            return self.cache.read(identity, offset)
        record = json.loads(path.read_bytes())
        require(digest(canonical(record)) == identity, 'research file changed')
        body = record.pop('content')
        require(type(offset) is int and 0 <= offset <= len(body), 'invalid research page offset')
        end = min(offset + PAGE, len(body))
        return dict(identity=identity, **record, text=body[offset:end], offset=offset,
                    next_offset=end if end < len(body) else None, trust='untrusted_reference', source=SCOPE)

    def record_reuse(self, kind, paths, url=None, revision=None, license=None, identity=None):
        require(kind in KINDS and type(paths) is list and all(type(p) is str for p in paths), 'invalid reuse record')
        if url is not None:
            public_url(url)
            require(all(type(s) is str and s.strip() for s in (revision, license)), 'record revision and license or mark unknown')
        else:
            require(kind == 'original' and identity is None, 'external reuse requires its source URL')
        if identity is not None:
            page = self.read(identity)
            require(page.get('url') == url, 'reuse record does not match archived source')
        row = dict(url=url, revision=revision, license=license, kind=kind, paths=paths, identity=identity)
        pin = digest(canonical(row))
        path = self.root / f'reuse-{pin}.json'
        if not path.exists():
            self._write(path, row)
        return dict(row, receipt=pin)

    def repo(self, repo, commit, subpath=None, *, artifact_store=None):
        require(artifact_store is not None, 'research_repo requires interactive exploration asset storage')
        require(type(repo) is str and REPO_RE.fullmatch(repo) is not None and '..' not in repo,
                'expected GitHub repository in <owner>/<name> format')
        require(type(commit) is str and COMMIT_RE.fullmatch(commit) is not None,
                'research_repo requires an exact 40-character lowercase hex commit SHA')
        prefix = _safe_subpath(subpath)
        owner, name = repo.split('/', 1)
        archive_url = f'https://codeload.github.com/{quote(owner, safe="")}/{quote(name, safe="")}/tar.gz/{commit}'
        raw_tar, _ = _direct_https_get(archive_url, MAX_REPO_ARCHIVE, timeout=120)
        source_sha = digest(raw_tar)

        extracted = {}
        license_files = []
        expanded = 0
        with tarfile.open(fileobj=io.BytesIO(raw_tar), mode='r:gz') as tf:
            for member in tf:
                if member.isdir():
                    continue
                if not member.isfile() or member.issparse():
                    continue  # Ignore symlinks/hardlinks/submodules safely in reference snapshots
                parts = PurePosixPath(member.name).parts
                if len(parts) < 2 or any(p in {'', '.', '..'} or '\\' in p or ':' in p for p in parts):
                    continue
                rel = '/'.join(parts[1:])
                keep = (prefix is None or rel == prefix or rel.startswith(prefix + '/') or _is_license_file(rel))
                if not keep:
                    continue
                require(len(extracted) < MAX_REPO_FILES, 'repository snapshot exceeds 5,000 file limit; pass a narrower subpath')
                require(0 <= member.size <= (16 << 20) and expanded + member.size <= MAX_REPO_EXPANDED,
                        'repository snapshot exceeds expanded byte cap; pass a narrower subpath')
                handle = tf.extractfile(member)
                if handle is None:
                    continue
                blob = handle.read(member.size + 1)
                require(len(blob) == member.size, 'truncated repository archive member')
                extracted[rel] = blob
                expanded += len(blob)
                if _is_license_file(rel):
                    license_files.append(rel)

        require(bool(extracted), 'no regular files matched in repository commit/subpath')
        # Pack canonical deterministic tar.gz for content-addressed persistence across segments
        buf = io.BytesIO()
        with gzip.GzipFile(filename='', mode='wb', fileobj=buf, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode='w', format=tarfile.PAX_FORMAT) as out_tar:
                for rel in sorted(extracted):
                    data = extracted[rel]
                    info = tarfile.TarInfo(name=rel)
                    info.size = len(data)
                    info.mode = 0o644
                    info.mtime = 0
                    info.uid = info.gid = 0
                    info.uname = info.gname = ''
                    out_tar.addfile(info, io.BytesIO(data))
        packed = buf.getvalue()
        identity = digest(packed)

        from base64 import b64encode
        page = artifact_store.put(identity, len(packed))
        while not page['committed']:
            off = page['next_offset']
            chunk = packed[off:off + (192 << 10)]
            page = artifact_store.put(identity, len(packed), off, b64encode(chunk).decode('ascii'))

        slug = re.sub(r'[^A-Za-z0-9._-]+', '_', f'{owner}__{name}-{commit[:12]}')
        if prefix:
            sub_slug = re.sub(r'[^A-Za-z0-9._-]+', '_', prefix)[:48]
            slug = f'{slug}-{sub_slug}'
        meta = dict(
            schema='level3-research-repo-v1',
            identity=identity,
            repo=repo,
            commit=commit,
            subpath=prefix,
            url=f'https://github.com/{repo}/tree/{commit}' + (f'/{prefix}' if prefix else ''),
            source_tarball_sha256=source_sha,
            packed_bytes=len(packed),
            expanded_bytes=expanded,
            file_count=len(extracted),
            license_files=sorted(license_files),
            slug=slug,
            local_dir=f'/scratch/refs/repos/{slug}',
            sample_files=sorted(extracted)[:32],
        )
        sidecar = artifact_store.root / f'{identity}.repo.json'
        wire = canonical(meta) + b'\n'
        if not sidecar.exists():
            with sidecar.open('xb') as out:
                out.write(wire)
        ledger = self.root / f'repo-{identity}.json'
        if not ledger.exists():
            self._write(ledger, meta)
        return meta

    def paper(self, arxiv_id, format='auto'):
        require(type(arxiv_id) is str and ARXIV_RE.fullmatch(arxiv_id) is not None,
                'expected valid arXiv identifier (e.g. 2401.12345 or 2401.12345v2)')
        require(format in ('auto', 'tex', 'html'), 'format must be auto, tex, or html')
        url = f'https://arxiv.org/abs/{arxiv_id}'
        title = f'arXiv:{arxiv_id}'
        content = None

        if format in ('auto', 'tex'):
            try:
                raw, ctype = _direct_https_get(f'https://arxiv.org/e-print/{arxiv_id}', MAX_PAPER_ARCHIVE, timeout=90)
                tex_parts = []
                total_chars = 0
                if 'pdf' not in ctype and not raw.startswith(b'%PDF-'):
                    try:
                        with tarfile.open(fileobj=io.BytesIO(raw), mode='r:*') as tf:
                            members = [
                                m for m in tf.getmembers()
                                if m.isfile() and not m.issparse()
                                and PurePosixPath(m.name).suffix.lower() in ('.tex', '.bbl', '.sty')
                                and 0 < m.size <= MAX_PAPER_TEXT
                            ]
                            # Put main .tex files ahead of .bbl/.sty
                            members.sort(key=lambda m: (0 if m.name.lower().endswith('.tex') else 1, m.name))
                            for m in members:
                                handle = tf.extractfile(m)
                                if handle is None:
                                    continue
                                text = handle.read(m.size).decode('utf-8', 'replace')
                                header = f'=== FILE: {PurePosixPath(m.name).as_posix()} ===\n'
                                if total_chars + len(header) + len(text) > MAX_PAPER_TEXT:
                                    remain = max(0, MAX_PAPER_TEXT - total_chars - len(header))
                                    if remain > 0:
                                        tex_parts.append(header + text[:remain])
                                    break
                                tex_parts.append(header + text)
                                total_chars += len(header) + len(text)
                    except tarfile.ReadError:
                        # Single gzipped .tex file
                        dec = gzip.decompress(raw) if raw[:2] == b'\x1f\x8b' else raw
                        if not dec.startswith(b'%PDF-'):
                            tex_parts.append(dec[:MAX_PAPER_TEXT].decode('utf-8', 'replace'))
                    if tex_parts:
                        joined = '\n\n'.join(tex_parts).strip()
                        if joined:
                            m_title = re.search(r'\\title(?:\[[^\]]*\])?\{([^}]{1,300})\}', joined)
                            if m_title:
                                title = re.sub(r'\s+', ' ', m_title.group(1)).strip()[:240]
                            content = joined
            except ValueError:
                if format == 'tex':
                    raise

        if content is None and format in ('auto', 'html'):
            try:
                raw_html, _ = _direct_https_get(f'https://arxiv.org/html/{arxiv_id}', MAX_PAPER_ARCHIVE, timeout=90)
                parser = _HTMLTextExtractor()
                parser.feed(raw_html.decode('utf-8', 'replace'))
                extracted_text = re.sub(r'\n{3,}', '\n\n', ''.join(parser.parts)).strip()
                if extracted_text:
                    if parser.title:
                        title = parser.title
                    content = extracted_text[:MAX_PAPER_TEXT]
            except ValueError:
                if format == 'html':
                    raise

        if content is None:
            # Fallback to abstract page via DeepSeek fetch if neither e-print TeX nor HTML is available
            return self.fetch(url)

        record = dict(url=url, title=title, content=content)
        identity = digest(canonical(record))
        path = self.root / f'page-{identity}.json'
        if not path.exists():
            self._write(path, record)
        return self.read(identity, 0)

    def snapshot(self):
        return dict(calls=self.calls, billable_successes=self.billable, usd_per_success=USD_PER_SUCCESS,
                    estimated_usd=str(self.billable * Decimal(USD_PER_SUCCESS)),
                    billing='estimated_from_published_tariff')

    def page_refs(self):
        return tuple(path.stem.removeprefix('page-') for path in sorted(self.root.glob('page-*.json')))

    def import_pages(self, folder, identities):
        for identity in identities:
            require(type(identity) is str and len(identity) == 64 and
                    all(c in '0123456789abcdef' for c in identity), 'invalid prior research identity')
            source = folder / f'page-{identity}.json'
            require(source.is_file() and not source.is_symlink() and source.stat().st_size <= PAGE_BYTES+8192,
                    'prior research object is unavailable')
            page = json.loads(source.read_bytes())
            require(digest(canonical(page)) == identity, 'prior research object changed')
            dest = self.root / source.name
            if not dest.exists():
                self._write(dest,page)
