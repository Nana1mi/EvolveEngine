"""Host-owned multi-provider research broker (Exa, DeepSeek, GitHub, arXiv, direct HTTPS) and append-only evidence ledger."""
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
from threading import Lock
from time import monotonic
from urllib.error import HTTPError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import ProxyHandler, Request, build_opener
import xml.etree.ElementTree as ET

from .deepseek import NoRedirect
from .v3_harness import canonical, digest


SCOPE = 'deepseek_open_v1'
USD_PER_SUCCESS = '0.00075'
PAGE = 8192
PAGE_BYTES = 32 << 20
KINDS = {'original', 'technology_transfer', 'upstream_patch'}
REPO_RE = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,99}/[A-Za-z0-9][A-Za-z0-9._-]{0,99}\Z')
COMMIT_RE = re.compile(r'[0-9a-f]{40}\Z')
REF_RE = re.compile(r'[A-Za-z0-9._/+@-]{1,128}\Z')
ARXIV_RE = re.compile(r'(?:[0-9]{4}\.[0-9]{4,5}|[a-z-]+/[0-9]{7})(?:v[1-9][0-9]*)?\Z')
PROXY_RE = re.compile(r'(?:https?|socks5h?)://[A-Za-z0-9._:-]{1,200}\Z')
SEARCH_PROVIDERS = frozenset({'auto', 'exa', 'deepseek', 'github', 'arxiv'})
GITHUB_SEARCH_TYPES = frozenset({'code', 'issues', 'prs', 'repositories', 'commits'})
MAX_REPO_ARCHIVE = 64 << 20
MAX_REPO_EXPANDED = 128 << 20
MAX_REPO_FILES = 5000
MAX_PAPER_ARCHIVE = 32 << 20
MAX_PAPER_TEXT = 8 << 20
MAX_DIRECT_FETCH_BYTES = 16 << 20
_RAW_DIRECT_HOSTS = frozenset({'raw.githubusercontent.com', 'api.github.com', 'arxiv.org', 'export.arxiv.org'})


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


def _research_proxy_handler():
    proxy = (os.environ.get('EE_RESEARCH_PROXY') or os.environ.get('EE_HTTPS_PROXY') or '').strip()
    if not proxy:
        return ProxyHandler({})
    require(PROXY_RE.fullmatch(proxy) is not None, 'invalid EE_RESEARCH_PROXY format')
    return ProxyHandler({'https': proxy, 'http': proxy})


class _ResearchRedirect(NoRedirect):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if code in (301, 302, 303, 307, 308):
            try:
                target = public_url(newurl)
            except ValueError as exc:
                raise HTTPError(req.full_url, code, 'redirect to non-public target denied', headers, fp) from exc
            old_host = (urlsplit(req.full_url).hostname or '').lower()
            new_host = (urlsplit(target).hostname or '').lower()
            fwd_headers = {'User-Agent': 'EvolveEngine-Research/3.2'}
            if old_host == new_host:
                for k, v in req.header_items():
                    if k.lower() in ('accept', 'authorization'):
                        fwd_headers[k] = v
            return Request(target, headers=fwd_headers)
        raise HTTPError(req.full_url, code, 'unsupported HTTP redirect', headers, fp)


def _direct_https_get(url, max_bytes, *, timeout=90, headers=None, method='GET', body=None):
    target = public_url(url)
    opener = build_opener(_research_proxy_handler(), _ResearchRedirect())
    req_headers = {'User-Agent': 'EvolveEngine-Research/3.2'}
    if headers:
        req_headers.update(headers)
    req = Request(target, data=body, headers=req_headers, method=method)
    try:
        with opener.open(req, timeout=timeout) as resp:
            chunks, total = [], 0
            ctype = (resp.headers.get('Content-Type') or '').lower()
            while True:
                block = resp.read(min(1 << 20, max_bytes + 1 - total))
                if not block:
                    break
                total += len(block)
                require(total <= max_bytes, 'research response exceeds size limit')
                chunks.append(block)
            return b''.join(chunks), ctype
    except HTTPError as exc:
        raise ValueError(f'public research host returned HTTP {exc.code}') from exc
    except OSError as exc:
        raise ValueError(f'public research host request failed: {type(exc).__name__}') from exc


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


def _github_headers(extra=None):
    hdrs = {'Accept': 'application/vnd.github+json', 'X-GitHub-Api-Version': '2022-11-28'}
    token = (os.environ.get('GITHUB_TOKEN') or os.environ.get('GH_TOKEN') or '').strip()
    if token:
        hdrs['Authorization'] = f'Bearer {token}'
    if extra:
        hdrs.update(extra)
    return hdrs


def _exa_key():
    return (os.environ.get('EXA_API_KEY') or '').strip()


def _extract_web_text(raw, ctype, url):
    if 'pdf' in ctype or raw.startswith(b'%PDF-'):
        raise ValueError('binary PDF response; use research_paper for arXiv or pdftotext via native tools')
    if 'html' in ctype or (not ctype and raw.lstrip()[:15].lower().startswith((b'<!doctype', b'<html'))):
        parser = _HTMLTextExtractor()
        parser.feed(raw.decode('utf-8', 'replace'))
        text = re.sub(r'\n{3,}', '\n\n', ''.join(parser.parts)).strip()
        return parser.title or url, text
    text = raw.decode('utf-8', 'replace').strip()
    return url, text


class WebResearch:
    def __init__(self, provider, root, cache=None):
        self.provider, self.root, self.cache = provider, Path(root), cache
        self.root.mkdir(exist_ok=False)
        self.calls, self.billable = 0, 0
        self._lock = Lock()

    def _next_call(self):
        with self._lock:
            self.calls += 1
            return self.calls

    def _write(self, file, value):
        data = canonical(value)
        with file.open('xb') as out:
            out.write(data + b'\n')
            out.flush()
            os.fsync(out.fileno())
        return digest(data)

    def _save_page(self, url, title, content):
        record = dict(url=url, title=title, content=content)
        identity = digest(canonical(record))
        path = self.root / f'page-{identity}.json'
        with self._lock:
            if not path.exists():
                self._write(path, record)
        return identity

    def _log_ledger(self, number, operation, payload, *, status=None, charge='0', response_data=None, error=None, started=None):
        with self._lock:
            req_path = self.root / f'{number:06}-request.json'
            if not req_path.exists():
                self._write(req_path, dict(operation=operation, payload=payload,
                                           utc=datetime.now(timezone.utc).isoformat()))
            response_pin = None
            if response_data is not None:
                resp_path = self.root / f'{number:06}-response.json'
                if not resp_path.exists():
                    response_pin = self._write(resp_path, response_data)
            settle_path = self.root / f'{number:06}-settlement.json'
            if not settle_path.exists():
                self._write(settle_path, dict(
                    operation=operation, status=status, estimated_usd=charge,
                    response_sha256=response_pin, failure=error,
                    elapsed_ms=round((monotonic() - started) * 1000) if started is not None else 0,
                    ended_utc=datetime.now(timezone.utc).isoformat(),
                ))

    def _call(self, operation, payload):
        number = self._next_call()
        started = monotonic()
        with self._lock:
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
            with self._lock:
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
            with self._lock:
                self._write(self.root / f'{number:06}-settlement.json',
                            dict(operation=operation, status=status, estimated_usd=charge, response_sha256=response_pin,
                                 failure=error, elapsed_ms=round((monotonic() - started) * 1000),
                                 ended_utc=datetime.now(timezone.utc).isoformat()))

    def _search_exa(self, query, count, *, category=None, include_text=False):
        key = _exa_key()
        require(bool(key), 'EXA_API_KEY is not configured')
        number = self._next_call()
        started = monotonic()
        contents = {'highlights': {'numSentences': 5, 'highlightsPerUrl': 3}}
        if include_text:
            contents['text'] = {'maxCharacters': 16000}
        body = {'query': query, 'numResults': min(count, 25), 'type': 'auto', 'contents': contents}
        if category:
            require(type(category) is str and len(category) <= 40, 'invalid Exa category')
            body['category'] = category
        try:
            raw, _ = _direct_https_get(
                'https://api.exa.ai/search', MAX_DIRECT_FETCH_BYTES, timeout=45,
                headers={'x-api-key': key, 'Content-Type': 'application/json', 'Accept': 'application/json'},
                method='POST', body=json.dumps(body).encode('utf-8'),
            )
            data = json.loads(raw)
            rows = data.get('results')
            require(isinstance(rows, list), 'invalid Exa search response')
            results = []
            for row in rows:
                url = row.get('url')
                title = row.get('title') or ''
                highlights = row.get('highlights') or []
                snippet = '\n'.join(h.strip() for h in highlights if isinstance(h, str) and h.strip())
                text = row.get('text') if isinstance(row.get('text'), str) else None
                item = {
                    'url': url,
                    'title': title,
                    'snippet': snippet or (text[:800] if text else ''),
                    'date': row.get('publishedDate'),
                    'author': row.get('author'),
                }
                if text and url:
                    try:
                        item['identity'] = self._save_page(public_url(url), title or url, text)
                        item['text_chars'] = len(text)
                    except ValueError:
                        pass
                results.append(item)
            self._log_ledger(number, 'exa_search', {'query': query, 'count': count, 'category': category, 'include_text': include_text},
                             status=200, response_data={'result_count': len(results), 'results': results[:25]}, started=started)
            return dict(trust='untrusted_reference', source=SCOPE, provider='exa', call=number, results=results)
        except Exception as exc:
            self._log_ledger(number, 'exa_search', {'query': query, 'count': count, 'category': category},
                             error=type(exc).__name__, started=started)
            raise

    def _fetch_exa(self, url):
        key = _exa_key()
        require(bool(key), 'EXA_API_KEY is not configured')
        number = self._next_call()
        started = monotonic()
        body = {'urls': [url], 'text': {'maxCharacters': 120000}}
        try:
            raw, _ = _direct_https_get(
                'https://api.exa.ai/contents', MAX_DIRECT_FETCH_BYTES, timeout=45,
                headers={'x-api-key': key, 'Content-Type': 'application/json', 'Accept': 'application/json'},
                method='POST', body=json.dumps(body).encode('utf-8'),
            )
            data = json.loads(raw)
            rows = data.get('results') or []
            require(bool(rows) and isinstance(rows[0].get('text'), str) and bool(rows[0]['text'].strip()),
                    'Exa contents returned empty text')
            title = rows[0].get('title') or url
            content = rows[0]['text']
            identity = self._save_page(url, title, content)
            self._log_ledger(number, 'exa_fetch', {'url': url}, status=200,
                             response_data={'url': url, 'title': title, 'identity': identity, 'chars': len(content)}, started=started)
            return dict(self.read(identity), call=number, provider='exa')
        except Exception as exc:
            self._log_ledger(number, 'exa_fetch', {'url': url}, error=type(exc).__name__, started=started)
            raise

    def _search_github(self, query, count, *, github_type='code'):
        gtype = github_type or 'code'
        require(gtype in GITHUB_SEARCH_TYPES, 'github_type must be code, issues, prs, repositories, or commits')
        number = self._next_call()
        started = monotonic()
        endpoint = 'issues' if gtype in ('issues', 'prs') else gtype
        effective_q = query
        if gtype == 'prs' and not re.search(r'\b(?:is|type):(?:pr|pull-request|issue)\b', effective_q):
            effective_q = f'{effective_q} is:pr'
        elif gtype == 'issues' and not re.search(r'\b(?:is|type):(?:pr|pull-request|issue)\b', effective_q):
            effective_q = f'{effective_q} is:issue'
        qs = urlencode({'q': effective_q, 'per_page': min(count, 30)})
        url = f'https://api.github.com/search/{endpoint}?{qs}'
        hdrs = _github_headers({'Accept': 'application/vnd.github.text-match+json'})
        try:
            raw, _ = _direct_https_get(url, MAX_DIRECT_FETCH_BYTES, timeout=45, headers=hdrs)
            data = json.loads(raw)
            items = data.get('items')
            require(isinstance(items, list), 'invalid GitHub search response')
            results = []
            for row in items:
                frags = [m.get('fragment', '').strip() for m in (row.get('text_matches') or []) if isinstance(m, dict)]
                snippet = '\n---\n'.join(f for f in frags if f)
                if gtype == 'code':
                    repo_info = row.get('repository') or {}
                    results.append({
                        'url': row.get('html_url'),
                        'repo': repo_info.get('full_name'),
                        'path': row.get('path'),
                        'title': f"{repo_info.get('full_name', '')}:{row.get('path', '')}",
                        'snippet': snippet,
                    })
                elif gtype in ('issues', 'prs'):
                    body_txt = (row.get('body') or '')[:500]
                    results.append({
                        'url': row.get('html_url'),
                        'title': row.get('title'),
                        'state': row.get('state'),
                        'is_pr': 'pull_request' in row,
                        'date': row.get('updated_at'),
                        'snippet': snippet or body_txt,
                    })
                elif gtype == 'repositories':
                    results.append({
                        'url': row.get('html_url'),
                        'repo': row.get('full_name'),
                        'title': row.get('full_name'),
                        'stars': row.get('stargazers_count'),
                        'default_branch': row.get('default_branch'),
                        'date': row.get('pushed_at'),
                        'snippet': row.get('description') or '',
                    })
                else:  # commits
                    commit_obj = row.get('commit') or {}
                    repo_info = row.get('repository') or {}
                    results.append({
                        'url': row.get('html_url'),
                        'repo': repo_info.get('full_name'),
                        'sha': row.get('sha'),
                        'title': (commit_obj.get('message') or '').splitlines()[0][:200],
                        'date': (commit_obj.get('author') or {}).get('date'),
                        'snippet': snippet or (commit_obj.get('message') or '')[:500],
                    })
            self._log_ledger(number, f'github_search_{gtype}', {'query': query, 'count': count},
                             status=200, response_data={'total_count': data.get('total_count'), 'results': results}, started=started)
            return dict(trust='untrusted_reference', source=SCOPE, provider=f'github:{gtype}',
                        call=number, total_count=data.get('total_count'), results=results)
        except Exception as exc:
            self._log_ledger(number, f'github_search_{gtype}', {'query': query, 'count': count},
                             error=type(exc).__name__, started=started)
            raise

    def _search_arxiv(self, query, count):
        number = self._next_call()
        started = monotonic()
        search_q = query if any(prefix in query for prefix in ('ti:', 'au:', 'abs:', 'cat:', 'all:')) else f'all:{query}'
        qs = urlencode({'search_query': search_q, 'start': 0, 'max_results': min(count, 25), 'sortBy': 'relevance'})
        url = f'https://export.arxiv.org/api/query?{qs}'
        try:
            raw, _ = _direct_https_get(url, MAX_DIRECT_FETCH_BYTES, timeout=45)
            ns = {'a': 'http://www.w3.org/2005/Atom'}
            root = ET.fromstring(raw)
            results = []
            for entry in root.findall('a:entry', ns):
                eid = (entry.findtext('a:id', '', ns) or '').strip()
                arxiv_id = eid.rsplit('/abs/', 1)[-1] if '/abs/' in eid else eid
                title = re.sub(r'\s+', ' ', (entry.findtext('a:title', '', ns) or '')).strip()
                summary = re.sub(r'\s+', ' ', (entry.findtext('a:summary', '', ns) or '')).strip()
                published = (entry.findtext('a:published', '', ns) or '').strip()
                authors = [a.findtext('a:name', '', ns) for a in entry.findall('a:author', ns)]
                results.append({
                    'arxiv_id': arxiv_id,
                    'url': eid,
                    'title': title,
                    'authors': [a for a in authors if a][:8],
                    'date': published,
                    'snippet': summary[:1200],
                })
            self._log_ledger(number, 'arxiv_search', {'query': query, 'count': count},
                             status=200, response_data={'results': results}, started=started)
            return dict(trust='untrusted_reference', source=SCOPE, provider='arxiv', call=number, results=results)
        except Exception as exc:
            self._log_ledger(number, 'arxiv_search', {'query': query, 'count': count},
                             error=type(exc).__name__, started=started)
            raise

    def search(self, query, count=None, *, limit=None, offset=0, cached=False,
               provider='auto', category=None, include_text=False, github_type=None):
        if count is not None and limit is not None:
            require(type(count) is int and type(limit) is int and count == limit,
                    'conflicting count and limit in research_search')
        effective = count if count is not None else (limit if limit is not None else 10)
        if cached:
            require(self.cache is not None, 'no optional reference cache')
            require(type(effective) is int and effective >= 1, 'invalid cached search count')
            return self.cache.search(query, limit=min(effective, 12), offset=offset)
        require(provider in SEARCH_PROVIDERS, f'provider must be one of {sorted(SEARCH_PROVIDERS)}')
        require(type(query) is str and 0 < len(query) <= 512 and query.strip(), 'invalid search query')
        require(type(effective) is int and 1 <= effective <= 50 and offset == 0, 'search returns up to 50 live results')

        if provider == 'github':
            return self._search_github(query, effective, github_type=github_type or 'code')
        if provider == 'arxiv':
            return self._search_arxiv(query, effective)
        if provider == 'exa':
            return self._search_exa(query, effective, category=category, include_text=bool(include_text))
        if provider == 'auto' and _exa_key():
            try:
                return self._search_exa(query, effective, category=category, include_text=bool(include_text))
            except ValueError:
                if len(query) > 128 or not hasattr(self.provider, 'request'):
                    raise
        require(len(query) <= 128, 'DeepSeek search query must be <= 128 characters')
        number, data = self._call('search', dict(query=query, count=effective, need_content=False))
        results = [{k: row.get(k) for k in ('url', 'title', 'snippet', 'date', 'site_name')} for row in data['results']]
        return dict(trust='untrusted_reference', source=SCOPE, provider='deepseek', call=number, results=results)

    def _fetch_direct(self, url):
        number = self._next_call()
        started = monotonic()
        host = (urlsplit(url).hostname or '').lower()
        hdrs = _github_headers() if host in ('api.github.com', 'raw.githubusercontent.com') else None
        try:
            raw, ctype = _direct_https_get(url, MAX_DIRECT_FETCH_BYTES, timeout=45, headers=hdrs)
            title, content = _extract_web_text(raw, ctype, url)
            require(bool(content), 'no page content')
            identity = self._save_page(url, title, content)
            self._log_ledger(number, 'direct_fetch', {'url': url}, status=200,
                             response_data={'url': url, 'title': title, 'identity': identity, 'chars': len(content)}, started=started)
            return dict(self.read(identity), call=number, provider='direct')
        except Exception as exc:
            self._log_ledger(number, 'direct_fetch', {'url': url}, error=type(exc).__name__, started=started)
            raise

    def fetch(self, url):
        url = public_url(url)
        has_exa = bool(_exa_key())
        has_proxy = bool((os.environ.get('EE_RESEARCH_PROXY') or os.environ.get('EE_HTTPS_PROXY') or '').strip())
        if not has_exa and not has_proxy:
            number, data = self._call('fetch', dict(url=url))
            content = data['content']
            require(bool(content), 'no page content')
            identity = self._save_page(url, data.get('title'), content)
            return dict(self.read(identity), call=number)

        parsed = urlsplit(url)
        host = (parsed.hostname or '').lower()
        errors = []
        prefer_direct = host in _RAW_DIRECT_HOSTS or '/raw/' in parsed.path
        attempts = []
        if prefer_direct and has_proxy:
            attempts.append(('direct', lambda: self._fetch_direct(url)))
        if has_exa:
            attempts.append(('exa', lambda: self._fetch_exa(url)))
        if not prefer_direct and has_proxy:
            attempts.append(('direct', lambda: self._fetch_direct(url)))
        if hasattr(self.provider, 'request'):
            def _ds():
                number, data = self._call('fetch', dict(url=url))
                content = data['content']
                require(bool(content), 'no page content')
                identity = self._save_page(url, data.get('title'), content)
                return dict(self.read(identity), call=number, provider='deepseek')
            attempts.append(('deepseek', _ds))
        for name, fn in attempts:
            try:
                return fn()
            except ValueError as exc:
                errors.append(f'{name}: {exc}')
        raise ValueError('all fetch providers failed (' + '; '.join(errors) + ')')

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
        with self._lock:
            if not path.exists():
                self._write(path, row)
        return dict(row, receipt=pin)

    def _resolve_github_commit(self, owner, name, ref):
        require(type(ref) is str and REF_RE.fullmatch(ref) is not None and '..' not in ref,
                'invalid GitHub commit or ref')
        if COMMIT_RE.fullmatch(ref):
            return ref
        api_url = f'https://api.github.com/repos/{quote(owner, safe="")}/{quote(name, safe="")}/commits/{quote(ref, safe="")}'
        raw, _ = _direct_https_get(api_url, 2 << 20, timeout=45, headers=_github_headers())
        data = json.loads(raw)
        sha = data.get('sha')
        require(type(sha) is str and COMMIT_RE.fullmatch(sha) is not None,
                f'could not resolve GitHub ref {ref!r} to a 40-hex commit SHA')
        return sha

    def repo(self, repo, commit=None, subpath=None, *, ref=None, artifact_store=None):
        require(artifact_store is not None, 'research_repo requires interactive exploration asset storage')
        require(type(repo) is str and REPO_RE.fullmatch(repo) is not None and '..' not in repo,
                'expected GitHub repository in <owner>/<name> format')
        target_ref = commit if commit is not None else (ref if ref is not None else 'HEAD')
        owner, name = repo.split('/', 1)
        resolved_commit = self._resolve_github_commit(owner, name, target_ref)
        prefix = _safe_subpath(subpath)
        archive_url = f'https://codeload.github.com/{quote(owner, safe="")}/{quote(name, safe="")}/tar.gz/{resolved_commit}'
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

        slug = re.sub(r'[^A-Za-z0-9._-]+', '_', f'{owner}__{name}-{resolved_commit[:12]}')
        if prefix:
            sub_slug = re.sub(r'[^A-Za-z0-9._-]+', '_', prefix)[:48]
            slug = f'{slug}-{sub_slug}'
        meta = dict(
            schema='level3-research-repo-v1',
            identity=identity,
            repo=repo,
            commit=resolved_commit,
            subpath=prefix,
            url=f'https://github.com/{repo}/tree/{resolved_commit}' + (f'/{prefix}' if prefix else ''),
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
        with self._lock:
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
            return self.fetch(url)

        identity = self._save_page(url, title, content)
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
            require(source.is_file() and not source.is_symlink() and source.stat().st_size <= PAGE_BYTES + 8192,
                    'prior research object is unavailable')
            page = json.loads(source.read_bytes())
            require(digest(canonical(page)) == identity, 'prior research object changed')
            dest = self.root / source.name
            with self._lock:
                if not dest.exists():
                    self._write(dest, page)
