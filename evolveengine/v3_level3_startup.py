"""Typed, source-identified performance knobs. Never interpret an Agent-provided argv."""
import ast
import json
import math
import re

from .v3_harness import canonical, digest

PATH = 'ee_runtime.json'
VERSION = 'typed-performance-argv-v1'
SEMANTIC_VERSION = 'runtime-canonical-v1'
ALIAS_RE = re.compile(r'[a-z0-9][a-z0-9_.-]{0,63}\Z')
IDENT_RE = re.compile(r'[a-z][a-z0-9_-]{0,47}\Z')
SPEC_ALGO_RE = re.compile(r'[A-Za-z][A-Za-z0-9_-]{0,47}\Z')

# Fallback ServerArgs defaults used when a minimal contract tree (e.g. unit test fixtures)
# does not ship SGLang's python/sglang/srt/arg_groups/fields/*.py or server_args.py.
# When the real pinned SGLang source is present, extract_server_arg_defaults() parses the
# exact AST field defaults and overrides these entries.
FALLBACK_SERVER_DEFAULTS = {
    'bf16-gemm-backend': 'auto',
    'radix-cache': True,
    'speculative-ngram-capacity': 10_000_000,
    'speculative-ngram-max-trie-depth': 18,
    'speculative-ngram-min-bfs-breadth': 1,
    'speculative-ngram-max-bfs-breadth': 10,
    'speculative-ngram-match-type': 'bfs',
    'triton-attention-num-kv-splits': 8,
}

_SPECULATIVE_SUBOPTIONS = frozenset({
    'speculative-num-draft-tokens', 'speculative-num-steps', 'speculative-eagle-topk',
    'speculative-dflash-block-size', 'speculative-dspark-block-size',
    'speculative-draft-window-size', 'speculative-draft-sink-size',
    'speculative-domino-candidate-pool-size',
    'speculative-ngram-max-trie-depth', 'speculative-ngram-capacity',
    'speculative-ngram-min-bfs-breadth', 'speculative-ngram-max-bfs-breadth',
    'speculative-ngram-external-sam-budget', 'speculative-ngram-external-corpus-max-tokens',
    'speculative-ngram-match-type',
    'speculative-use-rejection-sampling', 'speculative-use-block-verification',
    'speculative-adaptive', 'enable-multi-layer-eagle', 'speculative-dflash-draft-kv-ring',
    'speculative-dspark-align-verify-tokens-to-graph-tier',
    'speculative-draft-attention-backend', 'speculative-attention-mode',
    'speculative-draft-load-format', 'speculative-draft-kv-cache-dtype',
    'speculative-dspark-lm-head-dtype',
    'speculative-accept-threshold-single', 'speculative-accept-threshold-acc',
    'speculative-draft-asset', 'speculative-ngram-external-corpus-asset',
    'speculative-dspark-sps-table-asset', 'speculative-dspark-confidence-sts-asset',
    'speculative-token-map-asset',
})

POSITIVE = {
    'max-running-requests', 'max-queued-requests', 'max-total-tokens', 'max-prefill-tokens',
    'prefill-max-requests', 'cuda-graph-max-bs', 'cuda-graph-max-bs-decode',
    'cuda-graph-max-bs-prefill', 'cuda-graph-max-seq-len-prefill', 'torch-compile-max-bs',
    'page-size', 'num-continuous-decode-steps', 'scheduler-recv-interval',
    'min-free-slots-delay', 'prefill-delayer-max-delay-passes',
    'triton-attention-num-kv-splits', 'triton-attention-split-tile-size',
    'speculative-num-draft-tokens', 'speculative-num-steps', 'speculative-eagle-topk',
    'speculative-dflash-block-size', 'speculative-dspark-block-size',
    'speculative-draft-window-size', 'speculative-draft-sink-size',
    'speculative-domino-candidate-pool-size',
    'speculative-ngram-max-trie-depth', 'speculative-ngram-capacity',
    'speculative-ngram-min-bfs-breadth', 'speculative-ngram-max-bfs-breadth',
    'speculative-ngram-external-sam-budget', 'speculative-ngram-external-corpus-max-tokens',
}
NONNEGATIVE_INT = {
    'prefill-decode-interval', 'prefill-decode-interval-min-bs', 'hicache-size',
}
BOOL_FLAGS = {
    'enable-mixed-chunk', 'disable-overlap-schedule', 'disable-chunked-prefix-cache',
    'disable-priority-preemption', 'enable-priority-scheduling', 'enable-uniboost-gamma-ada',
    'enable-prefill-delayer', 'enable-two-batch-overlap', 'enable-single-batch-overlap',
    'enable-dynamic-batch-tokenizer', 'enable-tokenizer-batch-encode',
    'disable-tokenizer-batch-decode', 'enable-decoder-swa-bounded-replay',
    'enable-linear-replayssm', 'enable-linear-replayssm-spec',
    'enable-torch-compile', 'disable-decode-cuda-graph', 'disable-prefill-cuda-graph',
    'disable-cuda-graph-padding', 'enable-cudagraph-gc',
    'enable-hierarchical-cache', 'enable-hicache',
    'enable-page-major-kv-layout', 'enable-session-radix-cache', 'enable-unified-memory',
    'triton-attention-reduce-in-fp32', 'disable-flashinfer-autotune',
    'enable-fused-qk-norm-rope', 'no-enable-fused-qk-norm-rope',
    'enable-flashmla-prefill-token-packing', 'enable-nvidia-megakernel', 'enable-lean-attention',
    'speculative-use-rejection-sampling', 'speculative-use-block-verification',
    'speculative-adaptive', 'enable-multi-layer-eagle', 'speculative-dflash-draft-kv-ring',
    'speculative-dspark-align-verify-tokens-to-graph-tier',
}
BUCKETS = {'cuda-graph-bs-decode', 'cuda-graph-bs-prefill'}
IDENT_FLAGS = {
    'attention-backend', 'prefill-attention-backend', 'decode-attention-backend',
    'sampling-backend', 'grammar-backend', 'bf16-gemm-backend', 'mamba-backend',
    'linear-attn-backend', 'linear-attn-prefill-backend', 'linear-attn-decode-backend',
    'linear-attn-verify-backend', 'schedule-policy', 'radix-eviction-policy',
    'radix-cache-backend', 'hicache-mem-layout', 'speculative-draft-attention-backend',
    'speculative-ngram-match-type',
}
ENUM_FLAGS = {
    'cuda-graph-backend-decode': {'full', 'breakable', 'disabled'},
    'cuda-graph-backend-prefill': {'full', 'breakable', 'disabled'},
    'hicache-host-memory-mode': {'cache', 'buffer_only'},
    'hicache-write-policy': {'write_back', 'write_through', 'write_through_selective'},
    'hicache-io-backend': {'direct', 'kernel'},
    'hicache-storage-prefetch-policy': {'best_effort', 'wait_complete', 'timeout'},
    'speculative-attention-mode': {'prefill', 'decode'},
    'speculative-draft-load-format': {'auto', 'safetensors', 'pt', 'gguf'},
    'speculative-draft-kv-cache-dtype': {'auto', 'bf16', 'bfloat16', 'fp8_e4m3', 'fp8_e5m2'},
    'speculative-dspark-lm-head-dtype': {'fp8', 'mxfp8'},
}
OPEN_UNIT_FLOAT = {'mem-fraction-static', 'swa-full-tokens-ratio', 'mamba-full-memory-ratio', 'hicache-host-memory-fraction'}
CLOSED_UNIT_FLOAT = {'speculative-accept-threshold-single', 'speculative-accept-threshold-acc'}
ASSET_PATH_FLAGS = {
    'speculative-draft-asset': '--speculative-draft-model-path',
    'speculative-ngram-external-corpus-asset': '--speculative-ngram-external-corpus-path',
    'speculative-dspark-sps-table-asset': '--speculative-dspark-sps-table-path',
    'speculative-dspark-confidence-sts-asset': '--speculative-dspark-confidence-sts-path',
    'speculative-token-map-asset': '--speculative-token-map',
}


def _valid_asset_ref(value):
    if type(value) is not str or not 0 < len(value) <= 256 or '\\' in value or ':' in value:
        return None
    if value.startswith('/') or value.endswith('/') or '//' in value:
        return None
    parts = value.split('/')
    if not ALIAS_RE.fullmatch(parts[0]):
        return None
    for part in parts[1:]:
        if not part or part in {'.', '..'} or part.endswith(('.', ' ')) or any(ord(c) < 32 or ord(c) == 127 for c in part):
            return None
    return parts[0]


def options(raw):
    def unique(pairs):
        d = dict(pairs)
        if len(d) != len(pairs):
            raise ValueError('duplicate runtime option')
        return d
    if type(raw) is not bytes or not 0 < len(raw) <= 16384:
        raise ValueError('invalid runtime declaration size')
    row = json.loads(raw.decode('utf-8'), object_pairs_hook=unique)
    if type(row) is not dict:
        raise ValueError('expected runtime options object')
    if 'enable-hicache' in row and 'enable-hierarchical-cache' in row:
        raise ValueError('duplicate hierarchical cache runtime option')
    if 'enable-fused-qk-norm-rope' in row and 'no-enable-fused-qk-norm-rope' in row:
        raise ValueError('conflicting fused-qk-norm-rope runtime options')
    for key, value in row.items():
        if key == 'radix-cache' or key in BOOL_FLAGS:
            ok = type(value) is bool
        elif key in POSITIVE:
            ok = type(value) is int and 0 < value <= 2**31 - 1
        elif key in NONNEGATIVE_INT:
            ok = type(value) is int and 0 <= value <= 2**31 - 1
        elif key == 'chunked-prefill-size':
            ok = type(value) is int and (value == -1 or 0 < value <= 2**31 - 1)
        elif key in OPEN_UNIT_FLOAT:
            ok = type(value) in (float, int) and type(value) is not bool and math.isfinite(value) and 0 < value < 1
        elif key in CLOSED_UNIT_FLOAT:
            ok = type(value) in (float, int) and type(value) is not bool and math.isfinite(value) and 0 <= value <= 1
        elif key in ('schedule-conservativeness', 'hicache-ratio', 'uniboost-gamma'):
            ok = type(value) in (float, int) and type(value) is not bool and math.isfinite(value) and 0 < value <= 64
        elif key == 'shortest-prefill-aging-factor':
            ok = type(value) in (float, int) and type(value) is not bool and math.isfinite(value) and 0 <= value <= 1000
        elif key in BUCKETS:
            ok = (type(value) is list and value and all(type(n) is int and 0 < n <= 2**31 - 1 for n in value)
                  and sorted(set(value)) == value)
        elif key in IDENT_FLAGS:
            ok = type(value) is str and IDENT_RE.fullmatch(value) is not None
        elif key in ENUM_FLAGS:
            ok = type(value) is str and value in ENUM_FLAGS[key]
        elif key == 'speculative-algorithm':
            ok = type(value) is str and SPEC_ALGO_RE.fullmatch(value) is not None
        elif key in ASSET_PATH_FLAGS:
            ok = _valid_asset_ref(value) is not None
        else:
            ok = False
        if not ok:
            raise ValueError('invalid or locked runtime option: ' + key[:64])
    return row


def referenced_asset_aliases(raw):
    if not raw:
        return set()
    opts = options(raw)
    return {_valid_asset_ref(opts[key]) for key in ASSET_PATH_FLAGS if key in opts}


def apply(base, raw):
    if not raw:
        return tuple(base)
    opts = options(raw)
    argv = list(base)
    for key, v in sorted(opts.items()):
        if key == 'radix-cache':
            while '--disable-radix-cache' in argv:
                argv.remove('--disable-radix-cache')
            if not v:
                argv.append('--disable-radix-cache')
            continue
        if key in BOOL_FLAGS:
            flag = '--enable-hierarchical-cache' if key == 'enable-hicache' else '--' + key
            for alias in (('--enable-hierarchical-cache', '--enable-hicache')
                          if key in ('enable-hicache', 'enable-hierarchical-cache') else (flag,)):
                while alias in argv:
                    argv.remove(alias)
            if v:
                argv.append(flag)
            continue
        if key == 'speculative-algorithm':
            flag = '--speculative-algorithm'
            if flag in argv:
                idx = argv.index(flag)
                del argv[idx:idx + 2]
            if v.upper() != 'NONE':
                argv.extend((flag, v))
            continue
        if key in ASSET_PATH_FLAGS:
            flag = ASSET_PATH_FLAGS[key]
            if flag in argv:
                idx = argv.index(flag)
                del argv[idx:idx + 2]
            argv.extend((flag, f'/ee-assets/{v}'))
            continue
        flag = '--' + key
        if flag in argv:
            idx = argv.index(flag)
            del argv[idx:idx + 2]
        argv.extend((flag, *(str(n) for n in (v if type(v) is list else [v]))))
    return tuple(argv)


def _eval_ast_const(node):
    """Safely evaluate literal and constant arithmetic expressions from ServerArgs AST."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        v = _eval_ast_const(node.operand)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return -v
    if isinstance(node, ast.BinOp):
        left = _eval_ast_const(node.left)
        right = _eval_ast_const(node.right)
        if (isinstance(left, (int, float)) and isinstance(right, (int, float))
                and not isinstance(left, bool) and not isinstance(right, bool)):
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.FloorDiv) and right != 0:
                return left // right
            if isinstance(node.op, ast.Div) and right != 0:
                return left / right
    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_ast_const(el) for el in node.elts]
    raise ValueError('non-constant AST expression')


def extract_server_arg_defaults(base_files):
    """Extract ServerArgs field defaults offline via pure AST parsing (no code execution).

    Scans python/sglang/srt/arg_groups/fields/*.py and python/sglang/srt/server_args.py
    when present in base_files, layered over FALLBACK_SERVER_DEFAULTS.
    """
    defaults = dict(FALLBACK_SERVER_DEFAULTS)
    if not base_files:
        return defaults
    targets = sorted(
        path for path in base_files
        if path.endswith('.py') and (
            path.startswith('python/sglang/srt/arg_groups/fields/')
            or path == 'python/sglang/srt/server_args.py'
        )
    )
    for path in targets:
        raw = base_files.get(path)
        if not raw:
            continue
        try:
            text = raw.decode('utf-8', errors='replace') if isinstance(raw, (bytes, bytearray)) else str(raw)
            tree = ast.parse(text)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            for stmt in node.body:
                if not (isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None):
                    continue
                key = stmt.target.id.replace('_', '-')
                val = None
                found = False
                try:
                    val = _eval_ast_const(stmt.value)
                    found = True
                except ValueError:
                    if isinstance(stmt.value, ast.Call):
                        for kw in stmt.value.keywords:
                            if kw.arg == 'default':
                                try:
                                    val = _eval_ast_const(kw.value)
                                    found = True
                                except ValueError:
                                    pass
                if found and val is not None:
                    if key in IDENT_FLAGS and isinstance(val, str):
                        val = val.lower()
                    defaults[key] = val
    return defaults


def base_argv_defaults(base_argv):
    """Parse effective option values already set by a launch profile's base argv."""
    if not base_argv:
        return {}
    argv = list(base_argv)
    out = {}
    i = 0
    n = len(argv)
    while i < n:
        tok = argv[i]
        if not isinstance(tok, str) or not tok.startswith('--'):
            i += 1
            continue
        key = tok[2:]
        if key == 'disable-radix-cache':
            out['radix-cache'] = False
            i += 1
            continue
        if key in ('enable-hicache', 'enable-hierarchical-cache'):
            out['enable-hierarchical-cache'] = True
            i += 1
            continue
        if key in BOOL_FLAGS:
            out[key] = True
            i += 1
            continue
        if i + 1 >= n:
            i += 1
            continue
        val_tok = argv[i + 1]
        if key in POSITIVE or key in NONNEGATIVE_INT or key == 'chunked-prefill-size':
            try:
                out[key] = int(val_tok)
            except ValueError:
                pass
            i += 2
            continue
        if (key in OPEN_UNIT_FLOAT or key in CLOSED_UNIT_FLOAT
                or key in ('schedule-conservativeness', 'hicache-ratio', 'uniboost-gamma', 'shortest-prefill-aging-factor')):
            try:
                out[key] = float(val_tok)
            except ValueError:
                pass
            i += 2
            continue
        if key in IDENT_FLAGS or key in ENUM_FLAGS or key == 'speculative-algorithm':
            out[key] = val_tok
            i += 2
            continue
        i += 1
    return out


def _values_equal(a, b):
    if type(a) is bool or type(b) is bool:
        return type(a) is bool and type(b) is bool and a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return a == b


def _canonical_value(key, val):
    if (key in OPEN_UNIT_FLOAT or key in CLOSED_UNIT_FLOAT
            or key in ('schedule-conservativeness', 'hicache-ratio', 'uniboost-gamma', 'shortest-prefill-aging-factor')):
        return float(val)
    return val


def canonical_runtime_options(raw, *, base_argv=(), server_defaults=None):
    """Canonicalize ee_runtime.json into (effective_options, stripped_inert_options).

    Eliminates formatting/key-order differences, alias spellings (enable-hicache vs
    enable-hierarchical-cache), false boolean no-ops, values that restate the base
    launch profile or SGLang ServerArgs defaults, and inactive speculative sub-options.
    """
    if not raw:
        return {}, {}
    opts = options(raw)
    base_map = base_argv_defaults(base_argv)
    srv_map = dict(FALLBACK_SERVER_DEFAULTS) if server_defaults is None else dict(server_defaults)

    effective = {}
    stripped = {}

    for raw_key, raw_val in sorted(opts.items()):
        key = 'enable-hierarchical-cache' if raw_key == 'enable-hicache' else raw_key
        val = _canonical_value(key, raw_val)

        if key == 'radix-cache':
            base_radix = base_map.get('radix-cache', True)
            if val is base_radix:
                stripped[raw_key] = 'restates_base_launch_arg' if 'radix-cache' in base_map else 'restates_server_default'
                continue
            effective[key] = val
            continue

        if key in BOOL_FLAGS:
            base_bool = base_map.get(key, False)
            if val is base_bool:
                stripped[raw_key] = (
                    'restates_base_launch_arg' if key in base_map
                    else ('false_bool_noop' if val is False else 'restates_server_default')
                )
                continue
            effective[key] = val
            continue

        if key == 'speculative-algorithm':
            if val.upper() == 'NONE':
                if 'speculative-algorithm' not in base_map:
                    stripped[raw_key] = 'speculative_algorithm_none'
                    continue
                effective[key] = 'NONE'
                continue
            if 'speculative-algorithm' in base_map and base_map['speculative-algorithm'] == val:
                stripped[raw_key] = 'restates_base_launch_arg'
                continue
            effective[key] = val
            continue

        if key in base_map:
            if _values_equal(val, base_map[key]):
                stripped[raw_key] = 'restates_base_launch_arg'
                continue
        elif key in srv_map and srv_map[key] is not None:
            if _values_equal(val, srv_map[key]):
                stripped[raw_key] = 'restates_server_default'
                continue

        effective[key] = val

    # If speculative decoding is inactive after applying effective options over base_argv,
    # any speculative-* sub-options are inert and must not mint a distinct semantic identity.
    spec_algo = effective.get('speculative-algorithm', base_map.get('speculative-algorithm'))
    spec_active = isinstance(spec_algo, str) and spec_algo.upper() != 'NONE'
    if not spec_active:
        for k in list(effective):
            if k in _SPECULATIVE_SUBOPTIONS:
                effective.pop(k)
                stripped[k] = 'inactive_speculative_option'

    return effective, stripped


def semantic_runtime_digest(raw, *, base_argv=(), server_defaults=None):
    effective, _ = canonical_runtime_options(raw, base_argv=base_argv, server_defaults=server_defaults)
    return digest(canonical(effective))
