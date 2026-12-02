"""Typed, source-identified performance knobs. Never interpret an Agent-provided argv."""
import json
import math
import re

PATH = 'ee_runtime.json'
VERSION = 'typed-performance-argv-v1'
ALIAS_RE = re.compile(r'[a-z0-9][a-z0-9_.-]{0,63}\Z')
IDENT_RE = re.compile(r'[a-z][a-z0-9_-]{0,47}\Z')
SPEC_ALGO_RE = re.compile(r'[A-Za-z][A-Za-z0-9_-]{0,47}\Z')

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
