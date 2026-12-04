"""Fused attention-output headwise gate + out_proj GEMM (BF16) for SM121 prefill.

Why
---
``spark2_5.Spark2_5Attention`` computes

    g           = sigmoid(g_proj(x).float()).to(bf16)          # [M, n_heads]
    attn_output = attn_output.view(M, n_heads, head_dim) * g.unsqueeze(-1)
    out         = out_proj(attn_output)

The middle step is a pure elementwise pass over the attention output: at a 16K
cold prefill (``M = 16384``, ``n_heads * head_dim = 2048``) it moves 2 x 67 MB
and costs 0.62 ms/layer -- 17.4 ms over 28 layers, i.e. ~1.9% of the W2 TTFT and
the same again on W4's cold lanes.

The multiplication is by a per-``(token, head)`` scalar, so it can be folded into
the A-operand load of the out_proj GEMM: every A tile lies inside one head
because ``BLOCK_K`` divides ``head_dim``.  Nothing else changes.

Numerics: bitwise identical to the shipped pair
-----------------------------------------------
``sigmoid`` is still evaluated by torch from the fp32 g_proj output and rounded
to bf16 exactly as before, and the epilogue-free GEMM is a Triton NT kernel,
which is bitwise identical to cuBLAS ``F.linear`` at every tile shape tried on
this device (the K loop is a sequential fp32 accumulation either way, so the
tile does not change the result).  Measured at the real shape
(``diagnostics/proto_fuse3.py``): 0/33554432 mismatches.

Performance (M=16384, N=2048, K=2048, 28 distinct weight buffers)
-----------------------------------------------------------------
  shipped  gate pass 0.63 ms + cuBLAS out_proj 1.38 ms = 2.01 ms
  fused kernel                                          1.42 ms   (97 TF)

i.e. 0.58 ms/layer -> ~16.4 ms per 16K prefill.  Below :data:`MIN_ROWS` the
shipped path is kept (the Triton kernel has no low-M path, and decode keeps
cuBLAS).
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

# Tuned on GB10 at the real shape (diagnostics/proto_fuse3.py): the widest
# column tile that still fits 3 pipeline stages of the 2048-wide K loop.
BLOCK_M = 128
BLOCK_N = 256
BLOCK_K = 64
GROUP_M = 8
NUM_WARPS = 8
NUM_STAGES = 3

#: Below this many rows the fused kernel loses to the shipped pair.
MIN_ROWS = 4096

#: Master switch (flipped off permanently if the startup self-check fails).
#: EE_DISABLE_FUSED_OUTPROJ_GATE=1 keeps the shipped gate + cuBLAS path, which
#: makes the kernel A/B-able on a fixed engine without touching the sources.
_ENABLED = os.environ.get("EE_DISABLE_FUSED_OUTPROJ_GATE", "") not in (
    "1",
    "true",
    "True",
)


def enabled() -> bool:
    return _ENABLED


def disable() -> None:
    global _ENABLED
    _ENABLED = False


@triton.jit
def _fused_outproj_gate_kernel(
    a_ptr,
    g_ptr,
    w_ptr,
    c_ptr,
    M,
    K: tl.constexpr,
    N: tl.constexpr,
    NHEADS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n: tl.constexpr = N // BLOCK_N
    num_in_group = GROUP_M * num_pid_n
    gid = pid // num_in_group
    first_m = gid * GROUP_M
    gsize = tl.minimum(num_pid_m - first_m, GROUP_M)
    pid_m = first_m + ((pid % num_in_group) % gsize)
    pid_n = (pid % num_in_group) // gsize

    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    # Clamp (rather than mask) the row index: a duplicated tail row is harmless
    # because the store is masked, and it keeps the K loop predicate-free.
    rows_c = tl.minimum(rows, M - 1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    a_ptrs = a_ptr + rows_c[:, None] * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kk in tl.range(0, K // BLOCK_K):
        # BLOCK_K divides the per-head input width, so the whole A tile shares
        # one gate value per row.
        hd = (kk * BLOCK_K) // (K // NHEADS)
        gv = tl.load(g_ptr + rows_c * NHEADS + hd)
        a = tl.load(a_ptrs)
        a = (a.to(tl.float32) * gv.to(tl.float32)[:, None]).to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(tl.load(w_ptrs)), acc)
        a_ptrs += BLOCK_K
        w_ptrs += BLOCK_K

    c_ptrs = c_ptr + rows[:, None] * N + offs_n[None, :]
    tl.store(c_ptrs, acc.to(tl.bfloat16), mask=rows[:, None] < M)


def _supported(
    a: torch.Tensor, g: torch.Tensor, w: torch.Tensor, head_dim: int
) -> int:
    """Return N when the fused path applies, else 0."""
    if not _ENABLED or not a.is_cuda or a.dim() != 2 or not a.is_contiguous():
        return 0
    if a.dtype is not torch.bfloat16 or w.dtype is not torch.bfloat16:
        return 0
    if g.dtype is not torch.bfloat16 or g.dim() != 2 or not g.is_contiguous():
        return 0
    if w.dim() != 2 or not w.is_contiguous():
        return 0
    M, K = a.shape
    N = w.shape[0]
    if w.shape[1] != K or g.shape[0] != M or N <= 0:
        return 0
    nheads = g.shape[1]
    if nheads <= 0 or head_dim <= 0 or nheads * head_dim != K:
        return 0
    if M < MIN_ROWS or K % BLOCK_K != 0 or head_dim % BLOCK_K != 0:
        return 0
    if N % BLOCK_N != 0 or K % BLOCK_K != 0:
        return 0
    return N


def _launch(a: torch.Tensor, g: torch.Tensor, w: torch.Tensor, n: int) -> torch.Tensor:
    """Run the kernel on already-validated inputs (no MIN_ROWS gate)."""
    M, K = a.shape
    out = torch.empty((M, n), dtype=torch.bfloat16, device=a.device)
    grid = (triton.cdiv(M, BLOCK_M) * (n // BLOCK_N),)
    _fused_outproj_gate_kernel[grid](
        a,
        g,
        w,
        out,
        M,
        K,
        n,
        g.shape[1],
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        GROUP_M,
        num_warps=NUM_WARPS,
        num_stages=NUM_STAGES,
    )
    return out


def fused_outproj_gate(
    a: torch.Tensor, g: torch.Tensor, w: torch.Tensor, head_dim: int
):
    """``out_proj(bf16(a * g.view(M, nheads, head_dim)))`` in one kernel.

    ``a`` is the ungated attention output ``[M, nheads * head_dim]``, ``g`` the
    already-sigmoided bf16 head gate ``[M, nheads]`` and ``w`` the
    ``[hidden, nheads * head_dim]`` out_proj weight.  Returns None when the
    fused path does not apply.
    """
    n = _supported(a, g, w, head_dim)
    if not n:
        return None
    return _launch(a, g, w, n)


_WARMED: dict = {"done": False}


def warm_once(*args, **kwargs) -> bool:
    """Run `warmup_and_selfcheck` at most once per process."""
    if _WARMED["done"] or not _ENABLED:
        return _WARMED.get("ok", False)
    _WARMED["done"] = True
    _WARMED["ok"] = warmup_and_selfcheck(*args, **kwargs)
    return _WARMED["ok"]


def warmup_and_selfcheck(head_dim, nheads, hidden_size) -> bool:
    """Compile the kernel once and prove it matches the shipped chain bitwise.

    Must run before any prefill CUDA graph is captured (a captured graph bakes
    in whichever attention path was live at capture time), so it is called from
    the attention constructor.  Never call this inside a capture.
    """
    if not _ENABLED or not torch.cuda.is_available():
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    q = nheads * head_dim
    if hidden_size % BLOCK_N != 0 or head_dim % BLOCK_K != 0:
        print("[fused-outproj-gate] shape not tileable; disabling", flush=True)
        disable()
        return False
    try:
        gen = torch.Generator(device="cuda").manual_seed(20240607)
        m = max(BLOCK_M, 256)
        a = torch.randn((m, q), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.2
        g = torch.randn((m, nheads), generator=gen, device="cuda", dtype=torch.bfloat16) * 0.5
        w = (
            torch.randn((hidden_size, q), generator=gen, device="cuda",
                        dtype=torch.bfloat16)
            * 0.02
        )
        gg = torch.sigmoid(g.float()).to(a.dtype)
        want = torch.nn.functional.linear(
            (a.view(m, nheads, head_dim) * gg.unsqueeze(-1)).view(m, q), w
        )
        # Bypass the MIN_ROWS gate: the point is to compare arithmetic, and this
        # also compiles the kernel before any prefill graph is captured.
        got = _launch(a, gg, w, hidden_size)
        bad = (got != want).sum().item()
        if bad:
            print(
                f"[fused-outproj-gate] self-check MISMATCH ({bad}/{got.numel()}), "
                "disabling the fused out_proj path",
                flush=True,
            )
            disable()
            return False
        # Also compile the production shape class (full K loop / many pids).
        al = torch.zeros((MIN_ROWS, q), device="cuda", dtype=torch.bfloat16)
        gl = torch.zeros((MIN_ROWS, nheads), device="cuda", dtype=torch.bfloat16)
        wl = torch.zeros((hidden_size, q), device="cuda", dtype=torch.bfloat16)
        fused_outproj_gate(al, gl, wl, head_dim)
        del a, g, w, want, got, al, gl, wl
        print("[fused-outproj-gate] enabled (bitwise-identical self-check passed)",
              flush=True)
        return True
    except Exception as exc:  # noqa: BLE001 - never break model construction
        print(f"[fused-outproj-gate] warmup failed ({exc!r}); disabling", flush=True)
        disable()
        return False
