"""Fused merged gate_up GEMM + gated GELU activation (BF16) for SM121 prefill.

Why
---
The MLP is `gate_up = F.linear(x, W); h = gelu_tanh_and_mul(gate_up)`.  At
prefill sizes (`x` is [16384, 2048] for a 16K cold prefill) the intermediate
`gate_up` is [16384, 13312] bf16 = 436 MB, so `act_and_mul` moves 654 MB and
costs 2.9 ms/layer -- 81 ms over 28 layers, i.e. ~8% of the W2 TTFT and the same
again on W4's cold lanes (W2 + W4_cold = 30% of the score).

Both steps become one kernel by giving the epilogue both operands.  The merged
weight is [gate(6656) | up(6656)] along the output dim, so a program that owns
gate columns [n, n+BLOCK_N) loads its `up` partners from rows 6656 + n: no weight
permutation, no extra memory.

Numerics: bitwise identical to the shipped pair
-----------------------------------------------
Measured on GB10 (diagnostics/probe_fused_gateup_formula.py):

  * The Triton NT GEMM is **bitwise identical** to cuBLAS `F.linear` at the real
    shape (0/218103808 mismatches, maxabs 0), for BLOCK_N 64 and 128 -- both do a
    sequential fp32 K accumulation, so tile shape does not change the result.
  * The shipped op rounds **once**: `bf16(gelu_tanh_f32(g) * u)`.  It does *not*
    round the gelu to bf16 before the multiply (the AOT activation.cu body that
    does is not the path this engine takes); reproducing that extra rounding
    mismatches 19.3% of elements.
  * Its tanh is the fast-math PTX `tanh.approx.f32`.  libdevice tanh is off by
    0.022% of elements at 1 ulp for activations of O(0.1) (0% for tiny ones, so
    calibrate on the real regime!); `tanh.approx.f32` is 0/27262976 at both.

So `fused_gateup_gelu(x, W)` == `GeluAndMul()(F.linear(x, W))` exactly.

Performance (M=16384, N=13312, K=2048, 28 distinct weight buffers)
------------------------------------------------------------------
  cuBLAS linear 8.68 ms + act_and_mul 2.91 ms = 11.59 ms
  fused kernel                                  9.00 ms   (99 TFLOPS)

i.e. 2.6 ms/layer -> ~72 ms per 16K prefill.  Below MIN_ROWS cuBLAS wins (the
Triton kernel has no low-M path), so decode shapes keep the shipped path.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

# Tile re-swept on GB10 (48 SMs, 99 KB CTA SMEM) at the real shape: 8.37 ms vs
# 8.71 ms for the previous 256/64/64/nw8 tile (and 8.75 ms for cuBLAS+act_and_mul).
BLOCK_M = 128
BLOCK_N = 64  # gate columns per tile; the `up` partner tile sits N2 rows below
BLOCK_K = 32
GROUP_M = 8
NUM_WARPS = 4
NUM_STAGES = 3

#: Below this many rows the fused kernel loses to cuBLAS + act_and_mul.
MIN_ROWS = 4096

#: Master switch (flipped off permanently if the startup self-check fails).
#: EE_DISABLE_FUSED_GATEUP=1 keeps the shipped cuBLAS + act_and_mul path, which
#: makes the kernel A/B-able on a fixed engine without touching the sources.
_ENABLED = os.environ.get("EE_DISABLE_FUSED_GATEUP", "") not in ("1", "true", "True")


def enabled() -> bool:
    return _ENABLED


def disable() -> None:
    global _ENABLED
    _ENABLED = False


@triton.jit
def _fused_gateup_gelu_kernel(
    a_ptr,
    w_ptr,
    c_ptr,
    M,
    K: tl.constexpr,
    N2: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)
    num_pid_n: tl.constexpr = N2 // BLOCK_N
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
    wg_ptrs = w_ptr + offs_n[:, None] * K + offs_k[None, :]
    wu_ptrs = wg_ptrs + N2 * K

    acc_g = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for _ in range(0, tl.cdiv(K, BLOCK_K)):
        a = tl.load(a_ptrs)
        acc_g = tl.dot(a, tl.trans(tl.load(wg_ptrs)), acc_g)
        acc_u = tl.dot(a, tl.trans(tl.load(wu_ptrs)), acc_u)
        a_ptrs += BLOCK_K
        wg_ptrs += BLOCK_K
        wu_ptrs += BLOCK_K

    # act_and_mul contract: one rounding, bf16(gelu_tanh_f32(g) * float(u)), with
    # the tanh evaluated by the SAME instruction the shipped kernel uses: PTX
    # `tanh.approx.f32` (sgl_kernel's JIT activation.cuh fast-math path).  Using
    # libdevice tanh instead differs on 0.022% of elements by 1 bf16 ulp -- but
    # only when the activations are O(0.1), which is exactly the prefill regime,
    # so it must be the approximate instruction to stay bit-exact.
    g = acc_g.to(tl.bfloat16).to(tl.float32)
    inner = 0.7978845608028654 * (g + 0.044715 * g * g * g)
    tanh_inner = tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;",
        "=r,r",
        [inner],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )
    act = g * (0.5 * (1.0 + tanh_inner))
    out = (act * acc_u.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)

    c_ptrs = c_ptr + rows[:, None] * N2 + offs_n[None, :]
    tl.store(c_ptrs, out, mask=rows[:, None] < M)


def _supported(x: torch.Tensor, w: torch.Tensor) -> int:
    """Return N2 when the fused path applies, else 0."""
    if not _ENABLED or not x.is_cuda or x.dim() != 2 or not x.is_contiguous():
        return 0
    if x.dtype is not torch.bfloat16 or w.dtype is not torch.bfloat16:
        return 0
    if w.dim() != 2 or not w.is_contiguous():
        return 0
    M, K = x.shape
    N = w.shape[0]
    if w.shape[1] != K or N % 2 != 0:
        return 0
    N2 = N // 2
    if M < MIN_ROWS or K % BLOCK_K != 0 or N2 % BLOCK_N != 0:
        return 0
    return N2


def _launch(x: torch.Tensor, w: torch.Tensor, N2: int) -> torch.Tensor:
    """Run the kernel on already-validated inputs (no MIN_ROWS gate)."""
    M, K = x.shape
    out = torch.empty((M, N2), dtype=torch.bfloat16, device=x.device)
    grid = (triton.cdiv(M, BLOCK_M) * (N2 // BLOCK_N),)
    _fused_gateup_gelu_kernel[grid](
        x,
        w,
        out,
        M,
        K,
        N2,
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        GROUP_M,
        num_warps=NUM_WARPS,
        num_stages=NUM_STAGES,
    )
    return out


def fused_gateup_gelu(x: torch.Tensor, w: torch.Tensor):
    """`GeluAndMul()(F.linear(x, w))` in one kernel; None when not applicable."""
    N2 = _supported(x, w)
    if not N2:
        return None
    return _launch(x, w, N2)


_WARMED: dict = {"done": False}


def warm_once(reference_act, hidden_size, intermediate_size) -> bool:
    """Run `warmup_and_selfcheck` at most once per process."""
    if _WARMED["done"] or not _ENABLED:
        return _WARMED.get("ok", False)
    _WARMED["done"] = True
    _WARMED["ok"] = warmup_and_selfcheck(reference_act, hidden_size, intermediate_size)
    return _WARMED["ok"]


def warmup_and_selfcheck(reference_act, K, N2) -> bool:
    """Compile the kernel once and prove it matches the shipped chain bitwise.

    Must run before the prefill CUDA graphs are captured (a captured graph bakes
    in whichever MLP path was live at capture time), so it is called from the MLP
    constructor.  Never call this inside a capture.
    """
    if not _ENABLED or not torch.cuda.is_available():
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    try:
        gen = torch.Generator(device="cuda").manual_seed(1234)
        x = torch.randn((max(BLOCK_M, 256), K), generator=gen, device="cuda",
                        dtype=torch.bfloat16) * 0.5
        w = torch.randn((2 * N2, K), generator=gen, device="cuda",
                        dtype=torch.bfloat16) * 0.02
        want = reference_act(torch.nn.functional.linear(x, w))
        # Bypass the MIN_ROWS gate: the point is to compare arithmetic, and this
        # also compiles the kernel before any prefill graph is captured.
        got = _launch(x, w, N2)
        if got is None:
            return False
        if not torch.equal(got, want):
            bad = (got != want).sum().item()
            print(
                f"[fused-gateup] self-check MISMATCH ({bad}/{got.numel()}), "
                "disabling the fused gate_up path",
                flush=True,
            )
            disable()
            return False
        # Also compile the production shape class (many program ids, full K loop).
        xl = torch.zeros((MIN_ROWS, K), device="cuda", dtype=torch.bfloat16)
        wl = torch.zeros((2 * N2, K), device="cuda", dtype=torch.bfloat16)
        fused_gateup_gelu(xl, wl)
        del x, w, want, got, xl, wl
        print("[fused-gateup] enabled (bitwise-identical self-check passed)",
              flush=True)
        return True
    except Exception as exc:  # noqa: BLE001 - never break model construction
        print(f"[fused-gateup] warmup failed ({exc!r}); disabling", flush=True)
        disable()
        return False
