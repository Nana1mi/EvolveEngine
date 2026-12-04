"""Throwaway diagnostic instrumentation (NOT part of any scored engine).

Records host wall-clock spans and one GPU span per speculative decode step,
aggregated by batch size, then dumps a table and _exit()s so the numbers travel
out through the harness' failure log channel.
"""

from __future__ import annotations

import os
import sys
import time

_ENABLED = True

# Trigger: dump once we have seen this many decode steps at bs >= MIN_BS, or the
# hard step cap, or the wall budget after the first decode step.
_MIN_BS = int(os.environ.get("EE_INSTR_MIN_BS", "16"))
_NEED_STEPS = int(os.environ.get("EE_INSTR_NEED_STEPS", "150"))
_MAX_STEPS = int(os.environ.get("EE_INSTR_MAX_STEPS", "4000"))
_BUDGET_S = float(os.environ.get("EE_INSTR_BUDGET_S", "1080"))

_now = time.monotonic

_stats: dict = {}  # bucket -> {field: [sum, n]}
_total = 0
_seen = 0
_t_first = None
_last_bs = 0


def _bucket(bs: int) -> dict:
    b = _stats.get(bs)
    if b is None:
        b = {}
        _stats[bs] = b
    return b


def add(bs: int, field: str, value: float) -> None:
    if not _ENABLED:
        return
    b = _bucket(bs)
    cur = b.get(field)
    if cur is None:
        b[field] = [value, 1]
    else:
        cur[0] += value
        cur[1] += 1


def set_last_bs(bs: int) -> None:
    global _last_bs
    _last_bs = bs
    if not _ENABLED:
        return
    global _total, _seen, _t_first
    _total += 1
    if bs >= _MIN_BS:
        _seen += 1
    if _t_first is None:
        _t_first = _now()
    if _seen >= _NEED_STEPS or _total >= _MAX_STEPS:
        _report_and_exit("step-trigger")
    elif (_total % 64) == 0 and (_now() - _t_first) > _BUDGET_S:
        _report_and_exit("budget-trigger")


def _report_and_exit(reason: str) -> None:
    global _ENABLED
    _ENABLED = False
    lines = [
        "EE_INSTR_BEGIN reason=%s total_steps=%d bs>=%d:%d wall=%.1fs"
        % (reason, _total, _MIN_BS, _seen, (_now() - _t_first) if _t_first else -1.0)
    ]
    for bs in sorted(_stats):
        b = _stats[bs]
        keys = [k for k in b if k not in ("n",) and k != "bs"]
        lines.append("EE_BS %d steps=%d" % (bs, int(b.get("n", [0, 0])[0])))
        for k in sorted(keys):
            s, n = b[k]
            if n:
                lines.append("EE_ROW %d %s mean=%.4f n=%d" % (bs, k, s / n, n))
    lines.append("EE_INSTR_END")
    blob = "\n".join(lines)
    try:
        import logging

        logging.getLogger("sglang.srt.ee_instr").error(blob)
    except Exception:
        pass
    for _ in range(2):
        sys.stderr.write(blob + "\n")
        sys.stderr.flush()
    sys.stdout.write(blob + "\n")
    sys.stdout.flush()
    time.sleep(0.3)
    sys.stderr.write(blob + "\n")
    sys.stderr.flush()
    time.sleep(0.3)
    os._exit(3)


class Span:
    """Host wall-clock span. `t0` is taken at construction."""

    __slots__ = ("bs", "field", "t0")

    def __init__(self, field: str, bs: int = None):
        self.field = field
        self.bs = bs
        self.t0 = _now() if _ENABLED else 0.0

    def end(self) -> float:
        if not _ENABLED:
            return 0.0
        dt = (_now() - self.t0) * 1e3  # milliseconds
        bs = self.bs if self.bs is not None else _last_bs
        add(bs, self.field, dt)
        add(bs, self.field + "__c", 1.0)
        return dt


class GpuRing:
    """Two-slot CUDA event ring; elapsed times are read one step later, after a
    natural sync, so nothing here blocks."""

    def __init__(self):
        self.slots = None
        self.pos = 0

    def _init(self):
        import torch

        self.slots = []
        for _ in range(2):
            self.slots.append(torch.cuda.Event(enable_timing=True))
            self.slots.append(torch.cuda.Event(enable_timing=True))

    def settle(self, bs: int) -> None:
        if not _ENABLED or self.slots is None or self.pos < 2:
            return
        prev = (self.pos - 1) % 2
        a, b = self.slots[prev * 2], self.slots[prev * 2 + 1]
        try:
            add(bs, "gpu_step", a.elapsed_time(b))
        except Exception:
            pass

    def record_start(self) -> None:
        if not _ENABLED:
            return
        if self.slots is None:
            self._init()
        self.slots[(self.pos % 2) * 2].record()
        self.pos += 1

    def record_end(self) -> None:
        if not _ENABLED or self.slots is None:
            return
        self.slots[((self.pos - 1) % 2) * 2 + 1].record()
