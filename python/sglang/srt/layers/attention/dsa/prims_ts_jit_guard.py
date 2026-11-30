"""Startup pre-compile of the Prims-TS sparse-MLA plans (env-gated, off by default).

Each Prims-TS plan JIT-compiles a CuTe-DSL kernel the first time its schedule is
used. In an attention-DP prefill the first extend of a new schedule runs on one
DP rank while the other ranks' idle forwards wait inside DeepGEMM MegaMoE, whose
NVLink barrier traps after a fixed 300 s (``kNumTimeoutCycles``, a ``constexpr``
in ``deep_gemm/comm/barrier.cuh``; no env or server knob changes it). A cold
compile alone on one rank took 295 s (job 2320707).

With ``SGLANG_OPT_DSA_PREFILL_JIT_GUARD=1`` every rank plans (compiles or loads)
every schedule its extends can reach before the server reports ready, outside
any forward, then all ranks of the instance meet at a CPU barrier. Plans are
keyed by row count (``prims_ts._plan_capacity``): exact plans for 1..1024 rows,
whose compiled kernel depends only on the split schedule FlashInfer picks for
the row count, and packed plans for the power-of-two capacities up to the
per-rank prefill ceiling. One representative row count per distinct compiled
kernel is planned; the rest of the exact row counts reuse the compiled kernel.
Plans made later (any shape not covered) are logged with their planning time.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_ENV = "SGLANG_OPT_DSA_PREFILL_JIT_GUARD"
_EXACT_MAX = 1024  # prims_ts._EXACT_PLAN_MAX_ROWS
_MAX_PACKED_ROWS = 65535  # D576 grid-z cap per plan


def enabled() -> bool:
    return os.environ.get(_ENV, "0").strip().lower() not in ("", "0", "false", "no")


def _rank_tag() -> str:
    try:
        from sglang.srt.runtime_context import get_parallel

        p = get_parallel()
        return f"tp_rank={p.tp_rank} attn_dp_rank={p.attn_dp_rank}"
    except Exception:  # noqa: BLE001 - logging only
        return "tp_rank=?"


def _exact_classes(device: torch.device, heads: int, width: int) -> list[int]:
    """One row count per distinct compiled kernel among the exact plans 1..1024."""
    from flashinfer.attention.prims_ts import mla_decode as md

    seen: dict = {}
    for rows in range(1, _EXACT_MAX + 1):
        _, profile, spec, *_ = md._resolve_sparse_mla_plan(
            device,
            rows,
            heads,
            max_topk=width,
            max_q_len=1,
            packed_query=False,
            q_dtype=torch.float8_e4m3fn,
            qk_rope_head_dim=64,
            kv_cache_format="native",
            return_lse=True,
        )
        key = (
            repr(profile),
            spec.kernel_signature,
            spec.max_q_len,
            spec.packed_query,
            spec.has_kernel_workspace,
        )
        seen.setdefault(key, rows)
    return sorted(seen.values())


def _fallback_classes() -> list[int]:
    # Row counts spanning the split / V-partition boundaries of the sparse
    # policy (sparse_policy.py) on 148-152 SMs.
    return [1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16, 18, 19, 24, 32, 37, 38, 48, 64, 74, 75,
            76, 95, 96, 128, 152, 256, 304, 512, 1024]


def _packed_capacities(max_rows: int) -> list[int]:
    caps, cap = [], 2 * _EXACT_MAX
    limit = min(max(max_rows, 1), _MAX_PACKED_ROWS)
    while cap <= _MAX_PACKED_ROWS:
        caps.append(cap)
        if cap >= limit:
            break
        cap *= 2
    return caps


def _barrier(tag: str) -> None:
    try:
        from sglang.srt.distributed.parallel_state import get_tp_group

        group = get_tp_group()
        if group.world_size <= 1:
            return
        t0 = time.perf_counter()
        torch.distributed.barrier(group=group.cpu_group)
        logger.info(
            "prefill JIT guard: %s barrier waited %.1f s", tag, time.perf_counter() - t0
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("prefill JIT guard: barrier skipped (%s)", exc)


def _install_late_plan_log(prims_ts) -> None:
    orig = prims_ts._wrapper

    def _logged_wrapper(*, rows, heads, width, min_packed_capacity=None):
        from sglang.srt.layers.attention.dsa.prims_ts import _plan_capacity

        cap = _plan_capacity(rows, min_packed_capacity)
        key = (cap if cap is not None else rows, heads, width, cap is not None)
        if key in prims_ts._plans or torch.cuda.is_current_stream_capturing():
            return orig(
                rows=rows, heads=heads, width=width, min_packed_capacity=min_packed_capacity
            )
        t0 = time.perf_counter()
        out = orig(rows=rows, heads=heads, width=width, min_packed_capacity=min_packed_capacity)
        dt = time.perf_counter() - t0
        n = prims_ts._late_plans = getattr(prims_ts, "_late_plans", 0) + 1
        if dt >= 0.5 or n <= 16 or n % 64 == 0:
            (logger.warning if dt >= 0.5 else logger.info)(
                "prefill JIT guard: late plan #%d %s rows=%d key=%s in %.2f s",
                n,
                _rank_tag(),
                rows,
                key,
                dt,
            )
        return out

    prims_ts._wrapper = _logged_wrapper


def run(
    prims_ts,
    *,
    heads_list: list[int],
    width: int,
    max_rows: int,
) -> None:
    """Plan every reachable prims_ts schedule on this rank, then barrier the instance.

    Called once per PrimsTSSparseMLA at attention-backend init on every rank."""
    if getattr(prims_ts, "_jit_guard_done", False):
        return
    prims_ts._jit_guard_done = True
    tag = _rank_tag()
    t_all = time.perf_counter()
    summary = []
    try:
        for heads in dict.fromkeys(heads_list):
            if not 0 < heads <= 128:
                continue
            t0 = time.perf_counter()
            try:
                classes = _exact_classes(prims_ts.device, heads, width)
                source = "flashinfer-policy"
            except Exception as exc:  # noqa: BLE001
                classes = _fallback_classes()
                source = f"fallback ({type(exc).__name__}: {exc})"
            t_enum = time.perf_counter() - t0
            caps = _packed_capacities(max_rows)
            logger.info(
                "prefill JIT guard: %s heads=%d width=%d exact row classes=%s (%s, %.1f s) "
                "packed capacities=%s",
                tag,
                heads,
                width,
                classes,
                source,
                t_enum,
                caps,
            )
            for rows in classes + caps:
                t1 = time.perf_counter()
                prims_ts._wrapper(rows=rows, heads=heads, width=width)
                torch.cuda.synchronize()
                dt = time.perf_counter() - t1
                summary.append((heads, rows, round(dt, 1)))
                logger.info(
                    "prefill JIT guard: %s planned heads=%d rows=%d in %.1f s",
                    tag,
                    heads,
                    rows,
                    dt,
                )
    except Exception as exc:  # noqa: BLE001 - never block startup on the guard
        logger.warning(
            "prefill JIT guard: %s pre-compile failed (%s: %s); later plans compile lazily",
            tag,
            type(exc).__name__,
            exc,
        )
    finally:
        compile_s = time.perf_counter() - t_all
        logger.info(
            "prefill JIT guard: %s done: %d plans in %.1f s %s",
            tag,
            len(summary),
            compile_s,
            summary,
        )
        _barrier(tag)
        _install_late_plan_log(prims_ts)


def _layer_heads(model_runner, head_dim: int) -> list[int]:
    """tp_q_head_num of the model's absorbed-MLA RadixAttention layers: the
    query heads _forward_prims_ts asserts and plans with."""
    from sglang.srt.layers.radix_attention import RadixAttention

    heads = []
    model = getattr(model_runner, "model", None)
    if model is None:
        return heads
    for m in model.modules():
        if isinstance(m, RadixAttention) and getattr(m, "head_dim", None) == head_dim:
            heads.append(int(m.tp_q_head_num))
    return sorted(set(heads))


def maybe_run(backend, model_runner=None) -> None:
    """Hook for DeepseekSparseAttnBackend.__init__ (prefill role, prims_ts route)."""
    prims_ts = getattr(backend, "_prims_ts", None)
    if prims_ts is None or not enabled():
        return
    if getattr(backend, "dsa_prefill_impl", None) != "prims_ts":
        return
    try:
        from sglang.srt.runtime_context import get_disagg

        if get_disagg().disaggregation_mode == "decode":
            return
    except Exception:  # noqa: BLE001
        pass
    width = int(getattr(backend, "dsa_index_topk", 0) or 0)
    width = ((width + 3) // 4) * 4  # _pad_trtllm_sparse_page_table
    if width <= 0:
        return
    try:
        from sglang.srt.runtime_context import max_prefill_buffer_tokens

        max_rows = int(max_prefill_buffer_tokens() or 0)
    except Exception:  # noqa: BLE001
        max_rows = 0
    # MegaMoE dispatches at most this many tokens per rank per forward.
    mega_cap = int(os.environ.get("SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK", "0") or 0)
    if mega_cap > 0:
        max_rows = min(max_rows, mega_cap) if max_rows > 0 else mega_cap
    max_rows = max_rows or 8192
    head_dim = int(backend.kv_lora_rank) + int(backend.qk_rope_head_dim)
    heads_list = []
    try:
        heads_list = _layer_heads(model_runner, head_dim)
    except Exception as exc:  # noqa: BLE001
        logger.warning("prefill JIT guard: layer head scan failed (%s)", exc)
    if not heads_list:
        heads_list = [int(backend.local_num_q_heads), int(backend.num_q_heads)]
    run(prims_ts, heads_list=heads_list, width=width, max_rows=max_rows)
