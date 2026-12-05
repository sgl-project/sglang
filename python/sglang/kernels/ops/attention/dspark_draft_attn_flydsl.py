# SPDX-License-Identifier: Apache-2.0
# Host side adapted from vLLM's vllm/models/kimi_k3/amd/ops/flydsl_swa_gqa.py
# (vllm-project/vllm @ 020490af6; Copyright contributors to the vLLM project).
"""FlyDSL sliding-window GQA verify attention for GQA DSpark drafts (ROCm gfx950).

``verify_gqa_draft_fwd_flydsl`` has the signature of the Triton backend's
``verify_mla_draft_fwd`` hook: it returns False for any call outside its slice
(the backend then runs its other verify kernels) and True once ``o_extend`` is
written. Slice: head_dim 64, GQA group 6, causal, a sliding window, 1-16 query
rows per request at a fixed width, BF16 q / draft K/V, a bf16 or fp8 e4m3 cache
with unit scales, BF16 dots. A split kernel (FlyDSL) writes fp32 partials and a
Triton kernel combines them.

CUDA graphs: the grid depends only on (requests, rows); no host value is read
back; a config not compiled before capture is refused in it. The partials are one
buffer pair per (device, stream), shared by every draft layer on that stream:
reserved outside capture for min(``max_bs``, 256) requests (a larger batch is
refused), so a capture uses the pair its eager warmup reserved on the capture
stream, and replays and eager calls on other streams never share it. A pair a
graph was captured on is never freed (about 0.8 MB a request at 7 rows and 2 KV
heads).
"""

from __future__ import annotations

import functools
import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

HEAD_DIM = 64
QUERY_GROUP = 6
MAX_ROWS = 16
LOG2E = 1.4426950408889634
# From vLLM's tuning on MI355X: 3-5 rows a request take 8 key tiles a workgroup
# from this many requests on; 1-2 and 6-8 rows stay faster with 4.
TPC8_MIN_REQS = 5
_INT32_MAX = 2**31 - 1
# Cap on the partials reservation (about 0.8 MB a request at 7 rows); larger
# batches fall back.
MAX_RESERVED_REQS = 256
_FP8 = torch.float8_e4m3fn


@functools.cache
def flydsl_import_error() -> str | None:
    """None when FlyDSL and the device module import, else the error text."""
    try:
        import flydsl.compiler  # noqa: F401
        import flydsl.expr  # noqa: F401

        from sglang.kernels.ops.attention import (  # noqa: F401
            dspark_draft_attn_flydsl_gfx950,
        )
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"
    return None


def _config(max_rows: int, num_reqs: int) -> tuple[int, int]:
    """(query tiles, key tiles per workgroup)."""
    nt = (max_rows * QUERY_GROUP + 15) // 16
    if nt > 3:
        tpc = 2
    elif nt == 2 and num_reqs >= TPC8_MIN_REQS:
        tpc = 8
    else:
        tpc = 4
    return nt, tpc


def _num_splits(window: int, max_rows: int, tiles_per_cta: int) -> int:
    max_tiles = (window - 1 + max_rows + 15) // 16 + 1
    return (max_tiles + tiles_per_cta - 1) // tiles_per_cta


def _partial_numel(num_reqs, num_kv_heads, window, max_rows) -> tuple[int, int]:
    nt, tpc = _config(max_rows, num_reqs)
    ctas = num_reqs * num_kv_heads * _num_splits(window, max_rows, tpc)
    return ctas * nt * 16 * HEAD_DIM, ctas * 2 * nt * 16


@functools.cache
def _launcher(num_kv_heads, n_qtiles, tiles_per_cta, window, kv_fp8, i64_flags):
    from sglang.kernels.ops.attention.dspark_draft_attn_flydsl_gfx950 import (
        build_dspark_draft_attn_module,
    )

    qo_i64, kvp_i64, kvi_i64 = i64_flags
    return build_dspark_draft_attn_module(
        qg=QUERY_GROUP,
        num_kv_heads=num_kv_heads,
        n_qtiles=n_qtiles,
        tiles_per_cta=tiles_per_cta,
        window=window,
        kv_fp8=kv_fp8,
        qo_i64=qo_i64,
        kv_indptr_i64=kvp_i64,
        kv_indices_i64=kvi_i64,
    )


# Compiled launchers by config key; only these may run inside a graph capture.
_COMPILED: dict[tuple, object] = {}


def _run_compiled(key: tuple, *args) -> None:
    """First call compiles and runs (``flyc.compile`` runs once); later calls reuse it."""
    compiled = _COMPILED.get(key)
    if compiled is not None:
        compiled(*args)
        return
    import flydsl.compiler as flyc

    compiled = flyc.compile(_launcher(*key), *args)
    # Only a returned launcher may run in a capture; without one the next call compiles.
    if compiled is not None:
        _COMPILED[key] = compiled


# One partials buffer pair per (device, stream) shared by every draft layer.
_PARTIALS: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}
# Workspaces whose current pair a CUDA graph was captured on.
_PARTIALS_CAPTURED: set[tuple] = set()
# Pairs replaced by larger ones after a graph was captured on them: kept for the
# process, since that graph writes them on every replay.
_RETIRED_PARTIALS: list[tuple[torch.Tensor, torch.Tensor]] = []


def _workspace(device: torch.device) -> tuple:
    """The partials' key: the device and its current stream."""
    if device.type != "cuda":
        return (device, 0)
    return (device, torch.cuda.current_stream(device).cuda_stream)


def _reserved_requests(bs: int, max_bs: int | None) -> int:
    """Requests the partials are sized for: the request pool (this batch without
    one), capped; a larger batch falls back instead of growing the buffer."""
    return min(max_bs or bs, MAX_RESERVED_REQS)


def _reserve_partials(ws, *, cap_bs, num_kv_heads, window, max_rows):
    need = [
        _partial_numel(n, num_kv_heads, window, max_rows)
        for n in {cap_bs, min(cap_bs, TPC8_MIN_REQS - 1)}
    ]
    po_n = max(p for p, _ in need)
    pml_n = max(m for _, m in need)
    cur = _PARTIALS.get(ws)
    if cur is not None and cur[0].numel() >= po_n and cur[1].numel() >= pml_n:
        return
    if cur is not None:
        # More rows per request than before: grow, keeping the old pair alive if a
        # captured graph holds its pointers.
        if ws in _PARTIALS_CAPTURED:
            _RETIRED_PARTIALS.append(cur)
            _PARTIALS_CAPTURED.discard(ws)
        po_n, pml_n = max(po_n, cur[0].numel()), max(pml_n, cur[1].numel())
    _PARTIALS[ws] = (
        torch.empty(po_n, dtype=torch.float32, device=ws[0]),
        torch.empty(pml_n, dtype=torch.float32, device=ws[0]),
    )


def _vec16_ok(t: torch.Tensor) -> bool:
    """The kernel loads q / K / V rows as 16-byte vectors from element offsets
    halved (bf16) or byte offsets quartered (cache): the base and the token and
    head strides must be 16-byte multiples."""
    es = t.element_size()
    return t.data_ptr() % 16 == 0 and all(st * es % 16 == 0 for st in t.stride()[:2])


def _byte_span_ok(t: torch.Tensor) -> bool:
    span = sum((s - 1) * st for s, st in zip(t.shape, t.stride())) + 1
    return span * t.element_size() <= _INT32_MAX


def can_handle_dspark_draft_attn_flydsl(
    q_extend: torch.Tensor,
    k_extend: torch.Tensor,
    v_extend: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    custom_mask,
    is_causal: bool,
    max_len_extend,
    k_scale,
    v_scale,
    *,
    logit_cap: float = 0.0,
    sliding_window_size: int = -1,
    sinks=None,
    xai_temperature_len: int = -1,
    bf16_dot: bool = False,
) -> str | None:
    """Why this call is outside the kernel's slice (None: it is inside). No host syncs."""
    if custom_mask is not None or sinks is not None or not is_causal:
        return "custom mask, sinks or non-causal"
    if (logit_cap and logit_cap > 0) or (xai_temperature_len or -1) > 0:
        return "logit cap or xai temperature"
    if not bf16_dot:
        return "not a BF16-dot draft"
    if sliding_window_size is None or sliding_window_size <= 0:
        return "no sliding window"
    if not isinstance(k_scale, (int, float)) or not isinstance(v_scale, (int, float)):
        return "tensor k/v scales"
    if float(k_scale) != 1.0 or float(v_scale) != 1.0:
        return "non-unit k/v scales"
    for t in (q_extend, k_extend, v_extend, k_buffer, v_buffer):
        if t.dim() != 3 or t.shape[2] != HEAD_DIM or t.stride(2) != 1:
            return "a q/k/v tensor is not [*, heads, 64] with unit last stride"
        if not _vec16_ok(t):
            return "a q/k/v base or token/head stride is not 16-byte aligned"
        if not _byte_span_ok(t):
            return "a q/k/v tensor spans 2 GiB or more"
    h_q, h_kv = q_extend.shape[1], k_extend.shape[1]
    if h_q != h_kv * QUERY_GROUP or v_extend.shape[1] != h_kv:
        return f"q heads are not {QUERY_GROUP} per kv head"
    if k_buffer.shape[1] != h_kv or v_buffer.shape[1] != h_kv:
        return "cache kv heads differ"
    if not all(t.dtype == torch.bfloat16 for t in (q_extend, k_extend, v_extend)):
        return "q / draft k / v not bf16"
    if k_buffer.dtype != v_buffer.dtype or k_buffer.dtype not in (torch.bfloat16, _FP8):
        return "cache dtype is neither bf16 nor fp8 e4m3fn"
    for t in (qo_indptr, kv_indptr, kv_indices):
        if (
            t.dtype not in (torch.int32, torch.int64)
            or t.dim() != 1
            or t.stride(0) != 1
        ):
            return "indptr / indices not contiguous int32/int64"
    if kv_indices.numel() == 0:
        return "empty kv rail"
    bs = qo_indptr.shape[0] - 1
    try:
        rows = int(max_len_extend)
    except (TypeError, ValueError):
        return "max_len_extend is not a host int"
    if bs < 1 or not 1 <= rows <= MAX_ROWS or q_extend.shape[0] != bs * rows:
        return f"not a fixed-width block of 1-{MAX_ROWS} rows per request"
    return None


@triton.jit
def _dspark_draft_attn_combine(
    out_ptr,
    po_ptr,
    pml_ptr,
    qo_ptr,
    kvp_ptr,
    stride_ot,
    stride_oh,
    n_split,
    max_rows,
    QG: tl.constexpr,
    NP: tl.constexpr,
    KVH: tl.constexpr,
    D: tl.constexpr,
    TPC: tl.constexpr,
    W: tl.constexpr,
    S_PAD: tl.constexpr,
):
    # One program per (request row, q head): all of its splits in one load.
    pid = tl.program_id(0)
    r = pid // max_rows
    row = pid - r * max_rows
    h = tl.program_id(1)
    q_start = tl.load(qo_ptr + r).to(tl.int32)
    q_len = tl.load(qo_ptr + r + 1).to(tl.int32) - q_start
    if row >= q_len:
        return
    rail = (tl.load(kvp_ptr + r + 1) - tl.load(kvp_ptr + r)).to(tl.int32)
    seq_len = rail + q_len
    t_lo = tl.maximum(rail - (W - 1), 0) // 16
    t_hi = (seq_len - 1) // 16
    n_act = tl.maximum((t_hi - t_lo + TPC) // TPC, 0)

    kvh = h // QG
    n = row * QG + (h - kvh * QG)
    cta0 = (r * KVH + kvh) * n_split
    s = tl.arange(0, S_PAD)
    smask = s < n_act
    m_off = (cta0 + s) * 2 * NP + n
    m = tl.load(pml_ptr + m_off, mask=smask, other=float("-inf"))
    m_max = tl.max(m, axis=0)
    m_max = tl.where(m_max > float("-inf"), m_max, 0.0)
    w = tl.exp2(m - m_max)
    l_sum = tl.sum(tl.load(pml_ptr + m_off + NP, mask=smask, other=0.0) * w, axis=0)
    d = tl.arange(0, D)
    o = tl.load(
        po_ptr + ((cta0 + s) * NP + n)[:, None] * D + d[None, :],
        mask=smask[:, None],
        other=0.0,
    )
    acc = tl.sum(o * w[:, None], axis=0)
    scale = tl.where(l_sum > 0.0, 1.0 / l_sum, 0.0)
    tl.store(
        out_ptr + (q_start + row) * stride_ot + h * stride_oh + d,
        (acc * scale).to(out_ptr.dtype.element_ty),
    )


def _launch(
    *,
    q,
    k_extend,
    v_extend,
    o,
    k_buffer,
    v_buffer,
    qo_indptr,
    kv_indptr,
    kv_indices,
    rows,
    window,
    sm_scale,
    key,
    po,
    pml,
) -> None:
    bs = qo_indptr.shape[0] - 1
    num_kv_heads, nt, tpc = key[0], key[1], key[2]
    n_split = _num_splits(window, rows, tpc)
    kv_fp8 = k_buffer.dtype == _FP8
    kb = k_buffer.view(torch.uint8) if kv_fp8 else k_buffer
    vb = v_buffer.view(torch.uint8) if kv_fp8 else v_buffer
    es = k_buffer.element_size()
    _run_compiled(
        key,
        q,
        k_extend,
        v_extend,
        kb,
        vb,
        qo_indptr,
        kv_indptr,
        kv_indices,
        po,
        pml,
        q.stride(0),
        q.stride(1),
        k_extend.stride(0),
        k_extend.stride(1),
        v_extend.stride(0),
        v_extend.stride(1),
        k_buffer.stride(0) * es,
        k_buffer.stride(1) * es,
        v_buffer.stride(0) * es,
        v_buffer.stride(1) * es,
        kv_indices.numel() - 1,
        float(sm_scale) * LOG2E,
        n_split,
        bs,
        torch.cuda.current_stream(q.device),
    )
    _dspark_draft_attn_combine[(bs * rows, num_kv_heads * QUERY_GROUP)](
        o,
        po,
        pml,
        qo_indptr,
        kv_indptr,
        o.stride(0),
        o.stride(1),
        n_split,
        rows,
        QG=QUERY_GROUP,
        NP=nt * 16,
        KVH=num_kv_heads,
        D=HEAD_DIM,
        TPC=tpc,
        W=window,
        S_PAD=triton.next_power_of_2(n_split),
        num_warps=2,
    )


def verify_gqa_draft_fwd_flydsl(
    q_extend: torch.Tensor,
    k_extend: torch.Tensor,
    v_extend: torch.Tensor,
    o_extend: torch.Tensor,
    k_buffer: torch.Tensor,
    v_buffer: torch.Tensor,
    qo_indptr: torch.Tensor,
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    custom_mask: torch.Tensor | None,
    is_causal: bool,
    mask_indptr: torch.Tensor | None,
    max_len_extend: int,
    k_scale: float,
    v_scale: float,
    sm_scale: float | None = None,
    logit_cap: float = 0.0,
    skip_prefix_custom_mask: bool = True,
    sliding_window_size: int = -1,
    sinks: torch.Tensor | None = None,
    window_kv_offsets: torch.Tensor | None = None,
    xai_temperature_len: int = -1,
    max_bs: int | None = None,
    bf16_dot: bool = False,
) -> bool:
    """Causal sliding-window GQA verify attention of a DSpark draft block.

    Request r's keys are its window rail ``kv_indices[kv_indptr[r]:kv_indptr[r+1]]``
    (slots of ``k_buffer`` / ``v_buffer`` [slots, Hkv, 64]) followed by its own
    ``k_extend`` / ``v_extend`` rows; row i attends keys with
    ``q_pos - k_pos <= sliding_window_size``. Rail keys are positioned relative
    to the rail's end, so ``window_kv_offsets`` is not needed.
    """
    del mask_indptr, skip_prefix_custom_mask, window_kv_offsets
    reason = can_handle_dspark_draft_attn_flydsl(
        q_extend,
        k_extend,
        v_extend,
        k_buffer,
        v_buffer,
        qo_indptr,
        kv_indptr,
        kv_indices,
        custom_mask,
        is_causal,
        max_len_extend,
        k_scale,
        v_scale,
        logit_cap=logit_cap,
        sliding_window_size=sliding_window_size,
        sinks=sinks,
        xai_temperature_len=xai_temperature_len,
        bf16_dot=bf16_dot,
    )
    if reason is not None:
        _log_refusal(reason)
        return False

    bs = qo_indptr.shape[0] - 1
    rows = int(max_len_extend)
    h_kv = k_extend.shape[1]
    # extend_attention_fwd masks q - k <= sliding_window_size; the kernel's W counts the query itself.
    window = int(sliding_window_size) + 1
    nt, tpc = _config(rows, bs)
    key = (
        h_kv,
        nt,
        tpc,
        window,
        k_buffer.dtype == _FP8,
        (
            qo_indptr.dtype == torch.int64,
            kv_indptr.dtype == torch.int64,
            kv_indices.dtype == torch.int64,
        ),
    )
    po_n, pml_n = _partial_numel(bs, h_kv, window, rows)
    # The kernel and the combine address the partials with 32-bit offsets.
    if po_n * 4 > _INT32_MAX:
        _log_refusal("partials span 2 GiB or more")
        return False
    ws = _workspace(q_extend.device)
    capturing = torch.cuda.is_current_stream_capturing()
    if not capturing:
        _reserve_partials(
            ws,
            cap_bs=_reserved_requests(bs, max_bs),
            num_kv_heads=h_kv,
            window=window,
            max_rows=rows,
        )
    parts = _PARTIALS.get(ws)
    if parts is None or po_n > parts[0].numel() or pml_n > parts[1].numel():
        _log_refusal("batch exceeds the partials reserved on this stream")
        return False
    if capturing:
        if key not in _COMPILED:
            _log_refusal("config not compiled before CUDA-graph capture")
            return False
        _PARTIALS_CAPTURED.add(ws)
    _launch(
        q=q_extend,
        k_extend=k_extend,
        v_extend=v_extend,
        o=o_extend,
        k_buffer=k_buffer,
        v_buffer=v_buffer,
        qo_indptr=qo_indptr,
        kv_indptr=kv_indptr,
        kv_indices=kv_indices,
        rows=rows,
        window=window,
        sm_scale=sm_scale if sm_scale is not None else HEAD_DIM**-0.5,
        key=key,
        po=parts[0],
        pml=parts[1],
    )
    return True


@functools.cache
def _log_refusal(reason: str) -> None:
    """Logs each reason once (reasons are fixed strings)."""
    logger.info("FlyDSL DSpark draft attention fell back to Triton: %s", reason)
