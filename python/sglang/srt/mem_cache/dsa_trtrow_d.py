"""PD-decode NVFP4 MLA KV in TensorRT-LLM's row (SGLANG_DSA_D_NVFP4_TRTROW=1).

The gate, the unsupported-mode check, and the dedup-gather buffers shared by every
DSA backend of the process (target verify, draft extend, draft decode): their graphs
and eager forwards replay in order on one stream, so one set serves them all.
"""

from __future__ import annotations

import importlib
import logging
import os
import threading
import time

import torch

from sglang.srt.environ import envs

MLA_HEAD_DIM = 576
# One compact FP8 row plus its ulist slot.
SCRATCH_ROW_BYTES = MLA_HEAD_DIM + 4

logger = logging.getLogger(__name__)

_graph_buffers: dict = {}
_eager_buffers: dict = {}
# (forward mode, op) pairs seen while a CUDA graph was being captured.
_captured: set = set()
# device -> int64 [4] dedup counters (unique rows, valid picks, union launches, requests),
# one per process, captured into every graph; a host thread logs them.
_stats: dict = {}
# Proof-only union-fraction counters + reader thread; off in scored packs (the thread's CUDA calls race graph capture).
UNION_STATS = os.environ.get("SGLANG_DSA_D_NVFP4_UNION_STATS", "0") == "1"
STATS_PERIOD_S = 60
# One union per shared-indexer group (later layers of the group reuse its ulist / remap; only the gather runs per layer).
UNION_PER_GROUP = os.environ.get("SGLANG_DSA_D_NVFP4_UNION_PER_GROUP", "0") == "1"
# Proof-only: every reused layer also recomputes the union into shadow buffers and counts picks whose physical slot differs.
GROUP_VERIFY = os.environ.get("SGLANG_DSA_D_NVFP4_UNION_PER_GROUP_VERIFY", "0") == "1"
_shadow: dict = {}


def enabled() -> bool:
    return envs.SGLANG_DSA_D_NVFP4_TRTROW.get()


# SGLANG_DSA_D576_INPLACE: one 352-byte nvfp4.fp8rope record per token and layer
# (nvfp4_fp8rope_core.cuh), read in place by FlashInfer PrimTS sparse-MLA decode.
FP8ROPE_RECORD_BYTES = 352
D576_REFUSAL = "SGLANG_DSA_D576_INPLACE supports only"


def d576_enabled() -> bool:
    """SGLANG_DSA_D576_INPLACE on the PD decode role; other roles ignore the switch."""
    if not envs.SGLANG_DSA_D576_INPLACE.get():
        return False
    from sglang.srt.runtime_context import get_disagg

    return get_disagg().disaggregation_mode == "decode"


def d576_unsupported_modes(kv_cache_dtype_str: str) -> list[str]:
    """unsupported_modes plus what the 352-byte record pool cannot serve on D."""
    from sglang.srt.runtime_context import get_disagg

    disagg = get_disagg()
    return [
        option
        for bad, option in (
            (not enabled(), "SGLANG_DSA_D_NVFP4_TRTROW unset"),
            (disagg.enable_pd_role_switch, "--enable-pd-role-switch"),
            (
                disagg.disaggregation_decode_host_receive_threshold < 1,
                "--disaggregation-decode-host-receive-threshold < 1",
            ),
        )
        if bad
    ] + unsupported_modes(kv_cache_dtype_str)


def row_bytes() -> int:
    """Bytes per token and layer of the D MLA pool (target and MTP draft)."""
    if d576_enabled():
        return FP8ROPE_RECORD_BYTES
    from sglang.kernels.ops.attention.dsa.nvfp4_mla_row360_layout import row_stride

    return row_stride()


def refuse_d576(what: str) -> None:
    raise NotImplementedError(
        f"{D576_REFUSAL} PrimTS decode attention on 352-byte nvfp4.fp8rope records "
        f"written by the fused D writer; {what} assumes 368-byte TRT rows"
    )


# Proof-only (SGLANG_DSA_D576_CHECK=N): the first N eager writer / attention calls are checked on live data and logged
# (DSA_D576_CHECK write / read lines); host syncs, never inside CUDA graph capture.
_check_left = {
    "write": int(os.environ.get("SGLANG_DSA_D576_CHECK", "0")),
    "read": int(os.environ.get("SGLANG_DSA_D576_CHECK", "0")),
}
_E2M1 = (
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)


def picks_to_slots(
    picks, req_pool_indices, req_to_token, rows_per_req: int, row_len
) -> torch.Tensor:
    """Request-local top-k picks [R, K] -> pool slots [R, K] (int32, -1 = hole), the dedup gather's valid_pick rule:
    a pick maps only if 0 <= v < its row's KV length and < req_to_token width; rows past the batch map to -1.
    row_len: int32 [R] per row, or [num_reqs] per request (expanded by rows_per_req)."""
    rows = picks.shape[0]
    if rows == 0:
        return picks.to(torch.int32)
    nreq = req_pool_indices.shape[0]
    row_ids = torch.arange(rows, device=picks.device)
    req_of_row = torch.div(row_ids, rows_per_req, rounding_mode="floor")
    has_req = req_of_row < nreq
    req = (
        req_pool_indices[req_of_row.clamp(max=max(nreq - 1, 0))].long()
        if nreq
        else torch.zeros_like(row_ids)
    )
    lens = (
        row_len
        if row_len.shape[0] == rows
        else row_len[req_of_row.clamp(max=max(row_len.shape[0] - 1, 0))]
    )
    p = picks.long()
    valid = (
        (p >= 0)
        & (p < lens[:, None].long())
        & (p < req_to_token.shape[1])
        & has_req[:, None]
    )
    slot = req_to_token[req[:, None], torch.where(valid, p, 0)]
    return torch.where(valid, slot, -1).to(torch.int32)


import triton
import triton.language as tl


@triton.jit
def _picks_to_slots_kernel(
    picks_ptr,
    picks_stride,
    out_ptr,
    out_stride,
    rpi_ptr,
    nreq,
    r2t_ptr,
    r2t_stride,
    width,
    len_ptr,
    len_per_row: tl.constexpr,
    rows_per_req,
    K,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    q = row // rows_per_req
    has_req = q < nreq
    qc = tl.minimum(q, nreq - 1)
    req = tl.load(rpi_ptr + qc, mask=has_req, other=0).to(tl.int64)
    if len_per_row:
        L = tl.load(len_ptr + row)
    else:
        L = tl.load(len_ptr + qc, mask=has_req, other=0)
    for k0 in range(0, K, BLOCK):
        offs = k0 + tl.arange(0, BLOCK)
        m = offs < K
        p = tl.load(picks_ptr + row * picks_stride + offs, mask=m, other=-1).to(
            tl.int64
        )
        valid = m & has_req & (p >= 0) & (p < L) & (p < width)
        slot = tl.load(
            r2t_ptr + req * r2t_stride + tl.where(valid, p, 0), mask=valid, other=-1
        )
        tl.store(
            out_ptr + row * out_stride + offs,
            tl.where(valid, slot, -1).to(tl.int32),
            mask=m,
        )


def picks_to_slots_fused(
    picks, req_pool_indices, req_to_token, rows_per_req: int, row_len
) -> torch.Tensor:
    """One-launch picks_to_slots (same rule); row_len per row or per request."""
    rows, k = picks.shape
    out = torch.empty((rows, k), dtype=torch.int32, device=picks.device)
    if rows == 0:
        return out
    nreq = req_pool_indices.shape[0]
    if nreq == 0:
        return out.fill_(-1)
    _picks_to_slots_kernel[(rows,)](
        picks,
        picks.stride(0),
        out,
        out.stride(0),
        req_pool_indices,
        nreq,
        req_to_token,
        req_to_token.stride(0),
        req_to_token.shape[1],
        row_len,
        row_len.shape[0] == rows,
        rows_per_req,
        k,
        BLOCK=1024,
    )
    return out


_xfer_left = [int(os.environ.get("SGLANG_DSA_D576_XFER_CHECK", "0"))]


def page_hash(pages_u8: torch.Tensor) -> list:
    """[n, page_bytes] uint8 (page_bytes % 8 == 0) -> n position-weighted int64 word sums (same on P staging and D pool)."""
    w = pages_u8.contiguous().view(torch.int64)
    return (
        (w * torch.arange(1, w.shape[1] + 1, device=w.device, dtype=torch.int64))
        .sum(1)
        .tolist()
    )


def record_stats(rec: torch.Tensor) -> str:
    """Per-token stats of [T, 352] records: NoPE RMS p50/p99, RoPE RMS p50, all-zero-row fraction."""
    if rec.shape[0] == 0:
        return "tokens=0"
    dq = _dequant_records(rec)
    nr, rr = dq[:, :512].pow(2).mean(1).sqrt(), dq[:, 512:].pow(2).mean(1).sqrt()
    q = torch.tensor([0.5, 0.99], device=rec.device)
    n50, n99 = torch.quantile(nr, q).tolist()
    return (
        f"tokens={rec.shape[0]} nope_rms_p50={n50:.4g} nope_rms_p99={n99:.4g} rope_rms_p50={rr.median().item():.4g} "
        f"zero_rows={(rec == 0).all(1).float().mean().item():.4f}"
    )


def check_transferred(pool, req_to_token_pool, req, room) -> None:
    """Proof-only (SGLANG_DSA_D576_XFER_CHECK=N rooms): at commit, the transferred prefix in D's record pool, per layer:
    page hashes keyed by D page id (to match P's DSA_D576_XFER P lines) and dequantized stats."""
    if _xfer_left[0] <= 0 or torch.cuda.is_current_stream_capturing():
        return
    _xfer_left[0] -= 1
    n = len(req.origin_input_ids)
    slots = req_to_token_pool.req_to_token[req.kv.req_pool_idx, :n].long()
    page = pool.page_size
    pages = slots[::page] // page
    for layer_id in range(pool.start_layer, pool.start_layer + pool.layer_num):
        rows, _ = pool.get_nvfp4_mla_buffers(layer_id)
        rows = rows.view(rows.shape[0], -1)
        ph = page_hash(rows.view(-1, page * rows.shape[1])[pages])
        logger.info(
            "DSA_D576_XFER D room=%s layer=%d prefix=%d %s pages=%s",
            room,
            layer_id,
            n,
            record_stats(rows[slots]),
            ",".join(f"{p}:{h}" for p, h in zip(pages.tolist(), ph)),
        )


def check_active(side: str) -> bool:
    return _check_left[side] > 0 and not torch.cuda.is_current_stream_capturing()


def _dequant_records(rec: torch.Tensor) -> torch.Tensor:
    """uint8 [N, 352] nvfp4.fp8rope records -> float [N, 576] (NoPE E2M1 x E4M3 block scale, RoPE E4M3)."""
    n = rec.shape[0]
    lut = torch.tensor(_E2M1, device=rec.device)
    codes = torch.stack([rec[:, :256] & 15, rec[:, :256] >> 4], -1).view(n, 512).long()
    b = torch.arange(32, device=rec.device)
    sc = (
        rec[:, 320 + 8 * (b % 4) + b // 4]
        .contiguous()
        .view(torch.float8_e4m3fn)
        .float()
    )
    nope = (lut[codes].view(n, 32, 16) * sc[..., None]).view(n, 512)
    return torch.cat(
        [nope, rec[:, 256:320].contiguous().view(torch.float8_e4m3fn).float()], 1
    )


def _q(x: torch.Tensor, qs=(0.01, 0.5, 0.99)) -> str:
    x = x.flatten().float()
    if x.numel() > 1_000_000:
        x = x[torch.randperm(x.numel(), device=x.device)[:1_000_000]]
    return "/".join(
        f"{v:.3g}"
        for v in torch.quantile(x, torch.tensor(qs, device=x.device)).tolist()
    )


def check_write(kv_rows, loc, k_nope, k_pe_rot, layer_id, mode) -> None:
    """Real-data record error: dequant of what K2 wrote vs the BF16 NoPE / rotated RoPE it was given."""
    _check_left["write"] -= 1
    rows = kv_rows.view(kv_rows.shape[0], -1)
    keep = loc != 0
    loc, kn, kp = (
        loc[keep],
        k_nope.reshape(k_nope.shape[0], -1)[keep, :512].float(),
        k_pe_rot[keep].float(),
    )
    if loc.numel() == 0:
        return
    rec = rows[loc.long()]
    dq = _dequant_records(rec)
    b = torch.arange(32, device=rec.device)
    sc = (
        rec[:, 320 + 8 * (b % 4) + b // 4]
        .contiguous()
        .view(torch.float8_e4m3fn)
        .float()
    )
    amax = kn.view(-1, 32, 16).abs().amax(-1)
    rel = lambda a, r: ((a - r).norm() / r.norm().clamp(min=1e-30)).item()
    logger.info(
        "DSA_D576_CHECK write layer=%s mode=%s tokens=%d nope_rel=%.4f rope_rel=%.4f scale_zero_frac=%.4f "
        "scale_subnormal_frac=%.4f block_amax_p1/p50/p99=%s kpe_abs_p1/p50/p99=%s",
        layer_id,
        mode,
        loc.numel(),
        rel(dq[:, :512], kn),
        rel(dq[:, 512:], kp),
        (sc == 0).float().mean().item(),
        ((sc > 0) & (sc < 2.0**-6)).float().mean().item(),
        _q(amax),
        _q(kp.abs()),
    )


# (q_nope_out BF16 [T,H,512], q_pe BF16 pre-RoPE [T,H,64], positions, cos_sin_cache) stashed by the writer while checking.
_qref: dict = {}


def stash_q(q_nope, q_pe, positions, cos_sin_cache) -> None:
    _qref["q"] = (q_nope.detach(), q_pe.detach(), positions.detach(), cos_sin_cache)


def _q_from_bf16(r):
    """BF16 q of the first r rows: [q_nope_out | GPT-J RoPE(q_pe)] in FP32, independent of the writer's FP8 q_out."""
    q_nope, q_pe, pos, cs = _qref.pop("q")
    c, s = (
        cs[pos[:r].long(), :32].float()[:, None],
        cs[pos[:r].long(), 32:].float()[:, None],
    )
    x0, x1 = q_pe[:r, :, 0::2].float(), q_pe[:r, :, 1::2].float()
    rot = torch.stack([x0 * c - x1 * s, x0 * s + x1 * c], -1).flatten(-2)
    return torch.cat([q_nope[:r].float(), rot], -1)


def check_read(
    q_all,
    records,
    page_table,
    lengths,
    softmax_scale,
    out,
    layer_id,
    mode,
    max_rows: int = 16,
) -> None:
    """PrimTS output vs a torch gather + dequant reference on the live call-site inputs (q = the FP8 q PrimTS got, and,
    when the writer stashed it, the BF16 q before RoPE / quantization)."""
    _check_left["read"] -= 1
    r = min(q_all.shape[0], max_rows)
    idx = page_table[:r].long()
    live = (idx >= 0) & (
        torch.arange(idx.shape[1], device=idx.device)[None] < lengths[:r, None].long()
    )
    k = _dequant_records(
        records.view(-1, FP8ROPE_RECORD_BYTES)[idx.clamp(min=0).flatten()]
    ).view(r, idx.shape[1], 576)
    s = torch.einsum("rhd,rkd->rhk", q_all[:r].float(), k) * float(softmax_scale)
    s = s.masked_fill(~live[:, None, :], float("-inf"))
    ref = torch.einsum("rhk,rkd->rhd", torch.nan_to_num(s.softmax(-1)), k[..., :512])
    o = out[:r].reshape(r, -1, 512)[:, : ref.shape[1]].float()
    cos = torch.nn.functional.cosine_similarity(o.flatten(2), ref.flatten(2), dim=-1)
    if "q" in _qref:
        qb = _q_from_bf16(r)
        sb = (
            torch.einsum("rhd,rkd->rhk", qb[:, : q_all.shape[1]], k)
            * float(softmax_scale)
        ).masked_fill(~live[:, None, :], float("-inf"))
        refb = torch.einsum(
            "rhk,rkd->rhd", torch.nan_to_num(sb.softmax(-1)), k[..., :512]
        )
        cb = torch.nn.functional.cosine_similarity(
            o.flatten(2), refb.flatten(2), dim=-1
        )
        logger.info(
            "DSA_D576_CHECK readq layer=%s mode=%s rows=%d rel_vs_bf16q=%.4f cos_min_vs_bf16q=%.4f q8_vs_bf16q_rel=%.4f",
            layer_id,
            mode,
            r,
            ((o - refb).norm() / refb.norm().clamp(min=1e-30)).item(),
            cb.min().item(),
            ((q_all[:r].float() - qb[:, : q_all.shape[1]]).norm() / qb.norm()).item(),
        )
    logger.info(
        "DSA_D576_CHECK read layer=%s mode=%s rows=%d live_per_row_min/max=%d/%d rel=%.4f cos_min=%.4f "
        "out_abs_max=%.3g ref_abs_max=%.3g",
        layer_id,
        mode,
        r,
        int(live.sum(1).min()),
        int(live.sum(1).max()),
        ((o - ref).norm() / ref.norm().clamp(min=1e-30)).item(),
        cos.min().item(),
        o.abs().max().item(),
        ref.abs().max().item(),
    )


# PrimTS plans for SGLANG_DSA_D576_INPLACE, shared by every DSA backend of the process
# (their forwards run in order on one stream): (device, rows, heads, topk) -> (wrapper, lengths).
_primts_plans: dict = {}
_primts_workspace: dict = {}


def _primts_mla_decode():
    """PrimTS mla_decode, from SGLANG_DSA_D576_PRIMTS_MODULE."""
    return importlib.import_module(envs.SGLANG_DSA_D576_PRIMTS_MODULE.get())


def primts_plan(device, rows: int, heads: int, topk: int, qk_rope_head_dim: int):
    """Cached PrimTS wrapper and constant lengths for one shape; planned eagerly
    (CUDA graph warmup runs each captured shape before capture)."""
    key = (device, rows, heads, topk)
    plan = _primts_plans.get(key)
    if plan is not None:
        return plan
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"SGLANG_DSA_D576_INPLACE: PrimTS shape {key[1:]} was not planned "
            "before CUDA graph capture"
        )
    mla_decode = _primts_mla_decode()
    kw = dict(
        max_topk=topk,
        max_q_len=1,
        q_dtype=torch.float8_e4m3fn,
        qk_rope_head_dim=qk_rope_head_dim,
        kv_cache_format="nvfp4.fp8rope",
        return_lse=False,
        assume_valid_prefix=False,
    )
    need = int(mla_decode._resolve_sparse_mla_plan(device, rows, heads, **kw)[4])
    # Plans keep their own buffer reference, so growing never moves a planned one.
    workspace = _primts_workspace.get(device)
    if workspace is None or workspace.numel() < need:
        workspace = _primts_workspace[device] = torch.empty(
            need, dtype=torch.uint8, device=device
        )
    wrapper = mla_decode.BatchSparseMLADecodePagedTSWrapper(workspace_buffer=workspace)
    wrapper.plan(device, rows, heads, **kw)
    # Every row reads all topk entries; -1 holes are masked by the kernel.
    lengths = torch.full((rows,), topk, dtype=torch.int32, device=device)
    if not _primts_plans:
        import flashinfer

        logger.info(
            f"DSA_D576_INPLACE primts plan rows={rows} heads={heads} topk={topk} "
            f"flashinfer={flashinfer.__version__} primts={mla_decode.__file__}"
        )
    plan = _primts_plans[key] = (wrapper, lengths)
    return plan


def unsupported_modes(kv_cache_dtype_str: str) -> list[str]:
    """Modes the TRT-row decode pool does not handle; empty when the setup is supported."""
    from sglang.srt.runtime_context import (
        get_disagg,
        get_exec,
        get_memory,
        get_parallel,
    )

    exec_config = get_exec()
    memory = get_memory()
    parallel = get_parallel()
    return [
        option
        for bad, option in (
            (
                get_disagg().disaggregation_mode != "decode",
                "a role other than PD decode",
            ),
            (
                exec_config.kernel.dsa_decode_backend != "trtllm",
                "--dsa-decode-backend != trtllm",
            ),
            (
                kv_cache_dtype_str not in ("fp8_e4m3", "fp8_e4m3fn"),
                "--kv-cache-dtype != fp8_e4m3",
            ),
            (exec_config.kernel.enable_fp4_indexer, "--enable-fp4-indexer"),
            (memory.enable_hisparse, "--enable-hisparse"),
            (memory.enable_hierarchical_cache, "--enable-hierarchical-cache"),
            (memory.enable_unified_memory, "--enable-unified-memory"),
            (
                memory.enable_unified_cache_external_linker,
                "--enable-unified-cache-external-linker",
            ),
            (parallel.attn_dcp_size > 1, "--dcp-size > 1"),
            (parallel.attn_cp_size > 1, "--attn-cp-size > 1"),
            (parallel.enable_dsa_cache_layer_split, "--enable-dsa-cache-layer-split"),
            (parallel.enable_kv_cache_sharding, "--enable-kv-cache-sharding"),
            (
                exec_config.overlap.enable_two_batch_overlap,
                "--enable-two-batch-overlap",
            ),
        )
        if bad
    ]


def scratch_rows(query_rows: int, topk: int, page_size: int) -> int:
    # Every pick may be unique; attention reads the scratch in whole pages.
    return -(-query_rows * topk // page_size) * page_size


def buffer_bytes(query_rows: int, topk: int, page_size: int) -> int:
    """FP8 scratch + ulist, the remap block table, and the two parity counters."""
    return (
        scratch_rows(query_rows, topk, page_size) * SCRATCH_ROW_BYTES
        + query_rows * topk * 4
        + 2 * 4
    )


def graph_query_rows() -> int:
    """Largest number of attention query rows one captured forward carries."""
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.runtime_context import (
        get_exec,
        get_schedule,
        max_speculative_num_draft_tokens,
    )

    decode_config = get_exec().graph.cuda_graph_config.decode
    if decode_config.backend == Backend.DISABLED:
        return 0
    max_bs = max(list(decode_config.bs or ()), default=int(decode_config.max_bs or 0))
    max_running_requests = get_schedule().max_running_requests
    if max_running_requests is not None:
        max_bs = min(max_bs, int(max_running_requests))
    return max_bs * max(int(max_speculative_num_draft_tokens() or 0), 1)


def graph_reservation_gb(topk: int, page_size: int) -> float:
    rows = graph_query_rows()
    # The D576 path reads the records in place: no gather scratch.
    if not enabled() or d576_enabled() or rows <= 0:
        return 0.0
    return buffer_bytes(rows, topk, page_size) / (1 << 30)


def _alloc(device, query_rows: int, topk: int, page_size: int):
    rows = scratch_rows(query_rows, topk, page_size)
    return (
        torch.empty((rows, MLA_HEAD_DIM), dtype=torch.float8_e4m3fn, device=device),
        torch.empty(rows, dtype=torch.int32, device=device),
        torch.empty((query_rows, topk), dtype=torch.int32, device=device),
        torch.zeros(2, dtype=torch.int32, device=device),
    )


def stats(device) -> torch.Tensor | None:
    if not UNION_STATS:
        return None
    current = _stats.get(device)
    if current is None:
        current = _stats[device] = torch.zeros(4, dtype=torch.int64, device=device)
        threading.Thread(
            target=_log_union_stats,
            args=(current,),
            name="d-nvfp4-union-f",
            daemon=True,
        ).start()
    return current


def _log_union_stats(device_stats: torch.Tensor) -> None:
    """Every STATS_PERIOD_S: read the counters on a private stream (never the compute
    stream) and log the union fraction f = unique rows / valid picks of that window."""
    torch.cuda.set_device(device_stats.device)
    side = torch.cuda.Stream(device=device_stats.device)
    event = torch.cuda.Event()
    host = torch.zeros(4, dtype=torch.int64, pin_memory=True)
    previous = [0, 0, 0, 0]
    while True:
        time.sleep(STATS_PERIOD_S)
        with torch.cuda.stream(side):
            host.copy_(device_stats, non_blocking=True)
            event.record(side)
        try:
            event.synchronize()
        except (
            Exception
        ):  # a capture on another thread rejected the read: skip this window
            continue
        current = host.tolist()
        delta = [c - p for c, p in zip(current, previous)]
        previous = current
        if delta[1] == 0:
            continue
        logger.info(
            "D_NVFP4_UNION_F window_s=%d f=%.4f unique=%d valid=%d launches=%d reqs=%d cum_f=%.4f",
            STATS_PERIOD_S,
            delta[0] / delta[1],
            *delta,
            current[0] / current[1],
        )


def shadow(device, query_rows: int, topk: int, page_size: int):
    """GROUP_VERIFY: (ulist, remap, counters) for the shadow union + int64 [3] (layers checked, picks checked, bad picks)."""
    current = _shadow.get(device)
    if current is None or current[1].shape[0] < query_rows:
        assert not torch.cuda.is_current_stream_capturing(), (
            "verify shadow buffers must exist before graph capture"
        )
        _, ulist, remap, counters = _alloc(device, query_rows, topk, page_size)
        if current is None:
            vstats = torch.zeros(3, dtype=torch.int64, device=device)
            threading.Thread(
                target=_log_group_verify,
                args=(vstats,),
                name="d-nvfp4-group-verify",
                daemon=True,
            ).start()
        else:
            vstats = current[3]
        current = _shadow[device] = (ulist, remap, counters, vstats)
    return current[0], current[1][:query_rows], current[2], current[3]


def _log_group_verify(device_stats: torch.Tensor) -> None:
    torch.cuda.set_device(device_stats.device)
    side = torch.cuda.Stream(device=device_stats.device)
    event = torch.cuda.Event()
    host = torch.zeros(3, dtype=torch.int64, pin_memory=True)
    while True:
        time.sleep(STATS_PERIOD_S)
        with torch.cuda.stream(side):
            host.copy_(device_stats, non_blocking=True)
            event.record(side)
        try:
            event.synchronize()
        except Exception:
            continue
        layers, picks, bad = host.tolist()
        (logger.error if bad else logger.info)(
            "D_NVFP4_UNION_GROUP_VERIFY layers=%d picks=%d bad=%d", layers, picks, bad
        )


def reserve_graph_buffers(device, query_rows: int, topk: int, page_size: int) -> None:
    stats(device)
    if GROUP_VERIFY:
        shadow(device, query_rows, topk, page_size)
    current = _graph_buffers.get(device)
    if current is None:
        bufs = _graph_buffers[device] = _alloc(device, query_rows, topk, page_size)
        logger.info(
            "D_NVFP4_GRAPH_BUFFERS bytes=%d scratch_rows=%d max_query_rows=%d topk=%d",
            sum(t.numel() * t.element_size() for t in bufs),
            bufs[0].shape[0],
            query_rows,
            topk,
        )
    elif current[2].shape[0] < query_rows:
        # Graphs captured earlier keep pointers into the current buffers.
        raise RuntimeError(
            "TRT-row gather graph buffers cannot grow after the first backend "
            f"reserved them ({current[2].shape[0]} < {query_rows} query rows)"
        )


def note_capture(forward_mode, op: str) -> None:
    """Boot proof: every graph-captured forward mode runs the TRT-row writer before the dedup."""
    if not torch.cuda.is_current_stream_capturing():
        return
    mode = forward_mode.name.lower()
    if op == "dedup":
        assert (mode, "writer") in _captured, (
            f"CUDA graph capture of {mode} reached the TRT-row dedup without the writer"
        )
        if (mode, "dedup") not in _captured:
            logger.info("D_NVFP4_GRAPH_CAPTURED mode=%s writer=1 dedup=1", mode)
    _captured.add((mode, op))


def buffers(device, query_rows: int, topk: int, page_size: int):
    """(scratch [rows, 576] fp8, ulist [rows], remap [query_rows, topk], counters [2], stats [4])."""
    bufs = _graph_buffers.get(device)
    if bufs is None or bufs[2].shape[0] < query_rows:
        assert not torch.cuda.is_current_stream_capturing()
        bufs = _eager_buffers.get(device)
        if bufs is None or bufs[2].shape[0] < query_rows:
            bufs = _eager_buffers[device] = _alloc(device, query_rows, topk, page_size)
    return bufs[0], bufs[1], bufs[2][:query_rows], bufs[3], stats(device)
