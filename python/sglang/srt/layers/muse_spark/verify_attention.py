"""Prepare and run qualified paged verification attention."""

import logging
import math
from functools import cache
from hashlib import sha256
from pathlib import Path

import torch
import triton
import triton.language as tl

from sglang.kernels.fused_op import get_fused_op_backend
from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import (
    _qk_rms_norm_fwd_kernel,
)
from sglang.kernels.spec import KernelBackend

logger = logging.getLogger(__name__)


@cache
def _load_module():
    from sglang.kernels.jit.utils import load_jit

    src = Path(__file__).parents[3] / "kernels/jit/csrc/muse_spark/paged_verify.cuh"
    digest = sha256(src.read_bytes()).hexdigest()[:16]
    return load_jit(
        "paged_verify",
        digest,
        cuda_files=[str(src)],
        cuda_wrappers=[
            ("main_loop", "sglang::paged_verify::main_loop"),
            ("finish", "sglang::paged_verify::finish"),
            ("initialize", "sglang::paged_verify::initialize"),
        ],
        extra_dependencies=["flashinfer"],
        extra_cuda_cflags=["--use_fast_math", "-DNDEBUG"],
    )


@cache
def _initialize(device):
    with torch.cuda.device(device):
        kernel = _load_module()
        kernel.initialize()
    return kernel


def module():
    return _initialize(torch.cuda.current_device())


@cache
def split_limits(sm_count):
    limit = min(128, sm_count)
    plans = {}
    for batch in range(1, 33):
        efficiency = []
        for count in range(1, limit + 1):
            waves = 2 * batch * count / sm_count
            efficiency.append(waves / math.ceil(waves))
            threshold = 0.85 * max(efficiency)
            plans[batch, count] = (
                1
                if count <= 4 or 2 * batch >= 0.8 * sm_count
                else next(
                    i for i, value in enumerate(efficiency, 1) if value >= threshold
                )
            )
    return plans


# Compute one tile of the qualified router projection.
@triton.jit(do_not_specialize=["capacity", "batch", "max_splits", "meta_size"])
def _prepare(
    QKV,
    Q,
    K,
    V,
    LOC,
    POS,
    CS,
    LEN,
    META,
    capacity,
    batch,
    max_splits,
    meta_size,
    EPS: tl.constexpr,
    ROPE: tl.constexpr,
    BM: tl.constexpr,
    RESERVED: tl.constexpr,
    SM: tl.constexpr,
):
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    grid = tl.num_programs(0) - 1
    if tl.program_id(0) < grid * 16 // 20:
        _qk_rms_norm_fwd_kernel(
            QKV,
            Q,
            Q,
            POS,
            CS,
            K,
            V,
            LOC,
            EPS,
            2304,
            grid * BM,
            capacity,
            16,
            2,
            64,
            64,
            BM,
            ROPE,
            True,
            True,
            False,
            PAGED_FP8=True,
            SKIP_INDEX=RESERVED,
            FIRST_HEAD=0,
        )
    elif tl.program_id(0) < grid * 18 // 20:
        _qk_rms_norm_fwd_kernel(
            QKV,
            Q,
            Q,
            POS,
            CS,
            K,
            V,
            LOC,
            EPS,
            2304,
            grid * BM,
            capacity,
            16,
            2,
            64,
            64,
            BM,
            ROPE,
            True,
            True,
            False,
            PAGED_FP8=True,
            SKIP_INDEX=RESERVED,
            FIRST_HEAD=16,
        )
    elif tl.program_id(0) < grid:
        _qk_rms_norm_fwd_kernel(
            QKV,
            Q,
            Q,
            POS,
            CS,
            K,
            V,
            LOC,
            EPS,
            2304,
            grid * BM,
            capacity,
            16,
            2,
            64,
            64,
            BM,
            ROPE,
            True,
            True,
            False,
            PAGED_FP8=True,
            SKIP_INDEX=RESERVED,
            FIRST_HEAD=18,
        )
    else:
        r = tl.arange(0, 32)
        blocks = tl.cdiv(tl.load(LEN + r, r < batch, 0), 128)
        work = tl.sum(blocks, 0).to(tl.float32) * 1.1
        blocks_per_sm = tl.maximum(tl.ceil(tl.div_rn(work * 2.0, SM)).to(tl.int32), 1)
        splits = tl.minimum(max_splits, tl.maximum(tl.cdiv(blocks, blocks_per_sm), 1))
        tl.store(META + r, splits, r < batch)
        if meta_size > batch:
            cost = tl.minimum(tl.cdiv(blocks, splits), 0x03FFFFFF)
            key = cost * 32 + 31 - r
            order = 31 - (tl.sort(tl.where(r < batch, key, -1), descending=True) & 31)
            prefix = tl.cumsum(tl.where(r < batch, tl.gather(splits, order, 0), 0), 0)
            tl.store(META + batch + r, order, r < batch)
            tl.store(META + 2 * batch + r, prefix, r < batch)


def compatible(qkv, kc, vc, loc, pos, cs, metadata=()):
    t = qkv.shape[0]
    arrays = (qkv, kc, vc, loc) + ((pos, cs) if cs is not None else ())
    if not (
        qkv.shape == (t, 2304)
        and 8 <= t <= 256
        and t % 8 == 0
        and qkv.dtype == torch.bfloat16
        and qkv.is_cuda
        and kc.dtype == vc.dtype == torch.float8_e4m3fn
        and kc.shape == vc.shape
        and kc.shape[-2:] == (2, 64)
        and loc.dtype == torch.int64
        and loc.ndim == 1
        and loc.numel() >= t
        and (
            cs is None
            or (
                pos.dtype == torch.int64
                and pos.numel() >= t
                and cs.ndim == 2
                and cs.shape[1] == 64
                and cs.dtype == torch.float32
            )
        )
        and all(x.is_contiguous() and x.data_ptr() % 16 == 0 for x in arrays)
    ):
        return False

    spans = []
    for x in arrays + metadata:
        if x.device != qkv.device:
            return False
        n = 1 + sum((size - 1) * stride for size, stride in zip(x.shape, x.stride()))
        spans.append((x.data_ptr(), x.data_ptr() + n * x.element_size()))
    for i in 1, 2:
        lo, hi = spans[i]
        if any(
            lo < end and start < hi for j, (start, end) in enumerate(spans) if i != j
        ):
            return False
    return True


def prepare(qkv, kc, vc, loc, pos, cs, eps, lengths, max_k, window, reserved=0):
    t = qkv.shape[0]
    batch = lengths.numel()
    local = 0 < window < max_k
    sm = torch.cuda.get_device_properties(qkv.device).multi_processor_count
    blocks = triton.cdiv(min(max_k, window + 64) if local else max_k, 128)
    splits = split_limits(sm)[batch, min(128, sm, max(1, blocks))]
    size = batch * 3 if not local and 2 * batch * splits > sm else batch
    md = torch.empty(size, device=qkv.device, dtype=torch.int32)
    q = torch.empty((t, 1024), device=qkv.device, dtype=torch.float8_e4m3fn)
    bm = 4 if t * 18 < 1024 else 8
    _prepare[(t * 20 // bm + 1,)](
        qkv,
        q,
        kc,
        vc,
        loc,
        pos if cs is not None else loc,
        cs if cs is not None else qkv,
        lengths,
        md,
        kc.numel() // 128,
        batch,
        splits,
        size,
        eps,
        cs is not None,
        bm,
        reserved,
        sm,
        num_warps=4,
        launch_pdl=True,
    )
    return q, md, splits


def run_attention(
    qkv, kc, vc, loc, pos, cs, lengths, table, window, scale, eps, reserved=0
):

    q, schedule, splits = prepare(
        qkv, kc, vc, loc, pos, cs, eps, lengths, table.shape[1], window, reserved
    )
    b = lengths.numel()
    out = q.new_empty((b, 8, 16, 64), dtype=torch.bfloat16)
    partial_shape = (splits, b, 16, 8, 64) if splits > 1 else (1,)
    partial = q.new_empty(partial_shape, dtype=torch.float32)
    lse = partial.new_empty((splits, b, 16, 8))
    local = window if window < table.shape[1] else 0
    kernel = module()
    kernel.main_loop(
        q, kc, vc, table, lengths, schedule, partial, lse, out, local, scale
    )
    kernel.finish(partial, lse, schedule, qkv[:, -1024:], out, eps)
    return out.view(-1, 1024)


@cache
def build_prepare(device, rope, eps):
    try:
        # the same FA3 entry points the attention backend takes
        from sgl_fa3 import get_scheduler_metadata

        from sglang.kernels.ops.attention.flash_attention_v3 import (
            flash_attn_with_kvcache,
        )
        from sglang.kernels.ops.layernorm.muse_spark_norm_gate_jit import rms_norm_gate
        from sglang.srt.environ import envs

        if not envs.SGLANG_USE_SGL_FA3_KERNEL.get():
            return None

        with torch.cuda.device(device):
            module()
            gen = torch.Generator(device=device).manual_seed(27)
            window = 2048 if rope else 0
            for t in 8, 64:
                batch = t // 8
                qkv = torch.randn(
                    (t, 2304), dtype=torch.bfloat16, device=device, generator=gen
                )
                kc = torch.zeros(
                    (t + 1, 2, 64), dtype=torch.float8_e4m3fn, device=device
                )
                vc = torch.zeros_like(kc)
                loc = torch.arange(1, t + 1, dtype=torch.int64, device=device)
                pos = torch.zeros_like(loc)
                cs = (
                    torch.ones((1, 64), dtype=torch.float32, device=device)
                    if rope
                    else None
                )
                lengths = torch.linspace(13, 8192, batch, device=device).int()
                cu = torch.arange(batch + 1, dtype=torch.int32, device=device) * 8
                table = (
                    torch.arange(8192, dtype=torch.int32, device=device) % t + 1
                ).repeat(batch, 1)
                kc.view(torch.uint8)[0, 0, 5] = 127
                table[0, 1] = 0
                bounds = (window - 1, 0) if window else (-1, -1)
                q, schedule, _ = prepare(
                    qkv, kc, vc, loc, pos, cs, eps, lengths, 8192, window
                )
                expected = get_scheduler_metadata(
                    batch_size=batch,
                    max_seqlen_q=8,
                    max_seqlen_k=8192,
                    num_heads=16,
                    num_heads_k=2,
                    headdim=64,
                    cache_seqlens=lengths,
                    cu_seqlens_q=cu,
                    qkv_dtype=kc.dtype,
                    page_size=1,
                    causal=True,
                    window_size=bounds,
                )
                pitch = triton.cdiv(batch, 4) * 4
                if (
                    expected.ndim != 1
                    or expected.dtype != torch.int32
                    or expected.numel() < batch
                ):
                    return None
                counts = schedule[:batch]
                if not window:
                    order = expected[2 * pitch : 2 * pitch + batch].long()
                    if not torch.equal(
                        order.sort().values, torch.arange(batch, device=device)
                    ):
                        return None
                    counts = counts[order]
                if not torch.equal(counts, expected[:batch]):
                    return None
                raw = flash_attn_with_kvcache(
                    q=q.view(t, 16, 64),
                    k_cache=kc.view(-1, 1, 2, 64),
                    v_cache=vc.view(-1, 1, 2, 64),
                    page_table=table,
                    cache_seqlens=lengths,
                    cu_seqlens_q=cu,
                    max_seqlen_q=8,
                    softmax_scale=0.125,
                    causal=True,
                    window_size=bounds,
                )
                reference = rms_norm_gate(
                    raw.view(t, 1024), qkv[:, -1024:], head_dim=64, eps=eps
                )
                output = run_attention(
                    qkv, kc, vc, loc, pos, cs, lengths, table, window, 0.125, eps
                )
                if not torch.equal(
                    output.view(torch.int16), reference.view(torch.int16)
                ):
                    return None
            torch.cuda.synchronize(device)
    except Exception:
        logger.debug("Could not build fused FP8 preparation", exc_info=True)
        return None
    return try_prepare


def try_prepare(attention, qkv, positions, batch):
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    from sglang.srt.layers.radix_attention import AttentionType
    from sglang.srt.model_executor.forward_context import get_attn_backend
    from sglang.srt.runtime_context import get_memory
    from sglang.srt.speculative.ragged_verify import (
        RaggedVerifyMode,
        read_ragged_verify_mode,
    )

    backend = get_attn_backend()
    if (
        not isinstance(backend, FlashAttentionBackend)
        or backend.fa_impl_ver != 3
        or backend.kv_cache_dtype_str == "auto"
        or backend.kv_cache_is_mxfp8
        or backend.speculative_num_draft_tokens != 8
        or qkv.shape[0] != batch.batch_size * 8
        or get_fused_op_backend() not in (None, KernelBackend.TRITON)
        or backend.page_size != 1
        or backend.num_splits != 0
        or backend.topk > 1
        or backend.local_attn_builder is not None
        or attention.attn.attn_type is not AttentionType.DECODER
        or attention.attn.logit_cap != 0
        or getattr(batch, "_attn_output", None) is not None
        or read_ragged_verify_mode() is not RaggedVerifyMode.STATIC
        or getattr(batch.spec_info, "ragged_verify_layout", None) is not None
        or attention.attn.k_scale is not None
        or attention.attn.v_scale is not None
        or get_memory().enable_unified_memory
        or attention._fused_qk_norm.is_torch_compile
    ):
        return None
    md = backend.forward_metadata
    if (
        md.swa_spec_metadata is not None
        or md.max_seq_len_q != 8
        or md.image_token_ranges is not None
    ):
        return None
    window = max(0, attention.attn.sliding_window_size + 1)
    table = (
        md.swa_page_table
        if window and backend.use_sliding_window_kv_pool
        else md.page_table
    )
    lengths = md.cache_seqlens_int32
    if (
        table is None
        or table.ndim != 2
        or table.shape[0] != batch.batch_size
        or table.stride(-1) != 1
        or table.dtype != torch.int32
        or lengths.dtype != torch.int32
        or lengths.shape != (batch.batch_size,)
        or not lengths.is_contiguous()
        or lengths.data_ptr() % 16
    ):
        return None
    buffers = backend.get_fused_kv_write_buffers(
        attention.attn, batch, dtype=torch.float8_e4m3fn
    )
    if buffers is None:
        return None
    kc, vc, loc = buffers
    cs = (
        attention.rotary_emb.cos_sin_cache if attention.rotary_emb is not None else None
    )
    if not compatible(qkv, kc, vc, loc, positions, cs, (table, lengths)):
        return None
    output = run_attention(
        qkv,
        kc,
        vc,
        loc,
        positions,
        cs,
        lengths,
        table,
        window,
        attention.scaling,
        attention.norm_eps,
    )
    return output
