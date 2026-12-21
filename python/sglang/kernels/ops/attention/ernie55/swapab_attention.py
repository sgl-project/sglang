# Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================


import torch
import triton
import triton.language as tl
from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

PARTIAL_BLOCK = 64
_COMBINE_BLOCK_D = 128
_SWA_SPLIT_MAX_ROWS = 24
_MLA_SPLIT_WARPS = 8


def _mla_splits(bs: int, nt: int, device: torch.device) -> int:
    """Split-KV count for MLA partial when bs > 8 (keeps total CTAs within 1 wave)."""
    if bs <= 8 or nt < 4:
        return nt
    if device.type == "cuda":
        sms = torch.cuda.get_device_properties(device).multi_processor_count
    else:
        sms = 148
    return max(1, min(nt, sms // bs))


@triton.jit
def _combine(
    PART,
    MAX,
    SUM,
    SINK,
    OUT,
    EL,
    NT: tl.constexpr,
    ST: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    KT: tl.constexpr = 0,
    BT: tl.constexpr = 0,
    BOUNDED: tl.constexpr = False,
):
    b, h, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    t, d = tl.arange(0, ST), tile * BD + tl.arange(0, BD)
    sink = tl.load(SINK + h)
    if BOUNDED:
        el = tl.load(EL + b)
        tend = tl.minimum(NT, KT + (el + BT - 1) // BT)
    else:
        tend = NT
    tl.extra.cuda.gdc_wait()
    tmask = t < tend
    den = tl.load(SUM + (b * NT + t) * H + h, tmask, 0)
    mx = tl.load(MAX + (b * NT + t) * H + h, tmask, 0)
    mx = tl.where(den > 0, mx, -float("inf"))
    m = tl.maximum(tl.max(mx, 0), sink)
    m = tl.where(tl.abs(m) == float("inf"), 0.0, m)
    factor = tl.exp(mx - m)
    denominator = tl.sum(den * factor, 0) + tl.exp(sink - m)
    vals = tl.load(
        PART + ((b * NT + t[:, None]) * H + h) * D + d[None, :],
        tmask[:, None],
        0,
    )
    out = tl.sum(vals * factor[:, None], 0) / denominator
    out = tl.where((denominator > 0) & (sink != float("inf")), out, 0.0)
    tl.store(OUT + (b * H + h) * D + d, out)
    tl.extra.cuda.gdc_launch_dependents()


def swapab_partial(
    q,
    kv,
    indices,
    lengths,
    scale,
    *,
    extra_kv,
    extra_indices,
    extra_lengths,
    kv_layout: KVLayout,
    freqs,
    positions,
    q_eps: float = 1e-6,
    tile_mode: int = 0,
    tokens_per_req: int = 1,
    compress_ratio: int = 0,
    out=None,
    late_sync=None,
    bounded: bool = False,
    fast: bool = False,
    shared_extra_indices: bool = False,
):
    from sglang.kernels.ops.attention.ernie55.swapab_gluon_partial import (
        partial_gluon,
        partial_gluon_grouped,
    )

    bs, num_heads, head_dim = q.shape
    nk, ne = indices.shape[-1], extra_indices.shape[-1]
    kv = kv.view(torch.uint8)
    extra_kv = extra_kv.view(torch.uint8)
    kv_bf16 = kv.view(torch.bfloat16)
    extra_kv_bf16 = extra_kv.view(torch.bfloat16)
    kt = triton.cdiv(nk, PARTIAL_BLOCK)
    extra_nt = triton.cdiv(ne, PARTIAL_BLOCK)
    nt = kt + extra_nt
    if out is not None:
        partial, maximum, sums = out
    else:
        partial = torch.empty(
            (bs, nt, num_heads, head_dim), dtype=torch.float32, device=q.device
        )
        maximum = torch.empty((bs, nt, num_heads), dtype=torch.float32, device=q.device)
        sums = torch.empty_like(maximum)
    if (
        shared_extra_indices
        and fast
        and bounded
        and tile_mode in (0, 1)
        and num_heads == 16
        and bs > 16
        and bs % 2 == 0
        and tokens_per_req >= 2
        and tokens_per_req % 2 == 0
    ):
        partial_gluon_grouped[(bs // 2, extra_nt + kt * 2)](
            q,
            kv,
            kv_bf16,
            extra_kv,
            extra_kv_bf16,
            indices,
            extra_indices,
            lengths,
            extra_lengths,
            partial,
            maximum,
            sums,
            freqs,
            positions,
            QS=q.stride(0),
            QH=q.stride(1),
            IS=indices.stride(0),
            EIS=extra_indices.stride(0),
            KS=kv.stride(0),
            KS_BF16=kv_bf16.stride(0),
            NK=nk,
            NE=ne,
            NT=nt,
            KT=kt,
            BT=PARTIAL_BLOCK,
            H=num_heads,
            D=head_dim,
            SCALE=scale,
            KTOKENS=kv.shape[0] * kv.shape[1],
            ROPE=freqs.shape[-1],
            KV_TILE=kv_layout.tile_size,
            KP=kv.shape[1],
            EP=extra_kv.shape[1],
            ES=extra_kv.stride(0),
            ES_BF16=extra_kv_bf16.stride(0),
            ETOKENS=extra_kv.shape[0] * extra_kv.shape[1],
            QEPS=q_eps,
            KV_ROW=kv_layout.data_bytes,
            KV_SROW=kv_layout.scale_bytes,
            TILE_MODE=tile_mode,
            C_RATIO=compress_ratio,
            TOKENS_PER_REQ=tokens_per_req,
            G=2,
            NW=4,
            num_warps=4,
            launch_pdl=is_arch_support_pdl(),
        )
        return partial, maximum, sums, nt
    skip_masked = 2 if bounded else 0
    partial_gluon[(bs, 1) if tile_mode == 2 else (bs, nt)](
        q,
        kv,
        kv_bf16,
        extra_kv,
        extra_kv_bf16,
        indices,
        extra_indices,
        lengths,
        extra_lengths,
        partial,
        maximum,
        sums,
        freqs,
        positions,
        late_sync if late_sync is not None else lengths,
        q,
        QS=q.stride(0),
        QH=q.stride(1),
        IS=indices.stride(0),
        EIS=extra_indices.stride(0),
        KS=kv.stride(0),
        KS_BF16=kv_bf16.stride(0),
        NK=nk,
        NE=ne,
        NT=nt,
        KT=kt,
        BT=PARTIAL_BLOCK,
        H=num_heads,
        D=head_dim,
        SCALE=scale,
        KTOKENS=kv.shape[0] * kv.shape[1],
        ROPE=freqs.shape[-1],
        KV_TILE=kv_layout.tile_size,
        KP=kv.shape[1],
        EP=extra_kv.shape[1],
        ES=extra_kv.stride(0),
        ES_BF16=extra_kv_bf16.stride(0),
        ETOKENS=extra_kv.shape[0] * extra_kv.shape[1],
        QEPS=q_eps,
        KV_ROW=kv_layout.data_bytes,
        KV_SROW=kv_layout.scale_bytes,
        TILE_MODE=tile_mode,
        C_RATIO=compress_ratio,
        TOKENS_PER_REQ=tokens_per_req,
        DECOUPLE=late_sync is not None,
        SKIP_MASKED=skip_masked,
        SWA_SPLIT=fast and tile_mode == 1 and bs <= _SWA_SPLIT_MAX_ROWS,
        EPI_DIRECT=fast,
        num_warps=4,
        launch_pdl=is_arch_support_pdl(),
    )
    return partial, maximum, sums, nt


def swapab_partial_mla(
    q_nope,
    q_rope,
    kv,
    topk,
    topk_lengths,
    window,
    window_lengths,
    scale,
    *,
    pv_first: bool = True,
):
    from sglang.kernels.ops.attention.ernie55.swapab_gluon_partial import (
        partial_gluon,
        partial_gluon_mla_split,
    )

    bs, num_heads, head_dim = q_nope.shape
    rope_dim, row_bytes = q_rope.shape[-1], kv.shape[-1]
    kv_u8 = kv.view(torch.uint8).reshape(-1, row_bytes)
    kv_f32 = kv_u8.view(torch.float32) if row_bytes % 4 == 0 else kv_u8
    kv_bf16 = kv_u8.view(torch.bfloat16) if row_bytes % 2 == 0 else kv_u8
    nk, ne = topk.shape[-1], window.shape[-1]
    kt = triton.cdiv(nk, PARTIAL_BLOCK)
    nt = kt + triton.cdiv(ne, PARTIAL_BLOCK)
    kv_tile = head_dim * 4 // (row_bytes - head_dim - 2 * rope_dim)
    ns = _mla_splits(bs, nt, kv_u8.device)
    if ns < nt:
        ct = triton.cdiv(nt, ns)
        if ct >= 2:
            partial = torch.empty(
                (bs, ns, num_heads, head_dim), dtype=torch.float32, device=kv_u8.device
            )
            maximum = torch.empty(
                (bs, ns, num_heads), dtype=torch.float32, device=kv_u8.device
            )
            sums = torch.empty_like(maximum)
            partial_gluon_mla_split[(bs, ns)](
                q_nope,
                q_rope,
                kv_u8,
                kv_f32,
                kv_bf16,
                topk,
                window,
                topk_lengths,
                window_lengths,
                partial,
                maximum,
                sums,
                QS=q_nope.stride(0),
                QH=q_nope.stride(1),
                QRS=q_rope.stride(0),
                QRH=q_rope.stride(1),
                IS=topk.stride(0),
                EIS=window.stride(0),
                KS=kv_u8.stride(0),
                KS_F32=kv_f32.stride(0),
                KS_BF16=kv_bf16.stride(0),
                NK=nk,
                NE=ne,
                NT=nt,
                KT=kt,
                NS=ns,
                CT=ct,
                BT=PARTIAL_BLOCK,
                H=num_heads,
                D=head_dim,
                ROPE=rope_dim,
                SCALE=scale,
                KTOKENS=kv_u8.shape[0],
                KV_TILE=kv_tile,
                RESCALE_T=8.0,
                PV_FIRST=pv_first,
                COMPENSATE=False,
                NW=_MLA_SPLIT_WARPS,
                num_warps=_MLA_SPLIT_WARPS,
                launch_pdl=is_arch_support_pdl(),
            )
            return partial, maximum, sums, ns

    partial = torch.empty(
        (bs, nt, num_heads, head_dim), dtype=torch.float32, device=kv_u8.device
    )
    maximum = torch.empty((bs, nt, num_heads), dtype=torch.float32, device=kv_u8.device)
    sums = torch.empty_like(maximum)
    partial_gluon[(bs, nt)](
        q_nope,
        kv_u8,
        kv_bf16,
        kv_u8,
        kv_bf16,
        topk,
        window,
        topk_lengths,
        window_lengths,
        partial,
        maximum,
        sums,
        q_nope,
        topk_lengths,
        topk_lengths,
        q_rope,
        QS=q_nope.stride(0),
        QH=q_nope.stride(1),
        IS=topk.stride(0),
        EIS=window.stride(0),
        KS=kv_u8.stride(0),
        KS_BF16=kv_bf16.stride(0),
        NK=nk,
        NE=ne,
        NT=nt,
        KT=kt,
        BT=PARTIAL_BLOCK,
        H=num_heads,
        D=head_dim,
        SCALE=scale,
        KTOKENS=kv_u8.shape[0],
        ROPE=rope_dim,
        # Each row is fp8 nope, one fp32 scale per KV_TILE values, then bf16 rope.
        KV_TILE=kv_tile,
        QRS=q_rope.stride(0),
        QRH=q_rope.stride(1),
        MLA=True,
        num_warps=4,
        launch_pdl=is_arch_support_pdl(),
    )
    return partial, maximum, sums, nt


def swapab_combine_local(
    partial, maximum, sums, sink, nt, *, extra_lengths=None, kt: int = 0
):
    """Combine partial attention tiles locally on each rank."""
    bs, _, num_heads, head_dim = partial.shape
    out = torch.empty(
        (bs, num_heads, head_dim), dtype=torch.bfloat16, device=partial.device
    )
    bounded = extra_lengths is not None and kt > 0
    _combine[(bs, num_heads, head_dim // _COMBINE_BLOCK_D)](
        partial,
        maximum,
        sums,
        sink,
        out,
        extra_lengths if bounded else sink,
        NT=nt,
        ST=triton.next_power_of_2(nt),
        H=num_heads,
        D=head_dim,
        BD=_COMBINE_BLOCK_D,
        KT=kt,
        BT=PARTIAL_BLOCK,
        BOUNDED=bounded,
        num_warps=2,
        launch_pdl=is_arch_support_pdl(),
    )
    return out
