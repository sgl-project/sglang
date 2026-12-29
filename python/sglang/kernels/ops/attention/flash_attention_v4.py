from __future__ import annotations

from functools import cache, lru_cache
from typing import TYPE_CHECKING, Callable, Optional, Tuple, Union

import torch
import torch.nn.functional as F

from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from sglang.kernels.ops.attention.fa4_compact_wide import CompactWide

try:
    from sglang.kernels.ops.attention.flash_attn.cute.interface import (
        TensorwiseScales as _TensorwiseScales,
    )
    from sglang.kernels.ops.attention.flash_attn.cute.interface import (
        _flash_attn_fwd as _flash_attn_varlen_func,
    )
except Exception as _e:  # pragma: no cover
    _flash_attn_varlen_func = None
    _flash_attn_import_error = _e
else:
    _flash_attn_import_error = None


def is_flash_attention_v4_available() -> bool:
    return _flash_attn_varlen_func is not None


@lru_cache(maxsize=None)
def _is_sm100_family(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] == 10


# Whether a split-KV SM100 decode call runs without per-sequence split metadata. Passing
# disable_scheduler_metadata rules SwapAB out, so it is passed only where SwapAB cannot run
# anyway (FP8 Q, standard backend).
def _skip_split_metadata(
    q: torch.Tensor,
    qv: Optional[torch.Tensor],
    max_seqlen_q: Optional[int],
    num_splits: int,
) -> bool:
    # A CUDA-tensor max_seqlen_q is not read on the host.
    if (
        qv is not None
        or torch.is_tensor(max_seqlen_q)
        or max_seqlen_q != 1
        or num_splits == 1
    ):
        return False
    if not _is_sm100_family(q.device):
        return False
    from sglang.kernels.ops.attention.flash_attn.cute import batch_invariance, utils

    if batch_invariance.is_batch_invariant():
        return False
    return (
        q.dtype not in (torch.float16, torch.bfloat16)
        or utils._get_sm100_backend_override() is False
    )


# Whether a relative-bias call leaves pack_gqa to FA4 instead of the callers' False: one
# query row per sequence on the SM100 family. The score_mod bias has no GQA group limit,
# so FA4 can choose SwapAB or, where SwapAB declines, packed GQA on the standard kernel.
def _rel_bias_decode_packs(
    q: torch.Tensor, cu_seqlens_q: Optional[torch.Tensor], max_seqlen_q: Optional[int]
) -> bool:
    seqlen_q = max_seqlen_q if cu_seqlens_q is not None else q.shape[1]
    # A CUDA-tensor hint is not read on the host.
    if torch.is_tensor(seqlen_q) or seqlen_q != 1 or not _is_sm100_family(q.device):
        return False
    from sglang.kernels.ops.attention.flash_attn.cute import batch_invariance

    # Batch-invariant mode keeps one kernel for every batch size, and SwapAB is not it.
    return not batch_invariance.is_batch_invariant()


@lru_cache(maxsize=None)
def _is_sm90(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] == 9


@lru_cache(maxsize=None)
def _is_sm12x(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.get_device_capability(device)[0] == 12


def interface_flash_attn_varlen_func(device: torch.device) -> Callable:
    """FA4's public varlen function for callers outside this wrapper.

    On SM12x it is the frozen copy's, which builds main's fa4_sm120 kernels; the synced
    interface does not call them. Elsewhere it is the synced one.
    """
    if _is_sm12x(device):
        from sglang.kernels.ops.attention.flash_attn.cute_legacy import (
            flash_attn_varlen_func,
        )
    else:
        from sglang.kernels.ops.attention.flash_attn.cute import (
            flash_attn_varlen_func,
        )
    return flash_attn_varlen_func


# The old sheared-bias kernel asserts a 128 x 128 tile (SM90: 96 < head_dim <= 128; SM100:
# head_dim == head_dim_v), an extent that is a multiple of 128, and with packed GQA
# (the default for a group above 1) a group that divides 128.
def _legacy_rel_bias_ok(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_bias: torch.Tensor,
    rel_bias_presheared: bool,
    causal: bool,
    window_size: Tuple[Optional[int], Optional[int]],
    pack_gqa: Optional[bool],
) -> bool:
    if q.device.type != "cuda":
        return False
    major = torch.cuda.get_device_capability(q.device)[0]
    head_dim = q.shape[-1]
    group = q.shape[-2] // k.shape[-2]
    extent = rel_bias.shape[-1] - (256 if rel_bias_presheared else 0)
    left, right = window_size
    windowed = left is not None and left >= 0
    return (
        major in (9, 10, 11)
        and extent > 0
        and extent % 128 == 0
        and head_dim == v.shape[-1]
        and (major != 9 or 96 < head_dim <= 128)
        and (pack_gqa is False or group == 1 or 128 % group == 0)
        and (
            causal
            or not windowed
            or (right is not None and right >= 0 and left + right + 1 == extent)
        )
    )


# Block scales, an unsplit float32 out and a bias tile of 64+ rows: the sheared kernel needs
# 250880 > 232448 bytes of smem at hd 128 / MXFP8 / 16-bit bias (SM100, SM103, main too);
# other layouts get the same cutoff, conservatively.
def _sheared_scales_overflow(
    q: torch.Tensor,
    k: torch.Tensor,
    out: Optional[torch.Tensor],
    rows: Optional[int],
    num_splits: int,
) -> bool:
    if out is None or out.dtype != torch.float32 or num_splits > 1:
        return False
    if torch.cuda.get_device_capability(q.device)[0] not in (10, 11):
        return False
    # The copy reads an absent max_seqlen_q as total_q, and sizes the bias tile from rows
    # times the GQA group (rounded up to 8, capped at 128) whatever pack_gqa is.
    if rows is None:
        rows = q.shape[0]
    return rows * (q.shape[-2] // k.shape[-2]) > 56


def _check_rel_bias_as_score_mod(
    rel_bias_presheared: bool,
    score_mod: Optional[Callable],
    aux_tensors: Optional[list],
    softcap: Optional[float],
) -> None:
    if rel_bias_presheared or score_mod is not None or aux_tensors:
        raise NotImplementedError(
            "FA4: pre-sheared relative bias, or rel_bias combined with "
            "score_mod / aux_tensors, is not supported."
        )
    if softcap is not None and softcap != 0.0:
        raise ValueError(
            "FA4: rel_bias served as a score_mod cannot be combined with softcap."
        )


# score_mod that adds rel_bias[q, head, q_pos - k_pos] for 0 <= q_pos - k_pos < rel_extent.
# rel_bias is (total_q, heads, rel_extent) with cu_seqlens_q, or
# (batch, seqlen_q, heads, rel_extent) when dense.
@cache
def _rel_bias_score_mod(rel_extent: int, dense: bool) -> Callable:
    import cutlass.cute as cute
    from cutlass.cute import Float32

    @cute.jit
    def _add_bias(scores, bias, rel_dist_0, rel_idx):
        bias = Float32(bias) if rel_dist_0 == rel_idx else Float32(0.0)
        return scores + bias

    @cute.jit
    def _rel_index(q_idx, kv_idx, seqlen_info):
        rel_dist = (q_idx + (seqlen_info.seqlen_k - seqlen_info.seqlen_q)) - kv_idx
        rel_dist_0 = rel_dist[0]
        rel_idx = rel_dist_0 if rel_dist_0 >= 0 else 0
        rel_idx = rel_idx if rel_idx < rel_extent else (rel_extent - 1)
        return rel_dist_0, rel_idx

    @cute.jit
    def score_mod_rel_bias_varlen(
        scores, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors
    ):
        rel_dist_0, rel_idx = _rel_index(q_idx, kv_idx, seqlen_info)
        global_q_idx = seqlen_info.offset_q + q_idx
        bias = aux_tensors[0][global_q_idx[0], h_idx[0], rel_idx]
        return _add_bias(scores, bias, rel_dist_0, rel_idx)

    @cute.jit
    def score_mod_rel_bias_dense(
        scores, b_idx, h_idx, q_idx, kv_idx, seqlen_info, aux_tensors
    ):
        rel_dist_0, rel_idx = _rel_index(q_idx, kv_idx, seqlen_info)
        bias = aux_tensors[0][b_idx[0], q_idx[0], h_idx[0], rel_idx]
        return _add_bias(scores, bias, rel_dist_0, rel_idx)

    return score_mod_rel_bias_dense if dense else score_mod_rel_bias_varlen


@lru_cache(maxsize=1)
def _get_gqa_512_jit_cache():
    from sglang.kernels.ops.attention.flash_attn.cute.interface import _get_jit_cache

    return _get_jit_cache("fwd_gqa_512")


def flash_attn_gqa_512(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    *,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    softmax_scale: float = 1.0,
    lse: Optional[torch.Tensor] = None,
    pack_gqa: bool = True,
    causal: bool = False,
) -> torch.Tensor:
    """GQA with 512-dimensional keys and separate values."""
    import cutlass.cute as cute

    from sglang.kernels.ops.attention.flash_attn.cute.cute_dsl_utils import (
        to_cute_tensor,
    )
    from sglang.kernels.ops.attention.flash_attn.cute.flash_fwd_mla_sm100 import (
        FlashAttentionMLAForwardSm100,
    )

    if cu_seqlens_q is not None:
        cu_seqlens_q = cu_seqlens_q.to(dtype=torch.int32)
    args = (
        q,
        k,
        v,
        out,
        lse,
        softmax_scale,
        cu_seqlens_q,
        cu_seqlens_k,
        seqused_k,
        page_table,
    )
    use_cpasync = page_table is not None and k.shape[1] != 128
    key = (
        pack_gqa,
        causal,
        q.device,
        q.shape[-2] // k.shape[-2],
        k.shape[-2],
        q.shape[-1],
        v.shape[-1],
        use_cpasync,
        tuple(
            (t.ndim, t.dtype, tuple(s if s in (0, 1) else 2 for s in t.stride()))
            if isinstance(t, torch.Tensor)
            else t
            for t in args
        ),
    )
    cache = _get_gqa_512_jit_cache()
    if key not in cache:
        compile_args = [
            to_cute_tensor(
                t,
                assumed_align=4
                if t.dtype in (torch.int32, torch.int64, torch.float32)
                else 16,
            )
            if isinstance(t, torch.Tensor)
            else t
            for t in args
        ]
        kernel = FlashAttentionMLAForwardSm100(
            is_causal=causal,
            use_cpasync_load_KV=use_cpasync,
            is_topk_gather=False,
            pack_gqa=pack_gqa,
            qhead_per_kvhead=q.shape[-2] // k.shape[-2],
            nheads_kv=k.shape[-2],
            has_cu_seqlens_q=cu_seqlens_q is not None,
            has_qk=False,
        )
        cache[key] = cute.compile(
            kernel.forward_gqa,
            *compile_args,
            stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
    cache[key](*args)
    return out


def _maybe_contiguous(x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x


def _pad_mla_q_heads(q, qv, v, pack_gqa):
    if qv is None or pack_gqa is False:
        return q, qv, None

    num_heads = qv.shape[-2]
    num_kv_heads = v.shape[-2]
    qhead_per_kvhead = num_heads // num_kv_heads
    if 128 % qhead_per_kvhead == 0 or qhead_per_kvhead % 128 == 0:
        return q, qv, None

    qhead_per_kvhead_padded = 1 << (qhead_per_kvhead - 1).bit_length()

    def pad(x):
        if x is None:
            return None
        prefix = x.shape[:-2]
        x = x.reshape(*prefix, num_kv_heads, qhead_per_kvhead, x.shape[-1])
        x = F.pad(x, (0, 0, 0, qhead_per_kvhead_padded - qhead_per_kvhead))
        return x.reshape(*prefix, num_kv_heads * qhead_per_kvhead_padded, x.shape[-1])

    # Pad each KV group to a valid ratio so MLA stays on the packed kernel.
    return (
        pad(q),
        pad(qv),
        (
            num_kv_heads,
            qhead_per_kvhead,
            qhead_per_kvhead_padded,
        ),
    )


def _unpad_mla_result(result, head_padding):
    if head_padding is None:
        return result

    num_kv_heads, qhead_per_kvhead, qhead_per_kvhead_padded = head_padding
    out, lse = result
    prefix = out.shape[:-2]
    out = out.reshape(*prefix, num_kv_heads, qhead_per_kvhead_padded, out.shape[-1])[
        ..., :qhead_per_kvhead, :
    ]
    out = out.reshape(
        *prefix, num_kv_heads * qhead_per_kvhead, out.shape[-1]
    ).contiguous()
    if lse is not None:
        prefix = lse.shape[:-1]
        lse = lse.reshape(*prefix, num_kv_heads, qhead_per_kvhead_padded)[
            ..., :qhead_per_kvhead
        ]
        lse = lse.reshape(*prefix, num_kv_heads * qhead_per_kvhead).contiguous()
    return out, lse


@debug_kernel_api
def flash_attn_varlen_func(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k: Optional[torch.Tensor] = None,
    qv: Optional[torch.Tensor] = None,
    seqused_q: Optional[torch.Tensor] = None,
    seqused_k: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    max_seqlen_k: Optional[int] = None,
    page_table: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    softcap: Optional[float] = None,
    window_size: Tuple[Optional[int], Optional[int]] = (-1, -1),
    learnable_sink: Optional[torch.Tensor] = None,
    sinks: Optional[torch.Tensor] = None,
    num_splits: int = 1,
    pack_gqa: Optional[bool] = None,
    score_mod: Optional[Callable] = None,
    aux_tensors: Optional[list] = None,
    q_descale: Optional[
        torch.Tensor
    ] = None,  # legacy per-tensor FP8 descale scalar (fp8_e4m3/e5m2 KV)
    k_descale: Optional[torch.Tensor] = None,  # legacy per-tensor FP8 descale scalar
    v_descale: Optional[torch.Tensor] = None,  # legacy per-tensor FP8 descale scalar
    sfq: Optional[
        torch.Tensor
    ] = None,  # MXFP8 UE8M0 per-32-elem block scales (block-scaled QK^T)
    sfk: Optional[
        torch.Tensor
    ] = None,  # MXFP8 UE8M0 per-32-elem block scales (block-scaled QK^T)
    sfv: Optional[
        torch.Tensor
    ] = None,  # MXFP8 UE8M0 per-32-elem block scales (in-kernel V dequant)
    rel_bias: Optional[torch.Tensor] = None,
    rel_bias_prep_cache: Optional[dict] = None,
    return_softmax_lse: bool = False,
    mask_mod: Optional[Callable] = None,
    out: Optional[torch.Tensor] = None,
    rel_bias_presheared: bool = False,
    compact_plan: Optional[CompactWide] = None,
    **_: object,
):
    if _flash_attn_varlen_func is None:  # pragma: no cover
        raise ImportError(
            "The vendored FlashAttention-4 CuTe kernels failed to import; check "
            "that nvidia-cutlass-dsl and its CUDA dependencies are installed."
        ) from _flash_attn_import_error

    # SM12x stays on main's route: the copy's interface serves every SM12x forward with the
    # fa4_sm120 kernels, which the synced interface does not call.
    if _is_sm12x(q.device):
        if compact_plan is not None:
            raise ValueError(
                "FA4: compact_plan is only supported on the SM90 FA4 forward path."
            )
        from sglang.kernels.ops.attention.flash_attention_v4_legacy import (
            flash_attn_varlen_func as _legacy_flash_attn_varlen_func,
        )

        return _legacy_flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            qv=qv,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            page_table=page_table,
            softmax_scale=softmax_scale,
            causal=causal,
            softcap=softcap,
            window_size=window_size,
            learnable_sink=learnable_sink,
            sinks=sinks,
            num_splits=num_splits,
            pack_gqa=pack_gqa,
            score_mod=score_mod,
            aux_tensors=aux_tensors,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            sfq=sfq,
            sfk=sfk,
            sfv=sfv,
            rel_bias=rel_bias,
            rel_bias_prep_cache=rel_bias_prep_cache,
            return_softmax_lse=return_softmax_lse,
            mask_mod=mask_mod,
            out=out,
            rel_bias_presheared=rel_bias_presheared,
        )

    # MXFP8 block scales, and rel_bias calls the old sheared-bias kernel takes (prefill /
    # extend; on SM90 decode too) run on the frozen pre-beta43 copy; see cute/UPSTREAM.md.
    has_block_scales = sfq is not None or sfk is not None or sfv is not None
    # The copy does host arithmetic on max_seqlen_q (a sync, an error under graph capture).
    if has_block_scales and torch.is_tensor(max_seqlen_q):
        raise ValueError(
            "FA4: block scales need max_seqlen_q as a host int, not a tensor."
        )
    legacy_rel_bias = False
    if rel_bias is not None:
        if qv is not None:
            raise ValueError("FA4: rel_bias with qv (MLA) is not supported.")
        # Query rows per sequence as the copy reads them: the hint when given, else dense q's
        # length; None (varlen, no hint) counts as more than one. A tensor hint is not read here.
        rows = (
            max_seqlen_q
            if max_seqlen_q is not None
            else (q.shape[1] if cu_seqlens_q is None else None)
        )
        host_rows = not torch.is_tensor(rows)
        one_row = host_rows and rows == 1
        # SM90 decode too: there the synced forward has no SwapAB and the score_mod is slower.
        if has_block_scales or (host_rows and (not one_row or _is_sm90(q.device))):
            legacy_rel_bias = _legacy_rel_bias_ok(
                q=q,
                k=k,
                v=v,
                rel_bias=rel_bias,
                rel_bias_presheared=rel_bias_presheared,
                causal=causal,
                window_size=window_size,
                pack_gqa=pack_gqa,
            )
        if has_block_scales and (
            not legacy_rel_bias
            or _sheared_scales_overflow(
                q=q, k=k, out=out, rows=rows, num_splits=num_splits
            )
        ):
            _check_rel_bias_as_score_mod(
                rel_bias_presheared=rel_bias_presheared,
                score_mod=score_mod,
                aux_tensors=aux_tensors,
                softcap=softcap,
            )
            score_mod = _rel_bias_score_mod(rel_bias.shape[-1], rel_bias.dim() == 4)
            aux_tensors = [rel_bias]
            rel_bias = None
    if has_block_scales or legacy_rel_bias:
        if compact_plan is not None:
            raise ValueError(
                "FA4: compact_plan cannot be combined with block scales or rel_bias."
            )
        from sglang.kernels.ops.attention.flash_attention_v4_legacy import (
            flash_attn_varlen_func as _legacy_flash_attn_varlen_func,
        )
        from sglang.kernels.ops.attention.flash_attn.cute import batch_invariance

        # The old forward's open split count follows the batch size.
        if num_splits < 1 and qv is None and batch_invariance.is_batch_invariant():
            num_splits = 1
        return _legacy_flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            qv=qv,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            page_table=page_table,
            softmax_scale=softmax_scale,
            causal=causal,
            softcap=softcap,
            window_size=window_size,
            learnable_sink=learnable_sink,
            sinks=sinks,
            num_splits=num_splits,
            pack_gqa=pack_gqa,
            score_mod=score_mod,
            aux_tensors=aux_tensors,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            sfq=sfq,
            sfk=sfk,
            sfv=sfv,
            rel_bias=rel_bias,
            rel_bias_prep_cache=rel_bias_prep_cache,
            return_softmax_lse=return_softmax_lse,
            mask_mod=mask_mod,
            out=out,
            rel_bias_presheared=rel_bias_presheared,
        )

    # Every other rel_bias call: the bias as a score_mod on the beta43 forward.
    if rel_bias is not None:
        # Apply the bias through score_mod / aux_tensors (same result up to rounding,
        # slower on long rows) until the forward has a relative-bias kernel.
        _check_rel_bias_as_score_mod(
            rel_bias_presheared=rel_bias_presheared,
            score_mod=score_mod,
            aux_tensors=aux_tensors,
            softcap=softcap,
        )
        score_mod = _rel_bias_score_mod(rel_bias.shape[-1], rel_bias.dim() == 4)
        aux_tensors = [rel_bias]
        if pack_gqa is False and _rel_bias_decode_packs(
            q=q, cu_seqlens_q=cu_seqlens_q, max_seqlen_q=max_seqlen_q
        ):
            pack_gqa = None
    if out is not None and out.stride(-1) != 1:
        raise ValueError("out must have stride 1 in the last dimension")

    q, k, v, qv = [_maybe_contiguous(t) for t in (q, k, v, qv)]
    q, qv, mla_head_padding = _pad_mla_q_heads(q, qv, v, pack_gqa)
    if qv is not None and num_splits < 1:
        # FA4 MLA does not implement split-KV; auto mode must use one split.
        num_splits = 1
    cu_seqlens_q, cu_seqlens_k = [
        _maybe_contiguous(t) for t in (cu_seqlens_q, cu_seqlens_k)
    ]
    seqused_q, seqused_k = [_maybe_contiguous(t) for t in (seqused_q, seqused_k)]
    page_table = _maybe_contiguous(page_table)

    if learnable_sink is None and sinks is not None:
        learnable_sink = sinks

    if window_size == (-1, -1):
        window_size = (None, None)

    # Upstream takes the per-(batch, kv_head) FP8 descales as one typed argument.
    scales = None
    if q_descale is not None or k_descale is not None or v_descale is not None:
        scales = _TensorwiseScales(q=q_descale, k=k_descale, v=v_descale)
    # The kernel writes into out, except where it pads MLA heads: its output
    # then has more heads than out, and the result is a new tensor.
    out_kwargs = {"out": out} if out is not None and mla_head_padding is None else {}
    # Upstream requires out in its own output dtype (BF16 for FP8 Q/K/V, else the Q dtype):
    # any other out, such as FP32 for 16-bit inputs, gets the kernel output cast into it.
    q_dtype = (q if q is not None else qv).dtype
    fp8_dtypes = (torch.float8_e4m3fn, torch.float8_e5m2)
    kernel_out_dtype = (
        torch.bfloat16 if v.dtype in fp8_dtypes and q_dtype == v.dtype else q_dtype
    )
    cast_out = None
    if out_kwargs and out.dtype != kernel_out_dtype:
        cast_out, out_kwargs = out, {}
    # Upstream's public flash_attn_varlen_func takes no out= and wraps the call in an
    # autograd Function: call the forward directly until it takes out=.
    result = _flash_attn_varlen_func(
        q=q,
        k=k,
        v=v,
        qv=qv,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        page_table=page_table,
        softmax_scale=softmax_scale,
        causal=causal,
        softcap=softcap,
        window_size_left=window_size[0],
        window_size_right=window_size[1],
        learnable_sink=learnable_sink,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        mask_mod=mask_mod,
        score_mod=score_mod,
        aux_tensors=aux_tensors,
        return_lse=return_softmax_lse,
        scales=scales,
        disable_scheduler_metadata=_skip_split_metadata(
            q=q, qv=qv, max_seqlen_q=max_seqlen_q, num_splits=num_splits
        ),
        compact_plan=compact_plan,
        **out_kwargs,
    )
    # _flash_attn_fwd returns (out, lse, p, row_max, o_lo).
    result = _unpad_mla_result(result[:2], mla_head_padding)
    if cast_out is not None:
        cast_out.copy_(result[0])
        result = (cast_out, result[1])

    if return_softmax_lse:
        return result
    if isinstance(result, tuple):
        return result[0]
    return result


@debug_kernel_api
def flash_attn_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    k: Optional[torch.Tensor] = None,
    v: Optional[torch.Tensor] = None,
    qv: Optional[torch.Tensor] = None,
    rotary_cos: Optional[torch.Tensor] = None,
    rotary_sin: Optional[torch.Tensor] = None,
    cache_seqlens: Optional[Union[int, torch.Tensor]] = None,
    cache_batch_idx: Optional[torch.Tensor] = None,
    cache_leftpad: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k_new: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    rotary_seqlens: Optional[torch.Tensor] = None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    softmax_scale: Optional[float] = None,
    causal: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    attention_chunk: Optional[int] = None,
    softcap: float = 0.0,
    rotary_interleaved: bool = True,
    scheduler_metadata=None,
    num_splits: int = 0,
    pack_gqa: Optional[bool] = None,
    sm_margin: int = 0,
    sinks: Optional[torch.Tensor] = None,
    score_mod: Optional[Callable] = None,
    aux_tensors: Optional[list] = None,
    sfq: Optional[torch.Tensor] = None,
    sfk: Optional[torch.Tensor] = None,
    sfv: Optional[torch.Tensor] = None,
    rel_bias: Optional[torch.Tensor] = None,
    rel_bias_prep_cache: Optional[dict] = None,
    return_softmax_lse: bool = False,
    mask_mod: Optional[Callable] = None,
    out: Optional[torch.Tensor] = None,
    rel_bias_presheared: bool = False,
    max_seqlen_k: Optional[int] = None,
    compact_plan: Optional[CompactWide] = None,
    **_: object,
):
    # SM12x stays on main's route: the copy's interface serves every SM12x forward with the
    # fa4_sm120 kernels, which the synced interface does not call.
    if _is_sm12x(q.device):
        if compact_plan is not None:
            raise ValueError(
                "FA4: compact_plan is only supported on the SM90 FA4 forward path."
            )
        from sglang.kernels.ops.attention.flash_attention_v4_legacy import (
            flash_attn_with_kvcache as _legacy_flash_attn_with_kvcache,
        )

        return _legacy_flash_attn_with_kvcache(
            q=q,
            k_cache=k_cache,
            v_cache=v_cache,
            k=k,
            v=v,
            qv=qv,
            rotary_cos=rotary_cos,
            rotary_sin=rotary_sin,
            cache_seqlens=cache_seqlens,
            cache_batch_idx=cache_batch_idx,
            cache_leftpad=cache_leftpad,
            page_table=page_table,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k_new=cu_seqlens_k_new,
            max_seqlen_q=max_seqlen_q,
            rotary_seqlens=rotary_seqlens,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=window_size,
            attention_chunk=attention_chunk,
            softcap=softcap,
            rotary_interleaved=rotary_interleaved,
            scheduler_metadata=scheduler_metadata,
            num_splits=num_splits,
            pack_gqa=pack_gqa,
            sm_margin=sm_margin,
            sinks=sinks,
            score_mod=score_mod,
            aux_tensors=aux_tensors,
            sfq=sfq,
            sfk=sfk,
            sfv=sfv,
            rel_bias=rel_bias,
            rel_bias_prep_cache=rel_bias_prep_cache,
            return_softmax_lse=return_softmax_lse,
            mask_mod=mask_mod,
            out=out,
            rel_bias_presheared=rel_bias_presheared,
        )

    if k is not None or v is not None:
        raise NotImplementedError("FA4 does not support updating KV cache in-place.")
    if rotary_cos is not None or rotary_sin is not None or rotary_seqlens is not None:
        raise NotImplementedError("FA4 path does not support rotary embedding.")
    if cache_batch_idx is not None or cache_leftpad is not None:
        raise NotImplementedError(
            "FA4 path does not support non-consecutive batch indices or left padding."
        )
    if isinstance(cache_seqlens, int):
        cache_seqlens = torch.full(
            (k_cache.shape[0],), cache_seqlens, dtype=torch.int32, device=k_cache.device
        )

    result = flash_attn_varlen_func(
        q=q,
        k=k_cache,
        v=v_cache,
        qv=qv,
        cu_seqlens_q=cu_seqlens_q,
        seqused_k=cache_seqlens,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        page_table=page_table,
        softmax_scale=softmax_scale,
        causal=causal,
        softcap=softcap if softcap != 0.0 else None,
        window_size=window_size,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        learnable_sink=sinks,
        mask_mod=mask_mod,
        score_mod=score_mod,
        aux_tensors=aux_tensors,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        sfq=sfq,
        sfk=sfk,
        sfv=sfv,
        rel_bias=rel_bias,
        rel_bias_presheared=rel_bias_presheared,
        rel_bias_prep_cache=rel_bias_prep_cache,
        return_softmax_lse=return_softmax_lse if compact_plan is not None else True,
        out=out,
        compact_plan=compact_plan,
    )

    if return_softmax_lse:
        return result
    if isinstance(result, tuple):
        return result[0]
    return result


@cache
def make_image_mask_mod(window_left: int = -1):
    """Causal text plus same-image bidirectionality, with a left-window bound.

    aux_tensors are packed query image ranges (inclusive, -1 for text) and
    cu_seqlens_q. Ranges use absolute positions in each request's KV sequence.
    Cache the callback so its identity remains stable across forward passes.
    """
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32

    from sglang.kernels.ops.attention.flash_attn.cute.utils import (
        scalar_to_ssa,
        ssa_to_scalar,
    )

    @cute.jit
    def image_mask(batch_idx, head_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
        ranges, cu_q = aux_tensors
        # Partial tiles can call the mask on padded query rows. Clamp the load;
        # the kernel separately masks those rows out of the output.
        local_q = cutlass.min(ssa_to_scalar(q_idx), seqlen_info.seqlen_q - 1)
        row = cutlass.max(cu_q[batch_idx[0]] + local_q, Int32(0))
        begin = scalar_to_ssa(ranges[row, 0], Int32)
        end = scalar_to_ssa(ranges[row, 1], Int32)
        absolute_q = q_idx + scalar_to_ssa(
            seqlen_info.seqlen_k - seqlen_info.seqlen_q, Int32
        )
        keep = (kv_idx <= absolute_q) | ((kv_idx >= begin) & (kv_idx <= end))
        if cutlass.const_expr(window_left >= 0):
            keep = keep & (kv_idx >= absolute_q - window_left)
        return keep

    image_mask.__vec_size__ = 1
    return image_mask
