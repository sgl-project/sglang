from __future__ import annotations

from sglang.srt.runtime_context import get_exec, get_parallel, get_schedule, get_spec

"""
end to end attention solution with aiter kernels
"""

import functools
import inspect
import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Union

import torch
import triton

from sglang.kernels.jit.utils.tlx_runtime import tlx_missing
from sglang.kernels.ops.attention.aiter_unified_page_table import (
    scatter_ragged_to_page_table_kernel,
    scatter_req_to_token_to_page_table_kernel,
)
from sglang.kernels.ops.attention.kv_indices import (
    create_flashinfer_kv_indices_triton,
    create_flashmla_kv_indices_triton,
    get_num_kv_index_blocks_flashmla,
    spec_kv_index_token_blocks,
)
from sglang.kernels.ops.attention.mla_kv_pack_quantize_fp8 import (
    mla_kv_pack_quantize_fp8,
)
from sglang.kernels.ops.attention.utils import assert_buffer_fits
from sglang.kernels.ops.speculative.cache_locs import generate_draft_decode_kv_indices
from sglang.srt.layers.attention.base_attn_backend import (
    AttentionBackend,
    resolve_window_id_space,
    resolve_window_kv_pool,
)
from sglang.srt.layers.attention.graph_variants import SeqLenBucketGraphVariants
from sglang.srt.layers.dcp import update_local_kv_lens_for_dcp
from sglang.srt.layers.dcp.planner import plan_dcp_decode_metadata
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.capture_mode import (
    get_capture_attention_variant,
)
from sglang.srt.speculative.spec_utils import (
    draft_kv_indices_buffer_width,
    draft_kv_indices_used_len,
)
from sglang.srt.utils import (
    get_device_core_count,
    is_gfx95_supported,
    is_gfx1250_supported,
    print_info_once,
)

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.spec_info import SpecInput

try:
    from aiter import (
        flash_attn_varlen_fp8_pertensor_func,
        flash_attn_varlen_func,
        get_mla_metadata_info_v1,
        get_mla_metadata_v1,
        get_ps_metadata_info_v1,
        get_ps_metadata_v1,
        mha_batch_prefill_func,
        mla_prefill_ps_asm_fwd,
        mla_reduce_v1,
        paged_attention_ragged,
    )
    from aiter.mla import mla_decode_fwd, mla_prefill_fwd
    from aiter.ops.triton.attention.unified_attention import unified_attention

    # Upstream aiter's equal-length query flag (every sequence has max_seqlen_q rows, e.g. a verify).
    _unified_attention_has_equal_seqlen_q = (
        "equal_seqlen_q" in inspect.signature(unified_attention).parameters
    )
    from sglang.kernels.ops.attention.unified_attention_3d_mtp import (
        asm_verify_attn_enabled,
        reset_verify_attn_plan_cache,
        unified_attention_3d_mtp_decode_func,
        unified_attention_3d_mtp_func,
        unified_attention_3d_mtp_ragged_func,
    )
except ImportError:
    _unified_attention_has_equal_seqlen_q = False
    print(
        "aiter is AMD specific kernel library. Please make sure aiter is installed on your AMD device."
    )


try:
    from sglang.kernels.ops.attention.muse_extend_gluon import (
        muse_extend_applies,
        muse_extend_attention,
    )
except ImportError:  # Triton without Gluon's CDNA4 ops
    muse_extend_attention = None

try:
    from sglang.kernels.ops.attention.muse_extend_gfx1250 import (
        muse_extend_attention_gfx1250,
        muse_extend_gfx1250_applies,
        quantize_q_fp8,
    )
except ImportError:
    muse_extend_attention_gfx1250 = None
    muse_extend_gfx1250_applies = None
    quantize_q_fp8 = None
try:
    from sglang.kernels.ops.attention.muse_extend_fly_gfx1250 import (
        muse_extend_attention_fly_gfx1250,
    )
except ImportError:  # no FlyDSL with the gfx1250 TDM / WMMA ops
    muse_extend_attention_fly_gfx1250 = None
try:
    from sglang.kernels.ops.attention.muse_extend_flydsl import (
        muse_extend_attention_fly,
    )
except ImportError:
    muse_extend_attention_fly = None
try:
    from sglang.kernels.ops.attention import muse_verify_fly_gfx1250
except ImportError:
    muse_verify_fly_gfx1250 = None
try:
    from sglang.kernels.ops.attention import muse_extend_tlx
except ImportError as e:
    if not tlx_missing(e):
        raise
    muse_extend_tlx = None

# Imports TLX only on first use, inside muse_verify_tlx.available().
from sglang.kernels.ops.attention import muse_verify_tlx
from sglang.kernels.ops.attention.dcp_kernels import (
    compact_dcp_verify_token_table_to_ragged,
    create_mla_kv_page_table_for_dcp,
)
from sglang.kernels.ops.attention.gqa_verify_splitkv import gqa_verify_splitkv
from sglang.kernels.ops.attention.gqa_verify_splitkv_2kv import (
    gqa_verify_splitkv_2kv,
    pick_splits_v2,
)
from sglang.kernels.ops.attention.merge_state import merge_state_triton
from sglang.kernels.ops.attention.mla_qk_prep import concat_and_cast_mha_k_triton
from sglang.kernels.ops.attention.swa_verify_splitkv import (
    muse_decode_splitkv,
    swa_verify_splitkv,
)
from sglang.kernels.ops.attention.verify_reduce_norm_gate import (
    DEFERRAL as _VERIFY_REDUCE_DEFERRAL,
)

try:
    from sglang.kernels.ops.attention.muse_verify_balanced import (
        gqa_verify_flydsl_balanced,
        swa_verify_flydsl,
        use_balanced_full,
        use_flydsl_sliding,
    )
    from sglang.kernels.ops.attention.muse_verify_flydsl import gqa_verify_flydsl
except Exception:  # no flydsl / aiter FlyDSL in this environment
    gqa_verify_flydsl = None
from sglang.kernels.ops.attention.pad import pad_sequence_with_mask
from sglang.kernels.ops.kvcache.cache_ops import launch_reshape_and_cache_flash
from sglang.kernels.ops.kvcache.shuffle_5d_cache import (
    launch_gather_shuffle_5d_to_linear,
)
from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype, scaled_fp8_quant
from sglang.srt.configs.model_config import AttentionArch, is_kimi_k3, is_kimi_k31
from sglang.srt.environ import envs
from sglang.srt.layers.attention.aiter_mla_gluon import (
    log_mla_gluon_capability,
    mla_gluon_decode,
    prefer_mla_gluon_decode,
)
from sglang.srt.layers.attention.aiter_triton_mla import (
    aiter_triton_mla_decode,
    resolve_aiter_mla_decode_backend,
    triton_mla_block_size,
    triton_mla_block_tables,
)
from sglang.srt.layers.attention.aiter_utils import (
    forward_decode_vectorized_5d,
    forward_extend_vectorized_5d,
)
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, window_write_locs
from sglang.srt.utils import get_bool_env_var

logger = logging.getLogger(__name__)

# Use aiter mla persist design for fp8-kv cache
_use_mla_ps_kernel = get_bool_env_var("SGLANG_AITER_MLA_PERSIST", "True")

# Measured on gfx950 (bf16 KV, 16 heads): 2, 4 and 8 splits keep every row bitwise
# equal at any batch size. 8, the largest, keeps long-KV decode parallel at small
# batches. An empirical property of aiter's split-KV kernel (aiter 285579b62 and
# 581579ab51); test_aiter_mla_decode_deterministic.py rechecks it on gfx950.
_DETERMINISTIC_MLA_KV_SPLITS = 8


def _check_deterministic_mla_decode(
    *,
    num_head: int,
    kernel_num_head_padded: int,
    input_dtype: torch.dtype,
    kv_cache_dtype: torch.dtype,
) -> None:
    """Startup check for MLA decode with the fixed split count in deterministic mode."""
    if kernel_num_head_padded != 16:
        # Measured on gfx950: with fixed splits the split-KV kernel is batch-invariant
        # at 16 heads; at 32 and 128 heads rows still change with the batch.
        raise ValueError(
            "Deterministic inference runs aiter MLA decode only with 16 attention "
            f"heads per GPU (after padding), but there are {num_head} per GPU. Use "
            "--decode-attention-backend triton, or a TP size without DP attention "
            "that gives 16 or fewer heads per GPU."
        )
    if kv_cache_dtype != torch.bfloat16 or input_dtype != torch.bfloat16:
        # The resolved dtypes: --kv-cache-dtype auto takes an FP8-KV checkpoint's or
        # follows --dtype; fp8 MLA decode may dispatch to Gluon or the persistent
        # kernel, and only bf16 activations with a bf16 cache were verified.
        raise ValueError(
            "Deterministic inference runs aiter MLA decode only with bf16 activations "
            f"and a bf16 KV cache, but they resolved to {input_dtype} and "
            f"{kv_cache_dtype}. Use --dtype bfloat16 with --kv-cache-dtype bf16 (or "
            "auto on a checkpoint without an FP8 KV cache), or "
            "--decode-attention-backend triton."
        )


# Use fp8 prefill only on gfx95
def _muse_gfx95_like() -> bool:
    """gfx950, or gfx1250 when SGLANG_ROCM_MUSE_GFX1250_TRY_GFX95=1: the Muse attention paths were validated on gfx950
    only; this lets their Triton kernels be tried on gfx1250 (FlyDSL/Gluon ones stay behind their own flags)."""
    if is_gfx95_supported():
        return True
    if not get_bool_env_var("SGLANG_ROCM_MUSE_GFX1250_TRY_GFX95", "True"):
        return False
    try:
        return "gfx1250" in torch.cuda.get_device_properties(0).gcnArchName
    except Exception:
        return False


_use_fp8_prefill_attn = (
    get_bool_env_var("SGLANG_AITER_FP8_PREFILL_ATTN", "True") and is_gfx95_supported()
)

# MHA prefill over a cached prefix on gfx1250: gather the latent straight into the
# compute dtype and build K with one Triton kernel instead of cast + contiguous +
# torch.cat.
_use_mla_prefix_fused_k = (
    get_bool_env_var("SGLANG_AITER_MLA_PREFIX_FUSED_K", "False")
    and is_gfx1250_supported()
)

# On top of the fused prefix K path: FP8 q/k/v into the gfx1250 ASM FP8 varlen
# FMHA (hd192x128) from ROCm/aiter#7375. Older aiter runs a different FP8 kernel
# for the same call, so the backend checks for it at init.
_use_gfx1250_fp8_prefill_attn = (
    get_bool_env_var("SGLANG_AITER_GFX1250_FP8_PREFILL_ATTN", "False")
    and _use_mla_prefix_fused_k
)


def _check_gfx1250_fp8_prefill_attn_aiter() -> None:
    import aiter.ops.mha as aiter_mha

    if not hasattr(aiter_mha, "fmha_fwd_fp8_varlen_asm"):
        raise RuntimeError(
            "SGLANG_AITER_GFX1250_FP8_PREFILL_ATTN=1 needs an aiter build with "
            "ROCm/aiter#7375 (fmha_fwd_fp8_varlen_asm)."
        )


# Max qlen limitation of the asm ps kernels to handle q with bf16 dtype
_MLA_ASM_PS_MAX_QLEN = 4

# gfx1250 page-64 asm MLA decode KV splits: by default the power of two at or
# below (2/3 CUs) / bs, capped at 8; tuned on 96 CUs at 9k context.
_GFX1250_ASM_MLA_SPLIT_CU_SHARE = (2, 3)
_GFX1250_ASM_MLA_MAX_AUTO_SPLITS = 8
_GFX1250_ASM_MLA_MAX_SPLITS = 16

# (query head count -> query lengths) at which aiter's scheduler treats the
# count as native, on gfx950 with an fp8 query and KV. None means any length.
# This map is copied from natively_supported in aiter/ops/attention.py. See
# https://github.com/ROCm/aiter/blob/bf37db00749722ae29ac27c101f534da43c586f5/aiter/ops/attention.py#L1669-L1706
_MLA_ASM_CPRR_NATIVE_QLENS = {
    16: None,
    32: frozenset({4}),
    96: frozenset(range(1, 6 + 1)),
    128: None,
}


def _asm_cprr_supports_shape(heads: int, q_len: int) -> bool:
    """Whether aiter schedules this head count natively at this query length."""
    if heads not in _MLA_ASM_CPRR_NATIVE_QLENS:
        return False
    allowed = _MLA_ASM_CPRR_NATIVE_QLENS[heads]
    return allowed is None or q_len in allowed


def _asm_cprr_kernel_heads(gathered_heads: int, q_len: int) -> int:
    """The smallest supported head count at or above the gathered one, or 0."""
    for heads in sorted(_MLA_ASM_CPRR_NATIVE_QLENS):
        if heads >= gathered_heads and _asm_cprr_supports_shape(heads, q_len):
            return heads
    return 0


# (v_head_dim -> query head counts) that aiter's mla_reduce_v1 has an
# instantiation. This map is copied from MLA_REDUCE_ROUTER in
# aiter/csrc/kernels/mla/reduce.cu. See https://github.com/ROCm/aiter/blob/7915f53a4225b3f9cb632a97a23369dbebcf1be0/csrc/kernels/mla/reduce.cu#L923
_MLA_REDUCE_V1_HEADS = {
    64: frozenset({64}),
    128: frozenset({1, 2, 4, 8, 10, 16, 32, 40, 64, 128}),
    512: frozenset({8, 16, 32, 48, 64, 80, 96, 112, 128}),
}


# Kimi-K3.1 (DSA layers) keeps the default asm fp8 MLA prefill paths.
def _uses_extended_mla_fp8_prefill(hf_config) -> bool:
    return is_kimi_k3(hf_config) and not is_kimi_k31(hf_config)


@functools.lru_cache(maxsize=None)
def _aiter_has_mla_reduce_v1_instance(*, num_head: int, head_dim: int) -> bool:
    # mla_reduce_v1 aborts on a shape it lacks, so ask AITER;
    # without mla_reduce_v1_supports in AITER this returns False, leaving _MLA_REDUCE_V1_HEADS to decide.
    try:
        from aiter.ops.attention import mla_reduce_v1_supports
    except ImportError:
        return False
    return mla_reduce_v1_supports(num_heads=num_head, head_dim=head_dim)


# Persist
# fast_mode=True if _use_mla_ps_kernel else False
# intra_batch_mode=False if _use_mla_ps_kernel else True

# fake non-ps, intra_batch_mode needs to be True for non-ps-mode
fast_mode = False
intra_batch_mode = True if _use_mla_ps_kernel else False


# Muse Spark extend: FP8 Q on full layers from this many query tokens.
_MUSE_EXTEND_FP8_MIN_Q = 256
_USE_TLX_PAGED_DECODE = envs.SGLANG_USE_TLX_PAGED_DECODE.get() and is_gfx95_supported()
# MI350X, sliding-window layers: tlx.ops.paged_attention_decode is ~0.95x the incumbent at 1-2 rows, even at 4, 1.2-4.9x
# from 8 rows. On full-context layers aiter is faster from 16 rows, so they keep it.
_TLX_PAGED_DECODE_MIN_ROWS = 4
# Full-layer GQA-folded verify (when the two-KV-head kernel is off): batch
# floor, splits, BN, warps. 12 x 20K-120K contexts: 166 us vs 238 us for the 3D path.
_MUSE_VERIFY_FULL_GQA = (8, 64, 64, 4)
_muse_verify_v2_logged: set = set()


@functools.lru_cache(maxsize=1)
def _is_gfx1250_device() -> bool:
    try:
        return (
            "gfx1250"
            in torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
        )
    except Exception:
        return False


def _defer_or_merged(result, v_descale) -> None:
    # A deferred call returns the (partial, maximum, denom) of its merge; the model merges them itself.
    if isinstance(result, tuple):
        _VERIFY_REDUCE_DEFERRAL.state = (*result, v_descale)


def _muse_verify_attention(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    max_seqlen_q,
    seqused_k,
    seqused_k_i32,
    block_table,
    softmax_scale,
    window_size,
    softcap,
    k_descale,
    v_descale,
    sinks,
    kernels,
) -> bool:
    """Muse Spark target verify (8 tokens x GQA 8, head_dim 64, FP8 KV in 16-token
    pages) on the verify kernels; False leaves the call to unified_attention.

    Sliding layers (2047-token window): split-KV up to 8 requests, GQA-folded
    tiles beyond. Full layers: the KV-head-pair kernel (2 or 4 KV heads per
    rank, bitwise equal to the GQA-folded and 3D paths), else GQA-folded
    split-KV (from 8 requests at 2 KV heads per rank, any batch with more).
    ``kernels`` holds the enabled kernel names.
    """
    num_tokens, num_query_heads, head_size = q.shape
    _, block_size, num_kv_heads, _ = k.shape
    num_seqs = len(seqused_k)
    sliding_window = 1 + window_size[0]
    if not (
        num_seqs > 0
        and block_size in (16, 32, 64, 128)
        and head_size == 64
        and num_query_heads == 8 * num_kv_heads
        and int(max_seqlen_q) == 8
        and num_tokens == num_seqs * 8
        and q.dtype == torch.bfloat16
        and k.dtype == v.dtype == fp8_dtype
        and softcap == 0
        and sinks is None
    ):
        return False
    # Splits were tuned at 2 KV heads per rank (TP8); more KV heads (TP4: 4) divide them to keep the CTA count.
    kv_scale = max(1, num_kv_heads // 2)
    if num_kv_heads == 2 and _is_gfx1250_device():
        # gfx1250 (wave32): Triton configs tuned at the TP8 verify shapes (8K context) for 4 / 16 / 64 requests.
        # Above 16 requests (random pages) the KV-head-pair kernel with FP8 QK/PV runs the sliding layers, and full
        # layers use 4 splits x 64 keys.
        if sliding_window == 2047 and window_size[1] == 0 and "swa_gqa" in kernels:
            if (
                num_seqs >= 12
                and muse_verify_fly_gfx1250 is not None
                and seqused_k_i32 is not None
                and muse_verify_fly_gfx1250.applies(
                    q, k, v, seqused_k_i32, block_table, sliding_window
                )
            ):
                # FlyDSL FP8-WMMA verify (16- / 64-request buckets): faster than the Triton kernels below
                _defer_or_merged(
                    muse_verify_fly_gfx1250.muse_verify_fly(
                        q, k, v, out, seqused_k_i32, block_table, softmax_scale, sliding_window, k_descale, v_descale,
                        splits=4 if num_seqs <= 32 else 2, defer_reduce=_VERIFY_REDUCE_DEFERRAL.requested,
                    ),
                    v_descale,
                )  # fmt: skip
                return True
            small = num_seqs <= 16
            if not small and "full_v2_fp8" in kernels and k.stride() == v.stride():
                _defer_or_merged(
                    gqa_verify_splitkv_2kv(
                        q, k, v, out, seqused_k, block_table, softmax_scale, k_descale, v_descale,
                        splits=8 if num_seqs <= 32 else 2, bn=32 if num_seqs <= 32 else 64, num_warps=4,
                        num_stages=2, defer_reduce=_VERIFY_REDUCE_DEFERRAL.requested, fp8=True,
                        window=sliding_window,
                    ),
                    v_descale,
                )  # fmt: skip
                return True
            _defer_or_merged(
                gqa_verify_splitkv(
                    q, k, v, out, cu_seqlens_q, seqused_k, block_table, softmax_scale,
                    sliding_window, k_descale, v_descale,
                    splits=16 if small else 8, bn=32, num_warps=4 if small else 2,
                    num_stages=2, defer_reduce=_VERIFY_REDUCE_DEFERRAL.requested,
                ),
                v_descale,
            )  # fmt: skip
            return True
        if sliding_window == 0 and "full_v2" in kernels and k.stride() == v.stride():
            small = num_seqs <= 16
            _defer_or_merged(
                gqa_verify_splitkv_2kv(
                    q, k, v, out, seqused_k, block_table, softmax_scale, k_descale, v_descale,
                    splits=32 if num_seqs <= 8 else (16 if num_seqs <= 16 else (8 if num_seqs <= 32 else 4)), bn=64,
                    num_warps=4, num_stages=2,
                    defer_reduce=_VERIFY_REDUCE_DEFERRAL.requested, fp8="full_v2_fp8" in kernels,
                ),
                v_descale,
            )  # fmt: skip
            return True
    if sliding_window == 2047 and window_size[1] == 0:
        if (
            "swa_fly" in kernels
            and gqa_verify_flydsl is not None
            and num_kv_heads in (2, 4)
            and k.stride() == v.stride()
            and use_flydsl_sliding(num_seqs, num_kv_heads)
        ):
            _defer_or_merged(
                swa_verify_flydsl(
                    q, k, v, out, seqused_k, block_table, softmax_scale, k_descale, v_descale,
                    window=sliding_window, defer_reduce=_VERIFY_REDUCE_DEFERRAL.requested,
                ),
                v_descale,
            )  # fmt: skip
            return True
        if "swa_splitkv" in kernels and 0 < num_seqs <= 8:
            _defer_or_merged(
                swa_verify_splitkv(
                    q, k, v, out, cu_seqlens_q, max_seqlen_q, seqused_k, None,
                    softmax_scale, True, window_size, block_table, softcap,
                    None, k_descale, v_descale, num_splits=16 // kv_scale,
                    defer_reduce=_VERIFY_REDUCE_DEFERRAL.requested,
                ),
                v_descale,
            )  # fmt: skip
            return True
        if "swa_gqa" in kernels and num_seqs > 8:
            _defer_or_merged(
                gqa_verify_splitkv(
                    q, k, v, out, cu_seqlens_q, seqused_k, block_table, softmax_scale,
                    sliding_window, k_descale, v_descale,
                    splits=(16 if num_seqs <= 16 else 8) // kv_scale, bn=64, num_warps=4,
                    num_stages=2, defer_reduce=_VERIFY_REDUCE_DEFERRAL.requested,
                ),
                v_descale,
            )  # fmt: skip
            return True
        return False
    if sliding_window != 0:
        return False
    if (
        "full_tlx" in kernels
        and muse_verify_tlx.available()
        and muse_verify_tlx.applies(q, k, v, block_table)
    ):
        if ("tlx", num_seqs) not in _muse_verify_v2_logged:
            _muse_verify_v2_logged.add(("tlx", num_seqs))
            logger.info("Muse verify TLX full layers: num_seqs=%d", num_seqs)
        muse_verify_tlx.muse_verify_tlx(
            q, k, v, out, seqused_k, block_table, softmax_scale, k_descale, v_descale
        )
        return True
    if (
        "full_fly" in kernels
        and gqa_verify_flydsl is not None
        and num_kv_heads in (2, 4)
        and k.stride() == v.stride()
    ):
        balanced = "full_fly_bal" in kernels and use_balanced_full(num_seqs)
        if ("fly", num_seqs) not in _muse_verify_v2_logged:
            _muse_verify_v2_logged.add(("fly", num_seqs))
            logger.info(
                "Muse verify FlyDSL full layers: num_seqs=%d mode=exact balanced=%s",
                num_seqs,
                balanced,
            )
        _defer_or_merged(
            (gqa_verify_flydsl_balanced if balanced else gqa_verify_flydsl)(
                q, k, v, out, seqused_k, block_table, softmax_scale, k_descale, v_descale,
                defer_reduce=_VERIFY_REDUCE_DEFERRAL.requested,
            ),
            v_descale,
        )  # fmt: skip
        return True
    if "full_v2" in kernels and num_kv_heads in (2, 4) and k.stride() == v.stride():
        splits = pick_splits_v2(num_seqs, pairs=num_kv_heads // 2)
        if num_seqs not in _muse_verify_v2_logged:
            _muse_verify_v2_logged.add(num_seqs)
            logger.info(
                "Muse verify v2 full layers: num_seqs=%d mode=%s splits=%d",
                num_seqs,
                "fp8" if "full_v2_fp8" in kernels else "exact",
                splits,
            )
        _defer_or_merged(
            gqa_verify_splitkv_2kv(
                q, k, v, out, seqused_k, block_table, softmax_scale, k_descale, v_descale,
                splits=splits, defer_reduce=_VERIFY_REDUCE_DEFERRAL.requested,
                fp8="full_v2_fp8" in kernels,
            ),
            v_descale,
        )  # fmt: skip
        return True
    min_seqs, splits, bn, warps = _MUSE_VERIFY_FULL_GQA
    if num_kv_heads > 2:
        # With the KV-head-pair kernel off: GQA-folded at every batch size (untuned below 8 requests).
        min_seqs, splits = 1, splits // kv_scale
    if "full_gqa" in kernels and num_seqs >= min_seqs:
        _defer_or_merged(
            gqa_verify_splitkv(
                q, k, v, out, cu_seqlens_q, seqused_k, block_table, softmax_scale, 0,
                k_descale, v_descale, splits=splits, bn=bn, num_warps=warps, num_stages=2,
                defer_reduce=_VERIFY_REDUCE_DEFERRAL.requested,
            ),
            v_descale,
        )  # fmt: skip
        return True
    return False


@dataclass
class MlaPrefillPsMetadata:
    qo_indptr: torch.Tensor
    kv_indptr: torch.Tensor
    kv_indices: torch.Tensor
    work_metadata: torch.Tensor
    work_indptr: torch.Tensor
    work_info_set: torch.Tensor
    reduce_indptr: torch.Tensor
    reduce_final_map: torch.Tensor
    reduce_partial_map: torch.Tensor
    max_q_len: int
    is_causal: bool
    need_lse: bool
    num_partial_tiles: int
    # Query rows of the requests with keys in a prefix chunk (a slice when adjacent),
    # set when the metadata covers only those; the other rows leave with LSE -inf.
    active_q_rows: Optional[Union[slice, torch.Tensor]] = None


def _kv_cache_is_vectorized_5d(pool) -> bool:
    """Whether ``pool`` stores K/V in the SHUFFLE 5D layout. A pool answers
    with its full view's layout, or its window view's when it routes no full
    layers (a draft fused into the window sub-pool). A composite that wraps a
    full view (hybrid linear attention) has no layout of its own."""
    router = pool.layer_router
    has_full = router.sub_pool(IdSpaceKind.FULL) is not None
    if has_full or router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is not None:
        pool = router.view(IdSpaceKind.FULL if has_full else IdSpaceKind.SLIDING_WINDOW)
    return getattr(pool, "kv_cache_layout", "nhd") == "vectorized_5d"


def _require_untranslated_storage(*pools) -> None:
    """This backend reads a pool's K/V as dense ``(pages, page_size, H, D)``
    caches, gathers their indices straight from the request table, and maps
    window layers through a static full -> window slot table. A pool whose
    views take physical write ids (the unified pool, or a draft fused into it)
    needs translated indices and strided entry views, for full and window
    layers alike, so the backend cannot read it."""
    for pool in pools:
        if pool is not None and pool.requires_physical_write_loc:
            raise ValueError(
                "The aiter attention backend reads KV caches as dense pages "
                "indexed by the request table's ids, which a pool taking "
                "physical write ids (--enable-unified-memory, or a draft fused "
                "into its pool) does not provide. Choose another attention "
                "backend for this runner (--attention-backend, or "
                "--speculative-draft-attention-backend for a draft)."
            )


@dataclass
class ForwardMetadata:
    kv_indptr: torch.Tensor
    kv_indices: torch.Tensor
    qo_indptr: torch.Tensor
    kv_last_page_len: torch.Tensor
    max_q_len: int
    batch_max_kv_len: Optional[int]
    work_metadata: Optional[torch.Tensor] = None
    work_info_set: Optional[torch.Tensor] = None
    work_indptr: Optional[torch.Tensor] = None
    reduce_indptr: Optional[torch.Tensor] = None
    reduce_final_map: Optional[torch.Tensor] = None
    reduce_partial_map: Optional[torch.Tensor] = None
    num_kv_splits: Optional[int] = None
    run_graph: Optional[bool] = True
    custom_mask: Optional[torch.Tensor] = None
    mask_indptr: Optional[torch.Tensor] = None
    max_extend_len: Optional[int] = None
    swa_page_table: Optional[torch.Tensor] = None
    # full->SWA translated out_cache_loc (SWA KV-store write target)
    swa_out_cache_loc: Optional[torch.Tensor] = None
    local_kv_lens: Optional[torch.Tensor] = None
    verify_token_table: Optional[torch.Tensor] = None
    prefill_seqlen_k: Optional[torch.Tensor] = None
    # (capturing, seq_lens + max_q_len) for target-verify attention
    verify_seqused_k: Optional[tuple] = None
    # ASM context-chunk prefill: KV slots to gather and cu_seqlens_k, computed
    # once per batch by AiterAttnBackend._asm_context_prefill_indices.
    asm_ctx_ready: bool = False
    asm_ctx_tok_idx: Optional[torch.Tensor] = None
    asm_ctx_cu_k: Optional[torch.Tensor] = None
    # (page_indptr, page_ids, last_page_len); None means use the token-level table
    paged_kv_view: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None
    prefill_ps_metadata: Optional[MlaPrefillPsMetadata] = None
    chunked_skip_prefix_ps_metadata: Optional[MlaPrefillPsMetadata] = None
    chunked_prefix_ps_metadatas: Optional[list[Optional[MlaPrefillPsMetadata]]] = None
    # cprr
    global_kv_indptr: Optional[torch.Tensor] = None
    use_asm_cprr_verify: bool = False
    cprr_kernel_heads: int = 0
    cprr_kv_indices: Optional[torch.Tensor] = None
    cprr_kv_indptr: Optional[torch.Tensor] = None
    cprr_empty_rows: Optional[torch.Tensor] = None
    # Unified target verify KV lengths (seq_lens + draft tokens), computed once
    # per batch; graph replay refills preallocated storage.
    verify_seqlen_k: Optional[torch.Tensor] = None
    # paged_attention_ragged grid size; None means max_num_partitions.
    decode_num_partitions: Optional[int] = None
    # gfx1250 aiter Triton MLA decode; None: MLA decode takes the ASM /
    # gfx950 mla_gluon dispatch.
    triton_mla_block_tables: Optional[torch.Tensor] = None
    triton_mla_seqused_k: Optional[torch.Tensor] = None
    # The same lengths in int32, the FlyDSL sliding verify's operand type.
    verify_seqlen_k_i32: Optional[torch.Tensor] = None


def _build_paged_kv_view(
    kv_indices: torch.Tensor, seq_lens_cpu: torch.Tensor, page_size: int
):
    """Token-level flashinfer KV table -> the page-level view aiter's asm
    paged-varlen prefill expects.

    The paged allocator packs each page contiguously, so a token slot's page id
    is slot // page_size. The arithmetic runs on seq_lens_cpu so it costs no
    device sync; only the gather touches the GPU.
    """
    device = kv_indices.device
    seq_lens = seq_lens_cpu.to(torch.int64)
    pages = (seq_lens + page_size - 1) // page_size

    page_indptr = torch.zeros(pages.numel() + 1, dtype=torch.int32)
    page_indptr[1:] = torch.cumsum(pages, dim=0)
    tok_base = torch.zeros(pages.numel() + 1, dtype=torch.int64)
    tok_base[1:] = torch.cumsum(seq_lens, dim=0)

    within = torch.arange(
        int(page_indptr[-1]), dtype=torch.int64
    ) - torch.repeat_interleave(page_indptr[:-1].to(torch.int64), pages)
    gather = torch.repeat_interleave(tok_base[:-1], pages) + within * page_size
    page_ids = (kv_indices[gather.to(device)] // page_size).to(torch.int32)
    last_page_len = ((seq_lens - 1) % page_size + 1).to(torch.int32)
    return page_indptr.to(device), page_ids, last_page_len.to(device)


def _paged_prefill_asm_supports_gqa(num_q_heads: int, num_kv_heads: int) -> bool:
    """aiter's asm paged-varlen guard takes only a power-of-two GQA ratio."""
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        return False
    gqa = num_q_heads // num_kv_heads
    return gqa & (gqa - 1) == 0


_AITER_PARTITION_SIZE_ROCM = 256
# (graph variant label, longest request it serves), run with limit / 256 partitions;
# aiter JIT-builds a reduce kernel per ceil(partitions / 64), so eager uses only these.
_DECODE_PARTITION_BUCKETS = (("p16", 4096), ("p128", 32768))
_DECODE_PARTITION_FALLBACK = "pmax"

# Query rows one asm-prefill work tile covers. The scheduler, the partial
# buffers and mla_reduce_v1 must all agree on it.
_PREFILL_TILE_Q = 256


def _zero_pad_heads(
    x: torch.Tensor, num_heads: int, dtype: torch.dtype
) -> torch.Tensor:
    out = x.new_empty((x.shape[0], num_heads, *x.shape[2:]), dtype=dtype)
    out[:, : x.shape[1]].copy_(x)
    out[:, x.shape[1] :].zero_()
    return out


_DCP_VERIFY_TABLE_COLS_PER_BLOCK = 128


# AITER's gfx950 FP8 FMHA ASM kernels only cover these GQA ratios. Other
# ratios (e.g. Qwen3.8-27B 24Q/4KV = 6) must not take the pertensor shortcut.
_AITER_FP8_ASM_GQA_RATIOS = frozenset({1, 2, 4, 8, 16})


def _aiter_fp8_asm_supports_gqa(num_q_heads: int, num_kv_heads: int) -> bool:
    """Whether AITER's FP8 FMHA ASM kernel supports this GQA ratio."""
    if num_kv_heads <= 0 or num_q_heads % num_kv_heads != 0:
        return False
    return (num_q_heads // num_kv_heads) in _AITER_FP8_ASM_GQA_RATIOS


# Cross-check the per-batch fast indices against the generic gather (syncs).
_GFX_ASM_CTX_GATHER_CHECK = (
    os.environ.get("SGLANG_GFX_ASM_CTX_GATHER_CHECK", "0") == "1"
)


def _asm_context_prefill_gather_indices(
    kv_indptr: torch.Tensor,
    kv_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    num_kv_slots: int,
    forward_mode=None,
):
    """KV-pool slots to gather for the ASM context-chunk prefill.

    kv_indptr/kv_indices are token-level for every page_size:
    AiterIndicesUpdaterPrefill sets kv_indptr = cumsum(seq_lens) and writes one
    kv_indices entry per token, so token t of sequence i lives in pool slot
    kv_indices[kv_indptr[i] + t]. There is no page arithmetic to apply here.

    Returns (tok_idx, cu_seqlens_k), or None if the metadata disagrees with
    seq_lens (mixed/spec batches) and the caller must use the paged kernel.
    """
    bs = kv_indptr.numel() - 1
    device = kv_indices.device
    kv_indptr = kv_indptr.to(torch.long)
    seq_lens = seq_lens.to(device=device, dtype=torch.long)
    # kvlen must not exceed the tokens this batch actually has in kv_indices,
    # otherwise the gather runs off the end of the table.
    seq_lens = torch.minimum(seq_lens, kv_indptr[1:] - kv_indptr[:bs])
    total_k = int(seq_lens.sum().item())
    cu_k = torch.zeros(bs + 1, dtype=torch.long, device=device)
    torch.cumsum(seq_lens, 0, out=cu_k[1:])
    seq_ids = torch.repeat_interleave(torch.arange(bs, device=device), seq_lens)
    pos_in_seq = torch.arange(total_k, device=device) - cu_k[seq_ids]
    kv_slot = kv_indptr[seq_ids] + pos_in_seq
    if total_k and int(kv_slot.max().item()) >= kv_indices.numel():
        logger.warning(
            "[asm-context-prefill] metadata mismatch, falling back:"
            " mode=%s bs=%s kv_slot_max=%s kv_indices=%s seq_lens=%s kv_indptr=%s",
            forward_mode,
            bs,
            int(kv_slot.max().item()),
            kv_indices.numel(),
            seq_lens.tolist(),
            kv_indptr.tolist(),
        )
        return None
    tok_idx = kv_indices[kv_slot].to(torch.long)
    if total_k and int(tok_idx.max().item()) >= num_kv_slots:
        logger.warning(
            "[asm-context-prefill] gather index out of pool, falling back:"
            " mode=%s bs=%s tok_idx_max=%s num_kv_slots=%s",
            forward_mode,
            bs,
            int(tok_idx.max().item()),
            num_kv_slots,
        )
        return None
    return tok_idx, cu_k


# mha_batch_prefill over-reads 128 page ids past the last token (see
# AiterIndicesUpdaterPrefill); 256 keeps that tile inside the buffer.
_MHA_PREFILL_KV_INDEX_PAD = 256


def _pad_mha_prefill_kv_indices(kv_indices: torch.Tensor) -> torch.Tensor:
    """Repeat a live page id into the tail the CK prefill kernel over-reads."""
    if kv_indices.numel() == 0:
        return kv_indices
    pad = kv_indices[:1].expand(_MHA_PREFILL_KV_INDEX_PAD)
    return torch.cat([kv_indices, pad])


def _unified_extend_q(q: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    """q as unified_attention's (tokens, heads, head_dim) input, without a copy when possible.

    unified_attention reads q through its token stride (query_stride_0) and needs the heads x
    head_dim of a token dense (unit dim stride, head stride = head_dim). A q that is a column
    slice of the fused QKV output (RoPE writes it in place) is such a view and is returned as
    is; q.contiguous() copied the whole q of every prefill/extend batch. Any other layout,
    or one view() rejects, is made contiguous as before.
    """
    try:
        q_v = q.view(-1, num_heads, head_dim)
        if q_v.stride(2) == 1 and q_v.stride(1) == head_dim:
            return q_v
    except RuntimeError:
        pass
    return q.contiguous().view(-1, num_heads, head_dim)


class AiterAttnBackend(AttentionBackend):
    # kv_indptr/qo_indptr are preallocated at (req pool + 1); an extend batch
    # can never carry more seqs than the pool.
    extend_dummy_seqs_capped_by_req_pool: bool = True

    # declare here to avoid CI failure in test_aiter_fp8_q_unified_attention.py
    use_mla_auto_kv_splits: bool = False
    use_aiter_triton_mla_decode: bool = False
    deterministic_mla_kv_splits: Optional[int] = None
    gfx1250_mla_asm_decode: bool = False

    # Set in __init__; declared here for tests that build the backend without it
    # (test_aiter_fp8_kv_scales_paths.py).
    deterministic_prefill_max_q: Optional[int] = None
    use_muse_attention_paths: bool = False
    muse_extend_fp8_q: bool = False
    muse_extend_swa_gluon: bool = False
    muse_extend_gfx1250: bool = False
    muse_extend_fly_gfx1250: bool = False
    muse_reuse_extend_metadata: bool = False
    muse_reuse_verify_lengths: bool = False

    def __init__(
        self,
        model_runner: ModelRunner,
        skip_prefill: bool = False,
        kv_indptr_buf: Optional[torch.Tensor] = None,
        topk: int = 1,
    ):
        super().__init__()
        # Lazy import to avoid the initialization of cuda context
        from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd

        self.input_dtype = model_runner.model_config.dtype

        self.page_size = get_schedule().page_size

        self.extend_attention_fwd = torch.compiler.disable(extend_attention_fwd)

        self.device = model_runner.device
        self.is_multimodal = model_runner.model_config.is_multimodal
        self.num_draft_tokens = get_spec().speculative_num_draft_tokens
        self.speculative_num_steps = get_spec().speculative_num_steps
        # DSpark verify never has a custom_mask (block verification on or off).
        # Cache this so the CUDA-graph verify path uses None at both capture and
        # replay (see below).
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        _spec = get_spec()
        self._dspark_verify = bool(
            _spec is not None
            and SpeculativeAlgorithm.from_string(
                _spec.speculative_algorithm
            ).is_dspark()
        )
        self.topk = topk
        self.num_head = (
            model_runner.model_config.num_attention_heads // get_parallel().attn_tp_size
        )
        self.head_dim = model_runner.model_config.head_dim
        self.num_kv_head = model_runner.model_config.get_num_kv_heads(
            get_parallel().attn_tp_size
        )
        self.kv_cache_dtype = model_runner.kv_cache_dtype

        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.runner_ids = model_runner.runner_ids

        self.use_mla = model_runner.model_config.attention_arch == AttentionArch.MLA

        self.dcp_world_size = get_parallel().attn_dcp_size
        self.mla_decode_backend = resolve_aiter_mla_decode_backend(
            envs.SGLANG_AITER_MLA_DECODE_BACKEND.get(),
            use_mla=self.use_mla,
            input_dtype=self.input_dtype,
            dcp_world_size=self.dcp_world_size,
            qk_rope_head_dim=(
                model_runner.model_config.qk_rope_head_dim if self.use_mla else 0
            ),
        )
        self.use_mla_dcp_asm = (
            self.use_mla
            and self.dcp_world_size > 1
            and self.mla_decode_backend == "asm"
        )
        self.mla_verify_backend = envs.SGLANG_AITER_MLA_VERIFY_BACKEND.get().lower()
        if self.mla_verify_backend not in ("gluon", "asm"):
            raise ValueError(
                "SGLANG_AITER_MLA_VERIFY_BACKEND must be 'gluon' or 'asm', "
                f"got {self.mla_verify_backend!r}"
            )
        self._cprr_launch_logged = False
        # fast_mode / intra_batch_mode for the cp verify schedule. Not the
        # module defaults: those size reduce_partial_map at 65536 entries
        # instead of 1276, and mla_decode_fwd then asks for a 64 GiB logits
        # buffer.
        self.cprr_fast_mode = True
        self.cprr_intra_batch_mode = False
        gathered_heads = self.num_head * self.dcp_world_size
        self.cprr_kernel_heads = _asm_cprr_kernel_heads(
            gathered_heads, self.num_draft_tokens or 1
        )

        # Get v_head_dim based on model type
        if self.use_mla:
            # For MLA models, get v_head_dim from model config
            self.v_head_dim = model_runner.model_config.v_head_dim
        elif hasattr(model_runner.token_to_kv_pool, "get_v_head_dim"):
            # For hybrid models (Mamba+attention, GDN, Kimi linear),
            # layer_id=0 may not be a full attention layer
            self.v_head_dim = model_runner.token_to_kv_pool.get_v_head_dim()
        else:
            self.v_head_dim = model_runner.token_to_kv_pool.get_value_buffer(0).shape[
                -1
            ]

        # The extended paths describe the target model,
        # so a draft worker's backend keeps the default paths.
        self.mla_fp8_prefill_extended = (
            self.use_mla
            and _use_fp8_prefill_attn
            and not model_runner.is_draft_worker
            and _uses_extended_mla_fp8_prefill(model_runner.model_config.hf_config)
        )
        # mla_reduce_v1 covers _MLA_REDUCE_V1_HEADS (plus AITER-reported shapes on the extended paths);
        # other head counts pad up, or fall back to flash_attn_varlen_func.
        self.fp8_prefill_num_head = (
            self.check_fp8_prefill_num_head(
                num_head=self.num_head,
                num_kv_head=self.num_kv_head,
                v_head_dim=self.v_head_dim,
                ask_aiter=self.mla_fp8_prefill_extended,
            )
            if self.use_mla
            else None
        )
        self.use_fp8_prefill_attn = (
            _use_fp8_prefill_attn and self.fp8_prefill_num_head is not None
        )
        if _use_gfx1250_fp8_prefill_attn and self.use_mla:
            _check_gfx1250_fp8_prefill_attn_aiter()
        # Padding is only offered at GQA ratio 1, so the kv side takes the same
        # delta and the ratio the PS metadata is built for stays put.
        self.fp8_prefill_num_kv_head = self.num_kv_head + (
            (self.fp8_prefill_num_head or self.num_head) - self.num_head
        )
        # forward_mha discovers pack_prefix_chunk_kv dynamically;
        # expose it only where prefix chunks can run the asm fp8 prefill on a bf16 model.
        if not (
            self.mla_fp8_prefill_extended
            and self.use_fp8_prefill_attn
            and self.input_dtype == torch.bfloat16
        ):
            self.pack_prefix_chunk_kv = None
        if self.use_fp8_prefill_attn and self.fp8_prefill_num_head != self.num_head:
            logger.info(
                f"aiter asm fp8 MLA prefill pads {self.num_head} query heads to "
                f"{self.fp8_prefill_num_head}; mla_reduce_v1 has no "
                f"{self.num_head}-head instantiation at head_dim {self.v_head_dim}."
            )

        # Parse constants
        self.skip_prefill = skip_prefill

        max_bs = model_runner.req_to_token_pool.size

        if kv_indptr_buf is None:
            self.kv_indptr = torch.zeros(
                (max_bs + 1,), dtype=torch.int32, device=model_runner.device
            )
        else:
            self.kv_indptr = kv_indptr_buf

        self.kv_last_page_len = torch.ones(
            (max_bs,), dtype=torch.int32, device=model_runner.device
        )
        self.qo_indptr = torch.zeros(
            (max_bs + 1,), dtype=torch.int32, device=model_runner.device
        )
        # qo_indptr for the unified-attn decode path (q_len == 1 per request)
        # is always arange(0, bs+1); precompute once to avoid a per-step cumsum.
        self.qo_indptr_unified_decode = torch.arange(
            0, max_bs + 1, dtype=torch.int32, device=model_runner.device
        )
        self.mask_indptr = torch.zeros(
            (max_bs + 1,), dtype=torch.int64, device=model_runner.device
        )
        self._kv_indices_scratch: Optional[torch.Tensor] = None
        self._arange_buf: Optional[torch.Tensor] = None

        # Create prefill indices updater
        if not skip_prefill:
            self.indices_updater_prefill = AiterIndicesUpdaterPrefill(
                model_runner, self
            )
            if self.use_mla:
                self.mla_indices_updater_prefill = AiterMlaIndicesUpdaterPrefill(
                    model_runner, self
                )

        # Pool refs — captured at construction so they survive deletion of the
        # corresponding ForwardBatch fields.
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.runner_ids = model_runner.runner_ids
        self.max_kv_len = self.req_to_token_pool.row_width
        self.max_num_pages = (self.max_kv_len + self.page_size - 1) // self.page_size
        self.gfx1250_mla_asm_decode = self._init_gfx1250_mla_asm_decode(model_runner)

        # sliding window attention. Resolve the SWA pool rather than reading it
        # straight off the active pool: a frozen-KV MTP draft worker's active
        # pool is its own draft pool, but its draft path reads target KV, so the
        # SWA mapping must still come from the target allocator.
        self.swa_kv_pool = resolve_window_kv_pool(model_runner)
        # The window id space of that pool, which these reads map through.
        self.swa_space = resolve_window_id_space(model_runner, self.swa_kv_pool)
        self.use_sliding_window_kv_pool = (
            self.swa_kv_pool is not None
            and self.swa_kv_pool.layer_router.routes_to(IdSpaceKind.SLIDING_WINDOW)
        )
        self.use_aiter_triton_mla_decode = False

        # Detect SHUFFLE 5D ("vectorized") KV cache layout. When active
        # we (a) skip the launch_reshape_and_cache_flash shortcut and always go
        # through `set_kv_buffer` (which dispatches to the 5D Triton writer),
        # and (b) route the decode attention through pa_decode_gluon (see the
        # corresponding branch in forward_decode), since unified_attention's
        # 4D `.view(-1, page, H, D)` cannot be applied to a 5D pool.
        self.kv_cache_is_vectorized_5d = _kv_cache_is_vectorized_5d(
            model_runner.token_to_kv_pool
        )
        _require_untranslated_storage(model_runner.token_to_kv_pool, self.swa_kv_pool)

        if self.use_sliding_window_kv_pool:
            self.use_triton_unified_attention = True
        else:
            self.use_triton_unified_attention = get_bool_env_var(
                "SGLANG_USE_AITER_UNIFIED_ATTN"
            )
        # Deterministic mode allows aiter decode only for the paged_attention_ragged
        # path and aiter prefill only for the batch prefill path; the unified-attention
        # and 5D-pool kernels are not verified batch-invariant.
        if get_exec().deterministic.enable_deterministic_inference and (
            self.use_triton_unified_attention or self.kv_cache_is_vectorized_5d
        ):
            raise ValueError(
                "Deterministic inference supports aiter attention only with the "
                "default paged KV cache: not with sliding-window models, "
                "SGLANG_USE_AITER_UNIFIED_ATTN or a vectorized 5D KV cache layout."
            )

        # Deterministic mode: AITER batch prefill's output depends on max_seqlen_q (it
        # sizes the launch, and 1 selects a non-causal mask), so every call gets the
        # same value, one that covers any extend: at most one chunk.
        self.deterministic_prefill_max_q = None
        # Deterministic mode: MLA decode gets a fixed KV split count, since aiter's own
        # pick follows the batch size and total KV length. Not under speculative
        # decoding, where deterministic mode keeps the target off aiter decode and a
        # draft on aiter keeps aiter's own splits.
        self.deterministic_mla_kv_splits = (
            _DETERMINISTIC_MLA_KV_SPLITS
            if get_exec().deterministic.enable_deterministic_inference
            and get_spec().speculative_algorithm is None
            else None
        )
        if self.deterministic_mla_kv_splits is not None:
            # Chosen once here, so normal-mode decode runs main's lookup unchanged.
            self._kernel_num_kv_splits = self._fixed_kernel_num_kv_splits
        if get_exec().deterministic.enable_deterministic_inference:
            self._reject_deterministic_fp8_kv_prefill(
                getattr(model_runner, "prefill_attention_backend_str", None),
                self.kv_cache_dtype,
            )
            chunk = get_schedule().chunked_prefill_size
            self.deterministic_prefill_max_q = (
                chunk if chunk is not None and chunk > 0 else self.max_kv_len
            )

        # Decode metadata format. unified_attention and pa_decode_gluon (the
        # SHUFFLE 5D decode kernel) both read kv_indices as a 2-D
        # (bs, max_num_pages) page table; the remaining decode kernels
        # read flat per-token kv_indices addressed through kv_indptr.
        self.decode_uses_page_table = (
            self.use_triton_unified_attention or self.kv_cache_is_vectorized_5d
        )

        # When topk == 1 the EAGLE draft chain is linear, so target_verify's
        # mask reduces to pure causal and can go through unified_attention
        # instead of the legacy triton extend_attention_fwd. Gated on non-MLA
        # (MLA has its own verify path) and env var for opt-out.
        self._use_unified_verify = (
            self.use_triton_unified_attention
            and not self.use_mla
            and self.topk == 1
            and get_bool_env_var("SGLANG_AITER_UNIFIED_VERIFY", "1")
        )
        # Draft-extend only (prefill/target verify keep their kernels). Read the
        # eagle topk from the spec config: the registry builds this backend with the
        # default topk=1, so self.topk is 1 even when the server runs topk > 1.
        # topk > 1 stays on the CK path; the vectorized 5D KV layout keeps its own
        # forward_extend_vectorized_5d path (unified_attention reads it as a plain
        # page table and would mix token positions).
        draft_extend_topk = getattr(get_spec(), "speculative_eagle_topk", None)
        self._use_unified_draft_extend = (
            not self.use_mla
            and not self.kv_cache_is_vectorized_5d
            and envs.SGLANG_AITER_UNIFIED_DRAFT_EXTEND.get()
            and (draft_extend_topk is None or int(draft_extend_topk) <= 1)
        )
        if self._use_unified_draft_extend:
            logger.info("Aiter draft extend uses unified_attention (topk<=1).")

        # Muse Spark TP8 shapes on gfx950: head_dim 64, GQA 8, SWA KV pool, unified
        # Triton attention. Extend and target verify take the Muse fast paths below
        # (each behind its own SGLANG_ROCM_MUSE_* switch); decode is unchanged.
        # Muse Spark's attention shapes (GQA 8, head_dim 64, sliding window); other models with the
        # same shapes (gpt-oss) keep the generic paths.
        self.use_muse_attention_paths = (
            _muse_gfx95_like()
            and getattr(model_runner.model_config.hf_config, "model_type", None)
            in ("muse_spark", "muse_spark_text")
            and not self.use_mla
            and self.use_triton_unified_attention
            and self.use_sliding_window_kv_pool
            and not self.kv_cache_is_vectorized_5d
            and self.head_dim == 64
            and self.num_head == 8 * self.num_kv_head
        )
        # Muse: CK prefill keeps the configured paging (4D KV and a block table); other models keep
        # the token-level page table, whose kernels every pinned CK supports.
        self._muse_ck_block_prefill = (
            self.use_muse_attention_paths and self.page_size > 1
        )
        # Read once by Scheduler.init_overlap (decide_needs_cpu_seq_lens). Under
        # DFLASH a decode step reaches this backend only as TARGET_VERIFY, whose
        # unified-verify metadata is built from device seq_lens and sized by
        # self.max_kv_len, so the FutureMap's per-step seq_lens D2H (on HIP a host
        # Event.synchronize behind the previous step's accept) buys nothing; the
        # DFLASH worker plans from its host reservation bound (nxt_kv_lens_cpu).
        # Extend batches keep their scheduler-built host lengths either way.
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        if (
            self.use_muse_attention_paths
            and self._use_unified_verify
            and self.dcp_world_size <= 1
            and not get_schedule().enable_mixed_chunk
            and not get_parallel().attn_dp_enabled
            and SpeculativeAlgorithm.from_string(
                get_spec().speculative_algorithm
            ).is_dflash()
            and get_bool_env_var("SGLANG_AITER_SYNC_FREE_VERIFY_LENS", "1")
        ):
            self.needs_cpu_seq_lens = False
        self.muse_reuse_extend_metadata = (
            self.use_muse_attention_paths
            and envs.SGLANG_ROCM_MUSE_REUSE_EXTEND_METADATA.get()
        )
        self.muse_reuse_verify_lengths = (
            self.use_muse_attention_paths
            and self._use_unified_verify
            and envs.SGLANG_ROCM_MUSE_REUSE_VERIFY_LENGTHS.get()
        )
        # Muse unified verify sizes from its page table and the GPU seq_lens, so spec-v2 can skip the per-step
        # seq_lens_cpu D2H; with it the scheduler blocks on the verify before launching the draft (~1 ms idle).
        if (
            self.use_muse_attention_paths
            and self._use_unified_verify
            and envs.SGLANG_ROCM_MUSE_SYNC_FREE_VERIFY.get()
        ):
            self.needs_cpu_seq_lens = False
        self.muse_extend_fp8_q = (
            self.use_muse_attention_paths and envs.SGLANG_ROCM_MUSE_EXTEND_FP8_Q.get()
        )
        self.muse_extend_gluon = (
            self.muse_extend_fp8_q
            and muse_extend_attention is not None
            and is_gfx95_supported()
            and envs.SGLANG_ROCM_MUSE_EXTEND_GLUON.get()
        )
        self._muse_extend_fp8_logged = False
        self._muse_extend_tlx_logged = False
        # sliding-layer extend on the Gluon kernel's window variant (FP8 Q like the full layers)
        self.muse_extend_swa_gluon = (
            bool(self.muse_extend_gluon)
            and envs.SGLANG_ROCM_MUSE_EXTEND_SWA_GLUON.get()
        )
        # gfx1250: Triton port of the Gluon extend for full and sliding layers.
        self.muse_extend_gfx1250 = (
            self.muse_extend_fp8_q
            and muse_extend_attention_gfx1250 is not None
            and envs.SGLANG_ROCM_MUSE_GFX1250_EXTEND.get()
            and is_gfx1250_supported()
        )
        self.muse_extend_fly_gfx1250 = (
            self.muse_extend_gfx1250
            and muse_extend_attention_fly_gfx1250 is not None
            and envs.SGLANG_ROCM_MUSE_GFX1250_EXTEND_FLY.get()
        )
        # full layers on the FlyDSL extend kernel
        self.muse_extend_fly = (
            bool(self.muse_extend_gluon)
            and muse_extend_attention_fly is not None
            and envs.SGLANG_ROCM_MUSE_EXTEND_FLYDSL.get()
        )
        # full layers on the TLX extend kernel (ahead of FlyDSL)
        self.muse_extend_tlx = (
            bool(self.muse_extend_gluon)
            and muse_extend_tlx is not None
            and envs.SGLANG_ROCM_MUSE_EXTEND_TLX.get()
        )
        # gfx950-only kernels: on gfx1250 the FlyDSL compiles stall decode graph capture,
        # and the vendored TLX decode targets gfx950
        gfx950_only_verify = ("full_fly", "full_tlx", "full_fly_bal", "swa_fly")
        self.muse_verify_kernels = frozenset(
            name
            for name, env in (
                ("swa_splitkv", envs.SGLANG_ROCM_MUSE_VERIFY_SWA_SPLITKV),
                ("swa_gqa", envs.SGLANG_ROCM_MUSE_VERIFY_SWA_GQA),
                ("full_v2", envs.SGLANG_ROCM_MUSE_VERIFY_FULL_V2),
                ("full_v2_fp8", envs.SGLANG_ROCM_MUSE_VERIFY_FP8),
                ("full_fly", envs.SGLANG_ROCM_MUSE_VERIFY_FLYDSL),
                ("full_tlx", envs.SGLANG_ROCM_MUSE_VERIFY_TLX),
                ("full_fly_bal", envs.SGLANG_ROCM_MUSE_VERIFY_BALANCED),
                ("swa_fly", envs.SGLANG_ROCM_MUSE_VERIFY_SWA_FLYDSL),
                ("full_gqa", envs.SGLANG_ROCM_MUSE_VERIFY_FULL_GQA),
            )
            if self.use_muse_attention_paths
            and self._use_unified_verify
            and env.get()
            and (name not in gfx950_only_verify or is_gfx95_supported())
        )
        if self.use_muse_attention_paths:
            logger.info(
                "Muse Spark attention paths: reuse_extend_metadata=%s "
                "reuse_verify_lengths=%s extend_fp8_q=%s verify_kernels=%s",
                self.muse_reuse_extend_metadata,
                self.muse_reuse_verify_lengths,
                self.muse_extend_fp8_q,
                sorted(self.muse_verify_kernels),
            )

        # aiter kernel related initialization
        self.max_num_partitions = (
            self.max_kv_len + _AITER_PARTITION_SIZE_ROCM - 1
        ) // _AITER_PARTITION_SIZE_ROCM
        self._decode_partition_buckets = self._build_decode_partition_buckets()
        if len(self._decode_partition_buckets) > 1:
            logger.info(
                "aiter decode partition buckets (label, max_seq_len, partitions): %s",
                self._decode_partition_buckets,
            )

        nbyes_per_qo_elem = torch.finfo(torch.float32).bits // 8

        if self._uses_paged_ragged_decode():
            self.workspace_buffer = torch.empty(
                (max_bs * self.num_head * self.max_num_partitions * self.head_dim)
                * nbyes_per_qo_elem
                + 2 * (max_bs * self.num_head * self.max_num_partitions) * 4,
                dtype=torch.uint8,
                device=self.device,
            )

        self.q_scale = self.k_scale = self.v_scale = torch.tensor(
            [1.0], dtype=torch.float32
        ).to(self.device)

        self.logits_soft_cap = 0.0

        self.forward_metadata: ForwardMetadata = None

        if self.use_mla:
            _mla_low_head_repeat = (4, 8)
            _mla_low_head_zero_pad = (12,)
            _valid_heads = (
                self.num_head in _mla_low_head_repeat
                or self.num_head in _mla_low_head_zero_pad
                or (self.num_head % 16 == 0 and 16 <= self.num_head <= 128)
            )
            may_run_mla_decode = self.may_run_mla_decode_kernel(
                decode_attention_backend=model_runner.decode_attention_backend_str,
                speculative_algorithm=get_spec().speculative_algorithm,
                speculative_attention_mode=get_spec().speculative_attention_mode,
            )
            # _mla_decode_fwd_with_head_pad brings any count below 16 up to it,
            # by repetition when it divides 16 and by tiling otherwise.
            _pad_heads_to_16 = self.num_head < 16
            assert (
                self.dcp_world_size > 1
                or _valid_heads
                or _pad_heads_to_16
                or not may_run_mla_decode
            ), (
                f"Aiter MLA supports num_head of 4, 8, 12, or multiples of 16 "
                f"in [16, 128].\n"
                f"Provided {self.num_head} number of heads.\n"
                "Try adjusting tensor_parallel_size value, or run decode on "
                "another backend (--decode-attention-backend)."
            )

            self.num_head_padded = 16 if self.num_head < 16 else self.num_head
            if self.num_head in _mla_low_head_repeat:
                self.head_pad_mode = "repeat"
                self.head_repeat_factor = 16 // self.num_head
            elif self.num_head in _mla_low_head_zero_pad:
                self.head_pad_mode = "zero"
                self.head_repeat_factor = 1
            else:
                self.head_pad_mode = "none"
                self.head_repeat_factor = 1

            _gathered_num_head = self.num_head * self.dcp_world_size
            self.mla_kernel_num_head_padded = (
                16 if _gathered_num_head < 16 else _gathered_num_head
            )

            self.attn_dp_enabled = is_dp_attention_enabled()
            self.qo_indptr_ = torch.zeros(
                (max_bs + 1,), dtype=torch.int32, device=model_runner.device
            )
            global _use_mla_ps_kernel, fast_mode, intra_batch_mode

            # fake-nps (fast_mode False, intra_batch_mode True) picks aiter's
            # v1_0 scheduler, which folds these counts to 16 while the gfx950
            # fp8 launch does not. Both sides must fold alike or the kernel
            # faults. At 16 neither folds, so fake-nps is correct there.
            if self.mla_kernel_num_head_padded in (32, 64, 128):
                fast_mode = True
                intra_batch_mode = False

            # current persist a16w16 mla_decode kernel does not support head_num = 128
            # need to fall back to non-persist
            # only use mla_ps_kernel when fp8 kv_cache
            # for non-fp8 kv_cache on tp8, use non-persist kernel to avoid performance degradation
            # head_num=16 (tp8 perf issue), head_num=128 (unsupported, like tp1 or tp8 with --attn-dp-size 8)
            # Native 16-head persist is slow on TP8; keep disabled unless zero-pad
            # (e.g. Kimi K3 h12 -> qh16) where persist ASM is the fast path.
            if (
                (self.mla_kernel_num_head_padded == 16 and self.head_pad_mode != "zero")
                or self.mla_kernel_num_head_padded == 128
            ) and self.kv_cache_dtype is not fp8_dtype:
                _use_mla_ps_kernel = False
                fast_mode = False
                intra_batch_mode = False
            # The persistent kernel's work split follows the batch (and aiter swaps it
            # for the split-KV kernel above a batch size), so deterministic mode runs
            # the split-KV kernel with a fixed split count.
            if self.deterministic_mla_kv_splits is not None:
                if may_run_mla_decode:
                    _check_deterministic_mla_decode(
                        num_head=self.num_head,
                        kernel_num_head_padded=self.mla_kernel_num_head_padded,
                        input_dtype=self.input_dtype,
                        kv_cache_dtype=self.kv_cache_dtype,
                    )
                _use_mla_ps_kernel = False
                fast_mode = False
                intra_batch_mode = False
            # Batches on SGLANG_AITER_MLA_DECODE_BACKEND=triton do not read
            # SGLANG_AITER_MLA_GLUON or SGLANG_AITER_MLA_PERSIST.
            if is_gfx1250_supported():
                self.use_aiter_triton_mla_decode = self.mla_decode_backend == "triton"
                logger.info(
                    "aiter gfx1250 Triton MLA decode is %s",
                    (
                        f"enabled (page size {self.page_size}, kernel block "
                        f"size {triton_mla_block_size(self.page_size)})"
                        if self.use_aiter_triton_mla_decode
                        else "disabled (SGLANG_AITER_MLA_DECODE_BACKEND=asm "
                        "selects the page-64 ASM MLA decode)"
                        if self.gfx1250_mla_asm_decode
                        else "disabled (SGLANG_AITER_MLA_DECODE_BACKEND resolved "
                        f"to {self.mla_decode_backend!r}; auto picks triton "
                        "with bf16 activations, no DCP, qk_rope_head_dim > 0)"
                    ),
                )
            # aiter's mla_gluon asserts gfx950, so the gfx950 PS switch and
            # capability log below do not apply on gfx1250.
            elif self.head_pad_mode == "zero" and self.kv_cache_dtype == fp8_dtype:
                # Disable ps only when gluon kernel is selected to avoid falling
                # back to incorrect aiter kernel
                if (
                    prefer_mla_gluon_decode(
                        head_pad_mode=self.head_pad_mode,
                        num_head=self.num_head,
                        kv_cache_dtype=self.kv_cache_dtype,
                    )
                    and not self._asm_ps_supports_decode_and_verify()
                ):
                    _use_mla_ps_kernel = False
                    fast_mode = False
                    intra_batch_mode = False
                log_mla_gluon_capability(logger)

            use_any_mla_persist = _use_mla_ps_kernel or self.use_mla_dcp_asm
            self.max_split_per_batch = 32 if use_any_mla_persist else None

            if self.num_draft_tokens is None and use_any_mla_persist:
                self.max_split_per_batch = 64

            # When the env var is on, aiter plans the KV splits. The default
            # scheduler gives every request ceil(num_cu / batch_size) splits.
            # It ignores the KV length. That clamp is inside the kernel, so no
            # host value lifts it. The v1_2 scheduler sizes the count from the
            # workload. A max_split_per_batch of -1 selects its auto branch.
            #
            # Under DCP the cp verify route already runs the v1_2 scheduler:
            # make_mla_decode_meta_data_buffer takes cprr_fast_mode and
            # cprr_intra_batch_mode instead. There only the -1 has an effect.
            self.use_mla_auto_kv_splits = (
                use_any_mla_persist and envs.SGLANG_AITER_MLA_AUTO_KV_SPLITS.get()
            )
            if self.use_mla_auto_kv_splits:
                logger.info(
                    "aiter MLA: aiter plans the KV splits "
                    "(SGLANG_AITER_MLA_AUTO_KV_SPLITS=1)"
                )
                fast_mode = True
                intra_batch_mode = False
                self.max_split_per_batch = -1

            self.fix_max_split_per_batch = self.max_split_per_batch

    def pad_heads(self, x: torch.Tensor, padded: int) -> torch.Tensor:
        num_head = x.shape[1]
        reps = -(-padded // num_head)  # ceil(padded / num_head)
        return x.repeat(1, reps, 1)[:, :padded, :].contiguous()

    def check_fp8_prefill_num_head(
        self,
        *,
        num_head: int,
        num_kv_head: int,
        v_head_dim: int,
        ask_aiter: bool = False,
    ) -> Optional[int]:
        # None means no asm fp8 prefill head count fits: fall back to aiter fa.
        supported = _MLA_REDUCE_V1_HEADS.get(v_head_dim, frozenset())
        if num_head in supported or (
            ask_aiter
            and _aiter_has_mla_reduce_v1_instance(
                num_head=num_head, head_dim=v_head_dim
            )
        ):
            return num_head
        if num_head != num_kv_head:
            return None
        larger = [h for h in supported if h > num_head]
        return min(larger) if larger else None

    def may_run_mla_decode_kernel(
        self,
        *,
        decode_attention_backend: Optional[str],
        speculative_algorithm: Optional[str],
        speculative_attention_mode: str,
    ) -> bool:
        """Decode whether aiter backend will invoke mla_decode_fwd"""
        if decode_attention_backend == "aiter":
            return True
        return (
            speculative_algorithm is not None
            and speculative_attention_mode == "prefill"
        )

    def _get_aiter_paged_ragged_kv_cache_dtype(self) -> str:
        """``kv_cache_dtype`` string for ``paged_attention_ragged`` (aiter ``pa/pa_ragged.py``).

        **Behavior change:** we no longer upcast FP8 KV to the activations dtype for this decode path.
        Paged K/V stay in native FP8 storage; we pass ``\"fp8_e4m3\"`` so the kernel dequants on read
        (``k_scale`` / ``v_scale``) instead of widening the cache to bf16/fp16 for ``\"auto\"``.

        **Context (short):** aiter accepts ``auto`` / ``fp8`` / ``fp8_e4m3`` only (not ``fp8_e5m2``).
        On HIP, ``configure_kv_cache_dtype`` maps CLI ``fp8_e5m2`` and ``fp8_e4m3`` to ``fp8_dtype``;
        return ``\"fp8_e4m3\"`` when ``self.kv_cache_dtype == fp8_dtype``, else ``\"auto\"``.
        """
        if self.kv_cache_dtype != fp8_dtype:
            return "auto"
        return "fp8_e4m3"

    def _quantize_q_fp8(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantize ``q`` to fp8 with the static q scale.

        Returns ``(q_fp8, q_descale)``; ``q_descale`` must be passed as the
        attention kernel's ``q_descale``. The KV cache ``k_scale`` is calibrated
        for K, not q, so it cannot stand in for q's scale. The quant kernel
        saturates, whereas ``.to(fp8)`` turns out-of-range values into NaN on
        e4m3fnuz. ``q`` is often a strided view into the fused qkv output, and
        the quant kernel reads its input as contiguous rows.
        """
        q_fp8, _ = scaled_fp8_quant(
            q.reshape(q.shape[0], -1).contiguous(), self.q_scale
        )
        return q_fp8.view(q.shape), self.q_scale

    def _written_kv_fp8(
        self, layer: RadixAttention, loc: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The fp8 K and V this forward wrote at ``loc``, read back from the
        layer's cache as ``(tokens, heads, head_dim)``, in either layout."""
        if self.kv_cache_is_vectorized_5d:
            kv = self.kv_layers.layer(layer.layer_id)
            index = kv.view_layer_id - kv.view.start_layer
            k, v = launch_gather_shuffle_5d_to_linear(
                kv.view.k_buffer[index], kv.view.v_buffer[index], loc
            )
            return k.view(fp8_dtype), v.view(fp8_dtype)
        k_cache, v_cache = self.kv_layers.read(layer.layer_id).kv()
        # uint8 view: index_select is not implemented for fp8.
        k = k_cache.view(torch.uint8).index_select(0, loc).view(fp8_dtype)
        v = v_cache.view(torch.uint8).index_select(0, loc).view(fp8_dtype)
        return (
            k.view(-1, layer.tp_k_head_num, layer.qk_head_dim),
            v.view(-1, layer.tp_v_head_num, layer.v_head_dim),
        )

    def _uses_aiter_triton_mla_decode(
        self, forward_mode: ForwardMode, spec_info: Optional[SpecInput]
    ) -> bool:
        """Per batch: single-token, non-speculative decode when
        use_aiter_triton_mla_decode holds (gfx1250); other batches take the
        existing MLA decode dispatch.

        Draft decode is DECODE with spec_info. Its KV is one row per topk branch
        and the length includes the draft step, which a per-request page table
        and seq_lens cannot describe.
        """
        if (
            self.use_aiter_triton_mla_decode
            and spec_info is not None
            and forward_mode.is_decode()
        ):
            print_info_once(
                "aiter gfx1250: draft decode batches skip the aiter Triton MLA decode"
            )
        return (
            self.use_aiter_triton_mla_decode
            and spec_info is None
            and forward_mode.is_decode()
        )

    def _use_mla_decode_persist_metadata(self) -> bool:
        """Persist MLA metadata for non-DCP PS decode, or DCP ASM decode.

        Matches main's ``_use_mla_ps_kernel and dcp_world_size <= 1`` when ASM
        is off. DCP ASM needs the same buffers with fast_mode scheduling.
        The gfx1250 ASM decode builds its own page table and needs neither.
        """
        if self.gfx1250_mla_asm_decode:
            return False
        return (_use_mla_ps_kernel and self.dcp_world_size <= 1) or (
            self.use_mla_dcp_asm and self.dcp_world_size > 1
        )

    def _mla_decode_metadata_modes(self) -> tuple[bool, bool]:
        if self.use_mla_dcp_asm and self.dcp_world_size > 1:
            # Match the AITER/vLLM DCP path: persistent scheduling with the
            # gathered-head tensor folded internally to qh16.
            return True, False
        return fast_mode, intra_batch_mode

    def make_mla_decode_meta_data_buffer(
        self,
        max_seqlen_qo,
        batch_size,
        *,
        metadata_fast_mode: Optional[bool] = None,
        metadata_intra_batch_mode: Optional[bool] = None,
        nhead_override: Optional[int] = None,
        max_split_per_batch: Optional[int] = None,
    ):
        """Allocate the PS work-schedule buffers, sized for nhead_override."""
        # Under DCP this is the gathered head count (num_head * dcp_world_size);
        # equals num_head_padded when DCP is off.
        nhead = (
            self.mla_kernel_num_head_padded
            if nhead_override is None
            else nhead_override
        )
        dtype = self.kv_cache_dtype

        # The auto count is -1, which this min() would turn into a real cap.
        if self.attn_dp_enabled and not self.use_mla_auto_kv_splits:
            gpu = torch.cuda.current_device()
            device_properties = torch.cuda.get_device_properties(gpu)
            cu_num = device_properties.multi_processor_count
            self.max_split_per_batch = min(
                (cu_num + batch_size - 1) // batch_size, self.fix_max_split_per_batch
            )

        metadata_fast_mode = (
            fast_mode if metadata_fast_mode is None else metadata_fast_mode
        )
        metadata_intra_batch_mode = (
            intra_batch_mode
            if metadata_intra_batch_mode is None
            else metadata_intra_batch_mode
        )

        (
            (work_meta_data_size, work_meta_data_type),
            (work_indptr_size, work_indptr_type),
            (work_info_set_size, work_info_set_type),
            (reduce_indptr_size, reduce_indptr_type),
            (reduce_final_map_size, reduce_final_map_type),
            (reduce_partial_map_size, reduce_partial_map_type),
        ) = get_mla_metadata_info_v1(
            batch_size,
            max_seqlen_qo,
            nhead,
            dtype,
            dtype,
            is_sparse=False,
            fast_mode=metadata_fast_mode,
            num_kv_splits=self.max_split_per_batch,
            intra_batch_mode=metadata_intra_batch_mode,
            **(
                {}
                if max_split_per_batch is None
                else {"max_split_per_batch": max_split_per_batch}
            ),
        )

        # aiter implementation
        # the tensor's meaning please refer aiter/ops/attention.py
        work_metadata = torch.empty(
            work_meta_data_size, dtype=work_meta_data_type, device="cuda"
        )
        work_indptr = torch.empty(
            work_indptr_size, dtype=work_indptr_type, device="cuda"
        )
        work_info_set = torch.empty(
            work_info_set_size,
            dtype=work_info_set_type,
            device="cuda",
        )
        reduce_indptr = torch.empty(
            reduce_indptr_size, dtype=reduce_indptr_type, device="cuda"
        )
        reduce_final_map = torch.empty(
            reduce_final_map_size, dtype=reduce_final_map_type, device="cuda"
        )
        reduce_partial_map = torch.empty(
            reduce_partial_map_size, dtype=reduce_partial_map_type, device="cuda"
        )

        return (
            work_metadata,
            work_indptr,
            work_info_set,
            reduce_indptr,
            reduce_final_map,
            reduce_partial_map,
        )

    def make_mla_meta_data(
        self,
        qo_indptr,
        kv_indptr,
        kv_last_page_len,
        work_metadata,
        work_info_set,
        work_indptr,
        reduce_indptr,
        reduce_final_map,
        reduce_partial_map,
        max_q_len,
        fast_mode,
        max_split_per_batch,
        intra_batch_mode,
        is_cp_round_robin=False,
        nhead_override=None,
    ):
        nhead_kv = 1
        page_size = self.page_size
        dtype = self.kv_cache_dtype
        nhead = (
            self.mla_kernel_num_head_padded
            if nhead_override is None
            else nhead_override
        )

        get_mla_metadata_v1(
            qo_indptr,
            kv_indptr,
            kv_last_page_len,
            nhead // nhead_kv,
            nhead_kv,
            False,
            work_metadata,
            work_info_set,
            work_indptr,
            reduce_indptr,
            reduce_final_map,
            reduce_partial_map,
            kv_granularity=max(page_size, 16),
            max_seqlen_qo=max_q_len,
            uni_seqlen_qo=max_q_len,
            fast_mode=fast_mode,
            max_split_per_batch=max_split_per_batch,
            intra_batch_mode=intra_batch_mode,
            is_cp_round_robin=is_cp_round_robin,
            dtype_q=dtype,
            dtype_kv=dtype,
        )

    @property
    def _prefill_qlen_granularity(self) -> int:
        """Query rows per scheduling unit: one tile's worth, divided across the
        query heads the kernel processes together."""
        return _PREFILL_TILE_Q // (
            self.fp8_prefill_num_head // self.fp8_prefill_num_kv_head
        )

    def make_mla_prefill_ps_meta_data_buffer(
        self, batch_size: int, max_qlen: int, qlen_granularity: int
    ):
        (
            (work_meta_data_size, work_meta_data_type),
            (work_indptr_size, work_indptr_type),
            (work_info_size, work_info_type),
            (reduce_indptr_size, reduce_indptr_type),
            (reduce_final_map_size, reduce_final_map_type),
            (reduce_partial_map_size, reduce_partial_map_type),
        ) = get_ps_metadata_info_v1(
            batch_size=batch_size,
            num_head_k=self.fp8_prefill_num_kv_head,
            max_qlen=max_qlen,
            qlen_granularity=qlen_granularity,
        )

        device = self.device
        work_metadata_ptrs = torch.empty(
            work_meta_data_size, dtype=work_meta_data_type, device=device
        )
        work_indptr = torch.empty(
            work_indptr_size, dtype=work_indptr_type, device=device
        )
        work_info = torch.empty(work_info_size, dtype=work_info_type, device=device)
        reduce_indptr = torch.empty(
            reduce_indptr_size, dtype=reduce_indptr_type, device=device
        )
        reduce_final_map = torch.empty(
            reduce_final_map_size, dtype=reduce_final_map_type, device=device
        )
        reduce_partial_map = torch.empty(
            reduce_partial_map_size, dtype=reduce_partial_map_type, device=device
        )

        return (
            work_metadata_ptrs,
            work_indptr,
            work_info,
            reduce_indptr,
            reduce_final_map,
            reduce_partial_map,
        )

    def make_mla_prefill_ps_meta_data(
        self,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        seq_lens: torch.Tensor,
        work_metadata: torch.Tensor,
        work_indptr: torch.Tensor,
        work_info: torch.Tensor,
        reduce_indptr: torch.Tensor,
        reduce_final_map: torch.Tensor,
        reduce_partial_map: torch.Tensor,
        is_causal: bool = True,
        need_lse: bool = False,
    ):
        gqa_ratio = self.fp8_prefill_num_head // self.fp8_prefill_num_kv_head
        num_heads_k = self.fp8_prefill_num_kv_head
        qhead_granularity = gqa_ratio
        qlen_granularity = self._prefill_qlen_granularity
        kvlen_granularity = 128
        block_size = 1

        qo_indptr_cpu = qo_indptr.to("cpu", dtype=torch.int32)
        kv_indptr_cpu = kv_indptr.to("cpu", dtype=torch.int32)
        seq_lens_cpu = seq_lens.to("cpu", dtype=torch.int32)

        get_ps_metadata_v1(
            qo_indptr_cpu,
            kv_indptr_cpu,
            seq_lens_cpu,
            gqa_ratio,
            num_heads_k,
            work_metadata,
            work_indptr,
            work_info,
            reduce_indptr,
            reduce_final_map,
            reduce_partial_map,
            qhead_granularity=qhead_granularity,
            qlen_granularity=qlen_granularity,
            kvlen_granularity=kvlen_granularity,
            block_size=block_size,
            is_causal=is_causal,
            need_lse=need_lse,
        )

    # for page size > 1 useful conversion function
    def _transform_table_1_to_real(self, page_table: torch.Tensor) -> torch.Tensor:
        page_size = self.page_size
        if page_size == 1:
            return page_table
        max_seqlen_k = page_table.shape[1]
        strided_indices = torch.arange(
            0, max_seqlen_k, page_size, device=page_table.device, dtype=torch.int32
        )
        return page_table[:, strided_indices] // page_size

    def _build_unified_page_table_from_ragged(
        self,
        kv_flat: torch.Tensor,
        kv_indptr: torch.Tensor,
        bs: int,
        dest_buf: Optional[torch.Tensor] = None,
        swa_dest_buf: Optional[torch.Tensor] = None,
        max_blocks: Optional[int] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Convert ragged token-level KV indices to a dense block page table."""
        page_size = self.page_size
        if max_blocks is None:
            max_blocks = self.max_num_pages

        swa_slot_mapping = None
        swa_page_table = None

        if dest_buf is not None:
            # The scatter kernel fills [0, num_blocks) and loads past that use
            # other=0, so the tail is 0-filled. Under graph replay rows > bs
            # are stale but unified_attention only walks rows [0, bs).
            page_table = dest_buf
        else:
            page_table = torch.zeros(
                bs, max_blocks, dtype=torch.int32, device=self.device
            )

        if self.use_sliding_window_kv_pool:
            swa_slot_mapping = self.swa_kv_pool.full_to_swa_index_mapping.long()

            if swa_dest_buf is not None:
                swa_page_table = swa_dest_buf
            else:
                swa_page_table = torch.zeros(
                    bs, max_blocks, dtype=torch.int32, device=self.device
                )

        BLOCK_SIZE = 1024
        grid = (bs, triton.cdiv(max(max_blocks, 1), BLOCK_SIZE))
        scatter_ragged_to_page_table_kernel[grid](
            kv_flat,
            kv_indptr,
            page_table,
            page_table.stride(0),
            swa_page_table,
            swa_slot_mapping,
            PAGE_SIZE=page_size,
            BLOCK_SIZE=BLOCK_SIZE,
            HAS_SWA=(swa_slot_mapping is not None),
        )

        return page_table, swa_page_table

    def _build_unified_page_table_from_spec(
        self,
        spec_info,
        bs: int,
        dest_buf: Optional[torch.Tensor] = None,
        swa_dest_buf: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Build the graph-stable block page table used by unified_attention."""
        return self._build_unified_page_table_from_ragged(
            spec_info.kv_indices,
            spec_info.kv_indptr,
            bs,
            dest_buf=dest_buf,
            swa_dest_buf=swa_dest_buf,
        )

    def _build_verify_unified_metadata(
        self,
        bs: int,
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        draft_num: int,
        page_table_dest: Optional[torch.Tensor] = None,
        swa_page_table_dest: Optional[torch.Tensor] = None,
    ):
        """Build the 2D block page_table + qo_indptr for EAGLE target_verify
        through unified_attention. Assumes the new draft K/V have already been
        written by set_kv_buffer, so req_to_token[rp, :seq_lens[i]+draft_num]
        covers both the prefix and the freshly committed draft tokens. Returns
        (page_table, qo_indptr, max_q_len=draft_num).
        """
        device = seq_lens.device
        qo_indptr = self.qo_indptr[: bs + 1]
        qo_indptr[: bs + 1] = torch.arange(
            0,
            (1 + bs) * draft_num,
            step=draft_num,
            dtype=torch.int32,
            device=device,
        )

        page_size = self.page_size
        max_blocks = self.max_num_pages

        swa_slot_mapping = None
        swa_page_table = None

        if page_table_dest is not None:
            page_table = page_table_dest
        else:
            page_table = torch.zeros(bs, max_blocks, dtype=torch.int32, device=device)

        if self.use_sliding_window_kv_pool:
            swa_slot_mapping = self.swa_kv_pool.full_to_swa_index_mapping.long()

            if swa_page_table_dest is not None:
                swa_page_table = swa_page_table_dest
            else:
                swa_page_table = torch.zeros(
                    bs, max_blocks, dtype=torch.int32, device=device
                )

        BLOCK_SIZE = 1024
        grid = (bs, triton.cdiv(max(max_blocks, 1), BLOCK_SIZE))
        scatter_req_to_token_to_page_table_kernel[grid](
            self.req_to_token,
            req_pool_indices,
            seq_lens,
            page_table,
            self.req_to_token.stride(0),
            page_table.stride(0),
            swa_page_table,
            swa_slot_mapping,
            DRAFT_NUM=draft_num,
            PAGE_SIZE=page_size,
            BLOCK_SIZE=BLOCK_SIZE,
            HAS_SWA=(swa_slot_mapping is not None),
        )

        return page_table, qo_indptr, draft_num, swa_page_table

    def _build_extend_unified_page_table(
        self,
        bs: int,
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        batch_max_kv_len: int,
    ):
        """Build the 2D block page_table (+ SWA translation) that
        unified_attention needs for a plain extend/prefill batch. Mirrors the
        target_verify builder with draft_num=0; rows are sized to the batch's own
        longest sequence since extend is never graph-captured."""
        device = seq_lens.device
        page_size = self.page_size
        max_blocks = max((batch_max_kv_len + page_size - 1) // page_size, 1)

        page_table = torch.zeros(bs, max_blocks, dtype=torch.int32, device=device)

        swa_slot_mapping = None
        swa_page_table = None
        if self.use_sliding_window_kv_pool:
            swa_slot_mapping = self.swa_kv_pool.full_to_swa_index_mapping.long()
            swa_page_table = torch.zeros(
                bs, max_blocks, dtype=torch.int32, device=device
            )

        BLOCK_SIZE = 1024
        grid = (bs, triton.cdiv(max_blocks, BLOCK_SIZE))
        scatter_req_to_token_to_page_table_kernel[grid](
            self.req_to_token,
            req_pool_indices,
            seq_lens,
            page_table,
            self.req_to_token.stride(0),
            page_table.stride(0),
            swa_page_table,
            swa_slot_mapping,
            DRAFT_NUM=0,
            PAGE_SIZE=page_size,
            BLOCK_SIZE=BLOCK_SIZE,
            HAS_SWA=(swa_slot_mapping is not None),
        )
        return page_table, swa_page_table

    def _muse_extend_fly(
        self, q, k, v, layer, forward_batch, cache_loc, k_descale, v_descale, sinks
    ):
        """Prefix-free FP8 extend on the gfx1250 FlyDSL kernel, which also stores this step's K/V where the
        ``launch_reshape_and_cache_flash`` path of ``forward_extend`` would and quantizes Q as
        ``_forward_extend_unified`` does; None when that path does not apply."""
        window = 0
        if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
            if layer.sliding_window_size != 2047:
                return None
            window = 2047
        n = q.shape[0]
        k_cache, v_cache = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
        if not (
            self.use_triton_unified_attention
            and self.use_sliding_window_kv_pool
            and not self.kv_cache_is_vectorized_5d
            and not self.use_mla
            and forward_batch.forward_mode == ForwardMode.EXTEND
            and forward_batch.spec_info is None
            and forward_batch.extend_prefix_lens_cpu is not None
            and not any(forward_batch.extend_prefix_lens_cpu)
            and n >= _MUSE_EXTEND_FP8_MIN_Q
            and layer.qk_head_dim == layer.v_head_dim == 64
            and layer.tp_q_head_num == 8 * layer.tp_k_head_num
            and self.page_size in (16, 32, 64, 128)
            and not layer.is_cross_attention
            and sinks is None
            and layer.logit_cap == 0.0
            and q.dtype == torch.bfloat16
            and k_cache.dtype == v_cache.dtype == fp8_dtype == torch.float8_e4m3fn
            and layer.k_scale is None
            and layer.v_scale is None
            and k_descale is self.k_scale
            and v_descale is self.v_scale
            and k_descale.numel() == v_descale.numel() == 1
        ):
            return None
        fm = self.forward_metadata
        if self.muse_reuse_extend_metadata and self.page_size > 1:
            cu_seqlens_q = fm.qo_indptr
            assert cu_seqlens_q is not None
        else:
            cu_seqlens_q = torch.zeros(
                forward_batch.batch_size + 1, dtype=torch.int32, device=q.device
            )
            cu_seqlens_q[1:] = torch.cumsum(
                forward_batch.extend_seq_lens.to(torch.int32), dim=0
            )
        hq, d = layer.tp_q_head_num, layer.v_head_dim
        o = forward_batch._attn_output
        if not (
            o is not None
            and o.dtype == self.input_dtype
            and o.is_contiguous()
            and o.numel() == n * hq * d
        ):
            o = q.new_empty((n, hq * d), dtype=self.input_dtype)
        muse_extend_attention_fly_gfx1250(
            q,
            k.view(n, layer.tp_k_head_num, d),
            v.view(n, layer.tp_v_head_num, d),
            k_cache,
            v_cache,
            cache_loc,
            self.swa_kv_pool.full_to_swa_index_mapping
            if layer.sliding_window_size > 0
            else None,
            k_descale,
            v_descale,
            o.view(n, hq, d),
            cu_seqlens_q,
            max(forward_batch.extend_seq_lens_cpu),
            layer.scaling,
            window=window,
        )
        return o.view(-1, hq * d)

    def _forward_extend_unified(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        bs0: int,
        window_size,
        sinks,
        k_descale,
        v_descale,
    ):
        """Prefill/extend through aiter's Triton ``unified_attention``. The CK
        ``mha_batch_prefill_func`` hard-asserts head_dim <= 256, which rules out
        Gemma-4's 512-wide full-attention layers. unified_attention pads the head
        dim to the next power of two and reads the same paged KV the decode path
        reads, so one kernel serves prefill and decode."""
        bs = forward_batch.batch_size
        if self.muse_reuse_extend_metadata and self.page_size > 1:
            # init_forward_metadata already built both block page tables, and the
            # prefill updater wrote this batch's query offsets before any layer ran.
            fm = self.forward_metadata
            page_table = fm.kv_indices
            swa_page_table = fm.swa_page_table
            cu_seqlens_q = fm.qo_indptr
            assert page_table.ndim == 2 and cu_seqlens_q is not None
        else:
            batch_max_kv_len = int(forward_batch.seq_lens_cpu.max().item())
            page_table, swa_page_table = self._build_extend_unified_page_table(
                bs,
                forward_batch.seq_lens,
                forward_batch.req_pool_indices,
                batch_max_kv_len,
            )

            # Build cu_seqlens_q from this batch's extend lengths. The standard
            # prefill metadata path leaves self.qo_indptr unset (qo_indptr=None in
            # ForwardMetadata), so relying on it corrupts multi-sequence batches
            # (only bs=1 happens to work).
            cu_seqlens_q = torch.zeros(bs + 1, dtype=torch.int32, device=q.device)
            cu_seqlens_q[1:] = torch.cumsum(
                forward_batch.extend_seq_lens.to(torch.int32), dim=0
            )

        # unified_attention uses (left, right) window = (window-1, 0), NOT the
        # CK convention (window, -1). Match the decode path (`de_window`).
        uni_window = (-1, -1)
        pt = page_table
        if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
            uni_window = (layer.sliding_window_size - 1, 0)
            if swa_page_table is not None:
                pt = swa_page_table

        k_cache, v_cache = self.kv_layers.read(layer.layer_id).kv()
        q_u = _unified_extend_q(q, layer.tp_q_head_num, layer.qk_head_dim)
        o_shape = (q_u.shape[0], layer.tp_q_head_num, layer.v_head_dim)
        # Under a breakable prefill graph the graph-owned output buffer is handed in here;
        # writing it directly saves RadixAttention._eager_attention's copy of the result.
        o = forward_batch._attn_output
        if (
            o is None
            or o.dtype != self.input_dtype
            or o.numel() != q_u.shape[0] * layer.tp_q_head_num * layer.v_head_dim
            or not o.is_contiguous()
        ):
            o = q_u.new_empty(o_shape, dtype=self.input_dtype)
        else:
            o = o.view(o_shape)
        q_descale = None
        # sliding layers take the FP8 extend only on the Gluon kernel (its window variant)
        swa_gluon = (
            self.muse_extend_swa_gluon or self.muse_extend_gfx1250
        ) and uni_window == (2046, 0)
        if (
            self.muse_extend_fp8_q
            and (uni_window == (-1, -1) or swa_gluon)
            and forward_batch.forward_mode == ForwardMode.EXTEND
            and forward_batch.spec_info is None
            and q_u.shape[0] >= _MUSE_EXTEND_FP8_MIN_Q
            and layer.qk_head_dim == layer.v_head_dim == 64
            and not layer.is_cross_attention
            and sinks is None
            and layer.logit_cap == 0.0
            and q_u.dtype == torch.bfloat16
            and k_cache.dtype == v_cache.dtype == fp8_dtype
            and k_descale is not None
            and v_descale is not None
            and k_descale.numel() == v_descale.numel() == 1
            and layer.k_scale is None
            and layer.v_scale is None
            and k_descale is self.k_scale
            and v_descale is self.v_scale
        ):
            # Muse Spark A8 extend: FP8 Q with a per-tensor scale computed on the
            # device (no host sync) against the FP8 KV cache, as B200's trtllm_mha
            # runs it when the KV cache is FP8.
            if quantize_q_fp8 is not None and fp8_dtype == torch.float8_e4m3fn:
                q_u, q_descale = quantize_q_fp8(
                    q_u.view(q_u.shape[0], -1), layer.tp_q_head_num
                )
            else:
                q_descale = (q_u.abs().amax().float() / 448.0).clamp_min(1e-12).view(1)
                q_u = (q_u.float() / q_descale).to(fp8_dtype)
            if not self._muse_extend_fp8_logged:
                self._muse_extend_fp8_logged = True
                logger.info(
                    "Muse extend FP8 (a8) for full%s layers, q=%d max_q=%d",
                    " and sliding" if self.muse_extend_swa_gluon else "",
                    q_u.shape[0],
                    self.forward_metadata.max_q_len,
                )
        k_paged = k_cache.view(
            -1, self.page_size, layer.tp_k_head_num, layer.qk_head_dim
        )
        v_paged = v_cache.view(
            -1, self.page_size, layer.tp_v_head_num, layer.v_head_dim
        )
        if (
            q_descale is not None
            and self.muse_extend_gfx1250
            and muse_extend_gfx1250_applies(q_u, k_paged)
        ):
            muse_extend_attention_gfx1250(
                q_u,
                k_paged,
                v_paged,
                o,
                cu_seqlens_q,
                forward_batch.seq_lens,
                pt,
                q_descale,
                k_descale,
                v_descale,
                layer.scaling,
                window=uni_window[0] + 1 if swa_gluon else 0,
            )
            return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)
        if (
            q_descale is not None
            and self.muse_extend_gluon
            and muse_extend_applies(q_u, k_paged)
        ):
            use_tlx = self.muse_extend_tlx and not swa_gluon
            extend = (
                muse_extend_tlx.muse_extend_attention_tlx
                if use_tlx
                else muse_extend_attention_fly
                if self.muse_extend_fly and not swa_gluon
                else muse_extend_attention
            )
            if use_tlx and not self._muse_extend_tlx_logged:
                self._muse_extend_tlx_logged = True
                logger.info(
                    "Muse extend TLX full layers (lazy rescale: %s)",
                    muse_extend_tlx.WAVE_LOCAL_VOTE,
                )
            extend(
                q_u,
                k_paged,
                v_paged,
                o,
                cu_seqlens_q,
                forward_batch.seq_lens,
                pt,
                q_descale,
                k_descale,
                v_descale,
                layer.scaling,
                window=uni_window[0] + 1 if swa_gluon else 0,
            )
            return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)
        unified_attention(
            q=q_u,
            k=k_paged,
            v=v_paged,
            out=o,
            cu_seqlens_q=cu_seqlens_q,
            seqused_k=forward_batch.seq_lens,
            max_seqlen_q=self.forward_metadata.max_q_len,
            max_seqlen_k=pt.shape[1] * self.page_size,
            softmax_scale=layer.scaling,
            causal=True,
            window_size=uni_window,
            block_table=pt,
            softcap=layer.logit_cap,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            sinks=sinks,
        )
        return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)

    def _resolve_v2_num_draft_tokens(
        self,
        extend_seq_lens: Optional[torch.Tensor] = None,
        extend_seq_lens_cpu: Optional[list[int]] = None,
    ) -> int:
        """Resolve fixed per-request extend length for DRAFT_EXTEND_V2."""
        num_draft_tokens = self.num_draft_tokens
        if num_draft_tokens is None:
            if extend_seq_lens is not None and extend_seq_lens.numel() > 0:
                # Avoid list scans in hot path when tensor lengths are already available.
                num_draft_tokens = int(extend_seq_lens[0].item())
            elif extend_seq_lens_cpu:
                num_draft_tokens = max(extend_seq_lens_cpu)
            else:
                raise ValueError(
                    "DRAFT_EXTEND_V2 requires speculative_num_draft_tokens or "
                    "non-empty extend_seq_lens/extend_seq_lens_cpu."
                )

        num_draft_tokens = int(num_draft_tokens)
        if extend_seq_lens is not None and extend_seq_lens.numel() > 0:
            if not torch.all(extend_seq_lens == num_draft_tokens):
                raise ValueError(
                    "DRAFT_EXTEND_V2 expects fixed extend length per request; got "
                    f"extend_seq_lens={extend_seq_lens}, expected all == {num_draft_tokens}."
                )
        if extend_seq_lens_cpu and any(
            x != num_draft_tokens for x in extend_seq_lens_cpu
        ):
            raise ValueError(
                "DRAFT_EXTEND_V2 expects fixed extend length per request; got "
                f"{extend_seq_lens_cpu}, expected all == {num_draft_tokens}."
            )
        return num_draft_tokens

    def _get_kv_indices_scratch(
        self, required_tokens: int, device: torch.device
    ) -> torch.Tensor:
        if (
            self._kv_indices_scratch is None
            or self._kv_indices_scratch.device != device
            or self._kv_indices_scratch.numel() < required_tokens
        ):
            self._kv_indices_scratch = torch.empty(
                required_tokens, dtype=torch.int32, device=device
            )
        return self._kv_indices_scratch[:required_tokens]

    def _get_arange(self, length: int) -> torch.Tensor:
        """arange(length) grown to the next power of two."""
        if self._arange_buf is None or self._arange_buf.numel() < length:
            self._arange_buf = torch.arange(
                1 << max(length - 1, 0).bit_length(),
                device=self.device,
                dtype=torch.int32,
            )
        return self._arange_buf[:length]

    def _asm_context_prefill_indices(
        self, forward_batch: ForwardBatch, bs: int, num_kv_slots: int
    ):
        """KV slots and cu_seqlens_k for the ASM context-chunk prefill, computed
        once per batch and shared by every full-attention layer.

        For a plain extend batch AiterIndicesUpdaterPrefill lays kv_indices out
        token by token with kv_indptr = cumsum(seq_lens), so the slots to gather
        are the first sum(seq_lens) entries and cu_seqlens_k is kv_indptr itself;
        both follow from host-side lengths without a device sync. Anything else
        (spec batches, missing host lengths, or a short table) takes the generic
        gather, which validates the metadata on the device.
        """
        fm = self.forward_metadata
        if fm.asm_ctx_ready:
            return fm.asm_ctx_tok_idx, fm.asm_ctx_cu_k
        fm.asm_ctx_ready = True
        total_k = 0
        if (
            forward_batch.spec_info is None
            and forward_batch.forward_mode.is_extend()
            and forward_batch.seq_lens_cpu is not None
        ):
            total_k = int(forward_batch.seq_lens_cpu[:bs].sum())
        if 0 < total_k <= fm.kv_indices.numel():
            tok_idx = fm.kv_indices[:total_k]
            cu_k = fm.kv_indptr[: bs + 1]
            if cu_k.dtype != torch.int32:
                cu_k = cu_k.to(torch.int32)
            if _GFX_ASM_CTX_GATHER_CHECK:
                ref = _asm_context_prefill_gather_indices(
                    fm.kv_indptr[: bs + 1],
                    fm.kv_indices,
                    forward_batch.seq_lens[:bs],
                    num_kv_slots,
                    forward_batch.forward_mode,
                )
                assert (
                    ref is not None
                    and torch.equal(ref[0], tok_idx.to(torch.long))
                    and torch.equal(ref[1].to(torch.int32), cu_k)
                ), (
                    "asm context prefill: fast gather indices differ from the generic gather"
                )
                logger.info(
                    "[asm-context-prefill] fast gather indices verified: bs=%d total_k=%d",
                    bs,
                    total_k,
                )
        else:
            gathered = _asm_context_prefill_gather_indices(
                fm.kv_indptr[: bs + 1],
                fm.kv_indices,
                forward_batch.seq_lens[:bs],
                num_kv_slots,
                forward_batch.forward_mode,
            )
            if gathered is None:
                return None, None
            tok_idx, cu_k = gathered
            cu_k = cu_k.to(torch.int32)
        fm.asm_ctx_tok_idx, fm.asm_ctx_cu_k = tok_idx, cu_k
        return tok_idx, cu_k

    def _set_uniform_qo_indptr(
        self, bs: int, tokens_per_req: int, device: torch.device
    ) -> torch.Tensor:
        qo_indptr = self.qo_indptr[: bs + 1]
        qo_indptr[: bs + 1] = torch.arange(
            0,
            bs * tokens_per_req + 1,
            step=tokens_per_req,
            dtype=torch.int32,
            device=device,
        )
        return qo_indptr

    def _ensure_spec_v2_topk_supported(self):
        if self.topk > 1:
            raise NotImplementedError(
                "AiterAttnBackend SPEC_V2 path currently supports topk <= 1 only. "
                f"Got topk={self.topk}."
            )

    def _asm_ps_supports_decode_and_verify(self) -> bool:
        """Whether the asm PS MLA kernels support both decode and target verify."""
        verify_q_len = self.num_draft_tokens or 1
        if self.dcp_world_size > 1:
            if _asm_cprr_supports_shape(self.cprr_kernel_heads, verify_q_len):
                return True
            logger.info(
                "aiter MLA decode and verify stay on the Gluon kernel: the cp "
                "verify kernel supports no %d-token window at %d gathered heads.",
                verify_q_len,
                self.num_head * self.dcp_world_size,
            )
            return False
        if self._asm_ps_supports_qlen(verify_q_len):
            return True
        logger.info(
            "aiter MLA decode and verify stay on the Gluon kernel: target "
            "verify is %d tokens wide and the asm kernels support at most %d at "
            "%d heads. A DSPARK block size of %d or lower would fit.",
            verify_q_len,
            _MLA_ASM_PS_MAX_QLEN,
            self.mla_kernel_num_head_padded,
            _MLA_ASM_PS_MAX_QLEN - 1,
        )
        return False

    def _asm_ps_supports_qlen(self, q_len: int) -> bool:
        """Whether the asm PS dispatch has a kernel for this query length."""
        return q_len <= _MLA_ASM_PS_MAX_QLEN or (
            self.kv_cache_dtype == fp8_dtype
            and self.mla_kernel_num_head_padded == 16
            and is_gfx95_supported()
        )

    def _asm_cprr_supports_verify_shape(self, q_len: Optional[int]) -> bool:
        """Whether this topology has an asm cp kernel for DCP target verify."""
        return (
            _use_mla_ps_kernel
            and self.mla_verify_backend == "asm"
            and self.dcp_world_size > 1
            and self.kv_cache_dtype == fp8_dtype
            and q_len is not None
            and self.cprr_kernel_heads > 0
            and _asm_cprr_supports_shape(self.cprr_kernel_heads, q_len)
        )

    def _mla_decode_fwd_with_head_pad(
        self,
        q: torch.Tensor,
        k_buffer_flat: torch.Tensor,
        layer,
        **kwargs,
    ):
        """Wrap mla_decode_fwd with head-dimension padding for num_head < 16.

        repeat (4/8): tile q heads to 16, slice back to num_head.
        zero (12): pad four zero-valued dummy heads to 16 (vLLM #50371 style).
        q / o must already be shaped (..., num_head, head_dim).
        """
        num_head = layer.tp_q_head_num
        if (
            _use_mla_ps_kernel
            and self.dcp_world_size <= 1
            and self._asm_ps_supports_qlen(kwargs.get("max_seqlen_q") or 1)
        ):
            # The asm kernel reads KV row 0 for masked positions and weights it
            # by p = 0. A NaN there spreads to every request, because
            # 0 * NaN = NaN. Row 0 is where CUDA-graph padding tokens write
            # their KV, and that KV can be NaN. Gluon, the kernel this path
            # replaces, does not read row 0.
            k_buffer_flat[0].zero_()
        if (
            self.kv_cache_dtype == fp8_dtype
            and self.mla_kernel_num_head_padded == 16
            and is_gfx95_supported()
            and (kwargs.get("max_seqlen_q") or 1) > _MLA_ASM_PS_MAX_QLEN
            and q.dtype != fp8_dtype
        ):
            q_flat = q.reshape(q.shape[0], -1).to(fp8_dtype)
            kwargs["q_scale"] = torch.ones((), dtype=torch.float32, device=q.device)
            q = q_flat.view(q.shape)
        if self.head_pad_mode == "repeat" or (
            self.head_pad_mode == "none" and self.num_head_padded != self.num_head
        ):
            q_in = self.pad_heads(q, self.num_head_padded)
            o = q.new_empty(
                (q.shape[0], self.num_head_padded, layer.v_head_dim),
                dtype=self.input_dtype,
            )
            mla_decode_fwd(q_in, k_buffer_flat, o, **kwargs)
            return o[:, : self.num_head, :]
        if self.head_pad_mode == "zero":
            q_in = q.new_zeros(
                (q.shape[0], self.num_head_padded, q.shape[-1]),
                dtype=q.dtype,
            )
            q_in[:, :num_head, :] = q
            o = q.new_empty(
                (q.shape[0], self.num_head_padded, layer.v_head_dim),
                dtype=self.input_dtype,
            )
            mla_decode_fwd(q_in, k_buffer_flat, o, **kwargs)
            return o[:, :num_head, :]
        o = q.new_empty(
            (q.shape[0], num_head, layer.v_head_dim),
            dtype=self.input_dtype,
        )
        mla_decode_fwd(q, k_buffer_flat, o, **kwargs)
        return o

    def _zero_pad_mla_q_heads(
        self, q: torch.Tensor, layer: RadixAttention
    ) -> torch.Tensor:
        """Zero-pad q heads num_head -> num_head_padded (12 -> 16) for the
        aiter MLA prefill kernels. Input/return are 3-D (T, H, D); the extra
        heads compute garbage outputs that are sliced away after the kernel."""
        q3 = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
        q_pad = q3.new_zeros((q3.shape[0], self.num_head_padded, q3.shape[-1]))
        q_pad[:, : layer.tp_q_head_num, :] = q3
        return q_pad

    def _resolve_fp8_kv_scale_float(self, layer: RadixAttention, k_descale) -> float:
        cached = getattr(layer, "_aiter_kv_scale_float", None)
        if cached is not None:
            return cached
        if k_descale is None:
            val = 1.0
        elif isinstance(k_descale, torch.Tensor):
            val = float(k_descale.item())
        else:
            val = float(k_descale)
        layer._aiter_kv_scale_float = val
        return val

    def _resolve_mla_gluon_min_kv_seq_len(self, forward_batch: ForwardBatch) -> int:
        try:
            if torch.cuda.is_current_stream_capturing():
                return int(self.max_kv_len)
        except Exception:
            pass
        if forward_batch.seq_lens_cpu is not None:
            return int(forward_batch.seq_lens_cpu.max())
        seq_lens = forward_batch.seq_lens
        if seq_lens is None or seq_lens.numel() == 0:
            return 1
        return int(seq_lens.max().item())

    def _kernel_num_kv_splits(self) -> Optional[int]:
        """The split count for a decode kernel call, None to let aiter pick.

        The metadata call takes an int and gets -1 for the auto branch. The
        kernel takes None instead. mla.py re-decides persistent mode only on
        None. It would read -1 as a real count.
        """
        if self.use_mla_auto_kv_splits:
            return None
        return self.forward_metadata.num_kv_splits

    def _fixed_kernel_num_kv_splits(self) -> Optional[int]:
        """Deterministic mode's `_kernel_num_kv_splits`: the fixed split count."""
        return self.deterministic_mla_kv_splits

    def _forward_mla_decode(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        k_descale,
    ):
        k_buffer = self.kv_layers.read(layer.layer_id).key()
        q = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)

        fm = self.forward_metadata
        use_triton_mla = (
            self.use_aiter_triton_mla_decode and fm.triton_mla_block_tables is not None
        )
        # aiter's Triton mla_decode_fwd has no soft-cap argument, so a capped
        # layer would silently drop it. The ASM mla_decode_fwd asserts on one.
        if use_triton_mla and layer.logit_cap:
            print_info_once(
                "aiter gfx1250: MLA layers with logit_cap="
                f"{layer.logit_cap} skip the aiter Triton MLA decode"
            )
        if use_triton_mla and not layer.logit_cap:
            o = q.new_empty(
                (q.shape[0], layer.tp_q_head_num, layer.v_head_dim),
                dtype=self.input_dtype,
            )
            aiter_triton_mla_decode(
                q=q,
                o=o,
                kv_buffer=k_buffer,
                block_tables=fm.triton_mla_block_tables,
                seqused_k=fm.triton_mla_seqused_k,
                cu_seqlens_q=fm.qo_indptr,
                page_size=self.page_size,
                kv_lora_rank=layer.v_head_dim,
                qk_rope_head_dim=layer.qk_head_dim - layer.v_head_dim,
                sm_scale=layer.scaling,
                kv_descale=k_descale,
            )
            return o

        max_q_len = self.forward_metadata.max_q_len or 1

        # "triton" batches that reach here (soft cap, draft decode) keep the
        # ASM PS preference "asm" gives them.
        if prefer_mla_gluon_decode(
            head_pad_mode=getattr(self, "head_pad_mode", "none"),
            num_head=getattr(self, "num_head", layer.tp_q_head_num),
            kv_cache_dtype=self.kv_cache_dtype,
        ) and not (
            _use_mla_ps_kernel
            and self.mla_decode_backend != "gluon"
            and self._asm_ps_supports_qlen(max_q_len)
        ):
            return mla_gluon_decode(
                q=q,
                k_buffer=k_buffer,
                layer=layer,
                kv_indices=self.forward_metadata.kv_indices,
                kv_indptr=self.forward_metadata.kv_indptr,
                sm_scale=layer.scaling,
                kv_scale=self._resolve_fp8_kv_scale_float(layer, k_descale),
                min_kv_seq_len=self._resolve_mla_gluon_min_kv_seq_len(forward_batch),
                qlen=max_q_len,
            )

        work_metadata = self.forward_metadata.work_metadata
        work_indptr = self.forward_metadata.work_indptr
        work_info_set = self.forward_metadata.work_info_set
        reduce_indptr = self.forward_metadata.reduce_indptr
        reduce_final_map = self.forward_metadata.reduce_final_map
        reduce_partial_map = self.forward_metadata.reduce_partial_map
        num_kv_splits = self._kernel_num_kv_splits()

        return self._mla_decode_fwd_with_head_pad(
            q,
            k_buffer.view(-1, 1, 1, layer.qk_head_dim),
            layer,
            qo_indptr=self.forward_metadata.qo_indptr,
            kv_indptr=self.forward_metadata.kv_indptr,
            kv_indices=self.forward_metadata.kv_indices,
            kv_last_page_lens=self.forward_metadata.kv_last_page_len,
            max_seqlen_q=max_q_len,
            sm_scale=layer.scaling,
            logit_cap=layer.logit_cap,
            work_meta_data=work_metadata,
            work_indptr=work_indptr,
            work_info_set=work_info_set,
            reduce_indptr=reduce_indptr,
            reduce_final_map=reduce_final_map,
            reduce_partial_map=reduce_partial_map,
            q_scale=k_descale,
            kv_scale=k_descale,
            intra_batch_mode=intra_batch_mode,
            num_kv_splits=num_kv_splits,
        )

    def _dcp_max_local_kv_len(self, max_global_kv_len: int) -> int:
        """Widest shard one rank can hold for a global kv length."""
        w = max(self.dcp_world_size, 1)
        return (max_global_kv_len + w - 1) // w

    def _dcp_graph_max_local_kv_len(self) -> int:
        """Static upper bound on this rank's shard under a cuda graph."""
        max_global_kv_len = self.max_kv_len
        if self._asm_cprr_supports_verify_shape(self.num_draft_tokens):
            max_global_kv_len += self.num_draft_tokens
        return self._dcp_max_local_kv_len(max_global_kv_len)

    def _forward_decode_dcp(self, q, k_buffer, layer, k_descale):
        """Attend this rank's KV shard for decode -> (out, natural-log lse)."""
        fm = self.forward_metadata
        bs = fm.kv_indptr.shape[0] - 1
        num_heads = layer.tp_q_head_num  # gathered heads = num_local_heads * dcp

        if self.use_mla_dcp_asm:
            if fm.work_metadata is None:
                raise RuntimeError(
                    "AITER MLA DCP ASM selected without persistent metadata"
                )

            q_mla = q.view(bs, num_heads, layer.qk_head_dim)
            q_scale = k_descale
            if q_mla.dtype != fp8_dtype:
                q_mla = (
                    q_mla.reshape(bs, -1)
                    .to(fp8_dtype)
                    .view(bs, num_heads, layer.qk_head_dim)
                )
                q_scale = torch.ones((), dtype=torch.float32, device=q.device)

            out = torch.empty(
                (bs, num_heads, layer.v_head_dim),
                dtype=self.input_dtype,
                device=q.device,
            )
            _, lse = mla_decode_fwd(
                q_mla,
                k_buffer.view(-1, 1, 1, layer.qk_head_dim),
                out,
                fm.qo_indptr,
                fm.kv_indptr[: bs + 1],
                fm.kv_indices,
                fm.kv_last_page_len,
                fm.max_q_len or 1,
                sm_scale=layer.scaling,
                logit_cap=layer.logit_cap,
                num_kv_splits=self._kernel_num_kv_splits(),
                work_meta_data=fm.work_metadata,
                work_indptr=fm.work_indptr,
                work_info_set=fm.work_info_set,
                reduce_indptr=fm.reduce_indptr,
                reduce_final_map=fm.reduce_final_map,
                reduce_partial_map=fm.reduce_partial_map,
                q_scale=q_scale,
                kv_scale=k_descale,
                intra_batch_mode=False,
                return_lse=True,
            )
            if lse is None:
                raise RuntimeError(
                    "aiter mla_decode_fwd(return_lse=True) returned no LSE"
                )
            return out, lse.view(bs, num_heads)

        out, lse = mla_gluon_decode(
            q=q.view(bs, num_heads, layer.qk_head_dim),
            k_buffer=k_buffer,
            layer=layer,
            kv_indices=fm.kv_indices,
            kv_indptr=fm.kv_indptr[: bs + 1],
            sm_scale=layer.scaling,
            kv_scale=self._resolve_fp8_kv_scale_float(layer, k_descale),
            min_kv_seq_len=1,
            return_lse=True,
        )
        return out, lse.view(bs, num_heads)

    def _forward_verify_asm_cprr(self, q, layer, k_descale, n_rows):
        """DCP target verify on the asm cp round-robin kernel: one masked pass."""
        fm = self.forward_metadata
        num_heads = layer.tp_q_head_num  # gathered heads = num_local_heads * dcp
        kernel_heads = fm.cprr_kernel_heads or num_heads
        if not self._cprr_launch_logged:
            self._cprr_launch_logged = True
            logger.info(
                "aiter DCP cp verify: gathered=%d kernel_heads=%d%s "
                "intra_batch=%s max_q_len=%d reduce_partial_map=%d",
                num_heads,
                kernel_heads,
                " (padded)" if kernel_heads != num_heads else " (native)",
                self.cprr_intra_batch_mode,
                fm.max_q_len,
                fm.reduce_partial_map.numel(),
            )
        # torch.full, not torch.as_tensor: as_tensor copies from host memory,
        # which a cuda graph capture cannot record.
        kv_scale = torch.full(
            (),
            self._resolve_fp8_kv_scale_float(layer, k_descale),
            dtype=torch.float32,
            device=q.device,
        )
        kv_indices, kv_indptr = fm.cprr_kv_indices, fm.cprr_kv_indptr
        q_in = (
            q.view(n_rows, -1).to(fp8_dtype).view(n_rows, num_heads, layer.qk_head_dim)
        )
        q_scale = torch.ones((), dtype=torch.float32, device=q.device)
        if kernel_heads != num_heads:
            q_in = self.pad_heads(q_in, kernel_heads)
        out = q.new_empty(
            (n_rows, kernel_heads, layer.v_head_dim), dtype=self.input_dtype
        )
        _, lse = mla_decode_fwd(
            q_in,
            self.kv_layers.read(layer.layer_id).key().view(-1, 1, 1, layer.qk_head_dim),
            out,
            fm.qo_indptr,
            kv_indptr,
            kv_indices,
            fm.kv_last_page_len,
            fm.max_q_len,
            sm_scale=layer.scaling,
            work_meta_data=fm.work_metadata,
            work_indptr=fm.work_indptr,
            work_info_set=fm.work_info_set,
            reduce_indptr=fm.reduce_indptr,
            reduce_final_map=fm.reduce_final_map,
            reduce_partial_map=fm.reduce_partial_map,
            q_scale=q_scale,
            kv_scale=kv_scale,
            intra_batch_mode=self.cprr_intra_batch_mode,
            num_kv_splits=self._kernel_num_kv_splits(),
            return_lse=True,
            g_kv_indptr=fm.global_kv_indptr,
            cp_world_size=self.dcp_world_size,
            cp_rank=get_parallel().attn_dcp_rank,
            causal=True,
        )
        lse = lse.view(n_rows, kernel_heads)
        if kernel_heads != num_heads:
            out = out[:, :num_heads, :]
            lse = lse[:, :num_heads]
        return out, lse

    def _build_dcp_verify_ragged_indices(
        self,
        verify_token_table: torch.Tensor,
        local_kv_lens: torch.Tensor,
        bs: int,
        q_len: int,
        out_indices: Optional[torch.Tensor] = None,
        out_indptr: Optional[torch.Tensor] = None,
        out_empty: Optional[torch.Tensor] = None,
    ):
        """This rank's verify shard as ragged (kv_indices, kv_indptr, empty_rows)."""
        # Pass out_* to use the address-stable buffers of the cuda graph.
        # Omit them to allocate new tensors.
        # The .contiguous() call is necessary. The slice has stride q_len, and
        # .to() returns an int32 tensor unchanged, so without the copy the
        # kernel reads lens[req] instead of lens[req * q_len]. The two agree
        # only at batch size 1.
        lens = local_kv_lens[: bs * q_len : q_len].to(torch.int32).contiguous()
        # The kernel faults on a zero-length shard, so give every shard a slot.
        clamped = lens.clamp_min(1)
        if out_indptr is None:
            kv_indptr = torch.zeros(bs + 1, dtype=torch.int32, device=lens.device)
        else:
            kv_indptr = out_indptr[: bs + 1]
            # Not kv_indptr[0] = 0: that copies from host memory, which a
            # cuda graph capture cannot record.
            kv_indptr[:1].zero_()
        torch.cumsum(clamped, dim=0, out=kv_indptr[1:])

        if out_indices is None:
            kv_indices = verify_token_table.new_empty(
                (int(clamped.sum().item()),), dtype=torch.int32
            )
        else:
            kv_indices = out_indices
        compact_dcp_verify_token_table_to_ragged[(bs,)](
            verify_token_table,
            lens,
            kv_indptr,
            kv_indices,
            table_stride=verify_token_table.shape[1],
            Q_LEN=q_len,
            BLOCK_SIZE=_DCP_VERIFY_TABLE_COLS_PER_BLOCK,
        )
        empty_rows = local_kv_lens[: bs * q_len].eq(0)
        if out_empty is not None:
            empty_rows = out_empty[: bs * q_len].copy_(empty_rows)
        return kv_indices, kv_indptr, empty_rows

    def _forward_verify_dcp(self, q, k_window, layer, k_descale):
        """DCP target verify -> (out, natural-log lse) for the cross-rank merge."""
        fm = self.forward_metadata
        q_len = fm.max_q_len
        num_heads = layer.tp_q_head_num  # gathered heads = num_local_heads * dcp
        seqused_k = fm.local_kv_lens
        n_rows = seqused_k.shape[0]
        bs = n_rows // q_len

        if fm.use_asm_cprr_verify:
            out_a, lse_a = self._forward_verify_asm_cprr(q, layer, k_descale, n_rows)
            empty = fm.cprr_empty_rows
            out_a.masked_fill_(empty[:, None, None], 0.0)
            lse_a.masked_fill_(empty[:, None], -1e30)
            return out_a, lse_a

        out_a, lse_a = mla_gluon_decode(
            q=q.view(n_rows, num_heads, layer.qk_head_dim),
            k_buffer=self.kv_layers.read(layer.layer_id).key(),
            layer=layer,
            kv_indices=fm.verify_token_table,
            kv_indptr=seqused_k,
            sm_scale=layer.scaling,
            kv_scale=self._resolve_fp8_kv_scale_float(layer, k_descale),
            min_kv_seq_len=1,
            return_lse=True,
            use_2d_view=True,
        )
        lse_a = lse_a.view(n_rows, num_heads)

        # The verify window arrives as `k_window`, computed this forward and
        # identical on every rank, so only one rank attends it; the others
        # return their prefix partial for the cross-rank merge.
        if get_parallel().attn_dcp_rank != 0:
            return out_a, lse_a

        # The window latent is request-major and contiguous, so it IS the pool:
        # row i of request b lives at b * q_len + i. mla_gluon's MTP mask at
        # seq_len == qlen is exactly the dense causal window this needs.
        out_b, lse_b = mla_gluon_decode(
            q=q.view(n_rows, num_heads, layer.qk_head_dim),
            k_buffer=k_window,
            layer=layer,
            kv_indices=torch.arange(n_rows, dtype=torch.int32, device=q.device),
            kv_indptr=torch.arange(bs + 1, dtype=torch.int32, device=q.device) * q_len,
            sm_scale=layer.scaling,
            min_kv_seq_len=1,
            qlen=q_len,
            return_lse=True,
        )
        return merge_state_triton(out_a, lse_a, out_b, lse_b.view(n_rows, num_heads))

    def _mla_prefix_fused_k_applies(self, qk_rope_head_dim: int) -> bool:
        # NoPE MLA (BailingMoeV3 use_mla_nope) has no rope tail, which
        # concat_and_cast_mha_k_triton cannot take; the torch.cat path below can.
        return _use_mla_prefix_fused_k and qk_rope_head_dim > 0

    def _mla_prefix_fp8_fmha_applies(self, layer: RadixAttention) -> bool:
        # The gfx1250 ASM FP8 varlen FMHA only covers hd192x128.
        return (
            _use_gfx1250_fp8_prefill_attn
            and layer.qk_head_dim == 192
            and layer.v_head_dim == 128
        )

    def _mla_prefix_attn_fused(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        kv_indices: torch.Tensor,
        qk_nope_head_dim: int,
    ) -> torch.Tensor:
        """MHA prefill over the cached latent at ``kv_indices`` (prefix + chunk)."""
        use_fp8_fmha = self._mla_prefix_fp8_fmha_applies(layer)
        kvc, k_pe = self.kv_layers.read(layer.layer_id).read_mla(
            layer, kv_indices, q.dtype
        )
        kv = layer.kv_b_proj(kvc)[0].view(
            -1, layer.tp_k_head_num, qk_nope_head_dim + layer.v_head_dim
        )
        k_nope, v = torch.split(kv, [qk_nope_head_dim, layer.v_head_dim], dim=-1)
        k = kv.new_empty(
            (kv.shape[0], kv.shape[1], layer.qk_head_dim),
            dtype=fp8_dtype if use_fp8_fmha else kv.dtype,
        )
        concat_and_cast_mha_k_triton(k, k_nope, k_pe)
        md = self.forward_metadata
        if use_fp8_fmha:
            # Unit scales, as in mla_fp8_prefill_attn on gfx950.
            o = flash_attn_varlen_fp8_pertensor_func(
                q.to(fp8_dtype),
                k,
                v.to(fp8_dtype),
                self.q_scale,
                self.k_scale,
                self.v_scale,
                md.qo_indptr,
                md.kv_indptr,
                md.max_q_len,
                md.batch_max_kv_len,
                softmax_scale=layer.scaling,
                causal=True,
            )
            return o.to(q.dtype)
        return flash_attn_varlen_func(
            q,
            k,
            v,
            md.qo_indptr,
            md.kv_indptr,
            md.max_q_len,
            md.batch_max_kv_len,
            softmax_scale=layer.scaling,
            causal=True,
        )

    def mla_fp8_prefill_attn(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
    ):
        out, _ = self._mla_fp8_prefill_attn_ps(
            q, k, v, layer, self.forward_metadata.prefill_ps_metadata
        )
        return out

    def _mla_fp8_prefill_attn_ps(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        ps: MlaPrefillPsMetadata,
    ):
        """Run the asm prefill over one PS metadata, returning (out, lse)."""
        total_q = q.shape[0]
        nhead = layer.tp_q_head_num
        v_head_dim = layer.v_head_dim
        # A head count without an mla_reduce_v1 instance runs on the next one up and slices the extra columns off;
        # the extended paths pad zero heads straight into fp8, the others tile the query heads.
        head_pad = self.fp8_prefill_num_head - nhead
        if head_pad and self.mla_fp8_prefill_extended:
            nhead = self.fp8_prefill_num_head
            q = _zero_pad_heads(x=q, num_heads=nhead, dtype=fp8_dtype)
            k = _zero_pad_heads(x=k, num_heads=nhead, dtype=fp8_dtype)
            v = _zero_pad_heads(x=v, num_heads=nhead, dtype=fp8_dtype)
        elif head_pad:
            q = self.pad_heads(q, self.fp8_prefill_num_head)
            k = self.pad_heads(k, self.fp8_prefill_num_head)
            v = self.pad_heads(v, self.fp8_prefill_num_head)
            nhead = self.fp8_prefill_num_head

        if q.dtype != fp8_dtype:
            q = q.to(fp8_dtype)
        if k.dtype != fp8_dtype:
            k = k.to(fp8_dtype)
        if v.dtype != fp8_dtype:
            v = v.to(fp8_dtype)
        one_scale = torch.ones((), dtype=torch.float32, device=q.device)

        partial_q = max(ps.num_partial_tiles, 1) * _PREFILL_TILE_Q
        logits = torch.empty(
            (partial_q, nhead, v_head_dim),
            dtype=torch.float32,
            device=q.device,
        )
        attn_lse = torch.empty(
            (partial_q, nhead),
            dtype=torch.float32,
            device=q.device,
        )
        final_lse = (
            torch.empty((total_q, nhead), dtype=torch.float32, device=q.device)
            if ps.need_lse
            else None
        )
        output = q.new_empty(
            (total_q, nhead, v_head_dim),
            dtype=self.input_dtype,
        )

        mla_prefill_ps_asm_fwd(
            q,
            k,
            v,
            ps.qo_indptr,
            ps.kv_indptr,
            ps.kv_indices,
            ps.work_indptr,
            ps.work_info_set,
            ps.max_q_len,
            layer.scaling,
            ps.is_causal,
            logits,
            attn_lse,
            output,
            one_scale,
            one_scale,
            one_scale,
        )
        mla_reduce_v1(
            logits,
            attn_lse,
            ps.reduce_indptr,
            ps.reduce_final_map,
            ps.reduce_partial_map,
            _PREFILL_TILE_Q,
            # Prefill PS metadata has no split cap; 0 keeps AITER's default reduce sizing.
            0,
            output,
            final_lse,
        )
        if head_pad:
            output = output[:, : layer.tp_q_head_num, :]
            if final_lse is not None:
                # Slicing the padded head axis leaves the kernel's stride
                # behind, and merge_state reads its inputs as contiguous.
                output = output.contiguous()
                final_lse = final_lse[:, : layer.tp_q_head_num].contiguous()
        return output, final_lse

    def _kv_index_blocks(self, bs: int) -> int:
        return spec_kv_index_token_blocks(
            self.max_kv_len,
            kv_lens_sum=None,
            batch_size=bs,
        )

    def _uses_paged_ragged_decode(self) -> bool:
        """Whether forward_decode runs paged_attention_ragged, the only reader of
        workspace_buffer and of the partition buckets."""
        return not (
            self.use_mla
            or self.use_triton_unified_attention
            or self.kv_cache_is_vectorized_5d
        )

    def _build_decode_partition_buckets(self) -> tuple[tuple[str, int, int], ...]:
        """(label, max_seq_len, num_partitions), ascending; the last serves any length."""
        fallback = (
            _DECODE_PARTITION_FALLBACK,
            self.max_kv_len,
            self.max_num_partitions,
        )
        # Below 128 partitions buckets save little: at batch 256 and 1.5K tokens,
        # 32 and 128 partitions cost 1% and 9% more than 16.
        if not (
            self._uses_paged_ragged_decode()
            and self.max_num_partitions >= 128
            and envs.SGLANG_AITER_DECODE_PARTITION_BUCKETS.get()
        ):
            return (fallback,)
        buckets = [
            (label, limit, limit // _AITER_PARTITION_SIZE_ROCM)
            for label, limit in _DECODE_PARTITION_BUCKETS
            if 4 * (limit // _AITER_PARTITION_SIZE_ROCM) <= self.max_num_partitions
        ]
        return (*buckets, fallback)

    def _partitions_for_max_seq_len(self, max_seq_len: Optional[int]) -> int:
        # Partitions past the longest request exit early, but too few drop KV silently.
        if max_seq_len is not None and max_seq_len > 0:
            for _, limit, num_partitions in self._decode_partition_buckets:
                if max_seq_len <= limit:
                    return num_partitions
        return self.max_num_partitions

    def get_decode_graph_variants(
        self, capture_forward_mode: ForwardMode, captured_req_width: int
    ) -> Optional[SeqLenBucketGraphVariants]:
        if (
            capture_forward_mode != ForwardMode.DECODE
            or captured_req_width != 1
            or len(self._decode_partition_buckets) == 1
        ):
            return None
        return SeqLenBucketGraphVariants(
            graph_limits=tuple(
                (label, limit)
                for label, limit, _ in self._decode_partition_buckets[:-1]
            ),
            fallback_label=self._decode_partition_buckets[-1][0],
        )

    def _capture_decode_num_partitions(self) -> Optional[int]:
        label = get_capture_attention_variant()
        if label is None or len(self._decode_partition_buckets) == 1:
            return None
        for bucket_label, _, num_partitions in self._decode_partition_buckets:
            if label == bucket_label:
                return num_partitions
        raise ValueError(f"Unknown aiter decode graph variant {label!r}")

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        reset_verify_attn_plan_cache()
        seq_lens_cpu = (
            forward_batch.seq_lens.cpu() if in_capture else forward_batch.seq_lens_cpu
        )
        verify_tokens_per_req = (
            forward_batch.input_ids.shape[0] // forward_batch.batch_size
            if forward_batch.forward_mode.is_target_verify()
            else None
        )
        self._apply_cuda_graph_metadata(
            bs=forward_batch.batch_size,
            req_pool_indices=forward_batch.req_pool_indices,
            seq_lens=forward_batch.seq_lens,
            seq_lens_sum=None if in_capture else forward_batch.seq_lens_sum,
            forward_mode=forward_batch.forward_mode,
            spec_info=forward_batch.spec_info,
            seq_lens_cpu=seq_lens_cpu,
            verify_tokens_per_req=verify_tokens_per_req,
        )
        if in_capture and forward_batch.forward_mode.is_decode():
            self.forward_metadata.decode_num_partitions = (
                self._capture_decode_num_partitions()
            )

        # Refill the SWA write-target buffer from the live out_cache_loc and
        # bind it onto the metadata before replay (_apply rebuilds it each call).
        if self.use_sliding_window_kv_pool and forward_batch.out_cache_loc is not None:
            n = forward_batch.out_cache_loc.shape[0]
            self.cuda_graph_swa_out_cache_loc[n:].zero_()
            if in_capture:
                self.cuda_graph_swa_out_cache_loc[:n].zero_()
            else:
                self.cuda_graph_swa_out_cache_loc[:n].copy_(
                    self.swa_space.ids(forward_batch.out_cache_loc)
                )
            self.forward_metadata.swa_out_cache_loc = self.cuda_graph_swa_out_cache_loc[
                :n
            ]

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        """Init auxiliary variables for aiter attention backend."""
        reset_verify_attn_plan_cache()

        bs = forward_batch.batch_size
        kv_indptr = self.kv_indptr
        spec_info = forward_batch.spec_info
        qo_indptr = None
        kv_last_page_len = None
        max_q_len = None
        batch_max_kv_len = None

        work_metadata = None
        work_indptr = None
        work_info_set = None
        reduce_indptr = None
        reduce_final_map = None
        reduce_partial_map = None

        num_kv_splits = None
        swa_page_table = None
        swa_out_cache_loc = None
        if self.use_sliding_window_kv_pool and forward_batch.out_cache_loc is not None:
            swa_out_cache_loc = self.swa_space.ids(forward_batch.out_cache_loc)
        # Absent under the sync-free path (needs_cpu_seq_lens=False); unified
        # verify sizes from its page table instead.
        if forward_batch.seq_lens_cpu is not None:
            batch_max_kv_len = forward_batch.seq_lens_cpu.max().item()

        # dcp metadata
        local_kv_lens = None
        verify_token_table = None
        global_kv_indptr = None
        use_asm_cprr_verify = False
        cprr_kv_indices = cprr_kv_indptr = cprr_empty_rows = None
        triton_mla_tables = triton_mla_seqused_k = None
        if forward_batch.forward_mode.is_decode_or_idle():
            if spec_info is None or forward_batch.forward_mode.is_idle():
                kv_indptr[1 : bs + 1] = torch.cumsum(forward_batch.seq_lens, dim=0)
                kv_indptr = kv_indptr[: bs + 1]

                if not self.decode_uses_page_table:
                    kv_indices = self._get_kv_indices_scratch(
                        forward_batch.seq_lens_sum, forward_batch.seq_lens.device
                    )
                    create_flashinfer_kv_indices_triton[(bs,)](
                        self.req_to_token,
                        forward_batch.req_pool_indices,
                        forward_batch.seq_lens,
                        kv_indptr,
                        None,
                        kv_indices,
                        self.req_to_token.stride(0),
                    )

                    if (
                        self.use_mla
                        and self.dcp_world_size > 1
                        and not forward_batch.forward_mode.is_idle()
                    ):
                        kv_lens = forward_batch.seq_lens[:bs].to(torch.int32).clone()
                        self._plan_dcp_decode_metadata(
                            kv_indptr,
                            kv_indices,
                            kv_lens,
                            forward_batch.seq_lens_cpu,
                            bs,
                        )
                else:
                    max_q_len = 1
                    kv_indices = torch.zeros(
                        bs, batch_max_kv_len, dtype=torch.int32, device=self.device
                    )

                    create_flashmla_kv_indices_triton[
                        (bs, get_num_kv_index_blocks_flashmla(batch_max_kv_len, 1))
                    ](
                        self.req_to_token,
                        forward_batch.req_pool_indices,
                        forward_batch.seq_lens,
                        None,
                        kv_indices,
                        self.req_to_token.stride(0),
                        batch_max_kv_len,
                        1,
                    )

                    if self.use_sliding_window_kv_pool:
                        # AITER attention kernels require int32 page indices;
                        # full_to_swa_index_mapping is stored as int64.
                        swa_page_table = self.swa_space.ids(kv_indices).to(torch.int32)

                        kv_indices = self._transform_table_1_to_real(kv_indices)
                        swa_page_table = self._transform_table_1_to_real(swa_page_table)
                    elif self.page_size > 1:
                        kv_indices = self._transform_table_1_to_real(kv_indices)

                    qo_indptr = self.qo_indptr_unified_decode[: bs + 1]

            else:
                if self.decode_uses_page_table and not self.use_mla:
                    bs = spec_info.kv_indptr.shape[0] - 1
                    kv_indices, swa_page_table = (
                        self._build_unified_page_table_from_spec(spec_info, bs)
                    )
                    max_q_len = 1
                    qo_indptr = self.qo_indptr_unified_decode[: bs + 1]
                    kv_indptr = None
                else:
                    kv_indptr, kv_indices = spec_info.kv_indptr, spec_info.kv_indices
                    bs = kv_indptr.shape[0] - 1

            if self.use_mla:
                qo_indptr = self.qo_indptr_[: bs + 1]
                qo_indptr[1 : bs + 1] = torch.cumsum(self.kv_last_page_len[:bs], dim=0)
                kv_last_page_len = self.kv_last_page_len[:bs]
                max_q_len = 1

                if self._uses_aiter_triton_mla_decode(
                    forward_batch.forward_mode, spec_info
                ):
                    triton_mla_tables = triton_mla_block_tables(
                        req_to_token=self.req_to_token,
                        req_pool_indices=forward_batch.req_pool_indices[:bs],
                        batch_max_kv_len=(
                            self.max_kv_len
                            if batch_max_kv_len is None
                            else batch_max_kv_len
                        ),
                        page_size=self.page_size,
                    )
                    triton_mla_seqused_k = forward_batch.seq_lens[:bs].to(torch.int32)
                elif self.gfx1250_mla_asm_decode:
                    self._build_asm_mla_page_table(
                        forward_batch.req_pool_indices, forward_batch.seq_lens, bs
                    )
                elif self._use_mla_decode_persist_metadata():
                    metadata_fast_mode, metadata_intra_batch_mode = (
                        self._mla_decode_metadata_modes()
                    )
                    (
                        work_metadata,
                        work_indptr,
                        work_info_set,
                        reduce_indptr,
                        reduce_final_map,
                        reduce_partial_map,
                    ) = self.make_mla_decode_meta_data_buffer(
                        max_q_len,
                        bs,
                        metadata_fast_mode=metadata_fast_mode,
                        metadata_intra_batch_mode=metadata_intra_batch_mode,
                    )

                    num_kv_splits = self.max_split_per_batch

                    self.make_mla_meta_data(
                        qo_indptr,
                        kv_indptr,
                        kv_last_page_len,
                        work_metadata,
                        work_info_set,
                        work_indptr,
                        reduce_indptr,
                        reduce_final_map,
                        reduce_partial_map,
                        max_q_len,
                        fast_mode=metadata_fast_mode,
                        max_split_per_batch=num_kv_splits,
                        intra_batch_mode=metadata_intra_batch_mode,
                    )

            self.forward_metadata = ForwardMetadata(
                kv_indptr,
                kv_indices,
                qo_indptr,
                kv_last_page_len,
                max_q_len,
                batch_max_kv_len,
                work_metadata=work_metadata,
                work_info_set=work_info_set,
                work_indptr=work_indptr,
                reduce_indptr=reduce_indptr,
                reduce_final_map=reduce_final_map,
                reduce_partial_map=reduce_partial_map,
                num_kv_splits=num_kv_splits,
                run_graph=False,
                swa_page_table=swa_page_table,
                swa_out_cache_loc=swa_out_cache_loc,
                decode_num_partitions=(
                    self._partitions_for_max_seq_len(batch_max_kv_len)
                    if spec_info is None
                    else None
                ),
                triton_mla_block_tables=triton_mla_tables,
                triton_mla_seqused_k=triton_mla_seqused_k,
            )

        elif forward_batch.forward_mode.is_draft_extend_v2():
            # EAGLE V2: DRAFT_EXTEND_V2 mode - extend draft KV cache with all predicted tokens
            self._ensure_spec_v2_topk_supported()
            if self.use_mla:
                device = forward_batch.seq_lens.device
                num_draft_tokens = self._resolve_v2_num_draft_tokens()
                qo_indptr = self._set_uniform_qo_indptr(bs, num_draft_tokens, device)

                kv_indptr = self.kv_indptr[: bs + 1]
                kv_indptr[1 : bs + 1] = torch.cumsum(forward_batch.seq_lens, dim=0)

                kv_indices = self._get_kv_indices_scratch(
                    forward_batch.seq_lens_sum, device
                )

                num_token_blocks = self._kv_index_blocks(bs)
                create_flashinfer_kv_indices_triton[(bs, num_token_blocks)](
                    self.req_to_token,
                    forward_batch.req_pool_indices,
                    forward_batch.seq_lens,
                    kv_indptr,
                    None,
                    kv_indices,
                    self.req_to_token.stride(0),
                    TOKEN_BLOCK_PARALLEL=num_token_blocks > 1,
                )

                if _use_mla_ps_kernel:
                    max_seqlen_qo = num_draft_tokens
                    (
                        work_metadata,
                        work_indptr,
                        work_info_set,
                        reduce_indptr,
                        reduce_final_map,
                        reduce_partial_map,
                    ) = self.make_mla_decode_meta_data_buffer(max_seqlen_qo, bs)

                    num_kv_splits = self.max_split_per_batch

                    self.make_mla_meta_data(
                        qo_indptr,
                        kv_indptr,
                        self.kv_last_page_len[:bs],
                        work_metadata,
                        work_info_set,
                        work_indptr,
                        reduce_indptr,
                        reduce_final_map,
                        reduce_partial_map,
                        max_seqlen_qo,
                        fast_mode=fast_mode,
                        max_split_per_batch=num_kv_splits,
                        intra_batch_mode=intra_batch_mode,
                    )

                self.forward_metadata = ForwardMetadata(
                    kv_indptr,
                    kv_indices,
                    qo_indptr,
                    self.kv_last_page_len[:bs],
                    num_draft_tokens,
                    forward_batch.seq_lens_cpu.max().item(),
                    work_metadata=work_metadata,
                    work_info_set=work_info_set,
                    work_indptr=work_indptr,
                    reduce_indptr=reduce_indptr,
                    reduce_final_map=reduce_final_map,
                    reduce_partial_map=reduce_partial_map,
                    num_kv_splits=num_kv_splits,
                    run_graph=False,
                )
            else:
                kv_indices, kv_indptr, qo_indptr, _ = (
                    forward_batch.spec_info.generate_attn_arg_prefill(
                        req_pool_indices=forward_batch.req_pool_indices,
                        paged_kernel_lens=forward_batch.seq_lens,
                        paged_kernel_lens_sum=forward_batch.seq_lens_sum,
                        runner_ids=self.runner_ids,
                        plan=forward_batch.iteration_ids,
                    )
                )
                # CK fallback: publish this step's short qo_indptr into the
                # shared buffer (prompt extend left it at the prompt length),
                # set batch_max_kv_len, and pad the page ids the kernel over-reads.
                kv_indices = _pad_mha_prefill_kv_indices(kv_indices)
                n_qo = qo_indptr.shape[0]
                self.qo_indptr[:n_qo].copy_(qo_indptr)
                qo_indptr = self.qo_indptr[:n_qo]
                # Reuse the guarded batch_max_kv_len computed above: it is None on the
                # sync-free path (e.g. Muse), where seq_lens_cpu is absent and
                # the unified draft-extend path sizes from its page table. A bare
                # seq_lens_cpu.max() here would raise before that path runs.
                if batch_max_kv_len is not None:
                    batch_max_kv_len = int(batch_max_kv_len)
                self.forward_metadata = ForwardMetadata(
                    kv_indptr,
                    kv_indices,
                    qo_indptr,
                    None,
                    forward_batch.spec_info.num_tokens_per_req,
                    batch_max_kv_len,
                )
        elif forward_batch.forward_mode.is_target_verify():
            if self.use_mla:
                draft_num = spec_info.draft_token_num
                device = forward_batch.seq_lens.device
                use_asm_cprr_verify = self._asm_cprr_supports_verify_shape(draft_num)
                if self.dcp_world_size > 1 and not use_asm_cprr_verify:
                    kv_lens = forward_batch.seq_lens.to(torch.int32).clone()
                    kv_lens_sum = forward_batch.seq_lens_sum
                else:
                    kv_lens = forward_batch.seq_lens + draft_num
                    kv_lens_sum = forward_batch.seq_lens_sum + draft_num * bs

                qo_indptr = self.qo_indptr[: bs + 1]
                qo_indptr[: bs + 1] = torch.arange(
                    0,
                    (1 + bs) * draft_num,
                    step=draft_num,
                    dtype=torch.int32,
                    device=device,
                )
                kv_indptr = self.kv_indptr[: bs + 1]
                kv_indptr[1 : bs + 1] = torch.cumsum(kv_lens, dim=0)
                kv_indices = self._get_kv_indices_scratch(
                    kv_lens_sum,
                    device,
                )
                num_token_blocks = self._kv_index_blocks(bs)
                create_flashinfer_kv_indices_triton[(bs, num_token_blocks)](
                    self.req_to_token,
                    forward_batch.req_pool_indices,
                    kv_lens,
                    kv_indptr,
                    None,
                    kv_indices,
                    self.req_to_token.stride(0),
                    TOKEN_BLOCK_PARALLEL=num_token_blocks > 1,
                )

                if self.dcp_world_size > 1:
                    global_kv_indptr = kv_indptr.clone()
                    self._plan_dcp_decode_metadata(
                        kv_indptr,
                        kv_indices,
                        kv_lens,
                        None,
                        bs,
                    )
                    (
                        verify_token_table,
                        local_kv_lens,
                    ) = self._build_dcp_verify_token_table(
                        kv_indptr,
                        forward_batch.req_pool_indices,
                        bs,
                        draft_num,
                        self._dcp_max_local_kv_len(
                            batch_max_kv_len + (draft_num if use_asm_cprr_verify else 0)
                        ),
                    )

                if use_asm_cprr_verify:
                    (
                        cprr_kv_indices,
                        cprr_kv_indptr,
                        cprr_empty_rows,
                    ) = self._build_dcp_verify_ragged_indices(
                        verify_token_table, local_kv_lens, bs, draft_num
                    )
                if _use_mla_ps_kernel and (
                    self.dcp_world_size <= 1 or use_asm_cprr_verify
                ):
                    max_seqlen_qo = draft_num
                    is_cp_round_robin = self.dcp_world_size > 1
                    metadata_heads = (
                        self.cprr_kernel_heads if use_asm_cprr_verify else None
                    )
                    (
                        work_metadata,
                        work_indptr,
                        work_info_set,
                        reduce_indptr,
                        reduce_final_map,
                        reduce_partial_map,
                    ) = self.make_mla_decode_meta_data_buffer(
                        max_seqlen_qo,
                        bs,
                        metadata_fast_mode=(
                            self.cprr_fast_mode if use_asm_cprr_verify else None
                        ),
                        metadata_intra_batch_mode=(
                            self.cprr_intra_batch_mode if use_asm_cprr_verify else None
                        ),
                        nhead_override=metadata_heads,
                        max_split_per_batch=(
                            self.max_split_per_batch if use_asm_cprr_verify else None
                        ),
                    )

                    num_kv_splits = self.max_split_per_batch

                    self.make_mla_meta_data(
                        qo_indptr,
                        cprr_kv_indptr if use_asm_cprr_verify else kv_indptr,
                        self.kv_last_page_len[:bs],
                        work_metadata,
                        work_info_set,
                        work_indptr,
                        reduce_indptr,
                        reduce_final_map,
                        reduce_partial_map,
                        max_seqlen_qo,
                        fast_mode=(
                            self.cprr_fast_mode if use_asm_cprr_verify else fast_mode
                        ),
                        max_split_per_batch=num_kv_splits,
                        intra_batch_mode=(
                            self.cprr_intra_batch_mode
                            if use_asm_cprr_verify
                            else intra_batch_mode
                        ),
                        is_cp_round_robin=is_cp_round_robin,
                        nhead_override=metadata_heads,
                    )

                self.forward_metadata = ForwardMetadata(
                    kv_indptr,
                    kv_indices,
                    qo_indptr,
                    self.kv_last_page_len[:bs],
                    draft_num,
                    None,
                    work_metadata=work_metadata,
                    work_info_set=work_info_set,
                    work_indptr=work_indptr,
                    reduce_indptr=reduce_indptr,
                    reduce_final_map=reduce_final_map,
                    reduce_partial_map=reduce_partial_map,
                    num_kv_splits=num_kv_splits,
                    run_graph=False,
                    local_kv_lens=local_kv_lens,
                    verify_token_table=verify_token_table,
                    global_kv_indptr=global_kv_indptr,
                    use_asm_cprr_verify=use_asm_cprr_verify,
                    cprr_kernel_heads=self.cprr_kernel_heads
                    if use_asm_cprr_verify
                    else 0,
                    cprr_kv_indices=cprr_kv_indices,
                    cprr_kv_indptr=cprr_kv_indptr,
                    cprr_empty_rows=cprr_empty_rows,
                )
            else:
                draft_num = forward_batch.input_ids.shape[0] // bs
                bs = len(forward_batch.req_pool_indices)

                if self._use_unified_verify:
                    page_table, qo_indptr, max_q_len, swa_page_table = (
                        self._build_verify_unified_metadata(
                            bs,
                            forward_batch.seq_lens,
                            forward_batch.req_pool_indices,
                            draft_num,
                        )
                    )
                    batch_max_kv_len = page_table.shape[1] * self.page_size
                    verify_seqlen_k = (
                        forward_batch.seq_lens[:bs] + draft_num
                        if self.muse_reuse_verify_lengths
                        else None
                    )
                    self.forward_metadata = ForwardMetadata(
                        None,  # kv_indptr unused in unified-verify path
                        page_table,  # 2D block page_table stored in kv_indices
                        qo_indptr,
                        None,
                        max_q_len,
                        batch_max_kv_len,
                        max_extend_len=max_q_len,
                        swa_page_table=swa_page_table,
                        swa_out_cache_loc=swa_out_cache_loc,
                        # Same lengths forward_extend would add per layer.
                        verify_seqlen_k=verify_seqlen_k,
                        verify_seqlen_k_i32=(
                            None if verify_seqlen_k is None else verify_seqlen_k.int()
                        ),
                    )
                else:
                    qo_indptr = torch.arange(
                        0,
                        (1 + bs) * draft_num,
                        step=draft_num,
                        dtype=torch.int32,
                        device=self.device,
                    )

                    kv_indptr[1 : bs + 1] = torch.cumsum(forward_batch.seq_lens, dim=0)
                    kv_indptr = kv_indptr[: bs + 1]

                    kv_indices = torch.empty(
                        kv_indptr[-1], dtype=torch.int64, device=self.device
                    )
                    num_token_blocks = self._kv_index_blocks(bs)
                    create_flashinfer_kv_indices_triton[(bs, num_token_blocks)](
                        self.req_to_token,
                        forward_batch.req_pool_indices,
                        forward_batch.seq_lens,
                        kv_indptr,
                        None,
                        kv_indices,
                        self.req_to_token.stride(0),
                        TOKEN_BLOCK_PARALLEL=num_token_blocks > 1,
                    )

                    custom_mask = spec_info.custom_mask
                    seq_mask_len = draft_num * (forward_batch.seq_lens + draft_num)
                    mask_indptr = self.mask_indptr
                    mask_indptr[1 : bs + 1] = torch.cumsum(seq_mask_len[:bs], dim=0)
                    mask_indptr = mask_indptr[: bs + 1]

                    self.forward_metadata = ForwardMetadata(
                        kv_indptr,
                        kv_indices,
                        qo_indptr,
                        None,
                        draft_num,
                        None,
                        custom_mask=custom_mask,
                        mask_indptr=mask_indptr,
                        max_extend_len=draft_num,
                    )
        else:
            prefix_lens = forward_batch.extend_prefix_lens

            if self.use_mla:
                self.mla_indices_updater_prefill.update(
                    forward_batch.req_pool_indices,
                    forward_batch.seq_lens,
                    forward_batch.seq_lens_sum,
                    forward_batch.extend_seq_lens,
                    max(forward_batch.extend_seq_lens_cpu),
                    forward_batch.seq_lens_cpu.max().item(),
                    spec_info=None,
                    plan=forward_batch.iteration_ids,
                )

                max_q_len = self.mla_indices_updater_prefill.max_q_len
                qo_indptr = self.mla_indices_updater_prefill.qo_indptr
                kv_indptr = self.mla_indices_updater_prefill.kv_indptr

                prefill_ps_metadata = None
                if self.use_fp8_prefill_attn:
                    prefill_ps_metadata = self._build_prefill_ps_metadata(
                        qo_indptr=qo_indptr,
                        kv_indptr=kv_indptr,
                        kv_lens_cpu=forward_batch.seq_lens_cpu,
                        num_kv_tokens=forward_batch.seq_lens_sum,
                        max_q_len=max_q_len,
                        # The keys are the whole sequence, and the extend
                        # tokens sit at its tail.
                        is_causal=True,
                        need_lse=False,
                        # Keep the static bound this path has always sized its
                        # partial buffers with, rather than the emitted count.
                        exact_partial_count=False,
                    )

                self.forward_metadata = ForwardMetadata(
                    self.mla_indices_updater_prefill.kv_indptr,
                    self.mla_indices_updater_prefill.kv_indices,
                    qo_indptr,
                    self.kv_last_page_len[:bs],
                    max_q_len,
                    self.mla_indices_updater_prefill.batch_max_kv_len,
                    prefill_ps_metadata=prefill_ps_metadata,
                )
            else:
                self.indices_updater_prefill.update(
                    forward_batch.req_pool_indices,
                    forward_batch.seq_lens,
                    forward_batch.seq_lens_sum,
                    prefix_lens,
                    encoder_lens=forward_batch.encoder_lens,
                    spec_info=None,
                    plan=forward_batch.iteration_ids,
                )

                kv_indices = self.indices_updater_prefill.kv_indices
                if getattr(self, "_muse_ck_block_prefill", False):
                    # CK's 3D fallback treats every token as a one-token page.
                    # Preserve the configured paging for its 4D KV path so
                    # BUFFER_LOAD and unified_attention use the same blocks.
                    batch_max_kv_len = forward_batch.seq_lens_cpu.max().item()
                    max_blocks = (
                        batch_max_kv_len + self.page_size - 1
                    ) // self.page_size
                    kv_indices, swa_page_table = (
                        self._build_unified_page_table_from_ragged(
                            kv_indices,
                            self.indices_updater_prefill.kv_indptr,
                            bs,
                            max_blocks=max_blocks,
                        )
                    )
                elif self.use_sliding_window_kv_pool:
                    # AITER attention kernels (e.g. mha_batch_prefill_func)
                    # require int32 page indices; full_to_swa_index_mapping is
                    # stored as int64.
                    swa_page_table = self.swa_space.ids(
                        self.indices_updater_prefill.kv_indices
                    ).to(torch.int32)

                # Once per batch, not per layer: forward_extend only consumes it.
                # The arch test is not redundant with the flag: the asm guard is
                # gfx95-only, and elsewhere there is no kernel for this shape at
                # all, so building a view we must not pass is wasted work.
                paged_kv_view = None
                if (
                    envs.SGLANG_AITER_PAGED_PREFILL_ASM.get()
                    and is_gfx95_supported()
                    and self.page_size == 64
                    and not self.kv_cache_is_vectorized_5d
                    and not self.use_sliding_window_kv_pool
                    and not self.use_triton_unified_attention
                ):
                    paged_kv_view = _build_paged_kv_view(
                        self.indices_updater_prefill.kv_indices,
                        forward_batch.seq_lens_cpu,
                        self.page_size,
                    )

                self.forward_metadata = ForwardMetadata(
                    self.indices_updater_prefill.kv_indptr,
                    kv_indices,
                    self.indices_updater_prefill.qo_indptr[: bs + 1],
                    None,
                    max(forward_batch.extend_seq_lens_cpu),
                    forward_batch.seq_lens_cpu.max().item(),
                    swa_page_table=swa_page_table,
                    swa_out_cache_loc=swa_out_cache_loc,
                    prefill_seqlen_k=(
                        forward_batch.seq_lens[:bs].to(torch.int32)
                        if getattr(self, "_muse_ck_block_prefill", False)
                        else None
                    ),
                    paged_kv_view=paged_kv_view,
                )

    def _plan_dcp_decode_metadata(
        self,
        kv_indptr: torch.Tensor,
        kv_indices: torch.Tensor,
        kv_lens_gpu: torch.Tensor,
        seq_lens_cpu: Optional[torch.Tensor],
        bs: int,
        static_local_kv_lens_cpu: Optional[torch.Tensor] = None,
    ):
        """Localize kv_indptr / kv_indices to this rank's DCP shard, in place."""
        if static_local_kv_lens_cpu is not None:
            # The planner reads `kv_len_arr_cpu` only for (max, sum), never for
            # the lengths it writes back, so a static upper bound yields the same
            # metadata without the GPU->CPU sync.
            total_local_len = plan_dcp_decode_metadata(
                kv_lens_gpu,
                kv_indptr,
                kv_indices,
                init_metadata_replay=True,
                fast_decode_kwargs={"kv_len_arr_cpu": static_local_kv_lens_cpu},
                bs=bs,
            )
        elif seq_lens_cpu is not None:
            kv_len_arr_cpu = seq_lens_cpu[:bs].to(torch.int32).clone()
            update_local_kv_lens_for_dcp(kv_len_arr_cpu)
            total_local_len = plan_dcp_decode_metadata(
                kv_lens_gpu,
                kv_indptr,
                kv_indices,
                init_metadata_replay=True,
                fast_decode_kwargs={"kv_len_arr_cpu": kv_len_arr_cpu},
                bs=bs,
            )
        else:
            total_local_len = plan_dcp_decode_metadata(
                kv_lens_gpu,
                kv_indptr,
                kv_indices,
                init_metadata_replay=False,
                fast_decode_kwargs={},
                bs=bs,
            )

        # The planner leaves the compacted ids WIDENED (see its docstring), and
        # mla_gluon indexes the pool directly, so collapse them once per forward
        # -- the same contract flashinfer_mla_backend.py follows.
        runner_ids = self.runner_ids
        if total_local_len > 0 and runner_ids.needs_read_translate:
            valid = kv_indices[:total_local_len]
            valid.copy_(runner_ids.translate_dcp_read_ids(valid))

    def _build_dcp_local_kv_lens(
        self,
        kv_indptr: torch.Tensor,
        bs: int,
        out_lens: Optional[torch.Tensor] = None,
    ):
        """This rank's shard length per request, in TOKENS (mla_gluon's
        ``cache_seqlens``). ``kv_indptr`` must already be localized.
        """
        lens = (kv_indptr[1 : bs + 1] - kv_indptr[:bs]).to(torch.int32)
        if out_lens is None:
            return lens
        out_lens.copy_(lens)
        return out_lens

    def _build_dcp_verify_token_table(
        self,
        kv_indptr: torch.Tensor,
        req_pool_indices: torch.Tensor,
        bs: int,
        q_len: int,
        max_local_kv_len: int,
        out: Optional[torch.Tensor] = None,
        out_lens: Optional[torch.Tensor] = None,
    ):
        """Token table + shard lengths for the prefix attention of DCP verify.

        One row per query token, one column per TOKEN (mla_gluon fixes
        PAGE_SIZE at 1). Rows of a request repeat that request's shard.
        """
        local_kv_lens = self._build_dcp_local_kv_lens(kv_indptr, bs)
        n_rows = bs * q_len
        if out is None:
            # The row stride below is a Triton constexpr, so quantize the eager
            # width: every distinct value costs a JIT specialization.
            out = local_kv_lens.new_empty(
                (
                    n_rows,
                    triton.cdiv(max_local_kv_len, _DCP_VERIFY_TABLE_COLS_PER_BLOCK)
                    * _DCP_VERIFY_TABLE_COLS_PER_BLOCK,
                )
            )
        num_cols = out.shape[1]

        # Write each request's row 0 in place: the row stride handed to the
        # kernel spans that request's whole block of q_len rows.
        runner_ids = self.runner_ids
        v2p = runner_ids.full_v2p_table
        create_mla_kv_page_table_for_dcp[
            (bs, triton.cdiv(num_cols, _DCP_VERIFY_TABLE_COLS_PER_BLOCK))
        ](
            self.req_to_token,
            req_pool_indices,
            local_kv_lens,
            out,
            v2p,
            self.req_to_token.stride(0),
            q_len * num_cols,
            PHYSICAL_PAGE_SIZE=1,
            DCP_SIZE=self.dcp_world_size,
            DCP_RANK=get_parallel().attn_dcp_rank,
            PAGES_PER_BLOCK=_DCP_VERIFY_TABLE_COLS_PER_BLOCK,
            HAS_V2P=v2p is not None,
        )
        rows = out.view(bs, q_len, num_cols)
        if q_len > 1:
            # Source is row 0, destination rows 1.., so the copy never overlaps.
            rows[:, 1:, :].copy_(rows[:, :1, :].expand(bs, q_len - 1, num_cols))

        if out_lens is None:
            out_lens = local_kv_lens.new_empty((n_rows,))
        out_lens.view(bs, q_len).copy_(local_kv_lens.unsqueeze(1).expand(bs, q_len))
        return out, out_lens

    def init_cuda_graph_state(
        self,
        max_bs: int,
        max_num_tokens: int,
        kv_indices_buf: Optional[torch.Tensor] = None,
    ):
        # PR #20978 pads max_bs beyond pool_size for higher cuda-graph
        # coverage. Reallocate indptr buffers so they fit the padded max_bs.
        # See: https://github.com/sgl-project/sglang/pull/20978
        if max_bs + 1 > self.kv_indptr.shape[0]:
            self.kv_indptr = torch.zeros(
                (max_bs + 1,), dtype=torch.int32, device=self.device
            )
            self.qo_indptr = torch.zeros(
                (max_bs + 1,), dtype=torch.int32, device=self.device
            )
            self.mask_indptr = torch.zeros(
                (max_bs + 1,), dtype=torch.int64, device=self.device
            )
            if hasattr(self, "qo_indptr_"):
                self.qo_indptr_ = torch.zeros(
                    (max_bs + 1,), dtype=torch.int32, device=self.device
                )

        self.cuda_graph_kv_last_page_len = torch.ones(
            max_bs, dtype=torch.int32, device=self.device
        )
        if self.use_mla and self.dcp_world_size > 1:
            if self.num_draft_tokens:
                # Target-verify flattens the window into single-token rows, so it
                # needs max_bs * num_draft_tokens.
                n_verify_rows = max_bs * self.num_draft_tokens
                self.cuda_graph_verify_local_kv_lens = torch.zeros(
                    (n_verify_rows,), dtype=torch.int32, device=self.device
                )
                self.cuda_graph_verify_token_table = torch.zeros(
                    (n_verify_rows, self._dcp_graph_max_local_kv_len()),
                    dtype=torch.int32,
                    device=self.device,
                )
                # Static per-rank shard bound, one entry per request. Sizes the
                # verify plan without a sync; see _plan_dcp_decode_metadata.
                self.cuda_graph_dcp_static_local_kv_lens = torch.full(
                    (max_bs,),
                    self._dcp_graph_max_local_kv_len(),
                    dtype=torch.int32,
                    device="cpu",
                )
                self.cuda_graph_global_kv_indptr = torch.zeros(
                    (max_bs + 1,), dtype=torch.int32, device=self.device
                )
                self.cuda_graph_cprr_kv_indptr = torch.zeros(
                    (max_bs + 1,), dtype=torch.int32, device=self.device
                )
                self.cuda_graph_cprr_kv_indices = torch.zeros(
                    (max_bs * (self._dcp_graph_max_local_kv_len() + 1),),
                    dtype=torch.int32,
                    device=self.device,
                )
                self.cuda_graph_cprr_empty_rows = torch.zeros(
                    (n_verify_rows,), dtype=torch.bool, device=self.device
                )
        if kv_indices_buf is None:
            # Non-unified AITER CUDA graph paths fill this buffer with flat
            # token-level kv_indices via create_flashinfer_kv_indices_triton
            # (kv_indptr = cumsum(seq_lens)).  Even when the allocator is
            # page-based, these writes are per-token, so page-sized allocation
            # would under-allocate by page_size when page_size > 1.
            # TODO(aiter, page_size>1): root fix is to make page_size>1
            # actually engage the attention kernel (`forward_decode` still
            # calls paged_attention_ragged with view(-1, 1, ...) and
            # block_size=1). That requires a per-page indices kernel + all
            # metadata sites + paged_attention_ragged call site + FP8 KV
            # coordination, after which this allocation can revert to
            # per-page (gated on use_mla).
            # Reserve draft slack: MLA target_verify writes seq_len +
            # num_draft_tokens per row; without it a near-full sequence
            # overflows the buffer. Mirrors dsa / flashmla.
            draft_slack = self.num_draft_tokens or 0
            buffer_numel = max_bs * (self.max_num_pages * self.page_size + draft_slack)
            self.cuda_graph_kv_indices = torch.zeros(
                (buffer_numel,),
                dtype=torch.int32,
                device=self.device,
            )
        else:
            self.cuda_graph_kv_indices = kv_indices_buf

        if self.decode_uses_page_table:
            # Keep a distinct page-table buffer for page-table decode.  Sharing
            # cuda_graph_kv_indices with flat per-token indices makes
            # page-table width ambiguous after the token buffer is expanded.
            self.cuda_graph_page_table = torch.zeros(
                (max_bs, self.max_num_pages),
                dtype=torch.int32,
                device=self.device,
            )

        if self.use_aiter_triton_mla_decode:
            self.cuda_graph_triton_mla_block_tables = torch.zeros(
                (
                    max_bs,
                    triton.cdiv(
                        self.max_kv_len,
                        triton_mla_block_size(self.page_size),
                    ),
                ),
                dtype=torch.int32,
                device=self.device,
            )
            self.cuda_graph_triton_mla_seqused_k = torch.zeros(
                (max_bs,), dtype=torch.int32, device=self.device
            )

        if not self.skip_prefill:
            self.cuda_graph_custom_mask = torch.zeros(
                (max_num_tokens * self.max_kv_len),
                dtype=torch.uint8,
                device=self.device,
            )

        # if self.use_mla and (_use_mla_ps_kernel or self.kv_cache_dtype == fp8_dtype):
        if self.use_mla and (_use_mla_ps_kernel or self.use_mla_dcp_asm):
            # for persistent mla_decode_fwd
            max_seqlen_qo = (
                1 if self.num_draft_tokens is None else self.num_draft_tokens
            )
            metadata_fast_mode, metadata_intra_batch_mode = (
                (True, False) if self.use_mla_dcp_asm else (fast_mode, intra_batch_mode)
            )

            graph_use_asm_cprr_verify = self._asm_cprr_supports_verify_shape(
                self.num_draft_tokens
            )
            (
                self.work_metadata,
                self.work_indptr,
                self.work_info_set,
                self.reduce_indptr,
                self.reduce_final_map,
                self.reduce_partial_map,
            ) = self.make_mla_decode_meta_data_buffer(
                max_seqlen_qo,
                max_bs,
                metadata_fast_mode=(
                    self.cprr_fast_mode
                    if graph_use_asm_cprr_verify
                    else metadata_fast_mode
                ),
                metadata_intra_batch_mode=(
                    self.cprr_intra_batch_mode
                    if graph_use_asm_cprr_verify
                    else metadata_intra_batch_mode
                ),
                nhead_override=(
                    self.cprr_kernel_heads if graph_use_asm_cprr_verify else None
                ),
                max_split_per_batch=(
                    self.max_split_per_batch if graph_use_asm_cprr_verify else None
                ),
            )
            logger.info(
                "aiter DCP cp verify graph buffers: use_asm_cprr_verify=%s num_draft_tokens=%s "
                "max_seqlen_qo=%d max_bs=%d nhead=%s intra=%s split_cap=%s "
                "reduce_partial_map=%d",
                graph_use_asm_cprr_verify,
                self.num_draft_tokens,
                max_seqlen_qo,
                max_bs,
                self.cprr_kernel_heads if graph_use_asm_cprr_verify else None,
                self.cprr_intra_batch_mode
                if graph_use_asm_cprr_verify
                else metadata_intra_batch_mode,
                self.max_split_per_batch if graph_use_asm_cprr_verify else None,
                self.reduce_partial_map.numel(),
            )

        else:
            self.work_metadata = None
            self.work_indptr = None
            self.work_info_set = None

            self.reduce_indptr = None
            self.reduce_final_map = None
            self.reduce_partial_map = None

        if self.use_sliding_window_kv_pool:
            self.cuda_graph_swa_page_table = torch.zeros(
                (max_bs, self.max_num_pages),
                dtype=torch.int32,
                device=self.device,
            )
            # SWA write-target buffer; refilled and bound onto forward_metadata
            # in init_forward_metadata_out_graph before each replay.
            self.cuda_graph_swa_out_cache_loc = torch.zeros(
                (max_num_tokens,),
                dtype=torch.int64,
                device=self.device,
            )
        if self.muse_reuse_verify_lengths:
            # Verify KV lengths, refilled by replay preparation; every layer of the
            # captured graph reads this storage.
            self.cuda_graph_verify_seqlen_k = torch.empty(
                max_bs, dtype=torch.int64, device=self.device
            )
            self.cuda_graph_verify_seqlen_k_i32 = torch.empty(
                max_bs, dtype=torch.int32, device=self.device
            )

    def _apply_cuda_graph_metadata(
        self,
        bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_sum: int,
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
        seq_lens_cpu: Optional[torch.Tensor],
        verify_tokens_per_req: Optional[int],
    ):
        num_kv_splits = None
        # num_kv_splits_indptr = None

        work_metadata = None
        work_info_set = None
        work_indptr = None

        reduce_indptr = None
        reduce_final_map = None
        reduce_partial_map = None

        # DCP metadata which will be populated for MLA decode when dcp enabled
        local_kv_lens = None
        verify_token_table = None
        global_kv_indptr = None
        cprr_kv_indices = cprr_kv_indptr = cprr_empty_rows = None
        use_asm_cprr_verify = False

        swa_page_table = None
        triton_mla_tables = triton_mla_seqused_k = None
        # Unified verify never reads this host max (replay sizes from
        # self.max_kv_len); torch.max(seq_lens).item() would sync every replay.
        batch_max_kv_len = (
            seq_lens_cpu.max().item()
            if seq_lens_cpu is not None
            else None
            if forward_mode.is_target_verify() and self._use_unified_verify
            else torch.max(seq_lens).item()
        )

        if forward_mode.is_decode_or_idle():
            qo_indptr = None
            kv_last_page_len = None
            max_q_len = None

            if spec_info is None or (self.decode_uses_page_table and not self.use_mla):
                if not self.decode_uses_page_table:
                    kv_indptr = self.kv_indptr
                    kv_indptr[1 : bs + 1] = torch.cumsum(seq_lens, dim=0)
                    kv_indptr = kv_indptr[: bs + 1]
                    kv_indices = self.cuda_graph_kv_indices
                    create_flashinfer_kv_indices_triton[(bs,)](
                        self.req_to_token,
                        req_pool_indices,
                        seq_lens,
                        kv_indptr,
                        None,
                        kv_indices,
                        self.req_to_token.stride(0),
                    )

                    if (
                        self.use_mla
                        and self.dcp_world_size > 1
                        and not forward_mode.is_idle()
                    ):
                        kv_lens = seq_lens[:bs].to(torch.int32, copy=True)
                        self._plan_dcp_decode_metadata(
                            kv_indptr,
                            kv_indices,
                            kv_lens,
                            seq_lens_cpu,
                            bs,
                        )
                else:
                    max_q_len = 1
                    kv_indices = self.cuda_graph_page_table

                    if self.use_sliding_window_kv_pool:
                        swa_page_table = self.cuda_graph_swa_page_table

                    if spec_info is not None:
                        self._build_unified_page_table_from_spec(
                            spec_info,
                            bs,
                            dest_buf=kv_indices,
                            swa_dest_buf=swa_page_table,
                        )
                    elif self.use_sliding_window_kv_pool and self.page_size > 1:
                        # Both block tables in one launch (the gather / translate / stride / divide sequence
                        # below is ~14 kernels between decode replays); each row fills its own seq_len's blocks.
                        max_blocks = triton.cdiv(batch_max_kv_len, self.page_size)
                        scatter_req_to_token_to_page_table_kernel[
                            (bs, triton.cdiv(max(max_blocks, 1), 1024))
                        ](
                            self.req_to_token,
                            req_pool_indices,
                            seq_lens,
                            kv_indices,
                            self.req_to_token.stride(0),
                            kv_indices.stride(0),
                            swa_page_table,
                            self.swa_kv_pool.full_to_swa_index_mapping,
                            DRAFT_NUM=0,
                            PAGE_SIZE=self.page_size,
                            BLOCK_SIZE=1024,
                            HAS_SWA=True,
                        )
                    else:
                        page_indices = self.req_to_token[
                            req_pool_indices[:bs], :batch_max_kv_len
                        ]

                        if self.use_sliding_window_kv_pool:
                            # AITER attention kernels require int32 page indices;
                            # full_to_swa_index_mapping is stored as int64.
                            swa_page_indices = self.swa_space.ids(page_indices).to(
                                torch.int32
                            )

                            page_indices = self._transform_table_1_to_real(page_indices)
                            swa_page_indices = self._transform_table_1_to_real(
                                swa_page_indices
                            )

                            new_rows = swa_page_indices.shape[0]
                            new_cols = swa_page_indices.shape[1]

                            kv_indices[:new_rows, :new_cols].copy_(page_indices)
                            swa_page_table = self.cuda_graph_swa_page_table
                            swa_page_table[:new_rows, :new_cols].copy_(swa_page_indices)
                        else:
                            page_indices = self._transform_table_1_to_real(page_indices)
                            new_rows = page_indices.shape[0]
                            new_cols = page_indices.shape[1]
                            kv_indices[:new_rows, :new_cols].copy_(page_indices)

                    qo_indptr = self.qo_indptr_unified_decode[: bs + 1]

                    kv_indptr = None
            else:
                kv_indptr, kv_indices = spec_info.kv_indptr, spec_info.kv_indices

            if self.use_mla:
                qo_indptr = self.qo_indptr_[: bs + 1]
                qo_indptr[1 : bs + 1] = torch.cumsum(
                    self.cuda_graph_kv_last_page_len[:bs], dim=0
                )
                kv_last_page_len = self.cuda_graph_kv_last_page_len[:bs]
                max_q_len = 1

                if self._uses_aiter_triton_mla_decode(forward_mode, spec_info):
                    # Columns past batch_max_kv_len keep stale ids the kernel never reads.
                    triton_mla_tables = self.cuda_graph_triton_mla_block_tables[:bs]
                    tables = triton_mla_block_tables(
                        req_to_token=self.req_to_token,
                        req_pool_indices=req_pool_indices[:bs],
                        batch_max_kv_len=batch_max_kv_len,
                        page_size=self.page_size,
                    )
                    triton_mla_tables[:, : tables.shape[1]].copy_(tables)
                    triton_mla_seqused_k = self.cuda_graph_triton_mla_seqused_k[:bs]
                    triton_mla_seqused_k.copy_(seq_lens[:bs])
                elif self.gfx1250_mla_asm_decode:
                    self._build_asm_mla_page_table(req_pool_indices, seq_lens, bs)
                elif self._use_mla_decode_persist_metadata():
                    metadata_fast_mode, metadata_intra_batch_mode = (
                        self._mla_decode_metadata_modes()
                    )
                    num_kv_splits = self.max_split_per_batch

                    self.make_mla_meta_data(
                        qo_indptr,
                        kv_indptr,
                        kv_last_page_len,
                        self.work_metadata,
                        self.work_info_set,
                        self.work_indptr,
                        self.reduce_indptr,
                        self.reduce_final_map,
                        self.reduce_partial_map,
                        max_q_len,
                        fast_mode=metadata_fast_mode,
                        max_split_per_batch=num_kv_splits,
                        intra_batch_mode=metadata_intra_batch_mode,
                    )

                    work_metadata = self.work_metadata
                    work_info_set = self.work_info_set
                    work_indptr = self.work_indptr

                    reduce_indptr = self.reduce_indptr
                    reduce_final_map = self.reduce_final_map
                    reduce_partial_map = self.reduce_partial_map

            self.forward_metadata = ForwardMetadata(
                kv_indptr,
                kv_indices,
                qo_indptr,
                kv_last_page_len,
                max_q_len,
                batch_max_kv_len,
                work_metadata=work_metadata,
                work_info_set=work_info_set,
                work_indptr=work_indptr,
                reduce_indptr=reduce_indptr,
                reduce_final_map=reduce_final_map,
                reduce_partial_map=reduce_partial_map,
                num_kv_splits=num_kv_splits,
                swa_page_table=swa_page_table,
                # num_kv_splits_indptr=num_kv_splits_indptr,
                triton_mla_block_tables=triton_mla_tables,
                triton_mla_seqused_k=triton_mla_seqused_k,
            )

        elif forward_mode.is_target_verify():
            bs = len(req_pool_indices)
            assert verify_tokens_per_req is not None
            # MLA uses a fixed draft length (num_draft_tokens); the non-MLA
            # unified path derives it per batch from input_ids.
            tokens_per_req = (
                self.num_draft_tokens if self.use_mla else verify_tokens_per_req
            )
            qo_indptr = self.qo_indptr[: bs + 1]
            qo_indptr[: bs + 1] = torch.arange(
                0,
                (1 + bs) * tokens_per_req,
                step=tokens_per_req,
                dtype=torch.int32,
                device=self.device,
            )
            if self.use_mla:
                use_asm_cprr_verify = self._asm_cprr_supports_verify_shape(
                    self.num_draft_tokens
                )
                kv_lens = (
                    seq_lens
                    if (self.dcp_world_size > 1 and not use_asm_cprr_verify)
                    else seq_lens + self.num_draft_tokens
                )
            else:
                kv_lens = seq_lens
            if self.use_muse_attention_paths and self._use_unified_verify:
                # Unified verify reads the block page table only; the token-level
                # KV index build (cumsum + index kernel over the whole context)
                # would be wasted replay preparation.
                kv_indptr = kv_indices = None
            else:
                kv_indptr = self.kv_indptr[: bs + 1]
                kv_indptr[1 : bs + 1] = torch.cumsum(kv_lens, dim=0)
                kv_indices = self.cuda_graph_kv_indices
                # seq_lens_sum is None at capture (dummy seq_lens); only check on replay.
                if seq_lens_sum is not None:
                    kv_indices_used = seq_lens_sum + (
                        self.num_draft_tokens * bs if self.use_mla else 0
                    )
                    assert_buffer_fits(
                        kv_indices_used,
                        kv_indices.numel(),
                        "aiter target_verify kv_indices",
                        bs=bs,
                        seq_lens_sum=seq_lens_sum,
                    )
                num_token_blocks = self._kv_index_blocks(bs)
                create_flashinfer_kv_indices_triton[(bs, num_token_blocks)](
                    self.req_to_token,
                    req_pool_indices,
                    kv_lens,
                    kv_indptr,
                    None,
                    kv_indices,
                    self.req_to_token.stride(0),
                    TOKEN_BLOCK_PARALLEL=num_token_blocks > 1,
                )
            kv_last_page_len = self.cuda_graph_kv_last_page_len[:bs]

            if self.use_mla and self.dcp_world_size > 1:
                global_kv_indptr = self.cuda_graph_global_kv_indptr[: bs + 1]
                global_kv_indptr.copy_(kv_indptr[: bs + 1])
                # kv_lens, as in eager: the asm cp verify reads the verify window
                # from the cache, so its shard must span the draft tokens too.
                self._plan_dcp_decode_metadata(
                    kv_indptr,
                    kv_indices,
                    # A copy even at int32: the planner localizes it in place, and on
                    # the Gluon route kv_lens is the batch's seq_lens itself.
                    kv_lens[:bs].to(torch.int32, copy=True),
                    None,
                    bs,
                    static_local_kv_lens_cpu=self.cuda_graph_dcp_static_local_kv_lens[
                        :bs
                    ],
                )
                n_rows = bs * self.num_draft_tokens
                (
                    verify_token_table,
                    local_kv_lens,
                ) = self._build_dcp_verify_token_table(
                    kv_indptr,
                    req_pool_indices,
                    bs,
                    self.num_draft_tokens,
                    self._dcp_graph_max_local_kv_len(),
                    out=self.cuda_graph_verify_token_table[:n_rows],
                    out_lens=self.cuda_graph_verify_local_kv_lens[:n_rows],
                )
                if use_asm_cprr_verify:
                    (
                        cprr_kv_indices,
                        cprr_kv_indptr,
                        cprr_empty_rows,
                    ) = self._build_dcp_verify_ragged_indices(
                        verify_token_table,
                        local_kv_lens,
                        bs,
                        self.num_draft_tokens,
                        out_indices=self.cuda_graph_cprr_kv_indices,
                        out_indptr=self.cuda_graph_cprr_kv_indptr,
                        out_empty=self.cuda_graph_cprr_empty_rows,
                    )

            if self.use_mla:
                max_q_len = self.num_draft_tokens
                if _use_mla_ps_kernel and (
                    self.dcp_world_size <= 1 or use_asm_cprr_verify
                ):
                    num_kv_splits = self.max_split_per_batch
                    is_cp_round_robin = self.dcp_world_size > 1

                    self.make_mla_meta_data(
                        qo_indptr,
                        cprr_kv_indptr if use_asm_cprr_verify else kv_indptr,
                        kv_last_page_len,
                        self.work_metadata,
                        self.work_info_set,
                        self.work_indptr,
                        self.reduce_indptr,
                        self.reduce_final_map,
                        self.reduce_partial_map,
                        max_q_len,
                        fast_mode=(
                            self.cprr_fast_mode if use_asm_cprr_verify else fast_mode
                        ),
                        max_split_per_batch=num_kv_splits,
                        intra_batch_mode=(
                            self.cprr_intra_batch_mode
                            if use_asm_cprr_verify
                            else intra_batch_mode
                        ),
                        is_cp_round_robin=is_cp_round_robin,
                        nhead_override=(
                            self.cprr_kernel_heads if use_asm_cprr_verify else None
                        ),
                    )

                    work_metadata = self.work_metadata
                    work_info_set = self.work_info_set
                    work_indptr = self.work_indptr

                    reduce_indptr = self.reduce_indptr
                    reduce_final_map = self.reduce_final_map
                    reduce_partial_map = self.reduce_partial_map

                self.forward_metadata = ForwardMetadata(
                    kv_indptr,
                    kv_indices,
                    qo_indptr,
                    kv_last_page_len,
                    max_q_len,
                    batch_max_kv_len,
                    work_metadata=work_metadata,
                    work_info_set=work_info_set,
                    work_indptr=work_indptr,
                    reduce_indptr=reduce_indptr,
                    reduce_final_map=reduce_final_map,
                    reduce_partial_map=reduce_partial_map,
                    num_kv_splits=num_kv_splits,
                    local_kv_lens=local_kv_lens,
                    verify_token_table=verify_token_table,
                    global_kv_indptr=global_kv_indptr,
                    use_asm_cprr_verify=use_asm_cprr_verify,
                    cprr_kernel_heads=self.cprr_kernel_heads
                    if use_asm_cprr_verify
                    else 0,
                    cprr_kv_indices=cprr_kv_indices,
                    cprr_kv_indptr=cprr_kv_indptr,
                    cprr_empty_rows=cprr_empty_rows,
                )
            else:
                max_q_len = verify_tokens_per_req
                if self._use_unified_verify:
                    page_table = self.cuda_graph_page_table[:bs]

                    swa_page_table = None

                    if self.use_sliding_window_kv_pool:
                        swa_page_table = self.cuda_graph_swa_page_table.view(
                            -1, self.max_num_pages
                        )[:bs]

                    _page_table, _qo_indptr, _max_q_len, _swa_page_table = (
                        self._build_verify_unified_metadata(
                            bs,
                            seq_lens,
                            req_pool_indices,
                            verify_tokens_per_req,
                            page_table_dest=page_table,
                            swa_page_table_dest=swa_page_table,
                        )
                    )

                    max_kv_len_unified = self.max_num_pages * self.page_size
                    verify_seqlen_k = verify_seqlen_k_i32 = None
                    if self.muse_reuse_verify_lengths:
                        verify_seqlen_k = self.cuda_graph_verify_seqlen_k[:bs]
                        torch.add(
                            seq_lens[:bs], verify_tokens_per_req, out=verify_seqlen_k
                        )
                        verify_seqlen_k_i32 = self.cuda_graph_verify_seqlen_k_i32[:bs]
                        verify_seqlen_k_i32.copy_(verify_seqlen_k)
                    self.forward_metadata = ForwardMetadata(
                        None,
                        _page_table,
                        _qo_indptr,
                        kv_last_page_len,
                        _max_q_len,
                        max_kv_len_unified,
                        max_extend_len=_max_q_len,
                        swa_page_table=_swa_page_table,
                        verify_seqlen_k=verify_seqlen_k,
                        verify_seqlen_k_i32=verify_seqlen_k_i32,
                    )
                else:
                    # Key the mask on config, not the per-call tensor: the capture
                    # dummy is non-None but the real DSpark verify mask is
                    # None, so keying off the tensor would bake USE_CUSTOM_MASK=True
                    # at capture and read a stale buffer at replay. Both None here.
                    if self._dspark_verify or spec_info.custom_mask is None:
                        custom_mask = None
                    else:
                        custom_mask = self.cuda_graph_custom_mask
                        custom_mask[: spec_info.custom_mask.shape[0]] = (
                            spec_info.custom_mask
                        )
                    seq_mask_len = max_q_len * (seq_lens + max_q_len)
                    mask_indptr = self.mask_indptr[: bs + 1]
                    mask_indptr[1 : bs + 1] = torch.cumsum(seq_mask_len, dim=0)

                    self.forward_metadata = ForwardMetadata(
                        kv_indptr,
                        kv_indices,
                        qo_indptr,
                        kv_last_page_len,
                        max_q_len,
                        batch_max_kv_len,
                        custom_mask=custom_mask,
                        mask_indptr=mask_indptr,
                        max_extend_len=max_q_len,
                    )
        elif forward_mode.is_draft_extend_v2():
            # EAGLE V2: Fixed num_draft_tokens per batch
            self._ensure_spec_v2_topk_supported()
            seq_lens = seq_lens[:bs]
            num_tokens_per_req = self._resolve_v2_num_draft_tokens()
            extend_lens = torch.full(
                (bs,), num_tokens_per_req, dtype=torch.int32, device=seq_lens.device
            )

            qo_indptr = self.qo_indptr[: bs + 1]
            qo_indptr[1 : bs + 1] = torch.cumsum(extend_lens, dim=0)
            kv_indptr = self.kv_indptr[: bs + 1]
            kv_indptr[1 : bs + 1] = torch.cumsum(seq_lens, dim=0)
            kv_indices = self.cuda_graph_kv_indices
            num_token_blocks = self._kv_index_blocks(bs)
            create_flashinfer_kv_indices_triton[(bs, num_token_blocks)](
                self.req_to_token,
                req_pool_indices,
                seq_lens,
                kv_indptr,
                None,
                kv_indices,
                self.req_to_token.stride(0),
                TOKEN_BLOCK_PARALLEL=num_token_blocks > 1,
            )

            kv_last_page_len = self.cuda_graph_kv_last_page_len[:bs]
            max_q_len = num_tokens_per_req

            if self.use_mla and _use_mla_ps_kernel:
                num_kv_splits = self.max_split_per_batch

                self.make_mla_meta_data(
                    qo_indptr,
                    kv_indptr,
                    kv_last_page_len,
                    self.work_metadata,
                    self.work_info_set,
                    self.work_indptr,
                    self.reduce_indptr,
                    self.reduce_final_map,
                    self.reduce_partial_map,
                    max_q_len,
                    fast_mode=fast_mode,
                    max_split_per_batch=num_kv_splits,
                    intra_batch_mode=intra_batch_mode,
                )

                work_metadata = self.work_metadata
                work_info_set = self.work_info_set
                work_indptr = self.work_indptr

                reduce_indptr = self.reduce_indptr
                reduce_final_map = self.reduce_final_map
                reduce_partial_map = self.reduce_partial_map

            self.forward_metadata = ForwardMetadata(
                kv_indptr,
                kv_indices,
                qo_indptr,
                kv_last_page_len,
                max_q_len,
                batch_max_kv_len,
                work_metadata=work_metadata,
                work_info_set=work_info_set,
                work_indptr=work_indptr,
                reduce_indptr=reduce_indptr,
                reduce_final_map=reduce_final_map,
                reduce_partial_map=reduce_partial_map,
                num_kv_splits=num_kv_splits,
            )
        else:
            raise ValueError("Invalid forward mode")

    def get_cuda_graph_seq_len_fill_value(self):
        return 1 if self.num_draft_tokens is None else self.num_draft_tokens

    def update_verify_buffers_to_fill_after_draft(
        self, spec_info: SpecInput, cuda_graph_bs: Optional[int]
    ):
        # AITER verify path does not require post-draft buffer patching currently.
        # This override prevents overlap-plan stream mode from failing with the
        # base class NotImplementedError.
        pass

    def _use_fused_fp8_kv_write(self, layer: RadixAttention) -> bool:
        # Fused write reuses K's num_heads/head_dim for V, so it needs FP8,
        # non-MLA, non-SWA, and matching K/V head count + head_dim.
        return (
            self.kv_cache_dtype == fp8_dtype
            and not self.use_mla
            and not self.use_sliding_window_kv_pool
            and layer.tp_k_head_num == layer.tp_v_head_num
            and layer.qk_head_dim == layer.v_head_dim
        )

    def init_mha_chunk_metadata(
        self, forward_batch: ForwardBatch, disable_flashinfer_ragged: bool = False
    ) -> None:
        """Build the chunked-prefix route's PS metadata, once per forward.

        Its attentions each attend a subset of the sequence, while
        init_forward_metadata's PS metadata covers the whole sequence.
        """
        # The one-shot core calls this hook too, with num_prefix_chunks 0.
        if not forward_batch.num_prefix_chunks or not self.use_fp8_prefill_attn:
            return

        # Both passes query the extend tokens, so they share qo_indptr.
        extend_lens_cpu = torch.tensor(
            forward_batch.extend_seq_lens_cpu, dtype=torch.int32
        )
        qo_indptr_cpu = torch.zeros(len(extend_lens_cpu) + 1, dtype=torch.int32)
        qo_indptr_cpu[1:] = torch.cumsum(extend_lens_cpu, dim=0)
        qo_indptr = self.forward_metadata.qo_indptr
        max_q_len = self.forward_metadata.max_q_len

        # disable_flashinfer_ragged asks for no ragged pass. The skip-prefix
        # pass is this backend's ragged one, so leave it on the varlen path.
        if not disable_flashinfer_ragged:
            self.forward_metadata.chunked_skip_prefix_ps_metadata = (
                self._build_prefill_ps_metadata(
                    qo_indptr=qo_indptr,
                    qo_indptr_cpu=qo_indptr_cpu,
                    kv_indptr=qo_indptr,
                    kv_indptr_cpu=qo_indptr_cpu,
                    kv_lens_cpu=extend_lens_cpu,
                    num_kv_tokens=int(qo_indptr_cpu[-1]),
                    max_q_len=max_q_len,
                    is_causal=True,
                    need_lse=True,
                )
            )

        metadatas: list[Optional[MlaPrefillPsMetadata]] = []
        for i in range(forward_batch.num_prefix_chunks):
            chunk_lens_cpu = forward_batch.prefix_chunk_seq_lens_cpu[i].to(torch.int32)
            if forward_batch.prefix_chunk_has_zero_kv[i]:
                # None leaves the chunk to bf16 varlen in _forward_extend_prefix_chunk;
                # the extended paths plan the requests that have keys instead.
                metadatas.append(
                    self._build_active_prefix_chunk_ps_metadata(
                        chunk_lens_cpu=chunk_lens_cpu,
                        extend_lens_cpu=extend_lens_cpu,
                    )
                    if self.mla_fp8_prefill_extended and chunk_lens_cpu.any()
                    else None
                )
                continue
            chunk_indptr_cpu = torch.zeros(len(chunk_lens_cpu) + 1, dtype=torch.int32)
            chunk_indptr_cpu[1:] = torch.cumsum(chunk_lens_cpu, dim=0)
            metadatas.append(
                self._build_prefill_ps_metadata(
                    qo_indptr=qo_indptr,
                    qo_indptr_cpu=qo_indptr_cpu,
                    kv_indptr=forward_batch.prefix_chunk_cu_seq_lens[i],
                    kv_indptr_cpu=chunk_indptr_cpu,
                    kv_lens_cpu=chunk_lens_cpu,
                    num_kv_tokens=forward_batch.prefix_chunk_num_tokens[i],
                    max_q_len=max_q_len,
                    # Every key in a prefix chunk precedes every extend token.
                    is_causal=False,
                    need_lse=True,
                )
            )
        self.forward_metadata.chunked_prefix_ps_metadatas = metadatas

    def _build_active_prefix_chunk_ps_metadata(
        self,
        *,
        chunk_lens_cpu: torch.Tensor,
        extend_lens_cpu: torch.Tensor,
    ) -> MlaPrefillPsMetadata:
        # The PS scheduler rejects a request without keys;
        # the chunk's k/v hold the others' keys in order, so the identity page table holds.
        active = chunk_lens_cpu > 0
        q_lens_cpu = extend_lens_cpu[active]
        # Every request in an extend batch has at least one extend token.
        assert q_lens_cpu.any(), "a prefix chunk with keys needs a query row"
        kv_lens_cpu = chunk_lens_cpu[active]
        qo_indptr_cpu = torch.zeros(len(q_lens_cpu) + 1, dtype=torch.int32)
        qo_indptr_cpu[1:] = torch.cumsum(q_lens_cpu, dim=0)
        kv_indptr_cpu = torch.zeros(len(kv_lens_cpu) + 1, dtype=torch.int32)
        kv_indptr_cpu[1:] = torch.cumsum(kv_lens_cpu, dim=0)

        active_rows = torch.repeat_interleave(
            input=active, repeats=extend_lens_cpu.long()
        )
        active_rows = active_rows.nonzero().flatten()
        first_row, last_row = int(active_rows[0]), int(active_rows[-1])
        if last_row - first_row + 1 == len(active_rows):
            rows = slice(first_row, last_row + 1)
        else:
            rows = active_rows.to(self.device)

        return self._build_prefill_ps_metadata(
            qo_indptr=qo_indptr_cpu.to(self.device),
            qo_indptr_cpu=qo_indptr_cpu,
            kv_indptr=kv_indptr_cpu.to(self.device),
            kv_indptr_cpu=kv_indptr_cpu,
            kv_lens_cpu=kv_lens_cpu,
            num_kv_tokens=int(kv_indptr_cpu[-1]),
            max_q_len=int(q_lens_cpu.max()),
            is_causal=False,
            need_lse=True,
            active_q_rows=rows,
        )

    def _build_prefill_ps_metadata(
        self,
        *,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        kv_lens_cpu: torch.Tensor,
        num_kv_tokens: int,
        max_q_len: int,
        is_causal: bool,
        need_lse: bool,
        qo_indptr_cpu: Optional[torch.Tensor] = None,
        kv_indptr_cpu: Optional[torch.Tensor] = None,
        exact_partial_count: bool = True,
        active_q_rows: Optional[Union[slice, torch.Tensor]] = None,
    ) -> MlaPrefillPsMetadata:
        """Plan one asm-prefill PS metadata over the key set the caller names."""
        (
            work_metadata,
            work_indptr,
            work_info_set,
            reduce_indptr,
            reduce_final_map,
            reduce_partial_map,
        ) = self.make_mla_prefill_ps_meta_data_buffer(
            len(kv_lens_cpu), max_q_len, self._prefill_qlen_granularity
        )
        self.make_mla_prefill_ps_meta_data(
            qo_indptr if qo_indptr_cpu is None else qo_indptr_cpu,
            kv_indptr if kv_indptr_cpu is None else kv_indptr_cpu,
            kv_lens_cpu,
            work_metadata,
            work_indptr,
            work_info_set,
            reduce_indptr,
            reduce_final_map,
            reduce_partial_map,
            is_causal=is_causal,
            need_lse=need_lse,
        )
        if exact_partial_count:
            # One D2H sync per PS metadata, once per forward rather than per
            # layer. get_ps_metadata_v1 already pays several.
            num_partial_tiles = int(reduce_indptr[-1].item())
            if need_lse:
                assert num_partial_tiles > 0, (
                    "the scheduler emitted no partial tiles, so mla_reduce_v1 "
                    "would write no LSE for this partition"
                )
            if num_partial_tiles:
                max_partial_row = int(reduce_partial_map[:num_partial_tiles].max())
                assert (
                    max_partial_row + _PREFILL_TILE_Q
                    <= num_partial_tiles * _PREFILL_TILE_Q
                ), (
                    f"reduce_partial_map reaches row {max_partial_row} and the "
                    f"tile is {_PREFILL_TILE_Q} rows, but the partial buffers "
                    f"hold only {num_partial_tiles * _PREFILL_TILE_Q} rows"
                )
        else:
            num_partial_tiles = reduce_partial_map.size(0)
        return MlaPrefillPsMetadata(
            qo_indptr=qo_indptr,
            kv_indptr=kv_indptr,
            # The k/v handed to the kernel are contiguous and in key order, so
            # the page table is the identity.
            kv_indices=self._get_arange(num_kv_tokens),
            work_metadata=work_metadata,
            work_indptr=work_indptr,
            work_info_set=work_info_set,
            reduce_indptr=reduce_indptr,
            reduce_final_map=reduce_final_map,
            reduce_partial_map=reduce_partial_map,
            max_q_len=max_q_len,
            is_causal=is_causal,
            need_lse=need_lse,
            num_partial_tiles=num_partial_tiles,
            active_q_rows=active_q_rows,
        )

    def pack_prefix_chunk_kv(
        self,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Only when every chunk has PS metadata do all of them run the asm fp8 kernel at unit K/V scale,
        # so one pass writes both in fp8; otherwise they stay bf16 (the fp8 kernel path casts bf16 itself).
        ps_metadatas = self.forward_metadata.chunked_prefix_ps_metadatas
        if ps_metadatas is not None and all(ps is not None for ps in ps_metadatas):
            return mla_kv_pack_quantize_fp8(
                k_nope=k_nope, k_pe=k_pe, v=v, fp8_dtype=fp8_dtype, enable_pdl=False
            )
        nope_dim = k_nope.shape[-1]
        k = k_nope.new_empty((*k_nope.shape[:-1], nope_dim + k_pe.shape[-1]))
        k[..., :nope_dim] = k_nope
        k[..., nope_dim:] = k_pe
        return k, v

    def _forward_extend_prefix_chunk(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ):
        idx = forward_batch.prefix_chunk_idx
        ps_metadatas = self.forward_metadata.chunked_prefix_ps_metadatas
        ps = ps_metadatas[idx] if ps_metadatas is not None else None
        if ps is not None:
            rows = ps.active_q_rows
            if rows is None:
                return self._mla_fp8_prefill_attn_ps(q=q, k=k, v=v, layer=layer, ps=ps)
            out_rows, lse_rows = self._mla_fp8_prefill_attn_ps(
                q=q[rows], k=k, v=v, layer=layer, ps=ps
            )
            # merge_state weights a -inf LSE row by zero,
            # so its output only has to be finite.
            output = out_rows.new_zeros((q.shape[0], *out_rows.shape[1:]))
            lse = lse_rows.new_full((q.shape[0], lse_rows.shape[1]), float("-inf"))
            output[rows] = out_rows
            lse[rows] = lse_rows
            return output, lse

        output, lse = flash_attn_varlen_func(
            q,
            k,
            v,
            self.forward_metadata.qo_indptr,
            forward_batch.prefix_chunk_cu_seq_lens[idx],
            self.forward_metadata.max_q_len,
            forward_batch.prefix_chunk_max_seq_lens[idx],
            softmax_scale=layer.scaling,
            causal=False,
            return_lse=True,
        )[:2]
        # the merge_state_triton needs lse layout [tokens, heads].
        # See https://github.com/sgl-project/sglang/blob/98fce73d5bd0a25afe7d68443d314190b1c47e64/python/sglang/kernels/ops/attention/merge_state.py#L13-L15
        return output, lse.transpose(0, 1).contiguous()

    def _forward_extend_skip_prefix(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
    ):
        ps = self.forward_metadata.chunked_skip_prefix_ps_metadata
        if ps is not None:
            return self._mla_fp8_prefill_attn_ps(q, k, v, layer, ps)

        qo_indptr = self.forward_metadata.qo_indptr
        max_q_len = self.forward_metadata.max_q_len
        output, lse = flash_attn_varlen_func(
            q,
            k,
            v,
            qo_indptr,
            qo_indptr,
            max_q_len,
            max_q_len,
            softmax_scale=layer.scaling,
            causal=True,
            return_lse=True,
        )[:2]
        # the merge_state_triton needs lse layout [tokens, heads].
        # See https://github.com/sgl-project/sglang/blob/98fce73d5bd0a25afe7d68443d314190b1c47e64/python/sglang/kernels/ops/attention/merge_state.py#L13-L15
        return output, lse.transpose(0, 1).contiguous()

    @staticmethod
    def _reject_deterministic_fp8_kv_prefill(prefill_backend, kv_cache_dtype):
        """Reject aiter prefill on an fp8 KV cache in deterministic mode.

        The argument check accepts aiter prefill with ``--kv-cache-dtype auto``,
        but ``auto`` becomes an fp8 KV cache at load time when the checkpoint
        quantizes its KV cache to FP8, and the fp8 KV prefill kernel is not
        batch-invariant. Check the resolved dtype here.
        """
        if prefill_backend == "aiter" and kv_cache_dtype in (
            torch.float8_e4m3fn,
            torch.float8_e4m3fnuz,
            torch.float8_e5m2,
        ):
            raise ValueError(
                "Deterministic inference supports aiter prefill attention only with "
                f"a bf16 KV cache, but the KV cache is {kv_cache_dtype} (with "
                "--kv-cache-dtype auto, the checkpoint's FP8 KV cache quantization "
                "selects fp8). Use --kv-cache-dtype bfloat16 or another "
                "--prefill-attention-backend."
            )

    @staticmethod
    def _reject_target_verify_cross_layer_kv(k, v):
        """Reject cross-layer KV sharing on the legacy ragged target-verify path.

        Cross-layer KV sharing (e.g. Gemma4) passes ``k=v=None`` so the kernel
        reads K/V from the pool. The legacy ``extend_attention_fwd`` path takes
        ragged K/V and has no pool-reading fallback, so it would raise an opaque
        ``AttributeError`` on ``.contiguous``. Fail loudly instead. Inert when
        real K/V is passed.
        """
        if k is None or v is None:
            raise ValueError(
                "aiter target_verify does not support cross-layer KV "
                "sharing (k/v are None). Use the unified verify path "
                "(speculative_eagle_topk=1 and SGLANG_AITER_UNIFIED_VERIFY=1)."
            )

    @staticmethod
    def _reject_paged_decode_sliding_window(layer):
        """Reject sliding-window layers on the aiter paged-decode path.

        ``paged_attention_ragged`` takes no sliding-window argument, so a
        sliding-window layer routed to it would attend over the full context and
        silently return wrong results. Raise instead of silently dropping the
        window. Layers with ``sliding_window_size`` unset or -1 are unaffected.
        """
        if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
            raise ValueError(
                "aiter paged decode cannot honor sliding-window "
                f"attention (layer {layer.layer_id} has "
                f"sliding_window_size={layer.sliding_window_size}). "
                "Enable the unified attention path "
                "(SGLANG_USE_AITER_UNIFIED_ATTN=1) or select a "
                "different attention backend."
            )

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
        sinks=None,
    ):
        self.logits_soft_cap = layer.logit_cap

        if forward_batch.attn_attend_prefix_cache:
            return self._forward_extend_prefix_chunk(q, k, v, layer, forward_batch)

        cache_loc = (
            forward_batch.out_cache_loc
            if not layer.is_cross_attention
            else forward_batch.encoder_out_cache_loc
        )

        k_descale = None
        v_descale = None
        if self.kv_cache_dtype == fp8_dtype:
            k_descale = layer.k_scale if layer.k_scale is not None else self.k_scale
            v_descale = layer.v_scale if layer.v_scale is not None else self.v_scale

        if save_kv_cache and k is not None and self.muse_extend_fly_gfx1250:
            o = self._muse_extend_fly(
                q, k, v, layer, forward_batch, cache_loc, k_descale, v_descale, sinks
            )
            if o is not None:
                return o

        if k is not None:
            assert v is not None
            if save_kv_cache:
                # 5D pool cannot be reshaped to the 4D paged view used by
                # launch_reshape_and_cache_flash; always route through
                # set_kv_buffer which dispatches to the SHUFFLE 5D writer.
                if self.kv_cache_is_vectorized_5d:
                    self.kv_layers.layer(layer.layer_id).store(
                        layer,
                        KVWriteLoc.for_layer(
                            forward_batch,
                            layer,
                            window_locs=window_write_locs(
                                self.runner_ids, self.forward_metadata.swa_out_cache_loc
                            ),
                        ),
                        k,
                        v,
                        k_descale,
                        v_descale,
                    )
                # Only use SWA-specific kv cache write (reshape_and_cache_flash) when
                # both unified attention and sliding window kv pool are active.
                # Non-SWA models (e.g. Qwen3-VL) enabled via SGLANG_USE_AITER_UNIFIED_ATTN
                # use standard set_kv_buffer, as they lack SWA-specific attributes
                # like full_to_swa_index_mapping.
                elif (
                    self.use_triton_unified_attention
                    and self.use_sliding_window_kv_pool
                ):
                    k_cache, v_cache = self.kv_layers.read(layer.layer_id).kv()
                    slot_mapping_swa = self.swa_kv_pool.full_to_swa_index_mapping

                    launch_reshape_and_cache_flash(
                        k.view(-1, layer.tp_k_head_num, layer.qk_head_dim),
                        v.view(-1, layer.tp_v_head_num, layer.v_head_dim),
                        k_cache.view(
                            -1, self.page_size, layer.tp_k_head_num, layer.qk_head_dim
                        ),
                        v_cache.view(
                            -1, self.page_size, layer.tp_v_head_num, layer.v_head_dim
                        ),
                        cache_loc,
                        (
                            slot_mapping_swa.long()
                            if layer.sliding_window_size > 0
                            else None
                        ),
                        k_scale=k_descale,
                        v_scale=v_descale,
                    )
                elif self.use_mla:
                    if self.dcp_world_size > 1:
                        kv_lora_rank = v.shape[-1]
                        self.kv_layers.layer(layer.layer_id).store_mla(
                            layer,
                            KVWriteLoc.for_layer(forward_batch, layer),
                            k[..., :kv_lora_rank],
                            k[..., kv_lora_rank:],
                        )
                    else:
                        self.kv_layers.layer(layer.layer_id).store(
                            layer,
                            KVWriteLoc.for_layer(forward_batch, layer),
                            k,
                            v,
                        )
                elif self._use_fused_fp8_kv_write(layer):
                    # FP8: fuse bf16->fp8 cast + paged write in one kernel.
                    k_cache, v_cache = self.kv_layers.read(layer.layer_id).kv()
                    launch_reshape_and_cache_flash(
                        k.view(-1, layer.tp_k_head_num, layer.qk_head_dim),
                        v.view(-1, layer.tp_v_head_num, layer.v_head_dim),
                        k_cache.view(
                            -1, self.page_size, layer.tp_k_head_num, layer.qk_head_dim
                        ),
                        v_cache.view(
                            -1, self.page_size, layer.tp_v_head_num, layer.v_head_dim
                        ),
                        cache_loc,
                        k_scale=k_descale,
                        v_scale=v_descale,
                    )
                else:
                    self.kv_layers.layer(layer.layer_id).store(
                        layer,
                        KVWriteLoc.for_layer(
                            forward_batch,
                            layer,
                            window_locs=window_write_locs(
                                self.runner_ids, self.forward_metadata.swa_out_cache_loc
                            ),
                        ),
                        k,
                        v,
                        k_descale,
                        v_descale,
                    )

        if self.use_mla:
            max_q_len = self.forward_metadata.max_q_len
            batch_max_kv_len = self.forward_metadata.batch_max_kv_len
            kv_indptr = self.forward_metadata.kv_indptr
            kv_indices = self.forward_metadata.kv_indices
            qo_indptr = self.forward_metadata.qo_indptr
            K_Buffer = self.kv_layers.read(layer.layer_id).key()
            V_Buffer = self.kv_layers.read(layer.layer_id).value()
            kv_lora_rank = V_Buffer.shape[-1]
            qk_rope_head_dim = K_Buffer.shape[-1] - kv_lora_rank

            if (
                forward_batch.forward_mode.is_target_verify()
                and self.dcp_world_size > 1
            ):
                return self._forward_verify_dcp(q, k, layer, k_descale)

            qk_nope_head_dim = k.shape[-1] - qk_rope_head_dim
            assert len(q.shape) == 3
            assert len(k.shape) == 3
            assert len(v.shape) == 3

            if (
                forward_batch.forward_mode.is_extend()
                and not forward_batch.forward_mode.is_target_verify()
                and not forward_batch.forward_mode.is_draft_extend_v2()
            ):
                extend_no_prefix = not any(forward_batch.extend_prefix_lens_cpu)
                if forward_batch.mha_return_lse:
                    return self._forward_extend_skip_prefix(q, k, v, layer)
                if self.dcp_world_size > 1:
                    if self.use_fp8_prefill_attn:
                        return self.mla_fp8_prefill_attn(q, k, v, layer)
                    return flash_attn_varlen_func(
                        q,
                        k,
                        v,
                        qo_indptr,
                        forward_batch.attn_dcp_metadata.dcp_kv_indptr,
                        max_q_len,
                        batch_max_kv_len,
                        softmax_scale=layer.scaling,
                        causal=True,
                    )
                if kv_indices.shape[0] == 0 or extend_no_prefix:
                    if self.use_fp8_prefill_attn:
                        output = self.mla_fp8_prefill_attn(
                            q,
                            k,
                            v,
                            layer,
                        )
                    else:
                        output = flash_attn_varlen_func(
                            q,
                            k,
                            v,
                            qo_indptr,
                            qo_indptr,
                            max_q_len,
                            max_q_len,
                            softmax_scale=layer.scaling,
                            causal=True,
                        )
                    return output
                elif layer.qk_head_dim != (
                    kv_lora_rank + qk_rope_head_dim
                ) and self._mla_prefix_fused_k_applies(qk_rope_head_dim):
                    assert (
                        forward_batch.extend_prefix_lens.shape
                        == forward_batch.extend_seq_lens.shape
                    )
                    return self._mla_prefix_attn_fused(
                        q, layer, kv_indices, qk_nope_head_dim
                    )
                elif layer.qk_head_dim != (kv_lora_rank + qk_rope_head_dim):
                    if self.gfx1250_mla_asm_decode:
                        kvc, k_pe = self.token_to_kv_pool.gather_kv_latent(
                            layer.layer_id, kv_indices, q.dtype
                        )
                    else:
                        K_Buffer = torch.index_select(K_Buffer, 0, kv_indices)
                        kvc, k_pe = torch.split(
                            K_Buffer, [kv_lora_rank, qk_rope_head_dim], dim=-1
                        )

                        if self.kv_cache_dtype == fp8_dtype:
                            dtype = q.dtype

                            kvc = kvc.to(dtype)
                            k_pe = k_pe.to(dtype)

                    if (
                        self.use_fp8_prefill_attn
                        and layer.kv_b_proj.weight.dtype == torch.uint8
                    ):
                        # MXFP4 weights + FP8 prefill: fuse GEMM, nope/v split, and k_pe cat
                        # into a single kernel (fused_gemm_afp4wfp4_split_cat) that writes k and v
                        # directly in FP8, avoiding a separate elementwise cast
                        k, v = layer.kv_b_proj(
                            (
                                kvc.squeeze(1),
                                k_pe.expand(-1, layer.tp_k_head_num, -1),
                                qk_nope_head_dim,
                                layer.v_head_dim,
                                fp8_dtype,
                            )
                        )[0]
                    else:
                        kv = layer.kv_b_proj(kvc.contiguous())[0]

                        kv = kv.view(
                            -1, layer.tp_k_head_num, qk_nope_head_dim + layer.v_head_dim
                        )
                        k, v = torch.split(
                            kv, [qk_nope_head_dim, layer.v_head_dim], dim=-1
                        )
                        k = torch.cat(
                            [
                                k,
                                torch.broadcast_to(
                                    k_pe,
                                    (k_pe.shape[0], layer.tp_k_head_num, k_pe.shape[2]),
                                ),
                            ],
                            dim=-1,
                        )

                    assert (
                        forward_batch.extend_prefix_lens.shape
                        == forward_batch.extend_seq_lens.shape
                    )

                    if self.use_fp8_prefill_attn:
                        return self.mla_fp8_prefill_attn(q, k, v, layer)
                    else:
                        return flash_attn_varlen_func(
                            q,
                            k,
                            v,
                            qo_indptr,
                            kv_indptr,
                            max_q_len,
                            batch_max_kv_len,
                            softmax_scale=layer.scaling,
                            causal=True,
                        )

                else:
                    if self.gfx1250_mla_asm_decode:
                        # mla_prefill_fwd reads the pool as token-major rows.
                        raise RuntimeError(
                            "Absorbed MLA extend is not supported with "
                            "SGLANG_AITER_MLA_DECODE_BACKEND=asm on gfx1250"
                        )
                    if self.head_pad_mode == "zero":
                        # 12 heads/rank (Kimi-K3 TP8): zero-pad q to 16 heads,
                        # run the aiter MLA prefill kernel, slice 12 back.
                        q_in = self._zero_pad_mla_q_heads(q, layer)
                        o = q.new_empty(
                            (q.shape[0], self.num_head_padded, layer.v_head_dim)
                        )
                    else:
                        q_in = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
                        if layer.qk_head_dim != layer.v_head_dim:
                            o = q.new_empty(
                                (q.shape[0], layer.tp_q_head_num * layer.v_head_dim)
                            )
                        else:
                            o = torch.empty_like(q)

                    mla_prefill_fwd(
                        q_in,
                        K_Buffer.view(-1, 1, 1, layer.qk_head_dim),
                        (
                            o.view(-1, self.num_head_padded, layer.v_head_dim)
                            if self.head_pad_mode == "zero"
                            else o.view(-1, layer.tp_q_head_num, layer.v_head_dim)
                        ),
                        qo_indptr,
                        kv_indptr,
                        kv_indices,
                        self.forward_metadata.kv_last_page_len,
                        self.forward_metadata.max_q_len,
                        layer.scaling,
                        layer.logit_cap,
                    )
                    K_Buffer = K_Buffer.view(-1, layer.tp_k_head_num, layer.qk_head_dim)
                    if self.head_pad_mode == "zero":
                        return (
                            o[:, : layer.tp_q_head_num, :]
                            .contiguous()
                            .view(q.shape[0], layer.tp_q_head_num * layer.v_head_dim)
                        )
                    return o
            elif forward_batch.forward_mode.is_target_verify():
                if prefer_mla_gluon_decode(
                    head_pad_mode=getattr(self, "head_pad_mode", "none"),
                    num_head=getattr(self, "num_head", layer.tp_q_head_num),
                    kv_cache_dtype=self.kv_cache_dtype,
                ) and not (
                    _use_mla_ps_kernel
                    and self.mla_verify_backend == "asm"
                    and self._asm_ps_supports_qlen(self.forward_metadata.max_q_len or 1)
                ):
                    return mla_gluon_decode(
                        q=q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
                        k_buffer=K_Buffer,
                        layer=layer,
                        kv_indices=self.forward_metadata.kv_indices,
                        kv_indptr=self.forward_metadata.kv_indptr,
                        sm_scale=layer.scaling,
                        kv_scale=self._resolve_fp8_kv_scale_float(layer, k_descale),
                        min_kv_seq_len=self._resolve_mla_gluon_min_kv_seq_len(
                            forward_batch
                        ),
                        qlen=self.forward_metadata.max_q_len or 1,
                    )

                work_metadata = self.forward_metadata.work_metadata
                work_indptr = self.forward_metadata.work_indptr
                work_info_set = self.forward_metadata.work_info_set

                reduce_indptr = self.forward_metadata.reduce_indptr
                reduce_final_map = self.forward_metadata.reduce_final_map
                reduce_partial_map = self.forward_metadata.reduce_partial_map

                num_kv_splits = self.forward_metadata.num_kv_splits

                o = self._mla_decode_fwd_with_head_pad(
                    q,
                    K_Buffer.view(-1, 1, 1, layer.qk_head_dim),
                    layer,
                    qo_indptr=self.forward_metadata.qo_indptr,
                    kv_indptr=self.forward_metadata.kv_indptr,
                    kv_indices=self.forward_metadata.kv_indices,
                    kv_last_page_lens=self.forward_metadata.kv_last_page_len,
                    max_seqlen_q=self.forward_metadata.max_q_len,
                    sm_scale=layer.scaling,
                    logit_cap=layer.logit_cap,
                    work_meta_data=work_metadata,
                    work_indptr=work_indptr,
                    work_info_set=work_info_set,
                    reduce_indptr=reduce_indptr,
                    reduce_final_map=reduce_final_map,
                    reduce_partial_map=reduce_partial_map,
                    q_scale=k_descale,
                    kv_scale=k_descale,
                    intra_batch_mode=intra_batch_mode,
                    num_kv_splits=num_kv_splits,
                )
                return o
            elif forward_batch.forward_mode.is_draft_extend_v2():
                work_metadata = self.forward_metadata.work_metadata
                work_indptr = self.forward_metadata.work_indptr
                work_info_set = self.forward_metadata.work_info_set

                reduce_indptr = self.forward_metadata.reduce_indptr
                reduce_final_map = self.forward_metadata.reduce_final_map
                reduce_partial_map = self.forward_metadata.reduce_partial_map

                num_kv_splits = self.forward_metadata.num_kv_splits

                if self.forward_metadata.run_graph is not True:
                    bs, q_pad, q_mask = pad_sequence_with_mask(
                        q.view(q.shape[0], -1),
                        qo_indptr[:-1],
                        forward_batch.extend_seq_lens,
                        self.forward_metadata.max_q_len,
                    )
                    o = self._mla_decode_fwd_with_head_pad(
                        q_pad.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
                        K_Buffer.view(-1, 1, 1, layer.qk_head_dim),
                        layer,
                        qo_indptr=self.forward_metadata.qo_indptr,
                        kv_indptr=self.forward_metadata.kv_indptr,
                        kv_indices=self.forward_metadata.kv_indices,
                        kv_last_page_lens=self.forward_metadata.kv_last_page_len,
                        max_seqlen_q=self.forward_metadata.max_q_len,
                        sm_scale=layer.scaling,
                        logit_cap=layer.logit_cap,
                        work_meta_data=work_metadata,
                        work_indptr=work_indptr,
                        work_info_set=work_info_set,
                        reduce_indptr=reduce_indptr,
                        reduce_final_map=reduce_final_map,
                        reduce_partial_map=reduce_partial_map,
                        q_scale=k_descale,
                        kv_scale=k_descale,
                        intra_batch_mode=intra_batch_mode,
                        num_kv_splits=num_kv_splits,
                    )

                    total_valid_q = int(qo_indptr[-1].item())
                    return o[:total_valid_q]
                else:
                    o = self._mla_decode_fwd_with_head_pad(
                        q,
                        K_Buffer.view(-1, 1, 1, layer.qk_head_dim),
                        layer,
                        qo_indptr=self.forward_metadata.qo_indptr,
                        kv_indptr=self.forward_metadata.kv_indptr,
                        kv_indices=self.forward_metadata.kv_indices,
                        kv_last_page_lens=self.forward_metadata.kv_last_page_len,
                        max_seqlen_q=self.forward_metadata.max_q_len,
                        sm_scale=layer.scaling,
                        logit_cap=layer.logit_cap,
                        work_meta_data=work_metadata,
                        work_indptr=work_indptr,
                        work_info_set=work_info_set,
                        reduce_indptr=reduce_indptr,
                        reduce_final_map=reduce_final_map,
                        reduce_partial_map=reduce_partial_map,
                        q_scale=k_descale,
                        kv_scale=k_descale,
                        intra_batch_mode=intra_batch_mode,
                        num_kv_splits=num_kv_splits,
                    )
                    return o
            else:
                raise ValueError(
                    f"Invalid forward mode for MLA prefill: {forward_batch.forward_mode=}"
                )
        else:
            if forward_batch.forward_mode.is_target_verify():
                if layer.qk_head_dim != layer.v_head_dim:
                    o = q.new_empty(
                        (q.shape[0], layer.tp_q_head_num * layer.v_head_dim)
                    )
                else:
                    o = torch.empty_like(q)

                # target_verify goes through unified_attention when topk == 1
                # (the linear draft chain gives a pure causal mask). MLA and
                # draft_extend still use the legacy extend_attention_fwd path.
                if (
                    self._use_unified_verify
                    and forward_batch.forward_mode.is_target_verify()
                ):
                    k_cache, v_cache = self.kv_layers.read(layer.layer_id).kv()
                    page_table = self.forward_metadata.kv_indices
                    batch_max_kv_len = page_table.shape[1] * self.page_size

                    window_size = (-1, -1)

                    if (
                        layer.sliding_window_size is not None
                        and layer.sliding_window_size > -1
                    ):
                        window_size = (layer.sliding_window_size - 1, 0)
                        if self.forward_metadata.swa_page_table is not None:
                            page_table = self.forward_metadata.swa_page_table

                    q_unified = q.view(-1, layer.tp_q_head_num, layer.qk_head_dim)
                    k_unified = k_cache.view(
                        -1, self.page_size, layer.tp_k_head_num, layer.qk_head_dim
                    )
                    v_unified = v_cache.view(
                        -1, self.page_size, layer.tp_v_head_num, layer.v_head_dim
                    )
                    # Shape gate, not a model gate: the kernel is tuned for a 16:1
                    # GQA ratio (block_m=32 -> block_q=2 packs two draft tokens per
                    # tile), and head_dim 256 is the only validated size. The kv-head
                    # count itself is free (kv_head_idx = program_id(1)), but K and V
                    # must share it -- the kernel has a single kv-head grid dim.
                    # Qwen3.5-397B-A17B at TP1/TP2 is the only config known to
                    # match today; any model with the same shapes qualifies.
                    # TODO(yichiche): relax the head_dim gate once other sizes are
                    # measured -- the wrapper passes HEAD_SIZE_PADDED unpadded, so
                    # only powers of 2 work (128/256 OK, 192 is not).
                    num_queries_per_kv = layer.tp_q_head_num // layer.tp_k_head_num
                    use_unified_attention_3d_mtp = (
                        _muse_gfx95_like()
                        and 1 < self.forward_metadata.max_q_len <= 4
                        and batch_max_kv_len > 512
                        and (
                            num_queries_per_kv == 16
                            or (
                                num_queries_per_kv == 8
                                # GQA 8 is validated for the 4-token verify
                                # block; shorter draft configs keep the old path
                                and self.forward_metadata.max_q_len == 4
                                and asm_verify_attn_enabled()
                            )
                        )
                        and layer.tp_k_head_num == layer.tp_v_head_num
                        and layer.qk_head_dim == 256
                        and layer.v_head_dim == 256
                        and self.page_size == 16
                        and q_unified.dtype == torch.bfloat16
                        and k_unified.dtype == fp8_dtype
                        and window_size == (-1, -1)
                        and not layer.logit_cap
                        and sinks is None
                    )
                    # One add per forward, shared by every layer, so the asm kernel's
                    # per-forward seg-plan cache (keyed on this tensor) hits after layer 0.
                    md = self.forward_metadata
                    cap = torch.cuda.is_current_stream_capturing()
                    hit = md.verify_seqused_k
                    if hit is None or hit[0] != cap:
                        hit = md.verify_seqused_k = (
                            cap,
                            forward_batch.seq_lens + md.max_q_len,
                        )
                    seqused_k = hit[1]
                    if use_unified_attention_3d_mtp:
                        unified_attention_3d_mtp_func(
                            q=q_unified,
                            k=k_unified,
                            v=v_unified,
                            out=o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
                            cu_seqlens_q=self.forward_metadata.qo_indptr,
                            seqused_k=seqused_k,
                            max_seqlen_q=self.forward_metadata.max_q_len,
                            max_seqlen_k=batch_max_kv_len,
                            softmax_scale=layer.scaling,
                            block_table=page_table,
                            k_descale=k_descale,
                            v_descale=v_descale,
                        )
                        return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)

                    # seq_lens + draft tokens: precomputed once per batch when
                    # the Muse verify-length reuse is on, else added here, inside
                    # the graph region (a host-side add would allocate a new
                    # tensor each replay and break the captured pointer).
                    seqused_k = self.forward_metadata.verify_seqlen_k
                    if seqused_k is None:
                        seqused_k = (
                            forward_batch.seq_lens + self.forward_metadata.max_q_len
                        )
                    if (
                        self.muse_verify_kernels
                        and not layer.is_cross_attention
                        and layer.qk_head_dim == layer.v_head_dim == 64
                        and _muse_verify_attention(
                            q_unified,
                            k_unified,
                            v_unified,
                            o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
                            self.forward_metadata.qo_indptr,
                            self.forward_metadata.max_q_len,
                            seqused_k,
                            self.forward_metadata.verify_seqlen_k_i32,
                            page_table,
                            layer.scaling,
                            window_size,
                            layer.logit_cap,
                            k_descale,
                            v_descale,
                            sinks,
                            self.muse_verify_kernels,
                        )
                    ):
                        return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)

                    # GQA-packing fix: do NOT expand the single KV head to
                    # tp_q_head_num. Passing K/V with the true kv-head count (exactly
                    # like forward_decode) lets unified_attention derive
                    # num_queries_per_kv = tp_q_head_num (the GQA group) and pack all Q
                    # heads against one KV load. The old stride-0 .expand() made the
                    # wrapper see num_kv_heads=tp_q_head_num -> num_queries_per_kv=1 ->
                    # full MHA tiling (~7x more KV traffic at long context; trace
                    # signature num_query_heads_16/num_queries_per_kv_1). GQA head
                    # mapping here is identical to the proven decode path.

                    unified_attention(
                        q=q_unified,
                        k=k_unified,
                        v=v_unified,
                        out=o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
                        cu_seqlens_q=self.forward_metadata.qo_indptr,
                        seqused_k=seqused_k,
                        max_seqlen_q=self.forward_metadata.max_q_len,
                        max_seqlen_k=batch_max_kv_len,
                        softmax_scale=layer.scaling,
                        causal=True,
                        window_size=window_size,
                        block_table=page_table,
                        softcap=layer.logit_cap,
                        q_descale=None,
                        k_descale=k_descale,
                        v_descale=v_descale,
                        sinks=sinks,
                        **(
                            {"equal_seqlen_q": True}
                            if self.use_muse_attention_paths
                            and _unified_attention_has_equal_seqlen_q
                            and q_unified.shape[0]
                            == self.forward_metadata.max_q_len * seqused_k.shape[0]
                            else {}
                        ),
                    )
                    return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)

                self._reject_target_verify_cross_layer_kv(k, v)

                # extend_attention_fwd takes the KV scales as host floats.
                k_scale = v_scale = 1.0
                if self.kv_cache_dtype == fp8_dtype and layer.k_scale is not None:
                    k_scale, v_scale = layer.k_scale_float, layer.v_scale_float

                self.extend_attention_fwd(
                    q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
                    k.contiguous(),
                    v.contiguous(),
                    o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
                    self.kv_layers.read(layer.layer_id).key(),
                    self.kv_layers.read(layer.layer_id).value(),
                    self.forward_metadata.qo_indptr,
                    self.forward_metadata.kv_indptr,
                    self.forward_metadata.kv_indices,
                    self.forward_metadata.custom_mask,
                    True,  # causal
                    self.forward_metadata.mask_indptr,
                    self.forward_metadata.max_extend_len,
                    k_scale,
                    v_scale,
                    layer.scaling,
                    logit_cap=layer.logit_cap,
                )
                return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)

            # draft_extend (EAGLE-v2 KV catch-up): short Q, long paged KV. Route
            # it to the #30105 unified_attention path. Gating on
            # _use_unified_draft_extend (not _use_unified_verify) lets the
            # default aiter backend take it; topk>1 and the kill switch fall
            # through to the padded CK path below.
            if (
                forward_batch.forward_mode.is_draft_extend_v2()
                and self._use_unified_draft_extend
            ):
                bs = forward_batch.batch_size
                if layer.qk_head_dim != layer.v_head_dim:
                    o = q.new_empty(
                        (q.shape[0], layer.tp_q_head_num * layer.v_head_dim)
                    )
                else:
                    o = torch.empty_like(q)
                k_cache, v_cache = self.kv_layers.read(layer.layer_id).kv()
                page_table, swa_page_table = self._build_unified_page_table_from_spec(
                    self.forward_metadata, bs
                )
                pt = page_table
                de_window = (-1, -1)
                if (
                    layer.sliding_window_size is not None
                    and layer.sliding_window_size > -1
                ):
                    de_window = (layer.sliding_window_size - 1, 0)
                    if swa_page_table is not None:
                        pt = swa_page_table
                kv_indptr = self.forward_metadata.kv_indptr
                # seqused_k MUST be int64 (kv_indptr is int32, so the diff is
                # int32 and has to be widened). unified_attention derives the
                # per-tile KV addresses from this dtype: with an int32
                # seqused_k the whole K/V offset chain stays 32-bit and wraps
                # once a per-layer KV buffer reaches 2 GiB, silently returning
                # NaN. The verify (seq_lens + max_q_len) and decode
                # (seq_lens) call sites pass int64 for the same reason.
                seqused_k = (kv_indptr[1 : bs + 1] - kv_indptr[:bs]).to(torch.int64)
                # draft_extend has ragged short Q (accepted tokens, 1..4); the
                # asm verify kernel serves it via in-kernel tail alignment.
                if (
                    _muse_gfx95_like()
                    and de_window == (-1, -1)
                    and not layer.logit_cap
                    and sinks is None
                    and self.page_size == 16
                    and layer.qk_head_dim == 256
                    and layer.v_head_dim == 256
                    and layer.tp_k_head_num == layer.tp_v_head_num
                    and 1 <= self.forward_metadata.max_q_len <= 4
                    and unified_attention_3d_mtp_ragged_func(
                        q=q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
                        k=k_cache.view(
                            -1, self.page_size, layer.tp_k_head_num, layer.qk_head_dim
                        ),
                        v=v_cache.view(
                            -1, self.page_size, layer.tp_v_head_num, layer.v_head_dim
                        ),
                        out=o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
                        cu_seqlens_q=self.forward_metadata.qo_indptr,
                        seqused_k=seqused_k,
                        max_seqlen_q=self.forward_metadata.max_q_len,
                        max_seqlen_k=pt.shape[1] * self.page_size,
                        softmax_scale=layer.scaling,
                        block_table=pt,
                        k_descale=k_descale,
                        v_descale=v_descale,
                    )
                ):
                    return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)
                unified_attention(
                    q=q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
                    k=k_cache.view(
                        -1, self.page_size, layer.tp_k_head_num, layer.qk_head_dim
                    ),
                    v=v_cache.view(
                        -1, self.page_size, layer.tp_v_head_num, layer.v_head_dim
                    ),
                    out=o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
                    cu_seqlens_q=self.forward_metadata.qo_indptr,
                    seqused_k=seqused_k,
                    max_seqlen_q=self.forward_metadata.max_q_len,
                    max_seqlen_k=pt.shape[1] * self.page_size,
                    softmax_scale=layer.scaling,
                    causal=True,
                    window_size=de_window,
                    block_table=pt,
                    softcap=layer.logit_cap,
                    q_descale=None,
                    k_descale=k_descale,
                    v_descale=v_descale,
                    sinks=sinks,
                )
                return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)

            bs0 = forward_batch.batch_size + 1
            q_descale = None

            window_size = (-1, -1)
            if layer.sliding_window_size is not None and layer.sliding_window_size > -1:
                window_size = (layer.sliding_window_size, -1)

            # Whether the paged asm prefill kernel can serve this layer on this
            # batch. Both the gather branch below and the paged branch at the
            # end of this method key off it, so the two stay mutually exclusive
            # by construction: one flag, read twice, cannot drift out of sync
            # the way two copies of the same condition would.
            paged_asm_available = (
                self.forward_metadata.paged_kv_view is not None
                and _paged_prefill_asm_supports_gqa(
                    layer.tp_q_head_num, layer.tp_k_head_num
                )
            )

            if (
                envs.SGLANG_AITER_ASM_PREFILL_HD128.get()
                and is_gfx95_supported()
                and forward_batch.forward_mode.is_extend()
                and not layer.is_cross_attention
                and window_size == (-1, -1)
                and sinks is None
                and self.logits_soft_cap == 0.0
                and layer.qk_head_dim == layer.v_head_dim == 128
                and layer.tp_k_head_num == layer.tp_v_head_num
                and self.kv_cache_dtype == fp8_dtype
                and q.dtype == torch.bfloat16
                and _aiter_fp8_asm_supports_gqa(
                    layer.tp_q_head_num, layer.tp_k_head_num
                )
                and not self.kv_cache_is_vectorized_5d
                and self.forward_metadata.batch_max_kv_len is not None
            ):
                k_cache, v_cache = self.kv_layers.read(layer.layer_id).kv()
                tok_idx, cu_k = self._asm_context_prefill_indices(
                    forward_batch, forward_batch.batch_size, k_cache.shape[0]
                )
                if tok_idx is not None:
                    # Read the already quantized cache for first and later
                    # chunks alike. Raw K/V may come from different producers;
                    # casting them here would skip or repeat their KV scaling.
                    k_gather = (
                        k_cache.view(torch.uint8)
                        .index_select(0, tok_idx)
                        .view(fp8_dtype)
                    )
                    v_gather = (
                        v_cache.view(torch.uint8)
                        .index_select(0, tok_idx)
                        .view(fp8_dtype)
                    )
                    o = flash_attn_varlen_fp8_pertensor_func(
                        q.contiguous().view(-1, layer.tp_q_head_num, 128).to(fp8_dtype),
                        k_gather,
                        v_gather,
                        self.k_scale.reshape(1),  # Q is cast at unit scale.
                        k_descale.reshape(1),
                        v_descale.reshape(1),
                        self.forward_metadata.qo_indptr[:bs0],
                        cu_k,
                        self.forward_metadata.max_q_len,
                        int(self.forward_metadata.batch_max_kv_len),
                        softmax_scale=layer.scaling,
                        causal=True,
                    )
                    return o.to(self.input_dtype).view(-1, layer.tp_q_head_num * 128)

            # Context-chunk prefill (extend batches WITH a prefix) via the
            # gfx950 ASM fp8 varlen fmha. The ck_tile paged batch_prefill runs
            # at ~15% FP8 MFU at these shapes while the ASM kernel is ~3.5x
            # faster; gathering the paged fp8 KV into a contiguous varlen
            # buffer costs only ~20 us per layer at 70k context. The no-prefix
            # first chunk already takes the ASM branch below.
            # This applies to Qwen3.5 full-attention layers only currently,
            # Other configurations fall through to the attention paths below.
            #
            # Yields to the paged asm kernel when there is one, since that reads
            # the cache in place and does the same attention with no gather at
            # all. This is not a blanket disable: on any batch or layer that
            # kernel cannot serve, the flag is False and this branch runs
            # exactly as it does today.
            if (
                is_gfx95_supported()
                and forward_batch.forward_mode.is_extend()
                and forward_batch.extend_prefix_lens_cpu is not None
                and any(forward_batch.extend_prefix_lens_cpu)
                and window_size == (-1, -1)
                and sinks is None
                and self.logits_soft_cap == 0.0
                and layer.qk_head_dim == 256
                and layer.v_head_dim == 256
                and self.kv_cache_dtype == fp8_dtype
                and _aiter_fp8_asm_supports_gqa(
                    layer.tp_q_head_num, layer.tp_k_head_num
                )
                and not self.kv_cache_is_vectorized_5d
                and self.forward_metadata.batch_max_kv_len is not None
                and not paged_asm_available
            ):
                bs = forward_batch.batch_size
                k_cache, v_cache = self.kv_layers.read(layer.layer_id).kv()
                tok_idx, cu_k = self._asm_context_prefill_indices(
                    forward_batch, bs, k_cache.shape[0]
                )
                if tok_idx is not None:
                    hk = layer.tp_k_head_num * layer.qk_head_dim
                    hv = layer.tp_v_head_num * layer.v_head_dim
                    # uint8 view: index_select is not implemented for fp8.
                    k_gather = (
                        k_cache.view(-1, hk)
                        .view(torch.uint8)
                        .index_select(0, tok_idx)
                        .view(k_cache.dtype)
                        .view(-1, layer.tp_k_head_num, layer.qk_head_dim)
                    )
                    v_gather = (
                        v_cache.view(-1, hv)
                        .view(torch.uint8)
                        .index_select(0, tok_idx)
                        .view(v_cache.dtype)
                        .view(-1, layer.tp_v_head_num, layer.v_head_dim)
                    )
                    q_fp8, q_scale = self._quantize_q_fp8(q)
                    o = flash_attn_varlen_fp8_pertensor_func(
                        q_fp8.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
                        k_gather,
                        v_gather,
                        q_scale.reshape(1),
                        k_descale.reshape(1),
                        v_descale.reshape(1),
                        self.forward_metadata.qo_indptr[:bs0],
                        cu_k,
                        self.forward_metadata.max_q_len,
                        int(self.forward_metadata.batch_max_kv_len),
                        softmax_scale=layer.scaling,
                        causal=True,
                    )
                    if o.dtype != self.input_dtype:
                        o = o.to(self.input_dtype)
                    return o.view(-1, layer.tp_q_head_num * layer.qk_head_dim)

            if (
                is_gfx95_supported()
                and forward_batch.forward_mode.is_extend()
                and forward_batch.extend_prefix_lens_cpu is not None
                and not any(forward_batch.extend_prefix_lens_cpu)
                and window_size == (-1, -1)
                and sinks is None
                and self.logits_soft_cap == 0.0
                and layer.qk_head_dim == 256
                and layer.v_head_dim == 256
                and self.kv_cache_dtype == fp8_dtype
                and _aiter_fp8_asm_supports_gqa(
                    layer.tp_q_head_num, layer.tp_k_head_num
                )
            ):
                # Read K and V back from the cache, as the head-dim-128 branch
                # above does: they reach here as their cache writer left them,
                # divided by their scales in place or not, so casting them would
                # skip or repeat their KV scaling.
                k_fp8, v_fp8 = self._written_kv_fp8(layer, cache_loc)
                q_fp8, q_scale = self._quantize_q_fp8(q)
                o = flash_attn_varlen_fp8_pertensor_func(
                    q_fp8.view(-1, layer.tp_q_head_num, layer.head_dim),
                    k_fp8,
                    v_fp8,
                    q_scale.reshape(1),
                    k_descale.reshape(1),
                    v_descale.reshape(1),
                    self.forward_metadata.qo_indptr[:bs0],
                    self.forward_metadata.qo_indptr[:bs0],
                    self.forward_metadata.max_q_len,
                    self.forward_metadata.max_q_len,
                    softmax_scale=layer.scaling,
                    causal=True,
                )
                if o.dtype != self.input_dtype:
                    o = o.to(self.input_dtype)
                return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)

            if self.kv_cache_is_vectorized_5d:
                return forward_extend_vectorized_5d(
                    self,
                    q,
                    k,
                    v,
                    layer,
                    forward_batch,
                    bs0,
                    window_size,
                    sinks,
                )

            if (
                self.use_triton_unified_attention
                and not forward_batch.forward_mode.is_draft_extend_v2()
            ):
                # unified_attention has no head_dim cap; route extend through it
                # so Gemma-4's 512-wide full-attention layers don't hit the CK
                # `head dimension at most 256` assert.
                #
                # draft_extend_v2 is excluded: topk<=1 already took the graph-safe
                # unified block above, so reaching here means topk>1, which the PR
                # keeps on CK. _forward_extend_unified builds its page table from
                # capture-time seq_lens, so under a draft-extend cuda graph a
                # longer replay prompt would read missing page ids.
                return self._forward_extend_unified(
                    q,
                    layer,
                    forward_batch,
                    bs0,
                    window_size,
                    sinks,
                    k_descale,
                    v_descale,
                )

            # NHD path — original aiter paged batch_prefill.
            # TODO kkhuang-amd need to remove it when mha_batch_prefill_func support fp8-kv
            if self.kv_cache_dtype == fp8_dtype:
                q, q_descale = self._quantize_q_fp8(q)

            k_cache, v_cache = self.kv_layers.read(layer.layer_id).kv()

            page_table = self.forward_metadata.kv_indices
            if (
                layer.sliding_window_size is not None
                and layer.sliding_window_size > -1
                and self.forward_metadata.swa_page_table is not None
            ):
                page_table = self.forward_metadata.swa_page_table

            extra_kwargs = {}
            if getattr(self, "_muse_ck_block_prefill", False):
                if k_cache.shape[0] % self.page_size != 0:
                    raise ValueError(
                        f"KV cache size {k_cache.shape[0]} is not divisible by "
                        f"page_size={self.page_size}"
                    )
                k_cache = k_cache.view(
                    -1, self.page_size, k_cache.shape[1], k_cache.shape[2]
                )
                v_cache = v_cache.view(
                    -1, self.page_size, v_cache.shape[1], v_cache.shape[2]
                )
                extra_kwargs["block_table"] = page_table
                extra_kwargs["seqlen_k"] = self.forward_metadata.prefill_seqlen_k

            attn_out = getattr(forward_batch, "_attn_output", None)
            if attn_out is not None and q.dtype != fp8_dtype:
                extra_kwargs["out"] = attn_out.view(
                    -1, layer.tp_q_head_num, layer.head_dim
                )

            kv_indptr_arg = self.forward_metadata.kv_indptr[:bs0]
            if (
                paged_asm_available
                and page_table is self.forward_metadata.kv_indices
                and window_size == (-1, -1)
                and sinks is None
                and self.logits_soft_cap == 0.0
                and layer.qk_head_dim == 256
                and layer.v_head_dim == 256
                and self.kv_cache_dtype == fp8_dtype
            ):
                # These must match aiter's asm guard: there is no CK arm for 4D
                # LINEAR page-64 fp8 hd256, so a shape the guard rejects raises
                # rather than falling back. The arch half of the guard is
                # checked where paged_kv_view is built.
                page_indptr, page_ids, last_page_len = (
                    self.forward_metadata.paged_kv_view
                )
                kv_indptr_arg = page_indptr[:bs0]
                page_table = page_ids
                k_cache = k_cache.view(-1, self.page_size, *k_cache.shape[-2:])
                v_cache = v_cache.view(-1, self.page_size, *v_cache.shape[-2:])
                extra_kwargs["kv_last_page_lens"] = last_page_len[: bs0 - 1]

            max_q_len = self.forward_metadata.max_q_len
            if self.deterministic_prefill_max_q is not None:
                max_q_len = max(max_q_len, self.deterministic_prefill_max_q)
            o = mha_batch_prefill_func(
                q.contiguous().view(-1, layer.tp_q_head_num, layer.head_dim),
                k_cache,
                v_cache,
                self.forward_metadata.qo_indptr[:bs0],
                kv_indptr_arg,
                page_table,
                max_q_len,
                self.forward_metadata.batch_max_kv_len,
                softmax_scale=layer.scaling,
                causal=True,
                logits_soft_cap=self.logits_soft_cap,
                alibi_slopes=None,
                return_lse=False,
                return_attn_probs=False,
                window_size=window_size,
                sink_ptr=sinks,
                q_descale=q_descale,
                k_descale=k_descale,
                v_descale=v_descale,
                **extra_kwargs,
            )

            # The fp8bf16 aiter prefill kernel returns bf16 even when the
            # model computes in fp16. Cast back so the attention output keeps
            # the same dtype as the rest of the model activations.
            if o.dtype != self.input_dtype:
                o = o.to(self.input_dtype)

            return o.view(-1, layer.tp_q_head_num * layer.head_dim)

    def _init_gfx1250_mla_asm_decode(self, model_runner) -> bool:
        """State for aiter's non-persistent page-64 asm MLA decode on gfx1250.

        On exactly when the pool is seg-packed (SGLANG_AITER_MLA_DECODE_BACKEND=asm
        on gfx1250 without DCP): the paged Gluon and Triton decode kernels read
        token-major pages, so nothing can fall back once the pool has that layout.
        """
        if not getattr(self.token_to_kv_pool, "mla_seg_page_layout", False):
            if (
                is_gfx1250_supported()
                and self.use_mla
                and self.mla_decode_backend == "asm"
                and self.dcp_world_size <= 1
            ):
                raise ValueError(
                    "SGLANG_AITER_MLA_DECODE_BACKEND=asm on gfx1250 needs the "
                    "seg-packed MLA KV pool, which "
                    f"{type(self.token_to_kv_pool).__name__} does not provide."
                )
            return False
        from aiter.ops.triton.fusions.fused_kv_cache import (
            fused_qk_rope_cat_and_cache_mla,
        )

        if (
            "seg_page_size"
            not in inspect.signature(fused_qk_rope_cat_and_cache_mla).parameters
        ):
            raise RuntimeError(
                "SGLANG_AITER_MLA_DECODE_BACKEND=asm on gfx1250 needs an aiter "
                "build with "
                "ROCm/aiter#7133 (seg_page_size in fused_qk_rope_cat_and_cache_mla)."
            )
        if not (
            is_gfx1250_supported()
            and self.use_mla
            and self.dcp_world_size <= 1
            and self.page_size == 64
            and self.num_head in (8, 16, 32, 64, 128)
            and get_spec().speculative_algorithm is None
            and model_runner.sliding_window_size is None
        ):
            raise ValueError(
                "SGLANG_AITER_MLA_DECODE_BACKEND=asm: aiter's gfx1250 asm MLA decode "
                "needs one CP rank, page size 64, 8/16/32/64/128 heads per rank "
                f"and no speculative decoding; got num_head={self.num_head} "
                f"page_size={self.page_size} dcp={self.dcp_world_size}"
            )
        from sglang.kernels.ops.kvcache.mla_seg_buffer import (
            build_mla_page_table,
            quant_pad_mla_q,
        )

        self._asm_mla_build_page_table = build_mla_page_table
        self._asm_mla_quant_pad_q = quant_pad_mla_q
        max_reqs, max_tokens = self.req_to_token.shape
        max_pages = -(-max_tokens // self.page_size)
        dev = self.device
        self.asm_mla_kv_indptr = torch.zeros(
            max_reqs + 1, dtype=torch.int32, device=dev
        )
        self.asm_mla_kv_indices = torch.zeros(
            max_reqs * max_pages, dtype=torch.int32, device=dev
        )
        self.asm_mla_last_page_len = torch.ones(max_reqs, dtype=torch.int32, device=dev)
        self.asm_mla_qo_indptr = torch.arange(
            max_reqs + 1, dtype=torch.int32, device=dev
        )
        self.asm_mla_kv_scale_one = torch.ones(1, dtype=torch.float32, device=dev)
        self.asm_mla_q_scale = (
            None
            if self.token_to_kv_pool.mla_asm_dynamic_q
            else self.asm_mla_kv_scale_one
        )
        self.asm_mla_cu_num = get_device_core_count(model_runner.gpu_id)
        self.asm_mla_fixed_splits = envs.SGLANG_AITER_MLA_GFX1250_ASM_SPLITS.get()
        # Allocated here, not on first use: a first use under graph capture
        # would leave the tensor unwritten for later eager forwards.
        self.asm_mla_split_indptr = {
            s: torch.arange(0, (max_reqs + 1) * s, s, dtype=torch.int32, device=dev)
            for s in range(1, _GFX1250_ASM_MLA_MAX_SPLITS + 1)
        }
        logger.info(
            "aiter MLA decode: gfx1250 non-persistent asm, %d heads, %d CUs",
            self.num_head,
            self.asm_mla_cu_num,
        )
        return True

    def _build_asm_mla_page_table(
        self, req_pool_indices: torch.Tensor, seq_lens: torch.Tensor, bs: int
    ) -> None:
        self._asm_mla_build_page_table(
            self.req_to_token,
            req_pool_indices[:bs],
            seq_lens[:bs],
            self.page_size,
            self.asm_mla_kv_indptr,
            self.asm_mla_kv_indices,
            self.asm_mla_last_page_len,
        )

    def _asm_mla_num_kv_splits(self, bs: int) -> int:
        if self.asm_mla_fixed_splits > 0:
            return min(_GFX1250_ASM_MLA_MAX_SPLITS, self.asm_mla_fixed_splits)
        num, den = _GFX1250_ASM_MLA_SPLIT_CU_SHARE
        target = (self.asm_mla_cu_num * num // den) // max(bs, 1)
        if target < 1:
            return 1
        return min(_GFX1250_ASM_MLA_MAX_AUTO_SPLITS, 1 << (target.bit_length() - 1))

    def _forward_gfx1250_asm_mla_decode(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        sinks,
    ) -> torch.Tensor:
        soft_cap = (
            float(layer.logit_cap or 0.0)
            if getattr(layer, "logit_capping_method", None) == "tanh"
            else 0.0
        )
        if (
            sinks is not None
            or forward_batch.spec_info is not None
            or soft_cap != 0
            or layer.qk_head_dim != 576
            or layer.v_head_dim != 512
        ):
            raise ValueError(
                "gfx1250 asm MLA decode supports plain causal MLA only "
                "(no sinks, soft cap or speculative decoding)"
            )
        bs = forward_batch.batch_size
        num_heads = layer.tp_q_head_num
        if q.dtype == fp8_dtype:
            # Already rotated, cast and padded by the fused rope kernel.
            q_fp8, q_scale = q, self.asm_mla_q_scale
        else:
            q_fp8, q_scale = self._asm_mla_quant_pad_q(
                q.view(bs, num_heads, layer.qk_head_dim),
                fp8_dtype,
                self.asm_mla_q_scale,
            )
        # K is divided by k_scale before it is written to the cache.
        if layer.k_scale is not None and layer.k_scale_float != 1.0:
            kv_scale = layer.k_scale.reshape(1).float()
        else:
            kv_scale = self.asm_mla_kv_scale_one
        splits = self._asm_mla_num_kv_splits(bs)
        kv_buffer = self.token_to_kv_pool.get_key_buffer(layer.layer_id)
        o = q.new_empty((bs, num_heads, layer.v_head_dim), dtype=self.input_dtype)
        mla_decode_fwd(
            q_fp8,
            kv_buffer.view(-1, self.page_size, 1, layer.qk_head_dim),
            o,
            self.asm_mla_qo_indptr[: bs + 1],
            self.asm_mla_kv_indptr[: bs + 1],
            self.asm_mla_kv_indices,
            self.asm_mla_last_page_len[:bs],
            1,
            page_size=self.page_size,
            nhead_kv=1,
            sm_scale=layer.scaling,
            num_kv_splits=splits,
            num_kv_splits_indptr=self.asm_mla_split_indptr[splits][: bs + 1],
            q_scale=q_scale,
            kv_scale=kv_scale,
        )
        return o.view(bs, num_heads * layer.v_head_dim)

    def _forward_decode_tlx(
        self,
        q,
        k_cache,
        v_cache,
        o,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        page_table: torch.Tensor,
        window: int,
        max_context_len: int,
        k_descale,
        v_descale,
    ) -> bool:
        """One-token decode of a sliding-window layer on tlx.ops.paged_attention_decode into ``o``, with the
        attention output's norm-gate folded in when the model offers it; False when the kernel does not apply."""
        rows = q.shape[0]
        if not (
            rows >= _TLX_PAGED_DECODE_MIN_ROWS
            and self.forward_metadata.max_q_len == 1
            and self.page_size == 16
            and self.kv_cache_dtype == fp8_dtype
            and q.dtype == torch.bfloat16
            and not layer.logit_cap
        ):
            return False
        from sglang.kernels.ops.attention.tlx import (
            NORM_GATE,
            paged_attention_decode,
            paged_attention_decode_supported,
        )

        q3 = q.view(rows, layer.tp_q_head_num, layer.qk_head_dim)
        kc = k_cache.view(-1, self.page_size, layer.tp_k_head_num, layer.qk_head_dim)
        vc = v_cache.view(-1, self.page_size, layer.tp_v_head_num, layer.v_head_dim)
        if not paged_attention_decode_supported(q3, kc, vc, page_table):
            return False
        gate = NORM_GATE.gate
        if gate is not None and not (
            layer.v_head_dim == 64
            and gate.shape == (rows, layer.tp_q_head_num * layer.v_head_dim)
        ):
            gate = None
        paged_attention_decode(
            q3,
            kc,
            vc,
            o.view(rows, layer.tp_q_head_num, layer.v_head_dim),
            forward_batch.seq_lens,
            page_table,
            layer.scaling,
            window,
            max_context_len,
            k_descale,
            v_descale,
            out_gate=gate,
            out_norm_eps=NORM_GATE.eps,
        )
        NORM_GATE.done = gate is not None
        return True

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache=True,
        sinks=None,
    ):
        # fp8 Q here is the fused rope kernel's padded asm-decode input; a
        # reshape would copy it out of its padded rows.
        if not (self.gfx1250_mla_asm_decode and q.dtype == fp8_dtype):
            q = q.reshape(-1, layer.tp_q_head_num * layer.qk_head_dim)

        k_descale = None
        v_descale = None
        if self.kv_cache_dtype == fp8_dtype:
            k_descale = layer.k_scale if layer.k_scale is not None else self.k_scale
            v_descale = layer.v_scale if layer.v_scale is not None else self.v_scale

        if save_kv_cache:
            # SHUFFLE 5D pool path — see forward_extend for rationale.
            if self.kv_cache_is_vectorized_5d:
                self.kv_layers.layer(layer.layer_id).store(
                    layer,
                    KVWriteLoc.for_batch(
                        forward_batch,
                        window_locs=window_write_locs(
                            self.runner_ids, self.forward_metadata.swa_out_cache_loc
                        ),
                    ),
                    k,
                    v,
                    k_descale,
                    v_descale,
                )
            # Only use SWA-specific kv cache write (reshape_and_cache_flash) when
            # both unified attention and sliding window kv pool are active.
            # Non-SWA models (e.g. Qwen3-VL) enabled via SGLANG_USE_AITER_UNIFIED_ATTN
            # use standard set_kv_buffer, as they lack SWA-specific attributes
            # like full_to_swa_index_mapping.
            elif self.use_triton_unified_attention and self.use_sliding_window_kv_pool:
                token_to_kv_pool = self.token_to_kv_pool
                k_cache, v_cache = self.kv_layers.read(layer.layer_id).kv()
                slot_mapping_swa = token_to_kv_pool.full_to_swa_index_mapping

                launch_reshape_and_cache_flash(
                    k.view(-1, layer.tp_k_head_num, layer.qk_head_dim),
                    v.view(-1, layer.tp_v_head_num, layer.v_head_dim),
                    k_cache.view(
                        -1, self.page_size, layer.tp_k_head_num, layer.qk_head_dim
                    ),
                    v_cache.view(
                        -1, self.page_size, layer.tp_v_head_num, layer.v_head_dim
                    ),
                    forward_batch.out_cache_loc,
                    slot_mapping_swa.long() if layer.sliding_window_size > 0 else None,
                    k_scale=k_descale,
                    v_scale=v_descale,
                )
            elif self.use_mla:
                # MLA pool has its own set_kv_buffer (no scale args).
                self.kv_layers.layer(layer.layer_id).store(
                    layer,
                    KVWriteLoc.for_batch(forward_batch),
                    k,
                    v,
                )
            elif self._use_fused_fp8_kv_write(layer):
                # FP8: fuse bf16->fp8 cast + paged write in one kernel.
                token_to_kv_pool = self.token_to_kv_pool
                k_cache, v_cache = token_to_kv_pool.layer_router.read(
                    layer.layer_id
                ).kv()
                launch_reshape_and_cache_flash(
                    k.view(-1, layer.tp_k_head_num, layer.qk_head_dim),
                    v.view(-1, layer.tp_v_head_num, layer.v_head_dim),
                    k_cache.view(
                        -1, self.page_size, layer.tp_k_head_num, layer.qk_head_dim
                    ),
                    v_cache.view(
                        -1, self.page_size, layer.tp_v_head_num, layer.v_head_dim
                    ),
                    forward_batch.out_cache_loc,
                    k_scale=k_descale,
                    v_scale=v_descale,
                )
            else:
                self.kv_layers.layer(layer.layer_id).store(
                    layer,
                    KVWriteLoc.for_batch(
                        forward_batch,
                        window_locs=window_write_locs(
                            self.runner_ids, self.forward_metadata.swa_out_cache_loc
                        ),
                    ),
                    k,
                    v,
                    k_descale,
                    v_descale,
                )

        if self.use_mla:
            if self.gfx1250_mla_asm_decode:
                o = self._forward_gfx1250_asm_mla_decode(q, layer, forward_batch, sinks)
                return o.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)
            if self.dcp_world_size > 1 and not forward_batch.forward_mode.is_idle():
                k_buffer = self.kv_layers.read(layer.layer_id).key()
                return self._forward_decode_dcp(q, k_buffer, layer, k_descale)

            o = self._forward_mla_decode(q, layer, forward_batch, k_descale)
            return o.reshape(-1, layer.tp_q_head_num * layer.v_head_dim)
        else:
            self.logits_soft_cap = layer.logit_cap

            k_cache, v_cache = self.kv_layers.read(layer.layer_id).kv()

            if layer.qk_head_dim != layer.v_head_dim:
                o = q.new_empty(
                    (q.shape[0], layer.tp_q_head_num * layer.v_head_dim),
                    dtype=self.input_dtype,
                )
            else:
                o = torch.empty_like(q, dtype=self.input_dtype)

            if self.kv_cache_is_vectorized_5d:
                # SHUFFLE 5D pool: pa_decode_gluon for full + SWA layers
                # (see :func:`aiter_utils.forward_decode_vectorized_5d`
                # for the dispatch rationale).
                forward_decode_vectorized_5d(
                    self, q, layer, forward_batch, k_cache, v_cache, o, sinks
                )
            elif self.use_triton_unified_attention:
                bs = forward_batch.batch_size
                window_size = (-1, -1)
                page_table = self.forward_metadata.kv_indices

                if (
                    layer.sliding_window_size is not None
                    and layer.sliding_window_size > -1
                ):
                    window_size = (layer.sliding_window_size - 1, 0)
                    if self.forward_metadata.swa_page_table is not None:
                        page_table = self.forward_metadata.swa_page_table

                batch_max_kv_len = page_table.shape[1] * self.page_size
                # q_len==1 decode (incl. EAGLE draft decode steps) via the asm
                # verify kernel (in-kernel tail alignment; static shapes, so
                # the path is cuda-graph capture safe). Must run BEFORE the
                # scaled_fp8_quant below: the asm kernel takes bf16 Q.
                if (
                    _muse_gfx95_like()
                    and self.forward_metadata.max_q_len == 1
                    and window_size == (-1, -1)
                    and sinks is None
                    and self.page_size == 16
                    and layer.qk_head_dim == 256
                    and layer.v_head_dim == 256
                    and layer.tp_k_head_num == layer.tp_v_head_num
                    and unified_attention_3d_mtp_decode_func(
                        q=q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
                        k=k_cache.view(
                            -1, self.page_size, layer.tp_k_head_num, layer.qk_head_dim
                        ),
                        v=v_cache.view(
                            -1, self.page_size, layer.tp_v_head_num, layer.v_head_dim
                        ),
                        out=o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
                        seqused_k=forward_batch.seq_lens,
                        max_seqlen_k=batch_max_kv_len,
                        softmax_scale=layer.scaling,
                        block_table=page_table,
                        k_descale=k_descale,
                        v_descale=v_descale,
                    )
                ):
                    return o
                if (
                    _USE_TLX_PAGED_DECODE
                    and window_size != (-1, -1)
                    and self.use_muse_attention_paths
                    and sinks is None
                    and self._forward_decode_tlx(
                        q,
                        k_cache,
                        v_cache,
                        o,
                        layer,
                        forward_batch,
                        page_table,
                        window_size[0] + 1,
                        batch_max_kv_len,
                        k_descale,
                        v_descale,
                    )
                ):
                    return o
                if (
                    self.use_muse_attention_paths
                    and bs <= 8
                    and self.page_size == 16
                    and self.kv_cache_dtype == fp8_dtype
                    and window_size in ((2046, 0), (-1, -1))
                    and sinks is None
                    and q.dtype == torch.bfloat16
                ):
                    _defer_or_merged(
                        muse_decode_splitkv(
                            q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
                            k_cache.view(
                                -1,
                                self.page_size,
                                layer.tp_k_head_num,
                                layer.qk_head_dim,
                            ),
                            v_cache.view(
                                -1,
                                self.page_size,
                                layer.tp_v_head_num,
                                layer.v_head_dim,
                            ),
                            o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
                            self.forward_metadata.qo_indptr,
                            forward_batch.seq_lens,
                            page_table,
                            layer.scaling,
                            window_size[0] + 1 if window_size[0] > 0 else 0,
                            k_descale,
                            v_descale,
                            defer_reduce=_VERIFY_REDUCE_DEFERRAL.requested,
                        ),
                        v_descale,
                    )
                    return o
                q_descale = None
                if self.kv_cache_dtype == fp8_dtype:
                    q, q_descale = self._quantize_q_fp8(q)

                unified_attention(
                    q=q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
                    k=k_cache.view(
                        -1, self.page_size, layer.tp_k_head_num, layer.qk_head_dim
                    ),
                    v=v_cache.view(
                        -1, self.page_size, layer.tp_v_head_num, layer.v_head_dim
                    ),
                    out=o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
                    cu_seqlens_q=self.forward_metadata.qo_indptr,
                    seqused_k=forward_batch.seq_lens,
                    max_seqlen_q=self.forward_metadata.max_q_len,
                    max_seqlen_k=batch_max_kv_len,
                    softmax_scale=layer.scaling,
                    causal=True,
                    window_size=window_size,
                    block_table=page_table,
                    softcap=layer.logit_cap,
                    q_descale=q_descale,
                    k_descale=k_descale,
                    v_descale=v_descale,
                    sinks=sinks,
                )
            else:
                self._reject_paged_decode_sliding_window(layer)
                # Drop FP8 KV upcast: keep paged cache in native FP8 and use ``fp8_e4m3`` for
                # in-kernel dequant in ``paged_attention_ragged``. (HIP maps CLI e5m2/e4m3 to
                # ``fp8_dtype``; aiter has no ``fp8_e5m2`` string.)
                aiter_kv_str = self._get_aiter_paged_ragged_kv_cache_dtype()

                paged_attention_ragged(
                    o.view(-1, layer.tp_q_head_num, layer.v_head_dim),
                    self.workspace_buffer,
                    q.view(-1, layer.tp_q_head_num, layer.qk_head_dim),
                    k_cache.view(-1, 1, layer.tp_k_head_num, layer.qk_head_dim),
                    v_cache.view(-1, 1, layer.tp_v_head_num, layer.v_head_dim),
                    layer.scaling,
                    self.forward_metadata.kv_indptr,
                    self.forward_metadata.kv_indices,
                    self.kv_last_page_len,
                    1,
                    self.forward_metadata.decode_num_partitions
                    or self.max_num_partitions,
                    None,
                    aiter_kv_str,
                    "NHD",
                    self.logits_soft_cap,
                    k_descale if k_descale is not None else self.k_scale,
                    v_descale if v_descale is not None else self.v_scale,
                    None,
                    _AITER_PARTITION_SIZE_ROCM,
                )

        return o


class AiterIndicesUpdaterPrefill:
    def __init__(self, model_runner: ModelRunner, attn_backend: AttentionBackend):
        self.attn_backend = attn_backend

        # Buffers and wrappers
        self.kv_indptr = attn_backend.kv_indptr
        self.qo_indptr = attn_backend.qo_indptr
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.runner_ids = model_runner.runner_ids
        self.update = self.update_single_wrapper

        self.kv_indices = None

    def update(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_sum: int,
        prefix_lens: torch.Tensor,
        encoder_lens: Optional[torch.Tensor],
        spec_info: Optional[SpecInput],
        *,
        plan: IterationIds,
    ):
        # Keep the signature for type checking. It will be assigned during runtime.
        raise NotImplementedError()

    def update_single_wrapper(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_sum: int,
        prefix_lens: torch.Tensor,
        encoder_lens: Optional[torch.Tensor],
        spec_info: Optional[SpecInput],
        *,
        plan: IterationIds,
    ):
        kv_start_idx = None
        kv_indptr = self.kv_indptr
        qo_indptr = self.qo_indptr
        paged_kernel_lens = seq_lens
        paged_kernel_lens_sum = seq_lens_sum

        bs = len(req_pool_indices)
        if spec_info is None:
            # Normal extend
            kv_indptr[1 : bs + 1] = torch.cumsum(paged_kernel_lens, dim=0)
            kv_indptr = kv_indptr[: bs + 1]

            # (TODO: Kk) WA - CI test_moe_eval_accuracy_large.py
            # mha_batch_prefill reads 128 data to do computatoin
            # if real data is not long enough then original padding value 0 is used
            # but the 0 location will be made nan (noqa) in cuda graph capture mode
            # this will cause the output tensor value becomes nan
            # WA is to assure that last index of pool not changed
            kv_indices = torch.empty(
                paged_kernel_lens_sum + 256,
                dtype=torch.int32,
                device=req_pool_indices.device,
            )
            create_flashinfer_kv_indices_triton[(bs,)](
                self.req_to_token,
                req_pool_indices,
                paged_kernel_lens,
                kv_indptr,
                kv_start_idx,
                kv_indices,
                self.req_to_token.stride(0),
            )

            # Pad past the real total kv_indptr[bs] (seq_lens_sum may be an upper bound)
            # without reading it on the host.
            kv_indices.masked_fill_(
                torch.arange(kv_indices.numel(), device=kv_indices.device)
                >= kv_indptr[bs],
                kv_indices[0].clone(),
            )

            extend_lens = seq_lens - prefix_lens

            qo_indptr[1 : bs + 1] = torch.cumsum(extend_lens, dim=0)
            qo_indptr = qo_indptr[: bs + 1]
            custom_mask = None
        else:
            kv_indices, kv_indptr, qo_indptr, custom_mask = (
                spec_info.generate_attn_arg_prefill(
                    req_pool_indices=req_pool_indices,
                    paged_kernel_lens=paged_kernel_lens,
                    paged_kernel_lens_sum=paged_kernel_lens_sum,
                    runner_ids=self.runner_ids,
                    plan=plan,
                )
            )

        self.kv_indices = kv_indices


class AiterMlaIndicesUpdaterPrefill:
    def __init__(self, model_runner: ModelRunner, attn_backend: AttentionBackend):
        # Parse Constants
        self.attn_backend = attn_backend

        # Buffers and wrappers
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.runner_ids = model_runner.runner_ids
        self.update = self.update_single_wrapper

        self.kv_indptr = None
        self.kv_indices = None
        self.qo_indptr = None
        self.max_q_len = 0
        self.batch_max_kv_len = 0

    def update(
        self,
        req_pool_indices: torch.Tensor,
        kv_lens: torch.Tensor,
        kv_lens_sum: int,
        extend_lens: torch.Tensor,
        max_q_len: int,
        batch_max_kv_len: int,
        spec_info: Optional[SpecInput],
        *,
        plan: IterationIds,
    ):
        # Keep the signature for type checking. It will be assigned during runtime.
        raise NotImplementedError()

    def update_single_wrapper(
        self,
        req_pool_indices: torch.Tensor,
        kv_lens: torch.Tensor,
        kv_lens_sum: int,
        extend_lens: torch.Tensor,
        max_q_len: int,
        batch_max_kv_len: int,
        spec_info: Optional[SpecInput],
        *,
        plan: IterationIds,
    ):
        bs = len(req_pool_indices)

        kv_indptr = self.attn_backend.kv_indptr

        if spec_info is None:
            # Normal extend
            kv_indptr[1 : bs + 1] = torch.cumsum(kv_lens, dim=0)
            kv_indptr = kv_indptr[: bs + 1]
            kv_indices = torch.empty(
                kv_lens_sum,
                dtype=torch.int32,
                device=req_pool_indices.device,
            )
            create_flashinfer_kv_indices_triton[(bs,)](
                self.req_to_token,
                req_pool_indices,
                kv_lens,
                kv_indptr,
                None,
                kv_indices,
                self.req_to_token.stride(0),
            )

            qo_indptr = self.attn_backend.qo_indptr
            qo_indptr[1 : bs + 1] = torch.cumsum(extend_lens, dim=0)
            qo_indptr = qo_indptr[: bs + 1]
        else:
            kv_indices, kv_indptr, qo_indptr, custom_mask = (
                spec_info.generate_attn_arg_prefill(
                    req_pool_indices=req_pool_indices,
                    paged_kernel_lens=kv_lens,
                    paged_kernel_lens_sum=kv_lens_sum,
                    runner_ids=self.runner_ids,
                    plan=plan,
                )
            )

        self.kv_indptr = kv_indptr
        self.kv_indices = kv_indices
        self.qo_indptr = qo_indptr
        self.max_q_len = max_q_len
        self.batch_max_kv_len = batch_max_kv_len


class AiterMultiStepDraftBackend:
    """
    Wrap multiple aiter attention backends as one for multiple consecutive
    draft decoding steps.
    """

    def __init__(
        self,
        model_runner: ModelRunner,
        topk: int,
        speculative_num_steps: int,
    ):
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self.generate_draft_decode_kv_indices = generate_draft_decode_kv_indices
        max_bs = model_runner.req_to_token_pool.size * self.topk
        self.kv_indptr = torch.zeros(
            (
                self.speculative_num_steps,
                max_bs + 1,
            ),
            dtype=torch.int32,
            device=model_runner.device,
        )
        self.attn_backends = []
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends.append(
                AiterAttnBackend(
                    model_runner,
                    skip_prefill=True,
                    kv_indptr_buf=self.kv_indptr[i],
                    topk=topk,
                )
            )
        self.num_head = (
            model_runner.model_config.num_attention_heads // get_parallel().attn_tp_size
        )
        self.device = model_runner.device
        # Cached variables for generate_draft_decode_kv_indices
        self.max_kv_len = self.attn_backends[0].max_kv_len
        self.page_size = get_schedule().page_size
        self.runner_ids = model_runner.runner_ids

    def common_template(
        self, forward_batch: ForwardBatch, kv_indices_buffer: torch.Tensor, call_fn: int
    ):
        num_seqs = forward_batch.batch_size
        bs = self.topk * num_seqs
        seq_lens_sum = forward_batch.seq_lens_sum

        num_token_blocks = spec_kv_index_token_blocks(
            self.max_kv_len,
            kv_lens_sum=None,
            batch_size=num_seqs,
            base_programs=self.speculative_num_steps * num_seqs * self.topk,
        )
        src = self.runner_ids.read_source(
            forward_batch.iteration_ids,
            req_pool_indices=forward_batch.req_pool_indices,
            bs=num_seqs,
        )
        self.generate_draft_decode_kv_indices[
            (self.speculative_num_steps * num_token_blocks, num_seqs, self.topk)
        ](
            src.row_ids,
            src.ids,
            forward_batch.seq_lens,
            kv_indices_buffer,
            self.kv_indptr,
            forward_batch.positions,
            src.row_stride,
            kv_indices_buffer.shape[1],
            self.kv_indptr.shape[1],
            triton.next_power_of_2(num_seqs),
            triton.next_power_of_2(self.speculative_num_steps),
            triton.next_power_of_2(bs),
            self.page_size,
            # A single token block is the historical launch; NUM_STEPS=0 keeps
            # its 128-wide program instead of the token-block specialization.
            NUM_STEPS=self.speculative_num_steps if num_token_blocks > 1 else 0,
            ENTRY_PAGE_SIZE=src.entry_page_size,
            v2p=src.v2p,
            TRANSLATE=src.v2p is not None,
        )

        for i in range(self.speculative_num_steps - 1):
            forward_batch.spec_info.kv_indptr = self.kv_indptr[i, : bs + 1]
            forward_batch.spec_info.kv_indices = kv_indices_buffer[i][
                : draft_kv_indices_used_len(seq_lens_sum, self.topk, bs, i + 1)
            ]
            call_fn(i, forward_batch)

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        kv_indices_width = draft_kv_indices_buffer_width(
            forward_batch.batch_size, self.topk, self.max_kv_len
        )
        kv_indices = torch.empty(
            (self.speculative_num_steps, kv_indices_width),
            dtype=torch.int32,
            device=self.device,
        )

        def call_fn(i, forward_batch):
            forward_batch.spec_info.kv_indptr = (
                forward_batch.spec_info.kv_indptr.clone()
            )
            forward_batch.spec_info.kv_indices = (
                forward_batch.spec_info.kv_indices.clone()
            )
            self.attn_backends[i].init_forward_metadata(forward_batch)

        self.common_template(forward_batch, kv_indices, call_fn)

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        kv_indices_width = draft_kv_indices_buffer_width(
            max_bs, self.topk, self.max_kv_len
        )
        self.cuda_graph_kv_indices = torch.zeros(
            (self.speculative_num_steps, kv_indices_width),
            dtype=torch.int32,
            device=self.device,
        )
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends[i].init_cuda_graph_state(
                max_bs, max_num_tokens, kv_indices_buf=self.cuda_graph_kv_indices[i]
            )

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        from sglang.srt.model_executor.forward_batch_info import build_inner_fb_view

        inner_fb = build_inner_fb_view(
            forward_batch,
            bs=forward_batch.batch_size,
            forward_mode=ForwardMode.DECODE,
        )

        def call_fn(i, _forward_batch):
            self.attn_backends[i].init_forward_metadata_out_graph(
                inner_fb, in_capture=in_capture
            )

        self.common_template(forward_batch, self.cuda_graph_kv_indices, call_fn)

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        for attn_backend in self.attn_backends:
            attn_backend.init_forward_metadata_in_graph(forward_batch)
