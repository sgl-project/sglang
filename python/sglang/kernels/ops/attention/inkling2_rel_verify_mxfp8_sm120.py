import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.kvcache.mxfp8_dequant_paged import (
    MXFP8_PAGE,
    mxfp8_scale_words,
)

_HEADS = 24
_KV_HEADS = 8
_HEAD_DIM = 128
_REL_EXTENT = 1024
_QLEN = 8
_MAX_SPLITS = 64
_MAX_BATCH = 8
# Batch-1 tables <= 8 pages (<= 32 splits) stay on Triton (measured 0.83x at pt=8 on SM120).
_MIN_B1_PAGES = 9


def _is_supported_arch() -> bool:
    arch = current_arch()
    return arch.is_sm(12, 0) or arch.is_sm(12, 1)


def _require_sm12x() -> None:
    if not _is_supported_arch():
        raise RuntimeError(
            "inkling2_rel_verify_mxfp8_sm120 requires NVIDIA SM120 or SM121"
        )


@cache_once
def _module():
    _require_sm12x()
    return load_jit(
        "inkling2_rel_verify_mxfp8_sm120",
        cuda_files=["inkling2/rel_verify_mxfp8_sm120.cuh"],
        cuda_wrappers=[
            (
                "rel_verify_full_mxfp8",
                "inkling2_rel_verify_mxfp8_sm120::rel_verify_full_mxfp8",
            ),
        ],
    )


def can_use_rel_verify_mxfp8_sm120(
    q,
    k_cache,
    page_table,
    seqused_k,
    rel_bias,
    *,
    window_size_left,
    k_scale,
    v_scale,
    batch_invariant=False,
) -> bool:
    if (
        window_size_left is not None
        or batch_invariant
        or k_scale is None
        or v_scale is None
        or not _is_supported_arch()
    ):
        return False
    batch = seqused_k.shape[0]
    pt_cols = page_table.shape[1]
    return (
        0 < batch <= _MAX_BATCH
        and pt_cols > 0
        and (batch > 1 or pt_cols >= _MIN_B1_PAGES)
        and q.shape == (batch * _QLEN, _HEADS, _HEAD_DIM)
        and k_cache.shape[1:] == (MXFP8_PAGE, _KV_HEADS, _HEAD_DIM)
        and rel_bias.shape[-1] == _REL_EXTENT
    )


def rel_verify_mxfp8_partials_sm120(
    q,
    k_cache,
    v_cache,
    page_table,
    seqused_k,
    rel_bias,
    softmax_scale,
    *,
    window_size_left,
    k_scale,
    v_scale,
):
    if window_size_left is not None:
        raise ValueError(
            "rel_verify_mxfp8_partials_sm120 supports full attention only "
            f"(window_size_left=None), got {window_size_left}"
        )
    mod = _module()
    tokens, heads_q, head_dim = q.shape
    batch = seqused_k.shape[0]
    k_words = mxfp8_scale_words(k_scale, head_dim)
    v_words = mxfp8_scale_words(v_scale, head_dim)
    span = page_table.shape[1] * MXFP8_PAGE
    sms = current_arch().num_sms
    max_splits = max(1, min((2 * sms) // max(1, batch * _KV_HEADS), _MAX_SPLITS))
    splits = max(1, min((span + 31) // 32, max_splits))
    o_part = torch.empty(
        (splits, tokens, 1, heads_q, head_dim),
        device=q.device,
        dtype=torch.float32,
    )
    m_part = torch.empty(
        (splits, tokens, 1, heads_q),
        device=q.device,
        dtype=torch.float32,
    )
    l_part = torch.empty(
        (splits, tokens, 1, heads_q),
        device=q.device,
        dtype=torch.float32,
    )
    mod.rel_verify_full_mxfp8(
        q,
        k_cache,
        v_cache,
        k_words,
        v_words,
        page_table,
        seqused_k,
        rel_bias,
        o_part,
        m_part,
        l_part,
        softmax_scale,
        splits,
    )
    return o_part, m_part, l_part
