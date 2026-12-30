# SPDX-License-Identifier: Apache-2.0
"""Architecture-specific selected-block attention helpers for SSA2."""

from __future__ import annotations

from functools import lru_cache

import torch

from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse_attn import (
    _cached_block_sizes,
    _sm90_sparse_attention,
)

_SCALE = 128**-0.5


@lru_cache(maxsize=1)
def _sm120_ops():
    from flashinfer.cute_dsl.sparse.bsa_attn_sm120 import bsa_attn_sm120_blk64_sage_fwd
    from flashinfer.cute_dsl.sparse.bsa_utils.sage_quant_sm120 import (
        quantize_sage_kv_sm120,
        quantize_sage_q_sm120,
    )

    return (
        quantize_sage_q_sm120,
        quantize_sage_kv_sm120,
        bsa_attn_sm120_blk64_sage_fwd,
    )


def _block_sizes(q: torch.Tensor) -> torch.Tensor:
    # The eager cache waits on an external event and can evict the tensor
    # before replay. SSA2 passes only complete blocks to selected attention.
    if torch.cuda.is_current_stream_capturing():
        return torch.full((q.shape[1] // 64,), 64, device=q.device, dtype=torch.int32)
    return _cached_block_sizes(q.shape[1], q.device)


def _selected(plan):
    q, k, v = plan.q, plan.k, plan.v
    ids = plan.indices.unsqueeze(0)
    keep = ids.shape[-1]
    sm = torch.cuda.get_device_capability(q.device)
    if sm == (12, 0):
        quantize_q, quantize_kv, attention = _sm120_ops()
        qi, qs = quantize_q(q.unsqueeze(0))
        ki, vf, ks, vs, mean = quantize_kv(
            k.unsqueeze(0), v.unsqueeze(0), return_k_mean=True
        )
        # Merging the three partitions requires the per-query FP32 log normalizer.
        out, lse = attention(
            qi,
            ki,
            vf,
            qs,
            ks,
            vs,
            ids,
            keep,
            block_sizes=_block_sizes(q),
            softmax_scale=_SCALE,
            return_lse=True,
            backend="cute_dsl",
        )
        return out[0], lse[0], (qi, qs, mean)

    q, k, v = (a.transpose(0, 1).unsqueeze(0) for a in (q, k, v))
    if sm == (9, 0):
        # The SM90 Sage kernel has K128 geometry. Use the native K64 path
        # so the selected and omitted sets remain exact complements.
        out, lse = _sm90_sparse_attention(q, k, v, ids, keep, _SCALE, return_lse=True)
    elif sm in ((10, 0), (10, 3)):
        from flashinfer.cake_sage_block_sparse_attention_backend import (
            bsa_attn_sm100_sage_quantize_fwd_cake,
        )

        out, lse = bsa_attn_sm100_sage_quantize_fwd_cake(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            ids,
            keep,
            block_sizes=_block_sizes(q),
            softmax_scale=_SCALE,
            return_lse=True,
        )
    else:
        raise ValueError(f"Unsupported SSA2 compute capability {sm}")
    return out[0].transpose(0, 1), lse[0], None
