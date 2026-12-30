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


def _deco_selected(plan, *, backend: str):
    try:
        from deco_lse.api import bsa_attn_sm120_blk64_deco_fwd
    except ModuleNotFoundError as exc:
        if exc.name not in ("deco_lse", "deco_lse.api"):
            raise
        raise ImportError(
            "SSA2 DeCo needs the LSE-enabled DeCo extension (deco_lse). "
            "Install the extension or use ssa2_backend=sage."
        ) from exc

    # Treat each independent head as a batch item so BSHD is a view of HSD.
    fast = backend.endswith("_fast")
    indices = plan.indices.unsqueeze(1)
    counts = torch.full(
        indices.shape[:3], indices.shape[-1], dtype=torch.int32, device=indices.device
    )
    out, lse = bsa_attn_sm120_blk64_deco_fwd(
        plan.q.unsqueeze(2),
        plan.k.unsqueeze(2),
        plan.v.unsqueeze(2),
        indices,
        counts,
        backend="cake" if backend.startswith("deco_cake") else "cute_dsl",
        sorted_unique=True,
        pv_mass_skip=fast,
        skip_v_mean_compensation=fast,
    )
    return out.squeeze(2), lse.squeeze(1), None


def _selected(plan, backend: str = "sage"):
    if backend != "sage":
        if torch.cuda.get_device_capability(plan.q.device) != (12, 0):
            raise ValueError("SSA2 DeCo requires SM120")
        return _deco_selected(plan, backend=backend)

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
            block_sizes=_cached_block_sizes(q.shape[1], q.device),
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
            block_sizes=_cached_block_sizes(q.shape[1], q.device),
            softmax_scale=_SCALE,
            return_lse=True,
        )
    else:
        raise ValueError(f"Unsupported SSA2 compute capability {sm}")
    return out[0].transpose(0, 1), lse[0], None
