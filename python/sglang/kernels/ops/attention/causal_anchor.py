"""A causal clean anchor followed by a bidirectional draft block."""

from typing import Callable

import torch


def flash_attn_with_causal_anchor(
    attention: Callable, *, block_size: int, **kwargs
) -> torch.Tensor:
    """Run uniform draft blocks, replacing only their clean anchor's output.

    KV already contains the context and the complete draft block. The ordinary
    bidirectional call computes proposal rows. A second, read-only call excludes
    the noisy suffix from the anchor's keys. This matches FLOW training without
    a custom verifier, KV rollback, or changes to other models' attention.
    """
    q = kwargs["q"]
    lengths = kwargs["cache_seqlens"]
    cu_q = kwargs["cu_seqlens_q"]
    batch = lengths.shape[0]
    if (
        block_size < 2
        or q.ndim != 3
        or q.shape[0] != batch * block_size
        or cu_q.shape != (batch + 1,)
        or kwargs["max_seqlen_q"] != block_size
    ):
        raise ValueError("Causal anchors require uniform, complete draft blocks.")
    if (
        kwargs.get("causal", False)
        or kwargs.get("return_softmax_lse", False)
        or kwargs.get("softcap", 0) not in (None, 0)
        or q.dtype not in (torch.float16, torch.bfloat16)
        or kwargs["k_cache"].dtype != q.dtype
        or kwargs["v_cache"].dtype != q.dtype
        or any(
            kwargs.get(name) is not None
            for name in (
                "k",
                "v",
                "qv",
                "rotary_cos",
                "rotary_sin",
                "k_descale",
                "v_descale",
                "q_descale",
                "sinks",
                "score_mod",
                "mask_mod",
                "rel_bias",
            )
        )
    ):
        raise NotImplementedError(
            "Causal anchors require read-only, unquantized bidirectional MHA."
        )
    left, right = kwargs.get("window_size", (-1, -1))
    if (left >= 0 and left < block_size - 1) or right != left:
        raise NotImplementedError(
            "Causal anchors require a symmetric window covering the draft block."
        )
    result = attention(**kwargs)
    if batch == 0:
        return result
    anchor_kwargs = dict(kwargs)
    anchor_kwargs.update(
        q=q.reshape(batch, block_size, *q.shape[1:])[:, 0].contiguous(),
        cache_seqlens=(lengths - (block_size - 1)).clamp_min(0),
        cu_seqlens_q=torch.arange(batch + 1, device=q.device, dtype=torch.int32),
        cu_seqlens_k_new=None,
        max_seqlen_q=1,
        causal=True,
        window_size=(left, 0),
        scheduler_metadata=None,
        out=None,
    )
    anchor = attention(**anchor_kwargs)
    result.view(batch, block_size, *result.shape[1:])[:, 0].copy_(anchor)
    return result
