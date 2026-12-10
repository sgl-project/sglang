"""Prefill DSA indexer top-k on the optional HALOps wheel: MQA logits and a sampled-threshold top-k in one kernel.

Serves SM100 with ``halops`` 0.2.0 installed (:func:`halops_indexer_topk_unsupported_reason` names what a
config misses), including FlashIndexer's 8 heads and MXFP4 keys, which the in-repo kernels of this package do
not. Output as :func:`fp8_indexer_topk`: ``out[r]`` holds ``j - ks[r] + out_offsets[r]`` for the ``topk``
highest-scoring keys ``j`` in ``[ks[r], ke[r])``, ``-1`` past ``min(topk, ke[r] - ks[r])``. ``ke`` must not
decrease over the rows of a request (HALOps' ``ordered_bounds``), as causal prefill gives. Head weights are
fp32 and scores accumulate in fp32, the variant warmup compiles. HALOps is imported on first use, never at
module import.
"""

from __future__ import annotations

import functools
from typing import Optional

import torch

from sglang.kernels.arch import current_arch


@functools.cache
def _halops():
    # The package exports the entry point and warmup(); config holds the support and sizing rules.
    import halops.indexer as entry
    from halops.indexer.kernels.mqa_logits_fused_topk import config

    return entry, config


def halops_indexer_topk_unsupported_reason(
    num_heads: int, head_dim: int, topk: int, *, qkv_dtype: str
) -> Optional[str]:
    """Why HALOps cannot serve this indexer on the current device, or None.
    ``qkv_dtype`` is ``"fp8"`` or ``"mxfp4"``; HALOps is imported only on SM100."""
    if not current_arch().is_sm(10):
        return "needs SM100"
    try:
        _, config = _halops()
    except (ImportError, OSError) as exc:
        return f"the optional halops wheel is not importable: {exc}"
    return config.unsupported_reason(num_heads, head_dim, topk, qkv_dtype=qkv_dtype)


def warmup_halops_indexer_topk(
    *, qkv_dtype: str, num_heads: int, topk: int, num_sms: int
) -> None:
    """Compile every kernel variant of one config with fp32 head weights on the current device,
    so that no call compiles, inside a captured graph or not."""
    entry, _ = _halops()
    entry.warmup(
        qkv_dtype=qkv_dtype,
        scores_bf16=False,
        num_heads=num_heads,
        top_k=topk,
        num_sms=num_sms,
        ordered_bounds=True,
    )


def halops_indexer_topk_candidate_capacity(topk: int) -> int:
    """Candidates per row the kernel keeps past its sampled threshold."""
    return _halops()[1].base_candidate_capacity(topk)


def halops_indexer_topk_workspace_bytes(
    num_rows: int, num_kv_rows: int, topk: int, *, qkv_dtype: str
) -> Optional[int]:
    """Workspace bytes of one call, or None when ``num_kv_rows`` keys are too few for the
    pilot sample the warmed variants take."""
    _, config = _halops()
    if not config.SamplingConfig(*config.DEFAULT_KV_SAMPLE).has_pilot_sample(
        num_kv_rows
    ):
        return None
    return config.bounded_workspace_bytes(
        num_rows,
        num_kv_rows,
        topk,
        qkv_dtype=qkv_dtype,
        kv_sample=config.DEFAULT_KV_SAMPLE,
    )


def halops_fp8_indexer_topk(
    q_fp8: torch.Tensor,
    weights: torch.Tensor,
    kv_fp8: torch.Tensor,
    kv_scale: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    topk: int,
    *,
    num_sms: int,
    out_offsets: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """:func:`fp8_indexer_topk` on HALOps: ``q_fp8`` ``[rows, heads, 128]`` e4m3, ``weights``
    ``[rows, heads]``, ``kv_fp8`` ``[keys, 128]`` e4m3, ``kv_scale`` ``[keys]`` fp32; the
    persistent grid spans ``num_sms`` SMs."""
    return _halops_indexer_topk(
        q=q_fp8,
        q_sf=None,
        weights=weights,
        kv=kv_fp8,
        kv_scale=kv_scale,
        ks=ks,
        ke=ke,
        topk=topk,
        num_sms=num_sms,
        out_offsets=out_offsets,
        out=out,
    )


def halops_fp4_indexer_topk(
    q_fp4: torch.Tensor,
    q_sf: torch.Tensor,
    weights: torch.Tensor,
    kv_fp4: torch.Tensor,
    kv_sf: torch.Tensor,
    ks: torch.Tensor,
    ke: torch.Tensor,
    topk: int,
    *,
    num_sms: int,
    out_offsets: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """:func:`fp4_indexer_topk` on HALOps: packed E2M1 ``q_fp4`` ``[rows, heads, 64]`` and
    ``kv_fp4`` ``[keys, 64]`` (uint8 or int8), UE8M0 ``q_sf`` ``[rows, heads]`` and ``kv_sf``
    ``[keys]`` int32 (four exponents per 128 values), ``weights`` ``[rows, heads]``; the
    persistent grid spans ``num_sms`` SMs."""
    return _halops_indexer_topk(
        q=q_fp4,
        q_sf=q_sf,
        weights=weights,
        kv=kv_fp4,
        kv_scale=kv_sf,
        ks=ks,
        ke=ke,
        topk=topk,
        num_sms=num_sms,
        out_offsets=out_offsets,
        out=out,
    )


def _halops_indexer_topk(
    *, q, q_sf, weights, kv, kv_scale, ks, ke, topk, num_sms, out_offsets, out
) -> torch.Tensor:
    if out is None:
        out = torch.empty((ks.shape[0], topk), dtype=torch.int32, device=ks.device)
    if ks.shape[0] == 0:  # e.g. a dummy run: nothing to launch
        return out
    entry, _ = _halops()
    return entry.mqa_logits_fused_topk(
        q,
        q_sf,
        (kv, kv_scale),
        weights,
        ks,
        ke,
        out_offsets,
        topk,
        scores_bf16=False,
        num_sms=num_sms,
        ordered_bounds=True,
        topk_indices=out,
    )
