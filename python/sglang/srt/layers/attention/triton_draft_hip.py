"""ROCm draft attention with BF16 dots and rank-local DCP sliding windows."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional

import torch

from sglang.srt.runtime_context import get_exec
from sglang.srt.utils import is_gfx95_supported
from sglang.srt.utils.aiter import use_aiter

if TYPE_CHECKING:
    from sglang.srt.layers.attention.triton_backend import (
        TritonAttnBackend,
        WindowRail,
    )
    from sglang.srt.model_executor.model_runner import ModelRunner


def init_draft_backend(backend: TritonAttnBackend, model_runner: ModelRunner) -> None:
    """Configure a ROCm draft worker's Triton backend once its DCP size is final."""
    from sglang.srt.speculative.dflash_utils import parse_dflash_draft_config

    algorithm = model_runner.spec_algorithm
    # DFLASH / DSPARK draft KV follows --kv-cache-dtype unless
    # --speculative-draft-kv-cache-dtype says otherwise; keep q and the attention
    # math in BF16 over it instead of casting q and the probabilities to FP8.
    backend.draft_bf16_dot = algorithm.is_dflash_family()
    # DFLASH and DSPARK drafts never run forward_decode, so they skip decode partials;
    # under DCP those hold all heads, ~14.5 GiB a rank for K3.1's MLA5 draft.
    backend.runs_decode = not algorithm.is_dflash_family()
    # The monokernel's DFLASH MLA draft verifies on its own tuning of the
    # grouped-head kernel (a sliding window, two heads a tile); nothing else does.
    if (
        algorithm.is_dflash()
        and backend.use_mla
        and backend.topk == 1
        and is_gfx95_supported()
        and get_exec().kernel.enable_amd_monokernel
        and parse_dflash_draft_config(
            draft_hf_config=model_runner.model_config.hf_config
        ).is_mla
    ):
        from sglang.kernels.ops.attention.verify_mla_draft import verify_mla_draft_fwd

        backend.verify_mla_draft_fwd = torch.compiler.disable(verify_mla_draft_fwd)


def check_dcp_mla_draft(draft_hf_config) -> None:
    """Refuse the DFLASH MLA drafts this backend cannot serve under DCP; a compact
    draft window is settled later, as for the MLA-only backends."""
    from sglang.srt.speculative.dflash_utils import (
        get_dflash_layer_types,
        parse_dflash_draft_config,
    )

    if not parse_dflash_draft_config(draft_hf_config=draft_hf_config).is_mla:
        return
    # On ROCm the AITER MLA forward gathers heads and merges window partials.
    if not use_aiter():
        raise ValueError(
            "On ROCm, DFLASH mla drafts run on the triton draft attention backend "
            "under --dcp-size > 1 only with SGLANG_USE_AITER=1; otherwise serve "
            "them without DCP."
        )
    layer_types = get_dflash_layer_types(draft_hf_config)
    if not layer_types or any(t != "sliding_attention" for t in layer_types):
        raise ValueError(
            "The triton draft attention backend serves only sliding_attention "
            f"DFLASH mla drafts under --dcp-size > 1 (layer_types={layer_types}); "
            "serve full-attention drafts without DCP."
        )


def ring_window_rails(
    backend: TritonAttnBackend,
    req_pool_indices: torch.Tensor,
    lens: torch.Tensor,
    bs: int,
    *,
    with_offsets: bool,
    graph: bool,
    aligned: bool,
) -> Optional[Dict[str, WindowRail]]:
    # None without a GQA ring, so _window_rails builds its pool-slot rails.
    ring = backend.gqa_draft_kv_ring_hip
    if ring is None or backend.use_mla:
        return None
    from sglang.kernels.ops.attention.dspark_ring_window_hip import (
        fill_dspark_ring_window_buffer_hip,
    )
    from sglang.srt.layers.attention.triton_backend import WindowRail

    rails = {}
    for name, window in backend.window_lengths.items():
        kv_indptr, kv_indices, kv_lens, kv_offsets = fill_dspark_ring_window_buffer_hip(
            min_pos=ring.min_pos,
            rows_per_req=ring.rows_per_req,
            dcp_size=ring.dcp_size,
            window_kv_indptr=backend.window_kv_indptr[name],
            req_pool_indices=req_pool_indices,
            seq_lens=lens,
            bs=bs,
            sliding_window_size=window,
            window_kv_indices=(
                backend.cuda_graph_window_kv_indices[name] if graph else None
            ),
        )
        if not with_offsets:
            kv_offsets = None
        elif graph:
            backend.cuda_graph_window_kv_offsets[name][:bs] = kv_offsets
            kv_offsets = backend.cuda_graph_window_kv_offsets[name]
        rail = WindowRail(
            kv_indptr=kv_indptr, kv_indices=kv_indices, kv_offsets=kv_offsets
        )
        if aligned:
            rail.aligned_kv_indptr, rail.aligned_kv_indices = (
                backend.align_window_kv_to_tiles(
                    kv_indptr, kv_indices, lens[:bs] - kv_lens, bs
                )
            )
        rails[name] = rail
    return rails
