"""DeepSeek-V4.1's prefill index layers through ``kernels/ops/attention/dsv4/indexer_prefill_sm90``.

A call takes the kernels when its backend was built with ``enabled`` true and
``_unsupported`` finds nothing; every other call keeps the DeepGEMM / torch path.
A consumer follows its source: ``FusedCandidates`` from the kernels, else ``BlockIds``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

import msgspec
import torch

from sglang.kernels.ops.attention.dsv4 import indexer_prefill_sm90 as kernels
from sglang.srt.environ import envs
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    _is_stream_capturing,
)
from sglang.srt.runtime_context import get_disagg, get_parallel, get_platform

from .scoring import index_q_and_weights
from .types import CandidateMetadata, PrefillInputs

if TYPE_CHECKING:
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    from .selector import TopKSelector

_PLAN_KEY = "sm90_fused_full"  # of the ratio-2 plan in PrefillInputs.index_plans

# The last source's candidates, freed when the next step starts (``release``). One per
# process: V4.1 rejects two-batch overlap and PP, so forwards do not interleave.
_last: Optional[FusedCandidates] = None


class FusedCandidates(CandidateMetadata, msgspec.Struct):
    """What the source layer hands to the consumers of the same step."""

    plan: kernels.Plan
    # The source's widened keys and candidate lists; None once the step is over.
    scratch: Optional[torch.Tensor]


def _consumers_share_keys(pool: DeepSeekV4TokenToKVPool) -> bool:
    """Whether the consumers all read the source's index-K pages: the ratio-2 layers
    come before the ratio-1 layers, which share one kv_source layer."""
    ratios = [
        pool.compression_ratios[layer]
        for layer, item in enumerate(pool.layer_mapping)
        if item is not None and pool.compression_ratios[layer] in (1, 2)
    ]
    return len(pool.sources_by_ratio.get(1, ())) <= 1 and ratios == sorted(
        ratios, reverse=True
    )


def enabled(
    *,
    token_to_kv_pool: DeepSeekV4TokenToKVPool,
    candidate_topk_blocks: int,
    candidate_block_size: int,
    selector: TopKSelector,
) -> bool:
    """Whether a backend's index layers take the kernels; compiles them before any
    graph capture."""
    if (
        not get_platform().is_sm90
        or (candidate_topk_blocks, candidate_block_size)
        != (kernels.CANDIDATE_BLOCKS, kernels.CANDIDATE_BLOCK_SIZE)
        # FlashInfer's selection and the deterministic top-k mode 2 keep the other path.
        or not selector.backend.is_sgl_kernel()
        or envs.SGLANG_TOPK_V2_MODE.get() == 2
        or envs.SGLANG_OPT_DSV41_SM90_DEEPGEMM_PREFILL.get()
        or envs.SGLANG_OPT_DSV41_TRITON_PREFILL_SELECTION.get()
        or get_disagg().disaggregation_mode == "decode"
        # Under prefill CP a rank's rows of a request are not consecutive.
        or get_parallel().attn_cp_size > 1
        or not _consumers_share_keys(token_to_kv_pool)
    ):
        return False
    kernels.prepare()
    return True


def release() -> None:
    """Free the last source's scratch; its consumers were launched on this stream."""
    global _last
    if _last is not None:
        _last.scratch = _last = None


def _unsupported(inputs: PrefillInputs, table: torch.Tensor) -> Optional[str]:
    """Why a call keeps the other path, or None. Host-side values only."""
    ix, rows, lens = inputs.indexer, inputs.rows_per_request, inputs.seq_lens_cpu
    if inputs.row_shard is not None:
        return "row_shard"
    if not inputs.rows_grouped or rows is None or lens is None:
        return "cp"
    if (ix.index_topk, ix.n_heads, ix.n_local_heads, ix.index_head_dim) != (
        kernels.INDEX_TOPK,
        kernels.INDEX_HEADS,
        kernels.INDEX_HEADS,
        kernels.INDEX_HEAD_DIM,
    ):
        return "model_shape"
    if table.shape[1] != kernels.INDEX_K_PAGE_SIZE * kernels.INDEX_K_SLOT_BYTES:
        return "index_k_layout"
    visible = [n // inputs.compress_ratio for n in lens]
    if (
        len(rows) != len(lens)
        or sum(rows) != inputs.positions.shape[0]
        or sum(visible) != inputs.k_slots.shape[0]
        or any(r > n for r, n in zip(rows, lens))
    ):
        return "rows_mismatch"
    if sum(rows) == 0 or sum(visible) == 0:
        return "empty"
    if max(lens) > kernels.MAX_CONTEXT:
        return "long_context"
    # A plan holds the row counts of one step.
    if inputs.k_slots.is_cuda and _is_stream_capturing(
        torch.cuda.current_stream(inputs.k_slots.device)
    ):
        return "capture"
    return None


def _source_too_wide(rows: List[int], lens: List[int]) -> bool:
    """Block maxima of many rows of long contexts (prompt logprobs) need gigabytes."""
    segs = kernels.segments(rows, lens)
    rows, lens = [r for _, r, _ in segs], [n for _, _, n in segs]
    # As the .cuh lays them out: each row of a segment, its 64-key tiles of 8 blocks.
    tiles = [-(-n // kernels.INDEX_K_PAGE_SIZE) for n in lens]
    per_tile = kernels.INDEX_K_PAGE_SIZE // kernels.CANDIDATE_BLOCK_SIZE
    return any(
        sum(rows[i] * tiles[i] * per_tile for i in ids) > kernels.MAX_BLOCK_SCORES
        for ids in kernels.split(rows, lens)
    )


def _index_k(
    mode: kernels.Mode, inputs: PrefillInputs, pool: DeepSeekV4TokenToKVPool
) -> Optional[torch.Tensor]:
    """The layer's index-K pages if the kernels take this call, else None."""
    if inputs.compress_ratio != (2 if mode == kernels.Mode.FULL else 1):
        return None
    # Through the pool: it waits for the layer's KV transfer.
    table = pool.get_index_k_with_scale_buffer(inputs.layer_id)
    if _unsupported(inputs, table) is not None:
        return None
    if mode == kernels.Mode.SOURCE and _source_too_wide(
        inputs.rows_per_request, inputs.seq_lens_cpu
    ):
        return None
    return table


def _run(
    mode: kernels.Mode,
    inputs: PrefillInputs,
    plan: kernels.Plan,
    scratch: torch.Tensor,
    table: torch.Tensor,
) -> None:
    q_fp4, q_sf, weights = index_q_and_weights(
        indexer=inputs.indexer,
        x=inputs.x,
        q_lora=inputs.q_lora,
        freqs_cis=inputs.freqs_cis,
        positions=inputs.positions,
    )
    rows = plan.rows
    outs = [inputs.out_raw_indices, inputs.out_page_indices]
    for i, out in enumerate(outs):
        # Rows past the batch keep -1, as the other path leaves them.
        if out is not None and out.shape[0] != rows:
            out[rows:].fill_(-1)
            outs[i] = out[:rows]
    kernels.run(
        mode,
        plan,
        scratch=scratch,
        q_fp4=q_fp4,
        q_sf=q_sf,
        weights=weights.contiguous(),
        positions=inputs.positions.to(torch.int64),
        table=table,
        k_slots=inputs.k_slots,
        out_raw=outs[0],
        out_slot=outs[1],
    )


def _scratch(plan: kernels.Plan, device: torch.device) -> torch.Tensor:
    return torch.empty(plan.scratch, dtype=torch.uint8, device=device)


def full(inputs: PrefillInputs, pool: DeepSeekV4TokenToKVPool) -> bool:
    """Full top-k of a ratio-2 layer. False: the caller runs its own path."""
    release()
    table = _index_k(kernels.Mode.FULL, inputs, pool)
    if table is None:
        return False
    plans = inputs.index_plans
    plan = plans.get(_PLAN_KEY) if plans is not None else None
    if plan is None:
        plan = kernels.plan(
            rows=inputs.rows_per_request,
            contexts=inputs.seq_lens_cpu,
            ratio=inputs.compress_ratio,
            late=False,
            device=table.device,
        )
        if plans is not None:
            plans[_PLAN_KEY] = plan
    _run(kernels.Mode.FULL, inputs, plan, _scratch(plan, table.device), table)
    return True


def source(
    inputs: PrefillInputs, pool: DeepSeekV4TokenToKVPool
) -> Optional[FusedCandidates]:
    """Top-k and candidates of the source layer. None: the caller runs its own path."""
    global _last
    release()
    table = _index_k(kernels.Mode.SOURCE, inputs, pool)
    if table is None:
        return None
    plan = kernels.plan(
        rows=inputs.rows_per_request,
        contexts=inputs.seq_lens_cpu,
        ratio=inputs.compress_ratio,
        late=True,
        device=table.device,
    )
    _last = FusedCandidates(
        plan=plan,
        scratch=_scratch(plan, table.device),
    )
    _run(kernels.Mode.SOURCE, inputs, plan, _last.scratch, table)
    return _last


def consume(
    inputs: PrefillInputs,
    published: FusedCandidates,
    pool: DeepSeekV4TokenToKVPool,
) -> None:
    """A consumer layer of a source that took the kernels: no other path is left."""
    if published is not _last:
        raise RuntimeError(
            f"layer {inputs.layer_id}: its source's candidates were freed by the "
            "source of another forward; the scratch allows one forward at a time"
        )
    table = _index_k(kernels.Mode.CONSUME, inputs, pool)
    if table is None:
        raise RuntimeError(
            f"layer {inputs.layer_id} cannot read its source's candidates: rows "
            f"{inputs.rows_per_request} of {inputs.seq_lens_cpu}"
        )
    _run(kernels.Mode.CONSUME, inputs, published.plan, published.scratch, table)
