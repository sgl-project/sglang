"""DeepSeek-V4.1's prefill index layers through ``kernels/ops/attention/dsv4/indexer_prefill_sm90``.

A call takes the kernels when its backend was built with ``enabled`` true and its step
has a plan (``_plan``); every other call keeps the DeepGEMM / torch path.
A consumer follows its source: ``FusedCandidates`` from the kernels, else ``BlockIds``.
"""

from __future__ import annotations

import logging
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

logger = logging.getLogger(__name__)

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
    *, token_to_kv_pool: DeepSeekV4TokenToKVPool, config, selector: TopKSelector
) -> bool:
    """Whether a backend's index layers take the kernels; compiles them before any
    graph capture."""
    if (
        not get_platform().is_sm90
        or getattr(config, "candidate_topk_blocks", 0) != kernels.CANDIDATE_BLOCKS
        or config.candidate_block_size != kernels.CANDIDATE_BLOCK_SIZE
        or (config.index_topk, config.index_n_heads, config.index_head_dim)
        != (kernels.INDEX_TOPK, kernels.INDEX_HEADS, kernels.INDEX_HEAD_DIM)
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


def _takes(inputs: PrefillInputs, ratio: int) -> bool:
    """What can differ between the layers of a step."""
    return (
        inputs.compress_ratio == ratio
        and inputs.row_shard is None
        # A plan holds the row counts of one step.
        and not (
            inputs.k_slots.is_cuda
            and _is_stream_capturing(torch.cuda.current_stream(inputs.k_slots.device))
        )
    )


def _full_is_slower(rows: List[int], lens: List[int]) -> bool:
    """Where the full top-k loses to the other path (H200, up to 16K rows): a request of
    more than 8192 rows that are more than two thirds of its context, unless a long
    request of the batch gains more than that one loses."""
    return any(r > 8192 and 2 * n < 3 * r for r, n in zip(rows, lens)) and not any(
        n >= 1 << 18 or (n >= 1 << 15 and r * n > 1 << 27) for r, n in zip(rows, lens)
    )


def _plan(mode: kernels.Mode, inputs: PrefillInputs) -> Optional[kernels.Plan]:
    """The plan of a step's full layers or of its source and consumers; None: the batch
    keeps the other path. Host-side values only."""
    rows, lens = inputs.rows_per_request, inputs.seq_lens_cpu
    if not inputs.rows_grouped or rows is None or lens is None:
        return None
    if (
        len(rows) != len(lens)
        or sum(rows) != inputs.positions.shape[0]
        or sum(n // inputs.compress_ratio for n in lens) != inputs.k_slots.shape[0]
        or any(r > n for r, n in zip(rows, lens))
        or inputs.positions.shape[0] == 0
        or inputs.k_slots.shape[0] == 0
        or max(lens) > kernels.MAX_CONTEXT
    ):
        return None
    if mode == kernels.Mode.FULL and _full_is_slower(rows, lens):
        logger.info_once(
            "V4.1 full index layers: a step with most of a short context keeps the DeepGEMM path"
        )
        return None
    return kernels.plan(
        rows=rows,
        contexts=lens,
        ratio=inputs.compress_ratio,
        late=mode == kernels.Mode.SOURCE,
        device=inputs.k_slots.device,
    )


def _run(
    mode: kernels.Mode,
    inputs: PrefillInputs,
    plan: kernels.Plan,
    scratch: torch.Tensor,
    pool: DeepSeekV4TokenToKVPool,
) -> None:
    # Through the pool: it waits for the layer's KV transfer.
    table = pool.get_index_k_with_scale_buffer(inputs.layer_id)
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
    if not _takes(inputs, ratio=2):
        return False
    # The step's full layers share a plan, or that there is none.
    plans = inputs.index_plans if inputs.index_plans is not None else {}
    if _PLAN_KEY not in plans:
        plans[_PLAN_KEY] = _plan(kernels.Mode.FULL, inputs)
    plan = plans[_PLAN_KEY]
    if plan is None:
        return False
    scratch = _scratch(plan, inputs.k_slots.device)
    _run(kernels.Mode.FULL, inputs, plan, scratch, pool)
    return True


def source(
    inputs: PrefillInputs, pool: DeepSeekV4TokenToKVPool
) -> Optional[FusedCandidates]:
    """Top-k and candidates of the source layer. None: the caller runs its own path."""
    global _last
    release()
    plan = _plan(kernels.Mode.SOURCE, inputs) if _takes(inputs, ratio=1) else None
    if plan is None:
        return None
    _last = FusedCandidates(plan=plan, scratch=_scratch(plan, inputs.k_slots.device))
    _run(kernels.Mode.SOURCE, inputs, plan, _last.scratch, pool)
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
    if not _takes(inputs, ratio=1):
        raise RuntimeError(
            f"layer {inputs.layer_id} cannot read its source's candidates"
        )
    _run(kernels.Mode.CONSUME, inputs, published.plan, published.scratch, pool)
