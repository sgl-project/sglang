import logging
from bisect import bisect_right
from functools import lru_cache
from math import isqrt
from typing import TYPE_CHECKING, Optional

import torch
import triton

from sglang.srt.environ import envs
from sglang.srt.layers.attention.mqa_logits_utils import (
    mqa_logits_needs_budget_check,
    mqa_logits_static_budget_bytes,
)
from sglang.srt.layers.dp_attention import DpPaddingMode, dp_slot_in
from sglang.srt.model_executor.forward_context import (
    get_req_to_token_pool,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.runtime_context import (
    get_disagg,
    get_memory,
    get_parallel,
    process_model_config,
)
from sglang.srt.utils import (
    get_bool_env_var,
    is_cuda,
    is_hip,
    is_mlu,
    is_musa,
    is_npu,
    is_sail,
)
from sglang.srt.utils.aiter import use_aiter
from sglang.srt.utils.common import ceil_div

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def aiter_can_use_preshuffle_paged_mqa() -> bool:
    """Whether aiter's preshuffle paged MQA / cache kernels can be used on this runtime.

    aiter's ``deepgemm_fp8_paged_mqa_logits`` only supports ``KVBlockSize > 1`` and
    ``Preshuffle=True`` on its gluon kernel path. The gluon path is enabled when
    Triton >= 3.5.0, OR when ``AITER_ENABLE_AOT_GLUON_PA_MQA_LOGITS=1`` is set
    (which additionally requires that the AOT gluon kernel artifacts ship inside
    the aiter wheel/image). Otherwise aiter asserts ``KVBlockSize == 1`` and
    refuses ``Preshuffle=True``.

    sglang's DSA indexer uses this single decision to pick:
      * ``page_size``: 64 (preshuffle) vs 1 (legacy) on ROCm
      * ``Preshuffle`` / ``preshuffle`` flags on the aiter MQA + cache kernels
      * ``get_page_table_64`` vs ``get_page_table_1`` on the metadata
      * whether ``GetKAndS.execute`` uses the aiter or the triton implementation

    The result is cached so the cost is paid once per process.
    """
    if not is_hip():
        return False
    if not use_aiter():
        return False
    if get_bool_env_var("AITER_ENABLE_AOT_GLUON_PA_MQA_LOGITS"):
        return True
    try:
        from packaging.version import Version

        return Version(Version(triton.__version__).base_version) >= Version("3.5.0")
    except Exception:
        return False


@lru_cache(maxsize=1)
def gfx950_fused_indexer_runtime_ok() -> bool:
    """Whether this runtime can serve the gfx950 fused indexer: aiter with
    preshuffled paged MQA, and kernels that build.

    Reached only on gfx950, since gfx950_fused_indexer.supported_hardware() is
    evaluated first. Every decline here is therefore a configuration or toolchain
    error; it is logged, as a warning when the path was asked for by name."""
    from sglang.srt.runtime_context import get_exec

    requested = get_exec().kernel.enable_dsa_fused_indexer
    if requested is False:
        return False  # asked for the standard path; not worth a line per server

    # Every decline logs its reason. Without this the path is invisible: a run
    # with the switch on and one with it off produce identical logs, and telling
    # the two apart cost a day of bisecting benchmark results.
    def _refuse(reason: str) -> bool:
        # Asked for by name: warn, but still start on the standard path.
        log = logger.warning if requested is True else logger.info
        log("gfx950 fused DSA indexer disabled: %s", reason)
        return False

    # No hardware term here: gfx950_fused_indexer.supported_hardware() is the
    # hardware half of the gate and runs first, so anything reaching this point
    # is already on gfx950. What is left is what a deployment can get wrong.
    if not use_aiter():
        return _refuse("SGLANG_USE_AITER is not set")
    if not aiter_can_use_preshuffle_paged_mqa():
        return _refuse("aiter cannot use preshuffled paged MQA logits")
    from sglang.kernels.ops.attention.dsa.hip_gfx950 import loader

    # modules_or_none logged the build error; do not repeat the compiler output.
    if loader.modules_or_none() is None:
        return _refuse("the kernels failed to build, see the warning above")
    logger.info("gfx950 fused DSA indexer enabled")
    return True


def gfx950_model_shape_supported(**kwargs) -> bool:
    """Static per-model half of the gate: shapes and dtypes that cannot change
    after load."""
    from sglang.srt.layers.attention.dsa.gfx950_fused_indexer import (
        model_shape_supported,
    )

    return model_shape_supported(**kwargs)


def hadamard_preserved(indexer) -> bool:
    """Whether Indexer._maybe_rotate still applies the Hadamard the fused kernels
    fold in. If not, the fused path must stay off, or prefill and decode would
    write different index-K formats."""
    device = indexer.k_norm.weight.device
    probe = torch.zeros(1, indexer.head_dim, dtype=torch.bfloat16, device=device)
    probe[0, 0] = 1.0
    rotated = indexer._maybe_rotate(probe)
    # A 128-point Hadamard sends e_0 to a vector whose every entry is 128**-0.5;
    # the identity leaves 127 zeros. Check the magnitude too, so a transform that
    # is merely dense does not pass for the rotation the kernels assume.
    expected = float(indexer.head_dim) ** -0.5
    if not bool(
        (rotated != 0).all()
        and torch.allclose(
            rotated.float().abs(),
            torch.full_like(rotated.float(), expected),
            rtol=0.05,
            atol=0.0,
        )
    ):
        logger.warning(
            "gfx950 fused DSA indexer disabled: Indexer._maybe_rotate does not "
            "apply the Hadamard rotation the fused kernels assume"
        )
        return False
    return True


# Tile size for the indexer FP8 K-cache preshuffle layout. Store and gather
# kernels reorganize each page into (tile x tile) blocks so the aiter preshuffle
# paged-MQA gather can consume the cache directly.
INDEXER_K_CACHE_PRESHUFFLE_TILE = 16


if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


def _extend_row_kv(
    seq_lens_cpu: torch.Tensor, extend_lens: list[int], num_rows: int
) -> Optional[torch.Tensor]:
    """Each extend row's KV length (int64, >= 1), or None for bad metadata."""
    seq = seq_lens_cpu.to(torch.int64)
    if not (
        len(extend_lens) == seq.numel()
        and sum(extend_lens) == num_rows
        and min(extend_lens) >= 0
    ):
        return None
    ext = torch.tensor(extend_lens, dtype=torch.int64)
    row_req_start = torch.repeat_interleave(torch.cumsum(ext, 0) - ext, ext)
    row_pos = torch.arange(num_rows, dtype=torch.int64) - row_req_start
    row_kv = torch.repeat_interleave(seq - ext, ext) + row_pos + 1
    return row_kv.clamp_(min=1)


def _extend_sparse_costs(
    bounds: list[int],
    seq_lens_cpu: torch.Tensor,
    extend_lens: list[int],
    top_k: int,
) -> Optional[list[int]]:
    """Cumulative sparse-attention cost at each row bound, without row tensors."""
    seq = seq_lens_cpu.to(torch.int64)
    if not (
        len(extend_lens) == seq.numel()
        and sum(extend_lens) == bounds[-1]
        and min(extend_lens) >= 0
    ):
        return None
    if top_k <= 0:
        # clamp(max=top_k) maps every positive KV length to top_k here.
        return [2 * top_k * bound for bound in bounds]

    rows = [0]
    costs = [0]
    plans = []
    for length, ext in zip(seq.tolist(), extend_lens):
        prefix = length - ext
        flat = min(ext, max(0, -prefix))
        first = prefix + flat + 1
        ramp = min(ext - flat, max(0, top_k - first + 1))
        capped = ext - flat - ramp
        plans.append((flat, first, ramp))
        rows.append(rows[-1] + ext)
        costs.append(
            costs[-1]
            + ext * top_k
            + flat
            + ramp * (2 * first + ramp - 1) // 2
            + capped * top_k
        )

    def cost_at(bound: int) -> int:
        if bound == rows[-1]:
            return costs[-1]
        req = bisect_right(rows, bound) - 1
        local = bound - rows[req]
        flat, first, ramp = plans[req]
        in_flat = min(local, flat)
        in_ramp = min(max(local - flat, 0), ramp)
        capped = max(local - flat - in_ramp, 0)
        return (
            costs[req]
            + local * top_k
            + in_flat
            + in_ramp * (2 * first + in_ramp - 1) // 2
            + capped * top_k
        )

    return [cost_at(bound) for bound in bounds]


def kv_balanced_row_bounds(
    seq_lens_cpu: torch.Tensor, extend_lens: list[int], num_rows: int, parts: int
) -> list[int]:
    """Contiguous row bounds 0 = b_0 < ... < b_parts = num_rows of an extend
    batch, balanced by each row's KV length (what the indexer logits and top-k
    cost scale with); host-only math."""
    seq = seq_lens_cpu.to(torch.int64)
    if (
        len(extend_lens) == seq.numel()
        and sum(extend_lens) == num_rows
        and min(extend_lens) >= 0
    ):
        # Within each request, row cost is max(prefix + position + 1, 1).
        # Its cumulative cost is a flat head followed by an arithmetic
        # series. Keep only request boundaries, not one tensor entry per
        # query row; the exact inverse finds the same right-side cut.
        rows = [0]
        costs = [0]
        plans = []
        for length, ext in zip(seq.tolist(), extend_lens):
            prefix = length - ext
            flat = min(ext, max(0, -prefix))
            tail = ext - flat
            a = 2 * (prefix + flat) + 1
            plans.append((flat, a))
            rows.append(rows[-1] + ext)
            costs.append(costs[-1] + flat + tail * (a + tail) // 2)

        cuts = []
        for rank in range(1, parts):
            target = costs[-1] * rank // parts
            req = bisect_right(costs, target) - 1
            budget = target - costs[req]
            flat, a = plans[req]
            # Tail cost for n rows is n * (a + n) / 2. Use integer
            # sqrt to find the largest n whose cost is within budget.
            n = (
                budget
                if budget < flat
                else flat + (isqrt(a * a + 8 * (budget - flat)) - a) // 2
            )
            cuts.append(rows[req] + n)
        bounds = [0]
        for r, cut in enumerate(cuts, start=1):
            bounds.append(min(max(cut, bounds[-1] + 1), num_rows - (parts - r)))
        bounds.append(num_rows)
        return bounds
    row_kv = _extend_row_kv(seq_lens_cpu, extend_lens, num_rows)
    return _kv_balanced_row_bounds(row_kv, num_rows, parts)


def _kv_balanced_row_bounds(
    row_kv: Optional[torch.Tensor], num_rows: int, parts: int
) -> list[int]:
    if row_kv is not None:
        cum = torch.cumsum(row_kv, 0)
        targets = cum[-1] * torch.arange(1, parts, dtype=torch.int64) // parts
        cuts = torch.searchsorted(cum, targets, right=True).tolist()
    else:
        cuts = [num_rows * r // parts for r in range(1, parts)]
    bounds = [0]
    for r, cut in enumerate(cuts, start=1):
        bounds.append(min(max(cut, bounds[-1] + 1), num_rows - (parts - r)))
    bounds.append(num_rows)
    return bounds


def sparse_attention_balanced(
    bounds: list[int],
    seq_lens_cpu: torch.Tensor,
    extend_lens: list[int],
    top_k: int,
    tolerance: float = 1.1,
) -> bool:
    """Whether row ``bounds`` split the sparse attention within ``tolerance`` x
    the even share. A row costs about top_k + min(KV length, top_k): a fixed
    per-row part near top_k keys (measured on SM107) plus its selected keys."""
    if len(extend_lens) * 128 >= bounds[-1]:
        # Many small extends make the Python request loop more expensive than
        # the original vectorized row construction. Keep that path unless the
        # average extend exceeds 128 rows; long-context shapes still avoid all
        # per-row tensors without a high-request-count regression.
        row_kv = _extend_row_kv(seq_lens_cpu, extend_lens, bounds[-1])
        if row_kv is None:
            return False
        return _sparse_work_balanced(
            bounds, _sparse_work_prefix(row_kv, top_k), tolerance
        )

    costs = _extend_sparse_costs(bounds, seq_lens_cpu, extend_lens, top_k)
    if costs is None:
        return False
    block = [right - left for left, right in zip(costs, costs[1:])]
    return max(block) * (len(bounds) - 1) <= tolerance * costs[-1]


def _sparse_work_prefix(row_kv: torch.Tensor, top_k: int) -> torch.Tensor:
    work = row_kv.clamp(max=top_k) + top_k
    return torch.cat([work.new_zeros(1), work.cumsum(0)])


def _sparse_work_balanced(
    bounds: list[int], cum: torch.Tensor, tolerance: float = 1.1
) -> bool:
    block = torch.diff(cum[torch.tensor(bounds, dtype=torch.int64)])
    return block.max().item() * (len(bounds) - 1) <= tolerance * cum[-1].item()


def shard_q_row_bounds(
    seq_lens_cpu: torch.Tensor,
    extend_lens: list[int],
    num_rows: int,
    parts: int,
    top_k: int,
    *,
    try_even: bool,
) -> Optional[list[int]]:
    """Prefer KV-balanced cuts, then optionally try equal rows on the same work prefix."""
    row_kv = _extend_row_kv(seq_lens_cpu, extend_lens, num_rows)
    if row_kv is None:
        return None
    bounds = _kv_balanced_row_bounds(row_kv, num_rows, parts)
    work = _sparse_work_prefix(row_kv, top_k)
    if _sparse_work_balanced(bounds, work):
        return bounds
    if try_even:
        per = -(-num_rows // parts)
        bounds = [min(r * per, num_rows) for r in range(parts + 1)]
        if _sparse_work_balanced(bounds, work):
            return bounds
    return None


def compute_dsa_seqlens(original_seq_lens, dsa_index_topk: int, index_kpool: int = 1):
    if index_kpool <= 1:
        return original_seq_lens.clamp(max=dsa_index_topk)

    # Clamp only complete pools; the unfinished tail must remain selectable
    # outside the pooled top-k budget.
    full_pool_tokens = (
        torch.div(original_seq_lens, index_kpool, rounding_mode="floor") * index_kpool
    )
    selected_history_tokens = full_pool_tokens.clamp(max=dsa_index_topk)
    tail_tokens = original_seq_lens - full_pool_tokens
    return selected_history_tokens + tail_tokens


def should_remap_pd_dsa_seed_to_local_slots() -> bool:
    """Whether a PD seed should enter the allocator-local fused TopK domain."""
    return (
        (is_cuda() or is_hip())
        and envs.SGLANG_DSA_FUSE_TOPK.get()
        and get_disagg().disaggregation_mode == "decode"
        and not get_memory().enable_hisparse
        and not get_parallel().dcp_enabled
    )


def should_use_dsa_fused_topk(seed_dsa_topk_from_draft_extend: bool) -> bool:
    """Select fused TopK for PD IndexShare.

    PD Prefill worker:
    - Target prefill: fused TopK enabled.
    - Draft extend: fused TopK disabled.

    PD Decode worker:
    - Draft decode / target verify / draft extend: fused TopK enabled.
    """
    pd_index_share_seed = (
        get_disagg().disaggregation_mode != "null" and seed_dsa_topk_from_draft_extend
    )
    return envs.SGLANG_DSA_FUSE_TOPK.get() and (
        not pd_index_share_seed or should_remap_pd_dsa_seed_to_local_slots()
    )


def should_use_eagle_draft_noseed_cuda_graph() -> bool:
    """Whether to capture and replay the seedless EAGLE draft CUDA graph variant."""
    disagg = get_disagg()
    return (
        envs.SGLANG_ENABLE_EAGLE_DRAFT_NOSEED_CUDA_GRAPH.get()
        and is_cuda()
        and not is_sail()
        and (disagg.disaggregation_mode == "decode" or disagg.enable_pd_role_switch)
    )


def is_dsa_enable_prefill_cp():
    if is_musa():
        return False

    # Generic prefill CP derives activation from the runtime topology and model
    # architecture.
    if get_parallel().attn_cp_size <= 1:
        return False
    from sglang.srt.configs.model_config import is_deepseek_dsa, is_deepseek_v4

    hf_config = process_model_config().hf_config
    if is_hip():
        return is_deepseek_v4(hf_config)
    return is_deepseek_dsa(hf_config) or is_deepseek_v4(hf_config)


def is_dsa_prefill_cp_interleave():
    return is_dsa_enable_prefill_cp() and get_parallel().cp_strategy == "interleave"


# Structural surface where the graph DSA split-op dispatch (DSA indexer) and the
# MLA BMM-into-attention fusion apply: a non-speculative extend (prefill) running
# inside a piecewise/breakable CUDA graph. Both fusions are now on by default on
# this surface (no feature flag); each adds its own extra carve-outs at its call
# site (e.g. the indexer also excludes DSA prefill context parallelism).
# MLU uses this surface for BCG Indexer dispatch only.
def is_graph_dsa_split_op_surface(forward_batch: "ForwardBatch") -> bool:
    return (
        (is_cuda() or is_hip())
        and (is_in_tc_piecewise_cuda_graph() or is_in_breakable_cuda_graph())
        or (is_mlu() and is_in_breakable_cuda_graph())
    ) and forward_batch.forward_mode.is_extend_without_speculative()


def can_dsa_prefill_cp_interleave(forward_batch: "ForwardBatch"):
    if not forward_batch.forward_mode.is_context_parallel_extend():
        return False
    cp_size = get_parallel().attn_cp_size
    seq_len = sum(forward_batch.extend_seq_lens_cpu)
    return (
        is_dsa_prefill_cp_interleave()
        and seq_len > 0
        and seq_len >= cp_size
        and cp_size > 1
    )


def cal_padded_tokens(forward_batch: "ForwardBatch"):
    # Consistent with the padding calculation logic in ForwardBatch.prepare_mlp_sync_batch,
    # calculate the actual token length after padding when attn_tp_size > 1 or in the MAX_LEN padding mode.
    from sglang.srt.layers.cp.utils import is_cp_active

    # CP-v2 already pads each rank-local shard to its physical size
    if is_cp_active(forward_batch):
        return forward_batch.attn_cp_metadata.per_rank_actual_token[
            get_parallel().attn_cp_rank
        ]

    global_num_tokens = forward_batch.global_num_tokens_cpu.copy()
    attn_cp_size = get_parallel().attn_cp_size
    # Non-CP forwards (including speculative forwards) use attention-TP padding
    # only, matching ForwardBatch.prepare_mlp_sync_batch.
    # Reuse the mode selected when the DP buffer was prepared.
    dp_padding_mode = forward_batch.dp_padding_mode
    if dp_padding_mode is None:
        dp_padding_mode = DpPaddingMode.get_dp_padding_mode(
            forward_batch.is_extend_in_batch, global_num_tokens
        )
    if dp_padding_mode.is_max_len():
        tokens = max(global_num_tokens)
    else:
        tokens = global_num_tokens[dp_slot_in(global_num_tokens)]
    if can_dsa_prefill_cp_interleave(forward_batch):
        tokens = ceil_div(tokens, attn_cp_size)
    return tokens


def dsa_cache_seqlens_may_be_padded(forward_batch: "ForwardBatch") -> bool:
    """Whether pad_dsa_cache_seqlens may append zero-length metadata rows: the
    interleave CP physical shard or the DP / MLP-sync padded token count."""
    attn_cp_size = get_parallel().attn_cp_size
    needs_cp_pad = attn_cp_size > 1 and can_dsa_prefill_cp_interleave(forward_batch)
    needs_dp_pad = forward_batch.global_num_tokens_cpu is not None
    return needs_cp_pad or needs_dp_pad


def pad_dsa_cache_seqlens(forward_batch: "ForwardBatch", dsa_cache_seqlens):
    if not dsa_cache_seqlens_may_be_padded(forward_batch):
        return dsa_cache_seqlens
    tokens = cal_padded_tokens(forward_batch)
    pad_len = tokens - dsa_cache_seqlens.shape[0]
    if pad_len > 0:
        dsa_cache_seqlens = torch.cat(
            [
                dsa_cache_seqlens,
                dsa_cache_seqlens.new_zeros(pad_len, *dsa_cache_seqlens.shape[1:]),
            ]
        )
    return dsa_cache_seqlens


def dsa_use_prefill_cp(forward_batch, dsa_enable_prefill_cp=None):
    if dsa_enable_prefill_cp is None:
        dsa_enable_prefill_cp = is_dsa_enable_prefill_cp()
    if (
        forward_batch.attn_cp_metadata is not None
        and dsa_enable_prefill_cp
        and forward_batch.forward_mode.is_context_parallel_extend()
    ):
        return True
    else:
        return False


def _dsa_split_row_bound(forward_batch: "ForwardBatch") -> Optional[int]:
    """Exclusive physical-row bound covering every actual cached prefix row.

    Even without radix, the paged allocator can merge/sort its free list and
    allocate a later chunk below earlier prefix rows. New-row starts do not
    prove an upper bound for the prefix.
    """
    cached = getattr(forward_batch, "_dsa_split_row_bound", None)
    if cached is not None:
        return cached
    lens = getattr(forward_batch, "extend_prefix_lens_cpu", None)
    if not lens or not any(n > 0 for n in lens):
        return None
    mapping = get_req_to_token_pool().req_to_token
    maxima = [
        mapping[forward_batch.req_pool_indices[i], : int(n)].amax()
        for i, n in enumerate(lens)
        if n > 0
    ]
    bound = int(torch.stack(maxima).amax()) + 1
    forward_batch._dsa_split_row_bound = bound
    return bound


def maybe_prefetch_next_full_attention_kv(
    forward_batch: "ForwardBatch",
    next_full_attention_layer_id: Optional[int],
) -> None:
    """Prefetch (owner-broadcast) the next layer's DSA KV under layer split.

    No-op unless the current batch runs DSA prefill-CP and the active KV pool is
    a layer-sharded pool exposing ``prefetch_kv_buffer``. Kicking the broadcast
    off one layer ahead overlaps it with the current layer's attention compute.
    """
    if next_full_attention_layer_id is None or not dsa_use_prefill_cp(forward_batch):
        return

    if is_npu():
        # NPU: no cached prefix -> the set-path store seeds the remote
        # scratch itself, so a kick would only be discarded by the next
        # layer's set. With a prefix the broadcast delivers the immutable
        # prefix rows and the layer's set_kv_buffer(cp_gathered_chunk=True)
        # appends the CP-gathered new rows on top, letting the get skip the
        # broadcast entirely. The indexer scratch is patch-written the same
        # way, so its one-layer-ahead prefix broadcast kicks here too.
        prefix_lens = forward_batch.extend_prefix_lens_cpu
        if prefix_lens is not None and all(n == 0 for n in prefix_lens):
            return
        # Keep radix-cache prefixes on the conservative full-pool path.
        # Without radix, derive the bound from actual prefix rows: recycled
        # pages may still put the new chunk below its cached prefix.
        used_bound = (
            None
            if not get_memory().disable_radix_cache
            else _dsa_split_row_bound(forward_batch)
        )
        pool = get_token_to_kv_pool()
        full_pool = getattr(pool, "full_kv_pool", pool)
        if getattr(full_pool, "layer_shard_enabled", False):
            # Owner-side rows must be received first (same barrier as the get path).
            wait_for_layer = getattr(pool, "_wait_for_layer", None)
            if wait_for_layer is not None:
                wait_for_layer(next_full_attention_layer_id)
            # The hybrid wrapper numbers its child densely over the full-attention
            # layers while the model kicks with global ids, so the prefetch kick
            # must translate too; flat pools are addressed globally already.
            transfer_id = getattr(pool, "_transfer_full_attention_id", None)
            layer_id = (
                transfer_id(next_full_attention_layer_id)
                if transfer_id is not None
                else next_full_attention_layer_id
            )
            prefetch_kv_buffer = getattr(full_pool, "prefetch_kv_buffer", None)
            if prefetch_kv_buffer is not None:
                prefetch_kv_buffer(layer_id, used_bound=used_bound)
            prefetch_index_k = getattr(full_pool, "prefetch_index_k_buffer", None)
            if prefetch_index_k is not None:
                prefetch_index_k(layer_id, used_bound=used_bound)
    else:
        prefetch_kv_buffer = getattr(get_token_to_kv_pool(), "prefetch_kv_buffer", None)
        if prefetch_kv_buffer is not None:
            prefetch_kv_buffer(next_full_attention_layer_id)


def maybe_prefetch_next_kimi_full_attention_kv(
    forward_batch: "ForwardBatch",
    next_full_attention_layer_id: Optional[int],
) -> None:
    """Prefetch Kimi's next Full Attention layer through its hybrid NPU pool."""
    if (
        next_full_attention_layer_id is None
        or not is_npu()
        or not dsa_use_prefill_cp(forward_batch)
    ):
        return

    pool = get_token_to_kv_pool()
    full_pool = getattr(pool, "full_kv_pool", None)
    if not getattr(full_pool, "layer_shard_enabled", False):
        return
    prefix_lens = forward_batch.extend_prefix_lens_cpu
    if prefix_lens is not None and all(n == 0 for n in prefix_lens):
        return

    used_bound = (
        None
        if not get_memory().disable_radix_cache
        else _dsa_split_row_bound(forward_batch)
    )
    # Transfer completion uses model layer ids; the child addresses only the
    # densely numbered Full Attention layers. Wait before either broadcast.
    pool._wait_for_layer(next_full_attention_layer_id)
    layer_id = pool._transfer_full_attention_id(next_full_attention_layer_id)
    full_pool.prefetch_kv_buffer(layer_id, used_bound=used_bound)
    prefetch_index = getattr(full_pool, "prefetch_index_k_buffer", None)
    if prefetch_index is not None:
        prefetch_index(layer_id, used_bound=used_bound)


def fp8_mqa_logits_ceil_to_ue8m0(x: torch.Tensor) -> torch.Tensor:
    return torch.pow(2.0, torch.ceil(torch.log2(x.abs())))


def fp8_mqa_logits_make_fused_kv(
    kv_fp8: torch.Tensor,
    kv_scales: torch.Tensor,
    block_kv: int,
    head_dim: int,
) -> torch.Tensor:
    num_phys_blocks = kv_fp8.shape[0]
    per_token_size = head_dim + 4
    block_bytes = block_kv * per_token_size
    scale_offset = block_kv * head_dim

    fused = torch.zeros(
        num_phys_blocks, block_bytes, dtype=torch.uint8, device=kv_fp8.device
    )
    for blk in range(num_phys_blocks):
        fused[blk, :scale_offset] = kv_fp8[blk].view(torch.uint8).reshape(-1)
        fused[blk, scale_offset:] = (
            kv_scales[blk].float().contiguous().view(torch.uint8).reshape(-1)
        )
    return fused.view(num_phys_blocks, block_kv, 1, per_token_size)


def _use_torch_mqa_logits() -> bool:
    return envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.get()


@lru_cache(maxsize=1)
def resolve_num_sms() -> int:
    """SM count used to size the paged-MQA-logits schedule.

    DeepGEMM exposes this as ``get_num_sms()``, but on the torch fallback path
    DeepGEMM may not be installed at all, so read it off the device instead.
    Both consumers only use it to shape the schedule metadata buffer, so the
    raw device SM count is an acceptable stand-in.
    """
    if not _use_torch_mqa_logits():
        import deep_gemm

        return deep_gemm.get_num_sms()
    return torch.cuda.get_device_properties(
        torch.cuda.current_device()
    ).multi_processor_count


@lru_cache(maxsize=1)
def resolve_paged_mqa_logits_metadata_fn():
    if _use_torch_mqa_logits():
        from sglang.kernels.ops.attention.dsv4 import get_paged_mqa_logits_metadata

        return get_paged_mqa_logits_metadata
    import deep_gemm

    return deep_gemm.get_paged_mqa_logits_metadata


def _fp8_paged_mqa_logits_torch(
    q_fp8,
    kv_cache_fp8,
    weights,
    context_lens,
    block_table,
    schedule_metadata,
    max_seq_len,
    clean_logits=False,
    indices=None,
):
    from sglang.srt.layers.attention.dsv4.indexer import fp8_paged_mqa_logits_torch

    assert indices is None, "torch paged MQA logits does not take an index tensor"
    if context_lens.dim() == 2:
        assert context_lens.shape[1] == 1, (
            "SGLANG_FP8_PAGED_MQA_LOGITS_TORCH does not support next_n > 1 "
            f"(got {context_lens.shape[1]}); disable speculative decoding."
        )
        context_lens = context_lens[:, 0]
    batch_size = q_fp8.shape[0]
    block_size = kv_cache_fp8.shape[1]
    head_dim = q_fp8.shape[-1]
    padded_seq_len = block_table.shape[1] * block_size
    per_token_work_bytes = 2 * (head_dim + 4) + 2 * head_dim + 4
    per_row_bytes = padded_seq_len * per_token_work_bytes + max_seq_len * 4
    if (
        q_fp8.is_cuda
        and per_row_bytes > 0
        and mqa_logits_needs_budget_check(
            num_rows=batch_size, num_cols=max(max_seq_len, padded_seq_len)
        )
    ):
        device_index = q_fp8.device.index
        if device_index is None:
            device_index = torch.cuda.current_device()
        budget_bytes = mqa_logits_static_budget_bytes(device_index=device_index)
        rows_per_chunk = max(budget_bytes // per_row_bytes, 1)
    else:
        rows_per_chunk = batch_size
    if rows_per_chunk < batch_size:
        logits_chunks = []
        for start in range(0, batch_size, rows_per_chunk):
            end = min(start + rows_per_chunk, batch_size)
            logits_chunks.append(
                fp8_paged_mqa_logits_torch(
                    q_fp8[start:end],
                    kv_cache_fp8,
                    weights[start:end],
                    context_lens[start:end],
                    block_table[start:end],
                    schedule_metadata,
                    max_seq_len,
                    clean_logits=clean_logits,
                )
            )
        return torch.cat(logits_chunks, dim=0)
    return fp8_paged_mqa_logits_torch(
        q_fp8,
        kv_cache_fp8,
        weights,
        context_lens,
        block_table,
        schedule_metadata,
        max_seq_len,
        clean_logits=clean_logits,
    )


@lru_cache(maxsize=1)
def resolve_fp8_paged_mqa_logits_fn():
    if _use_torch_mqa_logits():
        return _fp8_paged_mqa_logits_torch
    import deep_gemm

    return deep_gemm.fp8_paged_mqa_logits


def _fp8_mqa_logits_torch(
    q_fp8, kv, weights, ks, ke, clean_logits=False, max_seqlen_k=0
):
    """Pure-torch prefill indexer fallback (no DeepGEMM).

    Accumulates per-head relu(q·k) weighted by gate, then applies fp8 scale.
    Iterates over heads to keep the [num_q, num_kv] intermediate small.
    """
    assert not clean_logits, "torch fp8_mqa_logits only implements clean_logits=False"
    k_fp8, k_scale = kv
    num_q, num_heads, head_dim = q_fp8.shape
    num_kv = k_fp8.shape[0]

    q = q_fp8.to(torch.bfloat16)
    k_t = k_fp8.reshape(num_kv, head_dim).to(torch.bfloat16).t()

    # Pad rows to a multiple of 4: topk_v2 needs an aligned score_stride.
    num_kv_padded = (num_kv + 3) // 4 * 4
    logits_storage = torch.zeros(
        num_q, num_kv_padded, dtype=torch.float32, device=q_fp8.device
    )
    logits = logits_storage[:, :num_kv]
    w = weights.float()
    for h in range(num_heads):
        scores = torch.mm(q[:, h], k_t).float()
        logits.addcmul_(torch.relu(scores), w[:, h : h + 1])
    logits *= k_scale.reshape(1, num_kv).float()

    positions = torch.arange(num_kv, device=logits.device).unsqueeze(0)
    valid = (positions >= ks.unsqueeze(1)) & (positions < ke.unsqueeze(1))
    return logits.masked_fill_(~valid, 0.0)


@lru_cache(maxsize=1)
def resolve_fp8_mqa_logits_fn():
    if _use_torch_mqa_logits():
        return _fp8_mqa_logits_torch
    import deep_gemm

    return deep_gemm.fp8_mqa_logits


def use_bf16_indexer_logits() -> bool:
    return envs.SGLANG_DSA_INDEXER_BF16_LOGITS.get() and is_cuda()


def fp8_mqa_logits_bf16(q_fp8, kv_fp8, weights, ks, ke):
    import deep_gemm

    schedule_meta = deep_gemm.get_mqa_logits_metadata_legacy(
        ks, ke, kv_fp8[0].shape[0], q_fp8.shape[1]
    )
    return deep_gemm.fp8_fp4_mqa_logits_legacy(
        q_fp8,
        kv_fp8,
        weights.to(torch.bfloat16),
        ks,
        ke,
        False,
        0,
        torch.bfloat16,
        schedule_meta,
    )
