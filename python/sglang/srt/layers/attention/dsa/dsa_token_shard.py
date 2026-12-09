# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Runtime gate and tensor plumbing for DSA token sharding.

Only the query path is sharded: after ``q_b_proj`` and the ``w_kc`` absorb a
rank swaps "my heads for every token" for "every head for my tokens", and the
swap is undone after attention, before ``w_vc``. The KV write, the DCP context
gather and the indexer stay full width.

Composes with the indexer's query sharding: the indexer derives its rows
from this plan, so both pick the same rows.
"""

from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dcp_extend_gather import (
    NPUDecodeContextParallelMetadata,
)
from sglang.srt.layers.attention.dsa.dsa_token_shard_layout import (
    DsaTokenShardPlan,
    cumulative,
    plan_dsa_token_shard,
)
from sglang.srt.layers.attention.dsa.utils import is_dsa_enable_prefill_cp
from sglang.srt.layers.layer_boundary import get_attn_tp_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_npu, print_info_once

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


def dsa_token_shard_enabled() -> bool:
    """Asked at model build AND at forward, so both agree.

    ``is_npu()``: ``deepseek_v2.py`` is shared by every backend, and a true
    answer builds an extra full-head ``RadixAttention`` only NPU ever uses.
    """
    return is_npu() and get_parallel().attn_tp_size > 1


def attach_narrow_a2a_weights(attention) -> None:
    """Replicate the two absorbed MLA projections in global head order."""
    attention.w_kc_full = attention.w_vc_full = None
    if not dsa_token_shard_enabled() or not getattr(attention, "use_dsa", False):
        return
    if any(
        w is None or w.dtype != torch.bfloat16 for w in (attention.w_kc, attention.w_vc)
    ):
        print_info_once("NPU DSA narrow exchange requires BF16 absorbed weights")
        return

    group = get_parallel().attn_tp_group
    for name in ("w_kc", "w_vc"):
        weight = getattr(attention, name)
        # Keep the loader's transposed K layout for the batched matmul.
        transposed = not weight.is_contiguous()
        send = (weight.transpose(1, 2) if transposed else weight).contiguous()
        full = send.new_empty((send.shape[0] * group.world_size, *send.shape[1:]))
        group.all_gather_into_tensor(full, send)
        setattr(attention, name + "_full", full.transpose(1, 2) if transposed else full)
    print_info_once(
        "NPU DSA: replicated the absorbed K/V projections for narrow exchange"
    )


# Distinguishes "no plan cached yet" from "cached, and it is None".
_MISSING = object()


def get_dsa_token_shard_plan(
    forward_batch: "ForwardBatch",
) -> Optional[DsaTokenShardPlan]:
    """This forward's token slice for this rank, or None. Cached on the batch.

    Extend only: decode is already fast under graph capture. Every refusal is
    logged once, because a silent refusal looks the same as the feature running.
    """
    cached = getattr(forward_batch, "npu_dsa_token_shard_plan", _MISSING)
    if cached is not _MISSING:
        return cached
    plan = _build_dsa_token_shard_plan(forward_batch)
    forward_batch.npu_dsa_token_shard_plan = plan
    return plan


def _build_dsa_token_shard_plan(forward_batch) -> Optional[DsaTokenShardPlan]:
    parallel = get_parallel()
    if parallel.attn_tp_size <= 1:
        print_info_once("DSA token-shard is off: attention TP size is 1")
        return None

    gathered_dcp_metadata = None
    if parallel.dcp_enabled:
        # A DCP extend that gathers the KV leaves the query free to shard; one
        # that gathers the query all-gathers it across the DCP group, which
        # expects every head-sharded query row, not this rank's token slice.
        metadata = forward_batch.attn_dcp_metadata
        if not (
            isinstance(metadata, NPUDecodeContextParallelMetadata)
            and metadata.extend_gather_plan is not None
        ):
            print_info_once(
                "DSA token-shard is off: DCP all-gathers the attention query"
            )
            return None
        gathered_dcp_metadata = metadata

    if forward_batch.attn_cp_metadata is not None and is_dsa_enable_prefill_cp():
        # Prefill CP already splits tokens across the CP group and hands
        # attention its own prev/next query layout, which knows nothing of
        # this slice.
        print_info_once("DSA token-shard is off: DSA prefill CP splits the tokens")
        return None

    # The same modes the indexer query shard admits.
    if forward_batch.forward_mode not in (ForwardMode.EXTEND, ForwardMode.MIXED):
        return None

    if get_attn_tp_context().input_scattered:
        # A scattered input is already sliced; slicing it again cuts twice.
        print_info_once(
            "DSA token-shard is off: the attention input is scattered across the "
            "TP group"
        )
        return None

    extend_lens = forward_batch.extend_seq_lens_cpu
    prefix_lens = forward_batch.extend_prefix_lens_cpu
    if not extend_lens or prefix_lens is None:
        print_info_once(
            "DSA token-shard is off: this extend carries no CPU length metadata"
        )
        return None

    plan = plan_dsa_token_shard(
        extend_lens,
        [p + e for p, e in zip(prefix_lens, extend_lens)],
        parallel.attn_tp_size,
        parallel.attn_tp_rank,
    )
    if gathered_dcp_metadata is not None:
        num_requests = sum(1 for n in extend_lens if n > 0)
        if num_requests > 1 and not gathered_dcp_metadata.extend_crop_free:
            # The gathered KV's lengths are cumulative, so shortening one
            # request's to its last sharded token moves the next request's
            # start. Without the crop the full lengths are only causal when
            # the top-k cannot reach past a token's own position.
            print_info_once(
                f"DSA token-shard is off for multi-request DCP extends "
                f"({num_requests} requests here) with a prefix under index_topk"
            )
            return None

    if plan.num_tokens < parallel.attn_tp_size:
        print_info_once(
            f"DSA token-shard is off for batches under {parallel.attn_tp_size} "
            f"tokens (this one has {plan.num_tokens}): the slice would be mostly "
            "padding"
        )
        return None

    # Attention-DP MAX_LEN pads a rank to the widest DP rank, past the
    # attn_tp_size alignment the plan covers. Refused here, before the indexer
    # reads the plan, so neither it nor attention ever takes a token slice.
    num_rows = forward_batch.input_ids.shape[0]
    if num_rows > plan.num_tokens_pad:
        print_info_once(
            f"DSA token-shard is off for batches padded past the plan ({num_rows} "
            f"rows for {plan.num_tokens} tokens): attention-DP MAX_LEN padding"
        )
        return None

    # Logged on engage too: an unset flag returns before every refusal, so the
    # absence of a refusal proves nothing.
    print_info_once(
        f"DSA token-shard is ON: the attention query is sharded across "
        f"{parallel.attn_tp_size} ranks at extend"
    )
    return plan


def npu_dsa_extend_query_lens(forward_batch: "ForwardBatch") -> torch.Tensor:
    """Full-row TND query ends for a plain eager extend."""
    lengths = forward_batch.extend_seq_lens
    if (
        not envs.SGLANG_NPU_DSA_CACHE_EXTEND_QUERY_LENS.get()
        or forward_batch.forward_mode is not ForwardMode.EXTEND
        or is_in_prefill_graph_scope()
    ):
        return lengths.cumsum(dim=0)

    cached = getattr(forward_batch, "npu_dsa_extend_query_lens_cache", None)
    if cached is not None and cached[0] is lengths:
        return cached[1]

    # Scheduler padding rebinds both the host list and the device tensor.
    ends = lengths.cumsum(dim=0)
    forward_batch.npu_dsa_extend_query_lens_cache = (lengths, ends)
    print_info_once("NPU DSA: caching full-row extend query lengths per forward")
    return ends


def dsa_token_shard_cumulative_query_lens(
    forward_batch: "ForwardBatch", plan: DsaTokenShardPlan, device: torch.device
) -> torch.Tensor:
    """Cumulative query lengths as an int32 device tensor, built once per
    forward rather than per layer: each build is a blocking H2D copy."""
    cached = getattr(forward_batch, "npu_dsa_token_shard_cu_query_lens", None)
    if cached is None:
        cached = torch.tensor(
            cumulative(plan.query_lens), dtype=torch.int32, device=device
        )
        forward_batch.npu_dsa_token_shard_cu_query_lens = cached
    return cached


def dsa_token_shard_key_lens(
    forward_batch: "ForwardBatch", plan: DsaTokenShardPlan, device: torch.device
) -> torch.Tensor:
    """One absolute KV length per request, the same shape as seq_lens.

    Paged SFA sparse_mode=3 right-aligns each request to this length.
    A running sum would only match when the forward has one request.
    """
    cached = getattr(forward_batch, "npu_dsa_token_shard_key_lens", None)
    if cached is None:
        cached = torch.tensor(list(plan.key_lens), dtype=torch.int32, device=device)
        forward_batch.npu_dsa_token_shard_key_lens = cached
    return cached


def dsa_token_shard_cumulative_key_lens(
    forward_batch: "ForwardBatch", plan: DsaTokenShardPlan, device: torch.device
) -> torch.Tensor:
    """Cumulative key lengths, for a KV layout whose lengths are cumulative (the
    DCP-gathered TND one). Built once per forward, as the query lengths are."""
    cached = getattr(forward_batch, "npu_dsa_token_shard_cu_key_lens", None)
    if cached is None:
        cached = torch.tensor(
            cumulative(plan.key_lens), dtype=torch.int32, device=device
        )
        forward_batch.npu_dsa_token_shard_cu_key_lens = cached
    return cached


def dsa_token_shard_slice(x: torch.Tensor, plan: DsaTokenShardPlan) -> torch.Tensor:
    """This rank's ``plan.rows`` rows, zero-padded at the tail to the row count
    the query has after the all-to-all."""
    sliced = x[plan.local_start : plan.local_end]
    missing = plan.rows - sliced.shape[0]
    if missing <= 0:
        return sliced
    return torch.cat([sliced, sliced.new_zeros((missing, *x.shape[1:]))], dim=0)


def dsa_token_shard_redistribute_heads(
    x: torch.Tensor, plan: DsaTokenShardPlan
) -> torch.Tensor:
    """``[num_tokens, h, d]`` -> ``[rows, h * tp_size, d]``, by one all-to-all.

    Heads come out in global order: chunk ``s`` comes from rank ``s``, which a
    ColumnParallelLinear gives heads ``[s*h, (s+1)*h)``.
    """
    parallel = get_parallel()
    tp = parallel.attn_tp_size
    h, d = x.shape[1], x.shape[2]
    assert x.shape[0] <= plan.num_tokens_pad, (
        f"DSA token-shard was handed {x.shape[0]} rows but planned for at most "
        f"{plan.num_tokens_pad}. The batch is padded by a wider rule than "
        "attn_tp_size; the plan must be built from the padded width."
    )
    missing = plan.num_tokens_pad - x.shape[0]
    if missing > 0:
        x = torch.cat([x, x.new_zeros((missing, h, d))], dim=0)
    # reshape, not view: q_nope_out arrives non-contiguous from
    # npu_transpose_batchmatmul.
    send = x.reshape(tp, plan.rows, h, d).contiguous()
    recv = torch.empty_like(send)
    parallel.attn_tp_group.all_to_all_single(recv, send)
    return recv.permute(1, 0, 2, 3).reshape(plan.rows, tp * h, d)


def dsa_token_shard_restore_tokens(
    x: torch.Tensor, plan: DsaTokenShardPlan, num_rows: int
) -> torch.Tensor:
    """``[rows, h * tp_size, d]`` -> ``[num_rows, h, d]``, the inverse.

    ``num_rows`` must be the width handed to the redistribute: a width that
    arrived padded must leave padded, or the next layer's KV write indexes a
    narrower tensor than its slot map. Rows past ``num_tokens`` are zeroed -- the operator never wrote
    them, and untouched device memory can be NaN.
    """
    parallel = get_parallel()
    tp = parallel.attn_tp_size
    h, d = x.shape[1] // tp, x.shape[2]
    assert x.shape[1] == h * tp, (
        f"DSA token-shard restore expects a full head set, got {x.shape[1]} for "
        f"tp_size {tp}"
    )
    assert plan.num_tokens <= num_rows <= plan.num_tokens_pad, (
        f"DSA token-shard restore asked for {num_rows} rows, outside "
        f"[{plan.num_tokens}, {plan.num_tokens_pad}]"
    )
    send = x.reshape(plan.rows, tp, h, d).permute(1, 0, 2, 3).contiguous()
    recv = torch.empty_like(send)
    parallel.attn_tp_group.all_to_all_single(recv, send)
    out = recv.reshape(plan.num_tokens_pad, h, d)[:num_rows]
    if num_rows > plan.num_tokens:
        out[plan.num_tokens :].zero_()
    return out
