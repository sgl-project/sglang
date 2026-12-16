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

"""Padding helpers shared by context-parallel strategies."""

from typing import Any

import torch

from sglang.srt.runtime_context import get_parallel


def decode_graphs_cp_aligned() -> bool:
    """Whether decode / verify / draft CUDA graph batch sizes keep the CP-size
    alignment of ``get_cuda_graph_batch_size_alignment``.

    Under CP decode attention TP (interleave prefill CP, attention TP 1, no DP
    attention) every CP rank holds every decode row and slices the attention
    weights instead, so outside a CP prefill the alignment only adds dummy rows: a
    single DSpark request on V4.1 (TP8 + prefill CP8) ran the bs=4 graph, 24 verify
    rows instead of 6. With ``dsv41_sm90_on("mix_decode")`` on the mix role the
    graphs keep logical sizes."""
    from sglang.srt.layers.cp.base import is_interleave
    from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on, dsv41_sm90_role

    parallel = get_parallel()
    return not (
        dsv41_sm90_on("mix_decode")
        and dsv41_sm90_role() == "mix"
        and parallel.enable_cp_decode_attn_tp
        and parallel.attn_cp_size > 1
        and parallel.attn_tp_size == 1
        and parallel.attn_dp_size == 1
        and is_interleave()
    )


def get_cp_padding_align_size() -> int:
    """Return the token-count alignment required by the active CP strategy."""
    from sglang.srt.layers.cp.base import is_zigzag

    attn_cp_size = get_parallel().attn_cp_size
    if is_zigzag():
        return attn_cp_size * 2
    return attn_cp_size


def _prefill_row_bucket(align_size: int, max_logical: int) -> int:
    """The alignment CP-local prefill rows are padded to.

    ``SGLANG_DSV4_PG_BUCKET`` widens the collective alignment so the CP-local
    row count takes few values: the DSV4.1 prefill CUDA graphs key on the exact
    CP-local row count, so one graph per bucket replaces one per chunk length.
    The physical rows stay the rows every rank already pads to, so the logical
    rows, the gathers, the KV writes and the MoE mask are unchanged; the eager
    path sees the same padded rows as the graph.

    Only active when the DSV4.1 SM90 ``prefill_graph`` subsystem is enabled (never
    on generic BCG), and bounded by the active ``SGLANG_DSV4_PG_ROWS`` cap.
    """
    import os

    raw_bucket = os.environ.get("SGLANG_DSV4_PG_BUCKET", "0")
    if not raw_bucket or raw_bucket == "0":
        return align_size
    try:
        from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on

        if not dsv41_sm90_on("prefill_graph"):
            return align_size
    except Exception:
        return align_size
    try:
        bucket = int(raw_bucket)
        cap = int(os.environ.get("SGLANG_DSV4_PG_BUCKET_MAX_ROWS", "1024") or 1024)
    except ValueError:
        return align_size
    if bucket <= align_size:
        return align_size
    # Keep the collective alignment a divisor of the bucket.
    bucket = -(-bucket // align_size) * align_size
    if -(-max_logical // bucket) * bucket > cap:
        return align_size
    return bucket


def pad_logical_token_to_physical(metadata: Any) -> None:
    """Align each CP rank's physical token count for CP collectives."""
    logical_tokens = list(metadata.per_rank_actual_token)
    align_size = get_cp_padding_align_size()
    align_size = _prefill_row_bucket(align_size, max(logical_tokens))
    physical_rank_len = (
        (max(logical_tokens) + align_size - 1) // align_size * align_size
    )
    metadata.per_rank_logical_token = logical_tokens
    metadata.per_rank_actual_token = [physical_rank_len] * len(logical_tokens)
    metadata.max_rank_len = [physical_rank_len] * len(logical_tokens)


def pad_local_rows(x: torch.Tensor, metadata: Any, dim: int) -> torch.Tensor:
    """Pad a local CP tensor from its logical length to its physical length."""
    if (
        metadata.per_rank_logical_token is None
        or metadata.per_rank_logical_token == metadata.per_rank_actual_token
    ):
        return x

    target_len = metadata.per_rank_actual_token[0]
    pad_size = target_len - x.shape[dim]
    assert pad_size >= 0
    if pad_size == 0:
        return x

    pad_shape = list(x.shape)
    pad_shape[dim] = pad_size
    return torch.cat([x, x.new_zeros(pad_shape)], dim=dim)


def attention_query_tokens(forward_batch, n):
    cp_metadata = getattr(forward_batch, "attn_cp_metadata", None)
    if getattr(cp_metadata, "graph_num_tokens", None) is not None:
        # Interleave BCG gathers KV in global sequence order but Q stays
        # local. Empty padded queries must not enter sparse attention.
        n = cp_metadata.per_rank_logical_token[get_parallel().attn_cp_rank]
    return n


def attention_output_tokens(forward_batch, raw):
    cp_metadata = getattr(forward_batch, "attn_cp_metadata", None)
    if cp_metadata is not None and cp_metadata.per_rank_logical_token is not None:
        # Q/output rows are CP-local; cache locations and positions
        # above remain global. Zero every invalid local row before
        # captured projections/MoE can consume an empty-attention NaN.
        raw = cp_metadata.per_rank_logical_token[get_parallel().attn_cp_rank]
    return raw
