# SPDX-License-Identifier: Apache-2.0
"""Kimi K3 eager PD decode with KDA heads sharded across attention-DP ranks."""

from types import SimpleNamespace

import torch

from sglang.srt.layers.communication.kda_tp import (
    all_gather_padded,
    group,
    local_values,
    width,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel


class KdaTp:
    """Share rank-major request metadata across all KDA layers of a decode step."""

    def __init__(self):
        self.subgroup = width() != get_parallel().tp_size

    def begin_forward(self, forward_batch, linear_backend, hidden_states):
        from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
        from sglang.srt.layers.dp_attention import get_dp_global_num_tokens

        self.backend = linear_backend
        if forward_batch.dp_kda_tp_state_imports is not None:
            pool = linear_backend.req_to_token_pool.mamba_pool
            pool.pd_staging.run_imports(pool, forward_batch)
        self.rows = max(local_values(get_dp_global_num_tokens()))
        if self.rows == 0:
            # Another KDA group can be active while this whole group is idle.
            return

        # An idle backend can have stale metadata or no metadata at all.
        if forward_batch.forward_mode.is_idle():
            local = hidden_states.new_empty(0, dtype=torch.int64)
        else:
            local = linear_backend.forward_metadata.mamba_cache_indices[
                : hidden_states.shape[0]
            ]
        # Ascend causal_conv1d skips -1. A shared writable slot would race on padding.
        slots = all_gather_padded(local.to(torch.int64), self.rows, -1).to(torch.int32)
        # DP padding already present in the local metadata uses slot zero.
        slots.masked_fill_(slots == 0, -1)
        self.metadata = ForwardMetadata(
            query_start_loc=torch.arange(
                slots.numel() + 1, device=slots.device, dtype=torch.int32
            ),
            mamba_cache_indices=slots,
        )
        self.batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            logical_forward_mode=ForwardMode.DECODE,
            batch_size=slots.numel(),
            spec_info=None,
            mamba_track_mask=None,
        )

    def forward(self, layer, hidden_states, positions, zero_allocator):
        if self.rows == 0:
            return hidden_states
        local_rows, hidden_size = hidden_states.shape
        x = hidden_states
        if local_rows < self.rows:
            x = torch.nn.functional.pad(x, (0, 0, 0, self.rows - local_rows))
        g = group()
        gathered = x.new_empty((g.world_size * self.rows, hidden_size))
        g.all_gather_into_tensor(gathered, x.contiguous())

        # Reuse the regular projections, Ascend recurrence and output norm.
        own = self.backend.forward_metadata
        self.backend.forward_metadata = self.metadata
        try:
            partial = layer(
                hidden_states=gathered,
                positions=positions,
                forward_batch=self.batch,
                zero_allocator=zero_allocator,
            )
        finally:
            self.backend.forward_metadata = own

        # The row-parallel o_proj leaves its output unreduced. Sum heads and
        # return the original rank's rows in exactly the order they arrived.
        out = partial.new_empty((self.rows, hidden_size))
        g.reduce_scatter_tensor(out, partial.contiguous())
        return out[:local_rows]
