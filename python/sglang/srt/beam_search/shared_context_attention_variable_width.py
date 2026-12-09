# Copyright 2026 SGLang Team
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
"""Variable-width shared-context attention: the host side, for
SGLANG_BEAM_SHARED_CONTEXT_KERNEL=variable_width or variable_width_stream_k.

A beam decode batch describes its beams in one small int32 layout (format:
kernels/ops/attention/beam_shared_context_variable_width.py), built on the host
and uploaded once per decode step. One launch per layer then serves every beam
width in the batch, so the beam decode graphs record no width at capture.
"""

from __future__ import annotations

import logging
import weakref
from typing import TYPE_CHECKING, Optional

import msgspec
import torch

from sglang.kernels.ops.attention.beam_shared_context_variable_width import (
    BEAMS_PER_TILE,
    HEADER_FIELDS,
    TILE_FIELDS,
    LayoutParts,
    pack_layout,
    shared_context_attention_variable_width,
    split_layout,
)
from sglang.kernels.ops.attention.beam_shared_context_variable_width_stream_k import (
    build_stream_k_plan,
    default_num_ctas,
    plan_len,
    shared_context_attention_variable_width_stream_k,
    work_units,
)
from sglang.srt.beam_search.shared_context_attention import (
    SharedContextKernel,
    selected_kernel,
)
from sglang.srt.utils.device import is_pin_memory_available

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.mem_cache.kv.router import KVLayerRouter
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)


class StreamKGrid(msgspec.Struct, frozen=True):
    """What a stream-K plan is built for; fixed for a server's model and GPU."""

    # Query heads of an attention layer on this tensor-parallel rank.
    q_heads: int
    num_ctas: int


class VariableWidthBeamAttentionMetadata(msgspec.Struct):
    # The layout on the device: a batch's own upload, or the buffer that every
    # beam graph captured.
    layout: torch.Tensor
    # The parts of `layout` as the kernels take them, views of it; the plan is
    # empty without stream-K.
    parts: LayoutParts


_stream_k_grids: weakref.WeakKeyDictionary[ModelRunner, StreamKGrid] = (
    weakref.WeakKeyDictionary()
)


def get_stream_k_grid(model_runner: ModelRunner) -> Optional[StreamKGrid]:
    """The stream-K kernel's grid on this server; None when the default
    variable-width kernel runs. The grid is computed once per runner."""
    if selected_kernel() is not SharedContextKernel.VARIABLE_WIDTH_STREAM_K:
        return None
    grid = _stream_k_grids.get(model_runner)
    if grid is None:
        from sglang.srt.layers.radix_attention import RadixAttention

        # The plan splits work per query head, so every layer must have the same.
        q_heads = {
            module.tp_q_head_num
            for module in model_runner.model.modules()
            if isinstance(module, RadixAttention)
        }
        if len(q_heads) != 1:
            raise ValueError(
                "SGLANG_BEAM_SHARED_CONTEXT_KERNEL=variable_width_stream_k needs one "
                f"query head count across attention layers; got {sorted(q_heads)}."
            )
        grid = StreamKGrid(q_heads=q_heads.pop(), num_ctas=default_num_ctas())
        _stream_k_grids[model_runner] = grid
    return grid


def _plan_len(stream_k_grid: Optional[StreamKGrid]) -> int:
    return 0 if stream_k_grid is None else plan_len(num_ctas=stream_k_grid.num_ctas)


def build_metadata(
    batch: ScheduleBatch, model_runner: ModelRunner
) -> Optional[VariableWidthBeamAttentionMetadata]:
    return build_variable_width_metadata(
        batch, stream_k_grid=get_stream_k_grid(model_runner)
    )


def build_variable_width_metadata(
    batch: ScheduleBatch, *, stream_k_grid: Optional[StreamKGrid]
) -> Optional[VariableWidthBeamAttentionMetadata]:
    """The layout of a beam decode batch, built on the host and uploaded. Returns
    None for a batch the kernels do not take; it then runs ordinary attention."""
    num_rows = len(batch.seq_lens)
    # Batch rows: one row per request first (a group's leader), then every group's
    # member rows.
    num_leader_rows = batch.beam_tail.num_base_rows
    leader_seq_lens = batch.seq_lens_cpu[:num_leader_rows].tolist()

    leader_rows = []
    first_member_rows = []
    member_counts = []
    prompt_lens = []
    first_beams = []
    decode_lens = []
    rows_in_groups = 0
    for entry in batch.beam_tail.entries:
        num_members = entry.end - entry.start
        prompt_len = int(entry.group.prompt_len)
        decode_len = leader_seq_lens[entry.leader_idx] - prompt_len
        # Ordinary attention takes a group without member rows or generated tokens.
        if num_members < 1 or decode_len < 1:
            return None
        beam_width = num_members + 1
        rows_in_groups += beam_width
        for first_beam in range(0, beam_width, BEAMS_PER_TILE):
            leader_rows.append(entry.leader_idx)
            first_member_rows.append(num_leader_rows + entry.start)
            member_counts.append(num_members)
            prompt_lens.append(prompt_len)
            first_beams.append(first_beam)
            decode_lens.append(decode_len)
    # A row outside every group: a regular request, or a finished group's leader.
    if rows_in_groups != num_rows:
        return None

    plan = None
    if stream_k_grid is not None:
        plan = build_stream_k_plan(
            work_units_per_tile=[
                work_units(prompt_len=prompt_len, decode_len=decode_len)
                for prompt_len, decode_len in zip(prompt_lens, decode_lens, strict=True)
            ],
            q_heads=stream_k_grid.q_heads,
            num_ctas=stream_k_grid.num_ctas,
        )
    layout = torch.from_numpy(
        pack_layout(
            num_rows=num_rows,
            leader_rows=leader_rows,
            first_member_rows=first_member_rows,
            num_members=member_counts,
            prompt_lens=prompt_lens,
            first_beams=first_beams,
            plan=plan,
        )
    )
    if is_pin_memory_available(batch.device):
        layout = layout.pin_memory()
    layout = layout.to(batch.device, non_blocking=True)
    return VariableWidthBeamAttentionMetadata(
        layout=layout, parts=split_layout(layout, plan_len=_plan_len(stream_k_grid))
    )


def forward(
    q: torch.Tensor,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
    kv_layers: KVLayerRouter,
    *,
    req_to_token: torch.Tensor,
    stream_k_grid: Optional[StreamKGrid],
) -> torch.Tensor:
    """One layer's shared-context attention for a batch with this module's
    layout; the attention backend binds req_to_token and stream_k_grid."""
    q_heads = layer.tp_q_head_num
    head_dim = layer.head_dim
    k_buffer, v_buffer = kv_layers.read(layer.layer_id).kv()
    parts = forward_batch.beam.attention_metadata.parts
    inputs = dict(
        q=q.reshape(-1, q_heads, head_dim),
        k_buffer=k_buffer,
        v_buffer=v_buffer,
        req_to_token=req_to_token,
        req_pool_indices=forward_batch.req_pool_indices,
        seq_lens=forward_batch.seq_lens,
        tile_count=parts.tile_count,
        row_count=parts.row_count,
        tiles=parts.tiles,
        softmax_scale=layer.scaling,
    )
    if stream_k_grid is None:
        output = shared_context_attention_variable_width(**inputs)
    else:
        output = shared_context_attention_variable_width_stream_k(
            **inputs, plan=parts.plan, num_ctas=stream_k_grid.num_ctas
        )
    return output.view(-1, q_heads * head_dim)


class VariableWidthSharedContextInput:
    """Graph buffer for variable-width shared-context attention.

    No width is captured: every size gets a graph and a batch pads like any
    decode batch. All sizes share one layout buffer, sized for the largest graph.
    """

    def __init__(self, *, max_rows: int, device, stream_k_grid: Optional[StreamKGrid]):
        # The most tiles: every group has two beams, the fewest, and so one tile.
        max_tiles = max_rows // 2
        layout_plan_len = _plan_len(stream_k_grid)
        # A zeroed layout attends nothing.
        layout = torch.zeros(
            HEADER_FIELDS + layout_plan_len + TILE_FIELDS * max_tiles,
            dtype=torch.int32,
            device=device,
        )
        self._graph_metadata = VariableWidthBeamAttentionMetadata(
            layout=layout, parts=split_layout(layout, plan_len=layout_plan_len)
        )

    @classmethod
    def create(
        cls, model_runner: ModelRunner, *, max_rows: int
    ) -> Optional[VariableWidthSharedContextInput]:
        if model_runner.lora_manager is not None:
            logger.warning(
                "SGLANG_ENABLE_BEAM_DECODE_GRAPH is set, but shared-context beam "
                "batches get no decode graph (LoRA is enabled); they run eagerly."
            )
            return None
        return cls(
            max_rows=max_rows,
            device=model_runner.device,
            stream_k_grid=get_stream_k_grid(model_runner),
        )

    def can_capture(self, graph_size: int) -> bool:
        return True

    def prepare_capture_inputs(
        self, graph_size: int
    ) -> VariableWidthBeamAttentionMetadata:
        return self._graph_metadata

    def can_replay(
        self, metadata: Optional[VariableWidthBeamAttentionMetadata], *, graph_size: int
    ) -> bool:
        # Any layout fits: the buffer holds the largest graph's.
        return metadata is not None

    def load_replay_inputs(self, metadata: VariableWidthBeamAttentionMetadata) -> None:
        # Entries past the batch's layout keep an earlier batch's values; the
        # kernels read only the tiles that the layout's header counts.
        batch_layout = metadata.layout
        self._graph_metadata.layout[: len(batch_layout)].copy_(batch_layout)
