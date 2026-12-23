# Copyright 2023-2025 SGLang Team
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

"""ViT CUDA Graph Runner class."""

from __future__ import annotations

import inspect
import logging
from contextlib import nullcontext
from typing import Dict, Hashable, List, Optional, Tuple

import torch
import torch.nn as nn

from sglang.srt.layers.attention.vision import VisionAttention
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)

# Bound graph memory for Qwen3-VL's dynamic TP image groups. Each captured
# layout retains a private graph pool as well as its input and output buffers.
_TP_GRAPH_CAPACITY = 8
_TP_GRAPH_MAX_PATCHES = 8192
_TP_GRAPH_PENDING_CAPACITY = 4 * _TP_GRAPH_CAPACITY


class ViTCudaGraphRunner:
    """Generic ViT CUDA Graph Runner.

    This runner captures the "blocks + merger + deepstack merger (optional)" part
    of a vision transformer into a CUDA graph and replays it for identical shapes.

    Optional for Qwen2.5 windowed attention:
      - vit.fullatt_block_indexes: Sequence[int]
      - run() provides both cu_seqlens and cu_window_seqlens

    Optional for Qwen3 deepstack:
      - vit.deepstack_vision_indexes: Sequence[int]
      - vit.deepstack_merger_list: nn.ModuleList (same length as deepstack_vision_indexes)
    """

    def __init__(
        self,
        vit: nn.Module,
    ) -> None:
        self.vit = vit

        # graph_key -> buffers / graphs
        self.block_input: Dict[Hashable, torch.Tensor] = {}
        self.block_ws: Dict[Hashable, torch.Tensor] = {}
        self.block_graphs: Dict[Hashable, torch.cuda.CUDAGraph] = {}
        self.block_output: Dict[Hashable, torch.Tensor] = {}
        self._pending_tp_layouts: Dict[Hashable, None] = {}

        # captured seqlens buffers (addresses must be stable for cuda-graph replay)
        self.cu_full_len: Dict[Hashable, torch.Tensor] = {}
        self.cu_window_len: Dict[Hashable, torch.Tensor] = {}
        self.cu_full_len_kk: Dict[Hashable, torch.Tensor] = {}
        self.cu_window_len_kk: Dict[Hashable, torch.Tensor] = {}

        # Current rotary workspace plus older allocations retained by graphs
        # captured before the workspace grew.
        self.sin_cos_ws: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._retired_sin_cos_ws: List[Tuple[torch.Tensor, torch.Tensor]] = []
        self._sin_cos_ws_by_graph: Dict[
            Hashable, Tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self.max_position_embeddings = getattr(vit, "max_position_embeddings", None)

        # Qwen2.5-VL specific viarable.
        self._fullatt_block_indexes = set(getattr(vit, "fullatt_block_indexes", ()))

        # Qwen3-VL specific variables.
        self._deepstack_visual_indexes = list(
            getattr(vit, "deepstack_visual_indexes", []) or []
        )
        self._deepstack_merger_list = getattr(vit, "deepstack_merger_list", None)

        first_blk = vit.blocks[0]
        self._blk_accepts_output_ws = (
            "output_ws" in inspect.signature(first_blk.forward).parameters
        )

        self._attn: Optional[VisionAttention] = getattr(first_blk, "attn", None)
        self._attn_backend: Optional[str] = getattr(
            self._attn, "qkv_backend_name", None
        )

    def admit_tp_layout(self, num_patches: int, attention_layout_key: Hashable) -> bool:
        """Capture repeated layouts after all TP ranks form the same packed batch."""
        key = (num_patches, attention_layout_key)
        if key in self.block_graphs:
            return True
        if (
            num_patches > _TP_GRAPH_MAX_PATCHES
            or len(self.block_graphs) >= _TP_GRAPH_CAPACITY
            or self._attn_backend not in ("triton_attn", "fa3", "fa4")
        ):
            return False
        pending = self._pending_tp_layouts
        if key in pending:
            del pending[key]
            logger.info("Capturing TP ViT CUDA graph for %d patches", num_patches)
            return True
        if len(pending) >= _TP_GRAPH_PENDING_CAPACITY:
            del pending[next(iter(pending))]
        pending[key] = None
        return False

    @property
    def device(self) -> torch.device:
        return self.vit.device

    @property
    def dtype(self) -> torch.dtype:
        return self.vit.dtype

    def _get_sin_cos_ws(
        self, graph_key: Hashable, seq_len: int, head_dim: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the stable rotary buffers captured by one graph."""
        graph_ws = self._sin_cos_ws_by_graph.get(graph_key)
        if graph_ws is not None:
            return graph_ws

        needs_new_workspace = self.sin_cos_ws is None or (
            self.sin_cos_ws[0].size(0) < seq_len
            or self.sin_cos_ws[0].size(1) < head_dim
        )
        if needs_new_workspace:
            previous = self.sin_cos_ws
            previous_seq_len = previous[0].size(0) if previous is not None else 0
            previous_head_dim = previous[0].size(1) if previous is not None else 0
            max_shape = max(
                self.max_position_embeddings or 0,
                previous_seq_len * 2,
                seq_len,
            )
            max_head_dim = max(previous_head_dim, head_dim)
            cos_ws = torch.empty(
                max_shape, max_head_dim, dtype=self.dtype, device=self.device
            )
            sin_ws = torch.empty(
                max_shape, max_head_dim, dtype=self.dtype, device=self.device
            )
            if previous is not None:
                # CUDA graphs retain captured addresses, so an older allocation
                # cannot be freed when a larger request grows the workspace.
                self._retired_sin_cos_ws.append(previous)
            self.sin_cos_ws = (cos_ws, sin_ws)

        graph_ws = (
            self.sin_cos_ws[0][:seq_len, :head_dim],
            self.sin_cos_ws[1][:seq_len, :head_dim],
        )
        self._sin_cos_ws_by_graph[graph_key] = graph_ws
        return graph_ws

    @staticmethod
    def _sequence_layout_key(cu_seqlens: Optional[torch.Tensor]) -> Optional[tuple]:
        if cu_seqlens is None:
            return None
        return tuple(int(value) for value in cu_seqlens.tolist())

    def _get_graph_key(
        self,
        x_3d: torch.Tensor,
        cu_seqlens: torch.Tensor,
        cu_window_seqlens: Optional[torch.Tensor],
        attention_layout_key: Optional[Hashable] = None,
    ) -> Hashable:
        """Include attention boundaries so equal-length batches stay distinct."""
        if attention_layout_key is None:
            attention_layout_key = (
                self._sequence_layout_key(cu_seqlens),
                self._sequence_layout_key(cu_window_seqlens),
            )
        return (x_3d.shape[0], attention_layout_key)

    def _capture_context(self):
        # A DP-sharded encoder intentionally lets each rank capture only the
        # images it owns (and some ranks can own none). Entering the TP
        # communication capture in that case requires every TP peer to enter
        # the same collective capture sequence, which deadlocks on an uneven
        # image assignment. The encoder's output all-gather is outside this
        # graph, and all layers are local in DP mode, so capture locally.
        if getattr(self.vit, "use_data_parallel", False):
            return nullcontext()
        ca_comm = get_parallel().tp_group.ca_comm
        return ca_comm.capture() if ca_comm is not None else nullcontext()

    def _create_graph(
        self,
        graph_key: int,
        position_embeddings: Optional[
            Tuple[torch.Tensor, torch.Tensor]
        ] = None,  # (cos, sin), [S, D]
        rotary_pos_emb_cos: Optional[torch.Tensor] = None,
        rotary_pos_emb_sin: Optional[torch.Tensor] = None,
    ):

        graph = torch.cuda.CUDAGraph()
        vit = self.vit

        # Qwen2.5-VL
        if self._fullatt_block_indexes:
            cu_window = self.cu_window_len[graph_key]
            cu_window_kk = self.cu_window_len_kk[graph_key]
            max_window_len = int(cu_window_kk.max().item())

        cu_full = self.cu_full_len[graph_key]
        cu_full_kk = self.cu_full_len_kk[graph_key]
        max_full_len = int(cu_full_kk.max().item())

        backend = self._attn_backend

        if self._fullatt_block_indexes and 0 not in vit.fullatt_block_indexes:
            warmup_cu_ws = [cu_window, cu_window_kk, max_window_len]
        else:
            warmup_cu_ws = [cu_full, cu_full_kk, max_full_len]
        warmup_layouts = [warmup_cu_ws]
        if backend in ("fa2", "fa3", "fa4"):
            warmup_layouts = [[warmup_cu_ws[0], warmup_cu_ws[2]]]
        if backend == "fa4" and self._fullatt_block_indexes:
            # FA4 JIT-compiles each kernel variant on first use, which must not
            # happen inside the capture: warm up the windowed and the full layout.
            warmup_layouts = [[cu_window, max_window_len], [cu_full, max_full_len]]

        warmup_kwargs = dict(output_ws=self.block_ws[graph_key])
        if position_embeddings is not None:
            warmup_kwargs["position_embeddings"] = position_embeddings
        elif rotary_pos_emb_cos is not None and rotary_pos_emb_sin is not None:
            warmup_kwargs["rotary_pos_emb_cos"] = rotary_pos_emb_cos
            warmup_kwargs["rotary_pos_emb_sin"] = rotary_pos_emb_sin
        with torch.no_grad():
            for layout in warmup_layouts:
                vit.blocks[0](
                    self.block_input[graph_key], cu_seqlens=layout, **warmup_kwargs
                )
        torch.cuda.synchronize()

        with self._capture_context(), torch.cuda.graph(graph):
            y = None
            deepstack_outs: List[torch.Tensor] = []
            deepstack_capture_idx = 0

            for layer_num, blk in enumerate(vit.blocks):
                if self._fullatt_block_indexes:
                    if layer_num in vit.fullatt_block_indexes:
                        cu_seqlens_now = cu_full
                        cu_seqlens_kk_now = cu_full_kk
                        max_len = max_full_len
                    else:
                        cu_seqlens_now = cu_window
                        cu_seqlens_kk_now = cu_window_kk
                        max_len = max_window_len
                else:
                    cu_seqlens_now = cu_full
                    cu_seqlens_kk_now = cu_full_kk
                    max_len = max_full_len

                if backend == "triton_attn":
                    cu_seq_len_ws = [cu_seqlens_now, cu_seqlens_kk_now, max_len]
                elif backend in ("fa2", "fa3", "fa4"):
                    cu_seq_len_ws = [cu_seqlens_now, max_len]
                else:
                    raise RuntimeError(
                        f"ViT CUDA graph does not support attention backend: {backend}"
                    )

                if position_embeddings is not None:
                    if layer_num == 0:
                        y = blk(
                            self.block_input[graph_key],
                            cu_seqlens=cu_seq_len_ws,
                            position_embeddings=position_embeddings,
                            output_ws=self.block_ws[graph_key],
                        )
                    else:
                        y = blk(
                            y,
                            cu_seqlens=cu_seq_len_ws,
                            position_embeddings=position_embeddings,
                            output_ws=self.block_ws[graph_key],
                        )
                elif rotary_pos_emb_cos is not None and rotary_pos_emb_sin is not None:
                    if layer_num == 0:
                        y = blk(
                            self.block_input[graph_key],
                            cu_seqlens=cu_seq_len_ws,
                            rotary_pos_emb_cos=rotary_pos_emb_cos,
                            rotary_pos_emb_sin=rotary_pos_emb_sin,
                            output_ws=self.block_ws[graph_key],
                        )
                    else:
                        y = blk(
                            y,
                            cu_seqlens=cu_seq_len_ws,
                            rotary_pos_emb_cos=rotary_pos_emb_cos,
                            rotary_pos_emb_sin=rotary_pos_emb_sin,
                            output_ws=self.block_ws[graph_key],
                        )

                # Optional deepstack support (Qwen3-VL)
                if (
                    self._deepstack_visual_indexes
                    and layer_num in self._deepstack_visual_indexes
                ):
                    if self._deepstack_merger_list is None:
                        raise RuntimeError(
                            "deepstack_visual_indexes exists but deepstack_merger_list is missing."
                        )
                    deepstack_out = self._deepstack_merger_list[deepstack_capture_idx](
                        y
                    )
                    deepstack_outs.append(deepstack_out)
                    deepstack_capture_idx += 1

            main_out = vit.merger(y)

            if deepstack_outs:
                self.block_output[graph_key] = torch.cat(
                    [main_out] + deepstack_outs, dim=1
                )
            else:
                self.block_output[graph_key] = main_out

        self.block_graphs[graph_key] = graph

    def create_graph(
        self,
        x_3d: torch.Tensor,  # [S, 1, H]
        cu_seqlens: torch.Tensor,
        cu_window_seqlens: Optional[torch.Tensor],
        position_embeddings: Optional[
            Tuple[torch.Tensor, torch.Tensor]
        ],  # (cos, sin), [S, D]
        rotary_pos_emb_cos: Optional[torch.Tensor] = None,
        rotary_pos_emb_sin: Optional[torch.Tensor] = None,
        attention_layout_key: Optional[Hashable] = None,
    ) -> Hashable:
        vit = self.vit
        graph_key = self._get_graph_key(
            x_3d,
            cu_seqlens,
            cu_window_seqlens,
            attention_layout_key,
        )
        seq_len = x_3d.shape[0]

        if graph_key in self.block_graphs:
            return graph_key

        # pre-allocate workspace
        attn_module: VisionAttention = vit.blocks[0].attn
        num_heads = attn_module.num_attention_heads_per_partition
        attn_head_dim = attn_module.head_size

        if graph_key not in self.block_output:
            self.block_output[graph_key] = torch.empty_like(
                x_3d, device=self.device
            ).contiguous()
            self.block_input[graph_key] = torch.empty_like(
                x_3d, device=self.device
            ).contiguous()
            self.block_ws[graph_key] = torch.empty(
                seq_len,
                num_heads,
                attn_head_dim,
                device=self.device,
                dtype=self.dtype,
            )

        # Qwen2.5-VL
        if self._fullatt_block_indexes:
            if graph_key not in self.cu_window_len:
                self.cu_window_len[graph_key] = cu_window_seqlens
                self.cu_full_len[graph_key] = cu_seqlens
                self.cu_window_len_kk[graph_key] = (
                    cu_window_seqlens[1:] - cu_window_seqlens[:-1]
                )
                self.cu_full_len_kk[graph_key] = cu_seqlens[1:] - cu_seqlens[:-1]
        else:
            if graph_key not in self.cu_full_len:
                self.cu_full_len[graph_key] = cu_seqlens
                self.cu_full_len_kk[graph_key] = cu_seqlens[1:] - cu_seqlens[:-1]

        self.block_input[graph_key].copy_(x_3d)

        if position_embeddings is not None:
            head_dim = position_embeddings[0].shape[1]
            used_cos_ws, used_sin_ws = self._get_sin_cos_ws(
                graph_key, seq_len, head_dim
            )
            used_cos_ws.copy_(position_embeddings[0])
            used_sin_ws.copy_(position_embeddings[1])
            persist_position_embeddings = (used_cos_ws, used_sin_ws)
            self._create_graph(
                graph_key=graph_key, position_embeddings=persist_position_embeddings
            )
        elif rotary_pos_emb_cos is not None and rotary_pos_emb_sin is not None:
            head_dim = rotary_pos_emb_cos.shape[1]
            used_cos_ws, used_sin_ws = self._get_sin_cos_ws(
                graph_key, seq_len, head_dim
            )
            used_cos_ws.copy_(rotary_pos_emb_cos)
            used_sin_ws.copy_(rotary_pos_emb_sin)
            self._create_graph(
                graph_key=graph_key,
                position_embeddings=None,
                rotary_pos_emb_cos=used_cos_ws,
                rotary_pos_emb_sin=used_sin_ws,
            )

        return graph_key

    def replay(
        self,
        graph_key: Hashable,
        x_3d: torch.Tensor,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        rotary_pos_emb_cos: Optional[torch.Tensor] = None,
        rotary_pos_emb_sin: Optional[torch.Tensor] = None,
        output_indices: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        seq_len = x_3d.shape[0]
        if position_embeddings is not None:
            head_dim = position_embeddings[0].shape[1]
            used_cos_ws, used_sin_ws = self._get_sin_cos_ws(
                graph_key, seq_len, head_dim
            )
            used_cos_ws.copy_(position_embeddings[0])
            used_sin_ws.copy_(position_embeddings[1])
        elif rotary_pos_emb_cos is not None and rotary_pos_emb_sin is not None:
            head_dim = rotary_pos_emb_cos.shape[1]
            used_cos_ws, used_sin_ws = self._get_sin_cos_ws(
                graph_key, seq_len, head_dim
            )
            used_cos_ws.copy_(rotary_pos_emb_cos)
            used_sin_ws.copy_(rotary_pos_emb_sin)

        # copy input
        self.block_input[graph_key].copy_(x_3d)

        # replay
        self.block_graphs[graph_key].replay()

        out = self.block_output[graph_key]

        # Optional output reordering (Qwen2.5-VL window permutation inverse)
        if output_indices is not None:
            return out.index_select(0, output_indices)
        # The next replay of this graph rewrites the buffer, and a forward holds
        # results across encoder calls: other requests, other modalities, the cache.
        return out.clone()

    def run(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        cu_window_seqlens: Optional[torch.Tensor],
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]],
        rotary_pos_emb_cos: Optional[torch.Tensor] = None,
        rotary_pos_emb_sin: Optional[torch.Tensor] = None,
        output_indices: Optional[torch.Tensor] = None,
        attention_layout_key: Optional[Hashable] = None,
    ) -> torch.Tensor:
        # x: [seq_len, hidden] -> [S, B=1, H]
        x_3d = x.unsqueeze(1)
        graph_key = self._get_graph_key(
            x_3d,
            cu_seqlens,
            cu_window_seqlens,
            attention_layout_key,
        )

        if graph_key not in self.block_graphs:
            self.create_graph(
                x_3d=x_3d,
                position_embeddings=position_embeddings,
                cu_seqlens=cu_seqlens,
                cu_window_seqlens=cu_window_seqlens,
                rotary_pos_emb_cos=rotary_pos_emb_cos,
                rotary_pos_emb_sin=rotary_pos_emb_sin,
                attention_layout_key=attention_layout_key,
            )

        return self.replay(
            graph_key=graph_key,
            x_3d=x_3d,
            position_embeddings=position_embeddings,
            rotary_pos_emb_cos=rotary_pos_emb_cos,
            rotary_pos_emb_sin=rotary_pos_emb_sin,
            output_indices=output_indices,
        )
