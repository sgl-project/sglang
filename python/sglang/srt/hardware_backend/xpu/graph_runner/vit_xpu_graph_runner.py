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

"""ViT XPU Graph Runner class."""

from __future__ import annotations

from typing import Any, Dict, Hashable, List, Optional, Tuple

import torch

from sglang.srt.multimodal.vit_cuda_graph_runner import ViTCudaGraphRunner


class ViTXpuGraphRunner(ViTCudaGraphRunner):
    """Generic ViT XPU Graph Runner.

    This runner captures the "blocks + merger + deepstack merger (optional)" part
    of a vision transformer into an XPU graph and replays it for identical shapes.
    """

    _graph_memory_pools: Dict[int, Any] = {}
    _capture_streams: Dict[int, torch.xpu.Stream] = {}

    @classmethod
    def _get_graph_memory_pool(cls, device_idx: int, force_new: bool = False):
        if force_new or device_idx not in cls._graph_memory_pools:
            with torch.xpu.device(device_idx):
                cls._graph_memory_pools[device_idx] = torch.xpu.graph_pool_handle()
        return cls._graph_memory_pools[device_idx]

    @classmethod
    def _get_capture_stream(cls, device_idx: int) -> torch.xpu.Stream:
        if device_idx not in cls._capture_streams:
            cls._capture_streams[device_idx] = torch.xpu.Stream(device=device_idx)
        return cls._capture_streams[device_idx]

    def _create_graph(
        self,
        graph_key: Hashable,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        rotary_pos_emb_cos: Optional[torch.Tensor] = None,
        rotary_pos_emb_sin: Optional[torch.Tensor] = None,
    ):
        device_idx = (
            torch.xpu.current_device()
            if hasattr(torch, "xpu") and hasattr(torch.xpu, "current_device")
            else 0
        )
        graph_memory_pool = self._get_graph_memory_pool(device_idx)
        capture_stream = self._get_capture_stream(device_idx)

        graph = torch.xpu.XPUGraph()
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

        # Warm up both windowed and full layouts when present so SYCL / Triton
        # kernel variants and oneDNN primitives initialize outside graph capture.
        if backend == "xpu_attn":
            if self._fullatt_block_indexes:
                warmup_layouts = [
                    [cu_window, max_window_len],
                    [cu_full, max_full_len],
                ]
            else:
                warmup_layouts = [[cu_full, max_full_len]]
        elif backend == "triton_attn":
            if self._fullatt_block_indexes:
                warmup_layouts = [
                    [cu_window, cu_window_kk, max_window_len],
                    [cu_full, cu_full_kk, max_full_len],
                ]
            else:
                warmup_layouts = [[cu_full, cu_full_kk, max_full_len]]
        else:
            raise RuntimeError(
                f"ViT XPU graph does not support attention backend: {backend}"
            )

        blk_kwargs: Dict[str, Any] = {"output_ws": self.block_ws[graph_key]}
        if position_embeddings is not None:
            blk_kwargs["position_embeddings"] = position_embeddings
        elif rotary_pos_emb_cos is not None and rotary_pos_emb_sin is not None:
            blk_kwargs["rotary_pos_emb_cos"] = rotary_pos_emb_cos
            blk_kwargs["rotary_pos_emb_sin"] = rotary_pos_emb_sin

        caller_stream = (
            torch.xpu.current_stream(device_idx)
            if hasattr(torch, "xpu") and hasattr(torch.xpu, "current_stream")
            else None
        )
        if (
            caller_stream is not None
            and capture_stream is not None
            and capture_stream != caller_stream
            and hasattr(capture_stream, "wait_stream")
        ):
            capture_stream.wait_stream(caller_stream)

        with torch.xpu.stream(capture_stream), torch.no_grad():
            warmup_input = self.block_input[graph_key].clone()
            warmup_y = None
            for layout in warmup_layouts:
                warmup_y = vit.blocks[0](warmup_input, cu_seqlens=layout, **blk_kwargs)
            if (
                self._deepstack_visual_indexes
                and self._deepstack_merger_list is not None
            ):
                for deepstack_merger in self._deepstack_merger_list:
                    _ = deepstack_merger(warmup_y)
            _ = vit.merger(warmup_y)
        del warmup_input, warmup_y
        if hasattr(capture_stream, "synchronize"):
            capture_stream.synchronize()

        def _do_capture(active_pool, active_graph):
            with (
                self._capture_context(),
                torch.no_grad(),
                torch.xpu.graph(
                    xpu_graph=active_graph,
                    pool=active_pool,
                    stream=capture_stream,
                ),
            ):
                y = None
                deepstack_outs: List[torch.Tensor] = []
                deepstack_capture_idx = 0

                for layer_num, blk in enumerate(vit.blocks):
                    if self._fullatt_block_indexes:
                        if layer_num in self._fullatt_block_indexes:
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

                    if backend == "xpu_attn":
                        cu_seq_len_ws = [cu_seqlens_now, max_len]
                    elif backend == "triton_attn":
                        cu_seq_len_ws = [cu_seqlens_now, cu_seqlens_kk_now, max_len]

                    blk_in = self.block_input[graph_key] if layer_num == 0 else y
                    y = blk(
                        blk_in,
                        cu_seqlens=cu_seq_len_ws,
                        **blk_kwargs,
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
                        deepstack_out = self._deepstack_merger_list[
                            deepstack_capture_idx
                        ](y)
                        deepstack_outs.append(deepstack_out)
                        deepstack_capture_idx += 1

                main_out = vit.merger(y)

                if deepstack_outs:
                    self.block_output[graph_key] = torch.cat(
                        [main_out] + deepstack_outs, dim=1
                    )
                else:
                    self.block_output[graph_key] = main_out

        try:
            _do_capture(graph_memory_pool, graph)
        except RuntimeError as e:
            if "use_count > 0" in str(e):
                graph = torch.xpu.XPUGraph()
                graph_memory_pool = self._get_graph_memory_pool(
                    device_idx, force_new=True
                )
                _do_capture(graph_memory_pool, graph)
            else:
                raise

        self.block_graphs[graph_key] = graph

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
            out = out.index_select(0, output_indices)

        # Cache entries and split views outlive this invocation. Graph replay
        # (including another graph using the shared pool) may overwrite out.
        return out.clone() if output_indices is None else out
