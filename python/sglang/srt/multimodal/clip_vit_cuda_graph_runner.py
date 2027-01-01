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

"""ViT CUDA Graph Runner class for the native CLIP vision encoder."""

from __future__ import annotations

from typing import Dict, Hashable, List, Union

import torch
import torch.nn as nn


class CLIPEncoderCudaGraphRunner:
    """CUDA Graph runner for the SGLang native `CLIPEncoder`.

    Captures the full encoder layer loop into a CUDA graph and replays it for
    identical shapes. Only the vision configuration is captured: the encoder is
    called with `attention_mask=None` and `causal_attention_mask=None` (full
    bidirectional attention), so the captured computation is fully static for a
    fixed (batch, sequence) shape.

    Keyed by (B, S, return_all_hidden_states). Inputs and outputs are
    [B, S, H]. Mirrors `InternViTCudaGraphRunner`.
    """

    def __init__(self, encoder: nn.Module) -> None:
        self.encoder = encoder

        # key -> graph & stable buffers
        self.graphs: Dict[Hashable, torch.cuda.CUDAGraph] = {}
        self.inp: Dict[Hashable, torch.Tensor] = {}
        self.out: Dict[Hashable, Union[torch.Tensor, List[torch.Tensor]]] = {}

    @property
    def device(self) -> torch.device:
        return next(self.encoder.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.encoder.parameters()).dtype

    def _graph_key(self, x: torch.Tensor, return_all_hidden_states: bool):
        # x: [B, S, H]
        return (x.shape[0], x.shape[1], return_all_hidden_states)

    def _capture(self, key: Hashable, return_all_hidden_states: bool) -> None:
        # Eager warmup on the stable input buffer to trigger lazy kernel
        # initialization (SDPA backend selection, cuBLAS workspaces) before
        # capture, and to allocate the output tensors the graph will reuse.
        #
        # Temporarily disable the model-side routing: when the encoder itself
        # created this runner (server path), `CLIPEncoder.forward` dispatches
        # to `run()`, which would re-enter `create_graph` and recurse.
        enable_cg = getattr(self.encoder, "enable_cg", False)
        self.encoder.enable_cg = False
        try:
            with torch.no_grad():
                self.encoder(
                    self.inp[key],
                    attention_mask=None,
                    causal_attention_mask=None,
                    return_all_hidden_states=return_all_hidden_states,
                )
            torch.cuda.synchronize()

            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = self.encoder(
                    self.inp[key],
                    attention_mask=None,
                    causal_attention_mask=None,
                    return_all_hidden_states=return_all_hidden_states,
                )
        finally:
            self.encoder.enable_cg = enable_cg
        self.graphs[key] = g
        self.out[key] = out

    def create_graph(
        self, x: torch.Tensor, return_all_hidden_states: bool
    ) -> Hashable:
        x = x.contiguous()
        key = self._graph_key(x, return_all_hidden_states)
        if key in self.graphs:
            return key

        # stable input buffer (address must not change across replays)
        self.inp[key] = torch.empty_like(x).contiguous()
        self._capture(key, return_all_hidden_states)
        return key

    def run(
        self, x: torch.Tensor, return_all_hidden_states: bool = False
    ) -> Union[torch.Tensor, List[torch.Tensor]]:
        x = x.contiguous()
        key = self._graph_key(x, return_all_hidden_states)
        if key not in self.graphs:
            self.create_graph(x, return_all_hidden_states)

        # update input content (address stable)
        self.inp[key].copy_(x)
        self.graphs[key].replay()

        out = self.out[key]
        # The next replay rewrites the captured buffers, so return copies:
        # consumers may hold results across encoder calls (multiple items in
        # one forward are encoded sequentially through the same graph).
        if return_all_hidden_states:
            return [t.clone() for t in out]
        return out.clone()
