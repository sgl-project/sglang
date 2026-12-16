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
"""Breakable NPU graph backend: one torch.npu.NPUGraph per segment,
attention (and other host-input ops) eager between segments.

The parent capture context, capture loop and replay path are used
unchanged; only the per-segment graph class is device-specific
(_device_graph_cls in breakable_cuda_graph.py). Segment graphs are
captured with bare capture_begin/capture_end — the graph.update channel
is not used because every op that consumes host-side values runs at
the eager break points, outside the captured segments.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from sglang.srt.layers.moe import get_moe_a2a_backend, get_moe_ascend_ops_config
from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
    BreakableCudaGraphBackend,
)
from sglang.srt.runtime_context import get_disagg, get_flags

if TYPE_CHECKING:
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        BaseCudaGraphRunner,
    )


class BreakableNPUGraphBackend(BreakableCudaGraphBackend):
    """NPU prefill graphs split at eager_on_graph break points."""

    def __init__(
        self,
        cuda_graph_runner: BaseCudaGraphRunner,
        *,
        enable_memory_saver: bool = False,
        debug_eager: bool = False,
    ) -> None:
        super().__init__(
            cuda_graph_runner,
            enable_memory_saver=enable_memory_saver,
            debug_eager=debug_eager,
        )
        self._afd_packets = {}
        self._camp2p = False
        self._mega = False
        if get_disagg().afd_config is not None:
            from sglang.srt.hardware_backend.npu.afd.config import AFDConfig

            cfg = AFDConfig.parse(get_disagg().afd_config)
            self._camp2p = cfg.transport == "camp2p"
            self._mega = cfg.executor == "mega"
        # torch.compile cannot contain the eager break points this backend
        # depends on (NPU decode still compiles through NPUGraphRunner).
        assert not get_flags().capture.enable_torch_compile, (
            "breakable NPU prefill graph does not support torch.compile; "
            "disable --enable-torch-compile or prefill graph"
        )
        # AllToAllV sizes its buffers from live per-expert counts read on the
        # host, which a captured segment cannot do.  Reject at construction so
        # the failure lands at startup, before any capture.
        if (
            get_moe_a2a_backend().is_ascend_ops()
            and get_moe_ascend_ops_config().prefill != "allgather"
        ):
            raise ValueError(
                "breakable NPU prefill graph requires ascend_ops prefill=allgather; "
                "alltoallv reads live expert counts from the host, which capture "
                "cannot do"
            )

    def capture_one(
        self, shape_key, forward_fn, capture_inputs=None, post_warmup_hook=None
    ):
        if not (self._camp2p or self._mega):
            return super().capture_one(
                shape_key, forward_fn, capture_inputs, post_warmup_hook
            )
        from sglang.srt.hardware_backend.npu.afd.packets import record_packets

        # On NPU the V4 prefill runner owns the graph-stable compressor,
        # indexer and attention metadata. Require an uninterrupted body.
        with record_packets() as packets:
            super().capture_one(shape_key, forward_fn, capture_inputs, post_warmup_hook)
        if self._mega:
            self._afd_packets[shape_key] = packets
            return
        graph = self._graphs[shape_key]
        if len(graph._segments) != 1 or graph._break_fns or not packets.data:
            raise RuntimeError(
                "CAMP2P requires a single captured NPU prefill segment with no eager breaks"
            )
        self._afd_packets[shape_key] = packets
        print(
            f"CAMP2P prefill captured rows={shape_key.size} segments=1 breaks=0 "
            f"variant={shape_key.attention_variant or 'requests_1'}",
            flush=True,
        )

    def replay(self, shape_key, static_forward_batch, **kwargs):
        if self._camp2p:
            self._afd_packets[shape_key].submit()
        out = super().replay(shape_key, static_forward_batch, **kwargs)
        if self._mega:
            self._afd_packets[shape_key].finish()
        return out

    def cleanup(self):
        self._afd_packets.clear()
        super().cleanup()
