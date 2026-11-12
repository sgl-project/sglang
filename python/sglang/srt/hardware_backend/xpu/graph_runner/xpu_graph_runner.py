# Copyright 2023-2024 SGLang Team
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
"""Run the model with xpu graph and torch.compile."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import torch

from sglang.srt.hardware_backend.xpu.xpu_scratchpad_patch import (
    patch_sgl_kernel_scratchpad_buffers,
    register_graph_scratchpad_owner,
    unregister_graph_scratchpad_owner,
)
from sglang.srt.model_executor.runner import DecodeCudaGraphRunner
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils import register_xpu_device_properties_for_dynamo

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)

_fake_ops_registered = False


def register_fake_ops():
    """Register fake/abstract implementations for XPU sgl_kernel ops so that
    torch.compile (Dynamo) can trace through them using FakeTensors for shape
    and dtype propagation, without executing the real GPU kernels.
    """
    global _fake_ops_registered
    if _fake_ops_registered:
        return
    _fake_ops_registered = True

    @torch.library.register_fake("sgl_kernel::fwd")
    def _(
        q,
        k,
        v,
        q_v,
        cu_seqlens_q,
        cu_seqlens_k,
        max_seqlen_q,
        max_seqlen_k,
        page_table,
        kv_batch_idx,
        leftpad_k,
        rotary_cos,
        rotary_sin,
        seqlens_rotary,
        q_descale,
        k_descale,
        v_descale,
        softmax_scale,
        sinks,
        is_causal,
        window_size_left,
        window_size_right,
        softcap,
        is_rotary_interleaved,
        scheduler_metadata,
        num_kv_splits,
        pack_gqa,
        sm_margin,
        out,
        softmax_lse,
    ):
        # The op writes into the caller-provided ``out`` and ``softmax_lse``
        # buffers in place and returns nothing. ``softmax_lse`` is ``None`` when
        # the caller does not request the logsumexp.
        return None

    def flash_mla_decode_fake(
        out,
        q_nope,
        q_pe,
        kv_c_and_k_pe_cache,
        seq_lens,
        page_table,
        workspace,
        sm_scale,
        num_kv_splits,
    ):
        return

    if "sgl_kernel::flash_mla_decode" in torch._C._dispatch_get_all_op_names():
        torch.library.register_fake("sgl_kernel::flash_mla_decode")(
            flash_mla_decode_fake
        )


def _apply_xpu_compile_config() -> None:
    """Apply XPU-specific torch.compile / dynamo settings.

    Applied before any XPU graph runner initializes, so that the settings are
    in place regardless of whether --enable-torch-compile is passed. The
    critical flag is suppress_errors: when the Intel IGC compiler crashes with
    SIGFPE on certain reduction kernels (ocloc -device bmg returns exit code
    245), dynamo falls back to eager for that subgraph instead of propagating
    the crash.
    """
    import torch._dynamo.config

    torch._dynamo.config.suppress_errors = True


def prepare_xpu_graph_capture() -> None:
    """Process-wide setup every XPU decode graph runner needs before capture,
    including runner subclasses that do not derive from XPUGraphRunner."""
    register_fake_ops()
    _apply_xpu_compile_config()
    register_xpu_device_properties_for_dynamo()
    patch_sgl_kernel_scratchpad_buffers()


class XPUGraphRunner(DecodeCudaGraphRunner):
    """A XPUGraphRunner runs the forward pass of a model with xpu graph and torch.compile."""

    def __init__(self, model_runner: ModelRunner):
        if get_exec().features.enable_memory_saver:
            logger.info(
                "XPUGraphRunner initialized with Torch Memory Saver enabled: "
                "weights and KV cache memory saving is supported, but XPU graph "
                "allocations themselves cannot be paused on Intel XPU."
            )
        prepare_xpu_graph_capture()
        register_graph_scratchpad_owner(self)
        super().__init__(model_runner)

        assert not self.enable_two_batch_overlap, (
            "XPUGraphRunner does not support two batch overlap (TBO) yet "
            "because TBO requires concurrent multi-stream graph capture."
        )
        assert not self.require_mlp_tp_gather, (
            "XPUGraphRunner does not support MLP TP gather yet."
        )
        assert not self.require_mlp_sync, (
            "XPUGraphRunner does not support MLP sync yet."
        )
        assert not self.require_gathered_buffer, (
            "XPUGraphRunner does not support gathered buffer yet."
        )

    def cleanup(self) -> None:
        try:
            if hasattr(super(), "cleanup"):
                super().cleanup()
        finally:
            unregister_graph_scratchpad_owner(self)
