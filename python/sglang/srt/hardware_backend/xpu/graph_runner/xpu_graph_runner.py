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
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.hardware_backend.xpu.xpu_scratchpad_patch import (
    patch_sgl_kernel_scratchpad_buffers,
    register_graph_scratchpad_owner,
    unregister_graph_scratchpad_owner,
)
from sglang.srt.model_executor.runner import DecodeCudaGraphRunner
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils import is_xpu, register_xpu_device_properties_for_dynamo

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner

__all__ = ["XPUGraphRunner", "init_xpu_graph_runtime", "register_fake_ops"]

logger = logging.getLogger(__name__)

_fake_ops_registered = False


def register_fake_ops() -> None:
    """Register fake/abstract implementations for XPU ``sgl_kernel`` ops so that
    ``torch.compile`` (Dynamo) can trace through them using FakeTensors for
    shape and dtype propagation, without executing real GPU kernels.
    """
    global _fake_ops_registered
    if _fake_ops_registered:
        return

    try:
        import sgl_kernel  # noqa: F401
    except ImportError:
        pass

    all_op_names = set(torch._C._dispatch_get_all_op_names())

    def register_fake(
        op_name: str, fake_impl, *, require_void_return: bool = False
    ) -> None:
        qual_name = f"sgl_kernel::{op_name}"
        op = getattr(getattr(torch.ops, "sgl_kernel", None), op_name, None)
        if qual_name not in all_op_names and op is None:
            return
        if require_void_return:
            default_op = getattr(op, "default", None)
            if (
                default_op is None
                or not hasattr(default_op, "_schema")
                or len(default_op._schema.returns) != 0
            ):
                return
        if torch._C._dispatch_has_kernel_for_dispatch_key(qual_name, "Meta"):
            return
        try:
            torch.library.register_fake(qual_name)(fake_impl)
        except (RuntimeError, AttributeError, ValueError):
            logger.debug("XPU graph fake is unavailable for %s", op_name)

    def fake_inplace(*args, **kwargs):
        return None

    # Support both sgl_kernel::fwd schemas across sgl-kernel-xpu versions:
    # - tuple-return schema: (..., out, return_softmax_lse, ...) -> (Tensor(a!), Tensor?)
    # - void-return schema:  (..., out, softmax_lse) -> ()
    fwd_op = getattr(getattr(torch.ops, "sgl_kernel", None), "fwd", None)
    fwd_default = getattr(fwd_op, "default", None)
    fwd_schema = (
        str(getattr(fwd_default, "_schema", "")) if fwd_default is not None else ""
    )
    if "-> (Tensor" in fwd_schema:

        def fake_fwd(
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
            return_softmax_lse,
            *args,
            **kwargs,
        ):
            if out is None:
                v_dim = v.shape[-1] if v is not None and v.ndim >= 3 else q.shape[-1]
                out_tensor = q.new_empty((*q.shape[:-1], v_dim))
            else:
                out_tensor = out
            if return_softmax_lse:
                lse_shape = (
                    (q.shape[0], q.shape[2], q.shape[1])
                    if q.ndim == 4
                    else (q.shape[-2], q.shape[0])
                )
                lse = q.new_empty(lse_shape, dtype=torch.float32)
            else:
                lse = None
            return out_tensor, lse

        register_fake("fwd", fake_fwd)
    else:
        register_fake("fwd", fake_inplace, require_void_return=True)

    # Automatically discover and register fake_inplace for all void-return sgl_kernel ops
    sgl_op_names = {
        qual_name.split("::", 1)[1].split(".", 1)[0]
        for qual_name in all_op_names
        if qual_name.startswith("sgl_kernel::")
    } - {"fwd", "weak_ref_tensor"}
    for base_name in sorted(sgl_op_names):
        register_fake(base_name, fake_inplace, require_void_return=True)

    register_fake(
        "weak_ref_tensor",
        lambda tensor: torch.empty_strided(
            tensor.shape, tensor.stride(), dtype=tensor.dtype, device=tensor.device
        ),
    )
    if any(n.startswith("sgl_kernel::") for n in all_op_names):
        _fake_ops_registered = True


def init_xpu_graph_runtime(owner: Optional[object] = None) -> None:
    """Idempotently initialize XPU Dynamo/FakeTensor hooks and scratchpads.

    Shared across ``XPUGraphRunner``, ``FullXPUGraphBackend``, and
    ``BreakableXPUGraphBackend`` so prefill-first or prefill-only graph capture
    gets the same runtime setup as decode graph capture without mutating global
    Dynamo state on non-XPU devices.
    """
    if is_xpu():
        register_fake_ops()
        XPUGraphRunner._apply_xpu_compile_config()
        register_xpu_device_properties_for_dynamo()
    patch_sgl_kernel_scratchpad_buffers()
    if owner is not None:
        register_graph_scratchpad_owner(owner)


class XPUGraphRunner(DecodeCudaGraphRunner):
    """A XPUGraphRunner runs the forward pass of a model with xpu graph and torch.compile."""

    @staticmethod
    def _apply_xpu_compile_config() -> None:
        """Apply XPU-specific torch.compile / dynamo settings.

        Gated on ``is_xpu()`` so CPU-only tests never mutate ``torch._dynamo``.
        When the Intel IGC compiler exits with code 245 on certain reduction
        kernels, ``suppress_errors = True`` lets Dynamo fall back to eager for
        that subgraph instead of aborting startup.
        """
        if not is_xpu():
            return
        import torch._dynamo.config

        torch._dynamo.config.suppress_errors = True

    def __init__(self, model_runner: ModelRunner):
        if get_exec().features.enable_memory_saver:
            logger.info(
                "XPUGraphRunner initialized with Torch Memory Saver enabled: "
                "weights and KV cache memory saving is supported, but XPU graph "
                "allocations themselves cannot be paused on Intel XPU."
            )
        init_xpu_graph_runtime(self)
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
