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
    _fake_ops_registered = True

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
            if op is None or len(op.default._schema.returns) != 0:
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
    fwd_schema = str(fwd_op.default._schema) if fwd_op is not None else ""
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

    # XPU kernels whose C++ schema returns `-> ()` (mutating caller buffers)
    for op_name in (
        # MLA & KV cache
        "flash_mla_decode",
        "flash_mla_prefill",
        "flash_mla_sparse_decode",
        "flash_mla_sparse_prefill",
        "merge_state",
        "merge_state_v2",
        "store_cache",
        # Norms, activations, RoPE
        "rmsnorm",
        "fused_add_rmsnorm",
        "gemma_rmsnorm",
        "gemma_fused_add_rmsnorm",
        "grouped_gemma_rmsnorm",
        "fused_sigmoid_mul",
        "silu_and_mul",
        "silu_and_mul_clamp",
        "gelu_tanh_and_mul",
        "gelu_and_mul",
        "indexed_scale_shift_bf16_",
        "indexed_gate_bf16_",
        "apply_rope_pos_ids_cos_sin_cache",
        "fused_inplace_qknorm_rope",
        "fused_qk_norm_rope",
        "fused_qk_rope",
        "fused_qk_rope_with_cos_sin_cache_inplace",
        "multimodal_rotary_embedding",
        # Quantization & low-precision GEMM
        "sgl_per_token_group_quant_8bit",
        "sgl_per_token_group_quant_8bit_v2",
        "sgl_per_token_group_quant_fp4",
        "sgl_per_tensor_quant_fp8",
        "sgl_per_token_quant_fp8",
        "fp8_w8a16_mm_xe20",
        "cutlass_scaled_fp4_mm",
        # GDN / Mamba
        "gdn_attention",
        "gated_delta_rule",
        "gated_delta_rule_verify",
        "causal_conv1d_fwd",
        "causal_conv1d_update",
        # MoE routing & grouped GEMM
        "moe_align_block_size",
        "moe_sum",
        "moe_sum_reduce",
        "topk_softmax",
        "topk_sigmoid",
        "biased_topk",
        "topk_transform",
        "topk_transform_paged",
        "topk_transform_ragged",
        "prepare_moe_input",
        "prepare_moe_input_small",
        "scatter_tokens_to_experts",
        "apply_shuffle_mul_sum",
        "mxfp4_blockwise_scaled_grouped_mm",
        "moe_grouped_mm_nt_xe20",
        "moe_grouped_mm_nt_xe20_w8a16",
        "moe_grouped_mm_nt_xe20_w4a16",
        "moe_grouped_mm_nt_xe35",
        "moe_grouped_mm_nt_xe35_mxfp4_w4a16",
        # Speculative decoding & sampling
        "verify_tree_greedy",
        "build_tree_kernel_efficient",
        "reconstruct_indices_from_tree_mask",
        "tree_speculative_sampling_target_only",
        "top_k_renorm_probs",
        "top_p_renorm_probs",
        "top_k_top_p_sampling_from_probs",
        "min_p_sampling_from_probs",
        # LoRA
        "embedding_lora_a_fwd",
        "sgemm_lora_a_fwd",
        "sgemm_lora_b_fwd",
        "qkv_lora_b_fwd",
        "gate_up_lora_b_fwd",
        "chunked_sgmv_lora_shrink_fwd",
        "chunked_sgmv_lora_expand_fwd",
    ):
        register_fake(op_name, fake_inplace, require_void_return=True)

    register_fake(
        "weak_ref_tensor",
        lambda tensor: torch.empty_strided(
            tensor.shape, tensor.stride(), dtype=tensor.dtype, device=tensor.device
        ),
    )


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
