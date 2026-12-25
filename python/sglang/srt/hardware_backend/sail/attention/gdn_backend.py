"""SAIL GDN attention backend: PLA behind the GDN kernel slots.

The community ``GDNAttnBackend`` keeps its Triton / CuTe DSL / FlashInfer
implementations; this module only rebinds the Triton slots to the PLA-backed
kernel, which itself falls back to the community kernel for everything the
operator does not cover.
"""

from __future__ import annotations

from typing import Optional

import torch

from sglang.srt.hardware_backend.sail.attention.gdn_triton import SailTritonGDNKernel
from sglang.srt.hardware_backend.sail.kernels.gdn import PLAGDNPrefillMetadata
from sglang.srt.hardware_backend.sail.kernels.gdn_replayssm import (
    SailGDNReplaySSMDispatcher,
)
from sglang.srt.layers.attention.linear.gdn_backend import (
    GDNAttnBackend,
    GDNKernelDispatcher,
)
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend


class SailGDNKernelDispatcher(GDNKernelDispatcher):
    """GDN kernel dispatcher whose Triton slots run on PLA."""

    def __init__(
        self,
        decode_backend: LinearAttnKernelBackend,
        prefill_backend: LinearAttnKernelBackend,
        verify_backend: Optional[LinearAttnKernelBackend] = None,
        round_beta_to_input_dtype: bool = False,
        ssm_state_dtype: Optional[torch.dtype] = None,
    ):
        super().__init__(
            decode_backend,
            prefill_backend,
            verify_backend,
            round_beta_to_input_dtype=round_beta_to_input_dtype,
            ssm_state_dtype=ssm_state_dtype,
        )
        sail_triton = SailTritonGDNKernel(
            round_beta_to_input_dtype=round_beta_to_input_dtype
        )
        for slot in (
            "decode_kernel",
            "extend_kernel",
            "verify_kernel",
            "tree_verify_kernel",
        ):
            if isinstance(getattr(self, slot), TritonGDNKernel):
                setattr(self, slot, sail_triton)

        self.packed_prefill = (
            sail_triton.packed_prefill if self.extend_kernel is sail_triton else None
        )


class SailGDNAttnBackend(GDNAttnBackend):
    """GDNAttnBackend whose Triton kernel slots run on the PLA operators."""

    _kernel_dispatcher_cls = SailGDNKernelDispatcher
    _packed_prefill = None

    def _create_kernel_dispatcher(self, backends):
        dispatcher = super()._create_kernel_dispatcher(backends)
        self.replayssm_dispatcher = SailGDNReplaySSMDispatcher.create()
        self._packed_prefill = dispatcher.packed_prefill
        return dispatcher

    def _forward_prefill(
        self,
        layer,
        forward_batch,
        mixed_qkv,
        a,
        b,
        ssm_states,
        cache_indices,
        query_start_loc,
        **kwargs,
    ):
        packed_prefill = self._packed_prefill
        metadata = self.forward_metadata
        if (
            packed_prefill is not None
            and layer.num_q_heads == layer.num_k_heads
            and layer.head_q_dim == layer.head_k_dim == layer.head_v_dim == 128
        ):
            # The shared backend resets kernel_prefill_metadata every forward.
            if self.kernel_prefill_metadata is None:
                self.kernel_prefill_metadata = PLAGDNPrefillMetadata(
                    seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
                    query_start_loc=query_start_loc,
                    num_tokens=mixed_qkv.shape[0],
                )
            result = packed_prefill(
                mixed_qkv,
                a,
                b,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                num_qk_heads=layer.num_k_heads,
                num_v_heads=layer.num_v_heads,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                prefill_metadata=self.kernel_prefill_metadata,
                num_state_checkpoints=metadata.num_state_checkpoints,
                needs_track_state=(
                    metadata.has_mamba_track_mask
                    and metadata.track_ssm_h_src is not None
                    and metadata.track_ssm_h_src.numel() > 0
                ),
                out=kwargs.get("linear_attn_output"),
            )
            if result is not None:
                return (*result, None)
        return super()._forward_prefill(
            layer,
            forward_batch,
            mixed_qkv,
            a,
            b,
            ssm_states,
            cache_indices,
            query_start_loc,
            **kwargs,
        )
