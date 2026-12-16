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
        *,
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


class SailGDNAttnBackend(GDNAttnBackend):
    """GDNAttnBackend whose Triton kernel slots run on the PLA operators."""

    _kernel_dispatcher_cls = SailGDNKernelDispatcher
