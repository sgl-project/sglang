from typing import Optional

import torch
from sgl_kernel.mamba import chunk_gated_delta_rule_cpu

from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)

fused_sigmoid_gating_delta_rule_update_cpu = (
    torch.ops.sgl_kernel.fused_sigmoid_gating_delta_rule_update_cpu
)


class CpuGDNKernel(LinearAttnKernelBase):
    """AMX/AVX-512 CPU kernel backend for GDN (Gated Delta Network) linear attention."""

    supports_request_scratch = True
    supports_packed_decode: bool = False
    supports_strided_target_verify_qkv: bool = True
    defers_prefill_gates: bool = True
    supports_track_state_snapshot: bool = False
    extend_honors_slot_pitch: bool = True

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        return fused_sigmoid_gating_delta_rule_update_cpu(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
        )

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: Optional[torch.Tensor],
        beta: Optional[torch.Tensor],
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        inplace_update: bool = True,
        use_qk_l2norm_in_kernel: bool = True,
        out: Optional[torch.Tensor] = None,
        output_indices: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> tuple:
        if (out is None) != (output_indices is None):
            raise ValueError("out and output_indices must be supplied together")
        if out is not None:
            raise NotImplementedError(
                "mapped GDN MIS output requires the Triton chunk kernel"
            )
        if not inplace_update:
            raise NotImplementedError(
                "GDN multi-item scoring is not supported by the CPU chunk kernel"
            )

        gating_args = {}
        if g is None:
            g = kwargs["a"]
            beta = kwargs["b"]
            gating_args["A_log"] = kwargs["A_log"]
            gating_args["dt_bias"] = kwargs["dt_bias"]
            gating_args["beta_is_raw"] = True

        return chunk_gated_delta_rule_cpu(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=ssm_states,
            cu_seqlens=query_start_loc,
            head_first=False,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            initial_state_indices=cache_indices,
            out=kwargs.get("output"),
            **gating_args,
        )

    def target_verify(
        self,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        intermediate_states_buffer: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
        cache_steps: int,
        retrieve_parent_token: torch.Tensor,
        u_states_buffer: torch.Tensor = None,
        k_states_buffer: torch.Tensor = None,
        g_states_buffer: torch.Tensor = None,
        **kwargs,
    ) -> torch.Tensor:
        if (
            u_states_buffer is not None
            or k_states_buffer is not None
            or g_states_buffer is not None
        ):
            raise NotImplementedError(
                "Lossless GDN verification is not supported on CPU"
            )
        return fused_sigmoid_gating_delta_rule_update_cpu(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            disable_state_update=True,
            intermediate_states_buffer=intermediate_states_buffer,
            intermediate_state_indices=intermediate_state_indices,
            cache_steps=cache_steps,
            retrieve_parent_token=retrieve_parent_token,
        )
