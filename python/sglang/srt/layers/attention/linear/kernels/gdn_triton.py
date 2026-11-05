from typing import Optional

import torch

from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)
from sglang.srt.utils import is_cpu, is_npu, is_xpu
from sglang.srt.utils.custom_op import register_custom_op

if not is_cpu():
    from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule
    from sglang.kernels.ops.attention.fla.fused_recurrent import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )
    from sglang.kernels.ops.attention.linear.fused_recurrent_linear_replayssm import (
        fused_recurrent_linear_replayssm_decode,
    )
    from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )

if is_npu():
    from sgl_kernel_npu.operators.attention.gdn import (
        chunk_gated_delta_rule_npu,
    )
    from sgl_kernel_npu.operators.attention.gdn import (
        fused_gdn_decode as fused_sigmoid_gating_delta_rule_update,
    )

    chunk_gated_delta_rule = chunk_gated_delta_rule_npu
elif is_cpu():
    from sgl_kernel.mamba import chunk_gated_delta_rule_cpu

    chunk_gated_delta_rule = chunk_gated_delta_rule_cpu
    fused_sigmoid_gating_delta_rule_update = (
        torch.ops.sgl_kernel.fused_sigmoid_gating_delta_rule_update_cpu
    )
elif is_xpu():
    from sglang.srt.hardware_backend.xpu.kernels.fla.fused_sigmoid_gating_recurrent import (
        fused_sigmoid_gating_delta_rule_update,
    )


def _gdn_packed_decode(
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    scale: float,
    initial_state: torch.Tensor,
    out: torch.Tensor,
    ssm_state_indices: torch.Tensor,
) -> None:
    fused_recurrent_gated_delta_rule_packed_decode(
        mixed_qkv=mixed_qkv,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        scale=scale,
        initial_state=initial_state,
        out=out,
        ssm_state_indices=ssm_state_indices,
        use_qk_l2norm_in_kernel=True,
    )


# Custom op for torch.compile, which then mutates the state in place, no pool
# clone. Eager callers use the function above directly.
_gdn_packed_decode_op = register_custom_op(
    _gdn_packed_decode,
    op_name="gdn_packed_decode",
    mutates_args=["initial_state", "out"],
)


def _indexed_chunk_state(states, indices, inplace, track_state, track_chunk_idx):
    return {
        "initial_state": states,
        "initial_state_indices": indices,
        "inplace_update": inplace,
    }


def _snapshot_chunk_state(states, indices, inplace, track_state, track_chunk_idx):
    return {
        "initial_state": states,
        "initial_state_indices": indices,
        "inplace_update": inplace,
        "track_state": track_state,
        "track_chunk_idx": track_chunk_idx,
    }


def _extend_cpu(
    q,
    k,
    v,
    g,
    beta,
    *,
    ssm_states,
    cache_indices,
    query_start_loc,
    inplace_update=True,
    use_qk_l2norm_in_kernel=True,
    out=None,
    output_indices=None,
    **kwargs,
):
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
    return chunk_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=ssm_states,
        initial_state_indices=cache_indices,
        cu_seqlens=query_start_loc,
        head_first=False,
        use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
    )


def _npu_chunk_state(states, indices, inplace, track_state, track_chunk_idx):
    if not inplace:
        raise NotImplementedError(
            "GDN multi-item scoring is not supported by the NPU chunk kernel"
        )
    return {"initial_state": states[indices]}


class TritonGDNKernel(LinearAttnKernelBase):
    """Triton-based kernel for GDN (Gated Delta Network) linear attention."""

    supports_packed_decode: bool = not is_cpu() and not is_npu()
    supports_strided_target_verify_qkv: bool = True
    # The shared chunk kernel writes the fp32 track snapshot; without it, prefix-cache
    # checkpoints fall back to the per-chunk states, rounded to the activation dtype.
    supports_track_state_snapshot: bool = not is_cpu() and not is_npu() and not is_xpu()
    # The chunk kernel steps slots by the pool's stride(0) in int64.
    extend_honors_slot_pitch: bool = True

    def __init__(self, *, round_beta_to_input_dtype: bool = False):
        self.configure_chunk_state(self.supports_track_state_snapshot)
        self._recurrent_kwargs = (
            {"round_beta_to_input_dtype": True} if round_beta_to_input_dtype else {}
        )

    def configure_chunk_state(self, fp32_snapshots: bool) -> None:
        if is_cpu():
            self.extend = _extend_cpu
        elif is_npu():
            self._chunk_state_args = _npu_chunk_state
        elif fp32_snapshots:
            self._chunk_state_args = _snapshot_chunk_state
        else:
            self._chunk_state_args = _indexed_chunk_state

    def packed_decode(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        num_v_heads: int,
        head_v_dim: int,
        **kwargs,
    ) -> torch.Tensor:
        """Packed decode fast path: fuse QKV extraction + gating + recurrent
        update into a single Triton kernel, eliminating intermediate tensors
        and extra kernel launches.

        Args:
            mixed_qkv: [B, qkv_dim] packed projection output after conv1d.
            a, b: [B, HV] gating inputs.
            A_log: [HV] log-space decay parameter.
            dt_bias: [HV] time-step bias.
            scale: attention scale factor (typically head_k_dim ** -0.5).
            ssm_states: [num_slots, HV, V, K] full state pool.
            cache_indices: [B] per-request state slot indices.
            num_v_heads: number of value heads (after TP sharding).
            head_v_dim: dimension per value head.

        Returns:
            output tensor of shape [1, B, HV, V] matching the existing
            decode kernel output layout.
        """
        B = mixed_qkv.shape[0]
        # Packed kernel expects output shape [B, 1, HV, V]
        out = mixed_qkv.new_empty(B, 1, num_v_heads, head_v_dim)

        # GDN ReplaySSM buffered decode (slice 1a). Drop-in for the packed
        # decode: same args plus the three per-layer ring caches and the
        # per-row write cursor. When any ring tensor / cursor is None (flag
        # off) we fall through to the byte-identical legacy path below.
        replayssm_d = kwargs.get("replayssm_d")
        replayssm_k = kwargs.get("replayssm_k")
        replayssm_g = kwargs.get("replayssm_g")
        replayssm_write_pos = kwargs.get("replayssm_write_pos")
        # GDN ReplaySSM (slice 2b): optional per-row force-flush (radix track
        # boundary). None when radix tracking is off / flag off; the kernel
        # treats None as "no forced flush" (byte-identical to slice 1a/1b).
        replayssm_force_flush = kwargs.get("replayssm_force_flush")
        if (
            replayssm_d is not None
            and replayssm_k is not None
            and replayssm_g is not None
            and replayssm_write_pos is not None
        ):
            fused_recurrent_linear_replayssm_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=scale,
                initial_state=ssm_states,
                d_cache=replayssm_d,
                k_cache=replayssm_k,
                g_cache=replayssm_g,
                out=out,
                ssm_state_indices=cache_indices,
                write_pos=replayssm_write_pos,
                force_flush=replayssm_force_flush,
                use_qk_l2norm_in_kernel=True,
            )
            return out.transpose(0, 1)

        packed_decode = (
            _gdn_packed_decode_op
            if torch.compiler.is_compiling()
            else _gdn_packed_decode
        )
        packed_decode(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=ssm_states,
            out=out,
            ssm_state_indices=cache_indices,
        )

        # Convert [B, 1, HV, V] → [1, B, HV, V] to match existing output
        # layout. transpose() returns a view — zero cost.
        return out.transpose(0, 1)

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
        return fused_sigmoid_gating_delta_rule_update(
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
            **self._recurrent_kwargs,
        )

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        inplace_update: bool = True,
        use_qk_l2norm_in_kernel: bool = True,
        out: Optional[torch.Tensor] = None,
        output_indices: Optional[torch.Tensor] = None,
        track_state: Optional[torch.Tensor] = None,
        track_chunk_idx: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> tuple:
        output_args = {}
        if (out is None) != (output_indices is None):
            raise ValueError("out and output_indices must be supplied together")
        if out is not None:
            if is_cpu() or is_npu() or is_xpu():
                raise NotImplementedError(
                    "mapped GDN MIS output requires the Triton chunk kernel"
                )
            output_args = {"out": out, "output_indices": output_indices}
        # Static tables of a CUDA-graph captured prefill (gdn_prefill_graph.py).
        graph_table_args = {}
        if kwargs.get("chunk_indices") is not None:
            graph_table_args = {
                "chunk_indices": kwargs["chunk_indices"],
                "chunk_offsets": kwargs["chunk_offsets"],
            }
        return chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            cu_seqlens=query_start_loc,
            head_first=False,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            **self._chunk_state_args(
                ssm_states, cache_indices, inplace_update, track_state, track_chunk_idx
            ),
            **graph_table_args,
            **output_args,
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
        tuple_args = {}
        if (
            u_states_buffer is not None
            or k_states_buffer is not None
            or g_states_buffer is not None
        ):
            if is_cpu() or is_npu() or is_xpu():
                raise NotImplementedError(
                    "Lossless GDN verification is not supported on CPU, NPU, or XPU"
                )
            tuple_args = {
                "u_states_buffer": u_states_buffer,
                "k_states_buffer": k_states_buffer,
                "g_states_buffer": g_states_buffer,
            }
        return fused_sigmoid_gating_delta_rule_update(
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
            **self._recurrent_kwargs,
            is_kda=False,
            # target_verify specific parameters
            disable_state_update=True,
            intermediate_states_buffer=intermediate_states_buffer,
            intermediate_state_indices=intermediate_state_indices,
            cache_steps=cache_steps,
            retrieve_parent_token=retrieve_parent_token,
            **tuple_args,
        )
