import functools
from typing import Optional

import torch

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)
from sglang.srt.layers.attention.linear.kernels.state_pool_io import (
    gather_pool_states,
    scatter_pool_states,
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
    sr_key: Optional[torch.Tensor] = None,
    positions: Optional[torch.Tensor] = None,
    layer_id: int = 0,
    sr_seed: int = 0,
    sr_rounds: int = 0,
    hv_offset: int = 0,
) -> None:
    # The sr_* arguments select the stochastic-rounding state store (see
    # GDNStateStochasticRounding.kwargs); sr_key=None keeps round-to-nearest.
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
        sr_key=sr_key,
        positions=positions,
        layer_id=layer_id,
        sr_seed=sr_seed,
        sr_rounds=sr_rounds,
        hv_offset=hv_offset,
    )


# Custom op for torch.compile, which then mutates the state in place, no pool
# clone. Eager callers use the function above directly.
_gdn_packed_decode_op = register_custom_op(
    _gdn_packed_decode,
    op_name="gdn_packed_decode",
    mutates_args=["initial_state", "out"],
)


class TritonGDNKernel(LinearAttnKernelBase):
    """Triton-based kernel for GDN (Gated Delta Network) linear attention."""

    supports_request_scratch = True

    supports_packed_decode: bool = not is_cpu() and not is_npu()
    supports_strided_target_verify_qkv: bool = True
    # The shared chunk kernel writes the fp32 track snapshot; without it, prefix-cache
    # checkpoints fall back to the per-chunk states, rounded to the activation dtype.
    supports_track_state_snapshot: bool = not is_cpu() and not is_npu() and not is_xpu()
    # The chunk kernel steps slots by the pool's stride(0) in int64.
    extend_honors_slot_pitch: bool = True

    def __init__(self, *, round_beta_to_input_dtype: bool = False):
        self._recurrent_kwargs = (
            {"round_beta_to_input_dtype": True} if round_beta_to_input_dtype else {}
        )

    # Per-instance pin for uses_state_checkpoints; None follows the flag. The base class
    # declares a plain attribute that callers and tests assign or patch on an instance.
    _uses_state_checkpoints_override: Optional[bool] = None

    @property
    def uses_state_checkpoints(self) -> bool:
        # The gfx950 Gluon prefill writes prefix-cache states as packed checkpoints
        # (maybe_build_flashinfer_checkpoint_plan) instead of per-chunk states.
        if self._uses_state_checkpoints_override is not None:
            return self._uses_state_checkpoints_override
        if not _gfx950_gdn_prefill_enabled() or is_batch_invariant_mode_enabled():
            return False
        # Unsupported geometry must keep FLA's per-chunk plan; advertising
        # packed checkpoints then remapping would raise on the first tracked extend.
        head_k = getattr(self, "_opt_gdn_head_k", None)
        head_v = getattr(self, "_opt_gdn_head_v", None)
        if head_k is not None and head_v is not None:
            return head_k == 128 and head_v == 128
        return True

    @uses_state_checkpoints.setter
    def uses_state_checkpoints(self, value: bool) -> None:
        self._uses_state_checkpoints_override = value

    @uses_state_checkpoints.deleter
    def uses_state_checkpoints(self) -> None:
        self._uses_state_checkpoints_override = None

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
        # Stochastic rounding of the state store (None when the flag is off).
        sr = kwargs.get("sr")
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
            **(sr or {}),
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
        **kwargs,
    ) -> tuple:
        recurrent_state = ssm_states
        recurrent_state_indices_args = {"initial_state_indices": cache_indices}
        inplace_update_args = {"inplace_update": inplace_update}
        output_args = {}
        if (out is None) != (output_indices is None):
            raise ValueError("out and output_indices must be supplied together")
        if out is not None:
            if is_cpu() or is_npu() or is_xpu():
                raise NotImplementedError(
                    "mapped GDN MIS output requires the Triton chunk kernel"
                )
            output_args = {"out": out, "output_indices": output_indices}
        track_args = {}
        if self.supports_track_state_snapshot:
            track_args = {
                "track_state": kwargs.get("track_state"),
                "track_chunk_idx": kwargs.get("track_chunk_idx"),
            }
        # Stochastic rounding of the final-state store (GDNStateStochasticRounding).
        sr_args = {"sr": kwargs["sr"]} if kwargs.get("sr") is not None else {}
        if sr_args and (is_cpu() or is_npu() or not inplace_update):
            raise NotImplementedError(
                "GDN stochastic rounding of the prefill final state needs the "
                "Triton chunk kernel with inplace_update"
            )
        num_state_checkpoints = kwargs.get("num_state_checkpoints") or 0
        # Remember geometry so uses_state_checkpoints stops advertising packed
        # plans for unsupported head sizes after the first extend.
        self._opt_gdn_head_k = int(q.shape[-1])
        self._opt_gdn_head_v = int(v.shape[-1])
        if (
            not sr_args
            and inplace_update
            and use_qk_l2norm_in_kernel
            and out is None
            and kwargs.get("chunk_indices") is None
            and kwargs.get("track_state") is None
            and (num_state_checkpoints or not kwargs.get("needs_track_state"))
            and not is_batch_invariant_mode_enabled()
            and _gfx950_gdn_prefill_supported(q, v, ssm_states)
        ):
            return _gfx950_gdn_prefill(
                q,
                k,
                v,
                g,
                beta,
                ssm_states,
                cache_indices,
                query_start_loc,
                checkpoint_cu_starts=kwargs.get("state_checkpoint_cu_starts"),
                num_checkpoints=num_state_checkpoints,
                checkpoint_every_n_tokens=kwargs.get("state_checkpoint_every_n_tokens")
                or 0,
            )
        if num_state_checkpoints:
            # Remapped packed rows are only valid for the Gluon path. Unsupported
            # geometry should not have advertised checkpoints; fail closed.
            raise NotImplementedError(
                "packed GDN state checkpoints need the gfx950 Gluon prefill "
                "(128-dim heads, no mapped output or prefill-graph tables)"
            )
        # Static tables of a CUDA-graph captured prefill (gdn_prefill_graph.py).
        graph_table_args = {}
        if kwargs.get("chunk_indices") is not None:
            graph_table_args = {
                "chunk_indices": kwargs["chunk_indices"],
                "chunk_offsets": kwargs["chunk_offsets"],
            }
        if is_cpu():
            if not inplace_update:
                raise NotImplementedError(
                    "GDN multi-item scoring is not supported by the CPU chunk kernel"
                )
            inplace_update_args = {}
        elif is_npu():
            if not inplace_update:
                raise NotImplementedError(
                    "GDN multi-item scoring is not supported by the NPU chunk kernel"
                )
            recurrent_state = ssm_states[cache_indices]
            recurrent_state_indices_args = {}
            # The external NPU kernel does not expose the optional write-back
            # control. Its existing behavior is equivalent to True.
            inplace_update_args = {}

        return chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=recurrent_state,
            cu_seqlens=query_start_loc,
            head_first=False,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            **recurrent_state_indices_args,
            **inplace_update_args,
            **track_args,
            **graph_table_args,
            **output_args,
            **sr_args,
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
            # Stochastic rounding of the per-draft-token state store (None when
            # the flag is off).
            **(kwargs.get("sr") or {}),
        )


@functools.lru_cache(maxsize=1)
def _gfx950_gdn_prefill_enabled() -> bool:
    if not envs.SGLANG_ROCM_GFX950_GDN_PREFILL.get() or torch.version.hip is None:
        return False
    from sglang.srt.utils import is_gfx95_supported

    return is_gfx95_supported()


def _gfx950_gdn_prefill_supported(q, v, ssm_states) -> bool:
    return (
        _gfx950_gdn_prefill_enabled()
        and q.is_cuda
        and q.ndim == 4
        and q.shape[0] == 1
        and q.shape[-1] == 128
        and v.shape[-1] == 128
        and v.shape[2] % q.shape[2] == 0
        and ssm_states.dim() == 4
        and ssm_states.shape[-2:] == (128, 128)
    )


def _gfx950_chunk_indices(query_start_loc: torch.Tensor) -> torch.Tensor:
    from sglang.kernels.ops.attention.fla.index import prepare_chunk_indices

    return prepare_chunk_indices(query_start_loc, 64).to(torch.int32)


if not is_cpu():
    from sglang.kernels.ops.attention.fla.utils import tensor_cache

    _gfx950_chunk_indices = tensor_cache(_gfx950_chunk_indices)


def _gfx950_gdn_prefill(
    q,
    k,
    v,
    g,
    beta,
    ssm_states,
    cache_indices,
    query_start_loc,
    *,
    checkpoint_cu_starts: Optional[torch.Tensor] = None,
    num_checkpoints: int = 0,
    checkpoint_every_n_tokens: int = 0,
):
    """GDN chunk prefill with the gfx950 Gluon kernel. Returns (output, None, h) like
    chunk_gated_delta_rule, except that h holds only the packed FP32 state checkpoints
    ([1, num_checkpoints, HV, V, K], same layout as FlashInfer) or None."""
    from sglang.kernels.ops.attention.linear.gdn_prefill_gluon_gfx950 import (
        launch_gluon_gdn_chunk_prefill_gfx950,
    )

    rows, live_rows, initial_state = gather_pool_states(ssm_states, cache_indices)
    checkpoints = None
    if num_checkpoints > 0:
        checkpoints = torch.empty(
            (num_checkpoints, *ssm_states.shape[1:]),
            dtype=torch.float32,
            device=ssm_states.device,
        )
    output, final_state = launch_gluon_gdn_chunk_prefill_gfx950(
        q,
        k,
        v,
        g,
        beta,
        scale=q.shape[-1] ** -0.5,
        initial_state=initial_state,
        cu_seqlens=query_start_loc.to(torch.int32),
        chunk_indices=_gfx950_chunk_indices(query_start_loc),
        checkpoint_every_n_tokens=checkpoint_every_n_tokens
        if checkpoints is not None
        else 0,
        checkpoint_states=checkpoints,
        checkpoint_cu_starts=(
            checkpoint_cu_starts.to(torch.int32) if checkpoints is not None else None
        ),
    )
    scatter_pool_states(ssm_states, rows, live_rows, final_state)
    return output, None, None if checkpoints is None else checkpoints.unsqueeze(0)
