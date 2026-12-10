"""CuTe DSL kernels for GDN (Gated Delta Network) linear attention.

Decode path uses the existing ``cutedsl_fused_sigmoid_gating_delta_rule_update``
(works on SM90+).

Prefill (extend) path uses the ported vLLM SM100 chunkwise kernel
(``chunk_gated_delta_rule_cutedsl``). Requires SM10x and ``head_k_dim == 128``.
"""

import logging
from typing import Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.attention.cutedsl_gdn import (
    TILE_K,
    cutedsl_fused_sigmoid_gating_delta_rule_update,
)
from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)
from sglang.srt.layers.attention.linear.kernels.state_pool_io import state_pool_indices
from sglang.srt.layers.attention.linear.selection import (
    cutedsl_gdn_prefill_supported,
)
from sglang.srt.utils.custom_op import register_custom_op

logger = logging.getLogger(__name__)


def _parse_packed_qkv_dims(
    mixed_qkv: torch.Tensor,
    ssm_states: torch.Tensor,
    num_v_heads: int,
    head_v_dim: int,
) -> tuple[int, int, int, int, int, int]:
    """Validate and derive ``(B, H, K, q_dim, k_dim, v_dim)`` for packed decode."""
    if mixed_qkv.ndim != 2:
        raise ValueError(
            f"`mixed_qkv` must be a 2D tensor (got ndim={mixed_qkv.ndim})."
        )
    if mixed_qkv.stride(-1) != 1:
        raise ValueError("`mixed_qkv` must be contiguous in the last dim.")

    B, qkv_dim = mixed_qkv.shape
    HV, V = num_v_heads, head_v_dim
    v_dim = HV * V
    qk_dim = qkv_dim - v_dim
    if qk_dim <= 0 or qk_dim % 2 != 0:
        raise ValueError(
            f"Invalid packed `mixed_qkv` last dim={qkv_dim} for HV={HV}, V={V}."
        )
    q_dim = qk_dim // 2
    k_dim = q_dim

    if ssm_states.ndim == 4:
        if ssm_states.shape[1] != HV or ssm_states.shape[2] != V:
            raise ValueError(
                f"Expected `ssm_states` shape [num_slots, {HV}, {V}, K]; "
                f"got {tuple(ssm_states.shape)}."
            )
        K = ssm_states.shape[3]
    elif ssm_states.ndim == 1:
        K = TILE_K
    else:
        raise ValueError(
            f"Expected 4D or 1D `ssm_states`; got shape {tuple(ssm_states.shape)}."
        )

    if K <= 0 or q_dim % K != 0:
        raise ValueError(f"Invalid packed Q size {q_dim}: must be divisible by K={K}.")
    H = q_dim // K
    if H <= 0 or HV % H != 0:
        raise ValueError(
            f"Invalid head config inferred from mixed_qkv: H={H}, HV={HV}."
        )
    return B, H, K, q_dim, k_dim, v_dim


def _cutedsl_gdn_packed_decode(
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
    B, H, K, q_dim, k_dim, _ = _parse_packed_qkv_dims(
        mixed_qkv, initial_state, out.shape[2], out.shape[3]
    )
    q = mixed_qkv[:, :q_dim].view(1, B, H, K)
    k = mixed_qkv[:, q_dim : q_dim + k_dim].view(1, B, H, K)
    v = mixed_qkv[:, q_dim + k_dim :].view(1, B, out.shape[2], out.shape[3])
    cutedsl_fused_sigmoid_gating_delta_rule_update(
        A_log=A_log,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        initial_state_source=initial_state,
        initial_state_indices=ssm_state_indices,
        cu_seqlens=None,
        scale=scale,
        use_qk_l2norm_in_kernel=True,
        softplus_beta=1.0,
        softplus_threshold=20.0,
        out=out,
    )


# Custom op for torch.compile so Inductor mutates the state pool in place
# without cloning the pool across layers. Eager callers invoke the function
# directly.
_cutedsl_gdn_packed_decode_op = register_custom_op(
    _cutedsl_gdn_packed_decode,
    op_name="cutedsl_gdn_packed_decode",
    mutates_args=["initial_state", "out"],
)


class CuteDSLGDNKernel(LinearAttnKernelBase):
    """CuTe DSL kernel for GDN.

    Decode: ``cutedsl_fused_sigmoid_gating_delta_rule_update`` (SM90+).
    Extend (prefill): chunkwise ``chunk_gated_delta_rule_cutedsl``
    (SM10x only, ``head_k_dim`` must be 128). Elsewhere the prefill path is
    unsupported; callers should query :attr:`supports_prefill` and fall back
    to another backend (e.g. Triton).
    """

    supports_packed_decode: bool = True

    def __init__(self):
        # The extend kernel uses tcgen05/TMA-bulk-swizzle features that exist
        # only on SM10x. The decode kernel does work on SM90+.
        cuda = current_arch().cuda
        self.supports_prefill = cutedsl_gdn_prefill_supported(
            cuda.capability if cuda is not None else None
        )

        # Heavy CuteDSL imports are deferred to extend() so SM90 boxes can
        # still construct the kernel just for decode.
        self._extend_fn: Optional[callable] = None
        self._prepare_meta_fn: Optional[callable] = None
        self._l2norm_fn: Optional[callable] = None

    def _ensure_extend_loaded(self, head_k_dim: int) -> None:
        if self._extend_fn is not None:
            return
        if not self.supports_prefill:
            major = (
                torch.cuda.get_device_capability()[0]
                if torch.cuda.is_available()
                else -1
            )
            raise RuntimeError(
                f"CuTe DSL GDN prefill requires SM10x (tcgen05); got SM{major}."
            )
        if head_k_dim != 128:
            raise RuntimeError(
                f"CuTe DSL GDN prefill requires head_k_dim=128, got {head_k_dim}."
            )
        from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
        from sglang.kernels.ops.attention.linear.gdn_blackwell import (
            chunk_gated_delta_rule_cutedsl,
            prepare_metadata_cutedsl,
        )

        self._extend_fn = chunk_gated_delta_rule_cutedsl
        self._prepare_meta_fn = prepare_metadata_cutedsl
        self._l2norm_fn = l2norm_fwd
        logger.info("Using CuTe DSL GDN prefill (Blackwell)")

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
        """Packed decode fast path consuming ``mixed_qkv`` via zero-copy strided views."""
        B = mixed_qkv.shape[0]

        replayssm_d = kwargs.get("replayssm_d")
        replayssm_k = kwargs.get("replayssm_k")
        replayssm_g = kwargs.get("replayssm_g")
        replayssm_write_pos = kwargs.get("replayssm_write_pos")
        replayssm_force_flush = kwargs.get("replayssm_force_flush")
        if (
            replayssm_d is not None
            and replayssm_k is not None
            and replayssm_g is not None
            and replayssm_write_pos is not None
        ):
            from sglang.kernels.ops.attention.linear.fused_recurrent_linear_replayssm import (
                fused_recurrent_linear_replayssm_decode,
            )

            out = mixed_qkv.new_empty(B, 1, num_v_heads, head_v_dim)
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

        out = mixed_qkv.new_empty(1, B, num_v_heads, head_v_dim)
        if B == 0:
            _parse_packed_qkv_dims(mixed_qkv, ssm_states, num_v_heads, head_v_dim)
            return out

        packed_decode_fn = (
            _cutedsl_gdn_packed_decode_op
            if torch.compiler.is_compiling()
            else _cutedsl_gdn_packed_decode
        )
        packed_decode_fn(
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
        return out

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
        return cutedsl_fused_sigmoid_gating_delta_rule_update(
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
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> tuple:
        head_k_dim = k.shape[-1]
        self._ensure_extend_loaded(head_k_dim)

        total_seq_len = q.shape[1]

        # L2 norm Q/K outside the kernel (same as flashinfer path).
        q_norm = self._l2norm_fn(q[0].contiguous()).unsqueeze(0)
        k_norm = self._l2norm_fn(k[0].contiguous()).unsqueeze(0)
        v_in = v[0].contiguous().unsqueeze(0)
        # Kernel expects log-space float32 gate per (token, v-head).
        g_in = g[0].to(torch.float32).unsqueeze(0)
        beta_in = beta[0].to(torch.float32).unsqueeze(0)

        cu_seqlens = query_start_loc.to(torch.int32)

        # Pool state I/O is fused into the h kernel's TMA load/store: pass the
        # pool + per-seq slots and the kernel reads h0/writes ht in place at
        # those rows (no gather/scatter kernels, no [N, Hv, V, K] intermediates).
        ssm_cache_indices = state_pool_indices(cache_indices, dtype=torch.int32)

        chunk_indices, chunk_offsets = self._prepare_meta_fn(
            cu_seqlens, total_seq_len, chunk_size=64
        )

        output, _ = self._extend_fn(
            q=q_norm,
            k=k_norm,
            v=v_in,
            g=g_in,
            beta=beta_in,
            initial_state=ssm_states,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            initial_state_indices=ssm_cache_indices,
        )

        # Match Triton extend interface: (output, last_recurrent_state, h).
        # The kernel already wrote state back into the pool in place.
        return output, None, None

    def target_verify(self, *args, **kwargs):
        raise NotImplementedError("CuteDSLGDNKernel does not support target_verify")
