"""Ascend NPU KDA kernel wrapper backed by ``flash-linear-attention-npu`` (``fla_npu``).

Wraps ``fla_npu.ops.ascendc.recurrent_kda`` for decode and the Ascend 950 fused
``fla_npu.ops.ascendc.chunk_kda_fwd`` (``chunk_size=32``) for prefill/extend.

Contract with the Triton KDA reference (``TritonKDAKernel``):
  - raw per-K gate ``a`` is activated in-kernel:
      * ``safe_gate=True`` (``lower_bound`` set):
        ``lower_bound * sigmoid(exp(A_log) * (a + dt_bias))``
      * ``safe_gate=False`` (``lower_bound is None``):
        ``-exp(A_log) * softplus(a + dt_bias)``
  - beta ``b`` is a raw logit activated in-kernel via ``sigmoid(b)``;
  - q/k are L2-normalized in-kernel;
  - state layout is ``[N, HV, V, K]`` (``state_v_first=True``).

Coverage:
  - ``decode``: BF16/FP16 q/k/v/g/beta, FP32 or BF16 SSM state pool (including
    per-layer views with non-zero storage offset and ``-1`` padding slots),
    both bounded (``lower_bound`` set) and unbounded gates, ACLGraph-safe.
  - ``extend`` (fused ``chunk_size=32``): BF16 q/k/v, ``head_k_dim == head_v_dim == 128``,
    bounded safe gate (``-5.0 <= lower_bound < 0.0``), ``return_intermediate_states=False``,
    raw beta logit, ACLGraph-safe. Batches outside this contract fall back to
    the caller's fallback kernel (e.g. ``_AscendKDAExtendKernel`` or ``TritonKDAKernel``).
"""

from __future__ import annotations

from itertools import accumulate
import logging
from typing import Optional, Sequence

import torch

from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)
from sglang.srt.utils import is_npu

logger = logging.getLogger(__name__)


def _is_npu_arch35() -> bool:
    if not is_npu():
        return False
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    return is_npu_arch35()

_fla_npu_kda_available: Optional[bool] = None
_fla_npu_recurrent_kda = None
_fla_npu_chunk_kda_fwd = None


def _get_fla_npu_kda_kernels():
    """Lazy optional import for ``fla_npu.ops.ascendc`` KDA kernels.

    Returns ``(available, recurrent_kda_fn, chunk_kda_fwd_fn)``.
    """
    global _fla_npu_kda_available, _fla_npu_recurrent_kda, _fla_npu_chunk_kda_fwd
    if _fla_npu_kda_available is None:
        if not is_npu():
            _fla_npu_kda_available = False
        else:
            try:
                from fla_npu.ops.ascendc import chunk_kda_fwd, recurrent_kda

                _fla_npu_recurrent_kda = recurrent_kda
                _fla_npu_chunk_kda_fwd = chunk_kda_fwd
                _fla_npu_kda_available = True
                logger.info(
                    "fla_npu Ascend C KDA kernels (recurrent_kda, chunk_kda_fwd) "
                    "loaded successfully."
                )
            except (ImportError, RuntimeError) as e:
                logger.debug("fla_npu Ascend C KDA kernels not available: %s", e)
                _fla_npu_kda_available = False
                _fla_npu_recurrent_kda = None
                _fla_npu_chunk_kda_fwd = None
    return _fla_npu_kda_available, _fla_npu_recurrent_kda, _fla_npu_chunk_kda_fwd


def is_fla_npu_kda_available() -> bool:
    """Return whether ``fla_npu.ops.ascendc`` KDA kernels are importable on NPU."""
    available, _, _ = _get_fla_npu_kda_kernels()
    return available


class FLANpuKDAKernel(LinearAttnKernelBase):
    """Ascend NPU KDA kernel wrapping ``fla_npu.ops.ascendc``."""

    supports_safe_gate: bool = True
    supports_safe_gate_decode: bool = True
    wants_int64_query_start_loc: bool = False
    wants_host_cu_seqlens: bool = True
    supports_track_state_snapshot: bool = False

    def __init__(self, fallback_extend_kernel: Optional[LinearAttnKernelBase] = None):
        available, self._recurrent_kda, self._chunk_kda_fwd = (
            _get_fla_npu_kda_kernels()
        )
        if not available or self._recurrent_kda is None or self._chunk_kda_fwd is None:
            raise RuntimeError(
                "fla_npu KDA kernels are not available. Install "
                "flash-linear-attention-npu on an Ascend NPU environment."
            )
        self._fallback_extend_kernel = fallback_extend_kernel
        # Cache flattened FP32 gate parameters keyed by tensor identity (constant
        # layer weights) to avoid per-step reshape/cast overhead on the hot path.
        self._gate_cache: dict[
            tuple[int, int], tuple[torch.Tensor, Optional[torch.Tensor]]
        ] = {}

    def _prep_gate_params(
        self, A_log: torch.Tensor, dt_bias: Optional[torch.Tensor]
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        key = (id(A_log), id(dt_bias))
        cached = self._gate_cache.get(key)
        if cached is not None:
            return cached
        A_log_fp32 = A_log.reshape(-1).float().contiguous()
        dt_bias_fp32 = (
            dt_bias.reshape(-1).float().contiguous() if dt_bias is not None else None
        )
        self._gate_cache[key] = (A_log_fp32, dt_bias_fp32)
        return A_log_fp32, dt_bias_fp32

    @staticmethod
    def can_run_fused_extend(
        *,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        A_log: Optional[torch.Tensor],
        lower_bound: Optional[float],
        return_intermediate_states: bool,
        beta_is_raw: bool = True,
    ) -> bool:
        """Whether the Ascend 950 (arch35) fused ``chunk_size=32`` kernel covers this extend."""
        return (
            _is_npu_arch35()
            and not return_intermediate_states
            and beta_is_raw
            and A_log is not None
            and lower_bound is not None
            and -5.0 <= lower_bound < 0.0
            and q.ndim == 4
            and q.shape[0] == 1
            and q.shape[1] > 0
            and q.dtype == torch.bfloat16
            and k.dtype == torch.bfloat16
            and v.dtype == torch.bfloat16
            and q.shape[-1] == 128
            and k.shape[-1] == 128
            and v.shape[-1] == 128
        )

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
        lower_bound: Optional[float] = None,
        **kwargs,
    ) -> torch.Tensor:
        del query_start_loc, kwargs
        batch_size = cache_indices.shape[0]
        num_q_heads = q.shape[2]
        head_k_dim = q.shape[3]
        num_v_heads = v.shape[2]
        head_v_dim = v.shape[3]

        q_npu = q.reshape(batch_size, 1, num_q_heads, head_k_dim).contiguous()
        k_npu = k.reshape(batch_size, 1, num_q_heads, head_k_dim).contiguous()
        v_npu = v.reshape(batch_size, 1, num_v_heads, head_v_dim).contiguous()
        g_npu = (
            a.reshape(batch_size, 1, num_v_heads, head_k_dim).to(q.dtype).contiguous()
        )
        beta_npu = b.reshape(batch_size, 1, num_v_heads).to(q.dtype).contiguous()
        A_log_fp32, dt_bias_fp32 = self._prep_gate_params(A_log, dt_bias)

        output, _ = self._recurrent_kda(
            q=q_npu,
            k=k_npu,
            v=v_npu,
            g=g_npu,
            beta=beta_npu,
            initial_state=ssm_states,
            ssm_state_indices=cache_indices.to(torch.int32),
            A_log=A_log_fp32,
            dt_bias=dt_bias_fp32,
            layout="BSND",
            scale=head_k_dim**-0.5,
            output_final_state=False,
            inplace_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=lower_bound is not None,
            lower_bound=lower_bound if lower_bound is not None else -5.0,
            state_v_first=True,
        )
        return output.reshape(1, batch_size, num_v_heads, head_v_dim)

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
        A_log: Optional[torch.Tensor] = None,
        dt_bias: Optional[torch.Tensor] = None,
        lower_bound: Optional[float] = None,
        beta_is_raw: bool = True,
        return_intermediate_states: bool = False,
        extend_seq_lens_cpu: Optional[Sequence[int]] = None,
        query_start_loc_i64: Optional[torch.Tensor] = None,
        forward_metadata=None,
        **kwargs,
    ):
        if not self.can_run_fused_extend(
            q=q,
            k=k,
            v=v,
            A_log=A_log,
            lower_bound=lower_bound,
            return_intermediate_states=return_intermediate_states,
            beta_is_raw=beta_is_raw,
        ):
            if self._fallback_extend_kernel is not None:
                return self._fallback_extend_kernel.extend(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    ssm_states=ssm_states,
                    cache_indices=cache_indices,
                    query_start_loc=query_start_loc,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    lower_bound=lower_bound,
                    beta_is_raw=beta_is_raw,
                    return_intermediate_states=return_intermediate_states,
                    **kwargs,
                )
            raise NotImplementedError(
                "FLANpuKDAKernel fused chunk_size=32 extend requires BF16 q/k/v, "
                "head_dim=128, -5.0 <= lower_bound < 0.0, beta_is_raw=True, and "
                "return_intermediate_states=False."
            )

        num_tokens = q.shape[1]
        num_v_heads = v.shape[2]
        head_k_dim = q.shape[3]
        q_npu = q.contiguous()
        k_npu = k.contiguous()
        v_npu = v.contiguous()
        g_npu = (
            g.reshape(1, num_tokens, num_v_heads, head_k_dim)
            .to(torch.bfloat16)
            .contiguous()
        )
        beta_npu = (
            beta.reshape(1, num_tokens, num_v_heads).to(torch.bfloat16).contiguous()
        )
        A_log_fp32, dt_bias_fp32 = self._prep_gate_params(A_log, dt_bias)

        # chunk_kda_fwd accepts one initial state per logical sequence, while
        # SGLang owns a slot-indexed persistent pool. Gather active slots via
        # tensor indexing (avoiding aclnnIndexSelect on non-zero storage offsets
        # on A5) and scatter valid final states back with fixed-shape masking.
        num_sequences = query_start_loc.shape[0] - 1
        source_indices = cache_indices[:num_sequences].to(torch.long)
        gather_indices = source_indices.clamp_min(0)
        initial_state = ssm_states[gather_indices].to(dtype=torch.float32).contiguous()

        # fla_npu.chunk_kda_fwd normalizes cu_seqlens on host. Prefer the list
        # precomputed once per forward in forward_metadata to avoid per-layer
        # Python accumulation and device-side int64 casts.
        cu_seqlens_cpu = (
            getattr(forward_metadata, "cu_seqlens_cpu", None)
            if forward_metadata is not None
            else None
        )
        if cu_seqlens_cpu is not None:
            cu_seqlens_arg = cu_seqlens_cpu
        elif extend_seq_lens_cpu is not None:
            cu_seqlens_arg = list(
                accumulate((int(x) for x in extend_seq_lens_cpu), initial=0)
            )
        else:
            cu_seqlens_arg = (
                query_start_loc_i64
                if query_start_loc_i64 is not None
                else query_start_loc.to(dtype=torch.int64)
            ).contiguous()

        outputs = self._chunk_kda_fwd(
            q_npu,
            k_npu,
            v_npu,
            g_npu,
            beta_npu,
            head_k_dim**-0.5,
            chunk_size=32,
            layout="BSND",
            initial_state=initial_state,
            output_final_state=True,
            cu_seqlens=cu_seqlens_arg,
            safe_gate=True,
            lower_bound=lower_bound,
            use_gate_in_kernel=True,
            use_qk_l2norm_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            allow_neg_eigval=False,
            use_exp2=True,
            A_log=A_log_fp32,
            dt_bias=dt_bias_fp32,
            disable_recompute=False,
            return_intermediate_states=False,
            state_v_first=True,
        )
        out, final_state = outputs[0], outputs[1]
        # Fixed-shape, zero-D2H-sync state writeback: avoids aclnnNonzero's
        # host-device sync on Ascend so fused extend stays ACLGraph-capturable.
        # Padded slots (-1) clamp to slot 0 during index_copy_; snapshot slot 0
        # first and restore it unless a real sequence maps to slot 0.
        slot0_prev = ssm_states[0].clone()
        final_cast = final_state.to(dtype=ssm_states.dtype)
        ssm_states.index_copy_(0, gather_indices, final_cast)
        is_valid_slot0 = source_indices == 0
        has_valid_slot0 = is_valid_slot0.any()
        zero_scalar = final_cast.new_zeros(())
        valid_slot0_val = torch.where(
            is_valid_slot0.view(-1, 1, 1, 1), final_cast, zero_scalar
        ).sum(dim=0, dtype=final_cast.dtype)
        ssm_states[0].copy_(torch.where(has_valid_slot0, valid_slot0_val, slot0_prev))
        return out
