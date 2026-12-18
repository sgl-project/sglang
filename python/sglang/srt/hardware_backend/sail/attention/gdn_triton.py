"""SAIL GDN Triton-backend slots served by the PLA operators.

GDN and KDA share the PLA recurrent operators in ``sail.kernels.kda``.
Packed GDN prefill uses the raw-gating FlashQLA wrapper in ``sail.kernels.gdn``.
Unsupported state, tracking, MIS and Graph paths keep the community kernels.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Optional

import torch

from sglang.srt.hardware_backend.sail.kernels import kda as sail_kda
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.srt.runtime_context import get_flags


class SailTritonGDNKernel(TritonGDNKernel):
    """Triton GDN kernel slots served by PLA."""

    def __init__(self, round_beta_to_input_dtype: bool = False):
        super().__init__(round_beta_to_input_dtype=round_beta_to_input_dtype)
        self._triton_capture_signatures = OrderedDict()

    def _prepare_triton_capture(
        self, q, k, v, a, b, A_log, dt_bias, ssm_states, query_start_loc
    ):
        from sglang.kernels.ops.attention.fla.chunk import CHUNK_SIZE
        from sglang.kernels.ops.attention.fla.index import (
            prepare_chunk_indices,
            prepare_chunk_offsets,
        )

        # Populate the exact metadata cache keys used by direct capture. PLA's
        # own host plan does not populate these Triton caches.
        prepare_chunk_indices(query_start_loc, CHUNK_SIZE)
        prepare_chunk_offsets(query_start_loc, CHUNK_SIZE)
        output_chunk_size = min(CHUNK_SIZE, max(16, 1 << (q.shape[1] - 1).bit_length()))
        prepare_chunk_indices(query_start_loc, output_chunk_size)
        signature = (
            tuple(
                (t.device, t.dtype, tuple(t.shape), tuple(t.stride()))
                for t in (q, k, v, a, b)
            ),
            ssm_states.dtype,
            query_start_loc.numel(),
            query_start_loc.dtype,
        )
        if signature not in self._triton_capture_signatures:
            # Autotuning must finish before capture. Warm independent scratch
            # so preparation never applies recurrence to the caller's pool.
            from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule
            from sglang.kernels.ops.attention.linear.fused_gdn_gating import (
                fused_gdn_gating,
            )

            g, beta = fused_gdn_gating(A_log, a, b, dt_bias)
            count = query_start_loc.numel() - 1
            scratch = ssm_states.new_zeros((count + 1, *ssm_states.shape[1:]))
            slots = torch.arange(
                1, count + 1, dtype=query_start_loc.dtype, device=q.device
            )
            chunk_gated_delta_rule(
                q=q,
                k=k,
                v=v,
                g=g,
                beta=beta,
                initial_state=scratch,
                initial_state_indices=slots,
                cu_seqlens=query_start_loc,
                head_first=False,
                use_qk_l2norm_in_kernel=True,
                inplace_update=True,
            )
            self._triton_capture_signatures[signature] = None
            if len(self._triton_capture_signatures) > 64:
                self._triton_capture_signatures.popitem(last=False)
        else:
            self._triton_capture_signatures.move_to_end(signature)

    def packed_prefill(
        self,
        packed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        num_qk_heads,
        num_v_heads,
        ssm_states,
        cache_indices,
        query_start_loc,
        seq_lens_cpu=None,
        prefill_metadata=None,
        inplace_update=True,
        use_qk_l2norm_in_kernel=True,
        **kwargs,
    ):
        """Attempt PLA before SRT splits QKV or computes activated gates."""
        if not (
            sail_kda.pla_enabled()
            and packed_qkv.ndim == 2
            and packed_qkv.is_cuda
            and inplace_update
            and use_qk_l2norm_in_kernel
            and not self._recurrent_kwargs
            and kwargs.get("out") is None
            and kwargs.get("output_indices") is None
            and kwargs.get("chunk_indices") is None
            and not kwargs.get("requires_intermediate_states", False)
            and not kwargs.get("needs_track_state", False)
            and kwargs.get("track_state") is None
            and not kwargs.get("num_state_checkpoints", 0)
            and query_start_loc.ndim == 1
            and cache_indices.ndim == 1
            and query_start_loc.numel() == cache_indices.numel() + 1
            and cache_indices.dtype in (torch.int32, torch.int64)
            and query_start_loc.dtype in (torch.int32, torch.int64)
            and cache_indices.device == packed_qkv.device
            and query_start_loc.device == packed_qkv.device
            and not torch.cuda.is_current_stream_capturing()
        ):
            return None
        from sglang.srt.hardware_backend.sail.kernels.gdn import (
            PLAGDNPrefillMetadata,
            pla_gdn_prefill,
            pla_gdn_prefill_supported,
        )

        if not pla_gdn_prefill_supported(
            packed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            ssm_states,
            num_qk_heads=num_qk_heads,
            num_v_heads=num_v_heads,
        ):
            return None
        if prefill_metadata is None:
            prefill_metadata = PLAGDNPrefillMetadata(
                seq_lens_cpu=seq_lens_cpu,
                query_start_loc=query_start_loc,
                num_tokens=packed_qkv.shape[0],
            )
        if (
            prefill_metadata.num_tokens != packed_qkv.shape[0]
            or prefill_metadata.offsets is None
        ):
            return None
        if get_flags().dp.capturing_prefill_graph:
            # Only graph warmup needs Triton's fallback metadata and autotuning.
            # Eager requests (including graph-disabled serving) run PLA alone.
            tokens = packed_qkv.shape[0]
            width_qk = num_qk_heads * 128
            q, k, v = packed_qkv.split((width_qk, width_qk, num_v_heads * 128), dim=-1)
            q = q.view(1, tokens, num_qk_heads, 128)
            k = k.view(1, tokens, num_qk_heads, 128)
            v = v.view(1, tokens, num_v_heads, 128)
            self._prepare_triton_capture(
                q, k, v, a, b, A_log, dt_bias, ssm_states, query_start_loc
            )
        return pla_gdn_prefill(
            packed_qkv,
            a,
            b,
            A_log=A_log,
            dt_bias=dt_bias,
            num_qk_heads=num_qk_heads,
            num_v_heads=num_v_heads,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            metadata=prefill_metadata,
        )

    def packed_decode(
        self,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        scale: float,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        num_v_heads: int,
        head_v_dim: int,
        **kwargs,
    ) -> torch.Tensor:
        # The ReplaySSM buffered decode writes per-layer rings; that layout is
        # Triton-only.
        if (
            not sail_kda.pla_enabled()
            or self._recurrent_kwargs
            or kwargs.get("replayssm_d") is not None
        ):
            return super().packed_decode(
                mixed_qkv,
                a,
                b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=scale,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                num_v_heads=num_v_heads,
                head_v_dim=head_v_dim,
                **kwargs,
            )
        B = mixed_qkv.shape[0]
        out = mixed_qkv.new_empty(B, 1, num_v_heads, head_v_dim)
        out, _ = sail_kda.packed_decode(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log.reshape(-1),
            dt_bias=dt_bias.reshape(-1),
            scale=scale,
            initial_state=ssm_states,
            out=out,
            ssm_state_indices=cache_indices,
        )
        return out.transpose(0, 1)

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        if self._recurrent_kwargs or not sail_kda.recurrent_update_supported(
            False, ssm_states, None
        ):
            return super().decode(
                q,
                k,
                v,
                a,
                b,
                A_log=A_log,
                dt_bias=dt_bias,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                **kwargs,
            )
        return sail_kda.recurrent_update(
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            softplus_beta=sail_kda.PLA_SOFT_BETA,
            softplus_threshold=sail_kda.PLA_SOFT_THRESHOLD,
            q=q,
            k=k,
            v=v,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            is_kda=False,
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
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        intermediate_states_buffer: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
        cache_steps: int,
        retrieve_parent_token: Optional[torch.Tensor],
        **kwargs,
    ) -> torch.Tensor:
        # PLA does not write the lossless (u, k, g) tuples used by accept-state
        # replay; preserve those buffers even when the state pool is fp32.
        has_tuple_buffers = any(
            kwargs.get(name) is not None
            for name in ("u_states_buffer", "k_states_buffer", "g_states_buffer")
        )
        if (
            has_tuple_buffers
            or self._recurrent_kwargs
            or not sail_kda.recurrent_update_supported(
                bool(kwargs.get("cache_ring", False)),
                ssm_states,
                intermediate_states_buffer,
            )
        ):
            return super().target_verify(
                A_log,
                dt_bias,
                q,
                k,
                v,
                a,
                b,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                intermediate_states_buffer=intermediate_states_buffer,
                intermediate_state_indices=intermediate_state_indices,
                cache_steps=cache_steps,
                retrieve_parent_token=retrieve_parent_token,
                **kwargs,
            )
        return sail_kda.recurrent_update(
            A_log=A_log,
            a=a,
            dt_bias=dt_bias,
            softplus_beta=sail_kda.PLA_SOFT_BETA,
            softplus_threshold=sail_kda.PLA_SOFT_THRESHOLD,
            q=q,
            k=k,
            v=v,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=query_start_loc,
            use_qk_l2norm_in_kernel=True,
            is_kda=False,
            disable_state_update=True,
            intermediate_states_buffer=intermediate_states_buffer,
            intermediate_state_indices=intermediate_state_indices,
            cache_steps=cache_steps,
            retrieve_parent_token=retrieve_parent_token,
        )
