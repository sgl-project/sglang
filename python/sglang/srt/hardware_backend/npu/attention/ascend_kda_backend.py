import logging
from copy import copy
from dataclasses import dataclass
from itertools import accumulate
from typing import Optional

import torch
from sgl_kernel_npu.operators.attention.kda import (
    chunk_kda_fwd,
    fused_kda_gate,
    kda_target_verify,
)
from sgl_kernel_npu.operators.mamba import causal_conv1d

from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.attention.linear.kda_backend import (
    KDAAttnBackend,
    ragged_verify_dense_scatter_indices,
)
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.model_executor.forward_batch_info import ForwardBatch

logger = logging.getLogger(__name__)


def _resolve_cann_recurrent_kda():
    """Resolve CANN's AscendC recurrent_kda operator on Ascend 950 (arch35).

    Kept lazy and arch35-gated so importing this module on Atlas A2/A3 never
    imports the standalone ``cann_ops_transformer`` wheel (which registers
    overlapping Torch schemas with the A3 sgl-kernel-npu bundle).
    """
    if not is_npu_arch35():
        logger.warning(
            "SGLANG_NPU_USE_CANN_RECURRENT_KDA requires Ascend 950 (arch35); "
            "falling back to the Triton KDA decode kernel."
        )
        return None
    try:
        from sgl_kernel_npu.operators.attention.kda import recurrent_kda
    except ImportError:
        try:
            from cann_ops_transformer.ops import recurrent_kda
        except ImportError as exc:
            logger.warning(
                "SGLANG_NPU_USE_CANN_RECURRENT_KDA is set, but recurrent_kda "
                "is unavailable (%s); falling back to the Triton KDA decode "
                "kernel.",
                exc,
            )
            return None
    return recurrent_kda


@dataclass
class _FlashKDAPrefillPlan:
    cu_seqlens: torch.Tensor
    metadata: torch.Tensor
    offsets: list[int]
    chunk_indices: Optional[torch.Tensor] = None
    track_indices: Optional[torch.Tensor] = None


class _AscendKDAExtendKernel:
    """Ascend KDA prefill with slot-indexed SSM state."""

    uses_state_checkpoints: bool = False
    wants_int64_query_start_loc: bool = False

    def __init__(self, use_flash_kda: bool = False):
        self.flash_kda = None
        if use_flash_kda:
            from sgl_kernel_npu.operators.attention.kda import (
                flash_kda,
                flash_kda_metadata,
            )

            self.flash_kda = flash_kda
            self.flash_kda_metadata = flash_kda_metadata

    def _make_flash_plan(self, q, v, query_start_loc, host_lengths):
        # Ordinary extend builds query_start_loc from these same sequence lengths.
        # Other modes retain the device offsets as the source of truth.
        if (
            host_lengths is not None
            and len(host_lengths) == query_start_loc.numel() - 1
        ):
            offsets = list(accumulate(host_lengths, initial=0))
        else:
            offsets = query_start_loc.tolist()
        # FlashKDA TND requires positive sequence lengths and no token padding.
        if (
            len(offsets) < 2
            or offsets[0] != 0
            or offsets[-1] != q.shape[1]
            or any(start >= end for start, end in zip(offsets, offsets[1:]))
        ):
            return None
        # Keep the inputs to the public metadata API for the lifetime of this
        # forward so all matching layers can pass the same schedule.
        # The library can reuse a validated schedule only with versioned buffers.
        # The forward owns these tensors until all its layers have submitted.
        with torch.inference_mode(False):
            cu_seqlens = query_start_loc.to(dtype=torch.int32, copy=True).contiguous()
            metadata = self.flash_kda_metadata(
                cu_seqlens,
                batch_size=len(offsets) - 1,
                nheads_qk=q.shape[2],
                nheads_v=v.shape[2],
                seqlens=q.shape[1],
                layout="TND",
            )
        return _FlashKDAPrefillPlan(cu_seqlens, metadata, offsets)

    def _flash_forward(
        self,
        q,
        k,
        v,
        g,
        beta,
        *,
        A_log,
        dt_bias,
        lower_bound,
        initial_state,
        plan,
        output_h,
        flash_tracking,
    ):
        if flash_tracking is not None and flash_tracking.track_ssm_h_src.numel() == 0:
            # Aligned checkpoints only consume final_state.
            output_h = False
        with torch.inference_mode():
            out, final_state, chunk_states = self.flash_kda(
                q.squeeze(0).contiguous(),
                k.squeeze(0).contiguous(),
                v.squeeze(0).contiguous(),
                g.reshape_as(v).squeeze(0).contiguous(),
                beta.squeeze(0).contiguous(),
                plan.metadata,
                initial_state=initial_state,
                A_log=A_log.reshape(-1).contiguous(),
                dt_bias=dt_bias.reshape(-1).contiguous()
                if dt_bias is not None
                else None,
                cu_seqlens=plan.cu_seqlens,
                scale=k.shape[-1] ** -0.5,
                output_final_state=True,
                return_intermediate_states=output_h,
                use_qk_l2norm_in_kernel=True,
                use_gate_in_kernel=True,
                use_beta_sigmoid_in_kernel=True,
                lower_bound=lower_bound,
                layout="TND",
            )
        if output_h:
            if plan.chunk_indices is None:
                # FlashKDA reserves slots at floor(token_start / 64) + row.
                # SGLang expects a dense sequence-major list of chunk entries.
                offsets = plan.offsets
                indices = [
                    start // 64 + row + chunk
                    for row, (start, end) in enumerate(zip(offsets, offsets[1:]))
                    for chunk in range((end - start + 63) // 64)
                ]
                plan.chunk_indices = torch.tensor(
                    indices, device=q.device, dtype=torch.long
                )
            if flash_tracking is None:
                chunk_states = chunk_states.index_select(0, plan.chunk_indices)
            else:
                # Translate only the requested checkpoint indices once per
                # forward. The tracking helper gathers directly from native H.
                if plan.track_indices is None:
                    plan.track_indices = plan.chunk_indices.index_select(
                        0, flash_tracking.track_ssm_h_src.long()
                    )
                flash_tracking.track_ssm_h_src = plan.track_indices
            chunk_states = chunk_states.unsqueeze(0)
        return out.unsqueeze(0), final_state, chunk_states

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
        A_log: torch.Tensor,
        dt_bias: Optional[torch.Tensor],
        lower_bound: Optional[float] = None,
        return_intermediate_states: bool = False,
        flash_plan_cache: Optional[dict] = None,
        flash_host_lengths: Optional[list[int]] = None,
        flash_tracking=None,
        **kwargs,
    ):
        chunk_size = 64
        plan = None
        if (
            self.flash_kda is not None
            and q.shape[-1] == k.shape[-1] == v.shape[-1] == 128
            and q.dtype == k.dtype == v.dtype == torch.bfloat16
            and v.shape[2] <= 96
            and v.shape[2] % q.shape[2] == 0
            and (lower_bound is None or -5.0 <= lower_bound < 0.0)
            and not torch.npu.is_current_stream_capturing()
        ):
            if flash_plan_cache is None:
                plan = self._make_flash_plan(q, v, query_start_loc, flash_host_lengths)
            else:
                version = (
                    None if query_start_loc.is_inference() else query_start_loc._version
                )
                key = (query_start_loc, version, q.device, q.shape[1:3], v.shape[2])
                if key not in flash_plan_cache:
                    flash_plan_cache[key] = self._make_flash_plan(
                        q, v, query_start_loc, flash_host_lengths
                    )
                plan = flash_plan_cache[key]

        if plan is None:
            # The baseline expects preactivated gates and normalized Q/K.
            if g.ndim == 3:
                g = g.unflatten(-1, (-1, k.shape[-1]))
            g = fused_kda_gate(
                g.flatten(-2).contiguous(),
                A_log,
                k.shape[-1],
                gate_bias=dt_bias,
                lower_bound=lower_bound,
            ).contiguous()
            beta = beta.float().sigmoid().contiguous()
            q = l2norm_fwd(q.contiguous())
            k = l2norm_fwd(k.contiguous())
            v = v.contiguous()
        # chunk_kda_fwd accepts one initial state per logical sequence, while
        # SGLang owns a slot-indexed persistent pool. Gather the active slots in
        # canonical contiguous [N, H, V, K] layout and scatter final_state back.
        num_sequences = query_start_loc.shape[0] - 1
        source_indices = cache_indices[:num_sequences].to(torch.long)
        valid_state_mask = source_indices >= 0
        # Forward metadata may use -1 for a padded request.
        # Slot 0 is a gather placeholder for that padded row; its computed result
        # is irrelevant because padded rows are filtered before state writeback.
        gather_indices = source_indices.clamp_min(0)
        # aclnnIndexSelect can reject a per-layer view's nonzero storage offset on A5.
        initial_state = ssm_states[gather_indices].to(dtype=torch.float32).contiguous()
        if plan is None:
            outputs = chunk_kda_fwd(
                q,
                k,
                v,
                g,
                beta,
                scale=k.shape[-1] ** -0.5,
                initial_state=initial_state,
                output_final_state=True,
                cu_seqlens=query_start_loc.to(dtype=torch.int64).contiguous(),
                chunk_size=chunk_size,
                layout="BSND",
                safe_gate=False,
                use_gate_in_kernel=False,
                state_v_first=True,
                output_h=return_intermediate_states,
            )
            out, final_state, chunk_states = outputs[0], outputs[1], outputs[10]
        else:
            out, final_state, chunk_states = self._flash_forward(
                q,
                k,
                v,
                g,
                beta,
                A_log=A_log,
                dt_bias=dt_bias,
                lower_bound=lower_bound,
                initial_state=initial_state,
                plan=plan,
                output_h=return_intermediate_states,
                flash_tracking=flash_tracking,
            )
        valid_positions = valid_state_mask.nonzero(as_tuple=False).flatten()
        ssm_states.index_copy_(
            0,
            source_indices.index_select(0, valid_positions),
            final_state.index_select(0, valid_positions).to(dtype=ssm_states.dtype),
        )

        if return_intermediate_states:
            return out, chunk_states
        return out


class AscendKDAAttnBackend(KDAAttnBackend):
    """Ascend implementation of Kimi Delta Attention.

    The model, scheduler, metadata, and non-operator control flow stay in the
    shared KDA backend. This class contains only the layout and operator
    differences required by Ascend.

    Conv states use the GDN-style [layers, pool, window, channels] layout
    (transposed from the shared KDA backend's [channels, window]). The
    speculative window is extended by draft_tokens - 1 so that verify
    writes all draft token conv states directly into conv_states; after
    verify, conv_state_rollback reverts unaccepted tokens. This replaces
    the previous intermediate_conv_window snapshot + scatter scheme.
    """

    supports_speculative_conv_state_snapshots: bool = False
    _cann_recurrent_kda = None
    _logged_cann_recurrent_fallback: bool = False

    def __init__(self, model_runner):
        super().__init__(model_runner)
        # The NPU pool is allocated as [layers, pool, window, channels]
        # (transposed from the shared KDA [channels, window]). Expose the
        # transposed shape so _init_track_conv_indices reads
        # conv_states_shape[-1] as the conv window length.
        conv_pool_shape = model_runner.req_to_token_pool.mamba_pool.mamba_cache.conv[
            0
        ].shape
        self.conv_states_shape = torch.Size(
            (
                *conv_pool_shape[:-2],
                conv_pool_shape[-1],
                conv_pool_shape[-2],
            )
        )
        self.kernel_dispatcher.extend_kernel = _AscendKDAExtendKernel(
            use_flash_kda=envs.SGLANG_NPU_FLASH_KDA.get()
        )
        if envs.SGLANG_NPU_USE_CANN_RECURRENT_KDA.get():
            self._cann_recurrent_kda = _resolve_cann_recurrent_kda()
            if self._cann_recurrent_kda is not None:
                logger.info("Ascend KDA decode: CANN AscendC recurrent_kda enabled.")

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch):
        # Warmup and capture share one metadata object; drop any cached decode
        # padding mask so graph capture records its own against the static
        # query_start_loc buffer.
        super().init_forward_metadata_in_graph(forward_batch)
        metadata = self.forward_metadata
        if metadata is not None:
            metadata.ascend_kda_decode_pad_mask = None

    def _get_conv_weights_t(
        self, layer: RadixLinearAttention, dtype: torch.dtype
    ) -> torch.Tensor:
        """Transposed conv weights [width, dim], cached on the layer.

        The NPU causal_conv1d CANN op expects weight as [width, dim]
        (transposed from layer.conv_weights [dim, width]) and requires
        weight dtype to match the input. KDA keeps conv_weights in FP32
        while inputs/conv_states are BF16, so the cached FP32 transpose is
        cast to the caller's dtype here.
        """
        w = getattr(layer, "_conv_weights_t", None)
        if w is None:
            w = layer.conv_weights.transpose(0, 1).contiguous().to(dtype)
            layer._conv_weights_t = w
        return w

    def forward_decode(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        """Run KDA decode against the native channel-first Ascend cache."""
        assert isinstance(mixed_qkv, torch.Tensor)
        layer_cache = self.state_layer_cache(layer.layer_id)
        conv_states = layer_cache.conv[0]
        ssm_states = layer_cache.temporal
        query_start_loc = self.forward_metadata.query_start_loc
        cache_indices = self.forward_metadata.mamba_cache_indices

        # setting activation_mode to 1 means using SiLU activation after conv.
        qkv = causal_conv1d(
            mixed_qkv.contiguous(),
            self._get_conv_weights_t(layer, mixed_qkv.dtype),
            conv_states=conv_states,
            bias=layer.bias,
            query_start_loc=query_start_loc,
            cache_indices=cache_indices,
            activation_mode=1,
            pad_slot_id=-1,
            run_mode=1,
        )

        if self.kernel_dispatcher.supports_packed_decode:
            assert qkv.shape[0] == cache_indices.shape[0], (
                "KDA packed decode requires one token per sequence (T=1): "
                f"got {qkv.shape[0]} tokens for {cache_indices.shape[0]} requests."
            )
            core_attn_out = self.kernel_dispatcher.packed_decode(
                mixed_qkv=qkv,
                a=a,
                b=b,
                A_log=layer.A_log,
                dt_bias=layer.dt_bias,
                scale=layer.head_k_dim**-0.5,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                num_v_heads=layer.num_v_heads,
                head_v_dim=layer.head_v_dim,
                lower_bound=layer.lower_bound,
                replayssm_d=layer_cache.replayssm_d,
                replayssm_k=layer_cache.replayssm_k,
                replayssm_g=layer_cache.replayssm_g,
                replayssm_write_pos=getattr(
                    self.forward_metadata, "replayssm_write_pos", None
                ),
                replayssm_force_flush=getattr(
                    self.forward_metadata, "replayssm_force_flush", None
                ),
            )
        else:
            q, k, v = qkv.split([layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)
            q = q.unflatten(-1, (-1, layer.head_q_dim)).unsqueeze(0)
            k = k.unflatten(-1, (-1, layer.head_k_dim)).unsqueeze(0)
            v = v.unflatten(-1, (-1, layer.head_v_dim)).unsqueeze(0)
            if self._can_use_cann_recurrent_kda(
                layer=layer,
                q=q,
                k=k,
                v=v,
                a=a,
                b=b,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
            ):
                core_attn_out = self._forward_decode_cann_recurrent_kda(
                    layer=layer,
                    q=q,
                    k=k,
                    v=v,
                    a=a,
                    b=b,
                    ssm_states=ssm_states,
                    cache_indices=cache_indices,
                    query_start_loc=query_start_loc,
                )
            else:
                if (
                    self._cann_recurrent_kda is not None
                    and not self._logged_cann_recurrent_fallback
                ):
                    self._logged_cann_recurrent_fallback = True
                    logger.warning(
                        "Ascend KDA decode: falling back to Triton because "
                        "inputs did not satisfy recurrent_kda constraints "
                        "(q=%s/%s, v=%s/%s, state=%s/%s stride=%s, "
                        "lower_bound=%s).",
                        tuple(q.shape),
                        q.dtype,
                        tuple(v.shape),
                        v.dtype,
                        tuple(ssm_states.shape),
                        ssm_states.dtype,
                        ssm_states.stride(),
                        layer.lower_bound,
                    )
                core_attn_out = self.kernel_dispatcher.decode(
                    q=q,
                    k=k,
                    v=v,
                    a=a,
                    b=b,
                    A_log=layer.A_log,
                    dt_bias=layer.dt_bias,
                    ssm_states=ssm_states,
                    cache_indices=cache_indices,
                    query_start_loc=query_start_loc,
                    lower_bound=layer.lower_bound,
                )

        self.track_mamba_state_decode(
            forward_batch,
            conv_states,
            ssm_states,
            cache_indices,
            layer.layer_id,
        )
        return core_attn_out

    def _can_use_cann_recurrent_kda(
        self,
        *,
        layer: RadixLinearAttention,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: Optional[torch.Tensor],
        query_start_loc: Optional[torch.Tensor],
    ) -> bool:
        """Check whether inputs satisfy aclnnRecurrentKda's runtime contract."""
        if self._cann_recurrent_kda is None:
            return False
        t = q.shape[1]
        num_k_heads = q.shape[2]
        num_v_heads = v.shape[2]
        if (
            t <= 0
            or q.shape != k.shape
            or q.shape[-1] != 128
            or v.shape[-1] != 128
            or num_k_heads <= 0
            or num_v_heads <= 0
            or num_k_heads > 256
            or num_v_heads > 256
            or num_v_heads % num_k_heads != 0
        ):
            return False
        if (
            q.dtype != torch.bfloat16
            or k.dtype != torch.bfloat16
            or v.dtype != torch.bfloat16
            or a.dtype not in (torch.float32, torch.bfloat16, torch.float16)
            or b.dtype not in (torch.float32, torch.bfloat16, torch.float16)
            or ssm_states.dtype not in (torch.bfloat16, torch.float32)
        ):
            return False
        if a.numel() != t * num_v_heads * 128 or b.numel() != t * num_v_heads:
            return False
        if (
            ssm_states.ndim != 4
            or ssm_states.shape[1:] != (num_v_heads, 128, 128)
            or ssm_states.stride(-1) != 1
            or ssm_states.stride(-2) != 128
        ):
            return False
        if (
            query_start_loc is None
            or cache_indices is None
            or query_start_loc.ndim != 1
            or cache_indices.ndim != 1
            or query_start_loc.shape[0] != t + 1
            or cache_indices.shape[0] < t
            or query_start_loc.dtype not in (torch.int32, torch.int64)
            or cache_indices.dtype not in (torch.int32, torch.int64)
        ):
            return False
        if (
            layer.A_log is None
            or layer.A_log.dtype != torch.float32
            or layer.A_log.numel() != num_v_heads
        ):
            return False
        if layer.dt_bias is not None and (
            layer.dt_bias.dtype != torch.float32
            or layer.dt_bias.numel() != num_v_heads * 128
        ):
            return False
        if layer.lower_bound is not None and not (-5.0 <= layer.lower_bound < 0.0):
            return False
        return True

    def _get_decode_pad_token_mask(
        self, num_tokens: int, query_start_loc: torch.Tensor
    ) -> torch.Tensor:
        """Per-forward [1, T, 1, 1] bool mask for padded tail tokens.

        aclnnRecurrentKda leaves output rows past ``cu_seqlens[-1]``
        uninitialized. Building the mask once on layer 0 and reusing it across
        all layers avoids repeating arange+ge inside every layer of an
        NPUGraph.
        """
        metadata = self.forward_metadata
        version = None if query_start_loc.is_inference() else query_start_loc._version
        cached = getattr(metadata, "ascend_kda_decode_pad_mask", None)
        if (
            cached is not None
            and cached[0] is query_start_loc
            and cached[1] == version
            and cached[2] == num_tokens
        ):
            return cached[3]
        token_ids = torch.arange(
            num_tokens,
            dtype=query_start_loc.dtype,
            device=query_start_loc.device,
        )
        pad_mask = (token_ids >= query_start_loc[-1]).view(1, num_tokens, 1, 1)
        if metadata is not None:
            metadata.ascend_kda_decode_pad_mask = (
                query_start_loc,
                version,
                num_tokens,
                pad_mask,
            )
        return pad_mask

    def _forward_decode_cann_recurrent_kda(
        self,
        *,
        layer: RadixLinearAttention,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
    ) -> torch.Tensor:
        """Run decode through CANN's AscendC recurrent KDA kernel.

        Under NPUGraph padding, ``_replay_metadata`` places ``-1`` pad slots
        only on trailing requests whose ``query_start_loc`` span is empty;
        ``recurrent_kda`` skips empty sequences before reading
        ``ssm_state_indices``, but leaves their output rows uninitialized.
        We zero those tail rows afterward to match the Triton decode kernel.
        """
        t = q.shape[1]
        num_v_heads = v.shape[2]
        head_k_dim = k.shape[-1]
        gate = a.reshape(1, t, num_v_heads, head_k_dim).contiguous()
        beta = b.reshape(1, t, num_v_heads).contiguous()
        a_log = layer.A_log.reshape(-1).contiguous()
        dt_bias = (
            layer.dt_bias.reshape(-1).contiguous()
            if layer.dt_bias is not None
            else None
        )
        out, _ = self._cann_recurrent_kda(
            q,
            k,
            v,
            gate,
            beta,
            ssm_states,
            cu_seqlens=query_start_loc,
            ssm_state_indices=cache_indices[:t],
            A_log=a_log,
            dt_bias=dt_bias,
            layout="BSND",
            scale=head_k_dim**-0.5,
            output_final_state=False,
            inplace_final_state=True,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
            safe_gate=layer.lower_bound is not None,
            lower_bound=layer.lower_bound,
            state_v_first=True,
        )
        pad_mask = self._get_decode_pad_token_mask(t, query_start_loc)
        out.masked_fill_(pad_mask, 0)
        return out

    def forward_extend(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        """Run Ascend prefill without changing the shared KDA backend."""
        assert isinstance(mixed_qkv, torch.Tensor)
        if forward_batch.forward_mode.is_target_verify():
            return self._forward_target_verify(layer, forward_batch, mixed_qkv, a, b)

        query_start_loc = self.forward_metadata.query_start_loc
        cache_indices = self.forward_metadata.mamba_cache_indices
        cache = self.state_layer_cache(layer.layer_id)
        conv_states = cache.conv[0]
        ssm_states = cache.temporal

        if forward_batch.extend_prefix_lens is None:
            raise RuntimeError(
                "extend_prefix_lens cannot be None in non-TARGET_VERIFY mode."
            )
        has_initial_state = forward_batch.extend_prefix_lens > 0

        if self.forward_metadata.has_mamba_track_mask:
            mixed_qkv_to_track = mixed_qkv[self.forward_metadata.track_conv_indices]
            conv_states[self.forward_metadata.conv_states_mask_indices] = (
                mixed_qkv_to_track
            )

        kernel_size = layer.conv_weights.shape[-1]
        conv_states_for_prefill = conv_states[:, -(kernel_size - 1) :, :].contiguous()
        mixed_qkv = causal_conv1d(
            mixed_qkv.contiguous(),
            self._get_conv_weights_t(layer, mixed_qkv.dtype),
            conv_states=conv_states_for_prefill,
            bias=layer.bias,
            query_start_loc=query_start_loc,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            activation_mode=1,
            pad_slot_id=-1,
            run_mode=0,
        )
        conv_states[:, -(kernel_size - 1) :, :] = conv_states_for_prefill
        q, k, v = mixed_qkv.split([layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)
        q = q.unflatten(-1, (-1, layer.head_q_dim)).unsqueeze(0)
        k = k.unflatten(-1, (-1, layer.head_k_dim)).unsqueeze(0)
        v = v.unflatten(-1, (-1, layer.head_v_dim)).unsqueeze(0)
        track_ssm = self.forward_metadata.has_mamba_track_mask
        tracking = self.forward_metadata
        flash_plan_cache = None
        if self.kernel_dispatcher.extend_kernel.flash_kda is not None:
            # ForwardMetadata is replaced for each forward. Keep only the
            # schedule here; the SSM values still come from each layer's pool.
            flash_plan_cache = getattr(
                self.forward_metadata, "ascend_flash_kda_plans", None
            )
            if flash_plan_cache is None:
                flash_plan_cache = {}
                self.forward_metadata.ascend_flash_kda_plans = flash_plan_cache
            if track_ssm:
                # FlashKDA remaps chunk indices on a layer-local copy. Other
                # backends and layers still expect the original dense indices.
                tracking = copy(self.forward_metadata)

        core_attn_out = self.kernel_dispatcher.extend(
            q=q,
            k=k,
            v=v,
            g=a,
            beta=b,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            lower_bound=layer.lower_bound,
            extend_seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
            is_spec_decode=forward_batch.forward_mode.is_draft_extend_v2(),
            return_intermediate_states=track_ssm,
            flash_plan_cache=flash_plan_cache,
            flash_tracking=(
                tracking if track_ssm and flash_plan_cache is not None else None
            ),
            flash_host_lengths=(
                forward_batch.extend_seq_lens_cpu
                if flash_plan_cache is not None
                and forward_batch.forward_mode.is_extend_without_speculative()
                and forward_batch.tbo_parent_token_range is None
                else None
            ),
            track_ssm_h_src=(
                self.forward_metadata.track_ssm_h_src if track_ssm else None
            ),
        )

        if track_ssm:
            core_attn_out, h = core_attn_out
            self._track_mamba_state_extend(forward_batch, h, ssm_states, tracking)
        return core_attn_out

    def _forward_target_verify(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
    ) -> torch.Tensor:
        """Run fixed-width DSpark verify with Ascend-native state snapshots."""
        metadata = self.forward_metadata
        seq_len = mixed_qkv.shape[0]
        query_start_loc = metadata.query_start_loc
        cache_indices = metadata.mamba_cache_indices

        cache = self.state_layer_cache(layer.layer_id)
        intermediate_state = cache.intermediate_ssm
        if intermediate_state is None:
            raise RuntimeError(
                "Ascend KDA target verify requires speculative Mamba scratch."
            )

        draft_token_num = forward_batch.spec_info.draft_token_num
        batch_size = query_start_loc.shape[0] - 1
        num_dense_tokens = batch_size * draft_token_num
        ragged_layout = forward_batch.ragged_verify_layout
        if ragged_layout is None and seq_len == num_dense_tokens:
            dense_token_indices = None
            dense_qkv = mixed_qkv.view(batch_size, draft_token_num, -1)
            dense_a = a
            dense_b = b
        else:
            dense_token_indices = ragged_verify_dense_scatter_indices(
                query_start_loc=query_start_loc,
                seq_len=seq_len,
                draft_token_num=draft_token_num,
            )
            dense_qkv = self._scatter_tokens_to_dense(
                mixed_qkv, dense_token_indices, num_dense_tokens
            ).view(batch_size, draft_token_num, -1)
            dense_a = self._scatter_gate_to_dense(
                a, dense_token_indices, num_dense_tokens
            )
            dense_b = self._scatter_gate_to_dense(
                b, dense_token_indices, num_dense_tokens
            )

        intermediate_indices = self.verify_intermediate_state_indices[:batch_size]
        conv_states = cache.conv[0]
        num_accepted_tokens = torch.full(
            (batch_size,),
            draft_token_num,
            dtype=torch.int32,
            device=mixed_qkv.device,
        )
        dense_query_start_loc = torch.arange(
            0,
            num_dense_tokens + 1,
            step=draft_token_num,
            dtype=torch.int32,
            device=mixed_qkv.device,
        )
        processed_qkv = causal_conv1d(
            dense_qkv.reshape(num_dense_tokens, -1).contiguous(),
            self._get_conv_weights_t(layer, mixed_qkv.dtype),
            conv_states=conv_states,
            bias=layer.bias,
            query_start_loc=dense_query_start_loc,
            cache_indices=cache_indices[:batch_size],
            num_accepted_tokens=num_accepted_tokens,
            activation_mode=1,
            pad_slot_id=-1,
            run_mode=1,
        )
        q, k, v = processed_qkv.split([layer.q_dim, layer.k_dim, layer.v_dim], dim=-1)
        q = q.unflatten(-1, (-1, layer.head_q_dim)).unsqueeze(0)
        k = k.unflatten(-1, (-1, layer.head_k_dim)).unsqueeze(0)
        v = v.unflatten(-1, (-1, layer.head_v_dim)).unsqueeze(0)

        # Activate the forget gate and beta in FP32 before entering the
        # recurrent kernel to match the checkpoint's verify contract.
        # This stays in the Ascend backend so shared/GPU model code is unchanged.
        if dense_a.ndim == 3:
            dense_a = dense_a.unflatten(-1, (-1, layer.head_k_dim))
        preactivated_a = fused_kda_gate(
            dense_a.flatten(-2).contiguous(),
            layer.A_log,
            layer.head_k_dim,
            gate_bias=layer.dt_bias,
            lower_bound=layer.lower_bound,
        )
        preactivated_b = dense_b.float().sigmoid()
        out = kda_target_verify(
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            q=q,
            k=k,
            v=v,
            a=preactivated_a,
            b=preactivated_b,
            initial_state_source=cache.temporal,
            initial_state_indices=cache_indices[:batch_size],
            intermediate_states_buffer=intermediate_state,
            intermediate_state_indices=intermediate_indices,
            cache_steps=draft_token_num,
            gates_are_preactivated=True,
        )
        if dense_token_indices is None:
            return out
        padded_out = out.new_zeros(1, num_dense_tokens + 1, *out.shape[2:])
        padded_out[:, :num_dense_tokens] = out
        return padded_out[:, dense_token_indices]

    @staticmethod
    def _scatter_tokens_to_dense(
        value: torch.Tensor,
        dense_token_indices: torch.Tensor,
        num_dense_tokens: int,
    ) -> torch.Tensor:
        dense = value.new_zeros((num_dense_tokens + 1, *value.shape[1:]))
        dense.index_copy_(0, dense_token_indices, value)
        return dense[:num_dense_tokens]

    @classmethod
    def _scatter_gate_to_dense(
        cls,
        value: torch.Tensor,
        dense_token_indices: torch.Tensor,
        num_dense_tokens: int,
    ) -> torch.Tensor:
        has_leading_singleton = value.ndim >= 2 and value.shape[0] == 1
        token_value = value.squeeze(0) if has_leading_singleton else value
        dense = cls._scatter_tokens_to_dense(
            token_value, dense_token_indices, num_dense_tokens
        )
        return dense.unsqueeze(0) if has_leading_singleton else dense


class AscendKDAHybridLinearAttnBackend:
    """KDA-specific hybrid backend with strided destination state mover.

    ``AscendHybridLinearAttnBackend`` uses ``move_intermediate_cache`` which
    assumes a contiguous destination layout. KDA's temporal SSM state on NPU
    is transposed (-1, -2) and requires the strided variant
    ``move_intermediate_cache_kda`` to preserve correct (V, K) indexing.

    This class overrides only ``update_mamba_state_after_mtp_verify`` to
    substitute the KDA-aware mover; the rest of the hybrid behaviour is
    inherited unchanged.
    """

    def __new__(cls, *args, **kwargs):
        # Delay importing AscendHybridLinearAttnBackend to avoid circular deps.
        from sglang.srt.hardware_backend.npu.attention.ascend_hybrid_linear_attn_backend import (
            AscendHybridLinearAttnBackend as _Base,
        )

        # Dynamically create a subclass of _Base with our override.
        class _AscendKDAHybrid(_Base):
            def update_mamba_state_after_mtp_verify(
                self,
                last_correct_step_indices,
                mamba_track_indices,
                mamba_steps_to_track,
                model,
                req_pool_indices=None,
                state_slots=None,
            ):
                from sgl_kernel_npu.operators.mamba import (
                    conv_state_rollback,
                    move_intermediate_cache_kda,
                    speculative_state_scatter,
                )

                del req_pool_indices
                request_number = last_correct_step_indices.shape[0]

                if state_slots is None:
                    state_slots = self.forward_state_slots(
                        request_number, mamba_track_indices
                    )
                state_indices_tensor = state_slots.working[:request_number]
                # Checkpoints go to the slots the same forward resolved.
                if mamba_track_indices is not None:
                    assert state_slots.track is not None
                    mamba_track_indices = state_slots.track[:request_number]

                mamba_caches = self.linear_attn_backend.state_pool.get_speculative_mamba2_params_all_layers()

                conv_states = mamba_caches.conv[0]
                ssm_states = mamba_caches.temporal
                intermediate_state_cache = mamba_caches.intermediate_ssm
                dst_indices_tensor = state_indices_tensor.to(torch.int32)
                src_indices_tensor = torch.arange(
                    dst_indices_tensor.shape[0],
                    device=dst_indices_tensor.device,
                    dtype=torch.int32,
                )
                last_steps = last_correct_step_indices.to(torch.int32)

                move_intermediate_cache_kda(
                    ssm_states,
                    intermediate_state_cache,
                    dst_indices_tensor,
                    src_indices_tensor,
                    last_steps,
                    h_block_size=1,
                )
                draft_token_num = intermediate_state_cache.shape[2]
                has_conv_snapshots = getattr(
                    self.linear_attn_backend,
                    "supports_speculative_conv_state_snapshots",
                    False,
                )
                if has_conv_snapshots:
                    intermediate_conv_window_cache = (
                        mamba_caches.intermediate_conv_window[0]
                    )
                    speculative_state_scatter(
                        conv_states,
                        intermediate_conv_window_cache,
                        dst_indices_tensor,
                        src_indices_tensor,
                        last_steps,
                    )
                if mamba_track_indices is not None:
                    assert mamba_steps_to_track is not None
                    mamba_track_indices = mamba_track_indices.to(torch.int32)
                    mamba_steps_to_track = mamba_steps_to_track.to(torch.int32)

                    move_intermediate_cache_kda(
                        ssm_states,
                        intermediate_state_cache,
                        mamba_track_indices,
                        src_indices_tensor,
                        mamba_steps_to_track,
                        h_block_size=1,
                    )

                    if has_conv_snapshots:
                        speculative_state_scatter(
                            conv_states,
                            intermediate_conv_window_cache,
                            mamba_track_indices,
                            src_indices_tensor,
                            mamba_steps_to_track,
                        )
                    else:
                        # No-op self-copy for non-tracked entries so we never run
                        # bool-mask indexing (aten::nonzero) or a host numel check.
                        track_mask = mamba_steps_to_track >= 0
                        src_slots = torch.where(
                            track_mask, dst_indices_tensor, mamba_track_indices
                        )
                        conv_states[:, mamba_track_indices] = conv_states[:, src_slots]

                if not has_conv_snapshots:
                    if dst_indices_tensor.numel() > 0:
                        conv_state_rollback(
                            conv_states,
                            dst_indices_tensor,
                            last_steps,
                            draft_token_num,
                        )

                    if (
                        mamba_track_indices is not None
                        and mamba_track_indices.numel() > 0
                    ):
                        conv_state_rollback(
                            conv_states,
                            mamba_track_indices,
                            mamba_steps_to_track,
                            draft_token_num,
                        )

                return

        return _AscendKDAHybrid(*args, **kwargs)
