from itertools import accumulate
from typing import Optional, Tuple, Union

import torch
import torch_npu
from sgl_kernel_npu.operators.attention.gdn import (
    chunk_gated_delta_rule,
    fused_gdn_gating,
    fused_gdn_gating_without_sigmoid,
    recurrent_gated_delta_rule,
)
from sgl_kernel_npu.operators.attention.gdn.gdn_utils import prepare_chunk_indices
from sgl_kernel_npu.operators.norm import l2norm_fwd

from sglang.srt.hardware_backend.npu.attention.ascend_hybrid_linear_attn_backend import (
    AscendMambaAttnBackendBase,
)
from sglang.srt.layers.attention.linear.gdn_backend import GDNKernelDispatcher
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.speculative.eagle_info import EagleDraftInput, EagleVerifyInput


class AscendGDNAttnBackend(AscendMambaAttnBackendBase):
    # Prefill kernels consume device offsets and never read logical_num_tokens.
    needs_logical_num_tokens = False

    def __init__(self, model_runner: ModelRunner):
        super().__init__(model_runner)
        self.conv_states_shape = torch.Size(
            (
                *model_runner.req_to_token_pool.mamba_pool.mamba_cache.conv[0].shape[
                    :-2
                ],
                model_runner.req_to_token_pool.mamba_pool.mamba_cache.conv[0].shape[-1],
                model_runner.req_to_token_pool.mamba_pool.mamba_cache.conv[0].shape[-2],
            )
        )
        backends = model_runner.linear_attn_backends
        decode_backend = backends.decode
        prefill_backend = backends.prefill
        self.kernel_dispatcher = GDNKernelDispatcher(decode_backend, prefill_backend)

    def _prepare_mamba_track_metadata(
        self, forward_batch: ForwardBatch, *, use_host_metadata: bool = False
    ):
        metadata = self.forward_metadata
        if not metadata.has_mamba_track_mask:
            return

        # Prefill metadata already selects these rows for the convolution inputs.
        track_rows = metadata.mamba_track_mask_indices if use_host_metadata else None
        if track_rows is None:
            mask = forward_batch.mamba_prefill_track_mask_cpu
            device_mask = forward_batch.mamba_track_mask
            if (
                use_host_metadata
                and mask is not None
                and len(mask) == device_mask.numel()
                and forward_batch.tbo_parent_token_range is None
            ):
                rows = [position for position, track in enumerate(mask) if track]
                track_rows = self._track_indices_to_device(rows)
            else:
                track_rows = device_mask.nonzero(as_tuple=True)[0]
        track_slots = forward_batch.mamba_track_indices
        metadata.conv_states_mask_indices = track_slots.index_select(0, track_rows)

    def prepare_gdn_inputs(
        self,
        bs: int,
        forward_mode: ForwardMode,
        spec_info: Optional[Union[EagleDraftInput, EagleVerifyInput]],
        *,
        forward_batch: Optional[ForwardBatch] = None,
    ):
        cache_indices = self.forward_metadata.mamba_cache_indices
        self.num_accept_tokens = torch.ones(
            [bs], dtype=torch.int32, device=cache_indices.device
        )
        self.actual_seq_lengths = torch.ones(
            [bs], dtype=torch.int32, device=cache_indices.device
        )
        if forward_mode.is_target_verify():
            seq_len = spec_info.draft_token_num
            self.actual_seq_lengths = self.actual_seq_lengths * seq_len
            # indices
            self.ssm_state_indices = torch.arange(
                cache_indices.shape[0] * seq_len,
                dtype=torch.int32,
                device=cache_indices.device,
            )
        else:
            self.ssm_state_indices = cache_indices
        if forward_mode.is_prefill():
            self.actual_seq_lengths = torch.diff(
                self.forward_metadata.query_start_loc
            ).to(torch.int32)

        # The FLA launcher consumes host int arrays. Prepare them once per
        # forward, rather than synchronizing the same sequence boundaries in
        # every GDN layer. Decode and target verify keep their existing paths.
        self.fla_cu_seqlens = None
        self.fla_chunk_indices = None
        self.fla_empty_seq_indices = None
        if forward_mode.is_prefill() and not forward_mode.is_target_verify():
            query_start_loc = self.forward_metadata.query_start_loc
            lengths = (
                forward_batch.extend_seq_lens_cpu
                if forward_batch is not None
                else None
            )
            if (
                lengths is not None
                and len(lengths) == query_start_loc.numel() - 1
                and getattr(forward_batch, "tbo_parent_token_range", None) is None
            ):
                # The eager scheduler already owns the live lengths. FLA 26.10
                # takes host arrays, so derive them directly from that batch.
                self.fla_cu_seqlens = (0, *accumulate(lengths))
            else:
                self.fla_cu_seqlens = tuple(
                    query_start_loc.to(device="cpu", dtype=torch.int64).tolist()
                )
            self.fla_chunk_indices = tuple(
                index
                for seq, (begin, end) in enumerate(
                    zip(self.fla_cu_seqlens, self.fla_cu_seqlens[1:])
                )
                for chunk in range((end - begin + 63) // 64)
                for index in (seq, chunk)
            )
            empty_sequences = [
                seq
                for seq, (begin, end) in enumerate(
                    zip(self.fla_cu_seqlens, self.fla_cu_seqlens[1:])
                )
                if begin == end
            ]
            if empty_sequences:
                self.fla_empty_seq_indices = torch.tensor(
                    empty_sequences, dtype=torch.int64, device=cache_indices.device
                )

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        if forward_batch.forward_mode.is_draft_extend_v2():
            return
        super().init_forward_metadata_out_graph(forward_batch, in_capture=in_capture)
        self.prepare_gdn_inputs(
            forward_batch.batch_size,
            forward_batch.forward_mode,
            forward_batch.spec_info,
        )
        self._prepare_mamba_track_metadata(forward_batch)
        self.graph_mode = True

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        if forward_batch.forward_mode.is_draft_extend_v2():
            return
        super().init_forward_metadata(forward_batch)
        self.prepare_gdn_inputs(
            forward_batch.batch_size,
            forward_batch.forward_mode,
            forward_batch.spec_info,
            forward_batch=forward_batch,
        )
        self._prepare_mamba_track_metadata(forward_batch, use_host_metadata=True)
        self.graph_mode = False

    def _get_conv_weights_t(self, layer: RadixLinearAttention) -> torch.Tensor:
        w = getattr(layer, "_conv_weights_t", None)
        if w is None:
            w = layer.conv_weights.transpose(0, 1).contiguous()
            layer._conv_weights_t = w
        return w

    def forward_decode(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        layer_cache = self.state_layer_cache(layer.layer_id)
        conv_states = layer_cache.conv[0]
        ssm_states = layer_cache.temporal
        query_start_loc = self.forward_metadata.query_start_loc
        cache_indices = self.forward_metadata.mamba_cache_indices

        assert isinstance(mixed_qkv, torch.Tensor)
        mixed_qkv = torch.ops.npu.causal_conv1d(
            mixed_qkv,
            self._get_conv_weights_t(layer),
            conv_states=conv_states,
            bias=layer.bias,
            query_start_loc=query_start_loc,
            cache_indices=cache_indices,
            activation_mode=1,
            pad_slot_id=-1,
            run_mode=1,
        )

        query, key, value = torch.split(
            mixed_qkv,
            [layer.q_dim, layer.k_dim, layer.v_dim],
            dim=-1,
        )
        bs = forward_batch.batch_size
        query = query.view(1, bs, layer.num_q_heads, layer.head_q_dim)
        key = key.view(1, bs, layer.num_k_heads, layer.head_k_dim)
        value = value.view(1, bs, layer.num_v_heads, layer.head_v_dim)

        core_attn_out = self.kernel_dispatcher.decode(
            q=query,
            k=key,
            v=value,
            a=a,
            b=b,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
        )

        self._track_mamba_state_decode(
            forward_batch, conv_states, ssm_states, cache_indices
        )
        return core_attn_out

    def forward_extend(
        self,
        layer: RadixLinearAttention,
        forward_batch: ForwardBatch,
        mixed_qkv: Union[torch.Tensor, Tuple[torch.Tensor, ...]],
        a: torch.Tensor,
        b: torch.Tensor,
        **kwargs,
    ):
        assert isinstance(mixed_qkv, torch.Tensor)
        seq_len = mixed_qkv.shape[0]
        is_target_verify = forward_batch.forward_mode.is_target_verify()
        forward_metadata = self.forward_metadata

        query_start_loc = forward_metadata.query_start_loc
        cache_indices = forward_metadata.mamba_cache_indices
        retrieve_next_token = forward_metadata.retrieve_next_token
        retrieve_next_sibling = forward_metadata.retrieve_next_sibling
        retrieve_parent_token = forward_metadata.retrieve_parent_token

        mamba_cache_params = self.state_layer_cache(layer.layer_id)
        conv_states = mamba_cache_params.conv[0]
        ssm_states = mamba_cache_params.temporal
        if is_target_verify:
            assert isinstance(mamba_cache_params, MambaPool.SpeculativeState)
            intermediate_state_cache = mamba_cache_params.intermediate_ssm
            intermediate_conv_window_cache = (
                mamba_cache_params.intermediate_conv_window[0]
            )
            has_initial_states = torch.ones(
                seq_len // forward_batch.spec_info.draft_token_num,
                dtype=torch.bool,
                device=forward_batch.input_ids.device,
            )
        else:
            has_initial_states = forward_batch.extend_prefix_lens > 0
        if is_target_verify:
            num_token_padding = mixed_qkv.shape[0]
            if (
                not self.graph_mode
                and forward_batch.global_num_token_non_padded_cpu != num_token_padding
            ):
                mixed_qkv = mixed_qkv[: forward_batch.global_num_token_non_padded_cpu]
                a = a[: forward_batch.global_num_token_non_padded_cpu]
                b = b[: forward_batch.global_num_token_non_padded_cpu]
                seq_len = forward_batch.global_num_token_non_padded_cpu

            batch_size = cache_indices.shape[0]
            draft_token_num = forward_batch.spec_info.draft_token_num
            num_accepted_tokens = torch.full(
                (batch_size,),
                draft_token_num,
                dtype=torch.int32,
                device=mixed_qkv.device,
            )
            mixed_qkv = torch.ops.npu.causal_conv1d(
                mixed_qkv,
                self._get_conv_weights_t(layer),
                conv_states=conv_states,
                bias=layer.bias,
                query_start_loc=query_start_loc,
                cache_indices=cache_indices,
                num_accepted_tokens=num_accepted_tokens,
                activation_mode=1,
                pad_slot_id=-1,
                run_mode=1,
            )
        else:
            if forward_metadata.has_mamba_track_mask:
                mixed_qkv_to_track = mixed_qkv[forward_metadata.track_conv_indices]
                conv_states[forward_metadata.conv_states_mask_indices] = (
                    mixed_qkv_to_track
                )
            kernel_size = layer.conv_weights.shape[-1]
            conv_states_for_prefill = conv_states[
                :, -(kernel_size - 1) :, :
            ].contiguous()
            mixed_qkv = torch.ops.npu.causal_conv1d(
                mixed_qkv,
                self._get_conv_weights_t(layer),
                conv_states=conv_states_for_prefill,
                bias=layer.bias,
                query_start_loc=query_start_loc,
                cache_indices=cache_indices,
                has_initial_state=has_initial_states,
                activation_mode=1,
                pad_slot_id=-1,
                run_mode=0,
            )
            conv_states[:, -(kernel_size - 1) :, :] = conv_states_for_prefill
        if is_target_verify:
            g, beta = fused_gdn_gating_without_sigmoid(layer.A_log, a, b, layer.dt_bias)
            beta = beta.unsqueeze(0)
            num_heads, head_k_dim = layer.num_q_heads, layer.head_q_dim
            num_value_heads, head_v_dim = layer.num_v_heads, layer.head_v_dim

            mixed_qkv_last_dim = mixed_qkv.shape[-1]

            mixed_qkv = mixed_qkv.view(batch_size, -1, mixed_qkv_last_dim)
            beta = beta.view(batch_size, -1, num_value_heads)
            g = g.view(batch_size, -1, num_value_heads)

            core_attn_out = self.fused_recurrent_gated_delta_rule_update(
                mixed_qkv,
                num_heads,
                num_value_heads,
                head_k_dim,
                head_v_dim,
                recurrent_state=ssm_states,
                beta=beta,
                g=g,
                cache_indices=cache_indices,
                intermediate_state=intermediate_state_cache,
            )
            core_attn_out = core_attn_out.view(-1, num_value_heads, head_v_dim)
            if (not self.graph_mode) and core_attn_out.shape[0] < num_token_padding:
                core_attn_out = torch.cat(
                    [
                        core_attn_out,
                        core_attn_out.new_zeros(
                            num_token_padding - core_attn_out.shape[0],
                            *core_attn_out.shape[1:],
                        ),
                    ],
                    dim=0,
                )
        else:
            query, key, value = torch.split(
                mixed_qkv,
                [layer.q_dim, layer.k_dim, layer.v_dim],
                dim=-1,
            )

            actual_seq_len = query.shape[0]
            query = query.view(
                actual_seq_len, layer.num_q_heads, layer.head_q_dim
            ).contiguous()
            key = key.view(
                actual_seq_len, layer.num_k_heads, layer.head_k_dim
            ).contiguous()
            value = value.view(
                actual_seq_len, layer.num_v_heads, layer.head_v_dim
            ).contiguous()
            g, beta = fused_gdn_gating(layer.A_log, a, b, layer.dt_bias)

            core_attn_out, last_recurrent_state, h = self.chunk_gdn(
                query,
                key,
                value,
                g,
                beta,
                ssm_states[cache_indices],
                query_start_loc,
                return_intermediate_states=forward_metadata.has_mamba_track_mask,
                # FLA's chunk launcher needs host-side varlen tables built for
                # a real prefill batch. Draft-extend runs every decode step and
                # has no such tables, so it keeps the legacy kernel.
                use_fla=forward_batch.forward_mode.is_prefill(),
            )

            if last_recurrent_state is not None:
                last_recurrent_state = last_recurrent_state.to(
                    ssm_states.dtype, copy=False
                )
                if (
                    forward_batch.forward_mode == ForwardMode.EXTEND
                    and not self.graph_mode
                    and cache_indices.numel() > 0
                    and ssm_states.is_contiguous()
                    and last_recurrent_state.shape
                    == (cache_indices.numel(), *ssm_states.shape[1:])
                ):
                    torch_npu.npu_scatter_nd_update_(
                        ssm_states, cache_indices.unsqueeze(1), last_recurrent_state
                    )
                else:
                    ssm_states[cache_indices] = last_recurrent_state
            if h is not None:
                self._track_mamba_state_extend(
                    forward_batch, h, ssm_states, forward_metadata
                )

        return core_attn_out

    def chunk_gdn(
        self,
        q,
        k,
        v,
        g,
        beta,
        initial_state,
        cu_seqlens=None,
        *,
        return_intermediate_states=True,
        use_fla=True,
    ):
        if not use_fla:
            q = l2norm_fwd(q)  # [T, Nk, Dk]
            k = l2norm_fwd(k)  # [T, Nk, Dk]
            g = g.to(torch.float32)  # [T, Nv]
            scale = k.shape[-1] ** -0.5

            chunk_size = 64
            chunk_indices = (
                prepare_chunk_indices(cu_seqlens, chunk_size)
                if cu_seqlens is not None
                else None
            )
            h = k.new_empty(
                len(chunk_indices), v.shape[-2], v.shape[-1], k.shape[-1]
            )  # [NT, NH, DV, Dk]

            core_attn_out, last_recurrent_state = chunk_gated_delta_rule(
                q,
                k,
                v,
                beta=beta,
                initial_state=initial_state,
                actual_seq_lengths=self.actual_seq_lengths,
                scale=scale,
                chunk_state=h,
                g=g,
            )
            return core_attn_out, last_recurrent_state, h

        from fla_npu.ops.ascendc import npu_chunk_gated_delta_rule_fwd

        # The FLA prepare kernel normalizes raw Q/K. Do not normalize them
        # again here. use_exp2 selects internal arithmetic; g remains the
        # natural-log decay produced by fused_gdn_gating.
        g = g.to(torch.float32)  # [T, Nv]

        # SGLang packs all variable-length requests along T. BSND with B=1
        # preserves this layout without transposing the token and head axes.
        outputs = npu_chunk_gated_delta_rule_fwd(
            q.unsqueeze(0),
            k.unsqueeze(0),
            v.unsqueeze(0),
            g.unsqueeze(0),
            beta.unsqueeze(0),
            initial_state=initial_state,
            output_final_state=True,
            chunk_size=64,
            cu_seqlens=self.fla_cu_seqlens,
            chunk_indices=self.fla_chunk_indices,
            scale=k.shape[-1] ** -0.5,
            use_exp2=True,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=False,
            use_beta_sigmoid_in_kernel=False,
            allow_neg_eigval=False,
            # FLA 26.10 keeps fused QK normalization but omits backward-only
            # g_cumsum/A/QK auxiliary outputs when recomputation is allowed.
            # Prefix snapshots are controlled independently below.
            disable_recompute=False,
            return_intermediate_states=return_intermediate_states,
            state_v_first=True,
            layout="BSND",
        )
        core_attn_out, last_recurrent_state = outputs[:2]
        if self.fla_empty_seq_indices is not None:
            # FLA does not write final-state rows for zero-length sequences.
            # Such requests must retain their incoming state in the pool.
            last_recurrent_state.index_copy_(
                0,
                self.fla_empty_seq_indices,
                initial_state.index_select(0, self.fla_empty_seq_indices),
            )
        h = outputs[5]
        if h is not None:
            # FLA 26.10: [1, NT, Hv, V, K]; prefix tracking: [NT, Hv, V, K].
            # FLA stores snapshots in the activation dtype; the existing
            # tracking code converts selected snapshots to the state dtype.
            h = h.squeeze(0).contiguous()
        return core_attn_out.squeeze(0), last_recurrent_state, h

    def fused_recurrent_gated_delta_rule_update(
        self,
        mix_qkv: torch.Tensor,
        num_heads,
        num_value_heads,
        head_k_dim,
        head_v_dim,
        recurrent_state: torch.Tensor,
        beta: torch.Tensor,
        g: torch.Tensor,
        cache_indices: torch.Tensor,
        intermediate_state: Optional[torch.Tensor] = None,
    ):
        beta = beta.to(torch.bfloat16)
        g = g.to(torch.float32)
        batch_size = mix_qkv.shape[0]
        seq_len = mix_qkv.shape[1]
        scale = 1 / (head_k_dim**0.5)

        if intermediate_state is not None:
            intermediate_state = intermediate_state.view(
                -1, num_value_heads, head_k_dim, head_v_dim
            )

        if self.graph_mode:
            num_accept_tokens = torch.full(
                [batch_size], 1, dtype=torch.int32, device=cache_indices.device
            )
            actual_seq_lengths = torch.full(
                [batch_size], seq_len, dtype=torch.int32, device=cache_indices.device
            )
            ssm_state_indices = self.forward_metadata.mamba_cache_indices_gdn
        else:
            num_accept_tokens = self.num_accept_tokens
            actual_seq_lengths = self.actual_seq_lengths
            ssm_state_indices = self.ssm_state_indices

        attn_core_out = recurrent_gated_delta_rule(
            mix_qkv,
            recurrent_state,
            beta=beta,
            scale=scale,
            actual_seq_lengths=actual_seq_lengths,
            ssm_state_indices=ssm_state_indices.view(batch_size, seq_len),
            nk=num_heads,
            nv=num_value_heads,
            intermediate_state=intermediate_state,
            cache_indices=cache_indices,
            num_accepted_tokens=num_accept_tokens,
            g=g,
        )

        if intermediate_state is not None:
            intermediate_state = intermediate_state.view(
                -1, seq_len, num_value_heads, head_k_dim, head_v_dim
            )
        return attn_core_out
