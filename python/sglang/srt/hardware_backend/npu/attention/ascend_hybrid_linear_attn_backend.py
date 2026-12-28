import logging
from functools import partial
from typing import Optional, Union

import torch
import triton
from sgl_kernel_npu.operators.mamba import (
    causal_conv1d,
    conv_state_rollback,
    copy_tracked_conv_states,
    move_intermediate_cache,
)

from sglang.srt.configs.hybrid_arch import mamba2_config
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
    Mamba2AttnBackend,
    MambaAttnBackendBase,
)
from sglang.srt.layers.attention.linear.utils import verify_scratch_source_rows
from sglang.srt.layers.attention.mamba.mamba2_metadata import (
    ForwardMetadata,
    Mamba2Metadata,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.speculative.eagle_info import EagleDraftInput, EagleVerifyInput
from sglang.srt.speculative.spec_info import SpecInput

logger = logging.getLogger(__name__)

# Ascend Unified Buffer budget for the mamba gather-scatter kernel. The kernel
# tile is H_BLOCK_SIZE * next_pow2(V) * next_pow2(K) elements, and the Bisheng
# multi-buffer pass doubles that allocation, so a tile larger than half the UB
# fails to compile ("ub overflow"). 192KB UB is the smallest across supported
# SoCs; keep the tile under half of it and let H_BLOCK_SIZE absorb the rest.
_ASCEND_UB_BYTES = 192 * 1024


def _mamba_scatter_h_block_size(intermediate_state_cache: torch.Tensor) -> int:
    """Largest H_BLOCK_SIZE whose (double-buffered) kernel tile fits in UB."""
    _, _, _, _, dim_v, dim_k = intermediate_state_cache.shape
    tile_elems = triton.next_power_of_2(dim_v) * triton.next_power_of_2(dim_k)
    tile_bytes = tile_elems * intermediate_state_cache.element_size()
    # Halve the budget to leave room for the multi-buffer duplicate.
    h_block_size = (_ASCEND_UB_BYTES // 2) // max(tile_bytes, 1)
    if h_block_size < 1:
        # A single (V, K) plane already overflows UB; the kernel would need to
        # tile V/K too. Warn instead of letting Bisheng fail with a raw
        # "ub overflow" during the first verify step.
        logger.warning_once(
            f"Mamba state shape (V={dim_v}, K={dim_k}, "
            f"dtype={intermediate_state_cache.dtype}) needs {tile_bytes} bytes per "
            f"plane, which exceeds the {_ASCEND_UB_BYTES // 2} byte Ascend UB tile "
            "budget; the gather-scatter kernel may fail to compile. Consider "
            "--mamba-ssm-dtype bfloat16."
        )
    return max(h_block_size, 1)


class AscendMambaAttnBackendBase(MambaAttnBackendBase):
    def __init__(self, model_runner: ModelRunner):
        super().__init__(model_runner)
        self.state_indices_list_gdn = []

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        assert max_num_tokens % max_bs == 0, (
            f"max_num_tokens={max_num_tokens} must be divisible by max_bs={max_bs}"
        )
        draft_token_num = max_num_tokens // max_bs
        for i in range(max_bs):
            self.state_indices_list.append(
                torch.full(
                    (i + 1,), self.pad_slot_id, dtype=torch.int32, device=self.device
                )
            )
            self.state_indices_list_gdn.append(
                torch.full(
                    ((i + 1) * draft_token_num,),
                    self.pad_slot_id,
                    dtype=torch.int32,
                    device=self.device,
                )
            )
            self.query_start_loc_list.append(
                torch.zeros((i + 2,), dtype=torch.int32, device=self.device)
            )
            self.retrieve_next_token_list.append(
                torch.zeros(
                    (i + 1, draft_token_num), dtype=torch.int32, device=self.device
                )
            )
            self.retrieve_next_sibling_list.append(
                torch.zeros(
                    (i + 1, draft_token_num), dtype=torch.int32, device=self.device
                )
            )
            self.retrieve_parent_token_list.append(
                torch.zeros(
                    (i + 1, draft_token_num), dtype=torch.int32, device=self.device
                )
            )
        self.cached_cuda_graph_decode_query_start_loc = torch.arange(
            0, max_bs + 1, dtype=torch.int32, device=self.device
        )
        self.cached_cuda_graph_verify_query_start_loc = torch.arange(
            0,
            max_bs * draft_token_num + 1,
            step=draft_token_num,
            dtype=torch.int32,
            device=self.device,
        )

    def _capture_metadata(
        self,
        bs: int,
        req_pool_indices: torch.Tensor,
        forward_mode: ForwardMode,
        spec_info: Optional[Union[EagleDraftInput, EagleVerifyInput]],
    ):
        mamba_indices = self.req_to_token_pool.get_mamba_indices(req_pool_indices)
        self.state_indices_list[bs - 1][: len(mamba_indices)].copy_(mamba_indices)
        if forward_mode.is_decode_or_idle():
            self.query_start_loc_list[bs - 1].copy_(
                self.cached_cuda_graph_decode_query_start_loc[: bs + 1]
            )
        elif forward_mode.is_target_verify():
            self.query_start_loc_list[bs - 1].copy_(
                self.cached_cuda_graph_verify_query_start_loc[: bs + 1]
            )
            ssm_state_indices = torch.arange(
                mamba_indices.shape[0] * spec_info.draft_token_num,
                dtype=torch.int32,
                device=mamba_indices.device,
            )
            self.state_indices_list_gdn[bs - 1][
                : len(mamba_indices) * spec_info.draft_token_num
            ].copy_(ssm_state_indices)
        else:
            raise ValueError(f"Invalid forward mode: {forward_mode=}")

        # If topk > 1, we need to use retrieve_next_token and retrieve_next_sibling to handle the eagle tree custom attention mask
        if forward_mode.is_target_verify() and spec_info.topk > 1:
            # They are None during cuda graph capture so skip the copy_...
            # self.retrieve_next_token_list[bs - 1].copy_(spec_info.retrive_next_token)
            # self.retrieve_next_sibling_list[bs - 1].copy_(spec_info.retrive_next_sibling)
            return ForwardMetadata(
                query_start_loc=self.query_start_loc_list[bs - 1],
                mamba_cache_indices=self.state_indices_list[bs - 1],
                retrieve_next_token=self.retrieve_next_token_list[bs - 1],
                retrieve_next_sibling=self.retrieve_next_sibling_list[bs - 1],
                retrieve_parent_token=self.retrieve_parent_token_list[bs - 1],
            )
        else:
            return ForwardMetadata(
                query_start_loc=self.query_start_loc_list[bs - 1],
                mamba_cache_indices=self.state_indices_list[bs - 1],
                mamba_cache_indices_gdn=self.state_indices_list_gdn[bs - 1],
            )

    def _replay_metadata(
        self,
        bs: int,
        req_pool_indices: torch.Tensor,
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
        seq_lens_cpu: Optional[torch.Tensor],
        num_padding: Optional[int] = None,
        in_capture: bool = False,
        mamba_track_indices: Optional[torch.Tensor] = None,
        ragged_verify_layout=None,
        *args,
        **kwargs,
    ):
        if ragged_verify_layout is not None:
            raise NotImplementedError(
                "Ascend hybrid linear attention does not support ragged verify"
            )
        # out_graph passes seq_lens_cpu=None at capture; mirror the base guard.
        if seq_lens_cpu is None:
            num_padding = 0
        else:
            num_padding = torch.count_nonzero(
                seq_lens_cpu == self.get_cuda_graph_seq_len_fill_value()
            )
        # Make sure forward metadata is correctly handled for padding reqs
        req_pool_indices[bs - num_padding :] = 0
        mamba_indices = self.req_to_token_pool.get_mamba_indices(req_pool_indices)
        mamba_indices[bs - num_padding :] = 0
        self.state_indices_list[bs - 1][: len(mamba_indices)].copy_(mamba_indices)
        track_buf = None
        if mamba_track_indices is not None:
            track_buf = mamba_track_indices
        if forward_mode.is_decode_or_idle():
            if num_padding == 0:
                self.query_start_loc_list[bs - 1].copy_(
                    self.cached_cuda_graph_decode_query_start_loc[: bs + 1]
                )
            else:
                self.query_start_loc_list[bs - 1][: bs - num_padding].copy_(
                    self.cached_cuda_graph_decode_query_start_loc[: bs - num_padding]
                )
                self.query_start_loc_list[bs - 1][bs - num_padding :].fill_(
                    bs - num_padding
                )
        elif forward_mode.is_target_verify():
            ssm_state_indices = torch.arange(
                bs * spec_info.draft_token_num,
                dtype=torch.int32,
                device=mamba_indices.device,
            )
            self.state_indices_list_gdn[bs - 1].copy_(ssm_state_indices)
            if num_padding == 0:
                self.query_start_loc_list[bs - 1].copy_(
                    self.cached_cuda_graph_verify_query_start_loc[: bs + 1]
                )
            else:
                self.query_start_loc_list[bs - 1][: bs - num_padding].copy_(
                    self.cached_cuda_graph_verify_query_start_loc[: bs - num_padding]
                )
                self.query_start_loc_list[bs - 1][bs - num_padding :].fill_(
                    (bs - num_padding) * spec_info.draft_token_num
                )
        else:
            raise ValueError(f"Invalid forward mode: {forward_mode=}")

        # If topk > 1, we need to use retrieve_next_token and retrieve_next_sibling to handle the eagle tree custom attention mask
        if forward_mode.is_target_verify() and spec_info.topk > 1:
            bs_without_pad = spec_info.retrive_next_token.shape[0]
            self.retrieve_next_token_list[bs - 1][:bs_without_pad].copy_(
                spec_info.retrive_next_token
            )
            self.retrieve_next_sibling_list[bs - 1][:bs_without_pad].copy_(
                spec_info.retrive_next_sibling
            )
            return ForwardMetadata(
                query_start_loc=self.query_start_loc_list[bs - 1],
                mamba_cache_indices=self.state_indices_list[bs - 1],
                mamba_track_indices=track_buf,
                retrieve_next_token=self.retrieve_next_token_list[bs - 1],
                retrieve_next_sibling=self.retrieve_next_sibling_list[bs - 1],
                retrieve_parent_token=self.retrieve_parent_token_list[bs - 1],
            )
        else:
            return ForwardMetadata(
                query_start_loc=self.query_start_loc_list[bs - 1],
                mamba_cache_indices=self.state_indices_list[bs - 1],
                mamba_cache_indices_gdn=self.state_indices_list_gdn[bs - 1],
                mamba_track_indices=track_buf,
            )

    def get_cuda_graph_seq_len_fill_value(self):
        return 0  # Mamba attn does not use seq lens to index kv cache


class AscendMamba2AttnBackend(Mamba2AttnBackend):
    """Mamba2 execution using generic metadata with Ascend cache and verify handling."""

    def __init__(self, model_runner: ModelRunner):
        config = mamba2_config(model_runner.model_config)
        # Mamba2AttnBackend.__init__ calls _mixer_conv_state() to derive conv_states_shape.
        self.conv_history_len = config.mamba2_cache_params.shape.conv_kernel - 1
        self._verify_accepted_tokens: Optional[torch.Tensor] = None
        self._verify_buffer_draft_token_num: Optional[int] = None
        super().__init__(model_runner)
        if self.topk > 1:
            raise ValueError(
                "Ascend Mamba2 supports only linear speculative decoding (topk <= 1)"
            )

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        super().init_cuda_graph_state(max_bs, max_num_tokens)
        draft_token_num = max_num_tokens // max_bs
        self._verify_accepted_tokens = torch.full(
            (max_bs,), draft_token_num, dtype=torch.int32, device=self.device
        )
        self._verify_buffer_draft_token_num = draft_token_num

    def get_cuda_graph_seq_len_fill_value(self):
        return 0  # Matches the Ascend full-attention graph padding.

    def init_forward_metadata(self, forward_batch):
        if forward_batch.ragged_verify_layout is not None:
            raise NotImplementedError("Ascend Mamba2 does not support ragged verify")
        super().init_forward_metadata(forward_batch)

    def init_forward_metadata_out_graph(self, forward_batch, in_capture: bool = False):
        if forward_batch.ragged_verify_layout is not None:
            raise NotImplementedError("Ascend Mamba2 does not support ragged verify")
        super().init_forward_metadata_out_graph(forward_batch, in_capture=in_capture)

    def _mixer_conv_state(self, conv_state: torch.Tensor) -> torch.Tensor:
        """Expose only the committed history to prefill and ordinary decode."""
        return conv_state[..., -self.conv_history_len :, :].transpose(-1, -2)

    def _get_verify_causal_conv(self, mixer):
        if not self.forward_metadata.is_target_verify:
            return None

        conv = mixer.conv1d
        weight_t = getattr(conv, "_ascend_verify_weight", None)
        if weight_t is None:
            weight = conv.weight
            weight_t = weight.data.squeeze(1).T.contiguous()
            conv._ascend_verify_weight = weight_t

            def refresh_verify_weight():
                # Keep the storage used by previously captured verify graphs.
                weight_t.copy_(weight.data.squeeze(1).T)

            weight_loader = getattr(weight, "weight_loader", None)
            if weight_loader is not None:

                def load_weight(param, loaded_weight, *args, **kwargs):
                    weight_loader(param, loaded_weight, *args, **kwargs)
                    refresh_verify_weight()

                weight.weight_loader = load_weight

            # Direct weight updates bypass weight_loader and call this hook on
            # every module in model.modules() (including mixer.conv1d).
            prev_refresh = getattr(conv, "_refresh_after_direct_weight_update", None)
            if prev_refresh is not None:

                def chained_refresh():
                    prev_refresh()
                    refresh_verify_weight()

                conv._refresh_after_direct_weight_update = chained_refresh
            else:
                conv._refresh_after_direct_weight_update = refresh_verify_weight
        return partial(self.verify_causal_conv, weight_t=weight_t)

    def verify_causal_conv(
        self,
        x: torch.Tensor,
        conv_state: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor],
        activation: str,
        metadata: Mamba2Metadata,
        *,
        weight_t: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if metadata.retrieve_parent_token is not None:
            raise NotImplementedError(
                "Ascend causal convolution cannot consume tree parent indices"
            )
        if weight.shape[-1] != 4:
            raise NotImplementedError("Ascend Mamba2 MTP requires convolution width 4")
        if activation not in ("silu", "swish", None):
            raise NotImplementedError(
                f"Unsupported Ascend Mamba2 activation: {activation}"
            )
        if metadata.num_prefills:
            raise NotImplementedError(
                "Ascend Mamba2 does not support mixed prefill and verify"
            )
        pool_draft_tokens = conv_state.shape[-2] - self.conv_history_len + 1
        if metadata.draft_token_num != pool_draft_tokens:
            raise ValueError(
                f"Verify draft length {metadata.draft_token_num} does not match "
                f"the convolution state pool draft length {pool_draft_tokens}"
            )
        cache_indices = metadata.mamba_cache_indices[: metadata.num_decodes]
        if weight_t is None:
            weight_t = weight.T.contiguous()
        accepted_buffer = self._verify_accepted_tokens
        if (
            accepted_buffer is not None
            and self._verify_buffer_draft_token_num == metadata.draft_token_num
            and accepted_buffer.numel() >= cache_indices.numel()
            and accepted_buffer.dtype == cache_indices.dtype
        ):
            num_accepted_tokens = accepted_buffer[: cache_indices.numel()]
        else:
            num_accepted_tokens = torch.full_like(
                cache_indices, metadata.draft_token_num
            )
        return causal_conv1d(
            x.contiguous(),
            weight_t,
            conv_states=conv_state,
            bias=bias,
            query_start_loc=metadata.query_start_loc,
            cache_indices=cache_indices,
            num_accepted_tokens=num_accepted_tokens,
            activation_mode=int(activation is not None),
            pad_slot_id=self.pad_slot_id,
            run_mode=1,
        )


class AscendHybridLinearAttnBackend(HybridLinearAttnBackend):
    def __init__(
        self,
        full_attn_backend: AttentionBackend,
        linear_attn_backend: MambaAttnBackendBase,
        full_attn_layers: list[int],
    ):
        super().__init__(full_attn_backend, linear_attn_backend, full_attn_layers)

    def update_mamba_state_after_mtp_verify(
        self,
        last_correct_step_indices: torch.Tensor,
        mamba_track_indices: Optional[torch.Tensor],
        mamba_steps_to_track: Optional[torch.Tensor],
        model,
        req_pool_indices: Optional[torch.Tensor] = None,
        state_slots=None,
    ):
        """
        Update mamba states after MTP verify using fully fused Triton kernel.

        This replaces the original advanced indexing operations with a single fused
        gather-scatter kernel that also handles masking internally, avoiding:
        - index_elementwise_kernel from tensor[bool_mask]
        - index_select kernel launches
        - nonzero kernel launches
        """
        request_number = last_correct_step_indices.shape[0]

        if state_slots is None:
            state_slots = self.forward_state_slots(request_number, mamba_track_indices)
        state_indices_tensor = state_slots.working[:request_number]
        # Checkpoints go to the slots the same forward resolved.
        if mamba_track_indices is not None:
            assert state_slots.track is not None
            mamba_track_indices = state_slots.track[:request_number]

        mamba_pool = self.linear_attn_backend.state_pool
        mamba_caches = mamba_pool.get_speculative_mamba2_params_all_layers()

        conv_states = mamba_caches.conv[0]
        ssm_states = mamba_caches.temporal
        intermediate_state_cache = mamba_caches.intermediate_ssm
        dst_indices_tensor = state_indices_tensor.to(torch.int64)  # [N]
        is_mamba2 = isinstance(self.linear_attn_backend, AscendMamba2AttnBackend)
        if is_mamba2:
            # Read the same scratch rows that MambaMixer2 wrote during verify.
            by_request_unit = mamba_pool.verify_scratch_by_request_unit
            src_indices_tensor = verify_scratch_source_rows(
                by_request_unit=by_request_unit,
                state_slots=state_slots,
                request_rows=req_pool_indices,
                num_requests=request_number,
                request_ids=(
                    self.linear_attn_backend._request_ids if by_request_unit else None
                ),
            )
        else:
            # Ascend GDN always writes verify intermediates at sequential batch positions.
            src_indices_tensor = None
        if src_indices_tensor is None:
            src_indices_tensor = torch.arange(
                request_number, device=dst_indices_tensor.device, dtype=torch.int64
            )
        else:
            src_indices_tensor = src_indices_tensor.to(torch.int64)
        last_steps = last_correct_step_indices.to(torch.int64)  # [N]
        # The SSM move kernel masks by step, not by destination slot.
        last_steps = torch.where(dst_indices_tensor >= 0, last_steps, -1)

        h_block_size = _mamba_scatter_h_block_size(intermediate_state_cache)

        move_intermediate_cache(
            ssm_states,
            intermediate_state_cache,
            dst_indices_tensor,
            src_indices_tensor,
            last_steps,
            h_block_size=h_block_size,
        )

        draft_token_num = intermediate_state_cache.shape[2]
        if mamba_track_indices is not None:
            assert mamba_steps_to_track is not None
            mamba_track_indices = mamba_track_indices.to(torch.int64)
            mamba_steps_to_track = mamba_steps_to_track.to(torch.int64)
            mamba_steps_to_track = torch.where(
                (mamba_track_indices >= 0) & (dst_indices_tensor >= 0),
                mamba_steps_to_track,
                -1,
            )

            move_intermediate_cache(
                ssm_states,
                intermediate_state_cache,
                mamba_track_indices,
                src_indices_tensor,
                mamba_steps_to_track,
                h_block_size=h_block_size,
            )

            # Snapshot only valid tracking rows before rolling back the working slot.
            copy_tracked_conv_states(
                conv_states,
                dst_indices_tensor,
                mamba_track_indices,
                mamba_steps_to_track,
            )

        active_tail = self.linear_attn_backend.conv_history_len if is_mamba2 else None
        if dst_indices_tensor.numel() > 0:
            conv_state_rollback(
                conv_states,
                dst_indices_tensor,
                last_steps,
                draft_token_num,
                active_tail=active_tail,
            )

        if mamba_track_indices is not None and mamba_track_indices.numel() > 0:
            conv_state_rollback(
                conv_states,
                mamba_track_indices,
                mamba_steps_to_track,
                draft_token_num,
                active_tail=active_tail,
            )

        ple_src_indices_raw = verify_scratch_source_rows(
            by_request_unit=False,
            state_slots=state_slots,
            request_rows=req_pool_indices,
            num_requests=request_number,
        )
        self._update_ple_state_after_mtp_verify(
            state_indices_tensor,
            last_correct_step_indices,
            mamba_track_indices,
            mamba_steps_to_track,
            ple_src_indices_raw,
        )

    def update_verify_buffers_to_fill_after_draft(
        self, spec_info: SpecInput, cuda_graph_bs: Optional[int]
    ):
        pass
