from functools import lru_cache
from typing import Optional, Tuple, Union

import torch
from sgl_kernel_npu.operators.attention.gdn import (
    chunk_gated_delta_rule,
    fused_gdn_gating,
    fused_gdn_gating_without_sigmoid,
    recurrent_gated_delta_rule,
)
from sgl_kernel_npu.operators.attention.gdn.gdn_utils import prepare_chunk_indices
from sgl_kernel_npu.operators.mamba import causal_conv1d
from sgl_kernel_npu.operators.norm import l2norm_fwd

from sglang.srt.environ import envs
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

try:
    from sgl_kernel_npu.operators.attention.gdn import (
        create_gdn_verify_workspace as _create_gdn_verify_workspace,
    )
    from sgl_kernel_npu.operators.attention.gdn import (
        fused_conv1d_gdn_verify as _sgl_fused_conv1d_gdn_verify,
    )
    from sgl_kernel_npu.operators.attention.gdn import (
        fused_gdn_verify as _sgl_fused_gdn_verify,
    )
except ImportError:
    _create_gdn_verify_workspace = None
    _sgl_fused_conv1d_gdn_verify = None
    _sgl_fused_gdn_verify = None


@lru_cache(maxsize=1)
def is_fused_gdn_verify_supported() -> bool:
    """Return True if the installed sgl_kernel_npu supports fused GDN verify & commit on this NPU."""
    if (
        _sgl_fused_gdn_verify is None
        or _sgl_fused_conv1d_gdn_verify is None
        or _create_gdn_verify_workspace is None
    ):
        return False
    try:
        from sgl_kernel_npu.operators.attention.gdn import (  # noqa: F401
            fused_gdn_commit,
        )
        from sgl_kernel_npu.operators.utils.registry import get_impl_by_name
    except ImportError:
        return False
    for op_name in (
        "attention.gdn.fused_gdn_verify",
        "attention.gdn.fused_conv1d_gdn_verify",
        "attention.gdn.fused_gdn_commit",
    ):
        try:
            get_impl_by_name(op_name, "auto")
        except Exception:
            return False
    return True


def _check_common_gdn_verify_layer(
    layer,
    ssm_states: torch.Tensor,
    batch_size: int,
    draft_token_num: int,
    topk: int,
) -> Optional[Tuple[int, int, int]]:
    """Shared shape/env/dtype gate for Ascend fused GDN verify."""
    if (
        _sgl_fused_gdn_verify is None
        or not envs.SGLANG_NPU_ENABLE_FUSED_GDN_VERIFY.get()
        or not is_fused_gdn_verify_supported()
        or topk > 1
        or batch_size <= 0
        or not (2 <= draft_token_num <= 16)
        or ssm_states.dtype != torch.bfloat16
        or not (
            ssm_states.is_contiguous()
            and layer.A_log.is_contiguous()
            and layer.dt_bias.is_contiguous()
        )
    ):
        return None
    nk, nv = layer.num_q_heads, layer.num_v_heads
    dk, dv = layer.head_q_dim, layer.head_v_dim
    if (
        dk != 128
        or dv != 128
        or layer.num_k_heads != nk
        or layer.head_k_dim != dk
        or nk <= 0
        or nv % nk != 0
    ):
        return None
    return nk, nv, (2 * nk + nv) * dk


def _can_use_fused_gdn_verify(
    layer,
    mixed_qkv: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    ssm_states: torch.Tensor,
    batch_size: int,
    draft_token_num: int,
    topk: int,
) -> bool:
    dims = _check_common_gdn_verify_layer(
        layer, ssm_states, batch_size, draft_token_num, topk
    )
    if dims is None:
        return False
    _, _, qkv_dim = dims
    return (
        mixed_qkv.dtype == torch.bfloat16
        and mixed_qkv.shape[0] == batch_size * draft_token_num
        and mixed_qkv.shape[-1] == qkv_dim
        and mixed_qkv.is_contiguous()
        and a.is_contiguous()
        and b.is_contiguous()
    )


def _can_use_fused_conv1d_verify(
    layer,
    qkvz: torch.Tensor,
    ba: torch.Tensor,
    conv_states: torch.Tensor,
    ssm_states: torch.Tensor,
    batch_size: int,
    draft_token_num: int,
    topk: int,
) -> bool:
    if _sgl_fused_conv1d_gdn_verify is None:
        return False
    dims = _check_common_gdn_verify_layer(
        layer, ssm_states, batch_size, draft_token_num, topk
    )
    if dims is None:
        return False
    _, nv, qkv_dim = dims
    return (
        layer.bias is None
        and layer.conv_weights.shape[-1] == 4
        and conv_states.ndim == 3
        and conv_states.shape[1] == draft_token_num + 2
        and conv_states.shape[2] == qkv_dim
        and qkvz.shape[0] == batch_size * draft_token_num
        and ba.shape[0] == qkvz.shape[0]
        and qkvz.shape[-1] >= qkv_dim
        and ba.shape[-1] == 2 * nv
        and qkvz.dtype == torch.bfloat16
        and ba.dtype == torch.bfloat16
        and conv_states.dtype == torch.bfloat16
        and qkvz.is_contiguous()
        and ba.is_contiguous()
        and conv_states.is_contiguous()
    )


class AscendGDNAttnBackend(AscendMambaAttnBackendBase):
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
        # Persistent static int32 constant buffers safe for NPU verify graph capture/replay.
        self._const_int32_cache: dict[tuple[int, int], torch.Tensor] = {}
        # Persistent static workspace & state for Ascend 950 fused GDN verify.
        self._fused_verify_ws = (
            _create_gdn_verify_workspace()
            if _create_gdn_verify_workspace is not None
            else None
        )
        self._captured_fused_verify_keys: set[tuple[int, int]] = set()
        self._max_graph_bs: int = 0

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        super().init_cuda_graph_state(max_bs, max_num_tokens)
        self._max_graph_bs = max(self._max_graph_bs, int(max_bs))

    def _capture_metadata(
        self,
        bs: int,
        req_pool_indices: torch.Tensor,
        forward_mode: ForwardMode,
        spec_info: Optional[Union[EagleDraftInput, EagleVerifyInput]],
    ):
        metadata = super()._capture_metadata(
            bs, req_pool_indices, forward_mode, spec_info
        )
        metadata.fused_verify_active = False
        return metadata

    def _get_static_int32_full(
        self, size: int, fill_value: int, device: torch.device
    ) -> torch.Tensor:
        key = (size, fill_value)
        buf = self._const_int32_cache.get(key)
        if buf is not None and buf.device == device:
            return buf
        buf = torch.full((size,), fill_value, dtype=torch.int32, device=device)
        if not torch.get_device_module().is_current_stream_capturing():
            self._const_int32_cache[key] = buf
        return buf

    def _prepare_mamba_track_metadata(self, forward_batch: ForwardBatch):
        if self.forward_metadata.has_mamba_track_mask:
            mamba_track_mask_indices = forward_batch.mamba_track_mask.nonzero(
                as_tuple=True
            )[0]
            self.forward_metadata.conv_states_mask_indices = (
                forward_batch.mamba_track_indices[mamba_track_mask_indices]
            )

    def prepare_gdn_inputs(
        self,
        bs: int,
        forward_mode: ForwardMode,
        spec_info: Optional[Union[EagleDraftInput, EagleVerifyInput]],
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
        if (
            not in_capture
            and forward_batch.forward_mode.is_target_verify()
            and forward_batch.spec_info is not None
        ):
            key = (forward_batch.batch_size, forward_batch.spec_info.draft_token_num)
            self.forward_metadata.fused_verify_active = (
                key in self._captured_fused_verify_keys
            )
        else:
            self.forward_metadata.fused_verify_active = False

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        if forward_batch.forward_mode.is_draft_extend_v2():
            return
        super().init_forward_metadata(forward_batch)
        self.prepare_gdn_inputs(
            forward_batch.batch_size,
            forward_batch.forward_mode,
            forward_batch.spec_info,
        )
        self._prepare_mamba_track_metadata(forward_batch)
        self.graph_mode = False
        self.forward_metadata.fused_verify_active = False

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
        mixed_qkv = causal_conv1d(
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
            num_heads, head_k_dim = layer.num_q_heads, layer.head_q_dim
            num_value_heads, head_v_dim = layer.num_v_heads, layer.head_v_dim
            batch_size = cache_indices.shape[0]
            draft_token_num = forward_batch.spec_info.draft_token_num

            if isinstance(mixed_qkv, tuple):
                qkvz, ba = mixed_qkv
                num_token_padding = qkvz.shape[0]
                if (
                    not self.graph_mode
                    and forward_batch.global_num_token_non_padded_cpu
                    != num_token_padding
                ):
                    non_pad = forward_batch.global_num_token_non_padded_cpu
                    qkvz = qkvz[:non_pad]
                    ba = ba[:non_pad]

                linear_layer_idx = self.state_layer_indices.get(layer.layer_id)
                num_linear_layers = len(self.state_layer_indices)
                if (
                    linear_layer_idx is not None
                    and num_linear_layers > 0
                    and self._fused_verify_ws is not None
                    and _can_use_fused_conv1d_verify(
                        layer,
                        qkvz,
                        ba,
                        conv_states,
                        ssm_states,
                        batch_size=batch_size,
                        draft_token_num=draft_token_num,
                        topk=self.topk,
                    )
                    and (
                        not torch.get_device_module().is_current_stream_capturing()
                        or self._fused_verify_ws.rec_k_all is not None
                    )
                    and self._fused_verify_ws.ensure_allocated(
                        num_layers=num_linear_layers,
                        min_bs=max(batch_size, self._max_graph_bs),
                        k_ver=draft_token_num,
                        nk=num_heads,
                        nv=num_value_heads,
                        head_dim=head_k_dim,
                        device=qkvz.device,
                    )
                ):
                    core_attn_out = _sgl_fused_conv1d_gdn_verify(
                        qkvz,
                        ba,
                        self._get_conv_weights_t(layer),
                        conv_states,
                        layer.A_log,
                        layer.dt_bias,
                        ssm_states,
                        cache_indices,
                        batch_size=batch_size,
                        k_ver=draft_token_num,
                        num_k_heads=num_heads,
                        num_v_heads=num_value_heads,
                        head_dim=head_k_dim,
                        query_start_loc=query_start_loc,
                        workspace=self._fused_verify_ws,
                        linear_layer_idx=linear_layer_idx,
                    )[0]
                    forward_metadata.fused_verify_active = True
                    if self.graph_mode:
                        self._captured_fused_verify_keys.add(
                            (batch_size, draft_token_num)
                        )
                    core_attn_out = core_attn_out.view(-1, num_value_heads, head_v_dim)
                    if (not self.graph_mode) and core_attn_out.shape[
                        0
                    ] < num_token_padding:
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
                    return core_attn_out

                # Fallback when fused conv1d+verify is disabled or shapes don't match.
                qkv_dim = layer.q_dim + layer.k_dim + layer.v_dim
                mixed_qkv = qkvz[:, :qkv_dim].contiguous()
                b = ba[:, :num_value_heads].contiguous()
                a = ba[:, num_value_heads:].contiguous()
            else:
                num_token_padding = mixed_qkv.shape[0]
                if (
                    not self.graph_mode
                    and forward_batch.global_num_token_non_padded_cpu
                    != num_token_padding
                ):
                    mixed_qkv = mixed_qkv[
                        : forward_batch.global_num_token_non_padded_cpu
                    ]
                    a = a[: forward_batch.global_num_token_non_padded_cpu]
                    b = b[: forward_batch.global_num_token_non_padded_cpu]

            num_accepted_tokens = self._get_static_int32_full(
                batch_size, draft_token_num, mixed_qkv.device
            )
            mixed_qkv = causal_conv1d(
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
            assert isinstance(mixed_qkv, torch.Tensor)
            has_initial_states = forward_batch.extend_prefix_lens > 0
            if forward_metadata.has_mamba_track_mask:
                mixed_qkv_to_track = mixed_qkv[forward_metadata.track_conv_indices]
                conv_states[forward_metadata.conv_states_mask_indices] = (
                    mixed_qkv_to_track
                )
            kernel_size = layer.conv_weights.shape[-1]
            conv_states_for_prefill = conv_states[
                :, -(kernel_size - 1) :, :
            ].contiguous()
            mixed_qkv = causal_conv1d(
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
            num_heads, head_k_dim = layer.num_q_heads, layer.head_q_dim
            num_value_heads, head_v_dim = layer.num_v_heads, layer.head_v_dim
            mixed_qkv_last_dim = mixed_qkv.shape[-1]
            linear_layer_idx = self.state_layer_indices.get(layer.layer_id)
            num_linear_layers = len(self.state_layer_indices)
            use_fused_950 = (
                linear_layer_idx is not None
                and num_linear_layers > 0
                and self._fused_verify_ws is not None
                and _can_use_fused_gdn_verify(
                    layer,
                    mixed_qkv,
                    a,
                    b,
                    ssm_states,
                    batch_size=batch_size,
                    draft_token_num=draft_token_num,
                    topk=self.topk,
                )
                and (
                    not torch.get_device_module().is_current_stream_capturing()
                    or self._fused_verify_ws.rec_k_all is not None
                )
                and self._fused_verify_ws.ensure_allocated(
                    num_layers=num_linear_layers,
                    min_bs=max(batch_size, self._max_graph_bs),
                    k_ver=draft_token_num,
                    nk=num_heads,
                    nv=num_value_heads,
                    head_dim=head_k_dim,
                    device=mixed_qkv.device,
                )
            )
            if use_fused_950:
                core_attn_out = _sgl_fused_gdn_verify(
                    mixed_qkv.view(batch_size, draft_token_num, mixed_qkv_last_dim),
                    a.view(batch_size, draft_token_num, num_value_heads),
                    b.view(batch_size, draft_token_num, num_value_heads),
                    layer.A_log,
                    layer.dt_bias,
                    ssm_states,
                    cache_indices,
                    num_k_heads=num_heads,
                    num_v_heads=num_value_heads,
                    head_dim=head_k_dim,
                    workspace=self._fused_verify_ws,
                    linear_layer_idx=linear_layer_idx,
                )[0]
                forward_metadata.fused_verify_active = True
                if self.graph_mode:
                    self._captured_fused_verify_keys.add((batch_size, draft_token_num))
            else:
                g, beta = fused_gdn_gating_without_sigmoid(
                    layer.A_log, a, b, layer.dt_bias
                )
                beta = beta.unsqueeze(0)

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
                query, key, value, g, beta, ssm_states[cache_indices], query_start_loc
            )

            if last_recurrent_state is not None:
                last_recurrent_state = last_recurrent_state.to(
                    ssm_states.dtype, copy=False
                )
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
        cu_seqlens,
    ):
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
            num_accept_tokens = self._get_static_int32_full(
                batch_size, 1, cache_indices.device
            )
            actual_seq_lengths = self._get_static_int32_full(
                batch_size, seq_len, cache_indices.device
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
