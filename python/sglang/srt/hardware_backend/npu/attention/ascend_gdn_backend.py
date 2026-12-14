import inspect
import logging
import os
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

try:
    from sgl_kernel_npu.operators.attention.gdn import (
        can_run_fused_gdn_decode_rmsnorm as _can_run_fused_gdn_decode_rmsnorm,
    )
    from sgl_kernel_npu.operators.attention.gdn import (
        can_run_fused_gdn_verify_rmsnorm as _can_run_fused_gdn_verify_rmsnorm,
    )
    from sgl_kernel_npu.operators.attention.gdn import (
        create_gdn_verify_workspace as _create_gdn_verify_workspace,
    )
    from sgl_kernel_npu.operators.attention.gdn import (
        fused_gdn_decode_rmsnorm as _sgl_fused_gdn_decode_rmsnorm,
    )
    from sgl_kernel_npu.operators.attention.gdn import (
        fused_gdn_verify_rmsnorm as _sgl_fused_gdn_verify_rmsnorm,
    )
    from sgl_kernel_npu.operators.utils.tilelang_utils import (
        tilelang_available as _tilelang_available,
    )
except ImportError:
    _can_run_fused_gdn_decode_rmsnorm = None
    _can_run_fused_gdn_verify_rmsnorm = None
    _create_gdn_verify_workspace = None
    _sgl_fused_gdn_decode_rmsnorm = None
    _sgl_fused_gdn_verify_rmsnorm = None
    _tilelang_available = None

try:
    from sgl_kernel_npu.operators.utils.tilelang_utils import (
        tilelang_npuir_available as _tilelang_npuir_available,
    )
except ImportError:
    _tilelang_npuir_available = None

try:
    from sgl_kernel_npu.operators.attention.gdn import (
        build_gdn_prefill_chunk_meta as _build_gdn_prefill_chunk_meta,
    )
    from sgl_kernel_npu.operators.attention.gdn import (
        can_run_fused_gdn_prefill as _can_run_fused_gdn_prefill,
    )
    from sgl_kernel_npu.operators.attention.gdn import (
        fused_gdn_prefill as _sgl_fused_gdn_prefill,
    )
except ImportError:
    _build_gdn_prefill_chunk_meta = None
    _can_run_fused_gdn_prefill = None
    _sgl_fused_gdn_prefill = None


def _callable_has_param(fn, param_name: str) -> bool:
    if fn is None:
        return False
    try:
        return param_name in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


_DECODE_SUPPORTS_CONV_BIAS = _callable_has_param(
    _can_run_fused_gdn_decode_rmsnorm, "conv_bias"
)
_VERIFY_SUPPORTS_CONV_BIAS = _callable_has_param(
    _can_run_fused_gdn_verify_rmsnorm, "conv_bias"
)
_PREFILL_CAN_RUN_SUPPORTS_NORM = _callable_has_param(
    _can_run_fused_gdn_prefill, "norm_weight"
)
_PREFILL_SUPPORTS_NORM = (
    _callable_has_param(_sgl_fused_gdn_prefill, "norm_weight")
    and _PREFILL_CAN_RUN_SUPPORTS_NORM
)

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.attention.ascend_hybrid_linear_attn_backend import (
    AscendMambaAttnBackendBase,
)
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.attention.linear.gdn_backend import GDNKernelDispatcher
from sglang.srt.layers.attention.linear.utils import bound_linear_attn_backends
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.speculative.eagle_info import EagleDraftInput, EagleVerifyInput

logger = logging.getLogger(__name__)

# Sentinel returned alongside fused GDN output when gated RMSNorm was already applied in-kernel.
NPU_FUSED_GDN_RMSNORM_SENTINEL = "__npu_fused_gdn_rmsnorm__"


def _is_env_disabled(env_var, legacy_name: str) -> bool:
    return bool(env_var.get()) or os.environ.get(legacy_name, "0") == "1"


def _has_tilelang_for_current_npu() -> bool:
    if is_npu_arch35():
        return _tilelang_available is not None and _tilelang_available()
    return _tilelang_npuir_available is not None and _tilelang_npuir_available()


def tilelang_fused_gdn_decode_enabled() -> bool:
    """Return True when TileLang fused 3-in-1 GDN decode is available and enabled (arch35 / arch22 NPUIR)."""
    return (
        _sgl_fused_gdn_decode_rmsnorm is not None
        and _can_run_fused_gdn_decode_rmsnorm is not None
        and _has_tilelang_for_current_npu()
        and not _is_env_disabled(
            envs.SGLANG_NPU_DISABLE_TILELANG, "SGL_NPU_DISABLE_TILELANG"
        )
        and not _is_env_disabled(
            envs.SGLANG_NPU_DISABLE_FUSED_GDN_DECODE,
            "SGL_NPU_DISABLE_FUSED_GDN_DECODE",
        )
        and not _is_env_disabled(
            envs.SGLANG_NPU_DISABLE_FUSED_GDN_DECODE_TILELANG,
            "SGL_NPU_DISABLE_FUSED_GDN_DECODE_TILELANG",
        )
    )


def tilelang_fused_gdn_verify_enabled() -> bool:
    """Return True when TileLang fused 3-in-1 GDN verify+RMSNorm is available and enabled (arch35 / arch22 NPUIR)."""
    return (
        _sgl_fused_gdn_verify_rmsnorm is not None
        and _can_run_fused_gdn_verify_rmsnorm is not None
        and _create_gdn_verify_workspace is not None
        and _has_tilelang_for_current_npu()
        and not _is_env_disabled(
            envs.SGLANG_NPU_DISABLE_TILELANG, "SGL_NPU_DISABLE_TILELANG"
        )
        and not _is_env_disabled(
            envs.SGLANG_NPU_DISABLE_FUSED_GDN_VERIFY_TILELANG,
            "SGL_NPU_DISABLE_FUSED_GDN_VERIFY_TILELANG",
        )
    )


def tilelang_fused_gdn_prefill_enabled() -> bool:
    """Return True when TileLang fused GDN prefill (+ optional gated RMSNorm) is enabled (arch35 / arch22 NPUIR)."""
    return (
        _sgl_fused_gdn_prefill is not None
        and _can_run_fused_gdn_prefill is not None
        and _build_gdn_prefill_chunk_meta is not None
        and _has_tilelang_for_current_npu()
        and not _is_env_disabled(
            envs.SGLANG_NPU_DISABLE_TILELANG, "SGL_NPU_DISABLE_TILELANG"
        )
        and not _is_env_disabled(
            envs.SGLANG_NPU_DISABLE_FUSED_GDN_PREFILL_TILELANG,
            "SGL_NPU_DISABLE_FUSED_GDN_PREFILL_TILELANG",
        )
    )


def _unpack_fused_qkvz_ba(
    mixed_qkv: Tuple,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], float, str]:
    """Unpack a 2-tuple (qkvz, ba) or 5-tuple (qkvz, ba, norm_w, norm_eps, norm_act)."""
    if len(mixed_qkv) == 5:
        qkvz, ba, norm_weight, norm_eps, norm_act = mixed_qkv
        return qkvz, ba, norm_weight, float(norm_eps), str(norm_act)
    qkvz, ba = mixed_qkv
    return qkvz, ba, None, 1e-6, "silu"


def _is_npu_stream_capturing() -> bool:
    npu_mod = getattr(torch, "npu", None)
    return bool(
        npu_mod is not None
        and hasattr(npu_mod, "is_current_stream_capturing")
        and npu_mod.is_current_stream_capturing()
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
        backends = bound_linear_attn_backends()
        self.kernel_dispatcher = GDNKernelDispatcher(
            backends.decode, backends.prefill, backends.verify
        )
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

    def _prepare_mamba_track_metadata(self, forward_batch: ForwardBatch):
        if self.forward_metadata.has_mamba_track_mask:
            mamba_track_mask_indices = forward_batch.mamba_track_mask.nonzero(
                as_tuple=True
            )[0]
            self.forward_metadata.conv_states_mask_indices = (
                forward_batch.mamba_track_indices[mamba_track_mask_indices]
            )
        self._gdn_tl_chunk_meta = None
        self._gdn_tl_ckpt_idx = None
        self._gdn_tl_ckpt_dst = None
        forward_mode = getattr(forward_batch, "forward_mode", None)
        if (
            forward_mode is not None
            and tilelang_fused_gdn_prefill_enabled()
            and forward_mode.is_prefill()
            and not forward_mode.is_target_verify()
        ):
            seq_lens_cpu = forward_batch.extend_seq_lens_cpu
            if seq_lens_cpu is not None and len(seq_lens_cpu) > 0:
                dev = self.actual_seq_lengths.device
                self._gdn_tl_chunk_meta = _build_gdn_prefill_chunk_meta(
                    seq_lens_cpu, dev, chunk_size=self.mamba_chunk_size
                )
                if (
                    self.forward_metadata.has_mamba_track_mask
                    and self.forward_metadata.track_chunk_idx is not None
                    and self.forward_metadata.mamba_track_indices is not None
                    and self.forward_metadata.track_ssm_h_src is not None
                    and self.forward_metadata.track_ssm_h_src.numel() > 0
                ):
                    self._gdn_tl_ckpt_idx = self.forward_metadata.track_chunk_idx.to(
                        torch.int32
                    )
                    self._gdn_tl_ckpt_dst = (
                        self.forward_metadata.mamba_track_indices.to(torch.int32)
                    )

    def prepare_gdn_inputs(
        self,
        bs: int,
        forward_mode: ForwardMode,
        spec_info: Optional[Union[EagleDraftInput, EagleVerifyInput]],
    ):
        cache_indices = self.forward_metadata.mamba_cache_indices
        dev = cache_indices.device
        gdn_cache = getattr(self, "_gdn_const_cache", None)
        if gdn_cache is None:
            gdn_cache = {}
            self._gdn_const_cache = gdn_cache
        ones_key = ("ones", bs, dev)
        ones_t = gdn_cache.get(ones_key)
        if ones_t is None:
            ones_t = torch.ones([bs], dtype=torch.int32, device=dev)
            if not _is_npu_stream_capturing():
                gdn_cache[ones_key] = ones_t
        self.num_accept_tokens = ones_t
        if forward_mode.is_target_verify():
            seq_len = spec_info.draft_token_num
            v_key = ("verify", bs, cache_indices.shape[0], seq_len, dev)
            v_pair = gdn_cache.get(v_key)
            if v_pair is None:
                v_pair = (
                    torch.full([bs], seq_len, dtype=torch.int32, device=dev),
                    torch.arange(
                        cache_indices.shape[0] * seq_len,
                        dtype=torch.int32,
                        device=dev,
                    ),
                )
                if not _is_npu_stream_capturing():
                    gdn_cache[v_key] = v_pair
            self.actual_seq_lengths, self.ssm_state_indices = v_pair
        else:
            self.actual_seq_lengths = ones_t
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
        cw = layer.conv_weights
        key = RadixLinearAttention._conv_weights_t_cache_key(cw)
        w = getattr(layer, "_conv_weights_t", None)
        if w is not None and getattr(layer, "_conv_weights_t_key", None) == key:
            return w
        if (
            w is not None
            and cw.ndim == 2
            and w.shape == (cw.shape[1], cw.shape[0])
            and w.dtype == cw.dtype
            and w.device == cw.device
        ):
            with torch.inference_mode():
                w.copy_(cw.transpose(0, 1))
        else:
            with torch.no_grad():
                w = cw.transpose(0, 1).contiguous()
            layer._conv_weights_t = w
        layer._conv_weights_t_key = key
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
        bs = forward_batch.batch_size

        if isinstance(mixed_qkv, tuple):
            qkvz, ba, norm_weight, norm_eps, norm_act = _unpack_fused_qkvz_ba(mixed_qkv)
            qkv_dim = layer.q_dim + layer.k_dim + layer.v_dim
            nv = layer.num_v_heads
            conv_weights_t = self._get_conv_weights_t(layer)
            tl_decode_kwargs = (
                {"conv_bias": layer.bias} if _DECODE_SUPPORTS_CONV_BIAS else {}
            )
            if (
                tilelang_fused_gdn_decode_enabled()
                and (layer.bias is None or _DECODE_SUPPORTS_CONV_BIAS)
                and (norm_weight is not None or _DECODE_SUPPORTS_CONV_BIAS)
                and layer.conv_weights.shape[-1] == 4
                and conv_states.shape[1] >= 3
                and qkvz.shape[0] == bs
                and ba.shape[0] == bs
                and cache_indices.shape[0] == bs
                and layer.num_q_heads == layer.num_k_heads
                and layer.head_k_dim == layer.head_v_dim == 128
                and _can_run_fused_gdn_decode_rmsnorm(
                    qkvz,
                    ba,
                    conv_weights_t,
                    conv_states,
                    ssm_states,
                    cache_indices,
                    layer.A_log,
                    layer.dt_bias,
                    norm_weight,
                    layer.num_k_heads,
                    nv,
                    activation=norm_act,
                    **tl_decode_kwargs,
                )
            ):
                if not getattr(self, "_logged_tl_gdn_decode", False):
                    self._logged_tl_gdn_decode = True
                    logger.info(
                        "AscendGDNBackend: using TileLang fused 3-in-1 GDN Decode "
                        "(nk=%d, nv=%d, d=%d, win=%d, ssm=%s, bias=%s, activation=%s, dt_bias=%s, norm_w=%s)",
                        layer.num_k_heads,
                        nv,
                        layer.head_k_dim,
                        conv_states.shape[1],
                        ssm_states.dtype,
                        layer.bias is not None,
                        norm_act if norm_weight is not None else None,
                        layer.dt_bias.dtype,
                        norm_weight.dtype if norm_weight is not None else None,
                    )
                fused_out = _sgl_fused_gdn_decode_rmsnorm(
                    qkvz,
                    ba,
                    conv_weights_t,
                    conv_states,
                    ssm_states,
                    cache_indices,
                    layer.A_log,
                    layer.dt_bias,
                    norm_weight,
                    layer.num_k_heads,
                    nv,
                    scale=layer.head_k_dim**-0.5,
                    norm_eps=norm_eps,
                    activation=norm_act,
                    **tl_decode_kwargs,
                    impl="tilelang",
                )
                self._track_mamba_state_decode(
                    forward_batch,
                    conv_states,
                    ssm_states,
                    cache_indices,
                    layer_id=layer.layer_id,
                )
                if norm_weight is not None:
                    return (fused_out, NPU_FUSED_GDN_RMSNORM_SENTINEL)
                return fused_out.view(bs, nv, 128)
            # Runtime fallback if tuple inputs do not satisfy TileLang preconditions.
            mixed_qkv = qkvz[:, :qkv_dim].contiguous()
            b = ba[:, :nv].contiguous()
            a = ba[:, nv:].contiguous()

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
        prefill_z_source: Optional[torch.Tensor] = None
        prefill_norm_weight: Optional[torch.Tensor] = None
        prefill_norm_eps: float = 1e-6
        prefill_norm_act: str = "silu"
        if not is_target_verify and isinstance(mixed_qkv, tuple):
            (
                mixed_qkv,
                prefill_z_source,
                prefill_norm_weight,
                prefill_norm_eps,
                prefill_norm_act,
            ) = mixed_qkv
        if not is_target_verify:
            assert isinstance(mixed_qkv, torch.Tensor)
        seq_len = (
            mixed_qkv[0].shape[0]
            if isinstance(mixed_qkv, tuple)
            else mixed_qkv.shape[0]
        )

        query_start_loc = forward_metadata.query_start_loc
        cache_indices = forward_metadata.mamba_cache_indices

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
            batch_size = cache_indices.shape[0]
            draft_token_num = forward_batch.spec_info.draft_token_num
            num_heads, head_k_dim = layer.num_q_heads, layer.head_q_dim
            num_value_heads, head_v_dim = layer.num_v_heads, layer.head_v_dim

            if isinstance(mixed_qkv, tuple):
                qkvz, ba, norm_weight, norm_eps, norm_act = _unpack_fused_qkvz_ba(
                    mixed_qkv
                )
                num_token_padding = qkvz.shape[0]
                if (
                    not self.graph_mode
                    and forward_batch.global_num_token_non_padded_cpu is not None
                    and forward_batch.global_num_token_non_padded_cpu
                    != num_token_padding
                ):
                    non_pad = forward_batch.global_num_token_non_padded_cpu
                    qkvz = qkvz[:non_pad]
                    ba = ba[:non_pad]

                qkv_dim = layer.q_dim + layer.k_dim + layer.v_dim
                linear_layer_idx = self.state_layer_indices.get(layer.layer_id)
                num_linear_layers = len(self.state_layer_indices)
                conv_weights_t = self._get_conv_weights_t(layer)
                tl_verify_kwargs = (
                    {"conv_bias": layer.bias} if _VERIFY_SUPPORTS_CONV_BIAS else {}
                )
                if (
                    tilelang_fused_gdn_verify_enabled()
                    and self.topk <= 1
                    and batch_size > 0
                    and linear_layer_idx is not None
                    and num_linear_layers > 0
                    and self._fused_verify_ws is not None
                    and (layer.bias is None or _VERIFY_SUPPORTS_CONV_BIAS)
                    and (norm_weight is not None or _VERIFY_SUPPORTS_CONV_BIAS)
                    and layer.conv_weights.shape[-1] == 4
                    and layer.num_k_heads == num_heads
                    and head_k_dim == head_v_dim == 128
                    and conv_states.ndim == 3
                    and conv_states.shape[1] == draft_token_num + 2
                    and conv_states.shape[2] == qkv_dim
                    and _can_run_fused_gdn_verify_rmsnorm(
                        qkvz,
                        ba,
                        conv_weights_t,
                        conv_states,
                        layer.A_log,
                        layer.dt_bias,
                        ssm_states,
                        cache_indices,
                        norm_weight,
                        batch_size=batch_size,
                        k_ver=draft_token_num,
                        num_k_heads=num_heads,
                        num_v_heads=num_value_heads,
                        head_dim=head_k_dim,
                        query_start_loc=query_start_loc,
                        activation=norm_act,
                        **tl_verify_kwargs,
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
                    if not getattr(self, "_logged_tl_gdn_verify", False):
                        self._logged_tl_gdn_verify = True
                        logger.info(
                            "AscendGDNBackend: using TileLang fused 3-in-1 GDN Verify+RMSNorm "
                            "(nk=%d, nv=%d, d=%d, k_ver=%d, ssm=%s, bias=%s, activation=%s, graph=%s)",
                            num_heads,
                            num_value_heads,
                            head_k_dim,
                            draft_token_num,
                            ssm_states.dtype,
                            layer.bias is not None,
                            norm_act if norm_weight is not None else None,
                            self.graph_mode,
                        )
                    fused_out = _sgl_fused_gdn_verify_rmsnorm(
                        qkvz,
                        ba,
                        conv_weights_t,
                        conv_states,
                        layer.A_log,
                        layer.dt_bias,
                        ssm_states,
                        cache_indices,
                        norm_weight,
                        batch_size=batch_size,
                        k_ver=draft_token_num,
                        num_k_heads=num_heads,
                        num_v_heads=num_value_heads,
                        head_dim=head_k_dim,
                        norm_eps=norm_eps,
                        activation=norm_act,
                        query_start_loc=query_start_loc,
                        workspace=self._fused_verify_ws,
                        linear_layer_idx=linear_layer_idx,
                        **tl_verify_kwargs,
                        impl="tilelang",
                    )[0]
                    forward_metadata.fused_verify_active = True
                    if self.graph_mode:
                        self._captured_fused_verify_keys.add(
                            (batch_size, draft_token_num)
                        )
                    if norm_weight is not None:
                        if (not self.graph_mode) and fused_out.shape[
                            0
                        ] < num_token_padding:
                            fused_out = torch.cat(
                                [
                                    fused_out,
                                    fused_out.new_zeros(
                                        num_token_padding - fused_out.shape[0],
                                        fused_out.shape[1],
                                    ),
                                ],
                                dim=0,
                            )
                        return (fused_out, NPU_FUSED_GDN_RMSNORM_SENTINEL)
                    core_attn_out = fused_out.view(-1, num_value_heads, head_v_dim)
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
                # Runtime fallback if tuple inputs do not satisfy TileLang verify preconditions.
                mixed_qkv = qkvz[:, :qkv_dim].contiguous()
                b = ba[:, :num_value_heads].contiguous()
                a = ba[:, num_value_heads:].contiguous()
                seq_len = mixed_qkv.shape[0]
            else:
                num_token_padding = mixed_qkv.shape[0]
                if (
                    not self.graph_mode
                    and forward_batch.global_num_token_non_padded_cpu is not None
                    and forward_batch.global_num_token_non_padded_cpu
                    != num_token_padding
                ):
                    mixed_qkv = mixed_qkv[
                        : forward_batch.global_num_token_non_padded_cpu
                    ]
                    a = a[: forward_batch.global_num_token_non_padded_cpu]
                    b = b[: forward_batch.global_num_token_non_padded_cpu]
                    seq_len = forward_batch.global_num_token_non_padded_cpu

            num_accepted_tokens = torch.full(
                (batch_size,),
                draft_token_num,
                dtype=torch.int32,
                device=mixed_qkv.device,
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
            chunk_meta = getattr(self, "_gdn_tl_chunk_meta", None)
            qkv_dim = layer.q_dim + layer.k_dim + layer.v_dim
            tl_norm_weight = prefill_norm_weight if _PREFILL_SUPPORTS_NORM else None
            has_recompute_track = (
                forward_metadata.has_mamba_track_mask
                and getattr(forward_metadata, "track_ssm_recompute_dst", None)
                is not None
                and forward_metadata.track_ssm_recompute_dst.numel() > 0
            )
            can_run_prefill_kwargs = (
                {
                    "norm_weight": tl_norm_weight,
                    "activation": prefill_norm_act,
                    "z_source": prefill_z_source,
                    "z_offset": qkv_dim,
                }
                if _PREFILL_CAN_RUN_SUPPORTS_NORM
                else {}
            )
            if (
                tilelang_fused_gdn_prefill_enabled()
                and chunk_meta is not None
                and not has_recompute_track
                and layer.head_k_dim == 128
                and layer.head_q_dim == 128
                and layer.head_v_dim == 128
                and layer.num_q_heads == layer.num_k_heads
                and layer.q_dim == layer.num_k_heads * 128
                and layer.k_dim == layer.num_k_heads * 128
                and layer.v_dim == layer.num_v_heads * 128
                and mixed_qkv.shape[-1] == qkv_dim
                and _can_run_fused_gdn_prefill(
                    mixed_qkv,
                    a,
                    b,
                    layer.A_log,
                    layer.dt_bias,
                    ssm_states,
                    cache_indices,
                    query_start_loc,
                    layer.num_k_heads,
                    layer.num_v_heads,
                    **can_run_prefill_kwargs,
                )
            ):
                chunk_indices, chunk_offsets, _, total_valid = chunk_meta
                if not getattr(self, "_logged_tl_gdn_prefill", False):
                    self._logged_tl_gdn_prefill = True
                    logger.info(
                        "AscendGDNBackend: using TileLang fused GDN Prefill "
                        "(nk=%d, nv=%d, ssm=%s, fused_norm=%s, activation=%s)",
                        layer.num_k_heads,
                        layer.num_v_heads,
                        ssm_states.dtype,
                        tl_norm_weight is not None,
                        prefill_norm_act if tl_norm_weight is not None else None,
                    )
                tl_prefill_kwargs = (
                    {
                        "norm_weight": tl_norm_weight,
                        "norm_eps": prefill_norm_eps,
                        "activation": prefill_norm_act,
                        "z_source": prefill_z_source,
                        "z_offset": qkv_dim,
                    }
                    if tl_norm_weight is not None
                    else {}
                )
                core_attn_out = _sgl_fused_gdn_prefill(
                    mixed_qkv,
                    a,
                    b,
                    layer.A_log,
                    layer.dt_bias,
                    ssm_states,
                    cache_indices,
                    query_start_loc,
                    chunk_indices,
                    chunk_offsets,
                    layer.num_k_heads,
                    layer.num_v_heads,
                    total_valid_tokens=total_valid,
                    ckpt_chunk_idx=getattr(self, "_gdn_tl_ckpt_idx", None),
                    ckpt_dst_slots=getattr(self, "_gdn_tl_ckpt_dst", None),
                    **tl_prefill_kwargs,
                    impl="tilelang",
                )
                if (
                    forward_metadata.has_mamba_track_mask
                    and forward_metadata.track_ssm_final_src is not None
                    and forward_metadata.track_ssm_final_src.numel() > 0
                ):
                    ssm_states[forward_metadata.track_ssm_final_dst] = ssm_states[
                        forward_metadata.track_ssm_final_src
                    ]
                if tl_norm_weight is not None:
                    return (
                        core_attn_out.view(mixed_qkv.shape[0], layer.num_v_heads * 128),
                        NPU_FUSED_GDN_RMSNORM_SENTINEL,
                    )
                return core_attn_out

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
