# SPDX-License-Identifier: Apache-2.0
"""Joint Qwen3.5 reference and prompt conditioning with SGLang layerwise placement."""

import types
from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.sample.sampling_params import quality_allows
from sglang.multimodal_gen.runtime.distributed import (
    get_local_torch_device,
    get_sp_group,
    get_tp_sp_group,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.component_loader import (
    ComponentLoader,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_base_vae import (
    _broadcast_tensors_bucketed,
    _collect_state_layout,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_loader import (
    _Magi2TextEncoderStandIn,
    _Magi2WeightsLoader,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context_or_none,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.encoders.magi2_qwen_tp import (
    is_qwen_tp_enabled,
    load_qwen_tp_sharded_model,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_vision_cache import (
    embed_text_tokens_only,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.precision import resolve_component_precision

logger = init_logger(__name__)


def _decoder_range(rank, size):
    if not 0 <= rank < size <= 62:
        raise ValueError(f"Invalid MAGI-2 text partition {rank}/{size}")
    return 62 * rank // size, 62 * (rank + 1) // size


def _partition_model(model_cls, rank, size):
    # Preserve checkpoint indices until HF finishes loading the local weights.
    first, end = _decoder_range(rank, size)
    omitted = "|".join(str(i) for i in range(64) if not first <= i < end)

    class LocalQwen(model_cls):
        _keys_to_ignore_on_load_unexpected = [
            *(getattr(model_cls, "_keys_to_ignore_on_load_unexpected", None) or []),
            rf"language_model\.layers\.({omitted})\.",
            *([r"visual\.", r"language_model\.embed_tokens\."] if rank else []),
        ]

        def __init__(self, config, *args, **kwargs):
            super().__init__(config, *args, **kwargs)
            language = self.language_model
            for i in range(len(language.layers)):
                if not first <= i < end:
                    language.layers[i] = nn.Identity()
            if rank:
                self.visual = None

    return LocalQwen


try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover
    triton = None
    tl = None
    _HAS_TRITON = False

try:
    from sglang.kernels.ops.attention.fla.chunk import (
        chunk_gated_delta_rule as _sgl_chunk_gated_delta_rule,
    )
except ImportError:  # pragma: no cover
    _sgl_chunk_gated_delta_rule = None


def _gpu_qwen_fast_gdn_enabled() -> bool:
    return _HAS_TRITON and torch.cuda.is_available() and envs.SGLANG_MAGI2_QWEN_FAST


_rocm_qwen_fast_gdn_enabled = _gpu_qwen_fast_gdn_enabled

_allow_text_fast_gdn: ContextVar[bool] = ContextVar(
    "magi2_allow_text_fast_gdn", default=True
)


@contextmanager
def use_text_encoder_quality(quality: str):
    """Disable fused GPU GDN fast paths for quality='exact' requests."""
    token = _allow_text_fast_gdn.set(quality_allows(quality, "lossless"))
    try:
        yield
    finally:
        _allow_text_fast_gdn.reset(token)


def _text_fast_gdn_allowed() -> bool:
    if not _allow_text_fast_gdn.get():
        return False
    ctx = get_forward_context_or_none()
    if ctx is not None and ctx.forward_batch is not None:
        params = getattr(ctx.forward_batch, "sampling_params", None)
        if getattr(params, "quality", None) == "exact":
            return False
    return True


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["L"])
    def _causal_conv1d_k4_silu_kernel(
        x_ptr,  # [B, C, L] contiguous
        w_ptr,  # [C, 4] contiguous
        b_ptr,  # [C]
        out_ptr,  # [B, C, L] contiguous
        C,
        L,
        HAS_BIAS: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        pid_l = tl.program_id(0).to(tl.int64)
        bc = tl.program_id(1).to(tl.int64)
        c_idx = bc % C
        l_i64 = tl.cast(L, tl.int64)
        l_offs = pid_l * BLOCK_L + tl.arange(0, BLOCK_L).to(tl.int64)
        mask = l_offs < l_i64
        base = bc * l_i64

        w0 = tl.load(w_ptr + c_idx * 4 + 0).to(tl.float32)
        w1 = tl.load(w_ptr + c_idx * 4 + 1).to(tl.float32)
        w2 = tl.load(w_ptr + c_idx * 4 + 2).to(tl.float32)
        w3 = tl.load(w_ptr + c_idx * 4 + 3).to(tl.float32)

        x0 = tl.load(
            x_ptr + base + (l_offs - 3), mask=(l_offs >= 3) & mask, other=0.0
        ).to(tl.float32)
        x1 = tl.load(
            x_ptr + base + (l_offs - 2), mask=(l_offs >= 2) & mask, other=0.0
        ).to(tl.float32)
        x2 = tl.load(
            x_ptr + base + (l_offs - 1), mask=(l_offs >= 1) & mask, other=0.0
        ).to(tl.float32)
        x3 = tl.load(x_ptr + base + l_offs, mask=mask, other=0.0).to(tl.float32)

        acc = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3
        if HAS_BIAS:
            # Match aten::miopen_depthwise_convolution + separate bias add_ rounding.
            acc = acc.to(x_ptr.dtype.element_ty).to(tl.float32)
            acc += tl.load(b_ptr + c_idx).to(tl.float32)
        acc_d = acc.to(x_ptr.dtype.element_ty).to(tl.float32)
        y = (acc_d * tl.sigmoid(acc_d)).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + base + l_offs, y, mask=mask)


def triton_causal_conv1d_k4_silu(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor:
    """Fused depthwise causal Conv1d (kernel_size=4) + SiLU avoiding MIOpen Conv1d cold spikes."""
    x_c = x.contiguous()
    w_c = weight.reshape(weight.shape[0], 4).contiguous()
    b, c, length = x_c.shape
    out = torch.empty_like(x_c)
    block_l = 128
    bias_arg = bias.contiguous() if bias is not None else x_c
    with torch.cuda.device(x_c.device):
        _causal_conv1d_k4_silu_kernel[(triton.cdiv(length, block_l), b * c)](
            x_c,
            w_c,
            bias_arg,
            out,
            c,
            length,
            HAS_BIAS=bias is not None,
            BLOCK_L=block_l,
            num_warps=4,
        )
    return out


_GDN_REQUIRED_ATTRS = (
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_b",
    "in_proj_a",
    "conv1d",
    "conv_kernel_size",
    "activation",
    "key_dim",
    "value_dim",
    "head_k_dim",
    "head_v_dim",
    "num_k_heads",
    "num_v_heads",
    "A_log",
    "dt_bias",
    "norm",
    "out_proj",
)


_FLA_DUMMY_STATE_CACHE: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}
_FLA_SENTINEL_IDX_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}


def _get_fla_sentinel_args(
    device: torch.device, dtype: torch.dtype, batch_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    # SGLang's FLA chunk_delta_h kernel loads initial_state_indices[i_n] and forms
    # `initial_state + index * stride` before guarding reads/writes on `index >= 0`.
    # Passing a cached -1 sentinel guarantees zero reads/writes to the dummy tensor.
    state_key = (device, dtype)
    dummy_state = _FLA_DUMMY_STATE_CACHE.get(state_key)
    if dummy_state is None:
        dummy_state = torch.empty((1, 1, 1, 1), device=device, dtype=dtype)
        _FLA_DUMMY_STATE_CACHE[state_key] = dummy_state

    idx_key = (device, batch_size)
    sentinel_idx = _FLA_SENTINEL_IDX_CACHE.get(idx_key)
    if sentinel_idx is None:
        sentinel_idx = torch.full((batch_size,), -1, device=device, dtype=torch.int64)
        _FLA_SENTINEL_IDX_CACHE[idx_key] = sentinel_idx

    return dummy_state, sentinel_idx


def _install_gpu_fast_gdn_on_model(model: nn.Module) -> int:
    """Patch Qwen3.5 GatedDeltaNet layers on this instance only (no global mutation).

    Replaces transformers' slow PyTorch fallbacks (F.conv1d depthwise +
    torch_chunk_gated_delta_rule which launches 1,400+ bmm/trsm calls when
    flash-linear-attention is absent) with Triton causal_conv1d_k4_silu and
    SGLang's FLA Triton chunk_gated_delta_rule on GPU tensors (CUDA and ROCm).
    """
    if not _gpu_qwen_fast_gdn_enabled():
        return 0
    try:
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            apply_mask_to_padding_states,
            torch_chunk_gated_delta_rule,
        )
    except ImportError:
        return 0

    layers = getattr(getattr(model, "language_model", None), "layers", None)
    if layers is None:
        return 0

    def _fast_gdn_forward(
        self_gdn,
        hidden_states: torch.Tensor,
        cache_params=None,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ):
        if (
            not _gpu_qwen_fast_gdn_enabled()
            or not _text_fast_gdn_allowed()
            or not hidden_states.is_cuda
            or cache_params is not None
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or self_gdn.conv_kernel_size != 4
            or self_gdn.activation not in ("silu", "swish")
        ):
            return self_gdn._orig_gdn_forward(
                hidden_states,
                cache_params=cache_params,
                attention_mask=attention_mask,
                **kwargs,
            )

        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        batch_size, seq_len, _ = hidden_states.shape

        mixed_qkv = self_gdn.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self_gdn.in_proj_z(hidden_states).reshape(
            batch_size, seq_len, -1, self_gdn.head_v_dim
        )
        b = self_gdn.in_proj_b(hidden_states)
        a = self_gdn.in_proj_a(hidden_states)

        mixed_qkv = triton_causal_conv1d_k4_silu(
            mixed_qkv, self_gdn.conv1d.weight.squeeze(1), self_gdn.conv1d.bias
        )
        mixed_qkv = mixed_qkv.transpose(1, 2)

        query, key, value = torch.split(
            mixed_qkv, [self_gdn.key_dim, self_gdn.key_dim, self_gdn.value_dim], dim=-1
        )
        query = query.reshape(batch_size, seq_len, -1, self_gdn.head_k_dim)
        key = key.reshape(batch_size, seq_len, -1, self_gdn.head_k_dim)
        value = value.reshape(batch_size, seq_len, -1, self_gdn.head_v_dim)

        beta = b.sigmoid()
        g = -self_gdn.A_log.float().exp() * F.softplus(a.float() + self_gdn.dt_bias)

        use_fla = (
            _sgl_chunk_gated_delta_rule is not None
            and query.dtype in (torch.bfloat16, torch.float16)
            and envs.SGLANG_MAGI2_QWEN_FLA_GDN
        )
        if use_fla:
            dummy_state, sentinel_idx = _get_fla_sentinel_args(
                query.device, query.dtype, batch_size
            )
            core_attn_out, _, _ = _sgl_chunk_gated_delta_rule(
                query.contiguous(),
                key.contiguous(),
                value.contiguous(),
                g.contiguous(),
                beta.contiguous(),
                initial_state=dummy_state,
                initial_state_indices=sentinel_idx,
                cu_seqlens=None,
                use_qk_l2norm_in_kernel=True,
                inplace_update=False,
            )
        else:
            if self_gdn.num_v_heads // self_gdn.num_k_heads > 1:
                rep = self_gdn.num_v_heads // self_gdn.num_k_heads
                query = query.repeat_interleave(rep, dim=2)
                key = key.repeat_interleave(rep, dim=2)
            core_attn_out, _ = torch_chunk_gated_delta_rule(
                query,
                key,
                value,
                g=g,
                beta=beta,
                initial_state=None,
                output_final_state=False,
                use_qk_l2norm_in_kernel=True,
                cu_seqlens=kwargs.pop("cu_seq_lens_q", None),
                **kwargs,
            )

        core_attn_out = core_attn_out.reshape(-1, self_gdn.head_v_dim)
        z = z.reshape(-1, self_gdn.head_v_dim)
        core_attn_out = self_gdn.norm(core_attn_out, z).reshape(batch_size, seq_len, -1)
        return self_gdn.out_proj(core_attn_out)

    patched = 0
    for layer in layers:
        la = getattr(layer, "linear_attn", None)
        if (
            la is not None
            and not hasattr(la, "_orig_gdn_forward")
            and all(hasattr(la, attr) for attr in _GDN_REQUIRED_ATTRS)
        ):
            la._orig_gdn_forward = la.forward
            la.forward = types.MethodType(_fast_gdn_forward, la)
            patched += 1
    return patched


_install_rocm_fast_gdn_on_model = _install_gpu_fast_gdn_on_model


def _ascend_conv(kernel, layer, x):
    batch, length, channels = x.shape
    indices = torch.arange(batch + 1, device=x.device, dtype=torch.int32)
    out = kernel(
        x.reshape(-1, channels).contiguous(),
        layer.conv1d.weight.squeeze(1).T.contiguous(),
        bias=layer.conv1d.bias,
        conv_states=x.new_zeros(batch, 3, channels),
        query_start_loc=indices * length,
        cache_indices=indices[:-1],
        has_initial_state=torch.zeros(batch, device=x.device, dtype=torch.bool),
        activation_mode=1,
        pad_slot_id=-1,
        run_mode=0,
    )
    return out.reshape_as(x)


def _ascend_gdn(kernel, normalize, q, k, v, g, beta):
    batch, length, heads, dim = v.shape
    if q.shape[2] != heads:
        groups = heads // q.shape[2]
        q = q.repeat_interleave(groups, dim=2)
        k = k.repeat_interleave(groups, dim=2)
    # The Ascend prefill kernel takes packed tokens and one state per prompt.
    state_shape = (heads, dim, k.shape[-1])
    chunks = batch * ((length + 63) // 64)
    state = v.new_zeros((batch, *state_shape), dtype=torch.float32)
    out, _ = kernel(
        normalize(q.flatten(0, 1).contiguous()),
        normalize(k.flatten(0, 1).contiguous()),
        v.flatten(0, 1).contiguous(),
        beta=beta.flatten(0, 1).contiguous(),
        g=g.flatten(0, 1).float().contiguous(),
        initial_state=state,
        actual_seq_lengths=torch.full(
            (batch,), length, dtype=torch.int32, device=v.device
        ),
        scale=k.shape[-1] ** -0.5,
        chunk_state=state.new_empty((chunks, *state_shape)),
    )
    return out.reshape_as(v)


def _torch_npu_gdn(kernel, q, k, v, g, beta):
    batch, length, heads, dim = v.shape
    dk = k.shape[-1]
    if q.shape[2] != heads:
        groups = heads // q.shape[2]
        q = q.repeat_interleave(groups, dim=2)
        k = k.repeat_interleave(groups, dim=2)
    qn = (
        F.normalize(q.float(), p=2, dim=-1, eps=1e-6)
        .to(q.dtype)
        .reshape(-1, heads, dk)
        .contiguous()
    )
    kn = (
        F.normalize(k.float(), p=2, dim=-1, eps=1e-6)
        .to(k.dtype)
        .reshape(-1, heads, dk)
        .contiguous()
    )
    vn = v.reshape(-1, heads, dim).contiguous()
    bn = beta.reshape(-1, heads).contiguous()
    gn = g.reshape(-1, heads).float().contiguous()
    state = v.new_zeros((batch, heads, dim, dk), dtype=torch.float32)
    seq_lens = torch.full((batch,), length, dtype=torch.int32, device=v.device)
    out, _ = kernel(
        qn,
        kn,
        vn,
        beta=bn,
        initial_state=state,
        actual_seq_lengths=seq_lens,
        scale=dk**-0.5,
        g=gn,
    )
    return out.reshape_as(v)


def _legacy_npu_gdn(kernel, q, k, v, g, beta):
    if q.shape[2] != v.shape[2]:
        groups = v.shape[2] // q.shape[2]
        q = q.repeat_interleave(groups, dim=2)
        k = k.repeat_interleave(groups, dim=2)
    return kernel(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g=g.float().contiguous(),
        beta=beta.contiguous(),
        initial_state=None,
        output_final_state=False,
        use_qk_l2norm_in_kernel=True,
    )[0]


def _install_npu_prefill(model):
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5GatedDeltaNet,
        apply_mask_to_padding_states,
        torch_chunk_gated_delta_rule,
    )

    conv = gdn = native_gdn = legacy = None
    l2norm_fwd = None
    try:
        import torch_npu

        native_gdn = getattr(torch_npu, "npu_chunk_gated_delta_rule", None)
    except (ImportError, OSError, AttributeError):
        native_gdn = None
    try:
        from sgl_kernel_npu.operators.mamba import causal_conv1d as conv
    except (ImportError, OSError, AttributeError) as exc:
        logger.warning("[magi2] Qwen using native convolution: %s", exc)
    try:
        from sgl_kernel_npu.operators.attention.gdn import chunk_gated_delta_rule as gdn
        from sgl_kernel_npu.operators.norm import l2norm_fwd
    except (ImportError, OSError, AttributeError):
        gdn = None
        l2norm_fwd = None
        try:
            from sgl_kernel_npu.operators.attention.gdn import (
                chunk_gated_delta_rule_npu as legacy,
            )
        except (ImportError, OSError, AttributeError) as exc:
            if native_gdn is None:
                logger.warning("[magi2] Qwen using reference chunk GDN: %s", exc)

    if conv is None and gdn is None and native_gdn is None and legacy is None:
        return

    def convolve(layer, x):
        nonlocal conv
        if conv is not None:
            try:
                out = _ascend_conv(conv, layer, x)
            except (RuntimeError, TypeError, AttributeError) as exc:
                if "out of memory" in str(exc).lower():
                    raise
                logger.warning("[magi2] Qwen convolution fallback: %s", exc)
                conv = None
            else:
                logger.info_once("[magi2] Qwen using Ascend causal convolution")
                return out
        return F.silu(layer.conv1d(x.transpose(1, 2))[..., : x.shape[1]]).transpose(
            1, 2
        )

    def delta_rule(q, k, v, g, beta):
        nonlocal gdn, native_gdn, legacy
        if gdn is not None:
            try:
                out = _ascend_gdn(gdn, l2norm_fwd, q, k, v, g, beta)
            except (RuntimeError, TypeError, AttributeError) as exc:
                if "out of memory" in str(exc).lower():
                    raise
                logger.warning("[magi2] Qwen Ascend GDN fallback: %s", exc)
                gdn = None
            else:
                logger.info_once("[magi2] Qwen using Ascend chunk GDN")
                return out
        if legacy is not None and q.shape[0] == 1:
            try:
                out = _legacy_npu_gdn(legacy, q, k, v, g, beta)
            except (RuntimeError, TypeError, AttributeError) as exc:
                if "out of memory" in str(exc).lower():
                    raise
                logger.warning("[magi2] Qwen legacy GDN fallback: %s", exc)
                legacy = None
            else:
                logger.info_once("[magi2] Qwen using legacy chunk GDN")
                return out
        if native_gdn is not None:
            try:
                out = _torch_npu_gdn(native_gdn, q, k, v, g, beta)
            except (RuntimeError, TypeError, AttributeError) as exc:
                if "out of memory" in str(exc).lower():
                    raise
                logger.warning("[magi2] Qwen torch_npu GDN fallback: %s", exc)
                native_gdn = None
            else:
                logger.info_once("[magi2] Qwen using torch_npu chunk GDN")
                return out
        return _legacy_npu_gdn(torch_chunk_gated_delta_rule, q, k, v, g, beta)

    def forward(layer, hidden_states, *args, attention_mask=None, **kwargs):
        if (
            args
            or hidden_states.device.type != "npu"
            or hidden_states.dtype != torch.bfloat16
            or not hidden_states.shape[1]
            or layer.conv_kernel_size != 4
            or layer.head_k_dim != 128
            or layer.head_v_dim != 128
            or layer.activation not in ("silu", "swish")
            or any(
                kwargs.get(name) is not None
                for name in (
                    "cache",
                    "cache_params",
                    "past_key_values",
                    "cu_seq_lens_q",
                    "cu_seq_lens_k",
                    "seq_idx",
                )
            )
        ):
            return layer._magi2_original_forward(
                hidden_states, *args, attention_mask=attention_mask, **kwargs
            )

        hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)
        batch, length, _ = hidden_states.shape
        mixed = convolve(layer, layer.in_proj_qkv(hidden_states))
        q, k, v = mixed.split((layer.key_dim, layer.key_dim, layer.value_dim), dim=-1)
        q = q.reshape(batch, length, -1, layer.head_k_dim)
        k = k.reshape_as(q)
        v = v.reshape(batch, length, -1, layer.head_v_dim)
        beta = layer.in_proj_b(hidden_states).sigmoid()
        g = -layer.A_log.float().exp() * F.softplus(
            layer.in_proj_a(hidden_states).float() + layer.dt_bias
        )
        out = delta_rule(q, k, v, g, beta)
        z = layer.in_proj_z(hidden_states)
        out = layer.norm(
            out.reshape(-1, layer.head_v_dim), z.reshape(-1, layer.head_v_dim)
        )
        return layer.out_proj(out.reshape(batch, length, -1))

    for layer in model.modules():
        if isinstance(layer, Qwen3_5GatedDeltaNet):
            layer._magi2_original_forward = layer.forward
            layer.forward = types.MethodType(forward, layer)


def _capture_module_cpu_snapshot(
    module: nn.Module, *, detach_to_empty: bool = False
) -> tuple[
    list[tuple[nn.Parameter, torch.Tensor]],
    list[tuple[nn.Module, str, torch.Tensor]],
]:
    param_refs: list[tuple[nn.Parameter, torch.Tensor]] = []
    buffer_refs: list[tuple[nn.Module, str, torch.Tensor]] = []
    seen_params: set[int] = set()
    with torch.inference_mode(False), torch.no_grad():
        for owner in module.modules():
            for param in owner._parameters.values():
                if param is None or id(param) in seen_params:
                    continue
                seen_params.add(id(param))
                host = (
                    param.data
                    if param.device.type == "cpu"
                    else param.detach().to("cpu", copy=True)
                )
                param.data = (
                    torch.empty(0, dtype=host.dtype) if detach_to_empty else host
                )
                param_refs.append((param, host))
            for name, buf in owner._buffers.items():
                if buf is None:
                    continue
                host = (
                    buf
                    if buf.device.type == "cpu"
                    else buf.detach().to("cpu", copy=True)
                )
                owner._buffers[name] = (
                    torch.empty(0, dtype=host.dtype) if detach_to_empty else host
                )
                buffer_refs.append((owner, name, host))
    return param_refs, buffer_refs


def _materialize_cpu_snapshot(
    param_refs: list[tuple[nn.Parameter, torch.Tensor]],
    buffer_refs: list[tuple[nn.Module, str, torch.Tensor]],
    device: torch.device,
) -> None:
    with torch.inference_mode(False), torch.no_grad():
        for param, host in param_refs:
            param.data = host.to(device, non_blocking=True)
        for owner, name, host in buffer_refs:
            owner._buffers[name] = host.to(device, non_blocking=True)


def _release_cpu_snapshot(
    param_refs: list[tuple[nn.Parameter, torch.Tensor]],
    buffer_refs: list[tuple[nn.Module, str, torch.Tensor]],
    device: torch.device | None = None,
) -> None:
    with torch.inference_mode(False), torch.no_grad():
        for param, host in param_refs:
            param.data = host
        for owner, name, host in buffer_refs:
            owner._buffers[name] = host
    if device is not None and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


class _Magi2BaseTextEncoder(LayerwiseOffloadableModuleMixin, nn.Module):
    """Keep the checkpoint's SDPA and BF16 rounding for the exact path."""

    layerwise_offload_dit_group_enabled = False
    layer_names = ["model.language_model.layers"]
    host_resident_table_names = ["model.language_model.embed_tokens"]

    def __init__(
        self,
        model,
        *,
        tp_rank: int = 0,
        tp_size: int = 1,
        vision_peer_module: nn.Module | None = None,
        layer_rank: int = 0,
        layer_size: int = 1,
    ):
        super().__init__()
        language = model.language_model
        config = language.config
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        # Ascend assigns whole decoder layers to ranks instead of splitting tensors.
        self.sharded = layer_size > 1
        if self.tp_size > 1:
            if self.sharded:
                raise ValueError("MAGI-2 text TP and layer partitioning are exclusive")
            if config.hidden_size != 5120 or len(language.layers) != 62:
                raise ValueError(
                    "MAGI-2 Base TP encoder requires 62 Qwen3.5-27B layers"
                )
            if self.tp_rank != 0:
                self.host_resident_table_names = []
        else:
            if (
                config.hidden_size != 5120
                or config.num_hidden_layers != 64
                or len(language.layers) != 64
            ):
                raise ValueError(
                    "MAGI-2 Base requires the 64-layer Qwen3.5-27B encoder"
                )
            # With output_hidden_states=[61], Transformers counts decoder outputs
            # from zero, excluding the input embeddings. MAGI-2 consumes block 61
            # before the final RMSNorm. Trim after validating the full checkpoint
            # and before layerwise offload enumerates the stack.
            first, end = _decoder_range(layer_rank, layer_size)
            language.layers = language.layers[first:end]
            if self.sharded:
                # Renumber the local layers for offload and the HF mask lookup.
                config.num_hidden_layers = end - first
                config.layer_types = config.layer_types[first:end]
                if layer_rank:
                    self.host_resident_table_names = []
                logger.info(
                    "[magi2] text rank %d/%d owns Qwen layers [%d, %d)",
                    layer_rank,
                    layer_size,
                    first,
                    end,
                )
        language.norm = nn.Identity()
        self.model = model
        self._rocm_fast_gdn_layers = _install_gpu_fast_gdn_on_model(model)
        self._visual_offloaded = False
        self._visual_cpu_params: list[tuple[nn.Parameter, torch.Tensor]] = []
        self._visual_cpu_buffers: list[tuple[nn.Module, str, torch.Tensor]] = []
        # Non-Module holder on TP peer ranks so LayerwiseOffload / self.to(device)
        # keeps the ~879 MiB peer vision tower off GPU HBM outside Stage 2 ViT.
        self.vision_peer: _VisionPeer | None = (
            _VisionPeer(vision_peer_module) if vision_peer_module is not None else None
        )

    def enable_gpu_fast_gdn(self) -> int:
        """Install per-instance GPU Triton Conv1d + FLA GDN kernels (idempotent)."""
        self._rocm_fast_gdn_layers += _install_gpu_fast_gdn_on_model(self.model)
        return self._rocm_fast_gdn_layers

    enable_rocm_fast_gdn = enable_gpu_fast_gdn

    def _capture_visual_cpu_snapshot(self, *, detach_to_empty: bool = False) -> bool:
        visual = getattr(self.model, "visual", None)
        if not isinstance(visual, nn.Module):
            return False
        param_refs, buffer_refs = _capture_module_cpu_snapshot(
            visual, detach_to_empty=detach_to_empty
        )
        self._visual_cpu_params = param_refs
        self._visual_cpu_buffers = buffer_refs
        return bool(param_refs or buffer_refs)

    def _materialize_visual(self, device: torch.device) -> None:
        _materialize_cpu_snapshot(
            self._visual_cpu_params, self._visual_cpu_buffers, device
        )

    def _release_visual(self, device: torch.device | None = None) -> None:
        _release_cpu_snapshot(self._visual_cpu_params, self._visual_cpu_buffers, device)

    def _clear_visual_cpu_snapshot(self) -> None:
        self._visual_cpu_params.clear()
        self._visual_cpu_buffers.clear()
        self._visual_offloaded = False

    def configure_layerwise_offload(self, server_args, **kwargs):
        # Avoid a second, pageable copy of the decoder when weights aren't pinned.
        self.layerwise_prefer_mapped = not server_args.pin_cpu_memory
        # Detach visual weights onto host before LayerwiseOffload's self.to(device)
        # so the ~879 MiB vision tower never occupies GPU HBM at startup or during
        # plain T2V / DiT denoising.
        captured = self._capture_visual_cpu_snapshot(detach_to_empty=True)
        try:
            super().configure_layerwise_offload(server_args, **kwargs)
        except BaseException:
            if captured:
                self._release_visual()
                self._clear_visual_cpu_snapshot()
            raise
        if captured:
            self._release_visual()
            if self.layerwise_offload_managers:
                self._visual_offloaded = True
            else:
                self._clear_visual_cpu_snapshot()

    def _embed_media(self, input_ids, inputs):
        """Run the vision tower on one reference at a time in checkpoint order."""
        model = self.model
        visual = getattr(model, "visual", None)
        merge_area = visual.spatial_merge_size**2
        visual_dtype = getattr(visual, "dtype", None)
        if not isinstance(visual_dtype, torch.dtype):
            visual_dtype = None
        slots_by_kind: dict[str, torch.Tensor] = {}
        for kind, key in (
            ("image", "pixel_values"),
            ("video", "pixel_values_videos"),
        ):
            if key in inputs:
                token_id = getattr(model.config, f"{kind}_token_id")
                slots_by_kind[kind] = (input_ids[0] == token_id).nonzero(as_tuple=True)[
                    0
                ]
        media_slots = (
            torch.cat(list(slots_by_kind.values()), dim=0)
            if slots_by_kind
            else input_ids.new_empty((0,), dtype=torch.long)
        )
        embeds = embed_text_tokens_only(model, input_ids, media_slots)
        offloaded_for_call = (
            self._visual_offloaded
            and isinstance(visual, nn.Module)
            and input_ids.device.type != "cpu"
        )
        if offloaded_for_call:
            self._materialize_visual(input_ids.device)
        try:
            for kind, key in (
                ("image", "pixel_values"),
                ("video", "pixel_values_videos"),
            ):
                if key not in inputs:
                    continue
                layouts = inputs[f"{kind}_grid_thw"]
                sizes = layouts.prod(dim=-1).tolist()
                pixels = inputs[key].split(sizes)
                slots = slots_by_kind[kind]
                positions = slots.split([size // merge_area for size in sizes])
                encode = getattr(model, f"get_{kind}_features")
                for raw, grid, at in zip(
                    pixels, layouts.split(1), positions, strict=True
                ):
                    raw_dev = (
                        raw.to(
                            device=input_ids.device,
                            dtype=visual_dtype,
                            non_blocking=True,
                        )
                        if visual_dtype is not None
                        else raw.to(input_ids.device, non_blocking=True)
                    )
                    features = encode(raw_dev, grid, return_dict=True)
                    embeds[0, at] = features.pooler_output[0].to(embeds.dtype)
                    del raw_dev, features
                del pixels
        finally:
            if offloaded_for_call:
                self._release_visual(input_ids.device)
        return embeds

    def forward(
        self, input_ids=None, attention_mask=None, hidden=None, positions=None, **inputs
    ):
        # Keep plain text and audio-only prompts independent of any M-RoPE
        # state left by a previous request.
        if hidden is not None:
            kwargs = {"inputs_embeds": hidden, "position_ids": positions}
        elif "inputs_embeds" in inputs:
            kwargs = {"inputs_embeds": inputs["inputs_embeds"]}
            if "position_ids" in inputs:
                kwargs["position_ids"] = inputs["position_ids"]
        elif "pixel_values" in inputs or "pixel_values_videos" in inputs:
            embeds = self._embed_media(input_ids, inputs)
            positions, _ = self.model.get_rope_index(
                input_ids=input_ids,
                attention_mask=attention_mask,
                mm_token_type_ids=inputs["mm_token_type_ids"],
                image_grid_thw=inputs.get("image_grid_thw"),
                video_grid_thw=inputs.get("video_grid_thw"),
            )
            kwargs = {"inputs_embeds": embeds, "position_ids": positions}
            del embeds, positions
        else:
            kwargs = {"input_ids": input_ids}
        outputs = self.model.language_model(
            **kwargs,
            attention_mask=attention_mask,
            use_cache=False,
            output_hidden_states=False,
            return_dict=True,
        )
        if self.sharded:
            return outputs.last_hidden_state.contiguous(), kwargs.get("position_ids")
        last_hidden = outputs.last_hidden_state
        del outputs, kwargs
        return last_hidden


class _VisionPeer:
    """Host-resident Qwen3.5 vision tower on non-zero SP ranks (0 MiB GPU HBM at rest).

    Holds a host CPU parameter/buffer snapshot so releasing after ViT drops GPU
    tensors with zero D2H copy or CPU reallocation.
    """

    def __init__(self, visual: nn.Module) -> None:
        self.visual = visual
        self._cpu_params, self._cpu_buffers = _capture_module_cpu_snapshot(visual)

    @property
    def dtype(self) -> torch.dtype:
        return self.visual.dtype

    @contextmanager
    def on_device(self, device: torch.device):
        if device.type == "cpu":
            yield self.visual
            return
        _materialize_cpu_snapshot(self._cpu_params, self._cpu_buffers, device)
        try:
            yield self.visual
        finally:
            _release_cpu_snapshot(self._cpu_params, self._cpu_buffers, device)


class _Magi2BaseVisionPeer(_Magi2TextEncoderStandIn):
    """Text-encoder stand-in on peer SP ranks with a CPU-offloaded Qwen3.5 visual tower."""

    def __init__(self, visual: nn.Module | None) -> None:
        super().__init__()
        # Stored on a non-Module holder so LayerwiseOffload / self.to(device)
        # never moves the ~879 MiB vision tower onto GPU HBM outside Stage 2 ViT.
        self.vision_peer: _VisionPeer | None = (
            _VisionPeer(visual) if visual is not None else None
        )


def _build_empty_peer_visual(component_model_path: str) -> nn.Module:
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

    cfg = AutoConfig.from_pretrained(component_model_path, local_files_only=True)
    vision_cfg = cfg.vision_config
    vision_cfg._attn_implementation = "sdpa"
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            visual = Qwen3_5VisionModel(vision_cfg)
        visual = visual.to_empty(device=torch.device("cpu"))
    finally:
        torch.set_default_dtype(prev_dtype)
    return visual.eval().requires_grad_(False)


def _broadcast_peer_visual(
    *,
    sp_group,
    component_model_path: str,
    rank0_visual: nn.Module | None,
) -> nn.Module | None:
    """Broadcast rank 0's CPU Qwen3.5 vision tower to peer SP ranks over xGMI/NVLink."""
    if (
        sp_group.world_size <= 1
        or not (dist.is_available() and dist.is_initialized())
        or sp_group.device_group is None
    ):
        return None
    rank = sp_group.rank_in_group
    src_rank = sp_group.ranks[0]
    bcast_group = sp_group.device_group
    cpu = torch.device("cpu")
    bcast_device = (
        cpu if dist.get_backend(bcast_group) == "gloo" else get_local_torch_device()
    )
    ctrl_group = sp_group.cpu_group if sp_group.cpu_group is not None else bcast_group
    ctrl_device = cpu if dist.get_backend(ctrl_group) == "gloo" else bcast_device

    header = torch.zeros(3, dtype=torch.int64, device=ctrl_device)
    tensors: list[torch.Tensor] = []
    if rank == 0 and rank0_visual is not None:
        tensors, total_bytes, digest_i64 = _collect_state_layout(
            rank0_visual, "qwen3_5_visual"
        )
        header[0] = 1
        header[1] = total_bytes
        header[2] = digest_i64

    dist.broadcast(header, src=src_rank, group=ctrl_group)
    ok_src, expected_bytes, expected_digest = header.tolist()
    if not ok_src or expected_bytes <= 0:
        return None

    peer_visual: nn.Module | None = None
    ready = torch.ones(1, dtype=torch.int64, device=ctrl_device)
    if rank != 0:
        try:
            peer_visual = _build_empty_peer_visual(component_model_path)
            tensors, local_bytes, local_digest = _collect_state_layout(
                peer_visual, "qwen3_5_visual"
            )
            if local_bytes != expected_bytes or local_digest != expected_digest:
                logger.warning(
                    "[magi2] Peer Qwen3.5 visual layout mismatch (%d/%d vs %d/%d); "
                    "disabling multi-rank ViT DP.",
                    local_bytes,
                    local_digest,
                    expected_bytes,
                    expected_digest,
                )
                peer_visual = None
                ready.fill_(0)
        except Exception:
            logger.warning(
                "[magi2] Failed to initialize peer Qwen3.5 visual tower; "
                "disabling multi-rank ViT DP.",
                exc_info=True,
            )
            peer_visual = None
            ready.fill_(0)

    dist.all_reduce(ready, op=dist.ReduceOp.MIN, group=ctrl_group)
    if int(ready.item()) == 0:
        return None

    _broadcast_tensors_bucketed(
        tensors,
        total_bytes=expected_bytes,
        src_rank=src_rank,
        is_src=(rank == 0),
        group=bcast_group,
        bcast_device=bcast_device,
    )
    return peer_visual


@torch.no_grad()
def _quantize_text_mxfp8(encoder, device):
    """Quantize only local decoder projections, staging one matrix at a time."""
    from sglang.multimodal_gen.runtime.layers.quantization.magi2_mx import (
        Magi2NpuQuantLinear,
    )

    projections = {
        "mlp": ("gate_proj", "up_proj", "down_proj"),
        "self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
        "linear_attn": ("in_proj_qkv", "in_proj_z", "out_proj"),
    }
    count = 0
    for layer in encoder.model.language_model.layers:
        for name, keys in projections.items():
            parent = getattr(layer, name, None)
            for key in keys:
                linear = getattr(parent, key, None)
                if (
                    not isinstance(linear, nn.Linear)
                    or linear.bias is not None
                    or linear.in_features % 64
                ):
                    continue
                packed = Magi2NpuQuantLinear(linear.weight.to(device), "mxfp8")
                packed.in_features = linear.in_features
                packed.bias = None
                setattr(parent, key, packed.cpu())
                count += 1
    if not count:
        raise RuntimeError("No compatible Qwen decoder projections for MXFP8")
    return count


class Magi2BaseTextLoader(_Magi2WeightsLoader):
    expected_library = "transformers"

    def resolve_component_quantization_override(self, server_args, component_name):
        if (
            current_platform.is_npu()
            and server_args.component_quantizations.get(component_name) == "mxfp8"
        ):
            return "mxfp8"
        return super().resolve_component_quantization_override(
            server_args, component_name
        )

    def load_customized(self, component_model_path, server_args, component_name):
        from transformers import Qwen3_5Model

        if resolve_component_precision(server_args, component_name) != torch.bfloat16:
            raise ValueError("MAGI-2 Base text encoding requires BF16")
        if current_platform.is_npu():
            group = get_sp_group()
            rank = group.rank_in_group
            size = group.world_size if server_args.pipeline_config.npu_shard_text else 1
            if size == 1 and rank:
                return _Magi2TextEncoderStandIn()
            model_cls = (
                _partition_model(Qwen3_5Model, rank, size) if size > 1 else Qwen3_5Model
            )
            model, info = model_cls.from_pretrained(
                component_model_path,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                local_files_only=True,
                output_loading_info=True,
            )
            missing = sorted(info["missing_keys"])
            if missing:
                raise ValueError(f"Incomplete MAGI-2 Base text encoder: {missing[:4]}")
            _install_npu_prefill(model)
            encoder = _Magi2BaseTextEncoder(model, layer_rank=rank, layer_size=size)
            quantization = (
                server_args.component_quantizations.get(component_name)
                or server_args.quantization
            )
            if quantization == "mxfp8":
                from sglang.multimodal_gen.runtime.distributed import (
                    get_local_torch_device,
                )
                from sglang.srt.hardware_backend.npu.utils import is_ascend_950

                if not is_ascend_950():
                    raise ValueError("MAGI-2 text MXFP8 requires Ascend 950")
                count = _quantize_text_mxfp8(encoder, get_local_torch_device())
                logger.info(
                    "[magi2] text rank %d/%d quantized %d local Qwen projections to MXFP8",
                    rank,
                    size,
                    count,
                )
            return encoder.eval().requires_grad_(False)

        sp_group = get_tp_sp_group()
        if is_qwen_tp_enabled(sp_group, server_args.encoder_parallel):
            rank = sp_group.rank_in_group
            ring_ws = getattr(sp_group, "ring_world_size", 1)
            if ring_ws > 1:
                # Keep Qwen3.5 TP strictly intra-node on ring_rank 0 (ulysses_group);
                # non-zero ring nodes hold only the lightweight CPU vision peer.
                tp_participates = sp_group.ring_rank == 0
                tp_rank = sp_group.ulysses_rank
                tp_size = sp_group.ulysses_world_size
                ulysses_pg = sp_group.ulysses_group

                def _ulysses_all_reduce(tensor: torch.Tensor) -> torch.Tensor:
                    dist.all_reduce(tensor, group=ulysses_pg)
                    return tensor

                all_reduce_fn = _ulysses_all_reduce
            else:
                tp_participates = True
                tp_rank = rank
                tp_size = sp_group.world_size
                all_reduce_fn = sp_group.all_reduce

            if tp_participates:
                try:
                    model = load_qwen_tp_sharded_model(
                        component_model_path,
                        tp_rank=tp_rank,
                        tp_size=tp_size,
                        all_reduce_fn=all_reduce_fn,
                        dtype=torch.bfloat16,
                        fp32_all_reduce=lambda: not _text_fast_gdn_allowed(),
                    )
                except Exception:
                    if rank == 0:
                        _broadcast_peer_visual(
                            sp_group=sp_group,
                            component_model_path=component_model_path,
                            rank0_visual=None,
                        )
                    raise
                peer_visual = _broadcast_peer_visual(
                    sp_group=sp_group,
                    component_model_path=component_model_path,
                    rank0_visual=model.visual if rank == 0 else None,
                )
                return (
                    _Magi2BaseTextEncoder(
                        model,
                        tp_rank=tp_rank,
                        tp_size=tp_size,
                        vision_peer_module=peer_visual if rank != 0 else None,
                    )
                    .eval()
                    .requires_grad_(False)
                )
            peer_visual = _broadcast_peer_visual(
                sp_group=sp_group,
                component_model_path=component_model_path,
                rank0_visual=None,
            )
            return _Magi2BaseVisionPeer(peer_visual)
        if sp_group.rank_in_group != 0:
            peer_visual = _broadcast_peer_visual(
                sp_group=sp_group,
                component_model_path=component_model_path,
                rank0_visual=None,
            )
            return _Magi2BaseVisionPeer(peer_visual)

        # Preserve the vision tower for image/video references. Only rank zero
        # owns the LLM stack and streams decoder layers from the host; the
        # ~879 MiB vision tower is broadcast onto peer CPU RAM for multi-ref DP.
        try:
            model, info = Qwen3_5Model.from_pretrained(
                component_model_path,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                local_files_only=True,
                output_loading_info=True,
            )
            missing = sorted(info["missing_keys"])
            if missing:
                raise ValueError(f"Incomplete MAGI-2 Base text encoder: {missing[:4]}")
        except Exception:
            _broadcast_peer_visual(
                sp_group=sp_group,
                component_model_path=component_model_path,
                rank0_visual=None,
            )
            raise
        _broadcast_peer_visual(
            sp_group=sp_group,
            component_model_path=component_model_path,
            rank0_visual=model.visual,
        )
        return _Magi2BaseTextEncoder(model).eval().requires_grad_(False)


class Magi2BaseProcessorLoader(ComponentLoader):
    expected_library = "transformers"

    def load_customized(self, component_model_path, server_args, component_name):
        from transformers import AutoProcessor

        return AutoProcessor.from_pretrained(
            component_model_path, local_files_only=True
        )
