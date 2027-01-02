# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import functools
import math
import weakref
from copy import deepcopy
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.configuration_utils import ConfigMixin, register_to_config
from diffusers.models.attention import AdaLayerNorm
from diffusers.models.modeling_utils import ModelMixin
from einops import rearrange
from PIL import Image

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion import (
    FUSED_LINEAR_GELU,
    WAN_S2V_FUSED_OPS,
    can_use_linear_gelu,
    fused_linear_gelu_tanh,
    wan_s2v_prefix_res_add_seg_ln_mod,
    wan_s2v_qk_rmsnorm_rope,
    wan_s2v_qkv_rmsnorm_rope,
    wan_s2v_res_add_seg_ln_mod,
    wan_s2v_rope_fp64_qk,
    wan_s2v_seg_gate_res,
    wan_s2v_seg_gate_res_adain_prefix,
    wan_s2v_seg_gate_res_affine_ln,
    wan_s2v_seg_gate_res_next_ln_mod,
    wan_s2v_seg_ln_mod,
)
from sglang.kernels.ops.diffusion.common.platform import is_cuda
from sglang.multimodal_gen.configs.models.dits import WanS2VConfig
from sglang.multimodal_gen.configs.models.fsdp import is_block
from sglang.multimodal_gen.configs.sample.wan import WAN_S2V_NEGATIVE_PROMPT
from sglang.multimodal_gen.runtime.distributed import (
    divide,
    get_sp_group,
    get_sp_world_size,
    get_tp_world_size,
    sequence_model_parallel_all_gather,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    get_ring_parallel_world_size,
)
from sglang.multimodal_gen.runtime.layers.attention.layer import (
    UlyssesAttention,
    USPAttention,
)
from sglang.multimodal_gen.runtime.layers.elementwise import MulAdd
from sglang.multimodal_gen.runtime.layers.layernorm import (
    FP32LayerNorm,
    LayerNormScaleShift,
    RMSNorm,
    tensor_parallel_rms_norm,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
)
from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA
from sglang.multimodal_gen.runtime.layers.mlp import MLP
from sglang.multimodal_gen.runtime.managers.forward_context import get_forward_context
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
    is_layerwise_offloaded_module,
)
from sglang.multimodal_gen.runtime.models.dits.base import BaseDiT
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


def _tensor_version(tensor: torch.Tensor) -> int:
    return -1 if tensor.is_inference() else int(tensor._version)


def _is_lora_active(*modules: nn.Module) -> bool:
    for m in modules:
        if isinstance(m, BaseLayerWithLoRA) and m.lora_active:
            return True
    return False


@functools.lru_cache(maxsize=1)
def _can_use_quack_gelu_sm90() -> bool:
    if not current_arch().is_sm(9, 0):
        return False
    try:
        import quack.gemm_interface as qgi

        return hasattr(qgi, "gemm_act")
    except ImportError:
        return False


@functools.lru_cache(maxsize=1)
def _sm90_gelu_gemm_config():
    from quack.gemm_config import GemmConfig

    return GemmConfig(
        tile_m=128,
        tile_n=192,
        cluster_m=2,
        cluster_n=1,
        pingpong=False,
    )


def _quack_linear_gelu_tanh(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    import quack.gemm_interface as qgi

    orig_shape = x.shape
    x_2d = x.reshape(-1, orig_shape[-1]).contiguous()
    _, out = qgi.gemm_act(
        x_2d,
        weight.t(),
        bias=bias,
        activation="gelu_tanh_approx",
        store_preact=False,
        tuned=False,
        config=_sm90_gelu_gemm_config(),
    )
    return out.view(*orig_shape[:-1], weight.shape[0])


def _weakref_lru_get(cache: list, key, live_tensors: tuple[torch.Tensor, ...]):
    for idx, (k, refs, val) in enumerate(cache):
        if (
            k == key
            and len(refs) == len(live_tensors)
            and all(r() is t for r, t in zip(refs, live_tensors))
        ):
            if idx != 0:
                cache.insert(0, cache.pop(idx))
            return val
    return None


def _weakref_lru_put(
    cache: list, key, live_tensors: tuple[torch.Tensor, ...], val, maxsize: int = 2
):
    refs = tuple(weakref.ref(t) for t in live_tensors)
    for idx, (k, _, _) in enumerate(cache):
        if k == key:
            cache.pop(idx)
            break
    cache.insert(0, (key, refs, val))
    if len(cache) > maxsize:
        del cache[maxsize:]


class _WanS2VMLP(MLP):
    def __init__(
        self,
        input_dim: int,
        mlp_hidden_dim: int,
        output_dim: int | None = None,
        act_type: str = "gelu_pytorch_tanh",
    ):
        super().__init__(input_dim, mlp_hidden_dim, output_dim, act_type=act_type)
        if act_type == "gelu_pytorch_tanh":
            FUSED_LINEAR_GELU.mark(self, "fc_in")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if FUSED_LINEAR_GELU.is_enabled(self) and can_use_linear_gelu(self.fc_in, x):
            m_tokens = x.numel() // x.shape[-1]
            if _can_use_quack_gelu_sm90() and x.dtype == torch.bfloat16:
                if m_tokens >= 45000:
                    x = _quack_linear_gelu_tanh(x, self.fc_in.weight, self.fc_in.bias)
                    x, _ = self.fc_out(x)
                    return x
            else:
                x = fused_linear_gelu_tanh(x, self.fc_in.weight, self.fc_in.bias)
                x, _ = self.fc_out(x)
                return x
        return super().forward(x)


def sinusoidal_embedding_1d(dim, position):
    assert dim % 2 == 0
    half = dim // 2
    position = position.type(torch.float64)
    sinusoid = torch.outer(
        position, torch.pow(10000, -torch.arange(half).to(position).div(half))
    )
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)


def rope_params(max_seq_len, dim, theta=10000):
    assert dim % 2 == 0
    freqs = torch.outer(
        torch.arange(max_seq_len),
        1.0 / torch.pow(theta, torch.arange(0, dim, 2).to(torch.float64).div(dim)),
    )
    return torch.polar(torch.ones_like(freqs), freqs)


def rope_apply(x, grid_sizes, freqs):
    n = x.size(2)
    output = []
    for i, _ in enumerate(x):
        seq_len = x.size(1)
        x_i = torch.view_as_complex(
            x[i, :seq_len].to(torch.float64).reshape(seq_len, n, -1, 2)
        )
        freqs_i = freqs[i, :seq_len]
        x_i = torch.view_as_real(x_i * freqs_i).flatten(2)
        x_i = torch.cat([x_i, x[i, seq_len:]])
        output.append(x_i)
    return torch.stack(output).to(dtype=x.dtype)


def rope_precompute(x, grid_sizes, freqs, start=None):
    b, s, _, c = x.size(0), x.size(1), x.size(2), x.size(3) // 2
    if isinstance(freqs, list):
        trainable_freqs = freqs[1]
        freqs = freqs[0]
    freqs = freqs.split([c - 2 * (c // 3), c // 3, c // 3], dim=1)
    output = torch.ones((b, s, 1, c), device=x.device, dtype=torch.complex128)
    seq_bucket = [0]
    if not isinstance(grid_sizes, list):
        grid_sizes = [grid_sizes]
    for g in grid_sizes:
        if not isinstance(g, list):
            g = [torch.zeros_like(g), g]
        batch_size = g[0].shape[0]
        for i in range(batch_size):
            if start is None:
                f_o, h_o, w_o = g[0][i]
            else:
                f_o, h_o, w_o = start[i]
            f, h, w = g[1][i]
            t_f, t_h, t_w = g[2][i]
            seq_f, seq_h, seq_w = f - f_o, h - h_o, w - w_o
            seq_len = int(seq_f * seq_h * seq_w)
            if seq_len > 0:
                if t_f > 0:
                    if f_o >= 0:
                        f_sam = (
                            np.linspace(f_o.item(), (t_f + f_o).item() - 1, seq_f)
                            .astype(int)
                            .tolist()
                        )
                    else:
                        f_sam = (
                            np.linspace(-f_o.item(), (-t_f - f_o).item() + 1, seq_f)
                            .astype(int)
                            .tolist()
                        )
                    h_sam = (
                        np.linspace(h_o.item(), (t_h + h_o).item() - 1, seq_h)
                        .astype(int)
                        .tolist()
                    )
                    w_sam = (
                        np.linspace(w_o.item(), (t_w + w_o).item() - 1, seq_w)
                        .astype(int)
                        .tolist()
                    )
                    freqs_0 = freqs[0][f_sam] if f_o >= 0 else freqs[0][f_sam].conj()
                    freqs_0 = freqs_0.view(seq_f, 1, 1, -1)
                    freqs_i = torch.cat(
                        [
                            freqs_0.expand(seq_f, seq_h, seq_w, -1),
                            freqs[1][h_sam]
                            .view(1, seq_h, 1, -1)
                            .expand(seq_f, seq_h, seq_w, -1),
                            freqs[2][w_sam]
                            .view(1, 1, seq_w, -1)
                            .expand(seq_f, seq_h, seq_w, -1),
                        ],
                        dim=-1,
                    ).reshape(seq_len, 1, -1)
                else:
                    freqs_i = trainable_freqs.unsqueeze(1)
                output[i, seq_bucket[-1] : seq_bucket[-1] + seq_len] = freqs_i
        seq_bucket.append(seq_bucket[-1] + seq_len)
    return output


class WanSelfAttention(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        window_size=(-1, -1),
        qk_norm=True,
        eps=1e-6,
        supported_attention_backends: set[AttentionBackendEnum] | None = None,
        skip_sequence_parallel: bool = False,
        is_cross_attention: bool = False,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.window_size = window_size
        self.to_q = ColumnParallelLinear(dim, dim, gather_output=False, prefix="to_q")
        self.to_k = ColumnParallelLinear(dim, dim, gather_output=False, prefix="to_k")
        self.to_v = ColumnParallelLinear(dim, dim, gather_output=False, prefix="to_v")
        self.to_out = RowParallelLinear(
            dim, dim, input_is_parallel=True, reduce_results=True, prefix="to_out"
        )
        self.norm_q = RMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.norm_k = RMSNorm(dim, eps=eps) if qk_norm else nn.Identity()
        self.tp_rmsnorm = qk_norm and get_tp_world_size() > 1
        self.local_num_heads = divide(num_heads, get_tp_world_size())
        self.attn = USPAttention(
            num_heads=self.local_num_heads,
            head_size=self.head_dim,
            causal=False,
            supported_attention_backends=supported_attention_backends,
            skip_sequence_parallel=skip_sequence_parallel,
            is_cross_attention=is_cross_attention,
        )
        self.ulysses_attn = UlyssesAttention(
            num_heads=self.local_num_heads,
            head_size=self.head_dim,
            causal=False,
            supported_attention_backends=supported_attention_backends,
        )

    def maybe_pack_qkv(self) -> bool:
        if not is_cuda() or get_tp_world_size() != 1:
            return False
        if _is_lora_active(self.to_q, self.to_k, self.to_v):
            return False
        if not (
            isinstance(self.to_q, ColumnParallelLinear)
            and isinstance(self.to_k, ColumnParallelLinear)
            and isinstance(self.to_v, ColumnParallelLinear)
        ):
            return False
        ws = (self.to_q.weight, self.to_k.weight, self.to_v.weight)
        bs = (self.to_q.bias, self.to_k.bias, self.to_v.bias)
        if any(w is None or b is None for w, b in zip(ws, bs)):
            return False
        if any(getattr(w, "_sglang_layerwise_offloaded", False) for w in ws):
            return False
        if any(
            (not w.is_cuda)
            or w.dim() != 2
            or w.dtype != torch.bfloat16
            or b.dtype != torch.bfloat16
            for w, b in zip(ws, bs)
        ):
            return False
        d = ws[0].shape[0]
        if any(w.shape != (d, ws[0].shape[1]) for w in ws):
            return False
        qkv_w = torch.cat([w.data for w in ws], dim=0).contiguous()
        qkv_b = torch.cat([b.data for b in bs], dim=0).contiguous()
        self.to_q.weight.data = qkv_w[0:d]
        self.to_k.weight.data = qkv_w[d : 2 * d]
        self.to_v.weight.data = qkv_w[2 * d : 3 * d]
        self.to_q.bias.data = qkv_b[0:d]
        self.to_k.bias.data = qkv_b[d : 2 * d]
        self.to_v.bias.data = qkv_b[2 * d : 3 * d]
        self._packed_qkv_weight = qkv_w
        self._packed_qkv_bias = qkv_b
        self._packed_qkv_dim = d
        return True

    def _packed_qkv_valid(self) -> bool:
        qkv_w = getattr(self, "_packed_qkv_weight", None)
        qkv_b = getattr(self, "_packed_qkv_bias", None)
        if qkv_w is None or qkv_b is None:
            return False
        if _is_lora_active(self.to_q, self.to_k, self.to_v):
            return False
        d = self._packed_qkv_dim
        elem_size = qkv_w.element_size()
        row_bytes = d * qkv_w.shape[1] * elem_size
        bias_bytes = d * elem_size
        return (
            self.to_q.weight.data_ptr() == qkv_w.data_ptr()
            and self.to_k.weight.data_ptr() == qkv_w.data_ptr() + row_bytes
            and self.to_v.weight.data_ptr() == qkv_w.data_ptr() + 2 * row_bytes
            and self.to_q.bias.data_ptr() == qkv_b.data_ptr()
            and self.to_k.bias.data_ptr() == qkv_b.data_ptr() + bias_bytes
            and self.to_v.bias.data_ptr() == qkv_b.data_ptr() + 2 * bias_bytes
        )

    def forward(
        self,
        x,
        seq_lens,
        grid_sizes,
        freqs,
        num_replicated_suffix=0,
        cos_sin=None,
    ):
        del seq_lens
        b, s, n, d = *x.shape[:2], self.local_num_heads, self.head_dim
        lora_active = _is_lora_active(self.to_q, self.to_k, self.to_v)
        can_use_fused_qkv = (
            WAN_S2V_FUSED_OPS.is_enabled(self)
            and not lora_active
            and is_cuda()
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and not self.tp_rmsnorm
            and isinstance(self.norm_q, RMSNorm)
            and isinstance(self.norm_k, RMSNorm)
            and self.norm_q.weight.dtype == torch.bfloat16
            and self.norm_k.weight.dtype == torch.bfloat16
            and cos_sin is not None
            and x.shape[-1] % 8 == 0
            and d % 8 == 0
            and d <= 256
        )
        if can_use_fused_qkv:
            cos, sin = cos_sin
            if self._packed_qkv_valid():
                qkv = F.linear(x, self._packed_qkv_weight, self._packed_qkv_bias)
                q, k, v = wan_s2v_qkv_rmsnorm_rope(
                    qkv,
                    self.norm_q.weight,
                    self.norm_k.weight,
                    cos,
                    sin,
                    d,
                    self.norm_q.variance_epsilon,
                )
            else:
                q_raw, _ = self.to_q(x)
                k_raw, _ = self.to_k(x)
                v_raw, _ = self.to_v(x)
                q, k = wan_s2v_qk_rmsnorm_rope(
                    q_raw,
                    k_raw,
                    self.norm_q.weight,
                    self.norm_k.weight,
                    cos,
                    sin,
                    d,
                    self.norm_q.variance_epsilon,
                )
                v = v_raw.view(b, s, n, d)
        else:
            q, _ = self.to_q(x)
            if self.tp_rmsnorm:
                q = tensor_parallel_rms_norm(q, self.norm_q)
            else:
                q = self.norm_q(q)
            q = q.view(b, s, n, d)
            k, _ = self.to_k(x)
            if self.tp_rmsnorm:
                k = tensor_parallel_rms_norm(k, self.norm_k)
            else:
                k = self.norm_k(k)
            k = k.view(b, s, n, d)
            v, _ = self.to_v(x)
            v = v.view(b, s, n, d)
            if (
                not lora_active
                and is_cuda()
                and x.is_cuda
                and x.dtype == torch.bfloat16
                and cos_sin is not None
                and (n * d) % 8 == 0
                and d % 8 == 0
                and d <= 256
            ):
                cos, sin = cos_sin
                q, k = wan_s2v_rope_fp64_qk(q, k, cos, sin, d)
            else:
                q = rope_apply(q, grid_sizes, freqs)
                k = rope_apply(k, grid_sizes, freqs)
        if (
            num_replicated_suffix > 0
            and get_sp_world_size() > 1
            and get_ring_parallel_world_size() == 1
        ):
            q_shard, q_rep = (
                q[:, :-num_replicated_suffix],
                q[:, -num_replicated_suffix:],
            )
            k_shard, k_rep = (
                k[:, :-num_replicated_suffix],
                k[:, -num_replicated_suffix:],
            )
            v_shard, v_rep = (
                v[:, :-num_replicated_suffix],
                v[:, -num_replicated_suffix:],
            )
            x, x_rep = self.ulysses_attn(
                q_shard,
                k_shard,
                v_shard,
                replicated_q=q_rep,
                replicated_k=k_rep,
                replicated_v=v_rep,
            )
            x = torch.cat([x, x_rep], dim=1)
        else:
            x = self.attn(
                q,
                k,
                v,
                num_replicated_suffix=num_replicated_suffix,
            )
        x, _ = self.to_out(x.flatten(2))
        return x


class WanCrossAttention(WanSelfAttention):
    def __init__(
        self,
        dim,
        num_heads,
        window_size=(-1, -1),
        qk_norm=True,
        eps=1e-6,
        supported_attention_backends: set[AttentionBackendEnum] | None = None,
    ):
        super().__init__(
            dim,
            num_heads,
            window_size,
            qk_norm,
            eps,
            supported_attention_backends=supported_attention_backends,
            skip_sequence_parallel=True,
            # Lets the selector fall back to a dense backend when a sparse one is
            # requested; the audio injector inherits it.
            is_cross_attention=True,
        )

    def forward(self, x, context, context_lens):
        del context_lens
        b, n, d = x.size(0), self.local_num_heads, self.head_dim
        q, _ = self.to_q(x)
        if self.tp_rmsnorm:
            q = tensor_parallel_rms_norm(q, self.norm_q)
        else:
            q = self.norm_q(q)
        q = q.view(b, -1, n, d)

        cached_kv = None
        can_cache_kv = (
            not torch.is_grad_enabled()
            and not _is_lora_active(self.to_k, self.to_v)
            and isinstance(context, torch.Tensor)
            and not getattr(self.to_k.weight, "_sglang_layerwise_offloaded", False)
            and not getattr(self.to_v.weight, "_sglang_layerwise_offloaded", False)
        )
        kv_key = None
        if can_cache_kv:
            kv_cache = self.__dict__.setdefault("_kv_cache", [])
            kv_key = (
                context.data_ptr(),
                _tensor_version(context),
                context.shape,
                context.dtype,
                self.to_k.weight.data_ptr(),
                self.to_v.weight.data_ptr(),
                b,
            )
            cached_kv = _weakref_lru_get(kv_cache, kv_key, (context,))

        if cached_kv is not None:
            k, v = cached_kv
        else:
            k, _ = self.to_k(context)
            if self.tp_rmsnorm:
                k = tensor_parallel_rms_norm(k, self.norm_k)
            else:
                k = self.norm_k(k)
            k = k.view(b, -1, n, d)
            v, _ = self.to_v(context)
            v = v.view(b, -1, n, d)
            if can_cache_kv and kv_key is not None:
                _weakref_lru_put(self._kv_cache, kv_key, (context,), (k, v), maxsize=2)

        x = self.attn(q, k, v)
        x, _ = self.to_out(x.flatten(2))
        return x


class WanAttentionBlock(nn.Module):
    def __init__(
        self,
        dim,
        ffn_dim,
        num_heads,
        window_size=(-1, -1),
        qk_norm=True,
        cross_attn_norm=False,
        eps=1e-6,
        supported_attention_backends: set[AttentionBackendEnum] | None = None,
    ):
        super().__init__()
        self.norm1 = LayerNormScaleShift(
            dim, eps=eps, elementwise_affine=False, dtype=torch.float32
        )
        self.self_attn = WanSelfAttention(
            dim,
            num_heads,
            window_size,
            qk_norm,
            eps,
            supported_attention_backends=supported_attention_backends,
        )
        self.norm3 = (
            FP32LayerNorm(dim, eps=eps, elementwise_affine=True)
            if cross_attn_norm
            else nn.Identity()
        )
        self.cross_attn = WanCrossAttention(
            dim,
            num_heads,
            (-1, -1),
            qk_norm,
            eps,
            supported_attention_backends=supported_attention_backends,
        )
        self.norm2 = LayerNormScaleShift(
            dim, eps=eps, elementwise_affine=False, dtype=torch.float32
        )
        self.ffn = MLP(dim, ffn_dim, dim, act_type="gelu_pytorch_tanh")
        self.modulation = nn.Parameter(torch.randn(1, 6, dim) / dim**0.5)
        self.self_attn_residual = MulAdd()
        self.mlp_residual = MulAdd()

    def forward(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
        num_replicated_suffix=0,
    ):
        e = (self.modulation.float().unsqueeze(0) + e.float()).chunk(6, dim=2)
        y = self.self_attn(
            self.norm1(x, e[0].squeeze(2), e[1].squeeze(2)),
            seq_lens,
            grid_sizes,
            freqs,
            num_replicated_suffix=num_replicated_suffix,
        )
        x = self.self_attn_residual(y.float(), e[2].squeeze(2), x.float()).to(
            dtype=x.dtype
        )
        x = x + self.cross_attn(self.norm3(x), context, context_lens)
        y = self.ffn(self.norm2(x, e[3].squeeze(2), e[4].squeeze(2)))
        x = self.mlp_residual(y.float(), e[5].squeeze(2), x.float()).to(dtype=x.dtype)
        return x


class Head(nn.Module):
    def __init__(self, dim, out_dim, patch_size, eps=1e-6):
        super().__init__()
        out_dim = math.prod(patch_size) * out_dim
        self.norm = FP32LayerNorm(dim, eps=eps, elementwise_affine=False)
        self.head = nn.Linear(dim, out_dim)
        self.modulation = nn.Parameter(torch.randn(1, 2, dim) / dim**0.5)

    def forward(self, x, e):
        e = (self.modulation.float().unsqueeze(0) + e.float().unsqueeze(2)).chunk(
            2, dim=2
        )
        return self.head(self.norm(x) * (1 + e[1].squeeze(2)) + e[0].squeeze(2))


class CausalConv1d(nn.Module):
    def __init__(
        self,
        chan_in,
        chan_out,
        kernel_size=3,
        stride=1,
        dilation=1,
        pad_mode="replicate",
        **kwargs,
    ):
        super().__init__()
        self.time_causal_padding = (kernel_size - 1, 0)
        self.pad_mode = pad_mode
        self.conv = nn.Conv1d(
            chan_in,
            chan_out,
            kernel_size,
            stride=stride,
            dilation=dilation,
            **kwargs,
        )

    def forward(self, x):
        return self.conv(
            nn.functional.pad(x, self.time_causal_padding, mode=self.pad_mode)
        )


class MotionEncoderTC(nn.Module):
    def __init__(
        self,
        in_dim,
        hidden_dim,
        num_heads,
        need_global=True,
        dtype=None,
        device=None,
    ):
        super().__init__()
        factory_kwargs = {"dtype": dtype, "device": device}
        self.num_heads = num_heads
        self.need_global = need_global
        self.conv1_local = CausalConv1d(
            in_dim, hidden_dim // 4 * num_heads, 3, stride=1
        )
        if need_global:
            self.conv1_global = CausalConv1d(in_dim, hidden_dim // 4, 3, stride=1)
        self.norm1 = FP32LayerNorm(
            hidden_dim // 4, elementwise_affine=False, eps=1e-6, **factory_kwargs
        )
        self.act = nn.SiLU()
        self.conv2 = CausalConv1d(hidden_dim // 4, hidden_dim // 2, 3, stride=2)
        self.conv3 = CausalConv1d(hidden_dim // 2, hidden_dim, 3, stride=2)
        if need_global:
            self.final_linear = nn.Linear(hidden_dim, hidden_dim, **factory_kwargs)
        self.norm2 = FP32LayerNorm(
            hidden_dim // 2, elementwise_affine=False, eps=1e-6, **factory_kwargs
        )
        self.norm3 = FP32LayerNorm(
            hidden_dim, elementwise_affine=False, eps=1e-6, **factory_kwargs
        )
        self.padding_tokens = nn.Parameter(torch.zeros(1, 1, 1, hidden_dim))

    def forward(self, x):
        x = rearrange(x, "b t c -> b c t")
        x_ori = x.clone()
        b, _, _ = x.shape
        x = self.conv1_local(x)
        x = rearrange(x, "b (n c) t -> (b n) t c", n=self.num_heads)
        x = self.act(self.norm1(x))
        x = rearrange(x, "b t c -> b c t")
        x = self.conv2(x)
        x = self.act(self.norm2(rearrange(x, "b c t -> b t c")))
        x = rearrange(x, "b t c -> b c t")
        x = self.conv3(x)
        x = self.act(self.norm3(rearrange(x, "b c t -> b t c")))
        x = rearrange(x, "(b n) t c -> b t n c", b=b)
        x_local = torch.cat(
            [x, self.padding_tokens.repeat(b, x.shape[1], 1, 1)], dim=-2
        )
        if not self.need_global:
            return x_local
        x = self.conv1_global(x_ori)
        x = self.act(self.norm1(rearrange(x, "b c t -> b t c")))
        x = rearrange(x, "b t c -> b c t")
        x = self.conv2(x)
        x = self.act(self.norm2(rearrange(x, "b c t -> b t c")))
        x = rearrange(x, "b t c -> b c t")
        x = self.conv3(x)
        x = self.act(self.norm3(rearrange(x, "b c t -> b t c")))
        x = self.final_linear(x)
        x = rearrange(x, "(b n) t c -> b t n c", b=b)
        return x, x_local


class CausalAudioEncoder(nn.Module):
    def __init__(
        self,
        dim=5120,
        num_layers=25,
        out_dim=2048,
        video_rate=8,
        num_token=4,
        need_global=False,
    ):
        super().__init__()
        self.encoder = MotionEncoderTC(
            in_dim=dim,
            hidden_dim=out_dim,
            num_heads=num_token,
            need_global=need_global,
        )
        self.weights = nn.Parameter(torch.ones((1, num_layers, 1, 1)) * 0.01)
        self.act = nn.SiLU()

    def forward(self, features):
        weights = self.act(self.weights.float())
        weighted_feat = (
            (features.float() * weights) / weights.sum(dim=1, keepdims=True)
        ).sum(dim=1)
        weighted_feat = weighted_feat.permute(0, 2, 1)
        return self.encoder(weighted_feat.to(dtype=features.dtype))


class AudioCrossAttention(WanCrossAttention):
    pass


class AudioInjectorWAN(nn.Module):
    def __init__(
        self,
        all_modules,
        all_module_names,
        dim=2048,
        num_heads=32,
        inject_layer=(0, 27),
        enable_adain=False,
        adain_dim=2048,
        need_adain_ont=False,
    ):
        super().__init__()
        self.injected_block_id = {}
        audio_injector_id = 0
        for mod_name, mod in zip(all_module_names, all_modules):
            if isinstance(mod, WanAttentionBlock):
                for inject_id in inject_layer:
                    if f"transformer_blocks.{inject_id}" in mod_name:
                        self.injected_block_id[inject_id] = audio_injector_id
                        audio_injector_id += 1
        self.injector = nn.ModuleList(
            [
                AudioCrossAttention(dim=dim, num_heads=num_heads, qk_norm=True)
                for _ in range(audio_injector_id)
            ]
        )
        self.injector_pre_norm_feat = nn.ModuleList(
            [
                FP32LayerNorm(dim, elementwise_affine=False, eps=1e-6)
                for _ in range(audio_injector_id)
            ]
        )
        if enable_adain:
            self.injector_adain_layers = nn.ModuleList(
                [
                    AdaLayerNorm(
                        output_dim=dim * 2, embedding_dim=adain_dim, chunk_dim=1
                    )
                    for _ in range(audio_injector_id)
                ]
            )
            if need_adain_ont:
                self.injector_adain_output_layers = nn.ModuleList(
                    [nn.Linear(dim, dim) for _ in range(audio_injector_id)]
                )


def zero_module(module):
    for p in module.parameters():
        p.detach().zero_()
    return module


def torch_dfs(model: nn.Module, parent_name="root"):
    module_names, modules = [parent_name if parent_name else "root"], [model]
    for name, child in model.named_children():
        child_name = f"{parent_name}.{name}" if parent_name else name
        child_modules, child_names = torch_dfs(child, child_name)
        module_names += child_names
        modules += child_modules
    return modules, module_names


class FramePackMotioner(nn.Module):
    def __init__(
        self,
        inner_dim=1024,
        num_heads=16,
        zip_frame_buckets=(1, 2, 16),
        drop_mode="drop",
    ):
        super().__init__()
        self.proj = nn.Conv3d(16, inner_dim, kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.proj_2x = nn.Conv3d(16, inner_dim, kernel_size=(2, 4, 4), stride=(2, 4, 4))
        self.proj_4x = nn.Conv3d(16, inner_dim, kernel_size=(4, 8, 8), stride=(4, 8, 8))
        self.zip_frame_buckets = torch.tensor(zip_frame_buckets, dtype=torch.long)
        self.inner_dim = inner_dim
        self.num_heads = num_heads
        d = inner_dim // num_heads
        self.freqs = torch.cat(
            [
                rope_params(1024, d - 4 * (d // 6)),
                rope_params(1024, 2 * (d // 6)),
                rope_params(1024, 2 * (d // 6)),
            ],
            dim=1,
        )
        self.drop_mode = drop_mode

    def forward(self, motion_latents, add_last_motion=2):
        mot, mot_remb = [], []  # codespell:ignore mot
        for m in motion_latents:
            lat_height, lat_width = m.shape[2], m.shape[3]
            padd_lat = torch.zeros(
                16,
                self.zip_frame_buckets.sum(),
                lat_height,
                lat_width,
                device=m.device,
                dtype=m.dtype,
            )
            overlap_frame = min(padd_lat.shape[1], m.shape[1])
            if overlap_frame > 0:
                padd_lat[:, -overlap_frame:] = m[:, -overlap_frame:]
            if add_last_motion < 2 and self.drop_mode != "drop":
                zero_end_frame = self.zip_frame_buckets[
                    : self.zip_frame_buckets.__len__() - add_last_motion - 1
                ].sum()
                padd_lat[:, -zero_end_frame:] = 0
            padd_lat = padd_lat.unsqueeze(0)
            clean_latents_4x, clean_latents_2x, clean_latents_post = padd_lat[
                :, :, -self.zip_frame_buckets.sum() :, :, :
            ].split(list(self.zip_frame_buckets)[::-1], dim=2)
            clean_latents_post = (
                self.proj(clean_latents_post).flatten(2).transpose(1, 2)
            )
            clean_latents_2x = self.proj_2x(clean_latents_2x).flatten(2).transpose(1, 2)
            clean_latents_4x = self.proj_4x(clean_latents_4x).flatten(2).transpose(1, 2)
            if add_last_motion < 2 and self.drop_mode == "drop":
                clean_latents_post = (
                    clean_latents_post[:, :0]
                    if add_last_motion < 2
                    else clean_latents_post
                )
                clean_latents_2x = (
                    clean_latents_2x[:, :0] if add_last_motion < 1 else clean_latents_2x
                )
            motion_lat = torch.cat(
                [clean_latents_post, clean_latents_2x, clean_latents_4x], dim=1
            )
            start_time_id = -(self.zip_frame_buckets[:1].sum())
            end_time_id = start_time_id + self.zip_frame_buckets[0]
            grid_sizes = (
                []
                if add_last_motion < 2 and self.drop_mode == "drop"
                else [
                    [
                        torch.tensor([start_time_id, 0, 0]).unsqueeze(0).repeat(1, 1),
                        torch.tensor([end_time_id, lat_height // 2, lat_width // 2])
                        .unsqueeze(0)
                        .repeat(1, 1),
                        torch.tensor(
                            [self.zip_frame_buckets[0], lat_height // 2, lat_width // 2]
                        )
                        .unsqueeze(0)
                        .repeat(1, 1),
                    ]
                ]
            )
            start_time_id = -(self.zip_frame_buckets[:2].sum())
            end_time_id = start_time_id + self.zip_frame_buckets[1] // 2
            grid_sizes_2x = (
                []
                if add_last_motion < 1 and self.drop_mode == "drop"
                else [
                    [
                        torch.tensor([start_time_id, 0, 0]).unsqueeze(0).repeat(1, 1),
                        torch.tensor([end_time_id, lat_height // 4, lat_width // 4])
                        .unsqueeze(0)
                        .repeat(1, 1),
                        torch.tensor(
                            [self.zip_frame_buckets[1], lat_height // 2, lat_width // 2]
                        )
                        .unsqueeze(0)
                        .repeat(1, 1),
                    ]
                ]
            )
            start_time_id = -(self.zip_frame_buckets[:3].sum())
            end_time_id = start_time_id + self.zip_frame_buckets[2] // 4
            grid_sizes_4x = [
                [
                    torch.tensor([start_time_id, 0, 0]).unsqueeze(0).repeat(1, 1),
                    torch.tensor([end_time_id, lat_height // 8, lat_width // 8])
                    .unsqueeze(0)
                    .repeat(1, 1),
                    torch.tensor(
                        [self.zip_frame_buckets[2], lat_height // 2, lat_width // 2]
                    )
                    .unsqueeze(0)
                    .repeat(1, 1),
                ]
            ]
            motion_rope_emb = rope_precompute(
                motion_lat.detach().view(
                    1,
                    motion_lat.shape[1],
                    self.num_heads,
                    self.inner_dim // self.num_heads,
                ),
                grid_sizes + grid_sizes_2x + grid_sizes_4x,
                self.freqs,
                start=None,
            )
            mot.append(motion_lat)  # codespell:ignore mot
            mot_remb.append(motion_rope_emb)
        return mot, mot_remb  # codespell:ignore mot


class HeadS2V(Head):
    def forward(self, x, e):
        e = (self.modulation.float() + e.float().unsqueeze(1)).chunk(2, dim=1)
        x = self.head(self.norm(x) * (1 + e[1]) + e[0])
        return x


class WanS2VSelfAttention(WanSelfAttention):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        WAN_S2V_FUSED_OPS.mark(self)


class WanS2VAttentionBlock(WanAttentionBlock):
    def __init__(
        self,
        dim,
        ffn_dim,
        num_heads,
        window_size=(-1, -1),
        qk_norm=True,
        cross_attn_norm=False,
        eps=1e-6,
        supported_attention_backends: set[AttentionBackendEnum] | None = None,
    ):
        super().__init__(
            dim,
            ffn_dim,
            num_heads,
            window_size,
            qk_norm,
            cross_attn_norm,
            eps,
            supported_attention_backends=supported_attention_backends,
        )
        self.self_attn = WanS2VSelfAttention(
            dim,
            num_heads,
            window_size,
            qk_norm,
            eps,
            supported_attention_backends=supported_attention_backends,
        )
        self.ffn = _WanS2VMLP(dim, ffn_dim, dim, act_type="gelu_pytorch_tanh")
        WAN_S2V_FUSED_OPS.mark(self)

    def forward(
        self,
        x,
        e,
        seq_lens,
        grid_sizes,
        freqs,
        context,
        context_lens,
        num_replicated_suffix=0,
        cos_sin=None,
    ):
        raw_seg = e[1]
        seg_val = (
            int(raw_seg.item()) if isinstance(raw_seg, torch.Tensor) else int(raw_seg)
        )
        seg_cut = min(max(0, seg_val), x.size(1))
        seg_idx = [0, seg_cut, x.size(1)]
        e_t = e[0]
        e_mod = (
            (self.modulation.float().unsqueeze(2) + e_t.float())
            .transpose(0, 1)
            .contiguous()
        )
        use_bitexact_gate = (
            is_cuda()
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.shape[-1] % 8 == 0
        )
        norm_x = torch.cat(
            [
                self.norm1(
                    x[:, seg_idx[i] : seg_idx[i + 1]],
                    e_mod[0][:, i : i + 1],
                    e_mod[1][:, i : i + 1],
                )
                for i in range(2)
            ],
            dim=1,
        )
        y = self.self_attn(
            norm_x,
            seq_lens,
            grid_sizes,
            freqs,
            num_replicated_suffix=num_replicated_suffix,
            cos_sin=cos_sin,
        )
        if use_bitexact_gate:
            x = wan_s2v_seg_gate_res(x, y, e_mod[2], seg_cut)
        else:
            y = torch.cat(
                [
                    y[:, seg_idx[i] : seg_idx[i + 1]].float() * e_mod[2][:, i : i + 1]
                    for i in range(2)
                ],
                dim=1,
            )
            x = x + y.to(dtype=x.dtype)
        cross = self.cross_attn(self.norm3(x), context, context_lens)
        x = x + cross
        norm2_x = torch.cat(
            [
                self.norm2(
                    x[:, seg_idx[i] : seg_idx[i + 1]],
                    e_mod[3][:, i : i + 1],
                    e_mod[4][:, i : i + 1],
                )
                for i in range(2)
            ],
            dim=1,
        )
        y = self.ffn(norm2_x)
        if use_bitexact_gate:
            x = wan_s2v_seg_gate_res(x, y, e_mod[5], seg_cut)
        else:
            y = torch.cat(
                [
                    y[:, seg_idx[i] : seg_idx[i + 1]].float() * e_mod[5][:, i : i + 1]
                    for i in range(2)
                ],
                dim=1,
            )
            x = x + y.to(dtype=x.dtype)
        return x


class WanModelS2V(ModelMixin, ConfigMixin):
    ignore_for_config = [
        "args",
        "kwargs",
        "patch_size",
        "cross_attn_norm",
        "qk_norm",
        "text_dim",
        "window_size",
    ]
    _no_split_modules = ["WanS2VAttentionBlock"]
    # Not a BaseDiT, so take the default set the other Wan DiTs inherit.
    _supported_attention_backends = BaseDiT._supported_attention_backends

    @register_to_config
    def __init__(
        self,
        cond_dim=0,
        audio_dim=5120,
        num_audio_token=4,
        enable_adain=False,
        adain_mode="attn_norm",
        audio_inject_layers=(0, 4, 8, 12, 16, 20, 24, 27),
        zero_init=False,
        zero_timestep=False,
        enable_motioner=False,
        add_last_motion=True,
        enable_tsm=False,
        trainable_token_pos_emb=False,
        motion_token_num=1024,
        enable_framepack=True,
        framepack_drop_mode="padd",  # codespell:ignore padd
        model_type="s2v",
        patch_size=(1, 2, 2),
        text_len=512,
        in_dim=16,
        dim=2048,
        ffn_dim=8192,
        freq_dim=256,
        text_dim=4096,
        out_dim=16,
        num_heads=16,
        num_layers=32,
        window_size=(-1, -1),
        qk_norm=True,
        cross_attn_norm=True,
        eps=1e-6,
        *args,
        **kwargs,
    ):
        super().__init__()
        assert model_type == "s2v"
        self.model_type = model_type
        self.patch_size = patch_size
        self.text_len = text_len
        self.in_dim = in_dim
        self.dim = dim
        self.ffn_dim = ffn_dim
        self.freq_dim = freq_dim
        self.text_dim = text_dim
        self.out_dim = out_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.window_size = window_size
        self.qk_norm = qk_norm
        self.cross_attn_norm = cross_attn_norm
        self.eps = eps
        self.patch_embedding = nn.Conv3d(
            in_dim, dim, kernel_size=patch_size, stride=patch_size
        )
        self.text_embedding = nn.Sequential(
            nn.Linear(text_dim, dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(dim, dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim)
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList(
            [
                WanS2VAttentionBlock(
                    dim,
                    ffn_dim,
                    num_heads,
                    window_size,
                    qk_norm,
                    cross_attn_norm,
                    eps,
                    supported_attention_backends=self._supported_attention_backends,
                )
                for _ in range(num_layers)
            ]
        )
        self.head = HeadS2V(dim, out_dim, patch_size, eps)
        d = dim // num_heads
        self.freqs = torch.cat(
            [
                rope_params(1024, d - 4 * (d // 6)),
                rope_params(1024, 2 * (d // 6)),
                rope_params(1024, 2 * (d // 6)),
            ],
            dim=1,
        )
        self.init_weights()
        self.sp_size = get_sp_world_size()
        self.use_context_parallel = self.sp_size > 1
        if cond_dim > 0:
            self.cond_encoder = nn.Conv3d(
                cond_dim,
                self.dim,
                kernel_size=self.patch_size,
                stride=self.patch_size,
            )
        self.enbale_adain = enable_adain
        self.casual_audio_encoder = CausalAudioEncoder(
            dim=audio_dim,
            out_dim=self.dim,
            num_token=num_audio_token,
            need_global=enable_adain,
        )
        all_modules, all_module_names = torch_dfs(
            self.blocks, parent_name="root.transformer_blocks"
        )
        self.audio_injector = AudioInjectorWAN(
            all_modules,
            all_module_names,
            dim=self.dim,
            num_heads=self.num_heads,
            inject_layer=list(audio_inject_layers),
            enable_adain=enable_adain,
            adain_dim=self.dim,
            need_adain_ont=adain_mode != "attn_norm",
        )
        self.adain_mode = adain_mode
        self.trainable_cond_mask = nn.Embedding(3, self.dim)
        if zero_init:
            self.zero_init_weights()
        self.zero_timestep = zero_timestep
        self.enable_motioner = enable_motioner
        self.add_last_motion = add_last_motion
        self.enable_framepack = enable_framepack
        if enable_motioner:
            raise NotImplementedError("Native Wan S2V motioner path is not implemented")
        if enable_framepack:
            self.frame_packer = FramePackMotioner(
                inner_dim=self.dim,
                num_heads=self.num_heads,
                zip_frame_buckets=[1, 2, 16],
                drop_mode=framepack_drop_mode,
            )
        WAN_S2V_FUSED_OPS.mark(self)

    def zero_init_weights(self):
        with torch.no_grad():
            self.trainable_cond_mask = zero_module(self.trainable_cond_mask)
            if hasattr(self, "cond_encoder"):
                self.cond_encoder = zero_module(self.cond_encoder)
            for i in range(len(self.audio_injector.injector)):
                self.audio_injector.injector[i].to_out = zero_module(
                    self.audio_injector.injector[i].to_out
                )
                if self.enbale_adain:
                    self.audio_injector.injector_adain_layers[i].linear = zero_module(
                        self.audio_injector.injector_adain_layers[i].linear
                    )

    def process_motion_frame_pack(
        self, motion_latents, drop_motion_frames=False, add_last_motion=2
    ):
        if drop_motion_frames:
            device = motion_latents[0].device
            dtype = motion_latents[0].dtype
            c = self.dim // self.num_heads // 2
            empty_mot = [
                torch.empty((1, 0, self.dim), device=device, dtype=dtype)
                for _ in motion_latents
            ]
            empty_remb = [
                torch.empty((1, 0, 1, c), device=device, dtype=torch.complex128)
                for _ in motion_latents
            ]
            return empty_mot, empty_remb
        flattern_mot, mot_remb = self.frame_packer(motion_latents, add_last_motion)
        return flattern_mot, mot_remb

    def inject_motion(
        self,
        x,
        seq_lens,
        rope_embs,
        mask_input,
        motion_latents,
        drop_motion_frames=False,
        add_last_motion=True,
    ):
        mot, mot_remb = self.process_motion_frame_pack(  # codespell:ignore mot
            motion_latents,
            drop_motion_frames=drop_motion_frames,
            add_last_motion=add_last_motion,
        )
        if len(mot) > 0:  # codespell:ignore mot
            x = [
                torch.cat([u, m], dim=1)
                for u, m in zip(x, mot)  # codespell:ignore mot
            ]
            seq_lens = seq_lens + torch.tensor(
                [r.size(1) for r in mot],  # codespell:ignore mot
                dtype=torch.long,
            )
            rope_embs = [torch.cat([u, m], dim=1) for u, m in zip(rope_embs, mot_remb)]
            mask_input = [
                torch.cat(
                    [
                        m,
                        2
                        * torch.ones(
                            [1, u.shape[1] - m.shape[1]],
                            device=m.device,
                            dtype=m.dtype,
                        ),
                    ],
                    dim=1,
                )
                for m, u in zip(mask_input, x)
            ]
        return x, seq_lens, rope_embs, mask_input

    def after_transformer_block(self, block_idx, hidden_states):
        if block_idx in self.audio_injector.injected_block_id:
            audio_attn_id = self.audio_injector.injected_block_id[block_idx]
            audio_emb = self.merged_audio_emb
            num_frames = audio_emb.shape[1]
            if self.use_context_parallel:
                video_hidden_states = sequence_model_parallel_all_gather(
                    hidden_states[:, : self.local_original_seq_len].contiguous(),
                    dim=1,
                )
                input_hidden_states = video_hidden_states[:, : self.original_seq_len]
            else:
                input_hidden_states = hidden_states[:, : self.original_seq_len]
            input_hidden_states = rearrange(
                input_hidden_states, "b (t n) c -> (b t) n c", t=num_frames
            )
            if self.enbale_adain and self.adain_mode == "attn_norm":
                audio_emb_global = rearrange(
                    self.audio_emb_global, "b t n c -> (b t) n c"
                )
                attn_hidden_states = self.audio_injector.injector_adain_layers[
                    audio_attn_id
                ](input_hidden_states, temb=audio_emb_global[:, 0])
            else:
                attn_hidden_states = self.audio_injector.injector_pre_norm_feat[
                    audio_attn_id
                ](input_hidden_states)
            attn_audio_emb = rearrange(audio_emb, "b t n c -> (b t) n c", t=num_frames)
            residual_out = self.audio_injector.injector[audio_attn_id](
                x=attn_hidden_states,
                context=attn_audio_emb,
                context_lens=None,
            )
            residual_out = rearrange(
                residual_out, "(b t) n c -> b (t n) c", t=num_frames
            )
            if self.use_context_parallel:
                video_hidden_states[:, : self.original_seq_len] = (
                    video_hidden_states[:, : self.original_seq_len] + residual_out
                )
                sp_rank = get_sp_group().rank_in_group
                local_video = video_hidden_states[
                    :,
                    sp_rank * self.local_original_seq_len : (sp_rank + 1)
                    * self.local_original_seq_len,
                ]
                hidden_states[:, : self.local_original_seq_len] = local_video
            else:
                hidden_states[:, : self.original_seq_len] = (
                    hidden_states[:, : self.original_seq_len] + residual_out
                )
        return hidden_states

    def _get_cached_audio_emb(self, audio_input, motion_frames):
        can_cache = not torch.is_grad_enabled() and isinstance(
            audio_input, torch.Tensor
        )
        if can_cache:
            cache = self.__dict__.setdefault("_audio_emb_cache", [])
            key = (
                audio_input.data_ptr(),
                _tensor_version(audio_input),
                audio_input.shape,
                audio_input.dtype,
                tuple(int(v) for v in motion_frames),
            )
            hit = _weakref_lru_get(cache, key, (audio_input,))
            if hit is not None:
                return hit
        padded = torch.cat(
            [audio_input[..., 0:1].repeat(1, 1, 1, motion_frames[0]), audio_input],
            dim=-1,
        )
        audio_emb_res = self.casual_audio_encoder(padded)
        if self.enbale_adain:
            audio_emb_global, audio_emb = audio_emb_res
            audio_emb_global = audio_emb_global[:, motion_frames[1] :].contiguous()
            audio_emb_global_flat = audio_emb_global[:, :, 0, :].reshape(
                audio_emb_global.shape[0] * audio_emb_global.shape[1],
                audio_emb_global.shape[3],
            )
        else:
            audio_emb_global = None
            audio_emb_global_flat = None
            audio_emb = audio_emb_res
        merged_audio_emb = audio_emb[:, motion_frames[1] :, :].contiguous()
        attn_audio_emb = merged_audio_emb.reshape(
            merged_audio_emb.shape[0] * merged_audio_emb.shape[1],
            merged_audio_emb.shape[2],
            merged_audio_emb.shape[3],
        )
        result = (
            audio_emb_global,
            merged_audio_emb,
            audio_emb_global_flat,
            attn_audio_emb,
        )
        if can_cache:
            _weakref_lru_put(cache, key, (audio_input,), result, maxsize=2)
        return result

    def _get_cached_adain_mod(self, audio_attn_id: int, temb: torch.Tensor):
        adain_layer = self.audio_injector.injector_adain_layers[audio_attn_id]
        can_cache = not torch.is_grad_enabled() and not _is_lora_active(
            adain_layer.linear
        )
        if can_cache:
            cache = self.__dict__.setdefault("_adain_mod_cache", {}).setdefault(
                audio_attn_id, []
            )
            key = (
                temb.data_ptr(),
                _tensor_version(temb),
                temb.shape,
                temb.dtype,
                adain_layer.linear.weight.data_ptr(),
            )
            hit = _weakref_lru_get(cache, key, (temb,))
            if hit is not None:
                return hit
        emb = adain_layer.linear(adain_layer.silu(temb))
        shift, scale = emb.float().chunk(2, dim=1)
        result = (shift.contiguous(), scale.contiguous())
        if can_cache:
            _weakref_lru_put(cache, key, (temb,), result, maxsize=2)
        return result

    def _get_cached_cond(self, cond_states):
        can_cache = not torch.is_grad_enabled() and isinstance(
            cond_states, torch.Tensor
        )
        if can_cache:
            cache = self.__dict__.setdefault("_cond_cache", [])
            key = (
                cond_states.data_ptr(),
                _tensor_version(cond_states),
                cond_states.shape,
                cond_states.dtype,
                self.cond_encoder.weight.data_ptr(),
            )
            hit = _weakref_lru_get(cache, key, (cond_states,))
            if hit is not None:
                return hit
        cond = [self.cond_encoder(c.unsqueeze(0)) for c in cond_states]
        if can_cache:
            _weakref_lru_put(cache, key, (cond_states,), cond, maxsize=1)
        return cond

    def _get_cached_ref(self, ref_latents):
        can_cache = not torch.is_grad_enabled() and isinstance(
            ref_latents, torch.Tensor
        )
        if can_cache:
            cache = self.__dict__.setdefault("_ref_cache", [])
            key = (
                ref_latents.data_ptr(),
                _tensor_version(ref_latents),
                ref_latents.shape,
                ref_latents.dtype,
                self.patch_embedding.weight.data_ptr(),
            )
            hit = _weakref_lru_get(cache, key, (ref_latents,))
            if hit is not None:
                return hit
        ref_conv = [self.patch_embedding(r.unsqueeze(0)) for r in ref_latents]
        height, width = ref_conv[0].shape[3], ref_conv[0].shape[4]
        ref_flat = [r.flatten(2).transpose(1, 2).contiguous() for r in ref_conv]
        result = (ref_flat, height, width)
        if can_cache:
            _weakref_lru_put(cache, key, (ref_latents,), result, maxsize=1)
        return result

    def _get_cached_text_emb(self, context):
        can_cache = not torch.is_grad_enabled() and all(
            isinstance(u, torch.Tensor) for u in context
        )
        if can_cache:
            cache = self.__dict__.setdefault("_text_emb_cache", [])
            key = (
                tuple(
                    (u.data_ptr(), _tensor_version(u), u.shape, u.dtype)
                    for u in context
                ),
                self.text_embedding[0].weight.data_ptr(),
            )
            hit = _weakref_lru_get(cache, key, tuple(context))
            if hit is not None:
                return hit
        projected = self.text_embedding(
            torch.stack(
                [
                    torch.cat([u, u.new_zeros(self.text_len - u.size(0), u.size(1))])
                    for u in context
                ]
            )
        )
        if can_cache:
            _weakref_lru_put(cache, key, tuple(context), projected, maxsize=2)
        return projected

    def _get_cached_freqs(
        self, x_tensor, grid_sizes, motion_shape, drop_motion_frames, add_last_motion
    ):
        g_key = tuple(
            tuple(int(v) for v in t.flatten().tolist())
            for g in grid_sizes
            for t in (g if isinstance(g, list) else [g])
        )
        key = (
            x_tensor.shape[0],
            x_tensor.shape[1],
            g_key,
            motion_shape,
            bool(drop_motion_frames),
            int(add_last_motion),
            str(x_tensor.device),
        )
        cache = self.__dict__.setdefault("_freqs_cache", {})
        if key in cache:
            return cache[key]
        b, s, n, d = (
            x_tensor.size(0),
            x_tensor.size(1),
            self.num_heads,
            self.dim // self.num_heads,
        )
        freqs = rope_precompute(
            x_tensor.detach().view(b, s, n, d), grid_sizes, self.freqs, start=None
        )
        if len(cache) >= 4:
            cache.clear()
        cache[key] = freqs
        return freqs

    def _get_cos_sin(self, freqs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cache = self.__dict__.setdefault("_cos_sin_cache", [])
        key = (freqs.data_ptr(), _tensor_version(freqs), freqs.shape)
        hit = _weakref_lru_get(cache, key, (freqs,))
        if hit is not None:
            return hit
        cos = freqs.real.squeeze(2).contiguous()
        sin = freqs.imag.squeeze(2).contiguous()
        result = (cos, sin)
        _weakref_lru_put(cache, key, (freqs,), result, maxsize=2)
        return result

    def forward(
        self,
        x,
        t,
        context,
        seq_len,
        ref_latents,
        motion_latents,
        cond_states,
        audio_input=None,
        motion_frames=(17, 5),
        add_last_motion=2,
        drop_motion_frames=False,
        *extra_args,
        **extra_kwargs,
    ):
        forward_batch = get_forward_context().forward_batch
        sequence_shard_enabled = (
            forward_batch is not None
            and forward_batch.enable_sequence_shard
            and self.sp_size > 1
        )
        add_last_motion = self.add_last_motion * add_last_motion
        (
            audio_emb_global,
            merged_audio_emb,
            cached_audio_emb_global_flat,
            cached_attn_audio_emb,
        ) = self._get_cached_audio_emb(audio_input, motion_frames)
        if self.enbale_adain:
            self.audio_emb_global = audio_emb_global
        self.merged_audio_emb = merged_audio_emb

        x = [self.patch_embedding(u.unsqueeze(0)) for u in x]
        cond = self._get_cached_cond(cond_states)
        x = [x_ + pose for x_, pose in zip(x, cond)]
        grid_sizes = torch.stack(
            [torch.tensor(u.shape[2:], dtype=torch.long) for u in x]
        )
        x = [u.flatten(2).transpose(1, 2) for u in x]
        seq_lens = torch.tensor([u.size(1) for u in x], dtype=torch.long)
        original_grid_sizes = deepcopy(grid_sizes)
        grid_sizes = [[torch.zeros_like(grid_sizes), grid_sizes, grid_sizes]]
        self.lat_motion_frames = motion_latents[0].shape[1]

        ref, height, width = self._get_cached_ref(ref_latents)
        batch_size = len(ref)
        ref_grid_sizes = [
            [
                torch.tensor([30, 0, 0]).unsqueeze(0).repeat(batch_size, 1),
                torch.tensor([31, height, width]).unsqueeze(0).repeat(batch_size, 1),
                torch.tensor([1, height, width]).unsqueeze(0).repeat(batch_size, 1),
            ]
        ]
        self.original_seq_len = int(seq_lens[0].item())
        seq_lens = seq_lens + torch.tensor([r.size(1) for r in ref], dtype=torch.long)
        grid_sizes = grid_sizes + ref_grid_sizes
        pre_added_cond_mask = drop_motion_frames and not sequence_shard_enabled
        if pre_added_cond_mask:
            cond_w = self.trainable_cond_mask.weight.to(dtype=x[0].dtype)
            x = [
                torch.cat([u + cond_w[0], r + cond_w[1]], dim=1) for u, r in zip(x, ref)
            ]
        else:
            x = [torch.cat([u, r], dim=1) for u, r in zip(x, ref)]
        x = torch.cat(x)

        motion_shape = tuple(motion_latents[0].shape) if len(motion_latents) > 0 else ()
        self.pre_compute_freqs = self._get_cached_freqs(
            x, grid_sizes, motion_shape, drop_motion_frames, add_last_motion
        )
        if not drop_motion_frames:
            mask_input = [
                torch.zeros([1, x.shape[1]], dtype=torch.long, device=x.device)
                for _ in range(x.shape[0])
            ]
            for i in range(len(mask_input)):
                mask_input[i][:, self.original_seq_len :] = 1
            x_list = [u.unsqueeze(0) for u in x]
            freqs_list = [u.unsqueeze(0) for u in self.pre_compute_freqs]
            x_list, seq_lens, freqs_list, mask_input = self.inject_motion(
                x_list,
                seq_lens,
                freqs_list,
                mask_input,
                motion_latents,
                drop_motion_frames=drop_motion_frames,
                add_last_motion=add_last_motion,
            )
            x = torch.cat(x_list, dim=0)
            self.pre_compute_freqs = torch.cat(freqs_list, dim=0)
            mask_input = torch.cat(mask_input, dim=0)
        else:
            mask_input = None

        video_seq_len = self.original_seq_len
        condition_suffix_len = x.shape[1] - video_seq_len
        self.local_original_seq_len = self.original_seq_len
        seq_len_full = x.shape[1]
        seq_shard_pad = 0
        if sequence_shard_enabled:
            if mask_input is None:
                mask_input = torch.zeros(
                    [x.shape[0], x.shape[1]], dtype=torch.long, device=x.device
                )
                mask_input[:, self.original_seq_len :] = 1
            if video_seq_len % self.sp_size != 0:
                seq_shard_pad = self.sp_size - (video_seq_len % self.sp_size)
                pad_hidden = torch.zeros(
                    (x.shape[0], seq_shard_pad, x.shape[2]),
                    dtype=x.dtype,
                    device=x.device,
                )
                pad_freqs = torch.zeros(
                    (
                        self.pre_compute_freqs.shape[0],
                        seq_shard_pad,
                        self.pre_compute_freqs.shape[2],
                        self.pre_compute_freqs.shape[3],
                    ),
                    dtype=self.pre_compute_freqs.dtype,
                    device=self.pre_compute_freqs.device,
                )
                pad_mask = torch.full(
                    (mask_input.shape[0], seq_shard_pad),
                    2,
                    dtype=mask_input.dtype,
                    device=mask_input.device,
                )
                x = torch.cat(
                    [x[:, :video_seq_len], pad_hidden, x[:, video_seq_len:]], dim=1
                )
                self.pre_compute_freqs = torch.cat(
                    [
                        self.pre_compute_freqs[:, :video_seq_len],
                        pad_freqs,
                        self.pre_compute_freqs[:, video_seq_len:],
                    ],
                    dim=1,
                )
                mask_input = torch.cat(
                    [
                        mask_input[:, :video_seq_len],
                        pad_mask,
                        mask_input[:, video_seq_len:],
                    ],
                    dim=1,
                )
            padded_video_seq_len = video_seq_len + seq_shard_pad
            if padded_video_seq_len % self.sp_size != 0:
                raise ValueError(
                    f"Wan S2V video sequence length {padded_video_seq_len} must be divisible by sp_size {self.sp_size}"
                )
            sp_rank = get_sp_group().rank_in_group
            self.local_original_seq_len = padded_video_seq_len // self.sp_size
            video_slice = slice(
                sp_rank * self.local_original_seq_len,
                (sp_rank + 1) * self.local_original_seq_len,
            )
            x_video = x[:, video_slice]
            x = torch.cat([x_video, x[:, padded_video_seq_len:]], dim=1)
            freqs_video = self.pre_compute_freqs[:, video_slice]
            self.pre_compute_freqs = torch.cat(
                [freqs_video, self.pre_compute_freqs[:, padded_video_seq_len:]],
                dim=1,
            )
            mask_video = mask_input[:, video_slice]
            mask_input = torch.cat(
                [mask_video, mask_input[:, padded_video_seq_len:]], dim=1
            )
            seq_lens = torch.full_like(
                seq_lens, self.local_original_seq_len + condition_suffix_len
            )

        if not pre_added_cond_mask:
            x = x + self.trainable_cond_mask(mask_input).to(x.dtype)

        if self.zero_timestep:
            t = torch.cat([t, torch.zeros([1], dtype=t.dtype, device=t.device)])
        # As wanvideo's TimestepEmbedder: the sinusoid in fp32, the projections in the weight
        sinusoid = sinusoidal_embedding_1d(self.freq_dim, t).float()
        e = self.time_embedding(sinusoid.to(self.time_embedding[0].weight.dtype))
        e0 = self.time_projection(e).unflatten(1, (6, self.dim))
        if self.zero_timestep:
            e = e[:-1]
            zero_e0 = e0[-1:]
            e0 = e0[:-1]
            e0_tensor = torch.cat(
                [
                    e0.unsqueeze(2),
                    zero_e0.unsqueeze(2).repeat(e0.size(0), 1, 1, 1),
                ],
                dim=2,
            )
            seg_cut = min(max(0, int(self.local_original_seq_len)), x.size(1))
        else:
            e0_tensor = e0.unsqueeze(2).repeat(1, 1, 2, 1)
            seg_cut = 0
        e0_fp32 = e0_tensor.float()
        context = self._get_cached_text_emb(context)
        cos_sin = (
            self._get_cos_sin(self.pre_compute_freqs)
            if is_cuda() and x.is_cuda and x.dtype == torch.bfloat16
            else None
        )
        num_replicated_suffix = condition_suffix_len if sequence_shard_enabled else 0

        use_fused_blocks = (
            WAN_S2V_FUSED_OPS.is_enabled(self)
            and is_cuda()
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.shape[-1] % 8 == 0
            and len(self.blocks) > 0
            and self.cross_attn_norm
            and isinstance(self.blocks[0].norm3, FP32LayerNorm)
            and not is_layerwise_offloaded_module(self)
        )

        head_done = False
        if use_fused_blocks:
            b_sz, _, d_dim = x.shape
            num_layers = len(self.blocks)
            orig_seq_len = int(self.original_seq_len)
            num_frames = int(self.merged_audio_emb.shape[1])
            can_fuse_adain = (
                self.enbale_adain
                and self.adain_mode == "attn_norm"
                and not self.use_context_parallel
                and num_frames > 0
                and orig_seq_len > 0
                and orig_seq_len <= x.shape[1]
                and orig_seq_len % num_frames == 0
            )
            if can_fuse_adain:
                tokens_per_frame = orig_seq_len // num_frames
                audio_emb_global_flat = cached_audio_emb_global_flat
                attn_audio_emb = cached_attn_audio_emb
            else:
                tokens_per_frame = 0
                audio_emb_global_flat = None
                attn_audio_emb = None

            m_curr = (
                (self.blocks[0].modulation.float().unsqueeze(2) + e0_fp32)
                .transpose(0, 1)
                .contiguous()
            )
            norm1_x = wan_s2v_seg_ln_mod(x, m_curr[0], m_curr[1], seg_cut, self.eps)

            for idx, block in enumerate(self.blocks):
                y = block.self_attn(
                    norm1_x,
                    seq_lens,
                    grid_sizes,
                    self.pre_compute_freqs,
                    num_replicated_suffix=num_replicated_suffix,
                    cos_sin=cos_sin,
                )
                w3 = block.norm3._cached_fp32_param(
                    "_weight_fp32_cache", block.norm3.weight, x.device
                )
                b3 = block.norm3._cached_fp32_param(
                    "_bias_fp32_cache", block.norm3.bias, x.device
                )
                x, norm3_x = wan_s2v_seg_gate_res_affine_ln(
                    x, y, m_curr[2], w3, b3, seg_cut, block.norm3.eps
                )
                cross = block.cross_attn(norm3_x, context, None)
                x, norm2_x = wan_s2v_res_add_seg_ln_mod(
                    x, cross, m_curr[3], m_curr[4], seg_cut, self.eps
                )
                y = block.ffn(norm2_x)

                is_injected = idx in self.audio_injector.injected_block_id
                has_next = (idx + 1) < num_layers

                if not is_injected and has_next:
                    m_next = (
                        (self.blocks[idx + 1].modulation.float().unsqueeze(2) + e0_fp32)
                        .transpose(0, 1)
                        .contiguous()
                    )
                    x, norm1_x = wan_s2v_seg_gate_res_next_ln_mod(
                        x, y, m_curr[5], m_next[0], m_next[1], seg_cut, self.eps
                    )
                    m_curr = m_next
                elif is_injected and can_fuse_adain:
                    audio_attn_id = self.audio_injector.injected_block_id[idx]
                    adain_layer = self.audio_injector.injector_adain_layers[
                        audio_attn_id
                    ]
                    adain_shift, adain_scale = self._get_cached_adain_mod(
                        audio_attn_id, audio_emb_global_flat
                    )
                    x, adain_out = wan_s2v_seg_gate_res_adain_prefix(
                        x,
                        y,
                        m_curr[5],
                        adain_shift,
                        adain_scale,
                        seg_cut,
                        orig_seq_len,
                        num_frames,
                        adain_layer.norm.eps,
                    )
                    residual_out = self.audio_injector.injector[audio_attn_id](
                        x=adain_out.view(b_sz * num_frames, tokens_per_frame, d_dim),
                        context=attn_audio_emb,
                        context_lens=None,
                    ).view(b_sz, orig_seq_len, d_dim)
                    if has_next:
                        m_next = (
                            (
                                self.blocks[idx + 1].modulation.float().unsqueeze(2)
                                + e0_fp32
                            )
                            .transpose(0, 1)
                            .contiguous()
                        )
                        x, norm1_x = wan_s2v_prefix_res_add_seg_ln_mod(
                            x,
                            residual_out,
                            m_next[0],
                            m_next[1],
                            seg_cut,
                            orig_seq_len,
                            self.eps,
                        )
                        m_curr = m_next
                    elif not sequence_shard_enabled:
                        head_e = (
                            self.head.modulation.float() + e.float().unsqueeze(1)
                        ).chunk(2, dim=1)
                        head_shift = head_e[0].expand(b_sz, 2, d_dim).contiguous()
                        head_scale = head_e[1].expand(b_sz, 2, d_dim).contiguous()
                        _, head_norm_x = wan_s2v_res_add_seg_ln_mod(
                            x[:, :orig_seq_len],
                            residual_out,
                            head_shift,
                            head_scale,
                            orig_seq_len,
                            self.eps,
                        )
                        x = self.head.head(head_norm_x)
                        head_done = True
                    else:
                        x[:, :orig_seq_len] = x[:, :orig_seq_len] + residual_out
                else:
                    x = wan_s2v_seg_gate_res(x, y, m_curr[5], seg_cut)
                    x = self.after_transformer_block(idx, x)
                    if has_next:
                        m_next = (
                            (
                                self.blocks[idx + 1].modulation.float().unsqueeze(2)
                                + e0_fp32
                            )
                            .transpose(0, 1)
                            .contiguous()
                        )
                        norm1_x = wan_s2v_seg_ln_mod(
                            x, m_next[0], m_next[1], seg_cut, self.eps
                        )
                        m_curr = m_next
        else:
            kwargs = dict(
                e=[e0_tensor, seg_cut],
                seq_lens=seq_lens,
                grid_sizes=grid_sizes,
                freqs=self.pre_compute_freqs,
                context=context,
                context_lens=None,
                num_replicated_suffix=num_replicated_suffix,
                cos_sin=cos_sin,
            )
            for idx, block in enumerate(self.blocks):
                x = block(x, **kwargs)
                x = self.after_transformer_block(idx, x)

        if not head_done:
            if sequence_shard_enabled:
                x_video = sequence_model_parallel_all_gather(
                    x[:, : self.local_original_seq_len].contiguous(), dim=1
                )
                x = torch.cat([x_video, x[:, self.local_original_seq_len :]], dim=1)
                if seq_shard_pad > 0:
                    x = x[:, :seq_len_full]
            x = x[:, : self.original_seq_len]
            x = self.head(x, e)
        x = self.unpatchify(x, original_grid_sizes)
        return [u.float() for u in x]

    def unpatchify(self, x, grid_sizes):
        out = []
        for u, v in zip(x, grid_sizes.tolist()):
            u = u[: math.prod(v)].view(*v, *self.patch_size, self.out_dim)
            u = torch.einsum("fhwpqrc->cfphqwr", u)
            out.append(
                u.reshape(
                    self.out_dim,
                    *[i * j for i, j in zip(v, self.patch_size)],
                )
            )
        return out

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.patch_embedding.weight.flatten(1))
        for m in self.text_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
        for m in self.time_embedding.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
        nn.init.zeros_(self.head.head.weight)


class WanS2VTransformer3DModel(WanModelS2V, LayerwiseOffloadableModuleMixin):
    _aliases = ["WanS2VTransformer3DModel"]
    _fsdp_shard_conditions = [is_block]
    _compile_conditions = [is_block]
    _fsdp_forward_methods: tuple[str, ...] = ()
    param_names_mapping = WanS2VConfig().param_names_mapping
    reverse_param_names_mapping = WanS2VConfig().reverse_param_names_mapping
    lora_param_names_mapping = WanS2VConfig().lora_param_names_mapping
    layer_names = ["blocks"]

    def __init__(
        self,
        config: WanS2VConfig,
        hf_config: dict[str, Any],
        quant_config=None,
    ) -> None:
        del quant_config
        arch = config.arch_config
        super().__init__(
            cond_dim=arch.cond_dim,
            audio_dim=arch.audio_dim,
            num_audio_token=arch.num_audio_token,
            enable_adain=arch.enable_adain,
            adain_mode=arch.adain_mode,
            audio_inject_layers=tuple(arch.audio_inject_layers),
            zero_init=arch.zero_init,
            zero_timestep=arch.zero_timestep,
            enable_motioner=arch.enable_motioner,
            add_last_motion=arch.add_last_motion,
            enable_tsm=arch.enable_tsm,
            trainable_token_pos_emb=arch.trainable_token_pos_emb,
            motion_token_num=arch.motion_token_num,
            enable_framepack=arch.enable_framepack,
            framepack_drop_mode=arch.framepack_drop_mode,
            model_type=arch.model_type,
            patch_size=arch.patch_size,
            text_len=arch.text_len,
            in_dim=arch.in_channels,
            dim=arch.hidden_size,
            ffn_dim=arch.ffn_dim,
            freq_dim=arch.freq_dim,
            text_dim=arch.text_dim,
            out_dim=arch.out_channels,
            num_heads=arch.num_attention_heads,
            num_layers=arch.num_layers,
            qk_norm=arch.qk_norm,
            cross_attn_norm=arch.cross_attn_norm,
            eps=arch.eps,
        )
        self.hf_config = hf_config
        self.param_dtype = next(self.parameters()).dtype
        self.num_train_timesteps = int(hf_config.get("num_train_timesteps", 1000))
        self.sample_neg_prompt = str(
            hf_config.get(
                "sample_neg_prompt",
                config.sample_neg_prompt or WAN_S2V_NEGATIVE_PROMPT,
            )
        )
        self.motion_frames = int(hf_config.get("motion_frames", 73))
        self.drop_first_motion = bool(hf_config.get("drop_first_motion", True))
        self.fps = int(hf_config.get("sample_fps", 16))
        self.audio_sample_m = 0
        self.supports_standard_denoising = True

    def post_load_weights(self) -> None:
        device = next(self.parameters()).device
        d = self.dim // self.num_heads
        if isinstance(self.freqs, torch.Tensor) and self.freqs.is_meta:
            self.freqs = torch.cat(
                [
                    rope_params(1024, d - 4 * (d // 6)),
                    rope_params(1024, 2 * (d // 6)),
                    rope_params(1024, 2 * (d // 6)),
                ],
                dim=1,
            ).to(device=device)
        frame_packer = getattr(self, "frame_packer", None)
        if frame_packer is not None:
            if (
                isinstance(frame_packer.zip_frame_buckets, torch.Tensor)
                and frame_packer.zip_frame_buckets.is_meta
            ):
                frame_packer.zip_frame_buckets = torch.tensor(
                    (1, 2, 16), dtype=torch.long, device=device
                )
            if (
                isinstance(frame_packer.freqs, torch.Tensor)
                and frame_packer.freqs.is_meta
            ):
                d = frame_packer.inner_dim // frame_packer.num_heads
                frame_packer.freqs = torch.cat(
                    [
                        rope_params(1024, d - 4 * (d // 6)),
                        rope_params(1024, 2 * (d // 6)),
                        rope_params(1024, 2 * (d // 6)),
                    ],
                    dim=1,
                ).to(device=device)
        for block in self.blocks:
            block.self_attn.maybe_pack_qkv()
        return None

    def get_default_negative_prompt(self) -> str:
        return self.sample_neg_prompt

    def _normalize_infer_frames(self, num_frames: int) -> int:
        infer_frames = max(int(num_frames) - 1, 4)
        if infer_frames % 4 != 0:
            infer_frames = max((infer_frames // 4) * 4, 4)
        return infer_frames

    def get_size_less_than_area(
        self,
        height: int,
        width: int,
        *,
        target_area: int = 1024 * 704,
        divisor: int = 64,
    ) -> tuple[int, int]:
        if height * width <= target_area:
            max_upper_area = target_area
            min_scale = 0.1
            max_scale = 1.0
        else:
            max_upper_area = target_area
            d = divisor - 1
            b = d * (height + width)
            a = height * width
            c = d**2 - max_upper_area
            min_scale = (-b + (b**2 - 2 * a * c) ** 0.5) / (2 * a)
            max_scale = (max_upper_area / (height * width)) ** 0.5

        find_it = False
        for i in range(100):
            scale = max_scale - (max_scale - min_scale) * i / 100
            new_height, new_width = int(height * scale), int(width * scale)
            pad_height = (64 - new_height % 64) % 64
            pad_width = (64 - new_width % 64) % 64
            padded_height = new_height + pad_height
            padded_width = new_width + pad_width
            if padded_height * padded_width <= max_upper_area:
                find_it = True
                break

        if find_it:
            return padded_height, padded_width

        aspect_ratio = width / height
        target_width = int((target_area * aspect_ratio) ** 0.5 // divisor * divisor)
        target_height = int((target_area / aspect_ratio) ** 0.5 // divisor * divisor)
        if target_width >= width or target_height >= height:
            target_width = int(width // divisor * divisor)
            target_height = int(height // divisor * divisor)
        return target_height, target_width

    def get_generation_size(self, *, image_path: str) -> tuple[int, int]:
        ref_image = np.array(Image.open(image_path).convert("RGB"))
        height, width = ref_image.shape[:2]
        return self.get_size_less_than_area(
            int(height),
            int(width),
            target_area=int(self.hf_config.get("max_area", 720 * 1280)),
        )

    def prepare_standard_s2v_latents(
        self,
        *,
        latent_shape: tuple[int, ...],
        generator: torch.Generator | list[torch.Generator] | None,
    ) -> torch.Tensor:
        from diffusers.utils.torch_utils import randn_tensor

        return randn_tensor(
            latent_shape,
            generator=generator,
            device=self.device,
            dtype=self.param_dtype,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor | None = None,
        encoder_hidden_states: torch.Tensor | list[torch.Tensor] | None = None,
        ref_latents: torch.Tensor | None = None,
        motion_latents: torch.Tensor | None = None,
        cond_states: torch.Tensor | None = None,
        audio_input: torch.Tensor | None = None,
        motion_frames: list[int] | tuple[int, int] | None = None,
        drop_motion_frames: bool = False,
        add_last_motion: bool | int | None = None,
        seq_len: int | None = None,
        guidance=None,
        **kwargs,
    ) -> torch.Tensor:
        del guidance
        if timestep is None and "t" in kwargs:
            timestep = kwargs.pop("t")
        if timestep is None:
            raise ValueError("Wan S2V forward requires timestep")
        if encoder_hidden_states is None:
            raise ValueError("Wan S2V forward requires encoder_hidden_states")
        if isinstance(encoder_hidden_states, list):
            if len(encoder_hidden_states) == 0:
                raise ValueError("encoder_hidden_states list cannot be empty")
            context = encoder_hidden_states
        elif isinstance(encoder_hidden_states, torch.Tensor):
            if encoder_hidden_states.ndim == 3:
                context = [
                    encoder_hidden_states[i]
                    for i in range(encoder_hidden_states.shape[0])
                ]
            else:
                context = [encoder_hidden_states]
        else:
            raise TypeError(
                "Wan S2V encoder_hidden_states must be a tensor or list of tensors"
            )
        if seq_len is None:
            seq_len = int(
                hidden_states.shape[2]
                * hidden_states.shape[3]
                * hidden_states.shape[4]
                // 4
            )
        if ref_latents is None or motion_latents is None or cond_states is None:
            raise ValueError(
                "Wan S2V forward requires ref_latents, motion_latents, and cond_states"
            )
        if motion_frames is None:
            motion_frames = [
                self.motion_frames,
                (self.motion_frames + 3) // 4,
            ]
        if add_last_motion is None:
            add_last_motion = 2
        output = super().forward(
            hidden_states,
            t=timestep,
            context=context,
            seq_len=seq_len,
            ref_latents=ref_latents,
            motion_latents=motion_latents,
            cond_states=cond_states,
            audio_input=audio_input,
            motion_frames=motion_frames,
            drop_motion_frames=drop_motion_frames,
            add_last_motion=add_last_motion,
            **kwargs,
        )
        if isinstance(output, (list, tuple)):
            if len(output) != 1:
                raise ValueError(
                    f"Wan S2V noise model returned unexpected output length: {len(output)}"
                )
            return output[0]
        return output


EntryClass = WanS2VTransformer3DModel
