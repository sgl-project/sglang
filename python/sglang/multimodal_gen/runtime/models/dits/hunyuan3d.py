# Copied and adapted from: https://github.com/Tencent-Hunyuan/Hunyuan3D-2
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from msgspec import Struct

from sglang.kernels.ops.diffusion import (
    fused_linear_gelu_tanh,
    hunyuan3d_gelu_tanh_cat,
)
from sglang.multimodal_gen.configs.models.dits.hunyuan3d import (
    Hunyuan3DDiTArchConfig,
    Hunyuan3DDiTConfig,
)
from sglang.multimodal_gen.runtime.distributed import divide
from sglang.multimodal_gen.runtime.distributed.parallel_state import get_tp_world_size
from sglang.multimodal_gen.runtime.layers.attention import LocalAttention
from sglang.multimodal_gen.runtime.layers.layernorm import (
    LayerNormScaleShift,
    ScaleResidualLayerNormScaleShift,
    apply_qk_norm,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    RowParallelLinear,
)
from sglang.multimodal_gen.runtime.layers.mlp import MLP
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.models.dits.base import CachableDiT
from sglang.multimodal_gen.runtime.models.vaes.hunyuan3d_vae import (
    is_hunyuan3d_sm100_fast_path_enabled,
    is_sm100_or_sm103_device,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.utils import is_device_stream_capturing

logger = init_logger(__name__)


def _fused_add_gate(
    residual: torch.Tensor, x: torch.Tensor, gate: torch.Tensor
) -> torch.Tensor:
    return torch.addcmul(residual, x, gate)


def _flux_timestep_embedding(
    t: torch.Tensor, dim, max_period=10000, time_factor: float = 1000.0
):
    """Create sinusoidal timestep embeddings for Flux-style model."""
    t = time_factor * t
    half = dim // 2
    if is_hunyuan3d_sm100_fast_path_enabled():
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32, device=t.device)
            / half
        )
    else:
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(start=0, end=half, dtype=torch.float32)
            / half
        ).to(t.device)

    args = t[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    if torch.is_floating_point(t):
        embedding = embedding.to(t)
    return embedding


class _FluxGELU(nn.Module):
    def __init__(self, approximate="tanh"):
        super().__init__()
        self.approximate = approximate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.gelu(x, approximate=self.approximate)


class _FluxMLPEmbedder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        self.in_layer = nn.Linear(in_dim, hidden_dim, bias=True)
        self.silu = nn.SiLU()
        self.out_layer = nn.Linear(hidden_dim, hidden_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out_layer(self.silu(self.in_layer(x)))


class _FluxRMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))
        self.variance_epsilon = 1e-6
        self.hidden_size = dim

    @property
    def weight(self) -> nn.Parameter:
        # Keep the original checkpoint key (`scale`) while exposing the
        # interface expected by the fused QK-norm helper.
        return self.scale

    def forward(self, x: torch.Tensor):
        x_dtype = x.dtype
        x = x.float()
        rrms = torch.rsqrt(
            torch.mean(x**2, dim=-1, keepdim=True) + self.variance_epsilon
        )
        return (x * rrms).to(dtype=x_dtype) * self.scale


class _FluxQKNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.query_norm = _FluxRMSNorm(dim)
        self.key_norm = _FluxRMSNorm(dim)

    def forward(self, qkv: torch.Tensor) -> tuple[torch.Tensor, ...]:
        # RMSNorm operates on the head dimension. Keep the attention layout
        # [batch, tokens, heads, dim] instead of materializing head-major rows.
        q, k, v = qkv.unflatten(-1, (3, -1, self.dim)).unbind(2)
        q, k = apply_qk_norm(
            q=q.contiguous(),
            k=k.contiguous(),
            q_norm=self.query_norm,
            k_norm=self.key_norm,
            head_dim=self.dim,
            allow_inplace=True,
        )
        return q.to(v), k.to(v), v


class _FluxSelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = False,
        supported_attention_backends: set[AttentionBackendEnum] | None = None,
    ):
        super().__init__()
        tp_size = get_tp_world_size()
        self.num_heads = num_heads
        self.local_num_heads = divide(num_heads, tp_size)
        self.head_dim = dim // num_heads

        self.qkv = MergedColumnParallelLinear(
            dim, [dim, dim, dim], bias=qkv_bias, gather_output=False
        )
        self.norm = _FluxQKNorm(self.head_dim)
        self.proj = RowParallelLinear(dim, dim, bias=True, input_is_parallel=True)

        if supported_attention_backends is None:
            supported_attention_backends = {
                AttentionBackendEnum.FA,
                AttentionBackendEnum.TORCH_SDPA,
                AttentionBackendEnum.AMX_ATTN,
            }
        self.local_attn = LocalAttention(
            num_heads=self.local_num_heads,
            head_size=self.head_dim,
            causal=False,
            supported_attention_backends=supported_attention_backends,
        )

    def forward(self, x: torch.Tensor, pe: torch.Tensor) -> torch.Tensor:
        qkv, _ = self.qkv(x)
        q, k, v = self.norm(qkv)
        x = self.local_attn(q, k, v)
        x = x.flatten(2)
        x, _ = self.proj(x)
        return x


@dataclass
class _FluxModulationOut:
    shift: torch.Tensor
    scale: torch.Tensor
    gate: torch.Tensor


class _FluxModulation(nn.Module):
    def __init__(self, dim: int, double: bool):
        super().__init__()
        self.is_double = double
        self.multiplier = 6 if double else 3
        self.lin = nn.Linear(dim, self.multiplier * dim, bias=True)

    def forward(
        self, vec: torch.Tensor
    ) -> Tuple[_FluxModulationOut, Optional[_FluxModulationOut]]:
        out = self.lin(F.silu(vec))[:, None, :]
        out = out.chunk(self.multiplier, dim=-1)

        return (
            _FluxModulationOut(*out[:3]),
            _FluxModulationOut(*out[3:]) if self.is_double else None,
        )


def _has_forward_hooks(*modules: nn.Module) -> bool:
    return bool(
        nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or any(m._forward_pre_hooks or m._forward_hooks for m in modules)
    )


def _run_flux_attn(
    local_attn: LocalAttention, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    if (
        is_hunyuan3d_sm100_fast_path_enabled()
        and q.is_cuda
        and q.dtype in (torch.float16, torch.bfloat16)
        and q.shape[-1] == 64
        and get_tp_world_size() == 1
        and not _has_forward_hooks(local_attn)
    ):
        with torch.nn.attention.sdpa_kernel(
            torch.nn.attention.SDPBackend.CUDNN_ATTENTION
        ):
            return F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
            ).transpose(1, 2)
    return local_attn(q, k, v)


def _run_flux_mlp(mlp: MLP, x: torch.Tensor) -> torch.Tensor:
    if (
        is_hunyuan3d_sm100_fast_path_enabled()
        and x.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16)
        and get_tp_world_size() == 1
        and type(mlp.fc_in) is ColumnParallelLinear
        and mlp.fc_in.quant_config is None
        and not _has_forward_hooks(mlp, mlp.fc_in, mlp.act)
    ):
        shape = x.shape
        h = fused_linear_gelu_tanh(
            x.reshape(-1, shape[-1]), mlp.fc_in.weight, mlp.fc_in.bias
        ).reshape(*shape[:-1], -1)
        out, _ = mlp.fc_out(h)
        return out
    return mlp(x)


class _Hunyuan3DDiTGraphEntry(Struct):
    x_in: torch.Tensor
    t_in: torch.Tensor
    cond_in: torch.Tensor
    guidance_in: torch.Tensor | None
    out: torch.Tensor | None = None
    graph: torch.cuda.CUDAGraph | None = None
    warmed: bool = False


class _FluxDoubleStreamBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float,
        qkv_bias: bool = False,
        supported_attention_backends: set[AttentionBackendEnum] | None = None,
    ):
        super().__init__()
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        tp_size = get_tp_world_size()
        self.num_heads = num_heads
        self.local_num_heads = divide(num_heads, tp_size)
        self.hidden_size = hidden_size
        self.head_dim = hidden_size // num_heads
        self.img_mod = _FluxModulation(hidden_size, double=True)
        self.img_norm1 = LayerNormScaleShift(
            hidden_size, elementwise_affine=False, eps=1e-6
        )
        self.img_attn = _FluxSelfAttention(
            dim=hidden_size,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            supported_attention_backends=supported_attention_backends,
        )

        self.img_norm2 = ScaleResidualLayerNormScaleShift(
            hidden_size, elementwise_affine=False, eps=1e-6
        )
        self.img_mlp = MLP(hidden_size, mlp_hidden_dim, act_type="gelu_pytorch_tanh")

        self.txt_mod = _FluxModulation(hidden_size, double=True)
        self.txt_norm1 = LayerNormScaleShift(
            hidden_size, elementwise_affine=False, eps=1e-6
        )
        self.txt_attn = _FluxSelfAttention(
            dim=hidden_size,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            supported_attention_backends=supported_attention_backends,
        )

        self.txt_norm2 = ScaleResidualLayerNormScaleShift(
            hidden_size, elementwise_affine=False, eps=1e-6
        )
        self.txt_mlp = MLP(hidden_size, mlp_hidden_dim, act_type="gelu_pytorch_tanh")

        if supported_attention_backends is None:
            supported_attention_backends = {
                AttentionBackendEnum.FA,
                AttentionBackendEnum.TORCH_SDPA,
                AttentionBackendEnum.AMX_ATTN,
            }
        self.local_attn_joint = LocalAttention(
            num_heads=self.local_num_heads,
            head_size=self.head_dim,
            causal=False,
            supported_attention_backends=supported_attention_backends,
        )

    def forward(
        self, img: torch.Tensor, txt: torch.Tensor, vec: torch.Tensor, pe: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        img_mod1, img_mod2 = self.img_mod(vec)
        txt_mod1, txt_mod2 = self.txt_mod(vec)

        img_modulated = self.img_norm1(img, shift=img_mod1.shift, scale=img_mod1.scale)

        img_qkv, _ = self.img_attn.qkv(img_modulated)
        img_q, img_k, img_v = self.img_attn.norm(img_qkv)

        txt_modulated = self.txt_norm1(txt, shift=txt_mod1.shift, scale=txt_mod1.scale)
        txt_L = txt_modulated.shape[1]
        txt_qkv, _ = self.txt_attn.qkv(txt_modulated)
        txt_q, txt_k, txt_v = self.txt_attn.norm(txt_qkv)

        q = torch.cat((txt_q, img_q), dim=1)
        k = torch.cat((txt_k, img_k), dim=1)
        v = torch.cat((txt_v, img_v), dim=1)

        attn = _run_flux_attn(self.local_attn_joint, q, k, v)
        attn = attn.flatten(2)

        txt_attn, img_attn = attn[:, :txt_L], attn[:, txt_L:]

        img_proj, _ = self.img_attn.proj(img_attn)
        img_modulated, img = self.img_norm2(
            residual=img,
            x=img_proj,
            gate=img_mod1.gate,
            shift=img_mod2.shift,
            scale=img_mod2.scale,
        )
        img_mlp_out = _run_flux_mlp(self.img_mlp, img_modulated)
        img = _fused_add_gate(img, img_mlp_out, img_mod2.gate)

        txt_proj, _ = self.txt_attn.proj(txt_attn)
        txt_modulated, txt = self.txt_norm2(
            residual=txt,
            x=txt_proj,
            gate=txt_mod1.gate,
            shift=txt_mod2.shift,
            scale=txt_mod2.scale,
        )
        txt_mlp_out = _run_flux_mlp(self.txt_mlp, txt_modulated)
        txt = _fused_add_gate(txt, txt_mlp_out, txt_mod2.gate)
        return img, txt


class _FluxSingleStreamBlock(nn.Module):
    """
    A DiT block with parallel linear layers as described in
    https://arxiv.org/abs/2302.05442 and adapted modulation interface.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qk_scale: Optional[float] = None,
        supported_attention_backends: set[AttentionBackendEnum] | None = None,
    ):
        super().__init__()

        tp_size = get_tp_world_size()
        self.hidden_dim = hidden_size
        self.num_heads = num_heads
        self.local_num_heads = divide(num_heads, tp_size)
        self.head_dim = hidden_size // num_heads
        self.tp_size = tp_size

        self.mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.linear1 = MergedColumnParallelLinear(
            hidden_size,
            [hidden_size, hidden_size, hidden_size, self.mlp_hidden_dim],
            bias=True,
            gather_output=False,
        )
        self.linear2 = RowParallelLinear(
            hidden_size + self.mlp_hidden_dim,
            hidden_size,
            input_sizes=[hidden_size, self.mlp_hidden_dim],
            bias=True,
            input_is_parallel=True,
        )

        self.norm = _FluxQKNorm(self.head_dim)

        self.hidden_size = hidden_size
        self.pre_norm = LayerNormScaleShift(
            hidden_size, elementwise_affine=False, eps=1e-6
        )

        self.mlp_act = _FluxGELU(approximate="tanh")
        self.modulation = _FluxModulation(hidden_size, double=False)

        if supported_attention_backends is None:
            supported_attention_backends = {
                AttentionBackendEnum.FA,
                AttentionBackendEnum.TORCH_SDPA,
                AttentionBackendEnum.AMX_ATTN,
            }
        self.local_attn = LocalAttention(
            num_heads=self.local_num_heads,
            head_size=self.head_dim,
            causal=False,
            supported_attention_backends=supported_attention_backends,
        )

    def forward(
        self, x: torch.Tensor, vec: torch.Tensor, pe: torch.Tensor
    ) -> torch.Tensor:
        mod, _ = self.modulation(vec)

        x_mod = self.pre_norm(x, shift=mod.shift, scale=mod.scale)
        linear1_out, _ = self.linear1(x_mod)
        local_qkv_dim = 3 * self.head_dim * self.local_num_heads
        local_mlp_dim = self.mlp_hidden_dim // self.tp_size
        qkv, mlp = torch.split(linear1_out, [local_qkv_dim, local_mlp_dim], dim=-1)

        q, k, v = self.norm(qkv)

        attn = _run_flux_attn(self.local_attn, q, k, v)
        attn = attn.flatten(2)

        if (
            is_hunyuan3d_sm100_fast_path_enabled()
            and attn.is_cuda
            and attn.stride(-1) == 1
            and mlp.stride(-1) == 1
            and attn.dtype in (torch.float16, torch.bfloat16)
        ):
            fused_in = hunyuan3d_gelu_tanh_cat(attn, mlp)
        else:
            fused_in = torch.cat((attn, self.mlp_act(mlp)), 2)
        output, _ = self.linear2(fused_in)
        return _fused_add_gate(x, output, mod.gate)


class _FluxLastLayer(nn.Module):
    def __init__(self, hidden_size: int, patch_size: int, out_channels: int):
        super().__init__()
        self.norm_final = LayerNormScaleShift(
            hidden_size, elementwise_affine=False, eps=1e-6
        )
        self.linear = nn.Linear(
            hidden_size, patch_size * patch_size * out_channels, bias=True
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x: torch.Tensor, vec: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(vec).chunk(2, dim=1)
        x = self.norm_final(x, shift=shift[:, None, :], scale=scale[:, None, :])
        x = self.linear(x)
        return x


class Hunyuan3D2DiT(CachableDiT, LayerwiseOffloadableModuleMixin):
    """Hunyuan3D DiT model (Flux-style architecture for Hunyuan3D-2.0)."""

    _aliases = ["hy3dgen.shapegen.models.Hunyuan3DDiT"]

    param_names_mapping = Hunyuan3DDiTConfig().param_names_mapping

    @classmethod
    def build_config_from_params(cls, params: dict) -> Hunyuan3DDiTConfig:
        """Build a DiTConfig from YAML-style parameter dict."""
        field_mapping = {
            "num_heads": "num_attention_heads",
            "depth": "num_layers",
            "depth_single_blocks": "num_single_layers",
        }
        arch_kwargs = {}
        for k, v in params.items():
            if k in ("ckpt_path", "supported_attention_backends"):
                continue
            mapped = field_mapping.get(k, k)
            if k == "axes_dim" and isinstance(v, list):
                v = tuple(v)
            arch_kwargs[mapped] = v
        return Hunyuan3DDiTConfig(arch_config=Hunyuan3DDiTArchConfig(**arch_kwargs))

    def __init__(
        self,
        config: Hunyuan3DDiTConfig,
        hf_config: dict | None = None,
        **kwargs,
    ):
        super().__init__(config=config, hf_config=hf_config or {}, **kwargs)
        arch = self.config

        in_channels = arch.in_channels
        context_in_dim = arch.context_in_dim
        hidden_size = arch.hidden_size
        mlp_ratio = arch.mlp_ratio
        num_heads = arch.num_attention_heads
        depth = arch.num_layers
        depth_single_blocks = arch.num_single_layers
        axes_dim = list(arch.axes_dim)
        theta = arch.theta
        qkv_bias = arch.qkv_bias
        time_factor = arch.time_factor
        guidance_embed = arch.guidance_embed
        supported_attention_backends = self._supported_attention_backends

        self.in_channels = in_channels
        self.context_in_dim = context_in_dim
        self.hidden_size = hidden_size
        self.mlp_ratio = mlp_ratio
        self.num_heads = num_heads
        self.num_attention_heads = num_heads
        self.depth = depth
        self.depth_single_blocks = depth_single_blocks
        self.axes_dim = axes_dim
        self.theta = theta
        self.qkv_bias = qkv_bias
        self.time_factor = time_factor
        self.out_channels = self.in_channels
        self.num_channels_latents = self.in_channels
        self.guidance_embed = guidance_embed

        if hidden_size % num_heads != 0:
            raise ValueError(
                f"Hidden size {hidden_size} must be divisible by num_heads {num_heads}"
            )
        pe_dim = hidden_size // num_heads
        if sum(axes_dim) != pe_dim:
            raise ValueError(f"Got {axes_dim} but expected positional dim {pe_dim}")
        self.latent_in = nn.Linear(self.in_channels, self.hidden_size, bias=True)
        self.time_in = _FluxMLPEmbedder(in_dim=256, hidden_dim=self.hidden_size)
        self.cond_in = nn.Linear(context_in_dim, self.hidden_size)
        self.guidance_in = (
            _FluxMLPEmbedder(in_dim=256, hidden_dim=self.hidden_size)
            if guidance_embed
            else nn.Identity()
        )

        self.double_blocks = nn.ModuleList(
            [
                _FluxDoubleStreamBlock(
                    self.hidden_size,
                    self.num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    supported_attention_backends=supported_attention_backends,
                )
                for _ in range(depth)
            ]
        )

        self.single_blocks = nn.ModuleList(
            [
                _FluxSingleStreamBlock(
                    self.hidden_size,
                    self.num_heads,
                    mlp_ratio=mlp_ratio,
                    supported_attention_backends=supported_attention_backends,
                )
                for _ in range(depth_single_blocks)
            ]
        )

        self.final_layer = _FluxLastLayer(self.hidden_size, 1, self.out_channels)

        # LayerwiseOffloadableModuleMixin
        self.layer_names = ["double_blocks", "single_blocks"]
        self._monolithic_graphs: dict[tuple, _Hunyuan3DDiTGraphEntry] = {}
        self._monolithic_graph_pool: Any = None
        self._monolithic_graph_failed = False

    def release_cuda_graphs(self, reason: str = "weights released") -> None:
        self._monolithic_graphs.clear()
        self._monolithic_graph_pool = None

    def release_workspaces(self) -> None:
        self.release_cuda_graphs("workspaces released")

    def _forward_eager(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        guidance: torch.Tensor | None,
    ) -> torch.Tensor:
        latent = self.latent_in(x)

        t_emb = _flux_timestep_embedding(t, 256, self.time_factor).to(
            dtype=latent.dtype
        )

        vec = self.time_in(t_emb)

        if self.guidance_embed:
            if guidance is None:
                raise ValueError(
                    "Didn't get guidance strength for guidance distilled model."
                )
            vec = vec + self.guidance_in(
                _flux_timestep_embedding(guidance, 256, self.time_factor)
            )

        cond = self.cond_in(cond)

        pe = None

        # Double blocks
        for block in self.double_blocks:
            latent, cond = block(img=latent, txt=cond, vec=vec, pe=pe)
        latent = torch.cat((cond, latent), 1)

        # Single blocks
        for block in self.single_blocks:
            latent = block(latent, vec=vec, pe=pe)

        latent = latent[:, cond.shape[1] :, ...]
        latent = self.final_layer(latent, vec)
        return latent

    def _try_monolithic_graph(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: torch.Tensor,
        guidance: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if (
            not is_hunyuan3d_sm100_fast_path_enabled()
            or self._monolithic_graph_failed
            or not is_sm100_or_sm103_device(x.device)
            or get_tp_world_size() != 1
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or is_device_stream_capturing(x.device)
        ):
            return None
        key = (
            x.device,
            tuple(x.shape),
            x.dtype,
            tuple(t.shape),
            t.dtype,
            tuple(cond.shape),
            cond.dtype,
            None if guidance is None else (tuple(guidance.shape), guidance.dtype),
        )
        entry = self._monolithic_graphs.get(key)
        if entry is None:
            if _has_forward_hooks(*self.modules()):
                return None
            # Keep one shape per model so varying inputs do not retain graph pools.
            if self._monolithic_graphs:
                self.release_cuda_graphs("input shape or device changed")
            with torch.inference_mode(False), torch.no_grad():
                entry = _Hunyuan3DDiTGraphEntry(
                    x_in=torch.empty(x.shape, device=x.device, dtype=x.dtype),
                    t_in=torch.empty(t.shape, device=t.device, dtype=t.dtype),
                    cond_in=torch.empty(
                        cond.shape, device=cond.device, dtype=cond.dtype
                    ),
                    guidance_in=(
                        None
                        if guidance is None
                        else torch.empty(
                            guidance.shape,
                            device=guidance.device,
                            dtype=guidance.dtype,
                        )
                    ),
                )
            self._monolithic_graphs[key] = entry

        entry.x_in.copy_(x)
        entry.t_in.copy_(t)
        entry.cond_in.copy_(cond)
        if entry.guidance_in is not None and guidance is not None:
            entry.guidance_in.copy_(guidance)

        try:
            if not entry.warmed:
                out = self._forward_eager(
                    entry.x_in, entry.t_in, entry.cond_in, entry.guidance_in
                )
                entry.warmed = True
                return out
            if entry.graph is None:
                torch.cuda.current_stream(x.device).synchronize()
                if self._monolithic_graph_pool is None:
                    self._monolithic_graph_pool = torch.cuda.graph_pool_handle()
                graph = torch.cuda.CUDAGraph()
                with (
                    torch.inference_mode(False),
                    torch.no_grad(),
                    torch.cuda.graph(
                        graph,
                        pool=self._monolithic_graph_pool,
                        capture_error_mode="thread_local",
                    ),
                ):
                    entry.out = self._forward_eager(
                        entry.x_in, entry.t_in, entry.cond_in, entry.guidance_in
                    )
                entry.graph = graph
            entry.graph.replay()
            return entry.out
        except RuntimeError as exc:
            self._monolithic_graph_failed = True
            self.release_cuda_graphs("capture failed")
            logger.warning("Disabling Hunyuan3D DiT monolithic CUDA graph: %s", exc)
            return None

    def forward(
        self,
        x,
        t,
        contexts,
        **kwargs,
    ) -> torch.Tensor:
        """Forward pass for denoising."""

        cond = contexts["main"]
        guidance = kwargs.get("guidance", None) if self.guidance_embed else None
        graph_out = self._try_monolithic_graph(x, t, cond, guidance)
        if graph_out is not None:
            return graph_out
        return self._forward_eager(x, t, cond, guidance)


EntryClass = Hunyuan3D2DiT
