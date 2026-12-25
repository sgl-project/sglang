# SPDX-License-Identifier: Apache-2.0
"""Patch, caption, time and position embeddings, normalization and temporal FFN."""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers.models.embeddings import get_1d_rotary_pos_embed

from sglang.kernels.arch import current_arch
from sglang.kernels.ops import diffusion as diffusion_ops
from sglang.kernels.ops.diffusion import BitExactFusionGate
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# GLUMBConvTemp -- upstream basic_modules.GLUMBConvTemp.
#
# Stored sub-modules (all referenced by their checkpoint key prefix):
#   * inverted_conv.conv      Conv2d(in, hidden*2, 1)
#   * depth_conv.conv         Conv2d(hidden*2, hidden*2, 3, groups=hidden*2)
#   * point_conv.conv         Conv2d(hidden, out, 1, bias=False)
#   * t_conv                  Conv2d(out, out, kernel=(t_k, 1), padding=(t_pad, 0), bias=False)
#
# Upstream wraps each Conv2d in a ``ConvLayer`` that owns the conv as
# ``.conv``; that's why the key has the extra ``.conv`` segment.

_SANA_WM_CONV_POST = BitExactFusionGate(
    "SANA-WM conv post-processing", per_signature=True
)

_SANA_WM_RMS_WEIGHT = BitExactFusionGate(
    "SANA-WM FP32 RMSNorm weight", per_signature=True
)

_INT32_SAFE_CONV_ELEMENTS = 1 << 30

_SANA_WM_SPATIAL_GLU = BitExactFusionGate(
    "SANA-WM NCHW depthwise GLU", per_signature=True
)


class _RMSNorm(nn.Module):
    """RMSNorm with signature ``RMSNorm(dim, scale_factor=1.0, eps=1e-6)``.

    Parameter name: ``weight`` (shape ``(dim,)``).
    """

    def __init__(
        self,
        dim: int,
        scale_factor: float = 1.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim) * scale_factor)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Upstream Sana RMSNorm does both normalization and weight multiply in
        # fp32 before casting back to the input dtype.
        x32 = x.float()
        rstd = x32.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()

        def reference():
            return (x32 * rstd * self.weight.float()).to(x.dtype)

        if (
            x.dtype == torch.bfloat16
            and x.is_cuda
            and torch.version.hip is None
            and x.ndim == 3
            and x.shape[-1] == 2240
            and x.numel() > 0
            and x32.is_contiguous()
            and self.weight.is_contiguous()
            and self.weight.dtype in (torch.bfloat16, torch.float32)
            and self.weight.device == x.device
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        ):
            return _SANA_WM_RMS_WEIGHT.run(
                lambda: diffusion_ops.apply_rms_weight_bf16(x32, rstd, self.weight),
                reference,
                sig=(x.device, x.shape, x.stride(), self.weight.dtype, self.eps),
                logger=logger,
            )
        return reference()


class WanRotaryPosEmbed(nn.Module):
    """3D rotary position embeddings split across (t, h, w) head dims.

    Returns complex ``freqs`` of shape ``(1, 1, T*H*W, D/2)``.
    """

    def __init__(
        self,
        attention_head_dim: int,
        patch_size: Tuple[int, int, int],
        max_seq_len: int = 1024,
        theta: float = 10000.0,
    ) -> None:
        super().__init__()
        self.attention_head_dim = attention_head_dim
        self.patch_size = patch_size
        self.max_seq_len = max_seq_len
        self.theta = theta
        self._init_freqs_buffer()

    def _init_freqs_buffer(self) -> None:
        # This is a persistent=False buffer, so it is not in the checkpoint and
        # stays on meta after FSDP weight load; post_load_weights re-runs this
        # to rematerialize it.
        h_dim = w_dim = 2 * (self.attention_head_dim // 6)
        t_dim = self.attention_head_dim - h_dim - w_dim

        freqs = []
        for dim in [t_dim, h_dim, w_dim]:
            freq = get_1d_rotary_pos_embed(
                dim,
                self.max_seq_len,
                self.theta,
                use_real=False,
                repeat_interleave_real=False,
                freqs_dtype=torch.float64,
            )
            freqs.append(freq)
        self.register_buffer("_freqs", torch.cat(freqs, dim=1), persistent=False)

    def forward(
        self,
        fhw,
        device: torch.device,
        frame_index: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # `fhw[0]` is either an int frame count (dense; positions 0..T-1) or a
        # `(start, end)` tuple selecting GLOBAL frame positions for a streaming
        # chunk. `frame_index`, when given, supplies per-token global frame
        # positions directly and overrides `fhw[0]`, so chunk-by-chunk RoPE
        # stays at absolute positions.
        fspec, pph, ppw = fhw
        freqs = self._freqs.to(device)
        d = self.attention_head_dim
        t_size = d // 2 - 2 * (d // 6)
        h_size = d // 6
        w_size = d // 6
        ft, fh, fw = freqs.split_with_sizes([t_size, h_size, w_size], dim=1)

        if frame_index is not None:
            f_pos = frame_index.to(device=device, dtype=torch.long)
        elif isinstance(fspec, (tuple, list)):
            f_pos = torch.arange(
                int(fspec[0]), int(fspec[1]), device=device, dtype=torch.long
            )
        else:
            f_pos = torch.arange(int(fspec), device=device, dtype=torch.long)
        ppf = int(f_pos.shape[0])

        freqs_t = ft[f_pos].view(ppf, 1, 1, -1).expand(ppf, pph, ppw, -1)
        freqs_h = fh[:pph].view(1, pph, 1, -1).expand(ppf, pph, ppw, -1)
        freqs_w = fw[:ppw].view(1, 1, ppw, -1).expand(ppf, pph, ppw, -1)
        out = torch.cat([freqs_t, freqs_h, freqs_w], dim=-1)
        return out.reshape(1, 1, ppf * pph * ppw, -1)


class PatchEmbedMS3D(nn.Module):
    """3D patch embedder used by SANA-WM for ``x_embedder``,
    ``raymap_embedder``, and ``plucker_embedder``.

    Parameter names: ``proj.weight`` / ``proj.bias``.
    """

    def __init__(
        self,
        patch_size: Tuple[int, int, int],
        in_chans: int,
        embed_dim: int,
        kernel_size: Optional[Tuple[int, int, int]] = None,
        bias: bool = True,
    ) -> None:
        super().__init__()
        kernel_size = kernel_size or patch_size
        assert patch_size[0] == 1, "Temporal patch must be 1 for SANA-WM."
        self.patch_size = patch_size
        self.proj = nn.Conv3d(
            in_chans, embed_dim, kernel_size=kernel_size, stride=patch_size, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)  # (B, D, T, H, W)
        return x.flatten(2).transpose(1, 2)  # (B, T*H*W, D)


class _UpstreamMlp(nn.Module):
    """timm-style Mlp used by ``y_embedder.y_proj`` (fc1/fc2 with bias=True)."""

    def __init__(
        self, in_features: int, hidden_features: int, out_features: int
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features, bias=True)
        self.act = nn.GELU(approximate="tanh")
        self.fc2 = nn.Linear(hidden_features, out_features, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class CaptionEmbedder(nn.Module):
    """Upstream ``CaptionEmbedder``: projects text embeddings to hidden size, plus a learned null-caption table for CFG.

    Inference-only forward: ``y`` may be ``(B, 1, L, in_channels)`` or
    ``(B, L, in_channels)``; the null table is not applied (no inference-time
    dropout). Returns ``(B, 1, L, hidden_size)``.
    """

    def __init__(
        self, in_channels: int, hidden_size: int, token_num: int = 300
    ) -> None:
        super().__init__()
        self.y_proj = _UpstreamMlp(in_channels, hidden_size, hidden_size)
        # buffer in upstream -- registered with nn.Parameter wrapper but as buffer.
        self.register_buffer(
            "y_embedding",
            torch.randn(token_num, in_channels) / in_channels**0.5,
            persistent=True,
        )

    def forward(self, y: torch.Tensor) -> torch.Tensor:
        if y.dim() == 3:
            y = y.unsqueeze(1)
        return self.y_proj(y)


class T2IFinalLayer(nn.Module):
    """Output AdaLN + Linear, with the scale_shift_table living *inside* the
    module (upstream stores it as ``final_layer.scale_shift_table``).
    """

    def __init__(
        self, hidden_size: int, patch_size: Tuple[int, int, int], out_channels: int
    ) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(
            hidden_size, math.prod(patch_size) * out_channels, bias=True
        )
        self.scale_shift_table = nn.Parameter(
            torch.randn(2, hidden_size) / hidden_size**0.5
        )
        self.out_channels = out_channels

    def forward(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # t can be either (B, D) for scalar timesteps or (B, 1, T, D) for
        # SANA-WM's first-frame-conditioned flow_euler_ltx sampler.
        if t.dim() == 2:
            shift, scale = (self.scale_shift_table[None] + t[:, None]).chunk(2, dim=1)
            x = self.norm_final(x) * (1 + scale) + shift
        else:
            B, N, D = x.shape
            t = t.reshape(B, -1, D)
            num_frames = t.shape[1]
            tokens_per_frame = N // num_frames
            shift, scale = (
                self.scale_shift_table[None, None, :, :] + t[:, :, None, :]
            ).chunk(2, dim=2)
            x = self.norm_final(x).reshape(B, num_frames, tokens_per_frame, D)
            x = x * (1 + scale) + shift
            x = x.reshape(B, N, D)
        return self.linear(x)


def _sinusoidal_timestep_embedding(
    t: torch.Tensor, dim: int, max_period: float = 10000.0
) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(half, dtype=torch.float32, device=t.device)
        / half
    )
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class TimestepEmbedder(nn.Module):
    """Upstream ``TimestepEmbedder``.  Stored as ``mlp.0/2`` (Linear, SiLU,
    Linear) -- we mirror that exact layout."""

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256) -> None:
        super().__init__()
        self.frequency_embedding_size = frequency_embedding_size
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_freq = _sinusoidal_timestep_embedding(t, self.frequency_embedding_size)
        # first linear's weight dtype matches upstream
        return self.mlp(t_freq.to(self.mlp[0].weight.dtype))


class _ConvLayer(nn.Module):
    """Thin wrapper -- has a single ``conv`` member to match upstream
    ``inverted_conv.conv`` / ``depth_conv.conv`` / ``point_conv.conv`` keys.
    """

    def __init__(self, conv: nn.Module, act: Optional[nn.Module] = None) -> None:
        super().__init__()
        self.conv = conv
        self.act = act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.act is not None:
            x = self.act(x)
        return x


class GLUMBConvTemp(nn.Module):
    """Spatial GLU MBConv + additive temporal Conv2d (zero-init).

    Operates on ``(B, T*H*W, C)``; reshape to ``(B*T, C, H, W)`` for spatial
    convs, then ``(B, C, T, H*W)`` for ``t_conv`` (a 2D depth-wise temporal
    conv), residually added.
    """

    def __init__(
        self, in_features: int, hidden_features: int, t_kernel_size: int = 3
    ) -> None:
        super().__init__()
        self.inverted_conv = _ConvLayer(
            nn.Conv2d(in_features, hidden_features * 2, 1, 1, 0, bias=True),
            act=nn.SiLU(inplace=False),
        )
        self.depth_conv = _ConvLayer(
            nn.Conv2d(
                hidden_features * 2,
                hidden_features * 2,
                3,
                1,
                1,
                groups=hidden_features * 2,
                bias=True,
            ),
            act=None,
        )
        self.point_conv = _ConvLayer(
            nn.Conv2d(hidden_features, in_features, 1, 1, 0, bias=False),
            act=None,
        )
        self.glu_act = nn.SiLU(inplace=False)

        t_padding = t_kernel_size // 2
        self.t_conv = nn.Conv2d(
            in_features,
            in_features,
            kernel_size=(t_kernel_size, 1),
            stride=1,
            padding=(t_padding, 0),
            bias=False,
        )
        nn.init.zeros_(self.t_conv.weight)

    def _spatial_glu_reference(self, x: torch.Tensor) -> torch.Tensor:
        x = self.inverted_conv(x)
        x = self.depth_conv(x)
        a, g = x.chunk(2, dim=1)
        return a * self.glu_act(g)

    def _depthwise_glu(self, hidden: torch.Tensor, sig: tuple) -> torch.Tensor:
        """Preserve Conv2d hooks and overrides when bypassing its forward would change behavior."""
        layer = self.depth_conv

        def reference():
            return diffusion_ops.fused_bias_glu(layer(hidden), None)

        if (
            _SANA_WM_SPATIAL_GLU.disabled
            or not 2**24 <= hidden.numel() < 2**31
            or type(layer) is not _ConvLayer
            or type(layer.conv) is not nn.Conv2d
            or layer.act is not None
            or torch.version.hip is not None
            or not current_arch().is_sm_at_least(10)
        ):
            return reference()
        conv = layer.conv
        if (
            conv.groups != hidden.shape[1]
            or conv.kernel_size != (3, 3)
            or conv.stride != (1, 1)
            or conv.padding != (1, 1)
            or conv.dilation != (1, 1)
            or conv.padding_mode != "zeros"
            or conv.bias is None
            or conv.weight.shape != (hidden.shape[1], 1, 3, 3)
            or conv.bias.shape != (hidden.shape[1],)
            or not hidden.is_contiguous()
            or conv.bias.device != hidden.device
            or conv.weight.device != hidden.device
            or not (conv.weight.dtype == conv.bias.dtype == hidden.dtype)
            or not conv.bias.is_contiguous()
            or not conv.weight.is_contiguous()
            or "_conv_forward" in conv.__dict__
            or nn.modules.module._global_forward_hooks
            or nn.modules.module._global_forward_pre_hooks
            or any(
                m._forward_hooks
                or m._forward_pre_hooks
                or m._compiled_call_impl is not None
                or "forward" in m.__dict__
                for m in (layer, conv)
            )
        ):
            return reference()
        return _SANA_WM_SPATIAL_GLU.run(
            lambda: diffusion_ops.sana_wm_spatial_glu(hidden, conv.weight, conv.bias),
            reference,
            sig=(
                sig,
                hidden.shape,
                hidden.stride(),
                torch.are_deterministic_algorithms_enabled(),
            ),
            logger=logger,
        )

    def _spatial_glu(self, x: torch.Tensor) -> torch.Tensor:
        if (
            not _SANA_WM_CONV_POST.disabled
            and x.is_cuda
            and x.dtype is torch.bfloat16
            and x.is_contiguous()
            and x.numel() > 0
            and not torch.is_grad_enabled()
            and not torch.compiler.is_compiling()
        ):
            conv = self.inverted_conv.conv
            sig = (
                x.shape,
                x.stride(),
                x.device,
                x.dtype,
                conv.weight.shape,
                conv.weight.stride(),
                self.depth_conv.conv.weight.stride(),
                torch.backends.cudnn.enabled,
                torch.backends.cudnn.benchmark,
                torch.backends.cudnn.deterministic,
                torch.backends.cudnn.allow_tf32,
            )
            verified = _SANA_WM_CONV_POST.is_verified(sig)
            if verified or not torch.cuda.is_current_stream_capturing():
                try:
                    raw = F.conv2d(
                        x,
                        conv.weight,
                        None,
                        conv.stride,
                        conv.padding,
                        conv.dilation,
                        conv.groups,
                    )
                    hidden = diffusion_ops.fused_bias_silu(raw, conv.bias)
                    out = self._depthwise_glu(hidden, sig)
                except Exception as exc:
                    _SANA_WM_CONV_POST.on_exception(exc, logger=logger)
                else:
                    if verified:
                        return out
                    return _SANA_WM_CONV_POST.accept_or_fallback(
                        out,
                        self._spatial_glu_reference(x),
                        sig=sig,
                        logger=logger,
                    )
        return self._spatial_glu_reference(x)

    def _apply_spatial(self, x: torch.Tensor) -> torch.Tensor:
        return self.point_conv(self._spatial_glu(x))

    def _apply_spatial_autochunked(self, x: torch.Tensor) -> torch.Tensor:
        """Avoid oversized Conv2d calls on long videos while keeping short path fused."""
        BT, _, H, W = x.shape
        elements_per_bt = self.inverted_conv.conv.out_channels * H * W
        max_bt = max(1, _INT32_SAFE_CONV_ELEMENTS // elements_per_bt)
        if BT <= max_bt:
            return self._apply_spatial(x)
        return torch.cat(
            [
                self._apply_spatial(x[start : start + max_bt])
                for start in range(0, BT, max_bt)
            ],
            dim=0,
        )

    def forward(
        self,
        x: torch.Tensor,
        HW: Tuple[int, int, int],
        *,
        ffn_tail: Optional[torch.Tensor] = None,
        save_ffn_tail: bool = False,
    ):
        B, N, C = x.shape
        T, H, W = HW
        assert N == T * H * W, f"GLUMBConvTemp: N={N} != T*H*W={T * H * W}"

        # Spatial path is frame-local, so identical chunked or whole.
        x_sp = x.reshape(B * T, H, W, C).permute(0, 3, 1, 2).contiguous()
        x_sp = self._apply_spatial_autochunked(x_sp)  # (B*T, C, H, W)

        x_t = (
            x_sp.view(B, T, C, H * W).permute(0, 2, 1, 3).contiguous()
        )  # (B, C, T, S=H*W)

        if ffn_tail is None and not save_ffn_tail:
            # Dense (bidirectional / symmetric-padding) path.
            x_out = x_t + self.t_conv(x_t)
            return x_out.permute(0, 2, 3, 1).reshape(B, N, C)

        # Streaming causal path (cache slot 9): prepend the previous chunk's last
        # `pad` frames as real left context, then drop them from the output. The
        # right edge still sees the conv's own zero-pad, so a chunk matches the
        # whole-sequence pass for every frame whose right context lies in-chunk
        # (always true for the final chunk). Mirrors the reference GLUMBConvTemp.
        pad = self.t_conv.kernel_size[0] // 2
        conv_in = x_t
        padded_size = 0
        if ffn_tail is not None:
            prefix = ffn_tail.to(device=x_t.device, dtype=x_t.dtype)
            conv_in = torch.cat([prefix[:, :, -pad:], x_t], dim=2)
            padded_size = conv_in.shape[2] - x_t.shape[2]
        new_tail = (
            x_t[:, :, -pad:].detach().clone()
            if (save_ffn_tail and pad > 0)
            else ffn_tail
        )
        tconv_out = self.t_conv(conv_in)[:, :, padded_size:]
        x_out = x_t + tconv_out
        return x_out.permute(0, 2, 3, 1).reshape(B, N, C), new_tail
