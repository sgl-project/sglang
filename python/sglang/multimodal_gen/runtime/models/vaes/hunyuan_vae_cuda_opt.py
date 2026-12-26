# SPDX-License-Identifier: Apache-2.0
"""Quality-gated channels_last_3d (NDHWC) CUDA fast path for AutoencoderKLHunyuanVideo.

Installed once at VAE load via ``CudaPlatformBase.optimize_vae`` and dispatched
on ``AutoencoderKLHunyuanVideo``'s decode-scoped :class:`VaeFastPathGate`:

- ``quality="lossless"`` (default) and ``"high"`` execute the decoder end-to-end
  in ``channels_last_3d`` (NDHWC) with fused Triton kernels:
  1. Fused NDHWC two-pass FP32-stats GroupNorm + SiLU + causal replicate pad
     ``(1, 1, 1, 1, 2, 0)``, with optional fused ``conv_bias`` and boundary
     ``conv_bias [+ residual (+ res_bias)] + Pass-1 GN stats`` fusion.
  2. Fused NDHWC native-dtype causal nearest-3D upsample + replicate pad
     (eliminating FP32 interpolate upcasts, ``.contiguous()`` copies, ``cat``,
     and separate 3D replicate padding).
  3. On Hopper/Blackwell (SM90+), single-head ``head_dim > 256`` causal frame
     attention in ``HunyuanVideoMidBlock3D`` uses cuBLAS ``bmm`` + cached frame
     mask + FP32 softmax instead of PyTorch SDPA's SM80 ``cutlassF`` fallback
     (~8x faster on B200 for ``head_dim=512``).
- ``quality="exact"`` flips ``Conv3d`` weights back to ``contiguous_format`` and
  delegates to the unmodified NCHW ``HunyuanVideoDecoder3D.forward``, preserving
  bit-identical output.
"""

from __future__ import annotations

import math
from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.kernels.arch import current_arch
from sglang.multimodal_gen.runtime.layers.parallel_conv import (
    spatial_parallel_decode_disabled,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    register_vae_fast_path_gate,
)
from sglang.multimodal_gen.runtime.models.vaes.hunyuanvae import (
    AutoencoderKLHunyuanVideo,
    HunyuanVAEAttention,
    HunyuanVideoCausalConv3d,
    HunyuanVideoDecoder3D,
    HunyuanVideoMidBlock3D,
    HunyuanVideoResnetBlockCausal3D,
    HunyuanVideoUpBlock3D,
    HunyuanVideoUpsampleCausal3D,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

try:
    from sglang.kernels.ops.diffusion.layout.hunyuan_vae_ndhwc_triton import (
        can_use_causal_nearest_upsample3d_pad_ndhwc,
        can_use_causal_replicate_pad3d_ndhwc,
        can_use_conv_bias_epilogue_gn_stats_5d,
        can_use_group_norm_silu_causal_replicate_pad3d_ndhwc,
        causal_nearest_upsample3d_pad_ndhwc,
        causal_replicate_pad3d_ndhwc,
        conv_bias_epilogue_gn_stats_5d,
        group_norm_silu_causal_replicate_pad3d_ndhwc,
    )
    from sglang.kernels.ops.diffusion.modulate.conv_bias_epilogue_triton import (
        can_use_conv_bias_epilogue,
        conv_bias_epilogue,
    )
    from sglang.kernels.ops.diffusion.norm.group_norm_silu_twopass_triton import (
        can_use_group_norm_silu_rows,
        group_norm_silu_rows,
    )

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
_MAX_BMM_SEQ_LEN = 8192
_CAUSAL_FRAME_MASK_CACHE: dict[tuple[int, int, torch.device], torch.Tensor] = {}


def _get_causal_frame_mask(
    num_frames: int, tokens_per_frame: int, device: torch.device
) -> torch.Tensor:
    key = (num_frames, tokens_per_frame, device)
    mask = _CAUSAL_FRAME_MASK_CACHE.get(key)
    if mask is None:
        idx = torch.arange(num_frames, device=device).repeat_interleave(
            tokens_per_frame
        )
        mask = (idx[None, :] > idx[:, None]).unsqueeze(0)
        if len(_CAUSAL_FRAME_MASK_CACHE) >= 32:
            _CAUSAL_FRAME_MASK_CACHE.clear()
        _CAUSAL_FRAME_MASK_CACHE[key] = mask
    return mask


def _has_hooks(module: nn.Module) -> bool:
    return bool(module._forward_hooks or module._forward_pre_hooks)


def _plain_conv3d(conv: nn.Module, *, kernel_size: tuple[int, int, int]) -> bool:
    return (
        type(conv) is nn.Conv3d
        and conv.kernel_size == kernel_size
        and conv.stride == (1, 1, 1)
        and conv.padding == (0, 0, 0)
        and conv.dilation == (1, 1, 1)
        and conv.groups == 1
        and conv.bias is not None
        and "forward" not in vars(conv)
        and not _has_hooks(conv)
    )


def _plain_causal_conv3d(
    mod: nn.Module, *, kernel_size: tuple[int, int, int] = (3, 3, 3)
) -> bool:
    expected_pad = (
        (0, 0, 0, 0, 0, 0) if kernel_size == (1, 1, 1) else (1, 1, 1, 1, 2, 0)
    )
    return (
        type(mod) is HunyuanVideoCausalConv3d
        and not mod.spatial_parallel
        and mod.pad_mode == "replicate"
        and mod.time_causal_padding == expected_pad
        and _plain_conv3d(mod.conv, kernel_size=kernel_size)
        and "forward" not in vars(mod)
        and not _has_hooks(mod)
    )


def _plain_group_norm(norm: nn.Module) -> bool:
    return (
        type(norm) is nn.GroupNorm
        and norm.affine
        and norm.weight is not None
        and norm.bias is not None
        and 1 < norm.num_channels <= 2048
        and norm.num_channels % norm.num_groups == 0
        and not _has_hooks(norm)
    )


def _plain_resnet(res: nn.Module) -> bool:
    if not (
        type(res) is HunyuanVideoResnetBlockCausal3D
        and not res.spatial_parallel
        and isinstance(res.nonlinearity, nn.SiLU)
        and not res.nonlinearity.inplace
        and _plain_group_norm(res.norm1)
        and _plain_group_norm(res.norm2)
        and _plain_causal_conv3d(res.conv1, kernel_size=(3, 3, 3))
        and _plain_causal_conv3d(res.conv2, kernel_size=(3, 3, 3))
        and "forward" not in vars(res)
        and not _has_hooks(res)
    ):
        return False
    if res.conv_shortcut is not None and not _plain_causal_conv3d(
        res.conv_shortcut, kernel_size=(1, 1, 1)
    ):
        return False
    return True


def _plain_attention(attn: nn.Module) -> bool:
    return (
        type(attn) is HunyuanVAEAttention
        and _plain_group_norm(attn.group_norm)
        and "forward" not in vars(attn)
        and not _has_hooks(attn)
    )


def _decoder_compatible(decoder: nn.Module) -> bool:
    if not (
        type(decoder) is HunyuanVideoDecoder3D
        and "forward" not in vars(decoder)
        and not _has_hooks(decoder)
        and _plain_causal_conv3d(decoder.conv_in, kernel_size=(3, 3, 3))
        and _plain_group_norm(decoder.conv_norm_out)
        and isinstance(decoder.conv_act, nn.SiLU)
        and not decoder.conv_act.inplace
        and _plain_causal_conv3d(decoder.conv_out, kernel_size=(3, 3, 3))
        and type(decoder.mid_block) is HunyuanVideoMidBlock3D
        and not _has_hooks(decoder.mid_block)
    ):
        return False
    mb = decoder.mid_block
    if not all(_plain_resnet(r) for r in mb.resnets):
        return False
    for attn in mb.attentions:
        if attn is not None and not _plain_attention(attn):
            return False
    for ub in decoder.up_blocks:
        if type(ub) is not HunyuanVideoUpBlock3D or _has_hooks(ub):
            return False
        if not all(_plain_resnet(r) for r in ub.resnets):
            return False
        if ub.upsamplers is not None:
            for up in ub.upsamplers:
                if not (
                    type(up) is HunyuanVideoUpsampleCausal3D
                    and not _has_hooks(up)
                    and "forward" not in vars(up)
                    and len(up.upsample_factor) == 3
                    and all(
                        isinstance(f, int) and not isinstance(f, bool) and f >= 1
                        for f in up.upsample_factor
                    )
                    and _plain_causal_conv3d(up.conv, kernel_size=(3, 3, 3))
                ):
                    return False
    return True


def _decoder_runtime_compatible(decoder: nn.Module) -> bool:
    for m in decoder.modules():
        if m is not decoder and _has_hooks(m):
            return False
        if isinstance(m, nn.Conv3d):
            w = m.weight
            if w is None or w.ndim != 5 or not w.is_cuda:
                return False
    return True


def _set_conv3d_memory_format(module: nn.Module, channels_last_3d: bool) -> None:
    fmt = torch.channels_last_3d if channels_last_3d else torch.contiguous_format
    for m in module.modules():
        if isinstance(m, nn.Conv3d) and m.weight is not None and m.weight.ndim == 5:
            m.weight.data = m.weight.data.to(memory_format=fmt)


def _apply_conv_bias(
    out: torch.Tensor, bias: torch.Tensor, residual: torch.Tensor | None = None
) -> torch.Tensor:
    if can_use_conv_bias_epilogue(out, bias, residual):
        return conv_bias_epilogue(out, bias, residual, inplace=True)
    out.add_(bias.to(out.dtype).view(1, -1, 1, 1, 1))
    return out if residual is None else (out + residual)


def _run_resnet_ndhwc(
    res: HunyuanVideoResnetBlockCausal3D,
    inp: torch.Tensor,
    in_stats: tuple[torch.Tensor, torch.Tensor, int] | None,
    *,
    emit_next_stats: bool,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, int] | None]:
    h = group_norm_silu_causal_replicate_pad3d_ndhwc(
        inp,
        res.norm1.weight,
        res.norm1.bias,
        res.norm1.num_groups,
        res.norm1.eps,
        precomputed_stats=in_stats,
    )
    c1 = res.conv1.conv
    h = c1._conv_forward(h, c1.weight, None)
    h = group_norm_silu_causal_replicate_pad3d_ndhwc(
        h,
        res.norm2.weight,
        res.norm2.bias,
        res.norm2.num_groups,
        res.norm2.eps,
        conv_bias=c1.bias,
    )
    c2 = res.conv2.conv
    h = c2._conv_forward(h, c2.weight, None)
    if res.conv_shortcut is not None:
        sc = res.conv_shortcut.conv
        r = sc._conv_forward(inp, sc.weight, None)
        rb = sc.bias
    else:
        r = inp
        rb = None

    if emit_next_stats and can_use_conv_bias_epilogue_gn_stats_5d(h, c2.bias, r, rb):
        return conv_bias_epilogue_gn_stats_5d(h, c2.bias, r, res_bias=rb, inplace=True)
    if rb is not None:
        r = _apply_conv_bias(r, rb)
    return _apply_conv_bias(h, c2.bias, r), None


def _run_mid_attention_ndhwc(
    attn: HunyuanVAEAttention,
    x: torch.Tensor,
    in_stats: tuple[torch.Tensor, torch.Tensor, int] | None,
    *,
    use_bmm_wide_attn: bool,
) -> torch.Tensor:
    n, c, t, h, w = x.shape
    seq_len = t * h * w
    hs = x.permute(0, 2, 3, 4, 1).reshape(n, seq_len, c)
    residual = hs
    gn = attn.group_norm
    if can_use_group_norm_silu_rows(hs, gn.weight, gn.bias, gn.num_groups):
        hs = group_norm_silu_rows(
            hs,
            gn.weight,
            gn.bias,
            gn.num_groups,
            gn.eps,
            apply_silu=False,
            precomputed_stats=in_stats,
        )
    else:
        hs = gn(hs.transpose(1, 2)).transpose(1, 2)

    q = attn.to_q(hs)
    k = attn.to_k(hs)
    v = attn.to_v(hs)
    if (
        use_bmm_wide_attn
        and attn.heads == 1
        and attn.dim_head > 256
        and seq_len <= _MAX_BMM_SEQ_LEN
        and q.dtype in (torch.float16, torch.bfloat16)
    ):
        scores = torch.bmm(q, k.transpose(1, 2)) * (1.0 / math.sqrt(attn.dim_head))
        scores.masked_fill_(_get_causal_frame_mask(t, h * w, x.device), float("-inf"))
        probs = F.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        hs = torch.bmm(probs, v)
    else:
        q = q.view(n, seq_len, attn.heads, attn.dim_head).transpose(1, 2)
        k = k.view(n, seq_len, attn.heads, attn.dim_head).transpose(1, 2)
        v = v.view(n, seq_len, attn.heads, attn.dim_head).transpose(1, 2)
        tpf = h * w
        hs = (
            torch.cat(
                [
                    F.scaled_dot_product_attention(
                        q[:, :, start : start + tpf],
                        k[:, :, : start + tpf],
                        v[:, :, : start + tpf],
                    )
                    for start in range(0, seq_len, tpf)
                ],
                dim=2,
            )
            .transpose(1, 2)
            .reshape(n, seq_len, c)
            .to(q.dtype)
        )
    hs = attn.to_out(hs) + residual
    return hs.reshape(n, t, h, w, c).permute(0, 4, 1, 2, 3)


def _decoder_fast_forward(
    self: HunyuanVideoDecoder3D, hidden_states: torch.Tensor
) -> torch.Tensor:
    gate: VaeFastPathGate = self._sgl_gate
    want_fast = gate.enabled
    if not want_fast and self._sgl_channels_last_3d:
        _set_conv3d_memory_format(self, False)
        self._sgl_channels_last_3d = False

    if (
        not want_fast
        or self.training
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
        or not hidden_states.is_cuda
        or hidden_states.dim() != 5
        or (self.spatial_parallel and not spatial_parallel_decode_disabled())
        or nn.modules.module._global_forward_hooks
        or nn.modules.module._global_forward_pre_hooks
        or not _decoder_runtime_compatible(self)
    ):
        return HunyuanVideoDecoder3D.forward(self, hidden_states)

    autocast_on = torch.is_autocast_enabled("cuda")
    compute_dtype = (
        torch.get_autocast_dtype("cuda") if autocast_on else hidden_states.dtype
    )
    weight_dtype = self.conv_in.conv.weight.dtype
    if compute_dtype not in _SUPPORTED_DTYPES or compute_dtype != weight_dtype:
        return HunyuanVideoDecoder3D.forward(self, hidden_states)

    if not self._sgl_channels_last_3d:
        _set_conv3d_memory_format(self, True)
        self._sgl_channels_last_3d = True

    x = hidden_states.to(dtype=compute_dtype).contiguous(
        memory_format=torch.channels_last_3d
    )
    if not can_use_causal_replicate_pad3d_ndhwc(x):
        return HunyuanVideoDecoder3D.forward(self, hidden_states)

    with torch.amp.autocast("cuda", enabled=False):
        x = causal_replicate_pad3d_ndhwc(x)
        c_in = self.conv_in.conv
        x = c_in._conv_forward(x, c_in.weight, None)
        if can_use_conv_bias_epilogue_gn_stats_5d(x, c_in.bias):
            x, stats = conv_bias_epilogue_gn_stats_5d(x, c_in.bias, inplace=True)
        else:
            x = _apply_conv_bias(x, c_in.bias)
            stats = None

        mb = self.mid_block
        x, stats = _run_resnet_ndhwc(mb.resnets[0], x, stats, emit_next_stats=True)
        for attn, res in zip(mb.attentions, mb.resnets[1:], strict=True):
            if attn is not None:
                x = _run_mid_attention_ndhwc(
                    attn, x, stats, use_bmm_wide_attn=self._sgl_bmm_wide_attn
                )
                stats = None
            x, stats = _run_resnet_ndhwc(res, x, stats, emit_next_stats=True)

        for ub in self.up_blocks:
            has_up = ub.upsamplers is not None
            for ri, res in enumerate(ub.resnets):
                emit = not (ri == len(ub.resnets) - 1 and has_up)
                x, stats = _run_resnet_ndhwc(res, x, stats, emit_next_stats=emit)
            if has_up:
                for up in ub.upsamplers:
                    if can_use_causal_nearest_upsample3d_pad_ndhwc(
                        x, up.upsample_factor
                    ):
                        x = causal_nearest_upsample3d_pad_ndhwc(x, up.upsample_factor)
                    else:
                        x = up.conv(x)
                        stats = None
                        continue
                    uc = up.conv.conv
                    x = uc._conv_forward(x, uc.weight, None)
                    if can_use_conv_bias_epilogue_gn_stats_5d(x, uc.bias):
                        x, stats = conv_bias_epilogue_gn_stats_5d(
                            x, uc.bias, inplace=True
                        )
                    else:
                        x = _apply_conv_bias(x, uc.bias)
                        stats = None

        if can_use_group_norm_silu_causal_replicate_pad3d_ndhwc(
            x,
            self.conv_norm_out.weight,
            self.conv_norm_out.bias,
            self.conv_norm_out.num_groups,
        ):
            x = group_norm_silu_causal_replicate_pad3d_ndhwc(
                x,
                self.conv_norm_out.weight,
                self.conv_norm_out.bias,
                self.conv_norm_out.num_groups,
                self.conv_norm_out.eps,
                precomputed_stats=stats,
            )
            co = self.conv_out.conv
            x = co._conv_forward(x, co.weight, None)
            x = _apply_conv_bias(x, co.bias)
        else:
            x = self.conv_out(self.conv_act(self.conv_norm_out(x)))

    return x


def maybe_optimize_hunyuan_vae(vae: nn.Module) -> nn.Module:
    """Install the quality-gated NDHWC Triton decoder fast path on AutoencoderKLHunyuanVideo."""
    if not isinstance(vae, AutoencoderKLHunyuanVideo):
        return vae
    decoder = getattr(vae, "decoder", None)
    if decoder is None or not _HAS_TRITON:
        return vae
    if getattr(vae, "_spatial_parallel_decode_enabled", False):
        logger.info(
            "HunyuanVideo VAE: spatial-parallel decode enabled; skipping NDHWC fast path."
        )
        return vae
    if not _decoder_compatible(decoder):
        return vae

    gate = getattr(decoder, "decode_fast_path_gate", None)
    if gate is None:
        gate = VaeFastPathGate()
        register_vae_fast_path_gate(vae, gate)
        decoder.decode_fast_path_gate = gate

    decoder._sgl_gate = gate
    decoder._sgl_channels_last_3d = False
    decoder._sgl_bmm_wide_attn = current_arch().is_sm_at_least(9)
    decoder.forward = MethodType(_decoder_fast_forward, decoder)
    logger.info(
        "HunyuanVideo VAE: installed quality-gated NDHWC Triton decoder fast path "
        "(bmm_wide_attn=%s).",
        decoder._sgl_bmm_wide_attn,
    )
    return vae
