# SPDX-License-Identifier: Apache-2.0
"""Ascend 950 (arch35 / dav-3510) TileLang fast path for MiniMax-H3 Video & Audio VAEs.

Installed via :meth:`NPUPlatformBase.optimize_vae` at VAE load time and strictly
gated to NPU architecture 35 (``is_npu_arch35()``) when
``sgl_kernel_npu.operators.diffusion.minimax_h3`` and TileLang-Ascend are
available (set ``SGL_NPU_DISABLE_TILELANG=1`` as a runtime kill-switch).

- **VideoVAE (``MiniMaxH3VideoVAE``)**:
  - Registers the decode-scoped :class:`VaeFastPathGate` and caps
    ``decoder_tile_batch`` to ``7`` (``7 * 32 = 224`` heads = 8 exact waves on
    28-AIC Ascend 950PR), while respecting ``decoder_tile_batch == 1``
    (``--performance-mode memory``).
  - Replaces ``ViT3DDecoder.forward_transformer_blocks`` when the fast-path gate
    is enabled (``quality="lossless"`` / ``"high"``; ``quality="exact"`` runs the
    unmodified decoder path bit-for-bit) and the VAE is not layerwise-offloaded,
    using TileLang fused residual+RMSNorm, fused QKV QK-Norm+RoPE->BSND, and
    native ``npu_fusion_attention(..., "BSND")``.
- **AudioVAE (``MiniMaxH3AudioVAE``)**:
  - Replaces BigVGAN ``UpSample1d(ratio=2, kernel_size=12)`` with an exact 6-tap
    polyphase FIR TileLang kernel, avoiding CANN's slow FP32 ``Conv3DTransposeV2``.
"""

from __future__ import annotations

import math
import types
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.cache.conditioning import conditioning_weights_epoch
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
    is_layerwise_offloaded_module,
)
from sglang.multimodal_gen.runtime.models.vaes.alias_free import UpSample1d
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    _VAE_FAST_PATH_GATES,
    VaeFastPathGate,
    register_vae_fast_path_gate,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.vae_vit import (
    ViT3DDecoder,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

_VIT_HIDDEN = 2048
_VIT_HEADS = 32
_VIT_HEAD_DIM = 64
_VIT_ROPE_DIM = 48
_UPSAMPLE_BT = 512
_DEFAULT_ARCH35_VAE_TILE_BATCH = 7


def _is_arch35_npu() -> bool:
    if not current_platform.is_npu():
        return False
    try:
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

        return bool(is_npu_arch35())
    except Exception:
        return False


def _load_minimax_h3_ops():
    """Return ``sgl_kernel_npu.operators.diffusion.minimax_h3`` or ``None``."""
    try:
        from sgl_kernel_npu.operators.diffusion import minimax_h3 as mh3_ops

        return mh3_ops
    except Exception:
        return None


def is_minimax_h3_vae_arch35_tilelang_enabled() -> bool:
    """Whether the Ascend 950 (arch35) TileLang MiniMax-H3 VAE path is active."""
    if not _is_arch35_npu():
        return False
    ops = _load_minimax_h3_ops()
    if ops is None:
        return False
    return bool(ops.is_minimax_h3_tilelang_available())


class MiniMaxH3VAEArch35Runtime:
    """Per-VAE Ascend 950 (arch35) TileLang scratchpads and lookup tables."""

    def __init__(self) -> None:
        self.device: torch.device | None = None
        self._vid_ws: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
        self.rope_shuf: torch.Tensor | None = None
        self.up_sh_a: torch.Tensor | None = None
        self.up_sh_b: torch.Tensor | None = None
        self.up_bt: int = _UPSAMPLE_BT
        self.patched_vit_blocks: int = 0
        self.patched_audio_upsamples: int = 0

    def ensure_video_device(self, device: torch.device) -> None:
        if self.device == device and self.rope_shuf is not None:
            return
        ops = _load_minimax_h3_ops()
        if ops is None:
            raise RuntimeError(
                "sgl_kernel_npu.operators.diffusion.minimax_h3 is unavailable"
            )
        self.device = device
        self._vid_ws.clear()
        self.rope_shuf = ops.build_vae_rope_shuf(device)

    def ensure_audio_device(self, device: torch.device) -> None:
        if self.device == device and self.up_sh_a is not None:
            return
        ops = _load_minimax_h3_ops()
        if ops is None:
            raise RuntimeError(
                "sgl_kernel_npu.operators.diffusion.minimax_h3 is unavailable"
            )
        self.device = device
        self.up_sh_a, self.up_sh_b = ops.build_shift_tables_6(device)

    def precompile_video(self) -> None:
        ops = _load_minimax_h3_ops()
        if ops is None:
            return
        ops.precompile_minimax_h3_video_vae_kernels(
            hidden_size=_VIT_HIDDEN, heads=_VIT_HEADS, head_dim=_VIT_HEAD_DIM
        )

    def precompile_audio(self) -> None:
        ops = _load_minimax_h3_ops()
        if ops is None:
            return
        ops.precompile_minimax_h3_audio_vae_kernels(bt=self.up_bt)

    def get_video_ws(self, B: int, S: int) -> dict[str, torch.Tensor]:
        assert self.device is not None
        key = (B, S)
        ws = self._vid_ws.get(key)
        if ws is None:
            self._vid_ws.clear()
            dev = self.device
            ws = {
                "normed": torch.empty(
                    B, S, _VIT_HIDDEN, device=dev, dtype=torch.float16
                ),
                "q": torch.empty(
                    B, S, _VIT_HEADS, _VIT_HEAD_DIM, device=dev, dtype=torch.float16
                ),
                "k": torch.empty(
                    B, S, _VIT_HEADS, _VIT_HEAD_DIM, device=dev, dtype=torch.float16
                ),
                "v": torch.empty(
                    B, S, _VIT_HEADS, _VIT_HEAD_DIM, device=dev, dtype=torch.float16
                ),
            }
            self._vid_ws[key] = ws
        return ws


def _linear_param_compatible(
    linear: Any,
    expected_out: int | None,
    expected_in: int | None,
    dtype: torch.dtype,
) -> bool:
    weight = getattr(linear, "weight", None)
    if (
        weight is None
        or weight.ndim != 2
        or weight.dtype != dtype
        or weight.device.type != "npu"
    ):
        return False
    if expected_out is not None and weight.shape[0] != expected_out:
        return False
    if expected_in is not None and weight.shape[1] != expected_in:
        return False
    bias = getattr(linear, "bias", None)
    if bias is not None and (
        bias.ndim != 1
        or bias.shape[0] != weight.shape[0]
        or bias.dtype != dtype
        or bias.device.type != "npu"
    ):
        return False
    return True


def _vit_blocks_compatible(blocks) -> bool:
    if len(blocks) == 0:
        return False
    for blk in blocks:
        if (
            is_layerwise_offloaded_module(blk)
            or not getattr(blk, "use_scale", False)
            or not isinstance(blk.norm1, nn.RMSNorm)
            or not isinstance(blk.norm2, nn.RMSNorm)
            or blk.norm1.weight is None
            or blk.norm2.weight is None
            or blk.norm1.weight.dtype != torch.float32
            or blk.norm2.weight.dtype != torch.float32
            or blk.norm1.weight.shape != (_VIT_HIDDEN,)
            or blk.norm2.weight.shape != (_VIT_HIDDEN,)
            or blk.norm1.weight.device.type != "npu"
            or blk.norm2.weight.device.type != "npu"
            or blk.scale1.dtype != torch.float32
            or blk.scale2.dtype != torch.float32
            or blk.scale1.shape != (_VIT_HIDDEN,)
            or blk.scale2.shape != (_VIT_HIDDEN,)
            or blk.scale1.device.type != "npu"
            or blk.scale2.device.type != "npu"
            or blk.attn.heads != _VIT_HEADS
            or blk.attn.dim_head != _VIT_HEAD_DIM
            or not isinstance(blk.attn.norm_q, nn.RMSNorm)
            or not isinstance(blk.attn.norm_k, nn.RMSNorm)
            or blk.attn.norm_q.weight is not None
            or blk.attn.norm_k.weight is not None
            or blk.attn.norm_q.eps != blk.attn.norm_k.eps
            or not _linear_param_compatible(
                blk.attn.to_qkv, _VIT_HIDDEN * 3, _VIT_HIDDEN, torch.float16
            )
            or not _linear_param_compatible(
                blk.attn.to_out, _VIT_HIDDEN, _VIT_HIDDEN, torch.float16
            )
            or not _linear_param_compatible(blk.ff.w1, None, _VIT_HIDDEN, torch.float16)
            or not _linear_param_compatible(blk.ff.w2, _VIT_HIDDEN, None, torch.float16)
        ):
            return False
    return True


def _rotary_compatible(rotary_pos_emb, seq_len: int) -> bool:
    if rotary_pos_emb is None or len(rotary_pos_emb) < 2:
        return False
    cos, sin = rotary_pos_emb[0], rotary_pos_emb[1]
    if not (torch.is_tensor(cos) and torch.is_tensor(sin)):
        return False
    for t in (cos, sin):
        if (
            t.ndim != 4
            or t.shape[1] != seq_len
            or t.shape[2] != 1
            or t.shape[3] != _VIT_ROPE_DIM
            or (t.shape[0] != 1 and t.stride(0) != 0)
        ):
            return False
    return True


def _install_video_vae_arch35(
    video_vae: nn.Module,
    *,
    tile_batch: int = _DEFAULT_ARCH35_VAE_TILE_BATCH,
    precompile: bool = False,
) -> MiniMaxH3VAEArch35Runtime:
    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import MiniMaxH3ImageVAE

    rt = getattr(video_vae, "_arch35_vae_rt", None)
    if rt is None:
        rt = MiniMaxH3VAEArch35Runtime()
        video_vae._arch35_vae_rt = rt

    if precompile:
        rt.precompile_video()

    # 1. Register VaeFastPathGate and apply L2-optimal arch35 tile batch cap
    #    (respecting decoder_tile_batch == 1 for --performance-mode memory).
    if not hasattr(video_vae, "_orig_arch35_tile_batch"):
        video_vae._orig_arch35_tile_batch = video_vae.decoder_tile_batch
        video_vae._orig_arch35_had_gate = video_vae in _VAE_FAST_PATH_GATES

    if (
        tile_batch > 0
        and not isinstance(video_vae, MiniMaxH3ImageVAE)
        and video_vae.decoder_tile_batch != 1
        and (
            video_vae.decoder_tile_batch == 0
            or video_vae.decoder_tile_batch > tile_batch
        )
    ):
        video_vae.decoder_tile_batch = tile_batch

    gate = video_vae._sgl_gate
    if gate is None:
        gate = VaeFastPathGate()
        video_vae._sgl_gate = gate
    register_vae_fast_path_gate(video_vae, gate)

    dec = video_vae.decoder
    if isinstance(dec, ViT3DDecoder):
        dec._sgl_gate = gate

    # 2. Patch ViT3DDecoder.forward_transformer_blocks (quality- & offload-gated)
    if type(dec) is ViT3DDecoder and not hasattr(dec, "_orig_arch35_forward_blocks"):
        dec._orig_arch35_forward_blocks = dec.forward_transformer_blocks
        attn_scale = 1.0 / math.sqrt(float(_VIT_HEAD_DIM))

        def fused_forward_transformer_blocks(self, hidden_states, rotary_pos_emb):
            blocks = self.transformer_blocks
            if (
                self._sgl_gate is None
                or not self._sgl_gate.enabled
                or not envs.MINIMAX_H3_VAE_DECODER_VIT_FP32_NORM
                or is_layerwise_offloaded_module(video_vae)
                or is_layerwise_offloaded_module(self)
                or self.training
                or torch.is_grad_enabled()
                or torch.compiler.is_compiling()
                or hidden_states.device.type != "npu"
                or hidden_states.ndim != 3
                or hidden_states.dtype != torch.float32
                or hidden_states.shape[0] == 0
                or hidden_states.shape[1] == 0
                or hidden_states.shape[2] != _VIT_HIDDEN
                or not _rotary_compatible(rotary_pos_emb, hidden_states.shape[1])
                or not _vit_blocks_compatible(blocks)
            ):
                return self._orig_arch35_forward_blocks(hidden_states, rotary_pos_emb)

            mh3_ops = _load_minimax_h3_ops()
            if mh3_ops is None:
                return self._orig_arch35_forward_blocks(hidden_states, rotary_pos_emb)

            import torch_npu

            rt.ensure_video_device(hidden_states.device)

            B, S_len, _ = hidden_states.shape
            M = B * S_len
            ws = rt.get_video_ws(B, S_len)
            cos64, sin64 = mh3_ops.build_vae_cos_sin_64(
                rotary_pos_emb[0], rotary_pos_emb[1]
            )

            res_2d = hidden_states.contiguous().view(M, _VIT_HIDDEN)
            normed_3d = ws["normed"]
            normed_2d = normed_3d.view(M, _VIT_HIDDEN)
            q_4d, k_4d, v_4d = ws["q"], ws["k"], ws["v"]
            q_3d = q_4d.view(M, _VIT_HEADS, _VIT_HEAD_DIM)
            k_3d = k_4d.view(M, _VIT_HEADS, _VIT_HEAD_DIM)
            v_3d = v_4d.view(M, _VIT_HEADS, _VIT_HEAD_DIM)

            num_blocks = len(blocks)
            b0 = blocks[0]
            mh3_ops.vae_rmsnorm_f32_to_f16(
                res_2d, b0.norm1.weight, normed_2d, float(b0.norm1.eps), impl="tilelang"
            )

            for i in range(num_blocks):
                blk = blocks[i]
                qkv = blk.attn.to_qkv(normed_3d)
                mh3_ops.vae_qkv_qknorm_rope_bsnd(
                    qkv.view(M, _VIT_HEADS, 3 * _VIT_HEAD_DIM),
                    cos64,
                    sin64,
                    rt.rope_shuf,
                    q_3d,
                    k_3d,
                    v_3d,
                    S_len,
                    float(blk.attn.norm_q.eps),
                    impl="tilelang",
                )
                attn_out = torch_npu.npu_fusion_attention(
                    q_4d, k_4d, v_4d, _VIT_HEADS, "BSND", scale=attn_scale
                )[0]
                attn_out = blk.attn.to_out(attn_out.view(B, S_len, _VIT_HIDDEN))

                mh3_ops.vae_scale_add_rmsnorm_f32_f16(
                    res_2d,
                    attn_out.view(M, _VIT_HIDDEN),
                    blk.scale1,
                    blk.norm2.weight,
                    res_2d,
                    normed_2d,
                    float(blk.norm2.eps),
                    impl="tilelang",
                )

                ff_out = blk.ff(normed_3d)

                if i + 1 < num_blocks:
                    nxt = blocks[i + 1]
                    mh3_ops.vae_scale_add_rmsnorm_f32_f16(
                        res_2d,
                        ff_out.view(M, _VIT_HIDDEN),
                        blk.scale2,
                        nxt.norm1.weight,
                        res_2d,
                        normed_2d,
                        float(nxt.norm1.eps),
                        impl="tilelang",
                    )
                else:
                    mh3_ops.vae_scale_add_f32_f16(
                        res_2d,
                        ff_out.view(M, _VIT_HIDDEN),
                        blk.scale2,
                        res_2d,
                        impl="tilelang",
                    )

            return res_2d.view(B, S_len, _VIT_HIDDEN)

        dec.forward_transformer_blocks = types.MethodType(
            fused_forward_transformer_blocks, dec
        )
        rt.patched_vit_blocks = len(dec.transformer_blocks)

    logger.info(
        "MiniMax-H3 VideoVAE (Ascend arch35): installed quality-gated TileLang fast path "
        "(%d ViT blocks, decoder_tile_batch=%s).",
        rt.patched_vit_blocks,
        video_vae.decoder_tile_batch,
    )
    return rt


def _install_audio_vae_arch35(
    audio_vae: nn.Module,
    *,
    precompile: bool = False,
) -> MiniMaxH3VAEArch35Runtime:
    rt = getattr(audio_vae, "_arch35_vae_rt", None)
    if rt is None:
        rt = MiniMaxH3VAEArch35Runtime()
        audio_vae._arch35_vae_rt = rt

    if precompile:
        rt.precompile_audio()

    if not hasattr(audio_vae, "_orig_arch35_had_gate"):
        audio_vae._orig_arch35_had_gate = audio_vae in _VAE_FAST_PATH_GATES
    gate = getattr(audio_vae, "_sgl_gate", None)
    if gate is None:
        gate = VaeFastPathGate()
        audio_vae._sgl_gate = gate
    register_vae_fast_path_gate(audio_vae, gate)

    bt = rt.up_bt
    patched_ups = 0
    for mod in audio_vae.modules():
        if (
            isinstance(mod, UpSample1d)
            and mod.ratio == 2
            and mod.kernel_size == 12
            and mod.stride == 2
            and mod.pad == 5
            and mod.pad_left == 15
            and mod.pad_right == 15
        ):
            if hasattr(mod, "_orig_arch35_forward"):
                patched_ups += 1
                continue
            mod._orig_arch35_forward = mod.forward

            def fused_up1d_forward(self, x: torch.Tensor) -> torch.Tensor:
                if (
                    not gate.enabled
                    or is_layerwise_offloaded_module(audio_vae)
                    or is_layerwise_offloaded_module(self)
                    or x.ndim != 3
                    or x.dtype != torch.float32
                    or x.device.type != "npu"
                    or x.shape[0] == 0
                    or x.shape[1] == 0
                    or x.shape[2] == 0
                    or self.filter.shape != (1, 1, 12)
                    or self.filter.device.type != "npu"
                    or torch.is_grad_enabled()
                    or torch.compiler.is_compiling()
                ):
                    return self._orig_arch35_forward(x)

                mh3_ops = _load_minimax_h3_ops()
                if mh3_ops is None:
                    return self._orig_arch35_forward(x)

                rt.ensure_audio_device(x.device)

                flt = self.filter
                f_ver = None if flt.is_inference() else flt._version
                w_key = (
                    conditioning_weights_epoch(),
                    flt.data_ptr(),
                    f_ver,
                    x.device,
                )
                w_cache = getattr(self, "_arch35_w_eo_cache", None)
                if w_cache is not None and w_cache[0] == w_key:
                    w_eo = w_cache[1]
                else:
                    w_eo = mh3_ops.build_polyphase_weights(flt, x.device)
                    self._arch35_w_eo_cache = (w_key, w_eo)

                B, C, L = x.shape
                N = B * C
                l_blk = (L + bt - 1) // bt
                l_pad = l_blk * bt
                pad_r = (l_pad - L) + 64
                xp = F.pad(x.contiguous().view(N, L), (3, pad_r), mode="replicate")
                y = torch.empty(N, 2 * l_pad, device=x.device, dtype=torch.float32)
                mh3_ops.audio_upsample1d_k12_s2(
                    xp,
                    w_eo,
                    rt.up_sh_a,
                    rt.up_sh_b,
                    y,
                    l_blk,
                    bt=bt,
                    impl="tilelang",
                )
                return y[:, : 2 * L].reshape(B, C, 2 * L)

            mod.forward = types.MethodType(fused_up1d_forward, mod)
            patched_ups += 1

    rt.patched_audio_upsamples = patched_ups
    if patched_ups > 0:
        logger.info(
            "MiniMax-H3 AudioVAE (Ascend arch35): installed TileLang polyphase "
            "UpSample1d fast path (%d modules).",
            patched_ups,
        )
    return rt


def maybe_optimize_minimax_h3_vae_npu_arch35(
    vae: nn.Module,
    *,
    tile_batch: int = _DEFAULT_ARCH35_VAE_TILE_BATCH,
    precompile: bool = False,
) -> nn.Module:
    """Install Ascend 950 (arch35) TileLang optimizations on MiniMax-H3 VAEs."""
    if not is_minimax_h3_vae_arch35_tilelang_enabled():
        return vae

    from sglang.multimodal_gen.runtime.models.vaes.minimax_h3 import (
        MiniMaxH3AudioVAE,
        MiniMaxH3VideoVAE,
    )

    if isinstance(vae, MiniMaxH3VideoVAE):
        _install_video_vae_arch35(vae, tile_batch=tile_batch, precompile=precompile)
    elif isinstance(vae, MiniMaxH3AudioVAE):
        _install_audio_vae_arch35(vae, precompile=precompile)
    return vae


def uninstall_minimax_h3_vae_npu_arch35(vae: nn.Module) -> None:
    """Restore original VideoVAE / AudioVAE methods and tiling gate."""
    if hasattr(vae, "_orig_arch35_tile_batch"):
        vae.decoder_tile_batch = vae._orig_arch35_tile_batch
        delattr(vae, "_orig_arch35_tile_batch")
    if hasattr(vae, "_orig_arch35_had_gate"):
        if not vae._orig_arch35_had_gate:
            _VAE_FAST_PATH_GATES.pop(vae, None)
            if getattr(vae, "_sgl_gate", None) is not None:
                vae._sgl_gate.enabled = False
        delattr(vae, "_orig_arch35_had_gate")

    dec = getattr(vae, "decoder", None)
    if dec is not None and hasattr(dec, "_orig_arch35_forward_blocks"):
        dec.forward_transformer_blocks = dec._orig_arch35_forward_blocks
        delattr(dec, "_orig_arch35_forward_blocks")

    for mod in vae.modules():
        if hasattr(mod, "_orig_arch35_forward"):
            mod.forward = mod._orig_arch35_forward
            delattr(mod, "_orig_arch35_forward")
        if hasattr(mod, "_arch35_w_eo_cache"):
            delattr(mod, "_arch35_w_eo_cache")

    if hasattr(vae, "_arch35_vae_rt"):
        delattr(vae, "_arch35_vae_rt")
