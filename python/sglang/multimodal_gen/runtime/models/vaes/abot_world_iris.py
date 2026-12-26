# SPDX-License-Identifier: Apache-2.0
import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.diffusion import (
    can_use_iris_vae_rmsnorm_silu,
    iris_vae_rmsnorm_silu,
)
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    register_vae_fast_path_gate,
)
from sglang.multimodal_gen.runtime.models.vaes.wan_vae_cuda_opt import (
    GatedChannelsLastUpsample,
)
from sglang.multimodal_gen.runtime.models.vaes.wanvae import (
    AutoencoderKLWan,
    WanAttentionBlock,
    WanDistAttentionBlock,
    WanDistResample,
    WanDistResidualBlock,
    WanResample,
    WanResidualBlock,
    WanRMS_norm,
    WanUpsample,
)


class IrisVAERMSNorm(nn.Module):
    def __init__(self, norm):
        super().__init__()
        self.gamma = norm.gamma
        self.bias = norm.bias

    def forward(self, x, conv_bias=None):
        if conv_bias is not None:
            x = x + conv_bias.to(x.dtype).view(1, -1, 1, 1, 1)
        # The Iris VAE computes the mean square and epsilon in activation dtype.
        with torch.autocast(x.device.type, enabled=False):
            rms = (x.square().mean(dim=1, keepdim=True) + 1e-6).sqrt()
            return (x / rms) * self.gamma + self.bias


class FusedIrisVAERMSNorm(IrisVAERMSNorm):
    """Quality-gated Triton NDHWC/NHWC IrisVAERMSNorm (+ optional SiLU)."""

    def __init__(
        self,
        norm: IrisVAERMSNorm,
        gate: VaeFastPathGate,
        *,
        apply_silu: bool = True,
    ) -> None:
        super().__init__(norm)
        self._sgl_gate = gate
        self._apply_silu = apply_silu

    def forward(self, x, conv_bias=None):
        if self._sgl_gate.enabled and not torch.compiler.is_compiling():
            bias = self.bias if isinstance(self.bias, torch.Tensor) else None
            if can_use_iris_vae_rmsnorm_silu(x, self.gamma, bias, conv_bias):
                return iris_vae_rmsnorm_silu(
                    x,
                    self.gamma,
                    bias,
                    conv_bias=conv_bias,
                    eps=1e-6,
                    apply_silu=self._apply_silu,
                )
        y = super().forward(x, conv_bias=conv_bias)
        return F.silu(y) if self._apply_silu else y


def _is_plain_silu(act: object) -> bool:
    return isinstance(act, nn.SiLU) and not act.inplace


def _sync_module_conv3d_format(mod: nn.Module, want_cl3d: bool) -> None:
    target_fmt = torch.channels_last_3d if want_cl3d else torch.contiguous_format
    for m in mod.modules():
        if (
            isinstance(m, nn.Conv3d)
            and m.weight.dim() == 5
            and m.weight.device.type == "cuda"
            and m.weight.is_contiguous(memory_format=torch.channels_last_3d)
            != want_cl3d
        ):
            m.weight.data = m.weight.data.to(memory_format=target_fmt)


class IrisWanVAE(AutoencoderKLWan):
    def __init__(self, config):
        super().__init__(config)
        for name, module in list(self.named_modules()):
            if isinstance(module, WanRMS_norm):
                self.set_submodule(name, IrisVAERMSNorm(module))
            elif isinstance(module, WanResample) and module.mode == "upsample3d":
                module.upsample_first_frame = True

        self._iris_gate = VaeFastPathGate()
        self._install_decoder_fast_path(self._iris_gate)
        register_vae_fast_path_gate(self, self._iris_gate)

    def _install_decoder_fast_path(self, gate: VaeFastPathGate) -> None:
        decoder = getattr(self, "decoder", None)
        if decoder is None:
            return
        res_block_cls = (WanResidualBlock, WanDistResidualBlock)

        def _sync_block_hook(module: nn.Module, _inputs) -> None:
            if not torch.compiler.is_compiling():
                _sync_module_conv3d_format(module, bool(gate.enabled))

        for m in decoder.modules():
            if (
                type(m) in res_block_cls
                and _is_plain_silu(m.nonlinearity)
                and type(m.norm1) is IrisVAERMSNorm
                and type(m.norm2) is IrisVAERMSNorm
            ):
                m.norm1 = FusedIrisVAERMSNorm(m.norm1, gate, apply_silu=True)
                m.norm2 = FusedIrisVAERMSNorm(m.norm2, gate, apply_silu=True)
                m.nonlinearity = nn.Identity()
                m.register_forward_pre_hook(_sync_block_hook)
            elif type(m) in (WanAttentionBlock, WanDistAttentionBlock):
                if type(m.norm) is IrisVAERMSNorm:
                    m.norm = FusedIrisVAERMSNorm(m.norm, gate, apply_silu=False)
                m._sgl_gate = gate
            elif type(m) in (WanResample, WanDistResample):
                m._sgl_gate = gate
                seq = getattr(m, "resample", None)
                if (
                    isinstance(seq, nn.Sequential)
                    and len(seq) >= 1
                    and type(seq[0]) is WanUpsample
                ):
                    seq[0] = GatedChannelsLastUpsample(seq[0], gate)
                m.register_forward_pre_hook(_sync_block_hook)

        if type(
            getattr(decoder, "norm_out", None)
        ) is IrisVAERMSNorm and _is_plain_silu(getattr(decoder, "nonlinearity", None)):
            decoder.norm_out = FusedIrisVAERMSNorm(
                decoder.norm_out, gate, apply_silu=True
            )
            decoder.nonlinearity = nn.Identity()

    def _sync_decoder_memory_format(self, z: torch.Tensor) -> None:
        decoder = getattr(self, "decoder", None)
        if decoder is None or not z.is_cuda or torch.compiler.is_compiling():
            return
        want_cl3d = bool(self._iris_gate.enabled)
        post_quant = getattr(self, "post_quant_conv", None)
        if isinstance(post_quant, nn.Conv3d):
            _sync_module_conv3d_format(post_quant, want_cl3d)
        for attr in ("conv_in", "conv_out"):
            conv = getattr(decoder, attr, None)
            if isinstance(conv, nn.Conv3d):
                _sync_module_conv3d_format(conv, want_cl3d)

    def decode(self, z: torch.Tensor, on_frames=None) -> torch.Tensor:
        self._sync_decoder_memory_format(z)
        return super().decode(z, on_frames=on_frames)

    def causal_decode(self, z: torch.Tensor) -> torch.Tensor:
        self._sync_decoder_memory_format(z)
        return super().causal_decode(z)


EntryClass = IrisWanVAE
