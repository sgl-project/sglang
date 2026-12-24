# SPDX-License-Identifier: Apache-2.0
import torch
from torch import nn

from sglang.multimodal_gen.runtime.models.vaes.wanvae import (
    AutoencoderKLWan,
    WanResample,
    WanRMS_norm,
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


class IrisWanVAE(AutoencoderKLWan):
    def __init__(self, config):
        super().__init__(config)
        for name, module in list(self.named_modules()):
            if isinstance(module, WanRMS_norm):
                self.set_submodule(name, IrisVAERMSNorm(module))
            elif isinstance(module, WanResample) and module.mode == "upsample3d":
                module.upsample_first_frame = True


EntryClass = IrisWanVAE
