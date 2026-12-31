# SPDX-License-Identifier: Apache-2.0
from dataclasses import dataclass

from sglang.multimodal_gen.configs.models.vaes.wanvae import Wan22VAEArchConfig


@dataclass
class ViduS3VAEArchConfig(Wan22VAEArchConfig):
    """Wan2.2 encoder and the 75%-pruned LightVAE decoder released with Vidu S3."""

    decoder_base_dim: int = 64
