# SPDX-License-Identifier: Apache-2.0

import torch

from sglang.multimodal_gen.configs.models.adapter.anima import (
    AnimaTextConditionerConfig,
)
from sglang.multimodal_gen.configs.models.adapter.ltx_2_connector import (
    LTX2ConnectorConfig,
)
from sglang.multimodal_gen.configs.models.adapter.ltx_2_duration_head import (
    LTX2DurationHeadConfig,
)
from sglang.multimodal_gen.configs.models.bridges.mova_dual_tower import (
    MOVADualTowerConfig,
)
from sglang.multimodal_gen.configs.models.decoders.ltx_2_5_diffusion_decoder import (
    LTX25DiffusionDecoderConfig,
)
from sglang.multimodal_gen.configs.models.vocoder.ltx_vocoder import LTXVocoderConfig
from sglang.multimodal_gen.runtime.loader.component_loaders.component_loader import (
    PlainStateDictComponentLoader,
)


class AdapterLoader(PlainStateDictComponentLoader):
    component_names = ["connectors", "duration_head", "text_conditioner"]

    config_classes = {
        "text_conditioner": AnimaTextConditionerConfig,
        "connectors": LTX2ConnectorConfig,
        "duration_head": LTX2DurationHeadConfig,
    }


class BridgeLoader(PlainStateDictComponentLoader):
    component_names = ["dual_tower_bridge"]
    config_classes = {"dual_tower_bridge": MOVADualTowerConfig}


class DiffusionDecoderLoader(PlainStateDictComponentLoader):
    """Standalone, replicated LTX-2.5 diffusion decoder."""

    component_names = ["diffusion_decoder"]
    config_classes = {"diffusion_decoder": LTX25DiffusionDecoderConfig}
    default_precision_attr = "vae_precision"


class SoundTokenizerLoader(PlainStateDictComponentLoader):
    component_names = ["sound_tokenizer"]
    default_precision_attr = "vae_precision"
    # the native tokenizer is decoder-only; encoder weights are unused
    ignored_checkpoint_prefixes = ("encoder.",)

    def build_model_config(self, config, component_name):
        return {"config": config}


class VocoderLoader(PlainStateDictComponentLoader):
    component_names = ["vocoder"]
    config_classes = {"vocoder": LTXVocoderConfig}
    default_precision_attr = "audio_vae_precision"
    default_dtype = torch.float32
