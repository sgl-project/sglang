# SPDX-License-Identifier: Apache-2.0
from sglang.multimodal_gen.runtime.loader.utils import get_param_names_mapping

map_wan22_vae_key = get_param_names_mapping(
    {
        r"^conv1\.": "quant_conv.",
        r"^conv2\.": "post_quant_conv.",
        r"^(encoder|decoder)\.conv1\.": r"\1.conv_in.",
        r"^(encoder|decoder)\.head\.0\.": r"\1.norm_out.",
        r"^(encoder|decoder)\.head\.2\.": r"\1.conv_out.",
        r"^(encoder|decoder)\.middle\.0\.": r"\1.mid_block.resnets.0.",
        r"^(encoder|decoder)\.middle\.1\.": r"\1.mid_block.attentions.0.",
        r"^(encoder|decoder)\.middle\.2\.": r"\1.mid_block.resnets.1.",
        r"^encoder\.downsamples\.(\d+)\.downsamples\.\d+\.(resample|time_conv)\.": r"encoder.down_blocks.\1.downsampler.\2.",
        r"^decoder\.upsamples\.(\d+)\.upsamples\.\d+\.(resample|time_conv)\.": r"decoder.up_blocks.\1.upsampler.\2.",
        r"^encoder\.downsamples\.(\d+)\.downsamples\.(\d+)\.": r"encoder.down_blocks.\1.resnets.\2.",
        r"^decoder\.upsamples\.(\d+)\.upsamples\.(\d+)\.": r"decoder.up_blocks.\1.resnets.\2.",
        r"^(.*\.resnets\.\d+)\.shortcut\.": r"\1.conv_shortcut.",
        r"^(.*\.resnets\.\d+)\.residual\.0\.": r"\1.norm1.",
        r"^(.*\.resnets\.\d+)\.residual\.2\.": r"\1.conv1.",
        r"^(.*\.resnets\.\d+)\.residual\.3\.": r"\1.norm2.",
        r"^(.*\.resnets\.\d+)\.residual\.6\.": r"\1.conv2.",
    }
)
