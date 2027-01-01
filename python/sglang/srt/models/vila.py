# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Inference for single-scale VILA1.5-3B dense and TinyChat AWQ checkpoints.

VILA is a LLaVA-derived model with two differences that matter here:

* the HF config uses ``architectures=["LlavaLlamaModel"]`` and nested config
  objects (see ``sglang.srt.configs.vila``);
* the LLM, SigLIP tower and downsampling projector are stored separately.
"""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import torch
from torch import nn
from transformers import SiglipVisionModel

from sglang.srt.configs.vila import VILAConfig
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils import add_prefix
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.llama import LlamaForCausalLM
from sglang.srt.models.llava import LlavaBaseForCausalLM
from sglang.srt.models.nvila import NVILAMultiModalProjectorDownsampleBlock
from sglang.srt.runtime_context import get_model

# Inverse of SGLang AWQ's unpack order [0, 4, 1, 5, 2, 6, 3, 7].
_AWQ_PACK_ORDER = (0, 2, 4, 6, 1, 3, 5, 7)


class VILAMultiModalProjector(nn.Module):
    """VILA's ``mlp_downsample`` projector.

    Checkpoint layout: layers.1 = LayerNorm(4*vision_hidden),
    layers.2 = Linear(4*vision_hidden, text_hidden), layers.4 =
    Linear(text_hidden, text_hidden); layers.0/3 have no parameters.
    """

    def __init__(self, config: VILAConfig):
        super().__init__()
        vision_hidden = config.mm_hidden_size
        text_hidden = config.text_config.hidden_size
        self.layers = nn.Sequential(
            NVILAMultiModalProjectorDownsampleBlock(),
            nn.LayerNorm(4 * vision_hidden),
            nn.Linear(4 * vision_hidden, text_hidden),
            nn.GELU(),
            nn.Linear(text_hidden, text_hidden),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


def _unpack_tinychat_awq_qweight(qweight: torch.Tensor) -> torch.Tensor:
    """Convert TinyChat's interleaved int16 W4 layout to [out_features, in_features] codes."""
    out_packed, in_features = qweight.shape
    if in_features % 64 != 0:
        raise ValueError(
            f"TinyChat AWQ input width must be divisible by 64, got {in_features}"
        )

    shifts = torch.tensor((0, 4, 8, 12), dtype=torch.int32, device=qweight.device)
    codes = (qweight.to(torch.int32).unsqueeze(-1) >> shifts) & 0xF
    codes = codes.reshape(out_packed, in_features // 64, 64, 4)
    codes = (
        codes.reshape(out_packed, in_features // 64, 4, 64)
        .permute(0, 2, 1, 3)
        .reshape(out_packed * 4, in_features)
    )
    codes = codes.reshape(out_packed * 4, in_features // 32, 4, 2, 4)
    codes = codes.permute(0, 1, 2, 4, 3).reshape(out_packed * 4, in_features)
    codes = codes.reshape(out_packed * 4, in_features // 32, 4, 4, 2)
    return codes.permute(0, 1, 3, 2, 4).reshape(out_packed * 4, in_features)


def _pack_awq_codes(codes: torch.Tensor) -> torch.Tensor:
    """Pack [rows, output_features] four-bit codes in SGLang's AWQ layout."""
    rows, output_features = codes.shape
    if output_features % 8 != 0:
        raise ValueError(
            f"AWQ output width must be divisible by 8, got {output_features}"
        )

    pack_order = torch.tensor(_AWQ_PACK_ORDER, device=codes.device)
    codes = codes.reshape(rows, output_features // 8, 8)[:, :, pack_order]
    shifts = torch.arange(8, dtype=torch.int32, device=codes.device) * 4
    return (codes.to(torch.int32) << shifts).sum(dim=-1).to(torch.int32).contiguous()


def _convert_tinychat_awq_weights(
    weights: Iterable[Tuple[str, torch.Tensor]], group_size: int
) -> Iterable[Tuple[str, torch.Tensor]]:
    """Convert TinyChat VILA W4 groups to standard AWQ tensors as they are read.

    This streaming converter expects each TinyChat projection's state-dict
    entries in ``qweight``, ``scales``, ``scaled_zeros`` order. Other tensor
    orders are rejected rather than buffered and reordered.
    """
    iterator = iter(weights)
    for name, tensor in iterator:
        if not name.endswith(".qweight"):
            yield name, tensor
            continue

        prefix = name[: -len(".qweight")]
        scale_name = f"{prefix}.scales"
        zeros_name = f"{prefix}.scaled_zeros"
        try:
            next_scale_name, scales = next(iterator)
            next_zeros_name, scaled_zeros = next(iterator)
        except StopIteration as error:
            raise ValueError(f"Incomplete TinyChat AWQ weights for {prefix}") from error
        if (next_scale_name, next_zeros_name) != (scale_name, zeros_name):
            raise ValueError(f"Unexpected TinyChat AWQ tensor order for {prefix}")
        if tensor.shape[1] % group_size != 0:
            raise ValueError(
                f"TinyChat AWQ input width is not group-aligned in {prefix}"
            )

        codes = _unpack_tinychat_awq_qweight(tensor)
        zero_points = torch.where(
            scales != 0,
            torch.round(-scaled_zeros.float() / scales.float()),
            torch.zeros_like(scaled_zeros, dtype=torch.float32),
        ).to(torch.int32)
        if torch.any((zero_points < 0) | (zero_points > 15)):
            raise ValueError(f"Invalid TinyChat AWQ zero point in {prefix}")

        group_count = tensor.shape[1] // group_size
        if (
            scales.shape != scaled_zeros.shape
            or scales.shape[1] != codes.shape[0]
            or scales.shape[0] < group_count
        ):
            raise ValueError(f"Invalid TinyChat AWQ scale shape in {prefix}")
        # TinyChat pads group rows for its packed kernel; SGLang allocates only
        # the groups that cover the input width.
        scales = scales[:group_count]
        zero_points = zero_points[:group_count]
        yield name, _pack_awq_codes(codes.transpose(0, 1))
        yield f"{prefix}.qzeros", _pack_awq_codes(zero_points)
        yield scale_name, scales


class LlavaLlamaModel(LlavaBaseForCausalLM):
    """VILA1.5: SigLIP tower + mlp_downsample projector + Llama language model.

    The class name must stay ``LlavaLlamaModel`` because SGLang's model registry
    keys on ``class.__name__`` and VILA's HF config declares that architecture.
    """

    allow_patterns_overrides = ["llm/*.safetensors"]
    safetensors_index_file = "llm/model.safetensors.index.json"
    fall_back_to_pt_during_load = False

    def __init__(
        self,
        config: VILAConfig,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.is_tinychat_awq = quant_config is not None
        if self.is_tinychat_awq:
            if getattr(quant_config, "get_name", lambda: None)() != "awq":
                raise ValueError("VILA1.5 supports TinyChat AWQ quantization only")
            if quant_config.weight_bits != 4 or quant_config.group_size != 128:
                raise ValueError("VILA1.5 TinyChat AWQ requires 4-bit, group size 128")
            self.awq_group_size = quant_config.group_size
            self.allow_patterns_overrides = ["llm/*.pt"]
            self.safetensors_index_file = None
        if config.mm_projector_type != "mlp_downsample":
            raise ValueError(f"Unsupported VILA projector: {config.mm_projector_type}")

        self.language_model = LlamaForCausalLM(
            config.text_config,
            quant_config=quant_config,
            prefix=add_prefix("language_model", prefix),
        )
        self.vision_tower = SiglipVisionModel(config.vision_config)
        self.multi_modal_projector = VILAMultiModalProjector(config)

        self.vision_feature_layer = config.mm_vision_select_layer
        self.vision_feature_select_strategy = "full"
        self.image_size = self.vision_tower.config.image_size
        self.patch_size = self.vision_tower.config.patch_size
        self.image_feature_len = ((self.num_patches_per_side + 1) // 2) ** 2

        self.mm_patch_merge_type = "flat"
        self.image_aspect_ratio = "square"
        self.image_grid_pinpoints = None

        model_config = get_model()
        self.secondary_weights = [
            DefaultModelLoader.Source(
                model_or_path=model_config.model_path,
                revision=model_config.revision,
                prefix=weight_prefix,
                allow_patterns_overrides=[f"{subfolder}/model.safetensors"],
                safetensors_index_file=None,
            )
            for subfolder, weight_prefix in (
                ("vision_tower", "vision_tower."),
                ("mm_projector", "multi_modal_projector."),
            )
        ]

    def encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return super().encode_images(pixel_values.to(dtype=self.vision_tower.dtype))

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> None:
        params = dict(self.named_parameters())

        def language_weights():
            for name, tensor in weights:
                if not name.startswith(("vision_tower.", "multi_modal_projector.")):
                    yield name, tensor
                    continue
                if name not in params and name.startswith("vision_tower.vision_model."):
                    name = name.replace(
                        "vision_tower.vision_model.", "vision_tower.", 1
                    )
                param = params[name]
                loader = getattr(param, "weight_loader", default_weight_loader)
                loader(param, tensor)

        source_weights = language_weights()
        if self.is_tinychat_awq:
            source_weights = _convert_tinychat_awq_weights(
                source_weights, self.awq_group_size
            )
        self.language_model.load_weights(source_weights)


EntryClass = [LlavaLlamaModel]
