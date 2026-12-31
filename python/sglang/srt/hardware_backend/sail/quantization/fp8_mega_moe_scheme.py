"""SAIL channelwise FP8 MegaMoE scheme with shared checkpoint parameter creation."""

from __future__ import annotations

import torch

from sglang.srt.hardware_backend.sail.quantization.fp8_mega_moe import (
    GLM5_NEXTN_ARCH,
    MINIMAX_ARCHS,
    configure_weights,
    is_channelwise_fp8,
    prepare_weights,
    restore_weights_before_loading,
    validate_quantization,
    validate_runner,
)
from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8_moe import (
    CompressedTensorsW8A8Fp8MoE,
)


class SailMegaMoEQuantConfig(CompressedTensorsConfig):
    """Resolve routed expert schemes before creating layers or vendor buffers."""

    def _expert_banks(self, model_config):
        """Mirror the decoder layer numbering and checkpoint remapping before construction."""
        from sglang.srt.model_loader.auto_loader import WeightsMapper

        arch = model_config.hf_config.architectures[0]
        text = model_config.hf_text_config
        if arch == GLM5_NEXTN_ARCH:
            from sglang.srt.models.glm5_next_nextn import (
                Glm5NextForConditionalGenerationNextN,
            )

            mapper = Glm5NextForConditionalGenerationNextN.get_hf_to_sglang_mapper(text)
            self.apply_weight_name_mapper(mapper)
            yield "model.decoder.mlp.experts", text.n_routed_experts
            return

        prefix = "model"
        if arch in MINIMAX_ARCHS:
            # MiniMaxM3DecoderLayer._is_layer_sparse uses a per-layer mask.
            if arch == "MiniMaxM3SparseForConditionalGeneration":
                prefix = "language_model.model"
            mapper = WeightsMapper(orig_to_new_substr={".block_sparse_moe.": ".mlp."})
            mask = getattr(text, "moe_layer_freq", None)
            layers = (
                i for i in range(text.num_hidden_layers) if mask is None or mask[i]
            )
            count = text.num_local_experts
        else:
            # Glm5NextDecoderLayer applies the stride to the absolute layer index.
            mapper = WeightsMapper(
                orig_to_new_prefix={"model.language_model.": "model."}
            )
            layers = (
                i
                for i in range(text.first_k_dense_replace, text.num_hidden_layers)
                if i % text.moe_layer_freq == 0
            )
            count = text.n_routed_experts
        self.apply_weight_name_mapper(mapper)
        if not count:
            raise ValueError(f"{arch} MegaMoE requires routed experts.")
        for i in layers:
            yield f"{prefix}.layers.{i}.mlp.experts", count

    def channelwise_fp8_routed_experts(self, model_config) -> bool:
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        fp8 = None
        for prefix, count in self._expert_banks(model_config):
            scheme = self._get_moe_scheme_dict(
                FusedMoE, prefix, num_experts_to_check=count
            )
            if scheme is None:
                raise ValueError(f"PPU MegaMoE requires quantized experts at {prefix}.")
            weights = scheme.get("weights")
            activations = scheme.get("input_activations")
            if self._is_mxfp4_linear(weights):
                channelwise = False
            elif (
                self._is_fp8_w8a8(weights, activations)
                and weights.num_bits == activations.num_bits == 8
                and is_channelwise_fp8(weights, activations)
            ):
                channelwise = True
            else:
                raise ValueError(
                    f"PPU MegaMoE requires MXFP4 or channelwise FP8 experts at {prefix}."
                )
            if fp8 is not None and fp8 != channelwise:
                raise ValueError(
                    f"PPU MegaMoE cannot mix MXFP4 and channelwise FP8 expert banks at {prefix}."
                )
            fp8 = channelwise
        if fp8 is None:
            raise ValueError("PPU MegaMoE found no routed expert banks.")
        return fp8


class SailFp8MegaMoEScheme(CompressedTensorsW8A8Fp8MoE):
    use_ppu_mega_moe = True

    def __init__(self, weight_quant, input_quant):
        self.arch = validate_quantization(weight_quant, input_quant)
        super().__init__(weight_quant, input_quant)

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        configure_weights(
            layer, hidden_size, intermediate_size_per_partition, extra_weight_attrs
        )
        super().create_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            **extra_weight_attrs,
        )

    def restore_weights_before_loading(self, layer: torch.nn.Module) -> None:
        restore_weights_before_loading(layer)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        prepare_weights(layer)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        validate_runner(moe_runner_config, self.arch)
        self.runner = None

    def apply_weights(self, layer, dispatch_output):
        raise RuntimeError(
            "PPU FP8 MegaMoE weights must run through the model's MegaMoE "
            "forward path; the ordinary MoE runner cannot consume this layout."
        )
