# SPDX-License-Identifier: Apache-2.0
"""Torch-owned weights for dense, group-64 MLX affine checkpoints."""

from collections.abc import Iterable

import torch
from torch import nn

from sglang.kernels.ops.quantization.mlx_affine import (
    affine_int4_embedding,
    affine_int4_linear,
)
from sglang.srt.layers.parameter import ModelWeightParameter
from sglang.srt.layers.quantization.base_config import LinearMethodBase
from sglang.srt.layers.quantization.mlx import MlxQuantizationConfig


class MlxAffineInt4Config(MlxQuantizationConfig):
    @classmethod
    def get_name(cls) -> str:
        return "mlx_q4"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16]

    def get_scaled_act_names(self) -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> "MlxAffineInt4Config":
        if not isinstance(config, dict):
            raise ValueError(
                "Torch MPS mlx_q4 requires a dictionary of quantization settings"
            )
        # packed_modules_mapping and hf_config are added by SGLang's loader.
        extra = config.keys() - {
            "bits",
            "group_size",
            "mode",
            "quant_method",
            "packed_modules_mapping",
            "hf_config",
        }
        if (
            extra
            or config.get("mode", "affine") != "affine"
            or config.get("quant_method", cls.get_name()) != cls.get_name()
            or type(config.get("bits")) is not int
            or config["bits"] != 4
            or type(config.get("group_size")) is not int
            or config["group_size"] != 64
        ):
            raise ValueError(
                "Torch MPS mlx_q4 requires a prepacked affine checkpoint with "
                "bits=4, group_size=64 and no per-layer overrides"
            )
        return cls()

    def get_quant_method(self, layer: nn.Module, prefix: str):
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

        if isinstance(layer, (LinearBase, VocabParallelEmbedding)):
            return MlxAffineInt4Method()
        return None

    @staticmethod
    def validate_qwen3_weights(
        model: nn.Module,
        parameters: dict[str, nn.Parameter],
        weights: Iterable[tuple[str, torch.Tensor]],
        stacked_params_mapping: list,
    ) -> Iterable[tuple[str, torch.Tensor]]:
        """Validate each shard before Qwen3 can cast or slice it during loading."""
        unfused = {}
        for combined, source, _ in stacked_params_mapping:
            unfused.setdefault(combined, []).append(source)

        expected = {}
        for name, param in parameters.items():
            owner, _, attr = name.rpartition(".")
            parent, _, leaf = owner.rpartition(".")
            if leaf in unfused:
                widths = model.get_submodule(owner).output_sizes
                for source, rows in zip(unfused[leaf], widths, strict=True):
                    expected[f"{parent}.{source}.{attr}"] = (
                        (rows, *param.shape[1:]),
                        param.dtype,
                    )
            else:
                shape = param.shape
                if owner == "model.embed_tokens":
                    # The input checkpoint omits padding used by VocabParallelEmbedding.
                    shape = (model.config.vocab_size, *shape[1:])
                expected[name] = (shape, param.dtype)

        for name, tensor in weights:
            spec = expected.pop(name, None)
            if spec is None:
                raise ValueError(f"Unexpected or duplicate mlx_q4 tensor {name}")
            shape, dtype = spec
            if tensor.shape != shape or tensor.dtype != dtype:
                raise ValueError(
                    f"mlx_q4 tensor {name} expects {tuple(shape)} {dtype}, "
                    f"got {tuple(tensor.shape)} {tensor.dtype}"
                )
            yield name, tensor
        if expected:
            raise ValueError(f"Missing mlx_q4 checkpoint tensor {next(iter(expected))}")


class MlxAffineInt4Method(LinearMethodBase):
    """One packed layout serves projections and both uses of a tied vocabulary."""

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        if (
            input_size_per_partition != input_size
            or sum(output_partition_sizes) != output_size
        ):
            raise ValueError("Torch MPS mlx_q4 supports single-device weights")
        if input_size % 64 or params_dtype != torch.bfloat16:
            raise ValueError(
                "Torch MPS mlx_q4 requires BF16 and input width divisible by 64"
            )
        # Updates arrive in partial buckets, while this loader validates complete checkpoints.
        layer._derived_weight_cache_error = (
            "mlx_q4 requires a complete packed checkpoint. "
            "Restart with the new checkpoint to update weights."
        )
        for name, divisor, dtype in (
            ("weight", 8, torch.uint32),
            ("scales", 64, params_dtype),
            ("biases", 64, params_dtype),
        ):
            param = ModelWeightParameter(
                data=torch.empty(output_size, input_size // divisor, dtype=dtype),
                input_dim=1,
                output_dim=0,
                weight_loader=extra_weight_attrs["weight_loader"],
            )
            layer.register_parameter(name, param)

    def apply(self, layer: nn.Module, x: torch.Tensor, bias=None) -> torch.Tensor:
        out = affine_int4_linear(x, layer.weight, layer.scales, layer.biases)
        return out if bias is None else out + bias

    def embedding(self, layer: nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return affine_int4_embedding(input_, layer.weight, layer.scales, layer.biases)
