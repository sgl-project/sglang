# SPDX-License-Identifier: Apache-2.0
"""Pipeline config for Meta DINOv3 ViT feature extraction (``facebook/dinov3-vit*``)."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# Fields the model takes from the checkpoint's config.json.
_ARCHITECTURE_FIELDS = (
    "patch_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_channels",
    "hidden_act",
    "layer_norm_eps",
    "rope_theta",
    "query_bias",
    "key_bias",
    "value_bias",
    "proj_bias",
    "mlp_bias",
    "use_gated_mlp",
    "num_register_tokens",
)
FEATURE_OUTPUTS = ("cls", "patch", "registers")


@dataclass
class DINOv3PipelineConfig(PipelineConfig):
    """Configuration for DINOv3 ViT image feature extraction."""

    # Like actions, features have no width, height or frames and no output file.
    task_type: ModelTaskType = ModelTaskType.VLA_ACTION
    should_use_guidance: bool = False
    enable_autocast: bool = False
    # fp32 reproduces the reference outputs; bf16 is opt-in.
    materialize_dtype: str = "fp32"

    # Architecture; replaced by the checkpoint's config.json.
    patch_size: int = 16
    hidden_size: int = 384
    intermediate_size: int = 1536
    num_hidden_layers: int = 12
    num_attention_heads: int = 6
    num_channels: int = 3
    hidden_act: str = "gelu"
    layer_norm_eps: float = 1e-5
    rope_theta: float = 100.0
    query_bias: bool = True
    key_bias: bool = False
    value_bias: bool = True
    proj_bias: bool = True
    mlp_bias: bool = True
    use_gated_mlp: bool = False
    num_register_tokens: int = 4

    # Preprocessing; replaced by the checkpoint's preprocessor_config.json.
    image_size: tuple[int, int] = (224, 224)
    image_mean: tuple[float, ...] = (0.485, 0.456, 0.406)
    image_std: tuple[float, ...] = (0.229, 0.224, 0.225)
    rescale_factor: float = 1 / 255

    # Arbitrary; checked before any URL of the request is fetched.
    max_images_per_request: int = 64
    # See request_tokens. Bounds attention, the hidden states kept on the device and the
    # response. Arbitrary; 1 GiB of float32 features on ViT-7B.
    max_request_tokens: int = 65536

    def supports_action_endpoint(self) -> bool:
        return False

    def supports_disaggregation(self) -> bool:
        return False

    def custom_action_router(self) -> Any:
        from sglang.multimodal_gen.runtime.entrypoints.feature.api import router

        return router

    def validate_server_args(self, server_args: Any) -> None:
        # --num-gpus 2 alone resolves to sp=2, which would run the same forward twice.
        if server_args.num_gpus != server_args.dp_size:
            raise ValueError(
                "DINOv3 runs on one GPU per replica (got "
                f"num_gpus={server_args.num_gpus}, dp_size={server_args.dp_size}); "
                "serve one replica per GPU with --num-gpus N --dp-size N"
            )
        # TF32 would truncate the fp32 patch-embedding convolution.
        if not server_args.is_arg_explicitly_set("allow_cudnn_tf32"):
            server_args.allow_cudnn_tf32 = False
            logger.info("DINOv3 turns cuDNN TF32 off unless --allow-cudnn-tf32 is set")

        from sglang.multimodal_gen.runtime.loader.weights.hub import (
            maybe_download_model,
        )

        # The HTTP process loads no model but validates requests against its config.
        self.load_checkpoint_config(
            Path(
                maybe_download_model(
                    server_args.model_path,
                    allow_patterns=["config.json", "preprocessor_config.json"],
                    revision=server_args.revision,
                )
            )
        )

    def load_checkpoint_config(self, checkpoint_dir: Path) -> None:
        model_config = json.loads((checkpoint_dir / "config.json").read_text())
        if model_config.get("model_type") != "dinov3_vit":
            raise ValueError(
                "only DINOv3 ViT checkpoints are supported (model_type 'dinov3_vit'), "
                f"got {model_config.get('model_type')!r}"
            )
        for name in _ARCHITECTURE_FIELDS:
            setattr(self, name, model_config[name])

        processor = json.loads(
            (checkpoint_dir / "preprocessor_config.json").read_text()
        )
        if (
            self.num_channels != 3
            or not processor["do_resize"]
            or not processor["do_rescale"]
            or not processor["do_normalize"]
            or processor.get("do_center_crop")
            or processor["resample"] != Image.Resampling.BILINEAR
        ):
            raise ValueError(
                "only DINOv3 checkpoints for RGB images are supported, preprocessed by a "
                "bilinear resize, rescaling and normalization, without center crop"
            )
        self.image_size = (processor["size"]["height"], processor["size"]["width"])
        self.image_mean = tuple(processor["image_mean"])
        self.image_std = tuple(processor["image_std"])
        self.rescale_factor = processor["rescale_factor"]

    def patch_grid(self, size: tuple[int, int]) -> tuple[int, int]:
        return size[0] // self.patch_size, size[1] // self.patch_size

    def request_tokens(
        self, *, images: int, size: tuple[int, int], layers: tuple[int, ...] | None
    ) -> int:
        """Class, register and patch tokens of every image and returned block."""
        grid_height, grid_width = self.patch_grid(size)
        blocks = 1 if layers is None else len(layers)
        return (
            images * blocks * (1 + self.num_register_tokens + grid_height * grid_width)
        )

    def feature_metadata(self, server_args: Any) -> dict[str, Any]:
        return {
            "object": "feature.metadata",
            "model": server_args.served_model_name,
            "hidden_size": self.hidden_size,
            "patch_size": self.patch_size,
            "num_register_tokens": self.num_register_tokens,
            "num_hidden_layers": self.num_hidden_layers,
            "default_size": list(self.image_size),
            "dtype": self.materialize_dtype,
            "outputs": list(FEATURE_OUTPUTS),
            "max_images_per_request": self.max_images_per_request,
            "max_request_tokens": self.max_request_tokens,
        }


def register():
    from sglang.multimodal_gen.configs.sample.dinov3 import DINOv3SamplingParams
    from sglang.multimodal_gen.registry import register_configs

    register_configs(
        sampling_param_cls=DINOv3SamplingParams,
        pipeline_config_cls=DINOv3PipelineConfig,
        hf_model_paths=[
            "facebook/dinov3-vits16-pretrain-lvd1689m",
            "facebook/dinov3-vits16plus-pretrain-lvd1689m",
            "facebook/dinov3-vitb16-pretrain-lvd1689m",
            "facebook/dinov3-vitl16-pretrain-lvd1689m",
            "facebook/dinov3-vith16plus-pretrain-lvd1689m",
            "facebook/dinov3-vit7b16-pretrain-lvd1689m",
            "facebook/dinov3-vitl16-pretrain-sat493m",
            "facebook/dinov3-vit7b16-pretrain-sat493m",
        ],
        model_detectors=[lambda model_path: "dinov3-vit" in model_path.lower()],
    )
