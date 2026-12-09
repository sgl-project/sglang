# SPDX-License-Identifier: Apache-2.0
"""Serving contract for RDT2-FM flow-matching action experts.

An RDT2 policy has three parts that the official release ships separately:
the RDT2-VQ backbone (Qwen2.5-VL-7B), the RDT2-FM action expert, and the
action normalizer. ``--model-path`` names the expert. The backbone defaults to
the pinned RDT2-VQ release, or to the package root when a fine-tune ships the
backbone and its expert (under ``fm/``) in one repository. The fields below,
set in a ``--pipeline-config-path`` JSON file, override the backbone, the
processor and the normalizer; ``--component-paths.vlm`` also names the backbone.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.task_type import ModelTaskType

RDT2_FM_REPO = "robotics-diffusion-transformer/RDT2-FM"
RDT2_HF_PATHS = [RDT2_FM_REPO]
RDT2_VQ_REPO = "robotics-diffusion-transformer/RDT2-VQ"
RDT2_VQ_REVISION = "ec7e7f3aa4259224481c3cbd5816cc3f35354bec"
# The official inferencer builds its processor from the base Qwen release.
QWEN2_5_VL_PROCESSOR_ID = "Qwen/Qwen2.5-VL-7B-Instruct"
QWEN2_5_VL_PROCESSOR_REVISION = "cc594898137f460bfe9f0759e9844b3ce807cfb5"
# The UMI action normalizer of the thu-ml/RDT2 README, the default for 20-d
# experts trained on UMI data.
UMI_NORMALIZER_REPO = "robotics-diffusion-transformer/RVQActionTokenizer"
UMI_NORMALIZER_FILE = "umi_normalizer_wo_downsample_indentity_rot.pt"
UMI_NORMALIZER_REVISION = "a6a614ae049cc3b9fa6bd4f5fadaeee3375d4dec"
# Longest accepted instruction. The official inferencer never truncates, and
# each new prompt length captures another action CUDA graph; arbitrary bound.
MAX_INSTRUCTION_TOKENS = 128
# Arbitrary bound on client-chosen Euler steps; the release uses 5.
MAX_INFERENCE_STEPS = 50
# Camera order of configs/rdt/post_train.yaml, concatenated left to right.
UMI_CAMERAS = ("left_stereo", "right_stereo")
# Fine-tunes such as a RoboTwin full fine-tune keep the expert in this folder
# next to the backbone safetensors.
EXPERT_SUBDIR = "fm"
_EXPERT_KEYS = {
    "rdt",
    "act_adaptor",
    "state_adaptor",
    "action_dim",
    "state_dim",
    "pred_horizon",
    "selected_layers",
    "noise_scheduler",
}


def is_rdt2_expert_config(config: Any) -> bool:
    return isinstance(config, dict) and _EXPERT_KEYS.issubset(config)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None


def local_expert_dir(path: Path) -> Path | None:
    """Return the folder holding the expert config and weights, if any."""
    for folder in (path, path / EXPERT_SUBDIR):
        if is_rdt2_expert_config(_read_json(folder / "config.json")):
            return folder
    return None


def is_rdt2_package(model_path: str) -> bool:
    """Identify local or renamed expert checkpoints by their config."""
    path = Path(model_path).expanduser()
    return path.is_dir() and local_expert_dir(path) is not None


def read_expert_config(model_path: str, revision: str | None) -> tuple[dict, str]:
    """Return the expert config and its folder relative to the package root."""
    path = Path(model_path).expanduser()
    if path.is_dir():
        folder = local_expert_dir(path)
        if folder is None:
            raise ValueError(f"No RDT2 expert config.json in {path} or {path}/fm")
        return _read_json(folder / "config.json"), (
            "" if folder == path else EXPERT_SUBDIR
        )
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

    from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import (
        hf_hub_download,
    )

    for subdir in ("", EXPERT_SUBDIR):
        try:
            file = hf_hub_download(
                model_path,
                f"{subdir}/config.json" if subdir else "config.json",
                revision=revision,
            )
        except LocalEntryNotFoundError:
            raise
        except EntryNotFoundError:
            continue
        config = _read_json(Path(file))
        if is_rdt2_expert_config(config):
            return config, subdir
    raise ValueError(f"{model_path} has no RDT2 expert config.json at its root or fm/")


@dataclass
class RDT2PipelineConfig(PipelineConfig):
    task_type: ModelTaskType = ModelTaskType.VLA_ACTION
    supported_task_types: ClassVar = (ModelTaskType.VLA_ACTION,)
    should_use_guidance: bool = False
    enable_autocast: bool = False
    dit_precision: str = "bf16"
    supports_auto_residency: bool = False
    enable_action_cuda_graph: bool = True
    # Backbone: a Hub id or a local folder. None selects the package root when
    # it holds Qwen2.5-VL weights, and the pinned RDT2-VQ release otherwise.
    vlm_path: str | None = None
    vlm_revision: str | None = None
    processor_path: str = QWEN2_5_VL_PROCESSOR_ID
    # None pins the default processor's revision and follows another path's main.
    processor_revision: str | None = None
    # A JSON file {"action": {"scale": [...], "offset": [...]}} or the original
    # LinearNormalizer .pt. A relative path names a file of the checkpoint.
    # None selects the UMI normalizer for 20-d experts.
    normalizer_path: str | None = None
    # Return actions in the expert's normalized space and skip the normalizer.
    return_normalized_actions: bool = False
    # Cameras in the order they are concatenated, each of image_size (H, W).
    image_keys: tuple[str, ...] = UMI_CAMERAS
    image_size: tuple[int, int] = (384, 384)
    # Filled from the expert config.json.
    expert_subdir: str = ""
    state_dim: int = 0
    action_dim: int = 0
    output_action_dim: int = 0
    action_horizon: int = 0
    default_num_inference_steps: int = 0
    num_backbone_layers: int = 0
    max_instruction_tokens: int = MAX_INSTRUCTION_TOKENS

    def validate_server_args(self, server_args: Any) -> None:
        s = server_args
        if (
            s.num_gpus != 1
            or s.disagg_role != "monolithic"
            or s.enable_cfg_parallel
            or any(
                n not in (None, 1)
                for n in (s.tp_size, s.sp_degree, s.pp_size, s.dp_size)
            )
        ):
            raise ValueError("RDT2 requires monolithic inference on one GPU")
        if (
            self.dit_precision not in ("bf16", "fp32")
            or self.enable_autocast
            or s.quantization
        ):
            raise ValueError(
                "RDT2 supports BF16 or FP32 weights with autocast disabled"
            )
        if (
            s.dit_cpu_offload
            or s.dit_layerwise_offload
            or s.image_encoder_cpu_offload
            or s.text_encoder_cpu_offload
            or s.enable_torch_compile
        ):
            raise ValueError(
                "RDT2 requires resident GPU weights and torch.compile disabled"
            )
        # Single-file overrides move to component_weights_paths, where nothing
        # reads them; the normalizer is not a component.
        for paths in (s.component_paths, s.component_weights_paths):
            if "normalizer" in paths:
                raise ValueError(
                    "Set the RDT2 action normalizer with normalizer_path in "
                    "--pipeline-config-path, not --component-paths.normalizer"
                )
        if "vlm" in s.component_weights_paths:
            raise ValueError("--component-paths.vlm must name a folder or Hub repo")
        config, self.expert_subdir = read_expert_config(
            server_args.model_path, server_args.revision
        )
        rdt = config["rdt"]
        layers = config["selected_layers"]
        if (
            config["act_adaptor"] != "mlp3x_silu"
            or config["state_adaptor"] != "mlp3x_silu"
            or config.get("lang_adaptor") is not None
            or config.get("img_adaptor") is not None
            or config.get("img_pos_emb_config") is not None
            or [tuple(x) for x in config["act_pos_emb_config"]]
            != [
                ("action", config["pred_horizon"]),
                ("register", rdt["num_register_tokens"]),
            ]
            or layers != list(range(len(layers)))
            or len(layers) != rdt["depth"]
            or rdt["hidden_size"] // rdt["num_heads"] != 128
        ):
            raise ValueError(
                "Unsupported RDT2 expert: expected MLP adaptors, no image adaptor "
                "and one cross-attention layer per backbone layer 0..depth-1"
            )
        self.state_dim = config["state_dim"]
        self.action_dim = self.output_action_dim = config["action_dim"]
        self.action_horizon = config["pred_horizon"]
        self.default_num_inference_steps = config["noise_scheduler"][
            "num_inference_timesteps"
        ]
        self.num_backbone_layers = len(layers)
        self.image_keys = tuple(self.image_keys)
        self.image_size = tuple(self.image_size)
        if (
            not self.image_keys
            or len(set(self.image_keys)) != len(self.image_keys)
            or not all(isinstance(k, str) and k for k in self.image_keys)
            or len(self.image_size) != 2
            or not all(type(n) is int and n > 0 for n in self.image_size)
        ):
            raise ValueError(
                "RDT2 image_keys must be unique camera names and image_size (H, W)"
            )

    def resolved_processor_revision(self) -> str | None:
        if self.processor_revision is None and self.processor_path == (
            QWEN2_5_VL_PROCESSOR_ID
        ):
            return QWEN2_5_VL_PROCESSOR_REVISION
        return self.processor_revision

    def supports_openpi_endpoint(self) -> bool:
        return True

    def supports_dynamic_batching(self):
        return True

    def supports_native_grouped_requests(self):
        return True

    def estimate_request_cost(self, batch) -> float:
        return float(self.action_horizon * self.action_dim * batch.num_inference_steps)

    def action_metadata(self, server_args: Any) -> dict[str, Any]:
        return {
            "object": "action.metadata",
            "model": server_args.served_model_name,
            "model_path": server_args.model_path,
            "policy_family": "rdt2",
            "input": {
                "state_dim": self.state_dim,
                "state_normalized": False,
                "image_keys": list(self.image_keys),
                "required_image_count": len(self.image_keys),
                "image_size": list(self.image_size),
            },
            "output": {
                "action_type": "continuous",
                "action_dim": self.output_action_dim,
                "padded_action_dim": self.action_dim,
                "action_horizon": self.action_horizon,
                "normalized": self.return_normalized_actions,
                "dtype": "float32",
            },
            "runtime": {
                "materialize_dtype": self.dit_precision,
                "enable_autocast": self.enable_autocast,
            },
            "defaults": {"num_inference_steps": self.default_num_inference_steps},
            "capabilities": {
                "realtime_websocket": True,
                "openpi_websocket": True,
                "cuda_graph": self.enable_action_cuda_graph,
                "batch_inputs": False,
                "multiple_candidates": False,
            },
        }


def register():
    from sglang.multimodal_gen.configs.sample import RDT2SamplingParams
    from sglang.multimodal_gen.registry import (
        KNOWN_NON_DIFFUSERS_DIFFUSION_MODEL_PATTERNS,
        register_configs,
    )

    register_configs(
        sampling_param_cls=RDT2SamplingParams,
        pipeline_config_cls=RDT2PipelineConfig,
        hf_model_paths=RDT2_HF_PATHS,
        model_detectors=[lambda name: name.lower() == "rdt2pipeline"],
    )
    for path in RDT2_HF_PATHS:
        KNOWN_NON_DIFFUSERS_DIFFUSION_MODEL_PATTERNS[path.lower()] = "RDT2Pipeline"
