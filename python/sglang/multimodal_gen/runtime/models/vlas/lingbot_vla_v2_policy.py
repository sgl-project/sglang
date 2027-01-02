# SPDX-License-Identifier: Apache-2.0
"""Load and execute the original Robbyant LingBot-VLA-2.0 raw sharded weights."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch
import yaml
from huggingface_hub import constants as hub_constants
from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch import nn
from transformers import AutoConfig

from sglang.kernels import PlatformInfo, select_kernel
from sglang.multimodal_gen.configs.pipeline_configs.lingbot_vla_v2 import (
    LINGBOT_VLA2_HF_PATHS,
    QWEN3_VL_MODEL_ID,
    QWEN3_VL_REVISION,
    ROBOTWIN_REPO,
    ROBOTWIN_SUBDIR,
    local_checkpoint_layout,
)
from sglang.multimodal_gen.configs.sample.sampling_params import normalize_quality
from sglang.multimodal_gen.runtime.loader.utils import initialize_model
from sglang.multimodal_gen.runtime.models.vlas.lingbot_vla_v2_core import (
    ActionModel,
    ExpertConfig,
    PrefixModel,
    _PackedKVCache,
    is_lingbot_vla_fast_device,
    lingbot_vla_prefix_runtime,
)


def _raw_name(name: str) -> str:
    if name.startswith("prefix_model.qwen."):
        return name.replace(
            "prefix_model.qwen.", "model.qwenvl_with_expert.qwenvl.model.", 1
        )
    if name.startswith(("action_model.layers.", "action_model.norm.")):
        return name.replace(
            "action_model.", "model.qwenvl_with_expert.qwen_expert.model.", 1
        )
    return "model." + name.split(".", 1)[1]


# The four distillation decoder heads are supervised during training only. All
# their query embeddings and shared query projections participate in inference.
_TRAINING_HEADS = tuple(
    f"model.{name}_align_head."
    for name in ("depth", "future_depth", "current_video", "future_video")
)


def _load_weights(model, weights_dir: Path, *, dtype=torch.float32, device="cpu"):
    """Stream original FP32 shards into the resident model in its requested precision."""
    if dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"LingBot-VLA-2.0 supports torch.bfloat16 and torch.float32, received {dtype}"
        )
    index = json.loads((weights_dir / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    expected = {_raw_name(k): k for k in model.state_dict()}
    missing = expected.keys() - index.keys()
    unexpected = [
        k for k in index if k not in expected and not k.startswith(_TRAINING_HEADS)
    ]
    if missing or unexpected:
        raise ValueError(
            f"Incompatible LingBot-VLA-2.0 weight index: missing={sorted(missing)}, unexpected={unexpected}"
        )
    by_shard = defaultdict(set)
    for raw, shard in index.items():
        if Path(shard).name != shard:
            raise ValueError(f"Invalid checkpoint shard name: {shard}")
        by_shard[shard].add(raw)
    for shard, indexed in by_shard.items():
        with safe_open(weights_dir / shard, framework="pt", device="cpu") as f:
            if set(f.keys()) != indexed:
                raise ValueError(f"{shard} tensors differ from the weight index")
            state = {}
            for raw in sorted(indexed & expected.keys()):
                tensor = f.get_tensor(raw)
                if tensor.dtype != torch.float32:
                    raise ValueError(
                        f"{raw} has {tensor.dtype}, expected original FP32 weights"
                    )
                name = expected[raw]
                # The published loader copies into the two BF16 Qwen backbones
                # before converting the full policy to its inference dtype.
                # The action MoE and adaptive norms are installed separately in FP32.
                qwen_weight = (
                    name.startswith("prefix_model.qwen.language_model.")
                    or name == "action_model.norm.weight"
                    or (
                        name.startswith("action_model.layers.")
                        and ".self_attn." in name
                    )
                )
                load_dtype = torch.bfloat16 if qwen_weight else dtype
                state[name] = tensor.to(device=device, dtype=load_dtype).to(dtype)
            model.load_state_dict(state, strict=False, assign=True)
        del state
    if any(param.is_meta for param in model.parameters()):
        raise RuntimeError("LingBot-VLA-2.0 weights left unmaterialized parameters")
    # All checkpoint tensors are resident. The original policy.to(dtype) also
    # casts its nonpersistent vision and language RoPE frequencies.
    model.to(device=device, dtype=dtype)


def _release_path(model_path, revision):
    folder = Path(model_path).expanduser()
    if folder.is_dir():
        return local_checkpoint_layout(folder)
    repo = str(model_path).lower()
    if repo not in LINGBOT_VLA2_HF_PATHS:
        raise ValueError(f"Unknown LingBot-VLA-2.0 checkpoint: {model_path}")
    prefix = ROBOTWIN_SUBDIR + "/" if repo == ROBOTWIN_REPO else ""
    patterns = [
        prefix + "config.json",
        prefix + "model.safetensors.index.json",
        prefix + "model-*.safetensors",
    ]
    if prefix:
        patterns.append("lingbotvla_cli.yaml")
    return local_checkpoint_layout(
        Path(
            snapshot_download(
                repo,
                revision=revision,
                allow_patterns=patterns,
                local_files_only=hub_constants.HF_HUB_OFFLINE,
            )
        )
    )


def _expert_config(recipe):
    if recipe is None:
        return ExpertConfig()
    raw = yaml.safe_load(recipe.read_text())
    model = {**raw["model"], **raw["train"]}
    align = model["align_params"]
    # Both official releases use the same shared current/future query layout.
    if (
        not model["vlm_causal"]
        or model["router_activation"] != "sigmoid"
        or model["use_shared_expert_gate"]
        or align["depth"]["block_future_depth_to_action"]
        or align["video"]["block_suffix_to_future_video"]
    ):
        raise ValueError(
            "Unsupported LingBot-VLA-2.0 attention, routing or distillation recipe"
        )
    return ExpertConfig(
        width=model.get("expert_hidden_size", 768),
        action_dim=model["max_action_dim"],
        experts=model["token_num_experts"],
        top_k=model["token_top_k"],
        expert_size=model["token_moe_intermediate_size"],
        shared_size=model["token_shared_intermediate_size"],
        route_scale=model["routed_scaling_factor"],
        query_tokens=align["num_task_tokens"],
        align_tokens=align["depth"]["num_backbone_tokens"],
    )


class LingbotVlaV2Policy(nn.Module):
    def __init__(self, qwen_config, expert, device):
        super().__init__()
        self.prefix_model = PrefixModel(qwen_config, expert)
        self.action_model = ActionModel(qwen_config, expert)
        self.device = torch.device(device)
        self.action_dim = expert.action_dim
        self.action_graph = None
        self.grouped_action_graph = None
        self.prefix_graph = None
        self.grouped_prefix_graph = None

    @classmethod
    def from_pretrained(
        cls,
        model_path: str,
        *,
        revision: str | None,
        device: torch.device | str,
        inputs_normalized: bool,
        dtype: torch.dtype = torch.bfloat16,
        enable_action_cuda_graph: bool = False,
    ):
        weights_dir, recipe = _release_path(model_path, revision)
        robotwin = recipe is not None
        if inputs_normalized == robotwin:
            raise ValueError(
                f"This checkpoint requires inputs_normalized={str(not robotwin).lower()}"
            )
        config = AutoConfig.from_pretrained(
            QWEN3_VL_MODEL_ID, revision=QWEN3_VL_REVISION
        )
        config._attn_implementation = "eager"
        config.text_config.dtype = config.vision_config.dtype = dtype
        expert = replace(_expert_config(recipe), is_robotwin=robotwin)
        if torch.device(device).type == "cuda" and torch.version.cuda is not None:
            platform = PlatformInfo("cuda", *torch.cuda.get_device_capability(device))
            expert = replace(
                expert,
                release_cuda_experts=select_kernel(
                    "diffusion.lingbot_vla_routed_experts"
                ).is_available(platform),
                release_cuda_norm=not robotwin,
            )
        with torch.inference_mode(False):
            # Construct the RoPE buffers on CPU before assigning the original shards.
            model = initialize_model(
                cls,
                {
                    "qwen_config": config,
                    "expert": expert,
                    "device": device,
                },
                dtype,
                torch.device("cpu"),
            )
            _load_weights(model, weights_dir, dtype=dtype, device=device)
        if torch.device(device).type == "cuda":
            if enable_action_cuda_graph and (robotwin or expert.release_cuda_experts):
                from sglang.multimodal_gen.runtime.vla.cuda_graph import (
                    VLATensorGraphRunner,
                )

                model.action_graph = VLATensorGraphRunner(
                    "LingBot action", enabled=True, max_entries=1
                )
                model.grouped_action_graph = VLATensorGraphRunner(
                    "LingBot grouped action", enabled=True, max_entries=2
                )
                if (
                    not robotwin
                    and dtype == torch.bfloat16
                    and is_lingbot_vla_fast_device(device)
                ):
                    model.prefix_graph = VLATensorGraphRunner(
                        "LingBot prefix", enabled=True, max_entries=1
                    )
                    model.grouped_prefix_graph = VLATensorGraphRunner(
                        "LingBot grouped prefix", enabled=True, max_entries=2
                    )
        return model.requires_grad_(False).eval()

    def _denoise_ten_steps(
        self, state, noise, mask, offset, *cache, quality="lossless"
    ):
        kv = zip(cache[::2], cache[1::2], strict=True)
        return (
            self.action_model(state, noise, (tuple(kv), mask, offset), 10, quality),
        )

    def _denoise_ten_steps_packed(
        self, state, noise, mask, offset, k_all, v_all, quality="lossless"
    ):
        return (
            self.action_model(
                state,
                noise,
                (_PackedKVCache(k_all, v_all), mask, offset),
                10,
                quality,
            ),
        )

    @torch.inference_mode()
    def predict(
        self,
        observation: dict[str, torch.Tensor],
        *,
        noise,
        seed: int,
        num_steps: int,
        quality: str = "lossless",
        enable_cuda_graph: bool = True,
    ) -> torch.Tensor:
        return self._predict(
            observation,
            self._noise(noise, seed)[None],
            num_steps,
            quality,
            self.action_graph if enable_cuda_graph else None,
            self.prefix_graph if enable_cuda_graph else None,
        )[0]

    @torch.inference_mode()
    def predict_grouped(
        self,
        observations,
        noises,
        seeds,
        num_steps,
        *,
        quality="lossless",
        enable_cuda_graph=True,
    ):
        observation = {
            k: torch.cat([obs[k] for obs in observations]) for k in observations[0]
        }
        noise = torch.stack(
            [self._noise(n, seed) for n, seed in zip(noises, seeds, strict=True)]
        )
        # Bound graph residency independently of the server's batch size cap.
        graph = (
            self.grouped_action_graph
            if enable_cuda_graph and len(seeds) in (2, 4)
            else None
        )
        prefix_graph = (
            self.grouped_prefix_graph
            if enable_cuda_graph and len(seeds) in (2, 4)
            else None
        )
        return self._predict(
            observation, noise, num_steps, quality, graph, prefix_graph
        )

    def _noise(self, noise, seed):
        dtype = self.action_model.state_proj.weight.dtype
        shape = (50, self.action_dim)
        if noise is None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
            noise = torch.randn(
                shape, device=self.device, dtype=dtype, generator=generator
            )
        else:
            # Validate client noise before uploading it to avoid a GPU sync.
            noise = (
                noise.to(dtype=dtype)
                if isinstance(noise, torch.Tensor)
                else torch.tensor(noise, dtype=dtype, device="cpu")
            )
            if noise.shape != shape or not noise.isfinite().all():
                raise ValueError(f"noise requires finite values shaped {shape}")
            noise = noise.to(self.device)
        return noise

    def _predict(
        self, observation, noise, num_steps, quality, graph, prefix_graph=None
    ):
        if type(num_steps) is not int or num_steps < 1:
            raise ValueError("num_steps must be a positive integer")
        quality = normalize_quality(quality)
        dtype = noise.dtype
        grid_thw_raw = observation.get("image_grid_thw")
        grid_thw_key = (
            tuple(int(v) for v in grid_thw_raw.reshape(-1).tolist())
            if isinstance(grid_thw_raw, torch.Tensor)
            and grid_thw_raw.device.type == "cpu"
            else None
        )
        with torch.autocast(self.device.type, enabled=False):
            obs = {
                k: v.to(
                    device=self.device,
                    dtype=dtype if v.is_floating_point() else v.dtype,
                )
                for k, v in observation.items()
            }
            state = obs.pop("state")
            with lingbot_vla_prefix_runtime(prefix_graph, grid_thw_key):
                prefix = self.prefix_model(**obs, quality=quality)
            if graph is not None and num_steps == 10:
                kv, mask, offset = prefix
                if isinstance(kv, _PackedKVCache):
                    inputs = (state, noise, mask, offset, kv.k_all, kv.v_all)
                    denoise = partial(self._denoise_ten_steps_packed, quality=quality)
                else:
                    inputs = (
                        state,
                        noise,
                        mask,
                        offset,
                        *(t for pair in kv for t in pair),
                    )
                    denoise = partial(self._denoise_ten_steps, quality=quality)
                # Graph replay overwrites its output. Own the returned action chunk.
                actions = graph.run(denoise, inputs, key=quality)[0].clone()
            else:
                actions = self.action_model(state, noise, prefix, num_steps, quality)
        return actions
