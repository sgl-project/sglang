# SPDX-License-Identifier: Apache-2.0
"""Load and execute the original Robbyant LingBot-VLA-2.0 raw sharded weights."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import replace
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
from sglang.multimodal_gen.runtime.loader.utils import initialize_model
from sglang.multimodal_gen.runtime.models.vlas.lingbot_vla_v2_core import (
    ActionModel,
    ExpertConfig,
    PrefixModel,
    resolve_tp_group,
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


def _load_weights(
    model, weights_dir: Path, *, dtype=torch.float32, device="cpu", tp_group=None
):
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
                view = f.get_slice(raw)
                if view.get_dtype() != "F32":
                    raise ValueError(
                        f"{raw} has {view.get_dtype()}, expected original FP32 weights"
                    )
                name = expected[raw]
                parent_name, attr = name.rsplit(".", 1)
                resident = getattr(model.get_submodule(parent_name), attr)
                dim = getattr(resident, "lingbot_tp_dim", None)
                source_shape = tuple(view.get_shape())
                expected_shape = list(resident.shape)
                if dim is not None:
                    expected_shape[dim] *= tp_group.world_size
                if tuple(expected_shape) != source_shape:
                    raise ValueError(
                        f"{raw} size mismatch: expected {tuple(expected_shape)}, got {source_shape}"
                    )
                if dim is None:
                    tensor = f.get_tensor(raw)
                else:
                    from sglang.multimodal_gen.runtime.loader.rank_local_checkpoint import (
                        SafetensorsSource,
                        read_tp_local_tensor,
                    )

                    source = SafetensorsSource(
                        shard, raw, source_shape, "F32", None, None
                    )
                    tensor = read_tp_local_tensor(
                        [source],
                        {shard: f},
                        dim,
                        tp_group.rank_in_group,
                        tp_group.world_size,
                    )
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
                tensor = tensor.to(device=device, dtype=load_dtype).to(dtype)
                if dim is not None:
                    # assign=True replaces the Parameter. Keep the parallel
                    # layer's loading metadata for subsequent reloads.
                    tensor = nn.Parameter(tensor, requires_grad=resident.requires_grad)
                    tensor.__dict__.update(resident.__dict__)
                state[name] = tensor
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
    def __init__(self, qwen_config, expert, device, tp_size=1):
        super().__init__()
        self.tp_group = resolve_tp_group(qwen_config, expert, tp_size)
        self.prefix_model = PrefixModel(qwen_config, expert, group=self.tp_group)
        self.action_model = ActionModel(qwen_config, expert, group=self.tp_group)
        self.device = torch.device(device)
        self.action_dim = expert.action_dim
        self.action_graph = None
        self.grouped_action_graph = None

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
        tp_size: int = 1,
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
        expert = _expert_config(recipe)
        if (
            not robotwin
            and torch.device(device).type == "cuda"
            and torch.version.cuda is not None
        ):
            platform = PlatformInfo("cuda", *torch.cuda.get_device_capability(device))
            expert = replace(
                expert,
                release_cuda_experts=select_kernel(
                    "diffusion.lingbot_vla_routed_experts"
                ).is_available(platform),
                release_cuda_norm=True,
            )
        with torch.inference_mode(False):
            # Construct the RoPE buffers on CPU before assigning the original shards.
            model = initialize_model(
                cls,
                {
                    "qwen_config": config,
                    "expert": expert,
                    "device": device,
                    "tp_size": tp_size,
                },
                dtype,
                torch.device("cpu"),
            )
            tp_group = model.tp_group if tp_size > 1 else None
            _load_weights(
                model, weights_dir, dtype=dtype, device=device, tp_group=tp_group
            )
        if torch.device(device).type == "cuda":
            if robotwin:
                for layer in model.action_model.layers:
                    layer.mlp.use_batched_experts = True
            if enable_action_cuda_graph and (robotwin or expert.release_cuda_experts):
                from sglang.multimodal_gen.runtime.vla.cuda_graph import (
                    VLATensorGraphRunner,
                )

                model.action_graph = VLATensorGraphRunner(
                    "LingBot action", enabled=True, max_entries=1, tp_group=tp_group
                )
                model.grouped_action_graph = VLATensorGraphRunner(
                    "LingBot grouped action",
                    enabled=True,
                    max_entries=2,
                    tp_group=tp_group,
                )
        return model.requires_grad_(False).eval()

    def release_cuda_graphs(self) -> None:
        # Sleep/wake migrates the weights captured at their original addresses.
        for graph in (self.action_graph, self.grouped_action_graph):
            if graph is not None:
                graph.clear()

    def _denoise_ten_steps(self, state, noise, mask, offset, *cache):
        kv = zip(cache[::2], cache[1::2], strict=True)
        return (self.action_model(state, noise, (tuple(kv), mask, offset), 10),)

    @torch.inference_mode()
    def predict(
        self,
        observation: dict[str, torch.Tensor],
        *,
        noise,
        seed: int,
        num_steps: int,
        enable_cuda_graph: bool = True,
    ) -> torch.Tensor:
        return self._predict(
            observation,
            self._noise(noise, seed)[None],
            num_steps,
            self.action_graph if enable_cuda_graph else None,
        )[0]

    @torch.inference_mode()
    def predict_grouped(
        self, observations, noises, seeds, num_steps, *, enable_cuda_graph=True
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
        return self._predict(observation, noise, num_steps, graph)

    def _noise(self, noise, seed):
        dtype = self.action_model.state_proj.weight.dtype
        shape = (50, self.action_dim)
        if noise is None:
            if self.tp_group is None or self.tp_group.is_first_rank:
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
        if self.tp_group is not None and not self.tp_group.is_first_rank:
            # Receive into our own buffer so broadcast cannot overwrite client input.
            return torch.empty(shape, device=self.device, dtype=dtype)
        return noise.to(self.device)

    def _predict(self, observation, noise, num_steps, graph):
        if type(num_steps) is not int or num_steps < 1:
            raise ValueError("num_steps must be a positive integer")
        if self.tp_group is not None:
            # Rank zero supplies the full batch of independent noise trajectories.
            noise = self.tp_group.broadcast(noise.contiguous())
        dtype = noise.dtype
        with torch.autocast(self.device.type, enabled=False):
            obs = {
                k: v.to(
                    device=self.device,
                    dtype=dtype if v.is_floating_point() else v.dtype,
                )
                for k, v in observation.items()
            }
            state = obs.pop("state")
            prefix = self.prefix_model(**obs)
            if graph is not None and num_steps == 10:
                kv, mask, offset = prefix
                inputs = (
                    state,
                    noise,
                    mask,
                    offset,
                    *(t for pair in kv for t in pair),
                )
                # Graph replay overwrites its output. Own the returned action chunk.
                actions = graph.run(self._denoise_ten_steps, inputs)[0].clone()
            else:
                actions = self.action_model(state, noise, prefix, num_steps)
        return actions
