# SPDX-License-Identifier: Apache-2.0
"""Load and execute an RDT2 backbone and RDT2-FM action expert."""

from __future__ import annotations

import functools
import json
import re
from pathlib import Path

import torch
from torch import nn
from transformers import AutoConfig

from sglang.multimodal_gen.runtime.loader.utils import (
    finalize_loaded_model,
    initialize_model,
)
from sglang.multimodal_gen.runtime.loader.weight_utils import (
    pt_weights_iterator,
    safetensors_weights_iterator,
)
from sglang.multimodal_gen.runtime.models.encoders.qwen2_5vl import (
    load_qwen2_5_vl_weights,
)
from sglang.multimodal_gen.runtime.models.vlas.rdt2_core import (
    ExpertConfig,
    KVOnlyDecoderLayer,
    RDT2ActionExpert,
    RDT2Backbone,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

_LAYER = re.compile(r"model\.layers\.(\d+)\.")


def _release_backbone_name(name: str) -> str:
    """Map transformers>=4.52 Qwen2.5-VL names back to the release layout."""
    if name.startswith("model.language_model."):
        return "model." + name.removeprefix("model.language_model.")
    if name.startswith("model.visual."):
        return name.removeprefix("model.")
    return name


def backbone_weight_used(name: str, num_layers: int) -> bool:
    """Whether the expert needs this backbone tensor (release or newer naming)."""
    name = _release_backbone_name(name)
    layer = _LAYER.match(name)
    if layer is not None:
        index = int(layer.group(1))
        # The deepest layer contributes only its post-RoPE K/V.
        deepest = f"model.layers.{index}." if index == num_layers - 1 else None
        return index < num_layers and not (
            deepest is not None
            and name.startswith(
                tuple(deepest + part + "." for part in KVOnlyDecoderLayer.UNUSED)
            )
        )
    # The LM head only serves token generation.
    return not name.startswith("lm_head.")


def backbone_shards(index_file: Path, num_layers: int) -> list[str]:
    """Shard files of a safetensors index that hold tensors the expert uses."""
    weight_map = json.loads(index_file.read_bytes())["weight_map"]
    return sorted(
        {
            shard
            for name, shard in weight_map.items()
            if backbone_weight_used(name, num_layers)
        }
    )


def _load_backbone(backbone: RDT2Backbone, weights_dir: Path, num_layers: int):
    index = weights_dir / "model.safetensors.index.json"
    if index.is_file():
        files = [
            str(weights_dir / shard) for shard in backbone_shards(index, num_layers)
        ]
    else:
        files = sorted(str(f) for f in weights_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"No RDT2 backbone safetensors in {weights_dir}")
    weights = (
        (_release_backbone_name(name), tensor)
        for name, tensor in safetensors_weights_iterator(
            files, key_filter=lambda name: backbone_weight_used(name, num_layers)
        )
    )
    loaded = load_qwen2_5_vl_weights(backbone, weights, load_vision=True)
    missing = {name for name, _ in backbone.named_parameters()} - loaded
    if missing:
        raise ValueError(f"RDT2 backbone weights are missing {sorted(missing)}")


def _expert_weights(expert_dir: Path) -> dict[str, torch.Tensor]:
    # Like the release's hub mixin, prefer safetensors over the pickled .bin,
    # which is read with weights_only=True.
    safetensors_file = expert_dir / "model.safetensors"
    if safetensors_file.is_file():
        return dict(safetensors_weights_iterator([str(safetensors_file)]))
    bin_file = expert_dir / "pytorch_model.bin"
    if bin_file.is_file():
        return dict(pt_weights_iterator([str(bin_file)]))
    raise FileNotFoundError(
        f"No RDT2 expert model.safetensors or pytorch_model.bin in {expert_dir}"
    )


def _load_expert(expert: RDT2ActionExpert, expert_dir: Path, dtype: torch.dtype):
    state = _expert_weights(expert_dir)
    expected = set(expert.state_dict())
    unused = {
        name
        for name in state
        if name.startswith("model.blocks.")
        and name.split(".", 3)[3] in RDT2ActionExpert.UNUSED_WEIGHTS
    }
    missing = expected - state.keys()
    unexpected = state.keys() - expected - unused
    if missing or unexpected:
        raise ValueError(
            f"Incompatible RDT2 expert weights: missing={sorted(missing)}, "
            f"unexpected={sorted(unexpected)}"
        )
    expert.load_state_dict(
        {name: state[name].to(dtype) for name in expected}, strict=True, assign=True
    )


class RDT2Policy(nn.Module):
    def __init__(self, backbone_config, expert_config: ExpertConfig, num_layers: int):
        super().__init__()
        self.backbone = RDT2Backbone(backbone_config, num_layers)
        self.expert = RDT2ActionExpert(expert_config)
        self.action_graph = None
        # The step count captured in a CUDA graph; other counts run eagerly.
        self.graph_num_steps = None

    @classmethod
    def from_pretrained(
        cls,
        *,
        expert_dir: Path,
        expert_config: dict,
        backbone_dir: Path,
        device: torch.device,
        dtype: torch.dtype,
        enable_action_cuda_graph: bool,
    ) -> RDT2Policy:
        if dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"RDT2 supports BF16 and FP32, received {dtype}")
        backbone_config = AutoConfig.from_pretrained(backbone_dir)
        if backbone_config.model_type != "qwen2_5_vl":
            raise ValueError(f"{backbone_dir} is not a Qwen2.5-VL backbone")
        expert = ExpertConfig.from_release(expert_config)
        text = backbone_config.text_config
        if (
            text.hidden_size // text.num_attention_heads
            != expert.hidden_size // expert.num_heads
            or expert.num_heads % text.num_key_value_heads
        ):
            raise ValueError(
                f"RDT2 expert head dim {expert.hidden_size // expert.num_heads} and "
                f"{expert.num_heads} heads cannot attend to the backbone's "
                f"{text.num_key_value_heads} K/V heads of dim "
                f"{text.hidden_size // text.num_attention_heads}"
            )
        num_layers = len(expert_config["selected_layers"])
        # Rotary tables are built on the CPU, as in the release loader.
        model = initialize_model(
            cls,
            {
                "backbone_config": backbone_config,
                "expert_config": expert,
                "num_layers": num_layers,
            },
            dtype,
            torch.device("cpu"),
        )
        _load_backbone(model.backbone, backbone_dir, num_layers)
        _load_expert(model.expert, expert_dir, dtype)
        # Parameters already have the requested dtype; FP32 rotary buffers stay FP32.
        model.to(device=device)
        model = finalize_loaded_model(model)
        model.graph_num_steps = expert_config["noise_scheduler"][
            "num_inference_timesteps"
        ]
        if enable_action_cuda_graph and torch.device(device).type == "cuda":
            from sglang.multimodal_gen.runtime.vla.cuda_graph import (
                VLATensorGraphRunner,
            )

            # Keyed by batch size and prompt length; prompts rarely vary
            # within one deployment, so a small LRU suffices.
            model.action_graph = VLATensorGraphRunner(
                "RDT2 action", enabled=True, max_entries=8
            )
        return model

    @property
    def dtype(self) -> torch.dtype:
        return self.expert.model.x_pos_emb.dtype

    @property
    def device(self) -> torch.device:
        return self.expert.model.x_pos_emb.device

    def make_noise(self, noise, seed: int) -> torch.Tensor:
        c = self.expert.config
        shape = (c.horizon, c.action_dim)
        if noise is None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
            return torch.randn(
                shape, generator=generator, device=self.device, dtype=self.dtype
            )
        noise = torch.as_tensor(noise)
        if noise.shape != shape or not noise.isfinite().all():
            raise ValueError(f"RDT2 noise must be finite with shape {shape}")
        return noise.to(device=self.device, dtype=self.dtype)

    def _sample(self, num_steps, state, noise, mask, *kv):
        pairs = list(zip(kv[::2], kv[1::2], strict=True))
        return (self.expert.sample(state, noise, pairs, mask, num_steps),)

    @torch.inference_mode()
    def encode_prefix(self, observation: dict[str, torch.Tensor]):
        device = self.device
        kv = self.backbone(
            input_ids=observation["input_ids"].to(device),
            attention_mask=observation["attention_mask"].to(device),
            pixel_values=observation["pixel_values"].to(device, self.dtype),
            image_grid_thw=observation["image_grid_thw"].to(device),
        )
        return kv, observation["attention_mask"].to(device, torch.bool)

    @torch.inference_mode()
    def predict(
        self,
        observation: dict[str, torch.Tensor],
        noise: torch.Tensor,
        *,
        num_steps: int,
        enable_cuda_graph: bool = True,
    ) -> torch.Tensor:
        """Normalized action chunks [batch, horizon, action_dim] in FP32."""
        if type(num_steps) is not int or num_steps < 1:
            raise ValueError("num_steps must be a positive integer")
        kv, mask = self.encode_prefix(observation)
        state = observation["state"].to(self.device, self.dtype)
        inputs = (state, noise, mask, *(t for pair in kv for t in pair))
        sample = functools.partial(self._sample, num_steps)
        # Graphs unroll the step loop; only the release's step count is captured.
        if (
            enable_cuda_graph
            and self.action_graph is not None
            and num_steps == self.graph_num_steps
        ):
            actions = self.action_graph.run(sample, inputs, key=num_steps)[0]
        else:
            actions = sample(*inputs)[0]
        # Graph replay overwrites its output buffer; the copy owns the chunk.
        return actions.to(torch.float32, copy=True)
