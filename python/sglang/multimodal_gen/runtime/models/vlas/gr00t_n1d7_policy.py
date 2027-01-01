# SPDX-License-Identifier: Apache-2.0
"""GR00T N1.7 policy: truncated Qwen3-VL backbone plus the flow-matching action head."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import msgspec
import torch
from safetensors import safe_open
from torch import nn
from transformers import Qwen3VLConfig

from sglang.multimodal_gen.configs.pipeline_configs.gr00t_n1d7 import (
    Gr00tN1d7PipelineConfig,
)
from sglang.multimodal_gen.runtime.loader.utils import (
    finalize_loaded_model,
    set_default_torch_dtype,
    skip_init_modules,
)
from sglang.multimodal_gen.runtime.loader.weight_utils import default_weight_loader
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.encoders.qwen3vl import Qwen3VLModel
from sglang.multimodal_gen.runtime.models.encoders.qwen3vl_text import (
    SrtTextWeightLoader,
)
from sglang.multimodal_gen.runtime.models.vlas.gr00t_n1d7_core import Gr00tActionHead
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.vla.cuda_graph import VLATensorGraphRunner
from sglang.multimodal_gen.runtime.vla.gr00t_n1d7.processor import Gr00tModelInputs

logger = init_logger(__name__)

# Checkpoint key prefix of each module; the names below it match the module's own.
_ACTION_HEAD_PREFIX = "action_head."
_BACKBONE_PREFIX = "backbone.model.model."
# The language-model head is never run: the action head reads hidden states.
_UNUSED_PREFIXES = ("backbone.model.lm_head.",)

_DTYPES = {
    "bf16": torch.bfloat16,
    "bfloat16": torch.bfloat16,
    "fp32": torch.float32,
    "float32": torch.float32,
}


def _materialize_dtype(name: str) -> torch.dtype:
    if name not in _DTYPES:
        raise ValueError(
            f"materialize_dtype must be one of {sorted(_DTYPES)}, got {name!r}"
        )
    return _DTYPES[name]


class Gr00tBackboneFeatures(msgspec.Struct):
    # [B, S, backbone_embedding_dim]
    features: torch.Tensor
    # [B, S] bool; False on padding.
    attention_mask: torch.Tensor
    # [B, S] bool; True on image tokens.
    image_mask: torch.Tensor


def _build_backbone(*, backbone_dir: Path, num_layers: int) -> nn.Module:
    backbone_config = Qwen3VLConfig.from_pretrained(str(backbone_dir))
    # The checkpoint stores only the layers below the one the action head reads.
    backbone_config.text_config.num_hidden_layers = num_layers
    return Qwen3VLModel(backbone_config)


def _load_backbone_weights(
    backbone: nn.Module, backbone_state: dict[str, torch.Tensor]
) -> None:
    params = dict(backbone.named_parameters(remove_duplicate=False))
    load_text = SrtTextWeightLoader(params)
    loaded: set[str] = set()
    for name, weight in backbone_state.items():
        if name.startswith("language_model."):
            # None until every q/k/v or gate/up shard of the fused projection is in.
            loaded.add(load_text(name, weight))
            continue
        name = name.replace(".attn.qkv.", ".attn.qkv_proj.")
        param = params.get(name)
        if param is None:
            raise KeyError(f"Unexpected GR00T backbone weight: {name}")
        weight_loader = getattr(param, "weight_loader", default_weight_loader)
        weight_loader(param, weight.to(param.dtype))
        loaded.add(name)
    missing = params.keys() - loaded
    if missing:
        raise KeyError(f"GR00T backbone weights missing: {sorted(missing)[:5]}")


def _split_checkpoint(
    *, checkpoint_dir: Path
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    shards = sorted(checkpoint_dir.glob("model-*.safetensors")) or sorted(
        checkpoint_dir.glob("model.safetensors")
    )
    if not shards:
        raise FileNotFoundError(f"No model*.safetensors under {checkpoint_dir}")
    action_head_state, backbone_state, unknown = {}, {}, []
    for shard in shards:
        # CPU: tensors loaded on the device would hold a second backbone next to its parameters.
        with safe_open(str(shard), framework="pt", device="cpu") as tensors:
            for key in tensors.keys():
                if key.startswith(_ACTION_HEAD_PREFIX):
                    action_head_state[key[len(_ACTION_HEAD_PREFIX) :]] = (
                        tensors.get_tensor(key)
                    )
                elif key.startswith(_BACKBONE_PREFIX):
                    backbone_state[key[len(_BACKBONE_PREFIX) :]] = tensors.get_tensor(
                        key
                    )
                elif not key.startswith(_UNUSED_PREFIXES):
                    unknown.append(key)
    if unknown:
        raise ValueError(
            f"Unrecognized GR00T checkpoint keys, e.g. {sorted(unknown)[:5]}"
        )
    return action_head_state, backbone_state


class Gr00tN1d7PolicyModel(nn.Module):
    def __init__(
        self,
        *,
        config: Gr00tN1d7PipelineConfig,
        backbone: nn.Module,
        action_head: Gr00tActionHead,
        use_cuda_graph: bool = False,
    ):
        super().__init__()
        self.backbone = backbone
        self.action_head = action_head
        self.action_horizon = config.action_horizon
        self.action_dim = config.action_dim
        self.image_token_id = backbone.config.image_token_id
        # Keyed by the exact backbone length, which varies with the prompt:
        # keep the first lengths seen twice, run the rest eager.
        self._action_head_graph = VLATensorGraphRunner(
            "gr00t_action_head",
            enabled=use_cuda_graph,
            max_entries=config.cuda_graph_max_entries,
            evict_on_miss=False,
            capture_on_repeat=True,
            device_types=("cuda", "xpu"),
        )

    def release_cuda_graphs(self) -> None:
        # Captured graphs read the weights by address; release moves them.
        self._action_head_graph.clear()

    @classmethod
    def from_pretrained(
        cls,
        *,
        checkpoint_dir: Path,
        backbone_dir: Path,
        config: Gr00tN1d7PipelineConfig,
        device: torch.device,
        use_cuda_graph: bool,
    ) -> Gr00tN1d7PolicyModel:
        dtype = _materialize_dtype(config.materialize_dtype)
        with set_default_torch_dtype(dtype), skip_init_modules():
            backbone = _build_backbone(
                backbone_dir=backbone_dir, num_layers=config.select_layer
            )
            action_head = Gr00tActionHead(config)
        action_head_state, backbone_state = _split_checkpoint(
            checkpoint_dir=checkpoint_dir
        )
        # assign=True adopts the CPU tensors; model.to() below moves them once.
        action_head.load_state_dict(action_head_state, strict=True, assign=True)
        backbone.to(device)
        _load_backbone_weights(backbone, backbone_state)
        # The action head was trained on the last kept layer's output, before the
        # language model's final norm (hidden_states[-1] of transformers 4.57).
        backbone.language_model.drop_final_norm()
        model = cls(
            config=config,
            backbone=backbone,
            action_head=action_head,
            use_cuda_graph=use_cuda_graph,
        )
        # Isaac GR00T casts the whole model, vision RoPE frequencies included, to the serving dtype.
        model.to(device=device, dtype=dtype)
        logger.info(
            "Loaded GR00T N1.7 from %s: %d backbone and %d action head tensors, %s on %s",
            checkpoint_dir,
            len(backbone_state),
            len(action_head_state),
            dtype,
            device,
        )
        return finalize_loaded_model(model)

    # The state encoder exists in every layout; vlln is an Identity when use_vlln=False.
    @property
    def device(self) -> torch.device:
        return self.action_head.state_encoder.layer1.W.device

    @property
    def dtype(self) -> torch.dtype:
        return self.action_head.state_encoder.layer1.W.dtype

    @torch.no_grad()
    def encode_backbone(self, inputs: Gr00tModelInputs) -> Gr00tBackboneFeatures:
        input_ids = inputs.input_ids.to(self.device)
        attention_mask = inputs.attention_mask.to(self.device)
        with set_forward_context(current_timestep=0, attn_metadata=None):
            outputs = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                pixel_values=inputs.pixel_values.to(self.device, dtype=self.dtype),
                image_grid_thw=inputs.image_grid_thw.to(self.device),
            )
        return Gr00tBackboneFeatures(
            features=outputs.last_hidden_state,
            attention_mask=attention_mask == 1,
            image_mask=input_ids == self.image_token_id,
        )

    def sample_noise(self, *, seed: int) -> torch.Tensor:
        """Initial action noise [1, action_horizon, action_dim], the same on every device."""
        generator = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randn(
            (1, self.action_horizon, self.action_dim),
            generator=generator,
            dtype=torch.float32,
        )

    @torch.no_grad()
    def sample_actions(
        self,
        *,
        inputs: Gr00tModelInputs,
        backbone: Gr00tBackboneFeatures,
        noise: torch.Tensor,
        num_inference_steps: int,
    ) -> torch.Tensor:
        """Normalized actions [1, action_horizon, action_dim], float32."""
        embodiment_id = torch.full(
            (noise.shape[0],),
            inputs.embodiment.projector_index,
            dtype=torch.long,
            device=self.device,
        )
        (actions,) = self._action_head_graph.run(
            partial(self._sample_head, num_inference_steps=num_inference_steps),
            (
                noise.to(self.device, dtype=self.dtype),
                backbone.features,
                inputs.state.to(self.device, dtype=self.dtype),
                embodiment_id,
                backbone.image_mask,
                backbone.attention_mask,
            ),
            key=num_inference_steps,
        )
        # Copy: a graph replay overwrites its output, and .float() is a no-op in fp32.
        return actions.to(dtype=torch.float32, copy=True)

    def _sample_head(
        self,
        noise: torch.Tensor,
        backbone_features: torch.Tensor,
        state: torch.Tensor,
        embodiment_id: torch.Tensor,
        image_mask: torch.Tensor,
        backbone_attention_mask: torch.Tensor,
        *,
        num_inference_steps: int,
    ) -> tuple[torch.Tensor]:
        return (
            self.action_head.sample_actions(
                noise=noise,
                backbone_features=backbone_features,
                state=state,
                embodiment_id=embodiment_id,
                image_mask=image_mask,
                backbone_attention_mask=backbone_attention_mask,
                num_inference_steps=num_inference_steps,
            ),
        )
