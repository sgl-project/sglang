# SPDX-License-Identifier: Apache-2.0

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import msgspec

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.task_type import ModelTaskType

# Projector slots of tags a checkpoint's embodiment_id.json may omit; mirrors
# _PROJECTOR_INDEX_GROUPS in Isaac-GR00T gr00t/model/gr00t_n1d7/processing_gr00t_n1d7.py.
_BUILTIN_PROJECTOR_INDEX: dict[str, int] = {
    "simpler_env_google": 0,
    "simpler_env_widowx": 1,
    "libero_sim": 2,
    "new_embodiment": 10,
    "robocasa_panda_omron": 10,
    "robocasa_gr1_tabletop": 10,
    "unitree_g1_sonic": 11,
    "oxe_droid_relative_eef_relative_joint": 24,
    "real_g1_relative_eef_relative_joints": 25,
    "unitree_g1_full_body_with_waist_height_nav_cmd": 25,
    "real_r1_pro_sharpa_relative_eef": 26,
    "real_r1_pro_sharpa_relative_eef_human": 26,
    "real_r1_pro_sharpa_relative_eef_maxinsights": 26,
    "real_r1_pro_sharpa_relative_eef_mecka": 26,
    "xdof_relative_eef_relative_joint": 27,
    "xdof_relative_eef_relative_joint_subtask": 27,
}

_ACTION_REPRESENTATIONS = ("RELATIVE", "DELTA", "ABSOLUTE")
_ACTION_TYPES = ("EEF", "NON_EEF")
_ACTION_FORMATS = ("DEFAULT", "XYZ_ROT6D", "XYZ_ROTVEC")


class Gr00tActionKeyConfig(msgspec.Struct, frozen=True):
    """How one action modality key is represented in the model's output."""

    key: str
    rep: str = "ABSOLUTE"
    type: str = "NON_EEF"
    format: str = "DEFAULT"
    # State key a RELATIVE action is anchored to when decoding.
    state_key: str | None = None


class Gr00tEmbodimentConfig(msgspec.Struct, frozen=True):
    """Observation and action layout of one embodiment in a GR00T checkpoint."""

    tag: str
    # Row of the embodiment-indexed state/action MLPs; several tags may share one.
    projector_index: int
    video_keys: tuple[str, ...]
    # Frame offsets relative to the current step, oldest first; 0 is the current frame.
    video_delta_indices: tuple[int, ...]
    state_keys: tuple[str, ...]
    action_keys: tuple[Gr00tActionKeyConfig, ...]
    action_horizon: int
    language_key: str
    state_sin_cos_keys: tuple[str, ...] = ()
    state_mean_std_keys: tuple[str, ...] = ()
    action_mean_std_keys: tuple[str, ...] = ()


def _parse_action_keys(action: dict[str, Any]) -> tuple[Gr00tActionKeyConfig, ...]:
    keys = action["modality_keys"]
    action_configs = action.get("action_configs")
    if action_configs is None:
        return tuple(Gr00tActionKeyConfig(key=key) for key in keys)
    if len(action_configs) != len(keys):
        raise ValueError(
            f"action_configs has {len(action_configs)} entries for {len(keys)} action keys"
        )
    parsed = []
    for key, entry in zip(keys, action_configs):
        if entry["rep"] not in _ACTION_REPRESENTATIONS:
            raise ValueError(f"Unsupported action representation {entry['rep']!r}")
        if entry["type"] not in _ACTION_TYPES:
            raise ValueError(f"Unsupported action type {entry['type']!r}")
        if entry["format"] not in _ACTION_FORMATS:
            raise ValueError(f"Unsupported action format {entry['format']!r}")
        parsed.append(
            Gr00tActionKeyConfig(
                key=key,
                rep=entry["rep"],
                type=entry["type"],
                format=entry["format"],
                state_key=entry.get("state_key"),
            )
        )
    return tuple(parsed)


def _parse_embodiment(
    *, tag: str, modalities: dict[str, Any], projector_index: int
) -> Gr00tEmbodimentConfig:
    video = modalities["video"]
    state = modalities["state"]
    action = modalities["action"]
    # Extra language keys are training-time paraphrases; inference reads the first.
    language_keys = modalities["language"]["modality_keys"]
    if not language_keys:
        raise ValueError(f"Embodiment {tag!r} declares no language key")
    return Gr00tEmbodimentConfig(
        tag=tag,
        projector_index=projector_index,
        video_keys=tuple(video["modality_keys"]),
        video_delta_indices=tuple(int(i) for i in video["delta_indices"]),
        state_keys=tuple(state["modality_keys"]),
        action_keys=_parse_action_keys(action),
        action_horizon=len(action["delta_indices"]),
        language_key=language_keys[0],
        state_sin_cos_keys=tuple(state.get("sin_cos_embedding_keys") or ()),
        state_mean_std_keys=tuple(state.get("mean_std_embedding_keys") or ()),
        action_mean_std_keys=tuple(action.get("mean_std_embedding_keys") or ()),
    )


def _parse_embodiments(
    *,
    modality_configs: dict[str, Any],
    embodiment_ids: dict[str, int],
    max_num_embodiments: int,
) -> dict[str, Gr00tEmbodimentConfig]:
    projector_index_by_tag = {**_BUILTIN_PROJECTOR_INDEX, **embodiment_ids}
    embodiments = {}
    for tag, modalities in modality_configs.items():
        if tag not in projector_index_by_tag:
            raise ValueError(
                f"Embodiment {tag!r} has no projector index in embodiment_id.json"
            )
        projector_index = int(projector_index_by_tag[tag])
        if not 0 <= projector_index < max_num_embodiments:
            raise ValueError(
                f"Embodiment {tag!r} maps to projector index {projector_index}, "
                f"outside [0, {max_num_embodiments})"
            )
        embodiments[tag] = _parse_embodiment(
            tag=tag, modalities=modalities, projector_index=projector_index
        )
    return embodiments


def _optional_size(value: Any) -> tuple[int, int] | None:
    if value is None:
        return None
    return (int(value[0]), int(value[1]))


@dataclass
class Gr00tN1d7PipelineConfig(PipelineConfig):
    """Configuration for NVIDIA Isaac GR00T N1.7 action policies."""

    task_type: ModelTaskType = ModelTaskType.VLA_ACTION
    should_use_guidance: bool = False
    enable_autocast: bool = True
    generator_device: str | None = None
    policy_family: str = "gr00t_n1d7"
    materialize_dtype: str = "bf16"

    # Qwen3-VL backbone; the checkpoint carries its weights, cut to select_layer layers.
    backbone_model_name: str = "nvidia/Cosmos-Reason2-2B"
    backbone_embedding_dim: int = 2048
    select_layer: int = 16

    # Action head.
    hidden_size: int = 1024
    input_embedding_dim: int = 1536
    action_horizon: int = 40
    action_dim: int = 132
    state_dim: int = 132
    state_history_length: int = 1
    max_num_embodiments: int = 32
    max_seq_len: int = 1024
    add_pos_embed: bool = True
    use_vlln: bool = True
    use_alternate_vl_dit: bool = True
    attend_text_every_n_blocks: int = 2
    strict_vl_padding_mask: bool = False
    strict_action_padding_mask: bool = False

    dit_num_layers: int = 32
    dit_num_attention_heads: int = 32
    dit_attention_head_dim: int = 48
    dit_output_dim: int = 1024
    dit_norm_type: str = "ada_norm"
    dit_interleave_self_attention: bool = True
    dit_final_dropout: bool = True
    dit_positional_embeddings: str | None = None

    vl_self_attention_num_layers: int = 4
    vl_self_attention_num_attention_heads: int = 32
    vl_self_attention_attention_head_dim: int = 64
    vl_self_attention_final_dropout: bool = True
    vl_self_attention_positional_embeddings: str | None = None

    # Flow matching.
    default_num_inference_steps: int = 4
    num_timestep_buckets: int = 1000

    # Observation preprocessing and action decoding.
    image_target_size: tuple[int, int] | None = (256, 256)
    image_crop_size: tuple[int, int] | None = (230, 230)
    shortest_image_edge: int | None = 256
    crop_fraction: float | None = 0.95
    letter_box_transform: bool = False
    # False selects upstream's torchvision resize / center-crop recipe.
    use_albumentations: bool = True
    formalize_language: bool = True
    use_percentiles: bool = True
    use_mean_std: bool = False
    clip_outliers: bool = True
    use_relative_action: bool = True
    apply_sincos_state_encoding: bool = False
    exclude_state: bool = False

    embodiments: dict[str, Gr00tEmbodimentConfig] = field(default_factory=dict)
    # Embodiment of requests that name none; None requires a single-embodiment checkpoint.
    default_embodiment_tag: str | None = None
    # Width of each state / action key per embodiment tag, from statistics.json;
    # empty until a checkpoint's statistics are loaded.
    state_key_dims: dict[str, dict[str, int]] = field(default_factory=dict)
    action_key_dims: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def output_action_dim(self) -> int:
        # Upper bound for the shared action postprocess stage; decoded actions
        # are narrower and their width depends on the embodiment.
        return self.action_dim

    def validate_server_args(self, server_args: Any) -> None:
        super().validate_server_args(server_args)
        # The HTTP process never loads the model, so it reads the embodiment
        # layouts here to validate requests and answer /v1/actions/metadata.
        from sglang.multimodal_gen.runtime.utils.hf_diffusers_utils import (
            maybe_download_model,
        )

        root = Path(
            maybe_download_model(
                server_args.model_path,
                force_diffusers_model=False,
                allow_patterns=[
                    "config.json",
                    "processor_config.json",
                    "embodiment_id.json",
                    "statistics.json",
                ],
                revision=server_args.revision,
            )
        )
        self.load_checkpoint_dir(root)

    def load_checkpoint_dir(self, root: Path) -> None:
        embodiment_id_path = root / "embodiment_id.json"
        self.load_checkpoint_config(
            model_config=json.loads((root / "config.json").read_text(encoding="utf-8")),
            processor_config=json.loads(
                (root / "processor_config.json").read_text(encoding="utf-8")
            ),
            embodiment_ids=(
                json.loads(embodiment_id_path.read_text(encoding="utf-8"))
                if embodiment_id_path.is_file()
                else {}
            ),
        )
        statistics_path = root / "statistics.json"
        if statistics_path.is_file():
            self.load_statistics(
                json.loads(statistics_path.read_text(encoding="utf-8"))
            )

    def load_statistics(self, statistics: dict[str, Any]) -> None:
        """Record the width of every state and action key of the loaded embodiments."""
        for tag, embodiment in self.embodiments.items():
            if tag not in statistics:
                raise ValueError(f"statistics.json has no entry for embodiment {tag!r}")
            self.state_key_dims[tag] = {
                key: len(statistics[tag]["state"][key]["mean"])
                for key in embodiment.state_keys
            }
            self.action_key_dims[tag] = {
                action.key: len(statistics[tag]["action"][action.key]["mean"])
                for action in embodiment.action_keys
            }

    def load_checkpoint_config(
        self,
        *,
        model_config: dict[str, Any],
        processor_config: dict[str, Any],
        embodiment_ids: dict[str, int],
    ) -> None:
        """Adopt the architecture, preprocessing recipe and embodiments of a checkpoint."""
        model_type = model_config.get("model_type")
        if model_type != "Gr00tN1d7":
            raise ValueError(
                f"Expected a Gr00tN1d7 checkpoint, got model_type={model_type!r}"
            )
        self._load_model_config(model_config)
        self._load_processor_kwargs(processor_config["processor_kwargs"])
        self.embodiments = _parse_embodiments(
            modality_configs=processor_config["processor_kwargs"]["modality_configs"],
            embodiment_ids=embodiment_ids,
            max_num_embodiments=self.max_num_embodiments,
        )
        self._validate_embodiments()

    def _load_model_config(self, payload: dict[str, Any]) -> None:
        for name in (
            "backbone_embedding_dim",
            "select_layer",
            "hidden_size",
            "input_embedding_dim",
            "action_horizon",
            "state_history_length",
            "max_num_embodiments",
            "max_seq_len",
            "attend_text_every_n_blocks",
            "num_timestep_buckets",
        ):
            if name in payload:
                setattr(self, name, int(payload[name]))
        for name in ("add_pos_embed", "use_vlln", "use_alternate_vl_dit"):
            if name in payload:
                setattr(self, name, bool(payload[name]))
        # Upstream stores None for "inherit", which its action head resolves to False.
        self.strict_vl_padding_mask = bool(payload.get("strict_vl_padding_mask"))
        self.strict_action_padding_mask = bool(
            payload.get("strict_action_padding_mask")
        )
        self.backbone_model_name = payload.get("model_name", self.backbone_model_name)
        self.action_dim = int(payload.get("max_action_dim", self.action_dim))
        self.state_dim = int(payload.get("max_state_dim", self.state_dim))
        self.default_num_inference_steps = int(
            payload.get("num_inference_timesteps", self.default_num_inference_steps)
        )
        self._load_transformer_cfg(
            prefix="dit_",
            payload=payload.get("diffusion_model_cfg") or {},
            names=(
                "num_layers",
                "num_attention_heads",
                "attention_head_dim",
                "output_dim",
                "norm_type",
                "interleave_self_attention",
                "final_dropout",
                "positional_embeddings",
            ),
        )
        self._load_transformer_cfg(
            prefix="vl_self_attention_",
            payload=payload.get("vl_self_attention_cfg") or {},
            names=(
                "num_layers",
                "num_attention_heads",
                "attention_head_dim",
                "final_dropout",
                "positional_embeddings",
            ),
        )

    def _load_transformer_cfg(
        self, *, prefix: str, payload: dict[str, Any], names: tuple[str, ...]
    ) -> None:
        for name in names:
            if name in payload:
                setattr(self, f"{prefix}{name}", payload[name])

    def _load_processor_kwargs(self, kwargs: dict[str, Any]) -> None:
        for name in (
            "letter_box_transform",
            "use_albumentations",
            "formalize_language",
            "use_percentiles",
            "use_mean_std",
            "clip_outliers",
            "use_relative_action",
            "apply_sincos_state_encoding",
            "exclude_state",
        ):
            if name in kwargs:
                setattr(self, name, bool(kwargs[name]))
        for name in ("image_target_size", "image_crop_size"):
            if name in kwargs:
                setattr(self, name, _optional_size(kwargs[name]))
        if "shortest_image_edge" in kwargs:
            self.shortest_image_edge = kwargs["shortest_image_edge"]
        if "crop_fraction" in kwargs:
            self.crop_fraction = kwargs["crop_fraction"]
        self.backbone_model_name = kwargs.get("model_name", self.backbone_model_name)

    def _validate_embodiments(self) -> None:
        if not self.embodiments:
            raise ValueError("processor_config.json declares no embodiments")
        for embodiment in self.embodiments.values():
            if embodiment.action_horizon > self.action_horizon:
                raise ValueError(
                    f"Embodiment {embodiment.tag!r} needs {embodiment.action_horizon} "
                    f"action steps, model predicts {self.action_horizon}"
                )
        if (
            self.default_embodiment_tag is not None
            and self.default_embodiment_tag not in self.embodiments
        ):
            raise ValueError(self._unknown_embodiment(self.default_embodiment_tag))

    def _unknown_embodiment(self, tag: str) -> str:
        return (
            f"Unknown embodiment_tag {tag!r}; this checkpoint supports "
            f"{sorted(self.embodiments)}"
        )

    def resolve_embodiment(self, tag: str | None) -> Gr00tEmbodimentConfig:
        """Embodiment a request addresses, falling back to the server default."""
        if tag is None:
            tag = self.default_embodiment_tag
        if tag is None:
            if len(self.embodiments) != 1:
                raise ValueError(
                    "embodiment_tag is required; this checkpoint supports "
                    f"{sorted(self.embodiments)}"
                )
            return next(iter(self.embodiments.values()))
        if tag not in self.embodiments:
            raise ValueError(self._unknown_embodiment(tag))
        return self.embodiments[tag]

    def action_metadata(self, server_args: Any) -> dict[str, Any]:
        return {
            "object": "action.metadata",
            "model": server_args.served_model_name,
            "model_path": server_args.model_path,
            "policy_family": self.policy_family,
            "input": {
                "image_size": (
                    list(self.image_target_size) if self.image_target_size else None
                ),
                "padded_state_dim": self.state_dim,
                "default_embodiment_tag": self.default_embodiment_tag,
                "observation_layout": {
                    "video": "observation.video[<video_key>]: frames [H, W, 3] uint8, "
                    "one per video_delta_indices entry, oldest first",
                    "state": "observation.state[<state_key>]: float vector",
                    "language": "input.task",
                },
            },
            "output": {
                "action_type": "continuous",
                "action_horizon": self.action_horizon,
                "padded_action_dim": self.action_dim,
                "dtype": "float32",
                "action_layout": "absolute actions, action_keys concatenated in order; "
                "extras.action_keys gives each key's column range",
            },
            "embodiments": {
                tag: {
                    "video_keys": list(embodiment.video_keys),
                    "video_delta_indices": list(embodiment.video_delta_indices),
                    "state_keys": list(embodiment.state_keys),
                    "state_dims": self.state_key_dims.get(tag),
                    "action_keys": [action.key for action in embodiment.action_keys],
                    "action_dims": self.action_key_dims.get(tag),
                    "action_horizon": embodiment.action_horizon,
                    "language_key": embodiment.language_key,
                }
                for tag, embodiment in self.embodiments.items()
            },
            "defaults": {
                "num_inference_steps": self.default_num_inference_steps,
            },
            "capabilities": {
                "realtime_websocket": True,
                "openpi_websocket": False,
                "batch_inputs": False,
                "multiple_candidates": False,
            },
        }

    def estimate_request_cost(self, batch) -> float:
        return float(
            self.action_horizon * self.action_dim * self.default_num_inference_steps
        )


def register():
    from sglang.multimodal_gen.configs.sample.gr00t_n1d7 import Gr00tN1d7SamplingParams
    from sglang.multimodal_gen.registry import register_configs

    register_configs(
        sampling_param_cls=Gr00tN1d7SamplingParams,
        pipeline_config_cls=Gr00tN1d7PipelineConfig,
        hf_model_paths=["nvidia/GR00T-N1.7-3B"],
        model_detectors=[
            lambda hf_id: "gr00t-n1.7" in hf_id.lower(),
            lambda hf_id: "gr00tn1d7" in hf_id.lower().replace("_", ""),
        ],
    )
