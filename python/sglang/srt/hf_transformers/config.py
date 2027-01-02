# Copyright 2023-2024 SGLang Team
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
"""Config loading utilities."""

import copy
from pathlib import Path
from typing import Dict, Optional, Tuple

from transformers import ModernBertConfig, PretrainedConfig, Qwen3Config
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES

from sglang.srt.configs.bailing_hybrid import BailingMoeV3VLConfig
from sglang.srt.configs.deepseek_ocr import DeepseekVLV2Config
from sglang.srt.configs.deepseek_v41 import (
    DeepseekV41Config,
    normalize_deepseek_v41_config,
)
from sglang.srt.configs.dspine import (
    is_dspine_config,
    normalize_dspine_config,
    resolve_dspine_block_size,
)
from sglang.srt.configs.jina_ocr import is_jina_ocr_config
from sglang.srt.configs.model_config_parser_registry import (
    ModelConfigParserBase,
    get_model_config_parser,
    register_model_config_parser,
)
from sglang.srt.configs.qwen4_exp import (
    QWEN4_MODEL_TYPES,
    Qwen4ExpConfig,
    normalize_qwen4_config_dict,
)
from sglang.srt.configs.speculators import (
    normalize_speculators_qwen3_dense_dspark_config,
)
from sglang.srt.connector import create_remote_connector
from sglang.srt.utils import is_remote_url, lru_cache_frozenset
from sglang.srt.utils.hf_transformers_patches import _ensure_gguf_version

from .common import (
    _CONFIG_REGISTRY,
    AutoConfig,
    _is_deepseek_ocr2_model,
    _is_deepseek_ocr_model,
    _override_v_head_dim_if_zero,
    check_gguf_file,
    get_hf_text_config,
    gguf_sidecar_dir,
    resolve_runai_obj_uri,
)
from .gguf_native import build_gguf_config, has_native_gguf_support
from .mistral_utils import is_mistral_model, load_mistral_config

# The base and revision that get_config read for each Kev LoRA checkpoint, which
# has no model config of its own, keyed by checkpoint path and revision.
POINTER_ADAPTER_BASES: Dict[Tuple[str, Optional[str]], Tuple[str, str]] = {}


def _set_architectures(config, arch_name):
    config.update({"architectures": [arch_name]})


# A .gguf holds only the text weights (llama.cpp writes a vision tower to a
# separate mmproj file), so a multimodal sidecar config serves its text model.
_GGUF_TEXT_ARCHITECTURES = {
    "Gemma4ForConditionalGeneration": "Gemma4ForCausalLM",
    "Qwen3_5ForConditionalGeneration": "Qwen3_5ForCausalLM",
    "Qwen3_5MoeForConditionalGeneration": "Qwen3_5MoeForCausalLM",
}


def _gguf_text_config(config: PretrainedConfig) -> PretrainedConfig:
    architectures = config.architectures or []
    if len(architectures) != 1 or architectures[0] not in _GGUF_TEXT_ARCHITECTURES:
        return config
    text_config = copy.deepcopy(config.get_text_config())
    # Gemma4 stops on [1, 106] in the outer config, while its text config has 1.
    eos_token_id = getattr(config, "eos_token_id", None)
    if eos_token_id is not None:
        text_config.eos_token_id = eos_token_id
    _set_architectures(text_config, _GGUF_TEXT_ARCHITECTURES[architectures[0]])
    return text_config


def _apply_deepseek_ocr_overrides(config, model):
    _override_v_head_dim_if_zero(config)
    arch = (
        "JinaOCRForCausalLM" if is_jina_ocr_config(config) else "DeepseekOCRForCausalLM"
    )
    _set_architectures(config, arch)
    config._name_or_path = model


_GEMMA4_MODEL_TYPES = (
    "gemma4",
    "gemma4_text",
    "gemma4_assistant",
    "gemma4_unified",
    "gemma4_unified_assistant",
    "diffusion_gemma",
    "embedding_gemma2",
)


_GEMMA4_FLATTENED_PER_LAYER_ATTRS = frozenset({"head_dim", "num_key_value_heads"})


def _gemma4_attention_shapes(text_config) -> dict[str, tuple[int, int]]:
    # `_heterogeneity_spec` is the only statement of what the checkpoint
    # declared per layer; `is_heterogeneous` is a `hasattr` of it.
    spec = text_config._heterogeneity_spec
    unsupported = set(spec.per_layer_attributes) - _GEMMA4_FLATTENED_PER_LAYER_ATTRS
    # `per_layer_attributes` discards `skip`, so it needs its own check.
    if any("skip" in overrides for overrides in spec.per_layer_overrides.values()):
        unsupported.add("skip")
    if unsupported:
        raise ValueError(
            f"Gemma4 config declares per-layer {sorted(unsupported)}, which SGLang "
            f"cannot express: it carries one full-attention and one sliding-window "
            f"shape, and flattens only {sorted(_GEMMA4_FLATTENED_PER_LAYER_ATTRS)}."
        )

    # Indexing the view by layer type demands that the whole type be uniform,
    # and reading the global config raises while the spec is attached.
    per_layer = text_config.per_layer_config
    shapes: dict[str, set] = {}
    for layer_idx, layer_type in enumerate(text_config.layer_types):
        layer = per_layer[layer_idx]
        shapes.setdefault(layer_type, set()).add(
            (layer.head_dim, layer.num_key_value_heads)
        )

    for layer_type, layer_shapes in shapes.items():
        if len(layer_shapes) > 1:
            raise ValueError(
                f"Gemma4 config gives its '{layer_type}' layers more than one "
                f"(head_dim, num_key_value_heads): {sorted(layer_shapes)}. SGLang "
                f"carries a single shape per layer type."
            )

    return {layer_type: shape.pop() for layer_type, shape in shapes.items()}


def _apply_gemma4_attention_overrides(config):
    # Gemma4 states its shapes SWA-first: base attributes are the sliding-window
    # values and full-attention overrides them; SGLang's base is full attention.
    text_config = config.get_text_config()

    if text_config.is_heterogeneous:
        # transformers states that split as a `per_layer_config`, and
        # consumes `global_head_dim` / `num_global_key_value_heads` building it.
        shapes = _gemma4_attention_shapes(text_config)
        full_head_dim, full_kv_heads = shapes["full_attention"]
        # The last layer is forced to full attention, so that key is always
        # present; a model without sliding layers leaves `swa_*` unused.
        swa_head_dim, swa_kv_heads = shapes.get(
            "sliding_attention", shapes["full_attention"]
        )
        # Dropping the spec discards nothing once the two attributes it may
        # carry are flattened, and every read of `head_dim` raises until it is.
        text_config.per_layer_config = None
    else:
        # transformers pops `global_head_dim` / `num_global_key_value_heads`
        # whether or not it builds a spec, so there is no split left to recover.
        full_head_dim = swa_head_dim = text_config.head_dim
        full_kv_heads = swa_kv_heads = text_config.num_key_value_heads

    text_config.head_dim = full_head_dim
    text_config.num_key_value_heads = full_kv_heads
    text_config.swa_head_dim = swa_head_dim
    text_config.swa_v_head_dim = swa_head_dim
    text_config.swa_num_key_value_heads = swa_kv_heads

    if not hasattr(text_config, "v_head_dim"):
        text_config.v_head_dim = text_config.head_dim

    # Unified Gemma4 names the end-of-audio token `eoa_token_index`,
    # but the multimodal processor expects `eoa_token_id`.
    if not hasattr(config, "eoa_token_id") and hasattr(config, "eoa_token_index"):
        config.eoa_token_id = config.eoa_token_index


def _modernbert_rope_override(current: dict, override: dict) -> dict:
    """Apply a ModernBERT rope override to the checkpoint's per-kind dicts.

    Both `rope_parameters` and the legacy `rope_scaling` name a dict per layer
    kind, and a flat merge would replace a kind's whole dict and drop the
    rope_type the checkpoint carries. An override that names a type replaces
    that kind's dict, so switching a kind away from YaRN drops the fields the
    old type left; one that names only a theta is merged into the kind's dict. A
    flat override names no kind, so it keeps the flat merge, which transformers'
    own field check refuses.
    """
    if not set(override) <= {"full_attention", "sliding_attention"} or not all(
        isinstance(params, dict) for params in override.values()
    ):
        return override
    merged = dict(current)
    for kind, params in override.items():
        if "rope_type" in params or "type" in params:
            merged[kind] = dict(params)
        else:
            merged[kind] = {**current.get(kind, {}), **params}
    return merged


def _modernbert_kind(period: int, index: int) -> str:
    """The kind main gave layer `index`; 0 or less means every layer is global."""
    return (
        "full_attention" if period <= 0 or index % period == 0 else "sliding_attention"
    )


def _modernbert_period(value, *, source: str) -> int:
    """The whole-number period `value` states, as main's modulo read it.

    A whole number spelled as a float is that integer; a bool, a string or a
    fraction cannot describe a period.
    """
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            "ModernBERT's 'global_attn_every_n_layers' "
            f"{source} must be a whole number, got {value!r}: pass a whole "
            "number, or name 'layer_types' instead."
        )
    return value


def _modernbert_explicit_layer_types(value, *, num_hidden_layers: int) -> list[str]:
    """The explicit `layer_types` override, once it can name every layer.

    A JSON value that is not a list, or a list shorter than the model's layer
    count, cannot name each layer's kind, so it is refused here instead of
    failing as a subscript while the model is built. A longer list is kept: only
    its first `num_hidden_layers` entries are read.
    """
    if not isinstance(value, list):
        raise ValueError(
            "ModernBERT's 'layer_types' must be a list of layer kinds, got "
            f"{type(value).__name__}: pass one kind per layer."
        )
    if len(value) < num_hidden_layers:
        raise ValueError(
            f"ModernBERT's 'layer_types' has {len(value)} entries but "
            f"'num_hidden_layers' is {num_hidden_layers}: pass one kind per layer."
        )
    return list(value)


def _modernbert_layer_types(config, override_args: dict) -> list[str]:
    """`layer_types` for a ModernBERT config that carries an explicit override.

    transformers derives the list from `global_attn_every_n_layers` only while it
    builds the config, so an override applied afterwards would leave it stale and
    the model reads only the list. An explicit period therefore rebuilds the list
    over the resulting layer count and over the checkpoint's own list, because
    the scalar alone decided every layer before that. An explicit list is kept
    once it names every layer. A `num_hidden_layers` override alone keeps the
    checkpoint's kinds and extends them with its own period, since the prefix may
    be a schedule no period describes; a missing period there is refused rather
    than guessed as all-global.
    """
    num_hidden_layers = config.num_hidden_layers
    if isinstance(num_hidden_layers, bool) or not isinstance(num_hidden_layers, int):
        raise ValueError(
            "ModernBERT's 'num_hidden_layers' must be a whole number, got "
            f"{num_hidden_layers!r}."
        )
    if "global_attn_every_n_layers" in override_args:
        if "layer_types" in override_args:
            raise ValueError(
                "ModernBERT's 'layer_types' and the legacy "
                "'global_attn_every_n_layers' are both set, and one of them would "
                "have no effect: pass only 'layer_types'."
            )
        period = _modernbert_period(
            override_args["global_attn_every_n_layers"],
            source="in the override",
        )
        return [_modernbert_kind(period, index) for index in range(num_hidden_layers)]
    if "layer_types" in override_args:
        return _modernbert_explicit_layer_types(
            override_args["layer_types"], num_hidden_layers=num_hidden_layers
        )
    layer_types = list(config.layer_types)
    if len(layer_types) >= num_hidden_layers:
        return layer_types
    # transformers 5 writes no scalar into a new config, so it can be absent.
    period = getattr(config, "global_attn_every_n_layers", None)
    if period is None:
        raise ValueError(
            f"ModernBERT's 'num_hidden_layers' is {num_hidden_layers} but the "
            f"config's 'layer_types' has {len(layer_types)} entries and no "
            "'global_attn_every_n_layers' to extend it: pass a full "
            "'layer_types' list, or the legacy period, in "
            "--json-model-override-args."
        )
    period = _modernbert_period(period, source="in config.json")
    return layer_types + [
        _modernbert_kind(period, index)
        for index in range(len(layer_types), num_hidden_layers)
    ]


_LONGCAT_ARCHS = {
    "LongcatCausalLM",
    "LongcatFlashForCausalLM",
    "LongcatFlashNgramForCausalLM",
}


def _try_load_speculators_qwen3_dense_config(model, config_dict, unused_kwargs):
    normalized = normalize_speculators_qwen3_dense_dspark_config(config_dict)
    if normalized is None:
        return None

    # The export's auto_map is not an HF AutoConfig entry. Construct the
    # supported decoder locally while preserving the DSpark architecture.
    config = Qwen3Config.from_dict(normalized, **unused_kwargs)
    config._name_or_path = str(model)
    return config


def _try_load_qwen4_config(model, config_dict, unused_kwargs):
    normalized = normalize_qwen4_config_dict(config_dict)
    if normalized is None:
        return None
    config = Qwen4ExpConfig.from_dict(normalized, **unused_kwargs)
    config._name_or_path = str(model)
    return config


def _try_load_longcat_config(
    model, revision: Optional[str], config_dict: dict, **kwargs
):
    architectures = config_dict.get("architectures") or []
    if not any(arch in _LONGCAT_ARCHS for arch in architectures):
        return None

    return _CONFIG_REGISTRY["longcat_flash"].from_pretrained(
        model, revision=revision, **kwargs
    )


def _try_load_raw_mamba_config(model, revision: Optional[str], **kwargs):
    """Recognize the original state-spaces Mamba-1 checkpoints.

    The raw `state-spaces/mamba-*` repos (e.g. mamba-130m/790m/2.8b, as opposed
    to the `-hf` conversions) ship a minimal `config.json` with `d_model` /
    `n_layer` / `ssm_cfg` and NO `model_type` / `architectures`, so
    `AutoConfig.from_pretrained` rejects them with "Unrecognized model ...".
    Detect that shape and build our `MambaConfig` (model_type `mamba`, arch
    `MambaForCausalLM`) with the field-name mapping the SGLang Mamba model
    expects. Uses `get_config_dict` (which does not require a model_type) so
    this runs before the failing `AutoConfig` path.
    """
    config_dict, _ = PretrainedConfig.get_config_dict(
        model, revision=revision, **kwargs
    )
    # Raw state-spaces Mamba: has d_model + ssm_cfg, and no model_type/arch.
    if config_dict.get("model_type") or config_dict.get("architectures"):
        return None
    if "d_model" not in config_dict or "ssm_cfg" not in config_dict:
        return None

    from sglang.srt.configs.mamba import MambaConfig

    d_model = config_dict["d_model"]
    # The embedding is padded up to a multiple of pad_vocab_size_multiple; match
    # the checkpoint (e.g. 50277 -> 50280) so weight shapes line up.
    pad = config_dict.get("pad_vocab_size_multiple", 1)
    vocab_size = config_dict.get("vocab_size", 50280)
    if pad > 1:
        vocab_size = ((vocab_size + pad - 1) // pad) * pad
    return MambaConfig(
        vocab_size=vocab_size,
        hidden_size=d_model,
        num_hidden_layers=config_dict["n_layer"],
        state_size=config_dict.get("ssm_cfg", {}).get("d_state", 16),
        layer_norm_epsilon=config_dict.get("layer_norm_epsilon", 1e-5),
        residual_in_fp32=config_dict.get("residual_in_fp32", True),
        architectures=["MambaForCausalLM"],
    )


@register_model_config_parser("hf")
class HfModelConfigParser(ModelConfigParserBase):
    def parse(
        self,
        model,
        trust_remote_code: bool,
        revision: Optional[str] = None,
        *,
        allow_legacy_dspine: bool = False,
        **kwargs,
    ):
        config_dict, unused_kwargs = PretrainedConfig.get_config_dict(
            model, revision=revision, **kwargs
        )
        if is_dspine_config(config_dict, allow_legacy=allow_legacy_dspine):
            config = Qwen3Config.from_dict(
                normalize_dspine_config(config_dict), **unused_kwargs
            )
            config._name_or_path = str(model)
        else:
            config = _try_load_speculators_qwen3_dense_config(
                model, config_dict, unused_kwargs
            )
        if config is None:
            config = _try_load_qwen4_config(model, config_dict, unused_kwargs)
        if config is None:
            config = _try_load_longcat_config(
                model, revision, config_dict=config_dict, **kwargs
            )
        if config is None:
            config = _try_load_raw_mamba_config(model, revision, **kwargs)
        if config is None:
            config = AutoConfig.from_pretrained(
                model,
                trust_remote_code=trust_remote_code,
                revision=revision,
                **kwargs,
            )

        if config.model_type == "gemma4_text" and "gguf_file" in kwargs:
            from gguf import GGUFReader

            # Transformers omits these fields when converting Gemma4 GGUF configs.
            fields = GGUFReader(kwargs["gguf_file"]).fields
            shared_kv = fields.get("gemma4.attention.shared_kv_layers")
            if shared_kv is not None:
                config.num_kv_shared_layers = int(shared_kv.contents())
            softcap = fields.get("gemma4.final_logit_softcapping")
            if softcap is not None:
                config.final_logit_softcapping = float(softcap.contents())

        if (
            config.architectures is not None
            and config.architectures[0] == "Phi4MMForCausalLM"
        ):
            from transformers import SiglipVisionConfig

            config.vision_config = SiglipVisionConfig(
                hidden_size=1152,
                image_size=448,
                intermediate_size=4304,
                model_type="siglip_vision_model",
                num_attention_heads=16,
                num_hidden_layers=26,
                patch_size=14,
            )

        if config.architectures in [
            ["LongcatCausalLM"],
            ["LongcatFlashForCausalLM"],
            ["LongcatFlashNgramForCausalLM"],
        ]:
            config.model_type = "longcat_flash"

        text_config = get_hf_text_config(config=config)

        if (
            isinstance(model, str)
            and text_config is not None
            and text_config is not config
        ):
            items = (
                text_config.items()
                if hasattr(text_config, "items")
                else vars(text_config).items()
            )
            for key, val in items:
                if not hasattr(config, key) and val is not None:
                    setattr(config, key, val)

        is_ocr = _is_deepseek_ocr_model(config)
        is_ocr2 = _is_deepseek_ocr2_model(config)

        if is_ocr2:
            config = DeepseekVLV2Config.from_pretrained(model, revision=revision)
            _apply_deepseek_ocr_overrides(config, model)
        elif isinstance(config, DeepseekV41Config):
            config._name_or_path = model
        elif config.model_type in ("lfm3", "lfm3_vl", "lfm3_audio", "lfm3_omni"):
            from sglang.srt.configs.lfm3 import Lfm3Config
            from sglang.srt.configs.lfm3_audio import Lfm3AudioConfig
            from sglang.srt.configs.lfm3_omni import Lfm3OmniConfig
            from sglang.srt.configs.lfm3_vl import Lfm3VlConfig

            config_class = {
                "lfm3": Lfm3Config,
                "lfm3_vl": Lfm3VlConfig,
                "lfm3_audio": Lfm3AudioConfig,
                "lfm3_omni": Lfm3OmniConfig,
            }[config.model_type]
            config = config_class.from_hf_config(config)
        elif config.model_type in _CONFIG_REGISTRY:
            model_type = config.model_type
            if model_type == "deepseek_vl_v2" and is_ocr:
                model_type = "deepseek-ocr"
            # Raw state-spaces Mamba configs are built by
            # _try_load_raw_mamba_config with architectures injected; reloading
            # from the checkpoint would drop them, so skip it when the config is
            # already one of our classes.
            from sglang.srt.configs.mamba import FalconMambaConfig, MambaConfig
            from sglang.srt.configs.mamba2 import Mamba2Config

            if config_dict.get("model_type") in QWEN4_MODEL_TYPES:
                config = _try_load_qwen4_config(model, config_dict, unused_kwargs)
            elif not isinstance(config, (Mamba2Config, MambaConfig, FalconMambaConfig)):
                config = _CONFIG_REGISTRY[model_type].from_pretrained(
                    model, revision=revision
                )

            # Re-check after reloading config from registry
            if _is_deepseek_ocr_model(config) or _is_deepseek_ocr2_model(config):
                _apply_deepseek_ocr_overrides(config, model)
            else:
                config._name_or_path = model

        if isinstance(model, str) and config.model_type == "internvl_chat":
            for key, val in config.llm_config.__dict__.items():
                if not hasattr(config, key):
                    setattr(config, key, val)

        if config.model_type == "multi_modality":
            _set_architectures(config, "MultiModalityCausalLM")

        if config.model_type in _GEMMA4_MODEL_TYPES:
            _apply_gemma4_attention_overrides(config)

        if config.model_type == "longcat_flash":
            _set_architectures(config, "LongcatFlashForCausalLM")

        return config


@register_model_config_parser("mistral")
class MistralModelConfigParser(ModelConfigParserBase):
    def parse(
        self,
        model,
        trust_remote_code: bool,
        revision: Optional[str] = None,
        **kwargs,
    ):
        del kwargs
        return load_mistral_config(
            model, trust_remote_code=trust_remote_code, revision=revision
        )


@lru_cache_frozenset(maxsize=32)
def get_config(
    model: str,
    trust_remote_code: bool,
    revision: Optional[str] = None,
    model_override_args: Optional[dict] = None,
    model_config_parser: str = "auto",
    *,
    allow_legacy_dspine: bool = False,
    **kwargs,
):
    is_gguf = check_gguf_file(model)
    gguf_has_sidecar_config = False
    if is_gguf:
        if model_config_parser not in ("auto", "hf"):
            raise ValueError(
                f"model_config_parser={model_config_parser!r} is incompatible "
                "with GGUF inputs; only 'hf' (or 'auto') is supported."
            )
        _ensure_gguf_version()
        gguf_has_sidecar_config = gguf_sidecar_dir(model, "config.json") is not None
        if not gguf_has_sidecar_config and has_native_gguf_support(model):
            config = build_gguf_config(model)
            if model_override_args:
                config.update(model_override_args)
            return config
        if not gguf_has_sidecar_config:
            kwargs["gguf_file"] = model
        model = Path(model).parent
        # Skip auto-resolution for GGUF: the name-based Mistral heuristic
        # would misfire on the rewritten parent dir.
        model_config_parser = "hf"

    model = resolve_runai_obj_uri(model)

    if is_remote_url(model):
        client = create_remote_connector(model)
        client.pull_files(ignore_pattern=["*.pt", "*.safetensors", "*.bin"])
        model = client.get_local_dir()

    if model_config_parser == "auto":
        # `model` is post-rewrite (gguf parent / runai uri / remote pull).
        model_config_parser = (
            "mistral" if is_mistral_model(model, revision=revision) else "hf"
        )

    parser = get_model_config_parser(model_config_parser)
    if allow_legacy_dspine:
        kwargs["allow_legacy_dspine"] = True
    try:
        config = parser.parse(
            model, trust_remote_code=trust_remote_code, revision=revision, **kwargs
        )
    except (OSError, ValueError):
        # A Kev LoRA checkpoint has no model config. It serves the text backbone
        # of the base its head.pt pins.
        from sglang.srt.configs.model_config import load_pointer_adapter

        meta = load_pointer_adapter(model, revision)
        if meta is None:
            raise
        base = parser.parse(
            meta["base"],
            trust_remote_code=trust_remote_code,
            revision=meta["base_revision"],
            **kwargs,
        )
        if base.model_type != "qwen3_5":
            raise ValueError(
                f"Kev checkpoints on a {base.model_type} base are not supported, "
                "only on Qwen3.5 and Qwen3.8 bases"
            )
        config = copy.deepcopy(base.text_config)
        _set_architectures(config, "Qwen3_5ForCausalLM")
        POINTER_ADAPTER_BASES[(model, revision)] = (meta["base"], meta["base_revision"])

    if gguf_has_sidecar_config:
        config = _gguf_text_config(config)

    if model_override_args:
        if isinstance(config, DeepseekV41Config):
            model_override_args = normalize_deepseek_v41_config(model_override_args)
        # A plain update() setattrs a dict-valued override straight onto the
        # config, so '{"text_config": {...}}' on a VLM would replace the whole
        # sub-config with a dict and break attribute access downstream.
        for key, value in model_override_args.items():
            # A ModernBERT `layer_types` is applied below: the config's strict
            # field type raises a bare TypeError for a non-list before the key can
            # be named, and its length is checked against the resolved layer count.
            if key == "layer_types" and isinstance(config, ModernBertConfig):
                continue
            current = getattr(config, key, None)
            if isinstance(value, dict) and isinstance(current, PretrainedConfig):
                current.update(value)
            elif (
                key in ("rope_scaling", "rope_parameters")
                and isinstance(value, dict)
                and isinstance(current, dict)
            ):
                # v5's rope_scaling setter replaces rope_parameters wholesale;
                # merge so partial overrides keep rope_theta (#41227).
                if isinstance(config, ModernBertConfig):
                    value = _modernbert_rope_override(current, value)
                setattr(config, key, {**current, **value})
            else:
                setattr(config, key, value)
        # The loop above applied `num_hidden_layers`; the list is built for that
        # count.
        if isinstance(config, ModernBertConfig) and any(
            key in model_override_args
            for key in (
                "num_hidden_layers",
                "layer_types",
                "global_attn_every_n_layers",
            )
        ):
            config.layer_types = _modernbert_layer_types(config, model_override_args)

        if isinstance(config, BailingMoeV3VLConfig):
            config.normalize_rope_after_override(model_override_args)

    if config.architectures == ["DSpineDraftModel"]:
        size = resolve_dspine_block_size(config.block_size, config.dflash_config)
        config.block_size = size
        config.dflash_config = {**config.dflash_config, "block_size": size}

    if is_gguf and not gguf_has_sidecar_config:
        if config.model_type not in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
            raise RuntimeError(
                f"Can't get gguf config for {config.model_type}. Place a "
                "config.json next to the .gguf file to load the config from "
                "there instead."
            )
        _set_architectures(config, MODEL_FOR_CAUSAL_LM_MAPPING_NAMES[config.model_type])

    return config
