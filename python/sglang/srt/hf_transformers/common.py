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
"""Shared helpers used by config, tokenizer, and processor modules."""

import os
from pathlib import Path
from typing import Dict, Optional, Type, Union

import torch
from huggingface_hub import snapshot_download

from sglang.srt.utils import get_bool_env_var, logger, lru_cache_frozenset
from sglang.srt.utils.hf_transformers_patches import normalize_rope_scaling_compat
from sglang.srt.utils.runai_utils import ObjectStorageModel, is_runai_obj_uri

if get_bool_env_var("SGLANG_USE_MODELSCOPE"):
    from modelscope import AutoConfig, GenerationConfig
else:
    from transformers import AutoConfig, GenerationConfig

import importlib

# ---------------------------------------------------------------------------
# Config registry (lazy on-demand loading)
# ---------------------------------------------------------------------------
from collections.abc import Mapping

from transformers import PretrainedConfig

_LAZY_CONFIG_SPECS: Dict[str, tuple[str, str]] = {
    "NemotronH_Nano_Omni_Reasoning_V3": (
        "sglang.srt.configs.nano_nemotron_vl",
        "NemotronH_Nano_Omni_Reasoning_V3_Config",
    ),
    "NemotronH_Nano_VL_V2": (
        "sglang.srt.configs.nano_nemotron_vl",
        "NemotronH_Nano_VL_V2_Config",
    ),
    "afmoe": ("sglang.srt.configs.afmoe", "AfmoeConfig"),
    "bailing_hybrid": ("sglang.srt.configs.bailing_hybrid", "BailingHybridConfig"),
    "bailing_moe_v3_vl": ("sglang.srt.configs.bailing_hybrid", "BailingMoeV3VLConfig"),
    "bailingmm_moe_v2_lite": ("sglang.srt.configs.bailing_moe_v2", "BailingMM2Config"),
    "beam": ("sglang.srt.configs.beam", "BeamConfig"),
    "chatglm": ("sglang.srt.configs.chatglm", "ChatGLMConfig"),
    "clover_moe": ("sglang.srt.configs.clover_moe", "CloverMoeConfig"),
    "dbrx": ("sglang.srt.configs.dbrx", "DbrxConfig"),
    "deepseek-ocr": ("sglang.srt.configs.deepseek_ocr", "DeepseekVLV2Config"),
    "deepseek_v41": ("sglang.srt.configs.deepseek_v41", "DeepseekV41Config"),
    "deepseek_v41_text": ("sglang.srt.configs.deepseek_v41", "DeepseekV41TextConfig"),
    "deepseek_v41_vision": (
        "sglang.srt.configs.deepseek_v41",
        "DeepseekV41VisionConfig",
    ),
    "deepseek_vl_v2": ("sglang.srt.configs.deepseekvl2", "DeepseekVL2Config"),
    "dots3_note": ("sglang.srt.configs.dots3", "Dots3Config"),
    "dots_ocr": ("sglang.srt.configs.dots_ocr", "DotsOCRConfig"),
    "dots_vlm": ("sglang.srt.configs.dots_vlm", "DotsVLMConfig"),
    "ergo": ("sglang.srt.configs.ergo", "ErgoConfig"),
    "ernie5_5_moe": ("sglang.srt.configs.ernie55", "Ernie5_5_MoeConfig"),
    "exaone": ("sglang.srt.configs.exaone", "ExaoneConfig"),
    "falcon_h1": ("sglang.srt.configs.falcon_h1", "FalconH1Config"),
    "falcon_mamba": ("sglang.srt.configs.mamba", "FalconMambaConfig"),
    "flint": ("sglang.srt.configs.flint", "FlintConfig"),
    "gigachat3_5": ("sglang.srt.configs.gigachat35", "GigaChat35Config"),
    "gigachat4": ("sglang.srt.configs.gigachat4", "GigaChat4Config"),
    "glm5_next": ("sglang.srt.configs.glm5_next", "Glm5NextConfig"),
    "glm5_next_text": ("sglang.srt.configs.glm5_next", "Glm5NextTextConfig"),
    "granitemoehybrid": (
        "sglang.srt.configs.granitemoehybrid",
        "GraniteMoeHybridConfig",
    ),
    "hy_v4": ("sglang.srt.configs.hy_v4", "HYV4Config"),
    "hy_v4_vl": ("sglang.srt.configs.hy_v4", "HYV4VLConfig"),
    "hy_v4_flash": ("sglang.srt.configs.hy_v4_flash", "HYV4FlashConfig"),
    "hy_v4_flash_text": ("sglang.srt.configs.hy_v4_flash", "HYV4FlashTextConfig"),
    "inkling2": ("sglang.srt.configs.inkling2", "Inkling2MMConfig"),
    "inkling2_loop": ("sglang.srt.configs.inkling2", "Inkling2LoopMMConfig"),
    "inkling2_model": ("sglang.srt.configs.inkling2", "Inkling2ModelConfig"),
    "inkling_audio_model": ("sglang.srt.configs.inkling", "InklingAudioConfig"),
    "inkling_mm_model": ("sglang.srt.configs.inkling", "InklingMMConfig"),
    "inkling_model": ("sglang.srt.configs.inkling", "InklingModelConfig"),
    "inkling_vision_model": ("sglang.srt.configs.inkling", "InklingVisionConfig"),
    "intern_s2_preview": (
        "sglang.srt.configs.interns2preview",
        "InternS2PreviewConfig",
    ),
    "interns2_mobius": ("sglang.srt.configs.interns2_mobius", "InternS2MobiusConfig"),
    "interns2_mobius_text": (
        "sglang.srt.configs.interns2_mobius",
        "InternS2MobiusTextConfig",
    ),
    "internvl_chat": ("sglang.srt.configs.internvl", "InternVLChatConfig"),
    "iquest_q1": ("sglang.srt.configs.iquest_q1", "IQuestQ1Config"),
    "iquest_q1_mtp": ("sglang.srt.configs.iquest_q1", "IQuestQ1MTPConfig"),
    "jet_nemotron": ("sglang.srt.configs.jet_nemotron", "JetNemotronConfig"),
    "jet_vlm": ("sglang.srt.configs.jet_vlm", "JetVLMConfig"),
    "k2_horizon": ("sglang.srt.configs.k2_horizon", "K2HorizonConfig"),
    "kimi_k25": ("sglang.srt.configs.kimi_k25", "KimiK25Config"),
    "kimi_k3": ("sglang.srt.configs.kimi_k3", "KimiK3Config"),
    "kimi_k31": ("sglang.srt.configs.kimi_k3", "KimiK31Config"),
    "kimi_linear": ("sglang.srt.configs.kimi_linear", "KimiLinearConfig"),
    "kimi_vl": ("sglang.srt.configs.kimi_vl", "KimiVLConfig"),
    "laguna": ("sglang.srt.configs.laguna", "LagunaConfig"),
    "locateanything": ("sglang.srt.configs.locate_anything", "LocateAnythingConfig"),
    "longcat_flash": ("sglang.srt.configs.longcat_flash", "LongcatFlashConfig"),
    "mamba": ("sglang.srt.configs.mamba", "MambaConfig"),
    "mamba2": ("sglang.srt.configs.mamba2", "Mamba2Config"),
    "minicpm5_moe": ("sglang.srt.configs.minicpm5", "MiniCPM5Config"),
    "minicpm_sala": ("sglang.srt.configs.minicpm", "MiniCPMHybridConfig"),
    "minicpmv4_6": ("sglang.srt.configs.minicpmv4_6", "MiniCPMV4_6Config"),
    "minicpmv4_6_vision": ("sglang.srt.configs.minicpmv4_6", "MiniCPMV4_6VisionConfig"),
    "minicpmv4_7": ("sglang.srt.configs.minicpmv4_7", "MiniCPMV4_7Config"),
    "minimax_m3_vl": ("sglang.srt.configs.minimax_vl", "MiniMaxM3VLConfig"),
    "mistral_large_5": (
        "sglang.srt.configs.mistral_large_5",
        "MistralLarge5Config",
    ),
    "mistral_large_5_text": (
        "sglang.srt.configs.mistral_large_5",
        "MistralLarge5TextConfig",
    ),
    "multi_modality": ("sglang.srt.configs.janus_pro", "MultiModalityConfig"),
    "muse_glimmer": ("sglang.srt.configs.muse_glimmer", "MuseGlimmerConfig"),
    "muse_glimmer_assistant": (
        "sglang.srt.configs.muse_glimmer",
        "MuseGlimmerAssistantConfig",
    ),
    "nanbeige": ("sglang.srt.configs.nanbeige", "NanbeigeConfig"),
    "nemotron_h": ("sglang.srt.configs.nemotron_h", "NemotronHConfig"),
    "nemotron_h_omni": (
        "sglang.srt.configs.nano_nemotron_vl",
        "NemotronH_Omni_Reasoning_V3_Config",
    ),
    "nemotron_h_puzzle": ("sglang.srt.configs.nemotron_h", "NemotronHPuzzleConfig"),
    "nemotron_labs_diffusion": (
        "sglang.srt.configs.nemotron_labs_diffusion",
        "NemotronLabsDiffusionConfig",
    ),
    "olmo3": ("sglang.srt.configs.olmo3", "Olmo3Config"),
    "qwen3_5": ("sglang.srt.configs.qwen3_5", "Qwen3_5Config"),
    "qwen3_5_moe": ("sglang.srt.configs.qwen3_5", "Qwen3_5MoeConfig"),
    "qwen3_5_moe_text": ("sglang.srt.configs.qwen3_5", "Qwen3_5MoeTextConfig"),
    "qwen3_5_text": ("sglang.srt.configs.qwen3_5", "Qwen3_5TextConfig"),
    "qwen3_next": ("sglang.srt.configs.qwen3_next", "Qwen3NextConfig"),
    "qwen4_exp": ("sglang.srt.configs.qwen4_exp", "Qwen4ExpConfig"),
    "qwen4_exp_text": ("sglang.srt.configs.qwen4_exp", "Qwen4ExpTextConfig"),
    "spark2_5": ("sglang.srt.configs.spark2_5", "Spark2_5Config"),
    "step3_vl": ("sglang.srt.configs.step3_vl", "Step3VLConfig"),
    "step3p5": ("sglang.srt.configs.step3p5", "Step3p5Config"),
    "step3p7": ("sglang.srt.configs.step3p7", "Step3p7Config"),
    "step5": ("sglang.srt.configs.step5", "Step5Config"),
    "step5_vl": ("sglang.srt.configs.step5", "Step5VLConfig"),
    "xing4_0": ("sglang.srt.configs.xing4_0", "Xing4_0Config"),
    "xllm": ("sglang.srt.configs.k2_horizon", "XllmConfig"),
}

# Cosmos3 (understanding tower) reuses the Qwen3-VL config schema. Register it
# with AutoConfig only (not `_CONFIG_REGISTRY`), so the nested `text_config` is
# flattened onto the top-level config in `get_config` — the same path the base
# Qwen3-VL config relies on. Adding it to `_CONFIG_REGISTRY` would trigger a
# `from_pretrained` reload that drops that flattening.
#
# transformers owns `cosmos3_omni` as `Cosmos3OmniConfig`, so this registration
# must lose to it (`exist_ok=False`).
#
# Cosmos3-Edge native text support starts from the checkpoint root config, then
# consumes `text_config` in `sglang.srt.models.cosmos3_edge`. `exist_ok=True`:
# no registry re-parse backs these up, so AutoConfig itself must resolve to
# SGLang's. Safe because they reuse the native class names.
#
# Self-registering modules (`muse_spark`, `unlimited_ocr`, `lfm2*`, `zaya`,
# `cohere2_moe`, `qwen3_asr`) register with `AutoConfig` / `CONFIG_MAPPING` on
# import; keep them here so lazy `ensure_config_registered` loads them on demand.
_AUTOCONFIG_ONLY_SPECS: Dict[str, tuple[str, str, bool]] = {
    "cohere2_moe": ("sglang.srt.configs.cohere2_moe", "Cohere2MoeConfig", True),
    "cosmos3_edge": ("sglang.srt.configs.cosmos3", "Cosmos3EdgeConfig", True),
    "cosmos3_edge_projector": (
        "sglang.srt.configs.cosmos3",
        "Cosmos3EdgeProjectorConfig",
        True,
    ),
    "cosmos3_edge_text": ("sglang.srt.configs.cosmos3", "Cosmos3EdgeTextConfig", True),
    "cosmos3_edge_vision": (
        "sglang.srt.configs.cosmos3",
        "Cosmos3EdgeVisionConfig",
        True,
    ),
    "cosmos3_omni": ("sglang.srt.configs.cosmos3", "Cosmos3Config", False),
    "lfm2": ("sglang.srt.configs.lfm2", "Lfm2Config", True),
    "lfm2_moe": ("sglang.srt.configs.lfm2_moe", "Lfm2MoeConfig", True),
    "lfm2_vl": ("sglang.srt.configs.lfm2_vl", "Lfm2VlConfig", True),
    "muse_spark": ("sglang.srt.configs.muse_spark", "MuseSparkConfig", True),
    "muse_spark_audio": ("sglang.srt.configs.muse_spark", "MuseSparkAudioConfig", True),
    "muse_spark_text": ("sglang.srt.configs.muse_spark", "MuseSparkTextConfig", True),
    "muse_spark_vision": (
        "sglang.srt.configs.muse_spark",
        "MuseSparkVisionConfig",
        True,
    ),
    "qwen3_asr": ("sglang.srt.configs.qwen3_asr", "Qwen3ASRConfig", True),
    "qwen3_asr_thinker": (
        "sglang.srt.configs.qwen3_asr",
        "Qwen3ASRThinkerConfig",
        True,
    ),
    "qwen4": ("sglang.srt.configs.qwen4_exp", "Qwen4Config", False),
    "qwen4_moe": ("sglang.srt.configs.qwen4_exp", "Qwen4MoeConfig", False),
    "unlimited-ocr": (
        "sglang.srt.configs.unlimited_ocr",
        "UnlimitedVLConfig",
        False,
    ),
    "unlimited_language": (
        "sglang.srt.configs.unlimited_ocr",
        "UnlimitedLanguageConfig",
        False,
    ),
    "unlimited_ocr": (
        "sglang.srt.configs.unlimited_ocr",
        "UnlimitedOCRConfig",
        False,
    ),
    "zaya": ("sglang.srt.configs.zaya", "ZayaConfig", True),
}


# DeepSeek V3.2 / V4 reuse the V3 config schema. Subclass the upstream
# transformers class with each model_type so AutoConfig.register passes its
# consistency check (which requires class.model_type == registered key).
# Default-value divergences (e.g. V4's topk_group) are handled in
# model_config.py post-load.
def _make_deepseek_v3_aliases() -> Dict[str, Type[PretrainedConfig]]:
    from transformers import DeepseekV3Config as _HFDeepseekV3Config

    class _DeepseekV32ConfigAlias(_HFDeepseekV3Config):
        model_type = "deepseek_v32"

    class _DeepseekV4ConfigAlias(_HFDeepseekV3Config):
        model_type = "deepseek_v4"
        hc_pre_from_prev_sublayer = False
        # V4 normalizes each attention query head (weightless rmsnorm) before RoPE.
        q_head_norm = True
        kv_source_layer_ids = ()
        index_source_layer_ids = ()
        candidate_source_layer_id = -1
        candidate_topk_blocks = 0
        candidate_block_size = 0
        engram_layer_ids = ()
        engram_num_embeddings = ()
        engram_max_ngram_size = 1
        engram_vocab_size = 0
        engram_n_heads = 0
        engram_head_dim = 0
        engram_pad_token_id = 2
        engram_compressed_vocab_size = 0

    # For kimi_k25_eagle3
    class _KimiK2ConfigAlias(_HFDeepseekV3Config):
        model_type = "kimi_k2"

    # Built from a native params.json by mistral_utils.adapt_config_dict.
    class _MistralLarge4ConfigAlias(_HFDeepseekV3Config):
        model_type = "mistral_large_4"

    return {
        "deepseek_v32": _DeepseekV32ConfigAlias,
        "deepseek_v4": _DeepseekV4ConfigAlias,
        "kimi_k2": _KimiK2ConfigAlias,
        "mistral_large_4": _MistralLarge4ConfigAlias,
    }


# Newer transformers versions (>=5.10.2) expose MellumConfig directly,
# but fallback to Qwen3MoeConfig for older versions.
def _make_mellum_config() -> Type[PretrainedConfig]:
    import transformers as _hf_transformers

    _HFMellumConfig = getattr(_hf_transformers, "MellumConfig", None)
    if _HFMellumConfig is not None:
        return _HFMellumConfig
    from transformers import Qwen3MoeConfig as _HFQwen3MoeConfig

    class _MellumConfigAlias(_HFQwen3MoeConfig):
        model_type = "mellum"

        def __post_init__(self, **kwargs):
            # Qwen3MoeConfig.__post_init__ wipes sliding_window unless
            # use_sliding_window=True. Mellum gates sliding attention
            # per-layer via layer_types, so preserve sliding_window
            # regardless of the legacy use_sliding_window flag.
            sliding_window = self.sliding_window
            super().__post_init__(**kwargs)
            self.sliding_window = sliding_window

    return _MellumConfigAlias


def _make_gemma4_unified_config() -> Type[PretrainedConfig]:
    from transformers import Gemma4Config as _HFGemma4Config

    class _Gemma4UnifiedConfigAlias(_HFGemma4Config):
        model_type = "gemma4_unified"

    return _Gemma4UnifiedConfigAlias


class _LazyConfigRegistry(Mapping):
    """Mapping from model_type -> PretrainedConfig subclass, loaded on first access."""

    _ALIAS_KEYS = (
        "deepseek_v32",
        "deepseek_v4",
        "kimi_k2",
        "mistral_large_4",
        "mellum",
        "gemma4_unified",
    )

    def __init__(self, specs: Dict[str, tuple[str, str]]):
        self._specs = dict(specs)
        self._loaded: Dict[str, Type[PretrainedConfig]] = {}
        self._registered: set[str] = set()

    def _load_alias(self, key: str) -> Type[PretrainedConfig]:
        if key in ("deepseek_v32", "deepseek_v4", "kimi_k2", "mistral_large_4"):
            aliases = _make_deepseek_v3_aliases()
            self._loaded.update(aliases)
            return self._loaded[key]
        if key == "mellum":
            cls = _make_mellum_config()
            self._loaded[key] = cls
            return cls
        if key == "gemma4_unified":
            cls = _make_gemma4_unified_config()
            self._loaded[key] = cls
            return cls
        raise KeyError(key)

    def __getitem__(self, key: str) -> Type[PretrainedConfig]:
        if key in self._loaded:
            return self._loaded[key]
        if key in self._specs:
            mod_name, attr = self._specs[key]
            cls = getattr(importlib.import_module(mod_name), attr)
            self._loaded[key] = cls
            return cls
        if key in self._ALIAS_KEYS:
            return self._load_alias(key)
        raise KeyError(key)

    def __contains__(self, key: object) -> bool:
        return key in self._specs or key in self._ALIAS_KEYS or key in self._loaded

    def __iter__(self):
        yield from self._specs
        for k in self._ALIAS_KEYS:
            if k not in self._specs:
                yield k

    def __len__(self) -> int:
        return len(self._specs) + sum(
            1 for k in self._ALIAS_KEYS if k not in self._specs
        )

    def ensure_registered(self, model_type: Optional[str]) -> None:
        if not model_type or model_type in self._registered:
            return
        if model_type in self:
            try:
                cls = self[model_type]
            except ImportError:
                return
            self._register_one(model_type, cls, exist_ok=False)
        elif model_type in _AUTOCONFIG_ONLY_SPECS:
            mod_name, attr, exist_ok = _AUTOCONFIG_ONLY_SPECS[model_type]
            cls = getattr(importlib.import_module(mod_name), attr)
            self._register_one(model_type, cls, exist_ok=exist_ok)

    def _register_one(
        self, name: str, cls: Type[PretrainedConfig], *, exist_ok: bool
    ) -> None:
        self._registered.add(name)
        try:
            from transformers.models.auto.configuration_auto import CONFIG_MAPPING

            if name in getattr(CONFIG_MAPPING, "_extra_content", ()):
                return
        except ImportError:
            pass
        try:
            if exist_ok:
                AutoConfig.register(name, cls, exist_ok=True)
            else:
                AutoConfig.register(name, cls)
        except ValueError as e:
            err = str(e).lower()
            if "already registered" not in err and "already used" not in err:
                logger.warning("Failed to register config %s: %s", name, e)


_CONFIG_REGISTRY = _LazyConfigRegistry(_LAZY_CONFIG_SPECS)


def _install_autoconfig_lazy_hook() -> None:
    """Resolve lazy SGLang custom configs when AutoConfig is used directly."""
    try:
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING
    except ImportError:
        return
    cls = type(CONFIG_MAPPING)
    if getattr(cls, "_sglang_lazy_hooked", False):
        return
    orig_getitem = cls.__getitem__
    orig_contains = cls.__contains__

    def _lazy_getitem(self, key):
        if self is CONFIG_MAPPING and isinstance(key, str):
            if key not in self._extra_content and (
                key in _CONFIG_REGISTRY or key in _AUTOCONFIG_ONLY_SPECS
            ):
                _CONFIG_REGISTRY.ensure_registered(key)
        return orig_getitem(self, key)

    def _lazy_contains(self, key):
        if self is CONFIG_MAPPING and isinstance(key, str):
            if key in _CONFIG_REGISTRY or key in _AUTOCONFIG_ONLY_SPECS:
                return True
        return orig_contains(self, key)

    cls.__getitem__ = _lazy_getitem
    cls.__contains__ = _lazy_contains
    cls._sglang_lazy_hooked = True


_install_autoconfig_lazy_hook()


def ensure_config_registered(config_dict_or_type) -> None:
    """Register SGLang custom AutoConfig class(es) for ``model_type`` on demand."""
    if isinstance(config_dict_or_type, str):
        _CONFIG_REGISTRY.ensure_registered(config_dict_or_type)
        return
    if isinstance(config_dict_or_type, dict):
        mt = config_dict_or_type.get("model_type")
        if isinstance(mt, str):
            _CONFIG_REGISTRY.ensure_registered(mt)
        for sub_key in (
            "text_config",
            "vision_config",
            "audio_config",
            "llm_config",
            "projector_config",
        ):
            sub = config_dict_or_type.get(sub_key)
            if isinstance(sub, dict):
                ensure_config_registered(sub)


# ---------------------------------------------------------------------------
# Download / path helpers
# ---------------------------------------------------------------------------


def download_from_hf(
    model_path: str,
    allow_patterns: Optional[Union[str, list]] = None,
    revision: Optional[str] = None,
):
    if os.path.exists(model_path):
        return model_path

    if not allow_patterns:
        allow_patterns = ["*.json", "*.bin", "*.model"]

    return snapshot_download(
        model_path, allow_patterns=allow_patterns, revision=revision
    )


def resolve_runai_obj_uri(model_name_or_path: str) -> str:
    if is_runai_obj_uri(model_name_or_path):
        return ObjectStorageModel.get_path(model_name_or_path)
    return model_name_or_path


def _resolve_local_or_cached_file(model_name_or_path, filename, revision=None):
    """Resolve a file from a local directory or HF hub cache (no network)."""
    local_path = Path(model_name_or_path) / filename
    if local_path.is_file():
        return str(local_path)
    from huggingface_hub import hf_hub_download

    return hf_hub_download(
        model_name_or_path, filename, revision=revision, local_files_only=True
    )


def _cached_file_exists(model_name_or_path, filename, revision=None) -> bool:
    """Whether *filename* is available locally or in the HF cache (no network)."""
    try:
        _resolve_local_or_cached_file(model_name_or_path, filename, revision)
        return True
    except Exception:
        return False


def _remote_file_exists(repo_id, filename, revision=None) -> bool:
    """Whether *filename* exists on the HF hub (HEAD request only, no download).

    Returns False on any error (offline, gated, network, invalid id) so callers
    fall back to their default path instead of crashing.
    """
    from huggingface_hub.constants import HF_HUB_OFFLINE

    if HF_HUB_OFFLINE:
        return False
    try:
        from huggingface_hub import HfApi

        return HfApi().file_exists(repo_id, filename, revision=revision)
    except Exception:
        return False


def check_gguf_file(model: Union[str, os.PathLike]) -> bool:
    model = Path(model)
    if not model.is_file():
        return False
    elif model.suffix == ".gguf":
        return True

    with open(model, "rb") as f:
        header = f.read(4)
    return header == b"GGUF"


def resolve_hf_gguf_reference(
    model: str, revision: Optional[str] = None
) -> Optional[str]:
    """Download a .gguf named by Hub reference and return its local path.

    owner/repo/path/inside/repo.gguf   -> exactly that file
    owner/repo:QUANT_TYPE              -> the only matching quantization
    owner/repo                         -> the only .gguf in the repo
    """
    from sglang.srt.utils import is_remote_url

    if not model or os.path.exists(model) or is_remote_url(model):
        return None

    from huggingface_hub import hf_hub_download

    if ":" in model:
        repo_id, _, quant_type = model.rpartition(":")
        if repo_id.count("/") != 1 or not quant_type:
            return None

        from huggingface_hub import HfApi

        files = [
            sibling.rfilename
            for sibling in HfApi().repo_info(repo_id, revision=revision).siblings
        ]
        suffix = f"-{quant_type}.gguf"
        candidates = [filename for filename in files if filename.endswith(suffix)]
        if not candidates:
            available = sorted(
                filename for filename in files if filename.endswith(".gguf")
            )
            raise ValueError(
                f"No file matching quant type {quant_type!r} in {repo_id}. "
                f"Available GGUF files: {available}"
            )
        if len(candidates) > 1:
            raise ValueError(
                f"Quant type {quant_type!r} is ambiguous in {repo_id}: "
                f"{sorted(candidates)}. Pass the full owner/repo/path/file.gguf "
                "reference instead."
            )
        return hf_hub_download(repo_id, candidates[0], revision=revision)

    parts = model.strip("/").split("/")
    if len(parts) < 2:
        return None

    if len(parts) > 2 and model.endswith(".gguf"):
        repo_id = "/".join(parts[:2])
        filename = "/".join(parts[2:])
        return hf_hub_download(repo_id, filename, revision=revision)

    if len(parts) != 2:
        return None

    from huggingface_hub import HfApi

    try:
        files = [
            s.rfilename for s in HfApi().repo_info(model, revision=revision).siblings
        ]
    except Exception:
        return None
    if any(f == "config.json" for f in files):
        return None

    candidates = [f for f in files if f.endswith(".gguf")]
    if not candidates:
        return None
    if len(candidates) > 1:
        listing = "\n  ".join(f"{model}/{f}" for f in sorted(candidates))
        raise ValueError(
            f"{model} contains {len(candidates)} .gguf files; name the one to "
            f"serve:\n  {listing}"
        )
    return hf_hub_download(model, candidates[0], revision=revision)


def gguf_sidecar_dir(
    gguf_path: Union[str, os.PathLike], sentinel: str
) -> Optional[Path]:
    """Directory containing *sentinel* next to a .gguf file, if there is one."""
    directory = Path(gguf_path).parent
    return directory if (directory / sentinel).is_file() else None


# ---------------------------------------------------------------------------
# Rope / text config helpers
# ---------------------------------------------------------------------------


def get_rope_config(config):
    """Get (rope_theta, rope_params) from config, supporting both v4 and v5.

    Trust-remote-code configs or parent configs passed to sub-models may not
    have the v5 ``rope_parameters`` property, so we fall back to the v4-style
    ``config.rope_theta`` / ``config.rope_scaling`` attributes.

    Returns:
        (rope_theta, rope_params): In v5, rope_params is the full
        rope_parameters dict (which subsumes rope_scaling and includes
        rope_theta). In v4, rope_params is the rope_scaling dict or None.
    """
    rope_params = getattr(config, "rope_parameters", None)
    if rope_params is not None:
        rope_theta = rope_params.get("rope_theta", getattr(config, "rope_theta", 10000))
        return rope_theta, rope_params
    return getattr(config, "rope_theta", 10000), getattr(config, "rope_scaling", None)


def _patch_text_config(parent_config: PretrainedConfig, text_config):
    """Synchronize standard attributes between parent config and text sub-config.

    In transformers v5, the "untangle config" refactor removed automatic
    inheritance of top-level PretrainedConfig attributes (pad_token_id,
    tie_word_embeddings, etc.) from sub-configs. Downstream code expects
    these attributes to be present on both configs (some models pass the
    parent directly to the language model, others pass the text sub-config),
    so we propagate in both directions when an attribute is missing.
    (See https://github.com/huggingface/transformers/pull/41541)
    """
    _ATTRS_TO_PROPAGATE = [
        "pad_token_id",
        "bos_token_id",
        "eos_token_id",
        "tie_word_embeddings",
    ]
    for attr in _ATTRS_TO_PROPAGATE:
        parent_has = hasattr(parent_config, attr)
        text_has = hasattr(text_config, attr)
        if parent_has and not text_has:
            setattr(text_config, attr, getattr(parent_config, attr))
        elif text_has and not parent_has:
            setattr(parent_config, attr, getattr(text_config, attr))
    return text_config


def get_hf_text_config(config: PretrainedConfig):
    """Get the "sub" config relevant to llm for multi modal models.
    No op for pure text models.
    """
    if config.architectures is not None:
        class_name = config.architectures[0]
        if class_name.startswith("Llava") and class_name.endswith("ForCausalLM"):
            # We support non-hf version of llava models, so we do not want to
            # read the wrong values from the unused default text_config.
            # NOTE(HandH1998): We set `torch_dtype` of config to `torch.float16` for the weights, as
            # `torch.float16` is default used for image features in `python/sglang/srt/models/llava.py`.
            setattr(config, "dtype", torch.float16)
            return config

    text_config = None

    # Some models (e.g. DeepSeek-OCR) store sub-configs as plain dicts.
    # Convert to PretrainedConfig early so hasattr() checks and asserts work.
    parent_dtype = getattr(config, "dtype", None)
    for _attr in ("text_config", "llm_config", "language_config", "thinker_config"):
        _sub = getattr(config, _attr, None)
        if isinstance(_sub, dict):
            _converted = PretrainedConfig(**_sub)
            if getattr(_converted, "dtype", None) is None and parent_dtype is not None:
                _converted.dtype = parent_dtype
            setattr(config, _attr, _converted)
        elif _sub is not None and parent_dtype is not None:
            # transformers v5 multimodal configs (e.g. Mistral3Config) carry
            # `dtype` only on the top-level config, leaving the sub-configs at
            # None. Without this, _get_and_verify_dtype falls back to float32
            # and then "auto" downcasts to float16, which overflows the Pixtral
            # vision tower on real images and produces NaN features.
            if getattr(_sub, "dtype", None) is None:
                _sub.dtype = parent_dtype

    # Priority: thinker_config > llm_config > language_config > text_config
    if hasattr(config, "thinker_config"):
        # qwen2.5 omni
        thinker_config = config.thinker_config
        if hasattr(thinker_config, "text_config"):
            setattr(
                thinker_config.text_config,
                "dtype",
                getattr(thinker_config, "dtype", None),
            )
            text_config = thinker_config.text_config
        else:
            text_config = thinker_config
    elif hasattr(config, "llm_config"):
        # PointsV1.5 Chat Model
        assert hasattr(config.llm_config, "num_attention_heads")
        text_config = config.llm_config
    elif hasattr(config, "language_config"):
        text_config = config.language_config
    elif hasattr(config, "text_config"):
        # The code operates under the assumption that text_config should have
        # `num_attention_heads` (among others). Assert here to fail early
        # if transformers config doesn't align with this assumption.
        assert hasattr(config.text_config, "num_attention_heads")
        text_config = config.text_config

    # Ensure rope_scaling dicts have "type" for remote-code compat (v5).
    normalize_rope_scaling_compat(config)

    if text_config is not None:
        return _patch_text_config(config, text_config)
    return config


# ---------------------------------------------------------------------------
# Model-specific helpers
# ---------------------------------------------------------------------------


def _ensure_sub_configs(config: PretrainedConfig, *attr_names: str) -> None:
    """Convert dict-valued sub-configs to proper AutoConfig objects in-place."""
    for attr in attr_names:
        sub = getattr(config, attr, None)
        if sub is not None and isinstance(sub, dict):
            ensure_config_registered(sub)
            setattr(config, attr, AutoConfig.for_model(**sub))


def _is_deepseek_ocr_model(config: PretrainedConfig) -> bool:
    # TODO: Remove this workaround once AutoConfig correctly identifies deepseek-ocr.
    # Hugging Face's AutoConfig currently misidentifies it as deepseekvl2.
    auto_map = getattr(config, "auto_map", None) or {}
    return auto_map.get("AutoModel") == "modeling_deepseekocr.DeepseekOCRForCausalLM"


def _is_deepseek_ocr2_model(config: PretrainedConfig) -> bool:
    auto_map = getattr(config, "auto_map", None) or {}
    return auto_map.get("AutoModel") == "modeling_deepseekocr2.DeepseekOCR2ForCausalLM"


def _override_v_head_dim_if_zero(config: PretrainedConfig, patch: int = 128) -> None:
    patched = False
    for attr in ("text_config", "language_config"):
        sub = getattr(config, attr, None)
        if sub is None:
            continue
        if isinstance(sub, dict):
            if sub.get("v_head_dim") == 0:
                sub["v_head_dim"] = patch
                patched = True
        elif getattr(sub, "v_head_dim", None) == 0:
            sub.v_head_dim = patch
            patched = True
    if patched:
        logger.warning(
            f"Overriding v_head_dim from 0 to {patch} to avoid potential issues."
        )


# ---------------------------------------------------------------------------
# Context length / generation config
# ---------------------------------------------------------------------------

# Models don't use the same configuration key for determining the maximum
# context length.  Store them here so we can sanely check them.
# NOTE: The ordering here is important. Some models have two of these and we
# have a preference for which value gets used.
CONTEXT_LENGTH_KEYS = [
    "max_sequence_length",
    "seq_length",
    "max_seq_len",
    "model_max_length",
    "max_position_embeddings",
]


def get_context_length(config):
    """Get the context length of a model from a huggingface model configs."""
    text_config = config
    rope_scaling = getattr(text_config, "rope_scaling", None)
    if rope_scaling:
        rope_scaling_factor = rope_scaling.get("factor", 1)
        if "original_max_position_embeddings" in rope_scaling:
            rope_scaling_factor = 1
        if rope_scaling.get("rope_type", None) == "llama3":
            rope_scaling_factor = 1
    else:
        rope_scaling_factor = 1

    for key in CONTEXT_LENGTH_KEYS:
        val = getattr(text_config, key, None)
        if val is not None:
            return int(rope_scaling_factor * val)
    return 2048


@lru_cache_frozenset(maxsize=32)
def get_generation_config(
    model: str,
    trust_remote_code: bool,
    revision: Optional[str] = None,
    **kwargs,
):
    if check_gguf_file(model):
        sidecar = gguf_sidecar_dir(model, "generation_config.json")
        if sidecar is not None:
            model = str(sidecar)
        else:
            from .gguf_native import (
                build_gguf_generation_config,
                has_native_gguf_support,
            )

            if has_native_gguf_support(model):
                return build_gguf_generation_config(model)

    try:
        return GenerationConfig.from_pretrained(
            model, trust_remote_code=trust_remote_code, revision=revision, **kwargs
        )
    except (FileNotFoundError, OSError) as e:
        # A missing generation_config.json is normal for many checkpoints and
        # is surfaced by HF as a generic OSError (not FileNotFoundError). Treat
        # it as benign — proceed without a generation config, at DEBUG level so
        # normal startup logs stay quiet.
        logger.debug(
            "No generation config for %s: %s. Proceeding without it.",
            model,
            e,
        )
        return None


# ---------------------------------------------------------------------------
# Tokenizer / processor helpers
# ---------------------------------------------------------------------------


# Some models don't have an available processor, e.g.: InternVL
def get_tokenizer_from_processor(processor):
    from transformers import PreTrainedTokenizerBase

    if isinstance(processor, PreTrainedTokenizerBase):
        return processor
    return processor.tokenizer


# Turn-final markers that some checkpoints ship without EOS metadata:
# <|eom_id|> (Llama-3 tool use), <|content_model_end_sampling|> (Inkling,
# whose bundled tokenizer config leaves eos_token unset), and
# <|ifm|im_end|> (some K2 Horizon checkpoints, notably 0.9B, name only
# <|endoftext|> as EOS).
_ADDITIONAL_STOP_TOKEN_TEXTS = (
    "<|eom_id|>",
    "<|content_model_end_sampling|>",
    "<|ifm|im_end|>",
)


def attach_additional_stop_token_ids(tokenizer):
    added = tokenizer.get_added_vocab()
    stop_ids = {added[text] for text in _ADDITIONAL_STOP_TOKEN_TEXTS if text in added}
    assistant_id = added.get("<|assistant|>")
    if assistant_id is not None and isinstance(tokenizer.chat_template, str):
        from sglang.srt.parser.template_detection import is_glm53_template

        if is_glm53_template(tokenizer.chat_template):
            # The checkpoint can emit another assistant turn after the answer.
            stop_ids.add(assistant_id)
    tokenizer.additional_stop_token_ids = stop_ids or None
