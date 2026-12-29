"""Registry for draft model configuration rewrites.

Models register their target-to-draft config rewrites from their own config
modules so ``ModelConfig._config_draft_model`` stays free of architecture
branches. Architectures without an SGLang config module imported at startup
register defaults at the bottom of this file.
"""

from __future__ import annotations

import copy
import importlib
import logging
from typing import Any, Callable

import msgspec

logger = logging.getLogger(__name__)


class _DraftModelArchRule(msgspec.Struct, frozen=True):
    draft_arch: str
    single_nextn_layer: bool = False
    promote_text_config: bool = False
    deepcopy_config: bool = False

    def __call__(self, model_config: Any) -> None:
        if self.promote_text_config:
            text_config = (
                copy.deepcopy(model_config.hf_text_config)
                if self.deepcopy_config
                else model_config.hf_text_config
            )
            model_config.hf_config = text_config
            model_config.hf_text_config = text_config
            model_config.hf_config.architectures = [self.draft_arch]
        else:
            if self.deepcopy_config:
                from sglang.srt.hf_transformers import get_hf_text_config

                model_config.hf_config = copy.deepcopy(model_config.hf_config)
                model_config.hf_text_config = get_hf_text_config(model_config.hf_config)
            model_config.hf_config.architectures[0] = self.draft_arch

        if self.single_nextn_layer:
            model_config.hf_config.num_nextn_predict_layers = 1


DraftModelConfigHandler = Callable[[Any], None]

_DRAFT_ARCH_HANDLERS: dict[str, dict[str | None, DraftModelConfigHandler]] = {}
_DRAFT_TEXT_CONFIG_HANDLERS: dict[type, dict[str | None, DraftModelConfigHandler]] = {}


def _register_entry(
    registry: dict[Any, dict[str | None, Any]],
    key: Any,
    speculative_algorithm: str | None,
    entry: Any,
) -> None:
    by_algo = registry.setdefault(key, {})
    previous = by_algo.get(speculative_algorithm)
    if previous is not None and previous != entry:
        raise ValueError(
            "Conflicting draft model config registration for "
            f"{key!r} (speculative_algorithm={speculative_algorithm!r})"
        )
    by_algo[speculative_algorithm] = entry


def register_draft_model_arch(
    arch: str,
    draft_arch: str,
    *,
    single_nextn_layer: bool = False,
    promote_text_config: bool = False,
    deepcopy_config: bool = False,
    speculative_algorithm: str | None = None,
) -> None:
    """Register a declarative target-to-draft architecture rewrite."""
    rule = _DraftModelArchRule(
        draft_arch=draft_arch,
        single_nextn_layer=single_nextn_layer,
        promote_text_config=promote_text_config,
        deepcopy_config=deepcopy_config,
    )
    _register_entry(_DRAFT_ARCH_HANDLERS, arch, speculative_algorithm, rule)


def register_draft_model_config(
    target: str | type,
    handler: DraftModelConfigHandler,
    *,
    speculative_algorithm: str | None = None,
) -> None:
    """Register a custom draft-config handler for an arch name or text-config class."""
    registry = (
        _DRAFT_TEXT_CONFIG_HANDLERS
        if isinstance(target, type)
        else _DRAFT_ARCH_HANDLERS
    )
    _register_entry(registry, target, speculative_algorithm, handler)


def _lookup_entry(
    by_algo: dict[str | None, DraftModelConfigHandler],
    speculative_algorithm: str | None,
) -> DraftModelConfigHandler | None:
    if speculative_algorithm in by_algo:
        return by_algo[speculative_algorithm]
    return by_algo.get(None)


def _configure_namespaced_dspark_draft(model_config: Any) -> None:
    from sglang.srt.speculative.dspark_components.dspark_config import (
        resolve_namespaced_dspark_draft_config,
    )

    projected = resolve_namespaced_dspark_draft_config(model_config.hf_config)
    if projected is None:
        return

    model_config.hf_config = model_config.hf_text_config = projected
    draft_quantized = bool(projected.dspark_config.get("quantization_config"))
    if (
        model_config.is_draft_quantization_explicit
        and model_config.quantization is None
    ):
        if draft_quantized:
            raise ValueError(
                "Explicit unquant cannot override a quantized DSpark draft."
            )
        # Discard inherited metadata only on the isolated draft copy.
        projected.quantization_config = None
    elif (
        not model_config.is_draft_quantization_explicit
        and not draft_quantized
        and projected.architectures[0] == "LingV3ForCausalLMDSparkMLA"
    ):
        # Native drafts are unquantized; do not inherit target quantization.
        projected.quantization_config = None
        model_config.quantization = None


def _configure_mistral_large_4_dspark_draft(model_config: Any) -> None:
    from sglang.srt.hf_transformers.mistral_utils import (
        mistral_large_4_dspark_draft_config,
    )
    from sglang.srt.speculative.dspark_components.dspark_config import (
        checkpoint_bundles_dspark_draft,
    )

    if not checkpoint_bundles_dspark_draft(model_config.hf_text_config):
        return

    model_config.hf_config = model_config.hf_text_config = (
        mistral_large_4_dspark_draft_config(model_config.hf_text_config)
    )
    # The draft ships in BF16 whatever the target's quantization.
    if not model_config.is_draft_quantization_explicit:
        model_config.quantization = None


_LAZY_DRAFT_ARCH_MODULES: dict[str, str] = {
    "BailingMoeForCausalLM": "sglang.srt.configs.bailing_hybrid",
    "BailingMoeV2ForCausalLM": "sglang.srt.configs.bailing_hybrid",
    "BailingMoeV2_5ForCausalLM": "sglang.srt.configs.bailing_hybrid",
    "BailingMoeV3ForCausalLM": "sglang.srt.configs.bailing_hybrid",
    "BailingMoeForCausalLMNextN": "sglang.srt.configs.bailing_hybrid",
    "BailingMoeV3VLForConditionalGeneration": "sglang.srt.configs.bailing_hybrid",
    "Ernie5_5_MoeForCausalLM": "sglang.srt.configs.ernie55",
    "ExaoneMoEForCausalLM": "sglang.srt.configs.exaone",
    "ExaoneMoeForCausalLM": "sglang.srt.configs.exaone",
    "GigaChat35ForCausalLM": "sglang.srt.configs.gigachat35",
    "GigaChat4ForCausalLM": "sglang.srt.configs.gigachat4",
    "Glm5NextForConditionalGeneration": "sglang.srt.configs.glm5_next",
    "HYV4ForCausalLM": "sglang.srt.configs.hy_v4",
    "HYV4VLForConditionalGeneration": "sglang.srt.configs.hy_v4",
    "InklingForConditionalGeneration": "sglang.srt.configs.inkling",
    "Inkling2ForConditionalGeneration": "sglang.srt.configs.inkling2",
    "Inkling2LoopForConditionalGeneration": "sglang.srt.configs.inkling2",
    "InternS2MobiusForConditionalGeneration": "sglang.srt.configs.interns2_mobius",
    "InternS2PreviewForConditionalGeneration": "sglang.srt.configs.interns2preview",
    "JinaOCRForCausalLM": "sglang.srt.configs.jina_ocr",
    "LongcatFlashForCausalLM": "sglang.srt.configs.longcat_flash",
    "DSparkMiniMaxDraftModel": "sglang.srt.configs.minimax_vl",
    "MistralLarge5ForConditionalGeneration": "sglang.srt.configs.mistral_large_5",
    "NemotronH_Omni_Reasoning_V3": "sglang.srt.configs.nano_nemotron_vl",
    "NemotronHForCausalLM": "sglang.srt.configs.nemotron_h",
    "NemotronHPuzzleForCausalLM": "sglang.srt.configs.nemotron_h",
    "Nemotron4ForConditionalGeneration": "sglang.srt.configs.nemotron_shortcut",
    "Qwen3_5ForConditionalGeneration": "sglang.srt.configs.qwen3_5",
    "Qwen3_5MoeForConditionalGeneration": "sglang.srt.configs.qwen3_5",
    "Qwen3_5ForCausalLM": "sglang.srt.configs.qwen3_5",
    "Qwen3_5MoeForCausalLM": "sglang.srt.configs.qwen3_5",
    "Qwen3NextForCausalLM": "sglang.srt.configs.qwen3_next",
    "Qwen4ExpForConditionalGeneration": "sglang.srt.configs.qwen4_exp",
    "Step3p5ForCausalLM": "sglang.srt.configs.step3p5",
    "Step3p7ForConditionalGeneration": "sglang.srt.configs.step3p7",
    "Step5ForCausalLM": "sglang.srt.configs.step5",
    "Step5ForConditionalGeneration": "sglang.srt.configs.step5",
    "Xing4_0ForCausalLM": "sglang.srt.configs.xing4_0",
}


def configure_draft_model(model_config: Any) -> None:
    """Apply registered draft-model rewrites to ``model_config``."""
    speculative_algorithm = model_config.speculative_algorithm

    if speculative_algorithm in (None, "DSPARK"):
        _configure_namespaced_dspark_draft(model_config)

    for config_class, by_algo in _DRAFT_TEXT_CONFIG_HANDLERS.items():
        if isinstance(model_config.hf_text_config, config_class):
            entry = _lookup_entry(by_algo, speculative_algorithm)
            if entry is not None:
                entry(model_config)

    if getattr(
        model_config.hf_text_config, "model_type", None
    ) == "mistral_large_4" and speculative_algorithm in (None, "DSPARK"):
        _configure_mistral_large_4_dspark_draft(model_config)

    arch = model_config.hf_config.architectures[0]
    by_algo = _DRAFT_ARCH_HANDLERS.get(arch)
    if by_algo is None:
        lazy_mod = _LAZY_DRAFT_ARCH_MODULES.get(arch)
        if lazy_mod is not None:
            importlib.import_module(lazy_mod)
            by_algo = _DRAFT_ARCH_HANDLERS.get(arch)
    if by_algo is not None:
        entry = _lookup_entry(by_algo, speculative_algorithm)
        if entry is not None:
            entry(model_config)


def _configure_deepseek_v4_draft(model_config: Any) -> None:
    from sglang.srt.speculative.dspark_components.dspark_config import (
        checkpoint_bundles_dspark_draft,
    )

    # A dspark-bundled checkpoint may also carry MTP layers; the selected
    # algorithm decides which draft arch to load.
    if checkpoint_bundles_dspark_draft(
        model_config.hf_config
    ) and model_config.speculative_algorithm in (None, "DSPARK"):
        model_config.hf_config.architectures[0] = "DeepseekV4ForCausalLMDSpark"
        logger.info(
            "Draft checkpoint bundles a DSpark head; loading draft arch "
            "DeepseekV4ForCausalLMDSpark."
        )
    else:
        model_config.hf_config.architectures[0] = "DeepseekV4ForCausalLMNextN"
        model_config.hf_config.num_nextn_predict_layers = 1


# Default registrations for architectures without an SGLang config module
# imported at startup.
for _arch, _draft_arch in (
    ("DeepseekV3ForCausalLM", "DeepseekV3ForCausalLMNextN"),
    ("DeepseekV32ForCausalLM", "DeepseekV3ForCausalLMNextN"),
    ("GlmMoeDsaForCausalLM", "GlmMoeDsaForCausalLMNextN"),
    ("Glm4MoeForCausalLM", "Glm4MoeForCausalLMNextN"),
    ("Glm4MoeLiteForCausalLM", "Glm4MoeLiteForCausalLMNextN"),
    ("GlmOcrForConditionalGeneration", "GlmOcrForConditionalGenerationNextN"),
    ("MiMoForCausalLM", "MiMoMTP"),
    ("Ernie4_5_MoeForCausalLM", "Ernie4_5_MoeForCausalLMMTP"),
):
    register_draft_model_arch(_arch, _draft_arch)

for _arch, _draft_arch in (
    ("MiMoV2ForCausalLM", "MiMoV2MTP"),
    ("MiMoV2FlashForCausalLM", "MiMoV2MTP"),
    ("Qwen3MoeForCausalLM", "Qwen3MoeForCausalLMMTP"),
    ("HYV3ForCausalLM", "HYV3ForCausalLMNextN"),
):
    register_draft_model_arch(_arch, _draft_arch, single_nextn_layer=True)

register_draft_model_config("DeepseekV4ForCausalLM", _configure_deepseek_v4_draft)
