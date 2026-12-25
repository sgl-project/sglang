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
"""Processor loading utilities."""

import json
from pathlib import Path
from typing import Optional

from transformers import (
    AutoImageProcessor,
    AutoProcessor,
    AutoTokenizer,
    PreTrainedTokenizerBase,
)
from transformers.utils import cached_file

from sglang.srt.configs.jina_ocr import JinaOCRConfig, is_jina_ocr_config
from sglang.srt.configs.mistral_large_5 import MISTRAL_LARGE_5_MODEL_TYPE
from sglang.srt.multimodal.customized_mm_processor_utils import _CUSTOMIZED_MM_PROCESSOR
from sglang.srt.utils import logger

from .common import (
    AutoConfig,
    _is_deepseek_ocr2_model,
    _is_deepseek_ocr_model,
    _override_v_head_dim_if_zero,
    _resolve_local_or_cached_file,
    attach_additional_stop_token_ids,
    download_from_hf,
    get_tokenizer_from_processor,
    resolve_runai_obj_uri,
    resolve_vila_tokenizer_path,
)
from .mistral_utils import (
    is_bare_tekken_checkpoint,
    is_mistral_common_tokenizer,
    is_mistral_model,
    load_mistral_config,
    patch_mistral_common_tokenizer,
    wrap_as_pixtral,
)
from .tokenizer import (
    _TOKENIZERS_BACKEND,
    _fastokens_patch_lifted,
    _fix_added_tokens_encoding,
    _fix_special_tokens_pattern,
    _fix_v5_add_bos_eos_token,
    _install_tokenizer_warnings_filter,
    _shim_fastokens_backend,
    get_tokenizer,
)

_IMAGE_PROCESSOR_BACKENDS = {"auto", "torchvision", "pil"}


def _normalize_image_processor_backend(
    image_processor_backend: Optional[str], use_fast: Optional[bool]
) -> str:
    backend = image_processor_backend or "auto"
    if backend not in _IMAGE_PROCESSOR_BACKENDS:
        raise ValueError(
            f"Unsupported image processor backend: {backend}. "
            f"Expected one of {sorted(_IMAGE_PROCESSOR_BACKENDS)}."
        )

    if use_fast is not None:
        legacy_backend = "torchvision" if use_fast else "pil"
        if backend not in {"auto", legacy_backend}:
            raise ValueError(
                f"use_fast={use_fast} conflicts with "
                f"image_processor_backend={backend!r}."
            )
        backend = legacy_backend
    return backend


def _apply_image_processor_backend(
    processor,
    tokenizer_name,
    args,
    trust_remote_code,
    revision,
    backend,
    kwargs,
):
    """Apply an explicit backend only to the image sub-processor.

    ProcessorMixin forwards generic kwargs to every sub-processor. Passing
    ``backend`` through AutoProcessor therefore also reaches tokenizers and
    video processors, where it has different semantics or may be read-only.
    """
    if backend == "auto" or not hasattr(processor, "image_processor"):
        return processor

    image_processor = processor.image_processor
    if getattr(image_processor, "backend", None) == backend:
        return processor

    image_processor_kwargs = dict(kwargs)
    image_processor_kwargs.pop("backend", None)
    image_processor_kwargs.pop("use_fast", None)
    processor.image_processor = AutoImageProcessor.from_pretrained(
        tokenizer_name,
        *args,
        trust_remote_code=trust_remote_code,
        revision=revision,
        backend=backend,
        **image_processor_kwargs,
    )
    return processor


def _build_processor_manually(
    model_path, config, trust_remote_code, revision, **kwargs
):
    """Build processor when AutoProcessor fails to resolve feature_extractor_type.

    In transformers v5, AutoProcessor.from_pretrained calls
    AutoFeatureExtractor.from_pretrained which fails if
    preprocessor_config.json lacks 'feature_extractor_type'. This resolves
    the processor class via dynamic module resolution and constructs it with
    individually-loaded components.
    """
    import transformers
    from transformers import AutoImageProcessor, AutoTokenizer
    from transformers.dynamic_module_utils import (
        get_class_from_dynamic_module,
        resolve_trust_remote_code,
    )

    # Resolve processor class from auto_map -- check both the model config
    # and the preprocessor_config.json (some models like MiniCPM-o only
    # declare AutoProcessor in the latter).
    auto_map = getattr(config, "auto_map", None) or {}
    proc_ref = auto_map.get("AutoProcessor")
    if not proc_ref:
        try:
            pp_file = _resolve_local_or_cached_file(
                model_path, "preprocessor_config.json", revision
            )
            with open(pp_file) as f:
                pp_auto_map = json.load(f).get("auto_map", {})
            proc_ref = pp_auto_map.get("AutoProcessor")
        except (OSError, json.JSONDecodeError, ValueError) as e:
            logger.warning(
                "_build_processor_manually: could not read preprocessor_config.json "
                "for %s: %s",
                model_path,
                e,
            )
    if not proc_ref:
        raise ValueError(f"Cannot determine processor class for {model_path}")

    # AutoProcessor skips its trust check when processor_class names a
    # built-in class, and that class failing is what brings us here. Importing
    # the auto_map module runs its code, and get_class_from_dynamic_module
    # never checks trust_remote_code.
    resolve_trust_remote_code(
        trust_remote_code, model_path, has_local_code=False, has_remote_code=True
    )
    proc_cls = get_class_from_dynamic_module(
        proc_ref, model_path, code_revision=revision
    )

    # Load sub-components individually (these succeed)
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=trust_remote_code, revision=revision
    )
    init_kwargs = {"tokenizer": tokenizer}

    if "image_processor" in getattr(proc_cls, "attributes", []):
        try:
            init_kwargs["image_processor"] = AutoImageProcessor.from_pretrained(
                model_path, trust_remote_code=trust_remote_code, revision=revision
            )
        except (ImportError, OSError, ValueError) as e:
            raise RuntimeError(
                f"Failed to load image_processor for {model_path}: {e}. "
                f"This model requires an image processor for multimodal features. "
                f"Check that the model files are complete and accessible."
            ) from e

    # Instantiate feature extractor from its declared class
    fe_class_name = getattr(proc_cls, "feature_extractor_class", None)
    if fe_class_name:
        fe_class = getattr(transformers, fe_class_name, None)
        if fe_class is not None:
            try:
                init_kwargs["feature_extractor"] = fe_class()
            except TypeError as e:
                logger.warning(
                    "Cannot instantiate feature extractor %s with no arguments "
                    "for %s: %s",
                    fe_class_name,
                    model_path,
                    e,
                )
        else:
            logger.warning(
                "Feature extractor class %s not found in transformers for %s",
                fe_class_name,
                model_path,
            )

    return proc_cls(**init_kwargs)


def _build_phi4mm_processor(model_path, trust_remote_code, revision):
    """Work around transformers v5 processor_config.json for Phi-4-MM."""
    from transformers import AutoTokenizer
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    if not trust_remote_code:
        raise ValueError(
            "The Phi-4-MM processor requires loading the model's processor code; "
            "pass --trust-remote-code to enable it."
        )

    pp_file = _resolve_local_or_cached_file(
        model_path, "preprocessor_config.json", revision
    )
    with open(pp_file) as f:
        raw = json.load(f)
    auto_map = raw["auto_map"]

    def load_cls(key):
        return get_class_from_dynamic_module(
            auto_map[key], model_path, code_revision=revision
        )

    image_processor = load_cls("AutoImageProcessor")(dynamic_hd=raw["dynamic_hd"])
    audio_processor = load_cls("AutoFeatureExtractor")(
        audio_compression_rate=raw["audio_compression_rate"],
        audio_downsample_rate=raw["audio_downsample_rate"],
        audio_feat_stride=raw["audio_feat_stride"],
    )
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=trust_remote_code, revision=revision
    )
    return load_cls("AutoProcessor")(
        image_processor=image_processor,
        audio_processor=audio_processor,
        tokenizer=tokenizer,
    )


def _is_phi4mm_audio_processor_type_error(error: TypeError) -> bool:
    message = str(error)
    return (
        "Phi4MMAudioFeatureExtractor" in message
        and "missing" in message
        and "audio_compression_rate" in message
    )


def _get_minimax_m31_processor(model_path, revision):
    from transformers import MiniMaxM3VLProcessor

    from sglang.srt.multimodal.processors.minimax_m31_media import (
        MiniMaxM31ImageProcessor,
        MiniMaxM31VideoProcessor,
    )

    filename = cached_file(model_path, "preprocessor_config.json", revision=revision)
    with open(filename) as f:
        raw = json.load(f)
    compression = raw.get("img_token_compression_config", {})
    common = {
        "patch_size": raw.get("patch_size", 14),
        "merge_size": compression.get("spatial_merge_size", 2),
        "temporal_patch_size": compression.get("temporal_patch_size", 2),
        "image_mean": raw.get("image_mean", [0.48145466, 0.4578275, 0.40821073]),
        "image_std": raw.get("image_std", [0.26862954, 0.26130258, 0.27577711]),
    }
    size = raw.get("size", [672, 672])
    max_size = (
        size if isinstance(size, (list, tuple)) else (size["height"], size["width"])
    )
    tokenizer = get_tokenizer(model_path, trust_remote_code=False, revision=revision)
    return MiniMaxM3VLProcessor(
        image_processor=MiniMaxM31ImageProcessor(max_size=max_size, **common),
        video_processor=MiniMaxM31VideoProcessor(max_size=max_size, **common),
        tokenizer=tokenizer,
        chat_template=getattr(tokenizer, "chat_template", None),
    )


def _get_glm5_next_processor(
    *,
    model_name: str,
    tokenizer: PreTrainedTokenizerBase,
    args: tuple,
    kwargs: dict,
    trust_remote_code: bool,
    revision: Optional[str],
    image_processor_backend: str,
):
    """Build a GLM-5.3-Flash processor around a tokenizer loaded from another path.

    A tokenizer-only override has no processor config, so the media components
    come from ``model_name`` and the media token IDs come from ``tokenizer``.
    """
    from transformers import AutoVideoProcessor, Glm5NextProcessor

    media_kwargs = dict(kwargs, trust_remote_code=trust_remote_code, revision=revision)
    if tokenizer.chat_template is None:
        processor_config, _ = Glm5NextProcessor.get_processor_dict(
            model_name, **media_kwargs
        )
        tokenizer.chat_template = processor_config.get("chat_template")
    image_kwargs = dict(media_kwargs)
    if image_processor_backend != "auto":
        image_kwargs["backend"] = image_processor_backend
    return Glm5NextProcessor(
        tokenizer=tokenizer,
        image_processor=AutoImageProcessor.from_pretrained(
            model_name, *args, **image_kwargs
        ),
        video_processor=AutoVideoProcessor.from_pretrained(
            model_name, *args, **media_kwargs
        ),
        chat_template=tokenizer.chat_template,
    )


def get_processor(
    tokenizer_name: str,
    *args,
    tokenizer_backend: str = "huggingface",
    **kwargs,
):
    try:
        return _get_processor(
            tokenizer_name, *args, tokenizer_backend=tokenizer_backend, **kwargs
        )
    except Exception:
        if tokenizer_backend != "fastokens":
            raise
        processor = _load_fastokens_processor_over_repaired_backend(
            tokenizer_name, *args, **kwargs
        )
        if processor is None:
            raise
        return processor


def _load_fastokens_processor_over_repaired_backend(tokenizer_name, *args, **kwargs):
    """Processor counterpart of ``tokenizer._load_fastokens_over_repaired_backend``."""
    try:
        with _fastokens_patch_lifted():
            processor = _get_processor(
                tokenizer_name, *args, tokenizer_backend="huggingface", **kwargs
            )
    except Exception:
        logger.warning("huggingface load for the fastokens retry failed", exc_info=True)
        return None
    if _shim_fastokens_backend(get_tokenizer_from_processor(processor)) is None:
        return None
    return processor


def _get_processor(
    tokenizer_name: str,
    *args,
    tokenizer_mode: str = "auto",
    trust_remote_code: bool = False,
    tokenizer_revision: Optional[str] = None,
    use_fast: Optional[bool] = None,
    image_processor_backend: Optional[str] = None,
    tokenizer_backend: str = "huggingface",
    model_name: Optional[str] = None,
    **kwargs,
):
    if tokenizer_backend == "fastokens":
        from .tokenizer import _ensure_fastokens_patched

        _ensure_fastokens_patched()

    revision = kwargs.pop("revision", tokenizer_revision)
    image_processor_backend = _normalize_image_processor_backend(
        image_processor_backend, use_fast
    )
    tokenizer_name = resolve_runai_obj_uri(tokenizer_name)
    if model_name is not None:
        model_name = resolve_runai_obj_uri(model_name)

    if is_mistral_model(tokenizer_name, revision=revision):
        config = load_mistral_config(
            tokenizer_name,
            trust_remote_code=trust_remote_code,
            revision=revision,
        )
    elif model_name is not None:
        config = AutoConfig.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
            revision=revision,
            **kwargs,
        )
    else:
        config = AutoConfig.from_pretrained(
            tokenizer_name,
            trust_remote_code=trust_remote_code,
            revision=revision,
            **kwargs,
        )
    if config.model_type == "llava_llama":
        from transformers import LlavaProcessor

        checkpoint = Path(
            download_from_hf(
                model_name or tokenizer_name,
                allow_patterns=["vision_tower/preprocessor_config.json"],
                revision=revision,
            )
        )
        tokenizer = get_tokenizer(
            (
                resolve_vila_tokenizer_path(tokenizer_name, revision)
                if model_name is None or model_name == tokenizer_name
                else tokenizer_name
            ),
            tokenizer_mode=tokenizer_mode,
            trust_remote_code=trust_remote_code,
            tokenizer_revision=revision,
            tokenizer_backend=tokenizer_backend,
        )
        tokenizer.add_special_tokens(
            {"extra_special_tokens": ["<image>"]},
            replace_extra_special_tokens=False,
        )
        if tokenizer.convert_tokens_to_ids("<image>") != config.image_token_index:
            raise ValueError("VILA tokenizer does not match the image token index")
        image_processor = AutoImageProcessor.from_pretrained(
            checkpoint / "vision_tower",
            **(
                {"backend": image_processor_backend}
                if image_processor_backend != "auto"
                else {}
            ),
        )
        return LlavaProcessor(
            image_processor=image_processor,
            tokenizer=tokenizer,
            patch_size=config.vision_config.patch_size,
            vision_feature_select_strategy="full",
        )
    if config.model_type == "deepseek_v41" and config.vision_n_layers > 0:
        return get_tokenizer(
            tokenizer_name, trust_remote_code=trust_remote_code, revision=revision
        )
    if config.model_type in ("inkling2", "inkling2_loop"):
        from sglang.srt.multimodal.inkling2.processor import Inkling2Processor

        return Inkling2Processor.from_pretrained(
            model_name or tokenizer_name,
            tokenizer_path=tokenizer_name,
            revision=revision,
            tokenizer_mode=tokenizer_mode,
            trust_remote_code=trust_remote_code,
            tokenizer_backend=tokenizer_backend,
            **kwargs,
        )
    is_ocr2 = _is_deepseek_ocr2_model(config)
    if _is_deepseek_ocr_model(config) or is_ocr2:
        config.model_type = (
            JinaOCRConfig.model_type if is_jina_ocr_config(config) else "deepseek-ocr"
        )
        config.update({"architectures": ["DeepseekOCRForCausalLM"]})
        if is_ocr2:
            _override_v_head_dim_if_zero(config)

    # Checkpoints with language_model_only=True are text-only despite their
    # multimodal-family config; route to tokenizer instead of the mm processor.
    if getattr(config, "language_model_only", False):
        return AutoTokenizer.from_pretrained(
            tokenizer_name,
            *args,
            trust_remote_code=trust_remote_code,
            revision=revision,
            **kwargs,
        )

    if config.model_type in {"qwen2_vl", "sarashina2_vision"}:
        if "size" not in kwargs:
            kwargs["size"] = {"shortest_edge": 3136, "longest_edge": 1003520}

    if config.model_type == "minimax_m3_vl":
        trust_remote_code = False

    try:
        if config.model_type == "minimax_m3_vl":
            processor = _get_minimax_m31_processor(tokenizer_name, revision)
        elif "InternVL3_5" in tokenizer_name:
            processor = AutoTokenizer.from_pretrained(
                tokenizer_name,
                *args,
                trust_remote_code=trust_remote_code,
                revision=revision,
                **kwargs,
            )
        else:
            if config.model_type in _CUSTOMIZED_MM_PROCESSOR:
                processor = _CUSTOMIZED_MM_PROCESSOR[config.model_type].from_pretrained(
                    tokenizer_name,
                    *args,
                    trust_remote_code=trust_remote_code,
                    revision=revision,
                    **kwargs,
                )
            else:
                processor = AutoProcessor.from_pretrained(
                    tokenizer_name,
                    *args,
                    trust_remote_code=trust_remote_code,
                    revision=revision,
                    **kwargs,
                )

    except TypeError as e:
        if config.model_type != "phi4mm" or not _is_phi4mm_audio_processor_type_error(
            e
        ):
            raise
        logger.info("Building Phi4MM processor manually for %s", tokenizer_name)
        processor = _build_phi4mm_processor(tokenizer_name, trust_remote_code, revision)
    except ValueError as e:
        error_message = str(e)
        if "Unrecognized feature extractor" in error_message:
            logger.info(
                "AutoProcessor failed on feature extractor for %s, "
                "constructing processor manually",
                tokenizer_name,
            )
            processor = _build_processor_manually(
                tokenizer_name,
                config,
                trust_remote_code,
                revision,
                **kwargs,
            )
        elif (
            "are not supported by" in error_message and "MistralCommon" in error_message
        ):
            logger.info(
                "AutoProcessor for %s rejected standard kwargs, "
                "retrying without trust_remote_code",
                tokenizer_name,
            )
            kwargs.pop("_from_auto", None)
            processor = AutoProcessor.from_pretrained(
                tokenizer_name,
                *args,
                revision=revision,
                **kwargs,
            )
        else:
            raise
    except OSError:
        # Bare-tekken Mistral3 repos (e.g. Mistral-Small-3.2) ship no HF processor files.
        if config.model_type != "mistral3" or not is_bare_tekken_checkpoint(
            tokenizer_name, revision
        ):
            raise
        logger.info(
            "No HF processor files for bare-tekken %s; building PixtralProcessor "
            "from config.json",
            tokenizer_name,
        )
        processor = wrap_as_pixtral(
            get_tokenizer(
                tokenizer_name, trust_remote_code=trust_remote_code, revision=revision
            ),
            config,
            spatial_merge_size=config.spatial_merge_size,
        )

    processor = _apply_image_processor_backend(
        processor,
        tokenizer_name,
        args,
        trust_remote_code,
        revision,
        image_processor_backend,
        kwargs,
    )
    if isinstance(processor, PreTrainedTokenizerBase) and config.model_type in (
        "pixtral",
        MISTRAL_LARGE_5_MODEL_TYPE,
    ):
        processor = wrap_as_pixtral(processor, config)

    tokenizer = get_tokenizer_from_processor(processor)

    # AutoProcessor may internally create a TokenizersBackend tokenizer
    # (same issue as get_tokenizer). Replace it with a properly loaded one.
    tokenizer_cls_name = type(tokenizer).__name__
    if tokenizer_cls_name == _TOKENIZERS_BACKEND or (
        tokenizer_mode == "mistral" and not is_mistral_common_tokenizer(tokenizer)
    ):
        logger.warning(
            "Processor tokenizer for %s is %s, reloading via get_tokenizer",
            tokenizer_name,
            tokenizer_cls_name,
        )
        tokenizer = get_tokenizer(
            tokenizer_name,
            tokenizer_mode=tokenizer_mode,
            trust_remote_code=trust_remote_code,
            tokenizer_revision=revision,
            tokenizer_backend=tokenizer_backend,
        )
        if isinstance(processor, PreTrainedTokenizerBase):
            processor = tokenizer
        else:
            processor.tokenizer = tokenizer

    _install_tokenizer_warnings_filter(tokenizer)
    _fix_v5_add_bos_eos_token(tokenizer, tokenizer_name, revision)

    if tokenizer.chat_template is None:
        local_path = download_from_hf(
            tokenizer_name,
            allow_patterns=["*.json", "*.jinja", "*.model"],
            revision=revision,
        )
        jinja_path = Path(local_path) / "chat_template.jinja"
        if jinja_path.is_file():
            tokenizer.chat_template = jinja_path.read_text()
            logger.info("Loaded chat_template from %s", jinja_path)

    patch_mistral_common_tokenizer(tokenizer)
    _fix_special_tokens_pattern(tokenizer)
    _fix_added_tokens_encoding(tokenizer)

    if (
        config.model_type == "glm5_next"
        and model_name is not None
        and model_name != tokenizer_name
        and isinstance(processor, PreTrainedTokenizerBase)
    ):
        processor = _get_glm5_next_processor(
            model_name=model_name,
            tokenizer=tokenizer,
            args=args,
            kwargs=kwargs,
            trust_remote_code=trust_remote_code,
            revision=revision,
            image_processor_backend=image_processor_backend,
        )

    attach_additional_stop_token_ids(tokenizer)
    return processor


def get_text_tokenizer(tokenizer_name: str, *, model_architectures=(), **kwargs):
    """Load a standalone tokenizer without changing a multimodal model's tokens.

    Gemma4's processor and direct tokenizer loaders configure BOS differently.
    Reuse the processor's tokenizer when omitting its encoders so the same text
    still produces the same input IDs. Loading a processor builds no model tower.
    """
    if "Gemma4ForConditionalGeneration" in (model_architectures or ()):
        return get_tokenizer_from_processor(get_processor(tokenizer_name, **kwargs))
    return get_tokenizer(tokenizer_name, **kwargs)
