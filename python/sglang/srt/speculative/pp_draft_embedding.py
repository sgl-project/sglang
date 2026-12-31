"""Model-agnostic draft embedding for speculative decoding under pipeline parallelism.

The draft runs only on the last stage while the target embedding lives only on the
first stage, so the draft cannot share ``target.get_embed_and_head()``. This module
reads the target embed/head PP-safely and loads the checkpoint's input embedding
into the draft's own embedding parameter, touching only the shard that holds it.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import TYPE_CHECKING, Iterable, List, Optional, Tuple

import torch
from torch import nn

from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.layers.utils.common import PPMissingLayer
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_loader.weight_utils import default_weight_loader

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)

SAFETENSORS_INDEX_NAME = "model.safetensors.index.json"

# Module attribute names under which model families hang the input embedding.
_EMBED_ATTR_NAMES: Tuple[str, ...] = (
    "embed_tokens",
    "word_embeddings",
    "tok_embeddings",
    "embed",
)
# Checkpoint spellings of the input embedding, most common first.
EMBED_KEY_CANDIDATES: Tuple[str, ...] = (
    "model.embed_tokens.weight",
    "model.language_model.embed_tokens.weight",
    "language_model.model.embed_tokens.weight",
    "model.word_embeddings.weight",
    "tok_embeddings.weight",
    "embed_tokens.weight",
    "embed.weight",
)
_EMBED_KEY_SUFFIXES: Tuple[str, ...] = tuple(f"{n}.weight" for n in _EMBED_ATTR_NAMES)
# MTP / NextN layers carry their own embedding under ``layers.<n>.``; never pick it.
_LAYER_KEY_RE = re.compile(r"(^|\.)layers\.\d+\.")
_DRAFT_SUBMODULE_MARKERS: Tuple[str, ...] = ("mtp", "nextn", "eagle", "draft")
# Streaming and cache-transport formats have no weight files to re-open.
_REOPENABLE_LOAD_FORMATS = (
    LoadFormat.AUTO,
    LoadFormat.SAFETENSORS,
    LoadFormat.FASTSAFETENSORS,
    LoadFormat.INSTANTTENSOR,
    LoadFormat.MISTRAL,
    LoadFormat.PT,
    LoadFormat.NPCACHE,
)


def _target_input_embedding_is_missing(target_model: nn.Module) -> bool:
    """True when the target's input embedding on this stage is a ``PPMissingLayer``."""
    for name, module in target_model.named_modules():
        if name.rsplit(".", 1)[-1] in _EMBED_ATTR_NAMES and isinstance(
            module, PPMissingLayer
        ):
            return True
    return False


def _weight_or_none(module: Optional[nn.Module]) -> Optional[torch.Tensor]:
    if module is None or isinstance(module, PPMissingLayer):
        return None
    from sglang.srt.lora.layers import unwrap_lora_layer

    return unwrap_lora_layer(module).weight


def resolve_target_embed_and_head(
    target_model: nn.Module, *, draft_model: Optional[nn.Module] = None
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """PP-safe getter: a PPMissingLayer embedding maps to ``embed=None``; any
    other AttributeError propagates."""
    try:
        if draft_model is not None and hasattr(
            target_model, "get_embed_and_head_for_draft"
        ):
            found = _find_draft_embedding_module(draft_model, allow_replicated=True)
            if found is None:
                raise ValueError(
                    f"Draft model {draft_model.__class__.__name__} has no single "
                    "input embedding for target embedding sharing."
                )
            return target_model.get_embed_and_head_for_draft(found[1])
        return target_model.get_embed_and_head()
    except AttributeError:
        if not _target_input_embedding_is_missing(target_model):
            raise
        return None, _weight_or_none(target_model.lm_head)


def _find_draft_embedding_module(
    draft_model: nn.Module, *, allow_replicated: bool = False
) -> Optional[Tuple[str, nn.Module]]:
    """Find a single vocab-parallel or named replicated input embedding."""
    from sglang.srt.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    found = [
        (f"{name}.weight", module)
        for name, module in draft_model.named_modules()
        if (
            isinstance(module, VocabParallelEmbedding)
            or (
                allow_replicated
                and isinstance(module, nn.Embedding)
                and name.rsplit(".", 1)[-1] in _EMBED_ATTR_NAMES
            )
        )
        and not isinstance(module, ParallelLMHead)
    ]
    return found[0] if len(found) == 1 else None


def find_draft_embedding_param(
    draft_model: nn.Module,
) -> Optional[Tuple[str, nn.Parameter]]:
    found = _find_draft_embedding_module(draft_model)
    return (found[0], found[1].weight) if found is not None else None


def _is_input_embedding_key(key: str) -> bool:
    if not key.endswith(_EMBED_KEY_SUFFIXES) or _LAYER_KEY_RE.search(key):
        return False
    lowered = key.lower()
    return not any(marker in lowered for marker in _DRAFT_SUBMODULE_MARKERS)


def _pick_embedding_key(keys: Iterable[str]) -> Optional[str]:
    keys = set(keys)
    for candidate in EMBED_KEY_CANDIDATES:
        if candidate in keys:
            return candidate
    fallback = sorted((k for k in keys if _is_input_embedding_key(k)), key=len)
    return fallback[0] if fallback else None


def _safetensors_keys(path: str) -> List[str]:
    import safetensors

    with safetensors.safe_open(path, framework="pt", device="cpu") as f:
        return list(f.keys())


def _read_safetensors_tensor(path: str, key: str) -> torch.Tensor:
    import safetensors

    with safetensors.safe_open(path, framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def prepare_checkpoint_files(
    model_path: str, *, revision: Optional[str], load_config: LoadConfig
) -> Tuple[str, List[str], bool]:
    """``(folder, weight_files, use_safetensors)`` via the standard model loader,
    so ModelScope resolution, ``--download-dir`` and ``load_format`` are honored."""
    from sglang.srt.model_loader.loader import DefaultModelLoader

    if load_config.load_format not in _REOPENABLE_LOAD_FORMATS:
        raise ValueError(
            "Pipeline-parallel speculative decoding needs to re-open the target "
            f"checkpoint for the draft embedding, which load format "
            f"{load_config.load_format!r} does not allow; use a disk-backed format."
        )
    return DefaultModelLoader(load_config)._prepare_weights(
        model_path, revision, fall_back_to_pt=True
    )


def load_embedding_tensor(
    folder: str, weight_files: List[str], *, use_safetensors: bool
) -> Tuple[str, torch.Tensor]:
    """``(key, tensor)`` of the checkpoint's input embedding; with an index only
    the owning shard is read, otherwise the key is picked over all shard headers."""
    if use_safetensors:
        index_file = os.path.join(folder, SAFETENSORS_INDEX_NAME)
        if os.path.exists(index_file):
            with open(index_file) as f:
                weight_map = json.load(f).get("weight_map", {}) or {}
            key = _pick_embedding_key(weight_map.keys())
            if key is not None:
                shard = os.path.join(folder, weight_map[key])
                return key, _read_safetensors_tensor(shard, key)
        keys_by_file = {path: _safetensors_keys(path) for path in weight_files}
        key = _pick_embedding_key(k for keys in keys_by_file.values() for k in keys)
        if key is not None:
            shard = next(p for p, keys in keys_by_file.items() if key in keys)
            return key, _read_safetensors_tensor(shard, key)
    else:
        from sglang.srt.model_loader.weight_utils import pt_weights_iterator

        for name, tensor in pt_weights_iterator(weight_files):
            if name in EMBED_KEY_CANDIDATES or _is_input_embedding_key(name):
                return name, tensor
    raise ValueError(
        f"No input embedding found in checkpoint under {folder}; looked for "
        f"{EMBED_KEY_CANDIDATES} or '*.<{'|'.join(_EMBED_ATTR_NAMES)}>.weight'."
    )


def load_draft_embedding_from_checkpoint(
    draft_model: nn.Module,
    model_path: str,
    *,
    revision: Optional[str],
    load_config: LoadConfig,
) -> nn.Parameter:
    """Load the checkpoint's input embedding into the draft's own parameter and
    return it; the parameter's ``weight_loader`` applies the TP shard."""
    found = find_draft_embedding_param(draft_model)
    if found is None:
        raise ValueError(
            f"Draft model {draft_model.__class__.__name__} has no single "
            "VocabParallelEmbedding, and the target cannot share its embedding from "
            "this pipeline stage (https://github.com/sgl-project/sglang/issues/39634)."
        )
    param_name, param = found
    _load_embedding_param(
        param,
        f"draft embedding {param_name}",
        model_path,
        revision=revision,
        load_config=load_config,
    )
    return param


def load_target_input_embedding(
    model_config: ModelConfig, load_config: LoadConfig, *, dtype: torch.dtype
) -> nn.Module:
    """The target's input embedding as a module of its own, for a draft that
    embeds with the target's table on a stage whose target does not hold it."""
    embedding = VocabParallelEmbedding(
        model_config.vocab_size,
        model_config.hf_text_config.hidden_size,
        params_dtype=dtype,
    )
    _load_embedding_param(
        embedding.weight,
        "the target's input embedding",
        model_config.model_path,
        revision=model_config.revision,
        load_config=load_config,
    )
    return embedding


def _load_embedding_param(
    param: nn.Parameter,
    what: str,
    model_path: str,
    *,
    revision: Optional[str],
    load_config: LoadConfig,
) -> None:
    if load_config.load_format == LoadFormat.DUMMY:
        return
    folder, weight_files, use_safetensors = prepare_checkpoint_files(
        model_path, revision=revision, load_config=load_config
    )
    key, loaded = load_embedding_tensor(
        folder, weight_files, use_safetensors=use_safetensors
    )
    # An FP8 table is floating point and full width, but needs its scale.
    plain = loaded.is_floating_point() and loaded.element_size() > 1
    if not plain or loaded.shape[-1] != param.shape[-1]:
        raise ValueError(
            f"Cannot load {what} from checkpoint key {key}: it is stored as "
            f"{loaded.dtype} {tuple(loaded.shape)}, not a plain table of width "
            f"{param.shape[-1]}. A quantized embedding is not supported here."
        )
    weight_loader = getattr(param, "weight_loader", default_weight_loader)
    weight_loader(param, loaded)
    logger.info(
        "Loaded %s from checkpoint key %s %s for pipeline-parallel "
        "speculative decoding.",
        what,
        key,
        tuple(loaded.shape),
    )


def resolve_draft_embed_and_head(
    *,
    target_model: nn.Module,
    draft_model: nn.Module,
    model_path: str,
    revision: Optional[str],
    load_config: LoadConfig,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Embed/head to bind into a draft; a stage without the target embedding
    uses the draft's own, loading it from the checkpoint unless the draft did."""
    embed, head = resolve_target_embed_and_head(target_model, draft_model=draft_model)
    if embed is None and getattr(draft_model, "loaded_input_embedding", False):
        found = find_draft_embedding_param(draft_model)
        if found is None:
            raise ValueError(
                f"Draft model {draft_model.__class__.__name__} loaded an input "
                "embedding but has no single VocabParallelEmbedding to share."
            )
        embed = found[1]
    elif embed is None:
        embed = load_draft_embedding_from_checkpoint(
            draft_model, model_path, revision=revision, load_config=load_config
        )
    return embed, head


def resolve_draft_embed_and_head_for_runners(
    target_runner: ModelRunner,
    draft_runner: ModelRunner,
) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    return resolve_draft_embed_and_head(
        target_model=target_runner.model,
        draft_model=draft_runner.model,
        model_path=target_runner.model_config.model_path,
        revision=target_runner.model_config.revision,
        load_config=target_runner.load_config,
    )
