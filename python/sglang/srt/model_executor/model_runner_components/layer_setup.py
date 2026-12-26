from __future__ import annotations

from typing import TYPE_CHECKING, Any, NamedTuple, Optional

import msgspec
from torch import nn

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig


class AttentionAndMoeLayers(NamedTuple):
    attention_layers: list[Any]
    moe_layers: list[Any]
    moe_fusions: list[Any]
    dsa_indexers: list[Any]
    mha_companion_layers: list[Any]


def _get_loop_num(hf_config: Any) -> int:
    # Nanbeige uses num_loops; IQuestLoopCoder uses loop_num.
    return int(getattr(hf_config, "loop_num", getattr(hf_config, "num_loops", 1)) or 1)


def compute_attention_and_moe_layers(layer_model: Any) -> AttentionAndMoeLayers:
    """``layer_model`` (the module owning ``layers``) may define
    ``get_attention_layers()``, returning one attention module (or None) per
    layer, in place of the attribute-path lookup of attention modules."""
    attention_layers: list[Any] = []
    moe_layers: list[Any] = []
    moe_fusions: list[Any] = []
    dsa_indexers: list[Any] = []
    mha_companion_layers: list[Any] = []

    # Loop models (Nanbeige / IQuestLoopCoder) store one RadixAttention per loop
    # in a ModuleList. Prefill CUDA graph indexes by layer_id, so expand and
    # reorder to a dense [0..N) list.
    has_loop_attn = False

    layers = layer_model.layers
    if isinstance(layers, nn.ModuleDict):
        layers = layers.values()
    model_attention_layers = None
    if hasattr(layer_model, "get_attention_layers"):
        model_attention_layers = list(layer_model.get_attention_layers())
        if len(model_attention_layers) != len(layers):
            raise ValueError(
                f"get_attention_layers() returned {len(model_attention_layers)} "
                f"entries for {len(layers)} layers"
            )
    for i, layer in enumerate(layers):
        attn_layer = None
        mha_companion_layer = None
        if model_attention_layers is not None:
            attn_layer = model_attention_layers[i]
        elif hasattr(layer, "self_attn"):
            if hasattr(layer.self_attn, "attn"):
                attn_layer = layer.self_attn.attn
            elif hasattr(layer.self_attn, "attn_mqa"):
                # For DeepSeek model
                attn_layer = layer.self_attn.attn_mqa
                if hasattr(layer.self_attn, "attn_mha"):
                    mha_companion_layer = layer.self_attn.attn_mha
        # For hybrid model
        elif hasattr(layer, "attn"):
            inner = layer.attn
            # Inkling wraps RadixAttention inside a InklingAttention module
            # (layer.attn.attn); descend to the inner RadixAttention that BCG
            # needs. Other hybrid models put RadixAttention at layer.attn.
            attn_layer = inner.attn if hasattr(inner, "attn") else inner
        elif hasattr(layer, "linear_attn"):
            if hasattr(layer.linear_attn, "attn"):
                attn_layer = layer.linear_attn.attn
            else:
                attn_layer = layer.linear_attn
        # For InternVL model
        elif hasattr(layer, "attention"):
            if hasattr(layer.attention, "attn"):
                attn_layer = layer.attention.attn
        # For NemotronH and similar hybrid models using 'mixer' attribute
        elif hasattr(layer, "mixer"):
            if hasattr(layer.mixer, "attn"):
                attn_layer = layer.mixer.attn
            elif hasattr(layer, "_forward_mamba"):
                # Mamba layer with split op support - store the layer itself
                attn_layer = layer

        if isinstance(attn_layer, nn.ModuleList):
            attention_layers.extend(attn_layer)
            mha_companion_layers.extend([mha_companion_layer] * len(attn_layer))
            has_loop_attn = True
        else:
            # Keep these lists aligned with global layer ids. Pipeline-parallel
            # models retain placeholders outside the local stage, while real
            # attention modules use their global layer_id during graph replay.
            attention_layers.append(attn_layer)
            mha_companion_layers.append(mha_companion_layer)

        moe_block = None
        moe_fusion = None
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "experts"):
            moe_block = layer.mlp.experts
            moe_fusion = layer.mlp
        if hasattr(layer, "block_sparse_moe") and hasattr(
            layer.block_sparse_moe, "experts"
        ):
            moe_block = layer.block_sparse_moe.experts
            moe_fusion = layer.block_sparse_moe
        if hasattr(layer, "moe") and hasattr(layer.moe, "experts"):
            moe_block = layer.moe.experts
            moe_fusion = layer.moe
        # For NemotronH MoE layers using 'mixer' attribute
        if hasattr(layer, "mixer") and hasattr(layer.mixer, "experts"):
            moe_block = layer.mixer.experts
            moe_fusion = layer.mixer
        moe_layers.append(moe_block)
        moe_fusions.append(moe_fusion)
        # NSA indexers (None for layers without NSA)
        dsa_indexer = None
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "indexer"):
            dsa_indexer = layer.self_attn.indexer
        dsa_indexers.append(dsa_indexer)

    # Reorder so attention_layers[i] matches RadixAttention.layer_id.
    if has_loop_attn:
        attention_layers.sort(key=lambda x: x.layer_id)

    return AttentionAndMoeLayers(
        attention_layers,
        moe_layers,
        moe_fusions,
        dsa_indexers,
        mha_companion_layers,
    )


class _PPLayerRange(msgspec.Struct, frozen=True, kw_only=True):
    start_layer: int
    end_layer: int


class ModelLayerInfo(msgspec.Struct, frozen=True, kw_only=True):
    start_layer: int
    end_layer: int
    num_effective_layers: int
    # Global ids of the layers this runner owns; None when the model has no split.
    swa_attention_layer_ids: Optional[list[int]] = None
    full_attention_layer_ids: Optional[list[int]] = None
    # Those of full_attention_layer_ids another stage runs; this one holds a copy.
    borrowed_layer_ids: tuple[int, ...] = ()
    # Owns the single block at layer_id == draft_model_idx, not a [start, end) slice.
    draft_owns_its_depth: bool = False


def resolve_layer_indices(
    *,
    model: Any,
    model_config: ModelConfig,
    is_draft_worker: bool,
    draft_model_idx: Optional[int] = None,
) -> ModelLayerInfo:
    # For MTP models like DeepSeek-V3 or GLM-4.5, the MTP layer(s) are used separately as draft
    # models for speculative decoding. In those cases, `num_nextn_predict_layers` is used to
    # determine the number of layers.
    model_num_layers = _compute_model_num_layers(
        model=model, model_config=model_config, is_draft_worker=is_draft_worker
    )
    pp_range = _resolve_pp_layer_range(model=model, model_num_layers=model_num_layers)
    num_effective_layers = pp_range.end_layer - pp_range.start_layer

    # For LoopCoder models, each loop has its own layer_id, so we need to multiply by loop_num
    loop_num = _get_loop_num(model_config.hf_config)
    if loop_num > 1:
        num_effective_layers = num_effective_layers * loop_num

    draft_owns_its_depth = (
        is_draft_worker
        and draft_model_idx is not None
        and getattr(model, "mtp_layer_id_is_depth", False)
    )
    owned_layers = (
        range(draft_model_idx, draft_model_idx + 1)
        if draft_owns_its_depth
        else range(pp_range.start_layer, pp_range.end_layer)
    )
    borrowed_layer_ids = _resolve_borrowed_layer_ids(
        model_config=model_config, owned_layers=owned_layers
    )
    swa_attention_layer_ids, full_attention_layer_ids = (
        _resolve_local_hybrid_swa_layer_ids(
            model_config=model_config,
            owned_layers=owned_layers,
            borrowed_layer_ids=borrowed_layer_ids,
        )
    )

    return ModelLayerInfo(
        start_layer=pp_range.start_layer,
        end_layer=pp_range.end_layer,
        num_effective_layers=num_effective_layers,
        swa_attention_layer_ids=swa_attention_layer_ids,
        full_attention_layer_ids=full_attention_layer_ids,
        borrowed_layer_ids=borrowed_layer_ids,
        draft_owns_its_depth=draft_owns_its_depth,
    )


def check_layer_types_hybrid_swa_split(*, model: nn.Module, model_config: ModelConfig):
    """Fail if `layer_types` put a layer in the KV pool its attention does not use.

    Only a split taken from `layer_types` alone is checked: the model code decides
    each layer's window, and it may not read `layer_types`.
    """
    from sglang.srt.layers.radix_attention import RadixAttention

    swa_layer_ids = set(model_config.swa_attention_layer_ids)
    misplaced = sorted(
        module.layer_id
        for module in model.modules()
        if isinstance(module, RadixAttention)
        and (module.layer_id in swa_layer_ids) != (module.sliding_window_size > 0)
    )
    if misplaced:
        raise ValueError(
            f"{model_config.hf_config.architectures[0]}: layer_types puts layers "
            f"{misplaced} in the wrong KV pool for the attention the model builds. "
            "Pass --disable-hybrid-swa-memory to serve it from a single KV pool."
        )


def _resolve_borrowed_layer_ids(
    *, model_config: ModelConfig, owned_layers: range
) -> tuple[int, ...]:
    """The layers an earlier pipeline stage runs whose KV this stage also reads."""
    if model_config.swa_attention_layer_ids is None:
        return ()
    sources = {
        source
        for layer_id, source in model_config.prefix_kv_source_layer_ids.items()
        if layer_id in owned_layers and source not in owned_layers
    }
    return tuple(sorted(sources))


def _resolve_local_hybrid_swa_layer_ids(
    *,
    model_config: ModelConfig,
    owned_layers: range,
    borrowed_layer_ids: tuple[int, ...],
) -> tuple[Optional[list[int]], Optional[list[int]]]:
    if model_config.swa_attention_layer_ids is None:
        return None, None
    return (
        [i for i in model_config.swa_attention_layer_ids if i in owned_layers],
        [
            i
            for i in model_config.full_attention_layer_ids
            if i in owned_layers or i in borrowed_layer_ids
        ],
    )


def _compute_model_num_layers(
    *,
    model: Any,
    model_config: ModelConfig,
    is_draft_worker: bool,
) -> int:
    # Some EAGLE3 drafts (e.g. nvidia/Kimi-K2.5-Thinking-Eagle3) carry the full DeepSeek-V3
    # config schema and explicitly set `num_nextn_predict_layers: 0`. Treat that the same as
    # the field being absent — otherwise the draft worker takes the MTP branch below with
    # model_num_layers=0, sizing the draft KV pool to zero and producing an IndexError on
    # the first forward (`set_mla_kv_buffer` -> `self.kv_buffer[layer_id - self.start_layer]`).
    _nnpl = model_config.num_nextn_predict_layers
    model_has_mtp_layers = _nnpl is not None and _nnpl > 0
    model_num_layers = (
        getattr(model, "num_stages", model_config.num_nextn_predict_layers)
        if is_draft_worker and model_has_mtp_layers
        else max(
            model_config.num_hidden_layers,
            model_config.num_attention_layers,
        )
    )
    if model_config.hf_config.architectures[0] in (
        "MiMoV2MTP",
        "Step3p5MTP",
        "Step5MTP",
        "InklingForConditionalGenerationMTP",
    ):
        return 1
    return model_num_layers


def _resolve_pp_layer_range(*, model: Any, model_num_layers: int) -> _PPLayerRange:
    return _PPLayerRange(
        start_layer=getattr(model, "start_layer", 0),
        end_layer=getattr(model, "end_layer", model_num_layers),
    )
