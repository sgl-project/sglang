"""HY4 DFly draft: block-parallel draft layers bundled in the target checkpoint.

One forward runs ``N + 1`` queries per request (the bonus token, then mask
tokens). Draft layer ``i`` keeps its KV in target layer ``target_kv_layers[i]``
and attends over externally built sparse indices; the drafts then come from a
sequential hidden-correction chain over the target LM head.
"""

import copy
from collections.abc import Mapping
from typing import Iterable, Optional, Set, Tuple

import torch
from torch import nn

from sglang.srt.configs.hy_v4 import HYV4VLConfig
from sglang.srt.configs.hy_v4_dfly import (
    DFLY_CHECKPOINT_PREFIX,
    HYV4DFlySpec,
    build_hyv4_dfly_draft_config,
    check_hyv4_dfly_quant_config,
    flatten_dfly_config_groups,
    resolve_hyv4_dfly_spec,
)
from sglang.srt.configs.model_config import dsa_layer_skips_topk
from sglang.srt.layers.activation import SiluAndMul
from sglang.srt.layers.layer_boundary import (
    append_stages,
    declare_attn,
    declare_ffn,
    get_attn_tp_context,
    layer_stack,
)
from sglang.srt.layers.layer_boundary.output import OutputTransform
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    MergedColumnParallelLinear,
    ReplicatedLinear,
    RowParallelLinear,
)
from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
    CompressedTensorsLinearMethod,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsW8A8Fp8,
    CompressedTensorsW8A16Fp8,
    CompressedTensorsWNA16,
)
from sglang.srt.layers.quantization.compressed_tensors.utils import (
    check_equal_or_regex_match,
    should_ignore_layer,
)
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    get_embedding_tp_kwargs,
)
from sglang.srt.models.deepseek_common.deepseek_weight_loader import (
    DeepseekV2WeightLoaderMixin,
)
from sglang.srt.models.deepseek_v2 import DeepseekV2MLP, MoEGate
from sglang.srt.models.hunyuan_v4 import (
    HYV4_PACKED_MODULES_MAPPING,
    HYV4Attention,
    hyv4_mrope_rows_are_equal,
)
from sglang.srt.models.hunyuan_v4_vl import HYV4VLForConditionalGeneration
from sglang.srt.runtime_context import get_parallel, get_spec
from sglang.srt.speculative.sharded_verify import VocabShard, sharded_target_tokens
from sglang.srt.utils import BumpAllocator

_FUSED_CHECKPOINT_NAMES = {
    ".fused_qkv_a_proj_with_mqa.": (".q_a_proj.", ".kv_a_proj_with_mqa."),
    ".gate_up_proj.": (".gate_proj.", ".up_proj."),
}
# Attention KV-cache scales come from the quant config, not the checkpoint.
_RUNTIME_ONLY_PARAM_SUFFIXES = (".k_scale", ".v_scale")


def _dfly_checkpoint_layer_name(name: str) -> str:
    # model.layers.<i>.X -> model.dfly_layers.<i>.X; model.<module>.X likewise;
    # lm_head -> model.dfly_layers.lm_head.
    head, found, rest = name.partition("model.")
    if found:
        return f"{head}{DFLY_CHECKPOINT_PREFIX}{rest.removeprefix('layers.')}"
    if name == "lm_head" or name.endswith(".lm_head"):
        root = name.removesuffix("lm_head")
        return f"{root}{DFLY_CHECKPOINT_PREFIX}lm_head"
    return name


def _dfly_quant_config(
    quant_config, quantization_config: Optional[dict], *, for_flash: bool = False
):
    if not for_flash:
        check_hyv4_dfly_quant_config(quantization_config)
    if quant_config is None:
        return None
    if not isinstance(quant_config, CompressedTensorsConfig):
        if for_flash:
            return quant_config
        raise ValueError(
            "HYV4 DFly drafts follow a BF16 or compressed-tensors checkpoint; "
            f"got quantization {quant_config.get_name()!r}"
        )
    raw = copy.deepcopy(quant_config.config or quantization_config)
    if isinstance(raw, dict) and isinstance(raw.get("config_groups"), Mapping):
        raw["config_groups"] = flatten_dfly_config_groups(raw["config_groups"])
        packed_mapping = copy.deepcopy(quant_config.packed_modules_mapping)
        rebuilt = CompressedTensorsConfig.from_config(
            {**raw, "packed_modules_mapping": packed_mapping}
        )
    else:
        rebuilt = copy.deepcopy(quant_config)
    rebuilt.ignore_unmatched_layers = for_flash
    if not for_flash:
        rebuilt.checkpoint_layer_name = _dfly_checkpoint_layer_name
    return rebuilt


def _is_supported_draft_scheme(scheme: object) -> bool:
    if isinstance(
        scheme,
        (CompressedTensorsW8A8Fp8, CompressedTensorsW8A16Fp8, CompressedTensorsWNA16),
    ):
        return True
    return type(scheme).__name__ in (
        "CompressedTensorsW4AFP8",
        "CompressedTensorsW4A8Fp8",
        "CompressedTensorsW4A8Int8",
    )


def _check_draft_linear_schemes(model: nn.Module) -> None:
    for name, module in model.named_modules():
        if (
            isinstance(module, LinearBase)
            and isinstance(module.quant_method, CompressedTensorsLinearMethod)
            and not _is_supported_draft_scheme(module.scheme)
        ):
            raise ValueError(
                f"HYV4 DFly draft linear {name} must be BF16, block FP8 or W4A8; the "
                f"checkpoint quantizes it as {type(module.scheme).__name__}"
            )


def check_hyv4_dfly_mxfp4_placement(
    quantization_config: dict, *, hf_config, spec: HYV4DFlySpec
) -> None:
    """Weight-only MXFP4 may quantize only the target's routed experts; every
    other target and draft projection must resolve to BF16 or block FP8."""
    is_vl = isinstance(hf_config, HYV4VLConfig)
    text_config = hf_config.text_config if is_vl else hf_config
    selected = _mxfp4_projections(
        quantization_config,
        _hyv4_target_projections(
            text_config, prefix="language_model." if is_vl else ""
        ),
        mapper=HYV4VLForConditionalGeneration.hf_to_sglang_mapper if is_vl else None,
    ) + _mxfp4_projections(
        quantization_config,
        [
            (_dfly_checkpoint_layer_name(name), module_cls)
            for name, module_cls in _dfly_draft_projections(spec)
        ],
        mapper=None,
    )
    if selected:
        more = f" and {len(selected) - 4} more" if len(selected) > 4 else ""
        raise ValueError(
            "HYV4 DFly admits weight-only MXFP4 only on the target's routed "
            f"experts; the checkpoint also selects it for {', '.join(selected[:4])}"
            f"{more}"
        )


def _mxfp4_projections(quantization_config, projections, *, mapper) -> list[str]:
    checkpoint_config = _compressed_tensors_config(quantization_config, mapper=None)
    loader_config = (
        checkpoint_config
        if mapper is None
        else _compressed_tensors_config(quantization_config, mapper=mapper)
    )
    selected = []
    for name, module_cls in _with_checkpoint_shards(projections):
        # The loader matches its own names against the mapped config; it never
        # quantizes a MoEGate, so only the checkpoint decides the router.
        loader_selects = module_cls is not MoEGate and _is_mxfp4(
            _loader_scheme(loader_config, name, module_cls)
        )
        checkpoint_names = (
            [name] if mapper is None else _checkpoint_names(name, mapper=mapper)
        )
        if loader_selects or _checkpoint_selects_mxfp4(
            checkpoint_config, checkpoint_names
        ):
            selected.append(name)
    return selected


def _checkpoint_selects_mxfp4(quant_config, names) -> bool:
    # The checkpoint stores the module under one of `names`. A target or ignore
    # entry naming any of them is taken to name the stored one, so only named
    # selections count; module-type targets decide a module the config never names.
    named = [
        quant_config.get_scheme_dict(object.__new__(nn.Module), name) for name in names
    ]
    if any(scheme is not None for scheme in named) or any(
        should_ignore_layer(
            name,
            ignore=quant_config.ignore,
            fused_mapping=quant_config.packed_modules_mapping,
        )
        for name in names
    ):
        return any(_is_mxfp4(scheme) for scheme in named)
    # Every checkpoint projection, the router and head included, is a Linear.
    linear = object.__new__(nn.Linear)
    return any(_is_mxfp4(quant_config.get_scheme_dict(linear, name)) for name in names)


def _compressed_tensors_config(quantization_config, *, mapper):
    # Built as the model loader builds the target's or the draft's config.
    raw = copy.deepcopy(quantization_config)
    if isinstance(raw.get("config_groups"), Mapping):
        raw["config_groups"] = flatten_dfly_config_groups(raw["config_groups"])
    quant_config = CompressedTensorsConfig.from_config(
        {**raw, "packed_modules_mapping": HYV4_PACKED_MODULES_MAPPING}
    )
    if mapper is not None:
        quant_config.apply_weight_name_mapper(mapper)
    # Unmatched modules select no scheme here; construction decides whether
    # that is an error.
    quant_config.ignore_unmatched_layers = True
    return quant_config


def _checkpoint_names(name, *, mapper) -> list[str]:
    # The mapper rewrites at most one substring, then one prefix, then one
    # suffix, so undoing any one of each in reverse order and keeping the exact
    # round trips yields every checkpoint name it maps onto `name`.
    weight = f"{name}.weight"
    names = {weight}
    names |= {
        candidate[: len(candidate) - len(new)] + orig
        for candidate in names
        for orig, new in mapper.orig_to_new_suffix.items()
        if new is not None and candidate.endswith(new)
    }
    names |= {
        orig + candidate[len(new) :]
        for candidate in names
        for orig, new in mapper.orig_to_new_prefix.items()
        if new is not None and candidate.startswith(new)
    }
    names |= {
        candidate[:start] + orig + candidate[start + len(new) :]
        for candidate in names
        for orig, new in mapper.orig_to_new_substr.items()
        if new is not None
        for start in range(len(candidate) + 1)
        if candidate.startswith(new, start)
    }
    checkpoint_names = sorted(
        candidate.removesuffix(".weight")
        for candidate in names
        if candidate.endswith(".weight") and mapper.apply_list([candidate]) == [weight]
    )
    if not checkpoint_names:
        raise RuntimeError(f"No checkpoint name maps onto {name}")
    return checkpoint_names


def _with_checkpoint_shards(projections):
    # A fused module is checked as itself and as each checkpoint projection it loads.
    for name, module_cls in projections:
        yield name, module_cls
        head, _, proj = name.rpartition(".")
        for shard in HYV4_PACKED_MODULES_MAPPING.get(proj, ()):
            yield f"{head}.{shard}", module_cls


def _loader_scheme(quant_config, name, module_cls) -> Optional[dict]:
    if module_cls is ParallelLMHead:
        # Heads match by name only, as in get_lm_head_scheme.
        target = next(
            (
                target
                for target in quant_config.target_scheme_map
                if check_equal_or_regex_match(layer_name=name, targets=[target])
            ),
            None,
        )
        if target is None:
            return None
        return quant_config.get_scheme_dict(
            object.__new__(module_cls), name, matched_target=target
        )
    # compressed-tensors matches module-type targets such as "Linear" on the class name.
    return quant_config.get_scheme_dict(object.__new__(module_cls), name)


def _is_mxfp4(scheme: Optional[dict]) -> bool:
    if scheme is None or scheme["weights"] is None:
        return False
    weights = scheme["weights"]
    wtype = getattr(weights.type, "value", weights.type)
    return weights.num_bits != 8 and wtype == "float"


def _hyv4_target_projections(text_config, *, prefix):
    projections = []
    for layer_id in range(text_config.num_hidden_layers):
        layer = f"{prefix}model.layers.{layer_id}"
        projections += _attention_projections(f"{layer}.self_attn")
        if not dsa_layer_skips_topk(text_config, layer_id):
            projections += [
                (f"{layer}.self_attn.indexer.{name}", ReplicatedLinear)
                for name in ("wq_b", "wk", "weights_proj")
            ]
        projections += [
            (f"{layer}.{hc}.hc_pre.hc_fn", ReplicatedLinear)
            for hc in ("hc_attn_layer", "hc_mlp_layer")
        ]
        if text_config.mlp_layer_types[layer_id] == "dense":
            projections += _mlp_projections(f"{layer}.mlp")
            continue
        # Routed experts are the admitted MXFP4 placement and stay unlisted.
        projections.append((f"{layer}.mlp.gate", MoEGate))
        if text_config.n_shared_experts:
            projections += _mlp_projections(f"{layer}.mlp.shared_experts")
    return projections + [
        (f"{prefix}model.hc_head.hc_head_fn", ReplicatedLinear),
        (f"{prefix}lm_head", ParallelLMHead),
    ]


def _dfly_draft_projections(spec: HYV4DFlySpec):
    projections = []
    for layer_id in range(spec.num_hidden_layers):
        layer = f"model.layers.{layer_id}"
        projections += _attention_projections(f"{layer}.self_attn")
        projections += _mlp_projections(f"{layer}.mlp")
    projections.append(("model.mtp_fusion.eh_proj", ReplicatedLinear))
    if spec.enable_hidden_correction:
        projections += _mlp_projections("model.hidden_correction")
    if spec.enable_logit_correction:
        projections += _mlp_projections("model.logit_correction")
        projections.append(("model.logit_correction.out_proj", ColumnParallelLinear))
    if spec.has_own_lm_head:
        projections.append(("lm_head", ColumnParallelLinear))
    return projections


def _attention_projections(attn):
    return [
        (f"{attn}.fused_qkv_a_proj_with_mqa", ReplicatedLinear),
        (f"{attn}.q_b_proj", ColumnParallelLinear),
        (f"{attn}.kv_b_proj", ColumnParallelLinear),
        (f"{attn}.o_proj", RowParallelLinear),
        (f"{attn}.linear_gate", ColumnParallelLinear),
    ]


def _mlp_projections(mlp):
    return [
        (f"{mlp}.gate_up_proj", MergedColumnParallelLinear),
        (f"{mlp}.down_proj", RowParallelLinear),
    ]


class DFlyDecoderLayer(nn.Module):
    def _init_norms(self, config):
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def _attend(
        self, positions, hidden_states, forward_batch, zero_allocator, **kwargs
    ):
        try:
            return self.self_attn(
                positions, hidden_states, forward_batch, zero_allocator, **kwargs
            )
        finally:
            get_attn_tp_context().clear_attn_inputs()


class HYV4DFlyDecoderLayer(DFlyDecoderLayer):
    def __init__(
        self, config, layer_id, quant_config=None, prefix="", *, use_mrope=False
    ):
        super().__init__()
        self.self_attn = HYV4Attention(
            config,
            layer_id,
            quant_config,
            f"{prefix}.self_attn",
            use_mrope=use_mrope,
            attn_post_proj_norm=config.attn_post_proj_norm is not False,
        )
        if self.self_attn.indexer is not None or not self.self_attn.skip_topk:
            raise ValueError("HYV4 DFly draft attention must take external top-k")
        # Mirrors the reference draft, which keeps the gate on the unfused path.
        self.self_attn._gate_backend = self.self_attn._gate_fallback_backend
        self._init_norms(config)
        self.mlp = DeepseekV2MLP(
            config.hidden_size,
            config.intermediate_size,
            config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
            reduce_results=False,
            allow_fused_down=False,
        )
        self.init_boundaries(config.attn_post_proj_norm is True)

    def init_boundaries(self, post_proj_norm: bool):
        self.attn_boundary, self.ffn_boundary = append_stages(
            (
                declare_attn(
                    output_transform=(
                        OutputTransform(self.self_attn.post_proj_norm)
                        if post_proj_norm
                        else None
                    )
                ),
                self.input_layernorm,
                {"qkv_latent_func": self.self_attn.prepare_qkv_latent},
            ),
            (declare_ffn(sparse=False), self.post_attention_layernorm),
        )

    def bind_target_kv_layer(self, target_layer_id: int) -> None:
        # The draft writes and reads its KV in the target layer's pool slots.
        attn = self.self_attn
        if (
            attn.attn_mqa_for_dsa_token_shard is not None
            or getattr(attn, "attn_mqa_for_dcp_decode", None) is not None
        ):
            raise ValueError(
                "HYV4 DFly draft attention does not support DSA token sharding or DCP"
            )
        attn.attn_mqa.layer_id = target_layer_id
        attn.attn_mha.layer_id = target_layer_id

    def forward(self, positions, hidden_states, forward_batch, zero_allocator, topk):
        hidden_states = self.attn_boundary.prepare(hidden_states, forward_batch)
        hidden_states = self._attend(
            positions,
            hidden_states,
            forward_batch,
            zero_allocator,
            prev_topk_indices=topk,
        )
        if isinstance(hidden_states, tuple):
            hidden_states = hidden_states[0]
        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)
        hidden_states = self.mlp(hidden_states)
        return self.ffn_boundary.finish(hidden_states, forward_batch)


class HYV4DFlyFusion(nn.Module):
    """Fuses the anchor embedding with the target's final hidden into slot 0
    (or slots 0..2 when ``mtp_fusion == 'fuse012'``)."""

    def __init__(
        self, config, quant_config=None, prefix="", *, mode: Optional[str] = None
    ):
        super().__init__()
        hidden_size = config.hidden_size
        self.mode = mode or getattr(config, "mtp_fusion", "slot0")
        self.enorm = RMSNorm(hidden_size, config.rms_norm_eps)
        self.hnorm = RMSNorm(hidden_size, config.rms_norm_eps)
        self.eh_proj = ReplicatedLinear(
            2 * hidden_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.eh_proj",
        )
        self.gate = nn.Parameter(torch.empty(hidden_size), requires_grad=False)
        self.gate1: Optional[nn.Parameter] = (
            nn.Parameter(torch.empty(hidden_size), requires_grad=False)
            if self.mode == "fuse012"
            else None
        )
        self.gate2: Optional[nn.Parameter] = (
            nn.Parameter(torch.empty(hidden_size), requires_grad=False)
            if self.mode == "fuse012"
            else None
        )

    def forward(
        self, blocks: torch.Tensor, target_hidden: torch.Tensor
    ) -> torch.Tensor:
        if blocks.ndim == 2:
            if self.mode == "fuse012":
                raise ValueError(
                    "DFly fuse012 requires 3D block embeddings [bs, width, hidden]"
                )
            fused, _ = self.eh_proj(
                torch.cat((self.enorm(blocks), self.hnorm(target_hidden)), dim=-1)
            )
            return blocks + self.gate * fused
        anchors = blocks[:, 0]
        fused, _ = self.eh_proj(
            torch.cat((self.enorm(anchors), self.hnorm(target_hidden)), dim=-1)
        )
        blocks = blocks.clone() if not blocks.is_contiguous() else blocks
        blocks[:, 0] = anchors + self.gate * fused
        if self.gate1 is not None and blocks.shape[1] > 1:
            blocks[:, 1] = blocks[:, 1] + self.gate1 * fused
        if self.gate2 is not None and blocks.shape[1] > 2:
            blocks[:, 2] = blocks[:, 2] + self.gate2 * fused
        return blocks


class HYV4DFlyHiddenCorrection(nn.Module):
    """Corrects a draft hidden state with the embedding of the previous draft."""

    def __init__(self, config, intermediate_size, quant_config=None, prefix=""):
        super().__init__()
        hidden_size = config.hidden_size
        self.hidden_norm = RMSNorm(hidden_size, config.rms_norm_eps)
        self.embed_norm = RMSNorm(hidden_size, config.rms_norm_eps)
        self.gate_up_proj = MergedColumnParallelLinear(
            2 * hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.act = SiluAndMul()
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            reduce_results=True,
            prefix=f"{prefix}.down_proj",
        )

    def forward(self, hidden, previous_embeds):
        combined = torch.cat(
            (
                self.hidden_norm(hidden),
                self.embed_norm(previous_embeds.to(hidden.dtype)),
            ),
            dim=-1,
        )
        gate_up, _ = self.gate_up_proj(combined)
        delta, _ = self.down_proj(self.act(gate_up))
        return hidden + delta


class HYV4DFlyLogitCorrection(nn.Module):
    """Low-rank logit correction:
    ``logits + out_proj(slot_scale[s] * down_proj(swiglu(norm(h) :: norm(E(prev)))))``.
    """

    def __init__(
        self,
        config,
        *,
        rank: int,
        intermediate_size: int,
        num_slots: Optional[int],
        quant_config=None,
        prefix="",
    ):
        super().__init__()
        hidden_size = config.hidden_size
        self.rank = rank
        self.hidden_norm = RMSNorm(hidden_size, config.rms_norm_eps)
        self.embed_norm = RMSNorm(hidden_size, config.rms_norm_eps)
        self.gate_up_proj = MergedColumnParallelLinear(
            2 * hidden_size,
            [intermediate_size, intermediate_size],
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.act = SiluAndMul()
        self.down_proj = RowParallelLinear(
            intermediate_size,
            rank,
            bias=False,
            quant_config=quant_config,
            reduce_results=True,
            prefix=f"{prefix}.down_proj",
        )
        self.out_proj = ColumnParallelLinear(
            rank,
            config.vocab_size,
            bias=False,
            gather_output=False,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )
        self.slot_scale: Optional[nn.Parameter] = (
            nn.Parameter(torch.ones(num_slots), requires_grad=False)
            if num_slots is not None
            else None
        )

    def project_low(
        self,
        hidden: torch.Tensor,
        previous_embed: torch.Tensor,
        slot: Optional[int] = None,
    ) -> torch.Tensor:
        combined = torch.cat(
            (
                self.hidden_norm(hidden),
                self.embed_norm(previous_embed.to(hidden.dtype)),
            ),
            dim=-1,
        )
        gate_up, _ = self.gate_up_proj(combined)
        low, _ = self.down_proj(self.act(gate_up))
        if self.slot_scale is not None:
            if slot is None:
                raise ValueError("LogitCorrection with slot_scale requires slot")
            low = low * self.slot_scale[slot].to(low.dtype)
        return low

    def forward(
        self,
        logits: torch.Tensor,
        hidden: torch.Tensor,
        previous_embed: torch.Tensor,
        slot: Optional[int] = None,
        *,
        gather_delta: bool = False,
        inplace: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        low = self.project_low(hidden, previous_embed, slot=slot)
        delta, _ = self.out_proj(low)
        if (
            gather_delta
            and self.out_proj.tp_group is not None
            and self.out_proj.tp_group.world_size > 1
        ):
            delta = self.out_proj.tp_group.all_gather(delta, dim=-1)
        delta = delta.to(logits.dtype)
        corrected = (
            logits.add_(delta) if inplace and logits.is_contiguous() else logits + delta
        )
        return corrected, low


class HYV4DFlyConfidenceHead(nn.Module):
    """Per-position acceptance predictor: one logit per draft slot."""

    def __init__(self, input_size: int):
        super().__init__()
        self.proj = nn.Linear(input_size, 1)

    def forward(
        self, hidden: torch.Tensor, lc_low: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if lc_low is not None:
            hidden = torch.cat((hidden, lc_low.to(hidden.dtype)), dim=-1)
        return self.proj(hidden.to(self.proj.weight.dtype)).squeeze(-1).float()


def _lm_head_shard_range(lm_head: nn.Module) -> tuple[int, int]:
    if isinstance(lm_head, ColumnParallelLinear):
        part = lm_head.output_size_per_partition
        return get_parallel().tp_rank * part, part
    shard = lm_head.shard_indices
    return shard.org_vocab_start_index, shard.num_org_elements


def _use_fp32_draft_lm_head(spec: HYV4DFlySpec) -> bool:
    if spec.enable_lm_head_fp32 is not None:
        return spec.enable_lm_head_fp32
    return not spec.has_own_lm_head


class DFlyDraftModel(nn.Module):
    """Both drafts fuse the anchor, decode the block, then correct each
    slot using the embedding of the preceding proposal."""

    hidden_correction: Optional[HYV4DFlyHiddenCorrection]
    logit_correction: Optional[HYV4DFlyLogitCorrection]
    confidence_head: Optional[HYV4DFlyConfidenceHead]
    confidence_head_with_lc: bool = False

    def _embed_block(self, input_ids, target_hidden, width):
        hidden = self.embed_tokens(input_ids.reshape(-1))
        blocks = hidden.view(-1, width, hidden.shape[-1])
        blocks = self.mtp_fusion(blocks, target_hidden)
        hidden = blocks.reshape(-1, hidden.shape[-1])
        return hidden, BumpAllocator(
            buffer_size=2 * len(self.layers), dtype=torch.float32, device=hidden.device
        )

    def compute_confidence(
        self, slot_hidden: torch.Tensor, lc_low: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if self.confidence_head is None:
            raise RuntimeError("DFly confidence_head is disabled")
        if self.confidence_head_with_lc:
            if lc_low is None:
                raise ValueError("confidence_head_with_lc=True requires lc_low")
        else:
            lc_low = None
        return torch.sigmoid(self.confidence_head(slot_hidden, lc_low))

    @staticmethod
    def _project_lm_head_shard(
        hidden_states: torch.Tensor, *, lm_head: nn.Module, spec: HYV4DFlySpec
    ) -> torch.Tensor:
        use_fp32 = _use_fp32_draft_lm_head(spec)
        if isinstance(lm_head, ColumnParallelLinear):
            if isinstance(lm_head.quant_method, CompressedTensorsLinearMethod) or (
                getattr(lm_head, "scheme", None) is not None
            ):
                logits, _ = lm_head(hidden_states)
                return logits.float() if use_fp32 else logits
            weight = lm_head.weight
        else:
            _, part = _lm_head_shard_range(lm_head)
            quant_method = getattr(lm_head, "quant_method", None)
            if should_apply_lm_head_quant_method(lm_head, quant_method):
                logits = quant_method.apply(lm_head, hidden_states)[:, :part]
                return logits.float() if use_fp32 else logits
            weight = lm_head.weight[:part]

        if use_fp32:
            if (
                hidden_states.is_cuda
                and hidden_states.dtype == weight.dtype == torch.bfloat16
            ):
                return torch.mm(hidden_states, weight.T, out_dtype=torch.float32)
            return hidden_states.float() @ weight.float().T
        return torch.matmul(hidden_states.to(weight.dtype), weight.T)

    @classmethod
    def _project_lm_head_full(
        cls,
        hidden_states: torch.Tensor,
        *,
        lm_head: nn.Module,
        spec: HYV4DFlySpec,
        vocab_size: int,
    ) -> torch.Tensor:
        tp_group = get_parallel().tp_group
        if isinstance(lm_head, ColumnParallelLinear) or tp_group.world_size == 1:
            local = cls._project_lm_head_shard(
                hidden_states, lm_head=lm_head, spec=spec
            )
            return (
                local
                if tp_group.world_size == 1
                else tp_group.all_gather(local, dim=-1)[:, :vocab_size]
            )
        # Padded ParallelLMHead gather when vocab_size is not 64-aligned.
        use_fp32 = _use_fp32_draft_lm_head(spec)
        quant_method = getattr(lm_head, "quant_method", None)
        if should_apply_lm_head_quant_method(lm_head, quant_method):
            padded = quant_method.apply(lm_head, hidden_states)
            if use_fp32:
                padded = padded.float()
        elif use_fp32:
            if (
                hidden_states.is_cuda
                and hidden_states.dtype == lm_head.weight.dtype == torch.bfloat16
            ):
                padded = torch.mm(
                    hidden_states, lm_head.weight.T, out_dtype=torch.float32
                )
            else:
                padded = hidden_states.float() @ lm_head.weight.float().T
        else:
            padded = torch.matmul(
                hidden_states.to(lm_head.weight.dtype), lm_head.weight.T
            )
        return tp_group.all_gather(padded, dim=-1)[:, :vocab_size]

    @staticmethod
    def _argmax_vocab_shard(
        local_logits: torch.Tensor, *, lm_head: nn.Module
    ) -> torch.Tensor:
        vocab_start, part = _lm_head_shard_range(lm_head)
        tp_group = get_parallel().tp_group
        if (
            tp_group.world_size > 1
            and local_logits.is_cuda
            and local_logits.ndim == 2
            and local_logits.shape[0] > 0
            and local_logits.stride(-1) == 1
            and local_logits.dtype in (torch.bfloat16, torch.float16, torch.float32)
        ):
            return sharded_target_tokens(
                local_logits,
                VocabShard(
                    start=vocab_start, valid=part, vocab_size=vocab_start + part
                ),
                tp_group,
            )
        local_max, local_arg = local_logits[:, :part].max(dim=-1)
        local_ids = local_arg + vocab_start
        if tp_group.world_size == 1:
            return local_ids
        maxes = tp_group.all_gather(local_max.contiguous()[None], dim=0)
        ids = tp_group.all_gather(local_ids.contiguous()[None], dim=0)
        # argmax keeps the lowest rank on ties, i.e. the lowest vocab id.
        return ids.gather(0, maxes.argmax(dim=0, keepdim=True))[0]

    def _propose_drafts(
        self,
        hidden: torch.Tensor,
        bonus_tokens: torch.Tensor,
        *,
        spec: HYV4DFlySpec,
        lm_head: nn.Module,
        vocab_size: int,
        confidence_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bs = hidden.shape[0]
        slot_offset = 0 if spec.sample_from_anchor else 1
        num_steps = spec.num_speculative_tokens
        previous = bonus_tokens.to(torch.int64)
        drafts = []

        if self.logit_correction is not None:
            step_hiddens = (
                hidden[:, slot_offset : slot_offset + num_steps]
                .transpose(0, 1)
                .contiguous()
            )
            tp_size = get_parallel().tp_size
            tp_rank = get_parallel().tp_rank
            vocab_start, part_vocab = _lm_head_shard_range(lm_head)
            lc_part = self.logit_correction.out_proj.output_size_per_partition
            local_vocab_aligned = tp_size == 1 or (
                vocab_start == tp_rank * lc_part and part_vocab == lc_part
            )
            if local_vocab_aligned:
                base_logits = self._project_lm_head_shard(
                    step_hiddens.reshape(num_steps * bs, -1),
                    lm_head=lm_head,
                    spec=spec,
                ).view(num_steps, bs, -1)
                for step in range(num_steps):
                    slot_hidden = step_hiddens[step]
                    corrected, lc_low = self.logit_correction(
                        base_logits[step],
                        slot_hidden,
                        self.embed_tokens(previous),
                        slot=step,
                        gather_delta=False,
                        inplace=True,
                    )
                    if confidence_out is not None and self.confidence_head is not None:
                        confidence_out[:bs, step] = self.compute_confidence(
                            slot_hidden, lc_low
                        )
                    previous = self._argmax_vocab_shard(corrected, lm_head=lm_head)
                    drafts.append(previous)
            else:
                base_logits = self._project_lm_head_full(
                    step_hiddens.reshape(num_steps * bs, -1),
                    lm_head=lm_head,
                    spec=spec,
                    vocab_size=vocab_size,
                ).view(num_steps, bs, -1)
                for step in range(num_steps):
                    slot_hidden = step_hiddens[step]
                    corrected, lc_low = self.logit_correction(
                        base_logits[step],
                        slot_hidden,
                        self.embed_tokens(previous),
                        slot=step,
                        gather_delta=True,
                        inplace=True,
                    )
                    if confidence_out is not None and self.confidence_head is not None:
                        confidence_out[:bs, step] = self.compute_confidence(
                            slot_hidden, lc_low
                        )
                    previous = corrected.argmax(dim=-1)
                    drafts.append(previous)
            return torch.stack(drafts, dim=1)

        for step in range(num_steps):
            slot_hidden = hidden[:, slot_offset + step]
            corrected = (
                self.hidden_correction(slot_hidden, self.embed_tokens(previous))
                if self.hidden_correction is not None
                else slot_hidden
            )
            if confidence_out is not None and self.confidence_head is not None:
                confidence_out[:bs, step] = self.compute_confidence(corrected, None)
            local_logits = self._project_lm_head_shard(
                corrected, lm_head=lm_head, spec=spec
            )
            previous = self._argmax_vocab_shard(local_logits, lm_head=lm_head)
            drafts.append(previous)
        return torch.stack(drafts, dim=1)


class HYV4DFlyModel(DFlyDraftModel):
    def __init__(
        self,
        config,
        spec: HYV4DFlySpec,
        quant_config=None,
        prefix="",
        *,
        use_mrope=False,
    ):
        super().__init__()
        self.query_width = spec.query_width
        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            prefix=f"{prefix}.embed_tokens",
            **get_embedding_tp_kwargs(),
        )
        with layer_stack():
            self.layers = nn.ModuleList(
                HYV4DFlyDecoderLayer(
                    config,
                    layer_id,
                    quant_config,
                    f"{prefix}.layers.{layer_id}",
                    use_mrope=use_mrope,
                )
                for layer_id in range(spec.num_hidden_layers)
            )
        for layer, target_layer_id in zip(self.layers, spec.target_kv_layers):
            layer.bind_target_kv_layer(target_layer_id)
        self.start_layer, self.end_layer = 0, spec.num_hidden_layers
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mtp_fusion = HYV4DFlyFusion(
            config, quant_config, f"{prefix}.mtp_fusion", mode=spec.mtp_fusion
        )
        self.hidden_correction = (
            HYV4DFlyHiddenCorrection(
                config,
                spec.hidden_correction_intermediate_size,
                quant_config,
                f"{prefix}.hidden_correction",
            )
            if spec.enable_hidden_correction
            else None
        )
        self.logit_correction = (
            HYV4DFlyLogitCorrection(
                config,
                rank=spec.logit_correction_rank,
                intermediate_size=spec.logit_correction_intermediate_size,
                num_slots=spec.logit_correction_num_slots,
                quant_config=quant_config,
                prefix=f"{prefix}.logit_correction",
            )
            if spec.enable_logit_correction
            else None
        )
        self.confidence_head_with_lc = (
            spec.enable_confidence_head and spec.confidence_head_with_lc
        )
        conf_in = config.hidden_size + (
            self.logit_correction.rank
            if self.confidence_head_with_lc and self.logit_correction is not None
            else 0
        )
        self.confidence_head = (
            HYV4DFlyConfidenceHead(conf_in) if spec.enable_confidence_head else None
        )

    def forward(self, input_ids, positions, forward_batch, target_hidden, topk_indices):
        hidden_states, zero_allocator = self._embed_block(
            input_ids, target_hidden, self.query_width
        )
        residual_batch.start(forward_batch)
        for layer, topk in zip(self.layers, topk_indices, strict=True):
            hidden_states = layer(
                positions, hidden_states, forward_batch, zero_allocator, topk
            )
        hidden_states = residual_batch.complete_output(hidden_states, forward_batch)
        return residual_batch.final_norm(hidden_states, forward_batch, self.norm)


class HYV4ForCausalLMDFly(nn.Module, DeepseekV2WeightLoaderMixin):
    packed_modules_mapping = HYV4_PACKED_MODULES_MAPPING
    is_hyv4_dfly_draft = True

    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        text_config = config.text_config if isinstance(config, HYV4VLConfig) else config
        self.spec = resolve_hyv4_dfly_spec(
            text_config,
            speculative_num_draft_tokens=get_spec().speculative_num_draft_tokens,
        )
        self.config = build_hyv4_dfly_draft_config(text_config, self.spec)
        self.quant_config = _dfly_quant_config(
            quant_config, getattr(config, "quantization_config", None)
        )
        self.num_fused_shared_experts = 0
        self.pp_group = get_parallel().pp_group
        self.is_mrope_enabled = "mrope_section" in text_config.rope_parameters and not (
            getattr(config, "language_model_only", False)
        )
        self.model = HYV4DFlyModel(
            self.config,
            self.spec,
            self.quant_config,
            add_prefix("model", prefix),
            use_mrope=self.is_mrope_enabled,
        )
        self.has_own_embed_tokens = False
        self.has_own_lm_head = self.spec.has_own_lm_head
        if self.has_own_lm_head:
            self.lm_head: nn.Module = ColumnParallelLinear(
                self.config.hidden_size,
                self.config.vocab_size,
                bias=False,
                gather_output=False,
                quant_config=self.quant_config,
                prefix=add_prefix("lm_head", prefix),
            )
        else:
            # The draft drafts through the target's BF16 head.
            self.lm_head = ParallelLMHead(
                self.config.vocab_size,
                self.config.hidden_size,
                prefix=add_prefix("lm_head", prefix),
            )
        _check_draft_linear_schemes(self)

    def _check_block_inputs(self, *, target_hidden, topk_indices) -> None:
        num_rows = target_hidden.shape[0] * self.spec.query_width
        expected = (num_rows, self.spec.draft_index_topk)
        shapes = [(tuple(t.shape), t.dtype) for t in topk_indices]
        if len(shapes) != self.spec.num_hidden_layers or any(
            shape != expected or dtype != torch.int32 for shape, dtype in shapes
        ):
            raise ValueError(
                f"HYV4 DFly needs {self.spec.num_hidden_layers} int32 sparse-index "
                f"tensors of shape {expected}, one per draft layer; got {shapes}"
            )

    @torch.no_grad()
    def forward_block(
        self, *, input_ids, positions, forward_batch, target_hidden, topk_indices
    ):
        """Hidden states ``[bs * query_width, hidden]`` of one draft block."""
        self._check_block_inputs(target_hidden=target_hidden, topk_indices=topk_indices)
        if input_ids.shape[0] != target_hidden.shape[0] * self.spec.query_width:
            raise ValueError(
                f"HYV4 DFly got {target_hidden.shape[0]} requests for "
                f"{input_ids.shape[0]} query rows"
            )
        if self.is_mrope_enabled and forward_batch.mrope_positions is not None:
            positions = forward_batch.mrope_positions
            if hyv4_mrope_rows_are_equal(forward_batch.forward_mode):
                positions = positions[0]
        return self.model(
            input_ids, positions, forward_batch, target_hidden, list(topk_indices)
        )

    @torch.no_grad()
    def propose(self, hidden_states, bonus_tokens, active, confidence_out=None):
        """Greedy ``[bs, N]`` drafts from one block's hidden states; -1 when inactive."""
        query_width = self.spec.query_width
        hidden_states = hidden_states.view(-1, query_width, hidden_states.shape[-1])
        drafts = self.model._propose_drafts(
            hidden_states,
            bonus_tokens,
            spec=self.spec,
            lm_head=self.lm_head,
            vocab_size=self.config.vocab_size,
            confidence_out=confidence_out,
        )
        return drafts.masked_fill_(~active[:, None], -1)

    def get_embed_and_head(self):
        return self.model.embed_tokens.weight, self.lm_head.weight

    def set_embed_and_head(self, embed, head):
        if not self.has_own_embed_tokens:
            del self.model.embed_tokens.weight
            self.model.embed_tokens.weight = embed
        if not self.has_own_lm_head:
            del self.lm_head.weight
            self.lm_head.weight = head

    def _is_unused_checkpoint_weight(self, local_name: str) -> bool:
        if self.model.confidence_head is None and local_name.startswith(
            "confidence_head."
        ):
            return True
        if not self.has_own_lm_head and local_name.startswith("lm_head."):
            return True
        return False

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]):
        expected = self._checkpoint_manifest()
        ffn_shapes = self._ffn_checkpoint_shapes()
        seen: Set[str] = set()

        def draft_weights():
            nonlocal expected
            for name, loaded_weight in weights:
                if not name.startswith(DFLY_CHECKPOINT_PREFIX):
                    continue
                local_name = name.removeprefix(DFLY_CHECKPOINT_PREFIX)
                if self._is_unused_checkpoint_weight(local_name):
                    continue
                if (
                    local_name == "confidence_head.proj.weight"
                    and self.model.confidence_head is not None
                    and not self.spec.confidence_head_with_lc_explicit
                    and self.model.logit_correction is not None
                    and tuple(loaded_weight.shape)
                    == (
                        1,
                        self.config.hidden_size + self.model.logit_correction.rank,
                    )
                    and self.model.confidence_head.proj.in_features
                    != loaded_weight.shape[1]
                ):
                    ref = self.model.confidence_head.proj.weight
                    self.model.confidence_head = HYV4DFlyConfidenceHead(
                        loaded_weight.shape[1]
                    ).to(device=ref.device, dtype=ref.dtype)
                    self.model.confidence_head_with_lc = True
                    expected = self._checkpoint_manifest()
                if (
                    local_name.endswith(".weight_shape")
                    and local_name not in expected
                    and local_name.replace(".weight_shape", ".weight_packed")
                    in expected
                ):
                    continue
                target_dtype = expected.get(local_name)
                if (
                    local_name.endswith((".weight_scale", ".weight_scale_inv"))
                    and target_dtype == torch.float32
                    and loaded_weight.dtype == torch.bfloat16
                ):
                    loaded_weight = loaded_weight.to(torch.float32)
                elif (
                    local_name.endswith((".weight_shape", ".weight_packed"))
                    and target_dtype in (torch.int32, torch.int64)
                    and loaded_weight.dtype in (torch.int32, torch.int64)
                ):
                    loaded_weight = loaded_weight.to(target_dtype)
                _check_checkpoint_weight(local_name, loaded_weight, expected, seen)
                if local_name.endswith(".self_attn.post_proj_norm.weight") and tuple(
                    loaded_weight.shape
                ) != (self.config.hidden_size,):
                    raise ValueError(
                        f"Invalid HYV4 DFly post-projection norm shape: {name}"
                    )
                shape = ffn_shapes.get(local_name)
                if shape is not None and tuple(loaded_weight.shape) != shape:
                    raise ValueError(
                        f"HYV4 DFly checkpoint weight {name} has shape "
                        f"{tuple(loaded_weight.shape)}, but the draft FFN is "
                        f"{shape}; dfly_intermediate_size must declare the "
                        "checkpoint's FFN width"
                    )
                seen.add(local_name)
                yield _sglang_param_name(local_name), loaded_weight
            missing = expected.keys() - seen - {"embed_tokens.weight"}
            norm_names = {
                f"{i}.self_attn.post_proj_norm.weight"
                for i in range(self.spec.num_hidden_layers)
            }
            loaded_norms = norm_names & seen
            if loaded_norms and loaded_norms != norm_names:
                raise ValueError(
                    "Inconsistent HYV4 DFly attention post-projection norms"
                )
            if not loaded_norms and self.config.attn_post_proj_norm is not True:
                missing -= norm_names
                for layer in self.model.layers:
                    layer.self_attn.post_proj_norm = None
            if missing:
                raise ValueError(
                    f"HYV4 DFly checkpoint is missing draft weights: {sorted(missing)}"
                )

        self.do_load_weights(draft_weights())
        enabled = self.model.layers[0].self_attn.post_proj_norm is not None
        if enabled and self.config.attn_post_proj_norm is None:
            # Resolve the optional norm before binding its post-sum transform.
            with layer_stack():
                for layer in self.model.layers:
                    layer.init_boundaries(True)
        self.config.attn_post_proj_norm = enabled
        self.has_own_embed_tokens = "embed_tokens.weight" in seen

    def _checkpoint_manifest(self) -> dict[str, torch.dtype]:
        """Checkpoint names under ``model.dfly_layers.`` and their stored dtypes."""
        manifest = {}
        named_params = list(self.model.named_parameters())
        if self.has_own_lm_head:
            named_params.extend(self.lm_head.named_parameters(prefix="lm_head"))
        for name, param in named_params:
            if name.endswith(_RUNTIME_ONLY_PARAM_SUFFIXES):
                continue
            dtype = (
                param.dtype
                if param.dtype in (torch.float8_e4m3fn, torch.int32, torch.int64)
                or name.endswith(
                    (".weight_scale", ".weight_scale_inv", ".weight_shape")
                )
                else torch.bfloat16
            )
            if name.startswith("layers."):
                name = name.removeprefix("layers.")
            elif name == "norm.weight":
                name = "final_norm.weight"
            for fused, parts in _FUSED_CHECKPOINT_NAMES.items():
                if fused in name:
                    manifest.update(
                        (name.replace(fused, part), dtype) for part in parts
                    )
                    break
            else:
                manifest[name] = dtype
        return manifest

    def _ffn_checkpoint_shapes(self) -> dict[str, tuple[int, int]]:
        hidden, width = self.config.hidden_size, self.config.intermediate_size
        shapes = {}
        for i in range(self.spec.num_hidden_layers):
            shapes[f"{i}.mlp.gate_proj.weight"] = (width, hidden)
            shapes[f"{i}.mlp.up_proj.weight"] = (width, hidden)
            shapes[f"{i}.mlp.down_proj.weight"] = (hidden, width)
        return shapes

    def _check_loaded_weights(
        self, unloaded_params: Set[str], unresolved_indexer_pairs: Set[str]
    ) -> None:
        optional_norms = {
            f"model.layers.{i}.self_attn.post_proj_norm.weight"
            for i, layer in enumerate(self.model.layers)
            if layer.self_attn.post_proj_norm is None
        }
        exempt = {"model.embed_tokens.weight"}
        if not self.has_own_lm_head:
            exempt.add("lm_head.weight")
        unloaded = {
            name
            for name in unloaded_params - optional_norms - exempt
            if not name.endswith(_RUNTIME_ONLY_PARAM_SUFFIXES)
        }
        if unloaded:
            raise ValueError(
                f"HYV4 DFly draft parameters left unloaded: {sorted(unloaded)}"
            )


def _sglang_param_name(local_name: str) -> str:
    if local_name.startswith("lm_head."):
        return local_name
    if local_name.split(".", 1)[0].isdigit():
        return f"model.layers.{local_name}"
    if local_name == "final_norm.weight":
        return "model.norm.weight"
    return f"model.{local_name}"


def _check_checkpoint_weight(name, weight, expected, seen) -> None:
    if name not in expected:
        raise ValueError(
            f"Unexpected HYV4 DFly checkpoint weight {DFLY_CHECKPOINT_PREFIX}{name} "
            f"with shape {tuple(weight.shape)}"
        )
    if name in seen:
        raise ValueError(f"Duplicate HYV4 DFly checkpoint weight {name}")
    if weight.dtype != expected[name]:
        raise ValueError(
            f"HYV4 DFly checkpoint weight {name} must be {expected[name]}, "
            f"got {weight.dtype}"
        )


EntryClass = [HYV4ForCausalLMDFly]
