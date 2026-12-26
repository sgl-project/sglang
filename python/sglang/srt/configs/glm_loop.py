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
"""GLM LoopLM config, expanded into the effective layer slots SGLang serves.

These classes parse the checkpoint's ``config.json`` themselves, as SGLang's
other model configs do, so loading needs no GLM LoopLM config from transformers.
A checkpoint stores ``P + L + C`` physical decoder layers and runs as
``P + K * L + C`` effective layer slots:

* prelude slots ``0 .. P-1``            -> physical ``0 .. P-1``
* cycle ``0`` slots ``P .. P+L-1``      -> physical ``P .. P+L-1``
* cycle ``1..K-1`` slots                -> aliased onto physical ``P .. P+L-1``
* coda slots ``P+K*L ..``               -> physical ``P+L ..``

Later-cycle slots share every ``nn.Parameter`` with cycle 0 but own their KV
cache layer, so the runtime sees a plain ``num_hidden_layers`` of effective
slots.
"""

from __future__ import annotations

import copy
import re
from typing import Dict, List, Optional, Tuple, Union

import msgspec
from transformers.configuration_utils import PretrainedConfig

GLM_LOOP_ARCHITECTURE = "GlmLoopForConditionalGeneration"
GLM_LOOP_NEXTN_ARCHITECTURE = "GlmLoopForConditionalGenerationNextN"

_LOOP_LAYOUT_FIELDS = (
    "loop_prelude_layers",
    "loop_layers",
    "loop_cycles",
    "loop_coda_layers",
)

# Checkpoint names: the HF wrapper nests the backbone under `language_model`
# and the vision tower under `visual`, while SGLang's modules are `model.*`
# and `visual.*`.
_LANGUAGE_PREFIX = "model.language_model."
_VISION_PREFIX = "model.visual."
LAYER_NAME_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")


# The checkpoint's 64-wide RoPE slice, split into (temporal, height, width)
# frequency pairs, when the checkpoint names no split of its own.
_DEFAULT_MROPE_SECTION = (8, 12, 12)


def _layer_types(layer_types: Optional[List[str]], num_layers: int) -> List[str]:
    """Every GLM LoopLM layer runs DSA attention; that selects its cache class."""
    if layer_types is not None and any(t != "indexed_attention" for t in layer_types):
        raise ValueError(
            f"GLM LoopLM layers are all indexed_attention, got layer_types={layer_types}"
        )
    return ["indexed_attention"] * num_layers


def _indexer_types(
    indexer_types: Optional[List[str]],
    pattern: Optional[Union[str, List[str]]],
    freq: int,
    offset: int,
    num_layers: int,
) -> List[str]:
    """Per-layer DSA indexer mode: "full" runs the indexer, "shared" reuses the
    previous full layer's Top-K. An explicit list wins, then a pattern such as
    "FSSF...", then one full layer every ``freq`` past the first ``offset``."""
    if indexer_types is not None:
        return list(indexer_types)
    if pattern is not None:
        if isinstance(pattern, str):
            return [{"F": "full", "S": "shared"}[c] for c in pattern]
        return list(pattern)
    freq = max(freq, 1)
    return [
        "full" if max(i - offset + 1, 0) % freq == 0 else "shared"
        for i in range(num_layers)
    ]


def _mlp_layer_types(
    mlp_layer_types: Optional[List[str]],
    first_k_dense_replace: Optional[int],
    num_layers: int,
) -> Tuple[List[str], int]:
    """The per-layer MLP kinds and their dense prefix length, which the shared
    layer stack reads as first_k_dense_replace to pick dense or MoE per slot."""
    if mlp_layer_types is None:
        dense = min(
            3 if first_k_dense_replace is None else first_k_dense_replace, num_layers
        )
        return ["dense"] * dense + ["sparse"] * (num_layers - dense), dense
    dense = 0
    while dense < len(mlp_layer_types) and mlp_layer_types[dense] == "dense":
        dense += 1
    if any(kind != "sparse" for kind in mlp_layer_types[dense:]):
        raise ValueError(
            "GLM LoopLM dense MLP layers must form a prefix followed by sparse "
            f"layers, got mlp_layer_types={mlp_layer_types}"
        )
    if first_k_dense_replace is not None and first_k_dense_replace != dense:
        raise ValueError(
            f"first_k_dense_replace={first_k_dense_replace} disagrees with the "
            f"{dense} leading dense entries of mlp_layer_types"
        )
    return list(mlp_layer_types), dense


def _rope_parameters(rope_parameters: Optional[dict], legacy: dict) -> dict:
    """The text RoPE dict with defaults filled in; older dumps' rope_scaling and
    rope_theta keys fold into it."""
    scaling, theta = legacy.pop("rope_scaling", None), legacy.pop("rope_theta", None)
    rope = dict(rope_parameters if rope_parameters is not None else scaling or {})
    rope.setdefault("rope_type", "default")
    rope.setdefault("rope_theta", 1_000_000.0 if theta is None else theta)
    rope.setdefault("mrope_section", list(_DEFAULT_MROPE_SECTION))
    return rope


class GlmLoopTextConfig(PretrainedConfig):
    """The LoopLM backbone, expanded to effective slots on construction.

    Also sets the GLM-5-Next backbone fields SGLang's shared layer stack reads;
    a LoopLM has no linear attention, mHC or SwiGLU clamp.
    """

    model_type = "glm_loop_text"
    base_config_key = "text_config"
    keys_to_ignore_at_inference = ["past_key_values"]
    attribute_map = {
        "num_local_experts": "n_routed_experts",
        "sliding_window": "loop_swa_window",
    }

    def __init__(
        self,
        vocab_size: int = 154880,
        hidden_size: int = 6144,
        intermediate_size: int = 12288,
        moe_intermediate_size: int = 2048,
        num_hidden_layers: int = 78,
        num_attention_heads: int = 64,
        num_key_value_heads: int = 64,
        n_shared_experts: int = 1,
        n_routed_experts: int = 256,
        num_experts_per_tok: int = 8,
        n_group: int = 1,
        topk_group: int = 1,
        norm_topk_prob: bool = True,
        routed_scaling_factor: float = 2.5,
        scoring_func: str = "sigmoid",
        topk_method: str = "noaux_tc",
        moe_router_dtype: Optional[str] = "float32",
        output_router_logits: bool = False,
        q_lora_rank: int = 2048,
        kv_lora_rank: int = 512,
        qk_nope_head_dim: int = 192,
        qk_rope_head_dim: int = 64,
        v_head_dim: int = 256,
        hidden_act: str = "silu",
        max_position_embeddings: int = 202752,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-5,
        use_cache: bool = True,
        pad_token_id: Optional[int] = None,
        bos_token_id: Optional[int] = 0,
        eos_token_id: Optional[Union[int, List[int]]] = 1,
        tie_word_embeddings: bool = False,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        rope_parameters: Optional[dict] = None,
        position_embedding_type: str = "mrope-interleave",
        rope_interleave: bool = True,
        indexer_rope_interleave: bool = True,
        index_topk: int = 2048,
        index_head_dim: int = 128,
        index_n_heads: int = 32,
        indexer_types: Optional[List[str]] = None,
        index_topk_pattern: Optional[Union[str, List[str]]] = None,
        index_topk_freq: int = 1,
        index_skip_topk_offset: int = 2,
        index_share_for_mtp_iteration: bool = False,
        layer_types: Optional[List[str]] = None,
        mlp_layer_types: Optional[List[str]] = None,
        first_k_dense_replace: Optional[int] = None,
        loop_prelude_layers: int = 26,
        loop_layers: int = 28,
        loop_cycles: int = 2,
        loop_coda_layers: int = 24,
        loop_swa_window: Optional[int] = 128,
        loop_physical_num_hidden_layers: Optional[int] = None,
        num_nextn_predict_layers: int = 1,
        quantization_config: Optional[dict] = None,
        **kwargs,
    ):
        # Older dumps name the routed experts num_experts.
        num_experts = kwargs.pop("num_experts", None)
        # Derived below, whatever a dump carries.
        for derived in ("head_dim", "qk_head_dim", "swiglu_limit"):
            kwargs.pop(derived, None)

        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.n_shared_experts = n_shared_experts
        self.n_routed_experts = n_routed_experts if num_experts is None else num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.n_group = n_group
        self.topk_group = topk_group
        self.norm_topk_prob = norm_topk_prob
        self.routed_scaling_factor = routed_scaling_factor
        self.scoring_func = scoring_func
        self.topk_method = topk_method
        self.moe_router_dtype = moe_router_dtype
        self.output_router_logits = output_router_logits
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
        # The rotary embedding reads head_dim, and RoPE covers only the rope slice.
        self.head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.use_cache = use_cache
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.position_embedding_type = position_embedding_type
        self.rope_interleave = rope_interleave
        self.indexer_rope_interleave = indexer_rope_interleave
        self.index_topk = index_topk
        self.index_head_dim = index_head_dim
        self.index_n_heads = index_n_heads
        self.index_share_for_mtp_iteration = index_share_for_mtp_iteration
        self.layer_types = _layer_types(layer_types, num_hidden_layers)
        self.indexer_types = _indexer_types(
            indexer_types,
            index_topk_pattern,
            index_topk_freq,
            index_skip_topk_offset,
            num_hidden_layers,
        )
        self.mlp_layer_types, self.first_k_dense_replace = _mlp_layer_types(
            mlp_layer_types, first_k_dense_replace, num_hidden_layers
        )
        self.loop_prelude_layers = loop_prelude_layers
        self.loop_layers = loop_layers
        self.loop_cycles = loop_cycles
        self.loop_coda_layers = loop_coda_layers
        self.loop_swa_window = loop_swa_window
        self.num_nextn_predict_layers = num_nextn_predict_layers
        rope_parameters = _rope_parameters(rope_parameters, kwargs)

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.rope_parameters = rope_parameters
        # Only an expanded config, e.g. one rebuilt from to_dict(), carries
        # this; its physical layout was validated when it was first built.
        if loop_physical_num_hidden_layers is None:
            self._validate_physical_layout()
        self.rope_theta = rope_parameters["rope_theta"]
        # The rope factory selects the GLM interleaved MRoPE through these.
        self.rope_parameters = {
            **rope_parameters,
            "mrope_interleaved": True,
            "mrope_interleaved_glm": True,
        }
        self.mhc = False
        self.swiglu_limit = None
        self.moe_layer_freq = 1
        # fp32 router logits (moe_router_dtype is float32) through sgl-kernel's
        # moe_fused_gate numerics, as the reference serving stack routes. The
        # logits come from MoEGate's default GEMMs (the single-kernel tiny GEMM at
        # a few rows), whose fp32 sums differ from one cuBLAS GEMM only in order.
        self.router_logits_cublas_fp32 = False
        self.router_aot_gate_numerics = True
        self.loop_physical_num_hidden_layers = loop_physical_num_hidden_layers
        self.quantization_config = quantization_config
        # Expanding here, rather than at a call site, keeps the quantization
        # exclusions and num_hidden_layers consistent for every later reader:
        # ModelConfig derives the quant config straight from this object.
        expand_glm_loop_config(self)

    def _validate_physical_layout(self) -> None:
        """Reject a checkpoint layout the expanded-slot runtime cannot serve."""
        prelude, loop, cycles, coda = (getattr(self, f) for f in _LOOP_LAYOUT_FIELDS)
        if loop <= 0 or cycles <= 0 or prelude < 0 or coda < 0:
            raise ValueError(
                "GLM LoopLM needs positive loop_layers and loop_cycles and "
                f"non-negative prelude and coda, got {prelude}/{loop}/{cycles}/{coda}"
            )
        if prelude + loop + coda != self.num_hidden_layers:
            raise ValueError(
                f"loop regions {prelude}+{loop}+{coda} do not add up to the "
                f"{self.num_hidden_layers} physical layers"
            )
        if cycles > 1 and (self.loop_swa_window is None or self.loop_swa_window <= 0):
            raise ValueError(
                "a later loop cycle reads its own KV over loop_swa_window, which "
                f"must be positive, got {self.loop_swa_window}"
            )
        if cycles > 1 and self.first_k_dense_replace > prelude:
            # The stack picks dense or MoE by comparing effective slot ids with
            # first_k_dense_replace, and later cycles and the coda shift them.
            raise ValueError(
                f"the {self.first_k_dense_replace} dense MLP layers must end "
                f"inside the {prelude}-layer prelude"
            )
        index_dim = self.index_head_dim
        if index_dim < self.qk_rope_head_dim or index_dim & (index_dim - 1):
            raise ValueError(
                f"index_head_dim={index_dim} must be a power of two covering "
                f"qk_rope_head_dim={self.qk_rope_head_dim}"
            )
        if self.position_embedding_type != "mrope-interleave" or not (
            self.rope_interleave and self.indexer_rope_interleave
        ):
            raise ValueError(
                "GLM LoopLM requires interleaved MRoPE for attention and the indexer"
            )
        rope = self.rope_parameters
        if (
            rope["rope_type"] != "default"
            or rope.get("partial_rotary_factor", 1.0) != 1.0
        ):
            raise ValueError(
                f"GLM LoopLM requires default RoPE over the whole rope slice, got {rope}"
            )
        sections = rope.get("mrope_section")
        if (
            sections is None
            or len(sections) != 3
            or any(section <= 0 for section in sections)
            or sum(sections) * 2 != self.qk_rope_head_dim
        ):
            raise ValueError(
                f"mrope_section={sections} must be three positive sections "
                f"totaling qk_rope_head_dim / 2 = {self.qk_rope_head_dim // 2}"
            )

    # The complement of the linear-attention (KDA) layers, of which there are none.
    @property
    def full_attention_layer_ids(self) -> List[int]:
        return list(range(self.num_hidden_layers))

    def is_kda_layer(self, layer_idx: int) -> bool:
        return False


class GlmLoopVisionConfig(PretrainedConfig):
    """The LoopLM vision tower, built as GLM-5-Next's."""

    model_type = "glm_loop_vision"
    base_config_key = "vision_config"
    # transformers fills in the tower's 2D RoPE type with this when none is given.
    default_rope_type = "axial"
    attribute_map = {"num_attention_heads": "num_heads"}

    def __init__(
        self,
        depth: int = 24,
        hidden_size: int = 1024,
        hidden_act: str = "silu",
        attention_bias: bool = True,
        attention_dropout: float = 0.0,
        num_heads: int = 16,
        in_channels: int = 3,
        image_size: Union[int, List[int]] = 336,
        patch_size: Union[int, List[int]] = 14,
        temporal_patch_size: Union[int, List[int]] = 2,
        spatial_merge_size: int = 2,
        rms_norm_eps: float = 1e-5,
        intermediate_size: int = 4096,
        out_hidden_size: int = 1536,
        projection_intermediate_size: int = 10240,
        initializer_range: float = 0.02,
        rope_parameters: Optional[dict] = None,
        swiglu_limit: Optional[float] = None,
        **kwargs,
    ):
        # The class attribute, not the checkpoint, names the tower.
        kwargs.pop("model_type", None)
        self.depth = depth
        self.hidden_size = hidden_size
        self.hidden_act = hidden_act
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.num_heads = num_heads
        self.in_channels = in_channels
        self.image_size = image_size
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.spatial_merge_size = spatial_merge_size
        self.rms_norm_eps = rms_norm_eps
        self.intermediate_size = intermediate_size
        self.out_hidden_size = out_hidden_size
        self.projection_intermediate_size = projection_intermediate_size
        self.initializer_range = initializer_range
        self.rope_parameters = rope_parameters
        # A missing, zero or negative limit leaves the vision SwiGLU unclamped.
        self.swiglu_limit = swiglu_limit
        super().__init__(**kwargs)


class GlmLoopConfig(PretrainedConfig):
    """Multimodal wrapper: the LoopLM backbone plus its vision tower."""

    model_type = "glm_loop"
    sub_configs = {
        "text_config": GlmLoopTextConfig,
        "vision_config": GlmLoopVisionConfig,
    }
    keys_to_ignore_at_inference = ["past_key_values"]

    # The checkpoint declares these once, at the wrapper level; the backbone
    # and the layer modules read them off the text config.
    _INHERITED_TEXT_KEYS = (
        "architectures",
        "quantization_config",
        "vocab_size",
        "tie_word_embeddings",
        "eos_token_id",
        "pad_token_id",
        "bos_token_id",
        "dtype",
    )
    # Mirrored back onto the wrapper so code reading either level agrees.
    _MIRRORED_TEXT_KEYS = (
        "architectures",
        "vocab_size",
        "hidden_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "max_position_embeddings",
        "rope_parameters",
        "index_topk",
        "index_head_dim",
        "index_n_heads",
        "indexer_types",
        "layer_types",
        "mlp_layer_types",
        "num_nextn_predict_layers",
        "index_share_for_mtp_iteration",
        "loop_physical_num_hidden_layers",
        *_LOOP_LAYOUT_FIELDS,
        "loop_swa_window",
        "quantization_config",
    )

    def __init__(
        self,
        text_config: Optional[Union[dict, GlmLoopTextConfig]] = None,
        vision_config: Optional[Union[dict, PretrainedConfig]] = None,
        image_token_id: int = 154854,
        video_token_id: int = 154855,
        image_start_token_id: int = 154830,
        image_end_token_id: int = 154831,
        video_start_token_id: int = 154832,
        video_end_token_id: int = 154833,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        if not isinstance(text_config, GlmLoopTextConfig):
            wrapper_values = {**kwargs, "tie_word_embeddings": tie_word_embeddings}
            inherited = {
                key: wrapper_values[key]
                for key in self._INHERITED_TEXT_KEYS
                if wrapper_values.get(key) is not None
            }
            text_config = GlmLoopTextConfig(**{**inherited, **(text_config or {})})
        if isinstance(vision_config, PretrainedConfig):
            vision_config = vision_config.to_dict()
        self.text_config = text_config
        self.vision_config = GlmLoopVisionConfig(**(vision_config or {}))
        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.image_start_token_id = image_start_token_id
        self.image_end_token_id = image_end_token_id
        self.video_start_token_id = video_start_token_id
        self.video_end_token_id = video_end_token_id
        self.tie_word_embeddings = tie_word_embeddings
        super().__init__(**kwargs)
        for key in self._MIRRORED_TEXT_KEYS:
            value = getattr(self.text_config, key)
            if value is not None:
                setattr(self, key, value)


def _text_config(config):
    return getattr(config, "text_config", config)


def is_glm_loop_config(config) -> bool:
    """Whether ``config`` selects the GLM LoopLM expanded-slot path.

    Accepts the multimodal wrapper and the bare text config: the NextN draft
    and the layer modules are constructed from the text config, which carries
    no ``architectures`` of its own.
    """
    architectures = getattr(config, "architectures", None) or ()
    selected = getattr(config, "model_type", None) in (
        GlmLoopConfig.model_type,
        GlmLoopTextConfig.model_type,
    ) or (
        bool(architectures)
        and architectures[0] in (GLM_LOOP_ARCHITECTURE, GLM_LOOP_NEXTN_ARCHITECTURE)
    )
    if not selected:
        return False
    text = _text_config(config)
    return all(getattr(text, field, None) is not None for field in _LOOP_LAYOUT_FIELDS)


class GlmLoopLayout(msgspec.Struct, frozen=True):
    """Effective-slot layout derived once from the checkpoint's loop fields."""

    prelude_layers: int
    loop_layers: int
    cycles: int
    coda_layers: int
    physical_layers: int
    effective_layers: int
    first_cycle_start: int
    cycle_starts: Tuple[int, ...]
    first_coda_slot: int
    # effective slot -> physical checkpoint layer
    effective_to_physical: Tuple[int, ...]
    # (later-cycle slot, cycle-0 slot) parameter-alias pairs
    alias_pairs: Tuple[Tuple[int, int], ...]
    # effective slots that begin a loop cycle or the coda
    region_boundaries: Tuple[int, ...]

    @property
    def coda_shift(self) -> int:
        """Coda checkpoint layers shift by ``(K-1) * L`` onto effective slots."""
        return (self.cycles - 1) * self.loop_layers

    def loop_offset(self, slot: int) -> int:
        """Offset of ``slot`` inside the loop region (loop slots only)."""
        return (slot - self.first_cycle_start) % self.loop_layers

    def cycle_index(self, slot: int) -> int:
        """0-based cycle owning ``slot`` (loop slots only)."""
        return (slot - self.first_cycle_start) // self.loop_layers

    def is_loop_slot(self, slot: int) -> bool:
        return self.first_cycle_start <= slot < self.first_coda_slot


def resolve_glm_loop_layout(config) -> Optional[GlmLoopLayout]:
    """Build the frozen layout from config fields, mutating nothing."""
    if not is_glm_loop_config(config):
        return None
    text = _text_config(config)
    prelude, loop, cycles, coda = (getattr(text, f) for f in _LOOP_LAYOUT_FIELDS)
    if cycles > 1 and coda == 0:
        # The last cycle is committed when the coda region is entered, so a
        # coda-less model would drop its final damp blend.
        raise ValueError(
            "K>1 GLM LoopLM requires loop_coda_layers > 0; the final cycle's "
            "damp blend is committed on entry to the coda"
        )

    first_coda_slot = prelude + cycles * loop
    effective_to_physical = []
    for slot in range(first_coda_slot + coda):
        if slot < prelude:
            effective_to_physical.append(slot)
        elif slot < first_coda_slot:
            effective_to_physical.append(prelude + (slot - prelude) % loop)
        else:
            effective_to_physical.append(slot - (cycles - 1) * loop)

    cycle_starts = tuple(prelude + cycle * loop for cycle in range(cycles))
    return GlmLoopLayout(
        prelude_layers=prelude,
        loop_layers=loop,
        cycles=cycles,
        coda_layers=coda,
        physical_layers=prelude + loop + coda,
        effective_layers=first_coda_slot + coda,
        first_cycle_start=prelude,
        cycle_starts=cycle_starts,
        first_coda_slot=first_coda_slot,
        effective_to_physical=tuple(effective_to_physical),
        alias_pairs=tuple(
            (cycle_starts[cycle] + offset, prelude + offset)
            for cycle in range(1, cycles)
            for offset in range(loop)
        ),
        region_boundaries=cycle_starts + (first_coda_slot,),
    )


def glm_loop_window_slots(config) -> Optional[Tuple[int, ...]]:
    """The slots whose own KV the hybrid SWA pool keeps over ``loop_swa_window``,
    or None for a model without a repeated loop.

    A later-cycle slot reads its own KV only through the current bank; its
    prefix bank reads the paired cycle-0 slot, which stays full length.
    """
    layout = resolve_glm_loop_layout(config)
    if layout is None or layout.cycles <= 1:
        return None
    return tuple(
        slot
        for slot in range(layout.first_cycle_start, layout.first_coda_slot)
        if layout.cycle_index(slot) > 0
    )


class GlmLoopStage(msgspec.Struct, frozen=True, kw_only=True):
    """What one pipeline stage ``[start, end)`` of effective slots shares and
    exchanges when the pipeline is cut inside the loop region."""

    start: int
    end: int
    # physical checkpoint layer -> the first local slot running it
    first_local: Dict[int, int]
    # (later local slot, first local slot) pairs that run one physical layer
    alias_pairs: Tuple[Tuple[int, int], ...]
    # first local slot past cycle 0; it builds the window the others reuse
    first_later_slot: Optional[int]
    # cycle-0 slots whose Top-K and new KV rows arrive from the previous stage
    # and leave for the next one
    incoming_prefix: Tuple[int, ...]
    outgoing_prefix: Tuple[int, ...]
    # the incoming slots a local later-cycle slot attends
    borrowed_prefix: Tuple[int, ...]
    # an open cycle's input and damp coefficient cross the cut
    receives_cycle: bool
    sends_cycle: bool


def resolve_glm_loop_stage(
    layout: GlmLoopLayout, *, start: int, end: int
) -> GlmLoopStage:
    """The stage running effective slots ``[start, end)`` of ``layout``."""
    first_local, alias_pairs = {}, []
    for slot in range(start, end):
        primary = first_local.setdefault(layout.effective_to_physical[slot], slot)
        if primary != slot:
            alias_pairs.append((slot, primary))
    later_slots = [
        slot
        for slot in range(start, end)
        if layout.is_loop_slot(slot) and layout.cycle_index(slot) > 0
    ]
    attended = {
        layout.first_cycle_start + layout.loop_offset(slot) for slot in later_slots
    }
    incoming = _open_prefix_slots(layout, cut=start)
    return GlmLoopStage(
        start=start,
        end=end,
        first_local=first_local,
        alias_pairs=tuple(alias_pairs),
        first_later_slot=later_slots[0] if later_slots else None,
        incoming_prefix=incoming,
        outgoing_prefix=_open_prefix_slots(layout, cut=end),
        borrowed_prefix=tuple(slot for slot in incoming if slot in attended),
        receives_cycle=_cycle_is_open(layout, cut=start),
        sends_cycle=_cycle_is_open(layout, cut=end),
    )


def _open_prefix_slots(layout: GlmLoopLayout, *, cut: int) -> Tuple[int, ...]:
    """The cycle-0 slots before ``cut`` that a later cycle still attends after it."""
    last_repeat = (layout.cycles - 1) * layout.loop_layers
    first = layout.first_cycle_start
    return tuple(
        slot
        for slot in range(first, first + layout.loop_layers)
        if slot < cut <= slot + last_repeat
    )


def _cycle_is_open(layout: GlmLoopLayout, *, cut: int) -> bool:
    # At the first coda slot the loop stage commits the last cycle itself.
    return layout.cycles > 1 and layout.first_cycle_start < cut < layout.first_coda_slot


def glm_loop_borrowed_prefix_slots(config, *, start: int, end: int) -> Tuple[int, ...]:
    """Cycle-0 slots of earlier stages whose KV the stage ``[start, end)`` keeps
    a copy of; empty for any other model."""
    layout = resolve_glm_loop_layout(config)
    if layout is None:
        return ()
    return resolve_glm_loop_stage(layout, start=start, end=end).borrowed_prefix


def expand_glm_loop_config(text_config: GlmLoopTextConfig) -> GlmLoopLayout:
    """Rewrite the physical per-layer fields into effective slots, in place.

    Idempotent: an already expanded config is only checked for consistency.
    """
    layout = resolve_glm_loop_layout(text_config)
    if text_config.loop_physical_num_hidden_layers is not None:
        if (
            text_config.loop_physical_num_hidden_layers != layout.physical_layers
            or text_config.num_hidden_layers != layout.effective_layers
        ):
            raise ValueError(
                "inconsistent LoopLM layout: loop_physical_num_hidden_layers="
                f"{text_config.loop_physical_num_hidden_layers}, num_hidden_layers="
                f"{text_config.num_hidden_layers}, expected {layout.physical_layers} "
                f"physical / {layout.effective_layers} effective"
            )
        return layout

    to_physical = layout.effective_to_physical
    text_config.loop_physical_num_hidden_layers = layout.physical_layers
    text_config.num_hidden_layers = layout.effective_layers
    text_config.layer_types = [text_config.layer_types[p] for p in to_physical]
    text_config.mlp_layer_types = [text_config.mlp_layer_types[p] for p in to_physical]
    # Later cycles never run the indexer: they reuse cycle 0's Top-K. Cycle 0
    # and the coda keep the checkpoint's own full/shared pattern, so an
    # IndexShare anchor chain stays intact inside each region.
    text_config.indexer_types = [
        (
            "shared"
            if layout.is_loop_slot(slot) and layout.cycle_index(slot) > 0
            else text_config.indexer_types[physical]
        )
        for slot, physical in enumerate(to_physical)
    ]
    if text_config.quantization_config is not None:
        text_config.quantization_config = _expand_quantization_exclusions(
            text_config.quantization_config, layout
        )
    return layout


def _expand_quantization_exclusions(quant_config: dict, layout: GlmLoopLayout) -> dict:
    """Rewrite checkpoint-layer exclusions before quantized modules are built.

    Exclusion entries name physical checkpoint modules; the modules that get
    built are effective slots under SGLang's own prefixes. A physical loop
    layer's exclusion applies to each of its aliases.
    """
    if quant_config.get("quantized_layers"):
        # A ModelOpt per-layer map may also arrive from hf_quant_config.json, which
        # bypasses this config; expand_glm_loop_quantization expands both, once.
        return quant_config
    quant_config = copy.deepcopy(quant_config)
    for field in ("ignored_layers", "modules_to_not_convert", "ignore"):
        names = quant_config.get(field)
        if not names:
            continue
        expanded = []
        for name in names:
            if isinstance(name, str):
                expanded.extend(_expand_exclusion_name(name, layout))
            else:
                expanded.append(name)
        quant_config[field] = list(dict.fromkeys(expanded))
    return quant_config


def _expand_exclusion_name(name: str, layout: GlmLoopLayout) -> List[str]:
    name = normalize_glm_loop_weight_name(name)
    match = LAYER_NAME_RE.match(name) or re.match(r"^model\.layers\.(\d+)()$", name)
    if match is None:
        return [name]
    physical, suffix = int(match.group(1)), match.group(2)
    tail = f".{suffix}" if suffix else ""
    if physical >= layout.physical_layers:
        # The MTP/NextN head keeps its physical id; the draft is not expanded.
        return [name]
    return [
        f"model.layers.{slot}{tail}"
        for slot, source in enumerate(layout.effective_to_physical)
        if source == physical
    ]


def normalize_glm_loop_weight_name(name: str) -> str:
    """Strip the HF multimodal wrapper prefixes from a checkpoint name."""
    if name == "model.visual":
        return "visual"
    if name.startswith(_VISION_PREFIX):
        return "visual." + name[len(_VISION_PREFIX) :]
    if name == "model.language_model":
        return "model"
    if name.startswith(_LANGUAGE_PREFIX):
        return "model." + name[len(_LANGUAGE_PREFIX) :]
    return name
