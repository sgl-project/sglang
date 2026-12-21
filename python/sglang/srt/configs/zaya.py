# SPDX-License-Identifier: Apache-2.0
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
"""Configuration class for Zyphra ZAYA1 and native Zaya (including TiDAR) models."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional

from transformers.configuration_utils import PretrainedConfig

from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.configs.mamba_utils import Mamba2CacheParams


def _require_int_in_range(
    value: Any,
    name: str,
    *,
    min_value: int = 1,
    max_value: Optional[int] = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if value < min_value:
        raise ValueError(f"{name} must be >= {min_value}, got {value}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{name} must be <= {max_value}, got {value}")
    return value


def _normalize_rope_dict(raw: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(raw)
    if "type" in out:
        out.setdefault("rope_type", out.pop("type"))
    out.setdefault("rope_type", "default")
    return out


class ZayaConfig(PretrainedConfig):
    """HuggingFace configuration for Zaya hybrid (CCA attention + MoE) models.

    Supports both legacy Megatron-style ZAYA1 exports (interleaved attention
    and MoE layers with ``zaya_layers`` / ``ffn_hidden_size``) and native
    HuggingFace ``transformers >= 5.13`` checkpoints (folded hybrid layers with
    ``layer_types`` / ``moe_intermediate_size`` and optional ``tidar``
    diffusion head metadata).
    """

    model_type = "zaya"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        cca: bool = True,
        num_query_groups: int = 2,
        use_cache: bool = True,
        attention_bias: bool = False,
        lm_head_bias: bool = False,
        vocab_size: int = 262272,
        hidden_size: int = 2048,
        ffn_hidden_size: Optional[int] = None,
        num_hidden_layers: Optional[int] = None,
        num_experts: int = 16,
        num_attention_heads: int = 8,
        head_dim: int = 128,
        activation_func: Optional[str] = None,
        max_position_embeddings: Optional[int] = None,
        norm_epsilon: float = 1e-5,
        pad_token_id: int = 0,
        bos_token_id: int = 2,
        eos_token_id: Any = None,
        tie_word_embeddings: bool = True,
        rope_theta: Optional[float] = None,
        attention_dropout: float = 0.0,
        moe_router_topk: int = 1,
        normalization: str = "RMSNorm",
        zaya_mlp_expansion=256,
        zaya_use_mod: bool = True,
        zaya_high_prec: bool = True,
        zaya_use_eda: bool = True,
        add_bias_linear: bool = False,
        gated_linear_unit: bool = True,
        scale_residual_merge: bool = True,
        fused_add_norm: bool = False,
        residual_in_fp32: bool = True,
        apply_rope_fusion: bool = True,
        bias_activation_fusion: bool = True,
        activation_func_fp8_input_store: bool = False,
        sliding_window=None,
        rope_scaling=None,
        rope_parameters=None,
        partial_rotary_factor: float = 0.5,
        num_key_value_heads: int = 2,
        clamp_temp: bool = False,
        cca_time0: int = 2,
        cca_time1: int = 2,
        swa_layers=None,
        swa_rotary_base=None,
        swa_partial_rotary_factor: Optional[float] = None,
        zaya_layers=None,
        cca_num_q_heads=None,
        num_query_groups_list=None,
        ffn_hidden_size_list=None,
        kv_channels=None,
        skip_expert_mode: Optional[str] = None,
        tidar: Optional[Dict[str, Any]] = None,
        _attn_implementation: str = "eager",
        **kwargs,
    ):
        # Detect legacy Megatron-style vs transformers-native (>= 5.13) schema.
        # Pop layer_types before super().__init__ because older PretrainedConfig
        # whitelists reject "hybrid_sliding".
        raw_layer_types = list(kwargs.pop("layer_types", None) or []) or None
        native_keys_present = (
            raw_layer_types is not None or "moe_intermediate_size" in kwargs
        )
        legacy_markers_present = (
            activation_func is not None
            or ffn_hidden_size is not None
            or bool(zaya_layers)
        )
        self.checkpoint_format = (
            "native" if native_keys_present and not legacy_markers_present else "legacy"
        )

        if self.checkpoint_format == "native":
            if raw_layer_types is not None:
                unknown = sorted(
                    {
                        lt
                        for lt in raw_layer_types
                        if lt not in ("hybrid", "hybrid_sliding")
                    }
                )
                if unknown:
                    raise ValueError(
                        f"Unsupported native Zaya layer_types entries: {unknown}"
                    )
                if num_hidden_layers is not None:
                    declared_layers = _require_int_in_range(
                        num_hidden_layers, "num_hidden_layers"
                    )
                    if declared_layers != len(raw_layer_types):
                        raise ValueError(
                            f"num_hidden_layers ({declared_layers}) must match "
                            f"len(layer_types) ({len(raw_layer_types)})"
                        )
                num_native_layers = len(raw_layer_types)
            else:
                num_native_layers = _require_int_in_range(
                    40 if num_hidden_layers is None else num_hidden_layers,
                    "num_hidden_layers",
                )
            num_hidden_layers = 2 * num_native_layers
            if max_position_embeddings is None:
                max_position_embeddings = 131072
            if eos_token_id is None:
                eos_token_id = 106
            self.zaya_layer_types = (
                [t for t in raw_layer_types for _ in range(2)]
                if raw_layer_types
                else None
            )
            moe_inter = _require_int_in_range(
                kwargs.get("moe_intermediate_size", 2048), "moe_intermediate_size"
            )
            ffn_hidden_size = 2 * moe_inter
            activation_func = "swiglu"
            num_query_groups = num_key_value_heads
            norm_epsilon = float(kwargs.get("rms_norm_eps", norm_epsilon))
            zaya_mlp_expansion = int(
                kwargs.get("router_hidden_size", zaya_mlp_expansion)
            )
            moe_router_topk = int(kwargs.get("num_experts_per_tok", moe_router_topk))

            # Translate native hybrid_sliding schedule into internal 2L swa_layers.
            has_sliding = bool(
                raw_layer_types and any(t == "hybrid_sliding" for t in raw_layer_types)
            )
            if has_sliding:
                sw_int = _require_int_in_range(
                    sliding_window, "sliding_window", min_value=2, max_value=1_048_576
                )
                swa_layers = [
                    sw_int
                    if (i % 2 == 0 and self.zaya_layer_types[i] == "hybrid_sliding")
                    else 0
                    for i in range(num_hidden_layers)
                ]

            raw_rope = rope_parameters if isinstance(rope_parameters, dict) else {}
            if "hybrid" in raw_rope and isinstance(raw_rope["hybrid"], dict):
                full_rope = _normalize_rope_dict(raw_rope["hybrid"])
            elif any(
                k in raw_rope for k in ("rope_type", "type", "rope_theta", "factor")
            ):
                full_rope = _normalize_rope_dict(raw_rope)
            elif isinstance(rope_scaling, dict):
                full_rope = _normalize_rope_dict(rope_scaling)
            else:
                full_rope = None
            swa_rope: Optional[Dict[str, Any]] = None
            if "hybrid_sliding" in raw_rope and isinstance(
                raw_rope["hybrid_sliding"], dict
            ):
                swa_rope = _normalize_rope_dict(raw_rope["hybrid_sliding"])
                if swa_rotary_base is None and "rope_theta" in swa_rope:
                    swa_rotary_base = float(swa_rope["rope_theta"])
                if (
                    swa_partial_rotary_factor is None
                    and "partial_rotary_factor" in swa_rope
                ):
                    swa_partial_rotary_factor = float(swa_rope["partial_rotary_factor"])
            if has_sliding and swa_rotary_base is None:
                swa_rotary_base = 10_000.0
            rope_parameters = full_rope
            default_native_rope_theta = (
                5_000_000.0 if rope_theta is None else float(rope_theta)
            )
            rope_theta = float(
                (full_rope or {}).get("rope_theta", default_native_rope_theta)
            )
            partial_rotary_factor = float(
                (full_rope or {}).get("partial_rotary_factor", partial_rotary_factor)
            )
            if skip_expert_mode is None:
                skip_expert_mode = "zero"
        else:
            self.zaya_layer_types = None
            swa_rope = None
            if rope_theta is None:
                rope_theta = 1_000_000.0
            num_hidden_layers = 80 if num_hidden_layers is None else num_hidden_layers
            if max_position_embeddings is None:
                max_position_embeddings = 32768
            if eos_token_id is None:
                eos_token_id = 1
            activation_func = "swiglu" if activation_func is None else activation_func
            ffn_hidden_size = 4096 if ffn_hidden_size is None else ffn_hidden_size
            if skip_expert_mode is None:
                skip_expert_mode = "residual_blend"

        if skip_expert_mode not in ("zero", "residual_blend"):
            raise ValueError(
                f"skip_expert_mode must be 'zero' or 'residual_blend', got {skip_expert_mode!r}"
            )
        self.skip_expert_mode = skip_expert_mode

        self.cca = cca
        self.use_cache = use_cache
        self.attention_bias = attention_bias
        self.lm_head_bias = lm_head_bias
        self.vocab_size = _require_int_in_range(vocab_size, "vocab_size")
        self.hidden_size = _require_int_in_range(hidden_size, "hidden_size")
        self.num_experts = _require_int_in_range(num_experts, "num_experts")

        self.zaya_layers = list(zaya_layers) if zaya_layers else None
        if self.zaya_layers:
            self.num_hidden_layers = len(self.zaya_layers)
        else:
            self.num_hidden_layers = _require_int_in_range(
                num_hidden_layers, "num_hidden_layers"
            )

        self.cca_num_q_heads_list = list(cca_num_q_heads) if cca_num_q_heads else None
        self.num_query_groups_list = (
            list(num_query_groups_list) if num_query_groups_list else None
        )
        self.ffn_hidden_size_list = (
            list(ffn_hidden_size_list) if ffn_hidden_size_list else None
        )
        if isinstance(zaya_mlp_expansion, (list, tuple)):
            self.zaya_mlp_expansion_list = list(zaya_mlp_expansion)
            zaya_mlp_expansion_scalar = next(
                (v for v in self.zaya_mlp_expansion_list if v), 256
            )
        else:
            self.zaya_mlp_expansion_list = None
            zaya_mlp_expansion_scalar = int(zaya_mlp_expansion)

        if self.cca_num_q_heads_list:
            self.num_attention_heads = next(
                (v for v in self.cca_num_q_heads_list if v), num_attention_heads
            )
        else:
            self.num_attention_heads = num_attention_heads
        self.num_attention_heads = _require_int_in_range(
            self.num_attention_heads, "num_attention_heads"
        )

        if self.num_query_groups_list:
            self.num_query_groups = next(
                (v for v in self.num_query_groups_list if v), num_query_groups
            )
        else:
            self.num_query_groups = num_query_groups
        self.num_query_groups = _require_int_in_range(
            self.num_query_groups, "num_query_groups"
        )

        if self.ffn_hidden_size_list:
            self.ffn_hidden_size = next(
                (v for v in self.ffn_hidden_size_list if v), ffn_hidden_size
            )
        else:
            self.ffn_hidden_size = ffn_hidden_size
        self.ffn_hidden_size = _require_int_in_range(
            self.ffn_hidden_size, "ffn_hidden_size"
        )

        self.zaya_mlp_expansion = _require_int_in_range(
            zaya_mlp_expansion_scalar, "zaya_mlp_expansion"
        )

        if head_dim is None and kv_channels is not None:
            head_dim = int(kv_channels)
        self.head_dim = _require_int_in_range(head_dim, "head_dim")
        self.kv_channels = kv_channels if kv_channels is not None else self.head_dim
        self.num_key_value_heads = _require_int_in_range(
            num_key_value_heads, "num_key_value_heads"
        )
        if self.num_query_groups != self.num_key_value_heads:
            raise ValueError(
                "num_query_groups must equal num_key_value_heads for Zaya checkpoints"
            )
        self.activation_func = activation_func
        self.max_position_embeddings = _require_int_in_range(
            max_position_embeddings, "max_position_embeddings"
        )
        self.norm_epsilon = norm_epsilon
        self.normalization = normalization
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.tie_word_embeddings = tie_word_embeddings
        self.attention_dropout = attention_dropout
        self.moe_router_topk = _require_int_in_range(
            moe_router_topk, "moe_router_topk", min_value=1, max_value=self.num_experts
        )
        self.zaya_use_mod = zaya_use_mod
        self.zaya_high_prec = zaya_high_prec
        self.zaya_use_eda = zaya_use_eda
        self.add_bias_linear = add_bias_linear
        self.gated_linear_unit = gated_linear_unit
        self.scale_residual_merge = scale_residual_merge
        self.fused_add_norm = fused_add_norm
        self.residual_in_fp32 = residual_in_fp32
        self.apply_rope_fusion = apply_rope_fusion
        self.bias_activation_fusion = bias_activation_fusion
        self.activation_func_fp8_input_store = activation_func_fp8_input_store
        if sliding_window is not None:
            sliding_window = _require_int_in_range(
                sliding_window, "sliding_window", min_value=2, max_value=1_048_576
            )
        self.sliding_window = sliding_window
        self.partial_rotary_factor = partial_rotary_factor
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling

        if isinstance(rope_parameters, dict):
            rope_parameters_dict = dict(rope_parameters)
        elif isinstance(rope_scaling, dict):
            rope_parameters_dict = dict(rope_scaling)
        else:
            rope_parameters_dict = {"rope_type": "default"}
        if "type" in rope_parameters_dict:
            rope_parameters_dict.setdefault(
                "rope_type", rope_parameters_dict.pop("type")
            )
        rope_parameters_dict.setdefault("rope_theta", rope_theta)
        rope_parameters_dict.setdefault("partial_rotary_factor", partial_rotary_factor)
        self.rope_parameters = rope_parameters_dict

        self.clamp_temp = clamp_temp
        self.cca_time0 = _require_int_in_range(
            cca_time0, "cca_time0", min_value=1, max_value=64
        )
        self.cca_time1 = _require_int_in_range(
            cca_time1, "cca_time1", min_value=1, max_value=64
        )
        if swa_layers is not None:
            swa_list = list(swa_layers)
            if swa_list and len(swa_list) != self.num_hidden_layers:
                raise ValueError(
                    f"swa_layers length ({len(swa_list)}) must equal "
                    f"num_hidden_layers ({self.num_hidden_layers})"
                )
            for idx, w in enumerate(swa_list):
                w_int = _require_int_in_range(
                    w, f"swa_layers[{idx}]", min_value=0, max_value=1_048_576
                )
                if w_int == 1:
                    raise ValueError(
                        f"swa_layers[{idx}] must be 0 or >= 2, got {w_int}"
                    )
            self.swa_layers = swa_list if swa_list else None
        else:
            self.swa_layers = None
        self.swa_rotary_base = swa_rotary_base
        self.swa_partial_rotary_factor = (
            float(swa_partial_rotary_factor)
            if swa_partial_rotary_factor is not None
            else float(partial_rotary_factor)
        )
        if swa_rope is not None:
            swa_rope_dict = _normalize_rope_dict(swa_rope)
            if swa_rotary_base is not None:
                swa_rope_dict.setdefault("rope_theta", float(swa_rotary_base))
            swa_rope_dict.setdefault(
                "partial_rotary_factor", self.swa_partial_rotary_factor
            )
            self.swa_rope_parameters: Optional[Dict[str, Any]] = swa_rope_dict
        else:
            self.swa_rope_parameters = None
        self._attn_implementation = _attn_implementation

        if tidar is not None and not isinstance(tidar, dict):
            raise ValueError(f"tidar config must be a dict, got {type(tidar).__name__}")
        self.tidar = dict(tidar) if isinstance(tidar, dict) else None
        if self.tidar is not None:
            self.tidar_block_size: Optional[int] = _require_int_in_range(
                self.tidar.get("block_size", 16),
                "tidar.block_size",
                min_value=1,
                max_value=256,
            )
            raw_mask_token_id = self.tidar.get("mask_token_id", 4)
            mask_id_val = 4 if raw_mask_token_id is None else raw_mask_token_id
            self.tidar_mask_token_id: Optional[int] = _require_int_in_range(
                mask_id_val,
                "tidar.mask_token_id",
                min_value=0,
                max_value=self.vocab_size - 1,
            )
            self.tidar_markov_rank: Optional[int] = _require_int_in_range(
                self.tidar.get("markov_rank", 256),
                "tidar.markov_rank",
                min_value=1,
                max_value=self.vocab_size,
            )
            self.tidar_draft_head_type: Optional[str] = str(
                self.tidar.get("draft_head_type", "dspark_markov")
            )
        else:
            self.tidar_block_size = None
            self.tidar_mask_token_id = None
            self.tidar_markov_rank = None
            self.tidar_draft_head_type = None

        window = self.swa_window_size
        self.sliding_window_size = window
        self.is_hybrid_swa = window is not None

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=self.tie_word_embeddings,
            **kwargs,
        )

    @property
    def has_tidar_heads(self) -> bool:
        return self.tidar is not None

    # -- Hybrid model interface (HybridReqToTokenPool / MambaPool) ----------

    @property
    def full_attention_layer_ids(self) -> List[int]:
        if self.zaya_layers:
            return [i for i, lt in enumerate(self.zaya_layers) if lt == "a"]
        return [i for i in range(self.num_hidden_layers) if i % 2 == 0]

    @property
    def linear_layer_ids(self) -> List[int]:
        return self.full_attention_layer_ids

    @property
    def mamba_chunk_size(self) -> int:
        return 1

    @property
    def cca_cache_projected_v2(self) -> bool:
        """Whether conv[1] caches projected ``val_proj2(hs)`` for compact state.

        Enabled for native checkpoints with bias-free attention and even KV
        head count so legacy ZAYA1 pool geometry stays backward compatible.
        """
        return (
            self.checkpoint_format == "native"
            and not bool(self.attention_bias)
            and self.num_query_groups % 2 == 0
        )

    @property
    def cca_v2_state_dim(self) -> int:
        if self.cca_cache_projected_v2:
            return (self.num_query_groups * self.head_dim) // 2
        return self.hidden_size

    def sliding_window_for_layer(self, layer_id: int) -> int:
        if not self.swa_layers:
            return 0
        return int(self.swa_layers[layer_id])

    @property
    def swa_window_size(self) -> Optional[int]:
        if not self.swa_layers:
            return None
        windows = {int(w) for w in self.swa_layers if int(w) > 0}
        if not windows:
            return None
        if len(windows) != 1:
            raise ValueError(
                f"Zaya expects one shared sliding-window size across SWA layers, got {sorted(windows)}"
            )
        return next(iter(windows))

    def get_attention_sliding_window_size(self) -> Optional[int]:
        window = self.swa_window_size
        return (window - 1) if window is not None else None

    @property
    def swa_attention_layer_ids(self) -> List[int]:
        if self.swa_window_size is None:
            return []
        return [i for i in self.full_attention_layer_ids if self.swa_layers[i]]

    @property
    def hybrid_layer_pattern(self) -> Optional[List[int]]:
        """Per-layer KV pool class: 1 = SWA, 0 = full attention, -1 = MoE."""
        if self.swa_window_size is None:
            return None
        attention_layers = set(self.full_attention_layer_ids)
        return [
            (
                (1 if self.sliding_window_for_layer(i) else 0)
                if i in attention_layers
                else -1
            )
            for i in range(self.num_hidden_layers)
        ]

    @property
    def mamba2_cache_params(self) -> Optional[Mamba2CacheParams]:
        from sglang.srt.configs.mamba_utils import (
            Mamba2CacheParams,
            Mamba2StateShape,
            mamba2_state_dtype,
        )

        attn_layer_ids = self.linear_layer_ids
        if not attn_layer_ids:
            return None

        try:
            tp_size = get_parallel().tp_size
        except (AssertionError, RuntimeError, ValueError):
            tp_size = 1

        in_out_ch_full = (
            self.num_attention_heads + self.num_key_value_heads
        ) * self.head_dim
        if in_out_ch_full % tp_size != 0:
            raise ValueError(
                f"CCA channels ({in_out_ch_full}) must be divisible by "
                f"TP size ({tp_size})"
            )
        in_out_ch_per_rank = in_out_ch_full // tp_size
        total_padding = (self.cca_time0 - 1) + (self.cca_time1 - 1)

        # disable_conv_window_dedup=True prevents MambaPool from assuming all
        # conv state entries share the same window width (conv[0] has width 2,
        # conv[1] has width 1) when speculative intermediate windows allocate.
        shape = Mamba2StateShape(
            conv=[
                (in_out_ch_per_rank, total_padding),
                (self.cca_v2_state_dim, 1),
            ],
            temporal=(1, 1, 0),
            intermediate_size=in_out_ch_per_rank,
            conv_dim=in_out_ch_per_rank,
            ssm_state_size=0,
            num_heads=1,
            head_dim=1,
            state_size=0,
            conv_kernel=total_padding + 1,
            disable_conv_window_dedup=True,
        )

        return Mamba2CacheParams(
            shape=shape,
            layers=attn_layer_ids,
            dtype=mamba2_state_dtype(self),
        )


def register_zaya_config() -> None:
    """Register :class:`ZayaConfig` with HuggingFace ``AutoConfig``."""
    try:
        from transformers import AutoConfig

        AutoConfig.register(ZayaConfig.model_type, ZayaConfig, exist_ok=True)
    except (ValueError, ImportError):
        pass


register_zaya_config()
