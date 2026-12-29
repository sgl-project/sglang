"""Declarative AFD model-family capabilities and HuggingFace config resolution.

Supported model-family rules live in ``model_families.json``. Concrete model
dimensions always come from an explicit HuggingFace ``model_config`` dict
(no built-in per-model parameter snapshots or silent dimension fallbacks).
"""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from pathlib import Path

_COMPRESS_RATIO_LABELS = {0: "swa", 4: "csa", 128: "hca"}
_FAMILIES_PATH = Path(__file__).with_name("model_families.json")
_DECOMPOSED_DECODE_KEYS = {
    "fa3": "fa3_decode",
    "triton": "triton_decode",
    "trtllm_mha": "trtllm_decode",
}
_DTYPE_ALIASES = {
    "bf16": "bf16",
    "bfloat16": "bf16",
    "fp8": "fp8",
    "fp8_e4m3": "fp8",
    "float8_e4m3fn": "fp8",
}
_OPTIONAL_INT_FIELDS = (
    "num_hash_layers",
    "q_lora_rank",
    "kv_lora_rank",
    "qk_nope_head_dim",
    "qk_rope_head_dim",
    "v_head_dim",
    "index_n_heads",
    "index_head_dim",
    "index_topk",
    "sliding_window",
)


@dataclass(frozen=True)
class FamilySpec:
    architectures: tuple[str, ...]
    supports_f_side: bool
    uses_whole_attention_module: bool
    supported_attention_backends: tuple[str, ...]
    kv_heads_keys: tuple[str, ...] = ("num_key_value_heads",)
    head_dim_keys: tuple[str, ...] = ("head_dim",)
    attention_shape_fields: dict[str, str] | None = None
    attention_variant_prefix: str = ""
    attention_variant_field: str = ""


@functools.lru_cache(maxsize=1)
def _load_registry() -> tuple[dict[str, FamilySpec], dict[str, str]]:
    raw = json.loads(_FAMILIES_PATH.read_text(encoding="utf-8"))
    families: dict[str, FamilySpec] = {}
    arch_to_family: dict[str, str] = {}
    for name, cfg in raw["families"].items():
        spec = FamilySpec(
            architectures=tuple(cfg["architectures"]),
            supports_f_side=bool(cfg["supports_f_side"]),
            uses_whole_attention_module=bool(cfg["uses_whole_attention_module"]),
            supported_attention_backends=tuple(cfg["supported_attention_backends"]),
            kv_heads_keys=tuple(cfg.get("kv_heads_keys", ("num_key_value_heads",))),
            head_dim_keys=tuple(cfg.get("head_dim_keys", ("head_dim",))),
            attention_shape_fields=dict(cfg.get("attention_shape_fields", {})),
            attention_variant_prefix=cfg.get("attention_variant_prefix", ""),
            attention_variant_field=cfg.get("attention_variant_field", ""),
        )
        families[name] = spec
        for arch in spec.architectures:
            arch_to_family[arch] = name
    return families, arch_to_family


def _int_bound(value, name: str, minimum: int) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"DIRECT_MODEL_OR_BATCH_MISMATCH: {name}")
    return value


def _req(model_cfg: dict, key: str):
    if key not in model_cfg:
        raise ValueError(f"DIRECT_MODEL_OR_BATCH_MISMATCH: missing {key}")
    return model_cfg[key]


def _first_present(model_cfg: dict, *keys: str):
    return next((model_cfg[k] for k in keys if model_cfg.get(k) is not None), None)


def _opt_int(model_cfg: dict, key: str, default: int, minimum: int = 0) -> int:
    raw = model_cfg.get(key)
    return default if raw is None else _int_bound(raw, key, minimum)


def _layer_sequence(raw, layers: int, predicate) -> tuple:
    if raw is None:
        return ()
    if (
        not isinstance(raw, list)
        or len(raw) < layers
        or not all(predicate(v) for v in raw[:layers])
    ):
        raise ValueError("DIRECT_MODEL_STRUCTURE_UNSUPPORTED")
    return tuple(raw[:layers])


def _resolve_weight_dtype(model_cfg: dict) -> str:
    raw_dtype = (
        model_cfg["torch_dtype"]
        if model_cfg.get("torch_dtype") is not None
        else model_cfg.get("dtype")
    )
    if raw_dtype is None:
        base_dtype = "bf16"
    else:
        if isinstance(raw_dtype, (bool, int, float, dict, list)):
            raise ValueError(f"AFD_DTYPE_UNSUPPORTED: {raw_dtype!r}")
        normalized = str(raw_dtype).strip().removeprefix("torch.").lower()
        base_dtype = _DTYPE_ALIASES.get(normalized)
        if base_dtype is None:
            raise ValueError(f"AFD_DTYPE_UNSUPPORTED: {raw_dtype!r}")

    quant_cfg = model_cfg.get("quantization_config")
    if quant_cfg is None or quant_cfg == {}:
        return base_dtype
    if not isinstance(quant_cfg, dict):
        raise ValueError("AFD_QUANTIZATION_UNSUPPORTED: invalid quantization_config")
    method = str(quant_cfg.get("quant_method", "")).strip().lower()
    algo = str(quant_cfg.get("quant_algo", "")).strip().lower()
    has_sub_fp8 = any(tok in algo for tok in ("fp4", "int4", "int8", "awq", "gptq"))
    if method in ("fp8", "modelopt_fp8") and not has_sub_fp8:
        return "fp8"
    if method == "modelopt" and "fp8" in algo and not has_sub_fp8:
        return "fp8"
    raise ValueError(
        f"AFD_QUANTIZATION_UNSUPPORTED: quant_method={quant_cfg.get('quant_method')!r}"
    )


@dataclass(frozen=True)
class DeploymentLayout:
    attention_ranks: int
    stages: int
    ffn_ranks: int
    batch_size: int

    @property
    def stage_rows(self) -> int:
        return self.batch_size // (self.attention_ranks * self.stages)

    @property
    def global_stage_rows(self) -> int:
        return self.batch_size // self.stages


@dataclass(frozen=True)
class AFDModelProfile:
    family: str
    architecture: str
    hidden: int
    layers: int
    q_heads: int
    kv_heads: int
    head_dim: int
    experts: int
    topk: int
    vocab: int
    moe_intermediate_size: int
    weight_dtype: str = "bf16"
    intermediate_size: int = 0
    first_dense_layers: int = 0
    num_shared_experts: int = 0
    hc_mult: int = 1
    num_hash_layers: int = 0
    indexer_types: tuple[str, ...] = ()
    compress_ratios: tuple[int, ...] = ()
    q_lora_rank: int = 0
    kv_lora_rank: int = 0
    qk_nope_head_dim: int = 0
    qk_rope_head_dim: int = 0
    v_head_dim: int = 0
    index_n_heads: int = 0
    index_head_dim: int = 0
    index_topk: int = 0
    sliding_window: int = 0

    @property
    def spec(self) -> FamilySpec:
        return _load_registry()[0][self.family]

    @property
    def has_mhc(self) -> bool:
        return self.hc_mult > 1

    @property
    def supports_f_side(self) -> bool:
        return self.spec.supports_f_side

    @property
    def uses_whole_attention_module(self) -> bool:
        return self.spec.uses_whole_attention_module

    @property
    def supported_attention_backends(self) -> tuple[str, ...]:
        return self.spec.supported_attention_backends

    def supports_attention_backend(self, backend: str) -> bool:
        return backend in self.spec.supported_attention_backends

    @property
    def has_outer_norms_in_attention(self) -> bool:
        return self.uses_whole_attention_module and not self.has_mhc

    def core_dims(self) -> tuple[int, ...]:
        return (
            self.hidden,
            self.layers,
            self.q_heads,
            self.kv_heads,
            self.head_dim,
            self.experts,
            self.topk,
            self.vocab,
            self.moe_intermediate_size,
        )

    def attention_key(self, layer: int, attention_backend: str) -> str:
        if not self.uses_whole_attention_module:
            return _DECOMPOSED_DECODE_KEYS.get(attention_backend, "trtllm_decode")
        if self.indexer_types:
            return f"attention_module_{self.indexer_types[layer]}"
        if self.compress_ratios:
            ratio = self.compress_ratios[layer]
            return f"attention_{_COMPRESS_RATIO_LABELS.get(ratio, f'r{ratio}')}"
        return "attention_module"

    def unique_attention_keys(self, attention_backend: str) -> list[str]:
        return list(
            dict.fromkeys(
                self.attention_key(layer, attention_backend)
                for layer in range(self.layers)
            )
        )

    def attention_shape_extras(self, key: str) -> dict:
        spec = self.spec
        extras = {
            shape_key: getattr(self, attr)
            for shape_key, attr in (spec.attention_shape_fields or {}).items()
        }
        if spec.attention_variant_prefix and key.startswith(
            spec.attention_variant_prefix
        ):
            extras[spec.attention_variant_field] = key.removeprefix(
                spec.attention_variant_prefix
            )
        return extras


def resolve_model_profile(config: dict) -> AFDModelProfile:
    model_cfg = config.get("model_config")
    if not isinstance(model_cfg, dict):
        raise ValueError("DIRECT_MODEL_CONFIG_REQUIRED")

    architectures = model_cfg.get("architectures")
    if (
        not isinstance(architectures, list)
        or len(architectures) != 1
        or not isinstance(architectures[0], str)
        or not architectures[0].strip()
    ):
        raise ValueError(
            "DIRECT_MODEL_STRUCTURE_UNSUPPORTED: model_config.architectures is required"
        )
    arch = architectures[0]
    families, arch_to_family = _load_registry()
    family = arch_to_family.get(arch)
    if family is None:
        raise ValueError("DIRECT_MODEL_STRUCTURE_UNSUPPORTED")
    spec = families[family]

    layers = _int_bound(_req(model_cfg, "num_hidden_layers"), "num_hidden_layers", 1)
    base = dict(
        family=family,
        architecture=arch,
        hidden=_int_bound(_req(model_cfg, "hidden_size"), "hidden_size", 1),
        layers=layers,
        q_heads=_int_bound(
            _req(model_cfg, "num_attention_heads"), "num_attention_heads", 1
        ),
        topk=_int_bound(
            _req(model_cfg, "num_experts_per_tok"), "num_experts_per_tok", 1
        ),
        vocab=_int_bound(_req(model_cfg, "vocab_size"), "vocab_size", 1),
        moe_intermediate_size=_int_bound(
            _req(model_cfg, "moe_intermediate_size"), "moe_intermediate_size", 1
        ),
        weight_dtype=_resolve_weight_dtype(model_cfg),
    )

    if not spec.uses_whole_attention_module:
        sparse_step = model_cfg.get("decoder_sparse_step")
        if (
            model_cfg.get("mlp_only_layers")
            or (sparse_step is not None and sparse_step != 1)
            or model_cfg.get("num_shared_experts", 0)
            or model_cfg.get("n_shared_experts", 0)
            or model_cfg.get("first_k_dense_replace", 0)
        ):
            raise ValueError("DIRECT_MODEL_STRUCTURE_UNSUPPORTED")
        return AFDModelProfile(
            **base,
            kv_heads=_int_bound(
                _req(model_cfg, "num_key_value_heads"), "num_key_value_heads", 1
            ),
            head_dim=_int_bound(_req(model_cfg, "head_dim"), "head_dim", 1),
            experts=_int_bound(
                _first_present(model_cfg, "num_experts", "num_local_experts"),
                "num_experts",
                1,
            ),
        )

    moe_layer_freq = model_cfg.get("moe_layer_freq")
    if moe_layer_freq is not None and moe_layer_freq != 1:
        raise ValueError("DIRECT_MODEL_STRUCTURE_UNSUPPORTED")
    shared_raw = _first_present(model_cfg, "n_shared_experts", "num_shared_experts")
    kv_raw = _first_present(model_cfg, *spec.kv_heads_keys)
    hd_raw = _first_present(model_cfg, *spec.head_dim_keys)
    return AFDModelProfile(
        **base,
        **{k: _opt_int(model_cfg, k, 0) for k in _OPTIONAL_INT_FIELDS},
        experts=_int_bound(
            _first_present(
                model_cfg, "n_routed_experts", "num_experts", "num_local_experts"
            ),
            "n_routed_experts",
            1,
        ),
        kv_heads=_int_bound(kv_raw, "num_key_value_heads", 1),
        head_dim=_int_bound(hd_raw, "head_dim", 1),
        intermediate_size=_opt_int(model_cfg, "intermediate_size", 0),
        first_dense_layers=_opt_int(model_cfg, "first_k_dense_replace", 0),
        num_shared_experts=_int_bound(
            0 if shared_raw is None else shared_raw, "n_shared_experts", 0
        ),
        hc_mult=_opt_int(model_cfg, "hc_mult", 1, 1),
        indexer_types=_layer_sequence(
            model_cfg.get("indexer_types"),
            layers,
            lambda v: isinstance(v, str) and bool(v),
        ),
        compress_ratios=_layer_sequence(
            model_cfg.get("compress_ratios"),
            layers,
            lambda v: type(v) is int and v >= 0,
        ),
    )
