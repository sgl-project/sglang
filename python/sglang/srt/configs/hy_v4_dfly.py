"""HY4 DFly: a block-parallel draft bundled in the target checkpoint.

The draft layers are stored under ``model.dfly_layers.*`` and described by the
``dfly_*`` keys of the target text config. One draft forward runs the bonus
token at slot 0 and ``N`` mask tokens; each draft layer keeps its KV in the
pool of a target layer, and its sparse attention reuses a target indexer's
top-k.
"""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple, Optional

import msgspec

from sglang.srt.configs.hy_v4 import HYV4Config
from sglang.srt.model_executor.cuda_graph_config import Backend

logger = logging.getLogger(__name__)

DFLY_CHECKPOINT_PREFIX = "model.dfly_layers."
DFLY_ARCHITECTURE = "HYV4ForCausalLMDFly"

_FIXED_DFLY_FIELDS = {
    "enable_ihc": False,
    "mlp_type": "dense",
    "attn_causal": True,
}
_VALID_MTP_FUSIONS = ("slot0", "fuse012")
_MAX_NUM_SPECULATIVE_TOKENS = 16
# The sparse MLA kernels take top-k widths in 128-index blocks.
_TOPK_ALIGNMENT = 128
# Draft layers write BF16 MLA KV into target layers; FP8 KV has no draft path yet.
_SUPPORTED_KV_CACHE_DTYPES = ("auto", "bf16", "bfloat16")
_FP8_FORMAT = "float-quantized"
_PACK_QUANTIZED_FORMAT = "pack-quantized"
_MXFP4_FORMAT = "mxfp4-pack-quantized"
_CHECKPOINT_FORMATS = (
    _FP8_FORMAT,
    _PACK_QUANTIZED_FORMAT,
    _MXFP4_FORMAT,
    "mixed-precision",
)
_FP8_BLOCK_WEIGHTS = dict(
    num_bits=8,
    type="float",
    strategy="block",
    block_structure=[128, 128],
    symmetric=True,
    dynamic=False,
)
_FP8_GROUP_ACTIVATIONS = dict(
    num_bits=8,
    type="float",
    strategy="group",
    group_size=128,
    symmetric=True,
    dynamic=True,
)
_FP8_TENSOR_ACTIVATIONS = dict(
    num_bits=8,
    type="float",
    strategy="tensor",
    symmetric=True,
    dynamic=True,
)
_FP8_TOKEN_ACTIVATIONS = dict(
    num_bits=8,
    type="float",
    strategy="token",
    symmetric=True,
    dynamic=True,
)
_W4A8_INT4_WEIGHTS = dict(
    num_bits=4,
    type="int",
    strategy="group",
    group_size=128,
    symmetric=True,
    dynamic=False,
)
_MXFP4_WEIGHTS = dict(
    num_bits=4,
    type="float",
    strategy="group",
    group_size=32,
    symmetric=True,
    dynamic=False,
)


def flatten_dfly_config_groups(groups: Mapping[str, Any]) -> dict[str, Any]:
    """Flatten nested compressed-tensors config_groups (e.g. dfly_private_lm_head,
    dfly_lc_proj nested under draft_fp8_block_dfly)."""
    flat: dict[str, Any] = {}
    for name, grp in groups.items():
        if not isinstance(grp, Mapping):
            continue
        nested = {
            k: v for k, v in grp.items() if isinstance(v, Mapping) and "targets" in v
        }
        flat[name] = {k: v for k, v in grp.items() if k not in nested}
        if nested:
            flat.update(flatten_dfly_config_groups(nested))
    return flat


def _dfly_tensor_shape(
    model_path: Optional[str | Path], suffix: str
) -> Optional[tuple[int, ...]]:
    """Read one DFly tensor's shape from its safetensors JSON header."""
    if not model_path:
        return None
    root = Path(model_path)
    if not root.is_dir():
        return None
    target_name = f"{DFLY_CHECKPOINT_PREFIX}{suffix}"
    index = root / "model.safetensors.index.json"
    if index.is_file():
        wmap = json.loads(index.read_text()).get("weight_map", {})
        rel = wmap.get(target_name)
        if rel is None:
            return None
        shard = (root / rel).resolve()
        if not shard.is_relative_to(root.resolve()):
            raise ValueError("Checkpoint index references a path outside its root")
    else:
        shard = root / "model.safetensors"
    if not shard.is_file():
        return None
    with shard.open("rb") as f:
        hdr_len = int.from_bytes(f.read(8), "little")
        raw = f.read(hdr_len) if 0 < hdr_len <= 64 << 20 else b""
    hdr = json.loads(raw) if hdr_len and len(raw) == hdr_len else {}
    info = hdr.get(target_name)
    shape = info.get("shape") if isinstance(info, dict) else None
    return tuple(int(d) for d in shape) if shape is not None else None


class DFlyLayout(NamedTuple):
    allow_window: bool
    allow_repeated_producers: bool
    allow_layer0_sparse: bool


_WINDOWED = DFlyLayout(
    allow_window=True, allow_repeated_producers=True, allow_layer0_sparse=False
)


class HYV4DFlySpec(msgspec.Struct, frozen=True, kw_only=True):
    num_hidden_layers: int
    num_speculative_tokens: int
    mask_token_id: int
    target_index_layers: tuple[int, ...]
    target_kv_layers: tuple[int, ...]
    target_index_topk: int
    context_local_window: int
    intermediate_size: int
    declared_intermediate_size: Optional[int] = None
    rms_norm_eps: float = 1e-5
    mtp_fusion: str = "slot0"
    enable_hidden_correction: bool = True
    hidden_correction_intermediate_size: Optional[int] = None
    enable_logit_correction: bool = False
    logit_correction_rank: Optional[int] = None
    logit_correction_intermediate_size: Optional[int] = None
    logit_correction_num_slots: Optional[int] = None
    sample_from_anchor: bool = False
    has_own_lm_head: bool = False
    enable_lm_head_fp32: Optional[bool] = None
    enable_confidence_head: bool = False
    confidence_head_with_lc: bool = False
    confidence_head_with_lc_explicit: bool = False
    attn_post_proj_norm: Optional[bool] = None

    @property
    def query_width(self) -> int:
        return (
            self.num_speculative_tokens
            if self.sample_from_anchor
            else self.num_speculative_tokens + 1
        )

    @property
    def verify_width(self) -> int:
        return self.num_speculative_tokens + 1

    @property
    def draft_index_topk(self) -> int:
        width = self.target_index_topk + self.context_local_window + self.query_width
        return -(-width // _TOPK_ALIGNMENT) * _TOPK_ALIGNMENT


def resolve_hyv4_dfly_spec(
    text_config: Any,
    *,
    speculative_num_draft_tokens: Optional[int] = None,
    model_path: Optional[str | Path] = None,
) -> HYV4DFlySpec:
    """Validate the bundled draft against the reference contract.

    ``speculative_num_draft_tokens`` is the server's per-step verify width, the
    bonus anchor plus the drafts; None derives it from ``dfly_block_size``.
    """
    if not isinstance(text_config, HYV4Config):
        raise ValueError(
            "HYV4 DFly drafts are bundled only with HYV4 checkpoints; got text "
            f"config {type(text_config).__name__}"
        )
    return parse_dfly_spec(
        text_config,
        speculative_num_draft_tokens,
        layout=_WINDOWED,
        model_path=model_path,
    )


def parse_dfly_spec(
    text_config,
    verify_block_size: Optional[int],
    *,
    layout: DFlyLayout,
    model_path: Optional[str | Path] = None,
) -> HYV4DFlySpec:
    """Normalize the two checkpoint dialects while retaining their validation order."""
    packed = not layout.allow_window
    num_layers = _dfly_key(text_config, "num_hidden_layers")
    if not _is_int(num_layers) or num_layers < 1:
        if packed:
            raise ValueError("DFly requires a positive dfly_num_hidden_layers")
        raise ValueError(
            f"HYV4 DFly requires a positive dfly_num_hidden_layers, got {num_layers!r}"
        )
    v2_fields = _parse_and_validate_v2_fields(
        text_config, packed=packed, model_path=model_path
    )
    mask_token_id = _dfly_key(text_config, "mask_token_id")
    if not _is_int(mask_token_id) or not 0 <= mask_token_id < text_config.vocab_size:
        if packed:
            raise ValueError("DFly dfly_mask_token_id is outside the vocabulary")
        raise ValueError(
            f"HYV4 DFly dfly_mask_token_id={mask_token_id!r} is outside the "
            f"vocabulary of size {text_config.vocab_size}"
        )
    topk = _dfly_key(text_config, "target_index_topk", text_config.index_topk)
    if topk != text_config.index_topk or (
        not packed and (not _is_int(topk) or topk <= 0)
    ):
        if packed:
            raise ValueError("DFly target_index_topk disagrees with the target")
        raise ValueError(
            f"HYV4 DFly dfly_target_index_topk={topk!r} must be a "
            f"positive int equal to the target index_topk={text_config.index_topk!r}"
        )
    declared_ffn = _dfly_key(text_config, "intermediate_size")
    if declared_ffn is not None and (not _is_int(declared_ffn) or declared_ffn < 1):
        raise ValueError(
            f"HYV4 DFly dfly_intermediate_size must be a positive int, got {declared_ffn!r}"
        )
    ffn_size = text_config.intermediate_size if declared_ffn is None else declared_ffn
    if not packed and (not _is_int(ffn_size) or ffn_size < 1):
        raise ValueError(
            f"HYV4 DFly dfly_intermediate_size must be a positive int, got {ffn_size!r}"
        )
    window = 0 if packed else _parse_window_size(text_config)

    def layers(name):
        return _target_layers(text_config, name, num_layers, layout=layout)

    if packed:
        kv_layers = layers("target_kv_layers")
        index_layers = layers("target_index_layer")
    else:
        index_layers = layers("target_index_layer")
        kv_layers = layers("target_kv_layers")
    if not layout.allow_repeated_producers and len(set(index_layers)) != num_layers:
        raise ValueError("DFly requires distinct target KV and index layers")
    if len(set(kv_layers)) != num_layers:
        if packed:
            raise ValueError("DFly requires distinct target KV and index layers")
        raise ValueError(
            f"HYV4 DFly needs a distinct target KV layer per draft layer, got {kv_layers}"
        )
    if not packed:
        shared = [i for i in index_layers if text_config.indexer_types[i] != "full"]
        if shared:
            raise ValueError(
                "HYV4 DFly dfly_target_index_layer must name layers whose indexer_types "
                f"entry is 'full'; layers {shared} reuse a previous layer's top-k"
            )
    num_speculative_tokens = _resolve_num_speculative_tokens(
        text_config,
        verify_block_size=verify_block_size,
        packed=packed,
    )
    lc_slots = v2_fields["logit_correction_num_slots"]
    if (
        v2_fields["enable_logit_correction"]
        and lc_slots is not None
        and lc_slots < num_speculative_tokens
    ):
        raise ValueError(
            f"DFly logit_correction_num_slots ({lc_slots}) is smaller than "
            f"num_speculative_tokens ({num_speculative_tokens})"
        )
    return HYV4DFlySpec(
        num_hidden_layers=num_layers,
        num_speculative_tokens=num_speculative_tokens,
        mask_token_id=mask_token_id,
        target_index_layers=index_layers,
        target_kv_layers=kv_layers,
        target_index_topk=topk,
        context_local_window=window,
        intermediate_size=ffn_size,
        declared_intermediate_size=declared_ffn,
        **v2_fields,
    )


def _resolve_num_speculative_tokens(
    text_config,
    *,
    verify_block_size: Optional[int],
    packed: bool,
) -> int:
    if verify_block_size is None:
        raw_block_size = _dfly_key(text_config, "block_size")
        if (
            not _is_int(raw_block_size)
            or not 2 <= raw_block_size <= _MAX_NUM_SPECULATIVE_TOKENS + 1
        ):
            if packed:
                raise ValueError("DFly requires a draft block of 2..17 tokens")
            raise ValueError(
                "HYV4 DFly requires dfly_block_size (anchor plus drafts) in "
                f"[2, {_MAX_NUM_SPECULATIVE_TOKENS + 1}], got {raw_block_size!r}"
            )
        return raw_block_size - 1

    if (
        not _is_int(verify_block_size)
        or not 2 <= verify_block_size <= _MAX_NUM_SPECULATIVE_TOKENS + 1
    ):
        if packed:
            raise ValueError("DFly requires a verify block of 2..17 tokens")
        raise ValueError(
            "HYV4 DFly requires speculative_num_draft_tokens (anchor plus drafts) in "
            f"[2, {_MAX_NUM_SPECULATIVE_TOKENS + 1}], got {verify_block_size!r}"
        )
    return verify_block_size - 1


def _parse_and_validate_v2_fields(
    config, *, packed: bool, model_path: Optional[str | Path]
) -> dict[str, Any]:
    flash_errors = {
        "enable_ihc": "DFly requires dense FFNs without iHC",
        "mlp_type": "DFly requires dense FFNs without iHC",
        "attn_causal": "DFly requires causal attention",
    }
    for name, required in _FIXED_DFLY_FIELDS.items():
        value = _dfly_key(config, name, required)
        if packed and name == "enable_ihc":
            value = bool(value)
        if type(value) is not type(required) or value != required:
            if packed:
                raise ValueError(flash_errors[name])
            raise ValueError(
                f"HYV4 DFly supports only dfly_{name}={required!r}, got {value!r}"
            )
    if packed and _dfly_key(config, "context_local_window") not in (None, 0):
        raise ValueError("DFly context_local_window is not supported")

    use_mtp_fuse012 = _dfly_key(config, "use_mtp_fuse012")
    if use_mtp_fuse012 is not None and type(use_mtp_fuse012) is not bool:
        raise ValueError(
            f"DFly dfly_use_mtp_fuse012 must be boolean, got {use_mtp_fuse012!r}"
        )
    default_fusion = "fuse012" if use_mtp_fuse012 is True else "slot0"
    mtp_fusion = _dfly_key(config, "mtp_fusion")
    if mtp_fusion is None:
        mtp_fusion = default_fusion
    if mtp_fusion not in _VALID_MTP_FUSIONS:
        raise ValueError(f"DFly requires slot0 or fuse012 fusion, got {mtp_fusion!r}")

    enable_lc = _dfly_key(config, "enable_logit_correction", False)
    if type(enable_lc) is not bool:
        raise ValueError(
            f"DFly dfly_enable_logit_correction must be boolean, got {enable_lc!r}"
        )
    enable_hc_raw = _dfly_key(config, "enable_hidden_correction")
    if enable_hc_raw is not None and type(enable_hc_raw) is not bool:
        raise ValueError(
            f"DFly dfly_enable_hidden_correction must be boolean, got {enable_hc_raw!r}"
        )
    enable_hc = (not enable_lc) if enable_hc_raw is None else enable_hc_raw
    if enable_hc and enable_lc:
        raise ValueError(
            "DFly enable_logit_correction and enable_hidden_correction cannot "
            "both be set"
        )

    hc_size = _dfly_key(config, "hidden_correction_intermediate_size")
    if hc_size is None and enable_hc:
        hc_size = config.hidden_size
    if enable_hc and (not _is_int(hc_size) or hc_size < 1):
        raise ValueError(
            "DFly dfly_hidden_correction_intermediate_size must be a positive int, "
            f"got {hc_size!r}"
        )

    lc_rank = _dfly_key(config, "logit_correction_rank")
    lc_inter = _dfly_key(config, "logit_correction_intermediate_size")
    if lc_inter is None and enable_lc:
        lc_inter = config.hidden_size
    lc_slots = _dfly_key(config, "logit_correction_num_slots")
    if enable_lc:
        if not _is_int(lc_rank) or lc_rank < 1:
            raise ValueError(
                f"DFly logit_correction_rank must be positive, got {lc_rank!r}"
            )
        if not _is_int(lc_inter) or lc_inter < 1:
            raise ValueError(
                "DFly logit_correction_intermediate_size must be positive, "
                f"got {lc_inter!r}"
            )
        if lc_slots is not None and (not _is_int(lc_slots) or lc_slots < 1):
            raise ValueError(
                f"DFly logit_correction_num_slots must be positive, got {lc_slots!r}"
            )

    sample_from_anchor = _dfly_key(config, "sample_from_anchor", False)
    has_own_lm_head = _dfly_key(config, "has_own_lm_head", False)
    enable_confidence_head = _dfly_key(config, "enable_confidence_head", False)
    for flag_name, flag_val in (
        ("sample_from_anchor", sample_from_anchor),
        ("has_own_lm_head", has_own_lm_head),
        ("enable_confidence_head", enable_confidence_head),
    ):
        if type(flag_val) is not bool:
            raise ValueError(f"DFly {flag_name} must be boolean, got {flag_val!r}")

    enable_lm_head_fp32 = _dfly_key(config, "enable_lm_head_fp32")
    if enable_lm_head_fp32 is not None and type(enable_lm_head_fp32) is not bool:
        raise ValueError(
            f"DFly enable_lm_head_fp32 must be boolean, got {enable_lm_head_fp32!r}"
        )

    attn_post_proj_norm = _dfly_key(config, "attn_post_proj_norm")
    if attn_post_proj_norm is not None and type(attn_post_proj_norm) is not bool:
        raise ValueError(
            "DFly dfly_attn_post_proj_norm must be boolean or None, "
            f"got {attn_post_proj_norm!r}"
        )

    rms_norm_eps = _dfly_key(config, "rms_norm_eps")
    if rms_norm_eps is None:
        rms_norm_eps = config.rms_norm_eps
    if (
        type(rms_norm_eps) is bool
        or not isinstance(rms_norm_eps, (int, float))
        or rms_norm_eps <= 0
    ):
        raise ValueError(
            f"DFly dfly_rms_norm_eps must be positive, got {rms_norm_eps!r}"
        )

    conf_with_lc_raw = _dfly_key(config, "confidence_head_with_lc")
    if conf_with_lc_raw is not None and type(conf_with_lc_raw) is not bool:
        raise ValueError(
            f"DFly confidence_head_with_lc must be boolean, got {conf_with_lc_raw!r}"
        )
    resolved_model_path = (
        model_path if model_path is not None else getattr(config, "_name_or_path", None)
    )
    if (
        conf_with_lc_raw is None
        and enable_confidence_head
        and enable_lc
        and _is_int(lc_rank)
        and lc_rank > 0
    ):
        shape = _dfly_tensor_shape(resolved_model_path, "confidence_head.proj.weight")
        conf_with_lc = bool(shape and shape[-1] == config.hidden_size + lc_rank)
        if conf_with_lc:
            logger.info(
                "HYV4 DFly: inferred confidence_head_with_lc=True from %s.", shape
            )
    else:
        conf_with_lc = bool(conf_with_lc_raw)
    if enable_confidence_head and conf_with_lc and not enable_lc:
        raise ValueError(
            "DFly confidence_head_with_lc=True requires enable_logit_correction=True"
        )

    return dict(
        rms_norm_eps=float(rms_norm_eps),
        mtp_fusion=mtp_fusion,
        enable_hidden_correction=enable_hc,
        hidden_correction_intermediate_size=hc_size if enable_hc else None,
        enable_logit_correction=enable_lc,
        logit_correction_rank=lc_rank if enable_lc else None,
        logit_correction_intermediate_size=lc_inter if enable_lc else None,
        logit_correction_num_slots=lc_slots if enable_lc else None,
        sample_from_anchor=sample_from_anchor,
        has_own_lm_head=has_own_lm_head,
        enable_lm_head_fp32=enable_lm_head_fp32,
        enable_confidence_head=enable_confidence_head,
        confidence_head_with_lc=conf_with_lc,
        confidence_head_with_lc_explicit=conf_with_lc_raw is not None,
        attn_post_proj_norm=attn_post_proj_norm,
    )


def _parse_window_size(text_config) -> int:
    window = _dfly_key(text_config, "context_local_window")
    if window is None:
        return 0
    if not _is_int(window) or window < 0:
        raise ValueError(
            f"HYV4 DFly dfly_context_local_window must be a non-negative int, got {window!r}"
        )
    return window


def build_hyv4_dfly_draft_config(text_config: Any, spec: HYV4DFlySpec) -> Any:
    """The draft's text config: the target's attention geometry with dense,
    single-residual layers that consume external top-k."""
    config = copy.deepcopy(text_config)
    num_layers = spec.num_hidden_layers
    config.num_hidden_layers = num_layers
    config.enable_ihc = False
    config.n_routed_experts = 0
    config.n_shared_experts = 0
    config.num_nextn_predict_layers = 0
    config.rms_norm_eps = spec.rms_norm_eps
    config.attn_post_proj_norm = spec.attn_post_proj_norm
    config.intermediate_size = spec.intermediate_size
    config.mlp_layer_types = ["dense"] * num_layers
    config.layer_types = [text_config.layer_types[i] for i in spec.target_kv_layers]
    # Every draft layer takes its top-k from the target, so none builds an indexer.
    config.indexer_types = ["shared"] * num_layers
    config.index_topk = spec.draft_index_topk
    config.mtp_fusion = spec.mtp_fusion
    config.enable_hidden_correction = spec.enable_hidden_correction
    config.hidden_correction_intermediate_size = (
        spec.hidden_correction_intermediate_size
    )
    config.enable_logit_correction = spec.enable_logit_correction
    config.logit_correction_rank = spec.logit_correction_rank
    config.logit_correction_intermediate_size = spec.logit_correction_intermediate_size
    config.logit_correction_num_slots = spec.logit_correction_num_slots
    config.sample_from_anchor = spec.sample_from_anchor
    config.has_own_lm_head = spec.has_own_lm_head
    config.dfly_enable_lm_head_fp32 = spec.enable_lm_head_fp32
    config.enable_confidence_head = spec.enable_confidence_head
    config.confidence_head_with_lc = spec.confidence_head_with_lc
    config.architectures = [DFLY_ARCHITECTURE]
    return config


def check_dfly_tp_divisibility(
    spec: HYV4DFlySpec,
    *,
    num_attention_heads: int,
    vocab_size: int,
    tp_size: int,
    check_ffn: bool = True,
) -> list[str]:
    """Return TP divisibility violations for DFly draft heads, FFN, and vocab."""
    checks: list[tuple[str, Optional[int]]] = [
        ("num_attention_heads", num_attention_heads),
    ]
    if check_ffn:
        checks.append(("intermediate_size", spec.intermediate_size))
    if spec.enable_hidden_correction:
        checks.append(
            (
                "dfly_hidden_correction_intermediate_size",
                spec.hidden_correction_intermediate_size,
            )
        )
    if spec.enable_logit_correction:
        checks.extend(
            [
                (
                    "dfly_logit_correction_intermediate_size",
                    spec.logit_correction_intermediate_size,
                ),
                ("vocab_size", vocab_size),
            ]
        )
    return [
        f"{name}={size} not divisible by TP {tp_size}"
        for name, size in checks
        if size is not None and size % tp_size
    ]


def check_hyv4_dfly_quant_config(quantization_config: Optional[dict]) -> None:
    """Accept an unquantized checkpoint or compressed-tensors groups that are
    W8A8 FP8 (static 128x128 weight blocks with dynamic group-128/tensor/token
    activations), W4A8 INT4 (group-128 packed int4 weights with dynamic 8-bit
    token activations), or weight-only MXFP4 (group 32, uint8 scales)."""
    if quantization_config is None:
        return
    error = (
        "HYV4 DFly supports BF16 checkpoints or compressed-tensors W8A8 FP8 "
        "(static 128x128 weight blocks, dynamic 8-bit activations), W4A8 INT4 "
        "(group 128, dynamic token activations) and/or weight-only MXFP4 "
        "(group 32, uint8 scales) groups with no kv_cache_scheme or "
        f"transform_config; got {quantization_config!r}"
    )
    checkpoint_format = quantization_config.get("format")
    if (
        quantization_config.get("quant_method") != "compressed-tensors"
        or checkpoint_format not in _CHECKPOINT_FORMATS
        or quantization_config.get("kv_cache_scheme") is not None
        or quantization_config.get("transform_config")
    ):
        raise ValueError(error)
    raw_groups = quantization_config.get("config_groups")
    if not isinstance(raw_groups, Mapping) or not raw_groups:
        raise ValueError(error)
    groups = flatten_dfly_config_groups(raw_groups)
    if not groups:
        raise ValueError(error)
    for group in groups.values():
        if (
            not isinstance(group, Mapping)
            or group.get("output_activations") is not None
        ):
            raise ValueError(error)
        if not (
            _is_block_fp8_group(group, checkpoint_format)
            or _is_w4a8_int4_group(group, checkpoint_format)
            or _is_mxfp4_group(group, checkpoint_format)
        ):
            raise ValueError(error)


def has_hyv4_dfly_mxfp4_groups(quantization_config: Optional[dict]) -> bool:
    """Whether a checkpoint that passed check_hyv4_dfly_quant_config holds a
    weight-only MXFP4 group."""
    if quantization_config is None:
        return False
    checkpoint_format = quantization_config.get("format")
    groups = flatten_dfly_config_groups(quantization_config["config_groups"])
    return any(_is_mxfp4_group(group, checkpoint_format) for group in groups.values())


def hyv4_dfly_cuda_graph_conflicts(
    *, decode_backend: str, prefill_backend: str
) -> list[str]:
    """The CUDA graph settings DFly cannot serve. A full decode graph captures
    the draft together with the target verify; a breakable prefill graph
    records the target top-k at eager breaks, so replay keeps live rows."""
    conflicts = []
    if decode_backend not in (Backend.FULL, Backend.DISABLED):
        conflicts.append(
            f"the {decode_backend!r} decode CUDA graph backend (use full, or "
            "pass --disable-decode-cuda-graph)"
        )
    if prefill_backend not in (Backend.BREAKABLE, Backend.DISABLED):
        conflicts.append(
            f"the {prefill_backend!r} prefill CUDA graph backend (use breakable, "
            "or pass --disable-prefill-cuda-graph)"
        )
    return conflicts


def check_hyv4_dfly_serving(
    *,
    spec: HYV4DFlySpec,
    draft_config: Any,
    dtype: str,
    tp_size: int,
    attn_dp_size: int,
    pp_size: int,
    attn_cp_size: int,
    dcp_size: int,
    disaggregation_mode: str,
    enable_lora: bool,
    enable_two_batch_overlap: bool,
    kv_cache_dtype: str,
    draft_kv_cache_dtype: Optional[str],
    draft_quantization: Optional[str],
    draft_attention_backend: Optional[str],
    speculative_eagle_topk: Optional[int],
    decode_cuda_graph_backend: str,
    prefill_cuda_graph_backend: str,
    enable_mixed_chunk: bool,
) -> None:
    """Fail at startup on every serving combination the DFly draft cannot run."""
    unsupported = hyv4_dfly_cuda_graph_conflicts(
        decode_backend=decode_cuda_graph_backend,
        prefill_backend=prefill_cuda_graph_backend,
    )
    if enable_mixed_chunk:
        unsupported.append("mixed chunked prefill")
    if dtype not in ("auto", "bfloat16"):
        unsupported.append(f"dtype={dtype!r} (BF16 only)")
    for name, size in (
        ("attention DP size", attn_dp_size),
        ("pp_size", pp_size),
        ("attn_cp_size", attn_cp_size),
        ("dcp_size", dcp_size),
    ):
        if size != 1:
            unsupported.append(f"{name}={size}")
    if disaggregation_mode != "null":
        unsupported.append(f"disaggregation_mode={disaggregation_mode!r}")
    if enable_lora:
        unsupported.append("LoRA")
    if enable_two_batch_overlap:
        unsupported.append("two-batch overlap")
    if kv_cache_dtype not in _SUPPORTED_KV_CACHE_DTYPES:
        unsupported.append(f"kv_cache_dtype={kv_cache_dtype!r}")
    # Draft layers store KV in target layers, so the draft cannot pick its own dtype.
    if draft_kv_cache_dtype is not None and _kv_dtype(draft_kv_cache_dtype) != (
        _kv_dtype(kv_cache_dtype)
    ):
        unsupported.append(f"draft kv_cache_dtype={draft_kv_cache_dtype!r}")
    if draft_quantization is not None:
        unsupported.append(
            f"draft quantization={draft_quantization!r} (the draft follows the checkpoint)"
        )
    if draft_attention_backend is not None:
        unsupported.append(f"draft attention backend={draft_attention_backend!r}")
    if speculative_eagle_topk not in (None, 1):
        unsupported.append(f"speculative_eagle_topk={speculative_eagle_topk}")
    unsupported.extend(
        check_dfly_tp_divisibility(
            spec,
            num_attention_heads=draft_config.num_attention_heads,
            vocab_size=draft_config.vocab_size,
            tp_size=tp_size,
            check_ffn=True,
        )
    )
    if unsupported:
        raise ValueError(
            "HYV4 DFly serves BF16 or compressed-tensors FP8/W4A8/MXFP4 checkpoints "
            "with TP only, breakable or eager prefill, a BF16 KV cache and a "
            "draft that inherits the target's KV dtype and quantization. "
            "Unsupported: " + ", ".join(unsupported) + "."
        )


def _is_block_fp8_group(
    group: Mapping[str, Any], checkpoint_format: Optional[str]
) -> bool:
    # A group's own format wins; a mixed-precision checkpoint states it per group.
    act = group.get("input_activations")
    return (
        (group.get("format") or checkpoint_format) == _FP8_FORMAT
        and _matches(group.get("weights"), _FP8_BLOCK_WEIGHTS)
        and (
            _matches(act, _FP8_GROUP_ACTIVATIONS)
            or _matches(act, _FP8_TENSOR_ACTIVATIONS)
            or _matches(act, _FP8_TOKEN_ACTIVATIONS)
        )
    )


def _is_w4a8_int4_group(
    group: Mapping[str, Any], checkpoint_format: Optional[str]
) -> bool:
    act = group.get("input_activations")
    return (
        (group.get("format") or checkpoint_format) == _PACK_QUANTIZED_FORMAT
        and _matches(group.get("weights"), _W4A8_INT4_WEIGHTS)
        and isinstance(act, Mapping)
        and act.get("num_bits") == 8
        and act.get("type") in ("float", "int")
        and act.get("strategy") == "token"
        and act.get("symmetric") is True
        and act.get("dynamic") is True
    )


def _is_mxfp4_group(group: Mapping[str, Any], checkpoint_format: Optional[str]) -> bool:
    weights = group.get("weights")
    return (
        (group.get("format") or checkpoint_format) == _MXFP4_FORMAT
        and group.get("input_activations") is None
        and _matches(weights, _MXFP4_WEIGHTS)
        and weights.get("scale_dtype") in (None, "uint8", "torch.uint8")
    )


def _matches(args: Any, expected: dict) -> bool:
    return isinstance(args, Mapping) and all(
        args.get(k) == v for k, v in expected.items()
    )


def _kv_dtype(name: str) -> str:
    return "bfloat16" if name in _SUPPORTED_KV_CACHE_DTYPES else name


def _dfly_key(config: Any, name: str, default: Any = None) -> Any:
    # dfly_* keys are optional checkpoint fields, absent on non-DFly checkpoints.
    return copy.deepcopy(getattr(config, f"dfly_{name}", default))


def _is_int(value: Any) -> bool:
    return type(value) is int


def _target_layers(
    text_config, name, num_layers, *, layout: DFlyLayout
) -> tuple[int, ...]:
    layers = _dfly_key(text_config, name)
    if name == "target_index_layer" and _is_int(layers):
        layers = [layers] * num_layers
    n = text_config.num_hidden_layers
    start = 0 if layout.allow_layer0_sparse else 1
    if layout.allow_layer0_sparse:
        layers = tuple(layers or ())
    if (
        not isinstance(layers, (list, tuple))
        or len(layers) != num_layers
        or any(not _is_int(i) or not start <= i < n for i in layers)
    ):
        if layout.allow_layer0_sparse:
            kind = "kv" if name == "target_kv_layers" else "index"
            raise ValueError(f"DFly needs one target {kind} layer per draft layer")
        raise ValueError(
            f"HYV4 DFly dfly_{name} needs one target layer in [1, "
            f"{n}) per draft layer ({num_layers}), got {layers!r}"
        )
    if layout.allow_layer0_sparse and any(
        text_config.layer_types[i] != "deepseek_sparse_attention" for i in layers
    ):
        raise ValueError("DFly target layers must be sparse attention layers")
    return tuple(layers)
