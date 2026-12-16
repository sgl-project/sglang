from __future__ import annotations

import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral
from typing import Any, List, Optional, Tuple

import torch
import torch.nn.functional as F

from sglang.kernels.ops.sampling import argmax as sampling_argmax
from sglang.kernels.ops.sampling.topk import radix_topk
from sglang.kernels.ops.speculative.verify_sampling import (
    tree_speculative_sampling_target_only,
)
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.sampler import top_p_normalize_probs_torch
from sglang.srt.layers.sampling_renorm import (
    min_p_renorm_prob,
    top_k_renorm_prob,
    top_p_renorm_prob,
)
from sglang.srt.managers.req import Req
from sglang.srt.model_executor.runner_utils.pool import borrow_graph_pool
from sglang.srt.runtime_context import get_schedule, get_spec
from sglang.srt.sampling.penalties import uses_penalty
from sglang.srt.speculative.spec_utils import sample_simulated_acc_len
from sglang.srt.utils import is_cuda, is_npu

_is_cuda = is_cuda()
_is_npu = is_npu()

if _is_npu:
    from sgl_kernel_npu.operators import sampler as npu_sampler_ops

if _is_cuda:
    from sglang.kernels.ops.speculative.dflash_simulated_accept import (
        dflash_simulated_accept,
    )

DEFAULT_DFLASH_MASK_TOKEN = "<|MASK|>"
_DFLASH_ATTENTION_MODES = frozenset({"gqa", "mha", "mla"})

logger = logging.getLogger(__name__)

_FAST_MIXED_VERIFY_ENV = "SGLANG_OPT_DSV41_FAST_MIXED_VERIFY"
_fast_mixed_verify_cache: Optional[tuple[str, bool]] = None
_SOFTMAX_TEMP_CLS = None


def _fast_mixed_verify_on() -> bool:
    global _fast_mixed_verify_cache
    raw = os.environ.get(_FAST_MIXED_VERIFY_ENV, "0")
    if _fast_mixed_verify_cache is not None and _fast_mixed_verify_cache[0] == raw:
        return _fast_mixed_verify_cache[1]
    enabled = raw.strip().lower() in ("1", "true", "yes", "on")
    _fast_mixed_verify_cache = (raw, enabled)
    return enabled


def _reset_fast_mixed_verify_cache() -> None:
    global _fast_mixed_verify_cache
    _fast_mixed_verify_cache = None


def _get_softmax_temp():
    global _SOFTMAX_TEMP_CLS
    if _SOFTMAX_TEMP_CLS is None:
        from sglang.kernels.ops.speculative.dspark.dspark_accept import SoftmaxTemp

        _SOFTMAX_TEMP_CLS = SoftmaxTemp
    return _SOFTMAX_TEMP_CLS


_DFLASH_CHAIN_VERIFY_BUFFERS: dict[tuple[Optional[int], int], dict[str, Any]] = {}
# Buffers a growth replaced: a CUDA graph captured on them keeps writing there.
_DFLASH_CHAIN_VERIFY_RETIRED: list[dict[str, Any]] = []
_DFLASH_VERIFY_SKIP_CUSTOM_MASK_BACKENDS = frozenset(
    {
        "FlashInferAttnBackend",
        "FlashInferMLAAttnBackend",
        "FlashAttentionBackend",
        "TritonAttnBackend",
        "TRTLLMHAAttnBackend",
        "TRTLLMMLABackend",
        "XPUAttentionBackend",
    }
)


# DFlash does not run sampling verify on NPU, even where the op exists.
_DFLASH_SAMPLING_VERIFY_AVAILABLE = (
    tree_speculative_sampling_target_only is not None and not _is_npu
)


def is_dflash_sampling_verify_available() -> bool:
    return _DFLASH_SAMPLING_VERIFY_AVAILABLE


def _dflash_npu_top_k_top_p_renorm_prob(
    probs: torch.Tensor,
    *,
    top_ks: Optional[torch.Tensor] = None,
    top_ps: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    if not _is_npu or probs.device.type != "npu":
        return None
    try:
        import torch_npu
    except ImportError:
        return None
    if not hasattr(torch_npu, "npu_top_k_top_p"):
        return None

    from sglang.srt.hardware_backend.npu.utils import is_npu_op_supported

    if not is_npu_op_supported(npu_sampler_ops.top_k_top_p):
        return None

    logits = probs.log()
    npu_top_ps = (
        top_ps.reshape(-1).to(device=probs.device, dtype=probs.dtype)
        if top_ps is not None
        else None
    )
    npu_top_ks = (
        top_ks.reshape(-1).to(device=probs.device, dtype=torch.int32)
        if top_ks is not None
        else None
    )
    if npu_top_ks is not None and not bool(
        torch.all((npu_top_ks >= 1) & (npu_top_ks <= 1024)).item()
    ):
        return None
    filtered_logits = npu_sampler_ops.top_k_top_p(logits, npu_top_ps, npu_top_ks)
    return filtered_logits.softmax(dim=-1)


def _dflash_top_k_renorm_prob(
    probs: torch.Tensor,
    top_ks: torch.Tensor,
    *,
    graph_safe_no_sync: bool = False,
) -> torch.Tensor:
    if top_k_renorm_prob is not None:
        return top_k_renorm_prob(probs, top_ks)

    if not graph_safe_no_sync and probs.device.type != "cpu":
        npu_probs = _dflash_npu_top_k_top_p_renorm_prob(probs, top_ks=top_ks)
        if npu_probs is not None:
            return npu_probs

    vocab_size = probs.shape[-1]
    top_ks = top_ks.reshape(-1).to(device=probs.device, dtype=torch.int64)
    top_ks = torch.where(top_ks > 0, top_ks.clamp(max=vocab_size), vocab_size)
    if graph_safe_no_sync:
        sorted_probs = probs.sort(dim=-1, descending=True).values
    else:
        sorted_probs = probs.topk(int(top_ks.max().item()), dim=-1).values
    pivot = sorted_probs.gather(1, (top_ks - 1)[:, None])
    kept = probs.masked_fill(probs < pivot, 0.0)
    return kept / kept.sum(dim=-1, keepdim=True).clamp_min(1e-30)


def _dflash_top_p_renorm_prob(
    probs: torch.Tensor,
    top_ps: torch.Tensor,
    *,
    graph_safe_no_sync: bool = False,
) -> torch.Tensor:
    if top_p_renorm_prob is not None:
        return top_p_renorm_prob(probs, top_ps)
    if not graph_safe_no_sync and probs.device.type != "cpu":
        npu_probs = _dflash_npu_top_k_top_p_renorm_prob(probs, top_ps=top_ps)
        if npu_probs is not None:
            return npu_probs
    if graph_safe_no_sync:
        probs_sort, probs_idx = probs.sort(dim=-1, descending=True)
        probs_sum = torch.cumsum(probs_sort, dim=-1)
        probs_sort = probs_sort.masked_fill(
            (probs_sum - probs_sort) > top_ps.reshape(-1, 1), 0.0
        )
        probs_sort = probs_sort / probs_sort.sum(dim=-1, keepdim=True).clamp_min(1e-30)
        return torch.zeros_like(probs_sort).scatter_(-1, probs_idx, probs_sort)
    return top_p_normalize_probs_torch(probs, top_ps)


def dflash_draft_cell_size_per_token(
    *,
    draft_model_config: Any,
    draft_num_layers: int,
    draft_kv_cache_dtype: torch.dtype,
    tp_size: int,
) -> int:
    """Exact bytes/token of the DFLASH draft KV pool."""
    if draft_num_layers <= 0:
        return 0
    from sglang.srt.configs.model_config import AttentionArch

    dtype_size = torch._utils._element_size(draft_kv_cache_dtype)
    if getattr(draft_model_config, "attention_arch", None) == AttentionArch.MLA:
        from sglang.srt.mem_cache.kv_cache_configurator import (
            calculate_mla_kv_cache_dim,
        )

        # One latent row per token, replicated across TP ranks.
        kv_dim = calculate_mla_kv_cache_dim(
            model_config=draft_model_config, kv_cache_dtype=draft_kv_cache_dtype
        )
        return int(kv_dim * int(draft_num_layers) * dtype_size)
    num_kv_heads = draft_model_config.get_num_kv_heads(tp_size)
    kv_dim_per_head = draft_model_config.head_dim + draft_model_config.v_head_dim
    return int(num_kv_heads * kv_dim_per_head * int(draft_num_layers) * dtype_size)


def scale_kv_cell_size_per_token_for_dflash(
    *,
    target_cell_size_per_token: int,
    target_num_layers: int,
    draft_num_layers: int,
    draft_cell_size_per_token: Optional[int] = None,
) -> int:
    """Compute bytes/token budget for combined target+draft KV pools (DFLASH).

    DFLASH runs a separate draft runner with its own KV pool. The target runner's
    token capacity must fit both pools in aggregate.

    Returns:
        Approximate per-token bytes for (target KV + draft KV), expressed as a
        scaled version of `target_cell_size_per_token`, unless an explicit
        `draft_cell_size_per_token` is provided (in which case we sum them).
    """
    if target_cell_size_per_token <= 0:
        raise ValueError(
            "target_cell_size_per_token must be positive, "
            f"got {target_cell_size_per_token}."
        )

    if draft_cell_size_per_token is not None:
        draft_cell_size_per_token = int(draft_cell_size_per_token)
        if draft_cell_size_per_token <= 0:
            raise ValueError(
                "draft_cell_size_per_token must be positive when provided, "
                f"got {draft_cell_size_per_token}."
            )
        return int(target_cell_size_per_token) + int(draft_cell_size_per_token)

    if target_num_layers <= 0 or draft_num_layers <= 0:
        return int(target_cell_size_per_token)

    total_layers = int(target_num_layers) + int(draft_num_layers)
    return (
        int(target_cell_size_per_token) * int(total_layers) + int(target_num_layers) - 1
    ) // int(target_num_layers)


def resolve_dflash_verify_mask_policy(attn_backend: Any) -> tuple[str, bool]:
    from sglang.srt.model_executor.forward_mode import ForwardMode

    backend = attn_backend.resolve(ForwardMode.TARGET_VERIFY)
    backend_name = type(backend).__name__
    return backend_name, (backend_name not in _DFLASH_VERIFY_SKIP_CUSTOM_MASK_BACKENDS)


def _get_or_create_chain_verify_buffers(
    *,
    bs: int,
    draft_token_num: int,
    device: torch.device,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]:
    dev = torch.device(device)
    dev_idx = (
        torch.cuda.current_device()
        if (dev.type == "cuda" and dev.index is None)
        else dev.index
    )
    key = (dev_idx, int(draft_token_num))
    cached = _DFLASH_CHAIN_VERIFY_BUFFERS.get(key)
    cap_bs = 0 if cached is None else int(cached["cap_bs"])
    if cap_bs < bs:
        if cached is not None:
            _DFLASH_CHAIN_VERIFY_RETIRED.append(cached)
        new_cap = max(int(bs), cap_bs * 2 if cap_bs > 0 else int(bs))
        retrieve_index = torch.arange(
            new_cap * draft_token_num, dtype=torch.int64, device=device
        ).view(new_cap, draft_token_num)
        row_next = torch.arange(
            1, draft_token_num + 1, dtype=torch.int64, device=device
        )
        row_next[-1] = -1
        retrieve_next_token = row_next.unsqueeze(0).expand(new_cap, -1).clone()
        retrieve_next_sibling = torch.full(
            (new_cap, draft_token_num), -1, dtype=torch.int64, device=device
        )
        # The accept kernel skips rows with no verify candidates (padded graph
        # rows); zeros keep their first-use slots in range for the bonus gather.
        predicts = torch.zeros(
            (new_cap * draft_token_num,), dtype=torch.int32, device=device
        )
        accept_index = torch.zeros(
            (new_cap, draft_token_num), dtype=torch.int32, device=device
        )
        accept_token_num = torch.zeros((new_cap,), dtype=torch.int32, device=device)
        cached = {
            "cap_bs": int(new_cap),
            "retrieve_index": retrieve_index,
            "retrieve_next_token": retrieve_next_token,
            "retrieve_next_sibling": retrieve_next_sibling,
            "predicts": predicts,
            "accept_index": accept_index,
            "accept_token_num": accept_token_num,
        }
        _DFLASH_CHAIN_VERIFY_BUFFERS[key] = cached

    assert cached is not None
    retrieve_index = cached["retrieve_index"][:bs]
    retrieve_next_token = cached["retrieve_next_token"][:bs]
    retrieve_next_sibling = cached["retrieve_next_sibling"][:bs]
    predicts = cached["predicts"][: bs * draft_token_num]
    accept_index = cached["accept_index"][:bs]
    accept_token_num = cached["accept_token_num"][:bs]
    return (
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        predicts,
        accept_index,
        accept_token_num,
    )


def prewarm_chain_verify_buffers(
    *,
    max_bs: int,
    verify_num_draft_tokens: int,
    device: torch.device,
) -> None:
    """Pre-allocate persistent chain-verify scratch up to ``max_bs`` outside CUDA
    graph capture so capturing smaller buckets before larger ones never resizes."""
    max_bs = int(max_bs)
    stride = int(verify_num_draft_tokens)
    if max_bs <= 0 or stride <= 0:
        return
    dev = torch.device(device)
    _get_or_create_chain_verify_buffers(bs=max_bs, draft_token_num=stride, device=dev)
    if stride > 1:
        _get_or_create_chain_verify_buffers(
            bs=max_bs, draft_token_num=stride - 1, device=dev
        )


def build_target_layer_ids(num_target_layers: int, num_draft_layers: int) -> List[int]:
    """Select target layer indices used to build DFlash context features.

    Args:
        num_target_layers: Number of transformer layers in the runtime target model.
        num_draft_layers: Number of layers in the DFlash draft model.

    Returns:
        A list of 0-based target layer indices of length `num_draft_layers`.

    Notes:
        - DFlash uses hidden states after each selected target layer (HF-style).
        - SGLang captures "before layer i", so the model hook will typically add +1
          when mapping to capture points.
    """
    if num_target_layers <= 0:
        raise ValueError(
            f"num_target_layers must be positive, got {num_target_layers}."
        )
    if num_draft_layers <= 0:
        raise ValueError(f"num_draft_layers must be positive, got {num_draft_layers}.")

    if num_draft_layers == 1:
        return [num_target_layers // 2]

    start = 1
    end = num_target_layers - 3
    if end < start:
        raise ValueError(
            "DFlash layer selection requires num_target_layers >= 4. "
            f"Got num_target_layers={num_target_layers}."
        )

    span = end - start
    return [
        int(round(start + (i * span) / (num_draft_layers - 1)))
        for i in range(num_draft_layers)
    ]


def get_dflash_layer_types(config: Any) -> Optional[Sequence[str]]:
    text_config = _get_text_config(config)
    layer_types = _cfg_get(text_config, "layer_types", _cfg_get(config, "layer_types"))
    if layer_types is None:
        return None
    if isinstance(layer_types, str) or not isinstance(layer_types, Sequence):
        raise ValueError(
            "DFLASH config.layer_types must be a sequence of attention type strings."
        )
    return layer_types


def get_dflash_attention_sliding_window_size(config: Any) -> Optional[int]:
    layer_types = get_dflash_layer_types(config)
    if layer_types is None or "sliding_attention" not in layer_types:
        return None

    text_config = _get_text_config(config)
    sliding_window = _cfg_get(
        text_config, "sliding_window", _cfg_get(config, "sliding_window")
    )
    if sliding_window is None and is_nemotron_35_draft_config(config):
        sliding_window = _get_dflash_config(config).get("swa_window_size")
    if sliding_window is None:
        raise ValueError(
            "DFLASH sliding_attention layers require config.sliding_window."
        )

    # HF sliding windows include the current token; SGLang stores window_left.
    return int(sliding_window) - 1


def dflash_draft_window_pages(draft_hf_config: Any, *, page_size: int) -> int:
    """Trailing pages of draft KV a sliding-window-only DFLASH/DSPARK draft
    reads; 0 when any draft layer attends to the whole prompt, so a PD sender
    must ship every draft page."""
    layer_types = get_dflash_layer_types(draft_hf_config)
    if not layer_types or any(t != "sliding_attention" for t in layer_types):
        return 0
    window = get_dflash_attention_sliding_window_size(draft_hf_config)
    # Two spare pages cover the partial last page and draft queries placed
    # at or before the last prompt token.
    return -(-window // page_size) + 2


def _cfg_get(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, dict):
        return config.get(key, default)
    return getattr(config, key, default)


def _get_text_config(config: Any) -> Any:
    if config is None:
        return None
    if isinstance(config, dict):
        return config.get("text_config", config)
    text_config = getattr(config, "text_config", None)
    if text_config is not None:
        return text_config
    get_text_config = getattr(config, "get_text_config", None)
    if callable(get_text_config):
        try:
            resolved = get_text_config()
            if resolved is not None:
                return resolved
        except TypeError:
            pass
    return config


def _get_dflash_config(config: Any) -> dict:
    if isinstance(config, dict):
        cfg = config.get("dflash_config", None)
    else:
        cfg = getattr(config, "dflash_config", None)
    if cfg is None:
        return {}
    if isinstance(cfg, dict):
        return cfg

    try:
        return dict(cfg)
    except Exception:
        return {}


def is_nemotron_35_draft_config(config: Any) -> bool:
    """Identify the published Nemotron 3.5 DFlash/DSpark draft layout.

    Keep the non-anchor query layout and checkpoint-local vocabulary modules
    scoped to this structurally distinct family instead of changing every
    DFlash/DSpark checkpoint that happens to expose one of these fields.
    """
    architectures = _cfg_get(config, "architectures", None) or []
    if not {"DFlashDraftModel", "Qwen3DSparkModel"}.intersection(architectures):
        return False
    if not bool(_cfg_get(config, "has_embed_tokens", False)):
        return False
    if bool(_cfg_get(config, "has_lm_head", False)):
        return False

    quant_config = _cfg_get(config, "quantization_config", None) or {}
    if _cfg_get(quant_config, "quant_algo", None) != "W4A16_NVFP4":
        return False

    dflash_config = _get_dflash_config(config)
    target_layer_ids = dflash_config.get(
        "target_layer_ids", _cfg_get(config, "target_layer_ids", None)
    )
    aux_layer_ids = _cfg_get(config, "eagle_aux_hidden_state_layer_ids", None)
    if not target_layer_ids or not aux_layer_ids:
        return False
    if len(target_layer_ids) != len(aux_layer_ids):
        return False
    if any(
        int(target) + 1 != int(aux)
        for target, aux in zip(target_layer_ids, aux_layer_ids)
    ):
        return False

    sample_from_anchor = dflash_config.get(
        "sample_from_anchor", _cfg_get(config, "sample_from_anchor", True)
    )
    return sample_from_anchor is False


def _parse_optional_int(
    value: Any,
    *,
    field_name: str,
    min_value: Optional[int] = None,
) -> Optional[int]:
    if value is None:
        return None
    try:
        parsed = int(value)
    except Exception as e:
        raise ValueError(f"Invalid {field_name}={value!r}.") from e
    if min_value is not None and parsed < int(min_value):
        comparator = "positive" if int(min_value) == 1 else f">= {int(min_value)}"
        raise ValueError(f"{field_name} must be {comparator}, got {parsed}.")
    return parsed


def _parse_dflash_is_mla(dflash_cfg: dict, num_hidden_layers: Optional[int]) -> bool:
    # SpecForge exports attention_mode; forks that mix modes list attention_modes.
    if "attention_mode" in dflash_cfg and "attention_modes" in dflash_cfg:
        raise ValueError(
            "DFLASH dflash_config sets both attention_mode and attention_modes; "
            "set only one."
        )
    raw_modes = dflash_cfg.get("attention_modes")
    if raw_modes is None:
        raw_modes = [dflash_cfg.get("attention_mode", "gqa")]
    elif not isinstance(raw_modes, (list, tuple)) or len(raw_modes) != (
        num_hidden_layers
    ):
        raise ValueError(
            "DFLASH dflash_config.attention_modes must list one mode per draft "
            f"layer (num_hidden_layers={num_hidden_layers}), got {raw_modes!r}."
        )

    modes = {str(mode).lower() for mode in raw_modes}
    unsupported = modes - _DFLASH_ATTENTION_MODES
    if unsupported:
        raise ValueError(
            f"DFLASH draft attention mode(s) {sorted(unsupported)} are not "
            f"supported; expected one of {sorted(_DFLASH_ATTENTION_MODES)}."
        )
    if "mla" not in modes:
        return False
    # The draft KV pool has a single per-layer row layout.
    if modes != {"mla"}:
        raise ValueError(
            "DFLASH drafts that mix mla with gqa/mha layers are not supported, "
            f"got attention modes {list(raw_modes)}."
        )
    return True


# The served MLA layer reinterprets any RoPE scaling as DeepSeek YaRN.
_DFLASH_MLA_ROPE_TYPES = frozenset({"default", "yarn", "deepseek_yarn"})


def validate_dflash_mla_draft_config(draft_hf_config: Any) -> None:
    text_config = _get_text_config(draft_hf_config)
    required = ("kv_lora_rank", "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim")
    missing = [name for name in required if _cfg_get(text_config, name) is None]
    if missing:
        raise ValueError(f"DFLASH mla draft config is missing {missing}.")
    if _cfg_get(text_config, "attention_bias", False):
        raise ValueError("DFLASH mla drafts do not support attention_bias.")
    rope = (
        _cfg_get(text_config, "rope_parameters")
        or _cfg_get(text_config, "rope_scaling")
        or {}
    )
    rope_type = rope.get("rope_type", rope.get("type", "default"))
    if rope_type not in _DFLASH_MLA_ROPE_TYPES:
        raise ValueError(
            f"DFLASH mla drafts support rope_type in {sorted(_DFLASH_MLA_ROPE_TYPES)}, "
            f"got {rope_type!r}."
        )


def mla_draft_compact_window_narrows(
    *, dcp_size: int, page_size: int, megakernel: bool
) -> bool:
    return (
        megakernel
        # dcp_size must divide page_size so each compact slot keeps its owner.
        and (dcp_size == 1 or page_size % dcp_size == 0)
        and not envs.SGLANG_DISABLE_DFLASH_COMPACT_SWA_WINDOW.get()
    )


def resolve_mla_draft_compact_window(
    draft_hf_config: Any,
    *,
    window_size: int,
    dcp_size: int,
    page_size: int = 1,
    megakernel: bool = False,
) -> Optional[int]:
    """The ``--speculative-draft-window-size`` an MLA draft keeps on trtllm_mla
    or cutedsl_mla, or None to serve the draft without the compact table."""
    layer_types = get_dflash_layer_types(draft_hf_config)
    if layer_types is not None and "sliding_attention" in layer_types:
        if any(layer_type != "sliding_attention" for layer_type in layer_types):
            raise ValueError(
                "--speculative-draft-window-size with an MLA draft that mixes "
                "full and sliding_attention layers is not supported on trtllm_mla "
                "or cutedsl_mla: the compact draft table would narrow the full "
                f"layers, and the native window cannot read it (layer_types="
                f"{list(layer_types)})."
            )
        window_left = get_dflash_attention_sliding_window_size(draft_hf_config)
        if window_left > window_size:
            if mla_draft_compact_window_narrows(
                dcp_size=dcp_size, page_size=page_size, megakernel=megakernel
            ):
                return window_size
            raise ValueError(
                f"--speculative-draft-window-size {window_size} is narrower than "
                f"the draft's own sliding window (window_left={window_left}); "
                "trtllm_mla and cutedsl_mla apply the draft's window and cannot "
                "narrow it. Use a window size >= window_left or drop the flag."
            )
        return None
    if dcp_size > 1:
        raise ValueError(
            "--speculative-draft-window-size with a full-attention MLA draft is "
            "not supported under --dcp-size > 1: the compact draft table starts "
            "on a page boundary, but the DCP page table walks pages of "
            f"page_size * dcp_size positions (dcp_size={dcp_size})."
        )
    return window_size


@dataclass(frozen=True)
class DFlashDraftConfig:
    num_hidden_layers: Optional[int]
    num_target_layers: Optional[int]
    block_size: Optional[int]
    conv_kernel_size: int
    conv_group_size: int
    selector_rank: int
    selector_top_k: int
    output_multiplier: float
    final_logit_softcapping: Optional[float]
    target_layer_ids: Optional[List[int]]
    mask_token: str
    mask_token_id: Optional[int]
    projector_type: Optional[str]
    shift_label: Optional[bool]
    pure_draft_prefix_len: Optional[int]
    gru_hidden_dim: Optional[int]
    emb_dim: Optional[int]
    attention_sink_bias: bool = False
    attention_value_scale: Optional[float] = None
    is_mla: bool = False
    corrector: Optional[dict] = None

    @property
    def is_domino(self) -> bool:
        return self.projector_type == "domino"

    def require_num_layers(self) -> int:
        if self.num_hidden_layers is None:
            raise ValueError(
                "DFLASH requires draft num_hidden_layers in config. "
                "Got config without num_hidden_layers."
            )
        return int(self.num_hidden_layers)

    def resolve_block_size(self, *, default: Optional[int] = None) -> Optional[int]:
        return self.block_size if self.block_size is not None else default

    def resolve_target_layer_ids(
        self,
        *,
        target_num_layers: int,
        draft_num_layers: Optional[int] = None,
    ) -> List[int]:
        target_num_layers = int(target_num_layers)
        if target_num_layers <= 0:
            raise ValueError(
                f"target_num_layers must be positive, got {target_num_layers}."
            )

        if self.target_layer_ids is None:
            if draft_num_layers is None:
                draft_num_layers = self.require_num_layers()
            return build_target_layer_ids(target_num_layers, int(draft_num_layers))

        resolved = list(self.target_layer_ids)
        if len(resolved) <= 0:
            raise ValueError(
                "DFLASH dflash_config.target_layer_ids must be non-empty. "
                f"Got len(target_layer_ids)={len(resolved)}."
            )
        for idx, val in enumerate(resolved):
            if val < 0 or val >= target_num_layers:
                raise ValueError(
                    "DFLASH target_layer_ids contains an out-of-range layer id. "
                    f"target_layer_ids[{idx}]={val}, target_num_layers={target_num_layers}."
                )
        return resolved


def _parse_domino_corrector(config: dict) -> dict:
    corrector = config.get("corrector")
    dimensions = ("d_model", "layers", "heads", "context_window")
    if not isinstance(corrector, dict) or set(corrector) != {
        *dimensions,
        "context_attention",
    }:
        raise ValueError(
            "DFLASH transformer corrector requires d_model, layers, heads, "
            "context_window and context_attention."
        )
    for key in dimensions:
        value = corrector[key]
        if type(value) is not int or value < 1:
            raise ValueError(f"DFLASH corrector.{key} must be a positive integer.")
    if corrector["d_model"] % (2 * corrector["heads"]):
        raise ValueError("DFLASH corrector requires an even rotary dimension per head.")
    if corrector["context_attention"] is not True:
        raise ValueError(
            "DFLASH transformer corrector requires context_attention=true."
        )
    if (
        config.get("layer_fusion") is not None
        or config.get("layer_fusion_tap_norm") not in (None, "none")
        or config.get("context_kv") not in (None, "shared")
    ):
        raise ValueError("DFLASH transformer corrector requires shared target context.")
    return corrector


def parse_dflash_draft_config(*, draft_hf_config: Any) -> DFlashDraftConfig:
    """Parse and validate DFLASH draft config fields from HF config/dict."""
    dflash_cfg = _get_dflash_config(draft_hf_config)
    draft_text_config = _get_text_config(draft_hf_config)

    num_hidden_layers = _parse_optional_int(
        _cfg_get(draft_text_config, "num_hidden_layers", None),
        field_name="DFLASH draft num_hidden_layers",
        min_value=1,
    )
    raw_num_target_layers = dflash_cfg.get(
        "num_target_layers",
        _cfg_get(draft_hf_config, "num_target_layers", None),
    )
    num_target_layers = _parse_optional_int(
        raw_num_target_layers,
        field_name="DFLASH draft num_target_layers",
        min_value=1,
    )

    # Keep support for current checkpoints where block_size is top-level.
    raw_block_size = dflash_cfg.get(
        "block_size",
        _cfg_get(draft_hf_config, "block_size", None),
    )
    block_size = _parse_optional_int(
        raw_block_size,
        field_name="DFLASH block_size",
        min_value=1,
    )

    conv_kernel_size = _parse_optional_int(
        dflash_cfg.get("conv_kernel_size", 0),
        field_name="DFLASH conv_kernel_size",
        min_value=0,
    )
    conv_group_size = _parse_optional_int(
        dflash_cfg.get("conv_group_size", 0),
        field_name="DFLASH conv_group_size",
        min_value=0,
    )
    if bool(conv_kernel_size) != bool(conv_group_size):
        raise ValueError(
            "DFLASH grouped convolution needs conv_kernel_size and conv_group_size "
            f"together. Got conv_kernel_size={conv_kernel_size}, "
            f"conv_group_size={conv_group_size}."
        )
    selector_rank = _parse_optional_int(
        dflash_cfg.get("selector_rank", 0),
        field_name="DFLASH selector rank",
        min_value=0,
    )
    selector_top_k = _parse_optional_int(
        dflash_cfg.get("selector_top_k", 0),
        field_name="DFLASH selector top_k",
        min_value=0,
    )
    if bool(selector_rank) != bool(selector_top_k):
        raise ValueError(
            "DFLASH selector needs rank and top_k together. "
            f"Got rank={selector_rank}, top_k={selector_top_k}."
        )

    output_multiplier = float(dflash_cfg.get("output_multiplier", 1.0))
    if output_multiplier <= 0:
        raise ValueError("DFLASH output_multiplier must be positive.")
    softcap = float(dflash_cfg.get("final_logit_softcapping") or 0.0)
    final_logit_softcapping = softcap if softcap > 0 else None

    layer_ids = dflash_cfg.get(
        "target_layer_ids",
        _cfg_get(draft_hf_config, "target_layer_ids", None),
    )
    parsed_target_layer_ids: Optional[List[int]]
    if layer_ids is None:
        parsed_target_layer_ids = None
    else:
        if not isinstance(layer_ids, (list, tuple)):
            raise ValueError(
                "DFLASH dflash_config.target_layer_ids must be a list of ints, "
                f"got type={type(layer_ids).__name__}."
            )
        parsed_target_layer_ids = [int(x) for x in layer_ids]
        if len(parsed_target_layer_ids) <= 0:
            raise ValueError(
                "DFLASH dflash_config.target_layer_ids must be non-empty. "
                f"Got len(target_layer_ids)={len(parsed_target_layer_ids)}."
            )

    mask_token = dflash_cfg.get(
        "mask_token", _cfg_get(draft_hf_config, "mask_token", None)
    )
    if mask_token is None:
        mask_token = DEFAULT_DFLASH_MASK_TOKEN
    if not isinstance(mask_token, str) or not mask_token:
        raise ValueError(
            "DFLASH dflash_config.mask_token must be a non-empty string, "
            f"got {mask_token!r}."
        )

    mask_token_id = dflash_cfg.get(
        "mask_token_id", _cfg_get(draft_hf_config, "mask_token_id", None)
    )
    if mask_token_id is not None:
        if not isinstance(mask_token_id, Integral) or isinstance(mask_token_id, bool):
            raise ValueError(
                "DFLASH dflash_config.mask_token_id must be an integer, "
                f"got {mask_token_id!r} (type={type(mask_token_id).__name__})."
            )
        mask_token_id = int(mask_token_id)
        if mask_token_id < 0:
            raise ValueError(
                "DFLASH dflash_config.mask_token_id must be non-negative, "
                f"got {mask_token_id}."
            )

    # MiMo DFlash draft extras: per-head attention sink bias and V value scale.
    raw_attention_sink_bias = dflash_cfg.get("attention_sink_bias", False)
    if not isinstance(raw_attention_sink_bias, bool):
        raise ValueError(
            "DFLASH dflash_config.attention_sink_bias must be a bool, "
            f"got {raw_attention_sink_bias!r} (type={type(raw_attention_sink_bias).__name__})."
        )
    attention_sink_bias = bool(raw_attention_sink_bias)

    raw_attention_value_scale = dflash_cfg.get("attention_value_scale", None)
    if raw_attention_value_scale is None:
        attention_value_scale: Optional[float] = None
    else:
        if isinstance(raw_attention_value_scale, bool) or not isinstance(
            raw_attention_value_scale, (int, float)
        ):
            raise ValueError(
                "DFLASH dflash_config.attention_value_scale must be int|float|None, "
                f"got {raw_attention_value_scale!r} "
                f"(type={type(raw_attention_value_scale).__name__})."
            )
        attention_value_scale = float(raw_attention_value_scale)

    is_mla = _parse_dflash_is_mla(dflash_cfg, num_hidden_layers)
    if is_mla and (attention_sink_bias or attention_value_scale is not None):
        raise ValueError(
            "DFLASH mla drafts support neither attention_sink_bias nor "
            "attention_value_scale."
        )

    projector_type = dflash_cfg.get(
        "projector_type", _cfg_get(draft_hf_config, "projector_type", None)
    )
    shift_label = None
    pure_draft_prefix_len = None
    gru_hidden_dim = None
    emb_dim = None
    corrector = None
    conditional_head = dflash_cfg.get("conditional_head", "gru")
    if projector_type == "domino":
        shift_label = dflash_cfg.get(
            "shift_label", _cfg_get(draft_hf_config, "shift_label", None)
        )
        pure_draft_prefix_len = _parse_optional_int(
            dflash_cfg.get(
                "pure_draft_prefix_len",
                _cfg_get(draft_hf_config, "pure_draft_prefix_len", None),
            ),
            field_name="DFLASH Domino pure_draft_prefix_len",
            min_value=0,
        )
        gru_hidden_dim = _parse_optional_int(
            dflash_cfg.get(
                "gru_hidden_dim", _cfg_get(draft_hf_config, "gru_hidden_dim", None)
            ),
            field_name="DFLASH Domino gru_hidden_dim",
            min_value=1,
        )
        nested_emb_dim = _parse_optional_int(
            dflash_cfg.get("emb_dim", None),
            field_name="DFLASH Domino dflash_config.emb_dim",
            min_value=1,
        )
        top_level_emb_dim = _parse_optional_int(
            _cfg_get(draft_hf_config, "emb_dim", None),
            field_name="DFLASH Domino top-level emb_dim",
            min_value=1,
        )
        if (
            nested_emb_dim is not None
            and top_level_emb_dim is not None
            and nested_emb_dim != top_level_emb_dim
        ):
            raise ValueError(
                "DFLASH Domino emb_dim differs between dflash_config and the "
                f"top-level config: {nested_emb_dim} != {top_level_emb_dim}."
            )
        emb_dim = nested_emb_dim if nested_emb_dim is not None else top_level_emb_dim

        if not isinstance(shift_label, bool):
            raise ValueError(
                "DFLASH Domino requires dflash_config.shift_label to be a bool, "
                f"got {shift_label!r}."
            )
        if conditional_head == "transformer":
            corrector = _parse_domino_corrector(dflash_cfg)
            if shift_label or pure_draft_prefix_len is None:
                raise ValueError(
                    "DFLASH transformer corrector requires shift_label=false and "
                    "a non-negative pure_draft_prefix_len."
                )
            if gru_hidden_dim is not None or selector_rank:
                raise ValueError(
                    "DFLASH transformer corrector replaces the GRU and selector."
                )
            if output_multiplier != 1.0 or final_logit_softcapping is not None:
                raise ValueError(
                    "DFLASH transformer corrector requires unscaled LM head logits."
                )
        elif conditional_head == "gru":
            if pure_draft_prefix_len != 1:
                raise ValueError(
                    "DFLASH Domino GRU requires pure_draft_prefix_len=1, "
                    f"got {pure_draft_prefix_len!r}."
                )
            if gru_hidden_dim is None:
                raise ValueError("DFLASH Domino requires dflash_config.gru_hidden_dim.")
        else:
            raise ValueError(
                f"Unsupported DFLASH Domino conditional_head={conditional_head!r}."
            )
        if emb_dim is None:
            raise ValueError("DFLASH Domino requires dflash_config.emb_dim.")
        if block_size is not None and block_size <= 1:
            raise ValueError(
                f"DFLASH Domino requires block_size > 1, got {block_size}."
            )

    if corrector is None and (
        "corrector" in dflash_cfg or conditional_head == "transformer"
    ):
        raise ValueError("DFLASH corrector requires a Domino transformer head.")

    return DFlashDraftConfig(
        num_hidden_layers=num_hidden_layers,
        num_target_layers=num_target_layers,
        block_size=block_size,
        conv_kernel_size=conv_kernel_size,
        conv_group_size=conv_group_size,
        selector_rank=selector_rank,
        selector_top_k=selector_top_k,
        output_multiplier=output_multiplier,
        final_logit_softcapping=final_logit_softcapping,
        target_layer_ids=parsed_target_layer_ids,
        mask_token=mask_token,
        mask_token_id=mask_token_id,
        projector_type=projector_type,
        shift_label=shift_label,
        pure_draft_prefix_len=pure_draft_prefix_len,
        gru_hidden_dim=gru_hidden_dim,
        emb_dim=emb_dim,
        attention_sink_bias=attention_sink_bias,
        attention_value_scale=attention_value_scale,
        is_mla=is_mla,
        corrector=corrector,
    )


# is_floating_point() is True for fp8; list dtypes explicitly.
_DENSE_HEAD_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def is_dense_head_weight(weight: Any) -> bool:
    """Whether an lm_head weight can be read as a plain matrix. A quantized head
    stores packed values, which a dense matmul would read as if they were
    activations."""
    return weight is not None and weight.dtype in _DENSE_HEAD_DTYPES


def can_dflash_slice_qkv_weight(qkv_proj: Any) -> Tuple[bool, str]:
    """Validate whether DFlash can slice KV weights from a fused QKV linear layer."""
    quant_method = getattr(qkv_proj, "quant_method", None)
    if not isinstance(quant_method, UnquantizedLinearMethod):
        return (
            False,
            "quantized qkv_proj is not supported for this path "
            f"(quant_method={type(quant_method).__name__})",
        )
    if not hasattr(qkv_proj, "weight"):
        return False, "qkv weight tensor is missing"
    return True, ""


def can_dflash_use_fused_qkv_proj(qkv_proj: Any) -> Tuple[bool, str]:
    """Validate whether a QKV layer is eligible for DFlash fused KV materialization."""
    eligible, reason = can_dflash_slice_qkv_weight(qkv_proj)
    if not eligible:
        return False, reason
    if getattr(qkv_proj, "bias", None) is not None:
        return False, "qkv bias is not supported for fused KV path"
    return True, ""


def apply_dflash_simulated_acceptance(
    *,
    candidates: torch.Tensor,
    target_predict: Optional[torch.Tensor],
    num_correct_drafts: torch.Tensor,
    accept_lens: torch.Tensor,
    bonus_tokens: torch.Tensor,
    accept_tokens: torch.Tensor,
    simulate_acc_len: float,
    simulate_acc_method: str,
    simulate_acc_token_mode: str,
    next_token_logits: Optional[torch.Tensor] = None,
    fixed_token_id: int = 100,
    generator: Optional[torch.Generator] = None,
    prefix_lens: Optional[torch.Tensor] = None,
    new_seq_lens: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Forces the DFlash acceptance length (SGLANG_SIMULATE_ACC_LEN benchmark knob).
    ``next_token_logits`` gives the target argmax when ``target_predict`` is None.
    Returns ``new_seq_lens`` if it was rewritten from the forced lengths, else None."""
    bs, block_size = candidates.shape
    real_draft_tokens = simulate_acc_token_mode == "real-draft-token"

    # sample_simulated_acc_len clamps to [1, block_size].
    forced_num_accept_tokens = sample_simulated_acc_len(
        simulate_acc_len, simulate_acc_method, block_size, generator=generator
    )
    forced_num_correct_drafts = forced_num_accept_tokens - 1

    target_bonus_tokens = None
    if real_draft_tokens and target_predict is None:
        # The sampling and selector branches do not materialize the target
        # argmax; only the forced row of each request is read.
        vocab_size = next_token_logits.shape[-1]
        target_bonus_tokens = sampling_argmax(
            next_token_logits.view(bs, block_size, vocab_size)[
                :, forced_num_correct_drafts
            ]
        )
    elif real_draft_tokens:
        target_bonus_tokens = target_predict[:, forced_num_correct_drafts]

    if _is_cuda and candidates.is_cuda:
        dflash_simulated_accept(
            candidates=candidates,
            target_bonus_tokens=target_bonus_tokens,
            forced_num_accept_tokens=forced_num_accept_tokens,
            num_correct_drafts_out=num_correct_drafts,
            num_accept_tokens_out=accept_lens,
            bonus_tokens_out=bonus_tokens,
            out_tokens=accept_tokens,
            fixed_token=fixed_token_id,
            prefix_lens=prefix_lens,
            new_seq_lens_out=new_seq_lens,
        )
        return new_seq_lens

    num_correct_drafts.fill_(forced_num_correct_drafts)
    accept_lens.fill_(forced_num_accept_tokens)

    if not real_draft_tokens:
        bonus_tokens.fill_(fixed_token_id)
        accept_tokens.fill_(fixed_token_id)
        return None

    accept_tokens.zero_()
    if forced_num_correct_drafts > 0:
        accept_tokens[:, :forced_num_correct_drafts].copy_(
            candidates[:, 1:forced_num_accept_tokens]
        )
    bonus_tokens.copy_(target_bonus_tokens.to(dtype=bonus_tokens.dtype))
    accept_tokens[:, forced_num_correct_drafts].copy_(
        bonus_tokens.to(dtype=accept_tokens.dtype)
    )
    return None


def compute_dflash_sampling_correct_drafts_and_bonus(
    *,
    candidates: torch.Tensor,
    next_token_logits: torch.Tensor,
    sampling_info: Any,
    max_top_k: Optional[int] = None,
    uniform_top_k_value: Optional[int] = None,
    threshold_single: Optional[float] = None,
    threshold_acc: Optional[float] = None,
    uniform_samples: Optional[torch.Tensor] = None,
    uniform_samples_for_final_sampling: Optional[torch.Tensor] = None,
    use_sparse_topk: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute DFlash accept lengths and bonus tokens for non-greedy sampling.

    This is a chain-specialized variant of speculative target-only verification:
      - DFlash proposals are linear (topk == 1), so each verify level has at most one candidate.
      - When a candidate is rejected at a level, the final token is sampled from
        `relu(q - p)` where `p` has only the rejected candidate mass.
    """
    if not _DFLASH_SAMPLING_VERIFY_AVAILABLE:
        raise RuntimeError(
            "DFLASH non-greedy verification is unavailable on this build/device."
        )
    if candidates.ndim != 2:
        raise ValueError(f"candidates must be 2D, got shape={tuple(candidates.shape)}")
    if next_token_logits.ndim != 2:
        raise ValueError(
            f"next_token_logits must be 2D, got shape={tuple(next_token_logits.shape)}."
        )

    bs, draft_token_num = candidates.shape
    if bs <= 0:
        raise ValueError(f"batch size must be positive, got {bs}.")
    if draft_token_num <= 0:
        raise ValueError(f"draft_token_num must be positive, got {draft_token_num}.")
    if next_token_logits.shape[0] != bs * draft_token_num:
        raise ValueError(
            "next_token_logits row count mismatch. "
            f"Expected {bs * draft_token_num}, got {next_token_logits.shape[0]}."
        )
    if candidates.device != next_token_logits.device:
        raise ValueError(
            "candidates and next_token_logits must be on the same device, "
            f"got {candidates.device} and {next_token_logits.device}."
        )

    if threshold_single is None:
        threshold_single = get_spec().speculative_accept_threshold_single
    if threshold_acc is None:
        threshold_acc = get_spec().speculative_accept_threshold_acc
    threshold_single = float(threshold_single)
    threshold_acc = max(float(threshold_acc), 1e-9)

    device = next_token_logits.device

    if uniform_samples is not None and uniform_samples.shape != (bs, draft_token_num):
        raise ValueError(
            "uniform_samples shape mismatch. "
            f"Expected {(bs, draft_token_num)}, got {tuple(uniform_samples.shape)}."
        )
    if (
        uniform_samples_for_final_sampling is not None
        and uniform_samples_for_final_sampling.shape != (bs,)
    ):
        raise ValueError(
            "uniform_samples_for_final_sampling shape mismatch. "
            f"Expected {(bs,)}, got {tuple(uniform_samples_for_final_sampling.shape)}."
        )

    # Cached across steps, and `correct_len` below aliases `accept_token_num`,
    # so these must predate the borrow scope the next replay reclaims.
    (
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        predicts,
        accept_index,
        accept_token_num,
    ) = _get_or_create_chain_verify_buffers(
        bs=bs,
        draft_token_num=draft_token_num,
        device=device,
    )

    # The full-vocabulary matrices die with this step, so their bytes may come
    # from the graph pool's idle storage. Anything outliving the scope is not.
    with borrow_graph_pool(user="DFLASH verify probabilities"):
        if uniform_samples is None:
            coins = torch.rand(
                (bs, draft_token_num), dtype=torch.float32, device=device
            )
        else:
            coins = uniform_samples.to(device=device, dtype=torch.float32)
        if uniform_samples_for_final_sampling is None:
            coins_for_final_sampling = torch.rand(
                (bs,), dtype=torch.float32, device=device
            )
        else:
            coins_for_final_sampling = uniform_samples_for_final_sampling.to(
                device=device,
                dtype=torch.float32,
            )

        target_probs = build_speculative_verify_target_probs(
            next_token_logits=next_token_logits,
            sampling_info=sampling_info,
            draft_token_num=draft_token_num,
            bs=bs,
            max_top_k=max_top_k,
            uniform_top_k_value=uniform_top_k_value,
            use_sparse_topk=use_sparse_topk,
        )
        draft_probs = torch.zeros_like(target_probs)
        candidates_i64 = (
            candidates
            if candidates.dtype == torch.int64
            else candidates.to(torch.int64)
        )
        tree_speculative_sampling_target_only(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_token_num,
            candidates=candidates_i64,
            retrive_index=retrieve_index,
            retrive_next_token=retrieve_next_token,
            retrive_next_sibling=retrieve_next_sibling,
            uniform_samples=coins,
            uniform_samples_for_final_sampling=coins_for_final_sampling,
            target_probs=target_probs,
            draft_probs=draft_probs,
            threshold_single=threshold_single,
            threshold_acc=threshold_acc,
            deterministic=True,
        )
        del target_probs, draft_probs, candidates_i64
        del coins, coins_for_final_sampling

    correct_len = accept_token_num
    row_ids = torch.arange(bs, dtype=torch.long, device=device)
    accept_pos = accept_index[row_ids, correct_len.to(torch.long)].to(torch.long)
    bonus = predicts[accept_pos].to(torch.int64)
    return correct_len, bonus


@torch.compile(dynamic=True)
def _adjust_top_p_for_top_k(
    scaled_topk_logits: torch.Tensor,
    full_logits: torch.Tensor,
    top_ps: torch.Tensor,
    temperatures: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Rescale top-p to retained top-k mass for unseeded sampling."""
    if temperatures is not None:
        full_logits = full_logits.float() / temperatures
    # Retained top-k contains the global maximum, saving a full-vocabulary max pass.
    # Fusing the shifted sums avoids a full-size exponential intermediate.
    # FP32 rounding differs from logsumexp and can change top-p boundary membership.
    max_logits = scaled_topk_logits.amax(dim=-1, keepdim=True)
    topk_sum = (scaled_topk_logits - max_logits).exp().sum(dim=-1, keepdim=True)
    full_sum = (full_logits - max_logits).exp().sum(dim=-1, keepdim=True)
    return torch.clamp(top_ps * (full_sum / topk_sum), max=1.0)


def _resolve_active_verify_rows(
    *,
    explicit_req_indices: Optional[torch.Tensor],
    sampling_info: Any,
    req_attr: str,
    row_attr: str,
    draft_token_num: int,
    device: torch.device,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Resolve optional CPU-precomputed request/row index tensors without any sync."""
    req_idx = (
        explicit_req_indices
        if explicit_req_indices is not None
        else getattr(sampling_info, req_attr, None)
    )
    row_idx = None
    if explicit_req_indices is None and (
        getattr(sampling_info, "_active_row_stride", None) == draft_token_num
    ):
        row_idx = getattr(sampling_info, row_attr, None)
    if req_idx is not None:
        req_idx = req_idx.to(device=device, dtype=torch.int64)
        if row_idx is None:
            if draft_token_num == 1:
                row_idx = req_idx
            else:
                arange_d = torch.arange(
                    draft_token_num, device=device, dtype=torch.int64
                )
                row_idx = (req_idx[:, None] * draft_token_num + arange_d).reshape(-1)
    elif row_idx is not None:
        row_idx = row_idx.to(device=device, dtype=torch.int64)
    return req_idx, row_idx


def build_speculative_verify_target_probs(
    *,
    next_token_logits: torch.Tensor,
    sampling_info: Any,
    draft_token_num: int,
    bs: int,
    max_top_k: Optional[int] = None,
    uniform_top_k_value: Optional[int] = None,
    use_sparse_topk: bool = True,
    req_top_p_sub_indices: Optional[torch.Tensor] = None,
    graph_safe_no_sync: bool = False,
) -> torch.Tensor:
    from sglang.srt.utils import is_cuda

    graph_safe_no_sync = bool(
        graph_safe_no_sync or getattr(sampling_info, "graph_safe_no_sync", False)
    )
    fast_mixed = False if graph_safe_no_sync else _fast_mixed_verify_on()
    if graph_safe_no_sync or getattr(sampling_info, "keep_top_k_ties", False):
        use_sparse_topk = False
    device = next_token_logits.device
    need_top_k = sampling_info.facts.need_top_k
    need_top_p = sampling_info.facts.need_top_p
    sampling_seeds = getattr(sampling_info, "sampling_seeds", None)
    sparse_topk_applied = False
    expanded_temperature: Optional[torch.Tensor] = None

    active_top_p_reqs: Optional[torch.Tensor] = None
    active_top_p_rows: Optional[torch.Tensor] = None
    active_top_k_reqs: Optional[torch.Tensor] = None
    active_top_k_rows: Optional[torch.Tensor] = None
    active_min_p_reqs: Optional[torch.Tensor] = None
    active_min_p_rows: Optional[torch.Tensor] = None
    if fast_mixed:
        active_top_p_reqs, active_top_p_rows = _resolve_active_verify_rows(
            explicit_req_indices=req_top_p_sub_indices,
            sampling_info=sampling_info,
            req_attr="_active_top_p_req_indices",
            row_attr="_active_top_p_row_indices",
            draft_token_num=draft_token_num,
            device=device,
        )
        active_top_k_reqs, active_top_k_rows = _resolve_active_verify_rows(
            explicit_req_indices=None,
            sampling_info=sampling_info,
            req_attr="_active_top_k_req_indices",
            row_attr="_active_top_k_row_indices",
            draft_token_num=draft_token_num,
            device=device,
        )
        active_min_p_reqs, active_min_p_rows = _resolve_active_verify_rows(
            explicit_req_indices=None,
            sampling_info=sampling_info,
            req_attr="_active_min_p_req_indices",
            row_attr="_active_min_p_row_indices",
            draft_token_num=draft_token_num,
            device=device,
        )
    elif not graph_safe_no_sync:
        expanded_temperature = torch.repeat_interleave(
            sampling_info.temperatures.reshape(-1, 1), draft_token_num, dim=0
        )

    if use_sparse_topk and need_top_k:
        if expanded_temperature is None:
            expanded_temperature = torch.repeat_interleave(
                sampling_info.temperatures.reshape(-1, 1), draft_token_num, dim=0
            )
        repeated_top_ks = torch.repeat_interleave(
            sampling_info.top_ks, draft_token_num, dim=0
        ).to(dtype=torch.int64)
        vocab_size = int(next_token_logits.shape[-1])
        repeated_top_ks = torch.where(
            repeated_top_ks > 0, repeated_top_ks.clamp(max=vocab_size), vocab_size
        )
        if max_top_k is None and fast_mixed:
            info_max_top_k = sampling_info.facts.max_top_k
            if info_max_top_k is not None:
                max_top_k = int(info_max_top_k)
        if max_top_k is None:
            max_top_k = int(repeated_top_ks.max().item())
        else:
            max_top_k = int(max_top_k)
        if max_top_k < 1:
            max_top_k = 1
        elif max_top_k > vocab_size:
            max_top_k = vocab_size

        # Sparse exact path for joint top-k/top-p filtering, then scatter to dense.
        if 0 < max_top_k < vocab_size:
            # A positive temperature keeps the order of the logits, so select on
            # the raw logits and scale only the selected values.
            topk_logits, topk_indices = radix_topk(next_token_logits, max_top_k)
            topk_logits = topk_logits / expanded_temperature
            if uniform_top_k_value is None or int(uniform_top_k_value) != max_top_k:
                ranks = torch.arange(max_top_k, device=device, dtype=torch.int64)[
                    None, :
                ]
                valid = ranks < repeated_top_ks.unsqueeze(1)
                topk_logits = topk_logits.masked_fill(~valid, float("-inf"))

            topk_probs = F.softmax(topk_logits, dim=-1)
            if need_top_p:
                total_rows = int(topk_probs.shape[0])
                if (
                    fast_mixed
                    and active_top_p_rows is not None
                    and active_top_p_rows.numel() < total_rows
                ):
                    if active_top_p_rows.numel() > 0:
                        if active_top_p_reqs is not None:
                            sub_top_ps = torch.repeat_interleave(
                                sampling_info.top_ps.index_select(0, active_top_p_reqs),
                                draft_token_num,
                                dim=0,
                            )
                        else:
                            sub_top_ps = torch.repeat_interleave(
                                sampling_info.top_ps, draft_token_num, dim=0
                            ).index_select(0, active_top_p_rows)
                        topk_logits_sub = topk_logits.index_select(0, active_top_p_rows)
                        scaled_logits_sub = next_token_logits.index_select(
                            0, active_top_p_rows
                        ) / expanded_temperature.index_select(0, active_top_p_rows)
                        if is_cuda() and sampling_seeds is None:
                            adjusted_top_ps = _adjust_top_p_for_top_k(
                                topk_logits_sub,
                                scaled_logits_sub,
                                sub_top_ps[:, None],
                            ).squeeze(-1)
                        else:
                            topk_mass = torch.exp(
                                torch.logsumexp(topk_logits_sub, dim=-1)
                                - torch.logsumexp(scaled_logits_sub, dim=-1)
                            )
                            adjusted_top_ps = torch.clamp(
                                sub_top_ps / topk_mass, max=1.0
                            )
                        renormed_topk = _dflash_top_p_renorm_prob(
                            topk_probs.index_select(0, active_top_p_rows),
                            adjusted_top_ps,
                        )
                        topk_probs.index_copy_(
                            0, active_top_p_rows, renormed_topk.to(topk_probs.dtype)
                        )
                else:
                    repeated_top_ps = torch.repeat_interleave(
                        sampling_info.top_ps, draft_token_num, dim=0
                    )
                    scaled_logits = next_token_logits / expanded_temperature
                    if is_cuda() and sampling_seeds is None:
                        adjusted_top_ps = _adjust_top_p_for_top_k(
                            topk_logits, scaled_logits, repeated_top_ps[:, None]
                        ).squeeze(-1)
                    else:
                        # Preserve the existing rounding for seeded sampling and other backends.
                        topk_mass = torch.exp(
                            torch.logsumexp(topk_logits, dim=-1)
                            - torch.logsumexp(scaled_logits, dim=-1)
                        )
                        adjusted_top_ps = torch.clamp(
                            repeated_top_ps / topk_mass, max=1.0
                        )
                    topk_probs = _dflash_top_p_renorm_prob(topk_probs, adjusted_top_ps)

            target_probs = topk_probs.new_zeros(next_token_logits.shape)
            target_probs.scatter_(1, topk_indices, topk_probs)
            sparse_topk_applied = True

    if not sparse_topk_applied:
        if (
            (fast_mixed or graph_safe_no_sync)
            and (_is_cuda or is_cuda())
            and not _is_npu
            and sampling_seeds is None
        ):
            target_probs = _get_softmax_temp().execute(
                logits=next_token_logits,
                temperatures=sampling_info.temperatures,
                rows_per_request=draft_token_num,
            )
        else:
            if expanded_temperature is None:
                expanded_temperature = torch.repeat_interleave(
                    sampling_info.temperatures.reshape(-1, 1), draft_token_num, dim=0
                )
            target_probs = F.softmax(
                next_token_logits.float() / expanded_temperature.float(), dim=-1
            )

        total_rows = int(target_probs.shape[0])
        vocab_size = int(target_probs.shape[-1])
        if need_top_p:
            if (
                fast_mixed
                and active_top_p_rows is not None
                and active_top_p_rows.numel() < total_rows
            ):
                if active_top_p_rows.numel() > 0:
                    if active_top_p_reqs is not None:
                        sub_top_ps = torch.repeat_interleave(
                            sampling_info.top_ps.index_select(0, active_top_p_reqs),
                            draft_token_num,
                            dim=0,
                        )
                    else:
                        sub_top_ps = torch.repeat_interleave(
                            sampling_info.top_ps, draft_token_num, dim=0
                        ).index_select(0, active_top_p_rows)
                    renormed = _dflash_top_p_renorm_prob(
                        target_probs.index_select(0, active_top_p_rows),
                        sub_top_ps,
                    )
                    target_probs.index_copy_(
                        0, active_top_p_rows, renormed.to(target_probs.dtype)
                    )
            else:
                target_probs = _dflash_top_p_renorm_prob(
                    target_probs,
                    torch.repeat_interleave(
                        sampling_info.top_ps.reshape(-1), draft_token_num, dim=0
                    ),
                    graph_safe_no_sync=graph_safe_no_sync,
                )
        if need_top_k:
            if (
                fast_mixed
                and active_top_k_rows is not None
                and active_top_k_rows.numel() < total_rows
            ):
                if active_top_k_rows.numel() > 0:
                    if active_top_k_reqs is not None:
                        sub_top_ks = torch.repeat_interleave(
                            sampling_info.top_ks.index_select(0, active_top_k_reqs),
                            draft_token_num,
                            dim=0,
                        )
                    else:
                        sub_top_ks = torch.repeat_interleave(
                            sampling_info.top_ks, draft_token_num, dim=0
                        ).index_select(0, active_top_k_rows)
                    renormed = _dflash_top_k_renorm_prob(
                        target_probs.index_select(0, active_top_k_rows),
                        sub_top_ks,
                    )
                    target_probs.index_copy_(
                        0, active_top_k_rows, renormed.to(target_probs.dtype)
                    )
            else:
                raw_top_ks = sampling_info.top_ks.reshape(-1).to(dtype=torch.int32)
                raw_top_ks = torch.where(
                    raw_top_ks > 0,
                    raw_top_ks.clamp(max=vocab_size),
                    vocab_size,
                )
                target_probs = _dflash_top_k_renorm_prob(
                    target_probs,
                    torch.repeat_interleave(raw_top_ks, draft_token_num, dim=0),
                    graph_safe_no_sync=graph_safe_no_sync,
                )
    if sampling_info.facts.need_min_p:
        total_rows = int(target_probs.shape[0])
        if (
            fast_mixed
            and active_min_p_rows is not None
            and active_min_p_rows.numel() < total_rows
        ):
            if active_min_p_rows.numel() > 0:
                if active_min_p_reqs is not None:
                    sub_min_ps = torch.repeat_interleave(
                        sampling_info.min_ps.index_select(0, active_min_p_reqs),
                        draft_token_num,
                        dim=0,
                    )
                else:
                    sub_min_ps = torch.repeat_interleave(
                        sampling_info.min_ps, draft_token_num, dim=0
                    ).index_select(0, active_min_p_rows)
                renormed = min_p_renorm_prob(
                    target_probs.index_select(0, active_min_p_rows),
                    sub_min_ps,
                )
                target_probs.index_copy_(
                    0, active_min_p_rows, renormed.to(target_probs.dtype)
                )
        else:
            target_probs = min_p_renorm_prob(
                target_probs,
                torch.repeat_interleave(
                    sampling_info.min_ps.reshape(-1), draft_token_num, dim=0
                ),
            )
    return target_probs.view(bs, draft_token_num, -1).contiguous()


def block_accept_tokens(candidates, num_correct_drafts, bonus_tokens):
    accept_tokens = torch.empty_like(candidates, dtype=torch.int64)
    accept_tokens[:, :-1].copy_(candidates[:, 1:])
    accept_tokens[:, -1].fill_(0)
    accept_tokens.scatter_(
        1, num_correct_drafts.to(torch.int64)[:, None], bonus_tokens[:, None]
    )
    return accept_tokens, num_correct_drafts.to(torch.int32) + 1


def validate_dflash_request(req: Req, bound_runtime: bool) -> Optional[str]:
    """bound_runtime is the same on every rank, so every rank rejects alike."""
    if get_schedule().launches_before_result and req.return_hidden_states:
        return "DFLASH speculative decoding does not support return_hidden_states yet."

    if bound_runtime and uses_penalty(req.sampling_params):
        return (
            "DFLASH speculative decoding with the megakernel decode runtime does "
            "not support sampling penalties (frequency_penalty, presence_penalty, "
            "repetition_penalty, min_new_tokens)."
        )

    return None
