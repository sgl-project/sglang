# SPDX-License-Identifier: Apache-2.0
"""Tensor-parallel sharding and sliced safetensors loader for MAGI-2 Qwen3.5-27B."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

_MAGI2_USED_LAYERS = 62
_WARNED_UNSUPPORTED_TP_WORLDS: set[int] = set()

_ROW_SPLIT_SUFFIXES = (
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".self_attn.q_proj.weight",
    ".linear_attn.in_proj_z.weight",
    ".linear_attn.in_proj_b.weight",
    ".linear_attn.in_proj_a.weight",
    ".linear_attn.A_log",
    ".linear_attn.dt_bias",
)
_COL_SPLIT_SUFFIXES = (
    ".mlp.down_proj.weight",
    ".self_attn.o_proj.weight",
    ".linear_attn.out_proj.weight",
)
_KV_SPLIT_SUFFIXES = (
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
)
_QKV_PART_SPLIT_SUFFIXES = (
    ".linear_attn.in_proj_qkv.weight",
    ".linear_attn.conv1d.weight",
)


def resolve_qwen_tp_size(
    world_size: int,
    *,
    num_attention_heads: int = 24,
    num_key_value_heads: int = 4,
    linear_num_key_heads: int = 16,
    linear_num_value_heads: int = 48,
    intermediate_size: int = 17408,
) -> int:
    """Return the largest supported TP degree dividing ``world_size`` and Qwen dims.

    Supports KV-head replication when ``tp_size > num_key_value_heads`` (for
    example ``TP=8`` with 4 KV heads on 8x MI355X, replicating each KV head
    across 2 ranks so GQA correspondence stays exact).
    """
    if world_size <= 1:
        return 1
    for candidate in range(world_size, 1, -1):
        if world_size % candidate != 0:
            continue
        if (
            num_attention_heads % candidate == 0
            and linear_num_key_heads % candidate == 0
            and linear_num_value_heads % candidate == 0
            and intermediate_size % candidate == 0
            and (
                num_key_value_heads % candidate == 0
                or candidate % num_key_value_heads == 0
            )
        ):
            return candidate
    return 1


def qwen_tp_world_size(group) -> int:
    """Return the intra-node TP candidate size for ``group``.

    When Ring parallelism spans multiple nodes (``ring_world_size > 1``), keep
    Qwen3.5 TP strictly intra-node on ``ulysses_group`` (ring rank 0) so
    124 decoder All-Reduces never cross inter-node links and 16-GPU ``U8xR2``
    still runs intra-node ``TP=8``.
    """
    ring_ws = getattr(group, "ring_world_size", 1)
    if ring_ws > 1:
        return int(getattr(group, "ulysses_world_size", 1))
    return int(group.world_size)


def is_qwen_tp_enabled(group) -> bool:
    """Return whether MAGI-2 Qwen3.5 tensor parallelism should activate on ``group``."""
    tp_world = qwen_tp_world_size(group)
    if current_platform.is_npu() or tp_world <= 1:
        return False
    if not envs.SGLANG_MAGI2_QWEN_TP:
        return False
    if resolve_qwen_tp_size(tp_world) == tp_world:
        return True
    if tp_world not in _WARNED_UNSUPPORTED_TP_WORLDS:
        _WARNED_UNSUPPORTED_TP_WORLDS.add(tp_world)
        logger.warning(
            "SGLANG_MAGI2_QWEN_TP=1 ignored: tp_world_size=%d is not supported for "
            "MAGI-2 Qwen3.5 tensor parallelism, falling back to rank-0 encoding",
            tp_world,
        )
    return False


def _slice_tensor(
    tensor: torch.Tensor,
    dim: int,
    rank: int,
    tp_size: int,
    *,
    parts: list[int] | None = None,
) -> torch.Tensor:
    if parts is None:
        return tensor.chunk(tp_size, dim=dim)[rank].contiguous().clone()
    pieces = tensor.split(parts, dim=dim)
    return (
        torch.cat([piece.chunk(tp_size, dim=dim)[rank] for piece in pieces], dim=dim)
        .contiguous()
        .clone()
    )


def _slice_kv_tensor(
    tensor: torch.Tensor,
    dim: int,
    rank: int,
    tp_size: int,
    num_kv_heads: int,
) -> torch.Tensor:
    if num_kv_heads >= tp_size:
        return tensor.chunk(tp_size, dim=dim)[rank].contiguous().clone()
    kv_group = tp_size // num_kv_heads
    kv_rank = rank // kv_group
    return tensor.chunk(num_kv_heads, dim=dim)[kv_rank].contiguous().clone()


def _replace_linear_weight(linear: nn.Linear, new_weight: torch.Tensor) -> None:
    linear.weight = nn.Parameter(new_weight, requires_grad=False)
    linear.out_features, linear.in_features = new_weight.shape
    if linear.bias is not None and linear.bias.shape[0] != linear.out_features:
        raise ValueError("Biased Qwen TP linear layers are unsupported")


def _make_reduce_hook(
    all_reduce_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    fp32_all_reduce: bool | Callable[[], bool],
):
    def _hook(_module, _args, output: torch.Tensor) -> torch.Tensor:
        use_fp32 = fp32_all_reduce() if callable(fp32_all_reduce) else fp32_all_reduce
        if use_fp32 and output.dtype != torch.float32:
            reduced = all_reduce_fn(output.float())
            return reduced.to(output.dtype)
        return all_reduce_fn(output)

    return _hook


def _shard_mlp_layer(mlp: nn.Module, tp_rank: int, tp_size: int, reduce_hook) -> None:
    _replace_linear_weight(
        mlp.gate_proj, _slice_tensor(mlp.gate_proj.weight.data, 0, tp_rank, tp_size)
    )
    _replace_linear_weight(
        mlp.up_proj, _slice_tensor(mlp.up_proj.weight.data, 0, tp_rank, tp_size)
    )
    _replace_linear_weight(
        mlp.down_proj, _slice_tensor(mlp.down_proj.weight.data, 1, tp_rank, tp_size)
    )
    mlp.down_proj.register_forward_hook(reduce_hook)


def _shard_gdn_layer(gdn: nn.Module, tp_rank: int, tp_size: int, reduce_hook) -> None:
    parts = [gdn.key_dim, gdn.key_dim, gdn.value_dim]
    _replace_linear_weight(
        gdn.in_proj_qkv,
        _slice_tensor(gdn.in_proj_qkv.weight.data, 0, tp_rank, tp_size, parts=parts),
    )
    conv_w = _slice_tensor(gdn.conv1d.weight.data, 0, tp_rank, tp_size, parts=parts)
    gdn.conv1d.weight = nn.Parameter(conv_w, requires_grad=False)
    if gdn.conv1d.bias is not None:
        gdn.conv1d.bias = nn.Parameter(
            _slice_tensor(gdn.conv1d.bias.data, 0, tp_rank, tp_size, parts=parts),
            requires_grad=False,
        )
    gdn.conv1d.in_channels = int(conv_w.shape[0])
    gdn.conv1d.out_channels = int(conv_w.shape[0])
    gdn.conv1d.groups = int(conv_w.shape[0])
    for proj_name in ("in_proj_z", "in_proj_b", "in_proj_a"):
        proj = getattr(gdn, proj_name)
        _replace_linear_weight(
            proj, _slice_tensor(proj.weight.data, 0, tp_rank, tp_size)
        )
    gdn.A_log = nn.Parameter(
        _slice_tensor(gdn.A_log.data, 0, tp_rank, tp_size), requires_grad=False
    )
    gdn.dt_bias = nn.Parameter(
        _slice_tensor(gdn.dt_bias.data, 0, tp_rank, tp_size), requires_grad=False
    )
    _replace_linear_weight(
        gdn.out_proj, _slice_tensor(gdn.out_proj.weight.data, 1, tp_rank, tp_size)
    )
    gdn.key_dim //= tp_size
    gdn.value_dim //= tp_size
    gdn.conv_dim = gdn.key_dim * 2 + gdn.value_dim
    gdn.num_k_heads //= tp_size
    gdn.num_v_heads //= tp_size
    gdn.out_proj.register_forward_hook(reduce_hook)


def _shard_attn_layer(
    attn: nn.Module,
    tp_rank: int,
    tp_size: int,
    num_kv_heads: int,
    local_kv_groups: int,
    reduce_hook,
) -> None:
    _replace_linear_weight(
        attn.q_proj, _slice_tensor(attn.q_proj.weight.data, 0, tp_rank, tp_size)
    )
    _replace_linear_weight(
        attn.k_proj,
        _slice_kv_tensor(attn.k_proj.weight.data, 0, tp_rank, tp_size, num_kv_heads),
    )
    _replace_linear_weight(
        attn.v_proj,
        _slice_kv_tensor(attn.v_proj.weight.data, 0, tp_rank, tp_size, num_kv_heads),
    )
    _replace_linear_weight(
        attn.o_proj, _slice_tensor(attn.o_proj.weight.data, 1, tp_rank, tp_size)
    )
    attn.num_key_value_groups = local_kv_groups
    attn.o_proj.register_forward_hook(reduce_hook)


def shard_qwen_text_layers(
    model: nn.Module,
    *,
    tp_rank: int,
    tp_size: int,
    all_reduce_fn: Callable[[torch.Tensor], torch.Tensor],
    fp32_all_reduce: bool | Callable[[], bool] = True,
) -> None:
    """Slice Qwen3.5 decoder layers in-place for tensor parallelism and register hooks."""
    if tp_size <= 1:
        return
    language = model.language_model
    config = language.config
    supported = resolve_qwen_tp_size(
        tp_size,
        num_attention_heads=config.num_attention_heads,
        num_key_value_heads=config.num_key_value_heads,
        linear_num_key_heads=config.linear_num_key_heads,
        linear_num_value_heads=config.linear_num_value_heads,
        intermediate_size=config.intermediate_size,
    )
    if supported != tp_size:
        raise ValueError(
            f"Unsupported Qwen3.5 TP size {tp_size} for config dims "
            f"(q={config.num_attention_heads}, kv={config.num_key_value_heads}, "
            f"k={config.linear_num_key_heads}, v={config.linear_num_value_heads}, "
            f"mlp={config.intermediate_size})"
        )

    num_kv_heads = int(config.num_key_value_heads)
    local_q_heads = int(config.num_attention_heads) // tp_size
    local_kv_heads = max(1, num_kv_heads // tp_size)
    local_kv_groups = local_q_heads // local_kv_heads
    reduce_hook = _make_reduce_hook(all_reduce_fn, fp32_all_reduce=fp32_all_reduce)

    for layer_idx, layer in enumerate(language.layers):
        if isinstance(layer, nn.Identity):
            continue
        _shard_mlp_layer(layer.mlp, tp_rank, tp_size, reduce_hook)
        if config.layer_types[layer_idx] == "linear_attention":
            _shard_gdn_layer(layer.linear_attn, tp_rank, tp_size, reduce_hook)
        else:
            _shard_attn_layer(
                layer.self_attn,
                tp_rank,
                tp_size,
                num_kv_heads,
                local_kv_groups,
                reduce_hook,
            )


def _chunk_range(size: int, rank: int, count: int) -> tuple[int, int]:
    step = size // count
    return rank * step, (rank + 1) * step


def _read_sliced_tensor(
    handle,
    ckpt_key: str,
    local_key: str,
    *,
    tp_rank: int,
    tp_size: int,
    num_kv_heads: int,
    full_key_dim: int,
    full_value_dim: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    sl = handle.get_slice(ckpt_key)
    shape = sl.get_shape()

    if local_key.endswith(_ROW_SPLIT_SUFFIXES):
        lo, hi = _chunk_range(shape[0], tp_rank, tp_size)
        return sl[lo:hi].to(dtype=dtype).contiguous()

    if local_key.endswith(_COL_SPLIT_SUFFIXES):
        lo, hi = _chunk_range(shape[1], tp_rank, tp_size)
        return sl[:, lo:hi].to(dtype=dtype).contiguous()

    if local_key.endswith(_KV_SPLIT_SUFFIXES):
        if num_kv_heads >= tp_size:
            lo, hi = _chunk_range(shape[0], tp_rank, tp_size)
        else:
            kv_rank = tp_rank // (tp_size // num_kv_heads)
            lo, hi = _chunk_range(shape[0], kv_rank, num_kv_heads)
        return sl[lo:hi].to(dtype=dtype).contiguous()

    if local_key.endswith(_QKV_PART_SPLIT_SUFFIXES) or local_key.endswith(
        ".linear_attn.conv1d.bias"
    ):
        chunks = []
        offset = 0
        for part in (full_key_dim, full_key_dim, full_value_dim):
            lo, hi = _chunk_range(part, tp_rank, tp_size)
            chunks.append(sl[offset + lo : offset + hi].to(dtype=dtype))
            offset += part
        return torch.cat(chunks, dim=0).contiguous()

    return handle.get_tensor(ckpt_key).to(dtype=dtype).contiguous()


def _resolve_weight_map(root: Path) -> dict[str, str]:
    index_path = root / "model.safetensors.index.json"
    single_path = root / "model.safetensors"
    if index_path.is_file():
        return json.loads(index_path.read_text())["weight_map"]
    if single_path.is_file():
        with safe_open(str(single_path), framework="pt", device="cpu") as handle:
            return {key: single_path.name for key in handle.keys()}
    raise FileNotFoundError(f"No safetensors checkpoint found in {root}")


def load_qwen_tp_sharded_model(
    component_model_path: str | os.PathLike,
    *,
    tp_rank: int,
    tp_size: int,
    all_reduce_fn: Callable[[torch.Tensor], torch.Tensor],
    dtype: torch.dtype = torch.bfloat16,
    fp32_all_reduce: bool | Callable[[], bool] = True,
    used_layers: int = _MAGI2_USED_LAYERS,
) -> nn.Module:
    """Load only this rank's ``1/tp_size`` Qwen3.5 weights directly from safetensors."""
    from transformers import Qwen3_5Model
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5TextRotaryEmbedding,
        Qwen3_5VisionRotaryEmbedding,
    )

    root = Path(component_model_path)
    config = Qwen3_5Model.config_class.from_pretrained(str(root), local_files_only=True)
    text_cfg = config.text_config
    text_cfg._attn_implementation = "sdpa"
    config.vision_config._attn_implementation = "sdpa"

    full_layers = int(text_cfg.num_hidden_layers)
    keep_layers = min(used_layers, full_layers)
    num_kv_heads = int(text_cfg.num_key_value_heads)
    full_key_dim = int(text_cfg.linear_key_head_dim) * int(
        text_cfg.linear_num_key_heads
    )
    full_value_dim = int(text_cfg.linear_value_head_dim) * int(
        text_cfg.linear_num_value_heads
    )

    text_cfg.num_hidden_layers = keep_layers
    text_cfg.layer_types = list(text_cfg.layer_types[:keep_layers])

    with torch.inference_mode(False), torch.no_grad():
        with torch.device("meta"):
            model = Qwen3_5Model(config)

        language = model.language_model
        language.norm = nn.Identity()
        language.rotary_emb = Qwen3_5TextRotaryEmbedding(config=text_cfg)
        if tp_rank != 0:
            model.visual = None
            language.embed_tokens = nn.Identity()
        else:
            model.visual.rotary_pos_emb = Qwen3_5VisionRotaryEmbedding(
                config.vision_config
            )

        shard_qwen_text_layers(
            model,
            tp_rank=tp_rank,
            tp_size=tp_size,
            all_reduce_fn=all_reduce_fn,
            fp32_all_reduce=fp32_all_reduce,
        )

        expected_keys = set(model.state_dict().keys())
        weight_map = _resolve_weight_map(root)
        needed_by_shard: dict[str, list[tuple[str, str]]] = {}
        for ckpt_key, shard_name in weight_map.items():
            local_key = (
                ckpt_key[len("model.") :] if ckpt_key.startswith("model.") else ckpt_key
            )
            if local_key in expected_keys:
                needed_by_shard.setdefault(shard_name, []).append((ckpt_key, local_key))

        state_dict: dict[str, torch.Tensor] = {}
        for shard_name, entries in sorted(needed_by_shard.items()):
            with safe_open(
                str(root / shard_name), framework="pt", device="cpu"
            ) as handle:
                for ckpt_key, local_key in entries:
                    state_dict[local_key] = _read_sliced_tensor(
                        handle,
                        ckpt_key,
                        local_key,
                        tp_rank=tp_rank,
                        tp_size=tp_size,
                        num_kv_heads=num_kv_heads,
                        full_key_dim=full_key_dim,
                        full_value_dim=full_value_dim,
                        dtype=dtype,
                    )

        missing = sorted(expected_keys - state_dict.keys())
        if missing:
            raise ValueError(
                f"Incomplete MAGI-2 Base TP text encoder shard (rank {tp_rank}/{tp_size}): {missing[:4]}"
            )
        model.load_state_dict(state_dict, strict=True, assign=True)
    logger.info(
        "[magi2] loaded Qwen3.5 TP shard rank=%d/%d (%d layers, kv_heads=%d)",
        tp_rank,
        tp_size,
        keep_layers,
        num_kv_heads,
    )
    return model
