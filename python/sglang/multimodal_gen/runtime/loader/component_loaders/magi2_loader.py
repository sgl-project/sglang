# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import math
import os
import pickle
import queue
import re
import sys
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext

import msgspec
import torch
import torch.distributed as dist
from safetensors import safe_open
from torch import nn
from transformers import Qwen3_5TextConfig

from sglang.kernels.ops.diffusion.common.platform import is_cuda_cap, is_cuda_sm
from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.models.dits.magi2 import (
    Magi2BaseConfig,
    Magi2PreviewArchConfig,
    Magi2PreviewConfig,
    Magi2RefinerArchConfig,
    Magi2RefinerConfig,
)
from sglang.multimodal_gen.configs.models.vaes.magi2 import (
    Magi2AudioVAEConfig,
    Magi2TurboVAEConfig,
    Magi2VideoVAEConfig,
)
from sglang.multimodal_gen.runtime.distributed import (
    get_sp_group,
    get_tp_sp_group,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.component_loader import (
    ComponentLoader,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.text_encoder_loader import (
    TextEncoderLoader,
)
from sglang.multimodal_gen.runtime.loader.utils import (
    get_param_names_mapping,
    set_default_torch_dtype,
)
from sglang.multimodal_gen.runtime.loader.weight_readers.parallel_safetensors import (
    DIRECT_IO_ALIGN,
    agree_on_read_success,
    checkpoint_metadata_check,
    open_for_read,
    page_cache_is_hot,
    pread_into,
    read_safetensors_header,
    round_up,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.components import (
    RESIDENCY_LIFETIME_PERMANENT,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.manager import (
    compute_streamed_layers,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.mixin import (
    LayerwiseOffloadableModuleMixin,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    LAYERWISE_OFFLOAD,
)
from sglang.multimodal_gen.runtime.models.dits.magi2_base import (
    Magi2BaseDiT,
    Magi2BaseTierSpec,
    resolve_magi2_base_tier,
)
from sglang.multimodal_gen.runtime.models.dits.magi2_layers import Magi2ModalityRMSNorm
from sglang.multimodal_gen.runtime.models.dits.magi2_moe import (
    ExpertPrefetch,
    _PackedExperts,
)
from sglang.multimodal_gen.runtime.models.dits.magi2_preview import Magi2PreviewDiT
from sglang.multimodal_gen.runtime.models.dits.magi2_refiner import (
    Magi2BlockGridAttention,
    Magi2RefinerDiT,
)
from sglang.multimodal_gen.runtime.models.vaes.magi2_audio_vae import Magi2AudioVAE
from sglang.multimodal_gen.runtime.models.vaes.magi2_turbo_vae import (
    Magi2TurboVAE,
    strip_turbo_vae_state_dict_prefix,
)
from sglang.multimodal_gen.runtime.models.vaes.wanvae import AutoencoderKLWan
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.precision import (
    resolve_component_precision,
    resolve_component_precision_override,
    resolve_precision,
)

logger = init_logger(__name__)

_INDEX_NAME = "model.safetensors.index.json"
_SINGLE_NAME = "model.safetensors"

_VIDEO_VAE_FILE = "Wan2.2_VAE.pth"
_TURBO_VAE_FILE = "checkpoint.ckpt"

# Training state that would trip the strict load.
_TURBO_VAE_TRAINING_ONLY_PREFIXES = ("aligned_feature_projection_heads.",)

# W_gate and W_up fuse into w13_weight, and all three need a transpose.
_CKPT_W_GATE = "W_gate"
_CKPT_W_UP = "W_up"
_CKPT_W_DOWN = "W_down"

# Checkpoint spelling: the W_* entries become w13_weight/w2 in _relayout_experts.
_EP_SHARDED_SUFFIXES = (
    "moe_mlp.router.gate",
    "moe_mlp.router.expert_bias",
    f"moe_mlp.{_CKPT_W_GATE}",
    f"moe_mlp.{_CKPT_W_UP}",
    f"moe_mlp.{_CKPT_W_DOWN}",
)

# Composed with the arch config's mapping through sglang's mapping engine.
_PREVIEW_RENAMES: dict[str, str] = {
    r"^(.*)\.mhc_phi_fused_(attn|mlp)$": r"\1.mhc_\2.phi_fused",
    r"^(.*)\.mhc_(alpha|bias)_(pre|post|res)_(attn|mlp)$": r"\1.mhc_\4.\2_\3",
    r"^(.*)\.attention\.sinks$": r"\1.attention.attn.sinks",
    r"^(.*)\.moe_mlp\.gate$": r"\1.moe_mlp.router.gate",
}

_REFINER_RENAMES: dict[str, str] = {}


class Magi2ExpertShard(msgspec.Struct, frozen=True):
    """Expert tensor rows are ``head`` major, ``expert`` minor."""

    ep_size: int
    ep_rank: int
    num_heads: int
    num_experts: int

    @classmethod
    def from_group(
        cls,
        *,
        ep_group: dist.ProcessGroup | None,
        num_heads: int,
        num_experts: int,
    ) -> Magi2ExpertShard:
        ep_size = 1 if ep_group is None else dist.get_world_size(ep_group)
        ep_rank = 0 if ep_group is None else dist.get_rank(ep_group)
        if num_heads % ep_size:
            raise ValueError(
                f"MAGI-2 expert parallelism needs num_heads ({num_heads}) "
                f"divisible by ep_size ({ep_size}); a rank owns whole heads"
            )
        return cls(
            ep_size=ep_size,
            ep_rank=ep_rank,
            num_heads=num_heads,
            num_experts=num_experts,
        )

    @property
    def row_range(self) -> tuple[int, int] | None:
        """Rows of dim 0 this rank owns, or ``None`` when it owns all of them."""
        if self.ep_size == 1:
            return None
        rows = (self.num_heads // self.ep_size) * self.num_experts
        return self.ep_rank * rows, (self.ep_rank + 1) * rows


def _read_weight_map(checkpoint_dir: str) -> dict[str, str]:
    index_path = os.path.join(checkpoint_dir, _INDEX_NAME)
    if os.path.exists(index_path):
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
        return {
            name: os.path.join(checkpoint_dir, shard)
            for name, shard in weight_map.items()
        }

    single_path = os.path.join(checkpoint_dir, _SINGLE_NAME)
    if not os.path.exists(single_path):
        raise FileNotFoundError(
            f"No {_INDEX_NAME} or {_SINGLE_NAME} under {checkpoint_dir}"
        )
    _, header = read_safetensors_header(single_path)
    return {name: single_path for name in header}


_LAYER_KEY = re.compile(r"^block\.layers\.(\d+)\.(.+)$")


def _checkpoint_shapes(checkpoint_dir: str) -> dict[str, tuple[int, ...]]:
    """Tensor shapes from the safetensors headers; no tensor data is read."""
    by_file: dict[str, list[str]] = defaultdict(list)
    for name, path in _read_weight_map(checkpoint_dir).items():
        by_file[path].append(name)
    shapes: dict[str, tuple[int, ...]] = {}
    for path, names in by_file.items():
        with safe_open(path, framework="pt") as handle:
            for name in names:
                shapes[name] = tuple(handle.get_slice(name).get_shape())
    return shapes


def infer_magi2_arch(shapes: dict[str, tuple[int, ...]]) -> dict[str, object]:
    """The arch fields a MAGI-2 DiT checkpoint pins down through its tensor shapes.

    Hyperparameters that no weight carries (top-k, route scale, Sinkhorn
    iterations, RoPE span, block-window radii, VAE stride) are not covered."""
    layers: dict[int, dict[str, tuple[int, ...]]] = defaultdict(dict)
    for name, shape in shapes.items():
        match = _LAYER_KEY.match(name)
        if match:
            layers[int(match.group(1))][match.group(2)] = shape
    if not layers:
        raise ValueError("MAGI-2 DiT checkpoint has no block.layers.* tensors")
    hidden = layers[0]["attention.linear_qkv.weight"][1]
    widths = {i: t["attention.pre_norm.weight"][0] for i, t in layers.items()}
    # Multi-modality layers carry one norm (and projection) per modality.
    mm_layers = tuple(sorted(i for i, w in widths.items() if w != hidden))
    plain = layers[next(i for i in sorted(layers) if i not in mm_layers)]
    head_dim = plain["attention.q_norm.weight"][0]
    heads = plain["attention.linear_g.weight"][0]
    arch: dict[str, object] = {
        "num_layers": len(layers),
        "hidden_size": hidden,
        "head_dim": head_dim,
        "num_attention_heads": heads,
        "num_query_groups": (
            plain["attention.linear_qkv.weight"][0] // head_dim - heads
        )
        // 2,
        "mm_layers": mm_layers,
        "num_modality": max(widths.values()) // hidden,
        "residual_stream_dim": shapes["pre_adapter.video_embedder.weight"][0],
        "rope_bands": shapes["pre_adapter.rope.bands"][0],
        "video_in_channels": shapes["pre_adapter.video_embedder.weight"][1],
        "audio_in_channels": shapes["pre_adapter.audio_embedder.weight"][1],
        "text_in_channels": shapes["pre_adapter.text_embedder.weight"][1],
    }
    if "attention.sinks" in plain:
        arch["sink_token_num"] = plain["attention.sinks"][0]
    if "mhc_bias_pre_attn" in plain:
        arch["num_stream"] = plain["mhc_bias_pre_attn"][0]
    if mm_layers:
        dense = layers[mm_layers[0]]["mlp.down_proj.weight"][1]
        arch["dense_intermediate_size"] = dense
        arch["ffn_hidden_size"] = dense
    elif "mlp.down_proj.weight" in plain:
        arch["ffn_hidden_size"] = plain["mlp.down_proj.weight"][1]
    moe = next((t for t in layers.values() if "mlp.moe_mlp.W_gate" in t), None)
    if moe is not None:
        total, moe_head_dim, inter = moe["mlp.moe_mlp.W_gate"]
        moe_heads = hidden // moe_head_dim
        arch.update(
            moe_num_heads=moe_heads,
            moe_num_experts=total // moe_heads,
            moe_expert_intermediate_size=inter,
            moe_shared_expert_intermediate_size=moe["mlp.shared_expert_fc1.weight"][0]
            // 2,
            moe_modality_expert_intermediate_size=moe[
                "mlp.modality_specific_shared_expert_fc1.weight"
            ][0]
            // (2 * arch["num_modality"]),
        )
    return arch


def check_magi2_arch(arch_config, checkpoint_dir: str) -> None:
    """Fail before building the model when the arch config disagrees with the
    checkpoint's shapes, naming every field that differs."""
    inferred = infer_magi2_arch(_checkpoint_shapes(checkpoint_dir))
    mismatched = [
        f"{field}: config {getattr(arch_config, field)!r}, checkpoint {value!r}"
        for field, value in inferred.items()
        if hasattr(arch_config, field)
        and _as_tuple(getattr(arch_config, field)) != _as_tuple(value)
    ]
    if mismatched:
        raise ValueError(
            f"{type(arch_config).__name__} does not match the checkpoint at "
            f"{checkpoint_dir}:\n  " + "\n  ".join(mismatched)
        )


def _as_tuple(value):
    return tuple(value) if isinstance(value, (list, tuple)) else value


def _target_name(source_name: str, mapping_fn) -> str:
    # Empty target means the mapping drops the key.
    target, _merge_index, _num_to_merge = mapping_fn(source_name)
    return target


def _expert_target(source_name: str, mapping_fn) -> tuple[str, str] | None:
    for role in (_CKPT_W_GATE, _CKPT_W_UP, _CKPT_W_DOWN):
        suffix = f".moe_mlp.{role}"
        if source_name.endswith(suffix):
            stem = source_name[: -len(suffix)]
            # Sibling key reuses the engine's layer rename; roles have no 1:1 name.
            mapped = _target_name(f"{stem}.moe_mlp.gate", mapping_fn)
            return mapped[: -len(".moe_mlp.router.gate")], role
    return None


def _read_rows(handle, name: str, *, row_range: tuple[int, int] | None) -> torch.Tensor:
    """``get_slice`` keeps the read lazy: only the requested byte range leaves disk."""
    if row_range is None:
        return handle.get_tensor(name)

    start, end = row_range
    view = handle.get_slice(name)
    total_rows = view.get_shape()[0]
    if end > total_rows:
        raise ValueError(
            f"{name}: expert shard rows [{start}, {end}) exceed the checkpoint's "
            f"{total_rows} rows; ep_size does not match the checkpoint"
        )
    return view[start:end]


def _fuse_w13(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Disk layout is ``(E, head_dim, intermediate)``; the kernel wants the transpose,
    with gate and up interleaved so the fused epilogue splits them in-register."""
    experts, _, intermediate = gate.shape
    fused = torch.stack((gate.transpose(1, 2), up.transpose(1, 2)), dim=2).reshape(
        experts, 2 * intermediate, -1
    )
    # fused_experts' Triton path asserts contiguity.
    assert fused.is_contiguous(), "w13_weight must be contiguous"
    return fused


def _transpose_w2(down: torch.Tensor) -> torch.Tensor:
    w2 = down.transpose(1, 2).contiguous()
    assert w2.is_contiguous(), "w2 must be contiguous"
    return w2


def _rms_norm_param_names(model: nn.Module) -> set[str]:
    """Stored as an offset from 1 (magi2_core/model/magi2_preview.py:524, :263, refiner :265/:275), folded in at load time."""
    return {
        f"{module_name}.weight"
        for module_name, module in model.named_modules()
        if isinstance(module, Magi2ModalityRMSNorm)
    }


def _fp32_param_names(model: nn.Module) -> set[str]:
    """Enforced, not assumed: a single fp32 ULP in the rotary path cost 61 dB."""
    names: set[str] = set()
    for name, _tensor in _named_tensors(model):
        if (
            name.startswith(("pre_adapter.", "post_adapter."))
            or ".mhc_" in name
            or name.endswith((".router.gate", ".router.expert_bias", ".sinks"))
        ):
            names.add(name)
    # Norms are fp32 in the reference and upcast per forward anyway.
    return names | _rms_norm_param_names(model)


def _named_tensors(model: nn.Module) -> Iterable[tuple[str, torch.Tensor]]:
    yield from model.named_parameters()
    yield from model.named_buffers()


def mark_magi2_params_required(model: nn.Module) -> None:
    """Without this a missed ``expert_bias`` arrives as zeros (fsdp_load.py:827); same trick as minimax_h3.py:1204-1206."""
    for _name, param in model.named_parameters():
        param.missing_param_init = "error"


def assert_magi2_fp32_params(model: nn.Module) -> None:
    tensors = dict(_named_tensors(model))
    wrong = {
        name: tensors[name].dtype
        for name in sorted(_fp32_param_names(model))
        if tensors[name].dtype != torch.float32
    }
    if wrong:
        raise ValueError(
            f"{type(model).__name__}: these tensors must stay fp32 after load, "
            f"got {wrong}"
        )


def _assert_full_coverage(model: nn.Module, loaded: set[str]) -> None:
    """Stronger than ``missing_param_init``, which skips buffers such as the router's ``expert_bias``."""
    required = {name for name, _ in _named_tensors(model)}
    missing = sorted(required - loaded)
    if missing:
        raise ValueError(
            f"{type(model).__name__}: {len(missing)} checkpoint tensor(s) missing, "
            f"first few: {missing[:8]}"
        )
    unexpected = sorted(loaded - required)
    if unexpected:
        raise ValueError(
            f"{type(model).__name__}: checkpoint has {len(unexpected)} tensor(s) "
            f"with no model counterpart, first few: {unexpected[:8]}"
        )


def _plan_reads(
    *, weight_map: dict[str, str], mapping_fn
) -> dict[str, list[tuple[str, str]]]:
    """Grouped by shard so each file opens once; dropped keys never enter the plan, so their bytes are never read."""
    by_shard: dict[str, list[tuple[str, str]]] = defaultdict(list)
    dropped = 0
    for source_name, path in weight_map.items():
        expert = _expert_target(source_name, mapping_fn)
        if expert is not None:
            prefix, role = expert
            by_shard[path].append((source_name, f"{prefix}.moe_mlp.{role}"))
            continue
        target = _target_name(source_name, mapping_fn)
        if not target:
            dropped += 1
            continue
        by_shard[path].append((source_name, target))

    if dropped:
        # Expected: one raw expert_bias per MoE layer, superseded by its EMA twin.
        logger.info(
            "[magi2] dropped %d checkpoint tensor(s) by param_names_mapping",
            dropped,
        )
    return by_shard


def _is_ep_sharded(target_name: str) -> bool:
    return target_name.endswith(_EP_SHARDED_SUFFIXES)


def _read_shard(
    item: tuple[str, list[tuple[str, str]]], *, shard: Magi2ExpertShard
) -> dict[str, torch.Tensor]:
    path, entries = item
    out: dict[str, torch.Tensor] = {}
    with safe_open(path, framework="pt") as handle:
        for source_name, target_name in entries:
            out[target_name] = _read_rows(
                handle,
                source_name,
                row_range=(shard.row_range if _is_ep_sharded(target_name) else None),
            )
    return out


def _relayout_experts(raw: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    gate_suffix = f".moe_mlp.{_CKPT_W_GATE}"
    for name, tensor in raw.items():
        if name.endswith(gate_suffix):
            prefix = name[: -len(gate_suffix)]
            state[f"{prefix}.moe_mlp.experts.w13_weight"] = _fuse_w13(
                tensor, raw[f"{prefix}.moe_mlp.{_CKPT_W_UP}"]
            )
        elif name.endswith(f".moe_mlp.{_CKPT_W_DOWN}"):
            prefix = name[: -len(f".moe_mlp.{_CKPT_W_DOWN}")]
            state[f"{prefix}.moe_mlp.experts.w2"] = _transpose_w2(tensor)
        elif not name.endswith(f".moe_mlp.{_CKPT_W_UP}"):
            state[name] = tensor
    return state


def _cast_state_dict(
    state: dict[str, torch.Tensor],
    *,
    fp32_names: set[str],
    rms_norm_names: set[str],
    param_dtype: torch.dtype,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for name, tensor in state.items():
        dtype = torch.float32 if name in fp32_names else param_dtype
        tensor = tensor.to(device=device, dtype=dtype)
        if name in rms_norm_names:
            tensor = tensor + 1.0
        out[name] = tensor
    return out


def _load_dit_from_shards(
    model: nn.Module,
    *,
    checkpoint_dir: str,
    renames: dict[str, str],
    config_mapping: dict[str, str],
    shard: Magi2ExpertShard,
    param_dtype: torch.dtype,
    device: torch.device,
    max_workers: int,
) -> nn.Module:
    mapping_fn: Callable[[str], tuple[str, object, object]] = get_param_names_mapping(
        {**config_mapping, **renames}
    )
    weight_map = _read_weight_map(checkpoint_dir)
    plan = _plan_reads(weight_map=weight_map, mapping_fn=mapping_fn)

    raw: dict[str, torch.Tensor] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for shard_state in pool.map(
            lambda item: _read_shard(item, shard=shard), plan.items()
        ):
            raw.update(shard_state)

    state = _relayout_experts(raw)
    state = _cast_state_dict(
        state,
        fp32_names=_fp32_param_names(model),
        rms_norm_names=_rms_norm_param_names(model),
        param_dtype=param_dtype,
        device=device,
    )

    _assert_full_coverage(model, set(state))
    # assign=True: built on meta, so there is nothing to copy into.
    model.load_state_dict(state, strict=True, assign=True)
    assert_magi2_fp32_params(model)

    for param in model.parameters():
        param.requires_grad = False
    return model.eval()


def _base_checkpoint_key(name: str) -> str:
    return (
        name.replace("blocks.", "block.layers.", 1)
        .replace(".moe_mlp.router.gate", ".moe_mlp.router.weight")
        .replace(".moe_mlp.experts.w13_weight", ".moe_mlp.W_gate_up")
        .replace(".moe_mlp.experts.w2", ".moe_mlp.W_down")
    )


_BASE_READ_CHUNK_BYTES = 32 << 20
_BASE_BROADCAST_BUCKET_BYTES = 256 << 20
_BASE_MAX_OPEN_FILES = 64


class _BaseTensorReadSpec(msgspec.Struct, frozen=True):
    source: str
    target: str
    rows: tuple[int, int] | None
    byte_offset: int
    byte_length: int
    sharded: bool


def _tp_projections(model):
    # Values are per-rank row widths within each modality. An empty tuple
    # denotes a row-parallel output projection (slice the input columns).
    widths = {}
    for i, block in enumerate(model.blocks):
        attn = block.attention
        prefix = f"blocks.{i}."
        widths[prefix + "attention.linear_qkv.weight"] = attn.widths
        widths[prefix + "attention.linear_g.weight"] = (attn.num_heads,)
        widths[prefix + "attention.sinks"] = (attn.num_heads,)
        widths[prefix + "attention.linear_proj.weight"] = ()
        if i not in model.config.moe_layers:
            f = block.mlp.down_proj.in_features
            widths[prefix + "mlp.gate_up_proj.weight"] = (f, f)
            widths[prefix + "mlp.down_proj.weight"] = ()
    return widths


def _load_tp_projections(plan, state, widths, tp):
    rank, size = tp.rank_in_group, tp.world_size
    for filename, specs in list(plan.items()):
        local = [s for s in specs if s.target in widths]
        if not local:
            continue
        plan[filename] = [s for s in specs if s.target not in widths]
        if not plan[filename]:
            del plan[filename]
        with safe_open(filename, framework="pt", device="cpu") as handle:
            for spec in local:
                dest = state.pop(spec.target)
                full = handle.get_tensor(spec.source)
                parts = widths[spec.target]
                if not parts:
                    dest.copy_(full.chunk(size, dim=1)[rank])
                    continue
                full = full.unflatten(0, (-1, size * sum(parts)))
                shards = full.split([size * n for n in parts], dim=1)
                for out, src in zip(
                    dest.unflatten(0, (-1, sum(parts))).split(parts, dim=1), shards
                ):
                    out.copy_(src.chunk(size, dim=1)[rank])


def _base_read_plan(
    model: Magi2BaseDiT,
    weights: dict[str, str],
    shard: Magi2ExpertShard,
    *,
    tp_widths=None,
) -> dict[str, list[_BaseTensorReadSpec]]:
    """Validate all headers in parallel against the meta model and capture byte ranges."""
    state = model.state_dict()
    targets = {_base_checkpoint_key(k): k for k in state}
    missing = sorted(targets.keys() - weights.keys())
    unused = sorted(weights.keys() - targets.keys())
    if missing or unused:
        raise ValueError(
            f"MAGI-2 base checkpoint mismatch: {len(missing)} missing {missing[:4]}, "
            f"{len(unused)} unexpected {unused[:4]}"
        )
    grouped: dict[str, list[tuple[str, str, tuple[int, int] | None, bool]]] = (
        defaultdict(list)
    )
    for source, target in targets.items():
        # Both the router and the fused expert matrices store complete heads.
        sharded = ".moe_mlp." in source
        grouped[weights[source]].append(
            (source, target, shard.row_range if sharded else None, sharded)
        )

    filenames = sorted(grouped)
    with ThreadPoolExecutor(max_workers=min(16, len(filenames) or 1)) as pool:
        headers = list(pool.map(read_safetensors_header, filenames))

    by_file: dict[str, list[_BaseTensorReadSpec]] = {}
    dtype_names = {torch.float32: "F32", torch.bfloat16: "BF16"}
    for filename, (data_start, header) in zip(filenames, headers, strict=True):
        specs: list[_BaseTensorReadSpec] = []
        for source, target, rows, sharded in grouped[filename]:
            tensor = state[target]
            shape = list(tensor.shape)
            if rows is not None:
                shape[0] *= shard.ep_size
            if tp_widths and target in tp_widths:
                axis = 0 if tp_widths[target] else 1
                shape[axis] *= model.blocks[0].attention.tp_size
            dtype = dtype_names[tensor.dtype]
            entry = header.get(source)
            if entry is None:
                raise ValueError(f"{source}: missing from header of {filename}")
            got_shape = entry["shape"]
            got_dtype = entry["dtype"]
            if got_shape != shape or got_dtype != dtype:
                raise ValueError(
                    f"{source}: expected {shape} {dtype}, got {got_shape} {got_dtype}"
                )
            begin, end = entry["data_offsets"]
            expected_bytes = math.prod(shape) * tensor.element_size()
            if end - begin != expected_bytes:
                raise ValueError(
                    f"{source}: expected {expected_bytes} bytes, got {end - begin}"
                )
            offset = data_start + begin
            if rows is not None:
                offset += rows[0] * math.prod(shape[1:]) * tensor.element_size()
            specs.append(
                _BaseTensorReadSpec(
                    source, target, rows, offset, tensor.nbytes, sharded
                )
            )
        # Keep sequential file offset order inside each shard.
        specs.sort(key=lambda s: s.byte_offset)
        by_file[filename] = specs
    return by_file


def _copy_base_tensor(
    dest: torch.Tensor, value: torch.Tensor, source: str, device: torch.device
) -> None:
    if source.endswith(".W_gate_up"):
        # Native [all gates | all ups] -> SRT alternating rows.
        # Perform the interleave on GPU when ample headroom is free (100x faster
        # than CPU across 36 shards), falling back to host interleave otherwise.
        if device.type == "cuda":
            try:
                free_b, _ = torch.cuda.mem_get_info(device)
            except Exception:
                free_b = 0
            if free_b > value.nbytes + (2 << 30):
                value = value.to(device=device, non_blocking=False)
        value = torch.stack(value.chunk(2, dim=1), dim=2).reshape_as(dest)
    dest.copy_(value)


def _pinned_read_buffer(nbytes: int) -> torch.Tensor:
    # Leave room for both an unaligned file offset and a padded final read.
    size = round_up(nbytes, DIRECT_IO_ALIGN) + DIRECT_IO_ALIGN
    padded = torch.empty(size + DIRECT_IO_ALIGN, dtype=torch.uint8, pin_memory=True)
    start = -padded.data_ptr() % DIRECT_IO_ALIGN
    return padded[start : start + size]


def _pread_exact(
    fd: int,
    view: memoryview,
    offset: int,
    req_bytes: int,
    min_bytes: int,
    *,
    path: str | None = None,
    is_direct: bool = False,
) -> None:
    got = pread_into(fd, view[:req_bytes], offset, min_bytes, is_direct=is_direct)
    if got < min_bytes:
        # O_DIRECT EINVAL or an unaligned short read. Finish via buffered I/O.
        if path is None:
            raise OSError(f"unaligned O_DIRECT short read at byte {offset + got}")
        with open(path, "rb", buffering=0) as f:
            left = min_bytes - got
            _pread_exact(f.fileno(), view[got:min_bytes], offset + got, left, left)


def _interleave_gate_up(raw: torch.Tensor, dest: torch.Tensor) -> None:
    gates, ups = raw.view(dest.dtype).view_as(dest).chunk(2, dim=1)
    torch.stack((gates, ups), dim=2, out=dest.view(*gates.shape[:2], 2, dest.size(-1)))


class _PendingBatch:
    def __init__(self) -> None:
        self.remaining = 0
        self.cond = threading.Condition()
        self.errors: list[BaseException] = []

    def add(self, n: int = 1) -> None:
        with self.cond:
            self.remaining += n

    def record_error(self, err: BaseException) -> None:
        with self.cond:
            self.errors.append(err)

    def done(self) -> None:
        with self.cond:
            self.remaining -= 1
            if self.remaining == 0:
                self.cond.notify_all()

    def wait(self) -> None:
        with self.cond:
            while self.remaining:
                self.cond.wait()


_LOAD_PROGRESS_INTERVAL_BYTES = 16 << 30


class _LoadProgress:
    """Milestone logging for weight loading.

    A MAGI-2 transformer streams tens to hundreds of GiB per rank, and a cold
    page cache turns that into minutes of silence that looks like a hang.
    One line every _LOAD_PROGRESS_INTERVAL_BYTES keeps the run attributable.
    """

    def __init__(self, label: str) -> None:
        self.label = label
        self.bytes_read = 0
        self.items_done = 0
        self.started_at = time.perf_counter()
        self._next_report = _LOAD_PROGRESS_INTERVAL_BYTES

    def add(self, nbytes: int) -> None:
        self.bytes_read += nbytes
        self.items_done += 1
        if self.bytes_read >= self._next_report:
            self._next_report = self.bytes_read + _LOAD_PROGRESS_INTERVAL_BYTES
            self._report("progress")

    def _report(self, phase):
        logger.info(
            "[magi2] %s %s: %.2f GiB across %d items in %.1fs",
            self.label,
            phase,
            self.bytes_read / (1 << 30),
            self.items_done,
            time.perf_counter() - self.started_at,
        )

    def finish(self) -> None:
        if self.bytes_read >= _LOAD_PROGRESS_INTERVAL_BYTES:
            self._report("finished")


class _PendingLoadHandle(msgspec.Struct, kw_only=True):
    """In-flight async spec load returned by ``start_load_specs``."""

    batch: object
    cached_paths: list[str]
    temp_fds: list[int]
    fallback_gate_ups: list[tuple[object, object]]
    owner_buckets: list[list[_BaseTensorReadSpec]]
    targets_dest: dict[str, object]
    use_broadcast: bool
    shard: Magi2ExpertShard
    ep_group: object
    loaded: int
    read_error: object = None


class _ParallelBaseReaderPool:
    """Double-buffered pinned preadv + per-thread async H2D + streaming W_gate_up interleave.

    Reuses pinned staging buffers, GPU scratch slices, open file descriptors,
    broadcast buckets, and HIP/CUDA streams across both full-model BF16 loading
    and 40-block streaming quantized loading.
    """

    def __init__(
        self,
        *,
        device: torch.device,
        num_threads: int,
        direct_io: str,
        chunk_bytes: int | None = None,
    ) -> None:
        if direct_io not in ("never", "auto", "always"):
            raise ValueError(
                f"Unsupported SGLANG_MAGI2_LOAD_DIRECT_IO={direct_io!r}; "
                "expected 'never', 'auto', or 'always'"
            )
        self.device = (
            torch.device("cuda", torch.cuda.current_device())
            if device.type == "cuda" and device.index is None
            else device
        )
        self.direct_io = direct_io
        self.chunk_bytes = (
            _BASE_READ_CHUNK_BYTES if chunk_bytes is None else chunk_bytes
        )
        self._queue: queue.SimpleQueue = queue.SimpleQueue()
        self._errors: list[BaseException] = []
        self._streams: list[torch.cuda.Stream] = []
        self._threads: list[threading.Thread] = []
        self._fd_lock = threading.Lock()
        self._fd_cache: dict[str, tuple[int, bool]] = {}
        self._fd_refcounts: dict[str, int] = defaultdict(int)
        self._direct_cache: dict[str, bool] = {}
        self._counted_files: set[str] = set()
        self._direct_file_set: set[str] = set()
        self._broadcast_bucket: torch.Tensor | None = None
        self.direct_files = 0
        self.total_files = 0
        self.bytes_read = 0

        ready: queue.SimpleQueue = queue.SimpleQueue()
        try:
            for _ in range(num_threads):
                t = threading.Thread(
                    target=self._worker_loop, args=(ready,), daemon=True
                )
                t.start()
                self._threads.append(t)
            for _ in self._threads:
                stream = ready.get()
                if stream is not None:
                    self._streams.append(stream)
            if self._errors:
                raise self._errors[0]
        except BaseException:
            self.close()
            raise

    def __enter__(self) -> _ParallelBaseReaderPool:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _worker_loop(self, ready: queue.SimpleQueue) -> None:
        stream: torch.cuda.Stream | None = None
        try:
            torch.cuda.set_device(self.device)
            stream = torch.cuda.Stream(device=self.device)
            stagings = [_pinned_read_buffer(self.chunk_bytes) for _ in range(2)]
            views = [memoryview(buf.numpy()) for buf in stagings]
            h2d_done = [torch.cuda.Event() for _ in stagings]
            for event in h2d_done:
                event.record(stream)
            gpu_scratch: torch.Tensor | None = None
        except BaseException as err:
            self._errors.append(err)
            ready.put(None)
            return
        ready.put(stream)

        slot = 0
        while (item := self._queue.get()) is not None:
            (
                kind,
                fd,
                is_direct,
                path,
                file_off,
                length,
                dest,
                in_inf_mode,
                batch,
            ) = item
            try:
                h2d_done[slot].synchronize()
                if is_direct:
                    aligned_off = file_off & ~(DIRECT_IO_ALIGN - 1)
                    lead = file_off - aligned_off
                    req_bytes = round_up(lead + length, DIRECT_IO_ALIGN)
                    _pread_exact(
                        fd,
                        views[slot],
                        aligned_off,
                        req_bytes,
                        lead + length,
                        path=path,
                        is_direct=True,
                    )
                    host_slice = stagings[slot][lead : lead + length]
                else:
                    _pread_exact(fd, views[slot], file_off, length, length)
                    host_slice = stagings[slot][:length]

                with (
                    torch.inference_mode(in_inf_mode),
                    torch.no_grad(),
                    torch.cuda.stream(stream),
                ):
                    if kind == "raw":
                        dest.copy_(host_slice, non_blocking=True)
                        h2d_done[slot].record(stream)
                    else:
                        # kind == "gate_up": interleave [gates | ups] directly into dest.
                        if gpu_scratch is None:
                            gpu_scratch = torch.empty(
                                self.chunk_bytes, dtype=torch.uint8, device=self.device
                            )
                        gpu_raw = gpu_scratch[:length]
                        gpu_raw.copy_(host_slice, non_blocking=True)
                        h2d_done[slot].record(stream)
                        _interleave_gate_up(gpu_raw, dest)
                slot ^= 1
            except BaseException as err:
                batch.record_error(err)
            finally:
                # Clear references to destination GPU tensors so idle workers
                # never retain released BF16 block weights across iterations.
                dest = None
                item = None
                batch.done()

    def _should_use_direct(self, path: str) -> bool:
        if self.direct_io == "never":
            return False
        if self.direct_io == "always":
            return True
        with self._fd_lock:
            cached = self._direct_cache.get(path)
        if cached is None:
            cached = not page_cache_is_hot(path)
            with self._fd_lock:
                self._direct_cache.setdefault(path, cached)
                cached = self._direct_cache[path]
        return cached

    def _acquire_fd(self, path: str) -> tuple[int, bool, bool]:
        """Return ``(fd, is_direct, is_cached)``, caching open descriptors across calls."""
        with self._fd_lock:
            entry = self._fd_cache.get(path)
            if entry is not None:
                self._fd_refcounts[path] += 1
                return entry[0], entry[1], True

        fd, is_direct = open_for_read(path, self._should_use_direct(path))
        with self._fd_lock:
            if path not in self._counted_files:
                self._counted_files.add(path)
                self.total_files += 1
                if is_direct:
                    self._direct_file_set.add(path)
                    self.direct_files += 1

            # Recheck after blocking open() in case another thread populated the cache.
            existing = self._fd_cache.get(path)
            if existing is not None:
                os.close(fd)
                self._fd_refcounts[path] += 1
                return existing[0], existing[1], True

            if len(self._fd_cache) >= _BASE_MAX_OPEN_FILES:
                evict_path = next(
                    (p for p in self._fd_cache if self._fd_refcounts.get(p, 0) == 0),
                    None,
                )
                if evict_path is not None:
                    evict_fd, _ = self._fd_cache.pop(evict_path)
                    os.close(evict_fd)
                else:
                    return fd, is_direct, False

            self._fd_cache[path] = (fd, is_direct)
            self._fd_refcounts[path] += 1
            return fd, is_direct, True

    def _release_fds(self, cached_paths: list[str], temp_fds: list[int]) -> None:
        with self._fd_lock:
            for path in cached_paths:
                self._fd_refcounts[path] = max(0, self._fd_refcounts[path] - 1)
        for fd in temp_fds:
            os.close(fd)

    def _enqueue_item(self, batch: _PendingBatch, item: tuple) -> None:
        batch.add()
        try:
            self._queue.put(item)
        except BaseException:
            batch.done()
            raise

    def abort_pending(self, handle: _PendingLoadHandle) -> None:
        """Wait for an abandoned in-flight handle and release its file descriptors."""
        if handle.batch is None and not (handle.cached_paths or handle.temp_fds):
            return
        try:
            if handle.batch is not None:
                handle.batch.wait()
        finally:
            self._release_fds(handle.cached_paths, handle.temp_fds)
            handle.batch = None
            handle.cached_paths.clear()
            handle.temp_fds.clear()

    def _enqueue_file_specs(
        self,
        fn: str,
        fd: int,
        is_direct: bool,
        file_specs: list[_BaseTensorReadSpec],
        targets_dest: dict[str, torch.Tensor],
        fallback_gate_ups: list[tuple[torch.Tensor, torch.Tensor]],
        in_inf_mode: bool,
        batch: _PendingBatch,
    ) -> None:
        for spec in file_specs:
            if spec.byte_length == 0:
                continue
            dest = targets_dest[spec.target]
            self.bytes_read += spec.byte_length
            # Gate/up interleaving needs whole experts. Other reads can
            # target arbitrary byte ranges, including the oversized fallback.
            kind = "raw"
            unit_bytes = 1
            if spec.source.endswith(".W_gate_up"):
                _, two_inter, head_dim = dest.shape
                expert_bytes = two_inter * head_dim * dest.element_size()
                if expert_bytes <= self.chunk_bytes:
                    kind = "gate_up"
                    unit_bytes = expert_bytes
                else:
                    raw = torch.empty(
                        spec.byte_length, dtype=torch.uint8, device=self.device
                    )
                    fallback_gate_ups.append((dest, raw))
                    dest = raw
            else:
                dest = dest.view(torch.uint8).reshape(-1)

            units_per_chunk = self.chunk_bytes // unit_bytes
            for start in range(0, len(dest), units_per_chunk):
                stop = min(start + units_per_chunk, len(dest))
                self._enqueue_item(
                    batch,
                    (
                        kind,
                        fd,
                        is_direct,
                        fn,
                        spec.byte_offset + start * unit_bytes,
                        (stop - start) * unit_bytes,
                        dest[start:stop],
                        in_inf_mode,
                        batch,
                    ),
                )

    def start_load_specs(
        self,
        specs_by_file: dict[str, list[_BaseTensorReadSpec]],
        state_map: dict[str, torch.Tensor],
        *,
        shard: Magi2ExpertShard,
        ep_group: dist.ProcessGroup | None,
    ) -> _PendingLoadHandle:
        """Enqueue async disk reads + H2D for ``specs_by_file``; finish via ``finish_load_specs``."""
        use_broadcast = (
            isinstance(ep_group, dist.ProcessGroup)
            and dist.is_initialized()
            and shard.ep_size > 1
        )
        sharded_by_file = defaultdict(list)
        replicated_all = []
        targets_dest = {}
        for fn, specs in specs_by_file.items():
            for spec in specs:
                dest = state_map.pop(spec.target)
                assert dest.is_contiguous(), f"{spec.target} must be contiguous"
                targets_dest[spec.target] = dest
                if spec.sharded or not use_broadcast:
                    sharded_by_file[fn].append(spec)
                else:
                    replicated_all.append((fn, spec))

        # Deterministically stripe replicated dense weights across EP ranks so
        # each rank reads ~1/ep_size of replicated bytes from storage, then
        # broadcasts over xGMI/NVLink.
        owner_buckets: list[list[_BaseTensorReadSpec]] = [
            [] for _ in range(shard.ep_size)
        ]
        if use_broadcast and replicated_all:
            rank_bytes = [0] * shard.ep_size
            for fn, spec in sorted(
                replicated_all, key=lambda x: (-x[1].byte_length, x[1].target)
            ):
                owner = min(range(shard.ep_size), key=rank_bytes.__getitem__)
                owner_buckets[owner].append(spec)
                rank_bytes[owner] += spec.byte_length
                if owner == shard.ep_rank:
                    sharded_by_file[fn].append(spec)

        # Stagger shard visit order across ranks to minimize inode lock contention.
        filenames = sorted(sharded_by_file)
        if len(filenames) > 1 and shard.ep_size > 1:
            shift = (shard.ep_rank * len(filenames)) // shard.ep_size
            filenames = filenames[shift:] + filenames[:shift]

        start = torch.cuda.current_stream(self.device).record_event()
        for stream in self._streams:
            stream.wait_event(start)

        handle = _PendingLoadHandle(
            batch=None,
            cached_paths=[],
            temp_fds=[],
            fallback_gate_ups=[],
            owner_buckets=owner_buckets,
            targets_dest=targets_dest,
            use_broadcast=use_broadcast,
            shard=shard,
            ep_group=ep_group,
            loaded=len(targets_dest),
        )
        try:
            for i in range(0, len(filenames), _BASE_MAX_OPEN_FILES):
                # Drain previous chunk before reusing any descriptors. The last
                # stays in flight while the previous block is being quantized.
                self._drain(handle)
                handle.batch = _PendingBatch()
                for fn in filenames[i : i + _BASE_MAX_OPEN_FILES]:
                    fd, direct, cached = self._acquire_fd(fn)
                    if cached:
                        handle.cached_paths.append(fn)
                    else:
                        handle.temp_fds.append(fd)
                    self._enqueue_file_specs(
                        fn,
                        fd,
                        direct,
                        sorted(sharded_by_file[fn], key=lambda s: s.byte_offset),
                        targets_dest,
                        handle.fallback_gate_ups,
                        torch.is_inference_mode_enabled(),
                        handle.batch,
                    )
        except BaseException as err:
            handle.read_error = err
            self.abort_pending(handle)
        return handle

    def _drain(self, handle):
        batch = handle.batch
        self.abort_pending(handle)
        if handle.read_error is None and batch is not None and batch.errors:
            handle.read_error = batch.errors[0]

    @staticmethod
    def _broadcast_batches(owner_buckets):
        """Use identical byte boundaries for allocation and broadcast."""
        for owner, specs in enumerate(owner_buckets):
            pending = []
            size = 0
            for spec in specs:
                n = spec.byte_length
                if not n:
                    continue
                if pending and size + n > _BASE_BROADCAST_BUCKET_BYTES:
                    yield owner, pending, size
                    pending = []
                    size = 0
                if n > _BASE_BROADCAST_BUCKET_BYTES:
                    yield owner, [(spec.target, 0, n)], n
                else:
                    pending.append((spec.target, size, size + n))
                    size += n
            if pending:
                yield owner, pending, size

    def _ensure_broadcast_bucket(
        self, owner_buckets: list[list[_BaseTensorReadSpec]]
    ) -> torch.Tensor | None:
        max_small = max(
            (
                size
                for _, _, size in self._broadcast_batches(owner_buckets)
                if size <= _BASE_BROADCAST_BUCKET_BYTES
            ),
            default=0,
        )
        if max_small <= 0:
            return None
        if self._broadcast_bucket is None or self._broadcast_bucket.numel() < max_small:
            self._broadcast_bucket = torch.empty(
                max_small, dtype=torch.uint8, device=self.device
            )
        return self._broadcast_bucket

    def finish_load_specs(self, handle: _PendingLoadHandle) -> int:
        """Complete an in-flight ``_PendingLoadHandle`` and run EP broadcast if needed."""
        bucket = None
        try:
            self._drain(handle)
            main_stream = torch.cuda.current_stream(self.device)
            for stream in self._streams:
                main_stream.wait_stream(stream)

            for dest, raw_gpu in handle.fallback_gate_ups:
                _interleave_gate_up(raw_gpu, dest)
            handle.fallback_gate_ups.clear()

            # Agree on allocation failures before starting any broadcasts.
            if handle.use_broadcast and handle.read_error is None:
                bucket = self._ensure_broadcast_bucket(handle.owner_buckets)
        except BaseException as err:
            if handle.read_error is None:
                handle.read_error = err

        try:
            group = handle.ep_group if handle.use_broadcast else None
            agree_on_read_success(
                handle.read_error, "magi2 base weights", self.device, group
            )
            if handle.use_broadcast:
                self._broadcast_replicated(handle, bucket)
        finally:
            # Release references to destination tensors immediately so subsequent
            # release_bf16=True calls free BF16 HBM without being pinned by handle.
            handle.targets_dest.clear()
            handle.owner_buckets.clear()
            handle.fallback_gate_ups.clear()

        return handle.loaded

    def load_specs(
        self,
        specs_by_file: dict[str, list[_BaseTensorReadSpec]],
        state_map: dict[str, torch.Tensor],
        *,
        shard: Magi2ExpertShard,
        ep_group: dist.ProcessGroup | None,
    ) -> int:
        """Load all specs into GPU tensors in ``state_map``, popping loaded keys."""
        handle = self.start_load_specs(
            specs_by_file, state_map, shard=shard, ep_group=ep_group
        )
        return self.finish_load_specs(handle)

    def _broadcast_replicated(self, handle, bucket):
        group = handle.ep_group
        for owner, batch, size in self._broadcast_batches(handle.owner_buckets):
            src = dist.get_global_rank(group, owner)
            parts = [
                handle.targets_dest[key].view(torch.uint8).reshape(-1)
                for key, _, _ in batch
            ]
            if size > _BASE_BROADCAST_BUCKET_BYTES:
                dist.broadcast(parts[0], src=src, group=group)
                continue
            view = bucket[:size]
            if owner == handle.shard.ep_rank:
                for tensor, (_, lo, hi) in zip(parts, batch):
                    view[lo:hi].copy_(tensor)
            dist.broadcast(view, src=src, group=group)
            if owner != handle.shard.ep_rank:
                for tensor, (_, lo, hi) in zip(parts, batch):
                    tensor.copy_(view[lo:hi])

    def close(self) -> None:
        first_err: BaseException | None = None
        try:
            for _ in self._threads:
                self._queue.put(None)
            for t in self._threads:
                t.join()
            self._threads.clear()
            for stream in self._streams:
                try:
                    stream.synchronize()
                except BaseException as err:
                    if first_err is None:
                        first_err = err
            self._streams.clear()
        finally:
            with self._fd_lock:
                fds = [fd for fd, _ in self._fd_cache.values()]
                self._fd_cache.clear()
                self._fd_refcounts.clear()
            for fd in fds:
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._broadcast_bucket = None
        if first_err is not None:
            raise first_err


def _resolve_base_load_threads(ep_size: int) -> int:
    configured = envs.SGLANG_MAGI2_LOAD_THREADS
    if configured and configured > 0:
        return min(32, max(1, int(configured)))
    return 8 if ep_size >= 4 else 16


def _group_base_plan_by_owner(
    plan: dict[str, list[_BaseTensorReadSpec]],
) -> tuple[
    dict[str, list[_BaseTensorReadSpec]],
    dict[int, dict[str, list[_BaseTensorReadSpec]]],
]:
    adapters: dict[str, list[_BaseTensorReadSpec]] = defaultdict(list)
    by_block: dict[int, dict[str, list[_BaseTensorReadSpec]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for filename, specs in sorted(plan.items()):
        for spec in specs:
            if spec.target.startswith("blocks."):
                idx = int(spec.target.split(".", 2)[1])
                by_block[idx][filename].append(spec)
            else:
                adapters[filename].append(spec)
    return adapters, by_block


def _legacy_load_base_specs(
    specs_by_file: dict[str, list[_BaseTensorReadSpec]],
    state_map: dict[str, torch.Tensor],
    device: torch.device,
    *,
    pack_model: Magi2BaseDiT | None = None,
) -> tuple[int, int]:
    """Serial safe_open fallback shared by full and blockwise loads."""
    loaded = 0
    progress = _LoadProgress("base serial read")
    for filename, specs in sorted(specs_by_file.items()):
        file_bytes = 0
        with safe_open(filename, framework="pt", device="cpu") as f:
            for spec in specs:
                value = _read_rows(f, spec.source, row_range=spec.rows)
                dest = state_map.pop(spec.target)
                if pack_model is not None and ".moe_mlp.W_" in spec.source:
                    module, name = spec.target.rsplit(".", 1)
                    experts = pack_model.get_submodule(module)
                    heads = (head.cuda() for head in value.chunk(experts.num_heads))
                    if spec.source.endswith(".W_gate_up"):
                        heads = (
                            torch.stack(head.chunk(2, dim=1), dim=2).flatten(1, 2)
                            for head in heads
                        )
                    experts.pack_weight(name, heads, device)
                else:
                    _copy_base_tensor(dest, value, spec.source, device)
                    file_bytes += value.numel() * value.element_size()
                del value
                loaded += 1
        progress.add(file_bytes)
    progress.finish()
    return loaded, progress.bytes_read


_CPU_BROADCAST_STAGING_BYTES = 256 * 1024 * 1024


def _stripe_replicated_specs(
    plan: dict[str, list[_BaseTensorReadSpec]],
    *,
    ep_size: int,
    ep_rank: int,
) -> tuple[dict[str, list[_BaseTensorReadSpec]], dict[str, int]]:
    """Split ``plan`` into this rank's own reads plus a remote-owner map.

    ``.moe_mlp.`` specs are already row-sharded per rank (``spec.sharded``) and
    always stay local. Every other spec is byte-for-byte identical on every
    rank -- the dense attention/modality/adapter weights -- so only one rank
    needs to read it from disk; the deterministic greedy striping below picks
    that rank and the caller broadcasts the bytes to the rest afterward.
    """
    owned: dict[str, list[_BaseTensorReadSpec]] = defaultdict(list)
    owner_of: dict[str, int] = {}
    rank_bytes = [0] * ep_size
    replicated_all: list[tuple[str, _BaseTensorReadSpec]] = []
    for filename, specs in plan.items():
        for spec in specs:
            if spec.sharded:
                owned[filename].append(spec)
            else:
                replicated_all.append((filename, spec))
    for filename, spec in sorted(
        replicated_all, key=lambda item: (-item[1].byte_length, item[1].target)
    ):
        owner = min(range(ep_size), key=rank_bytes.__getitem__)
        rank_bytes[owner] += spec.byte_length
        owner_of[spec.target] = owner
        if owner == ep_rank:
            owned[filename].append(spec)
    return dict(owned), owner_of


def _read_striped_block(block, index, plan, shard, threads):
    """Read only local BF16 bytes. The loader thread owns device operations."""
    owned, owners = _stripe_replicated_specs(
        plan, ep_size=shard.ep_size, ep_rank=shard.ep_rank
    )
    block.to_empty(device="cpu")
    state = block.state_dict(prefix=f"blocks.{index}.")
    targets = {spec.target for specs in plan.values() for spec in specs}
    if state.keys() != targets:
        raise ValueError(f"Incomplete MAGI-2 block {index} read plan")
    size, _ = _load_cpu_read_plan(owned, state, threads)
    return size, owners, len(state)


def _stage_striped_block(block, index, future, shard, group, device, status):
    error = None
    try:
        size, owners, count = future.result()
        prefix = f"blocks.{index}."
        host = block.state_dict(prefix=prefix)
        block.to_empty(device=device)
        state = block.state_dict(prefix=prefix)
        for name, target in state.items():
            if owners.get(name, shard.ep_rank) == shard.ep_rank:
                target.copy_(host[name])
        del host
        transfers = [
            (
                state[name].view(-1).view(torch.uint8),
                dist.get_global_rank(group, owner),
                owner,
            )
            for name, owner in sorted(owners.items())
        ]
    except Exception as exc:
        error = exc
    agree_on_read_success(
        error, f"MAGI-2 staged block {index}", device, group, status_buf=status
    )
    received = 0
    for data, source, owner in transfers:
        # Broadcast into the final device tensor to avoid an intermediate D2H.
        for chunk in data.split(_CPU_BROADCAST_STAGING_BYTES):
            if chunk.numel():
                dist.broadcast(chunk, src=source, group=group)
        if owner != shard.ep_rank:
            received += data.numel()
    return size, received, count


def _broadcast_cpu_tensor_via_device_group(
    tensor: torch.Tensor,
    *,
    is_owner: bool,
    global_src: int,
    group: dist.ProcessGroup,
    staging: torch.Tensor,
) -> None:
    """Move one CPU tensor's bytes to every rank over an HCCL/NCCL device group.

    Device collectives cannot carry CPU tensors directly, but every rank here
    still has its own accelerator idle during host-memory weight loading, so a
    short H2D/D2H stage around the broadcast is cheap next to the disk read it
    replaces. The owner's ``tensor`` already holds the bytes just read from
    disk; every other rank's ``tensor`` is the correctly shaped destination the
    checkpoint loader allocated, not yet written.
    """
    flat = tensor.reshape(-1).view(torch.uint8)
    chunk_size = staging.numel()
    for start in range(0, flat.numel(), chunk_size):
        chunk = flat[start : start + chunk_size]
        view = staging[: chunk.numel()]
        if is_owner:
            view.copy_(chunk)
        dist.broadcast(view, src=global_src, group=group)
        if not is_owner:
            chunk.copy_(view)


def _load_cpu_read_plan(
    plan: dict[str, list[_BaseTensorReadSpec]],
    state: dict[str, torch.Tensor],
    num_threads: int,
    *,
    shard: Magi2ExpertShard | None = None,
    cpu_broadcast_group: dist.ProcessGroup | None = None,
) -> tuple[int, int]:
    """Read contiguous CPU offload weights directly into final storage.

    When ``shard`` and ``cpu_broadcast_group`` are given, the dense weights
    replicated across every EP rank are striped across ranks first: each rank
    reads only its ~1/ep_size share from disk, and a device-group broadcast
    fills in the rest. Left unstriped, every one of the co-located ranks reads
    the full dense portion independently -- ep_size-fold redundant bytes that
    also contend for the same disk, which is why an 8-rank A5 box measured load
    times from 148s to 298s for the identical per-rank byte count.
    """
    import numpy as np

    use_broadcast = (
        shard is not None
        and shard.ep_size > 1
        and cpu_broadcast_group is not None
        and dist.is_initialized()
    )
    owner_of: dict[str, int] = {}
    if use_broadcast:
        owned_plan, owner_of = _stripe_replicated_specs(
            plan, ep_size=shard.ep_size, ep_rank=shard.ep_rank
        )
    else:
        owned_plan = plan

    def read_shard(item):
        filename, specs = item
        count = 0
        with open(filename, "rb", buffering=0) as f:
            for spec in specs:
                dest = state[spec.target].detach()
                if not dest.is_contiguous() or dest.nbytes != spec.byte_length:
                    raise ValueError(f"Invalid destination for {spec.target}")
                data = dest.reshape(-1).view(torch.uint8).numpy()
                if not spec.source.endswith(".W_gate_up") or not spec.byte_length:
                    n = spec.byte_length
                    _pread_exact(f.fileno(), memoryview(data), spec.byte_offset, n, n)
                else:
                    # Shuffle one chunk of whole experts at a time, avoiding an
                    # extra tensor-sized allocation and a second destination copy.
                    experts, rows = dest.shape[:2]
                    if rows % 2:
                        raise ValueError(f"Unpaired gate/up rows for {spec.target}")
                    stride = spec.byte_length // experts
                    batch = min(experts, max(1, _BASE_READ_CHUNK_BYTES // stride))
                    buf = np.empty(batch * stride, dtype=np.uint8)
                    for start in range(0, experts, batch):
                        size = min(batch, experts - start)
                        off, n = start * stride, size * stride
                        _pread_exact(
                            f.fileno(), memoryview(buf), spec.byte_offset + off, n, n
                        )
                        raw = buf[:n].reshape(size, 2, rows // 2, -1)
                        out = data[off : off + n].reshape(size, rows // 2, 2, -1)
                        out[:] = raw.swapaxes(1, 2)
                count += spec.byte_length
        return count

    progress = _LoadProgress("base CPU read")
    read_error = None
    try:
        with ThreadPoolExecutor(max_workers=num_threads) as pool:
            for count in pool.map(read_shard, owned_plan.items()):
                progress.add(count)
    except Exception as exc:
        if not use_broadcast or not owner_of:
            raise
        read_error = exc
    progress.finish()

    broadcast_bytes = 0
    if use_broadcast and owner_of:
        from sglang.multimodal_gen.runtime.platforms import current_platform

        device = current_platform.get_local_torch_device()
        # Keep the agreement buffer available if the larger staging allocation fails.
        status = torch.empty(1, dtype=torch.int64, device=device)
        if read_error is None:
            try:
                staging = torch.empty(
                    min(
                        _CPU_BROADCAST_STAGING_BYTES,
                        max(1, max(state[t].nbytes for t in owner_of)),
                    ),
                    dtype=torch.uint8,
                    device=device,
                )
            except Exception as exc:
                read_error = exc
        agree_on_read_success(
            read_error,
            "MAGI-2 host weights",
            device,
            cpu_broadcast_group,
            status_buf=status,
        )
        # One pass, same order on every rank: each target's broadcast is a
        # single collective call that every rank in the group must enter --
        # an owner-only and a receiver-only pass would call broadcast() for
        # different targets at the same loop position and deadlock.
        for target, owner in sorted(owner_of.items()):
            is_owner = owner == shard.ep_rank
            global_src = dist.get_global_rank(cpu_broadcast_group, owner)
            _broadcast_cpu_tensor_via_device_group(
                state[target],
                is_owner=is_owner,
                global_src=global_src,
                group=cpu_broadcast_group,
                staging=staging,
            )
            if not is_owner:
                broadcast_bytes += state[target].nbytes
    return progress.bytes_read, broadcast_bytes


class _ExpertRead(msgspec.Struct, frozen=True):
    path: str
    spec: _BaseTensorReadSpec
    experts: nn.Module
    name: str
    shape: torch.Size

    @property
    def head_bytes(self) -> int:
        return self.spec.byte_length // self.experts.num_heads

    def submit(self, pool, fd, direct, head, host, *, fallback_path, head_count=1):
        start = self.spec.byte_offset + head * self.head_bytes
        length = head_count * self.head_bytes
        align = DIRECT_IO_ALIGN if direct else 1
        lead = start % align
        chunk = round_up(_BASE_READ_CHUNK_BYTES, align)
        view = memoryview(host.numpy())
        futures = []
        for pos in range(0, lead + length, chunk):
            need = min(chunk, lead + length - pos)
            req = round_up(need, align)
            futures.append(
                pool.submit(
                    _pread_exact,
                    fd,
                    view[pos : pos + req],
                    start - lead + pos,
                    req,
                    need,
                    path=fallback_path,
                    is_direct=direct,
                )
            )
        return futures, host[lead : lead + length]


def _packed_parts(size: int, experts: int, *, pinned=False):
    return (
        torch.empty(size, dtype=torch.uint8, pin_memory=pinned),
        torch.empty(size // 2, dtype=torch.uint8, pin_memory=pinned),
        torch.empty(experts, dtype=torch.int32, pin_memory=pinned),
    )


def _drain_packed_head(parts, buffers, head, pinned, copy_pool):
    """Copy large low/high arrays in parallel and keep the pinned slot busy until drained."""

    def copy_chunk(src, dest):
        dest[:] = src

    futures = []
    for part, dest, staging in zip(parts, buffers, pinned, strict=True):
        n = part.numel()
        target = dest[head * n : (head + 1) * n]
        if part.dtype == torch.int32:
            target.copy_(staging[:n])
            continue
        src, dst = staging[:n].numpy(), target.numpy()
        chunk = 64 << 20
        for start in range(0, n, chunk):
            sl = slice(start, start + chunk)
            futures.append(copy_pool.submit(copy_chunk, src[sl], dst[sl]))
    return futures


def _install_packed(item, buffers, packed):
    # Fixed-size CPU parts are already written into their final buffers.
    mod = _PackedExperts.__new__(_PackedExperts)
    nn.Module.__init__(mod)
    mod.shape = item.shape
    mod.num_heads = item.experts.num_heads
    mod.escapes = [parts[-2].numel() for parts in packed]
    tensors = (*buffers, *(torch.cat(col) for col in zip(*packed)))
    for name, tensor in zip(
        ("low", "high", "top", "index", "value"), tensors, strict=True
    ):
        setattr(mod, name, nn.Parameter(tensor, requires_grad=False))
    delattr(item.experts, item.name)
    setattr(item.experts, item.name + "_packed", mod)


def _split_expert_plan(model, plan, state):
    other = defaultdict(list)
    items = []
    for path, specs in sorted(plan.items()):
        for spec in specs:
            if ".moe_mlp.W_" not in spec.source:
                other[path].append(spec)
                continue
            module, name = spec.target.rsplit(".", 1)
            experts = model.get_submodule(module)
            shape = state.pop(spec.target).shape
            head_shape = torch.Size((shape[0] // experts.num_heads, *shape[1:]))
            items.append(_ExpertRead(path, spec, experts, name, head_shape))
    return other, items


def _stream_expert_plan(model, plan, *, device, direct_io, heads_per_slot, num_slots):
    from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_streaming import (
        Magi2ExpertStream,
    )

    resident, items = _split_expert_plan(model, plan, model.state_dict())
    tables = defaultdict(dict)
    for item in items:
        tables[item.experts][item.name] = item
    # Execution order differs from file order, and a head can span two shards.
    pairs = []
    for index in sorted(model.config.moe_layers):
        experts = model.blocks[index].mlp.moe_mlp.experts
        pair = tables[experts]
        pairs.append((pair["w13_weight"], pair["w2"]))
    stream = Magi2ExpertStream(
        pairs,
        device=device,
        direct_io=direct_io,
        heads_per_slot=heads_per_slot,
        num_slots=num_slots,
    )
    model.expert_stream = stream
    for experts in tables:
        experts._maybe_release_bf16_weights(True)
        experts.expert_stream = stream
    return resident


def _load_cpu_packed_plan(
    model: Magi2BaseDiT,
    plan: dict[str, list[_BaseTensorReadSpec]],
    state: dict[str, torch.Tensor],
    *,
    target_device: torch.device,
    shard: Magi2ExpertShard,
    ep_group: dist.ProcessGroup | None,
    num_threads: int,
    direct_io: str,
) -> tuple[int, int, int]:
    """Double-buffer reads, GPU BF16 packing, and optional D2H into CPU parameters."""
    from sglang.kernels.ops.diffusion import magi2_pack_bf16

    if direct_io not in ("never", "auto", "always"):
        raise ValueError(f"Unsupported SGLANG_MAGI2_LOAD_DIRECT_IO={direct_io!r}")

    other, items = _split_expert_plan(model, plan, state)
    bytes_read = 0
    direct_files = set()
    if other and target_device.type == "cuda":
        with _ParallelBaseReaderPool(
            device=target_device, num_threads=num_threads, direct_io=direct_io
        ) as pool:
            pool.load_specs(other, state, shard=shard, ep_group=ep_group)
            bytes_read = pool.bytes_read
            direct_files.update(pool._direct_file_set)
    elif other:
        bytes_read, _ = _load_cpu_read_plan(other, state, num_threads)
        for specs in other.values():
            for spec in specs:
                state.pop(spec.target)
    if not items:
        return bytes_read, len(direct_files), len(other)

    cpu = target_device.type == "cpu"
    device = torch.device("cuda", torch.cuda.current_device()) if cpu else target_device
    capacity = max(item.head_bytes for item in items)
    staging = [_pinned_read_buffer(capacity) for _ in range(2)]
    if cpu:
        size = max(item.shape.numel() for item in items)
        count = max(item.shape[0] for item in items)
        pinned = [_packed_parts(size, count, pinned=True) for _ in range(2)]

    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(torch.cuda.current_stream(device))
    h2d = [torch.cuda.Event(), torch.cuda.Event()]
    d2h = torch.cuda.Event()
    for event in h2d:
        event.record(stream)
    drains = [[], []]
    tasks = [(item, h) for item in items for h in range(item.experts.num_heads)]
    fds = {}

    def submit(idx):
        item, head = tasks[idx]
        if item.path not in fds:
            direct = direct_io == "always" or (
                direct_io == "auto" and not page_cache_is_hot(item.path)
            )
            fds[item.path] = open_for_read(item.path, direct)
            if fds[item.path][1]:
                direct_files.add(item.path)
        slot = idx % 2
        h2d[slot].synchronize()
        return item.submit(
            io_pool, *fds[item.path], head, staging[slot], fallback_path=item.path
        )

    try:
        with (
            ThreadPoolExecutor(max_workers=num_threads) as io_pool,
            ThreadPoolExecutor(max_workers=num_threads) as copy_pool,
            torch.cuda.stream(stream),
        ):
            gpu_raw = torch.empty(capacity, dtype=torch.uint8, device=device)
            pending = submit(0)
            for idx, (item, head) in enumerate(tasks):
                slot = idx % 2
                futures, host = pending
                for future in futures:
                    future.result()
                # Items are ordered by filename. No reads from this fd are
                # outstanding once its last head lands in pinned memory.
                if idx + 1 == len(tasks) or tasks[idx + 1][0].path != item.path:
                    os.close(fds.pop(item.path)[0])
                bytes_read += item.head_bytes
                raw = gpu_raw[: item.head_bytes]
                raw.copy_(host, non_blocking=True)
                h2d[slot].record(stream)
                if idx + 1 < len(tasks):
                    pending = submit(idx + 1)
                for future in drains[slot]:
                    future.result()

                weight = raw.view(torch.bfloat16).view(item.shape)
                if item.spec.source.endswith(".W_gate_up"):
                    weight = torch.stack(weight.chunk(2, dim=1), dim=2).flatten(1, 2)
                parts = magi2_pack_bf16(weight)
                del weight
                heads = item.experts.num_heads
                if head == 0:
                    packed = []
                    buffers = ()
                if cpu:
                    for dest, src in zip(pinned[slot], parts[:3], strict=True):
                        dest[: src.numel()].copy_(src, non_blocking=True)
                    d2h.record(stream)
                    packed.append((parts[3].cpu(), parts[4].cpu()))
                    if head == 0:
                        buffers = _packed_parts(
                            heads * item.shape.numel(), heads * item.shape[0]
                        )
                    d2h.synchronize()
                    drains[slot] = _drain_packed_head(
                        parts[:3], buffers, head, pinned[slot], copy_pool
                    )
                else:
                    packed.append(parts)
                del parts
                if head + 1 == heads:
                    _install_packed(item, buffers, packed)
                    packed.clear()
            # New parameters aren't consumed until the loader returns.
            for futures in drains:
                for future in futures:
                    future.result()
    finally:
        try:
            stream.synchronize()
        finally:
            for fd, _ in fds.values():
                os.close(fd)
    return bytes_read, len(direct_files), len(plan)


def _load_offline_quant_description(
    component_path: str,
) -> dict[str, object] | None:
    """Load a ModelSlim description before any checkpoint tensor is read."""
    candidates = (
        "quant_description.json",
        "quant_model_description.json",
    )
    description_path = next(
        (
            os.path.join(component_path, name)
            for name in candidates
            if os.path.isfile(os.path.join(component_path, name))
        ),
        None,
    )
    if description_path is None:
        return None
    try:
        with open(description_path) as f:
            quant_description = json.load(f)
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"Cannot read MAGI-2 ModelSlim description {description_path}: {exc}"
        ) from exc
    if not isinstance(quant_description, dict):
        raise ValueError(
            f"MAGI-2 ModelSlim description {description_path} must be a mapping"
        )
    return quant_description


def _load_base_mx(model, path, shard, description, device):
    from sglang.multimodal_gen.runtime.layers.quantization.magi2_mx import (
        Magi2NpuHeadExperts,
        Magi2NpuQuantLinear,
    )
    from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
        Magi2ModalityLinear,
        swiglu7_interleaved,
    )
    from sglang.multimodal_gen.runtime.models.dits.magi2_moe import (
        Magi2MultiHeadExperts,
    )

    schemes = {
        "W8A8_MXFP8": "mxfp8",
        "W4A8_MXFP": "w4a8_mxfp",
        "W4A4_MXFP4": "mxfp4_npu",
    }
    files = _read_weight_map(path)
    converted = 0

    def read(key, shape, dtype):
        rows = shard.row_range if ".moe_mlp." in key else None
        with safe_open(files.pop(key), framework="pt", device="cpu") as handle:
            expected = list(shape)
            if rows is not None:
                expected[0] *= shard.ep_size
            if handle.get_slice(key).get_shape() != expected:
                raise ValueError(f"{key}: expected shape {expected}")
            value = _read_rows(handle, key, row_range=rows)
        if value.dtype != dtype:
            raise ValueError(f"{key}: expected {dtype}, got {value.dtype}")
        return value.to(device, copy=True)

    def tables(key, weight, scheme):
        *leading, width = weight.shape
        if width % 64:
            raise ValueError(f"{key}: MX requires a multiple of 64 channels")
        fp8 = scheme == "mxfp8"
        payload = read(
            key,
            (*leading, width if fp8 else width // 2),
            torch.float8_e4m3fn if fp8 else torch.uint8,
        )
        scale = read(
            key.removesuffix(".weight") + ".weight_scale",
            (*leading, width // 32),
            torch.uint8,
        )
        if key.endswith(".W_gate_up"):
            # Base stores concatenated gate and up rows. Scales follow the same permutation.
            payload, scale = (
                torch.stack(t.chunk(2, 1), 2).reshape_as(t) for t in (payload, scale)
            )
        return payload, scale

    for prefix, owner in [
        ("pre_adapter", model.pre_adapter),
        ("post_adapter", model.post_adapter),
        *((f"blocks.{i}", block) for i, block in enumerate(model.blocks)),
    ]:
        owner.to_empty(device=device)
        remaining = owner.state_dict()
        for name, module in list(owner.named_modules()):
            if isinstance(module, Magi2ModalityLinear):
                target = name + ".weight"
                key = _base_checkpoint_key(f"{prefix}.{target}")
                fmt = description.get(key, "FLOAT")
                if fmt == "FLOAT":
                    continue
                if fmt not in schemes or module.weight.dtype == torch.float32:
                    raise ValueError(f"Unsupported ModelSlim projection {key}: {fmt}")
                scheme = schemes[fmt]
                w, scale = tables(key, remaining.pop(target), scheme)
                for payload, exponent in zip(
                    w.chunk(module.num_modality), scale.chunk(module.num_modality)
                ):
                    module._npu_quant_linears.append(
                        Magi2NpuQuantLinear(payload, scheme, tables=(payload, exponent))
                    )
                module._npu_quant_scheme = scheme
                module.weight = nn.Parameter(
                    module.weight.new_empty(0), requires_grad=False
                )
                converted += 1
            elif isinstance(module, Magi2MultiHeadExperts):
                targets = {"w13": name + ".w13_weight", "w2": name + ".w2"}
                keys = {
                    k: _base_checkpoint_key(f"{prefix}.{v}") for k, v in targets.items()
                }
                formats = {description.get(key, "FLOAT") for key in keys.values()}
                if formats == {"FLOAT"}:
                    continue
                if len(formats) != 1 or not formats.issubset(schemes):
                    raise ValueError(f"Unsupported ModelSlim expert formats {formats}")
                scheme = schemes[formats.pop()]
                packed = {
                    k: tables(keys[k], remaining.pop(v), scheme)
                    for k, v in targets.items()
                }
                module._npu_srt_moe = Magi2NpuHeadExperts(
                    module,
                    scheme,
                    device,
                    device,
                    activate=swiglu7_interleaved,
                    tables=packed,
                )
                module._maybe_release_bf16_weights(True)
                del packed
                converted += 1
        for name, dest in remaining.items():
            key = _base_checkpoint_key(f"{prefix}.{name}")
            _copy_base_tensor(dest, read(key, dest.shape, dest.dtype), key, device)
    if files or not converted:
        raise ValueError(
            f"Invalid MAGI-2 Base ModelSlim checkpoint: {converted} converted, unused {list(files)[:4]}"
        )
    model.bands = torch.empty_like(model.bands, device=device)
    model.post_load_weights()
    return model.eval().requires_grad_(False)


@torch.no_grad()
def _load_npu_blocks(
    model,
    plan,
    shard,
    ep_group,
    device,
    quantizer,
    quantization,
    hybrid_residency,
    num_threads,
):
    t0 = time.perf_counter()
    model.pre_adapter.to_empty(device=device)
    model.post_adapter.to_empty(device=device)
    model.bands = torch.empty_like(model.bands, device=device)
    model.post_load_weights()
    adapters, by_block = _group_base_plan_by_owner(plan)
    num_tensors = 0
    bytes_read = broadcast_bytes = 0
    broadcast_group = (
        build_expert_parallel_cpu_group(shard, ep_group)
        if quantizer is not None and device.type == "cpu"
        else None
    )
    # Stage one BF16 block through the NPU for conversion instead of
    # round-tripping every tensor. This is the only path that keeps
    # offloaded MXFP8 loading within a few minutes.
    stage_block = quantization == "mxfp8" and device.type == "cpu"
    permanent_blocks = set()
    if stage_block and hybrid_residency is not None:
        count, policy, lifetime = hybrid_residency
        total = len(model.blocks)
        # Stage residents need a host-compatible layout for release before decode.
        if lifetime == RESIDENCY_LIFETIME_PERMANENT:
            count = max(1, round(count * total)) if 0 < count < 1 else int(count)
            streamed = compute_streamed_layers(
                num_layers=total, resident_layers=count, policy=policy
            )
            permanent_blocks = set(range(total)).difference(streamed)
        logger.info(
            "[magi2] hybrid MXFP8: %d permanent blocks, %d host-backed",
            len(permanent_blocks),
            total - len(permanent_blocks),
        )
    reader = None
    try:

        def _load_group(
            specs_by_file: dict[str, list[_BaseTensorReadSpec]],
            state_map: dict[str, torch.Tensor],
            target: torch.device,
        ) -> int:
            nonlocal bytes_read, broadcast_bytes
            if (
                target.type == "cpu"
                and hasattr(os, "preadv")
                and envs.SGLANG_MAGI2_CPU_PARALLEL_LOAD
            ):
                read, received = _load_cpu_read_plan(
                    specs_by_file,
                    state_map,
                    num_threads,
                    shard=shard,
                    cpu_broadcast_group=broadcast_group,
                )
                bytes_read += read
                broadcast_bytes += received
                loaded = 0
                for specs in specs_by_file.values():
                    for spec in specs:
                        del state_map[spec.target]
                        loaded += 1
                return loaded
            loaded, read = _legacy_load_base_specs(specs_by_file, state_map, target)
            bytes_read += read
            return loaded

        adapter_state = {
            **{
                f"pre_adapter.{k}": v for k, v in model.pre_adapter.state_dict().items()
            },
            **{
                f"post_adapter.{k}": v
                for k, v in model.post_adapter.state_dict().items()
            },
        }
        num_tensors += _load_group(adapters, adapter_state, device)
        if adapter_state:
            raise ValueError(
                f"Unloaded MAGI-2 adapter tensors: {sorted(adapter_state)}"
            )

        def read_block(block_idx):
            block = model.blocks[block_idx]
            block.to_empty(device=device)
            block_state = {
                f"blocks.{block_idx}.{k}": v for k, v in block.state_dict().items()
            }
            loaded = _load_group(by_block.get(block_idx, {}), block_state, device)
            if block_state:
                raise ValueError(
                    f"Unloaded MAGI-2 block {block_idx} tensors: {sorted(block_state)}"
                )
            return loaded

        pending = None
        striped_prefetch = (
            stage_block
            and broadcast_group is not None
            and hasattr(os, "preadv")
            and envs.SGLANG_MAGI2_CPU_PARALLEL_LOAD
            and envs.SGLANG_MAGI2_STRIPED_PREFETCH
        )
        if stage_block and (broadcast_group is None or striped_prefetch):
            reader = ThreadPoolExecutor(max_workers=1)
        if striped_prefetch:
            stage_status = torch.empty(
                1, dtype=torch.int64, device=quantizer.compute_device
            )

            def submit_read(index):
                return reader.submit(
                    _read_striped_block,
                    model.blocks[index],
                    index,
                    by_block[index],
                    shard,
                    num_threads,
                )

            pending = submit_read(0)

        read_wait = convert_time = striped_stage = 0.0
        for block_idx in range(len(model.blocks)):
            started = time.perf_counter()
            block = model.blocks[block_idx]
            if striped_prefetch:
                # Account for the uncovered disk wait separately from H2D and HCCL.
                wait((pending,))
                stage_start = time.perf_counter()
                read, received, loaded = _stage_striped_block(
                    block,
                    block_idx,
                    pending,
                    shard,
                    broadcast_group,
                    quantizer.compute_device,
                    stage_status,
                )
                striped_stage += time.perf_counter() - stage_start
                bytes_read += read
                broadcast_bytes += received
                num_tensors += loaded
                if block_idx + 1 < len(model.blocks):
                    pending = submit_read(block_idx + 1)
            elif stage_block:
                if pending is None:
                    num_tensors += read_block(block_idx)
                else:
                    num_tensors += pending.result()
                    pending = None
                next_idx = block_idx + 1
                if reader is not None and next_idx < len(model.blocks):
                    pending = reader.submit(read_block, next_idx)
            else:
                num_tensors += read_block(block_idx)
            read_wait += time.perf_counter() - started
            started = time.perf_counter()
            conversion_error = None
            try:
                quantizer.convert(
                    block,
                    stage_block=stage_block,
                    keep_on_device=block_idx in permanent_blocks,
                    already_staged=striped_prefetch,
                )
            except Exception as exc:
                if not striped_prefetch:
                    raise
                conversion_error = exc
            if striped_prefetch:
                agree_on_read_success(
                    conversion_error,
                    f"MAGI-2 conversion {block_idx}",
                    quantizer.compute_device,
                    broadcast_group,
                    status_buf=stage_status,
                )
            convert_time += time.perf_counter() - started
            if block_idx == 0 or (block_idx + 1) % 8 == 0:
                logger.info(
                    "[magi2] %s converted blocks %d/%d, expert modules=%d, "
                    "modality linears=%d",
                    quantization,
                    block_idx + 1,
                    len(model.blocks),
                    quantizer.experts,
                    quantizer.linears,
                )
    finally:
        if reader is not None:
            reader.shutdown(wait=True, cancel_futures=True)
    quantizer.finish()
    logger.info(
        "[magi2] block load wall seconds: read_wait=%.3f convert=%.3f "
        "read_ahead=%s striped_prefetch=%s striped_stage=%.3f",
        read_wait,
        convert_time,
        reader is not None,
        striped_prefetch,
        striped_stage,
    )
    logger.info(
        "[magi2] base DiT loaded %d tensors in %.2fs (tier=%s, read=%.1fGB/rank, "
        "broadcast=%.1fGB/rank), EP %d/%d",
        num_tensors,
        time.perf_counter() - t0,
        quantization,
        bytes_read / 1e9,
        broadcast_bytes / 1e9,
        shard.ep_rank,
        shard.ep_size,
    )
    return model.eval().requires_grad_(False)


def _gptq_placement(model, budget: int) -> tuple[bool, bool]:
    # The meta model already contains only the local rank's router and expert rows.
    dense = packed = 0
    for name, tensor in model.state_dict().items():
        if ".moe_mlp.experts." in name:
            # 64 INT4 codes, one BF16 scale and one byte zero point.
            packed += tensor.numel() // 64 * 35
        else:
            dense += tensor.nbytes
    return dense > budget, dense + packed > budget


def _stream_bf16_experts(prefetch: bool, tier: Magi2BaseTierSpec | None) -> bool:
    from sglang.multimodal_gen.runtime.platforms import current_platform

    return (
        prefetch
        and (tier is None or not tier.quantizes_weights)
        and current_platform.is_cuda()
        and current_platform.device_shares_host_memory()
    )


def load_magi2_base_dit(
    *,
    component_path: str,
    config: Magi2BaseConfig,
    device: torch.device,
    ep_group: dist.ProcessGroup | None = None,
    pack_experts: bool = False,
    quant_tier: str | None = None,
    tier_spec: Magi2BaseTierSpec | None = None,
    auto_gptq_offload: bool = False,
    expert_prefetch: bool = False,
    expert_heads_per_slot: int | None = None,
    expert_slots: int | None = None,
    pin_cpu_memory: bool = True,
    dense_dir: str | None = None,
    quantization: str | None = None,
    hybrid_residency: tuple[float, str, str] | None = None,
) -> Magi2BaseDiT:
    """Stream a single-stage checkpoint from its root or directly from base/.

    ``pack_experts`` stores the experts in their lossless 12-bit form.
    ``quant_tier`` / ``tier_spec`` enables streaming block-by-block quantization
    with ``release_bf16=True`` so 4-GPU MI355X ranks never need all 40 blocks in
    BF16 simultaneously. The SM103 direct path uses the same streaming reader
    and discards each block's BF16 experts as soon as the FP8 buffers are ready.
    """
    t0 = time.perf_counter()
    resolved_tier = (
        tier_spec if tier_spec is not None else resolve_magi2_base_tier(quant_tier)
    )
    if pack_experts and resolved_tier is not None and resolved_tier.quantizes_weights:
        raise ValueError("pack_experts and quantized MAGI-2 Base tiers are exclusive")
    if quantization == "mxfp4":
        quantization = "mxfp4_npu"
    if quantization is not None and resolved_tier is not None:
        raise ValueError(
            "MAGI-2 Base --quantization and SGLANG_MAGI2_BASE_TIER are exclusive"
        )
    if quantization is None and envs.SGLANG_MAGI2_EXPERT_MXFP4 != "off":
        raise ValueError("SGLANG_MAGI2_EXPERT_MXFP4 requires --quantization mxfp8")
    quantizer = None
    if quantization is not None:
        from sglang.multimodal_gen.runtime.layers.quantization.magi2_mx import (
            Magi2NpuQuantizer,
        )

        if pack_experts:
            raise ValueError("MAGI-2 NPU quantization cannot use packed CUDA experts")
        quantizer = Magi2NpuQuantizer(quantization, "Magi2BaseDiT", device)
    path = (
        os.path.join(component_path, "base")
        if os.path.isdir(os.path.join(component_path, "base"))
        else component_path
    )
    from sglang.multimodal_gen.runtime.platforms import current_platform

    offline = None
    if current_platform.is_npu():
        if resolved_tier is not None and resolved_tier.quantizes_weights:
            raise ValueError(
                "Use --quantization mxfp8, mxfp4_npu or w4a8_mxfp on Ascend 950 instead of a GPU tier."
            )
        offline = _load_offline_quant_description(component_path)
        if offline is None and path != component_path:
            offline = _load_offline_quant_description(path)
        if offline is not None and (quantizer is not None or resolved_tier is not None):
            raise ValueError(
                "ModelSlim uses the checkpoint recipe. Remove the online quantization override."
            )
    arch = config.arch_config
    stream_experts = _stream_bf16_experts(expert_prefetch, resolved_tier)
    if not stream_experts and (
        expert_heads_per_slot is not None or expert_slots is not None
    ):
        raise ValueError(
            "MAGI-2 expert slots require --layerwise-prefetch-size experts=1 "
            "with BF16 weights on a shared-memory CUDA device"
        )
    shard = Magi2ExpertShard.from_group(
        ep_group=ep_group,
        num_heads=arch.moe_num_heads,
        num_experts=arch.moe_num_experts,
    )
    if stream_experts and (
        device.type != "cuda"
        or sys.platform != "linux"
        or shard.ep_size != 1
        or pack_experts
        or quantizer is not None
        or (resolved_tier is not None and resolved_tier.name != "bf16_lossless")
    ):
        raise ValueError(
            "MAGI-2 expert streaming requires unpacked lossless BF16 and a single "
            "CUDA GPU with shared host memory on Linux"
        )
    projection_prefetch = (
        current_platform.is_npu() and envs.SGLANG_MAGI2_PROJECTION_PREFETCH
    )
    if projection_prefetch and (
        quantizer is not None
        or resolved_tier is not None
        or pack_experts
        or offline is not None
        or not current_platform.is_npu()
        or device.type != "cpu"
        or shard.ep_size < 2
    ):
        raise ValueError(
            "Projection prefetch requires BF16 CPU offload on multiple NPUs"
        )
    # Hopper offload quantizes one block at a time on the local GPU.
    offload_fp8 = (
        device.type == "cpu"
        and resolved_tier is not None
        and resolved_tier.is_hopper_fp8
    )
    quant_device = device
    if offload_fp8 and torch.cuda.is_available():
        quant_device = torch.device("cuda", torch.cuda.current_device())
    if resolved_tier is not None:
        resolved_tier.validate(quant_device, shard.ep_size, arch.moe_top_k)
    with torch.device("meta"):
        model = Magi2BaseDiT(config, ep_group=ep_group)
    if offline is not None:
        from sglang.srt.hardware_backend.npu.utils import is_ascend_950

        if not is_ascend_950() or pack_experts:
            raise ValueError(
                "MAGI-2 ModelSlim requires Ascend 950 and unpacked experts without BF16 projection prefetch"
            )
        return _load_base_mx(model, path, shard, offline, device)
    tp = model.blocks[0].attention.tp_group
    tp_widths = _tp_projections(model) if tp is not None else None
    # EP spans TP × Ulysses even when TP is off. Use the CPU group so a
    # failed GPU allocation does not prevent a rank from reporting the error.
    vote_group = None
    vote_device = torch.device("cpu")
    if shard.ep_size > 1 and dist.is_initialized():
        vote_group = (
            get_tp_sp_group().cpu_group if model_parallel_is_initialized() else ep_group
        )
        if dist.get_backend(vote_group) != dist.Backend.GLOO:
            vote_device = current_platform.get_local_torch_device()
    nvfp4 = resolved_tier is not None and resolved_tier.expert_fmt == "nvfp4"
    gptq = resolved_tier is not None and resolved_tier.expert_fmt == "gptq_int4"
    with checkpoint_metadata_check(vote_device, vote_group):
        weights = _read_weight_map(path)
        if gptq != any(key.endswith(".moe_mlp.experts.w13_q") for key in weights):
            raise ValueError(
                "MAGI-2 GPTQ checkpoints require SGLANG_MAGI2_BASE_TIER=gptq_int4 and vice versa"
            )
        comfy = any(key.endswith(".comfy_quant") for key in weights)
        if comfy and not nvfp4:
            raise ValueError(
                "Prequantized MAGI-2 NVFP4 requires SGLANG_MAGI2_BASE_TIER="
                "nvfp4_cost, nvfp4_w4a4 or nvfp4_w4a16"
            )
        if nvfp4 and shard.ep_size == 2 and not comfy:
            raise ValueError("SM120 EP2 requires prequantized NVFP4 experts")
        packed = gptq or (nvfp4 and shard.ep_size == 1) or comfy
        if not packed:
            plan = _base_read_plan(model, weights, shard, tp_widths=tp_widths)

        budget = None
        if gptq and device.type == "cuda":
            free, total = torch.cuda.mem_get_info(device)
            limit = int(total * torch.cuda.get_per_process_memory_fraction(device))
            available = min(free, limit - torch.cuda.memory_reserved(device))
            # Reserve 32 GiB for activations and scratch (~31 GiB at 720p/126f).
            budget = torch.tensor(available - (32 << 30), device=vote_device)

    if packed:
        if budget is not None and vote_group is not None:
            dist.all_reduce(budget, op=dist.ReduceOp.MIN, group=vote_group)
        logger.info(
            "[magi2] loading packed experts (tier=%s, EP %d/%d)",
            resolved_tier.name,
            shard.ep_rank,
            shard.ep_size,
        )
        vote = (
            torch.empty(1, dtype=torch.int64, device=vote_device)
            if vote_group is not None
            else None
        )
        error = None
        try:
            from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_packed import (
                Magi2PackedCheckpoint,
            )

            stream_heads = True
            if budget is not None:
                offload_dense, stream_heads = _gptq_placement(model, budget.item())
                if auto_gptq_offload and offload_dense:
                    device = torch.device("cpu")
            reader = Magi2PackedCheckpoint(weights, shard, device)
            if gptq:
                reader.stream_heads = stream_heads
            if comfy and dense_dir:
                reader.use_bf16_dense(_read_weight_map(dense_dir))
            prefetch = (
                expert_prefetch
                and reader.stream_heads
                and shard.ep_size in (1, 2, 4)
                and is_cuda_cap(12, 0, reader.compute)
            )
            if prefetch and not pin_cpu_memory:
                reader.expert_files = {}
            headwise = (
                shard.ep_size == 1
                and device.type == "cpu"
                and reader.expert_files is not None
            )
            reader.load(model, resolved_tier, _base_checkpoint_key)
            if prefetch:
                experts = [
                    model.blocks[i].mlp.moe_mlp.experts
                    for i in sorted(model.config.moe_layers)
                ]
                model._expert_prefetch = ExpertPrefetch(
                    [e._gptq_int4 if gptq else e._blackwell_fp4 for e in experts],
                    expert_files=reader.expert_files,
                    heads=shard.num_heads if headwise else 1,
                )
                logger.info(
                    "[magi2] enabled expert prefetch (tier=%s, EP=%d, granularity=%s)",
                    resolved_tier.name,
                    shard.ep_size,
                    "head" if headwise else "layer",
                )
        except BaseException as exc:
            error = exc
        agree_on_read_success(
            error,
            "MAGI-2 GPTQ" if gptq else "MAGI-2 NVFP4",
            vote_device,
            vote_group,
            status_buf=vote,
        )
        return model

    use_fast = (
        quant_device.type == "cuda"
        and not pack_experts
        and envs.SGLANG_MAGI2_FAST_LOAD
        and hasattr(os, "preadv")
    )
    num_threads = _resolve_base_load_threads(shard.ep_size)
    direct_io = (envs.SGLANG_MAGI2_LOAD_DIRECT_IO or "auto").strip().lower()
    logger.info(
        "[magi2] base DiT: streaming %s (device=%s, tier=%s, pack_experts=%s, "
        "fast_reader=%s, threads=%d, direct_io=%s, ep=%d/%d)",
        path,
        device.type,
        resolved_tier.name if resolved_tier is not None else "bf16",
        pack_experts,
        use_fast,
        num_threads,
        direct_io,
        shard.ep_rank,
        shard.ep_size,
    )

    if quantizer is not None:
        return _load_npu_blocks(
            model,
            plan,
            shard,
            ep_group,
            device,
            quantizer,
            quantization,
            hybrid_residency,
            num_threads,
        )
    if resolved_tier is not None and resolved_tier.quantizes_weights:
        # Convert a block before reading the next one, including for host offload.
        model.pre_adapter.to_empty(device=device)
        model.post_adapter.to_empty(device=device)
        model.bands = torch.empty_like(model.bands, device=device)
        model.post_load_weights()
        adapters, by_block = _group_base_plan_by_owner(plan)
        n_lin_total = bytes_read = 0
        block_device = quant_device if use_fast else device
        group = (
            ep_group
            if isinstance(ep_group, dist.ProcessGroup)
            and dist.is_initialized()
            and shard.ep_size > 1
            else None
        )
        # Preallocate the error votes so an OOM on one rank cannot strand peers.
        votes = {
            dev: torch.empty(1, dtype=torch.int64, device=dev)
            for dev in dict.fromkeys((block_device, quant_device))
            if group is not None
        }

        @contextmanager
        def agree(idx, phase, dev):
            error = None
            try:
                yield
            except BaseException as exc:
                error = exc
            agree_on_read_success(
                error,
                f"magi2 block {idx} {phase}",
                dev,
                group,
                status_buf=votes.get(dev),
            )

        def start_block(idx):
            nonlocal bytes_read
            block = model.blocks[idx]
            block.to_empty(device=block_device)
            state = block.state_dict(prefix=f"blocks.{idx}.")
            specs = by_block.get(idx, {})
            if pool is None:
                _, read = _legacy_load_base_specs(specs, state, block_device)
                bytes_read += read
                handle = None
            else:
                handle = pool.start_load_specs(
                    specs, state, shard=shard, ep_group=ep_group
                )
            if state:
                if handle is not None:
                    pool.abort_pending(handle)
                raise ValueError(
                    f"Unloaded MAGI-2 block {idx} tensors: {sorted(state)}"
                )
            return handle

        def block_bytes(idx):
            return sum(
                spec.byte_length
                for specs in by_block.get(idx, {}).values()
                for spec in specs
            )

        def can_prefetch(idx):
            if pool is None or idx + 1 >= len(model.blocks):
                return False
            # Current quantization workspace, next BF16 block and allocator slack.
            needed = block_bytes(idx) + block_bytes(idx + 1) + (4 << 30)
            try:
                free, _ = torch.cuda.mem_get_info(block_device)
            except Exception:
                return False
            return free > needed

        pending = None
        reader = (
            _ParallelBaseReaderPool(
                device=block_device, num_threads=num_threads, direct_io=direct_io
            )
            if use_fast
            else nullcontext()
        )
        with reader as pool:
            adapter_state = model.pre_adapter.state_dict(prefix="pre_adapter.")
            adapter_state.update(model.post_adapter.state_dict(prefix="post_adapter."))
            num_tensors = sum(len(specs) for specs in plan.values())
            if pool is not None and device.type == "cuda":
                pool.load_specs(adapters, adapter_state, shard=shard, ep_group=ep_group)
            else:
                _, bytes_read = _legacy_load_base_specs(adapters, adapter_state, device)
            if adapter_state:
                raise ValueError(
                    f"Unloaded MAGI-2 adapter tensors: {sorted(adapter_state)}"
                )
            try:
                for i, block in enumerate(model.blocks):
                    # All ranks vote, including those which prefetched successfully.
                    with agree(i, "start" if use_fast else "load", block_device):
                        if pending is None:
                            pending = start_block(i)
                    if pool is not None:
                        current, pending = pending, None
                        pool.finish_load_specs(current)
                        del current

                    # Defer prefetch failures into the same vote as quantization.
                    with agree(i, "quantization", quant_device):
                        if can_prefetch(i):
                            try:
                                pending = start_block(i + 1)
                            except torch.OutOfMemoryError:
                                model.blocks[i + 1].to_empty(device="meta")
                                torch.cuda.empty_cache()
                            except BaseException:
                                model.blocks[i + 1].to_empty(device="meta")
                                raise
                        if block_device != quant_device:
                            block.to(quant_device)
                        n_lin_total += model.apply_tier_to_block(
                            i, resolved_tier, release_bf16=True
                        )
                        if offload_fp8:
                            block.to(device)
                            if i in arch.moe_layers:
                                block.mlp.moe_mlp.experts.prepare_grouped_fp8_offload()
                        if device.type == "cuda" and (i + 1) % 8 == 0:
                            torch.cuda.empty_cache()
            finally:
                if pending is not None:
                    pool.abort_pending(pending)
            if pool is not None:
                bytes_read += pool.bytes_read

        if device.type == "cuda":
            torch.cuda.empty_cache()
        elapsed = time.perf_counter() - t0
        logger.info(
            "[magi2] base DiT streamed %d tensors in %.2fs (tier=%s, fp8_linears=%d, "
            "fast=%s, read=%.1fGB/rank, threads=%d, direct=%d/%d), EP %d/%d",
            num_tensors,
            elapsed,
            resolved_tier.name,
            n_lin_total,
            use_fast,
            bytes_read / 1e9,
            num_threads if use_fast else 1,
            pool.direct_files if pool else 0,
            pool.total_files if pool else len(plan),
            shard.ep_rank,
            shard.ep_size,
        )
        return model.eval().requires_grad_(False)

    if stream_experts:
        plan = _stream_expert_plan(
            model,
            plan,
            device=device,
            direct_io=direct_io,
            heads_per_slot=expert_heads_per_slot,
            num_slots=expert_slots,
        )
    model.to_empty(device=device)
    model.post_load_weights()
    state = model.state_dict()
    num_tensors = sum(map(len, plan.values())) if stream_experts else len(state)
    if tp is not None:
        # Every rank must finish its local slices before EP broadcasts start.
        with checkpoint_metadata_check(vote_device, vote_group):
            _load_tp_projections(plan, state, tp_widths, tp)
    use_cpu_parallel = (
        device.type == "cpu"
        and not pack_experts
        and hasattr(os, "preadv")
        and envs.SGLANG_MAGI2_CPU_PARALLEL_LOAD
    )
    use_packed_parallel = (
        pack_experts
        and hasattr(os, "preadv")
        and torch.cuda.is_available()
        and (
            (device.type == "cpu" and envs.SGLANG_MAGI2_CPU_PARALLEL_LOAD)
            or (device.type == "cuda" and envs.SGLANG_MAGI2_FAST_LOAD)
        )
    )
    if use_packed_parallel:
        bytes_read, direct_files, total_files = _load_cpu_packed_plan(
            model,
            plan,
            state,
            target_device=device,
            shard=shard,
            ep_group=ep_group,
            num_threads=num_threads,
            direct_io=direct_io,
        )
        fast_label: object = f"{device.type}_packed"
    elif use_cpu_parallel:
        bytes_read, _ = _load_cpu_read_plan(
            plan,
            state,
            num_threads,
            shard=shard,
            cpu_broadcast_group=build_expert_parallel_cpu_group(shard, ep_group),
        )
        direct_files, total_files = 0, len(plan)
        fast_label = "cpu"
    elif use_fast:
        with _ParallelBaseReaderPool(
            device=device, num_threads=num_threads, direct_io=direct_io
        ) as pool:
            pool.load_specs(plan, state, shard=shard, ep_group=ep_group)
            bytes_read = pool.bytes_read
            direct_files = pool.direct_files
            total_files = pool.total_files
        fast_label = True
    else:
        direct_files, total_files = 0, len(plan)
        fast_label = False
        _, bytes_read = _legacy_load_base_specs(
            plan, state, device, pack_model=model if pack_experts else None
        )
    if projection_prefetch:
        model.configure_projection_prefetch()
    if resolved_tier is not None:
        model.apply_tier(resolved_tier, release_bf16=False)
    elapsed = time.perf_counter() - t0
    logger.info(
        "[magi2] base DiT loaded %d tensors in %.2fs (tier=%s, fast=%s, "
        "read=%.1fGB/rank, threads=%d, direct=%d/%d), "
        "EP %d/%d",
        num_tensors,
        elapsed,
        resolved_tier.name if resolved_tier is not None else "bf16",
        fast_label,
        bytes_read / 1e9,
        num_threads if (use_fast or use_cpu_parallel or use_packed_parallel) else 1,
        direct_files,
        total_files,
        shard.ep_rank,
        shard.ep_size,
    )
    return model.eval().requires_grad_(False)


def load_magi2_preview_dit(
    *,
    component_path: str,
    config: Magi2PreviewConfig,
    ep_group: dist.ProcessGroup | None,
    device: torch.device,
    param_dtype: torch.dtype,
    max_workers: int = 8,
) -> Magi2PreviewDiT:
    arch: Magi2PreviewArchConfig = config.arch_config
    check_magi2_arch(arch, component_path)
    shard = Magi2ExpertShard.from_group(
        ep_group=ep_group,
        num_heads=arch.moe_num_heads,
        num_experts=arch.moe_num_experts,
    )
    logger.info(
        "[magi2] preview DiT: ep_size=%d ep_rank=%d local_experts=%d",
        shard.ep_size,
        shard.ep_rank,
        (arch.moe_num_heads // shard.ep_size) * arch.moe_num_experts,
    )

    with set_default_torch_dtype(param_dtype), torch.device("meta"):
        model = Magi2PreviewDiT(config=config, ep_group=ep_group)

    mark_magi2_params_required(model)
    return _load_dit_from_shards(
        model,
        checkpoint_dir=component_path,
        renames=_PREVIEW_RENAMES,
        config_mapping=arch.param_names_mapping,
        shard=shard,
        param_dtype=param_dtype,
        device=device,
        max_workers=max_workers,
    )


def load_magi2_refiner_dit(
    *,
    component_path: str,
    config: Magi2RefinerConfig,
    device: torch.device,
    param_dtype: torch.dtype,
    max_workers: int = 4,
) -> Magi2RefinerDiT:
    """No experts, so the refiner is replicated on every rank and the shard degenerates to a full read."""
    arch: Magi2RefinerArchConfig = config.arch_config
    check_magi2_arch(arch, component_path)
    attention = Magi2BlockGridAttention(
        num_heads=arch.num_attention_heads,
        head_dim=arch.head_dim,
        num_kv_heads=arch.num_query_groups,
    )

    with set_default_torch_dtype(param_dtype), torch.device("meta"):
        model = Magi2RefinerDiT(config=config, attention=attention)

    mark_magi2_params_required(model)
    return _load_dit_from_shards(
        model,
        checkpoint_dir=component_path,
        renames=_REFINER_RENAMES,
        config_mapping=arch.param_names_mapping,
        shard=Magi2ExpertShard.from_group(ep_group=None, num_heads=1, num_experts=1),
        param_dtype=param_dtype,
        device=device,
        max_workers=max_workers,
    )


def _torch_load(path: str) -> dict:
    """Read external weight files strictly with ``weights_only=True``.

    The shipped ``sand-ai/MAGI-2-preview/turbo_vae/checkpoint.ckpt`` only
    contains tensor/dict state and loads with ``weights_only=True``. Custom
    training checkpoints carrying non-tensor optimizer objects must be exported
    to ``model.safetensors`` (see ``load_magi2_turbo_vae``).
    """
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, AttributeError) as e:
        raise ValueError(
            f"[magi2] {os.path.basename(path)} cannot be loaded with weights_only=True "
            f"({type(e).__name__}: {e}). Export a tensor-only checkpoint with "
            "strip_turbo_vae_state_dict_prefix(...) and save it as "
            f"{_SINGLE_NAME!r} in the same directory, or disable the turbo "
            "decoder via pipeline config {'use_turbo_vae': false}."
        ) from e


def _wan_pth_residual_block_key(tail: str) -> str:
    """Sequential indices 0/2/3/6 plus ``shortcut`` (vae2_2.py:225-236) become named members (wanvae.py:702-711)."""
    if tail.startswith("shortcut."):
        return "conv_shortcut." + tail[len("shortcut.") :]
    index, rest = tail[len("residual.") :].split(".", 1)
    member = {"0": "norm1", "2": "conv1", "3": "norm2", "6": "conv2"}[index]
    return f"{member}.{rest}"


def _wan_pth_head_key(tail: str) -> str:
    # head Sequential -> norm_out / conv_out (vae2_2.py:565-569).
    index, rest = tail[len("head.") :].split(".", 1)
    return {"0": f"norm_out.{rest}", "2": f"conv_out.{rest}"}[index]


def _wan_pth_stack_key(tail: str, *, block_attr: str, sampler_attr: str) -> str:
    """Reads resample-vs-residual off the key (vae2_2.py:101-124), so the per-stage residual count is not hardcoded."""
    outer, rest = tail.split(".", 1)
    if rest.startswith("avg_shortcut."):
        # AvgDown3D / DupUp3D hold no parameters.
        raise ValueError(f"unexpected parameterized avg_shortcut key: {tail}")
    inner_stack, inner = rest.split(".", 1)
    assert inner_stack == block_attr, f"unexpected Wan VAE key: {tail}"
    inner_index, inner_tail = inner.split(".", 1)
    if inner_tail.startswith(("resample.", "time_conv.")):
        return f"{outer}.{sampler_attr}.{inner_tail}"
    return f"{outer}.resnets.{inner_index}.{_wan_pth_residual_block_key(inner_tail)}"


def _wan_pth_middle_key(tail: str) -> str:
    # middle Sequential -> mid_block.resnets / .attentions.
    index, rest = tail[len("middle.") :].split(".", 1)
    if index == "1":
        return f"mid_block.attentions.0.{rest}"
    member = {"0": "resnets.0", "2": "resnets.1"}[index]
    return f"mid_block.{member}.{_wan_pth_residual_block_key(rest)}"


def remap_wan_pth_state_dict(
    state_dict: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """The upstream (vae2_2.py WanVAE_) and diffusers (wanvae.py) trees are structurally identical; only key spelling differs."""
    remapped: dict[str, torch.Tensor] = {}
    for key, tensor in state_dict.items():
        if key.startswith("conv1."):
            remapped["quant_conv." + key[len("conv1.") :]] = tensor
            continue
        if key.startswith("conv2."):
            remapped["post_quant_conv." + key[len("conv2.") :]] = tensor
            continue

        side, tail = key.split(".", 1)
        assert side in ("encoder", "decoder"), f"unexpected Wan VAE key: {key}"
        if tail.startswith("conv1."):
            target = "conv_in." + tail[len("conv1.") :]
        elif tail.startswith("head."):
            target = _wan_pth_head_key(tail)
        elif tail.startswith("middle."):
            target = _wan_pth_middle_key(tail)
        elif tail.startswith("downsamples."):
            target = "down_blocks." + _wan_pth_stack_key(
                tail[len("downsamples.") :],
                block_attr="downsamples",
                sampler_attr="downsampler",
            )
        elif tail.startswith("upsamples."):
            target = "up_blocks." + _wan_pth_stack_key(
                tail[len("upsamples.") :],
                block_attr="upsamples",
                sampler_attr="upsampler",
            )
        else:
            raise ValueError(f"unexpected Wan VAE key: {key}")
        remapped[f"{side}.{target}"] = tensor
    return remapped


def load_magi2_video_vae(
    *,
    component_path: str,
    config: Magi2VideoVAEConfig,
    device: torch.device,
    param_dtype: torch.dtype,
) -> AutoencoderKLWan:
    """``conv1`` is the quant conv, ``conv2`` the post-quant conv (vae2_2.py:868-870)."""
    path = os.path.join(component_path, _VIDEO_VAE_FILE)
    with set_default_torch_dtype(param_dtype), torch.device("meta"):
        vae = AutoencoderKLWan(config)

    state = remap_wan_pth_state_dict(_torch_load(path))
    state = {
        name: tensor.to(device=device, dtype=param_dtype)
        for name, tensor in state.items()
    }
    _assert_full_coverage(vae, set(state))
    vae.load_state_dict(state, strict=True, assign=True)
    return vae.eval()


def load_magi2_turbo_vae(
    *,
    component_path: str,
    config: Magi2TurboVAEConfig,
    device: torch.device,
    param_dtype: torch.dtype,
) -> Magi2TurboVAE:
    """Load the distilled turbo decoder from ``model.safetensors`` if present,
    else ``checkpoint.ckpt`` (three payload shapes are normalized by
    ``strip_turbo_vae_state_dict_prefix``, magi2_core/model/turbo_vaed.py:1038-1061)."""
    with set_default_torch_dtype(param_dtype), torch.device("meta"):
        vae = Magi2TurboVAE(config)

    safetensors_path = os.path.join(component_path, _SINGLE_NAME)
    if os.path.exists(safetensors_path):
        with safe_open(safetensors_path, framework="pt") as handle:
            raw_state = {name: handle.get_tensor(name) for name in handle.keys()}  # noqa: SIM118
    else:
        raw_state = _torch_load(os.path.join(component_path, _TURBO_VAE_FILE))
    state = strip_turbo_vae_state_dict_prefix(raw_state)
    state = {
        name: tensor.to(device=device, dtype=param_dtype)
        for name, tensor in state.items()
        if not name.startswith(_TURBO_VAE_TRAINING_ONLY_PREFIXES)
    }
    _assert_full_coverage(vae, set(state))
    vae.load_state_dict(state, strict=True, assign=True)
    return vae.eval()


def load_magi2_audio_vae(
    *,
    component_path: str,
    config: Magi2AudioVAEConfig,
    device: torch.device,
    param_dtype: torch.dtype,
) -> Magi2AudioVAE:
    """Weights sit under ``pretransform.model.`` (magi2_core/pipeline/audio_decoder.py:104-108); the encoder half is dropped."""
    audio_vae = Magi2AudioVAE(config)

    weight_map = _read_weight_map(component_path)
    raw: dict[str, torch.Tensor] = {}
    by_shard: dict[str, list[str]] = defaultdict(list)
    for name, path in weight_map.items():
        by_shard[path].append(name)
    for path, names in by_shard.items():
        with safe_open(path, framework="pt") as handle:
            for name in names:
                raw[name] = handle.get_tensor(name)

    # The module remaps and loads strict, so key drift either way raises there.
    audio_vae.load_weights(raw.items())
    return audio_vae.to(device=device, dtype=param_dtype).eval()


# MAGI-2 trained with each of these split into its own pre-token; Qwen's grouping
# silently shifts token boundaries for every non-Latin prompt.
_CJK_PATTERN = (
    "([\u1100-\u11ff\u2e80-\ua4cf\ua840-\ud7af\uf900-\ufaff"
    "\ufe30-\ufe4f\uff65-\uffdc\U00020000-\U0002ffff])"
)


def _isolate_cjk_characters(tokenizer) -> None:
    from tokenizers import Regex, pre_tokenizers

    backend = tokenizer.backend_tokenizer
    if getattr(backend, "_magi2_cjk_isolated", False):
        return
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Split(pattern=Regex(_CJK_PATTERN), behavior="isolated"),
            backend.pre_tokenizer,
        ]
    )
    # Loaders may run once per process, but a reload would otherwise wrap the
    # already-wrapped sequence and split each character twice.
    backend._magi2_cjk_isolated = True


def load_magi2_tokenizer(*, component_path: str):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(component_path, padding_side="right")
    _isolate_cjk_characters(tokenizer)
    return tokenizer


class _Magi2TextEncoderStandIn(LayerwiseOffloadableModuleMixin, nn.Module):
    """Fills the text encoder slot on ranks that never encode; the source rank broadcasts the embeddings."""

    sharded = False
    layer_names = ["layers"]

    def __init__(self) -> None:
        super().__init__()
        # Layerwise offload rejects a component with no stack to manage, so this
        # rank keeps a one-weight layer instead of the encoder's 64.
        self.layers = nn.ModuleList([nn.Linear(1, 1, bias=False)])

    def forward(self, *args, **kwargs):
        raise RuntimeError(
            "MAGI-2 runs its text encoder on the sequence-parallel source rank only"
        )


def load_magi2_text_encoder(
    *,
    component_path: str,
    server_args: ServerArgs,
    component_name: str,
    param_dtype: torch.dtype,
):
    """Qwen3.5's text stack as SGLang's native encoder, so residency can stream it onto the GPU."""
    if get_sp_group().rank_in_group != 0:
        return _Magi2TextEncoderStandIn()

    config = server_args.pipeline_config.text_encoder_configs[0]
    with open(os.path.join(component_path, "config.json")) as f:
        # The checkpoint is Qwen3_5ForConditionalGeneration; only its text model encodes.
        config.arch_config.text_config = Qwen3_5TextConfig(
            **json.load(f)["text_config"]
        )
    config.post_diffusers_config_update()
    # Only this rank encodes, so the encoder may not join a collective spanning
    # the others (the conditioning cache all-reduces over its fold group).
    config.parallel_folding_mode = None

    return TextEncoderLoader().load_model(
        component_path,
        config,
        server_args,
        dtype=str(param_dtype).removeprefix("torch."),
        component_name=component_name,
    )


def build_expert_parallel_group(server_args: ServerArgs) -> dist.ProcessGroup | None:
    """``None`` for a single-rank deployment, so the MoE skips its collectives."""
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        get_dit_group,
    )

    if not dist.is_initialized():
        return None

    world_size = dist.get_world_size(group=get_dit_group())
    ep_size = server_args.pipeline_config.ep_size or world_size
    if ep_size <= 1:
        return None

    # Rank within the DIT group, not the global rank: the subgroups below are
    # built over DIT-group ranks.
    rank = dist.get_rank(group=get_dit_group())
    my_group = None
    # new_group is collective: all ranks enter every group, keep the one they are in.
    for start in range(0, world_size, ep_size):
        ranks = list(range(start, start + ep_size))
        group = dist.new_group(ranks=ranks)
        if rank in ranks:
            my_group = group

    logger.info("[magi2] expert parallel: world=%d ep=%d", world_size, ep_size)
    return my_group


def build_expert_parallel_cpu_group(
    shard: Magi2ExpertShard, ep_group: dist.ProcessGroup | None
) -> dist.ProcessGroup | None:
    """Reuse the EP device group for broadcasts of CPU-resident weights.

    ``_load_cpu_read_plan`` reads striped dense weights on the host, then needs
    a collective to fan them out to the EP peers that did not read them. This
    reuses ``ep_group`` when it already spans
    exactly this rank's EP peers (the common single-EP-group base-DiT case);
    otherwise it degrades to no broadcast (every rank reads the full plan, as
    before) rather than guessing at a mismatched group's membership.
    """
    from sglang.multimodal_gen.runtime.platforms import current_platform

    if not current_platform.is_npu():
        return None
    if ep_group is None or shard.ep_size <= 1 or not dist.is_initialized():
        return None
    if dist.get_world_size(group=ep_group) != shard.ep_size:
        return None
    if not envs.SGLANG_MAGI2_CPU_PARALLEL_LOAD:
        return None
    # Fail before reading the checkpoint if the EP communicator cannot start.
    dist.all_reduce(
        torch.zeros(1, device=current_platform.get_local_torch_device()), group=ep_group
    )
    return ep_group


def _dit_dtype(server_args: ServerArgs, component_name: str) -> torch.dtype:
    return resolve_precision(
        server_args, component_name, precision_attr="dit_precision"
    )


def _magi2_quantization(server_args: ServerArgs, component_name: str) -> str | None:
    quantization = (
        server_args.component_quantizations.get(component_name)
        or server_args.quantization
    )
    if quantization is None:
        return None
    if quantization == "mxfp4":
        quantization = "mxfp4_npu"
    if quantization not in ("mxfp8", "mxfp4_npu", "w4a8_mxfp"):
        raise ValueError(
            f"MAGI-2 Base supports --quantization mxfp8 or "
            f"mxfp4_npu or w4a8_mxfp on Ascend; got {quantization!r}"
        )
    from sglang.multimodal_gen.runtime.platforms import current_platform

    if not current_platform.is_npu():
        raise ValueError(
            f"MAGI-2 {quantization} uses Ascend-only NPU kernels; "
            "remove --quantization on other platforms"
        )
    logger.info("[magi2] %s --quantization %s selected", component_name, quantization)
    return quantization


class _Magi2WeightsLoader(ComponentLoader):
    """Reads one component of the native checkpoint.

    Wired through ``Magi2Pipeline.component_loaders``; ``component_names`` stays
    empty, so nothing registers process-wide.
    """

    expected_library = "diffusers"

    def component_load_precision(
        self, server_args: ServerArgs, component_name: str
    ) -> str | None:
        # Precision overrides are handled inside load_customized via resolve_precision;
        # suppress the base class rejection so callers can pass --component-precisions.
        return server_args.component_precisions.get(component_name)


class Magi2BaseDiTLoader(_Magi2WeightsLoader):
    def resolve_component_quantization_override(
        self, server_args: ServerArgs, component_name: str
    ) -> str | None:
        from sglang.multimodal_gen.runtime.platforms import current_platform

        if current_platform.is_npu():
            return server_args.component_quantizations.get(component_name)
        return super().resolve_component_quantization_override(
            server_args, component_name
        )

    def load_customized(self, component_model_path, server_args, component_name):
        if _dit_dtype(server_args, component_name) != torch.bfloat16:
            raise ValueError(
                "MAGI-2 base requires BF16 with FP32 adapters, norms and routing"
            )
        sp = get_sp_group()
        tp = server_args.tp_size
        ep_group = get_tp_sp_group().device_group if tp > 1 else sp.ulysses_group
        if getattr(server_args.pipeline_config, "ep_size", None) not in (
            None,
            tp * sp.ulysses_world_size,
        ):
            raise ValueError("MAGI-2 base requires EP size equal to TP x Ulysses")
        tier = resolve_magi2_base_tier(envs.SGLANG_MAGI2_BASE_TIER)
        if tp > 1 and tier is not None:
            raise ValueError("MAGI-2 DiT TP currently supports BF16 only")
        from sglang.multimodal_gen.runtime.platforms import current_platform

        # Streamed experts have separate buffers from the layerwise DiT weights.
        prefetch, *_ = server_args.layerwise_tuning_for("experts", dit_group=False)
        if prefetch not in (0, 1):
            raise ValueError(
                "MAGI-2 supports --layerwise-prefetch-size experts=0 or experts=1"
            )
        if _stream_bf16_experts(bool(prefetch), tier):
            if server_args.num_gpus != 1 or server_args.use_fsdp_inference:
                raise ValueError(
                    "MAGI-2 BF16 expert streaming requires one GPU without FSDP"
                )
            if server_args.enable_torch_compile or server_args.lora_paths:
                raise ValueError(
                    "Disable torch.compile and LoRA for MAGI-2 expert streaming"
                )
            server_args.require_component_resident(
                component_name, feature_name="MAGI-2 expert streaming"
            )
        layerwise = server_args.residency_mode(component_name) == LAYERWISE_OFFLOAD
        gptq = tier is not None and tier.expert_fmt == "gptq_int4"
        auto_gptq = gptq and server_args.explicit_residency_mode(component_name) is None
        grouped_fp8 = tier is not None and tier.expert_fmt == "grouped_fp8"
        if (
            tier is not None
            and tier.quantizes_weights
            and not auto_gptq
            and not (
                layerwise
                and (
                    tier.is_hopper_fp8
                    or gptq
                    or (tier.expert_fmt == "nvfp4" and sp.ulysses_world_size == 1)
                )
            )
        ):
            server_args.require_component_resident(
                component_name,
                feature_name=f"MAGI-2 Base quantized tier {tier.name!r}",
            )

        # Only pack BF16 experts when PCIe transfers dominate on Hopper.
        # At EP8 compute hides the copies and unpacking costs ~85 ms/step.
        pack_experts = (
            layerwise
            and not grouped_fp8
            and not gptq
            and not current_platform.is_npu()
            and is_cuda_sm(9)
            and tp * sp.ulysses_world_size < 8
        )
        hybrid = None
        if current_platform.is_npu() and layerwise:
            _, count, policy, lifetime = server_args.layerwise_tuning_for(
                component_name, dit_group=True
            )
            hybrid = (count, policy, lifetime)
        if current_platform.is_npu():
            # Bring the Ulysses communicator up before peak activation memory
            # is allocated; its lazy first use otherwise failed at step 0 on a
            # full device.
            if sp.ulysses_world_size > 1:
                from sglang.multimodal_gen.runtime.distributed import (
                    get_local_torch_device,
                )

                send = torch.zeros(
                    sp.ulysses_world_size,
                    device=get_local_torch_device(),
                    dtype=torch.int32,
                )
                dist.all_to_all_single(
                    torch.empty_like(send), send, group=sp.ulysses_group
                )
        quantization = (
            _magi2_quantization(server_args, component_name)
            if current_platform.is_npu()
            else None
        )
        if hybrid is not None and quantization == "mxfp8":
            # A whole-model CPU move would undo the permanent block placement.
            self._native_load_manages_placement = True
        model = load_magi2_base_dit(
            auto_gptq_offload=auto_gptq,
            expert_prefetch=bool(prefetch),
            expert_heads_per_slot=server_args.pipeline_config.magi2_expert_heads_per_slot,
            expert_slots=server_args.pipeline_config.magi2_expert_slots,
            pin_cpu_memory=server_args.pin_cpu_memory,
            dense_dir=server_args.component_paths.get("dense"),
            hybrid_residency=hybrid,
            component_path=component_model_path,
            config=server_args.pipeline_config.dit_config,
            ep_group=ep_group,
            device=self.target_device(
                not auto_gptq
                and server_args.should_start_component_on_cpu(component_name)
            ),
            pack_experts=pack_experts,
            tier_spec=tier,
            quantization=quantization,
        )
        if auto_gptq:
            if model.layerwise_prefer_mapped:
                server_args.set_auto_residency_mode(component_name, LAYERWISE_OFFLOAD)
                selected = server_args.layerwise_offload_components or []
                if not layerwise and server_args.component_residency is None:
                    server_args.layerwise_offload_components = [
                        *selected,
                        component_name,
                    ]
            else:
                server_args.require_component_resident(
                    component_name, feature_name="MAGI-2 GPTQ"
                )
        return model


class Magi2PreviewDiTLoader(_Magi2WeightsLoader):
    def load_customized(self, component_model_path, server_args, component_name):
        return load_magi2_preview_dit(
            component_path=component_model_path,
            config=server_args.pipeline_config.dit_config,
            # The MoE takes its process group at construction time.
            ep_group=build_expert_parallel_group(server_args),
            device=self.target_device(
                server_args.should_start_component_on_cpu(component_name)
            ),
            param_dtype=_dit_dtype(server_args, component_name),
        )


class Magi2RefinerDiTLoader(_Magi2WeightsLoader):
    def load_customized(self, component_model_path, server_args, component_name):
        return load_magi2_refiner_dit(
            component_path=component_model_path,
            config=server_args.pipeline_config.refiner_dit_config,
            device=self.target_device(
                server_args.should_start_component_on_cpu(component_name)
            ),
            param_dtype=_dit_dtype(server_args, component_name),
        )


class Magi2TextEncoderLoader(_Magi2WeightsLoader):
    expected_library = "transformers"

    def load_customized(self, component_model_path, server_args, component_name):
        return load_magi2_text_encoder(
            component_path=component_model_path,
            server_args=server_args,
            component_name=component_name,
            param_dtype=resolve_component_precision(server_args, component_name),
        )


class Magi2TokenizerLoader(ComponentLoader):
    expected_library = "transformers"

    def load_customized(self, component_model_path, server_args, component_name):
        return load_magi2_tokenizer(component_path=component_model_path)


class Magi2VideoVAELoader(_Magi2WeightsLoader):
    def load_customized(self, component_model_path, server_args, component_name):
        return load_magi2_video_vae(
            component_path=component_model_path,
            config=server_args.pipeline_config.vae_config,
            device=self.target_device(
                server_args.should_start_component_on_cpu(component_name)
            ),
            param_dtype=resolve_precision(
                server_args, component_name, precision_attr="vae_precision"
            ),
        )


class Magi2TurboVAELoader(_Magi2WeightsLoader):
    def load_customized(self, component_model_path, server_args, component_name):
        return load_magi2_turbo_vae(
            component_path=component_model_path,
            config=server_args.pipeline_config.turbo_vae_config,
            device=self.target_device(
                server_args.should_start_component_on_cpu(component_name)
            ),
            # No turbo_vae_precision field: it follows the preview DiT.
            param_dtype=resolve_component_precision_override(
                server_args, component_name
            )
            or _dit_dtype(server_args, "transformer"),
        )


class Magi2AudioVAELoader(_Magi2WeightsLoader):
    def load_customized(self, component_model_path, server_args, component_name):
        return load_magi2_audio_vae(
            component_path=component_model_path,
            config=server_args.pipeline_config.audio_vae_config,
            device=self.target_device(
                server_args.should_start_component_on_cpu(component_name)
            ),
            param_dtype=resolve_precision(
                server_args, component_name, precision_attr="audio_vae_precision"
            ),
        )
