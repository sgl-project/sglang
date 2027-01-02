# SPDX-License-Identifier: Apache-2.0
"""Opt-in selective per-rank safetensors ``os.pread`` weight loader.

Reduces multi-rank read amplification on shared filesystems when loading large
PP/EP checkpoints:

1. Parses only the JSON header of each ``.safetensors`` shard via ``os.pread``.
2. Inspects the instantiated ``model`` to determine which tensors this rank
   owns (PP layer range, PP endpoints, vision encoder, and local EP experts).
3. Skips non-owned tensors (0 data bytes read) and reads owned tensors via
   ``os.pread`` without ``mmap``, optionally slicing contiguous dim-0 rows for
   unpadded ``moe_tp > 1`` ``w1``/``w3`` tensors.
4. Enforces post-load completeness verification against
   ``model.named_parameters()`` and ``model.load_weights()``.
"""

from __future__ import annotations

import collections
import concurrent.futures
import json
import logging
import math
import os
import re
import struct
import threading
import time
from typing import (
    Any,
    Callable,
    Dict,
    FrozenSet,
    Generator,
    Iterable,
    List,
    Optional,
    Set,
    Tuple,
)

import msgspec
import torch
from torch import nn

logger = logging.getLogger(__name__)

_MAX_HEADER_BYTES = 128 * 1024 * 1024  # 128 MiB guard against corrupt headers
_PREAD_CHUNK_BYTES = 64 * 1024 * 1024  # 64 MiB per os.pread() call
_MAX_COALESCE_BYTES = 16 * 1024 * 1024  # 16 MiB max coalesced contiguous span

_MTP_LAYER_RE = re.compile(r"(?:^|\.)mtp\.layers\.(\d+)\.")
_LAYER_ID_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_EXPERT_PROJ_RE = re.compile(
    r"(?:^|\.)experts\.(\d+)\.(w1|w2|w3|gate_proj|up_proj|down_proj)\."
)

_W13_WEIGHT_LEAVES = frozenset({"weight", "weight_packed"})
_W13_SCALE_LEAVES = frozenset({"weight_scale", "weight_scale_inv"})
_W13_PROJS = frozenset({"w1", "w3", "gate_proj", "up_proj"})

# Default-initialized optional parameters registered unconditionally by some
# quantization methods even when absent from the checkpoint. Waived ONLY when
# safetensors headers prove no matching tensor exists in that layer/scope.
_OPTIONAL_EXPERT_BIAS_SUFFIXES = (".w13_weight_bias", ".w2_weight_bias")
_OPTIONAL_EXPERT_SCALE_SUFFIXES = (".w13_input_scale", ".w2_input_scale")
_OPTIONAL_SCALE_SUFFIXES = (
    ".w13_input_scale",
    ".w2_input_scale",
    ".input_scale",
    ".k_scale",
    ".v_scale",
    ".q_scale",
)
_EXPERT_BIAS_KEY_RE = re.compile(
    r"(?:^|\.)experts\.(?:\d+\.(?:w[123]|gate_proj|up_proj|down_proj)\."
    r"(?:bias|weight_bias)|w(?:13|2)_weight_bias|"
    r"gate_up_proj_bias|down_proj_bias)$"
)
_EXPERT_INPUT_SCALE_KEY_RE = re.compile(
    r"(?:^|\.)experts\.(?:\d+\.(?:w[123]|gate_proj|up_proj|down_proj)\."
    r"input_scale|w(?:13|2)_input_scale)$"
)
_TRANSPOSED_MOE_METHOD_NAMES = frozenset(
    {
        "CompressedTensorsWNA16MarlinMoE",
        "CompressedTensorsWNA16MoE",
        "CompressedTensorsWNA16TritonMoE",
        "CompressedTensorsWNA16DeepGemmMoE",
    }
)


def _build_safetensors_dtype_map() -> Dict[str, torch.dtype]:
    mapping: Dict[str, Optional[torch.dtype]] = {
        "BOOL": torch.bool,
        "U8": torch.uint8,
        "I8": torch.int8,
        "F8_E4M3": getattr(torch, "float8_e4m3fn", None),
        "F8_E5M2": getattr(torch, "float8_e5m2", None),
        "F8_E8M0": getattr(torch, "float8_e8m0fnu", None),
        "I16": torch.int16,
        "U16": getattr(torch, "uint16", None),
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "I32": torch.int32,
        "U32": getattr(torch, "uint32", None),
        "F32": torch.float32,
        "I64": torch.int64,
        "U64": getattr(torch, "uint64", None),
        "F64": torch.float64,
    }
    return {k: v for k, v in mapping.items() if v is not None}


_SAFETENSORS_DTYPE_MAP: Dict[str, torch.dtype] = _build_safetensors_dtype_map()


def _layer_id_of(name: str) -> Optional[int]:
    m = _LAYER_ID_RE.search(name)
    return int(m.group(1)) if m is not None else None


def _strip_lm_prefix(name: str) -> str:
    prefix = "language_model."
    return name[len(prefix) :] if name.startswith(prefix) else name


class SafetensorMeta(msgspec.Struct, frozen=True):
    """Metadata for one tensor entry parsed from a ``.safetensors`` header."""

    name: str
    dtype_str: str
    torch_dtype: Optional[torch.dtype]
    shape: Tuple[int, ...]
    data_begin: int
    data_end: int
    data_base: int

    @property
    def file_offset(self) -> int:
        return self.data_base + self.data_begin

    @property
    def nbytes(self) -> int:
        return self.data_end - self.data_begin

    @property
    def ndim(self) -> int:
        return len(self.shape)


class RowSliceSpec(msgspec.Struct, frozen=True):
    """Contiguous dim-0 row slice ``[row_start, row_end)`` for ``w1``/``w3``."""

    row_start: int
    row_end: int
    moe_tp_rank: int
    moe_tp_size: int


class LayerMoEOwnership(msgspec.Struct, frozen=True):
    """Per-layer MoE expert ownership and dim-0 slicing eligibility."""

    owned_experts: Optional[FrozenSet[int]]
    moe_tp_rank: int = 0
    moe_tp_size: int = 1
    allow_w13_dim0_slice: bool = False
    w13_weight_shard_rows: Optional[int] = None
    w13_scale_shard_rows: Optional[int] = None
    # Leaf names (e.g. "input_scale" for ModelOpt NVFP4 MoE) whose backing
    # parameter needs all global experts even when weights are EP-sharded.
    global_expert_leaves: FrozenSet[str] = frozenset()


class SelectiveLoadStats(msgspec.Struct):
    """Thread-safe accounting of selective safetensors reads and skips."""

    files_total: int = 0
    files_skipped_empty: int = 0
    header_bytes_read: int = 0
    tensor_bytes_total: int = 0
    tensor_bytes_read: int = 0
    tensors_total: int = 0
    tensors_yielded: int = 0
    tensors_sliced: int = 0
    tensors_skipped: int = 0
    skip_reason_counts: Dict[str, int] = msgspec.field(default_factory=dict)
    owned_expert_keys_seen: Set[str] = msgspec.field(default_factory=set)
    owned_expert_keys_yielded: Set[str] = msgspec.field(default_factory=set)
    ckpt_has_expert_bias_layers: Set[int] = msgspec.field(default_factory=set)
    # Tracks (layer_id_or_None, suffix) seen in checkpoint headers so mixed-quant
    # models can waive absent optional scales per layer without false failures.
    ckpt_optional_scales_seen: Set[Tuple[Optional[int], str]] = msgspec.field(
        default_factory=set
    )
    elapsed_seconds: float = 0.0
    completed: bool = False
    _lock: threading.Lock = msgspec.field(default_factory=threading.Lock)

    @property
    def total_bytes_read(self) -> int:
        return self.header_bytes_read + self.tensor_bytes_read

    @property
    def read_reduction_ratio(self) -> float:
        return self.tensor_bytes_total / max(1, self.total_bytes_read)

    def record_file_plan(
        self,
        *,
        header_bytes: int,
        tensor_bytes_total: int,
        tensors_total: int,
        skip_reasons: Dict[str, int],
        owned_expert_keys: Iterable[str],
        expert_bias_layers: Iterable[int] = (),
        optional_scales_seen: Iterable[Tuple[Optional[int], str]] = (),
        skipped_empty: bool,
    ) -> None:
        with self._lock:
            self.files_total += 1
            if skipped_empty:
                self.files_skipped_empty += 1
            self.header_bytes_read += header_bytes
            self.tensor_bytes_total += tensor_bytes_total
            self.tensors_total += tensors_total
            for reason, count in skip_reasons.items():
                self.tensors_skipped += count
                self.skip_reason_counts[reason] = (
                    self.skip_reason_counts.get(reason, 0) + count
                )
            self.owned_expert_keys_seen.update(owned_expert_keys)
            self.ckpt_has_expert_bias_layers.update(expert_bias_layers)
            self.ckpt_optional_scales_seen.update(optional_scales_seen)

    def record_file_read(
        self,
        *,
        tensor_bytes_read: int,
        tensors_yielded: int,
        tensors_sliced: int,
        yielded_expert_keys: Iterable[str],
    ) -> None:
        with self._lock:
            self.tensor_bytes_read += tensor_bytes_read
            self.tensors_yielded += tensors_yielded
            self.tensors_sliced += tensors_sliced
            self.owned_expert_keys_yielded.update(yielded_expert_keys)


def _pread_exact(fd: int, size: int, offset: int) -> bytearray:
    """Read exactly ``size`` bytes from ``fd`` at ``offset`` via ``os.pread``."""
    if size < 0:
        raise ValueError(f"Negative pread size: {size}")
    buf = bytearray(size)
    if size == 0:
        return buf
    mv = memoryview(buf)
    pos = 0
    while pos < size:
        chunk = os.pread(fd, min(size - pos, _PREAD_CHUNK_BYTES), offset + pos)
        if not chunk:
            raise EOFError(
                f"Unexpected EOF during os.pread at offset={offset + pos} "
                f"(read {pos}/{size} bytes)."
            )
        n = len(chunk)
        mv[pos : pos + n] = chunk
        pos += n
    return buf


def parse_safetensors_header(
    path: str, fd: Optional[int] = None
) -> Tuple[int, int, Dict[str, SafetensorMeta]]:
    """Parse only the JSON header of ``path`` using ``os.pread`` (zero mmap).

    Returns ``(data_base, header_bytes_read, entries)``.
    """
    owns_fd = fd is None
    if owns_fd:
        fd = os.open(path, os.O_RDONLY)
    assert fd is not None
    try:
        file_size = os.fstat(fd).st_size
        if file_size < 8:
            raise ValueError(
                f"Safetensors file {path!r} is too small ({file_size} bytes)."
            )
        (header_len,) = struct.unpack("<Q", _pread_exact(fd, 8, 0))
        if header_len == 0 or header_len > _MAX_HEADER_BYTES:
            raise ValueError(
                f"Invalid safetensors header length {header_len} in {path!r}."
            )
        data_base = 8 + header_len
        if data_base > file_size:
            raise ValueError(
                f"Safetensors header length {header_len} exceeds file size "
                f"{file_size} in {path!r}."
            )
        header = json.loads(_pread_exact(fd, header_len, 8).decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError(f"Safetensors header in {path!r} is not a JSON object.")

        entries: Dict[str, SafetensorMeta] = {}
        for name, info in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(info, dict):
                raise ValueError(
                    f"Malformed safetensors entry {name!r} in {path!r}: {info!r}"
                )
            dtype_str = info["dtype"]
            shape = tuple(int(d) for d in info["shape"])
            offsets = info["data_offsets"]
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or not isinstance(offsets[0], int)
                or not isinstance(offsets[1], int)
            ):
                raise ValueError(
                    f"Invalid data_offsets for {name!r} in {path!r}: {offsets!r}"
                )
            begin, end = offsets[0], offsets[1]
            if begin < 0 or end < begin or data_base + end > file_size:
                raise ValueError(
                    f"Out-of-bounds data_offsets [{begin}, {end}] for {name!r} "
                    f"in {path!r} (data_base={data_base}, file_size={file_size})."
                )
            torch_dtype = _SAFETENSORS_DTYPE_MAP.get(dtype_str)
            if torch_dtype is not None:
                expected_bytes = math.prod(shape) * torch_dtype.itemsize
                if end - begin != expected_bytes:
                    raise ValueError(
                        f"Tensor {name!r} in {path!r} byte length {end - begin} "
                        f"!= expected {expected_bytes} for shape={shape}, "
                        f"dtype={dtype_str}."
                    )
            entries[name] = SafetensorMeta(
                name=name,
                dtype_str=dtype_str,
                torch_dtype=torch_dtype,
                shape=shape,
                data_begin=begin,
                data_end=end,
                data_base=data_base,
            )
        return data_base, data_base, entries
    finally:
        if owns_fd:
            os.close(fd)


def _is_pp_missing_layer(module: Any) -> bool:
    if module is None:
        return False
    if type(module).__name__ == "PPMissingLayer":
        return True
    try:
        from sglang.srt.models.utils import PPMissingLayer

        return isinstance(module, PPMissingLayer)
    except Exception:
        return False


def _w13_shard_rows(param: Optional[torch.Tensor], is_gated: bool) -> Optional[int]:
    if param is None or param.ndim != 3 or getattr(param, "is_transposed", False):
        return None
    dim1 = int(param.shape[1])
    if is_gated:
        return dim1 // 2 if dim1 % 2 == 0 else None
    return dim1


def _extract_moe_layer_ownership(module: nn.Module) -> Optional[LayerMoEOwnership]:
    """Inspect a FusedMoE (or compatible MoE module) for owned experts."""
    has_resolver = callable(getattr(module, "_weight_loader_expert_ids", None))
    has_ep_attrs = (
        hasattr(module, "moe_ep_rank")
        and hasattr(module, "moe_ep_size")
        and hasattr(module, "num_local_experts")
    )
    if not (has_resolver or has_ep_attrs):
        return None

    # ModelOpt NVFP4 MoE marks tiny scalar input_scale params as needing global
    # experts while weight / weight_scale tensors remain local-expert sharded.
    global_expert_leaves: Set[str] = set()
    for pname, param in module.named_parameters(recurse=False):
        if getattr(param, "_sglang_require_global_experts", False):
            if pname in ("w13_input_scale", "w2_input_scale"):
                global_expert_leaves.add("input_scale")
            else:
                return LayerMoEOwnership(owned_experts=None)

    w13_param = getattr(module, "w13_weight", None)
    w2_param = getattr(module, "w2_weight", None)
    w13_scale_param = getattr(module, "w13_weight_scale", None)
    if w13_scale_param is None:
        w13_scale_param = getattr(module, "w13_weight_scale_inv", None)

    uses_expert_location = bool(getattr(module, "uses_expert_location", False))
    num_logical_routed: Optional[int] = None
    if uses_expert_location:
        try:
            from sglang.srt.eplb.expert_location import (
                get_global_expert_location_metadata,
            )

            eplb_meta = get_global_expert_location_metadata()
            if eplb_meta is not None:
                num_logical_routed = int(eplb_meta.num_logical_experts)
        except Exception:
            num_logical_routed = None
    num_global_routed = (
        num_logical_routed
        if num_logical_routed is not None
        else (
            getattr(module, "_num_global_routed", None)
            or getattr(module, "global_num_experts", None)
            or getattr(module, "num_experts", None)
        )
    )
    num_fused_shared = int(getattr(module, "num_fused_shared_experts", 0) or 0)

    owned: Optional[FrozenSet[int]] = None
    if has_resolver and num_global_routed is not None:
        total_logical = int(num_global_routed) + num_fused_shared
        probe_params = [p for p in (w13_param, w2_param) if p is not None]
        if probe_params:
            owned = frozenset(
                eid
                for p in probe_params
                for eid in range(total_logical)
                if any(True for _ in module._weight_loader_expert_ids(p, eid))
            )
    elif has_ep_attrs and not uses_expert_location:
        ep_rank = int(getattr(module, "moe_ep_rank", 0))
        ep_size = int(getattr(module, "moe_ep_size", 1))
        num_local = int(
            getattr(module, "_num_local_routed", None)
            or getattr(module, "num_local_experts", 0)
        )
        if ep_size > 1 and num_local > 0:
            start_idx = ep_rank * num_local
            owned_set = set(range(start_idx, start_idx + num_local))
            if num_fused_shared > 0 and num_global_routed is not None:
                base = int(num_global_routed)
                owned_set.update(range(base, base + num_fused_shared))
            owned = frozenset(owned_set)

    # Check if contiguous dim-0 row slicing for w1/w3 is safe.
    moe_tp_rank = int(getattr(module, "moe_tp_rank", 0) or 0)
    moe_tp_size = int(getattr(module, "moe_tp_size", 1) or 1)
    use_presharded = bool(getattr(module, "use_presharded_weights", False))
    allow_slice = False
    w13_weight_shard_rows: Optional[int] = None
    w13_scale_shard_rows: Optional[int] = None

    if moe_tp_size > 1 and not use_presharded and w13_param is not None:
        scheme = getattr(module, "scheme", None)
        quant_method = (
            scheme if scheme is not None else getattr(module, "quant_method", None)
        )
        if (
            quant_method is not None
            and type(quant_method).__name__ == "KTEPWrapperMethod"
        ):
            quant_method = getattr(quant_method, "gpu_method", quant_method)
        method_name = type(quant_method).__name__ if quant_method is not None else ""
        runner_cfg = getattr(module, "moe_runner_config", None)
        is_gated = bool(getattr(runner_cfg, "is_gated", True))
        mod_quant_cfg = getattr(module, "quant_config", None)
        is_online_nvfp4 = (
            mod_quant_cfg is not None
            and getattr(mod_quant_cfg, "is_checkpoint_nvfp4_serialized", True) is False
        )
        if (
            not getattr(w13_param, "is_gguf_weight", False)
            and not getattr(module, "_has_fused_shared", False)
            and not is_online_nvfp4
            and method_name not in _TRANSPOSED_MOE_METHOD_NAMES
        ):
            w13_weight_shard_rows = _w13_shard_rows(w13_param, is_gated)
            w13_scale_shard_rows = _w13_shard_rows(w13_scale_param, is_gated)
            allow_slice = (
                w13_weight_shard_rows is not None and w13_weight_shard_rows > 0
            )

    return LayerMoEOwnership(
        owned_experts=owned,
        moe_tp_rank=moe_tp_rank,
        moe_tp_size=moe_tp_size,
        allow_w13_dim0_slice=allow_slice,
        w13_weight_shard_rows=w13_weight_shard_rows,
        w13_scale_shard_rows=w13_scale_shard_rows,
        global_expert_leaves=frozenset(global_expert_leaves),
    )


class RankOwnershipPolicy(msgspec.Struct):
    """Conservative per-rank tensor ownership policy.

    Returns ``"skip:<reason>"`` only when exclusion is provably derived from the
    instantiated ``model`` structure; unrecognized keys default to ``"read_full"``.
    """

    source_prefix: str
    draft_model_idx: Optional[int]
    hf_to_sglang_mapper: Any
    skip_vision: bool
    encoder_only: bool
    vision_prefixes: Tuple[str, ...]
    start_layer: Optional[int]
    end_layer: Optional[int]
    num_hidden_layers: Optional[int]
    skip_embed_tokens: bool
    skip_lm_head: bool
    skip_final_norm: bool
    model_param_names: FrozenSet[str]
    layer_moe: Dict[int, LayerMoEOwnership]
    skip_shared_head_head: bool = False
    deferred_param_prefixes: Tuple[str, ...] = ()

    def _map_name(self, raw_name: str) -> Optional[str]:
        full = self.source_prefix + raw_name
        mapper = self.hf_to_sglang_mapper
        if mapper is not None and hasattr(mapper, "_map_name"):
            return mapper._map_name(full)
        return full

    def _is_vision_key(self, raw_name: str, mapped_name: str) -> bool:
        for prefix in self.vision_prefixes:
            if raw_name.startswith(prefix) or mapped_name.startswith(prefix):
                return True
        return any(
            marker in name
            for name in (raw_name, mapped_name)
            for marker in ("vision_tower", "mm_projector")
        )

    def _is_owned_expert_key(self, mapped_name: str) -> bool:
        lm_name = _strip_lm_prefix(mapped_name)
        layer_id = _layer_id_of(lm_name)
        expert_match = _EXPERT_PROJ_RE.search(lm_name)
        if layer_id is None or expert_match is None:
            return False
        moe_info = self.layer_moe.get(layer_id)
        if moe_info is None:
            return False
        if moe_info.owned_experts is None:
            return True
        if int(expert_match.group(1)) in moe_info.owned_experts:
            return True
        return lm_name.rsplit(".", 1)[-1] in moe_info.global_expert_leaves

    def _maybe_slice_w13(
        self,
        lm_name: str,
        proj: str,
        meta: SafetensorMeta,
        moe_info: LayerMoEOwnership,
    ) -> Optional[RowSliceSpec]:
        if not (
            moe_info.allow_w13_dim0_slice
            and proj in _W13_PROJS
            and meta.ndim == 2
            and meta.torch_dtype is not None
            and moe_info.moe_tp_size > 1
        ):
            return None
        leaf = lm_name.rsplit(".", 1)[-1]
        if leaf in _W13_WEIGHT_LEAVES:
            expected_shard = moe_info.w13_weight_shard_rows
        elif leaf in _W13_SCALE_LEAVES:
            expected_shard = moe_info.w13_scale_shard_rows
        else:
            return None
        if (
            expected_shard is None
            or expected_shard <= 0
            or meta.shape[0] != expected_shard * moe_info.moe_tp_size
        ):
            return None
        row_start = expected_shard * moe_info.moe_tp_rank
        return RowSliceSpec(
            row_start=row_start,
            row_end=row_start + expected_shard,
            moe_tp_rank=moe_info.moe_tp_rank,
            moe_tp_size=moe_info.moe_tp_size,
        )

    def decide(
        self, raw_name: str, meta: SafetensorMeta
    ) -> Tuple[str, Optional[RowSliceSpec]]:
        """Return ``(action, row_slice)`` for ``raw_name``."""
        mtp_match = _MTP_LAYER_RE.search(raw_name)
        if mtp_match is not None:
            if (
                self.draft_model_idx is not None
                and int(mtp_match.group(1)) != self.draft_model_idx
            ):
                return "skip:mtp_other_draft", None
            return "read_full", None

        mapped_name = self._map_name(raw_name)
        if mapped_name is None:
            return "skip:mapper_drop", None

        if (
            mapped_name in self.model_param_names
            or (self.source_prefix + raw_name) in self.model_param_names
        ):
            return "read_full", None

        if self._is_vision_key(raw_name, mapped_name):
            return ("skip:vision_skipped" if self.skip_vision else "read_full"), None
        if self.encoder_only:
            return "skip:encoder_only_non_vision", None

        lm_name = _strip_lm_prefix(mapped_name)
        if lm_name in self.model_param_names:
            return "read_full", None

        if self.skip_embed_tokens and (
            lm_name.startswith("embed_tokens.") or ".embed_tokens." in lm_name
        ):
            return "skip:pp_missing_embed", None

        if self.skip_lm_head and (
            lm_name.startswith("lm_head.")
            or lm_name == "lm_head"
            or (self.skip_shared_head_head and ".shared_head.head." in lm_name)
        ):
            return "skip:pp_missing_lm_head", None

        if self.skip_final_norm and lm_name.startswith(
            ("model.norm.", "norm.", "model.output_attn_res_", "output_attn_res_")
        ):
            return "skip:pp_missing_norm", None

        layer_id = _layer_id_of(lm_name)
        if layer_id is not None:
            if (
                self.num_hidden_layers is not None
                and layer_id >= self.num_hidden_layers
            ):
                return "skip:layer_truncated", None
            if (
                self.start_layer is not None
                and self.end_layer is not None
                and not (self.start_layer <= layer_id < self.end_layer)
            ):
                return "skip:pp_layer_out_of_range", None

            expert_match = _EXPERT_PROJ_RE.search(lm_name)
            if expert_match is not None:
                moe_info = self.layer_moe.get(layer_id)
                if moe_info is not None:
                    expert_id = int(expert_match.group(1))
                    if (
                        moe_info.owned_experts is not None
                        and expert_id not in moe_info.owned_experts
                    ):
                        if lm_name.rsplit(".", 1)[-1] in moe_info.global_expert_leaves:
                            return "read_full", None
                        return "skip:ep_non_local_expert", None

                    row_slice = self._maybe_slice_w13(
                        lm_name, expert_match.group(2), meta, moe_info
                    )
                    if row_slice is not None:
                        return "read_slice", row_slice

        return "read_full", None


def build_rank_ownership_policy(
    model: nn.Module,
    *,
    source_prefix: str = "",
    draft_model_idx: Optional[int] = None,
) -> RankOwnershipPolicy:
    """Inspect ``model`` and build a conservative ``RankOwnershipPolicy``."""
    hf_to_sglang_mapper = getattr(model, "hf_to_sglang_mapper", None)
    has_lm_attr = hasattr(model, "language_model")
    lm = getattr(model, "language_model", None) if has_lm_attr else model
    encoder_only = has_lm_attr and lm is None

    vision_prefixes = tuple(
        getattr(
            model,
            "encoder_only_safetensors_weight_prefixes",
            ("vision_tower.", "mm_projector."),
        )
    )
    skip_vision = (
        bool(getattr(model, "_skip_vision", False))
        and getattr(model, "vision_tower", None) is None
        and getattr(model, "mm_projector", None) is None
    )

    inner = getattr(lm, "model", lm) if lm is not None else None
    start_layer = (
        getattr(inner, "start_layer", getattr(lm, "start_layer", None))
        if lm is not None
        else None
    )
    end_layer = (
        getattr(inner, "end_layer", getattr(lm, "end_layer", None))
        if lm is not None
        else None
    )
    if not (isinstance(start_layer, int) and isinstance(end_layer, int)):
        start_layer = end_layer = None

    lm_config = getattr(lm, "config", None) if lm is not None else None
    num_hidden_layers = (
        getattr(lm_config, "num_hidden_layers", None) if lm_config is not None else None
    )
    if not isinstance(num_hidden_layers, int):
        num_hidden_layers = None

    tie_word_embeddings = bool(
        getattr(lm_config, "tie_word_embeddings", False)
        if lm_config is not None
        else False
    )
    skip_embed_tokens = (
        lm is not None
        and not tie_word_embeddings
        and _is_pp_missing_layer(getattr(inner, "embed_tokens", None))
    )
    skip_lm_head = lm is not None and _is_pp_missing_layer(getattr(lm, "lm_head", None))
    skip_shared_head_head = False
    skip_final_norm = lm is not None and _is_pp_missing_layer(
        getattr(inner, "norm", None)
    )
    deferred_param_prefixes: Tuple[str, ...] = ()

    # DeepSeek/GLM NextN EAGLE draft models hold a single MTP layer at
    # model.layers.<nextn_layer_id>.* and bind embed_tokens/lm_head from the
    # target model afterward.
    has_nextn_conf = callable(getattr(lm, "_initialize_nextn_conf", None))
    has_nextn_layer_id = callable(getattr(lm, "_get_nextn_layer_id", None))
    is_nextn_model = (
        lm is not None
        and inner is not None
        and (has_nextn_conf or has_nextn_layer_id)
        and hasattr(inner, "decoder")
        and not hasattr(inner, "layers")
    )
    nextn_layer_id: Optional[int] = None
    nextn_require_all_experts = False
    if is_nextn_model:
        try:
            if has_nextn_conf:
                nextn_layer_id = getattr(
                    lm._initialize_nextn_conf(is_nextn=True), "nextn_layer_id", None
                )
            else:
                nextn_layer_id = lm._get_nextn_layer_id()
        except Exception:
            nextn_layer_id = None
        if isinstance(nextn_layer_id, int):
            start_layer = nextn_layer_id
            end_layer = nextn_layer_id + 1
            num_hidden_layers = None
            skip_embed_tokens = True
            skip_lm_head = True
            skip_shared_head_head = True
            skip_final_norm = True
            deferred_param_prefixes = ("model.embed_tokens.", "lm_head.")
            try:
                from sglang.srt.models.deepseek_common.utils import (
                    enable_nextn_moe_bf16_cast_to_fp8,
                )

                nextn_require_all_experts = bool(
                    enable_nextn_moe_bf16_cast_to_fp8(getattr(lm, "quant_config", None))
                )
            except Exception:
                nextn_require_all_experts = False

    # Conservatively disable PP layer skipping when NVFP4->FP8 attention casting
    # materializes layers before PP filtering.
    if not is_nextn_model and callable(
        getattr(lm, "_maybe_quant_weights_to_fp8_ue8m0", None)
    ):
        try:
            from sglang.srt.environ import envs

            if envs.SGLANG_NVFP4_CKPT_FP8_GEMM_IN_ATTN.get():
                start_layer = end_layer = None
        except Exception:
            pass

    model_param_names = frozenset(
        name
        for name, _ in model.named_parameters()
        if not (deferred_param_prefixes and name.startswith(deferred_param_prefixes))
    )

    layer_moe: Dict[int, LayerMoEOwnership] = {}
    for mod_name, module in model.named_modules():
        if is_nextn_model and isinstance(nextn_layer_id, int):
            ownership = _extract_moe_layer_ownership(module)
            if ownership is not None:
                layer_moe[nextn_layer_id] = (
                    LayerMoEOwnership(owned_experts=None)
                    if nextn_require_all_experts
                    else ownership
                )
            continue
        layer_id = getattr(module, "layer_id", None)
        if not isinstance(layer_id, int):
            layer_id = _layer_id_of(mod_name)
        if not isinstance(layer_id, int):
            continue
        ownership = _extract_moe_layer_ownership(module)
        if ownership is not None:
            layer_moe[layer_id] = ownership

    return RankOwnershipPolicy(
        source_prefix=source_prefix,
        draft_model_idx=draft_model_idx,
        hf_to_sglang_mapper=hf_to_sglang_mapper,
        skip_vision=skip_vision,
        encoder_only=encoder_only,
        vision_prefixes=vision_prefixes,
        start_layer=start_layer,
        end_layer=end_layer,
        num_hidden_layers=num_hidden_layers,
        skip_embed_tokens=skip_embed_tokens,
        skip_lm_head=skip_lm_head,
        skip_shared_head_head=skip_shared_head_head,
        skip_final_norm=skip_final_norm,
        model_param_names=model_param_names,
        layer_moe=layer_moe,
        deferred_param_prefixes=deferred_param_prefixes,
    )


class SelectiveLoadContext(msgspec.Struct):
    """Holds policy, accounting stats, and post-load completeness checks."""

    policy: RankOwnershipPolicy
    stats: SelectiveLoadStats = msgspec.field(default_factory=SelectiveLoadStats)
    strict: bool = True

    def verify_completeness(
        self,
        model: nn.Module,
        loaded_params: Optional[Iterable[str]],
    ) -> None:
        """Fail fast if any required parameter or owned expert was not loaded."""
        if not self.stats.completed:
            raise RuntimeError(
                "Selective safetensors pread iterator did not finish draining all "
                "checkpoint shards; refusing to accept potentially incomplete weights."
            )

        missing_owned_experts = sorted(
            self.stats.owned_expert_keys_seen - self.stats.owned_expert_keys_yielded
        )
        if missing_owned_experts:
            preview = ", ".join(missing_owned_experts[:16])
            raise RuntimeError(
                "Selective safetensors pread dropped owned expert tensors: "
                f"missing={len(missing_owned_experts)} [{preview}]."
            )

        expected_named = dict(model.named_parameters())
        waived_optional: List[str] = []
        if loaded_params is not None:
            loaded_set = set(loaded_params)
            # Treat aliased / tied nn.Parameter attributes as loaded whenever
            # another parameter name referencing the same object was loaded.
            loaded_param_ids = {
                id(p)
                for n, p in model.named_parameters(remove_duplicate=False)
                if n in loaded_set
            }
            missing_params: List[str] = []
            for p_name in sorted(expected_named):
                if (
                    p_name in loaded_set
                    or id(expected_named[p_name]) in loaded_param_ids
                ):
                    continue
                if self._is_waivable_absent_optional_param(
                    p_name, loaded_set, model=model
                ):
                    waived_optional.append(p_name)
                else:
                    missing_params.append(p_name)
            if missing_params:
                preview = ", ".join(missing_params[:16])
                raise RuntimeError(
                    "Selective safetensors pread completeness check FAILED: "
                    f"missing={len(missing_params)}/{len(expected_named)} "
                    f"model parameters were not loaded [{preview}]."
                )
        elif self.strict and (
            self.stats.tensors_skipped > 0 or self.stats.tensors_sliced > 0
        ):
            raise RuntimeError(
                "Selective safetensors pread completeness check FAILED: "
                f"skipped {self.stats.tensors_skipped} / sliced "
                f"{self.stats.tensors_sliced} tensors but "
                f"{type(model).__name__}.load_weights() returned None, so "
                "100% parameter coverage cannot be verified. Disable "
                "SGLANG_SELECTIVE_SAFETENSORS_PREAD or return loaded_params "
                "from load_weights()."
            )

        is_rank0 = (
            not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
        )
        log_fn = logger.info if is_rank0 else logger.debug
        gib = 1024.0**3
        log_fn(
            "Selective safetensors pread complete: read=%.3f GiB / %.3f GiB "
            "(%.2fx reduction, header=%.2f MiB), tensors=%d/%d yielded "
            "(sliced=%d, skipped=%d, empty_files=%d/%d, reasons=%s), "
            "params_verified=%d (optional_absent=%d), elapsed=%.2fs",
            self.stats.total_bytes_read / gib,
            self.stats.tensor_bytes_total / gib,
            self.stats.read_reduction_ratio,
            self.stats.header_bytes_read / (1024.0**2),
            self.stats.tensors_yielded,
            self.stats.tensors_total,
            self.stats.tensors_sliced,
            self.stats.tensors_skipped,
            self.stats.files_skipped_empty,
            self.stats.files_total,
            dict(sorted(self.stats.skip_reason_counts.items())),
            len(expected_named) - len(waived_optional),
            len(waived_optional),
            self.stats.elapsed_seconds,
        )

    def _is_waivable_absent_optional_param(
        self,
        param_name: str,
        loaded_set: Optional[Set[str]] = None,
        model: Optional[nn.Module] = None,
    ) -> bool:
        """Return True only for provably deferred, derived, or header-absent params."""
        if self.policy.deferred_param_prefixes and param_name.startswith(
            self.policy.deferred_param_prefixes
        ):
            return True

        # NVFP4 swizzled blockscale placeholders populated after loading.
        if loaded_set is not None:
            for swizzled_sfx, src_sfx in (
                (".w13_blockscale_swizzled", ".w13_weight_scale"),
                (".w2_blockscale_swizzled", ".w2_weight_scale"),
            ):
                if param_name.endswith(swizzled_sfx):
                    return (param_name[: -len(swizzled_sfx)] + src_sfx) in loaded_set

            # Online FP8 quantization (is_checkpoint_fp8_serialized=False)
            # derives weight_scale tensors during process_weights_after_loading()
            # from the loaded BF16/FP16 weights.
            if model is not None:
                for scale_sfx, weight_sfx in (
                    (".w13_weight_scale", ".w13_weight"),
                    (".w2_weight_scale", ".w2_weight"),
                    (".weight_scale", ".weight"),
                ):
                    if param_name.endswith(scale_sfx):
                        prefix = param_name[: -len(scale_sfx)]
                        if (prefix + weight_sfx) in loaded_set:
                            try:
                                owner = model.get_submodule(prefix)
                            except AttributeError:
                                owner = None
                            qmethod = getattr(owner, "quant_method", None)
                            qcfg = getattr(qmethod, "quant_config", None)
                            if (
                                qcfg is not None
                                and getattr(qcfg, "is_checkpoint_fp8_serialized", True)
                                is False
                            ):
                                return True

        layer_id = _layer_id_of(param_name)
        if param_name.endswith(_OPTIONAL_EXPERT_BIAS_SUFFIXES):
            if layer_id is not None:
                return layer_id not in self.stats.ckpt_has_expert_bias_layers
            return not self.stats.ckpt_has_expert_bias_layers

        # Expert input scales and non-expert scales are tracked separately per
        # layer so mixed-quant checkpoints do not cause false failures.
        if _EXPERT_INPUT_SCALE_KEY_RE.search(param_name):
            seen = self.stats.ckpt_optional_scales_seen
            if layer_id is not None:
                return not any(
                    (lid, sfx) in seen
                    for lid in (layer_id, None)
                    for sfx in _OPTIONAL_EXPERT_SCALE_SUFFIXES
                )
            return not any(sfx in _OPTIONAL_EXPERT_SCALE_SUFFIXES for _, sfx in seen)

        for suffix in _OPTIONAL_SCALE_SUFFIXES:
            if param_name.endswith(suffix):
                seen = self.stats.ckpt_optional_scales_seen
                if layer_id is not None:
                    return (layer_id, suffix) not in seen and (None, suffix) not in seen
                return all(s != suffix for _, s in seen)

        return False


def _tensor_from_bytes(
    buf: bytearray,
    dtype: torch.dtype,
    shape: Tuple[int, ...],
) -> torch.Tensor:
    if len(buf) == 0:
        return torch.empty(shape, dtype=dtype)
    return torch.frombuffer(buf, dtype=dtype).reshape(shape)


def _compute_span(
    meta: SafetensorMeta,
    row_slice: Optional[RowSliceSpec],
) -> Tuple[int, int, Tuple[int, ...]]:
    """Return ``(file_offset, byte_length, target_shape)`` for one tensor read."""
    if row_slice is None:
        return meta.file_offset, meta.nbytes, meta.shape

    assert meta.torch_dtype is not None and meta.ndim == 2
    rows_total, cols = meta.shape
    row_bytes = cols * meta.torch_dtype.itemsize
    if not (0 <= row_slice.row_start <= row_slice.row_end <= rows_total):
        raise ValueError(
            f"Row slice [{row_slice.row_start}, {row_slice.row_end}) out of bounds "
            f"for {meta.name!r} with shape {meta.shape}."
        )
    offset = meta.file_offset + row_slice.row_start * row_bytes
    length = (row_slice.row_end - row_slice.row_start) * row_bytes
    return offset, length, (row_slice.row_end - row_slice.row_start, cols)


def _record_optional_header_presence(
    inspect_name: str,
    expert_bias_layers: Set[int],
    optional_scales_seen: Set[Tuple[Optional[int], str]],
) -> None:
    layer_id = _layer_id_of(inspect_name)
    if _EXPERT_BIAS_KEY_RE.search(inspect_name):
        expert_bias_layers.add(layer_id if layer_id is not None else -1)
    if _EXPERT_INPUT_SCALE_KEY_RE.search(inspect_name):
        for sfx in _OPTIONAL_EXPERT_SCALE_SUFFIXES:
            optional_scales_seen.add((layer_id, sfx))
        return
    for opt_suffix in _OPTIONAL_SCALE_SUFFIXES:
        if inspect_name.endswith(opt_suffix):
            optional_scales_seen.add((layer_id, opt_suffix))
            return


def _coalesce_spans(
    planned: List[
        Tuple[int, int, Tuple[int, ...], SafetensorMeta, Optional[RowSliceSpec]]
    ],
    max_coalesce_bytes: int,
) -> List[
    List[Tuple[int, int, Tuple[int, ...], SafetensorMeta, Optional[RowSliceSpec]]]
]:
    groups: List[
        List[Tuple[int, int, Tuple[int, ...], SafetensorMeta, Optional[RowSliceSpec]]]
    ] = []
    for item in planned:
        off, length, _, _, _ = item
        if groups:
            prev_group = groups[-1]
            group_start = prev_group[0][0]
            prev_end = prev_group[-1][0] + prev_group[-1][1]
            if off == prev_end and (off + length - group_start) <= max_coalesce_bytes:
                prev_group.append(item)
                continue
        groups.append([item])
    return groups


def _load_shard_selective_pread(
    st_file: str,
    policy: RankOwnershipPolicy,
    stats: SelectiveLoadStats,
    *,
    max_coalesce_bytes: int = _MAX_COALESCE_BYTES,
    drop_cache_after_load: bool = False,
    drop_cache_fn: Optional[Callable[[str], None]] = None,
) -> Dict[str, torch.Tensor]:
    """Open ``st_file`` once, parse header, and ``os.pread`` only owned spans."""
    fd = os.open(st_file, os.O_RDONLY)
    try:
        _, header_bytes, entries = parse_safetensors_header(st_file, fd=fd)

        planned: List[
            Tuple[int, int, Tuple[int, ...], SafetensorMeta, Optional[RowSliceSpec]]
        ] = []
        fallback_names: List[Tuple[SafetensorMeta, Optional[RowSliceSpec]]] = []
        skip_reasons: Dict[str, int] = {}
        owned_expert_keys: List[str] = []
        expert_bias_layers: Set[int] = set()
        optional_scales_seen: Set[Tuple[Optional[int], str]] = set()
        tensor_bytes_total = 0

        for raw_name, meta in entries.items():
            tensor_bytes_total += meta.nbytes
            mapped = policy._map_name(raw_name)
            _record_optional_header_presence(
                mapped if mapped is not None else raw_name,
                expert_bias_layers,
                optional_scales_seen,
            )

            action, row_slice = policy.decide(raw_name, meta)
            if action.startswith("skip:"):
                reason = action[len("skip:") :]
                skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
                continue

            if mapped is not None and policy._is_owned_expert_key(mapped):
                owned_expert_keys.append(raw_name)

            if meta.torch_dtype is None:
                fallback_names.append((meta, row_slice))
            else:
                off, length, target_shape = _compute_span(meta, row_slice)
                planned.append((off, length, target_shape, meta, row_slice))

        skipped_empty = not planned and not fallback_names
        stats.record_file_plan(
            header_bytes=header_bytes,
            tensor_bytes_total=tensor_bytes_total,
            tensors_total=len(entries),
            skip_reasons=skip_reasons,
            owned_expert_keys=owned_expert_keys,
            expert_bias_layers=expert_bias_layers,
            optional_scales_seen=optional_scales_seen,
            skipped_empty=skipped_empty,
        )
        if skipped_empty:
            return {}

        planned.sort(key=lambda item: item[0])
        groups = _coalesce_spans(planned, max_coalesce_bytes)

        result: Dict[str, torch.Tensor] = {}
        bytes_read = 0
        sliced_count = 0

        for group in groups:
            group_start = group[0][0]
            group_len = group[-1][0] + group[-1][1] - group_start
            group_buf = _pread_exact(fd, group_len, group_start)
            bytes_read += group_len
            mv = memoryview(group_buf) if len(group) > 1 else None

            for off, length, target_shape, meta, row_slice in group:
                assert meta.torch_dtype is not None
                # Copy sub-slices for coalesced groups so individual tensors do
                # not pin the combined buffer alive.
                buf = (
                    group_buf
                    if mv is None
                    else bytearray(mv[off - group_start : off - group_start + length])
                )
                tensor = _tensor_from_bytes(buf, meta.torch_dtype, target_shape)
                if row_slice is not None:
                    tensor._sglang_presliced_dim0 = (
                        row_slice.moe_tp_rank,
                        row_slice.moe_tp_size,
                    )
                    sliced_count += 1
                result[meta.name] = tensor

        if fallback_names:
            import safetensors.torch

            with open(st_file, "rb") as f:
                raw_bytes = f.read()
            bytes_read += len(raw_bytes)
            loaded_all = safetensors.torch.load(raw_bytes)
            for meta, row_slice in fallback_names:
                tensor = loaded_all[meta.name]
                if row_slice is not None:
                    tensor = tensor[
                        row_slice.row_start : row_slice.row_end
                    ].contiguous()
                    tensor._sglang_presliced_dim0 = (
                        row_slice.moe_tp_rank,
                        row_slice.moe_tp_size,
                    )
                    sliced_count += 1
                result[meta.name] = tensor

        stats.record_file_read(
            tensor_bytes_read=bytes_read,
            tensors_yielded=len(result),
            tensors_sliced=sliced_count,
            yielded_expert_keys=[k for k in owned_expert_keys if k in result],
        )
        return result
    finally:
        os.close(fd)
        if drop_cache_after_load and drop_cache_fn is not None:
            drop_cache_fn(st_file)


def selective_safetensors_weights_iterator(
    hf_weights_files: List[str],
    context: SelectiveLoadContext,
    *,
    max_workers: int = 1,
    drop_cache_after_load: bool = False,
    max_inflight_bytes: Optional[int] = None,
    max_coalesce_bytes: int = _MAX_COALESCE_BYTES,
    drop_cache_fn: Optional[Callable[[str], None]] = None,
    enable_tqdm: Optional[bool] = None,
) -> Generator[Tuple[str, torch.Tensor], None, None]:
    """Iterate over owned safetensors weights via ``os.pread`` (zero mmap).

    Supports single-threaded (``max_workers <= 1``) and bounded sliding-window
    multi-threaded execution (``max_workers > 1``).
    """
    if enable_tqdm is None:
        enable_tqdm = (
            not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0
        )

    try:
        from tqdm.auto import tqdm as _tqdm
    except Exception:
        _tqdm = None

    t0 = time.perf_counter()
    policy = context.policy
    stats = context.stats

    def _run_one(st_file: str) -> Dict[str, torch.Tensor]:
        return _load_shard_selective_pread(
            st_file,
            policy,
            stats,
            max_coalesce_bytes=max_coalesce_bytes,
            drop_cache_after_load=drop_cache_after_load,
            drop_cache_fn=drop_cache_fn,
        )

    pbar = (
        _tqdm(
            total=len(hf_weights_files),
            desc="Selective pread loading shards",
            disable=not enable_tqdm,
        )
        if _tqdm is not None
        else None
    )

    try:
        if max_workers <= 1 or len(hf_weights_files) <= 1:
            for st_file in hf_weights_files:
                state_dict = _run_one(st_file)
                for name in sorted(state_dict):
                    yield name, state_dict.pop(name)
                del state_dict
                if pbar is not None:
                    pbar.update(1)
        else:
            buffer_size = max_workers + 1
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=max_workers
            ) as executor:
                file_iter = iter(hf_weights_files)
                pending: collections.deque = collections.deque()
                next_file = next(file_iter, None)
                inflight_bytes = 0

                def fill_window() -> None:
                    nonlocal next_file, inflight_bytes
                    while next_file is not None and len(pending) < buffer_size:
                        size = os.path.getsize(next_file)
                        if (
                            max_inflight_bytes is not None
                            and pending
                            and inflight_bytes + size > max_inflight_bytes
                        ):
                            break
                        pending.append(
                            (next_file, size, executor.submit(_run_one, next_file))
                        )
                        inflight_bytes += size
                        next_file = next(file_iter, None)

                fill_window()
                while pending:
                    _, size, future = pending.popleft()
                    state_dict = future.result()
                    del future

                    for name in sorted(state_dict):
                        yield name, state_dict.pop(name)
                    del state_dict
                    # Release the current shard's byte budget only after its
                    # tensors have been yielded and dropped from state_dict so
                    # fill_window() does not load the next shard alongside it
                    # under a tight (e.g. one-shard) budget.
                    inflight_bytes -= size
                    fill_window()
                    if pbar is not None:
                        pbar.update(1)

        stats.elapsed_seconds = time.perf_counter() - t0
        stats.completed = True
    finally:
        if pbar is not None:
            pbar.close()
