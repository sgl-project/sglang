# SPDX-License-Identifier: Apache-2.0
"""Stable identities for static calibration and native linear host checkpoints.

Descriptors contain representation metadata, never request data, storage capacity,
device addresses, or dynamic scale values. This module has no torch dependency;
collectors consume tensor metadata (and scalar calibration values) by protocol.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Iterable


def _digest(schema: str, descriptor: Any) -> str:
    encoded = json.dumps(
        {"schema": schema, "descriptor": descriptor},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    ).encode("utf-8")
    # 128 bits, kept short enough for file-backed object names.
    return hashlib.sha256(encoded).hexdigest()[:32]


def scalar_scale(value: Any) -> float:
    """Read one effective static scale; None means the unscaled value 1.0."""
    if value is None:
        return 1.0
    if hasattr(value, "numel"):
        if value.numel() != 1:
            raise ValueError("KV calibration identity requires scalar scales.")
        value = value.detach().cpu().item()
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid KV cache scale: {value}")
    return value


def calibration_fingerprint(records: Iterable[dict], *, dtype: str) -> str:
    """Hash resolved per-layer scalar calibration, independent of file paths."""
    layers = sorted(records, key=lambda row: (row["layer_id"], row["module"]))
    if not layers:
        raise ValueError("Cannot identify FP8 calibration without attention layers.")
    return "kvscale-v2-" + _digest(
        "ordinary-fp8-calibration-v2", {"dtype": dtype, "layers": layers}
    )


def _page_buffer_descriptor(tensor: Any) -> dict:
    shape = tuple(int(n) for n in tensor.shape)
    if len(shape) < 1:
        raise ValueError("Linear checkpoint buffers require a leading slot axis.")
    strides = tuple(int(n) for n in tensor.stride())
    if len(strides) != len(shape):
        raise ValueError("Invalid linear checkpoint buffer strides.")
    return {
        "dtype": str(tensor.dtype).removeprefix("torch."),
        # Native MambaPoolHost is slot-major. Exclude only capacity, not layers.
        "shape_per_slot": shape[1:],
        "strides": strides,
    }


def native_linear_state_descriptor(
    host_pool: Any, *, pool_name: str, layer_ids: Iterable[int]
) -> dict:
    """Describe actual MambaPoolHost page bytes, including packed draft rows.

    page_first and page_first_direct expose the same slot-major object order.
    Their device-to-host transfer mechanism does not change object identity.
    Dynamic INT8 state transport is deliberately not enabled by this descriptor.
    """
    if host_pool.layout not in ("page_first", "page_first_direct"):
        raise ValueError("Unsupported native linear checkpoint host layout.")
    temporal = _page_buffer_descriptor(host_pool.temporal_buffer)
    conv = [_page_buffer_descriptor(t) for t in host_pool.conv_buffer]
    if not conv:
        raise ValueError("Native linear checkpoints require convolution buffers.")
    float_dtypes = {"float32", "bfloat16", "float16"}
    if any(part["dtype"] not in float_dtypes for part in [temporal, *conv]):
        raise ValueError(
            "Quantized linear checkpoint L3 transport is not implemented; "
            "a fingerprint alone cannot restore dynamic scales."
        )
    return {
        "pool": pool_name,
        "format": "native-linear-slot-v1",
        "page_size": int(host_pool.page_size),
        "layer_ids": tuple(int(i) for i in layer_ids),
        "temporal": temporal,
        "conv": conv,
        "extra_checkpoint_buffers": [
            _page_buffer_descriptor(t)
            for t in getattr(host_pool, "slot_state_buffers", ())
        ],
    }


def representation_fingerprint(
    calibration: str | None, state_descriptors: Iterable[dict] = ()
) -> str | None:
    states = sorted(state_descriptors, key=lambda row: row["pool"])
    if len({row["pool"] for row in states}) != len(states):
        raise ValueError("Duplicate linear checkpoint pool identities.")
    if calibration is None and not states:
        return None  # Preserve ordinary unquantized dense namespaces.
    return "crep-v2-" + _digest(
        "hicache-representation-v2",
        {"calibration": calibration, "linear_states": states},
    )


def validate_representation_topology(
    *, tp_size: int, pp_size: int, cp_size: int, dcp_size: int
) -> None:
    if (tp_size, pp_size, cp_size, dcp_size) != (1, 1, 1, 1):
        raise ValueError(
            "HiCache representation fingerprint v2 currently requires "
            "attention TP=PP=CP=DCP=1. Multi-rank descriptors must be globally "
            "agreed before enabling this experimental feature on other topologies."
        )
