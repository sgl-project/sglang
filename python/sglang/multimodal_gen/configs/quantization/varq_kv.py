# SPDX-License-Identifier: Apache-2.0
"""Typed VAR-Q CLI settings carried by ServerArgs.kv_cache_varq_config.
Tuning-free symmetric quantization: no calibration, clustering, or zero point;
by default, one scale per (causal segment/generation chunk, head, channel)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module

_BITS = dict(
    zip(
        "off none bf16 int8 int6 int4 int3 int2".split(),
        (None, None, None, 8, 6, 4, 3, 2),
    )
)
# Reject grouping typos before the first packed chunk.
_METHODS = frozenset(
    "VARQ G_TENSOR G_SCALE_HEAD_DIM G_HEAD_DIM G_SCALE G_TOKEN G_TOKEN_HEAD".split()
)


def _parse_bits(val: str | int | None) -> int | None:
    if val is None or isinstance(val, int):
        return val
    key = str(val).strip().lower()
    if key not in _BITS:
        raise ValueError(f"kv-cache-varq must be one of {list(_BITS)}, got {val!r}")
    return _BITS[key]


def _finite_int(value, name: str, *, minimum: int) -> int:
    """Accept finite integral numbers, excluding bools and None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"kv-cache-varq {name} must be an integer, got {value!r}")
    if isinstance(value, float) and (
        not math.isfinite(value) or not value.is_integer()
    ):
        raise ValueError(
            f"kv-cache-varq {name} must be a finite integer, got {value!r}"
        )
    value = int(value)
    if value < minimum:
        raise ValueError(f"kv-cache-varq {name} must be >= {minimum}, got {value}")
    return value


def _finite_positive(value):
    error = (
        "kv-cache-varq compression_ratio must be a finite positive number, "
        f"got {value!r}"
    )
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(error)
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(error) from exc
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(error)
    return value


def _flag(value, name: str):
    """argparse passes 0/1 ints for the boolean flags; accept only those."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValueError(f"kv-cache-varq {name} must be 0/1 or a bool, got {value!r}")


def get_varq_functions() -> tuple[Callable, Callable]:
    try:
        codec = import_module("VAR_Q")
        quantize_tensor, dequantize_tensor = (
            codec.quantize_tensor,
            codec.dequantize_tensor,
        )
    except (ImportError, AttributeError) as exc:
        raise ImportError(
            "--kv-cache-varq requires the VAR_Q package with quantize_tensor and "
            "dequantize_tensor; see docs/docs/sglang-diffusion/quantization.mdx"
        ) from exc
    if not callable(quantize_tensor) or not callable(dequantize_tensor):
        raise ImportError(
            "VAR_Q must export callable quantize_tensor and dequantize_tensor"
        )
    return quantize_tensor, dequantize_tensor


@dataclass
class VARQKVQuantArgs:
    """VAR-Q KV-cache settings; bits=None keeps the cache in plain bf16."""

    bits: int | None = None  # None => off; 8/6/4/3/2
    quant_method: str = "VARQ"  # VAR-Q grouping; see VAR_Q.quant
    # Causal segments already define scale groups; 1.0 keeps each group whole.
    compression_ratio: float = 1.0
    max_scale_seq_len: int | None = None
    pack_to_int32: bool = True
    keep_recent_chunks: int = 1  # completed chunks kept bf16 (recency guard)
    sink: bool = True  # quantize the attention sink too
    sink_keep_chunks: int = 0  # leading sink chunks kept bf16 forever

    @property
    def enabled(self) -> bool:
        return self.bits is not None

    def validate(self) -> VARQKVQuantArgs:
        if self.bits is not None and (
            isinstance(self.bits, bool)
            or not isinstance(self.bits, int)
            or self.bits not in (2, 3, 4, 6, 8)
        ):
            raise ValueError(
                f"kv-cache-varq bits must be one of 2/3/4/6/8, got {self.bits}"
            )
        if not isinstance(self.quant_method, str) or self.quant_method not in _METHODS:
            raise ValueError(
                f"kv-cache-varq quant_method must be one of {sorted(_METHODS)}, "
                f"got {self.quant_method!r}"
            )
        self.pack_to_int32 = _flag(self.pack_to_int32, "pack_to_int32")
        self.sink = _flag(self.sink, "sink")
        if self.bits is not None and not self.pack_to_int32 and self.bits in (2, 3, 6):
            raise ValueError(f"kv-cache-varq bits={self.bits} requires pack_to_int32")
        self.compression_ratio = _finite_positive(self.compression_ratio)
        # Count fields: nested dicts and the Python API bypass the CLI's int()
        # conversion, and NaN/inf would silently disable packing.
        if self.max_scale_seq_len is not None:
            self.max_scale_seq_len = _finite_int(
                self.max_scale_seq_len, "max_scale_seq_len", minimum=1
            )
        self.keep_recent_chunks = _finite_int(
            self.keep_recent_chunks, "keep_recent_chunks", minimum=0
        )
        self.sink_keep_chunks = _finite_int(
            self.sink_keep_chunks, "sink_keep_chunks", minimum=0
        )
        if self.bits is not None:
            get_varq_functions()
        return self

    def validate_cuda(self) -> None:
        """Check the extension in the worker, not in the CPU launcher."""
        if not self.enabled or not self.pack_to_int32:
            return
        try:
            import_module("VAR_Q.fused.flash_dequant_cuda").load_extension()
        except (ImportError, AttributeError, OSError, RuntimeError) as exc:
            raise ImportError(
                "VAR-Q CUDA extension unavailable; run scripts/install_varq.py "
                "in the worker's PyTorch environment"
            ) from exc

    def describe(self) -> str:
        if not self.enabled:
            return "off"
        return (
            f"int{self.bits} method={self.quant_method} "
            f"r={self.compression_ratio} "
            f"max_scale_seq={self.max_scale_seq_len} "
            f"pack={self.pack_to_int32} recent={self.keep_recent_chunks} "
            f"sink={self.sink} sink_keep={self.sink_keep_chunks}"
        )

    @classmethod
    def from_dict(cls, kwargs: dict) -> VARQKVQuantArgs:
        """Build from flat CLI kwargs (dest names ``kv_cache_varq*``)."""
        master = kwargs.get("kv_cache_varq")
        if master is None:
            stray = sorted(
                k
                for k, v in kwargs.items()
                if k.startswith("kv_cache_varq_")
                and k != "kv_cache_varq_config"
                and v is not None
            )
            if stray:
                raise ValueError(
                    f"{stray} require --kv-cache-varq to be set "
                    f"(off|int8|int6|int4|int3|int2)"
                )
            return cls()
        inst = cls(bits=_parse_bits(master))
        # Keep raw values so nested objects and flat flags share validate().
        for field, key in (
            ("quant_method", "kv_cache_varq_quant_method"),
            ("compression_ratio", "kv_cache_varq_compression_ratio"),
            ("max_scale_seq_len", "kv_cache_varq_max_scale_seq_len"),
            ("pack_to_int32", "kv_cache_varq_pack_to_int32"),
            ("keep_recent_chunks", "kv_cache_varq_keep_recent"),
            ("sink_keep_chunks", "kv_cache_varq_sink_keep"),
            ("sink", "kv_cache_varq_sink"),
        ):
            # argparse uses None for flags that were not supplied.
            if kwargs.get(key) is not None:
                setattr(inst, field, kwargs[key])
        return inst.validate()
