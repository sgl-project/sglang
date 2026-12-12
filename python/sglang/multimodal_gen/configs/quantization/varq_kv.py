# SPDX-License-Identifier: Apache-2.0
"""Typed VAR-Q CLI settings carried by ServerArgs.kv_cache_varq_config.
Tuning-free symmetric quantization: no calibration, clustering, or zero point;
by default, one scale per (causal segment/generation chunk, head, channel)."""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass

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


def _finite_int(value, name: str, *, minimum: int):
    """Accept None or finite integers at least the minimum, excluding bools."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"kv-cache-varq {name} must be an integer, got {value!r}")
    if not math.isfinite(float(value)) or int(value) != value:
        raise ValueError(
            f"kv-cache-varq {name} must be a finite integer, got {value!r}"
        )
    value = int(value)
    if value < minimum:
        raise ValueError(f"kv-cache-varq {name} must be >= {minimum}, got {value}")
    return value


def _finite_positive(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) <= 0.0
    ):
        raise ValueError(
            "kv-cache-varq compression_ratio must be a finite positive number, "
            f"got {value!r}"
        )
    return float(value)


def _flag(value, name: str):
    """argparse passes 0/1 ints for the boolean flags; accept only those."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise ValueError(f"kv-cache-varq {name} must be 0/1 or a bool, got {value!r}")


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
        if self.bits not in (None, 2, 3, 4, 6, 8):
            raise ValueError(
                f"kv-cache-varq bits must be one of 2/3/4/6/8, got {self.bits}"
            )
        if self.quant_method not in _METHODS:
            raise ValueError(
                f"kv-cache-varq quant_method must be one of {sorted(_METHODS)}, "
                f"got {self.quant_method!r}"
            )
        if self.bits is not None and not self.pack_to_int32 and self.bits in (2, 3, 6):
            raise ValueError(f"kv-cache-varq bits={self.bits} requires pack_to_int32")
        if not math.isfinite(float(self.compression_ratio)) or not (
            0.0 < float(self.compression_ratio)
        ):
            raise ValueError(
                "kv-cache-varq compression_ratio must be a finite positive number"
            )
        # Count fields: nested dicts and the Python API bypass the CLI's int()
        # conversion, and NaN/inf would silently disable packing.
        self.max_scale_seq_len = _finite_int(
            self.max_scale_seq_len, "max_scale_seq_len", minimum=1
        )
        keep_recent = _finite_int(
            self.keep_recent_chunks, "keep_recent_chunks", minimum=0
        )
        sink_keep = _finite_int(self.sink_keep_chunks, "sink_keep_chunks", minimum=0)
        assert keep_recent is not None and sink_keep is not None  # non-None inputs
        self.keep_recent_chunks = keep_recent
        self.sink_keep_chunks = sink_keep
        if self.bits is not None:
            # Fail at configuration time, not when the first request packs.
            try:
                importlib.import_module("VAR_Q")
            except ImportError as exc:
                raise ImportError(
                    "--kv-cache-varq requires the VAR_Q package; see the install "
                    "section of docs/docs/sglang-diffusion/quantization.mdx"
                ) from exc
        return self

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
        # Validate the raw values: a lossy int()/bool() here would silently
        # turn 1.5 into 1 or True into 1 before validate() ever sees them.
        for field, key, convert in (
            ("quant_method", "kv_cache_varq_quant_method", str),
            ("compression_ratio", "kv_cache_varq_compression_ratio", _finite_positive),
            (
                "max_scale_seq_len",
                "kv_cache_varq_max_scale_seq_len",
                lambda v: _finite_int(v, "max_scale_seq_len", minimum=1),
            ),
            (
                "pack_to_int32",
                "kv_cache_varq_pack_to_int32",
                lambda v: _flag(v, "pack_to_int32"),
            ),
            (
                "keep_recent_chunks",
                "kv_cache_varq_keep_recent",
                lambda v: _finite_int(v, "keep_recent_chunks", minimum=0),
            ),
            (
                "sink_keep_chunks",
                "kv_cache_varq_sink_keep",
                lambda v: _finite_int(v, "sink_keep_chunks", minimum=0),
            ),
            ("sink", "kv_cache_varq_sink", lambda v: _flag(v, "sink")),
        ):
            if kwargs.get(key) is not None:
                setattr(inst, field, convert(kwargs[key]))
        return inst.validate()
