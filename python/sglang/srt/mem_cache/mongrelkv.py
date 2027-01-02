"""MongrelKV binary page codecs, fail-closed verification, and SGLang pool injection.

Supports Mindfall Approach 2 binary pages with byte-for-byte wire compatibility:
- Sparse global-only / scoped ``.mkkv`` (``MKKV``) v1 and v2 pages (uniform BF16 /
  INT8-G32 / INT4-G32 and mixed per-layer precision such as Bolt E4B
  ``fa_5_11_17_23`` + ``l23q8_restq4``), with FP64->FP32 RoPE position rebasing.
- Qwen4 ``MHSP`` v1 and v2 hybrid-state pages (FP32 / disk-quantized INT8-G32 / BF16
  GDN recurrent state restored once to FP32 on load, plus QSA KV/indexer and PLE).
- Cascade 3 ``CHSP`` v1 and v2 hybrid-state pages (FP32 / disk-quantized INT8-G32 /
  BF16 Mamba-2 SSM state restored once to FP32 on load, plus conv state and attn KV).

Security invariants (fail closed):
- Request-level page loading is disabled unless ``--enable-mongrel-kv-dir`` is set.
- Paths are canonicalized and opened via an ``O_NOFOLLOW`` directory-fd walk inside
  the allowlisted directory; symlinks escaping the root, ``..`` traversal, non-regular
  files, and oversized files are rejected.
- All codecs enforce strict bounds, decompression-bomb ceilings, exact byte
  consumption (no trailing bytes), and non-finite (NaN/Inf) rejection before any
  pool mutation.
- Injected requests run inside a reserved, unforgeable ``RadixCache`` namespace
  (``mongrelkv:``) and skip radix prefix matching/insertion so sparse
  global-only KV slots never contaminate standard text-prefix cache entries.
"""

from __future__ import annotations

import errno
import hashlib
import hmac
import itertools
import json
import logging
import math
import os
import re
import stat
import struct
import threading
import time
import zlib
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Generic, TypeVar

import msgspec
import numpy as np
import torch

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Reserved RadixCache namespace prefix (spec/SECURITY.md §5)
# ---------------------------------------------------------------------------

MONGRELKV_CACHE_NAMESPACE = "mongrelkv:"
STANDARD_SALT_ESCAPE_PREFIX = "standard:"

# ---------------------------------------------------------------------------
# Canonical MKKV v1 / v2 wire constants (matches spec/MKKV-v2.md)
# ---------------------------------------------------------------------------

MONGREL_KV_MAGIC = b"MKKV"
MONGREL_KV_VERSION_V1 = 1
MONGREL_KV_VERSION_V2 = 2
MONGREL_KV_QUANT_MIXED_V2 = 0xFF
MAX_MONGREL_KV_BLOB_BYTES = 1024 * 1024 * 1024
MAX_MONGREL_KV_DECODED_BYTES = 4 * 1024 * 1024 * 1024
HARD_MAX_MONGREL_KV_BLOB_BYTES = 4 * 1024 * 1024 * 1024
HARD_MAX_MONGREL_KV_DECODED_BYTES = 16 * 1024 * 1024 * 1024
MAX_MONGREL_KV_HEAD_DIM = 65535
MAX_MONGREL_KV_LAYERS = 64
MAX_HYBRID_LAYERS = 65536
MAX_PLE_NGRAM = 64
MAX_ROPE_DELTA_POS = (1 << 53) - 1
MAX_HMAC_KEY_FILE_BYTES = 64 * 1024
_FLT_MAX_F64 = 3.4028234663852886e38
_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_CHSP_LAYER_PATTERN_ALLOWED = frozenset(b"MA*E-")
MONGREL_KV_HEADER_FMT = "<4sHBBHHIHH"
MONGREL_KV_HEADER_BYTES = struct.calcsize(MONGREL_KV_HEADER_FMT)  # 20
MONGREL_KV_V1_DESC_FMT = "<HHBBIIII"
MONGREL_KV_V1_DESC_BYTES = struct.calcsize(MONGREL_KV_V1_DESC_FMT)  # 22
MONGREL_KV_V2_DESC_FMT = "<HHBBBBIIII"
MONGREL_KV_V2_DESC_BYTES = struct.calcsize(MONGREL_KV_V2_DESC_FMT)  # 24

BOLT_E4B_KV_HEADS = 2
BOLT_E4B_LOCAL_HEAD_DIM = 256
BOLT_E4B_GLOBAL_HEAD_DIM = 512

GLOBAL_LAYERS = frozenset({5, 11, 17, 23, 29, 35, 41})

SCOPE_LAYERS_MAP: dict[str, tuple[int, ...]] = {
    "full_0_23": tuple(range(24)),
    "top_17_23": (17, 18, 19, 20, 21, 22, 23),
    "donor_22_23": (22, 23),
    "donor_23_only": (23,),
    "fa_5_11_17_23": (5, 11, 17, 23),
    "fa_plus_22": (5, 11, 17, 22, 23),
    "fa_plus_top17": (5, 11, 17, 18, 19, 20, 21, 22, 23),
    "top_11_23": tuple(range(11, 24)),
}

MONGREL_KV_SCOPE_GENERIC_GLOBAL = 8

SCOPE_TO_WIRE_ID: dict[str, int] = {
    "full_0_23": 0,
    "top_17_23": 1,
    "donor_22_23": 2,
    "donor_23_only": 3,
    "fa_5_11_17_23": 4,
    "fa_plus_22": 5,
    "fa_plus_top17": 6,
    "top_11_23": 7,
    "generic_global": MONGREL_KV_SCOPE_GENERIC_GLOBAL,
}
WIRE_ID_TO_SCOPE: dict[int, str] = {v: k for k, v in SCOPE_TO_WIRE_ID.items()}

# v1 header quant_id (0=bf16, 1=int8_g32, 2=int4_g32)
V1_QUANT_TO_WIRE_ID: dict[str, int] = {
    "bf16": 0,
    "int8_g32": 1,
    "int4_g32": 2,
}
WIRE_ID_TO_V1_QUANT: dict[int, str] = {v: k for k, v in V1_QUANT_TO_WIRE_ID.items()}

# v2 per-layer quant_id (1=bf16, 2=int8_g32, 3=int4_g32; 0 fails closed)
V2_QUANT_TO_WIRE_ID: dict[str, int] = {
    "bf16": 1,
    "int8_g32": 2,
    "int4_g32": 3,
}
WIRE_ID_TO_V2_QUANT: dict[int, str] = {v: k for k, v in V2_QUANT_TO_WIRE_ID.items()}

QUANT_GROUP_SIZE: dict[str, int] = {
    "bf16": 0,
    "int8_g32": 32,
    "int4_g32": 32,
}

BOLT_E4B_L23Q8_RESTQ4_QUANTS: dict[int, str] = {
    5: "int4_g32",
    11: "int4_g32",
    17: "int4_g32",
    23: "int8_g32",
}

# ---------------------------------------------------------------------------
# Canonical MHSP / CHSP wire constants (matches mindfall/src/*_state_page.rs)
# ---------------------------------------------------------------------------

CHSP_MAGIC = b"CHSP"
MHSP_MAGIC = b"MHSP"
HYBRID_STATE_PAGE_VERSION_V1 = 1
HYBRID_STATE_PAGE_VERSION_V2 = 2
MAX_HYBRID_PAGE_BYTES = 1024 * 1024 * 1024


def _resolve_mkkv_byte_limit(
    explicit: int | None,
    *,
    param_name: str,
    env_names: tuple[str, ...],
    default_bytes: int,
    hard_max: int,
) -> int:
    if explicit is not None:
        if isinstance(explicit, bool) or not isinstance(explicit, int):
            raise MongrelKvCodecError(f"{param_name} must be a positive integer")
        if explicit <= 0 or explicit > hard_max:
            raise MongrelKvCodecError(
                f"{param_name} ({explicit}) must be in 1..={hard_max}"
            )
        return explicit
    parsed_envs: list[tuple[str, int]] = []
    for var in env_names:
        raw = os.environ.get(var)
        if raw is None:
            continue
        if not raw or not raw.isascii() or not raw.isdigit():
            raise MongrelKvCodecError(
                f"{var} must be a positive base-10 integer byte count"
            )
        val = int(raw)
        if val <= 0 or val > hard_max:
            raise MongrelKvCodecError(f"{var} ({val}) must be in 1..={hard_max}")
        parsed_envs.append((var, val))
    if len(parsed_envs) > 1 and len({v for _, v in parsed_envs}) > 1:
        names = ", ".join(k for k, _ in parsed_envs)
        raise MongrelKvCodecError(
            f"Conflicting environment overrides for {param_name}: {names}"
        )
    if parsed_envs:
        return parsed_envs[0][1]
    return int(default_bytes)


def _blob_limit_override_hint(required_bytes: int) -> str:
    if required_bytes > HARD_MAX_MONGREL_KV_BLOB_BYTES:
        return f"exceeds hard maximum {HARD_MAX_MONGREL_KV_BLOB_BYTES} bytes"
    return (
        f"set MONGRELKV_MAX_BLOB_BYTES to at least {required_bytes} "
        f"or pass max_blob_bytes={required_bytes} to override"
    )


def _decoded_limit_override_hint(required_bytes: int) -> str:
    if required_bytes > HARD_MAX_MONGREL_KV_DECODED_BYTES:
        return f"exceeds hard maximum {HARD_MAX_MONGREL_KV_DECODED_BYTES} bytes"
    return (
        f"set MONGRELKV_MAX_DECODED_BYTES to at least {required_bytes} "
        f"or pass max_decoded_bytes={required_bytes} to override"
    )


def resolve_max_blob_bytes(max_blob_bytes: int | None = None) -> int:
    """Resolve active MKKV blob cap (kwarg > SGLANG_MONGRELKV_MAX_BLOB_BYTES / MONGRELKV_MAX_BLOB_BYTES > default)."""
    return _resolve_mkkv_byte_limit(
        max_blob_bytes,
        param_name="max_blob_bytes",
        env_names=("SGLANG_MONGRELKV_MAX_BLOB_BYTES", "MONGRELKV_MAX_BLOB_BYTES"),
        default_bytes=MAX_MONGREL_KV_BLOB_BYTES,
        hard_max=HARD_MAX_MONGREL_KV_BLOB_BYTES,
    )


def resolve_max_decoded_bytes(max_decoded_bytes: int | None = None) -> int:
    """Resolve active MKKV decoded FP32 cap (kwarg > SGLANG_MONGRELKV_MAX_DECODED_BYTES / MONGRELKV_MAX_DECODED_BYTES > default)."""
    return _resolve_mkkv_byte_limit(
        max_decoded_bytes,
        param_name="max_decoded_bytes",
        env_names=(
            "SGLANG_MONGRELKV_MAX_DECODED_BYTES",
            "MONGRELKV_MAX_DECODED_BYTES",
        ),
        default_bytes=MAX_MONGREL_KV_DECODED_BYTES,
        hard_max=HARD_MAX_MONGREL_KV_DECODED_BYTES,
    )


HYBRID_ENVELOPE_FMT = "<4sHHIIII32s32s32s32s"
HYBRID_ENVELOPE_BYTES = struct.calcsize(HYBRID_ENVELOPE_FMT)  # 152
HYBRID_FINGERPRINT_BYTES = 32
HYBRID_RECURRENT_GROUP_SIZE = 32

HYBRID_FLAG_ENABLE_THINKING = 0x0001
HYBRID_FLAG_RECURRENT_QUANT_MASK = 0x000E
HYBRID_FLAG_RECURRENT_QUANT_INT8_G32 = 0x0002
HYBRID_FLAG_RECURRENT_QUANT_BF16 = 0x0004

MHSP_KV_TYPE_F16 = 0
MHSP_KV_TYPE_Q8_0 = 1
MHSP_FIXED_HEADER_FMT = "<18IBBBB"
MHSP_FIXED_HEADER_BYTES = struct.calcsize(MHSP_FIXED_HEADER_FMT)  # 76
MHSP_LAYER_ROW_FMT = "<HBBIII"
MHSP_LAYER_ROW_BYTES = struct.calcsize(MHSP_LAYER_ROW_FMT)  # 16
MHSP_INDEXER_RING_ENTRIES = 64

MHSP_PRESENCE_KV = 0b0001
MHSP_PRESENCE_INDEXER = 0b0010
MHSP_PRESENCE_GDN = 0b0100
MHSP_PRESENCE_CONV = 0b1000

MHSP_LAYER_TYPE_GDN = 1
MHSP_LAYER_TYPE_QSA = 2
MHSP_LAYER_TYPE_MTP = 3

CHSP_KV_TYPE_F16 = 0
CHSP_KV_TYPE_Q8_0 = 1
CHSP_KV_TYPE_F32_REJECTED = 2
CHSP_FIXED_HEADER_FMT = "<13IBBHH"
CHSP_FIXED_HEADER_BYTES = struct.calcsize(CHSP_FIXED_HEADER_FMT)  # 58

ALLOWED_PAGE_EXTENSIONS = frozenset(
    {".mkkv", ".lat", ".mhsp", ".chsp", ".bin", ".page"}
)
ALLOWED_MANIFEST_EXTENSIONS = frozenset({".json"})
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MAX_PAGES_PER_REQUEST = 16

BASE_FINGERPRINT_FILENAME = "mindfall_base_fingerprint.json"
SUPPORTED_BASE_FINGERPRINT_SCHEMAS = frozenset(
    {"mindfall.base_vo_fingerprint.v1", "mindfall.base_vo_fingerprint.v2"}
)

_CLIENT_PATH_ERRNOS = frozenset(
    {
        errno.ENOENT,
        errno.ENOTDIR,
        errno.EISDIR,
        errno.ENAMETOOLONG,
        errno.ELOOP,
        errno.ENXIO,
    }
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class MongrelKvError(ValueError):
    """Base fail-closed error for MongrelKV parsing, verification, and injection."""


class MongrelKvSecurityError(MongrelKvError):
    """Raised on disabled feature, path traversal, allowlist, CRC, or fingerprint failure."""


class MongrelKvCodecError(MongrelKvError):
    """Raised on corrupt, truncated, oversized, non-finite, or unsupported binary pages."""


class MongrelKvInjectionError(MongrelKvError):
    """Raised on model/pool geometry, layer-scope, or RoPE rebasing mismatch."""


# ---------------------------------------------------------------------------
# Data containers (msgspec.Struct per SGLang conventions)
# ---------------------------------------------------------------------------


class MongrelKvLayer(msgspec.Struct, frozen=True):
    layer_id: int
    head_dim: int
    is_global: bool
    quant: str
    group_size: int
    k_data: bytes | memoryview
    v_data: bytes | memoryview
    k_scales_f16: bytes | memoryview
    v_scales_f16: bytes | memoryview


class MongrelKvPage(msgspec.Struct, frozen=True):
    version: int
    is_mixed_v2: bool
    scope: str
    scope_id: int
    quant: str
    group_size: int
    n_kv_heads: int
    n_tokens: int
    layers: tuple[MongrelKvLayer, ...]
    sha256: str
    crc32: int

    @property
    def has_local_layers(self) -> bool:
        return any(not layer.is_global for layer in self.layers)

    @property
    def layer_ids(self) -> tuple[int, ...]:
        return tuple(layer.layer_id for layer in self.layers)

    @property
    def layer_quants(self) -> dict[int, str]:
        return {layer.layer_id: layer.quant for layer in self.layers}


class HybridEnvelope(msgspec.Struct, frozen=True):
    magic: bytes
    family: str  # "qwen4" or "cascade"
    version: int
    flags: int
    recurrent_quant: str  # "fp32", "int8_g32", or "bf16"
    header_bytes: int
    payload_bytes: int
    n_pos: int
    tmax: int
    model_fingerprint: bytes
    tokenizer_fingerprint: bytes
    adapter_fingerprint: bytes
    prefix_token_sha256: bytes

    def verify_fingerprints(
        self,
        *,
        expected_model: str | bytes | None = None,
        expected_tokenizer: str | bytes | None = None,
        expected_adapter: str | bytes | None = None,
        expected_prefix_token_sha256: str | bytes | None = None,
        strict: bool = False,
    ) -> None:
        zero_fp = b"\x00" * HYBRID_FINGERPRINT_BYTES
        if strict and expected_model is None:
            raise MongrelKvSecurityError(
                "missing serving-contract model fingerprint for hybrid-state page"
            )
        if strict and expected_tokenizer is None:
            raise MongrelKvSecurityError(
                "missing serving-contract tokenizer fingerprint for hybrid-state page"
            )
        if expected_model is not None:
            exp = _normalize_fp32_bytes(expected_model, "model_fingerprint")
            if strict and (
                hmac.compare_digest(exp, zero_fp)
                or hmac.compare_digest(self.model_fingerprint, zero_fp)
            ):
                raise MongrelKvSecurityError(
                    "hybrid-state page model_fingerprint must not be all zeros under strict_fingerprints"
                )
            if not hmac.compare_digest(self.model_fingerprint, exp):
                raise MongrelKvSecurityError(
                    "hybrid-state page model_fingerprint does not match serving contract"
                )
        if expected_tokenizer is not None:
            exp = _normalize_fp32_bytes(expected_tokenizer, "tokenizer_fingerprint")
            if strict and (
                hmac.compare_digest(exp, zero_fp)
                or hmac.compare_digest(self.tokenizer_fingerprint, zero_fp)
            ):
                raise MongrelKvSecurityError(
                    "hybrid-state page tokenizer_fingerprint must not be all zeros under strict_fingerprints"
                )
            if not hmac.compare_digest(self.tokenizer_fingerprint, exp):
                raise MongrelKvSecurityError(
                    "hybrid-state page tokenizer_fingerprint does not match serving contract"
                )
        if expected_adapter is not None:
            exp = _normalize_fp32_bytes(expected_adapter, "adapter_fingerprint")
            if not hmac.compare_digest(self.adapter_fingerprint, exp):
                raise MongrelKvSecurityError(
                    "hybrid-state page adapter_fingerprint does not match loaded adapter"
                )
        if expected_prefix_token_sha256 is not None:
            exp = _normalize_fp32_bytes(
                expected_prefix_token_sha256, "prefix_token_sha256"
            )
            if not hmac.compare_digest(self.prefix_token_sha256, exp):
                raise MongrelKvSecurityError(
                    "hybrid-state page prefix_token_sha256 mismatch"
                )


class Qwen4Header(msgspec.Struct, frozen=True):
    hidden: int
    n_layers: int
    n_qsa: int
    n_gdn: int
    n_kv_heads: int
    head_dim: int
    idx_hd: int
    idx_kpool: int
    ple_index: int
    hc: int
    gdn_nk: int
    gdn_nv: int
    gdn_dk: int
    gdn_dv: int
    gdn_dconv: int
    ple_conv_k: int
    ple_ngram: int
    vocab: int
    kv_type: int  # 0=f16, 1=q8_0
    has_mtp: int
    enable_thinking: int
    reserved: int

    @property
    def gdn_c(self) -> int:
        return 2 * self.gdn_nk * self.gdn_dk + self.gdn_nv * self.gdn_dv

    @property
    def gdn_conv_elements(self) -> int:
        if self.gdn_dconv < 1:
            raise MongrelKvCodecError("MHSP gdn_dconv must be >= 1")
        return _checked_byte_len(
            (self.gdn_dconv - 1, self.gdn_c), "MHSP GDN conv elements"
        )

    @property
    def gdn_state_elements(self) -> int:
        return _checked_byte_len(
            (self.gdn_nv, self.gdn_dk, self.gdn_dv), "MHSP GDN state elements"
        )

    @property
    def ple_conv_elements(self) -> int:
        if self.ple_conv_k < 1:
            raise MongrelKvCodecError("MHSP ple_conv_k must be >= 1")
        return _checked_byte_len(
            (self.ple_conv_k - 1, self.ple_ngram, self.hc, self.hidden),
            "MHSP PLE conv elements",
        )

    @property
    def nextn_elements(self) -> int:
        return _checked_byte_len((self.hc, self.hidden), "MHSP last_h_nextn")

    @property
    def indexer_ring_elements(self) -> int:
        return _checked_byte_len(
            (MHSP_INDEXER_RING_ENTRIES, self.idx_hd), "MHSP indexer ring elements"
        )

    def kv_tensor_bytes(self, n_pos: int) -> int:
        return _checked_byte_len(
            (
                n_pos,
                self.n_kv_heads,
                _hybrid_kv_head_bytes(self.kv_type, self.head_dim, "MHSP"),
            ),
            "MHSP KV tensor bytes",
        )


class Qwen4LayerRow(msgspec.Struct, frozen=True):
    layer_id: int
    layer_type: int
    presence: int
    pool_stride: int
    n_pool: int
    reserved: int


class Qwen4LayerState(msgspec.Struct, frozen=True):
    row: Qwen4LayerRow
    k_bytes: bytes | memoryview | None = None
    v_bytes: bytes | memoryview | None = None
    indexer_ring: Any | None = None  # np.ndarray float32
    indexer_pooled_keys: Any | None = None  # np.ndarray float32
    gdn_conv_state: Any | None = None  # np.ndarray float32
    gdn_state: Any | None = None  # np.ndarray float32
    raw_gdn_conv_bytes: bytes | memoryview | None = None
    raw_gdn_state_bytes: bytes | memoryview | None = None


class Qwen4StatePage(msgspec.Struct, frozen=True):
    envelope: HybridEnvelope
    header: Qwen4Header
    layers: tuple[Qwen4LayerState, ...]
    ple_conv: Any  # np.ndarray float32 | None (when decode_tensors=False)
    tok_hist: Any  # np.ndarray int32
    last_h_nextn: Any  # np.ndarray float32 | None (when decode_tensors=False)
    sha256: str
    crc32: int
    tensors_decoded: bool = True


class CascadeHeader(msgspec.Struct, frozen=True):
    hidden: int
    n_mamba: int
    n_attn: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    rope_dim: int
    ssm_conv_kernel: int
    ssm_inner_size: int
    ssm_n_groups: int
    ssm_state_size: int
    ssm_n_heads: int
    ssm_head_dim: int
    kv_type: int  # 0=f16, 1=q8_0
    last_hidden_valid: int
    position_contract: bytes
    layer_pattern: bytes

    @property
    def conv_dim(self) -> int:
        return self.ssm_inner_size + 2 * self.ssm_n_groups * self.ssm_state_size

    @property
    def conv_elements(self) -> int:
        if self.ssm_conv_kernel < 1:
            raise MongrelKvCodecError("CHSP ssm_conv_kernel must be >= 1")
        return _checked_byte_len(
            (self.ssm_conv_kernel - 1, self.conv_dim), "CHSP conv elements"
        )

    @property
    def ssm_elements(self) -> int:
        return _checked_byte_len(
            (self.ssm_n_heads, self.ssm_head_dim, self.ssm_state_size),
            "CHSP SSM elements",
        )

    def attn_tensor_bytes(self, n_pos: int) -> int:
        return _checked_byte_len(
            (
                n_pos,
                self.n_kv_heads,
                _hybrid_kv_head_bytes(self.kv_type, self.head_dim, "CHSP"),
            ),
            "CHSP attention tensor bytes",
        )

    @property
    def encoded_len(self) -> int:
        if len(self.position_contract) > 0xFFFF or len(self.layer_pattern) > 0xFFFF:
            raise MongrelKvCodecError(
                "CHSP position_contract or layer_pattern exceeds u16 length field"
            )
        return (
            CHSP_FIXED_HEADER_BYTES
            + len(self.position_contract)
            + len(self.layer_pattern)
        )


class CascadeMambaLayer(msgspec.Struct, frozen=True):
    conv_state: Any  # np.ndarray float32 | None (when decode_recurrent_states=False)
    ssm_state: Any  # np.ndarray float32 | None (when decode_recurrent_states=False)
    raw_conv_bytes: bytes | memoryview | None = None
    raw_ssm_bytes: bytes | memoryview | None = None


class CascadeAttnLayer(msgspec.Struct, frozen=True):
    k_bytes: bytes | memoryview
    v_bytes: bytes | memoryview


class CascadeStatePage(msgspec.Struct, frozen=True):
    envelope: HybridEnvelope
    header: CascadeHeader
    mamba_layers: tuple[CascadeMambaLayer, ...]
    attn_layers: tuple[CascadeAttnLayer, ...]
    last_hidden: Any  # np.ndarray float32 | None (when decode_tensors=False)
    sha256: str
    crc32: int
    tensors_decoded: bool = True


class RoPELayerParams(msgspec.Struct, frozen=True):
    rope_dim: int
    rope_base: float
    proportional: bool = True
    is_neox_style: bool = True
    freq_scale: float = 1.0
    freq_factors: tuple[float, ...] | None = None
    has_k_norm_after_rope: bool = False
    ext_factor: float = 0.0
    unsupported_scaling: str | None = None


def _load_hmac_key_file(key_file: str) -> bytes:
    """Read an owner-only (0600) regular HMAC key file with O_NOFOLLOW + size bound."""
    if not isinstance(key_file, str) or not key_file.strip():
        raise MongrelKvSecurityError("--mongrel-kv-hmac-key-file must be non-empty")
    if "\x00" in key_file:
        raise MongrelKvSecurityError("--mongrel-kv-hmac-key-file contains NUL byte")
    o_nofollow = getattr(os, "O_NOFOLLOW", None)
    if o_nofollow is None:
        raise MongrelKvSecurityError(
            "O_NOFOLLOW is unsupported on this platform for HMAC key file loading"
        )
    flags = (
        os.O_RDONLY
        | o_nofollow
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    expanded = os.path.expanduser(key_file)
    try:
        fd = os.open(expanded, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise MongrelKvSecurityError(
                "refusing symlinked --mongrel-kv-hmac-key-file"
            ) from exc
        raise MongrelKvSecurityError(
            f"cannot open --mongrel-kv-hmac-key-file: {exc.strerror}"
        ) from exc
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise MongrelKvSecurityError(
                "--mongrel-kv-hmac-key-file must be a regular file"
            )
        if (st.st_mode & 0o077) != 0:
            raise MongrelKvSecurityError(
                "--mongrel-kv-hmac-key-file must have owner-only permissions (0600, no group/other access)"
            )
        if st.st_size <= 0 or st.st_size > MAX_HMAC_KEY_FILE_BYTES:
            raise MongrelKvSecurityError(
                f"--mongrel-kv-hmac-key-file size {st.st_size} outside [1, {MAX_HMAC_KEY_FILE_BYTES}]"
            )
        with os.fdopen(fd, "rb", closefd=False) as f:
            raw = f.read(MAX_HMAC_KEY_FILE_BYTES + 1)
    finally:
        os.close(fd)
    if len(raw) > MAX_HMAC_KEY_FILE_BYTES:
        raise MongrelKvSecurityError(
            f"--mongrel-kv-hmac-key-file exceeds {MAX_HMAC_KEY_FILE_BYTES} bytes"
        )
    key = raw.rstrip(b"\r\n")
    if not key:
        raise MongrelKvSecurityError("--mongrel-kv-hmac-key-file must not be empty")
    return key


def _load_hmac_key_from_server_args(server_args: Any) -> bytes | None:
    key_file = getattr(server_args, "mongrel_kv_hmac_key_file", None)
    key_env = getattr(server_args, "mongrel_kv_hmac_key_env", None)
    if key_file is not None and key_env is not None:
        raise MongrelKvSecurityError(
            "specify at most one of --mongrel-kv-hmac-key-file or --mongrel-kv-hmac-key-env"
        )
    if key_file is not None:
        return _load_hmac_key_file(key_file)
    if key_env is not None:
        if not isinstance(key_env, str) or not key_env.strip():
            raise MongrelKvSecurityError(
                "--mongrel-kv-hmac-key-env must be a non-empty environment variable name"
            )
        val = os.environ.get(key_env)
        if not isinstance(val, str):
            raise MongrelKvSecurityError(
                f"environment variable {key_env!r} configured via --mongrel-kv-hmac-key-env is unset"
            )
        key = val.rstrip("\r\n").encode("utf-8")
        if not key:
            raise MongrelKvSecurityError(
                f"environment variable {key_env!r} configured via --mongrel-kv-hmac-key-env is empty"
            )
        return key
    return None


def _parse_bool_env(names: Sequence[str], default: bool = False) -> bool:
    for name in names:
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            continue
        low = raw.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    return default


DEFAULT_PATH_META_CACHE_MAX_ENTRIES = 1024
DEFAULT_PATH_META_CACHE_MAX_BYTES = 16 * 1024 * 1024


class _FileStatIdentity(msgspec.Struct, frozen=True):
    """POSIX stat identity (dev, ino, size, mtime_ns, ctime_ns) for TOCTOU-safe metadata reuse."""

    dev: int
    ino: int
    size: int
    mtime_ns: int
    ctime_ns: int


class _BundleStatIdentity(msgspec.Struct, frozen=True):
    """Combined stat identity across page blob and optional manifest / .raw sidecars."""

    page: _FileStatIdentity
    manifest: _FileStatIdentity | None = None
    raw_sidecar: _FileStatIdentity | None = None


def _stat_identity_from_stat_result(st: os.stat_result) -> _FileStatIdentity:
    return _FileStatIdentity(
        dev=int(st.st_dev),
        ino=int(st.st_ino),
        size=int(st.st_size),
        mtime_ns=int(st.st_mtime_ns),
        ctime_ns=int(st.st_ctime_ns),
    )


class MongrelKvPolicy(msgspec.Struct, frozen=True):
    allowed_dir: str
    expected_model_fingerprint: str | None = None
    expected_tokenizer_fingerprint: str | None = None
    expected_adapter_fingerprint: str | None = None
    expected_base_fingerprint: str | None = None
    expected_is_oscar_rv_folded: bool | None = None
    expected_system_prompt_sha256: str | None = None
    strict_fingerprints: bool = False
    hmac_key: bytes | None = None
    require_manifest: bool = False
    require_checksum: bool = False
    max_pages_per_request: int = MAX_PAGES_PER_REQUEST
    immutable_page_cache: bool = False
    strict_disk_reverify: bool = False
    path_meta_cache_max_entries: int = DEFAULT_PATH_META_CACHE_MAX_ENTRIES
    path_meta_cache_max_bytes: int = DEFAULT_PATH_META_CACHE_MAX_BYTES
    immutable_page_cache_max_entries: int = 256
    immutable_page_cache_max_bytes: int = 64 * 1024 * 1024
    scheduler_digest_cache_max_entries: int = 512
    scheduler_digest_cache_max_bytes: int = 64 * 1024 * 1024
    worker_hydrated_cache_max_bytes: int = 2 * 1024 * 1024 * 1024
    worker_hydrated_cache_max_entries: int = 16
    staging_slab_max_bytes: int = 64 * 1024 * 1024
    current_unix_ts: int | None = None

    def policy_digest(self) -> str:
        """Return a deterministic SHA-256 digest of all security policy fields
        (never exposing raw ``hmac_key``)."""
        h = hashlib.sha256()
        h.update(b"mongrelkv:policy_v2:")
        parts = (
            os.path.realpath(self.allowed_dir),
            self.expected_model_fingerprint or "",
            self.expected_tokenizer_fingerprint or "",
            self.expected_adapter_fingerprint or "",
            self.expected_base_fingerprint or "",
            str(self.expected_is_oscar_rv_folded),
            self.expected_system_prompt_sha256 or "",
            str(self.strict_fingerprints),
            hashlib.sha256(self.hmac_key).hexdigest()
            if self.hmac_key is not None
            else "",
            str(self.require_manifest),
            str(self.require_checksum),
            str(self.max_pages_per_request),
            str(self.immutable_page_cache),
            str(self.strict_disk_reverify),
            str(self.current_unix_ts),
        )
        for p in parts:
            h.update(p.encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()

    def __repr__(self) -> str:
        return (
            f"MongrelKvPolicy(allowed_dir={self.allowed_dir!r}, "
            f"expected_base_fingerprint={self.expected_base_fingerprint!r}, "
            f"expected_is_oscar_rv_folded={self.expected_is_oscar_rv_folded!r}, "
            f"strict_fingerprints={self.strict_fingerprints!r}, "
            f"hmac_key={'<redacted>' if self.hmac_key is not None else None}, "
            f"require_manifest={self.require_manifest!r}, "
            f"require_checksum={self.require_checksum!r}, "
            f"immutable_page_cache={self.immutable_page_cache!r}, "
            f"strict_disk_reverify={self.strict_disk_reverify!r})"
        )

    @classmethod
    def from_server_args(cls, server_args: Any) -> MongrelKvPolicy | None:
        raw_dir = server_args.enable_mongrel_kv_dir
        if raw_dir is None:
            return None
        if not isinstance(raw_dir, str) or not raw_dir.strip():
            raise MongrelKvSecurityError(
                "--enable-mongrel-kv-dir must be a non-empty directory path"
            )
        canonical_dir = os.path.realpath(os.path.expanduser(raw_dir))
        if not os.path.isdir(canonical_dir):
            raise MongrelKvSecurityError(
                f"--enable-mongrel-kv-dir does not exist or is not a directory: {raw_dir!r}"
            )
        hmac_key = _load_hmac_key_from_server_args(server_args)
        expected_base_fp = server_args.mongrel_kv_expected_base_fingerprint
        expected_folded = getattr(
            server_args, "mongrel_kv_expected_is_oscar_rv_folded", None
        )
        if expected_folded is not None and not isinstance(expected_folded, bool):
            raise MongrelKvSecurityError(
                "--mongrel-kv-expected-is-oscar-rv-folded must be a boolean"
            )
        if isinstance(server_args.model_path, str):
            model_dir = os.path.realpath(os.path.expanduser(server_args.model_path))
            if os.path.isdir(model_dir):
                model_fp_obj = _try_load_optional_json_in_dir(
                    model_dir, BASE_FINGERPRINT_FILENAME
                )
                if model_fp_obj is not None:
                    local_fp, local_folded = _extract_base_fingerprint_provenance(
                        model_fp_obj,
                        source=BASE_FINGERPRINT_FILENAME,
                        require_schema=True,
                    )
                    if expected_base_fp is not None:
                        exp_norm = _normalize_strict_hex64(
                            expected_base_fp, "mongrel_kv_expected_base_fingerprint"
                        )
                        if not hmac.compare_digest(exp_norm, local_fp):
                            raise MongrelKvSecurityError(
                                "--mongrel-kv-expected-base-fingerprint conflicts with local "
                                f"{BASE_FINGERPRINT_FILENAME}"
                            )
                    else:
                        expected_base_fp = local_fp
                    if local_folded is not None:
                        if (
                            expected_folded is not None
                            and expected_folded is not local_folded
                        ):
                            raise MongrelKvSecurityError(
                                "--mongrel-kv-expected-is-oscar-rv-folded conflicts with local "
                                f"{BASE_FINGERPRINT_FILENAME}"
                            )
                        expected_folded = local_folded
        immutable_cache = getattr(server_args, "mongrel_kv_immutable_page_cache", False)
        if not isinstance(immutable_cache, bool):
            raise MongrelKvSecurityError(
                "--mongrel-kv-immutable-page-cache must be a boolean"
            )
        strict_reverify_arg = getattr(
            server_args, "mongrel_kv_strict_disk_reverify", False
        )
        if not isinstance(strict_reverify_arg, bool):
            raise MongrelKvSecurityError(
                "--mongrel-kv-strict-disk-reverify must be a boolean"
            )
        strict_reverify = strict_reverify_arg or _parse_bool_env(
            (
                "SGLANG_MONGREL_KV_STRICT_DISK_REVERIFY",
                "MONGRELKV_STRICT_DISK_REVERIFY",
            ),
            False,
        )
        hydrated_mb = getattr(server_args, "mongrel_kv_worker_hydrated_cache_mb", 2048)
        if (
            isinstance(hydrated_mb, bool)
            or not isinstance(hydrated_mb, int)
            or hydrated_mb < 0
        ):
            raise MongrelKvSecurityError(
                "--mongrel-kv-worker-hydrated-cache-mb must be a non-negative integer"
            )
        slab_mb = getattr(server_args, "mongrel_kv_staging_slab_mb", 64)
        if isinstance(slab_mb, bool) or not isinstance(slab_mb, int) or slab_mb < 0:
            raise MongrelKvSecurityError(
                "--mongrel-kv-staging-slab-mb must be a non-negative integer"
            )
        return cls(
            allowed_dir=canonical_dir,
            expected_model_fingerprint=server_args.mongrel_kv_expected_model_fingerprint,
            expected_tokenizer_fingerprint=server_args.mongrel_kv_expected_tokenizer_fingerprint,
            expected_adapter_fingerprint=server_args.mongrel_kv_expected_adapter_fingerprint,
            expected_base_fingerprint=expected_base_fp,
            expected_is_oscar_rv_folded=expected_folded,
            expected_system_prompt_sha256=server_args.mongrel_kv_expected_system_prompt_sha256,
            strict_fingerprints=bool(server_args.mongrel_kv_strict_fingerprints),
            hmac_key=hmac_key,
            require_manifest=bool(
                getattr(server_args, "mongrel_kv_require_manifest", False)
            ),
            require_checksum=bool(
                getattr(server_args, "mongrel_kv_require_checksum", False)
            ),
            immutable_page_cache=immutable_cache,
            strict_disk_reverify=strict_reverify,
            worker_hydrated_cache_max_bytes=hydrated_mb * 1024 * 1024,
            staging_slab_max_bytes=slab_mb * 1024 * 1024,
        )


class VerifiedMongrelKvPage(msgspec.Struct, frozen=True):
    page_kind: str  # "mkkv", "mhsp", or "chsp"
    canonical_path: str
    pos_offset: int
    n_tokens: int
    sha256: str
    crc32: int
    scope_id: int | None = None
    system_prompt_sha256: str | None = None
    base_fingerprint: str | None = None
    tenant_id: str | None = None
    rel_path: str = ""
    captured_token_origin: int = 0
    layer_ids: tuple[int, ...] = ()
    has_local_layers: bool = False
    source_token_start: int = 0
    load_token_count: int | None = None

    @property
    def effective_load_tokens(self) -> int:
        if self.load_token_count is None:
            return self.n_tokens - self.source_token_start
        return self.load_token_count


class MongrelKvRequestPlan(msgspec.Struct, frozen=True):
    pages: tuple[VerifiedMongrelKvPage, ...]
    total_injected_tokens: int
    radix_cache_salt: str
    has_hybrid_state: bool
    system_prompt_sha256: str | None = None
    base_fingerprint: str | None = None
    tenant_id: str | None = None
    is_pure_attention_mkkv: bool = False
    inject_start_pos: int = 0

    @property
    def effective_load_tokens(self) -> int:
        return sum(p.effective_load_tokens for p in self.pages)


class MongrelKvPendingInjection(msgspec.Struct, frozen=True):
    req_pool_idx: int
    slot_indices: Any  # torch.Tensor int64 [plan.effective_load_tokens]
    mamba_slot_idx: int | None
    plan: MongrelKvRequestPlan


class MongrelKvInjectResult(msgspec.Struct, frozen=True):
    page_kind: str
    n_tokens: int
    pos_offset: int
    layers_written: tuple[int, ...]
    dequant_ms: float
    inject_ms: float
    mamba_slot_idx: int | None = None


_CacheKeyT = TypeVar("_CacheKeyT")
_CacheValT = TypeVar("_CacheValT")


class _BoundedLruCache(Generic[_CacheKeyT, _CacheValT]):
    """Thread-safe bounded LRU cache with strict entry-count and byte caps."""

    def __init__(self, *, max_entries: int, max_bytes: int) -> None:
        if max_entries < 0 or max_bytes < 0:
            raise ValueError("max_entries and max_bytes must be non-negative")
        self._max_entries = int(max_entries)
        self._max_bytes = int(max_bytes)
        self._lock = threading.Lock()
        self._cur_bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._entries: OrderedDict[_CacheKeyT, tuple[_CacheValT, int]] = OrderedDict()

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._cur_bytes

    @property
    def entry_count(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def max_entries(self) -> int:
        return self._max_entries

    @property
    def max_bytes(self) -> int:
        return self._max_bytes

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    @property
    def evictions(self) -> int:
        with self._lock:
            return self._evictions

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "resident_bytes": self._cur_bytes,
                "max_entries": self._max_entries,
                "max_bytes": self._max_bytes,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
            }

    def get(self, key: _CacheKeyT) -> _CacheValT | None:
        if self._max_entries == 0 or self._max_bytes == 0:
            with self._lock:
                self._misses += 1
            return None
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                self._misses += 1
                return None
            self._hits += 1
            self._entries.move_to_end(key)
            return item[0]

    def put(self, key: _CacheKeyT, value: _CacheValT, nbytes: int) -> bool:
        if (
            self._max_entries == 0
            or self._max_bytes == 0
            or nbytes < 0
            or nbytes > self._max_bytes
        ):
            return False
        with self._lock:
            prev = self._entries.pop(key, None)
            if prev is not None:
                self._cur_bytes -= prev[1]
            while self._entries and (
                len(self._entries) >= self._max_entries
                or self._cur_bytes + nbytes > self._max_bytes
            ):
                _, (_, ev_bytes) = self._entries.popitem(last=False)
                self._cur_bytes -= ev_bytes
                self._evictions += 1
            self._entries[key] = (value, nbytes)
            self._cur_bytes += nbytes
            return True

    def contains(self, key: _CacheKeyT) -> bool:
        if self._max_entries == 0 or self._max_bytes == 0:
            return False
        with self._lock:
            return key in self._entries

    def lookup_hit_only(self, key: _CacheKeyT) -> _CacheValT | None:
        if self._max_entries == 0 or self._max_bytes == 0:
            return None
        with self._lock:
            item = self._entries.get(key)
            if item is None:
                return None
            self._hits += 1
            self._entries.move_to_end(key)
            return item[0]

    def has_matching(self, predicate: Callable[[_CacheKeyT], bool]) -> bool:
        if self._max_entries == 0 or self._max_bytes == 0:
            return False
        with self._lock:
            return any(predicate(k) for k in self._entries.keys())

    def delete(self, key: _CacheKeyT) -> bool:
        with self._lock:
            prev = self._entries.pop(key, None)
            if prev is None:
                return False
            self._cur_bytes -= prev[1]
            return True

    def delete_matching(self, predicate: Callable[[_CacheKeyT], bool]) -> int:
        with self._lock:
            keys = [k for k in self._entries.keys() if predicate(k)]
            for k in keys:
                prev = self._entries.pop(k, None)
                if prev is not None:
                    self._cur_bytes -= prev[1]
            return len(keys)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._cur_bytes = 0


def pack_tok_hist_le32(tok_hist: np.ndarray | Sequence[int]) -> bytes:
    """Pack token history into compact little-endian int32 bytes (exact 4 B/tok, F5)."""
    arr = np.asarray(tok_hist, dtype="<i4").reshape(-1)
    return arr.tobytes()


def match_tok_hist_prefix_le32(
    packed_le32: bytes, prompt_token_ids: Sequence[int]
) -> bool:
    """Overflow-safe prefix equality check against packed little-endian int32 ``tok_hist``."""
    n_pos = len(packed_le32) // 4
    if len(packed_le32) % 4 != 0 or len(prompt_token_ids) < n_pos:
        return False
    if n_pos == 0:
        return True
    try:
        expected = np.frombuffer(packed_le32, dtype="<i4", count=n_pos).astype(
            np.int64, copy=False
        )
        observed = np.asarray(prompt_token_ids[:n_pos], dtype=np.int64)
        return bool(np.array_equal(expected, observed))
    except (OverflowError, TypeError, ValueError):
        return False


class _VerifiedPageSummary(msgspec.Struct, frozen=True):
    """Compact validated scheduler metadata cached after digest + policy checks.

    Stores MHSP ``tok_hist`` as compact little-endian ``int32`` bytes (exact
    4 B/token) for accurate host memory accounting (F5).
    """

    page_kind: str
    n_tokens: int
    scope_id: int | None
    layer_ids: tuple[int, ...]
    has_local_layers: bool
    has_manifest: bool
    manifest_has_checksum: bool
    captured_token_origin: int
    system_prompt_sha256: str | None
    base_fingerprint: str | None
    is_oscar_rv_folded: bool | None
    model_fingerprint: str | None
    tokenizer_fingerprint: str | None
    adapter_fingerprint: str | None
    prefix_token_sha256: str | None
    env_model_fp_hex: str | None
    env_tokenizer_fp_hex: str | None
    env_adapter_fp_hex: str | None
    env_prefix_sha_hex: str | None
    valid_from_ts: int | None
    valid_to_ts: int | None
    mhsp_tok_hist_le32: bytes | None
    estimated_bytes: int


class _ImmutablePathSnapshot(msgspec.Struct, frozen=True):
    """Tenant-scoped immutable file snapshot metadata registered ONLY when
    ``policy.immutable_page_cache=True`` is explicitly enabled."""

    canonical_path: str
    sha256: str
    crc32: int
    manifest_sha256: str
    raw_sha256: str
    summary: _VerifiedPageSummary
    estimated_bytes: int


class _SchedulerPathMetaEntry(msgspec.Struct, frozen=True):
    """Lightweight stat-verified scheduler path metadata (never retains raw page blobs)."""

    bundle_id: _BundleStatIdentity
    canonical_path: str
    sha256: str
    crc32: int
    manifest_sha256: str
    raw_sha256: str
    summary: _VerifiedPageSummary
    estimated_bytes: int


class _WorkerPathMetaEntry(msgspec.Struct, frozen=True):
    """Lightweight stat-verified worker path metadata (never retains raw page blobs)."""

    file_id: _FileStatIdentity
    canonical_path: str
    sha256: str
    crc32: int
    page_kind: str


class MongrelKvSchedulerCache:
    """TOCTOU-safe digest-keyed verification cache, stat-verified path-meta cache, and opt-in immutable path cache."""

    def __init__(
        self,
        *,
        digest_max_entries: int = 512,
        digest_max_bytes: int = 64 * 1024 * 1024,
        path_meta_max_entries: int = DEFAULT_PATH_META_CACHE_MAX_ENTRIES,
        path_meta_max_bytes: int = DEFAULT_PATH_META_CACHE_MAX_BYTES,
        immutable_max_entries: int = 256,
        immutable_max_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        self._digest_cache: _BoundedLruCache[tuple[Any, ...], _VerifiedPageSummary] = (
            _BoundedLruCache(max_entries=digest_max_entries, max_bytes=digest_max_bytes)
        )
        self._path_meta_cache: _BoundedLruCache[
            tuple[Any, ...], _SchedulerPathMetaEntry
        ] = _BoundedLruCache(
            max_entries=path_meta_max_entries, max_bytes=path_meta_max_bytes
        )
        self._immutable_cache: _BoundedLruCache[
            tuple[Any, ...], _ImmutablePathSnapshot
        ] = _BoundedLruCache(
            max_entries=immutable_max_entries, max_bytes=immutable_max_bytes
        )
        self._lock = threading.Lock()
        self._path_meta_generation: int = 0
        self._tenant_path_meta_generations: dict[str, int] = {}
        self._immutable_generation: int = 0
        self.digest_hits: int = 0
        self.digest_misses: int = 0
        self.immutable_hits: int = 0
        self.immutable_misses: int = 0
        self.stat_fast_path_hits: int = 0
        self.stat_fast_path_misses: int = 0
        self.stat_stale_evictions: int = 0

    @property
    def immutable_generation(self) -> int:
        with self._lock:
            return self._immutable_generation

    @property
    def path_meta_generation(self) -> int:
        with self._lock:
            return self._path_meta_generation

    def _path_meta_epoch(self, tenant_id: str) -> tuple[int, int]:
        with self._lock:
            return (
                self._path_meta_generation,
                self._tenant_path_meta_generations.get(tenant_id, 0),
            )

    @property
    def digest_cache_bytes(self) -> int:
        return self._digest_cache.total_bytes

    @property
    def path_meta_entry_count(self) -> int:
        return self._path_meta_cache.entry_count

    @property
    def immutable_cache_bytes(self) -> int:
        return self._immutable_cache.total_bytes

    def get_digest(self, key: tuple[Any, ...]) -> _VerifiedPageSummary | None:
        val = self._digest_cache.get(key)
        if val is not None:
            self.digest_hits += 1
        else:
            self.digest_misses += 1
        return val

    def put_digest(self, key: tuple[Any, ...], summary: _VerifiedPageSummary) -> bool:
        return self._digest_cache.put(key, summary, summary.estimated_bytes)

    def get_path_meta(self, key: tuple[Any, ...]) -> _SchedulerPathMetaEntry | None:
        return self._path_meta_cache.get(key)

    def evict_stale_path_meta(self, key: tuple[Any, ...]) -> None:
        if self._path_meta_cache.delete(key):
            self.stat_stale_evictions += 1

    def put_path_meta(
        self,
        key: tuple[Any, ...],
        entry: _SchedulerPathMetaEntry,
        *,
        tenant_id: str,
        expected_epoch: tuple[int, int] | None = None,
    ) -> bool:
        if (
            expected_epoch is not None
            and self._path_meta_epoch(tenant_id) != expected_epoch
        ):
            return False
        return self._path_meta_cache.put(key, entry, entry.estimated_bytes)

    def get_immutable(self, key: tuple[Any, ...]) -> _ImmutablePathSnapshot | None:
        val = self._immutable_cache.get(key)
        if val is not None:
            self.immutable_hits += 1
        else:
            self.immutable_misses += 1
        return val

    def put_immutable(self, key: tuple[Any, ...], snap: _ImmutablePathSnapshot) -> bool:
        return self._immutable_cache.put(key, snap, snap.estimated_bytes)

    def invalidate_path_meta_cache(self) -> None:
        with self._lock:
            self._path_meta_generation += 1
        self._path_meta_cache.clear()

    def invalidate_immutable_page_cache(self) -> None:
        with self._lock:
            self._immutable_generation += 1
        self._immutable_cache.clear()

    def invalidate_tenant(self, tenant_id: str) -> None:
        with self._lock:
            self._tenant_path_meta_generations[tenant_id] = (
                self._tenant_path_meta_generations.get(tenant_id, 0) + 1
            )
        self._path_meta_cache.delete_matching(
            lambda k: isinstance(k, tuple) and len(k) > 0 and k[0] == tenant_id
        )
        self._immutable_cache.delete_matching(
            lambda k: isinstance(k, tuple) and len(k) > 0 and k[0] == tenant_id
        )

    def invalidate_path(
        self, canonical_path: str, *, tenant_id: str | None = None
    ) -> None:
        with self._lock:
            if tenant_id is None:
                self._path_meta_generation += 1
            else:
                self._tenant_path_meta_generations[tenant_id] = (
                    self._tenant_path_meta_generations.get(tenant_id, 0) + 1
                )
        self._path_meta_cache.delete_matching(
            lambda k: (
                isinstance(k, tuple)
                and len(k) >= 2
                and (tenant_id is None or k[0] == tenant_id)
                and k[1] == canonical_path
            )
        )
        self._immutable_cache.delete_matching(
            lambda k: (
                isinstance(k, tuple)
                and len(k) >= 2
                and (tenant_id is None or k[0] == tenant_id)
                and k[1] == canonical_path
            )
        )

    def clear_all(self) -> None:
        self.invalidate_path_meta_cache()
        self.invalidate_immutable_page_cache()
        self._digest_cache.clear()

    def stats(self) -> dict[str, Any]:
        return {
            "digest_cache": self._digest_cache.stats(),
            "path_meta_cache": self._path_meta_cache.stats(),
            "immutable_cache": self._immutable_cache.stats(),
            "stat_fast_path": {
                "hits": self.stat_fast_path_hits,
                "misses": self.stat_fast_path_misses,
                "stale_evictions": self.stat_stale_evictions,
            },
        }


class _HydratedPageEntry(msgspec.Struct, frozen=True):
    """Immutable verified hydrated source tensors cached on the worker outside
    SGLang's KV pool. Never aliases destination KV blocks or staging slabs."""

    page_kind: str
    n_tokens: int
    layer_ids: tuple[int, ...]
    has_local_layers: bool
    # MKKV / CHSP / MHSP attention KV: tuple of (layer_id, is_swa, k_tensor, v_tensor)
    kv_sources: tuple[tuple[int, bool, Any, Any], ...]
    # CHSP / MHSP recurrent states: tuple of (pool_idx, conv_tensor, temporal_tensor)
    recurrent_sources: tuple[tuple[int, Any, Any], ...] = ()
    # MHSP QSA indexer: tuple of (local_qsa_idx, ring_tensor, pooled_tensor | None)
    qsa_sources: tuple[tuple[int, Any, Any | None], ...] = ()
    # MHSP QSA rope pos: [ring_size, 3] tensor | None
    qsa_ring_rope: Any | None = None
    # MHSP PLE short conv: (sc_idx, tensor) | None
    short_conv_source: tuple[int, Any] | None = None
    # MHSP ngram tail context: tuple[int, ...]
    tok_hist_tail: tuple[int, ...] = ()
    total_bytes: int = 0


class MongrelKvWorkerCache:
    """Bounded tenant-isolated worker GPU hydrated-page cache (outside KV pool)
    with exact backing-storage accounting (F4), stat-verified path-meta fast path,
    and generation invalidation."""

    def __init__(
        self,
        *,
        max_entries: int = 16,
        max_bytes: int = 2 * 1024 * 1024 * 1024,
        path_meta_max_entries: int = DEFAULT_PATH_META_CACHE_MAX_ENTRIES,
        path_meta_max_bytes: int = DEFAULT_PATH_META_CACHE_MAX_BYTES,
    ) -> None:
        self._cache: _BoundedLruCache[tuple[Any, ...], _HydratedPageEntry] = (
            _BoundedLruCache(max_entries=max_entries, max_bytes=max_bytes)
        )
        self._path_meta_cache: _BoundedLruCache[
            tuple[Any, ...], _WorkerPathMetaEntry
        ] = _BoundedLruCache(
            max_entries=path_meta_max_entries, max_bytes=path_meta_max_bytes
        )
        self._lock = threading.Lock()
        self._generation: int = 0
        self._path_meta_generation: int = 0
        self._tenant_path_meta_generations: dict[str, int] = {}
        self.hits: int = 0
        self.misses: int = 0
        self.stat_fast_path_hits: int = 0
        self.stat_fast_path_misses: int = 0
        self.stat_stale_evictions: int = 0

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    def _path_meta_epoch(self, tenant_id: str) -> tuple[int, int]:
        with self._lock:
            return (
                self._path_meta_generation,
                self._tenant_path_meta_generations.get(tenant_id, 0),
            )

    @property
    def total_bytes(self) -> int:
        return self._cache.total_bytes

    @property
    def entry_count(self) -> int:
        return self._cache.entry_count

    @property
    def path_meta_entry_count(self) -> int:
        return self._path_meta_cache.entry_count

    @property
    def evictions(self) -> int:
        return self._cache.evictions

    def stats(self) -> dict[str, int]:
        st = self._cache.stats()
        st["generation"] = self.generation
        st["stat_fast_path_hits"] = self.stat_fast_path_hits
        st["stat_fast_path_misses"] = self.stat_fast_path_misses
        st["stat_stale_evictions"] = self.stat_stale_evictions
        st["path_meta_entries"] = self._path_meta_cache.entry_count
        st["path_meta_max_entries"] = self._path_meta_cache.max_entries
        st["path_meta_evictions"] = self._path_meta_cache.evictions
        return st

    def contains(self, key: tuple[Any, ...]) -> bool:
        return self._cache.contains(key)

    def lookup_hit_only(self, key: tuple[Any, ...]) -> _HydratedPageEntry | None:
        val = self._cache.lookup_hit_only(key)
        if val is not None:
            self.hits += 1
        return val

    def has_resident_page(
        self,
        tenant_id: str,
        sha256: str,
        crc32: int,
        page_kind: str,
        policy_dig: str,
    ) -> bool:
        want_prefix = (
            tenant_id,
            sha256,
            crc32 & 0xFFFFFFFF,
            page_kind,
            policy_dig,
            self.generation,
        )
        return self._cache.has_matching(
            lambda k: isinstance(k, tuple) and len(k) >= 6 and k[:6] == want_prefix
        )

    def get(self, key: tuple[Any, ...]) -> _HydratedPageEntry | None:
        val = self._cache.get(key)
        if val is not None:
            self.hits += 1
        else:
            self.misses += 1
        return val

    def put(self, key: tuple[Any, ...], entry: _HydratedPageEntry) -> bool:
        return self._cache.put(key, entry, entry.total_bytes)

    def get_path_meta(self, key: tuple[Any, ...]) -> _WorkerPathMetaEntry | None:
        return self._path_meta_cache.get(key)

    def evict_stale_path_meta(self, key: tuple[Any, ...]) -> None:
        if self._path_meta_cache.delete(key):
            self.stat_stale_evictions += 1

    def put_path_meta(
        self,
        key: tuple[Any, ...],
        entry: _WorkerPathMetaEntry,
        *,
        tenant_id: str,
        expected_epoch: tuple[int, int] | None = None,
    ) -> bool:
        if (
            expected_epoch is not None
            and self._path_meta_epoch(tenant_id) != expected_epoch
        ):
            return False
        return self._path_meta_cache.put(key, entry, 256)

    def invalidate_path_meta(self) -> None:
        with self._lock:
            self._path_meta_generation += 1
        self._path_meta_cache.clear()

    def invalidate_tenant(self, tenant_id: str) -> None:
        with self._lock:
            self._tenant_path_meta_generations[tenant_id] = (
                self._tenant_path_meta_generations.get(tenant_id, 0) + 1
            )
        self._path_meta_cache.delete_matching(
            lambda k: isinstance(k, tuple) and len(k) > 0 and k[0] == tenant_id
        )
        self._cache.delete_matching(
            lambda k: isinstance(k, tuple) and len(k) > 0 and k[0] == tenant_id
        )

    def invalidate_path(
        self, canonical_path: str, *, tenant_id: str | None = None
    ) -> None:
        with self._lock:
            if tenant_id is None:
                self._path_meta_generation += 1
            else:
                self._tenant_path_meta_generations[tenant_id] = (
                    self._tenant_path_meta_generations.get(tenant_id, 0) + 1
                )
        self._path_meta_cache.delete_matching(
            lambda k: (
                isinstance(k, tuple)
                and len(k) >= 2
                and (tenant_id is None or k[0] == tenant_id)
                and k[1] == canonical_path
            )
        )

    def invalidate(self) -> None:
        with self._lock:
            self._generation += 1
            self._path_meta_generation += 1
        self._cache.clear()
        self._path_meta_cache.clear()


_DEFAULT_SCHEDULER_CACHES_LOCK = threading.Lock()
_DEFAULT_SCHEDULER_CACHES: OrderedDict[str, MongrelKvSchedulerCache] = OrderedDict()
_MAX_DEFAULT_SCHEDULER_CACHES = 32


def _get_default_scheduler_cache(policy: MongrelKvPolicy) -> MongrelKvSchedulerCache:
    key = policy.policy_digest()
    with _DEFAULT_SCHEDULER_CACHES_LOCK:
        cache = _DEFAULT_SCHEDULER_CACHES.get(key)
        if cache is not None:
            _DEFAULT_SCHEDULER_CACHES.move_to_end(key)
            return cache
        cache = MongrelKvSchedulerCache(
            digest_max_entries=policy.scheduler_digest_cache_max_entries,
            digest_max_bytes=policy.scheduler_digest_cache_max_bytes,
            path_meta_max_entries=policy.path_meta_cache_max_entries,
            path_meta_max_bytes=policy.path_meta_cache_max_bytes,
            immutable_max_entries=policy.immutable_page_cache_max_entries,
            immutable_max_bytes=policy.immutable_page_cache_max_bytes,
        )
        while len(_DEFAULT_SCHEDULER_CACHES) >= _MAX_DEFAULT_SCHEDULER_CACHES:
            _DEFAULT_SCHEDULER_CACHES.popitem(last=False)
        _DEFAULT_SCHEDULER_CACHES[key] = cache
        return cache


def invalidate_immutable_page_cache(policy: MongrelKvPolicy | None = None) -> None:
    """Atomically invalidate opt-in immutable path snapshot and path-meta caches."""
    with _DEFAULT_SCHEDULER_CACHES_LOCK:
        if policy is not None:
            cache = _DEFAULT_SCHEDULER_CACHES.get(policy.policy_digest())
            if cache is not None:
                cache.invalidate_immutable_page_cache()
                cache.invalidate_path_meta_cache()
        else:
            for cache in _DEFAULT_SCHEDULER_CACHES.values():
                cache.invalidate_immutable_page_cache()
                cache.invalidate_path_meta_cache()


def invalidate_path_meta_cache(policy: MongrelKvPolicy | None = None) -> None:
    """Atomically invalidate scheduler stat-verified path-metadata caches."""
    with _DEFAULT_SCHEDULER_CACHES_LOCK:
        if policy is not None:
            cache = _DEFAULT_SCHEDULER_CACHES.get(policy.policy_digest())
            if cache is not None:
                cache.invalidate_path_meta_cache()
        else:
            for cache in _DEFAULT_SCHEDULER_CACHES.values():
                cache.invalidate_path_meta_cache()


def slice_mongrel_kv_plan(
    plan: MongrelKvRequestPlan,
    *,
    start_token: int,
) -> MongrelKvRequestPlan:
    """Slice a pure-attention MKKV ``MongrelKvRequestPlan`` to ``[start_token, end)``
    for partial HBM RadixCache overlap while preserving each page's original
    ``pos_offset`` and ``captured_token_origin`` so RoPE ``delta_pos`` is never
    double-shifted (Issue 4)."""
    if isinstance(start_token, bool) or not isinstance(start_token, int):
        raise MongrelKvInjectionError(
            f"start_token must be an int, got {start_token!r}"
        )
    if start_token == 0 and plan.inject_start_pos == 0:
        return plan
    if start_token < 0 or start_token >= plan.total_injected_tokens:
        raise MongrelKvInjectionError(
            f"invalid slice start_token={start_token} for total_injected_tokens={plan.total_injected_tokens}"
        )
    if plan.has_hybrid_state:
        raise MongrelKvInjectionError(
            "partial-overlap slice-injection is unsupported for hybrid recurrent-state pages (MHSP/CHSP)"
        )
    sliced_pages: list[VerifiedMongrelKvPage] = []
    for p in plan.pages:
        if p.page_kind != "mkkv" or p.has_local_layers:
            raise MongrelKvInjectionError(
                f"partial-overlap slice-injection requires pure-attention global MKKV pages, "
                f"got kind={p.page_kind!r}, has_local_layers={p.has_local_layers}"
            )
        p_start = p.pos_offset
        p_end = p.pos_offset + p.n_tokens
        if p_end <= start_token:
            continue
        overlap_start = max(start_token, p_start)
        src_start = overlap_start - p_start
        load_cnt = p_end - overlap_start
        sliced_pages.append(
            VerifiedMongrelKvPage(
                page_kind=p.page_kind,
                canonical_path=p.canonical_path,
                pos_offset=p.pos_offset,
                n_tokens=p.n_tokens,
                sha256=p.sha256,
                crc32=p.crc32,
                scope_id=p.scope_id,
                system_prompt_sha256=p.system_prompt_sha256,
                base_fingerprint=p.base_fingerprint,
                tenant_id=p.tenant_id,
                rel_path=p.rel_path,
                captured_token_origin=p.captured_token_origin,
                layer_ids=p.layer_ids,
                has_local_layers=p.has_local_layers,
                source_token_start=src_start,
                load_token_count=load_cnt,
            )
        )
    if not sliced_pages:
        raise MongrelKvInjectionError(
            f"slice start_token={start_token} produced zero overlapping MKKV pages"
        )
    return MongrelKvRequestPlan(
        pages=tuple(sliced_pages),
        total_injected_tokens=plan.total_injected_tokens,
        radix_cache_salt=plan.radix_cache_salt,
        has_hybrid_state=False,
        system_prompt_sha256=plan.system_prompt_sha256,
        base_fingerprint=plan.base_fingerprint,
        tenant_id=plan.tenant_id,
        is_pure_attention_mkkv=plan.is_pure_attention_mkkv,
        inject_start_pos=start_token,
    )


def is_pure_gqa_mongrel_kv_eligible(
    plan: MongrelKvRequestPlan | None,
    *,
    model_config: Any = None,
    tree_cache: Any = None,
) -> bool:
    """Return True iff ``plan`` is eligible for salted pure-GQA RadixCache
    prefix sharing and partial-overlap slice-injection (fail closed)."""
    if (
        plan is None
        or plan.has_hybrid_state
        or not plan.is_pure_attention_mkkv
        or plan.total_injected_tokens <= 0
        or not plan.pages
    ):
        return False
    if any(p.page_kind != "mkkv" or p.has_local_layers for p in plan.pages):
        return False
    if model_config is not None:
        if getattr(model_config, "is_hybrid_swa", False):
            return False
        if getattr(model_config, "is_hybrid_linear", False) or getattr(
            model_config, "is_hybrid", False
        ):
            return False
        sw = getattr(model_config, "sliding_window_size", None)
        if sw is not None and sw > -1:
            return False
        if getattr(model_config, "is_encoder_decoder", False):
            return False
        if getattr(model_config, "use_mla", False):
            return False
        num_layers = getattr(model_config, "num_hidden_layers", None)
        if isinstance(num_layers, int) and num_layers > 0:
            expected_layers = tuple(range(num_layers))
            for p in plan.pages:
                if tuple(sorted(p.layer_ids)) != expected_layers:
                    return False
    if tree_cache is not None:
        cls_name = type(tree_cache).__name__
        if any(
            tok in cls_name
            for tok in (
                "SWA",
                "Mamba",
                "Hybrid",
                "Disabled",
                "Unified",
                "HiCache",
                "LMCache",
                "FlexKV",
            )
        ):
            return False
        supports_fn = getattr(tree_cache, "supports_prefix_sharing", None)
        if callable(supports_fn) and not supports_fn():
            return False
    return True


# ---------------------------------------------------------------------------
# Numeric & bounds helpers (bit-exact IEEE-754 BF16/FP16 matching Mindfall Rust)
# ---------------------------------------------------------------------------


def is_global_layer(layer_id: int) -> bool:
    return layer_id in GLOBAL_LAYERS


def scope_has_local_layers(scope_id: int) -> bool:
    if scope_id == MONGREL_KV_SCOPE_GENERIC_GLOBAL:
        return False
    scope_name = WIRE_ID_TO_SCOPE.get(scope_id)
    if scope_name is None:
        return True
    return any(lid not in GLOBAL_LAYERS for lid in SCOPE_LAYERS_MAP[scope_name])


def compute_crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def compute_sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def compute_combined_page_checksum(raw_bytes: bytes, latent_blob: bytes | None) -> str:
    h = hashlib.sha256()
    h.update(raw_bytes)
    if latent_blob is not None:
        h.update(b"\x01")
        h.update(latent_blob)
    else:
        h.update(b"\x00")
    return h.hexdigest()


def _checked_byte_len(
    factors: Sequence[int], what: str, *, ceiling: int = MAX_HYBRID_PAGE_BYTES
) -> int:
    total = 1
    for f in factors:
        if f < 0:
            raise MongrelKvCodecError(f"{what} negative factor {f}")
        total *= int(f)
        if total > ceiling:
            raise MongrelKvCodecError(
                f"{what} byte size {total} exceeds the {ceiling} byte ceiling"
            )
    return total


def _normalize_fp32_bytes(value: str | bytes, label: str) -> bytes:
    if isinstance(value, (bytes, bytearray)):
        if len(value) != HYBRID_FINGERPRINT_BYTES:
            raise MongrelKvSecurityError(
                f"{label} raw bytes must be {HYBRID_FINGERPRINT_BYTES} bytes, got {len(value)}"
            )
        return bytes(value)
    if isinstance(value, str):
        cleaned = value.strip().lower()
        cleaned = cleaned.removeprefix("sha256:")
        if len(cleaned) != HYBRID_FINGERPRINT_BYTES * 2:
            raise MongrelKvSecurityError(
                f"{label} hex digest must be 64 hex chars, got length {len(cleaned)}"
            )
        try:
            return bytes.fromhex(cleaned)
        except ValueError as exc:
            raise MongrelKvSecurityError(f"{label} is not valid hex") from exc
    raise MongrelKvSecurityError(f"{label} must be hex str or 32-byte digest")


def _normalize_hex_digest(value: str, label: str) -> str:
    if not isinstance(value, str):
        raise MongrelKvSecurityError(f"{label} must be a string")
    cleaned = value.strip().lower()
    cleaned = cleaned.removeprefix("sha256:")
    if not cleaned:
        raise MongrelKvSecurityError(f"{label} must not be empty")
    return cleaned


def _build_int4_byte_lut_f32() -> np.ndarray:
    """256x2 FP32 lookup table mapping packed int4 byte -> (lo_s4, hi_s4)."""
    b = np.arange(256, dtype=np.int16)
    lo = b & 0x0F
    lo = np.where(lo >= 8, lo - 16, lo)
    hi = (b >> 4) & 0x0F
    hi = np.where(hi >= 8, hi - 16, hi)
    return np.stack((lo, hi), axis=1).astype(np.float32)


_INT4_BYTE_LUT_F32: np.ndarray = _build_int4_byte_lut_f32()
_INT4_BYTE_LUT_F32.setflags(write=False)

_CPU_DEQUANT_CHUNK_TOKENS: int = 256
# Conservative FP16 scale thresholds below which |q * scale| < 65504 (max finite FP16).
_FP16_SAFE_SCALE_INT8: float = 511.0
_FP16_SAFE_SCALE_INT4: float = 8187.0


def _validate_bf16_slice_finite(
    data: bytes | bytearray | memoryview, label: str
) -> None:
    if len(data) % 2 != 0:
        raise MongrelKvCodecError(f"{label} BF16 byte length {len(data)} is odd")
    if not data:
        return
    u16 = np.frombuffer(data, dtype="<u2")
    if bool(np.any((u16 & np.uint16(0x7F80)) == np.uint16(0x7F80))):
        raise MongrelKvCodecError(f"{label} contains non-finite BF16 value (NaN/Inf)")


def _validate_f16_slice_finite(
    data: bytes | bytearray | memoryview, label: str
) -> None:
    if len(data) % 2 != 0:
        raise MongrelKvCodecError(f"{label} FP16 byte length {len(data)} is odd")
    if not data:
        return
    u16 = np.frombuffer(data, dtype="<u2")
    if bool(np.any((u16 & np.uint16(0x7C00)) == np.uint16(0x7C00))):
        raise MongrelKvCodecError(f"{label} contains non-finite FP16 value (NaN/Inf)")


def f32_to_bf16_bytes(arr: np.ndarray, *, label: str = "BF16") -> bytes:
    """IEEE-754 FP32 -> BF16 round-to-nearest-even, failing closed on NaN/Inf/overflow."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    if f32.size == 0:
        return b""
    if not bool(np.all(np.isfinite(f32))):
        raise MongrelKvCodecError(f"{label} contains non-finite FP32 value")
    u32 = f32.view(np.uint32)
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype("<u2")
    if bool(np.any((bf16 & np.uint16(0x7F80)) == np.uint16(0x7F80))):
        raise MongrelKvCodecError(
            f"{label} BF16 conversion overflowed to non-finite value"
        )
    return bf16.tobytes()


def bf16_bytes_to_f32(
    data: bytes | bytearray | memoryview,
    shape: tuple[int, ...],
    *,
    label: str = "BF16",
) -> np.ndarray:
    """IEEE-754 BF16 -> FP32 widening, failing closed on any NaN/Inf."""
    _validate_bf16_slice_finite(data, label)
    u16 = np.frombuffer(data, dtype="<u2")
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(shape)


def _f32_to_f16_u16(arr_f32: np.ndarray) -> np.ndarray:
    """IEEE-754 round-to-nearest-even FP32 -> binary16 uint16 bit representation."""
    with np.errstate(over="ignore", under="ignore"):
        f16 = np.ascontiguousarray(arr_f32, dtype=np.float32).astype("<f2")
    return f16.view("<u2")


def _f16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(u16, dtype="<u2").view("<f2").astype(np.float32)


# ---------------------------------------------------------------------------
# MKKV v1 / v2 Codec (byte-for-byte compatible with mindfall/src/memory_page.rs)
# ---------------------------------------------------------------------------


def _expected_mkkv_layer_lengths(
    quant: str, n_tokens: int, n_kv_heads: int, head_dim: int
) -> tuple[int, int]:
    if (
        n_tokens <= 0
        or n_kv_heads <= 0
        or head_dim <= 0
        or head_dim > MAX_MONGREL_KV_HEAD_DIM
    ):
        raise MongrelKvCodecError(
            f"invalid MKKV geometry n_tokens={n_tokens}, n_kv_heads={n_kv_heads}, head_dim={head_dim}"
        )
    n_el = n_tokens * n_kv_heads * head_dim
    if quant == "bf16":
        return n_el * 2, 0
    if quant == "int8_g32":
        if head_dim % 32 != 0:
            raise MongrelKvCodecError(
                f"MKKV int8_g32 head_dim ({head_dim}) must be a multiple of 32"
            )
        return n_el, (n_el // 32) * 2
    if quant == "int4_g32":
        if head_dim % 32 != 0 or n_el % 2 != 0:
            raise MongrelKvCodecError(
                f"MKKV int4_g32 head_dim ({head_dim}) must be a multiple of 32"
            )
        return n_el // 2, (n_el // 32) * 2
    raise MongrelKvCodecError(f"unsupported MKKV quantization kind: {quant!r}")


def _validate_mkkv_int8_g32_canonical(
    data: bytes | bytearray | memoryview,
    scales_f16: bytes | bytearray | memoryview,
    label: str,
) -> None:
    """Enforce canonical Int8Group32 invariants (spec/MKKV-v2.md §5.2 & spec/SECURITY.md §3.4)."""
    if len(scales_f16) % 2 != 0:
        raise MongrelKvCodecError(f"{label} FP16 scale length {len(scales_f16)} is odd")
    n_groups = len(scales_f16) // 2
    if len(data) != n_groups * 32:
        raise MongrelKvCodecError(
            f"{label} int8_g32 length {len(data)} != {n_groups * 32}"
        )
    if n_groups == 0:
        return
    s_bits = np.frombuffer(scales_f16, dtype="<u2")
    if bool(np.any((s_bits & np.uint16(0x8000)) != 0)):
        raise MongrelKvCodecError(f"{label} int8_g32 contains negative FP16 scale")
    if bool(np.any((s_bits & np.uint16(0x7C00)) == np.uint16(0x7C00))):
        raise MongrelKvCodecError(f"{label} int8_g32 contains non-finite FP16 scale")
    q = np.frombuffer(data, dtype=np.int8).reshape(n_groups, 32)
    if bool(np.any(q == np.int8(-128))):
        raise MongrelKvCodecError(
            f"{label} int8_g32 contains non-canonical quantized value -128"
        )
    if bool(np.any((s_bits == 0)[:, None] & (q != 0))):
        raise MongrelKvCodecError(
            f"{label} int8_g32 has zero scale with non-zero quantized element"
        )


def pack_mkkv_tensor(arr: np.ndarray, quant: str) -> tuple[bytes, bytes]:
    """Pack a contiguous FP32 ``[n_tokens, n_kv_heads, head_dim]`` tensor to MKKV wire bytes."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if not bool(np.all(np.isfinite(f32))):
        raise MongrelKvCodecError("MKKV quantization input contains non-finite value")
    if quant == "bf16":
        return f32_to_bf16_bytes(f32, label="MKKV bf16"), b""
    flat = f32.reshape(-1)
    if flat.size % 32 != 0:
        raise MongrelKvCodecError(
            f"MKKV {quant} element count {flat.size} must be divisible by 32"
        )
    groups = flat.reshape(-1, 32)
    amax = np.max(np.abs(groups), axis=1)
    qmax = np.float32(127.0 if quant == "int8_g32" else 7.0)
    nonzero = amax > 0.0
    raw_scales = np.where(nonzero, amax / qmax, np.float32(1.0)).astype(np.float32)
    scale_bits = _f32_to_f16_u16(raw_scales)
    if bool(np.any((scale_bits & np.uint16(0x7C00)) == np.uint16(0x7C00))):
        raise MongrelKvCodecError(f"MKKV {quant} scale overflowed FP16")
    # Subnormal clamp (spec/MKKV-v2.md §5.2/§5.3): clamp underflowing positive amax to 0x0001 (2^-24).
    eff_scales = _f16_u16_to_f32(scale_bits)
    underflow = nonzero & (eff_scales == 0.0)
    scale_bits = np.where(underflow, np.uint16(0x0001), scale_bits).astype("<u2")
    eff_scales = _f16_u16_to_f32(scale_bits)
    # np.rint implements IEEE-754 round-ties-to-even, matching Rust round_ties_even().
    scaled = np.rint(groups / eff_scales[:, None])
    if quant == "int8_g32":
        q_i8 = np.clip(scaled, -127.0, 127.0).astype(np.int8)
        return q_i8.tobytes(), scale_bits.tobytes()
    if quant == "int4_g32":
        q_i8 = np.clip(scaled, -8.0, 7.0).astype(np.int8).reshape(-1)
        even = q_i8[0::2].astype(np.uint8) & np.uint8(0x0F)
        odd = q_i8[1::2].astype(np.uint8) & np.uint8(0x0F)
        packed = (even | (odd << np.uint8(4))).astype(np.uint8)
        return packed.tobytes(), scale_bits.tobytes()
    raise MongrelKvCodecError(f"unsupported MKKV quantization kind: {quant!r}")


def unpack_mkkv_tensor(
    data: bytes | bytearray | memoryview,
    scales_f16: bytes | bytearray | memoryview,
    quant: str,
    shape: tuple[int, int, int],
    *,
    layer_id: int = 0,
) -> np.ndarray:
    """Dequantize MKKV wire bytes into finite float32 ``(n_tokens, n_kv_heads, head_dim)``."""
    n_tokens, n_kv_heads, head_dim = shape
    exp_data, exp_scales = _expected_mkkv_layer_lengths(
        quant, n_tokens, n_kv_heads, head_dim
    )
    if len(data) != exp_data or len(scales_f16) != exp_scales:
        raise MongrelKvCodecError(
            f"MKKV layer {layer_id} ({quant}) buffer length mismatch: "
            f"got ({len(data)}, {len(scales_f16)}), expected ({exp_data}, {exp_scales})"
        )
    if quant == "bf16":
        return bf16_bytes_to_f32(data, shape, label=f"MKKV layer {layer_id}")
    if quant == "int8_g32":
        _validate_mkkv_int8_g32_canonical(data, scales_f16, f"MKKV layer {layer_id}")
        scales = np.frombuffer(scales_f16, dtype="<f2").astype(np.float32)
        q = np.frombuffer(data, dtype=np.int8).astype(np.float32).reshape(-1, 32)
        out = (q * scales[:, None]).reshape(shape)
    elif quant == "int4_g32":
        _validate_f16_slice_finite(scales_f16, f"MKKV layer {layer_id} scales")
        scales = np.frombuffer(scales_f16, dtype="<f2").astype(np.float32)
        packed = np.frombuffer(data, dtype=np.uint8)
        q = _INT4_BYTE_LUT_F32[packed].reshape(-1, 32)
        out = (q * scales[:, None]).reshape(shape)
    else:
        raise MongrelKvCodecError(f"unsupported MKKV quantization kind: {quant!r}")
    if not bool(np.all(np.isfinite(out))):
        raise MongrelKvCodecError(
            f"MKKV layer {layer_id} ({quant}) dequantized non-finite output"
        )
    return out


def _resolve_generic_global_layer_ids(
    layers_kv: Mapping[int, tuple[np.ndarray, np.ndarray]],
    *,
    label: str,
) -> tuple[int, ...]:
    if not layers_kv:
        raise MongrelKvCodecError(
            f"{label} 'generic_global' requires 1..={MAX_MONGREL_KV_LAYERS} layers, got 0"
        )
    if len(layers_kv) > MAX_MONGREL_KV_LAYERS:
        raise MongrelKvCodecError(
            f"{label} 'generic_global' n_layers ({len(layers_kv)}) exceeds max {MAX_MONGREL_KV_LAYERS}"
        )
    lids: list[int] = []
    for raw_lid in layers_kv.keys():
        if isinstance(raw_lid, bool) or not isinstance(raw_lid, int):
            raise MongrelKvCodecError(
                f"{label} 'generic_global' layer_id must be an integer, got {raw_lid!r}"
            )
        if raw_lid < 0 or raw_lid > 0xFFFF:
            raise MongrelKvCodecError(
                f"{label} 'generic_global' layer_id {raw_lid} out of u16 range [0, 65535]"
            )
        lids.append(raw_lid)
    lids.sort()
    return tuple(lids)


def encode_mongrel_kv_v1(
    *,
    scope: str,
    quant: str,
    n_tokens: int,
    layers_kv: Mapping[int, tuple[np.ndarray, np.ndarray]],
    n_kv_heads: int = BOLT_E4B_KV_HEADS,
    strict_bolt_geometry: bool = False,
    max_blob_bytes: int | None = None,
    max_decoded_bytes: int | None = None,
) -> bytes:
    """Encode uniform-quant ``MKKV`` v1 bytes matching Mindfall Rust byte-for-byte."""
    eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
    eff_max_decoded = resolve_max_decoded_bytes(max_decoded_bytes)
    if scope not in SCOPE_TO_WIRE_ID:
        raise MongrelKvCodecError(f"unknown MKKV scope: {scope!r}")
    is_generic_global = scope == "generic_global"
    if is_generic_global and strict_bolt_geometry:
        raise MongrelKvCodecError(
            "MKKV scope 'generic_global' (scope_id=8) is rejected under strict_bolt_geometry"
        )
    if quant not in V1_QUANT_TO_WIRE_ID:
        raise MongrelKvCodecError(f"unknown MKKV v1 quant: {quant!r}")
    if n_tokens <= 0 or n_kv_heads <= 0:
        raise MongrelKvCodecError(
            f"MKKV n_tokens ({n_tokens}) and n_kv_heads ({n_kv_heads}) must be >= 1"
        )
    if strict_bolt_geometry and n_kv_heads != BOLT_E4B_KV_HEADS:
        raise MongrelKvCodecError(
            f"Bolt E4B requires n_kv_heads={BOLT_E4B_KV_HEADS}, got {n_kv_heads}"
        )
    exp_layers = (
        _resolve_generic_global_layer_ids(layers_kv, label="MKKV v1")
        if is_generic_global
        else SCOPE_LAYERS_MAP[scope]
    )
    gs = QUANT_GROUP_SIZE[quant]
    prepared_v1: list[tuple[int, int, bool, np.ndarray, np.ndarray]] = []
    decoded_f32_bytes = 0
    total_wire_bytes = MONGREL_KV_HEADER_BYTES
    for lid in exp_layers:
        if lid not in layers_kv:
            raise MongrelKvCodecError(
                f"MKKV v1 missing layer {lid} for scope {scope!r}"
            )
        k_arr, v_arr = layers_kv[lid]
        if (
            k_arr.ndim != 3
            or v_arr.ndim != 3
            or tuple(k_arr.shape) != tuple(v_arr.shape)
        ):
            raise MongrelKvCodecError(
                f"MKKV v1 layer {lid} K/V shape mismatch: {k_arr.shape} vs {v_arr.shape}"
            )
        if k_arr.shape[0] != n_tokens or k_arr.shape[1] != n_kv_heads:
            raise MongrelKvCodecError(
                f"MKKV v1 layer {lid} shape {k_arr.shape} mismatches ({n_tokens}, {n_kv_heads}, hd)"
            )
        hd = int(k_arr.shape[2])
        is_glob = True if is_generic_global else is_global_layer(lid)
        if strict_bolt_geometry:
            exp_hd = BOLT_E4B_GLOBAL_HEAD_DIM if is_glob else BOLT_E4B_LOCAL_HEAD_DIM
            if hd != exp_hd:
                raise MongrelKvCodecError(
                    f"MKKV v1 layer {lid} head_dim={hd} != Bolt E4B {exp_hd}"
                )
        exp_dlen, exp_slen = _expected_mkkv_layer_lengths(
            quant, n_tokens, n_kv_heads, hd
        )
        decoded_f32_bytes += n_tokens * n_kv_heads * hd * 2 * 4
        total_wire_bytes += MONGREL_KV_V1_DESC_BYTES + 2 * exp_dlen + 2 * exp_slen
        prepared_v1.append((lid, hd, is_glob, k_arr, v_arr))
    if decoded_f32_bytes > eff_max_decoded:
        raise MongrelKvCodecError(
            f"MKKV v1 expanded FP32 footprint ({decoded_f32_bytes}) exceeds {eff_max_decoded} bytes "
            f"({_decoded_limit_override_hint(decoded_f32_bytes)})"
        )
    if total_wire_bytes > eff_max_blob:
        raise MongrelKvCodecError(
            f"MKKV v1 blob ({total_wire_bytes}) exceeds {eff_max_blob} bytes "
            f"({_blob_limit_override_hint(total_wire_bytes)})"
        )
    out = bytearray()
    out.extend(
        struct.pack(
            MONGREL_KV_HEADER_FMT,
            MONGREL_KV_MAGIC,
            MONGREL_KV_VERSION_V1,
            SCOPE_TO_WIRE_ID[scope],
            V1_QUANT_TO_WIRE_ID[quant],
            gs,
            n_kv_heads,
            n_tokens,
            len(exp_layers),
            0,
        )
    )
    for lid, hd, is_glob, k_arr, v_arr in prepared_v1:
        k_data, k_scales = pack_mkkv_tensor(k_arr, quant)
        v_data, v_scales = pack_mkkv_tensor(v_arr, quant)
        out.extend(
            struct.pack(
                MONGREL_KV_V1_DESC_FMT,
                lid,
                hd,
                1 if is_glob else 0,
                0,
                len(k_data),
                len(v_data),
                len(k_scales),
                len(v_scales),
            )
        )
        out.extend(k_data)
        out.extend(v_data)
        out.extend(k_scales)
        out.extend(v_scales)
    return bytes(out)


def encode_mongrel_kv_v2(
    *,
    scope: str,
    n_tokens: int,
    layers_kv: Mapping[int, tuple[np.ndarray, np.ndarray]],
    layer_quants: Mapping[int, str],
    n_kv_heads: int = BOLT_E4B_KV_HEADS,
    strict_bolt_geometry: bool = False,
    max_blob_bytes: int | None = None,
    max_decoded_bytes: int | None = None,
) -> bytes:
    """Encode mixed per-layer precision ``MKKV`` v2 bytes matching Mindfall Rust byte-for-byte."""
    eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
    eff_max_decoded = resolve_max_decoded_bytes(max_decoded_bytes)
    if scope not in SCOPE_TO_WIRE_ID:
        raise MongrelKvCodecError(f"unknown MKKV v2 scope: {scope!r}")
    is_generic_global = scope == "generic_global"
    if is_generic_global and strict_bolt_geometry:
        raise MongrelKvCodecError(
            "MKKV v2 scope 'generic_global' (scope_id=8) is rejected under strict_bolt_geometry"
        )
    if n_tokens <= 0 or n_kv_heads <= 0:
        raise MongrelKvCodecError(
            f"MKKV v2 n_tokens ({n_tokens}) and n_kv_heads ({n_kv_heads}) must be >= 1"
        )
    if strict_bolt_geometry and n_kv_heads != BOLT_E4B_KV_HEADS:
        raise MongrelKvCodecError(
            f"Bolt E4B requires n_kv_heads={BOLT_E4B_KV_HEADS}, got {n_kv_heads}"
        )
    exp_layers = (
        _resolve_generic_global_layer_ids(layers_kv, label="MKKV v2")
        if is_generic_global
        else SCOPE_LAYERS_MAP[scope]
    )
    extra_layers = set(layer_quants.keys()) - set(exp_layers)
    if extra_layers:
        raise MongrelKvCodecError(
            f"MKKV v2 layer_quants contains layers outside scope {scope!r}: {sorted(extra_layers)}"
        )
    prepared_v2: list[tuple[int, int, str, np.ndarray, np.ndarray]] = []
    decoded_f32_bytes = 0
    total_wire_bytes = MONGREL_KV_HEADER_BYTES
    for lid in exp_layers:
        if lid not in layers_kv or lid not in layer_quants:
            raise MongrelKvCodecError(
                f"MKKV v2 missing layer {lid} tensors or quant spec for scope {scope!r}"
            )
        lq = layer_quants[lid]
        if lq not in V2_QUANT_TO_WIRE_ID:
            raise MongrelKvCodecError(f"MKKV v2 layer {lid} unsupported quant {lq!r}")
        k_arr, v_arr = layers_kv[lid]
        if (
            k_arr.ndim != 3
            or v_arr.ndim != 3
            or tuple(k_arr.shape) != tuple(v_arr.shape)
        ):
            raise MongrelKvCodecError(
                f"MKKV v2 layer {lid} K/V shape mismatch: {k_arr.shape} vs {v_arr.shape}"
            )
        if k_arr.shape[0] != n_tokens or k_arr.shape[1] != n_kv_heads:
            raise MongrelKvCodecError(
                f"MKKV v2 layer {lid} shape {k_arr.shape} mismatches ({n_tokens}, {n_kv_heads}, hd)"
            )
        hd = int(k_arr.shape[2])
        is_glob = True if is_generic_global else is_global_layer(lid)
        if strict_bolt_geometry:
            exp_hd = BOLT_E4B_GLOBAL_HEAD_DIM if is_glob else BOLT_E4B_LOCAL_HEAD_DIM
            if hd != exp_hd:
                raise MongrelKvCodecError(
                    f"MKKV v2 layer {lid} head_dim={hd} != Bolt E4B {exp_hd}"
                )
        exp_dlen, exp_slen = _expected_mkkv_layer_lengths(lq, n_tokens, n_kv_heads, hd)
        decoded_f32_bytes += n_tokens * n_kv_heads * hd * 2 * 4
        total_wire_bytes += MONGREL_KV_V2_DESC_BYTES + 2 * exp_dlen + 2 * exp_slen
        prepared_v2.append((lid, hd, lq, k_arr, v_arr))
    if decoded_f32_bytes > eff_max_decoded:
        raise MongrelKvCodecError(
            f"MKKV v2 expanded FP32 footprint ({decoded_f32_bytes}) exceeds {eff_max_decoded} bytes "
            f"({_decoded_limit_override_hint(decoded_f32_bytes)})"
        )
    if total_wire_bytes > eff_max_blob:
        raise MongrelKvCodecError(
            f"MKKV v2 blob ({total_wire_bytes}) exceeds {eff_max_blob} bytes "
            f"({_blob_limit_override_hint(total_wire_bytes)})"
        )
    out = bytearray()
    out.extend(
        struct.pack(
            MONGREL_KV_HEADER_FMT,
            MONGREL_KV_MAGIC,
            MONGREL_KV_VERSION_V2,
            SCOPE_TO_WIRE_ID[scope],
            MONGREL_KV_QUANT_MIXED_V2,
            0,
            n_kv_heads,
            n_tokens,
            len(exp_layers),
            0,
        )
    )
    for lid, hd, lq, k_arr, v_arr in prepared_v2:
        k_data, k_scales = pack_mkkv_tensor(k_arr, lq)
        v_data, v_scales = pack_mkkv_tensor(v_arr, lq)
        out.extend(
            struct.pack(
                MONGREL_KV_V2_DESC_FMT,
                lid,
                hd,
                V2_QUANT_TO_WIRE_ID[lq],
                QUANT_GROUP_SIZE[lq],
                0,
                0,
                len(k_data),
                len(v_data),
                len(k_scales),
                len(v_scales),
            )
        )
        out.extend(k_data)
        out.extend(v_data)
        out.extend(k_scales)
        out.extend(v_scales)
    return bytes(out)


def parse_mongrel_kv(
    blob: bytes | bytearray | memoryview,
    *,
    strict_bolt_geometry: bool = False,
    validate_numeric: bool = True,
    precomputed_sha256: str | None = None,
    precomputed_crc32: int | None = None,
    max_blob_bytes: int | None = None,
    max_decoded_bytes: int | None = None,
) -> MongrelKvPage:
    """Strictly parse and validate an ``MKKV`` v1 or v2 binary page (fail closed)."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise MongrelKvCodecError("MKKV input must be bytes-like")
    eff_max_blob = resolve_max_blob_bytes(max_blob_bytes)
    eff_max_decoded = resolve_max_decoded_bytes(max_decoded_bytes)
    raw = blob if isinstance(blob, bytes) else bytes(blob)
    mv = memoryview(raw)
    if len(raw) > eff_max_blob:
        raise MongrelKvCodecError(
            f"MKKV blob length {len(raw)} exceeds limit {eff_max_blob} "
            f"({_blob_limit_override_hint(len(raw))})"
        )
    if len(raw) < MONGREL_KV_HEADER_BYTES:
        raise MongrelKvCodecError(
            f"MKKV blob truncated: {len(raw)} < {MONGREL_KV_HEADER_BYTES}-byte header"
        )
    (
        magic,
        version,
        scope_id,
        quant_byte,
        group_size,
        n_kv_heads,
        n_tokens,
        n_layers,
        flags,
    ) = struct.unpack_from(MONGREL_KV_HEADER_FMT, raw, 0)

    if magic != MONGREL_KV_MAGIC:
        raise MongrelKvCodecError(f"MKKV magic mismatch: got {magic!r}")
    if flags != 0:
        raise MongrelKvCodecError(f"MKKV unsupported non-zero flags: 0x{flags:04x}")
    if scope_id not in WIRE_ID_TO_SCOPE:
        raise MongrelKvCodecError(f"MKKV unknown scope_id {scope_id}")
    if n_tokens == 0 or n_kv_heads == 0:
        raise MongrelKvCodecError(
            f"MKKV invalid geometry n_tokens={n_tokens}, n_kv_heads={n_kv_heads}"
        )

    scope = WIRE_ID_TO_SCOPE[scope_id]
    is_generic_global = scope_id == MONGREL_KV_SCOPE_GENERIC_GLOBAL
    if is_generic_global and strict_bolt_geometry:
        raise MongrelKvCodecError(
            "MKKV scope 'generic_global' (scope_id=8) is rejected under strict_bolt_geometry"
        )
    if strict_bolt_geometry and n_kv_heads != BOLT_E4B_KV_HEADS:
        raise MongrelKvCodecError(
            f"MKKV n_kv_heads={n_kv_heads} does not match Bolt E4B ({BOLT_E4B_KV_HEADS})"
        )

    if is_generic_global:
        if n_layers == 0 or n_layers > MAX_MONGREL_KV_LAYERS:
            raise MongrelKvCodecError(
                f"MKKV 'generic_global' n_layers ({n_layers}) must be in [1, {MAX_MONGREL_KV_LAYERS}]"
            )
        expected_layers: tuple[int, ...] | None = None
    else:
        expected_layers = SCOPE_LAYERS_MAP[scope]
        if n_layers != len(expected_layers) or n_layers > MAX_MONGREL_KV_LAYERS:
            raise MongrelKvCodecError(
                f"MKKV n_layers ({n_layers}) != expected {len(expected_layers)} for scope {scope!r}"
            )

    if version == MONGREL_KV_VERSION_V1:
        is_mixed_v2 = False
        if quant_byte not in WIRE_ID_TO_V1_QUANT:
            raise MongrelKvCodecError(f"MKKV v1 unknown quant_id {quant_byte}")
        page_quant = WIRE_ID_TO_V1_QUANT[quant_byte]
        if group_size != QUANT_GROUP_SIZE[page_quant]:
            raise MongrelKvCodecError(
                f"MKKV v1 group_size ({group_size}) != expected {QUANT_GROUP_SIZE[page_quant]}"
            )
    elif version == MONGREL_KV_VERSION_V2:
        is_mixed_v2 = True
        page_quant = "mixed_v2"
        if quant_byte != MONGREL_KV_QUANT_MIXED_V2:
            raise MongrelKvCodecError(
                f"MKKV v2 header quant_id 0x{quant_byte:02x} must be 0x{MONGREL_KV_QUANT_MIXED_V2:02x}"
            )
        if group_size != 0:
            raise MongrelKvCodecError(
                f"MKKV v2 header group_size ({group_size}) must be 0"
            )
    else:
        raise MongrelKvCodecError(
            f"MKKV unsupported version {version} (expected 1 or 2)"
        )

    pos = MONGREL_KV_HEADER_BYTES
    layers: list[MongrelKvLayer] = []
    decoded_f32_bytes = 0
    prev_lid = -1

    for idx in range(n_layers):
        if not is_mixed_v2:
            if pos + MONGREL_KV_V1_DESC_BYTES > len(raw):
                raise MongrelKvCodecError(
                    f"MKKV v1 truncated layer descriptor at index {idx}"
                )
            lid, hd, is_glob_byte, reserved, k_len, v_len, ks_len, vs_len = (
                struct.unpack_from(MONGREL_KV_V1_DESC_FMT, raw, pos)
            )
            pos += MONGREL_KV_V1_DESC_BYTES
            if is_generic_global:
                if idx > 0 and lid <= prev_lid:
                    raise MongrelKvCodecError(
                        f"MKKV v1 'generic_global' layer_ids must be strictly ascending without duplicates: "
                        f"layer[{idx - 1}]={prev_lid}, layer[{idx}]={lid}"
                    )
                prev_lid = lid
                exp_global = True
            else:
                assert expected_layers is not None
                exp_lid = expected_layers[idx]
                if lid != exp_lid:
                    raise MongrelKvCodecError(
                        f"MKKV v1 layer[{idx}] id {lid} != expected {exp_lid}"
                    )
                exp_global = is_global_layer(exp_lid)
            if is_glob_byte > 1 or bool(is_glob_byte) != exp_global:
                raise MongrelKvCodecError(
                    f"MKKV v1 layer {lid} is_global={is_glob_byte} != expected {int(exp_global)}"
                )
            if reserved != 0:
                raise MongrelKvCodecError(
                    f"MKKV v1 layer {lid} non-zero reserved byte 0x{reserved:02x}"
                )
            layer_quant = page_quant
            layer_gs = QUANT_GROUP_SIZE[layer_quant]
        else:
            if pos + MONGREL_KV_V2_DESC_BYTES > len(raw):
                raise MongrelKvCodecError(
                    f"MKKV v2 truncated layer descriptor at index {idx}"
                )
            (
                lid,
                hd,
                l_qid,
                layer_gs,
                res0,
                res1,
                k_len,
                v_len,
                ks_len,
                vs_len,
            ) = struct.unpack_from(MONGREL_KV_V2_DESC_FMT, raw, pos)
            pos += MONGREL_KV_V2_DESC_BYTES
            if is_generic_global:
                if idx > 0 and lid <= prev_lid:
                    raise MongrelKvCodecError(
                        f"MKKV v2 'generic_global' layer_ids must be strictly ascending without duplicates: "
                        f"layer[{idx - 1}]={prev_lid}, layer[{idx}]={lid}"
                    )
                prev_lid = lid
                exp_global = True
            else:
                assert expected_layers is not None
                exp_lid = expected_layers[idx]
                if lid != exp_lid:
                    raise MongrelKvCodecError(
                        f"MKKV v2 layer[{idx}] id {lid} != expected {exp_lid}"
                    )
                exp_global = is_global_layer(exp_lid)
            if l_qid not in WIRE_ID_TO_V2_QUANT:
                raise MongrelKvCodecError(
                    f"MKKV v2 layer {lid} invalid layer_quant_id {l_qid} "
                    "(expected 1=bf16, 2=int8_g32, 3=int4_g32)"
                )
            layer_quant = WIRE_ID_TO_V2_QUANT[l_qid]
            exp_gs = QUANT_GROUP_SIZE[layer_quant]
            if layer_gs != exp_gs:
                raise MongrelKvCodecError(
                    f"MKKV v2 layer {lid} layer_group_size ({layer_gs}) != expected {exp_gs}"
                )
            if res0 != 0 or res1 != 0:
                raise MongrelKvCodecError(
                    f"MKKV v2 layer {lid} non-zero reserved bytes ({res0:#x}, {res1:#x})"
                )

        if hd == 0 or hd > MAX_MONGREL_KV_HEAD_DIM:
            raise MongrelKvCodecError(f"MKKV layer {lid} invalid head_dim={hd}")
        if strict_bolt_geometry:
            exp_hd = BOLT_E4B_GLOBAL_HEAD_DIM if exp_global else BOLT_E4B_LOCAL_HEAD_DIM
            if hd != exp_hd:
                raise MongrelKvCodecError(
                    f"MKKV layer {lid} head_dim={hd} != Bolt E4B {exp_hd}"
                )

        exp_data_len, exp_scales_len = _expected_mkkv_layer_lengths(
            layer_quant, n_tokens, n_kv_heads, hd
        )
        if k_len != exp_data_len or v_len != exp_data_len:
            raise MongrelKvCodecError(
                f"MKKV layer {lid} k/v data lengths ({k_len}/{v_len}) != expected {exp_data_len}"
            )
        if ks_len != exp_scales_len or vs_len != exp_scales_len:
            raise MongrelKvCodecError(
                f"MKKV layer {lid} k/v scale lengths ({ks_len}/{vs_len}) != expected {exp_scales_len}"
            )

        decoded_f32_bytes += n_tokens * n_kv_heads * hd * 2 * 4

        need = k_len + v_len + ks_len + vs_len
        if pos + need > len(raw):
            raise MongrelKvCodecError(
                f"MKKV layer {lid} truncated payload: need {need} bytes at offset {pos}"
            )
        k_data = mv[pos : pos + k_len]
        pos += k_len
        v_data = mv[pos : pos + v_len]
        pos += v_len
        k_scales = mv[pos : pos + ks_len]
        pos += ks_len
        v_scales = mv[pos : pos + vs_len]
        pos += vs_len

        layers.append(
            MongrelKvLayer(
                layer_id=lid,
                head_dim=hd,
                is_global=exp_global,
                quant=layer_quant,
                group_size=layer_gs,
                k_data=k_data,
                v_data=v_data,
                k_scales_f16=k_scales,
                v_scales_f16=v_scales,
            )
        )

    if pos != len(raw):
        raise MongrelKvCodecError(
            f"MKKV trailing bytes after payload: {len(raw) - pos} unexpected byte(s)"
        )
    if decoded_f32_bytes > eff_max_decoded:
        raise MongrelKvCodecError(
            f"MKKV decoded FP32 footprint ({decoded_f32_bytes}) exceeds {eff_max_decoded} bytes "
            f"({_decoded_limit_override_hint(decoded_f32_bytes)})"
        )
    if validate_numeric:
        for lv in layers:
            if lv.quant == "bf16":
                _validate_bf16_slice_finite(
                    lv.k_data, f"MKKV layer {lv.layer_id} k_data"
                )
                _validate_bf16_slice_finite(
                    lv.v_data, f"MKKV layer {lv.layer_id} v_data"
                )
            elif lv.quant == "int8_g32":
                _validate_mkkv_int8_g32_canonical(
                    lv.k_data, lv.k_scales_f16, f"MKKV layer {lv.layer_id} K"
                )
                _validate_mkkv_int8_g32_canonical(
                    lv.v_data, lv.v_scales_f16, f"MKKV layer {lv.layer_id} V"
                )
            else:
                _validate_f16_slice_finite(
                    lv.k_scales_f16, f"MKKV layer {lv.layer_id} k_scales_f16"
                )
                _validate_f16_slice_finite(
                    lv.v_scales_f16, f"MKKV layer {lv.layer_id} v_scales_f16"
                )

    return MongrelKvPage(
        version=version,
        is_mixed_v2=is_mixed_v2,
        scope=scope,
        scope_id=scope_id,
        quant=page_quant,
        group_size=group_size,
        n_kv_heads=n_kv_heads,
        n_tokens=n_tokens,
        layers=tuple(layers),
        sha256=(
            precomputed_sha256
            if precomputed_sha256 is not None
            else compute_sha256_hex(raw)
        ),
        crc32=(
            precomputed_crc32 if precomputed_crc32 is not None else compute_crc32(raw)
        ),
    )


def dequantize_mkkv_layer(
    layer: MongrelKvLayer, n_tokens: int, n_kv_heads: int
) -> tuple[np.ndarray, np.ndarray]:
    """Dequantize one parsed MKKV layer to finite FP32 ``(K, V)`` arrays."""
    shape = (n_tokens, n_kv_heads, layer.head_dim)
    k = unpack_mkkv_tensor(
        layer.k_data, layer.k_scales_f16, layer.quant, shape, layer_id=layer.layer_id
    )
    v = unpack_mkkv_tensor(
        layer.v_data, layer.v_scales_f16, layer.quant, shape, layer_id=layer.layer_id
    )
    return k, v


# ---------------------------------------------------------------------------
# RoPE Position Rebasing (exact FP64 -> FP32)
# ---------------------------------------------------------------------------


def rebase_rope_keys_f32(
    keys: np.ndarray,
    *,
    delta_pos: int,
    params: RoPELayerParams,
) -> np.ndarray:
    """Apply exact FP64 -> FP32 RoPE position shift ``R(pos + delta_pos) R(pos)^-1``.

    Supports:
    - Gemma-4 / Bolt E4B proportional partial RoPE (``proportional=True``): pairs
      ``(j, j + head_dim // 2)`` for ``j in 0..(rope_dim // 2)`` with full
      ``head_dim`` denominator; unrotated coordinates are preserved bit-for-bit.
    - Standard NeoX split-half RoPE (``proportional=False, is_neox_style=True``):
      pairs ``(j, j + rope_dim // 2)`` with ``rope_dim`` denominator.
    - Interleaved NORM RoPE (``is_neox_style=False``): pairs ``(2*j, 2*j + 1)``.
    - Pure NoPE layers (``rope_dim == 0``): exact pass-through.
    """
    arr = np.ascontiguousarray(keys, dtype=np.float32)
    if arr.ndim != 3:
        raise MongrelKvInjectionError(
            f"RoPE rebase expects 3D (n_tokens, n_kv_heads, head_dim), got {arr.shape}"
        )
    if not bool(np.all(np.isfinite(arr))):
        raise MongrelKvInjectionError("RoPE rebase input contains non-finite values")
    if isinstance(delta_pos, bool) or not isinstance(delta_pos, int):
        raise MongrelKvInjectionError(
            f"RoPE delta_pos must be an integer, got {delta_pos!r}"
        )
    if abs(delta_pos) > MAX_ROPE_DELTA_POS:
        raise MongrelKvInjectionError(
            f"RoPE delta_pos {delta_pos} exceeds exact FP64 integer domain +/-{MAX_ROPE_DELTA_POS}"
        )
    head_dim = int(arr.shape[2])
    if head_dim == 0 or head_dim % 2 != 0 or head_dim > MAX_MONGREL_KV_HEAD_DIM:
        raise MongrelKvInjectionError(f"invalid head_dim={head_dim} for RoPE rebase")
    rope_dim = int(params.rope_dim)
    if rope_dim < 0 or rope_dim % 2 != 0 or rope_dim > head_dim:
        raise MongrelKvInjectionError(
            f"invalid rope_dim={rope_dim} for head_dim={head_dim}"
        )
    if not math.isfinite(params.rope_base) or params.rope_base <= 1.0:
        raise MongrelKvInjectionError(
            f"invalid rope_base={params.rope_base} for RoPE rebase"
        )
    if not math.isfinite(params.freq_scale) or params.freq_scale <= 0.0:
        raise MongrelKvInjectionError(
            f"invalid freq_scale={params.freq_scale} for RoPE rebase"
        )
    if not math.isfinite(params.ext_factor):
        raise MongrelKvInjectionError(
            f"invalid ext_factor={params.ext_factor} for RoPE rebase"
        )
    pairs = rope_dim // 2
    factors = np.ones(pairs, dtype=np.float64)
    active = np.ones(pairs, dtype=bool)
    if params.freq_factors is not None:
        if len(params.freq_factors) < pairs:
            raise MongrelKvInjectionError(
                f"freq_factors length {len(params.freq_factors)} < rope_dim/2 ({pairs})"
            )
        ff = np.asarray(params.freq_factors[:pairs], dtype=np.float64)
        if not bool(np.all(np.isfinite(ff))) or bool(np.any(ff <= 0.0)):
            raise MongrelKvInjectionError(
                "RoPE freq_factors contains non-finite or non-positive entry"
            )
        active = ff < 1e20
        factors = np.where(active, ff, 1.0)

    if delta_pos == 0:
        return arr.copy()
    if params.unsupported_scaling is not None:
        raise MongrelKvInjectionError(
            f"non-zero RoPE position offset is unsupported for RoPE scaling class "
            f"{params.unsupported_scaling!r}"
        )
    if params.has_k_norm_after_rope:
        raise MongrelKvInjectionError(
            "non-zero RoPE position offset is unsupported when post-RoPE K-norm is active"
        )
    if params.ext_factor != 0.0:
        raise MongrelKvInjectionError(
            f"non-zero RoPE position offset is unsupported for YaRN ext_factor={params.ext_factor}"
        )
    if rope_dim == 0:
        return arr.copy()

    denom = float(head_dim if params.proportional else rope_dim)
    j_idx = np.arange(pairs, dtype=np.float64)

    exponent = -(2.0 * j_idx) / denom
    theta = (
        (float(delta_pos) * float(params.freq_scale))
        * (float(params.rope_base) ** exponent)
    ) / factors
    cos_t = np.where(active, np.cos(theta), 1.0)
    sin_t = np.where(active, np.sin(theta), 0.0)

    def _narrow_checked_f32(y_f64: np.ndarray) -> np.ndarray:
        if not bool(np.all(np.isfinite(y_f64))) or bool(
            np.any(np.abs(y_f64) > _FLT_MAX_F64)
        ):
            raise MongrelKvInjectionError(
                "RoPE rebase produced non-finite or out-of-range FP32 keys"
            )
        return y_f64.astype(np.float32)

    out = arr.copy()
    if params.is_neox_style:
        stride = head_dim // 2 if params.proportional else pairs
        x0 = out[:, :, :pairs].astype(np.float64)
        x1 = out[:, :, stride : stride + pairs].astype(np.float64)
        y0 = _narrow_checked_f32(x0 * cos_t - x1 * sin_t)
        y1 = _narrow_checked_f32(x0 * sin_t + x1 * cos_t)
        out[:, :, :pairs] = np.where(active, y0, out[:, :, :pairs])
        out[:, :, stride : stride + pairs] = np.where(
            active, y1, out[:, :, stride : stride + pairs]
        )
    else:
        x0 = out[:, :, 0:rope_dim:2].astype(np.float64)
        x1 = out[:, :, 1:rope_dim:2].astype(np.float64)
        y0 = _narrow_checked_f32(x0 * cos_t - x1 * sin_t)
        y1 = _narrow_checked_f32(x0 * sin_t + x1 * cos_t)
        out[:, :, 0:rope_dim:2] = np.where(active, y0, out[:, :, 0:rope_dim:2])
        out[:, :, 1:rope_dim:2] = np.where(active, y1, out[:, :, 1:rope_dim:2])

    if not bool(np.all(np.isfinite(out))):
        raise MongrelKvInjectionError("RoPE rebase produced non-finite keys")
    return out


# ---------------------------------------------------------------------------
# Hybrid Recurrent State Substrate (MHSP v1/v2 & CHSP v1/v2)
# ---------------------------------------------------------------------------


def hybrid_recurrent_encoded_byte_len(n_elements: int, quant: str, what: str) -> int:
    if n_elements < 0:
        raise MongrelKvCodecError(f"{what} negative element count {n_elements}")
    if quant == "fp32":
        return _checked_byte_len((n_elements, 4), what)
    if quant == "bf16":
        return _checked_byte_len((n_elements, 2), what)
    if quant == "int8_g32":
        n_groups = (
            n_elements + HYBRID_RECURRENT_GROUP_SIZE - 1
        ) // HYBRID_RECURRENT_GROUP_SIZE
        total = n_groups * 2 + n_elements
        if total > MAX_HYBRID_PAGE_BYTES:
            raise MongrelKvCodecError(
                f"{what} byte size {total} exceeds the {MAX_HYBRID_PAGE_BYTES} byte ceiling"
            )
        return total
    raise MongrelKvCodecError(f"unsupported hybrid recurrent quant: {quant!r}")


def _hybrid_kv_head_bytes(kv_type: int, head_dim: int, family_tag: str) -> int:
    if kv_type == 0:
        return _checked_byte_len((head_dim, 2), f"{family_tag} F16 head bytes")
    if kv_type == 1:
        if head_dim % 32 != 0:
            raise MongrelKvCodecError(
                f"{family_tag} Q8_0 head_dim ({head_dim}) must be a multiple of 32"
            )
        return _checked_byte_len((head_dim // 32, 34), f"{family_tag} Q8_0 head bytes")
    if kv_type == CHSP_KV_TYPE_F32_REJECTED:
        raise MongrelKvCodecError(
            f"{family_tag} kv_type 2 (F32) is rejected; served hybrid KV is F16 or Q8_0"
        )
    raise MongrelKvCodecError(f"unknown {family_tag} kv_type {kv_type}")


def encode_hybrid_recurrent_state(
    values: np.ndarray, quant: str, what: str = "hybrid recurrent state"
) -> bytes:
    """Encode FP32 recurrent state under ``fp32``, ``bf16``, or ``int8_g32`` (exact Mindfall v1/v2)."""
    f32 = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
    if f32.size > 0 and not bool(np.all(np.isfinite(f32))):
        raise MongrelKvCodecError(f"{what} contains a non-finite FP32 value")
    if quant == "fp32":
        return f32.astype("<f4").tobytes()
    if quant == "bf16":
        return f32_to_bf16_bytes(f32, label=what)
    if quant == "int8_g32":
        n = f32.size
        if n == 0:
            return b""
        n_full = n // HYBRID_RECURRENT_GROUP_SIZE
        rem = n % HYBRID_RECURRENT_GROUP_SIZE
        out = bytearray()
        if n_full > 0:
            blocks = f32[: n_full * HYBRID_RECURRENT_GROUP_SIZE].reshape(
                n_full, HYBRID_RECURRENT_GROUP_SIZE
            )
            amax = np.max(np.abs(blocks), axis=1)
            raw_scale = amax / np.float32(127.0)
            s_bits = _f32_to_f16_u16(raw_scale)
            s_eff = _f16_u16_to_f32(s_bits)
            if bool(np.any(~np.isfinite(s_eff))):
                raise MongrelKvCodecError(f"{what} Int8Group32 scale overflowed FP16")
            # Clamp underflowing non-zero scales to smallest positive FP16 subnormal (0x0001 = 2^-24).
            underflow = (amax > 0.0) & (s_eff == 0.0)
            s_bits = np.where(underflow, np.uint16(0x0001), s_bits)
            s_eff = np.where(underflow, _f16_u16_to_f32(np.uint16(0x0001)), s_eff)
            safe_s = np.where(s_eff > 0.0, s_eff, np.float32(1.0))
            q = np.clip(np.rint(blocks / safe_s[:, None]), -127.0, 127.0).astype(
                np.int8
            )
            zero_block = (amax == 0.0) | (~np.any(q != 0, axis=1))
            s_bits = np.where(zero_block, np.uint16(0), s_bits)
            q = np.where(zero_block[:, None], np.int8(0), q)
            # Pack interleaved [2B LE scale][32B i8] per block via structured array.
            packed = np.empty((n_full, 2 + HYBRID_RECURRENT_GROUP_SIZE), dtype=np.uint8)
            packed[:, :2] = s_bits.astype("<u2").view(np.uint8).reshape(n_full, 2)
            packed[:, 2:] = q.view(np.uint8)
            out.extend(packed.tobytes())
        if rem > 0:
            tail = f32[n_full * HYBRID_RECURRENT_GROUP_SIZE :]
            amax_t = float(np.max(np.abs(tail)))
            if amax_t == 0.0:
                out.extend(b"\x00\x00" + b"\x00" * rem)
            else:
                s_bit = int(
                    _f32_to_f16_u16(np.array([amax_t / 127.0], dtype=np.float32))[0]
                )
                s_val = float(_f16_u16_to_f32(np.array([s_bit], dtype="<u2"))[0])
                if not math.isfinite(s_val):
                    raise MongrelKvCodecError(
                        f"{what} Int8Group32 tail scale overflowed FP16"
                    )
                if s_val == 0.0:
                    s_bit = 0x0001
                    s_val = float(_f16_u16_to_f32(np.array([s_bit], dtype="<u2"))[0])
                q_t = np.clip(np.rint(tail / np.float32(s_val)), -127.0, 127.0).astype(
                    np.int8
                )
                if not bool(np.any(q_t != 0)):
                    out.extend(b"\x00\x00" + b"\x00" * rem)
                else:
                    out.extend(struct.pack("<H", s_bit))
                    out.extend(q_t.tobytes())
        return bytes(out)
    raise MongrelKvCodecError(f"unsupported hybrid recurrent quant: {quant!r}")


def decode_hybrid_recurrent_state(
    data: bytes | bytearray | memoryview,
    n_elements: int,
    quant: str,
    what: str = "hybrid recurrent state",
) -> np.ndarray:
    """Decode ``fp32``, ``bf16``, or ``int8_g32`` recurrent state back to finite FP32."""
    exp_len = hybrid_recurrent_encoded_byte_len(n_elements, quant, what)
    if len(data) != exp_len:
        raise MongrelKvCodecError(
            f"{what} length mismatch: got {len(data)}, expected {exp_len}"
        )
    if n_elements == 0:
        return np.empty((0,), dtype=np.float32)
    if quant == "fp32":
        arr = np.frombuffer(data, dtype="<f4").astype(np.float32, copy=True)
        if not bool(np.all(np.isfinite(arr))):
            raise MongrelKvCodecError(f"{what} contains a non-finite FP32 value")
        return arr
    if quant == "bf16":
        return bf16_bytes_to_f32(data, (n_elements,), label=what)
    if quant == "int8_g32":
        n_full = n_elements // HYBRID_RECURRENT_GROUP_SIZE
        rem = n_elements % HYBRID_RECURRENT_GROUP_SIZE
        out = np.empty(n_elements, dtype=np.float32)
        cursor = 0
        if n_full > 0:
            full_bytes = n_full * (2 + HYBRID_RECURRENT_GROUP_SIZE)
            raw_blocks = np.frombuffer(data, dtype=np.uint8, count=full_bytes).reshape(
                n_full, 2 + HYBRID_RECURRENT_GROUP_SIZE
            )
            s_bits = np.ascontiguousarray(raw_blocks[:, :2]).view("<u2").reshape(n_full)
            q = raw_blocks[:, 2:].view(np.int8)
            if bool(np.any((s_bits & np.uint16(0x8000)) != 0)):
                raise MongrelKvCodecError(
                    f"{what} Int8Group32 contains a negative FP16 scale"
                )
            if bool(np.any((s_bits & np.uint16(0x7C00)) == np.uint16(0x7C00))):
                raise MongrelKvCodecError(
                    f"{what} Int8Group32 contains a non-finite FP16 scale"
                )
            if bool(np.any(q == np.int8(-128))):
                raise MongrelKvCodecError(
                    f"{what} Int8Group32 contains non-canonical quantized value -128"
                )
            if bool(np.any((s_bits == 0)[:, None] & (q != 0))):
                raise MongrelKvCodecError(
                    f"{what} Int8Group32 has zero scale with non-zero quantized element"
                )
            scales = _f16_u16_to_f32(s_bits)
            vals = q.astype(np.float32) * scales[:, None]
            if not bool(np.all(np.isfinite(vals))):
                raise MongrelKvCodecError(
                    f"{what} Int8Group32 decoded a non-finite FP32 value"
                )
            out[: n_full * HYBRID_RECURRENT_GROUP_SIZE] = vals.reshape(-1)
            cursor = full_bytes
        if rem > 0:
            s_bit = struct.unpack_from("<H", data, cursor)[0]
            if (s_bit & 0x8000) != 0:
                raise MongrelKvCodecError(
                    f"{what} Int8Group32 tail contains a negative FP16 scale (0x{s_bit:04x})"
                )
            if (s_bit & 0x7C00) == 0x7C00:
                raise MongrelKvCodecError(
                    f"{what} Int8Group32 tail contains a non-finite FP16 scale (0x{s_bit:04x})"
                )
            q_tail = np.frombuffer(data, dtype=np.int8, count=rem, offset=cursor + 2)
            if bool(np.any(q_tail == np.int8(-128))):
                raise MongrelKvCodecError(
                    f"{what} Int8Group32 tail contains non-canonical quantized value -128"
                )
            if s_bit == 0 and bool(np.any(q_tail != 0)):
                raise MongrelKvCodecError(
                    f"{what} Int8Group32 tail has zero scale with non-zero quantized element"
                )
            scale = float(_f16_u16_to_f32(np.array([s_bit], dtype="<u2"))[0])
            vals_tail = q_tail.astype(np.float32) * np.float32(scale)
            if not bool(np.all(np.isfinite(vals_tail))):
                raise MongrelKvCodecError(
                    f"{what} Int8Group32 tail decoded a non-finite FP32 value"
                )
            out[n_full * HYBRID_RECURRENT_GROUP_SIZE :] = vals_tail
        return out
    raise MongrelKvCodecError(f"unsupported hybrid recurrent quant: {quant!r}")


def _hybrid_quant_to_version_flags(quant: str) -> tuple[int, int]:
    if quant == "fp32":
        return HYBRID_STATE_PAGE_VERSION_V1, 0
    if quant == "int8_g32":
        return HYBRID_STATE_PAGE_VERSION_V2, HYBRID_FLAG_RECURRENT_QUANT_INT8_G32
    if quant == "bf16":
        return HYBRID_STATE_PAGE_VERSION_V2, HYBRID_FLAG_RECURRENT_QUANT_BF16
    raise MongrelKvCodecError(f"unsupported hybrid recurrent quant: {quant!r}")


def _decode_hybrid_envelope(raw: bytes, expected_magic: bytes) -> HybridEnvelope:
    if len(raw) < HYBRID_ENVELOPE_BYTES:
        raise MongrelKvCodecError(
            f"hybrid-state page truncated: {len(raw)} < {HYBRID_ENVELOPE_BYTES} byte envelope"
        )
    if len(raw) > MAX_HYBRID_PAGE_BYTES:
        raise MongrelKvCodecError(
            f"hybrid-state page {len(raw)} bytes exceeds {MAX_HYBRID_PAGE_BYTES} byte ceiling"
        )
    (
        magic,
        version,
        flags,
        header_bytes,
        payload_bytes,
        n_pos,
        tmax,
        model_fp,
        tok_fp,
        adapter_fp,
        prefix_sha,
    ) = struct.unpack_from(HYBRID_ENVELOPE_FMT, raw, 0)

    if magic == MHSP_MAGIC:
        family = "qwen4"
    elif magic == CHSP_MAGIC:
        family = "cascade"
    else:
        raise MongrelKvCodecError(f"unknown hybrid-state page magic {magic!r}")
    if magic != expected_magic:
        raise MongrelKvCodecError(
            f"expected {expected_magic.decode('ascii')} page, got {magic.decode('ascii')} magic"
        )
    if flags & HYBRID_FLAG_ENABLE_THINKING:
        raise MongrelKvCodecError(
            "hybrid-state page flags bit 0 (enable_thinking) must be 0"
        )
    if version == HYBRID_STATE_PAGE_VERSION_V1:
        if flags != 0:
            raise MongrelKvCodecError(
                f"hybrid-state v1 page reserved flag bits must be zero (flags=0x{flags:04x})"
            )
        recurrent_quant = "fp32"
    elif version == HYBRID_STATE_PAGE_VERSION_V2:
        if flags & ~(HYBRID_FLAG_ENABLE_THINKING | HYBRID_FLAG_RECURRENT_QUANT_MASK):
            raise MongrelKvCodecError(
                f"hybrid-state v2 page reserved flag bits must be zero (flags=0x{flags:04x})"
            )
        q_bits = flags & HYBRID_FLAG_RECURRENT_QUANT_MASK
        if q_bits == HYBRID_FLAG_RECURRENT_QUANT_INT8_G32:
            recurrent_quant = "int8_g32"
        elif q_bits == HYBRID_FLAG_RECURRENT_QUANT_BF16:
            recurrent_quant = "bf16"
        else:
            raise MongrelKvCodecError(
                f"hybrid-state v2 page invalid recurrent quant flags 0x{q_bits:04x}"
            )
    else:
        raise MongrelKvCodecError(f"unsupported hybrid-state page version {version}")

    if header_bytes < HYBRID_ENVELOPE_BYTES:
        raise MongrelKvCodecError(
            f"hybrid-state header_bytes {header_bytes} < {HYBRID_ENVELOPE_BYTES}"
        )
    if n_pos == 0 or tmax == 0:
        raise MongrelKvCodecError(
            f"hybrid-state page n_pos ({n_pos}) and tmax ({tmax}) must be >= 1"
        )
    if n_pos > tmax:
        raise MongrelKvCodecError(
            f"hybrid-state page n_pos {n_pos} exceeds tmax {tmax}"
        )
    total = header_bytes + payload_bytes
    if total > MAX_HYBRID_PAGE_BYTES:
        raise MongrelKvCodecError(
            f"hybrid-state page {total} bytes exceeds {MAX_HYBRID_PAGE_BYTES} byte ceiling"
        )
    if total != len(raw):
        raise MongrelKvCodecError(
            f"hybrid-state page size mismatch: declared {total} bytes, got {len(raw)}"
        )

    return HybridEnvelope(
        magic=magic,
        family=family,
        version=version,
        flags=flags,
        recurrent_quant=recurrent_quant,
        header_bytes=header_bytes,
        payload_bytes=payload_bytes,
        n_pos=n_pos,
        tmax=tmax,
        model_fingerprint=model_fp,
        tokenizer_fingerprint=tok_fp,
        adapter_fingerprint=adapter_fp,
        prefix_token_sha256=prefix_sha,
    )


def _validate_hybrid_kv_bytes_finite(
    raw_bytes: bytes | bytearray | memoryview,
    *,
    kv_type: int,
    n_pos: int,
    n_kv_heads: int,
    head_dim: int,
    label: str,
) -> None:
    """Fail closed if hybrid F16 or Q8_0 attention KV bytes contain NaN/Inf values or scales."""
    head_bytes = _hybrid_kv_head_bytes(kv_type, head_dim, label)
    exp_len = n_pos * n_kv_heads * head_bytes
    if len(raw_bytes) != exp_len:
        raise MongrelKvCodecError(
            f"{label} KV byte length {len(raw_bytes)} != expected {exp_len}"
        )
    if kv_type == 0:
        _validate_f16_slice_finite(raw_bytes, label)
        return
    if kv_type == 1:
        n_blocks = n_pos * n_kv_heads * (head_dim // 32)
        if n_blocks == 0:
            return
        blocks = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_blocks, 34)
        # In LE binary16, exponent bits 0x7C00 sit solely in byte 1 (0x7C): zero-copy check.
        if bool(np.any((blocks[:, 1] & np.uint8(0x7C)) == np.uint8(0x7C))):
            raise MongrelKvCodecError(f"{label} Q8_0 contains non-finite FP16 scale")
        return
    raise MongrelKvCodecError(f"{label} unsupported kv_type {kv_type}")


def encode_hybrid_kv_tensor(
    arr: np.ndarray, *, kv_type: int, label: str = "hybrid KV"
) -> bytes:
    """Encode ``[n_pos, n_kv_heads, head_dim]`` finite FP32 KV into F16 (0) or Q8_0 (1).

    Q8_0 uses exact direct FP32 division ``x / s_eff`` (never reciprocal multiply) with
    subnormal clamp ``0x0001`` matching spec/MHSP-v2.md §4.2 and conformance numeric parity.
    """
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    if f32.ndim != 3:
        raise MongrelKvCodecError(
            f"{label} tensor must be 3D (n_pos, n_kv_heads, head_dim), got {f32.shape}"
        )
    if not bool(np.all(np.isfinite(f32))):
        raise MongrelKvCodecError(f"{label} contains non-finite FP32 value")
    head_dim = int(f32.shape[2])
    _hybrid_kv_head_bytes(kv_type, head_dim, label)
    if kv_type == 0:
        with np.errstate(over="ignore", under="ignore"):
            f16 = f32.astype("<f2")
        if bool(np.any((f16.view("<u2") & np.uint16(0x7C00)) == np.uint16(0x7C00))):
            raise MongrelKvCodecError(f"{label} F16 encode overflowed to Inf/NaN")
        return f16.tobytes()
    if kv_type != 1:
        raise MongrelKvCodecError(f"{label} unsupported kv_type {kv_type}")
    blocks = f32.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    nonzero = amax > 0.0
    scales_f32 = np.where(nonzero, amax / np.float32(127.0), np.float32(0.0)).astype(
        np.float32
    )
    scales_u16 = _f32_to_f16_u16(scales_f32)
    if bool(np.any((scales_u16 & np.uint16(0x7C00)) == np.uint16(0x7C00))):
        raise MongrelKvCodecError(f"{label} Q8_0 scale overflowed FP16")
    underflow = nonzero & ((scales_u16 & np.uint16(0x7FFF)) == 0)
    scales_u16 = np.where(underflow, np.uint16(0x0001), scales_u16).astype("<u2")
    scales_eff = _f16_u16_to_f32(scales_u16)[:, None]
    scaled = np.zeros_like(blocks, dtype=np.float32)
    np.divide(blocks, scales_eff, out=scaled, where=scales_eff > 0.0)
    q_i8 = np.clip(np.rint(scaled), -127.0, 127.0).astype(np.int8)
    n_blocks = blocks.shape[0]
    out = np.empty((n_blocks, 34), dtype=np.uint8)
    out[:, :2] = (
        scales_u16.astype("<u2", copy=False).view(np.uint8).reshape(n_blocks, 2)
    )
    out[:, 2:] = q_i8.view(np.uint8)
    return out.tobytes()


def dequantize_hybrid_kv_tensor(
    raw_bytes: bytes | bytearray | memoryview,
    *,
    kv_type: int,
    n_pos: int,
    n_kv_heads: int,
    head_dim: int,
    label: str = "hybrid KV",
) -> np.ndarray:
    """Decode hybrid-page ``F16`` (0) or ``Q8_0`` (1) attention KV into finite FP32 ``(n_pos, n_kv_heads, head_dim)``."""
    head_bytes = _hybrid_kv_head_bytes(kv_type, head_dim, label)
    exp_len = n_pos * n_kv_heads * head_bytes
    if len(raw_bytes) != exp_len:
        raise MongrelKvCodecError(
            f"{label} KV byte length {len(raw_bytes)} != expected {exp_len}"
        )
    shape = (n_pos, n_kv_heads, head_dim)
    if kv_type == 0:
        _validate_f16_slice_finite(raw_bytes, label)
        return np.frombuffer(raw_bytes, dtype="<f2").astype(np.float32).reshape(shape)
    if kv_type == 1:
        n_blocks = n_pos * n_kv_heads * (head_dim // 32)
        blocks = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_blocks, 34)
        if bool(np.any((blocks[:, 1] & np.uint8(0x7C)) == np.uint8(0x7C))):
            raise MongrelKvCodecError(f"{label} Q8_0 contains non-finite FP16 scale")
        scales = (
            np.ascontiguousarray(blocks[:, :2])
            .view("<f2")
            .reshape(n_blocks)
            .astype(np.float32)
        )
        q = blocks[:, 2:].view(np.int8).astype(np.float32)
        out = (q * scales[:, None]).reshape(shape)
        if not bool(np.all(np.isfinite(out))):
            raise MongrelKvCodecError(f"{label} Q8_0 decoded non-finite FP32 value")
        return out
    raise MongrelKvCodecError(f"{label} unsupported kv_type {kv_type}")


# ---------------------------------------------------------------------------
# Qwen4 MHSP v1 / v2 Codec (byte-for-byte compatible with qwen4_state_page.rs)
# ---------------------------------------------------------------------------


def _validate_qwen4_header(h: Qwen4Header) -> None:
    if h.enable_thinking != 0:
        raise MongrelKvCodecError(
            f"MHSP enable_thinking must be 0, got {h.enable_thinking}"
        )
    if h.reserved != 0:
        raise MongrelKvCodecError(
            f"MHSP header reserved byte must be 0, got {h.reserved}"
        )
    if h.has_mtp not in (0, 1):
        raise MongrelKvCodecError(f"MHSP has_mtp must be 0 or 1, got {h.has_mtp}")
    if h.hidden == 0 or h.head_dim == 0 or h.n_kv_heads == 0 or h.vocab == 0:
        raise MongrelKvCodecError(
            "MHSP hidden, head_dim, n_kv_heads, and vocab must be >= 1"
        )
    if h.n_layers != h.n_qsa + h.n_gdn:
        raise MongrelKvCodecError(
            f"MHSP n_layers ({h.n_layers}) != n_qsa ({h.n_qsa}) + n_gdn ({h.n_gdn})"
        )
    max_layers = MAX_HYBRID_LAYERS - h.has_mtp
    if h.n_layers > max_layers:
        raise MongrelKvCodecError(
            f"MHSP n_layers ({h.n_layers}) exceeds maximum {max_layers}"
        )
    if h.n_layers > 0 and h.ple_index >= h.n_layers:
        raise MongrelKvCodecError(
            f"MHSP ple_index ({h.ple_index}) must be < n_layers ({h.n_layers})"
        )
    if h.ple_ngram > MAX_PLE_NGRAM:
        raise MongrelKvCodecError(
            f"MHSP ple_ngram ({h.ple_ngram}) exceeds maximum {MAX_PLE_NGRAM}"
        )
    _hybrid_kv_head_bytes(h.kv_type, h.head_dim, "MHSP")
    _ = h.gdn_conv_elements
    _ = h.gdn_state_elements
    _ = h.ple_conv_elements
    _ = h.nextn_elements


def _validate_qwen4_row(
    row: Qwen4LayerRow, n_pos: int, header: Qwen4Header | None = None
) -> None:
    if row.layer_type not in (
        MHSP_LAYER_TYPE_GDN,
        MHSP_LAYER_TYPE_QSA,
        MHSP_LAYER_TYPE_MTP,
    ):
        raise MongrelKvCodecError(
            f"MHSP layer {row.layer_id} unknown layer_type {row.layer_type}"
        )
    if row.reserved != 0:
        raise MongrelKvCodecError(f"MHSP layer {row.layer_id} reserved field must be 0")
    if row.presence & ~0b1111:
        raise MongrelKvCodecError(
            f"MHSP layer {row.layer_id} unknown presence bits 0x{row.presence:02x}"
        )
    if row.layer_type == MHSP_LAYER_TYPE_GDN:
        if row.presence & ~(MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN):
            raise MongrelKvCodecError(
                f"MHSP GDN layer {row.layer_id} has disallowed presence bits 0x{row.presence:02x}"
            )
    elif row.layer_type == MHSP_LAYER_TYPE_QSA:
        if row.presence & ~(MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER):
            raise MongrelKvCodecError(
                f"MHSP QSA layer {row.layer_id} has disallowed presence bits 0x{row.presence:02x}"
            )
    elif row.layer_type == MHSP_LAYER_TYPE_MTP:
        if row.presence & ~MHSP_PRESENCE_KV:
            raise MongrelKvCodecError(
                f"MHSP MTP layer {row.layer_id} has disallowed presence bits 0x{row.presence:02x} "
                "(MTP may only carry KV)"
            )
    if row.pool_stride == 0:
        raise MongrelKvCodecError(f"MHSP layer {row.layer_id} pool_stride must be >= 1")
    if row.presence & MHSP_PRESENCE_INDEXER:
        if header is not None and header.idx_hd == 0:
            raise MongrelKvCodecError(
                f"MHSP layer {row.layer_id} sets PRESENCE_INDEXER but header.idx_hd == 0"
            )
        if row.pool_stride > MHSP_INDEXER_RING_ENTRIES:
            raise MongrelKvCodecError(
                f"MHSP layer {row.layer_id} indexer pool_stride {row.pool_stride} > {MHSP_INDEXER_RING_ENTRIES}"
            )
        if header is not None and row.pool_stride != header.idx_kpool:
            raise MongrelKvCodecError(
                f"MHSP layer {row.layer_id} pool_stride ({row.pool_stride}) != header.idx_kpool ({header.idx_kpool})"
            )
    expected_pool = n_pos // row.pool_stride
    if row.n_pool != expected_pool:
        raise MongrelKvCodecError(
            f"MHSP layer {row.layer_id} n_pool {row.n_pool} != n_pos / pool_stride ({expected_pool})"
        )


def _validate_qwen4_table_consistency(
    header: Qwen4Header, rows: Sequence[Qwen4LayerRow]
) -> None:
    qsa_rows = 0
    gdn_rows = 0
    mtp_rows = 0
    seen_ids = set()
    for row in rows:
        if row.layer_type in (MHSP_LAYER_TYPE_QSA, MHSP_LAYER_TYPE_GDN):
            if row.layer_type == MHSP_LAYER_TYPE_QSA:
                qsa_rows += 1
            else:
                gdn_rows += 1
            if row.layer_id >= header.n_layers:
                raise MongrelKvCodecError(
                    f"MHSP layer {row.layer_id} must have layer_id < n_layers {header.n_layers}"
                )
            if row.layer_id in seen_ids:
                raise MongrelKvCodecError(
                    f"MHSP layer_id {row.layer_id} appears more than once"
                )
            seen_ids.add(row.layer_id)
        elif row.layer_type == MHSP_LAYER_TYPE_MTP:
            mtp_rows += 1
            if row.layer_id != header.n_layers:
                raise MongrelKvCodecError(
                    f"MHSP MTP row layer_id {row.layer_id} must equal n_layers {header.n_layers}"
                )
    if qsa_rows != header.n_qsa:
        raise MongrelKvCodecError(
            f"MHSP per-layer table has {qsa_rows} QSA rows, expected {header.n_qsa}"
        )
    if gdn_rows != header.n_gdn:
        raise MongrelKvCodecError(
            f"MHSP per-layer table has {gdn_rows} GDN rows, expected {header.n_gdn}"
        )
    if mtp_rows != header.has_mtp:
        raise MongrelKvCodecError(
            f"MHSP per-layer table has {mtp_rows} MTP rows, expected {header.has_mtp}"
        )


def decode_mhsp_page(
    blob: bytes | bytearray | memoryview,
    *,
    validate_numeric: bool = True,
    decode_tensors: bool = True,
    decode_recurrent_states: bool = True,
    precomputed_sha256: str | None = None,
    precomputed_crc32: int | None = None,
) -> Qwen4StatePage:
    """Decode and strictly validate an ``MHSP`` v1 or v2 page.

    - ``decode_tensors=False`` (scheduler metadata admission): validates
      envelope, header, layer table, exact payload framing, 256 MiB expanded
      ceiling, and ``tok_hist`` / ``prefix_token_sha256`` with zero CPU
      dequantization of KV/indexer/GDN/PLE arrays.
    - ``decode_tensors=True, decode_recurrent_states=False`` (worker GPU fast
      path): retains raw ``raw_gdn_conv_bytes`` / ``raw_gdn_state_bytes`` so
      all 30 GDN layers can be batch-transferred and dequantized on GPU without
      CPU FP32 expansion.
    """
    raw = blob if isinstance(blob, bytes) else bytes(blob)
    env = _decode_hybrid_envelope(raw, MHSP_MAGIC)
    mv = memoryview(raw)
    fam_hdr = mv[HYBRID_ENVELOPE_BYTES : env.header_bytes]
    payload = mv[env.header_bytes :]
    if len(fam_hdr) != MHSP_FIXED_HEADER_BYTES:
        raise MongrelKvCodecError(
            f"MHSP family header must be {MHSP_FIXED_HEADER_BYTES} bytes, got {len(fam_hdr)}"
        )
    vals = struct.unpack_from(MHSP_FIXED_HEADER_FMT, fam_hdr, 0)
    header = Qwen4Header(
        hidden=vals[0],
        n_layers=vals[1],
        n_qsa=vals[2],
        n_gdn=vals[3],
        n_kv_heads=vals[4],
        head_dim=vals[5],
        idx_hd=vals[6],
        idx_kpool=vals[7],
        ple_index=vals[8],
        hc=vals[9],
        gdn_nk=vals[10],
        gdn_nv=vals[11],
        gdn_dk=vals[12],
        gdn_dv=vals[13],
        gdn_dconv=vals[14],
        ple_conv_k=vals[15],
        ple_ngram=vals[16],
        vocab=vals[17],
        kv_type=vals[18],
        has_mtp=vals[19],
        enable_thinking=vals[20],
        reserved=vals[21],
    )
    _validate_qwen4_header(header)

    n_pos = env.n_pos
    ring_el = header.indexer_ring_elements
    conv_el = header.gdn_conv_elements
    state_el = header.gdn_state_elements

    expected_rows = header.n_layers + header.has_mtp
    max_rows = len(payload) // MHSP_LAYER_ROW_BYTES
    if expected_rows > max_rows:
        raise MongrelKvCodecError(
            f"MHSP per-layer table declares {expected_rows} rows, only {max_rows} fit"
        )
    pos = 0
    rows: list[Qwen4LayerRow] = []
    for _ in range(expected_rows):
        lid, ltype, presence, stride, npool, res = struct.unpack_from(
            MHSP_LAYER_ROW_FMT, payload, pos
        )
        pos += MHSP_LAYER_ROW_BYTES
        row = Qwen4LayerRow(lid, ltype, presence, stride, npool, res)
        _validate_qwen4_row(row, n_pos, header)
        rows.append(row)
    _validate_qwen4_table_consistency(header, rows)

    kv_bytes = (
        header.kv_tensor_bytes(n_pos)
        if any(row.presence & MHSP_PRESENCE_KV for row in rows)
        else 0
    )
    kv_f32_pair_bytes = (
        _checked_byte_len(
            (2, n_pos, header.n_kv_heads, header.head_dim, 4),
            "MHSP materialized FP32 KV pair bytes",
        )
        if any(row.presence & MHSP_PRESENCE_KV for row in rows)
        else 0
    )

    ple_bytes = _checked_byte_len((header.ple_conv_elements, 4), "MHSP PLE conv bytes")
    tok_hist_bytes = _checked_byte_len((n_pos, 4), "MHSP tok_hist bytes")
    nextn_bytes = _checked_byte_len(
        (header.nextn_elements, 4), "MHSP last_h_nextn bytes"
    )

    expected_body = 0
    expanded_body = 0
    materialized_body = 0
    for row in rows:
        if row.presence & MHSP_PRESENCE_KV:
            pair_b = _checked_byte_len((2, kv_bytes), "MHSP KV pair bytes")
            expected_body += pair_b
            expanded_body += pair_b
            materialized_body += kv_f32_pair_bytes
        if row.presence & MHSP_PRESENCE_INDEXER:
            ring_b = _checked_byte_len((ring_el, 4), "MHSP indexer ring bytes")
            pooled_b = _checked_byte_len(
                (row.n_pool, header.idx_hd, 4), "MHSP pooled indexer bytes"
            )
            expected_body += ring_b + pooled_b
            expanded_body += ring_b + pooled_b
            materialized_body += ring_b + pooled_b
        if row.presence & MHSP_PRESENCE_CONV:
            conv_b = _checked_byte_len((conv_el, 4), "MHSP GDN conv bytes")
            expected_body += conv_b
            expanded_body += conv_b
            materialized_body += conv_b
        if row.presence & MHSP_PRESENCE_GDN:
            wire_s = hybrid_recurrent_encoded_byte_len(
                state_el, env.recurrent_quant, "MHSP GDN state bytes"
            )
            fp32_s = _checked_byte_len(
                (state_el, 4), "MHSP expanded FP32 GDN state bytes"
            )
            expected_body += wire_s
            expanded_body += fp32_s
            materialized_body += fp32_s

    expected_body += ple_bytes + tok_hist_bytes + nextn_bytes
    remaining = len(payload) - pos
    if expected_body != remaining:
        raise MongrelKvCodecError(
            f"MHSP payload body length {remaining} != expected {expected_body} (including tok_hist)"
        )
    expanded_total = (
        env.header_bytes
        + expected_rows * MHSP_LAYER_ROW_BYTES
        + expanded_body
        + ple_bytes
        + tok_hist_bytes
        + nextn_bytes
    )
    materialized_total = (
        env.header_bytes
        + expected_rows * MHSP_LAYER_ROW_BYTES
        + materialized_body
        + ple_bytes
        + tok_hist_bytes
        + nextn_bytes
    )
    if (
        expanded_total > MAX_HYBRID_PAGE_BYTES
        or materialized_total > MAX_HYBRID_PAGE_BYTES
    ):
        raise MongrelKvCodecError(
            f"MHSP expanded/materialized FP32 size ({expanded_total}/{materialized_total}) "
            f"exceeds {MAX_HYBRID_PAGE_BYTES} byte ceiling"
        )

    if not decode_tensors:
        # O(1) skip over KV, indexer, conv, GDN, and PLE payloads; still read
        # and verify tok_hist + prefix_token_sha256 provenance!
        skip_bytes = expected_body - tok_hist_bytes - nextn_bytes
        pos += skip_bytes
        tok_raw = payload[pos : pos + tok_hist_bytes]
        tok_hist = np.frombuffer(tok_raw, dtype="<i4", count=n_pos).astype(
            np.int32, copy=True
        )
        pos += tok_hist_bytes
        max_tok = min(header.vocab, 1 << 31)
        if bool(np.any((tok_hist < 0) | (tok_hist >= max_tok))):
            raise MongrelKvCodecError(
                f"MHSP tok_hist contains token outside [0, {max_tok})"
            )
        tok_sha = hashlib.sha256(tok_raw).digest()
        if not hmac.compare_digest(tok_sha, env.prefix_token_sha256):
            raise MongrelKvCodecError(
                "MHSP envelope prefix_token_sha256 does not match SHA256(le32(tok_hist))"
            )
        pos += nextn_bytes
        if pos != len(payload):
            raise MongrelKvCodecError(
                f"MHSP payload has {len(payload) - pos} trailing bytes"
            )
        layers = tuple(Qwen4LayerState(row=r) for r in rows)
        return Qwen4StatePage(
            envelope=env,
            header=header,
            layers=layers,
            ple_conv=None,
            tok_hist=tok_hist,
            last_h_nextn=None,
            sha256=(
                precomputed_sha256
                if precomputed_sha256 is not None
                else compute_sha256_hex(raw)
            ),
            crc32=(
                precomputed_crc32
                if precomputed_crc32 is not None
                else compute_crc32(raw)
            ),
            tensors_decoded=False,
        )

    k_list: list[bytes | memoryview | None] = [None] * expected_rows
    v_list: list[bytes | memoryview | None] = [None] * expected_rows
    ring_list: list[np.ndarray | None] = [None] * expected_rows
    pooled_list: list[np.ndarray | None] = [None] * expected_rows
    conv_list: list[np.ndarray | None] = [None] * expected_rows
    state_list: list[np.ndarray | None] = [None] * expected_rows
    raw_conv_list: list[bytes | memoryview | None] = [None] * expected_rows
    raw_state_list: list[bytes | memoryview | None] = [None] * expected_rows

    for i, row in enumerate(rows):
        if row.presence & MHSP_PRESENCE_KV:
            k_raw = payload[pos : pos + kv_bytes]
            pos += kv_bytes
            v_raw = payload[pos : pos + kv_bytes]
            pos += kv_bytes
            if validate_numeric:
                _validate_hybrid_kv_bytes_finite(
                    k_raw,
                    kv_type=header.kv_type,
                    n_pos=n_pos,
                    n_kv_heads=header.n_kv_heads,
                    head_dim=header.head_dim,
                    label=f"MHSP layer {row.layer_id} K",
                )
                _validate_hybrid_kv_bytes_finite(
                    v_raw,
                    kv_type=header.kv_type,
                    n_pos=n_pos,
                    n_kv_heads=header.n_kv_heads,
                    head_dim=header.head_dim,
                    label=f"MHSP layer {row.layer_id} V",
                )
            k_list[i] = k_raw
            v_list[i] = v_raw

    for i, row in enumerate(rows):
        if row.presence & MHSP_PRESENCE_INDEXER:
            ring_b = ring_el * 4
            ring_list[i] = decode_hybrid_recurrent_state(
                payload[pos : pos + ring_b],
                ring_el,
                "fp32",
                f"MHSP layer {i} indexer ring",
            )
            pos += ring_b
            pooled_el = row.n_pool * header.idx_hd
            pooled_b = pooled_el * 4
            pooled_list[i] = decode_hybrid_recurrent_state(
                payload[pos : pos + pooled_b],
                pooled_el,
                "fp32",
                f"MHSP layer {i} pooled keys",
            )
            pos += pooled_b

    for i, row in enumerate(rows):
        if row.presence & MHSP_PRESENCE_CONV:
            conv_b = conv_el * 4
            conv_slice = payload[pos : pos + conv_b]
            pos += conv_b
            if decode_recurrent_states:
                conv_list[i] = decode_hybrid_recurrent_state(
                    conv_slice, conv_el, "fp32", f"MHSP layer {i} GDN conv"
                )
            else:
                raw_conv_list[i] = conv_slice
                if validate_numeric:
                    arr_c = np.frombuffer(conv_slice, dtype="<f4", count=conv_el)
                    if not bool(np.all(np.isfinite(arr_c))):
                        raise MongrelKvCodecError(
                            f"MHSP layer {i} GDN conv contains non-finite value"
                        )
        if row.presence & MHSP_PRESENCE_GDN:
            state_b = hybrid_recurrent_encoded_byte_len(
                state_el, env.recurrent_quant, f"MHSP layer {i} GDN state"
            )
            state_slice = payload[pos : pos + state_b]
            pos += state_b
            if decode_recurrent_states:
                state_list[i] = decode_hybrid_recurrent_state(
                    state_slice,
                    state_el,
                    env.recurrent_quant,
                    f"MHSP layer {i} GDN state",
                )
            else:
                raw_state_list[i] = state_slice
                if validate_numeric:
                    decode_hybrid_recurrent_state(
                        state_slice,
                        state_el,
                        env.recurrent_quant,
                        f"MHSP layer {i} GDN state",
                    )

    ple_conv = decode_hybrid_recurrent_state(
        payload[pos : pos + ple_bytes],
        header.ple_conv_elements,
        "fp32",
        "MHSP PLE conv",
    )
    pos += ple_bytes

    tok_raw = payload[pos : pos + tok_hist_bytes]
    tok_hist = np.frombuffer(tok_raw, dtype="<i4", count=n_pos).astype(
        np.int32, copy=True
    )
    pos += tok_hist_bytes
    max_tok = min(header.vocab, 1 << 31)
    if bool(np.any((tok_hist < 0) | (tok_hist >= max_tok))):
        raise MongrelKvCodecError(
            f"MHSP tok_hist contains token outside [0, {max_tok})"
        )
    tok_sha = hashlib.sha256(tok_raw).digest()
    if not hmac.compare_digest(tok_sha, env.prefix_token_sha256):
        raise MongrelKvCodecError(
            "MHSP envelope prefix_token_sha256 does not match SHA256(le32(tok_hist))"
        )

    last_h_nextn = decode_hybrid_recurrent_state(
        payload[pos : pos + nextn_bytes],
        header.nextn_elements,
        "fp32",
        "MHSP last_h_nextn",
    )
    pos += nextn_bytes
    if pos != len(payload):
        raise MongrelKvCodecError(
            f"MHSP payload has {len(payload) - pos} trailing bytes"
        )

    layers = tuple(
        Qwen4LayerState(
            row=rows[i],
            k_bytes=k_list[i],
            v_bytes=v_list[i],
            indexer_ring=ring_list[i],
            indexer_pooled_keys=pooled_list[i],
            gdn_conv_state=conv_list[i],
            gdn_state=state_list[i],
            raw_gdn_conv_bytes=raw_conv_list[i],
            raw_gdn_state_bytes=raw_state_list[i],
        )
        for i in range(expected_rows)
    )
    return Qwen4StatePage(
        envelope=env,
        header=header,
        layers=layers,
        ple_conv=ple_conv,
        tok_hist=tok_hist,
        last_h_nextn=last_h_nextn,
        sha256=(
            precomputed_sha256
            if precomputed_sha256 is not None
            else compute_sha256_hex(raw)
        ),
        crc32=(
            precomputed_crc32 if precomputed_crc32 is not None else compute_crc32(raw)
        ),
        tensors_decoded=True,
    )


def encode_mhsp_page(page: Qwen4StatePage, *, recurrent_quant: str = "fp32") -> bytes:
    """Serialize a ``Qwen4StatePage`` as ``MHSP`` v1 (``fp32``) or v2 (``int8_g32``/``bf16``)."""
    h = page.header
    _validate_qwen4_header(h)
    version, flags = _hybrid_quant_to_version_flags(recurrent_quant)
    n_pos = page.envelope.n_pos
    tmax = page.envelope.tmax
    if n_pos == 0 or tmax == 0 or n_pos > tmax:
        raise MongrelKvCodecError(f"MHSP invalid n_pos={n_pos}, tmax={tmax}")
    expected_rows = h.n_layers + h.has_mtp
    if len(page.layers) != expected_rows:
        raise MongrelKvCodecError(
            f"MHSP layers len {len(page.layers)} != n_layers + has_mtp ({expected_rows})"
        )
    rows = [layer.row for layer in page.layers]
    for row in rows:
        _validate_qwen4_row(row, n_pos, h)
    _validate_qwen4_table_consistency(h, rows)

    fam_hdr = struct.pack(
        MHSP_FIXED_HEADER_FMT,
        h.hidden,
        h.n_layers,
        h.n_qsa,
        h.n_gdn,
        h.n_kv_heads,
        h.head_dim,
        h.idx_hd,
        h.idx_kpool,
        h.ple_index,
        h.hc,
        h.gdn_nk,
        h.gdn_nv,
        h.gdn_dk,
        h.gdn_dv,
        h.gdn_dconv,
        h.ple_conv_k,
        h.ple_ngram,
        h.vocab,
        h.kv_type,
        h.has_mtp,
        h.enable_thinking,
        h.reserved,
    )
    kv_bytes = h.kv_tensor_bytes(n_pos)
    ring_el = h.indexer_ring_elements
    conv_el = h.gdn_conv_elements
    state_el = h.gdn_state_elements

    payload = bytearray()
    for layer in page.layers:
        r = layer.row
        payload.extend(
            struct.pack(
                MHSP_LAYER_ROW_FMT,
                r.layer_id,
                r.layer_type,
                r.presence,
                r.pool_stride,
                r.n_pool,
                r.reserved,
            )
        )
    for layer in page.layers:
        if layer.row.presence & MHSP_PRESENCE_KV:
            if (
                layer.k_bytes is None
                or layer.v_bytes is None
                or len(layer.k_bytes) != kv_bytes
                or len(layer.v_bytes) != kv_bytes
            ):
                raise MongrelKvCodecError(
                    f"MHSP layer {layer.row.layer_id} KV bytes missing or wrong length"
                )
            payload.extend(layer.k_bytes)
            payload.extend(layer.v_bytes)
    for layer in page.layers:
        if layer.row.presence & MHSP_PRESENCE_INDEXER:
            if layer.indexer_ring is None or layer.indexer_pooled_keys is None:
                raise MongrelKvCodecError(
                    f"MHSP layer {layer.row.layer_id} missing indexer tensors"
                )
            ring = np.ascontiguousarray(layer.indexer_ring, dtype=np.float32).reshape(
                -1
            )
            pooled = np.ascontiguousarray(
                layer.indexer_pooled_keys, dtype=np.float32
            ).reshape(-1)
            if ring.size != ring_el or pooled.size != layer.row.n_pool * h.idx_hd:
                raise MongrelKvCodecError(
                    f"MHSP layer {layer.row.layer_id} indexer length mismatch"
                )
            payload.extend(
                encode_hybrid_recurrent_state(ring, "fp32", "MHSP indexer ring")
            )
            payload.extend(
                encode_hybrid_recurrent_state(pooled, "fp32", "MHSP pooled keys")
            )
    for layer in page.layers:
        if layer.row.presence & MHSP_PRESENCE_CONV:
            if layer.gdn_conv_state is None:
                raise MongrelKvCodecError(
                    f"MHSP layer {layer.row.layer_id} missing GDN conv_state"
                )
            conv = np.ascontiguousarray(layer.gdn_conv_state, dtype=np.float32).reshape(
                -1
            )
            if conv.size != conv_el:
                raise MongrelKvCodecError(
                    f"MHSP layer {layer.row.layer_id} conv length {conv.size} != {conv_el}"
                )
            payload.extend(encode_hybrid_recurrent_state(conv, "fp32", "MHSP GDN conv"))
        if layer.row.presence & MHSP_PRESENCE_GDN:
            if layer.gdn_state is None:
                raise MongrelKvCodecError(
                    f"MHSP layer {layer.row.layer_id} missing GDN state"
                )
            st = np.ascontiguousarray(layer.gdn_state, dtype=np.float32).reshape(-1)
            if st.size != state_el:
                raise MongrelKvCodecError(
                    f"MHSP layer {layer.row.layer_id} state length {st.size} != {state_el}"
                )
            payload.extend(
                encode_hybrid_recurrent_state(st, recurrent_quant, "MHSP GDN state")
            )

    ple = np.ascontiguousarray(page.ple_conv, dtype=np.float32).reshape(-1)
    if ple.size != h.ple_conv_elements:
        raise MongrelKvCodecError(
            f"MHSP ple_conv length {ple.size} != {h.ple_conv_elements}"
        )
    payload.extend(encode_hybrid_recurrent_state(ple, "fp32", "MHSP PLE conv"))

    toks = np.ascontiguousarray(page.tok_hist, dtype=np.int32).reshape(-1)
    max_tok = min(h.vocab, 1 << 31)
    if toks.size != n_pos or bool(np.any((toks < 0) | (toks >= max_tok))):
        raise MongrelKvCodecError("MHSP tok_hist length or vocab range invalid")
    tok_raw = toks.astype("<i4").tobytes()
    exp_prefix_sha = _normalize_fp32_bytes(
        page.envelope.prefix_token_sha256, "prefix_token_sha256"
    )
    if not hmac.compare_digest(hashlib.sha256(tok_raw).digest(), exp_prefix_sha):
        raise MongrelKvCodecError(
            "MHSP envelope prefix_token_sha256 does not match SHA256(le32(tok_hist))"
        )
    payload.extend(tok_raw)

    nextn = np.ascontiguousarray(page.last_h_nextn, dtype=np.float32).reshape(-1)
    if nextn.size != h.nextn_elements:
        raise MongrelKvCodecError(
            f"MHSP last_h_nextn length {nextn.size} != {h.nextn_elements}"
        )
    payload.extend(encode_hybrid_recurrent_state(nextn, "fp32", "MHSP last_h_nextn"))

    header_bytes = HYBRID_ENVELOPE_BYTES + len(fam_hdr)
    total = header_bytes + len(payload)
    if total > MAX_HYBRID_PAGE_BYTES:
        raise MongrelKvCodecError(
            f"MHSP page {total} bytes exceeds {MAX_HYBRID_PAGE_BYTES} byte ceiling"
        )
    n_gdn_rows = sum(1 for r in rows if r.presence & MHSP_PRESENCE_GDN)
    n_kv_rows = sum(1 for r in rows if r.presence & MHSP_PRESENCE_KV)
    gdn_delta = 0
    if n_gdn_rows > 0:
        fp32_b = _checked_byte_len((state_el, 4), "MHSP expanded FP32 GDN state")
        wire_b = hybrid_recurrent_encoded_byte_len(
            state_el, recurrent_quant, "MHSP GDN state"
        )
        gdn_delta = max(0, fp32_b - wire_b) * n_gdn_rows
    expanded = total + gdn_delta
    kv_delta = 0
    if n_kv_rows > 0:
        kv_f32_pair = _checked_byte_len(
            (2, n_pos, h.n_kv_heads, h.head_dim, 4),
            "MHSP materialized FP32 KV pair",
        )
        kv_delta = max(0, kv_f32_pair - 2 * kv_bytes) * n_kv_rows
    materialized = expanded + kv_delta
    if expanded > MAX_HYBRID_PAGE_BYTES or materialized > MAX_HYBRID_PAGE_BYTES:
        raise MongrelKvCodecError(
            f"MHSP expanded/materialized FP32 size ({expanded}/{materialized}) "
            f"exceeds {MAX_HYBRID_PAGE_BYTES}"
        )

    env_bytes = struct.pack(
        HYBRID_ENVELOPE_FMT,
        MHSP_MAGIC,
        version,
        flags,
        header_bytes,
        len(payload),
        n_pos,
        tmax,
        _normalize_fp32_bytes(page.envelope.model_fingerprint, "model_fingerprint"),
        _normalize_fp32_bytes(
            page.envelope.tokenizer_fingerprint, "tokenizer_fingerprint"
        ),
        _normalize_fp32_bytes(page.envelope.adapter_fingerprint, "adapter_fingerprint"),
        _normalize_fp32_bytes(page.envelope.prefix_token_sha256, "prefix_token_sha256"),
    )
    return env_bytes + fam_hdr + bytes(payload)


# ---------------------------------------------------------------------------
# Cascade 3 CHSP v1 / v2 Codec (byte-for-byte compatible with cascade_state_page.rs)
# ---------------------------------------------------------------------------


def _validate_cascade_header(h: CascadeHeader) -> None:
    if h.last_hidden_valid != 1:
        raise MongrelKvCodecError(
            f"CHSP last_hidden_valid must be 1, got {h.last_hidden_valid}"
        )
    if h.hidden == 0 or h.head_dim == 0 or h.n_kv_heads == 0:
        raise MongrelKvCodecError("CHSP hidden, head_dim, and n_kv_heads must be >= 1")
    if h.n_mamba > MAX_HYBRID_LAYERS or h.n_attn > MAX_HYBRID_LAYERS:
        raise MongrelKvCodecError(
            f"CHSP layer counts (n_mamba={h.n_mamba}, n_attn={h.n_attn}) exceed {MAX_HYBRID_LAYERS}"
        )
    if h.rope_dim != 0 and (h.rope_dim % 2 != 0 or h.rope_dim > h.head_dim):
        raise MongrelKvCodecError(
            f"CHSP rope_dim ({h.rope_dim}) must be 0 or even <= head_dim ({h.head_dim})"
        )
    if h.n_mamba > 0:
        if (
            h.ssm_n_heads == 0
            or h.ssm_head_dim == 0
            or h.ssm_state_size == 0
            or h.ssm_inner_size == 0
        ):
            raise MongrelKvCodecError(
                "CHSP with n_mamba > 0 requires positive ssm_n_heads, ssm_head_dim, "
                "ssm_state_size, and ssm_inner_size"
            )
        if h.ssm_inner_size != h.ssm_n_heads * h.ssm_head_dim:
            raise MongrelKvCodecError(
                f"CHSP ssm_inner_size ({h.ssm_inner_size}) != "
                f"ssm_n_heads * ssm_head_dim ({h.ssm_n_heads * h.ssm_head_dim})"
            )
    if any(b < 0x20 or b > 0x7E for b in h.position_contract):
        raise MongrelKvCodecError(
            "CHSP position_contract must contain printable ASCII (0x20..=0x7E) only"
        )
    if any(b not in _CHSP_LAYER_PATTERN_ALLOWED for b in h.layer_pattern):
        raise MongrelKvCodecError(
            "CHSP layer_pattern contains unsupported character (allowed: M, A, *, E, -)"
        )
    if h.layer_pattern:
        m_cnt = h.layer_pattern.count(b"M")
        a_cnt = h.layer_pattern.count(b"A") + h.layer_pattern.count(b"*")
        if m_cnt != h.n_mamba or a_cnt != h.n_attn:
            raise MongrelKvCodecError(
                f"CHSP layer_pattern counts (M={m_cnt}, A/*={a_cnt}) != "
                f"(n_mamba={h.n_mamba}, n_attn={h.n_attn})"
            )
    _hybrid_kv_head_bytes(h.kv_type, h.head_dim, "CHSP")
    _ = h.conv_elements
    _ = h.ssm_elements
    _ = h.encoded_len


def decode_chsp_page(
    blob: bytes | bytearray | memoryview,
    *,
    validate_numeric: bool = True,
    decode_tensors: bool = True,
    decode_recurrent_states: bool = True,
    precomputed_sha256: str | None = None,
    precomputed_crc32: int | None = None,
) -> CascadeStatePage:
    """Decode and strictly validate a ``CHSP`` v1 or v2 page.

    Supports ``decode_tensors=False`` (zero-dequant scheduler metadata
    admission) and ``decode_recurrent_states=False`` (worker GPU batched
    dequantization without CPU FP32 expansion).
    """
    raw = blob if isinstance(blob, bytes) else bytes(blob)
    env = _decode_hybrid_envelope(raw, CHSP_MAGIC)
    mv = memoryview(raw)
    fam_hdr = mv[HYBRID_ENVELOPE_BYTES : env.header_bytes]
    payload = mv[env.header_bytes :]
    if len(fam_hdr) < CHSP_FIXED_HEADER_BYTES:
        raise MongrelKvCodecError(
            f"CHSP family header truncated: {len(fam_hdr)} < {CHSP_FIXED_HEADER_BYTES}"
        )
    vals = struct.unpack_from(CHSP_FIXED_HEADER_FMT, fam_hdr, 0)
    contract_len = vals[15]
    pattern_len = vals[16]
    if CHSP_FIXED_HEADER_BYTES + contract_len + pattern_len != len(fam_hdr):
        raise MongrelKvCodecError("CHSP family header length mismatch")
    c_start = CHSP_FIXED_HEADER_BYTES
    p_start = c_start + contract_len
    header = CascadeHeader(
        hidden=vals[0],
        n_mamba=vals[1],
        n_attn=vals[2],
        n_heads=vals[3],
        n_kv_heads=vals[4],
        head_dim=vals[5],
        rope_dim=vals[6],
        ssm_conv_kernel=vals[7],
        ssm_inner_size=vals[8],
        ssm_n_groups=vals[9],
        ssm_state_size=vals[10],
        ssm_n_heads=vals[11],
        ssm_head_dim=vals[12],
        kv_type=vals[13],
        last_hidden_valid=vals[14],
        position_contract=bytes(fam_hdr[c_start:p_start]),
        layer_pattern=bytes(fam_hdr[p_start:]),
    )
    _validate_cascade_header(header)

    conv_el = header.conv_elements
    ssm_el = header.ssm_elements
    tensor_bytes = header.attn_tensor_bytes(env.n_pos)
    conv_bytes = _checked_byte_len((conv_el, 4), "CHSP conv bytes")
    ssm_bytes = hybrid_recurrent_encoded_byte_len(
        ssm_el, env.recurrent_quant, "CHSP SSM state bytes"
    )
    mamba_layer_bytes = conv_bytes + ssm_bytes
    total_mamba_bytes = _checked_byte_len(
        (header.n_mamba, mamba_layer_bytes), "CHSP total mamba payload bytes"
    )
    total_attn_bytes = _checked_byte_len(
        (header.n_attn, 2, tensor_bytes), "CHSP total attention payload bytes"
    )
    last_hidden_bytes = _checked_byte_len((header.hidden, 4), "CHSP last_hidden bytes")
    expected_payload = total_mamba_bytes + total_attn_bytes + last_hidden_bytes
    if expected_payload != len(payload):
        raise MongrelKvCodecError(
            f"CHSP payload length {len(payload)} != expected {expected_payload}"
        )
    expanded_mamba_layer = _checked_byte_len(
        (conv_el + ssm_el, 4), "CHSP expanded FP32 mamba layer"
    )
    expanded_total = (
        env.header_bytes
        + _checked_byte_len(
            (header.n_mamba, expanded_mamba_layer), "CHSP expanded FP32 mamba payload"
        )
        + total_attn_bytes
        + last_hidden_bytes
    )
    materialized_attn_bytes = _checked_byte_len(
        (header.n_attn, 2, env.n_pos, header.n_kv_heads, header.head_dim, 4),
        "CHSP materialized FP32 attention payload",
    )
    materialized_total = (
        env.header_bytes
        + _checked_byte_len(
            (header.n_mamba, expanded_mamba_layer), "CHSP expanded FP32 mamba payload"
        )
        + materialized_attn_bytes
        + last_hidden_bytes
    )
    if (
        expanded_total > MAX_HYBRID_PAGE_BYTES
        or materialized_total > MAX_HYBRID_PAGE_BYTES
    ):
        raise MongrelKvCodecError(
            f"CHSP expanded/materialized FP32 size ({expanded_total}/{materialized_total}) "
            f"exceeds {MAX_HYBRID_PAGE_BYTES} byte ceiling"
        )

    if not decode_tensors:
        return CascadeStatePage(
            envelope=env,
            header=header,
            mamba_layers=(),
            attn_layers=(),
            last_hidden=None,
            sha256=(
                precomputed_sha256
                if precomputed_sha256 is not None
                else compute_sha256_hex(raw)
            ),
            crc32=(
                precomputed_crc32
                if precomputed_crc32 is not None
                else compute_crc32(raw)
            ),
            tensors_decoded=False,
        )

    pos = 0
    mamba_layers: list[CascadeMambaLayer] = []
    for idx in range(header.n_mamba):
        conv_slice = payload[pos : pos + conv_bytes]
        pos += conv_bytes
        ssm_slice = payload[pos : pos + ssm_bytes]
        pos += ssm_bytes
        if decode_recurrent_states:
            conv_state = decode_hybrid_recurrent_state(
                conv_slice,
                conv_el,
                "fp32",
                f"CHSP mamba layer {idx} conv",
            )
            ssm_state = decode_hybrid_recurrent_state(
                ssm_slice,
                ssm_el,
                env.recurrent_quant,
                f"CHSP mamba layer {idx} ssm",
            )
            mamba_layers.append(
                CascadeMambaLayer(conv_state=conv_state, ssm_state=ssm_state)
            )
        else:
            if validate_numeric:
                arr_c = np.frombuffer(conv_slice, dtype="<f4", count=conv_el)
                if not bool(np.all(np.isfinite(arr_c))):
                    raise MongrelKvCodecError(
                        f"CHSP mamba layer {idx} conv contains non-finite value"
                    )
                decode_hybrid_recurrent_state(
                    ssm_slice,
                    ssm_el,
                    env.recurrent_quant,
                    f"CHSP mamba layer {idx} ssm",
                )
            mamba_layers.append(
                CascadeMambaLayer(
                    conv_state=None,
                    ssm_state=None,
                    raw_conv_bytes=conv_slice,
                    raw_ssm_bytes=ssm_slice,
                )
            )

    attn_layers: list[CascadeAttnLayer] = []
    for a_idx in range(header.n_attn):
        k_bytes = payload[pos : pos + tensor_bytes]
        pos += tensor_bytes
        v_bytes = payload[pos : pos + tensor_bytes]
        pos += tensor_bytes
        if validate_numeric:
            _validate_hybrid_kv_bytes_finite(
                k_bytes,
                kv_type=header.kv_type,
                n_pos=env.n_pos,
                n_kv_heads=header.n_kv_heads,
                head_dim=header.head_dim,
                label=f"CHSP attn layer {a_idx} K",
            )
            _validate_hybrid_kv_bytes_finite(
                v_bytes,
                kv_type=header.kv_type,
                n_pos=env.n_pos,
                n_kv_heads=header.n_kv_heads,
                head_dim=header.head_dim,
                label=f"CHSP attn layer {a_idx} V",
            )
        attn_layers.append(CascadeAttnLayer(k_bytes=k_bytes, v_bytes=v_bytes))

    last_hidden = decode_hybrid_recurrent_state(
        payload[pos : pos + last_hidden_bytes],
        header.hidden,
        "fp32",
        "CHSP last_hidden",
    )
    pos += last_hidden_bytes
    if pos != len(payload):
        raise MongrelKvCodecError(
            f"CHSP payload has {len(payload) - pos} trailing bytes"
        )

    return CascadeStatePage(
        envelope=env,
        header=header,
        mamba_layers=tuple(mamba_layers),
        attn_layers=tuple(attn_layers),
        last_hidden=last_hidden,
        sha256=(
            precomputed_sha256
            if precomputed_sha256 is not None
            else compute_sha256_hex(raw)
        ),
        crc32=(
            precomputed_crc32 if precomputed_crc32 is not None else compute_crc32(raw)
        ),
        tensors_decoded=True,
    )


def encode_chsp_page(page: CascadeStatePage, *, recurrent_quant: str = "fp32") -> bytes:
    """Serialize a ``CascadeStatePage`` as ``CHSP`` v1 (``fp32``) or v2 (``int8_g32``/``bf16``)."""
    h = page.header
    _validate_cascade_header(h)
    version, flags = _hybrid_quant_to_version_flags(recurrent_quant)
    n_pos = page.envelope.n_pos
    tmax = page.envelope.tmax
    if n_pos == 0 or tmax == 0 or n_pos > tmax:
        raise MongrelKvCodecError(f"CHSP invalid n_pos={n_pos}, tmax={tmax}")
    if len(page.mamba_layers) != h.n_mamba:
        raise MongrelKvCodecError(
            f"CHSP mamba layer count {len(page.mamba_layers)} != n_mamba {h.n_mamba}"
        )
    if len(page.attn_layers) != h.n_attn:
        raise MongrelKvCodecError(
            f"CHSP attention layer count {len(page.attn_layers)} != n_attn {h.n_attn}"
        )
    fam_hdr = (
        struct.pack(
            CHSP_FIXED_HEADER_FMT,
            h.hidden,
            h.n_mamba,
            h.n_attn,
            h.n_heads,
            h.n_kv_heads,
            h.head_dim,
            h.rope_dim,
            h.ssm_conv_kernel,
            h.ssm_inner_size,
            h.ssm_n_groups,
            h.ssm_state_size,
            h.ssm_n_heads,
            h.ssm_head_dim,
            h.kv_type,
            h.last_hidden_valid,
            len(h.position_contract),
            len(h.layer_pattern),
        )
        + h.position_contract
        + h.layer_pattern
    )
    conv_el = h.conv_elements
    ssm_el = h.ssm_elements
    tensor_bytes = h.attn_tensor_bytes(n_pos)

    payload = bytearray()
    for idx, layer in enumerate(page.mamba_layers):
        conv = np.ascontiguousarray(layer.conv_state, dtype=np.float32).reshape(-1)
        ssm = np.ascontiguousarray(layer.ssm_state, dtype=np.float32).reshape(-1)
        if conv.size != conv_el or ssm.size != ssm_el:
            raise MongrelKvCodecError(f"CHSP mamba layer {idx} conv/ssm size mismatch")
        payload.extend(encode_hybrid_recurrent_state(conv, "fp32", "CHSP conv state"))
        payload.extend(
            encode_hybrid_recurrent_state(ssm, recurrent_quant, "CHSP SSM state")
        )
    for idx, layer in enumerate(page.attn_layers):
        if len(layer.k_bytes) != tensor_bytes or len(layer.v_bytes) != tensor_bytes:
            raise MongrelKvCodecError(
                f"CHSP attention layer {idx} K/V byte length mismatch"
            )
        payload.extend(layer.k_bytes)
        payload.extend(layer.v_bytes)
    lh = np.ascontiguousarray(page.last_hidden, dtype=np.float32).reshape(-1)
    if lh.size != h.hidden:
        raise MongrelKvCodecError(
            f"CHSP last_hidden length {lh.size} != hidden {h.hidden}"
        )
    payload.extend(encode_hybrid_recurrent_state(lh, "fp32", "CHSP last_hidden"))

    header_bytes = HYBRID_ENVELOPE_BYTES + len(fam_hdr)
    total = header_bytes + len(payload)
    if total > MAX_HYBRID_PAGE_BYTES:
        raise MongrelKvCodecError(
            f"CHSP page {total} bytes exceeds {MAX_HYBRID_PAGE_BYTES} byte ceiling"
        )
    expanded_mamba_layer = _checked_byte_len(
        (conv_el + ssm_el, 4), "CHSP expanded FP32 mamba layer"
    )
    expanded_total = (
        header_bytes
        + _checked_byte_len(
            (h.n_mamba, expanded_mamba_layer), "CHSP expanded FP32 mamba payload"
        )
        + _checked_byte_len((h.n_attn, 2, tensor_bytes), "CHSP expanded attn payload")
        + _checked_byte_len((h.hidden, 4), "CHSP last_hidden")
    )
    materialized_total = (
        header_bytes
        + _checked_byte_len(
            (h.n_mamba, expanded_mamba_layer), "CHSP expanded FP32 mamba payload"
        )
        + _checked_byte_len(
            (h.n_attn, 2, n_pos, h.n_kv_heads, h.head_dim, 4),
            "CHSP materialized FP32 attn payload",
        )
        + _checked_byte_len((h.hidden, 4), "CHSP last_hidden")
    )
    if (
        expanded_total > MAX_HYBRID_PAGE_BYTES
        or materialized_total > MAX_HYBRID_PAGE_BYTES
    ):
        raise MongrelKvCodecError(
            f"CHSP expanded/materialized FP32 size ({expanded_total}/{materialized_total}) "
            f"exceeds {MAX_HYBRID_PAGE_BYTES}"
        )

    env_bytes = struct.pack(
        HYBRID_ENVELOPE_FMT,
        CHSP_MAGIC,
        version,
        flags,
        header_bytes,
        len(payload),
        n_pos,
        tmax,
        _normalize_fp32_bytes(page.envelope.model_fingerprint, "model_fingerprint"),
        _normalize_fp32_bytes(
            page.envelope.tokenizer_fingerprint, "tokenizer_fingerprint"
        ),
        _normalize_fp32_bytes(page.envelope.adapter_fingerprint, "adapter_fingerprint"),
        _normalize_fp32_bytes(page.envelope.prefix_token_sha256, "prefix_token_sha256"),
    )
    return env_bytes + fam_hdr + bytes(payload)


def parse_any_mongrel_page(
    blob: bytes | bytearray | memoryview,
    *,
    strict_bolt_geometry: bool = False,
    validate_numeric: bool = True,
    decode_tensors: bool = True,
    decode_recurrent_states: bool = True,
    precomputed_sha256: str | None = None,
    precomputed_crc32: int | None = None,
    max_blob_bytes: int | None = None,
    max_decoded_bytes: int | None = None,
) -> tuple[str, MongrelKvPage | Qwen4StatePage | CascadeStatePage]:
    """Dispatch binary page by 4-byte magic; unknown magic fails closed."""
    if len(blob) < 4:
        raise MongrelKvCodecError("binary page is shorter than 4 magic bytes")
    magic = bytes(blob[:4])
    if magic == MONGREL_KV_MAGIC:
        return "mkkv", parse_mongrel_kv(
            blob,
            strict_bolt_geometry=strict_bolt_geometry,
            validate_numeric=validate_numeric,
            precomputed_sha256=precomputed_sha256,
            precomputed_crc32=precomputed_crc32,
            max_blob_bytes=max_blob_bytes,
            max_decoded_bytes=max_decoded_bytes,
        )
    if magic == MHSP_MAGIC:
        return "mhsp", decode_mhsp_page(
            blob,
            validate_numeric=validate_numeric,
            decode_tensors=decode_tensors,
            decode_recurrent_states=decode_recurrent_states,
            precomputed_sha256=precomputed_sha256,
            precomputed_crc32=precomputed_crc32,
        )
    if magic == CHSP_MAGIC:
        return "chsp", decode_chsp_page(
            blob,
            validate_numeric=validate_numeric,
            decode_tensors=decode_tensors,
            decode_recurrent_states=decode_recurrent_states,
            precomputed_sha256=precomputed_sha256,
            precomputed_crc32=precomputed_crc32,
        )
    raise MongrelKvCodecError(
        f"unsupported MongrelKV page magic {magic!r} (expected b'MKKV', b'MHSP', or b'CHSP')"
    )


def parse_mongrelkv_page_metadata(
    blob: bytes | bytearray | memoryview,
    *,
    strict_bolt_geometry: bool = False,
    precomputed_sha256: str | None = None,
    precomputed_crc32: int | None = None,
    max_blob_bytes: int | None = None,
    max_decoded_bytes: int | None = None,
) -> tuple[str, MongrelKvPage | Qwen4StatePage | CascadeStatePage]:
    """Zero-dequant scheduler metadata parser (MKKV without numeric payload
    scan; MHSP/CHSP with ``decode_tensors=False`` so zero 30L CPU GDN FP32
    decoding runs on scheduler admission)."""
    return parse_any_mongrel_page(
        blob,
        strict_bolt_geometry=strict_bolt_geometry,
        validate_numeric=False,
        decode_tensors=False,
        decode_recurrent_states=False,
        precomputed_sha256=precomputed_sha256,
        precomputed_crc32=precomputed_crc32,
        max_blob_bytes=max_blob_bytes,
        max_decoded_bytes=max_decoded_bytes,
    )


# ---------------------------------------------------------------------------
# Safe Allowlisted File Access + Strict Closed Manifest & HMAC Verification
# ---------------------------------------------------------------------------

# Canonical MemoryPageManifest field order matching Mindfall Rust `serde_json::to_vec`
# and spec/SECURITY.md §1.2.
_MANIFEST_REQUIRED_FIELDS: tuple[tuple[str, Any], ...] = (
    ("memory_id", 0),
    ("revision_id", 0),
    ("parent_id", None),
    ("lineage_id", 0),
    ("principal_scope", [0, 0]),
    ("policy_generation", 0),
    ("transaction_generation", 0),
    ("valid_from_ts", 0),
    ("valid_to_ts", 0),
    ("content_hash", ""),
    ("source_byte_ranges", []),
    ("tokenizer_fingerprint", ""),
    ("token_ids", []),
    ("byte_token_map", []),
    ("embedder_fingerprint", ""),
    ("representation_kind", ""),
    ("model_fingerprint", ""),
    ("adapter_fingerprint", None),
    ("layer_set", []),
    ("shape", []),
    ("dtype", ""),
    ("quantization", ""),
    ("position_contract", ""),
    ("payload_reference", ""),
    ("checksum", ""),
)

_MANIFEST_OPTIONAL_FIELDS: tuple[tuple[str, str], ...] = (
    ("manifest_schema", "opt"),
    ("ordered_revisions", "ordered_revisions"),
    ("prefix_token_sha256", "opt"),
    ("n_pos", "opt"),
    ("tmax", "opt"),
    ("enable_thinking", "opt"),
    ("separator", "opt"),
    ("family", "opt"),
    ("question_sha256", "opt"),
    ("system_prompt_sha256", "opt"),
    ("chunk_spans", "chunk_spans"),
    ("rank0_chunk_id", "opt"),
    ("chunk_layout_unknown", "bool_true"),
    ("constituent_memory_ids", "nonempty_list"),
    ("captured_token_origin", "opt"),
    ("base_fingerprint", "base_fingerprint"),
)

_BASE_FINGERPRINT_KEYS: tuple[str, ...] = (
    "schema",
    "base_model_name_or_path",
    "vo_basis_sha256",
    "is_oscar_rv_folded",
    "rotation_kind",
    "rotation_layers",
    "rotation_sha256",
)

_ORDERED_REVISION_KEYS: tuple[str, ...] = (
    "memory_id",
    "revision_id",
    "lineage_id",
    "content_hash",
    "valid_from_ts",
    "valid_to_ts",
    "repo_id",
)

_CHUNK_SPAN_KEYS: tuple[str, ...] = ("id", "start", "end")

_MANIFEST_ALL_ALLOWED_KEYS = frozenset(
    {k for k, _ in _MANIFEST_REQUIRED_FIELDS}
    | {k for k, _ in _MANIFEST_OPTIONAL_FIELDS}
    | {"manifest_hmac_hex"}
)
_BASE_FINGERPRINT_ALLOWED_KEYS = frozenset(_BASE_FINGERPRINT_KEYS)
_ORDERED_REVISION_ALLOWED_KEYS = frozenset(_ORDERED_REVISION_KEYS)
_CHUNK_SPAN_ALLOWED_KEYS = frozenset(_CHUNK_SPAN_KEYS)


def _normalize_strict_hex64(value: str | bytes, label: str) -> str:
    if isinstance(value, (bytes, bytearray)):
        if len(value) != HYBRID_FINGERPRINT_BYTES:
            raise MongrelKvSecurityError(
                f"{label} bytes length {len(value)} != {HYBRID_FINGERPRINT_BYTES}"
            )
        return bytes(value).hex()
    if not isinstance(value, str):
        raise MongrelKvSecurityError(
            f"{label} must be a 64-char hex string or 32 bytes"
        )
    norm = value.strip().lower().removeprefix("sha256:")
    if not _HEX64_RE.match(norm):
        raise MongrelKvSecurityError(
            f"{label} must be a 64-char lowercase hex SHA-256 digest"
        )
    return norm


def _strict_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise MongrelKvSecurityError(f"Duplicate JSON object key {k!r}")
        out[k] = v
    return out


def parse_strict_json_object(raw: bytes, label: str = "JSON") -> dict[str, Any]:
    """Parse UTF-8 JSON object <= 4 MiB rejecting duplicate keys and non-standard constants."""
    if len(raw) > MAX_MANIFEST_BYTES:
        raise MongrelKvSecurityError(
            f"{label} size {len(raw)} exceeds MAX_MANIFEST_BYTES={MAX_MANIFEST_BYTES}"
        )

    def _reject_constant(c: str) -> Any:
        raise MongrelKvSecurityError(f"Non-standard JSON constant {c!r} in {label}")

    try:
        obj = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_strict_object_pairs_hook,
            parse_constant=_reject_constant,
        )
    except MongrelKvError:
        raise
    except Exception as exc:
        raise MongrelKvSecurityError(f"corrupt {label}: {exc}") from exc
    if not isinstance(obj, dict):
        raise MongrelKvSecurityError(f"{label} must be a JSON object")
    return obj


def _check_manifest_int_range(val: Any, lo: int, hi: int, label: str) -> int:
    if isinstance(val, bool) or not isinstance(val, int) or val < lo or val > hi:
        raise MongrelKvSecurityError(
            f"MongrelKV manifest field {label} must be integer in [{lo}, {hi}], got {val!r}"
        )
    return val


def _validate_base_fingerprint_obj(
    obj: Any, source: str, *, require_schema: bool = True
) -> dict[str, Any]:
    """Strictly validate a closed `mindfall_base_fingerprint.json` or nested `base_fingerprint`."""
    if not isinstance(obj, Mapping):
        raise MongrelKvSecurityError(f"{source} must be a JSON object")
    extra = sorted(set(obj.keys()) - _BASE_FINGERPRINT_ALLOWED_KEYS)
    if extra:
        raise MongrelKvSecurityError(f"{source} contains unknown field(s): {extra}")
    schema = obj.get("schema")
    if schema is None:
        if require_schema:
            raise MongrelKvSecurityError(f"{source} missing required schema field")
    elif (
        not isinstance(schema, str) or schema not in SUPPORTED_BASE_FINGERPRINT_SCHEMAS
    ):
        raise MongrelKvSecurityError(f"unsupported {source} schema {schema!r}")
    for sf in ("base_model_name_or_path", "rotation_kind"):
        if obj.get(sf) is not None and not isinstance(obj[sf], str):
            raise MongrelKvSecurityError(f"{source}.{sf} must be a string")
    if "is_oscar_rv_folded" in obj and obj["is_oscar_rv_folded"] is not None:
        if not isinstance(obj["is_oscar_rv_folded"], bool):
            raise MongrelKvSecurityError(
                f"{source}.is_oscar_rv_folded must be a JSON boolean"
            )
    for hf in ("vo_basis_sha256", "rotation_sha256"):
        if obj.get(hf) is not None:
            _normalize_strict_hex64(obj[hf], f"{source}.{hf}")
    if obj.get("rotation_layers") is not None:
        rl = obj["rotation_layers"]
        if not isinstance(rl, list):
            raise MongrelKvSecurityError(
                f"{source}.rotation_layers must be a list of integers"
            )
        for idx, lid in enumerate(rl):
            _check_manifest_int_range(
                lid, 0, 0xFFFFFFFF, f"{source}.rotation_layers[{idx}]"
            )
    return dict(obj)


def _extract_base_fingerprint_provenance(
    obj: Any, *, source: str = "base_fingerprint", require_schema: bool = False
) -> tuple[str, bool | None]:
    """Return `(vo_basis_sha256, is_oscar_rv_folded)` strictly from a closed BaseFingerprint object."""
    validated = _validate_base_fingerprint_obj(
        obj, source, require_schema=require_schema
    )
    vo = validated.get("vo_basis_sha256")
    if not isinstance(vo, str) or not vo.strip():
        raise MongrelKvSecurityError(f"{source} missing required vo_basis_sha256")
    vo_norm = _normalize_strict_hex64(vo, f"{source}.vo_basis_sha256")
    folded = validated.get("is_oscar_rv_folded")
    return vo_norm, (bool(folded) if folded is not None else None)


def _validate_closed_manifest_schema(manifest: Mapping[str, Any]) -> None:
    """Strictly validate full closed MemoryPageManifest schema per spec/SECURITY.md §1.2."""
    if not isinstance(manifest, Mapping):
        raise MongrelKvSecurityError("MongrelKV manifest must be a JSON object")
    extra = sorted(set(manifest.keys()) - _MANIFEST_ALL_ALLOWED_KEYS)
    if extra:
        raise MongrelKvSecurityError(
            f"MongrelKV manifest contains unknown / unsigned top-level field(s): {extra}"
        )
    missing = [name for name, _ in _MANIFEST_REQUIRED_FIELDS if name not in manifest]
    if missing:
        raise MongrelKvSecurityError(
            f"MongrelKV manifest missing required field(s): {missing}"
        )
    _check_manifest_int_range(
        manifest["memory_id"], -(1 << 63), (1 << 63) - 1, "memory_id"
    )
    _check_manifest_int_range(
        manifest["revision_id"], -(1 << 63), (1 << 63) - 1, "revision_id"
    )
    if manifest["parent_id"] is not None:
        _check_manifest_int_range(
            manifest["parent_id"], -(1 << 63), (1 << 63) - 1, "parent_id"
        )
    _check_manifest_int_range(
        manifest["lineage_id"], -(1 << 63), (1 << 63) - 1, "lineage_id"
    )

    ps = manifest["principal_scope"]
    if not isinstance(ps, (list, tuple)) or len(ps) != 2:
        raise MongrelKvSecurityError(
            f"MongrelKV manifest principal_scope must be [i64, i64], got {ps!r}"
        )
    _check_manifest_int_range(ps[0], -(1 << 63), (1 << 63) - 1, "principal_scope[0]")
    _check_manifest_int_range(ps[1], -(1 << 63), (1 << 63) - 1, "principal_scope[1]")

    _check_manifest_int_range(
        manifest["policy_generation"], 0, (1 << 64) - 1, "policy_generation"
    )
    _check_manifest_int_range(
        manifest["transaction_generation"], 0, (1 << 64) - 1, "transaction_generation"
    )
    _check_manifest_int_range(
        manifest["valid_from_ts"], -(1 << 63), (1 << 63) - 1, "valid_from_ts"
    )
    _check_manifest_int_range(
        manifest["valid_to_ts"], -(1 << 63), (1 << 63) - 1, "valid_to_ts"
    )

    for sfield in (
        "content_hash",
        "tokenizer_fingerprint",
        "embedder_fingerprint",
        "representation_kind",
        "model_fingerprint",
        "dtype",
        "quantization",
        "position_contract",
        "payload_reference",
        "checksum",
    ):
        if not isinstance(manifest[sfield], str):
            raise MongrelKvSecurityError(
                f"MongrelKV manifest {sfield} must be a string, got {manifest[sfield]!r}"
            )
    if manifest["adapter_fingerprint"] is not None and not isinstance(
        manifest["adapter_fingerprint"], str
    ):
        raise MongrelKvSecurityError(
            "MongrelKV manifest adapter_fingerprint must be string or null"
        )

    for pair_list_field in ("source_byte_ranges", "byte_token_map"):
        pl = manifest[pair_list_field]
        if not isinstance(pl, list):
            raise MongrelKvSecurityError(
                f"MongrelKV manifest {pair_list_field} must be a list of [u64, u64] pairs"
            )
        for idx, item in enumerate(pl):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                raise MongrelKvSecurityError(
                    f"MongrelKV manifest {pair_list_field}[{idx}] must be a 2-element pair"
                )
            _check_manifest_int_range(
                item[0], 0, (1 << 64) - 1, f"{pair_list_field}[{idx}][0]"
            )
            _check_manifest_int_range(
                item[1], 0, (1 << 64) - 1, f"{pair_list_field}[{idx}][1]"
            )

    tids = manifest["token_ids"]
    if not isinstance(tids, list):
        raise MongrelKvSecurityError("MongrelKV manifest token_ids must be a list")
    for idx, tok in enumerate(tids):
        _check_manifest_int_range(tok, 0, 0xFFFFFFFF, f"token_ids[{idx}]")

    lset = manifest["layer_set"]
    if not isinstance(lset, list):
        raise MongrelKvSecurityError("MongrelKV manifest layer_set must be a list")
    for idx, lid in enumerate(lset):
        _check_manifest_int_range(lid, 0, 0xFFFF, f"layer_set[{idx}]")

    shp = manifest["shape"]
    if not isinstance(shp, list):
        raise MongrelKvSecurityError("MongrelKV manifest shape must be a list")
    for idx, dim in enumerate(shp):
        _check_manifest_int_range(dim, 0, (1 << 64) - 1, f"shape[{idx}]")

    for u32_opt in ("manifest_schema", "n_pos", "tmax", "captured_token_origin"):
        if u32_opt in manifest and manifest[u32_opt] is not None:
            _check_manifest_int_range(manifest[u32_opt], 0, 0xFFFFFFFF, u32_opt)

    for str_opt in (
        "manifest_hmac_hex",
        "prefix_token_sha256",
        "separator",
        "family",
        "question_sha256",
        "system_prompt_sha256",
        "rank0_chunk_id",
    ):
        if (
            str_opt in manifest
            and manifest[str_opt] is not None
            and not isinstance(manifest[str_opt], str)
        ):
            raise MongrelKvSecurityError(
                f"MongrelKV manifest {str_opt} must be string or null"
            )

    for bool_opt in ("enable_thinking", "chunk_layout_unknown"):
        if (
            bool_opt in manifest
            and manifest[bool_opt] is not None
            and not isinstance(manifest[bool_opt], bool)
        ):
            raise MongrelKvSecurityError(
                f"MongrelKV manifest {bool_opt} must be boolean or null"
            )

    if (
        "constituent_memory_ids" in manifest
        and manifest["constituent_memory_ids"] is not None
    ):
        cmids = manifest["constituent_memory_ids"]
        if not isinstance(cmids, list):
            raise MongrelKvSecurityError(
                "MongrelKV manifest constituent_memory_ids must be a list of integers"
            )
        for idx, cid in enumerate(cmids):
            _check_manifest_int_range(
                cid, -(1 << 63), (1 << 63) - 1, f"constituent_memory_ids[{idx}]"
            )

    if "ordered_revisions" in manifest and manifest["ordered_revisions"] is not None:
        orevs = manifest["ordered_revisions"]
        if not isinstance(orevs, list):
            raise MongrelKvSecurityError(
                "MongrelKV manifest ordered_revisions must be a list"
            )
        for idx, item in enumerate(orevs):
            if not isinstance(item, Mapping):
                raise MongrelKvSecurityError(
                    f"ordered_revisions[{idx}] must be a JSON object"
                )
            extra_r = sorted(set(item.keys()) - _ORDERED_REVISION_ALLOWED_KEYS)
            if extra_r:
                raise MongrelKvSecurityError(
                    f"ordered_revisions[{idx}] has unknown key(s): {extra_r}"
                )
            missing_r = [k for k in _ORDERED_REVISION_KEYS if k not in item]
            if missing_r:
                raise MongrelKvSecurityError(
                    f"ordered_revisions[{idx}] missing required key(s): {missing_r}"
                )
            for rf in (
                "memory_id",
                "revision_id",
                "lineage_id",
                "valid_from_ts",
                "valid_to_ts",
                "repo_id",
            ):
                _check_manifest_int_range(
                    item[rf],
                    -(1 << 63),
                    (1 << 63) - 1,
                    f"ordered_revisions[{idx}].{rf}",
                )
            if not isinstance(item["content_hash"], str):
                raise MongrelKvSecurityError(
                    f"ordered_revisions[{idx}].content_hash must be a string"
                )

    if "chunk_spans" in manifest and manifest["chunk_spans"] is not None:
        cspans = manifest["chunk_spans"]
        if not isinstance(cspans, list):
            raise MongrelKvSecurityError(
                "MongrelKV manifest chunk_spans must be a list"
            )
        for idx, item in enumerate(cspans):
            if not isinstance(item, Mapping):
                raise MongrelKvSecurityError(
                    f"chunk_spans[{idx}] must be a JSON object"
                )
            extra_s = sorted(set(item.keys()) - _CHUNK_SPAN_ALLOWED_KEYS)
            if extra_s:
                raise MongrelKvSecurityError(
                    f"chunk_spans[{idx}] has unknown key(s): {extra_s}"
                )
            missing_s = [k for k in _CHUNK_SPAN_KEYS if k not in item]
            if missing_s:
                raise MongrelKvSecurityError(
                    f"chunk_spans[{idx}] missing required key(s): {missing_s}"
                )
            if not isinstance(item["id"], str):
                raise MongrelKvSecurityError(f"chunk_spans[{idx}].id must be a string")
            _check_manifest_int_range(
                item["start"], 0, 0xFFFFFFFF, f"chunk_spans[{idx}].start"
            )
            _check_manifest_int_range(
                item["end"], 0, 0xFFFFFFFF, f"chunk_spans[{idx}].end"
            )

    if "base_fingerprint" in manifest and manifest["base_fingerprint"] is not None:
        _validate_base_fingerprint_obj(
            manifest["base_fingerprint"],
            "manifest.base_fingerprint",
            require_schema=False,
        )


def canonical_manifest_signing_bytes(manifest: Mapping[str, Any]) -> bytes:
    """Serialize `MemoryPageManifest` matching Mindfall Rust `serde_json::to_vec` byte-for-byte."""
    _validate_closed_manifest_schema(manifest)
    ordered: dict[str, Any] = {}
    for name, default in _MANIFEST_REQUIRED_FIELDS:
        val = manifest.get(name, default)
        if name == "principal_scope" and isinstance(val, tuple):
            val = list(val)
        ordered[name] = val
    for name, mode in _MANIFEST_OPTIONAL_FIELDS:
        val = manifest.get(name)
        if mode == "opt":
            if val is not None:
                ordered[name] = val
        elif mode == "bool_true":
            if val is True:
                ordered[name] = True
            elif val not in (None, False):
                raise MongrelKvSecurityError(
                    f"MongrelKV manifest field {name} must be boolean, got {val!r}"
                )
        elif mode == "nonempty_list":
            if val:
                ordered[name] = list(val)
        elif mode == "ordered_revisions":
            if val:
                ordered[name] = [
                    {k: item[k] for k in _ORDERED_REVISION_KEYS} for item in val
                ]
        elif mode == "chunk_spans":
            if val:
                ordered[name] = [{k: item[k] for k in _CHUNK_SPAN_KEYS} for item in val]
        elif mode == "base_fingerprint":
            if val is not None:
                ordered[name] = {
                    k: val[k]
                    for k in _BASE_FINGERPRINT_KEYS
                    if k in val and val[k] is not None
                }
    return json.dumps(ordered, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )


def sign_manifest_hmac(manifest: Mapping[str, Any], key: bytes | str) -> str:
    """Compute lowercase 64-char hex RFC 2104 HMAC-SHA256 matching spec/SECURITY.md §1.2."""
    key_bytes = key.encode("utf-8") if isinstance(key, str) else bytes(key)
    if not key_bytes:
        raise MongrelKvSecurityError("Manifest HMAC key must not be empty")
    msg = canonical_manifest_signing_bytes(manifest)
    return hmac.new(key_bytes, msg, hashlib.sha256).hexdigest()


def verify_manifest_hmac(manifest: Mapping[str, Any], key: bytes | str) -> str:
    """Verify `manifest_hmac_hex` in constant time; fail closed if missing or invalid."""
    key_bytes = key.encode("utf-8") if isinstance(key, str) else bytes(key)
    if not key_bytes:
        raise MongrelKvSecurityError("Manifest HMAC key must not be empty")
    if not isinstance(manifest, Mapping):
        raise MongrelKvSecurityError("MongrelKV manifest must be a JSON object")
    tag = manifest.get("manifest_hmac_hex")
    if not isinstance(tag, str) or not tag.strip():
        raise MongrelKvSecurityError(
            "MongrelKV manifest missing required manifest_hmac_hex"
        )
    tag_norm = _normalize_strict_hex64(tag, "manifest.manifest_hmac_hex")
    expected = sign_manifest_hmac(manifest, key_bytes)
    if not hmac.compare_digest(tag_norm, expected):
        raise MongrelKvSecurityError(
            "MongrelKV manifest HMAC-SHA256 authentication failed"
        )
    return expected


def _require_posix_confinement_flags() -> tuple[int, int, int]:
    o_nofollow = getattr(os, "O_NOFOLLOW", None)
    o_directory = getattr(os, "O_DIRECTORY", None)
    if o_nofollow is None or o_directory is None:
        raise MongrelKvSecurityError(
            "Descriptor-pinned O_NOFOLLOW/O_DIRECTORY confinement is unsupported on this platform"
        )
    o_cloexec = getattr(os, "O_CLOEXEC", 0)
    o_nonblock = getattr(os, "O_NONBLOCK", 0)
    return (
        os.O_RDONLY | o_directory | o_cloexec,
        os.O_RDONLY | o_nofollow | o_directory | o_cloexec,
        os.O_RDONLY | o_nofollow | o_nonblock | o_cloexec,
    )


def _validate_confined_rel_parts(raw_path: str) -> tuple[str, ...]:
    """Enforce spec/SECURITY.md §4 unified relative path grammar (fail closed)."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise MongrelKvSecurityError("MongrelKV page path must be a non-empty string")
    if (
        "\x00" in raw_path
        or "\\" in raw_path
        or "://" in raw_path
        or raw_path.startswith("~")
        or raw_path.startswith("/")
        or raw_path.endswith("/")
    ):
        raise MongrelKvSecurityError(
            f"MongrelKV page path must be a safe relative path without '..': {raw_path!r}"
        )
    parts = raw_path.split("/")
    if not parts or any(seg in ("..", ".", "") for seg in parts):
        raise MongrelKvSecurityError(
            f"MongrelKV page path must be a safe relative path without '..': {raw_path!r}"
        )
    return tuple(parts)


def _open_confined_parent_dirfd(
    allowed_dir: str, raw_path: str
) -> tuple[int, str, str]:
    """Open trusted `allowed_dir` and traverse every intermediate directory via openat(O_NOFOLLOW)."""
    root_dir_flags, step_dir_flags, _ = _require_posix_confinement_flags()
    parts = _validate_confined_rel_parts(raw_path)
    try:
        dir_fd = os.open(allowed_dir, root_dir_flags)
    except OSError as exc:
        raise MongrelKvSecurityError(
            "MongrelKV allowlisted directory is unavailable"
        ) from exc
    try:
        st_root = os.fstat(dir_fd)
        if not stat.S_ISDIR(st_root.st_mode):
            raise MongrelKvSecurityError(
                "MongrelKV allowlisted path is not a directory"
            )
        for comp in parts[:-1]:
            try:
                next_fd = os.open(comp, step_dir_flags, dir_fd=dir_fd)
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.EACCES):
                    raise MongrelKvSecurityError(
                        f"Refusing symlink or non-directory component in path: {raw_path!r}"
                    ) from exc
                raise MongrelKvSecurityError(
                    f"MongrelKV page path component not found: {raw_path!r}"
                ) from exc
            os.close(dir_fd)
            dir_fd = next_fd
        display_path = os.path.join(os.path.realpath(allowed_dir), *parts)
        out_fd = dir_fd
        dir_fd = -1
        return out_fd, parts[-1], display_path
    finally:
        if dir_fd >= 0:
            os.close(dir_fd)


def _stat_confined_leaf(
    parent_fd: int,
    leaf_name: str,
    *,
    max_bytes: int,
    label: str,
    optional: bool = False,
) -> _FileStatIdentity | None:
    """Stat leaf from pinned `parent_fd` with `follow_symlinks=False` (rejects symlinks/non-regular/oversized)."""
    try:
        st = os.stat(leaf_name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        if optional:
            return None
        raise MongrelKvSecurityError(
            f"cannot open MongrelKV file {label!r}: not found"
        ) from None
    except OSError as exc:
        if exc.errno in _CLIENT_PATH_ERRNOS or exc.errno == errno.EACCES:
            raise MongrelKvSecurityError(
                f"cannot open MongrelKV file {label!r}: {exc.strerror}"
            ) from exc
        raise
    if stat.S_ISLNK(st.st_mode):
        raise MongrelKvSecurityError(f"refusing symlinked MongrelKV file: {label!r}")
    if not stat.S_ISREG(st.st_mode):
        raise MongrelKvSecurityError(f"MongrelKV path is not a regular file: {label!r}")
    if st.st_size > max_bytes:
        raise MongrelKvCodecError(
            f"MongrelKV file exceeds maximum size of {max_bytes} bytes"
        )
    return _stat_identity_from_stat_result(st)


def _read_confined_leaf_with_id(
    parent_fd: int,
    leaf_name: str,
    *,
    max_bytes: int,
    label: str,
    optional: bool = False,
) -> tuple[bytes | None, _FileStatIdentity | None]:
    """Open leaf from pinned `parent_fd` via O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC with pre/post `fstat`."""
    _, _, leaf_flags = _require_posix_confinement_flags()
    try:
        fd = os.open(leaf_name, leaf_flags, dir_fd=parent_fd)
    except FileNotFoundError:
        if optional:
            return None, None
        raise MongrelKvSecurityError(
            f"cannot open MongrelKV file {label!r}: not found"
        ) from None
    except OSError as exc:
        if exc.errno in _CLIENT_PATH_ERRNOS or exc.errno == errno.EACCES:
            raise MongrelKvSecurityError(
                f"cannot open MongrelKV file {label!r}: {exc.strerror}"
            ) from exc
        raise
    file_id: _FileStatIdentity | None = None
    try:
        st_pre = os.fstat(fd)
        if not stat.S_ISREG(st_pre.st_mode):
            raise MongrelKvSecurityError(
                f"MongrelKV path is not a regular file: {label!r}"
            )
        if st_pre.st_size > max_bytes:
            raise MongrelKvCodecError(
                f"MongrelKV file exceeds maximum size of {max_bytes} bytes"
            )
        id_pre = _stat_identity_from_stat_result(st_pre)
        chunks = bytearray()
        with os.fdopen(fd, "rb", closefd=False) as f:
            while True:
                chunk = f.read(256 * 1024)
                if not chunk:
                    break
                if len(chunks) + len(chunk) > max_bytes:
                    raise MongrelKvCodecError(
                        f"MongrelKV file exceeds maximum size of {max_bytes} bytes"
                    )
                chunks.extend(chunk)
        data = bytes(chunks)
        st_post = os.fstat(fd)
        if stat.S_ISREG(st_post.st_mode):
            id_post = _stat_identity_from_stat_result(st_post)
            if id_pre == id_post and len(data) == id_post.size:
                file_id = id_post
        return data, file_id
    finally:
        os.close(fd)


def _read_confined_leaf(
    parent_fd: int,
    leaf_name: str,
    *,
    max_bytes: int,
    label: str,
    optional: bool = False,
) -> bytes | None:
    """Open leaf from pinned `parent_fd` via O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC, fstat S_ISREG, bounded read."""
    data, _ = _read_confined_leaf_with_id(
        parent_fd, leaf_name, max_bytes=max_bytes, label=label, optional=optional
    )
    return data


def resolve_allowlisted_path(
    allowed_dir: str,
    raw_path: str,
    *,
    allowed_extensions: frozenset[str] = ALLOWED_PAGE_EXTENSIONS,
) -> str:
    """Validate relative `raw_path` inside `allowed_dir` via descriptor-pinned openat(O_NOFOLLOW)."""
    parent_fd, leaf, display_path = _open_confined_parent_dirfd(allowed_dir, raw_path)
    try:
        ext = os.path.splitext(leaf)[1].lower()
        if ext not in allowed_extensions:
            raise MongrelKvSecurityError(
                f"MongrelKV file extension {ext!r} is not allowed "
                f"(permitted: {sorted(allowed_extensions)})"
            )
        _, _, leaf_flags = _require_posix_confinement_flags()
        try:
            fd = os.open(leaf, leaf_flags, dir_fd=parent_fd)
        except OSError as exc:
            if exc.errno in _CLIENT_PATH_ERRNOS or exc.errno == errno.EACCES:
                raise MongrelKvSecurityError(
                    f"cannot open MongrelKV file {leaf!r}: {exc.strerror}"
                ) from exc
            raise
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise MongrelKvSecurityError(
                    f"MongrelKV path is not a regular file: {leaf!r}"
                )
        finally:
            os.close(fd)
        return display_path
    finally:
        os.close(parent_fd)


def _stat_allowlisted_file(
    allowed_dir: str,
    raw_path: str,
    *,
    max_bytes: int | None = None,
    allowed_extensions: frozenset[str] = ALLOWED_PAGE_EXTENSIONS,
) -> tuple[str, _FileStatIdentity]:
    """Confine and stat a regular file inside `allowed_dir` via O_NOFOLLOW/follow_symlinks=False."""
    eff_max_bytes = resolve_max_blob_bytes(max_bytes)
    parent_fd, leaf, display_path = _open_confined_parent_dirfd(allowed_dir, raw_path)
    try:
        ext = os.path.splitext(leaf)[1].lower()
        if ext not in allowed_extensions:
            raise MongrelKvSecurityError(
                f"MongrelKV file extension {ext!r} is not allowed "
                f"(permitted: {sorted(allowed_extensions)})"
            )
        file_id = _stat_confined_leaf(
            parent_fd, leaf, max_bytes=eff_max_bytes, label=leaf, optional=False
        )
        assert file_id is not None
        return display_path, file_id
    finally:
        os.close(parent_fd)


def _read_allowlisted_file_with_id(
    allowed_dir: str,
    raw_path: str,
    *,
    max_bytes: int | None = None,
    allowed_extensions: frozenset[str] = ALLOWED_PAGE_EXTENSIONS,
) -> tuple[str, bytes, _FileStatIdentity | None]:
    """Read a regular file inside `allowed_dir` via descriptor-pinned O_NOFOLLOW with pre/post `fstat`."""
    eff_max_bytes = resolve_max_blob_bytes(max_bytes)
    parent_fd, leaf, display_path = _open_confined_parent_dirfd(allowed_dir, raw_path)
    try:
        ext = os.path.splitext(leaf)[1].lower()
        if ext not in allowed_extensions:
            raise MongrelKvSecurityError(
                f"MongrelKV file extension {ext!r} is not allowed "
                f"(permitted: {sorted(allowed_extensions)})"
            )
        data, file_id = _read_confined_leaf_with_id(
            parent_fd, leaf, max_bytes=eff_max_bytes, label=leaf, optional=False
        )
        assert data is not None
        return display_path, data, file_id
    finally:
        os.close(parent_fd)


def read_allowlisted_file(
    allowed_dir: str,
    raw_path: str,
    *,
    max_bytes: int | None = None,
    allowed_extensions: frozenset[str] = ALLOWED_PAGE_EXTENSIONS,
) -> tuple[str, bytes]:
    """Read a regular file strictly inside ``allowed_dir`` via descriptor-pinned O_NOFOLLOW."""
    display_path, data, _ = _read_allowlisted_file_with_id(
        allowed_dir,
        raw_path,
        max_bytes=max_bytes,
        allowed_extensions=allowed_extensions,
    )
    return display_path, data


EMPTY_SYSTEM_PROMPT_SHA256 = hashlib.sha256(b"").hexdigest()


def compute_chat_system_prompt_sha256(messages: Sequence[Any]) -> str:
    """Compute SHA-256 hex digest of the effective system prompt in OpenAI chat messages.

    Concatenates all ``role == "system"`` (and ``"developer"``) message text contents
    with ``\\n``; returns ``sha256(b"")`` when no system message is present so pages
    bound to a non-empty system prompt fail closed instead of silently skipping checks.
    Non-text content blocks inside a system message fail closed.
    """
    parts: list[str] = []
    for msg in messages:
        if isinstance(msg, Mapping):
            role = msg.get("role")
            content = msg.get("content")
        else:
            role = msg.role
            content = msg.content
        if role not in ("system", "developer"):
            continue
        if content is None:
            continue
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, (list, tuple)):
            sub: list[str] = []
            for block in content:
                if isinstance(block, Mapping):
                    btype = block.get("type")
                    btext = block.get("text")
                else:
                    btype = block.type
                    btext = block.text if btype == "text" else None
                if btype != "text" or not isinstance(btext, str):
                    raise MongrelKvSecurityError(
                        "MongrelKV chat requests reject non-text content in system/developer messages"
                    )
                sub.append(btext)
            parts.append("".join(sub))
        else:
            raise MongrelKvSecurityError(
                "MongrelKV chat requests require string or text-part system message content"
            )
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def _try_load_optional_json_in_dir(
    allowed_dir: str, rel_path: str
) -> dict[str, Any] | None:
    """Read an optional JSON file inside `allowed_dir` via descriptor-pinned openat(O_NOFOLLOW)."""
    parent_fd, leaf, _ = _open_confined_parent_dirfd(allowed_dir, rel_path)
    try:
        ext = os.path.splitext(leaf)[1].lower()
        if ext not in ALLOWED_MANIFEST_EXTENSIONS:
            raise MongrelKvSecurityError(
                f"MongrelKV manifest extension {ext!r} is not allowed"
            )
        data = _read_confined_leaf(
            parent_fd,
            leaf,
            max_bytes=MAX_MANIFEST_BYTES,
            label=leaf,
            optional=True,
        )
    finally:
        os.close(parent_fd)
    if data is None:
        return None
    return parse_strict_json_object(data, label=leaf)


def _verify_manifest_and_metadata(
    *,
    policy: MongrelKvPolicy,
    parent_fd: int,
    page_leaf: str,
    raw_blob: bytes,
    blob_sha256: str,
    blob_crc32: int,
    page_kind: str,
    parsed_page: MongrelKvPage | Qwen4StatePage | CascadeStatePage,
    spec: Mapping[str, Any],
    observed_system_prompt_sha256: str | None = None,
) -> tuple[str | None, str | None, int]:
    """Verify CRC32, SHA-256, closed manifest, HMAC, .raw binding, system_prompt, and provenance.

    Returns `(manifest_sys_sha, manifest_base_fp, captured_token_origin)`.
    """
    # 1. Explicit request-level CRC32 / SHA-256 integrity checks.
    req_crc = spec.get("expected_crc32")
    if req_crc is not None:
        if isinstance(req_crc, bool) or not isinstance(req_crc, int):
            raise MongrelKvSecurityError(
                "expected_crc32 must be an unsigned 32-bit integer"
            )
        if (req_crc & 0xFFFFFFFF) != blob_crc32 or req_crc < 0 or req_crc > 0xFFFFFFFF:
            raise MongrelKvSecurityError(
                f"MongrelKV CRC32 mismatch: got 0x{blob_crc32:08x}, expected 0x{req_crc & 0xFFFFFFFF:08x}"
            )

    req_sha = spec.get("expected_sha256")
    if req_sha is not None:
        exp_sha = _normalize_strict_hex64(req_sha, "expected_sha256")
        if not hmac.compare_digest(blob_sha256, exp_sha):
            raise MongrelKvSecurityError(
                f"MongrelKV SHA-256 mismatch: got {blob_sha256}, expected {exp_sha}"
            )

    # 2. Load optional sidecar manifest from the SAME pinned parent_fd (TOCTOU-free)
    #    or via explicit confined manifest_path.
    manifest: dict[str, Any] | None = None
    explicit_manifest = spec.get("manifest_path")
    leaf_stem = os.path.splitext(page_leaf)[0]
    if explicit_manifest is not None:
        _, m_bytes = read_allowlisted_file(
            policy.allowed_dir,
            explicit_manifest,
            max_bytes=MAX_MANIFEST_BYTES,
            allowed_extensions=ALLOWED_MANIFEST_EXTENSIONS,
        )
        manifest = parse_strict_json_object(m_bytes, label=str(explicit_manifest))
    else:
        m_bytes_opt = _read_confined_leaf(
            parent_fd,
            f"{leaf_stem}.manifest.json",
            max_bytes=MAX_MANIFEST_BYTES,
            label=f"{leaf_stem}.manifest.json",
            optional=True,
        )
        if m_bytes_opt is None:
            m_bytes_opt = _read_confined_leaf(
                parent_fd,
                f"{page_leaf}.manifest.json",
                max_bytes=MAX_MANIFEST_BYTES,
                label=f"{page_leaf}.manifest.json",
                optional=True,
            )
        if m_bytes_opt is not None:
            manifest = parse_strict_json_object(
                m_bytes_opt, label=f"{leaf_stem}.manifest.json"
            )

    need_manifest_auth = (
        policy.require_manifest
        or policy.hmac_key is not None
        or policy.require_checksum
    )
    if need_manifest_auth and manifest is None:
        raise MongrelKvSecurityError(
            "MongrelKV sidecar manifest is required by security policy but absent"
        )

    # 3. Verify sidecar manifest schema, HMAC, .raw binding, & structural metadata.
    manifest_sys_sha: str | None = None
    manifest_base_fp: str | None = None
    manifest_is_folded: bool | None = None
    manifest_model_fp: str | None = None
    manifest_tok_fp: str | None = None
    manifest_adapter_fp: str | None = None
    captured_token_origin = 0

    if manifest is not None:
        _validate_closed_manifest_schema(manifest)
        if policy.hmac_key is not None:
            verify_manifest_hmac(manifest, policy.hmac_key)
        if manifest.get("enable_thinking") not in (None, False):
            raise MongrelKvSecurityError(
                "MongrelKV manifest enable_thinking must be false or omitted (fail closed)"
            )
        if manifest.get("captured_token_origin") is not None:
            captured_token_origin = int(manifest["captured_token_origin"])

        ch_raw = manifest["content_hash"]
        chk_raw = manifest["checksum"]
        has_ch = bool(ch_raw.strip())
        has_chk = bool(chk_raw.strip())
        if (policy.hmac_key is not None or policy.require_checksum) and (
            not has_ch or not has_chk
        ):
            raise MongrelKvSecurityError(
                "Authenticated / checksum-required manifest must bind non-empty content_hash and checksum"
            )
        if has_ch or has_chk:
            raw_sidecar = _read_confined_leaf(
                parent_fd,
                f"{leaf_stem}.raw",
                max_bytes=resolve_max_blob_bytes(),
                label=f"{leaf_stem}.raw",
                optional=True,
            )
            if raw_sidecar is None:
                raise MongrelKvSecurityError(
                    "MongrelKV manifest declares checksum/content_hash but companion .raw sidecar is missing"
                )
            # Hash raw_sidecar once and clone digest state for combined checksum.
            h_raw = hashlib.sha256(raw_sidecar)
            if has_ch:
                exp_raw_h = _normalize_strict_hex64(ch_raw, "manifest.content_hash")
                if not hmac.compare_digest(h_raw.hexdigest(), exp_raw_h):
                    raise MongrelKvSecurityError(
                        "MongrelKV sidecar .raw content_hash mismatch"
                    )
            if has_chk:
                exp_comb = _normalize_strict_hex64(chk_raw, "manifest.checksum")
                h_comb = h_raw.copy()
                h_comb.update(b"\x01")
                h_comb.update(raw_blob)
                if not hmac.compare_digest(h_comb.hexdigest(), exp_comb):
                    raise MongrelKvSecurityError(
                        "MongrelKV combined payload checksum mismatch"
                    )

        if manifest.get("system_prompt_sha256") is not None:
            manifest_sys_sha = _normalize_strict_hex64(
                manifest["system_prompt_sha256"], "manifest.system_prompt_sha256"
            )
        if manifest.get("base_fingerprint") is not None:
            manifest_base_fp, manifest_is_folded = _extract_base_fingerprint_provenance(
                manifest["base_fingerprint"],
                source="manifest.base_fingerprint",
                require_schema=False,
            )
        if manifest["model_fingerprint"].strip():
            manifest_model_fp = _normalize_hex_digest(
                manifest["model_fingerprint"], "manifest.model_fingerprint"
            )
        if manifest["tokenizer_fingerprint"].strip():
            manifest_tok_fp = _normalize_hex_digest(
                manifest["tokenizer_fingerprint"], "manifest.tokenizer_fingerprint"
            )
        if (
            manifest["adapter_fingerprint"] is not None
            and manifest["adapter_fingerprint"].strip()
        ):
            manifest_adapter_fp = _normalize_hex_digest(
                manifest["adapter_fingerprint"], "manifest.adapter_fingerprint"
            )

        if page_kind == "mkkv":
            assert isinstance(parsed_page, MongrelKvPage)
            rep_k = manifest["representation_kind"]
            if rep_k and rep_k != "mongrel_kv":
                raise MongrelKvSecurityError(
                    f"MongrelKV manifest representation_kind {rep_k!r} != 'mongrel_kv'"
                )
            if manifest["layer_set"]:
                if tuple(manifest["layer_set"]) != parsed_page.layer_ids:
                    raise MongrelKvSecurityError(
                        "MongrelKV manifest layer_set does not match binary page layers"
                    )
            allowed_quant_labels = {
                "bf16": ("none", "bf16"),
                "int8_g32": ("int8_g32",),
                "int4_g32": ("int4_g32",),
                "mixed_v2": ("mixed_v2",),
            }[parsed_page.quant]
            allowed_dtype_labels = {
                "bf16": ("bf16",),
                "int8_g32": ("int8", "int8_g32"),
                "int4_g32": ("int4", "int4_g32"),
                "mixed_v2": ("mixed_v2",),
            }[parsed_page.quant]
            mq = manifest["quantization"]
            if mq and mq not in allowed_quant_labels:
                raise MongrelKvSecurityError(
                    f"MongrelKV manifest quantization {mq!r} incompatible with binary quant {parsed_page.quant!r}"
                )
            md = manifest["dtype"]
            if md and md not in allowed_dtype_labels:
                raise MongrelKvSecurityError(
                    f"MongrelKV manifest dtype {md!r} incompatible with binary quant {parsed_page.quant!r}"
                )
            if manifest["shape"]:
                m_shape = manifest["shape"]
                if len(m_shape) != 3:
                    raise MongrelKvSecurityError(
                        f"MongrelKV manifest shape {m_shape!r} must be a 3-element integer list"
                    )
                canonical_page_shape = (
                    len(parsed_page.layers),
                    parsed_page.n_tokens,
                    parsed_page.n_kv_heads,
                )
                layer_hds = {layer.head_dim for layer in parsed_page.layers}
                matches_canonical = tuple(m_shape) == canonical_page_shape
                matches_tensor = (
                    m_shape[0] == parsed_page.n_tokens
                    and m_shape[1] == parsed_page.n_kv_heads
                    and m_shape[2] in layer_hds
                )
                if not (matches_canonical or matches_tensor):
                    raise MongrelKvSecurityError(
                        f"MongrelKV manifest shape {m_shape!r} mismatches binary "
                        f"page shape {list(canonical_page_shape)!r}"
                    )
        else:
            assert isinstance(parsed_page, (Qwen4StatePage, CascadeStatePage))
            if captured_token_origin != 0:
                raise MongrelKvSecurityError(
                    f"Hybrid manifest captured_token_origin must be 0, got {captured_token_origin}"
                )
            env = parsed_page.envelope
            exp_rep = (
                "qwen4_hybrid_state"
                if isinstance(parsed_page, Qwen4StatePage)
                else "cascade_hybrid_state"
            )
            rep_k = manifest["representation_kind"]
            if rep_k and rep_k != exp_rep:
                raise MongrelKvSecurityError(
                    f"hybrid manifest representation_kind {rep_k!r} != {exp_rep!r}"
                )
            if manifest.get("family") is not None and manifest["family"] != env.family:
                raise MongrelKvSecurityError(
                    f"hybrid manifest family {manifest['family']!r} != binary {env.family!r}"
                )
            if manifest.get("n_pos") is not None and manifest["n_pos"] != env.n_pos:
                raise MongrelKvSecurityError(
                    f"hybrid manifest n_pos {manifest['n_pos']} != binary {env.n_pos}"
                )
            if manifest.get("tmax") is not None and manifest["tmax"] != env.tmax:
                raise MongrelKvSecurityError(
                    f"hybrid manifest tmax {manifest['tmax']} != binary {env.tmax}"
                )
            if manifest.get("prefix_token_sha256") is not None:
                m_psha = _normalize_strict_hex64(
                    manifest["prefix_token_sha256"], "manifest.prefix_token_sha256"
                )
                if not hmac.compare_digest(env.prefix_token_sha256.hex(), m_psha):
                    raise MongrelKvSecurityError(
                        "hybrid manifest prefix_token_sha256 mismatches binary envelope"
                    )
            for fname, m_val, b_bytes in (
                ("model_fingerprint", manifest_model_fp, env.model_fingerprint),
                ("tokenizer_fingerprint", manifest_tok_fp, env.tokenizer_fingerprint),
                ("adapter_fingerprint", manifest_adapter_fp, env.adapter_fingerprint),
            ):
                if m_val is not None and not hmac.compare_digest(b_bytes.hex(), m_val):
                    raise MongrelKvSecurityError(
                        f"hybrid manifest {fname} mismatches binary envelope"
                    )

    # 4. Resolve expected values (request params may only tighten server policy, never downgrade).
    def _spec_alias(
        primary: str, alias: str, label: str, *, strict_hex: bool = False
    ) -> str | None:
        v1 = spec.get(primary)
        v2 = spec.get(alias)
        norm_fn = _normalize_strict_hex64 if strict_hex else _normalize_hex_digest
        n1 = norm_fn(v1, label) if v1 is not None else None
        n2 = norm_fn(v2, label) if v2 is not None else None
        if n1 is not None and n2 is not None and not hmac.compare_digest(n1, n2):
            raise MongrelKvSecurityError(
                f"conflicting {primary!r} and {alias!r} values on request spec"
            )
        return n1 if n1 is not None else n2

    def _resolve_expected(
        policy_val: str | None,
        req_val: str | None,
        label: str,
        *,
        strict_hex: bool = False,
    ) -> str | None:
        norm_fn = _normalize_strict_hex64 if strict_hex else _normalize_hex_digest
        p_norm = norm_fn(policy_val, label) if policy_val is not None else None
        r_norm = norm_fn(req_val, label) if req_val is not None else None
        if (
            p_norm is not None
            and r_norm is not None
            and not hmac.compare_digest(p_norm, r_norm)
        ):
            raise MongrelKvSecurityError(
                f"request {label} conflicts with server-configured {label}"
            )
        return p_norm if p_norm is not None else r_norm

    exp_sys = _resolve_expected(
        policy.expected_system_prompt_sha256,
        _spec_alias(
            "expected_system_prompt_sha256",
            "system_prompt_sha256",
            "system_prompt_sha256",
            strict_hex=True,
        ),
        "system_prompt_sha256",
        strict_hex=True,
    )
    exp_base = _resolve_expected(
        policy.expected_base_fingerprint,
        _spec_alias(
            "expected_base_fingerprint",
            "base_fingerprint",
            "base_fingerprint",
            strict_hex=True,
        ),
        "base_fingerprint",
        strict_hex=True,
    )
    exp_model = _resolve_expected(
        policy.expected_model_fingerprint,
        _spec_alias(
            "expected_model_fingerprint", "model_fingerprint", "model_fingerprint"
        ),
        "model_fingerprint",
    )
    exp_tok = _resolve_expected(
        policy.expected_tokenizer_fingerprint,
        _spec_alias(
            "expected_tokenizer_fingerprint",
            "tokenizer_fingerprint",
            "tokenizer_fingerprint",
        ),
        "tokenizer_fingerprint",
    )
    exp_adapter = _resolve_expected(
        policy.expected_adapter_fingerprint,
        _spec_alias(
            "expected_adapter_fingerprint", "adapter_fingerprint", "adapter_fingerprint"
        ),
        "adapter_fingerprint",
    )
    exp_prefix_sha = _spec_alias(
        "expected_prefix_token_sha256",
        "prefix_token_sha256",
        "prefix_token_sha256",
        strict_hex=True,
    )

    # 5. Enforce system_prompt_sha256, base_fingerprint (strict identity separation!), and fold state.
    obs_sys = (
        _normalize_strict_hex64(
            observed_system_prompt_sha256, "observed_system_prompt_sha256"
        )
        if observed_system_prompt_sha256 is not None
        else None
    )
    if exp_sys is not None:
        if manifest_sys_sha is None or not hmac.compare_digest(
            manifest_sys_sha, exp_sys
        ):
            raise MongrelKvSecurityError(
                "MongrelKV page system_prompt_sha256 missing or mismatched"
            )
        if obs_sys is not None and not hmac.compare_digest(obs_sys, exp_sys):
            raise MongrelKvSecurityError(
                "request chat system prompt conflicts with expected system_prompt_sha256"
            )
    if (
        obs_sys is not None
        and manifest_sys_sha is not None
        and not hmac.compare_digest(manifest_sys_sha, obs_sys)
    ):
        raise MongrelKvSecurityError(
            "request chat system prompt does not match page manifest system_prompt_sha256"
        )
    # Strict identity separation (spec/SECURITY.md §2.2): NEVER fall back to model_fingerprint!
    if exp_base is not None:
        if manifest_base_fp is None or not hmac.compare_digest(
            manifest_base_fp, exp_base
        ):
            raise MongrelKvSecurityError(
                "MongrelKV page base_fingerprint missing or mismatched"
            )
    if policy.expected_is_oscar_rv_folded is not None:
        if (
            manifest_is_folded is None
            or manifest_is_folded is not policy.expected_is_oscar_rv_folded
        ):
            raise MongrelKvSecurityError(
                "MongrelKV page base_fingerprint.is_oscar_rv_folded missing or mismatched"
            )

    # 6. Enforce model/tokenizer/adapter fingerprints on both manifest and hybrid binary envelope.
    # Under strict_fingerprints, expected model & tokenizer fingerprints MUST be pinned by
    # server policy (never satisfied solely by an untrusted client request spec) and non-zero.
    if policy.strict_fingerprints:
        if (
            policy.expected_model_fingerprint is None
            or policy.expected_tokenizer_fingerprint is None
        ):
            raise MongrelKvSecurityError(
                "strict_fingerprints requires server-configured "
                "--mongrel-kv-expected-model-fingerprint and "
                "--mongrel-kv-expected-tokenizer-fingerprint"
            )
        zero_hex64 = "0" * (HYBRID_FINGERPRINT_BYTES * 2)
        if exp_model is None or hmac.compare_digest(exp_model, zero_hex64):
            raise MongrelKvSecurityError(
                "strict_fingerprints forbids missing or all-zero model_fingerprint"
            )
        if exp_tok is None or hmac.compare_digest(exp_tok, zero_hex64):
            raise MongrelKvSecurityError(
                "strict_fingerprints forbids missing or all-zero tokenizer_fingerprint"
            )

    if isinstance(parsed_page, (Qwen4StatePage, CascadeStatePage)):
        parsed_page.envelope.verify_fingerprints(
            expected_model=exp_model,
            expected_tokenizer=exp_tok,
            expected_adapter=exp_adapter,
            expected_prefix_token_sha256=exp_prefix_sha,
            strict=policy.strict_fingerprints,
        )
    else:
        if exp_model is not None and (
            manifest_model_fp is None
            or not hmac.compare_digest(manifest_model_fp, exp_model)
        ):
            raise MongrelKvSecurityError(
                "MKKV page model_fingerprint missing or mismatched"
            )
        if exp_tok is not None and (
            manifest_tok_fp is None or not hmac.compare_digest(manifest_tok_fp, exp_tok)
        ):
            raise MongrelKvSecurityError(
                "MKKV page tokenizer_fingerprint missing or mismatched"
            )
        if exp_adapter is not None and (
            manifest_adapter_fp is None
            or not hmac.compare_digest(manifest_adapter_fp, exp_adapter)
        ):
            raise MongrelKvSecurityError(
                "MKKV page adapter_fingerprint missing or mismatched"
            )

    return manifest_sys_sha, manifest_base_fp, captured_token_origin


def compute_prefix_cache_isolation_salt(
    tenant_id: str,
    page_sha256s: Sequence[str],
    *,
    system_prompt_sha256: str | None = None,
    base_fingerprint: str | None = None,
    pos_offset: int = 0,
) -> str:
    """Compute the exact `spec/SECURITY.md §5` cross-language prefix-cache isolation salt."""
    if not isinstance(tenant_id, str) or "\x00" in tenant_id:
        raise MongrelKvSecurityError(
            "cache salt tenant_id must be a string without NUL bytes"
        )
    if (
        isinstance(pos_offset, bool)
        or not isinstance(pos_offset, int)
        or pos_offset < 0
        or pos_offset > 0xFFFFFFFF
    ):
        raise MongrelKvCodecError(
            f"cache salt pos_offset must be uint32 (0..=4294967295), got {pos_offset!r}"
        )
    norm_sys = ""
    if system_prompt_sha256 is not None:
        if not isinstance(system_prompt_sha256, str) or "\x00" in system_prompt_sha256:
            raise MongrelKvSecurityError(
                "cache salt system_prompt_sha256 must be a string without NUL bytes"
            )
        norm_sys = system_prompt_sha256.strip().lower()
    norm_bfp = ""
    if base_fingerprint is not None:
        if not isinstance(base_fingerprint, str) or "\x00" in base_fingerprint:
            raise MongrelKvSecurityError(
                "cache salt base_fingerprint must be a string without NUL bytes"
            )
        norm_bfp = base_fingerprint.strip().lower()
    h = hashlib.sha256()
    h.update(b"mongrelkv:salt_v1:")
    h.update(tenant_id.encode("utf-8"))
    h.update(b"\x00")
    h.update(struct.pack("<I", pos_offset))
    h.update(b"\x00")
    h.update(norm_sys.encode("utf-8"))
    h.update(b"\x00")
    h.update(norm_bfp.encode("utf-8"))
    for sha in page_sha256s:
        if not isinstance(sha, str) or "\x00" in sha:
            raise MongrelKvSecurityError(
                "cache salt page_sha256 must be a string without NUL bytes"
            )
        h.update(b"\x00")
        h.update(sha.strip().lower().encode("utf-8"))
    return f"{MONGRELKV_CACHE_NAMESPACE}{h.hexdigest()}"


def escape_standard_cache_salt(salt: str) -> str:
    """Escape any standard request `cache_salt` attempting to spoof `mongrelkv:`."""
    if salt.startswith(MONGRELKV_CACHE_NAMESPACE):
        return f"{STANDARD_SALT_ESCAPE_PREFIX}{salt}"
    return salt


def compute_mongrelkv_radix_salt(
    *,
    pages: Sequence[VerifiedMongrelKvPage],
    user_cache_salt: str | None = None,
    tenant_id: str | None = None,
    system_prompt_sha256: str | None = None,
    base_fingerprint: str | None = None,
) -> str:
    """Compute a deterministic, unforgeable `spec/SECURITY.md §5` ``RadixCache`` isolation salt."""
    if user_cache_salt is not None and (
        not isinstance(user_cache_salt, str) or "\x00" in user_cache_salt
    ):
        raise MongrelKvSecurityError(
            "user_cache_salt must be a string without NUL bytes"
        )
    if tenant_id is not None and (
        not isinstance(tenant_id, str) or "\x00" in tenant_id
    ):
        raise MongrelKvSecurityError("tenant_id must be a string without NUL bytes")
    eff_tenant = tenant_id or ""
    if user_cache_salt:
        eff_tenant = f"{eff_tenant}|salt:{user_cache_salt}"
    first_offset = int(pages[0].pos_offset) if pages else 0
    return compute_prefix_cache_isolation_salt(
        eff_tenant,
        [p.sha256 for p in pages],
        system_prompt_sha256=system_prompt_sha256,
        base_fingerprint=base_fingerprint,
        pos_offset=first_offset,
    )


def validate_mongrel_kv_request_constraints(
    *,
    has_multimodal: bool = False,
    chat_template_kwargs: Mapping[str, Any] | None = None,
    reasoning_effort: Any = None,
    thinking: Any = None,
    thinking_budget: Any = None,
    require_reasoning: bool = False,
    speculative_algorithm: Any = None,
) -> None:
    """Fail closed on thinking/reasoning, multimodal inputs, or speculative decoding."""
    if has_multimodal:
        raise MongrelKvSecurityError(
            "MongrelKV requests reject multimodal inputs (image/video/audio)"
        )
    if speculative_algorithm is not None and str(speculative_algorithm).upper() not in (
        "",
        "NONE",
    ):
        raise MongrelKvInjectionError(
            f"MongrelKV page injection is unsupported while speculative decoding "
            f"({speculative_algorithm}) is active"
        )
    if require_reasoning:
        raise MongrelKvSecurityError(
            "MongrelKV requests forbid reasoning/thinking mode (enable_thinking must be false)"
        )
    if thinking_budget is not None and (
        isinstance(thinking_budget, bool) or thinking_budget != 0
    ):
        raise MongrelKvSecurityError(
            f"MongrelKV requests forbid thinking_budget={thinking_budget!r}"
        )
    if reasoning_effort is not None:
        eff_norm = (
            reasoning_effort.strip().lower()
            if isinstance(reasoning_effort, str)
            else reasoning_effort
        )
        if eff_norm not in ("none", "off", 0, 0.0):
            raise MongrelKvSecurityError(
                f"MongrelKV requests forbid reasoning_effort={reasoning_effort!r}"
            )
    if thinking is not None:
        if isinstance(thinking, Mapping):
            t_type = thinking.get("type")
            t_budget = thinking.get("budget_tokens")
            t_effort = thinking.get("effort")
            t_effort_norm = (
                t_effort.strip().lower() if isinstance(t_effort, str) else t_effort
            )
            if (
                t_type not in ("disabled", None)
                or (
                    t_budget is not None
                    and (isinstance(t_budget, bool) or t_budget != 0)
                )
                or (
                    t_effort is not None
                    and t_effort_norm not in ("none", "off", 0, 0.0)
                )
            ):
                raise MongrelKvSecurityError(
                    f"MongrelKV requests forbid thinking={thinking!r}"
                )
        elif thinking is not False:
            raise MongrelKvSecurityError(
                f"MongrelKV requests forbid thinking={thinking!r}"
            )
    if chat_template_kwargs is not None:
        if not isinstance(chat_template_kwargs, Mapping):
            raise MongrelKvSecurityError(
                "chat_template_kwargs must be a mapping on MongrelKV requests"
            )
        for key in ("enable_thinking", "thinking"):
            if key in chat_template_kwargs:
                val = chat_template_kwargs[key]
                if val is not False and val is not None:
                    raise MongrelKvSecurityError(
                        f"MongrelKV requests require chat_template_kwargs[{key!r}] to be false/null, got {val!r}"
                    )
        if "thinking_mode" in chat_template_kwargs:
            tm = chat_template_kwargs["thinking_mode"]
            tm_norm = tm.strip().lower() if isinstance(tm, str) else tm
            if tm is not None and tm_norm not in ("disabled", "none", "off", False):
                raise MongrelKvSecurityError(
                    f"MongrelKV requests forbid chat_template_kwargs['thinking_mode']={tm!r}"
                )
        if "thinking_budget" in chat_template_kwargs:
            tb = chat_template_kwargs["thinking_budget"]
            if tb is not None and (isinstance(tb, bool) or tb != 0):
                raise MongrelKvSecurityError(
                    f"MongrelKV requests forbid chat_template_kwargs['thinking_budget']={tb!r}"
                )
        if "reasoning_effort" in chat_template_kwargs:
            ct_eff = chat_template_kwargs["reasoning_effort"]
            if ct_eff is not None:
                ct_eff_norm = (
                    ct_eff.strip().lower() if isinstance(ct_eff, str) else ct_eff
                )
                if ct_eff_norm not in ("none", "off", 0, 0.0):
                    raise MongrelKvSecurityError(
                        f"MongrelKV requests forbid chat_template_kwargs['reasoning_effort']={ct_eff!r}"
                    )


def describe_mongrel_kv_capabilities(
    *,
    model_config: Any,
    server_args: Any,
    token_to_kv_pool: Any | None = None,
    req_to_token_pool: Any | None = None,
) -> dict[str, Any]:
    """Return read-only MongrelKV capability metadata for `/model_info` (zero secrets/paths)."""
    enabled = getattr(server_args, "enable_mongrel_kv_dir", None) is not None
    hf_text = getattr(model_config, "hf_text_config", None) or getattr(
        model_config, "hf_config", None
    )
    model_type = str(getattr(hf_text, "model_type", "") or "").lower()
    archs = tuple(str(a).lower() for a in (getattr(hf_text, "architectures", ()) or ()))
    supported_formats: list[str] = []
    if token_to_kv_pool is not None:
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
        from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

        if isinstance(token_to_kv_pool, QSATokenToKVPool):
            supported_formats = ["mhsp"]
        elif isinstance(token_to_kv_pool, HybridLinearKVPool):
            supported_formats = ["chsp", "mhsp"]
        else:
            supported_formats = ["mkkv"]
    elif "qwen4" in model_type or any("qwen4" in a for a in archs):
        supported_formats = ["mhsp"]
    elif "nemotron_h" in model_type or any("nemotronh" in a for a in archs):
        supported_formats = ["chsp"]
    else:
        supported_formats = ["mkkv"]

    full_attn_layers = list(getattr(hf_text, "full_attention_layer_ids", ()) or ())
    mamba_layers = list(
        getattr(hf_text, "mamba_layer_ids", ())
        or getattr(hf_text, "linear_layer_ids", ())
        or ()
    )
    short_conv_layers = list(getattr(hf_text, "short_conv_layer_ids", ()) or ())
    # Fall back to canonical HuggingFace config descriptors when explicit *_layer_ids are absent.
    layer_types = getattr(hf_text, "layer_types", None)
    hybrid_pattern = getattr(hf_text, "hybrid_override_pattern", None)
    if not full_attn_layers and not mamba_layers:
        if isinstance(hybrid_pattern, str) and hybrid_pattern:
            full_attn_layers = [
                i for i, ch in enumerate(hybrid_pattern) if ch in ("*", "A")
            ]
            mamba_layers = [i for i, ch in enumerate(hybrid_pattern) if ch == "M"]
        elif isinstance(layer_types, (list, tuple)) and layer_types:
            n_shared = int(getattr(hf_text, "num_kv_shared_layers", 0) or 0)
            n_total = len(layer_types)
            owning_limit = max(0, n_total - n_shared) if n_shared > 0 else n_total
            full_attn_layers = [
                i
                for i, lt in enumerate(layer_types)
                if i < owning_limit
                and str(lt).lower()
                in ("full_attention", "qwen_sparse_attention", "indexed_attention")
            ]
            mamba_layers = [
                i
                for i, lt in enumerate(layer_types)
                if str(lt).lower() in ("linear_attention", "mamba")
            ]
    if not short_conv_layers:
        ple_layer_ids = getattr(hf_text, "ple_layer_ids", None)
        if isinstance(ple_layer_ids, (list, tuple)) and ple_layer_ids:
            short_conv_layers = sorted(
                {int(i) - 1 for i in ple_layer_ids if int(i) > 0}
            )
    base_fp_configured = bool(
        getattr(server_args, "mongrel_kv_expected_base_fingerprint", None)
    )
    if not base_fp_configured:
        model_path = getattr(server_args, "model_path", None)
        if isinstance(model_path, str) and model_path:
            model_dir = os.path.realpath(os.path.expanduser(model_path))
            if os.path.isdir(model_dir):
                try:
                    fp_obj = _try_load_optional_json_in_dir(
                        model_dir, BASE_FINGERPRINT_FILENAME
                    )
                    if fp_obj is not None:
                        _extract_base_fingerprint_provenance(
                            fp_obj,
                            source=BASE_FINGERPRINT_FILENAME,
                            require_schema=True,
                        )
                        base_fp_configured = True
                except MongrelKvError:
                    base_fp_configured = False
    spec_alg = getattr(server_args, "speculative_algorithm", None)
    spec_blocked = spec_alg is not None and str(spec_alg).upper() not in ("", "NONE")
    return {
        "enabled": enabled,
        "supported_formats": supported_formats if enabled and not spec_blocked else [],
        "hmac_required": bool(
            getattr(server_args, "mongrel_kv_hmac_key_file", None)
            or getattr(server_args, "mongrel_kv_hmac_key_env", None)
        ),
        "require_manifest": bool(
            getattr(server_args, "mongrel_kv_require_manifest", False)
        ),
        "require_checksum": bool(
            getattr(server_args, "mongrel_kv_require_checksum", False)
        ),
        "strict_fingerprints": bool(
            getattr(server_args, "mongrel_kv_strict_fingerprints", False)
        ),
        "base_fingerprint_configured": base_fp_configured,
        "speculative_decoding_blocked": spec_blocked,
        "full_attention_layer_ids": full_attn_layers,
        "mamba_layer_ids": mamba_layers,
        "short_conv_layer_ids": short_conv_layers,
    }


_ALLOWED_PAGE_SPEC_KEYS = frozenset(
    {
        "path",
        "manifest_path",
        "pos_offset",
        "captured_token_origin",
        "tenant_id",
        "expected_crc32",
        "expected_sha256",
        "expected_system_prompt_sha256",
        "system_prompt_sha256",
        "expected_base_fingerprint",
        "base_fingerprint",
        "expected_model_fingerprint",
        "model_fingerprint",
        "expected_tokenizer_fingerprint",
        "tokenizer_fingerprint",
        "expected_adapter_fingerprint",
        "adapter_fingerprint",
        "expected_prefix_token_sha256",
        "prefix_token_sha256",
    }
)


def _stat_optional_manifest_id(
    *,
    policy: MongrelKvPolicy,
    parent_fd: int,
    page_leaf: str,
    explicit_manifest: Any,
) -> _FileStatIdentity | None:
    """Stat optional sidecar manifest from pinned `parent_fd` (or allowlisted `explicit_manifest`)."""
    leaf_stem = os.path.splitext(page_leaf)[0]
    if explicit_manifest is not None:
        _, m_id = _stat_allowlisted_file(
            policy.allowed_dir,
            explicit_manifest,
            max_bytes=MAX_MANIFEST_BYTES,
            allowed_extensions=ALLOWED_MANIFEST_EXTENSIONS,
        )
        return m_id
    m_id = _stat_confined_leaf(
        parent_fd,
        f"{leaf_stem}.manifest.json",
        max_bytes=MAX_MANIFEST_BYTES,
        label=f"{leaf_stem}.manifest.json",
        optional=True,
    )
    if m_id is None:
        m_id = _stat_confined_leaf(
            parent_fd,
            f"{page_leaf}.manifest.json",
            max_bytes=MAX_MANIFEST_BYTES,
            label=f"{page_leaf}.manifest.json",
            optional=True,
        )
    return m_id


def _read_optional_manifest_bytes_with_id(
    *,
    policy: MongrelKvPolicy,
    parent_fd: int,
    page_leaf: str,
    explicit_manifest: Any,
) -> tuple[bytes | None, str, _FileStatIdentity | None]:
    """Read optional sidecar manifest bytes with pre/post `fstat` identity."""
    leaf_stem = os.path.splitext(page_leaf)[0]
    if explicit_manifest is not None:
        _, m_bytes, m_id = _read_allowlisted_file_with_id(
            policy.allowed_dir,
            explicit_manifest,
            max_bytes=MAX_MANIFEST_BYTES,
            allowed_extensions=ALLOWED_MANIFEST_EXTENSIONS,
        )
        return m_bytes, str(explicit_manifest), m_id
    m_bytes_opt, m_id = _read_confined_leaf_with_id(
        parent_fd,
        f"{leaf_stem}.manifest.json",
        max_bytes=MAX_MANIFEST_BYTES,
        label=f"{leaf_stem}.manifest.json",
        optional=True,
    )
    if m_bytes_opt is None:
        m_bytes_opt, m_id = _read_confined_leaf_with_id(
            parent_fd,
            f"{page_leaf}.manifest.json",
            max_bytes=MAX_MANIFEST_BYTES,
            label=f"{page_leaf}.manifest.json",
            optional=True,
        )
        return m_bytes_opt, f"{page_leaf}.manifest.json", m_id
    return m_bytes_opt, f"{leaf_stem}.manifest.json", m_id


def _read_optional_manifest_bytes(
    *,
    policy: MongrelKvPolicy,
    parent_fd: int,
    page_leaf: str,
    explicit_manifest: Any,
) -> tuple[bytes | None, str]:
    """Read optional sidecar manifest bytes from the pinned parent_fd (or
    allowlisted explicit_manifest path) without decoding JSON yet."""
    m_bytes, label, _ = _read_optional_manifest_bytes_with_id(
        policy=policy,
        parent_fd=parent_fd,
        page_leaf=page_leaf,
        explicit_manifest=explicit_manifest,
    )
    return m_bytes, label


def _build_verified_page_summary(
    *,
    policy: MongrelKvPolicy,
    parent_fd: int,
    page_leaf: str,
    raw_blob: bytes,
    blob_sha256: str,
    blob_crc32: int,
    manifest_bytes: bytes | None,
    manifest_label: str,
    raw_sidecar_bytes: bytes | None,
    strict_bolt_geometry: bool,
) -> _VerifiedPageSummary:
    """Zero-dequant metadata parse + policy-level manifest/HMAC/.raw
    verification, producing a compact cacheable ``_VerifiedPageSummary``."""
    page_kind, parsed_page = parse_mongrelkv_page_metadata(
        raw_blob,
        strict_bolt_geometry=strict_bolt_geometry,
        precomputed_sha256=blob_sha256,
        precomputed_crc32=blob_crc32,
    )

    manifest: dict[str, Any] | None = (
        parse_strict_json_object(manifest_bytes, label=manifest_label)
        if manifest_bytes is not None
        else None
    )
    need_manifest_auth = (
        policy.require_manifest
        or policy.hmac_key is not None
        or policy.require_checksum
    )
    if need_manifest_auth and manifest is None:
        raise MongrelKvSecurityError(
            "MongrelKV sidecar manifest is required by security policy but absent"
        )

    manifest_sys_sha: str | None = None
    manifest_base_fp: str | None = None
    manifest_is_folded: bool | None = None
    manifest_model_fp: str | None = None
    manifest_tok_fp: str | None = None
    manifest_adapter_fp: str | None = None
    manifest_prefix_sha: str | None = None
    manifest_has_checksum = False
    valid_from_ts: int | None = None
    valid_to_ts: int | None = None
    captured_token_origin = 0

    if manifest is not None:
        _validate_closed_manifest_schema(manifest)
        if policy.hmac_key is not None:
            verify_manifest_hmac(manifest, policy.hmac_key)
        if manifest.get("enable_thinking") not in (None, False):
            raise MongrelKvSecurityError(
                "MongrelKV manifest enable_thinking must be false or omitted (fail closed)"
            )
        if manifest.get("captured_token_origin") is not None:
            captured_token_origin = int(manifest["captured_token_origin"])
        valid_from_ts = int(manifest["valid_from_ts"])
        valid_to_ts = int(manifest["valid_to_ts"])

        ch_raw = manifest["content_hash"]
        chk_raw = manifest["checksum"]
        has_ch = bool(ch_raw.strip())
        has_chk = bool(chk_raw.strip())
        manifest_has_checksum = has_ch and has_chk
        if (policy.hmac_key is not None or policy.require_checksum) and (
            not has_ch or not has_chk
        ):
            raise MongrelKvSecurityError(
                "Authenticated / checksum-required manifest must bind non-empty content_hash and checksum"
            )
        if has_ch or has_chk:
            if raw_sidecar_bytes is None:
                leaf_stem = os.path.splitext(page_leaf)[0]
                raw_sidecar_bytes = _read_confined_leaf(
                    parent_fd,
                    f"{leaf_stem}.raw",
                    max_bytes=resolve_max_blob_bytes(),
                    label=f"{leaf_stem}.raw",
                    optional=True,
                )
            if raw_sidecar_bytes is None:
                raise MongrelKvSecurityError(
                    "MongrelKV manifest declares checksum/content_hash but companion .raw sidecar is missing"
                )
            h_raw = hashlib.sha256(raw_sidecar_bytes)
            if has_ch:
                exp_raw_h = _normalize_strict_hex64(ch_raw, "manifest.content_hash")
                if not hmac.compare_digest(h_raw.hexdigest(), exp_raw_h):
                    raise MongrelKvSecurityError(
                        "MongrelKV sidecar .raw content_hash mismatch"
                    )
            if has_chk:
                exp_comb = _normalize_strict_hex64(chk_raw, "manifest.checksum")
                h_comb = h_raw.copy()
                h_comb.update(b"\x01")
                h_comb.update(raw_blob)
                if not hmac.compare_digest(h_comb.hexdigest(), exp_comb):
                    raise MongrelKvSecurityError(
                        "MongrelKV combined payload checksum mismatch"
                    )

        if manifest.get("system_prompt_sha256") is not None:
            manifest_sys_sha = _normalize_strict_hex64(
                manifest["system_prompt_sha256"], "manifest.system_prompt_sha256"
            )
        if manifest.get("base_fingerprint") is not None:
            manifest_base_fp, manifest_is_folded = _extract_base_fingerprint_provenance(
                manifest["base_fingerprint"],
                source="manifest.base_fingerprint",
                require_schema=False,
            )
        if manifest["model_fingerprint"].strip():
            manifest_model_fp = _normalize_hex_digest(
                manifest["model_fingerprint"], "manifest.model_fingerprint"
            )
        if manifest["tokenizer_fingerprint"].strip():
            manifest_tok_fp = _normalize_hex_digest(
                manifest["tokenizer_fingerprint"], "manifest.tokenizer_fingerprint"
            )
        if (
            manifest["adapter_fingerprint"] is not None
            and manifest["adapter_fingerprint"].strip()
        ):
            manifest_adapter_fp = _normalize_hex_digest(
                manifest["adapter_fingerprint"], "manifest.adapter_fingerprint"
            )
        if manifest.get("prefix_token_sha256") is not None:
            manifest_prefix_sha = _normalize_strict_hex64(
                manifest["prefix_token_sha256"], "manifest.prefix_token_sha256"
            )

        if page_kind == "mkkv":
            assert isinstance(parsed_page, MongrelKvPage)
            rep_k = manifest["representation_kind"]
            if rep_k and rep_k != "mongrel_kv":
                raise MongrelKvSecurityError(
                    f"MongrelKV manifest representation_kind {rep_k!r} != 'mongrel_kv'"
                )
            if manifest["layer_set"]:
                if tuple(manifest["layer_set"]) != parsed_page.layer_ids:
                    raise MongrelKvSecurityError(
                        "MongrelKV manifest layer_set does not match binary page layers"
                    )
            allowed_quant_labels = {
                "bf16": ("none", "bf16"),
                "int8_g32": ("int8_g32",),
                "int4_g32": ("int4_g32",),
                "mixed_v2": ("mixed_v2",),
            }[parsed_page.quant]
            allowed_dtype_labels = {
                "bf16": ("bf16",),
                "int8_g32": ("int8", "int8_g32"),
                "int4_g32": ("int4", "int4_g32"),
                "mixed_v2": ("mixed_v2",),
            }[parsed_page.quant]
            mq = manifest["quantization"]
            if mq and mq not in allowed_quant_labels:
                raise MongrelKvSecurityError(
                    f"MongrelKV manifest quantization {mq!r} incompatible with binary quant {parsed_page.quant!r}"
                )
            md = manifest["dtype"]
            if md and md not in allowed_dtype_labels:
                raise MongrelKvSecurityError(
                    f"MongrelKV manifest dtype {md!r} incompatible with binary quant {parsed_page.quant!r}"
                )
            if manifest["shape"]:
                m_shape = manifest["shape"]
                if len(m_shape) != 3:
                    raise MongrelKvSecurityError(
                        f"MongrelKV manifest shape {m_shape!r} must be a 3-element integer list"
                    )
                canonical_page_shape = (
                    len(parsed_page.layers),
                    parsed_page.n_tokens,
                    parsed_page.n_kv_heads,
                )
                layer_hds = {layer.head_dim for layer in parsed_page.layers}
                matches_canonical = tuple(m_shape) == canonical_page_shape
                matches_tensor = (
                    m_shape[0] == parsed_page.n_tokens
                    and m_shape[1] == parsed_page.n_kv_heads
                    and m_shape[2] in layer_hds
                )
                if not (matches_canonical or matches_tensor):
                    raise MongrelKvSecurityError(
                        f"MongrelKV manifest shape {m_shape!r} mismatches binary "
                        f"page shape {list(canonical_page_shape)!r}"
                    )
        else:
            assert isinstance(parsed_page, (Qwen4StatePage, CascadeStatePage))
            if captured_token_origin != 0:
                raise MongrelKvSecurityError(
                    f"Hybrid manifest captured_token_origin must be 0, got {captured_token_origin}"
                )
            env = parsed_page.envelope
            exp_rep = (
                "qwen4_hybrid_state"
                if isinstance(parsed_page, Qwen4StatePage)
                else "cascade_hybrid_state"
            )
            rep_k = manifest["representation_kind"]
            if rep_k and rep_k != exp_rep:
                raise MongrelKvSecurityError(
                    f"hybrid manifest representation_kind {rep_k!r} != {exp_rep!r}"
                )
            if manifest.get("family") is not None and manifest["family"] != env.family:
                raise MongrelKvSecurityError(
                    f"hybrid manifest family {manifest['family']!r} != binary {env.family!r}"
                )
            if manifest.get("n_pos") is not None and manifest["n_pos"] != env.n_pos:
                raise MongrelKvSecurityError(
                    f"hybrid manifest n_pos {manifest['n_pos']} != binary {env.n_pos}"
                )
            if manifest.get("tmax") is not None and manifest["tmax"] != env.tmax:
                raise MongrelKvSecurityError(
                    f"hybrid manifest tmax {manifest['tmax']} != binary {env.tmax}"
                )
            if manifest_prefix_sha is not None:
                if not hmac.compare_digest(
                    env.prefix_token_sha256.hex(), manifest_prefix_sha
                ):
                    raise MongrelKvSecurityError(
                        "hybrid manifest prefix_token_sha256 mismatches binary envelope"
                    )
            for fname, m_val, b_bytes in (
                ("model_fingerprint", manifest_model_fp, env.model_fingerprint),
                ("tokenizer_fingerprint", manifest_tok_fp, env.tokenizer_fingerprint),
                ("adapter_fingerprint", manifest_adapter_fp, env.adapter_fingerprint),
            ):
                if m_val is not None and not hmac.compare_digest(b_bytes.hex(), m_val):
                    raise MongrelKvSecurityError(
                        f"hybrid manifest {fname} mismatches binary envelope"
                    )

    if isinstance(parsed_page, MongrelKvPage):
        n_tokens = parsed_page.n_tokens
        scope_id: int | None = parsed_page.scope_id
        layer_ids = parsed_page.layer_ids
        has_local = parsed_page.has_local_layers
        env_model_hex = None
        env_tok_hex = None
        env_adapter_hex = None
        env_prefix_hex = None
        tok_hist_le32: bytes | None = None
    else:
        n_tokens = parsed_page.envelope.n_pos
        scope_id = None
        layer_ids = ()
        has_local = False
        env_model_hex = parsed_page.envelope.model_fingerprint.hex()
        env_tok_hex = parsed_page.envelope.tokenizer_fingerprint.hex()
        env_adapter_hex = parsed_page.envelope.adapter_fingerprint.hex()
        env_prefix_hex = parsed_page.envelope.prefix_token_sha256.hex()
        tok_hist_le32 = (
            pack_tok_hist_le32(parsed_page.tok_hist)
            if isinstance(parsed_page, Qwen4StatePage)
            and parsed_page.tok_hist is not None
            else None
        )

    # Exact host metadata byte accounting (F5: packed 4 B/token for MHSP tok_hist)
    est_bytes = (
        512
        + (len(tok_hist_le32) if tok_hist_le32 is not None else 0)
        + len(layer_ids) * 8
    )
    return _VerifiedPageSummary(
        page_kind=page_kind,
        n_tokens=n_tokens,
        scope_id=scope_id,
        layer_ids=layer_ids,
        has_local_layers=has_local,
        has_manifest=(manifest is not None),
        manifest_has_checksum=manifest_has_checksum,
        captured_token_origin=captured_token_origin,
        system_prompt_sha256=manifest_sys_sha,
        base_fingerprint=manifest_base_fp,
        is_oscar_rv_folded=manifest_is_folded,
        model_fingerprint=manifest_model_fp,
        tokenizer_fingerprint=manifest_tok_fp,
        adapter_fingerprint=manifest_adapter_fp,
        prefix_token_sha256=manifest_prefix_sha,
        env_model_fp_hex=env_model_hex,
        env_tokenizer_fp_hex=env_tok_hex,
        env_adapter_fp_hex=env_adapter_hex,
        env_prefix_sha_hex=env_prefix_hex,
        valid_from_ts=valid_from_ts,
        valid_to_ts=valid_to_ts,
        mhsp_tok_hist_le32=tok_hist_le32,
        estimated_bytes=est_bytes,
    )


def _verify_summary_request_constraints(
    summary: _VerifiedPageSummary,
    *,
    policy: MongrelKvPolicy,
    spec: Mapping[str, Any],
    pos_offset: int,
    blob_sha256: str,
    blob_crc32: int,
    observed_system_prompt_sha256: str | None = None,
    prefix_token_ids: Sequence[int] | None = None,
) -> None:
    """Fast per-request security re-enforcement executed on EVERY admission
    (including digest-cache and immutable-snapshot hits)."""
    if (
        prefix_token_ids is not None
        and summary.mhsp_tok_hist_le32 is not None
        and not match_tok_hist_prefix_le32(summary.mhsp_tok_hist_le32, prefix_token_ids)
    ):
        raise MongrelKvSecurityError(
            "MHSP prefix_token_ids do not match page tok_hist prefix"
        )
    # 1. Request-level CRC32 / SHA-256 pins.
    req_crc = spec.get("expected_crc32")
    if req_crc is not None:
        if isinstance(req_crc, bool) or not isinstance(req_crc, int):
            raise MongrelKvSecurityError(
                "expected_crc32 must be an unsigned 32-bit integer"
            )
        if (req_crc & 0xFFFFFFFF) != blob_crc32 or req_crc < 0 or req_crc > 0xFFFFFFFF:
            raise MongrelKvSecurityError(
                f"MongrelKV CRC32 mismatch: got 0x{blob_crc32:08x}, expected 0x{req_crc & 0xFFFFFFFF:08x}"
            )

    req_sha = spec.get("expected_sha256")
    if req_sha is not None:
        exp_sha = _normalize_strict_hex64(req_sha, "expected_sha256")
        if not hmac.compare_digest(blob_sha256, exp_sha):
            raise MongrelKvSecurityError(
                f"MongrelKV SHA-256 mismatch: got {blob_sha256}, expected {exp_sha}"
            )

    # 2. Temporal validity window enforcement when policy.current_unix_ts is set.
    if policy.current_unix_ts is not None and summary.has_manifest:
        now_ts = int(policy.current_unix_ts)
        if summary.valid_from_ts is not None and now_ts < summary.valid_from_ts:
            raise MongrelKvSecurityError(
                f"MongrelKV page not yet valid: current_ts={now_ts} < valid_from_ts={summary.valid_from_ts}"
            )
        if (
            summary.valid_to_ts is not None
            and summary.valid_to_ts > 0
            and now_ts > summary.valid_to_ts
        ):
            raise MongrelKvSecurityError(
                f"MongrelKV page expired: current_ts={now_ts} > valid_to_ts={summary.valid_to_ts}"
            )

    # 3. Resolve expected values (request params may only tighten server policy).
    def _spec_alias(
        primary: str, alias: str, label: str, *, strict_hex: bool = False
    ) -> str | None:
        v1 = spec.get(primary)
        v2 = spec.get(alias)
        norm_fn = _normalize_strict_hex64 if strict_hex else _normalize_hex_digest
        n1 = norm_fn(v1, label) if v1 is not None else None
        n2 = norm_fn(v2, label) if v2 is not None else None
        if n1 is not None and n2 is not None and not hmac.compare_digest(n1, n2):
            raise MongrelKvSecurityError(
                f"conflicting {primary!r} and {alias!r} values on request spec"
            )
        return n1 if n1 is not None else n2

    def _resolve_expected(
        policy_val: str | None,
        req_val: str | None,
        label: str,
        *,
        strict_hex: bool = False,
    ) -> str | None:
        norm_fn = _normalize_strict_hex64 if strict_hex else _normalize_hex_digest
        p_norm = norm_fn(policy_val, label) if policy_val is not None else None
        r_norm = norm_fn(req_val, label) if req_val is not None else None
        if (
            p_norm is not None
            and r_norm is not None
            and not hmac.compare_digest(p_norm, r_norm)
        ):
            raise MongrelKvSecurityError(
                f"request {label} conflicts with server-configured {label}"
            )
        return p_norm if p_norm is not None else r_norm

    exp_sys = _resolve_expected(
        policy.expected_system_prompt_sha256,
        _spec_alias(
            "expected_system_prompt_sha256",
            "system_prompt_sha256",
            "system_prompt_sha256",
            strict_hex=True,
        ),
        "system_prompt_sha256",
        strict_hex=True,
    )
    exp_base = _resolve_expected(
        policy.expected_base_fingerprint,
        _spec_alias(
            "expected_base_fingerprint",
            "base_fingerprint",
            "base_fingerprint",
            strict_hex=True,
        ),
        "base_fingerprint",
        strict_hex=True,
    )
    exp_model = _resolve_expected(
        policy.expected_model_fingerprint,
        _spec_alias(
            "expected_model_fingerprint", "model_fingerprint", "model_fingerprint"
        ),
        "model_fingerprint",
    )
    exp_tok = _resolve_expected(
        policy.expected_tokenizer_fingerprint,
        _spec_alias(
            "expected_tokenizer_fingerprint",
            "tokenizer_fingerprint",
            "tokenizer_fingerprint",
        ),
        "tokenizer_fingerprint",
    )
    exp_adapter = _resolve_expected(
        policy.expected_adapter_fingerprint,
        _spec_alias(
            "expected_adapter_fingerprint", "adapter_fingerprint", "adapter_fingerprint"
        ),
        "adapter_fingerprint",
    )
    exp_prefix_sha = _spec_alias(
        "expected_prefix_token_sha256",
        "prefix_token_sha256",
        "prefix_token_sha256",
        strict_hex=True,
    )

    obs_sys = (
        _normalize_strict_hex64(
            observed_system_prompt_sha256, "observed_system_prompt_sha256"
        )
        if observed_system_prompt_sha256 is not None
        else None
    )
    if exp_sys is not None:
        if summary.system_prompt_sha256 is None or not hmac.compare_digest(
            summary.system_prompt_sha256, exp_sys
        ):
            raise MongrelKvSecurityError(
                "MongrelKV page system_prompt_sha256 missing or mismatched"
            )
        if obs_sys is not None and not hmac.compare_digest(obs_sys, exp_sys):
            raise MongrelKvSecurityError(
                "request chat system prompt conflicts with expected system_prompt_sha256"
            )
    if (
        obs_sys is not None
        and summary.system_prompt_sha256 is not None
        and not hmac.compare_digest(summary.system_prompt_sha256, obs_sys)
    ):
        raise MongrelKvSecurityError(
            "request chat system prompt does not match page manifest system_prompt_sha256"
        )
    if exp_base is not None:
        if summary.base_fingerprint is None or not hmac.compare_digest(
            summary.base_fingerprint, exp_base
        ):
            raise MongrelKvSecurityError(
                "MongrelKV page base_fingerprint missing or mismatched"
            )
    if policy.expected_is_oscar_rv_folded is not None:
        if (
            summary.is_oscar_rv_folded is None
            or summary.is_oscar_rv_folded is not policy.expected_is_oscar_rv_folded
        ):
            raise MongrelKvSecurityError(
                "MongrelKV page base_fingerprint.is_oscar_rv_folded missing or mismatched"
            )

    zero_hex64 = "0" * (HYBRID_FINGERPRINT_BYTES * 2)
    if policy.strict_fingerprints:
        if (
            policy.expected_model_fingerprint is None
            or policy.expected_tokenizer_fingerprint is None
        ):
            raise MongrelKvSecurityError(
                "strict_fingerprints requires server-configured "
                "--mongrel-kv-expected-model-fingerprint and "
                "--mongrel-kv-expected-tokenizer-fingerprint"
            )
        if exp_model is None or hmac.compare_digest(exp_model, zero_hex64):
            raise MongrelKvSecurityError(
                "strict_fingerprints forbids missing or all-zero model_fingerprint"
            )
        if exp_tok is None or hmac.compare_digest(exp_tok, zero_hex64):
            raise MongrelKvSecurityError(
                "strict_fingerprints forbids missing or all-zero tokenizer_fingerprint"
            )

    if summary.page_kind in ("mhsp", "chsp"):
        assert (
            summary.env_model_fp_hex is not None
            and summary.env_tokenizer_fp_hex is not None
            and summary.env_adapter_fp_hex is not None
            and summary.env_prefix_sha_hex is not None
        )
        if policy.strict_fingerprints:
            if hmac.compare_digest(summary.env_model_fp_hex, zero_hex64):
                raise MongrelKvSecurityError(
                    "hybrid page has all-zero model_fingerprint under strict_fingerprints"
                )
            if hmac.compare_digest(summary.env_tokenizer_fp_hex, zero_hex64):
                raise MongrelKvSecurityError(
                    "hybrid page has all-zero tokenizer_fingerprint under strict_fingerprints"
                )
        if exp_model is not None and not hmac.compare_digest(
            summary.env_model_fp_hex, exp_model
        ):
            raise MongrelKvSecurityError(
                f"hybrid page model_fingerprint mismatch: got {summary.env_model_fp_hex}, expected {exp_model}"
            )
        if exp_tok is not None and not hmac.compare_digest(
            summary.env_tokenizer_fp_hex, exp_tok
        ):
            raise MongrelKvSecurityError(
                f"hybrid page tokenizer_fingerprint mismatch: got {summary.env_tokenizer_fp_hex}, expected {exp_tok}"
            )
        if exp_adapter is not None and not hmac.compare_digest(
            summary.env_adapter_fp_hex, exp_adapter
        ):
            raise MongrelKvSecurityError(
                f"hybrid page adapter_fingerprint mismatch: got {summary.env_adapter_fp_hex}, expected {exp_adapter}"
            )
        if exp_prefix_sha is not None and not hmac.compare_digest(
            summary.env_prefix_sha_hex, exp_prefix_sha
        ):
            raise MongrelKvSecurityError(
                f"hybrid page prefix_token_sha256 mismatch: got {summary.env_prefix_sha_hex}, expected {exp_prefix_sha}"
            )
        if pos_offset != 0:
            raise MongrelKvInjectionError(
                f"hybrid-state page ({summary.page_kind}) requires pos_offset == 0, got {pos_offset}"
            )
    else:
        if exp_model is not None and (
            summary.model_fingerprint is None
            or not hmac.compare_digest(summary.model_fingerprint, exp_model)
        ):
            raise MongrelKvSecurityError(
                "MKKV page model_fingerprint missing or mismatched"
            )
        if exp_tok is not None and (
            summary.tokenizer_fingerprint is None
            or not hmac.compare_digest(summary.tokenizer_fingerprint, exp_tok)
        ):
            raise MongrelKvSecurityError(
                "MKKV page tokenizer_fingerprint missing or mismatched"
            )
        if exp_adapter is not None and (
            summary.adapter_fingerprint is None
            or not hmac.compare_digest(summary.adapter_fingerprint, exp_adapter)
        ):
            raise MongrelKvSecurityError(
                "MKKV page adapter_fingerprint missing or mismatched"
            )
        delta_pos = pos_offset - summary.captured_token_origin
        if delta_pos != 0 and summary.has_local_layers:
            scope_name = (
                WIRE_ID_TO_SCOPE.get(summary.scope_id, str(summary.scope_id))
                if summary.scope_id is not None
                else "unknown"
            )
            raise MongrelKvInjectionError(
                f"non-zero RoPE delta ({delta_pos} = {pos_offset} - {summary.captured_token_origin}) "
                f"is unsupported for MKKV scope {scope_name!r} containing local SWA layers"
            )


def load_and_verify_page(
    policy: MongrelKvPolicy,
    raw_spec: str | Mapping[str, Any],
    *,
    default_pos_offset: int = 0,
    strict_bolt_geometry: bool = False,
    observed_system_prompt_sha256: str | None = None,
    prefix_token_ids: Sequence[int] | None = None,
    scheduler_cache: MongrelKvSchedulerCache | None = None,
    hydrated_cache: MongrelKvWorkerCache | None = None,
) -> VerifiedMongrelKvPage:
    """Load, metadata-parse (zero CPU tensor dequant), and verify a single
    allowlisted MongrelKV / MHSP / CHSP page using TOCTOU-safe stat-verified
    path-meta caching (including separate-process ``hydrated_cache=None`` callers),
    digest caching, or opt-in immutable path caching.

    Security contract on the default stat-verified fast path
    (``strict_disk_reverify=False, immutable_page_cache=False``): page-blob reuse
    relies on POSIX stat identity ``(dev, ino, size, mtime_ns, ctime_ns)`` (not
    full-blob re-hashing on warm hits, assuming atomic ``os.replace`` publication
    for updated blobs; set ``strict_disk_reverify=True`` to force full-blob
    SHA-256/CRC32 re-verification on every request), while any present sidecar
    manifest and ``.raw`` file are digest-verified on every stat hit so
    coarse-tick in-place sidecar overwrites cannot cause false pass or false fail.
    Workers independently stat-verify or reload and hash the blob from disk on
    any hydrated-cache miss."""
    if isinstance(raw_spec, str):
        spec: dict[str, Any] = {"path": raw_spec}
    elif isinstance(raw_spec, Mapping):
        spec = dict(raw_spec)
        unknown = sorted(k for k in spec if k not in _ALLOWED_PAGE_SPEC_KEYS)
        if unknown:
            raise MongrelKvSecurityError(
                f"unknown mongrel_kv_page key(s): {', '.join(repr(k) for k in unknown)}"
            )
    else:
        raise MongrelKvSecurityError(
            "mongrel_kv_page entry must be a path string or JSON object"
        )

    raw_path = spec.get("path")
    if not isinstance(raw_path, str):
        raise MongrelKvSecurityError("mongrel_kv_page object requires string 'path'")

    pos_offset = spec.get("pos_offset", default_pos_offset)
    if (
        isinstance(pos_offset, bool)
        or not isinstance(pos_offset, int)
        or pos_offset < 0
    ):
        raise MongrelKvSecurityError(
            f"mongrel_kv_page pos_offset must be a non-negative integer, got {pos_offset!r}"
        )

    spec_captured_origin = spec.get("captured_token_origin")
    if spec_captured_origin is not None and (
        isinstance(spec_captured_origin, bool)
        or not isinstance(spec_captured_origin, int)
        or spec_captured_origin < 0
    ):
        raise MongrelKvSecurityError(
            "mongrel_kv_page captured_token_origin must be a non-negative integer, "
            f"got {spec_captured_origin!r}"
        )

    def _resolve_captured_origin(summary_obj: _VerifiedPageSummary) -> int:
        if spec_captured_origin is None:
            return summary_obj.captured_token_origin
        if (
            summary_obj.has_manifest
            and summary_obj.captured_token_origin != 0
            and summary_obj.captured_token_origin != spec_captured_origin
        ):
            raise MongrelKvSecurityError(
                f"conflicting captured_token_origin: spec={spec_captured_origin}, "
                f"manifest={summary_obj.captured_token_origin}"
            )
        return spec_captured_origin

    tenant_id = spec.get("tenant_id")
    if tenant_id is not None and (
        not isinstance(tenant_id, str) or not tenant_id.strip() or "\x00" in tenant_id
    ):
        raise MongrelKvSecurityError(
            "tenant_id must be a non-empty string without NUL bytes when provided"
        )

    explicit_manifest = spec.get("manifest_path")
    sched_cache = (
        scheduler_cache
        if scheduler_cache is not None
        else _get_default_scheduler_cache(policy)
    )
    policy_dig = policy.policy_digest()
    strict = bool(policy.strict_disk_reverify)
    eff_tenant = tenant_id or ""
    manifest_key = str(explicit_manifest) if explicit_manifest is not None else ""

    # Opt-in immutable snapshot fast path (DISABLED by default).
    if policy.immutable_page_cache and not strict:
        imm_key = (
            eff_tenant,
            raw_path,
            manifest_key,
            policy_dig,
            sched_cache.immutable_generation,
            strict_bolt_geometry,
        )
        snap = sched_cache.get_immutable(imm_key)
        if snap is not None:
            _verify_summary_request_constraints(
                snap.summary,
                policy=policy,
                spec=spec,
                pos_offset=pos_offset,
                blob_sha256=snap.sha256,
                blob_crc32=snap.crc32,
                observed_system_prompt_sha256=observed_system_prompt_sha256,
                prefix_token_ids=prefix_token_ids,
            )
            return VerifiedMongrelKvPage(
                page_kind=snap.summary.page_kind,
                canonical_path=snap.canonical_path,
                pos_offset=pos_offset,
                n_tokens=snap.summary.n_tokens,
                sha256=snap.sha256,
                crc32=snap.crc32,
                scope_id=snap.summary.scope_id,
                system_prompt_sha256=snap.summary.system_prompt_sha256,
                base_fingerprint=snap.summary.base_fingerprint,
                tenant_id=tenant_id,
                rel_path=raw_path,
                captured_token_origin=_resolve_captured_origin(snap.summary),
                layer_ids=snap.summary.layer_ids,
                has_local_layers=snap.summary.has_local_layers,
            )

    # Default TOCTOU-safe path: confined dirfd stat-verified hydrated-first fast path
    # (when !immutable_page_cache and !strict_disk_reverify), falling back to full read + hash.
    meta_epoch_before = sched_cache._path_meta_epoch(eff_tenant)
    parent_fd, leaf, canonical_path = _open_confined_parent_dirfd(
        policy.allowed_dir, raw_path
    )
    read_bundle_id: _BundleStatIdentity | None = None
    try:
        ext = os.path.splitext(leaf)[1].lower()
        if ext not in ALLOWED_PAGE_EXTENSIONS:
            raise MongrelKvSecurityError(
                f"MongrelKV file extension {ext!r} is not allowed "
                f"(permitted: {sorted(ALLOWED_PAGE_EXTENSIONS)})"
            )
        leaf_stem = os.path.splitext(leaf)[0]
        eff_max_blob = resolve_max_blob_bytes()
        if not policy.immutable_page_cache and not strict:
            cur_page_id = _stat_confined_leaf(
                parent_fd,
                leaf,
                max_bytes=eff_max_blob,
                label=leaf,
                optional=False,
            )
            assert cur_page_id is not None
            cur_manifest_id = _stat_optional_manifest_id(
                policy=policy,
                parent_fd=parent_fd,
                page_leaf=leaf,
                explicit_manifest=explicit_manifest,
            )
            cur_raw_id = (
                _stat_confined_leaf(
                    parent_fd,
                    f"{leaf_stem}.raw",
                    max_bytes=eff_max_blob,
                    label=f"{leaf_stem}.raw",
                    optional=True,
                )
                if cur_manifest_id is not None
                else None
            )
            cur_bundle_id = _BundleStatIdentity(
                page=cur_page_id,
                manifest=cur_manifest_id,
                raw_sidecar=cur_raw_id,
            )
            meta_key = (
                eff_tenant,
                canonical_path,
                manifest_key,
                policy_dig,
                strict_bolt_geometry,
            )
            cached_meta = sched_cache.get_path_meta(meta_key)
            if cached_meta is not None:
                if cached_meta.bundle_id != cur_bundle_id:
                    sched_cache.evict_stale_path_meta(meta_key)
                    sched_cache.stat_fast_path_misses += 1
                else:
                    # Verify sidecar manifest and .raw digest bytes on stat hit so
                    # same-tick, same-length in-place sidecar overwrites on
                    # coarse-timer filesystems can never cause false pass or false
                    # fail while still avoiding full multi-hundred-MiB blob reads.
                    # When cur_manifest_id / cur_raw_id is None, bundle_id equality
                    # above already proved absence matched at cache time.
                    sidecars_unchanged = True
                    if cur_manifest_id is not None:
                        cur_m_bytes, _, cur_m_fid = (
                            _read_optional_manifest_bytes_with_id(
                                policy=policy,
                                parent_fd=parent_fd,
                                page_leaf=leaf,
                                explicit_manifest=explicit_manifest,
                            )
                        )
                        if (
                            cur_m_bytes is None
                            or cur_m_fid != cur_manifest_id
                            or not hmac.compare_digest(
                                hashlib.sha256(cur_m_bytes).hexdigest(),
                                cached_meta.manifest_sha256,
                            )
                        ):
                            sidecars_unchanged = False
                    if sidecars_unchanged and cur_raw_id is not None:
                        cur_raw_bytes, cur_raw_fid = _read_confined_leaf_with_id(
                            parent_fd,
                            f"{leaf_stem}.raw",
                            max_bytes=eff_max_blob,
                            label=f"{leaf_stem}.raw",
                            optional=True,
                        )
                        if (
                            cur_raw_bytes is None
                            or cur_raw_fid != cur_raw_id
                            or not hmac.compare_digest(
                                hashlib.sha256(cur_raw_bytes).hexdigest(),
                                cached_meta.raw_sha256,
                            )
                        ):
                            sidecars_unchanged = False
                    if not sidecars_unchanged:
                        sched_cache.evict_stale_path_meta(meta_key)
                        sched_cache.stat_fast_path_misses += 1
                    elif (
                        # Separate-process TokenizerManager passes hydrated_cache=None;
                        # ModelRunner independently stat-verifies or reloads & hashes
                        # from disk on any worker hydrated-cache miss.
                        hydrated_cache is None
                        or hydrated_cache.has_resident_page(
                            eff_tenant,
                            cached_meta.sha256,
                            cached_meta.crc32,
                            cached_meta.summary.page_kind,
                            policy_dig,
                        )
                    ):
                        _verify_summary_request_constraints(
                            cached_meta.summary,
                            policy=policy,
                            spec=spec,
                            pos_offset=pos_offset,
                            blob_sha256=cached_meta.sha256,
                            blob_crc32=cached_meta.crc32,
                            observed_system_prompt_sha256=observed_system_prompt_sha256,
                            prefix_token_ids=prefix_token_ids,
                        )
                        captured_origin = _resolve_captured_origin(cached_meta.summary)
                        sched_cache.stat_fast_path_hits += 1
                        return VerifiedMongrelKvPage(
                            page_kind=cached_meta.summary.page_kind,
                            canonical_path=cached_meta.canonical_path,
                            pos_offset=pos_offset,
                            n_tokens=cached_meta.summary.n_tokens,
                            sha256=cached_meta.sha256,
                            crc32=cached_meta.crc32,
                            scope_id=cached_meta.summary.scope_id,
                            system_prompt_sha256=cached_meta.summary.system_prompt_sha256,
                            base_fingerprint=cached_meta.summary.base_fingerprint,
                            tenant_id=tenant_id,
                            rel_path=raw_path,
                            captured_token_origin=captured_origin,
                            layer_ids=cached_meta.summary.layer_ids,
                            has_local_layers=cached_meta.summary.has_local_layers,
                        )
                    else:
                        sched_cache.stat_fast_path_misses += 1
            else:
                sched_cache.stat_fast_path_misses += 1

        raw_blob, page_fid = _read_confined_leaf_with_id(
            parent_fd,
            leaf,
            max_bytes=eff_max_blob,
            label=leaf,
            optional=False,
        )
        assert raw_blob is not None
        blob_sha256 = compute_sha256_hex(raw_blob)
        blob_crc32 = compute_crc32(raw_blob)

        manifest_bytes, manifest_label, manifest_fid = (
            _read_optional_manifest_bytes_with_id(
                policy=policy,
                parent_fd=parent_fd,
                page_leaf=leaf,
                explicit_manifest=explicit_manifest,
            )
        )
        manifest_sha = (
            hashlib.sha256(manifest_bytes).hexdigest()
            if manifest_bytes is not None
            else ""
        )
        raw_sidecar_bytes: bytes | None = None
        raw_sidecar_fid: _FileStatIdentity | None = None
        raw_sidecar_sha = ""
        if manifest_bytes is not None:
            raw_sidecar_bytes, raw_sidecar_fid = _read_confined_leaf_with_id(
                parent_fd,
                f"{leaf_stem}.raw",
                max_bytes=eff_max_blob,
                label=f"{leaf_stem}.raw",
                optional=True,
            )
            if raw_sidecar_bytes is not None:
                raw_sidecar_sha = hashlib.sha256(raw_sidecar_bytes).hexdigest()

        bundle_id_ok = (
            page_fid is not None
            and (manifest_bytes is None or manifest_fid is not None)
            and (raw_sidecar_bytes is None or raw_sidecar_fid is not None)
        )
        if bundle_id_ok:
            assert page_fid is not None
            read_bundle_id = _BundleStatIdentity(
                page=page_fid,
                manifest=manifest_fid,
                raw_sidecar=raw_sidecar_fid,
            )

        digest_key = (
            blob_sha256,
            blob_crc32,
            manifest_sha,
            raw_sidecar_sha,
            policy_dig,
            strict_bolt_geometry,
        )
        summary = sched_cache.get_digest(digest_key)
        if summary is None:
            summary = _build_verified_page_summary(
                policy=policy,
                parent_fd=parent_fd,
                page_leaf=leaf,
                raw_blob=raw_blob,
                blob_sha256=blob_sha256,
                blob_crc32=blob_crc32,
                manifest_bytes=manifest_bytes,
                manifest_label=manifest_label,
                raw_sidecar_bytes=raw_sidecar_bytes,
                strict_bolt_geometry=strict_bolt_geometry,
            )
            sched_cache.put_digest(digest_key, summary)
    finally:
        os.close(parent_fd)

    _verify_summary_request_constraints(
        summary,
        policy=policy,
        spec=spec,
        pos_offset=pos_offset,
        blob_sha256=blob_sha256,
        blob_crc32=blob_crc32,
        observed_system_prompt_sha256=observed_system_prompt_sha256,
        prefix_token_ids=prefix_token_ids,
    )
    captured_origin = _resolve_captured_origin(summary)

    if policy.immutable_page_cache and not strict:
        imm_key = (
            eff_tenant,
            raw_path,
            manifest_key,
            policy_dig,
            sched_cache.immutable_generation,
            strict_bolt_geometry,
        )
        snap = _ImmutablePathSnapshot(
            canonical_path=canonical_path,
            sha256=blob_sha256,
            crc32=blob_crc32,
            manifest_sha256=manifest_sha,
            raw_sha256=raw_sidecar_sha,
            summary=summary,
            estimated_bytes=summary.estimated_bytes + 256,
        )
        sched_cache.put_immutable(imm_key, snap)

    if not strict and read_bundle_id is not None:
        meta_key = (
            eff_tenant,
            canonical_path,
            manifest_key,
            policy_dig,
            strict_bolt_geometry,
        )
        sched_cache.put_path_meta(
            meta_key,
            _SchedulerPathMetaEntry(
                bundle_id=read_bundle_id,
                canonical_path=canonical_path,
                sha256=blob_sha256,
                crc32=blob_crc32,
                manifest_sha256=manifest_sha,
                raw_sha256=raw_sidecar_sha,
                summary=summary,
                estimated_bytes=summary.estimated_bytes + 256,
            ),
            tenant_id=eff_tenant,
            expected_epoch=meta_epoch_before,
        )

    return VerifiedMongrelKvPage(
        page_kind=summary.page_kind,
        canonical_path=canonical_path,
        pos_offset=pos_offset,
        n_tokens=summary.n_tokens,
        sha256=blob_sha256,
        crc32=blob_crc32,
        scope_id=summary.scope_id,
        system_prompt_sha256=summary.system_prompt_sha256,
        base_fingerprint=summary.base_fingerprint,
        tenant_id=tenant_id,
        rel_path=raw_path,
        captured_token_origin=captured_origin,
        layer_ids=summary.layer_ids,
        has_local_layers=summary.has_local_layers,
    )


def _page_rel_path(policy: MongrelKvPolicy, page_ref: VerifiedMongrelKvPage) -> str:
    rel = page_ref.rel_path
    if not rel:
        canonical_root = os.path.realpath(policy.allowed_dir)
        rel = os.path.relpath(page_ref.canonical_path, canonical_root)
        if os.sep != "/":
            rel = rel.replace(os.sep, "/")
    return rel


def _read_and_verify_pinned_blob_with_id(
    policy: MongrelKvPolicy,
    page_ref: VerifiedMongrelKvPage,
) -> tuple[bytes, str, int, str, _FileStatIdentity | None]:
    """Read a pinned page inside `policy.allowed_dir` with pre/post `fstat` and
    verify BOTH SHA-256 and IEEE CRC32 in constant time."""
    rel = _page_rel_path(policy, page_ref)
    canon_path, raw_blob, file_id = _read_allowlisted_file_with_id(
        policy.allowed_dir,
        rel,
        max_bytes=resolve_max_blob_bytes(),
        allowed_extensions=ALLOWED_PAGE_EXTENSIONS,
    )
    got_sha = compute_sha256_hex(raw_blob)
    if not hmac.compare_digest(got_sha, page_ref.sha256):
        raise MongrelKvSecurityError(
            f"TOCTOU mismatch: MongrelKV page changed on disk (expected sha256={page_ref.sha256})"
        )
    got_crc = compute_crc32(raw_blob)
    want_crc = page_ref.crc32 & 0xFFFFFFFF
    if not hmac.compare_digest(f"{got_crc:08x}", f"{want_crc:08x}"):
        raise MongrelKvSecurityError(
            f"TOCTOU mismatch: MongrelKV CRC32 mismatch on worker reload "
            f"(got 0x{got_crc:08x}, expected 0x{want_crc:08x})"
        )
    return raw_blob, got_sha, got_crc, canon_path, file_id


def _read_and_verify_pinned_blob(
    policy: MongrelKvPolicy,
    page_ref: VerifiedMongrelKvPage,
) -> tuple[bytes, str, int]:
    """Read a pinned page inside ``policy.allowed_dir`` and strictly verify
    BOTH SHA-256 and IEEE CRC32 in constant time (spec/SECURITY.md §3.5)."""
    raw_blob, got_sha, got_crc, _, _ = _read_and_verify_pinned_blob_with_id(
        policy, page_ref
    )
    return raw_blob, got_sha, got_crc


def load_verified_page_payload(
    policy: MongrelKvPolicy,
    page_ref: VerifiedMongrelKvPage,
    *,
    strict_bolt_geometry: bool = False,
    validate_numeric: bool = True,
    decode_recurrent_states: bool = True,
    raw_blob_override: bytes | None = None,
    precomputed_verified_digests: tuple[str, int] | None = None,
) -> MongrelKvPage | Qwen4StatePage | CascadeStatePage:
    """Reload a pinned page inside ``policy.allowed_dir`` and strictly verify
    BOTH SHA-256 and IEEE CRC32 (TOCTOU guard, spec/SECURITY.md §3.5) without
    re-hashing inside ``parse_any_mongrel_page``.

    Only when backed by an explicit in-process immutable ``bytes`` buffer
    (``raw_blob_override``) whose ``(sha256, crc32)`` were already verified
    from that exact immutable object may digest recomputation be reused; disk
    and IPC reads ALWAYS verify both SHA-256 and CRC32.
    """
    if raw_blob_override is not None:
        if not isinstance(raw_blob_override, bytes):
            raise MongrelKvSecurityError(
                "raw_blob_override must be an immutable bytes instance"
            )
        if (
            precomputed_verified_digests is not None
            and isinstance(precomputed_verified_digests[0], str)
            and isinstance(precomputed_verified_digests[1], int)
            and hmac.compare_digest(precomputed_verified_digests[0], page_ref.sha256)
            and hmac.compare_digest(
                f"{precomputed_verified_digests[1] & 0xFFFFFFFF:08x}",
                f"{page_ref.crc32 & 0xFFFFFFFF:08x}",
            )
        ):
            raw_blob = raw_blob_override
            got_sha, got_crc = precomputed_verified_digests
        else:
            raw_blob = raw_blob_override
            got_sha = compute_sha256_hex(raw_blob)
            if not hmac.compare_digest(got_sha, page_ref.sha256):
                raise MongrelKvSecurityError(
                    f"TOCTOU mismatch: MongrelKV page SHA-256 mismatch "
                    f"(expected {page_ref.sha256})"
                )
            got_crc = compute_crc32(raw_blob)
            want_crc = page_ref.crc32 & 0xFFFFFFFF
            if not hmac.compare_digest(f"{got_crc:08x}", f"{want_crc:08x}"):
                raise MongrelKvSecurityError(
                    f"TOCTOU mismatch: MongrelKV CRC32 mismatch "
                    f"(got 0x{got_crc:08x}, expected 0x{want_crc:08x})"
                )
    else:
        raw_blob, got_sha, got_crc = _read_and_verify_pinned_blob(policy, page_ref)

    page_kind, parsed_page = parse_any_mongrel_page(
        raw_blob,
        strict_bolt_geometry=strict_bolt_geometry,
        validate_numeric=validate_numeric,
        decode_recurrent_states=decode_recurrent_states,
        precomputed_sha256=got_sha,
        precomputed_crc32=got_crc,
    )
    if page_kind != page_ref.page_kind:
        raise MongrelKvSecurityError(
            f"TOCTOU mismatch: page kind changed from {page_ref.page_kind!r} to {page_kind!r}"
        )
    return parsed_page


def resolve_request_pages(
    policy: MongrelKvPolicy | None,
    *,
    mongrel_kv_page: str | Mapping[str, Any] | None = None,
    mongrel_kv_pages: Sequence[str | Mapping[str, Any]] | None = None,
    user_cache_salt: str | None = None,
    strict_bolt_geometry: bool = False,
    observed_system_prompt_sha256: str | None = None,
    prefix_token_ids: Sequence[int] | None = None,
    scheduler_cache: MongrelKvSchedulerCache | None = None,
    hydrated_cache: MongrelKvWorkerCache | None = None,
) -> MongrelKvRequestPlan | None:
    """Validate and resolve request-level MongrelKV page fields (fail closed if disabled)."""
    if mongrel_kv_page is None and mongrel_kv_pages is None:
        return None
    if policy is None:
        raise MongrelKvSecurityError(
            "MongrelKV page injection is disabled; start server with --enable-mongrel-kv-dir"
        )
    if mongrel_kv_page is not None and mongrel_kv_pages is not None:
        raise MongrelKvSecurityError(
            "specify either 'mongrel_kv_page' or 'mongrel_kv_pages', not both"
        )

    raw_list: list[str | Mapping[str, Any]]
    if mongrel_kv_page is not None:
        raw_list = [mongrel_kv_page]
    else:
        if (
            not isinstance(mongrel_kv_pages, (list, tuple))
            or len(mongrel_kv_pages) == 0
        ):
            raise MongrelKvSecurityError(
                "'mongrel_kv_pages' must be a non-empty list of page paths or specs"
            )
        raw_list = list(mongrel_kv_pages)

    if len(raw_list) > policy.max_pages_per_request:
        raise MongrelKvSecurityError(
            f"too many MongrelKV pages ({len(raw_list)} > max {policy.max_pages_per_request})"
        )

    pages: list[VerifiedMongrelKvPage] = []
    cursor = 0
    for item in raw_list:
        verified = load_and_verify_page(
            policy,
            item,
            default_pos_offset=cursor,
            strict_bolt_geometry=strict_bolt_geometry,
            observed_system_prompt_sha256=observed_system_prompt_sha256,
            prefix_token_ids=prefix_token_ids,
            scheduler_cache=scheduler_cache,
            hydrated_cache=hydrated_cache,
        )
        pages.append(verified)
        cursor = verified.pos_offset + verified.n_tokens

    # Hybrid recurrent pages occupy a single recurrent state slot and cannot be composed.
    hybrid_pages = [p for p in pages if p.page_kind in ("mhsp", "chsp")]
    if hybrid_pages and len(pages) > 1:
        raise MongrelKvInjectionError(
            "hybrid recurrent-state pages (MHSP/CHSP) cannot be combined with additional pages"
        )

    # Verify non-overlapping, strictly contiguous token intervals starting at position 0
    # so no uninitialized KV cache slots exist in [0, total_injected).
    intervals = sorted((p.pos_offset, p.pos_offset + p.n_tokens) for p in pages)
    if intervals[0][0] != 0:
        raise MongrelKvInjectionError(
            f"MongrelKV request pages must cover contiguous prefix starting at 0, "
            f"got initial pos_offset={intervals[0][0]}"
        )
    for (s0, e0), (s1, _e1) in itertools.pairwise(intervals):
        if s1 < e0:
            raise MongrelKvInjectionError(
                f"overlapping MongrelKV page token intervals [{s0}, {e0}) and [{s1}, ...)"
            )
        if s1 > e0:
            raise MongrelKvInjectionError(
                f"non-contiguous MongrelKV page token intervals [{s0}, {e0}) and [{s1}, ...)"
            )
    total_injected = intervals[-1][1]

    # Cross-page consistency checks for system_prompt_sha256, base_fingerprint, and tenant_id.
    plan_sys: str | None = None
    has_sys_mismatch = False
    plan_base: str | None = None
    plan_tenant: str | None = None
    for idx, p in enumerate(pages):
        if idx == 0:
            plan_sys = p.system_prompt_sha256
            plan_base = p.base_fingerprint
            plan_tenant = p.tenant_id
        else:
            if p.system_prompt_sha256 != plan_sys:
                has_sys_mismatch = True
            if p.base_fingerprint != plan_base:
                raise MongrelKvSecurityError(
                    "multi-page MongrelKV request has conflicting base_fingerprint across pages"
                )
            if p.tenant_id != plan_tenant:
                raise MongrelKvSecurityError(
                    "multi-page MongrelKV request has conflicting tenant_id across pages"
                )
    if has_sys_mismatch:
        raise MongrelKvSecurityError(
            "multi-page MongrelKV request has conflicting system_prompt_sha256 across pages"
        )

    is_pure_attn_mkkv = bool(
        not hybrid_pages
        and pages
        and all(
            p.page_kind == "mkkv"
            and not p.has_local_layers
            and len(p.layer_ids) > 0
            and p.layer_ids == pages[0].layer_ids
            for p in pages
        )
    )

    salt = compute_mongrelkv_radix_salt(
        pages=pages,
        user_cache_salt=user_cache_salt,
        tenant_id=plan_tenant,
        system_prompt_sha256=plan_sys,
        base_fingerprint=plan_base,
    )
    return MongrelKvRequestPlan(
        pages=tuple(pages),
        total_injected_tokens=total_injected,
        radix_cache_salt=salt,
        has_hybrid_state=bool(hybrid_pages),
        system_prompt_sha256=plan_sys,
        base_fingerprint=plan_base,
        tenant_id=plan_tenant,
        is_pure_attention_mkkv=is_pure_attn_mkkv,
    )


# ---------------------------------------------------------------------------
# SGLang KV Pool & Hybrid Recurrent State Injectors
# ---------------------------------------------------------------------------


def _get_pool_global_layer_ids(token_to_kv_pool: Any) -> tuple[int, ...]:
    """Return the sorted global full-attention layer IDs owned by ``token_to_kv_pool``."""
    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, MHATokenToKVPool
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

    if isinstance(token_to_kv_pool, SWAKVPool):
        layers_mapping = getattr(token_to_kv_pool, "layers_mapping", None)
        if layers_mapping is not None:
            return tuple(
                sorted(lid for lid, (_, is_swa) in layers_mapping.items() if not is_swa)
            )
        full_mapping = getattr(
            token_to_kv_pool, "full_attention_layer_id_mapping", None
        )
        if full_mapping is not None:
            return tuple(sorted(full_mapping.keys()))
        return ()

    if isinstance(token_to_kv_pool, HybridLinearKVPool):
        return tuple(sorted(token_to_kv_pool.full_attention_layer_id_mapping.keys()))

    if isinstance(token_to_kv_pool, MHATokenToKVPool):
        return tuple(
            range(
                token_to_kv_pool.start_layer,
                token_to_kv_pool.start_layer + token_to_kv_pool.layer_num,
            )
        )

    raise MongrelKvInjectionError(
        f"unsupported SGLang KV pool class for MongrelKV injection: {type(token_to_kv_pool).__name__}"
    )


def _resolve_target_kv_buffers(
    token_to_kv_pool: Any, layer_id: int, *, expect_global: bool | None
) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """Return ``(k_buf, v_buf, is_swa_layer)`` for ``layer_id`` without touching SWA for global pages."""
    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, MHATokenToKVPool
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

    if isinstance(token_to_kv_pool, SWAKVPool):
        if layer_id not in token_to_kv_pool.layers_mapping:
            raise MongrelKvInjectionError(
                f"layer {layer_id} out of range for SWAKVPool "
                f"(valid layers: {sorted(token_to_kv_pool.layers_mapping)})"
            )
        local_idx, is_swa = token_to_kv_pool.layers_mapping[layer_id]
        if expect_global is not None and is_swa == expect_global:
            raise MongrelKvInjectionError(
                f"layer {layer_id} global/SWA mismatch: page is_global={expect_global}, "
                f"pool is_swa={is_swa}"
            )
        sub_pool = (
            token_to_kv_pool.swa_kv_pool if is_swa else token_to_kv_pool.full_kv_pool
        )
        return sub_pool.k_buffer[local_idx], sub_pool.v_buffer[local_idx], is_swa

    if isinstance(token_to_kv_pool, HybridLinearKVPool):
        if layer_id not in token_to_kv_pool.full_attention_layer_id_mapping:
            raise MongrelKvInjectionError(
                f"layer {layer_id} is not a full-attention layer in HybridLinearKVPool "
                f"(valid layers: {sorted(token_to_kv_pool.full_attention_layer_id_mapping)})"
            )
        local_idx = token_to_kv_pool.full_attention_layer_id_mapping[layer_id]
        sub_pool = token_to_kv_pool.full_kv_pool
        return sub_pool.k_buffer[local_idx], sub_pool.v_buffer[local_idx], False

    if isinstance(token_to_kv_pool, MHATokenToKVPool):
        local_idx = layer_id - token_to_kv_pool.start_layer
        if local_idx < 0 or local_idx >= token_to_kv_pool.layer_num:
            raise MongrelKvInjectionError(
                f"layer {layer_id} out of range for MHATokenToKVPool "
                f"[{token_to_kv_pool.start_layer}, "
                f"{token_to_kv_pool.start_layer + token_to_kv_pool.layer_num})"
            )
        return (
            token_to_kv_pool.k_buffer[local_idx],
            token_to_kv_pool.v_buffer[local_idx],
            False,
        )

    raise MongrelKvInjectionError(
        f"unsupported SGLang KV pool class for MongrelKV injection: {type(token_to_kv_pool).__name__}"
    )


def _compute_slot_bounds(slots: torch.Tensor) -> tuple[int, int] | None:
    """Compute ``(min, max)`` of slot indices once with at most one GPU sync."""
    if slots.numel() == 0:
        return None
    if not slots.is_cuda:
        return int(slots.min().item()), int(slots.max().item())
    lo, hi = torch.aminmax(slots)
    vals = torch.stack((lo, hi)).to(device="cpu").tolist()
    return int(vals[0]), int(vals[1])


def _write_f32_chunk_to_cpu_slice(
    chunk_f32: np.ndarray,
    out_slice: torch.Tensor,
    target_dtype: torch.dtype,
    *,
    check_overflow: bool,
    label: str,
) -> None:
    """Write a contiguous FP32 chunk directly into a CPU tensor slice in
    ``bfloat16``, ``float16``, or ``float32`` (exact IEEE-754 RNE)."""
    if target_dtype == torch.bfloat16:
        u32 = np.ascontiguousarray(chunk_f32, dtype=np.float32).view(np.uint32)
        bf16_u16 = (
            (u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1)))
            >> np.uint32(16)
        ).astype("<u2")
        if check_overflow and bool(
            np.any((bf16_u16 & np.uint16(0x7F80)) == np.uint16(0x7F80))
        ):
            raise MongrelKvCodecError(
                f"{label} cast to {target_dtype} produced non-finite value"
            )
        out_slice.view(torch.int16).numpy()[...] = bf16_u16.view("<i2")
        return
    if target_dtype == torch.float16:
        with np.errstate(over="ignore", under="ignore"):
            f16 = chunk_f32.astype("<f2")
        if check_overflow and bool(
            np.any((f16.view("<u2") & np.uint16(0x7C00)) == np.uint16(0x7C00))
        ):
            raise MongrelKvCodecError(
                f"{label} cast to {target_dtype} produced non-finite value"
            )
        out_slice.view(torch.int16).numpy()[...] = f16.view("<i2")
        return
    if target_dtype == torch.float32:
        if check_overflow and not bool(np.all(np.isfinite(chunk_f32))):
            raise MongrelKvCodecError(
                f"{label} cast to {target_dtype} produced non-finite value"
            )
        out_slice.numpy()[...] = chunk_f32
        return
    chunk_t = torch.from_numpy(np.ascontiguousarray(chunk_f32)).to(dtype=target_dtype)
    if check_overflow and not bool(torch.all(torch.isfinite(chunk_t))):
        raise MongrelKvCodecError(
            f"{label} cast to {target_dtype} produced non-finite value"
        )
    out_slice.copy_(chunk_t)


def _f32_np_to_target_tensor(
    arr_f32: np.ndarray,
    *,
    device: torch.device,
    dtype: torch.dtype,
    label: str,
) -> torch.Tensor:
    """Convert FP32 NumPy array to ``(device, dtype)`` avoiding pageable FP32 PCIe copies."""
    if device.type == "cuda":
        pinned = torch.empty(arr_f32.shape, dtype=dtype, pin_memory=True)
        _write_f32_chunk_to_cpu_slice(
            np.ascontiguousarray(arr_f32, dtype=np.float32),
            pinned,
            dtype,
            check_overflow=(dtype == torch.float16),
            label=label,
        )
        return pinned.to(device=device, non_blocking=True)
    out = torch.empty(arr_f32.shape, dtype=dtype)
    _write_f32_chunk_to_cpu_slice(
        np.ascontiguousarray(arr_f32, dtype=np.float32),
        out,
        dtype,
        check_overflow=(dtype == torch.float16),
        label=label,
    )
    return out


def _dequant_mkkv_tensor_to_target(
    data: bytes | bytearray | memoryview,
    scales_f16: bytes | bytearray | memoryview,
    quant: str,
    shape: tuple[int, int, int],
    *,
    h0: int,
    h1: int,
    device: torch.device,
    dtype: torch.dtype,
    label: str,
) -> torch.Tensor:
    """View BF16 directly or dequantize INT8/INT4 directly into ``(device, dtype)``
    (pinned async H2D + GPU dequant on CUDA, chunked CPU fallback on CPU)."""
    n_tokens, page_heads, head_dim = shape
    exp_data, exp_scales = _expected_mkkv_layer_lengths(
        quant, n_tokens, page_heads, head_dim
    )
    if len(data) != exp_data or len(scales_f16) != exp_scales:
        raise MongrelKvCodecError(
            f"{label} ({quant}) buffer length mismatch: "
            f"got ({len(data)}, {len(scales_f16)}), expected ({exp_data}, {exp_scales})"
        )
    local_heads = h1 - h0
    local_shape = (n_tokens, local_heads, head_dim)
    use_cuda = device.type == "cuda"

    if quant == "bf16":
        u16_full = np.frombuffer(data, dtype="<u2")
        if bool(np.any((u16_full & np.uint16(0x7F80)) == np.uint16(0x7F80))):
            raise MongrelKvCodecError(
                f"{label} contains non-finite BF16 value (NaN/Inf)"
            )
        u16_local = u16_full.reshape(shape)[:, h0:h1, :]
        if dtype == torch.float16 and bool(
            np.any((u16_local & np.uint16(0x7FFF)) >= np.uint16(0x4780))
        ):
            raise MongrelKvCodecError(
                f"{label} BF16 cast to {dtype} produced non-finite value"
            )
        i16_local = u16_local.view("<i2")
        if use_cuda:
            pinned = torch.empty(local_shape, dtype=torch.bfloat16, pin_memory=True)
            pinned.view(torch.int16).numpy()[...] = i16_local
            dev_t = pinned.to(device=device, non_blocking=True)
            return dev_t if dtype == torch.bfloat16 else dev_t.to(dtype=dtype)
        if dtype == torch.bfloat16:
            out = torch.empty(local_shape, dtype=torch.bfloat16)
            out.view(torch.int16).numpy()[...] = i16_local
            return out
        if dtype == torch.float32:
            out = torch.empty(local_shape, dtype=torch.float32)
            out.numpy()[...] = (u16_local.astype(np.uint32) << np.uint32(16)).view(
                np.float32
            )
            return out
        tmp_bf16 = torch.empty(local_shape, dtype=torch.bfloat16)
        tmp_bf16.view(torch.int16).numpy()[...] = i16_local
        return tmp_bf16.to(dtype=dtype)

    n_groups_hd = head_dim // 32
    if quant == "int8_g32":
        _validate_mkkv_int8_g32_canonical(data, scales_f16, label)
        q_local = np.frombuffer(data, dtype=np.int8).reshape(
            n_tokens, page_heads, n_groups_hd, 32
        )[:, h0:h1, :, :]
        s_f16_local = np.frombuffer(scales_f16, dtype="<f2").reshape(
            n_tokens, page_heads, n_groups_hd
        )[:, h0:h1, :]
        s_f32_local = s_f16_local.astype(np.float32)
        need_fp16_check = (
            dtype == torch.float16
            and s_f32_local.size > 0
            and float(np.max(np.abs(s_f32_local))) > _FP16_SAFE_SCALE_INT8
        )
        if use_cuda:
            q_pin = torch.empty(
                (n_tokens, local_heads, n_groups_hd, 32),
                dtype=torch.int8,
                pin_memory=True,
            )
            q_pin.numpy()[...] = q_local
            s_pin = torch.empty(
                (n_tokens, local_heads, n_groups_hd),
                dtype=torch.float16,
                pin_memory=True,
            )
            s_pin.view(torch.int16).numpy()[...] = s_f16_local.view("<i2")
            q_dev = q_pin.to(device=device, non_blocking=True)
            s_dev = s_pin.to(device=device, non_blocking=True)
            res = (
                (q_dev.to(torch.float32) * s_dev.to(torch.float32).unsqueeze(-1))
                .reshape(local_shape)
                .to(dtype=dtype)
            )
            if need_fp16_check and not bool(torch.all(torch.isfinite(res))):
                raise MongrelKvCodecError(
                    f"{label} ({quant}) cast to {dtype} produced non-finite value"
                )
            return res
        out = torch.empty(local_shape, dtype=dtype)
        for t0 in range(0, n_tokens, _CPU_DEQUANT_CHUNK_TOKENS):
            t1 = min(t0 + _CPU_DEQUANT_CHUNK_TOKENS, n_tokens)
            chunk = (
                q_local[t0:t1].astype(np.float32) * s_f32_local[t0:t1, :, :, None]
            ).reshape(t1 - t0, local_heads, head_dim)
            _write_f32_chunk_to_cpu_slice(
                chunk,
                out[t0:t1],
                dtype,
                check_overflow=need_fp16_check,
                label=label,
            )
        return out

    if quant == "int4_g32":
        _validate_f16_slice_finite(scales_f16, f"{label} scales")
        packed_local = np.frombuffer(data, dtype=np.uint8).reshape(
            n_tokens, page_heads, head_dim // 2
        )[:, h0:h1, :]
        s_f16_local = np.frombuffer(scales_f16, dtype="<f2").reshape(
            n_tokens, page_heads, n_groups_hd
        )[:, h0:h1, :]
        s_f32_local = s_f16_local.astype(np.float32)
        need_fp16_check = (
            dtype == torch.float16
            and s_f32_local.size > 0
            and float(np.max(np.abs(s_f32_local))) > _FP16_SAFE_SCALE_INT4
        )
        if use_cuda:
            p_pin = torch.empty(
                (n_tokens, local_heads, head_dim // 2),
                dtype=torch.int8,
                pin_memory=True,
            )
            p_pin.numpy()[...] = packed_local.view(np.int8)
            s_pin = torch.empty(
                (n_tokens, local_heads, n_groups_hd),
                dtype=torch.float16,
                pin_memory=True,
            )
            s_pin.view(torch.int16).numpy()[...] = s_f16_local.view("<i2")
            p_dev = p_pin.to(device=device, non_blocking=True)
            s_dev = s_pin.to(device=device, non_blocking=True)
            lo = (p_dev << 4) >> 4
            hi = p_dev >> 4
            q_f32 = (
                torch.stack((lo, hi), dim=-1)
                .reshape(n_tokens, local_heads, n_groups_hd, 32)
                .to(torch.float32)
            )
            res = (
                (q_f32 * s_dev.to(torch.float32).unsqueeze(-1))
                .reshape(local_shape)
                .to(dtype=dtype)
            )
            if need_fp16_check and not bool(torch.all(torch.isfinite(res))):
                raise MongrelKvCodecError(
                    f"{label} ({quant}) cast to {dtype} produced non-finite value"
                )
            return res
        out = torch.empty(local_shape, dtype=dtype)
        for t0 in range(0, n_tokens, _CPU_DEQUANT_CHUNK_TOKENS):
            t1 = min(t0 + _CPU_DEQUANT_CHUNK_TOKENS, n_tokens)
            q_chunk = _INT4_BYTE_LUT_F32[packed_local[t0:t1]].reshape(
                t1 - t0, local_heads, n_groups_hd, 32
            )
            chunk = (q_chunk * s_f32_local[t0:t1, :, :, None]).reshape(
                t1 - t0, local_heads, head_dim
            )
            _write_f32_chunk_to_cpu_slice(
                chunk,
                out[t0:t1],
                dtype,
                check_overflow=need_fp16_check,
                label=label,
            )
        return out

    raise MongrelKvCodecError(f"unsupported MKKV quantization kind: {quant!r}")


def _dequant_hybrid_kv_to_target(
    raw_bytes: bytes | bytearray | memoryview,
    *,
    kv_type: int,
    n_pos: int,
    n_kv_heads: int,
    head_dim: int,
    h0: int,
    h1: int,
    device: torch.device,
    dtype: torch.dtype,
    label: str,
) -> torch.Tensor:
    """View hybrid F16 directly or dequantize Q8_0 directly into ``(device, dtype)``
    (pinned async H2D + GPU dequant on CUDA, chunked CPU fallback on CPU)."""
    head_bytes = _hybrid_kv_head_bytes(kv_type, head_dim, label)
    exp_len = n_pos * n_kv_heads * head_bytes
    if len(raw_bytes) != exp_len:
        raise MongrelKvCodecError(
            f"{label} KV byte length {len(raw_bytes)} != expected {exp_len}"
        )
    local_heads = h1 - h0
    local_shape = (n_pos, local_heads, head_dim)
    use_cuda = device.type == "cuda"

    if kv_type == 0:
        _validate_f16_slice_finite(raw_bytes, label)
        u16_local = np.frombuffer(raw_bytes, dtype="<u2").reshape(
            n_pos, n_kv_heads, head_dim
        )[:, h0:h1, :]
        i16_local = u16_local.view("<i2")
        if use_cuda:
            pinned = torch.empty(local_shape, dtype=torch.float16, pin_memory=True)
            pinned.view(torch.int16).numpy()[...] = i16_local
            dev_t = pinned.to(device=device, non_blocking=True)
            return dev_t if dtype == torch.float16 else dev_t.to(dtype=dtype)
        if dtype == torch.float16:
            out = torch.empty(local_shape, dtype=torch.float16)
            out.view(torch.int16).numpy()[...] = i16_local
            return out
        if dtype == torch.float32:
            out = torch.empty(local_shape, dtype=torch.float32)
            out.numpy()[...] = u16_local.view("<f2").astype(np.float32)
            return out
        if dtype == torch.bfloat16:
            out = torch.empty(local_shape, dtype=torch.bfloat16)
            _write_f32_chunk_to_cpu_slice(
                u16_local.view("<f2").astype(np.float32),
                out,
                torch.bfloat16,
                check_overflow=False,
                label=label,
            )
            return out
        tmp_f16 = torch.empty(local_shape, dtype=torch.float16)
        tmp_f16.view(torch.int16).numpy()[...] = i16_local
        return tmp_f16.to(dtype=dtype)

    if kv_type != 1:
        raise MongrelKvCodecError(f"{label} unsupported kv_type {kv_type}")

    n_groups_hd = head_dim // 32
    n_blocks = n_pos * n_kv_heads * n_groups_hd
    blocks_full = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_blocks, 34)
    if bool(np.any((blocks_full[:, 1] & np.uint8(0x7C)) == np.uint8(0x7C))):
        raise MongrelKvCodecError(f"{label} Q8_0 contains non-finite FP16 scale")
    blocks_local = blocks_full.reshape(n_pos, n_kv_heads, n_groups_hd, 34)[
        :, h0:h1, :, :
    ]
    s_f16_local = (
        np.ascontiguousarray(blocks_local[..., :2])
        .view("<f2")
        .reshape(n_pos, local_heads, n_groups_hd)
    )
    need_fp16_check = (
        dtype == torch.float16
        and s_f16_local.size > 0
        and float(np.max(np.abs(s_f16_local.astype(np.float32))))
        > _FP16_SAFE_SCALE_INT8
    )
    if use_cuda:
        q_pin = torch.empty(
            (n_pos, local_heads, n_groups_hd, 32), dtype=torch.int8, pin_memory=True
        )
        q_pin.numpy()[...] = blocks_local[..., 2:].view(np.int8)
        s_pin = torch.empty(
            (n_pos, local_heads, n_groups_hd), dtype=torch.float16, pin_memory=True
        )
        s_pin.view(torch.int16).numpy()[...] = s_f16_local.view("<i2")
        q_dev = q_pin.to(device=device, non_blocking=True)
        s_dev = s_pin.to(device=device, non_blocking=True)
        res = (
            (q_dev.to(torch.float32) * s_dev.to(torch.float32).unsqueeze(-1))
            .reshape(local_shape)
            .to(dtype=dtype)
        )
        if need_fp16_check and not bool(torch.all(torch.isfinite(res))):
            raise MongrelKvCodecError(
                f"{label} Q8_0 cast to {dtype} produced non-finite value"
            )
        return res
    q_local = blocks_local[..., 2:].view(np.int8)
    out = torch.empty(local_shape, dtype=dtype)
    for t0 in range(0, n_pos, _CPU_DEQUANT_CHUNK_TOKENS):
        t1 = min(t0 + _CPU_DEQUANT_CHUNK_TOKENS, n_pos)
        s_chunk = s_f16_local[t0:t1].astype(np.float32)
        chunk = (q_local[t0:t1].astype(np.float32) * s_chunk[..., None]).reshape(
            t1 - t0, local_heads, head_dim
        )
        _write_f32_chunk_to_cpu_slice(
            chunk,
            out[t0:t1],
            dtype,
            check_overflow=need_fp16_check,
            label=f"{label} Q8_0",
        )
    return out


def _validate_kv_slot_geometry(
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    slot_indices: torch.Tensor,
    *,
    n_tokens: int,
    page_heads: int,
    page_hd: int,
    layer_id: int,
    tp_rank: int = 0,
    tp_size: int = 1,
    prevalidated_bounds: tuple[int, int] | None = None,
    precomputed_idx: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int, int, bool, int]:
    """Validate KV pool geometry, TP head range, and slot bounds (hoisted when provided)."""
    if (
        k_buf.ndim not in (3, 4)
        or v_buf.ndim != k_buf.ndim
        or k_buf.shape != v_buf.shape
    ):
        raise MongrelKvInjectionError(
            f"layer {layer_id} KV buffer must be matching 3D (NHD) or 4D (HND), "
            f"got K={tuple(k_buf.shape)}, V={tuple(v_buf.shape)}"
        )
    if slot_indices.numel() != n_tokens:
        raise MongrelKvInjectionError(
            f"slot_indices length {slot_indices.numel()} != n_tokens {n_tokens}"
        )
    is_hnd = k_buf.ndim == 4
    if is_hnd:
        num_pages, pool_heads, page_size, pool_hd = (
            int(k_buf.shape[0]),
            int(k_buf.shape[1]),
            int(k_buf.shape[2]),
            int(k_buf.shape[3]),
        )
        pool_slots = num_pages * page_size
    else:
        pool_slots, pool_heads, pool_hd = (
            int(k_buf.shape[0]),
            int(k_buf.shape[1]),
            int(k_buf.shape[2]),
        )
        page_size = 1
    if page_hd != pool_hd:
        raise MongrelKvInjectionError(
            f"layer {layer_id} head_dim mismatch: page={page_hd}, pool={pool_hd}"
        )
    if page_heads == pool_heads:
        h0, h1 = 0, pool_heads
    elif tp_size > 1 and page_heads == pool_heads * tp_size and 0 <= tp_rank < tp_size:
        h0 = tp_rank * pool_heads
        h1 = h0 + pool_heads
    else:
        raise MongrelKvInjectionError(
            f"layer {layer_id} n_kv_heads mismatch: page={page_heads}, pool={pool_heads} (tp_size={tp_size})"
        )

    idx = (
        precomputed_idx
        if precomputed_idx is not None
        else slot_indices.to(device=k_buf.device, dtype=torch.int64)
    )
    if idx.numel() > 0:
        bounds = (
            prevalidated_bounds
            if prevalidated_bounds is not None
            else _compute_slot_bounds(idx)
        )
        assert bounds is not None
        min_idx, max_idx = bounds
        if min_idx <= 0 or max_idx >= pool_slots:
            raise MongrelKvInjectionError(
                f"layer {layer_id} slot indices [{min_idx}, {max_idx}] out of valid range [1, {pool_slots})"
            )
    return idx, h0, h1, is_hnd, page_size


def _stage_kv_slots(
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    slot_indices: torch.Tensor,
    k_f32: np.ndarray,
    v_f32: np.ndarray,
    *,
    layer_id: int,
    tp_rank: int = 0,
    tp_size: int = 1,
    prevalidated_bounds: tuple[int, int] | None = None,
    precomputed_idx: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    bool,
    int,
]:
    """Validate and stage ``(n_tokens, n_kv_heads, head_dim)`` K/V for atomic pool write."""
    n_tokens, page_heads, page_hd = k_f32.shape
    idx, h0, h1, is_hnd, page_size = _validate_kv_slot_geometry(
        k_buf,
        v_buf,
        slot_indices,
        n_tokens=n_tokens,
        page_heads=page_heads,
        page_hd=page_hd,
        layer_id=layer_id,
        tp_rank=tp_rank,
        tp_size=tp_size,
        prevalidated_bounds=prevalidated_bounds,
        precomputed_idx=precomputed_idx,
    )
    k_slice = k_f32[:, h0:h1, :]
    v_slice = v_f32[:, h0:h1, :]
    k_t = _f32_np_to_target_tensor(
        k_slice, device=k_buf.device, dtype=k_buf.dtype, label=f"layer {layer_id} K"
    )
    v_t = _f32_np_to_target_tensor(
        v_slice, device=v_buf.device, dtype=v_buf.dtype, label=f"layer {layer_id} V"
    )
    return k_buf, v_buf, idx, k_t, v_t, is_hnd, page_size


def _stage_mkkv_layer_slots(
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    slot_indices: torch.Tensor,
    layer: MongrelKvLayer,
    *,
    n_tokens: int,
    n_kv_heads: int,
    delta_pos: int,
    rope_params: RoPELayerParams | None,
    tp_rank: int = 0,
    tp_size: int = 1,
    prevalidated_bounds: tuple[int, int] | None = None,
    precomputed_idx: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    bool,
    int,
]:
    """Validate and stage one MKKV layer directly into target dtype/device."""
    idx, h0, h1, is_hnd, page_size = _validate_kv_slot_geometry(
        k_buf,
        v_buf,
        slot_indices,
        n_tokens=n_tokens,
        page_heads=n_kv_heads,
        page_hd=layer.head_dim,
        layer_id=layer.layer_id,
        tp_rank=tp_rank,
        tp_size=tp_size,
        prevalidated_bounds=prevalidated_bounds,
        precomputed_idx=precomputed_idx,
    )
    shape = (n_tokens, n_kv_heads, layer.head_dim)
    if delta_pos != 0:
        if rope_params is None:
            raise MongrelKvInjectionError(
                f"non-zero RoPE delta ({delta_pos}) requires RoPELayerParams for layer {layer.layer_id}"
            )
        k_f32 = unpack_mkkv_tensor(
            layer.k_data,
            layer.k_scales_f16,
            layer.quant,
            shape,
            layer_id=layer.layer_id,
        )
        k_f32 = rebase_rope_keys_f32(k_f32, delta_pos=delta_pos, params=rope_params)
        k_t = _f32_np_to_target_tensor(
            k_f32[:, h0:h1, :],
            device=k_buf.device,
            dtype=k_buf.dtype,
            label=f"MKKV layer {layer.layer_id} K",
        )
    else:
        k_t = _dequant_mkkv_tensor_to_target(
            layer.k_data,
            layer.k_scales_f16,
            layer.quant,
            shape,
            h0=h0,
            h1=h1,
            device=k_buf.device,
            dtype=k_buf.dtype,
            label=f"MKKV layer {layer.layer_id} K",
        )
    v_t = _dequant_mkkv_tensor_to_target(
        layer.v_data,
        layer.v_scales_f16,
        layer.quant,
        shape,
        h0=h0,
        h1=h1,
        device=v_buf.device,
        dtype=v_buf.dtype,
        label=f"MKKV layer {layer.layer_id} V",
    )
    return k_buf, v_buf, idx, k_t, v_t, is_hnd, page_size


def _stage_hybrid_layer_slots(
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    slot_indices: torch.Tensor,
    k_raw: bytes | bytearray | memoryview,
    v_raw: bytes | bytearray | memoryview,
    *,
    kv_type: int,
    n_pos: int,
    n_kv_heads: int,
    head_dim: int,
    layer_id: int,
    label_prefix: str,
    tp_rank: int = 0,
    tp_size: int = 1,
    prevalidated_bounds: tuple[int, int] | None = None,
    precomputed_idx: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    bool,
    int,
]:
    """Validate and stage one MHSP/CHSP attention layer directly into target dtype/device."""
    idx, h0, h1, is_hnd, page_size = _validate_kv_slot_geometry(
        k_buf,
        v_buf,
        slot_indices,
        n_tokens=n_pos,
        page_heads=n_kv_heads,
        page_hd=head_dim,
        layer_id=layer_id,
        tp_rank=tp_rank,
        tp_size=tp_size,
        prevalidated_bounds=prevalidated_bounds,
        precomputed_idx=precomputed_idx,
    )
    k_t = _dequant_hybrid_kv_to_target(
        k_raw,
        kv_type=kv_type,
        n_pos=n_pos,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        h0=h0,
        h1=h1,
        device=k_buf.device,
        dtype=k_buf.dtype,
        label=f"{label_prefix} K",
    )
    v_t = _dequant_hybrid_kv_to_target(
        v_raw,
        kv_type=kv_type,
        n_pos=n_pos,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        h0=h0,
        h1=h1,
        device=v_buf.device,
        dtype=v_buf.dtype,
        label=f"{label_prefix} V",
    )
    return k_buf, v_buf, idx, k_t, v_t, is_hnd, page_size


def _commit_staged_kv_slots(
    staged: tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        bool,
        int,
    ],
) -> None:
    k_buf, v_buf, idx, k_t, v_t, is_hnd, page_size = staged
    if is_hnd:
        page_idx = idx // page_size
        page_off = idx % page_size
        k_buf[page_idx, :, page_off, :] = k_t
        v_buf[page_idx, :, page_off, :] = v_t
    else:
        k_buf[idx] = k_t
        v_buf[idx] = v_t


def _validate_req_to_token_slots(
    req_to_token_pool: Any,
    req_pool_idx: int,
    pos_offset: int,
    slot_indices: torch.Tensor,
    expected_n_tokens: int,
    *,
    prevalidated_min: int | None = None,
) -> None:
    if req_pool_idx <= 0 or req_pool_idx >= req_to_token_pool.req_to_token.shape[0]:
        raise MongrelKvInjectionError(
            f"req_pool_idx {req_pool_idx} out of valid range [1, {req_to_token_pool.req_to_token.shape[0]})"
        )
    n_tokens = int(slot_indices.numel())
    if n_tokens != expected_n_tokens:
        raise MongrelKvInjectionError(
            f"logical_slot_indices length {n_tokens} != expected {expected_n_tokens}"
        )
    if n_tokens > 0:
        min_slot = (
            prevalidated_min
            if prevalidated_min is not None
            else int(slot_indices.min().item())
        )
        if min_slot <= 0:
            raise MongrelKvInjectionError(
                "logical_slot_indices must contain strictly positive slot IDs (> 0)"
            )
    end_pos = pos_offset + n_tokens
    if pos_offset < 0 or end_pos > req_to_token_pool.row_width:
        raise MongrelKvInjectionError(
            f"injected token span [{pos_offset}, {end_pos}) exceeds row_width {req_to_token_pool.row_width}"
        )


def _write_req_to_token_slots(
    req_to_token_pool: Any,
    req_pool_idx: int,
    pos_offset: int,
    slot_indices: torch.Tensor,
    *,
    skip_validation: bool = False,
) -> None:
    n_tokens = int(slot_indices.numel())
    end_pos = pos_offset + n_tokens
    if not skip_validation:
        _validate_req_to_token_slots(
            req_to_token_pool, req_pool_idx, pos_offset, slot_indices, n_tokens
        )
    req_to_token_pool.write(
        (req_pool_idx, slice(pos_offset, end_pos)),
        slot_indices.to(
            device=req_to_token_pool.req_to_token.device,
            dtype=req_to_token_pool.req_to_token.dtype,
            non_blocking=True,
        ),
    )


def _resolve_swa_slots_for_mkkv(
    token_to_kv_pool: Any,
    slot_indices: torch.Tensor,
    swa_slot_indices: torch.Tensor | None,
    n_tokens: int,
) -> torch.Tensor:
    """Resolve physical SWA slot indices for local layers on ``SWAKVPool`` (fail closed)."""
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

    if swa_slot_indices is not None:
        if swa_slot_indices.numel() != n_tokens:
            raise MongrelKvInjectionError(
                f"swa_slot_indices length {swa_slot_indices.numel()} != n_tokens {n_tokens}"
            )
        if n_tokens > 0 and int(swa_slot_indices.min().item()) <= 0:
            raise MongrelKvInjectionError(
                "swa_slot_indices contains unmapped or padding slot (<= 0)"
            )
        return swa_slot_indices

    if (
        isinstance(token_to_kv_pool, SWAKVPool)
        and token_to_kv_pool.full_to_swa_index_mapping is not None
    ):
        mapping = token_to_kv_pool.full_to_swa_index_mapping
        full_idx = slot_indices.to(device=mapping.device, dtype=torch.int64)
        # Trailing entry is the -1 sentinel; valid full slots are in [1, mapping.shape[0] - 1).
        max_valid_full = int(mapping.shape[0]) - 1
        if full_idx.numel() > 0:
            min_f = int(full_idx.min().item())
            max_f = int(full_idx.max().item())
            if min_f <= 0 or max_f >= max_valid_full:
                raise MongrelKvInjectionError(
                    f"full slot indices [{min_f}, {max_f}] out of full_to_swa_index_mapping "
                    f"range [1, {max_valid_full})"
                )
        swa_slots = token_to_kv_pool.translate_loc_from_full_to_swa(full_idx)
        if swa_slots.numel() > 0 and int(swa_slots.min().item()) <= 0:
            raise MongrelKvInjectionError(
                "full_to_swa_index_mapping returned unmapped/padding SWA slot (<= 0) for local MKKV layer"
            )
        return swa_slots

    raise MongrelKvInjectionError(
        "local SWA MKKV layer injection into SWAKVPool requires swa_slot_indices "
        "or an initialized full_to_swa_index_mapping"
    )


_DEFAULT_STAGING_POOL_LOCK = threading.Lock()
_DEFAULT_STAGING_POOL: Any | None = None


def _get_default_staging_pool() -> Any:
    global _DEFAULT_STAGING_POOL
    with _DEFAULT_STAGING_POOL_LOCK:
        if _DEFAULT_STAGING_POOL is None:
            from sglang.srt.mem_cache.mongrelkv_kernels import StagingSlabPool

            _DEFAULT_STAGING_POOL = StagingSlabPool()
        return _DEFAULT_STAGING_POOL


class _Phase2RollbackJournal:
    """Transactional Phase-2 rollback journal (F2).

    Records every pool target BEFORE mutating it so any mid-commit exception
    restores ``req_to_token`` slices, restores ``swa_min_pos``, scrubs ONLY the
    newly touched KV slots (preserving any pre-existing RadixCache prefix), and
    scrubs any touched hybrid Mamba/GDN/QSA/ShortConv slot. Each rollback entry
    is guarded by its own ``try/except`` so one scrub failure never aborts
    cleaning remaining targets.
    """

    def __init__(self) -> None:
        self.req_to_token_restores: list[tuple[Any, int, int, int, torch.Tensor]] = []
        self.kv_writes: list[tuple[torch.Tensor, torch.Tensor, bool, int]] = []
        self.mamba_scrubs: list[tuple[Any, int, Any, int | None]] = []
        self.swa_min_pos_restores: list[tuple[Any, int, int]] = []

    def record_req_to_token(
        self,
        req_to_token_pool: Any,
        req_pool_idx: int,
        pos_offset: int,
        n_tokens: int,
    ) -> None:
        if n_tokens <= 0:
            return
        prev = req_to_token_pool.req_to_token[
            req_pool_idx, pos_offset : pos_offset + n_tokens
        ].clone()
        self.req_to_token_restores.append(
            (req_to_token_pool, req_pool_idx, pos_offset, n_tokens, prev)
        )

    def record_swa_min_pos(self, req_to_token_pool: Any, req_pool_idx: int) -> None:
        cpu_buf = getattr(req_to_token_pool, "swa_min_pos_cpu", None)
        if cpu_buf is not None and 0 < req_pool_idx < int(cpu_buf.shape[0]):
            prev = int(cpu_buf[req_pool_idx].item())
            self.swa_min_pos_restores.append((req_to_token_pool, req_pool_idx, prev))

    def record_mamba_slot(
        self,
        req_to_token_pool: Any,
        mamba_slot_idx: int,
        token_to_kv_pool: Any,
        qsa_req_pool_idx: int | None,
    ) -> None:
        self.mamba_scrubs.append(
            (req_to_token_pool, mamba_slot_idx, token_to_kv_pool, qsa_req_pool_idx)
        )

    def rollback(self) -> None:
        for req_pool, rp_idx, prev_min in reversed(self.swa_min_pos_restores):
            try:
                if hasattr(req_pool, "set_swa_min_pos"):
                    req_pool.set_swa_min_pos(rp_idx, prev_min)
            except Exception:
                logger.exception(
                    "MongrelKV Phase-2 rollback failed restoring swa_min_pos for req_pool_idx=%s",
                    rp_idx,
                )
        for req_pool, m_slot, kv_pool, qsa_idx in reversed(self.mamba_scrubs):
            try:
                scrub_injected_hybrid_slot(
                    req_to_token_pool=req_pool,
                    mamba_slot_idx=m_slot,
                    token_to_kv_pool=kv_pool,
                    req_pool_idx=qsa_idx,
                )
            except Exception:
                logger.exception(
                    "MongrelKV Phase-2 rollback failed scrubbing hybrid slot=%s",
                    m_slot,
                )
        for buf, idx, is_hnd, page_size in reversed(self.kv_writes):
            try:
                valid = idx[idx > 0]
                if valid.numel() == 0:
                    continue
                if is_hnd:
                    buf[valid // page_size, :, valid % page_size, :] = 0
                else:
                    buf[valid] = 0
            except Exception:
                logger.exception(
                    "MongrelKV Phase-2 rollback failed zero-scrubbing KV buffer"
                )
        for req_pool, rp_idx, pos_off, n_tok, prev in reversed(
            self.req_to_token_restores
        ):
            try:
                req_pool.write((rp_idx, slice(pos_off, pos_off + n_tok)), prev)
            except Exception:
                logger.exception(
                    "MongrelKV Phase-2 rollback failed restoring req_to_token row=%s [%s:%s]",
                    rp_idx,
                    pos_off,
                    pos_off + n_tok,
                )


def _validate_mkkv_full_layer_numeric(
    layer: MongrelKvLayer,
    *,
    n_tokens: int,
    n_kv_heads: int,
) -> None:
    """Enforce ``spec/SECURITY.md §3.3`` full-page numeric validation when only
    a head shard (TP > 1) or token slice (partial overlap) is being staged."""
    for side_name, d_buf, s_buf in (
        ("K", layer.k_data, layer.k_scales_f16),
        ("V", layer.v_data, layer.v_scales_f16),
    ):
        label = f"MKKV layer {layer.layer_id} {side_name}"
        if layer.quant == "bf16":
            _validate_bf16_slice_finite(d_buf, label)
        elif layer.quant == "int8_g32":
            _validate_mkkv_int8_g32_canonical(d_buf, s_buf, label)
        elif layer.quant == "int4_g32":
            _validate_f16_slice_finite(s_buf, f"{label} scales")
        else:
            raise MongrelKvCodecError(f"unsupported MKKV quant {layer.quant!r}")


def _commit_staged_kv_entries_batched(
    staged: Sequence[
        tuple[
            int,
            tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                bool,
                int,
            ],
        ]
    ],
    *,
    rollback_journal: _Phase2RollbackJournal | None = None,
) -> list[int]:
    """Commit staged KV layers using batched Triton scatter grouped by
    homogeneous ``(idx, is_hnd, page_size, device, dtype, shape[1:], stride)``,
    recording every target in ``rollback_journal`` before mutation (F2)."""
    from sglang.srt.mem_cache.mongrelkv_kernels import scatter_kv_layers_batched

    written_layers: list[int] = [lid for lid, _ in staged]
    if not staged:
        return written_layers

    groups: dict[
        tuple[int, bool, int, str, torch.dtype, tuple[int, ...], tuple[int, ...]],
        tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]],
    ] = {}
    for _lid, (k_buf, v_buf, idx, k_t, v_t, is_hnd, page_size) in staged:
        for buf, src in ((k_buf, k_t), (v_buf, v_t)):
            gkey = (
                id(idx),
                is_hnd,
                page_size,
                str(buf.device),
                buf.dtype,
                tuple(int(d) for d in buf.shape[1:]),
                tuple(int(s) for s in buf.stride()),
            )
            entry = groups.get(gkey)
            if entry is None:
                groups[gkey] = (idx, [buf], [src])
            else:
                entry[1].append(buf)
                entry[2].append(src)

    j_list = rollback_journal.kv_writes if rollback_journal is not None else None
    for (_, is_hnd, page_size, _, _, _, _), (
        idx,
        dst_bufs,
        src_tensors,
    ) in groups.items():
        scatter_kv_layers_batched(
            dst_bufs,
            src_tensors,
            idx,
            is_hnd=is_hnd,
            page_size=page_size,
            rollback_journal=j_list,
        )
    return written_layers


def _stage_mkkv_into_kv_pool(
    page: MongrelKvPage,
    *,
    token_to_kv_pool: Any,
    req_to_token_pool: Any,
    req_pool_idx: int,
    slot_indices: torch.Tensor,
    logical_slot_indices: torch.Tensor | None = None,
    swa_slot_indices: torch.Tensor | None = None,
    pos_offset: int = 0,
    captured_token_origin: int = 0,
    source_token_start: int = 0,
    load_token_count: int | None = None,
    rope_params_by_layer: Mapping[int, RoPELayerParams] | None = None,
    tp_rank: int = 0,
    tp_size: int = 1,
    allow_partial_global_layers: bool = False,
    staging_pool: Any | None = None,
    validate_full_page_numeric: bool = False,
) -> tuple[
    torch.Tensor,
    list[
        tuple[
            int,
            tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                bool,
                int,
            ],
        ]
    ],
    float,
]:
    """Validate, dequantize (via reusable pinned slabs + batched Triton kernels),
    RoPE-rebase, and stage one MKKV page (or partial slice) with zero pool mutation."""
    from sglang.srt.mem_cache.mongrelkv_kernels import (
        dequant_mkkv_bf16_kv_batched,
        dequant_mkkv_int4_g32_kv_batched,
        dequant_mkkv_int8_g32_kv_batched,
    )

    if pos_offset < 0:
        raise MongrelKvInjectionError(f"pos_offset must be >= 0, got {pos_offset}")
    if captured_token_origin < 0:
        raise MongrelKvInjectionError(
            f"captured_token_origin must be >= 0, got {captured_token_origin}"
        )
    src_start = int(source_token_start)
    load_tokens = (
        page.n_tokens - src_start if load_token_count is None else int(load_token_count)
    )
    if src_start < 0 or load_tokens <= 0 or src_start + load_tokens > page.n_tokens:
        raise MongrelKvInjectionError(
            f"invalid MKKV slice [{src_start}, {src_start + load_tokens}) for page n_tokens={page.n_tokens}"
        )
    t_end = src_start + load_tokens
    is_partial_slice = src_start > 0 or load_tokens < page.n_tokens
    if is_partial_slice and page.has_local_layers:
        raise MongrelKvInjectionError(
            f"partial-overlap slice-injection is unsupported for MKKV scope {page.scope!r} containing local SWA layers"
        )
    # RoPE delta ALWAYS uses original page pos_offset - captured_token_origin
    # (never dst_start - captured_token_origin) so partial slices never double-shift!
    delta_pos = pos_offset - captured_token_origin
    if delta_pos != 0 and page.has_local_layers:
        raise MongrelKvInjectionError(
            f"non-zero RoPE delta ({delta_pos} = {pos_offset} - {captured_token_origin}) "
            f"is unsupported for scope {page.scope!r} containing local SWA layers"
        )
    if slot_indices.numel() != load_tokens:
        raise MongrelKvInjectionError(
            f"slot_indices length {slot_indices.numel()} != load_tokens {load_tokens}"
        )
    if not allow_partial_global_layers:
        pool_global_ids = _get_pool_global_layer_ids(token_to_kv_pool)
        if not pool_global_ids:
            raise MongrelKvInjectionError(
                f"target KV pool {type(token_to_kv_pool).__name__} exposes no global "
                f"full-attention layers for MKKV scope {page.scope!r}"
            )
        page_global_ids = {layer.layer_id for layer in page.layers if layer.is_global}
        missing_global = [lid for lid in pool_global_ids if lid not in page_global_ids]
        if missing_global:
            raise MongrelKvInjectionError(
                f"MKKV scope {page.scope!r} (layers={list(page.layer_ids)}) does not cover "
                f"100% of target pool's global full-attention layers "
                f"(expected={list(pool_global_ids)}, missing={missing_global}); "
                "refusing partial global-layer injection (pass allow_partial_global_layers=True "
                "only for explicit partial-global testing)"
            )
    full_bounds = _compute_slot_bounds(slot_indices)
    req_slots = (
        logical_slot_indices if logical_slot_indices is not None else slot_indices
    )
    dst_pos_offset = pos_offset + src_start
    _validate_req_to_token_slots(
        req_to_token_pool,
        req_pool_idx,
        dst_pos_offset,
        req_slots,
        load_tokens,
        prevalidated_min=(
            full_bounds[0]
            if (req_slots is slot_indices and full_bounds is not None)
            else None
        ),
    )

    slab_pool = (
        staging_pool if staging_pool is not None else _get_default_staging_pool()
    )
    t_dq0 = time.perf_counter()
    resolved_swa_slots: torch.Tensor | None = None
    swa_bounds: tuple[int, int] | None = None
    dev_idx_cache: dict[tuple[torch.device, bool], torch.Tensor] = {}

    # Phase 1a: Resolve & validate geometry for ALL layers before any H2D or dequant.
    resolved_layers: list[
        tuple[
            int,
            MongrelKvLayer,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            int,
            int,
            bool,
            int,
        ]
    ] = []
    groups: dict[tuple[str, int, torch.dtype, torch.device, int, int], list[int]] = {}

    for idx_i, layer in enumerate(page.layers):
        k_buf, v_buf, is_swa = _resolve_target_kv_buffers(
            token_to_kv_pool, layer.layer_id, expect_global=layer.is_global
        )
        if is_swa and layer.is_global:
            raise MongrelKvInjectionError(
                f"layer {layer.layer_id} unexpectedly resolved to SWA sub-pool"
            )
        if is_swa:
            if resolved_swa_slots is None:
                resolved_swa_slots = _resolve_swa_slots_for_mkkv(
                    token_to_kv_pool, slot_indices, swa_slot_indices, load_tokens
                )
                swa_bounds = _compute_slot_bounds(resolved_swa_slots)
            target_slots = resolved_swa_slots
            target_bounds = swa_bounds
        else:
            target_slots = slot_indices
            target_bounds = full_bounds
        idx_key = (k_buf.device, is_swa)
        cached_idx = dev_idx_cache.get(idx_key)
        if cached_idx is None:
            cached_idx = target_slots.to(
                device=k_buf.device, dtype=torch.int64, non_blocking=True
            )
            dev_idx_cache[idx_key] = cached_idx

        idx_t, h0, h1, is_hnd, page_size = _validate_kv_slot_geometry(
            k_buf,
            v_buf,
            target_slots,
            n_tokens=load_tokens,
            page_heads=page.n_kv_heads,
            page_hd=layer.head_dim,
            layer_id=layer.layer_id,
            tp_rank=tp_rank,
            tp_size=tp_size,
            prevalidated_bounds=target_bounds,
            precomputed_idx=cached_idx,
        )
        exp_data, exp_scales = _expected_mkkv_layer_lengths(
            layer.quant, page.n_tokens, page.n_kv_heads, layer.head_dim
        )
        for side_name, d_buf, s_buf in (
            ("K", layer.k_data, layer.k_scales_f16),
            ("V", layer.v_data, layer.v_scales_f16),
        ):
            if len(d_buf) != exp_data or len(s_buf) != exp_scales:
                raise MongrelKvCodecError(
                    f"MKKV layer {layer.layer_id} {side_name} ({layer.quant}) buffer length mismatch: "
                    f"got ({len(d_buf)}, {len(s_buf)}), expected ({exp_data}, {exp_scales})"
                )
        if validate_full_page_numeric and (
            is_partial_slice or h0 != 0 or h1 != page.n_kv_heads
        ):
            _validate_mkkv_full_layer_numeric(
                layer, n_tokens=page.n_tokens, n_kv_heads=page.n_kv_heads
            )
        resolved_layers.append(
            (idx_i, layer, k_buf, v_buf, idx_t, h0, h1, is_hnd, page_size)
        )
        if delta_pos == 0:
            gkey = (
                layer.quant,
                layer.head_dim,
                k_buf.dtype,
                k_buf.device,
                h0,
                h1,
            )
            groups.setdefault(gkey, []).append(idx_i)

    staged_by_idx: list[
        tuple[
            int,
            tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                bool,
                int,
            ],
        ]
        | None
    ] = [None] * len(resolved_layers)

    if delta_pos != 0:
        # Non-zero RoPE delta: FP64->FP32 rebase on K slice, slab-transferred to device.
        for (
            idx_i,
            layer,
            k_buf,
            v_buf,
            idx_t,
            h0,
            h1,
            is_hnd,
            page_size,
        ) in resolved_layers:
            rope_p = (
                rope_params_by_layer.get(layer.layer_id)
                if rope_params_by_layer is not None
                else None
            )
            if rope_p is None:
                raise MongrelKvInjectionError(
                    f"non-zero RoPE delta ({delta_pos}) requires RoPELayerParams for layer {layer.layer_id}"
                )
            full_shape = (page.n_tokens, page.n_kv_heads, layer.head_dim)
            k_f32_full = unpack_mkkv_tensor(
                layer.k_data,
                layer.k_scales_f16,
                layer.quant,
                full_shape,
                layer_id=layer.layer_id,
            )
            k_f32_slice = k_f32_full[src_start:t_end, h0:h1, :]
            k_rebased = rebase_rope_keys_f32(
                k_f32_slice, delta_pos=delta_pos, params=rope_p
            )
            v_f32_full = unpack_mkkv_tensor(
                layer.v_data,
                layer.v_scales_f16,
                layer.quant,
                full_shape,
                layer_id=layer.layer_id,
            )
            v_f32_slice = v_f32_full[src_start:t_end, h0:h1, :]
            k_f32_c = np.ascontiguousarray(k_rebased, dtype=np.float32)
            v_f32_c = np.ascontiguousarray(v_f32_slice, dtype=np.float32)
            dev_u8, spans = slab_pool.copy_chunks_to_device(
                (k_f32_c, v_f32_c), k_buf.device
            )
            k_dev_f32 = (
                dev_u8[spans[0][0] : spans[0][0] + spans[0][1]]
                .view(torch.float32)
                .reshape(k_f32_c.shape)
            )
            v_dev_f32 = (
                dev_u8[spans[1][0] : spans[1][0] + spans[1][1]]
                .view(torch.float32)
                .reshape(v_f32_c.shape)
            )
            k_t = (
                k_dev_f32.clone()
                if k_buf.dtype == torch.float32
                else k_dev_f32.to(dtype=k_buf.dtype)
            )
            v_t = (
                v_dev_f32.clone()
                if v_buf.dtype == torch.float32
                else v_dev_f32.to(dtype=v_buf.dtype)
            )
            if k_buf.dtype == torch.float16 and not bool(
                torch.all(torch.isfinite(k_t)) & torch.all(torch.isfinite(v_t))
            ):
                raise MongrelKvCodecError(
                    f"MKKV layer {layer.layer_id} cast to {k_buf.dtype} produced non-finite value"
                )
            staged_by_idx[idx_i] = (
                layer.layer_id,
                (k_buf, v_buf, idx_t, k_t, v_t, is_hnd, page_size),
            )
    else:
        # Zero-delta fast path: 1 slab H2D + 1 batched GPU/Triton dequant per group!
        for (
            quant,
            head_dim,
            target_dtype,
            dev,
            h0,
            h1,
        ), item_indices in groups.items():
            n_layers_g = len(item_indices)
            local_heads = h1 - h0
            n_groups_hd = head_dim // 32
            chunks: list[np.ndarray] = []

            if quant == "bf16":
                full_shape = (page.n_tokens, page.n_kv_heads, head_dim)
                for idx_i in item_indices:
                    layer = resolved_layers[idx_i][1]
                    chunks.append(
                        np.frombuffer(layer.k_data, dtype="<u2").reshape(full_shape)[
                            src_start:t_end, h0:h1, :
                        ]
                    )
                for idx_i in item_indices:
                    layer = resolved_layers[idx_i][1]
                    chunks.append(
                        np.frombuffer(layer.v_data, dtype="<u2").reshape(full_shape)[
                            src_start:t_end, h0:h1, :
                        ]
                    )
                dev_u8, spans = slab_pool.copy_chunks_to_device(chunks, dev)
                k_list = [
                    dev_u8[off : off + ln]
                    .view(torch.int16)
                    .reshape(load_tokens, local_heads, head_dim)
                    for off, ln in spans[:n_layers_g]
                ]
                v_list = [
                    dev_u8[off : off + ln]
                    .view(torch.int16)
                    .reshape(load_tokens, local_heads, head_dim)
                    for off, ln in spans[n_layers_g:]
                ]
                batched_k, batched_v = dequant_mkkv_bf16_kv_batched(
                    torch.stack(k_list, dim=0),
                    torch.stack(v_list, dim=0),
                    target_dtype,
                    what="MKKV BF16",
                )
            elif quant == "int8_g32":
                q_full_sh = (page.n_tokens, page.n_kv_heads, n_groups_hd, 32)
                s_full_sh = (page.n_tokens, page.n_kv_heads, n_groups_hd)
                for idx_i in item_indices:
                    layer = resolved_layers[idx_i][1]
                    chunks.append(
                        np.frombuffer(layer.k_data, dtype=np.int8).reshape(q_full_sh)[
                            src_start:t_end, h0:h1, :, :
                        ]
                    )
                for idx_i in item_indices:
                    layer = resolved_layers[idx_i][1]
                    chunks.append(
                        np.frombuffer(layer.k_scales_f16, dtype="<i2").reshape(
                            s_full_sh
                        )[src_start:t_end, h0:h1, :]
                    )
                for idx_i in item_indices:
                    layer = resolved_layers[idx_i][1]
                    chunks.append(
                        np.frombuffer(layer.v_data, dtype=np.int8).reshape(q_full_sh)[
                            src_start:t_end, h0:h1, :, :
                        ]
                    )
                for idx_i in item_indices:
                    layer = resolved_layers[idx_i][1]
                    chunks.append(
                        np.frombuffer(layer.v_scales_f16, dtype="<i2").reshape(
                            s_full_sh
                        )[src_start:t_end, h0:h1, :]
                    )
                dev_u8, spans = slab_pool.copy_chunks_to_device(chunks, dev)
                kq_l = [
                    dev_u8[off : off + ln]
                    .view(torch.int8)
                    .reshape(load_tokens, local_heads, n_groups_hd, 32)
                    for off, ln in spans[0:n_layers_g]
                ]
                ks_l = [
                    dev_u8[off : off + ln]
                    .view(torch.int16)
                    .reshape(load_tokens, local_heads, n_groups_hd)
                    for off, ln in spans[n_layers_g : 2 * n_layers_g]
                ]
                vq_l = [
                    dev_u8[off : off + ln]
                    .view(torch.int8)
                    .reshape(load_tokens, local_heads, n_groups_hd, 32)
                    for off, ln in spans[2 * n_layers_g : 3 * n_layers_g]
                ]
                vs_l = [
                    dev_u8[off : off + ln]
                    .view(torch.int16)
                    .reshape(load_tokens, local_heads, n_groups_hd)
                    for off, ln in spans[3 * n_layers_g : 4 * n_layers_g]
                ]
                batched_k, batched_v = dequant_mkkv_int8_g32_kv_batched(
                    torch.stack(kq_l, dim=0),
                    torch.stack(ks_l, dim=0),
                    torch.stack(vq_l, dim=0),
                    torch.stack(vs_l, dim=0),
                    target_dtype,
                    validate_canonical=True,
                    what="MKKV INT8_G32",
                )
            elif quant == "int4_g32":
                p_full_sh = (page.n_tokens, page.n_kv_heads, head_dim // 2)
                s_full_sh = (page.n_tokens, page.n_kv_heads, n_groups_hd)
                for idx_i in item_indices:
                    layer = resolved_layers[idx_i][1]
                    chunks.append(
                        np.frombuffer(layer.k_data, dtype=np.int8).reshape(p_full_sh)[
                            src_start:t_end, h0:h1, :
                        ]
                    )
                for idx_i in item_indices:
                    layer = resolved_layers[idx_i][1]
                    chunks.append(
                        np.frombuffer(layer.k_scales_f16, dtype="<i2").reshape(
                            s_full_sh
                        )[src_start:t_end, h0:h1, :]
                    )
                for idx_i in item_indices:
                    layer = resolved_layers[idx_i][1]
                    chunks.append(
                        np.frombuffer(layer.v_data, dtype=np.int8).reshape(p_full_sh)[
                            src_start:t_end, h0:h1, :
                        ]
                    )
                for idx_i in item_indices:
                    layer = resolved_layers[idx_i][1]
                    chunks.append(
                        np.frombuffer(layer.v_scales_f16, dtype="<i2").reshape(
                            s_full_sh
                        )[src_start:t_end, h0:h1, :]
                    )
                dev_u8, spans = slab_pool.copy_chunks_to_device(chunks, dev)
                kp_l = [
                    dev_u8[off : off + ln]
                    .view(torch.int8)
                    .reshape(load_tokens, local_heads, head_dim // 2)
                    for off, ln in spans[0:n_layers_g]
                ]
                ks_l = [
                    dev_u8[off : off + ln]
                    .view(torch.int16)
                    .reshape(load_tokens, local_heads, n_groups_hd)
                    for off, ln in spans[n_layers_g : 2 * n_layers_g]
                ]
                vp_l = [
                    dev_u8[off : off + ln]
                    .view(torch.int8)
                    .reshape(load_tokens, local_heads, head_dim // 2)
                    for off, ln in spans[2 * n_layers_g : 3 * n_layers_g]
                ]
                vs_l = [
                    dev_u8[off : off + ln]
                    .view(torch.int16)
                    .reshape(load_tokens, local_heads, n_groups_hd)
                    for off, ln in spans[3 * n_layers_g : 4 * n_layers_g]
                ]
                batched_k, batched_v = dequant_mkkv_int4_g32_kv_batched(
                    torch.stack(kp_l, dim=0),
                    torch.stack(ks_l, dim=0),
                    torch.stack(vp_l, dim=0),
                    torch.stack(vs_l, dim=0),
                    target_dtype,
                    what="MKKV INT4_G32",
                )
            else:
                raise MongrelKvCodecError(
                    f"unsupported MKKV quantization kind: {quant!r}"
                )

            for g_i, idx_i in enumerate(item_indices):
                _, layer, k_buf, v_buf, idx_t, _h0, _h1, is_hnd, page_size = (
                    resolved_layers[idx_i]
                )
                k_out = batched_k[g_i]
                v_out = batched_v[g_i]
                if v_buf.dtype != target_dtype or v_buf.device != dev:
                    v_out = v_out.to(device=v_buf.device, dtype=v_buf.dtype)
                staged_by_idx[idx_i] = (
                    layer.layer_id,
                    (k_buf, v_buf, idx_t, k_out, v_out, is_hnd, page_size),
                )

    staged = [entry for entry in staged_by_idx if entry is not None]
    dequant_ms = (time.perf_counter() - t_dq0) * 1000.0
    return req_slots, staged, dequant_ms


def _commit_staged_mkkv(
    page: MongrelKvPage,
    *,
    req_to_token_pool: Any,
    req_pool_idx: int,
    pos_offset: int,
    req_slots: torch.Tensor,
    staged: list[
        tuple[
            int,
            tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                bool,
                int,
            ],
        ]
    ],
    dequant_ms: float,
    rollback_journal: _Phase2RollbackJournal | None = None,
) -> MongrelKvInjectResult:
    t_inj0 = time.perf_counter()
    owned_journal = rollback_journal is None
    journal = _Phase2RollbackJournal() if owned_journal else rollback_journal
    assert journal is not None
    try:
        n_tok = int(req_slots.numel())
        journal.record_req_to_token(req_to_token_pool, req_pool_idx, pos_offset, n_tok)
        _write_req_to_token_slots(
            req_to_token_pool, req_pool_idx, pos_offset, req_slots, skip_validation=True
        )
        written_layers = _commit_staged_kv_entries_batched(
            staged, rollback_journal=journal
        )
    except Exception:
        if owned_journal:
            journal.rollback()
        raise
    inject_ms = (time.perf_counter() - t_inj0) * 1000.0
    return MongrelKvInjectResult(
        page_kind="mkkv",
        n_tokens=int(req_slots.numel()),
        pos_offset=pos_offset,
        layers_written=tuple(written_layers),
        dequant_ms=dequant_ms,
        inject_ms=inject_ms,
    )


def inject_mkkv_into_kv_pool(
    page: MongrelKvPage,
    *,
    token_to_kv_pool: Any,
    req_to_token_pool: Any,
    req_pool_idx: int,
    slot_indices: torch.Tensor,
    logical_slot_indices: torch.Tensor | None = None,
    swa_slot_indices: torch.Tensor | None = None,
    pos_offset: int = 0,
    captured_token_origin: int = 0,
    source_token_start: int = 0,
    load_token_count: int | None = None,
    rope_params_by_layer: Mapping[int, RoPELayerParams] | None = None,
    tp_rank: int = 0,
    tp_size: int = 1,
    allow_partial_global_layers: bool = False,
    staging_pool: Any | None = None,
    set_swa_min_pos: bool = True,
) -> MongrelKvInjectResult:
    """Atomically validate, dequantize, RoPE-rebase, and inject an MKKV page into SGLang pools.

    For sparse global-only pages (e.g. ``fa_5_11_17_23`` or ``generic_global``) on
    ``SWAKVPool``, ONLY ``full_kv_pool`` is written; ``swa_kv_pool`` is strictly
    untouched and persistent ``req_to_token_pool.swa_min_pos[req_pool_idx]`` is set
    so SWA attention masks out the unpopulated prefix with zero softmax dilution
    while keeping CUDA/HIP decode graphs active (MKKV-v2 §7).
    """
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

    req_slots, staged, dequant_ms = _stage_mkkv_into_kv_pool(
        page,
        token_to_kv_pool=token_to_kv_pool,
        req_to_token_pool=req_to_token_pool,
        req_pool_idx=req_pool_idx,
        slot_indices=slot_indices,
        logical_slot_indices=logical_slot_indices,
        swa_slot_indices=swa_slot_indices,
        pos_offset=pos_offset,
        captured_token_origin=captured_token_origin,
        source_token_start=source_token_start,
        load_token_count=load_token_count,
        rope_params_by_layer=rope_params_by_layer,
        tp_rank=tp_rank,
        tp_size=tp_size,
        allow_partial_global_layers=allow_partial_global_layers,
        staging_pool=staging_pool,
    )
    dst_pos_offset = pos_offset + int(source_token_start)
    journal = _Phase2RollbackJournal()
    try:
        res = _commit_staged_mkkv(
            page,
            req_to_token_pool=req_to_token_pool,
            req_pool_idx=req_pool_idx,
            pos_offset=dst_pos_offset,
            req_slots=req_slots,
            staged=staged,
            dequant_ms=dequant_ms,
            rollback_journal=journal,
        )
        if (
            set_swa_min_pos
            and isinstance(token_to_kv_pool, SWAKVPool)
            and not page.has_local_layers
            and hasattr(req_to_token_pool, "set_swa_min_pos")
        ):
            journal.record_swa_min_pos(req_to_token_pool, req_pool_idx)
            req_to_token_pool.set_swa_min_pos(req_pool_idx, pos_offset + page.n_tokens)
    except Exception:
        journal.rollback()
        raise
    return res


def _shard_conv_channels_tp(
    wire_2d: np.ndarray,
    *,
    component_specs: tuple[tuple[int, int, bool], ...],
    tp_rank: int,
    tp_size: int,
    layer_idx: int,
) -> np.ndarray:
    """Shard ``(K-1, C)`` conv state per-component by head/group count across TP ranks.

    Each entry in ``component_specs`` is ``(unit_count, unit_width, allow_single_replication)``:
    - GDN (``[Q, K, V]``): ``((nk, dk, False), (nk, dk, False), (nv, dv, False))``.
    - Mamba-2 (``[x, B, C]``): ``((n_heads, head_dim, False), (n_groups, state_size, True),
      (n_groups, state_size, True))``.
    Checks ``unit_count % tp_size == 0`` (never splitting an individual head or group
    across ranks). When ``unit_count == 1`` and ``allow_single_replication`` is True,
    replicates the full group to every rank matching ``extra_groups_for_head_shards``.
    """
    if tp_size <= 1:
        return wire_2d
    if not (0 <= tp_rank < tp_size):
        raise MongrelKvInjectionError(
            f"mamba layer {layer_idx} invalid tp_rank={tp_rank} for tp_size={tp_size}"
        )
    total_dim = sum(units * width for units, width, _ in component_specs)
    if total_dim != int(wire_2d.shape[1]):
        raise MongrelKvInjectionError(
            f"mamba layer {layer_idx} conv component sum {total_dim} != conv_dim {wire_2d.shape[1]}"
        )
    parts: list[np.ndarray] = []
    offset = 0
    for idx, (unit_count, unit_width, allow_single_rep) in enumerate(component_specs):
        comp_dim = unit_count * unit_width
        comp = wire_2d[:, offset : offset + comp_dim]
        offset += comp_dim
        if unit_count % tp_size == 0:
            units_per_rank = unit_count // tp_size
            shard_w = units_per_rank * unit_width
            c0 = tp_rank * shard_w
            parts.append(comp[:, c0 : c0 + shard_w])
        elif allow_single_rep and unit_count == 1:
            parts.append(comp)
        else:
            raise MongrelKvInjectionError(
                f"mamba layer {layer_idx} conv component {idx} "
                f"(unit_count={unit_count}, unit_width={unit_width}) is not divisible "
                f"by tp_size={tp_size}; refusing to split a head/group across TP ranks"
            )
    return np.ascontiguousarray(np.concatenate(parts, axis=1))


def _adapt_conv_state_to_pool(
    conv_f32: np.ndarray,
    *,
    kernel_minus_1: int,
    conv_dim: int,
    target_shape: tuple[int, int],
    layer_idx: int,
    component_specs: tuple[tuple[int, int, bool], ...] | None = None,
    tp_rank: int = 0,
    tp_size: int = 1,
) -> np.ndarray:
    """Adapt Mindfall wire conv layout ``(K-1, conv_dim)`` to SGLang ``MambaPool`` slot layout."""
    if conv_f32.size != kernel_minus_1 * conv_dim:
        raise MongrelKvInjectionError(
            f"mamba layer {layer_idx} conv_state size {conv_f32.size} != {kernel_minus_1 * conv_dim}"
        )
    wire_2d = conv_f32.reshape(kernel_minus_1, conv_dim)
    if tp_size > 1:
        if component_specs is None:
            raise MongrelKvInjectionError(
                f"mamba layer {layer_idx} TP sharding requires explicit conv component_specs"
            )
        wire_2d = _shard_conv_channels_tp(
            wire_2d,
            component_specs=component_specs,
            tp_rank=tp_rank,
            tp_size=tp_size,
            layer_idx=layer_idx,
        )
    eff_conv_dim = int(wire_2d.shape[1])
    if target_shape == (eff_conv_dim, kernel_minus_1):
        return np.ascontiguousarray(wire_2d.T)
    if target_shape == (kernel_minus_1, eff_conv_dim):
        return np.ascontiguousarray(wire_2d)
    raise MongrelKvInjectionError(
        f"mamba layer {layer_idx} conv_state target shape {target_shape} incompatible with "
        f"({eff_conv_dim}, {kernel_minus_1}) / ({kernel_minus_1}, {eff_conv_dim})"
    )


def _adapt_temporal_state_to_pool(
    state_f32: np.ndarray,
    *,
    wire_shape: tuple[int, int, int],
    target_shape: tuple[int, int, int],
    layer_idx: int,
    tp_rank: int = 0,
    tp_size: int = 1,
) -> np.ndarray:
    """Adapt Mindfall wire recurrent state ``wire_shape`` to SGLang ``MambaPool`` temporal shape.

    Both Mindfall/TriPi MHSP GDN (``[NV, DV, DK]``) and CHSP Mamba-2
    (``[ssm_n_heads, ssm_head_dim, ssm_state_size]``) match SGLang's ``MambaPool``
    axis order directly; never silently transpose mismatched axes.
    """
    expected_el = wire_shape[0] * wire_shape[1] * wire_shape[2]
    if state_f32.size != expected_el:
        raise MongrelKvInjectionError(
            f"recurrent layer {layer_idx} state size {state_f32.size} != {expected_el}"
        )
    arr = state_f32.reshape(wire_shape)
    if tp_size > 1:
        if not (0 <= tp_rank < tp_size):
            raise MongrelKvInjectionError(
                f"recurrent layer {layer_idx} invalid tp_rank={tp_rank} for tp_size={tp_size}"
            )
        if wire_shape[0] % tp_size != 0:
            raise MongrelKvInjectionError(
                f"recurrent layer {layer_idx} head count {wire_shape[0]} not divisible by tp_size={tp_size}"
            )
        h_per_rank = wire_shape[0] // tp_size
        h0 = tp_rank * h_per_rank
        arr = arr[h0 : h0 + h_per_rank]
    if target_shape == tuple(int(d) for d in arr.shape):
        return np.ascontiguousarray(arr)
    raise MongrelKvInjectionError(
        f"recurrent layer {layer_idx} target temporal shape {target_shape} incompatible with "
        f"wire shape {tuple(int(d) for d in arr.shape)}"
    )


def _stage_hybrid_kv_layers_batched(
    layer_specs: Sequence[
        tuple[int, bytes | bytearray | memoryview, bytes | bytearray | memoryview]
    ],
    *,
    token_to_kv_pool: Any,
    slot_indices: torch.Tensor,
    full_bounds: tuple[int, int] | None,
    kv_type: int,
    n_pos: int,
    n_kv_heads: int,
    head_dim: int,
    label_prefix: str,
    tp_rank: int = 0,
    tp_size: int = 1,
    staging_pool: Any,
    validate_full_page_numeric: bool = False,
) -> list[
    tuple[
        int,
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            bool,
            int,
        ],
    ]
]:
    """Batch-stage ALL CHSP / MHSP attention KV layers via 1 ``StagingSlabPool``
    H2D + 1 batched GPU/Triton dequant per homogeneous group."""
    from sglang.srt.mem_cache.mongrelkv_kernels import (
        dequant_hybrid_f16_kv_batched,
        dequant_hybrid_q8_0_kv_batched,
    )

    if not layer_specs:
        return []
    head_bytes = _hybrid_kv_head_bytes(kv_type, head_dim, label_prefix)
    exp_len = n_pos * n_kv_heads * head_bytes
    dev_idx_cache: dict[torch.device, torch.Tensor] = {}

    resolved: list[
        tuple[
            int,
            int,
            bytes | bytearray | memoryview,
            bytes | bytearray | memoryview,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
            int,
            int,
            bool,
            int,
        ]
    ] = []
    groups: dict[tuple[torch.dtype, torch.device, int, int], list[int]] = {}
    for idx_i, (lid, k_raw, v_raw) in enumerate(layer_specs):
        if len(k_raw) != exp_len or len(v_raw) != exp_len:
            raise MongrelKvCodecError(
                f"{label_prefix} layer {lid} KV byte length mismatch: "
                f"got ({len(k_raw)}, {len(v_raw)}), expected {exp_len}"
            )
        k_buf, v_buf, _ = _resolve_target_kv_buffers(
            token_to_kv_pool, lid, expect_global=None
        )
        cached_idx = dev_idx_cache.get(k_buf.device)
        if cached_idx is None:
            cached_idx = slot_indices.to(
                device=k_buf.device, dtype=torch.int64, non_blocking=True
            )
            dev_idx_cache[k_buf.device] = cached_idx
        idx_t, h0, h1, is_hnd, page_size = _validate_kv_slot_geometry(
            k_buf,
            v_buf,
            slot_indices,
            n_tokens=n_pos,
            page_heads=n_kv_heads,
            page_hd=head_dim,
            layer_id=lid,
            tp_rank=tp_rank,
            tp_size=tp_size,
            prevalidated_bounds=full_bounds,
            precomputed_idx=cached_idx,
        )
        if validate_full_page_numeric and (h0 != 0 or h1 != n_kv_heads):
            _validate_hybrid_kv_bytes_finite(
                k_raw,
                kv_type=kv_type,
                n_pos=n_pos,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                label=f"{label_prefix} layer {lid} K",
            )
            _validate_hybrid_kv_bytes_finite(
                v_raw,
                kv_type=kv_type,
                n_pos=n_pos,
                n_kv_heads=n_kv_heads,
                head_dim=head_dim,
                label=f"{label_prefix} layer {lid} V",
            )
        resolved.append(
            (idx_i, lid, k_raw, v_raw, k_buf, v_buf, idx_t, h0, h1, is_hnd, page_size)
        )
        gkey = (k_buf.dtype, k_buf.device, h0, h1)
        groups.setdefault(gkey, []).append(idx_i)

    out_by_idx: list[
        tuple[
            int,
            tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                bool,
                int,
            ],
        ]
        | None
    ] = [None] * len(resolved)

    n_groups_hd = head_dim // 32
    for (target_dtype, dev, h0, h1), item_indices in groups.items():
        n_layers_g = len(item_indices)
        local_heads = h1 - h0
        chunks: list[np.ndarray] = []
        if kv_type == 0:
            full_sh = (n_pos, n_kv_heads, head_dim)
            for idx_i in item_indices:
                chunks.append(
                    np.frombuffer(resolved[idx_i][2], dtype="<u2").reshape(full_sh)[
                        :, h0:h1, :
                    ]
                )
            for idx_i in item_indices:
                chunks.append(
                    np.frombuffer(resolved[idx_i][3], dtype="<u2").reshape(full_sh)[
                        :, h0:h1, :
                    ]
                )
            dev_u8, spans = staging_pool.copy_chunks_to_device(chunks, dev)
            k_l = [
                dev_u8[off : off + ln]
                .view(torch.int16)
                .reshape(n_pos, local_heads, head_dim)
                for off, ln in spans[:n_layers_g]
            ]
            v_l = [
                dev_u8[off : off + ln]
                .view(torch.int16)
                .reshape(n_pos, local_heads, head_dim)
                for off, ln in spans[n_layers_g:]
            ]
            batched_k, batched_v = dequant_hybrid_f16_kv_batched(
                torch.stack(k_l, dim=0),
                torch.stack(v_l, dim=0),
                target_dtype,
                what=f"{label_prefix} F16",
            )
        elif kv_type == 1:
            blk_sh = (n_pos, n_kv_heads, n_groups_hd, 34)
            for idx_i in item_indices:
                chunks.append(
                    np.frombuffer(resolved[idx_i][2], dtype=np.uint8).reshape(blk_sh)[
                        :, h0:h1, :, :
                    ]
                )
            for idx_i in item_indices:
                chunks.append(
                    np.frombuffer(resolved[idx_i][3], dtype=np.uint8).reshape(blk_sh)[
                        :, h0:h1, :, :
                    ]
                )
            dev_u8, spans = staging_pool.copy_chunks_to_device(chunks, dev)
            k_l = [
                dev_u8[off : off + ln].reshape(n_pos, local_heads, n_groups_hd, 34)
                for off, ln in spans[:n_layers_g]
            ]
            v_l = [
                dev_u8[off : off + ln].reshape(n_pos, local_heads, n_groups_hd, 34)
                for off, ln in spans[n_layers_g:]
            ]
            batched_k, batched_v = dequant_hybrid_q8_0_kv_batched(
                torch.stack(k_l, dim=0),
                torch.stack(v_l, dim=0),
                target_dtype,
                what=f"{label_prefix} Q8_0",
            )
        else:
            raise MongrelKvCodecError(f"{label_prefix} unsupported kv_type {kv_type!r}")

        for g_i, idx_i in enumerate(item_indices):
            _, lid, _, _, k_buf, v_buf, idx_t, _, _, is_hnd, page_size = resolved[idx_i]
            k_out = batched_k[g_i]
            v_out = batched_v[g_i]
            if v_buf.dtype != target_dtype or v_buf.device != dev:
                v_out = v_out.to(device=v_buf.device, dtype=v_buf.dtype)
            out_by_idx[idx_i] = (
                lid,
                (k_buf, v_buf, idx_t, k_out, v_out, is_hnd, page_size),
            )
    return [item for item in out_by_idx if item is not None]


def _stage_recurrent_layers_batched(
    layer_items: Sequence[
        tuple[
            int,
            int,
            np.ndarray | None,
            bytes | memoryview | None,
            np.ndarray | None,
            bytes | memoryview | None,
        ]
    ],
    *,
    conv_pool: torch.Tensor,
    temporal_pool: torch.Tensor,
    recurrent_quant: str,
    kernel_minus_1: int,
    conv_dim: int,
    ssm_wire_shape: tuple[int, int, int],
    conv_component_specs: tuple[tuple[int, int, bool], ...],
    tp_rank: int,
    tp_size: int,
    staging_pool: Any,
    label: str,
) -> list[tuple[int, torch.Tensor, torch.Tensor]]:
    """Batch-stage ALL Mamba / GDN recurrent layers (e.g. 30 Qwen4 GDN layers)
    in 1 ``StagingSlabPool`` H2D + 1 batched GPU ``Int8Group32`` dequantization
    with AT MOST ONE host synchronization on the happy path (F7, F10) and
    compact TP-owned shard cloning (F4)."""
    from sglang.srt.mem_cache.mongrelkv_kernels import (
        dequant_hybrid_int8_g32_recurrent_batched,
    )

    if not layer_items:
        return []

    conv_target_shape = (int(conv_pool.shape[2]), int(conv_pool.shape[3]))
    temporal_target_shape = (
        int(temporal_pool.shape[2]),
        int(temporal_pool.shape[3]),
        int(temporal_pool.shape[4]),
    )
    n_heads, d1, d2 = ssm_wire_shape
    state_el = n_heads * d1 * d2
    if tp_size > 1:
        if not (0 <= tp_rank < tp_size):
            raise MongrelKvInjectionError(
                f"{label} invalid tp_rank={tp_rank} for tp_size={tp_size}"
            )
        if n_heads % tp_size != 0:
            raise MongrelKvInjectionError(
                f"{label} head count {n_heads} not divisible by tp_size={tp_size}"
            )
        expected_local_shape = (n_heads // tp_size, d1, d2)
    else:
        expected_local_shape = ssm_wire_shape
    if temporal_target_shape != expected_local_shape:
        raise MongrelKvInjectionError(
            f"{label} target temporal shape {temporal_target_shape} incompatible with "
            f"wire shape {expected_local_shape}"
        )

    exp_ssm_raw_len = hybrid_recurrent_encoded_byte_len(
        state_el, recurrent_quant, f"{label} recurrent state"
    )
    chunks: list[bytes | memoryview | np.ndarray] = []
    conv_chunk_idx: list[int] = []
    ssm_chunk_idx: list[int] = []
    ssm_chunk_kind: list[str] = []
    pool_indices: list[int] = []
    layer_ids: list[int] = []
    conv_shapes: list[tuple[int, int]] = []

    for p_idx, lid, conv_arr, raw_conv, ssm_arr, raw_ssm in layer_items:
        if p_idx < 0 or p_idx >= int(temporal_pool.shape[0]):
            raise MongrelKvInjectionError(
                f"{label} layer {lid} pool_idx {p_idx} out of range for MambaPool"
            )
        if conv_arr is None:
            if raw_conv is None:
                raise MongrelKvInjectionError(f"{label} layer {lid} missing conv_state")
            conv_f32_view = np.frombuffer(
                raw_conv, dtype="<f4", count=kernel_minus_1 * conv_dim
            )
        else:
            conv_f32_view = np.asarray(conv_arr, dtype=np.float32).reshape(-1)
        conv_adapted = _adapt_conv_state_to_pool(
            conv_f32_view,
            kernel_minus_1=kernel_minus_1,
            conv_dim=conv_dim,
            target_shape=conv_target_shape,
            layer_idx=lid,
            component_specs=conv_component_specs,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
        conv_chunk_idx.append(len(chunks))
        chunks.append(np.ascontiguousarray(conv_adapted, dtype=np.float32))
        conv_shapes.append((int(conv_adapted.shape[0]), int(conv_adapted.shape[1])))

        if raw_ssm is not None:
            if len(raw_ssm) != exp_ssm_raw_len:
                raise MongrelKvCodecError(
                    f"{label} layer {lid} raw SSM byte length {len(raw_ssm)} != expected {exp_ssm_raw_len}"
                )
            ssm_chunk_idx.append(len(chunks))
            chunks.append(raw_ssm)
            ssm_chunk_kind.append(f"raw_{recurrent_quant}")
        elif ssm_arr is not None:
            ssm_flat = np.ascontiguousarray(ssm_arr, dtype=np.float32).reshape(-1)
            if ssm_flat.size != state_el:
                raise MongrelKvInjectionError(
                    f"{label} layer {lid} SSM state size {ssm_flat.size} != {state_el}"
                )
            ssm_chunk_idx.append(len(chunks))
            chunks.append(ssm_flat)
            ssm_chunk_kind.append("dec_f32")
        else:
            raise MongrelKvInjectionError(f"{label} layer {lid} missing SSM/GDN state")
        pool_indices.append(p_idx)
        layer_ids.append(lid)

    dev = temporal_pool.device
    dev_u8, spans = staging_pool.copy_chunks_to_device(chunks, dev)

    # Aggregate ALL device validation flags into a single list reduced at most ONCE (F7/F10).
    nonfinite_checks: list[tuple[str, torch.Tensor]] = []
    homogeneous_raw_int8 = recurrent_quant == "int8_g32" and all(
        k == "raw_int8_g32" for k in ssm_chunk_kind
    )
    batched_ssm_flat: torch.Tensor | None = None
    if homogeneous_raw_int8:
        raw_rows = [
            dev_u8[spans[ci][0] : spans[ci][0] + spans[ci][1]] for ci in ssm_chunk_idx
        ]
        batched_ssm_flat = dequant_hybrid_int8_g32_recurrent_batched(
            torch.stack(raw_rows, dim=0),
            state_el,
            temporal_pool.dtype,
            what=f"{label} recurrent state",
            out_checks=nonfinite_checks,
        )

    staged_out: list[tuple[int, torch.Tensor, torch.Tensor]] = []
    h_per_rank = n_heads // tp_size if tp_size > 1 else n_heads
    h0 = tp_rank * h_per_rank if tp_size > 1 else 0

    for i, (p_idx, lid) in enumerate(zip(pool_indices, layer_ids, strict=True)):
        c_off, c_ln = spans[conv_chunk_idx[i]]
        c_f32 = dev_u8[c_off : c_off + c_ln].view(torch.float32).reshape(conv_shapes[i])
        nonfinite_checks.append(
            (
                f"{label} layer {lid} conv state contains non-finite value",
                ~torch.all(torch.isfinite(c_f32)),
            )
        )
        if conv_pool.dtype == torch.float32:
            conv_t = c_f32.clone()
        else:
            conv_t = c_f32.to(dtype=conv_pool.dtype)
            nonfinite_checks.append(
                (
                    f"{label} layer {lid} conv cast to {conv_pool.dtype} produced non-finite value",
                    ~torch.all(torch.isfinite(conv_t)),
                )
            )
        if conv_t.device != conv_pool.device:
            conv_t = conv_t.to(device=conv_pool.device)

        if batched_ssm_flat is not None:
            ssm_3d = batched_ssm_flat[i].reshape(ssm_wire_shape)
        else:
            s_off, s_ln = spans[ssm_chunk_idx[i]]
            kind = ssm_chunk_kind[i]
            if kind == "raw_int8_g32":
                ssm_3d = dequant_hybrid_int8_g32_recurrent_batched(
                    dev_u8[s_off : s_off + s_ln].unsqueeze(0),
                    state_el,
                    temporal_pool.dtype,
                    what=f"{label} layer {lid} recurrent state",
                    out_checks=nonfinite_checks,
                )[0].reshape(ssm_wire_shape)
            elif kind == "raw_bf16":
                u16 = (
                    dev_u8[s_off : s_off + s_ln]
                    .view(torch.int16)
                    .reshape(ssm_wire_shape)
                )
                nonfinite_checks.append(
                    (
                        f"{label} layer {lid} BF16 SSM contains non-finite value",
                        torch.any((u16.to(torch.int32) & 0x7F80) == 0x7F80),
                    )
                )
                s_bf16 = u16.view(torch.bfloat16)
                if temporal_pool.dtype == torch.bfloat16:
                    ssm_3d = s_bf16.clone()
                else:
                    ssm_3d = s_bf16.to(dtype=temporal_pool.dtype)
                    nonfinite_checks.append(
                        (
                            f"{label} layer {lid} SSM cast to {temporal_pool.dtype} produced non-finite value",
                            ~torch.all(torch.isfinite(ssm_3d)),
                        )
                    )
            else:
                s_f32 = (
                    dev_u8[s_off : s_off + s_ln]
                    .view(torch.float32)
                    .reshape(ssm_wire_shape)
                )
                nonfinite_checks.append(
                    (
                        f"{label} layer {lid} SSM contains non-finite value",
                        ~torch.all(torch.isfinite(s_f32)),
                    )
                )
                if temporal_pool.dtype == torch.float32:
                    ssm_3d = s_f32.clone()
                else:
                    ssm_3d = s_f32.to(dtype=temporal_pool.dtype)
                    nonfinite_checks.append(
                        (
                            f"{label} layer {lid} SSM cast to {temporal_pool.dtype} produced non-finite value",
                            ~torch.all(torch.isfinite(ssm_3d)),
                        )
                    )

        if tp_size > 1:
            # Materialize compact independently-owned shard (F4) so cached
            # tensors never retain the full multi-rank untyped_storage().
            ssm_3d = ssm_3d[h0 : h0 + h_per_rank].clone(
                memory_format=torch.contiguous_format
            )
        elif batched_ssm_flat is not None:
            # Clone per-layer slice so each cached layer owns compact storage
            # rather than pinning the whole 30-layer batched allocation.
            ssm_3d = ssm_3d.clone(memory_format=torch.contiguous_format)
        staged_out.append((p_idx, conv_t, ssm_3d))

    # Single combined device->host reduction for ALL layers (F7 + F10)!
    if nonfinite_checks:
        any_bad = torch.stack(
            [flag.to(device=dev, dtype=torch.bool) for _, flag in nonfinite_checks]
        ).any()
        if bool(any_bad):
            for err_msg, flag in nonfinite_checks:
                if bool(flag):
                    raise MongrelKvCodecError(err_msg)

    return staged_out


def inject_chsp_into_pools(
    page: CascadeStatePage,
    *,
    token_to_kv_pool: Any,
    req_to_token_pool: Any,
    req_pool_idx: int,
    slot_indices: torch.Tensor,
    logical_slot_indices: torch.Tensor | None = None,
    mamba_slot_idx: int,
    attn_layer_ids: Sequence[int] | None = None,
    tp_rank: int = 0,
    tp_size: int = 1,
    staging_pool: Any | None = None,
    out_hydrated_entry: list[_HydratedPageEntry] | None = None,
) -> MongrelKvInjectResult:
    """Inject a decoded Cascade 3 ``CHSP`` v1/v2 page into SGLang ``MambaPool`` + KV pool
    via reusable pinned slabs, batched GPU/Triton dequant + scatter, and full
    Phase-2 rollback journaling (F2, F4, F7, F10)."""
    from sglang.srt.mem_cache.mongrelkv_kernels import compute_tensors_storage_bytes

    mamba_pool = req_to_token_pool.mamba_pool
    if mamba_pool is None:
        raise MongrelKvInjectionError(
            "CHSP injection requires a HybridReqToTokenPool with an active MambaPool"
        )
    conv_pool = mamba_pool.mamba_cache.conv[0]
    temporal_pool = mamba_pool.mamba_cache.temporal
    if mamba_slot_idx <= 0 or mamba_slot_idx >= int(temporal_pool.shape[1]):
        raise MongrelKvInjectionError(
            f"mamba_slot_idx {mamba_slot_idx} out of valid range [1, {temporal_pool.shape[1]})"
        )
    h = page.header
    if h.n_mamba != int(temporal_pool.shape[0]) or h.n_mamba != int(conv_pool.shape[0]):
        raise MongrelKvInjectionError(
            f"CHSP n_mamba ({h.n_mamba}) != MambaPool layers "
            f"(temporal={temporal_pool.shape[0]}, conv={conv_pool.shape[0]})"
        )
    if slot_indices.numel() != page.envelope.n_pos:
        raise MongrelKvInjectionError(
            f"slot_indices length {slot_indices.numel()} != CHSP n_pos {page.envelope.n_pos}"
        )
    full_bounds = _compute_slot_bounds(slot_indices)
    req_slots = (
        logical_slot_indices if logical_slot_indices is not None else slot_indices
    )
    _validate_req_to_token_slots(
        req_to_token_pool,
        req_pool_idx,
        0,
        req_slots,
        page.envelope.n_pos,
        prevalidated_min=(
            full_bounds[0]
            if (req_slots is slot_indices and full_bounds is not None)
            else None
        ),
    )

    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool

    pattern_str = h.layer_pattern.decode("ascii", errors="replace")
    pattern_mamba_ids: tuple[int, ...] | None = None
    pattern_attn_ids: tuple[int, ...] | None = None
    if pattern_str:
        m_ids = tuple(i for i, ch in enumerate(pattern_str) if ch == "M")
        a_ids = tuple(i for i, ch in enumerate(pattern_str) if ch in ("A", "*"))
        if len(m_ids) != h.n_mamba or len(a_ids) != h.n_attn:
            raise MongrelKvInjectionError(
                f"CHSP layer_pattern {pattern_str!r} has {len(m_ids)} Mamba / {len(a_ids)} "
                f"Attention entries, expected n_mamba={h.n_mamba} / n_attn={h.n_attn}"
            )
        pattern_mamba_ids = m_ids
        pattern_attn_ids = a_ids

    pool_mamba_map = req_to_token_pool.mamba_map
    if pool_mamba_map:
        sorted_pool_mamba = tuple(sorted(pool_mamba_map.keys()))
        if pattern_mamba_ids is not None and pattern_mamba_ids != sorted_pool_mamba:
            raise MongrelKvInjectionError(
                f"CHSP layer_pattern Mamba layers {pattern_mamba_ids} != "
                f"MambaPool layers {sorted_pool_mamba}"
            )
        mamba_pool_indices = tuple(pool_mamba_map[lid] for lid in sorted_pool_mamba)
    else:
        mamba_pool_indices = tuple(range(h.n_mamba))

    if attn_layer_ids is not None:
        resolved_attn_ids = tuple(int(x) for x in attn_layer_ids)
    elif isinstance(token_to_kv_pool, HybridLinearKVPool):
        resolved_attn_ids = tuple(
            sorted(token_to_kv_pool.full_attention_layer_id_mapping.keys())
        )
    elif pattern_attn_ids is not None:
        resolved_attn_ids = pattern_attn_ids
    else:
        resolved_attn_ids = tuple(range(h.n_attn))
    if len(resolved_attn_ids) != h.n_attn:
        raise MongrelKvInjectionError(
            f"CHSP n_attn ({h.n_attn}) != target attention layer count ({len(resolved_attn_ids)})"
        )
    if pattern_attn_ids is not None and resolved_attn_ids != pattern_attn_ids:
        raise MongrelKvInjectionError(
            f"CHSP layer_pattern Attention layers {pattern_attn_ids} != "
            f"target KV pool layers {resolved_attn_ids}"
        )

    slab_pool = (
        staging_pool if staging_pool is not None else _get_default_staging_pool()
    )
    t_dq0 = time.perf_counter()
    if h.ssm_inner_size != h.ssm_n_heads * h.ssm_head_dim:
        raise MongrelKvInjectionError(
            f"CHSP ssm_inner_size ({h.ssm_inner_size}) != "
            f"ssm_n_heads * ssm_head_dim ({h.ssm_n_heads * h.ssm_head_dim})"
        )
    chsp_conv_specs = (
        (h.ssm_n_heads, h.ssm_head_dim, False),
        (h.ssm_n_groups, h.ssm_state_size, True),
        (h.ssm_n_groups, h.ssm_state_size, True),
    )
    recurrent_items = [
        (
            mamba_pool_indices[idx],
            idx,
            ml.conv_state,
            ml.raw_conv_bytes,
            ml.ssm_state,
            ml.raw_ssm_bytes,
        )
        for idx, ml in enumerate(page.mamba_layers)
    ]
    staged_recurrent = _stage_recurrent_layers_batched(
        recurrent_items,
        conv_pool=conv_pool,
        temporal_pool=temporal_pool,
        recurrent_quant=page.envelope.recurrent_quant,
        kernel_minus_1=h.ssm_conv_kernel - 1,
        conv_dim=h.conv_dim,
        ssm_wire_shape=(h.ssm_n_heads, h.ssm_head_dim, h.ssm_state_size),
        conv_component_specs=chsp_conv_specs,
        tp_rank=tp_rank,
        tp_size=tp_size,
        staging_pool=slab_pool,
        label="CHSP",
    )
    staged_kv = _stage_hybrid_kv_layers_batched(
        [
            (lid, al.k_bytes, al.v_bytes)
            for lid, al in zip(resolved_attn_ids, page.attn_layers, strict=True)
        ],
        token_to_kv_pool=token_to_kv_pool,
        slot_indices=slot_indices,
        full_bounds=full_bounds,
        kv_type=h.kv_type,
        n_pos=page.envelope.n_pos,
        n_kv_heads=h.n_kv_heads,
        head_dim=h.head_dim,
        label_prefix="CHSP attn",
        tp_rank=tp_rank,
        tp_size=tp_size,
        staging_pool=slab_pool,
        validate_full_page_numeric=(tp_size > 1),
    )
    dequant_ms = (time.perf_counter() - t_dq0) * 1000.0

    # Phase 2: Atomic commit under rollback journal (F2).
    t_inj0 = time.perf_counter()
    journal = _Phase2RollbackJournal()
    try:
        journal.record_req_to_token(
            req_to_token_pool, req_pool_idx, 0, page.envelope.n_pos
        )
        _write_req_to_token_slots(
            req_to_token_pool, req_pool_idx, 0, req_slots, skip_validation=True
        )
        journal.record_mamba_slot(
            req_to_token_pool, mamba_slot_idx, token_to_kv_pool, None
        )
        for p_idx, conv_t, ssm_t in staged_recurrent:
            conv_pool[p_idx, mamba_slot_idx] = conv_t
            temporal_pool[p_idx, mamba_slot_idx] = ssm_t
        if mamba_pool.replayssm_write_pos is not None:
            mamba_pool.replayssm_write_pos[mamba_slot_idx] = 0
        if mamba_pool.mamba_cache.replayssm_cursor is not None:
            mamba_pool.mamba_cache.replayssm_cursor[:, mamba_slot_idx] = 0

        written_layers = _commit_staged_kv_entries_batched(
            staged_kv, rollback_journal=journal
        )
    except Exception:
        journal.rollback()
        raise
    inject_ms = (time.perf_counter() - t_inj0) * 1000.0

    if out_hydrated_entry is not None:
        kv_srcs = tuple(
            (lid, False, entry[3].clone(), entry[4].clone()) for lid, entry in staged_kv
        )
        rec_srcs = tuple(
            (p_idx, c_t.clone(), s_t.clone()) for p_idx, c_t, s_t in staged_recurrent
        )
        all_t = [t for _, _, k, v in kv_srcs for t in (k, v)] + [
            t for _, c, s in rec_srcs for t in (c, s)
        ]
        out_hydrated_entry.append(
            _HydratedPageEntry(
                page_kind="chsp",
                n_tokens=page.envelope.n_pos,
                layer_ids=tuple(written_layers),
                has_local_layers=False,
                kv_sources=kv_srcs,
                recurrent_sources=rec_srcs,
                total_bytes=compute_tensors_storage_bytes(all_t),
            )
        )

    return MongrelKvInjectResult(
        page_kind="chsp",
        n_tokens=page.envelope.n_pos,
        pos_offset=0,
        layers_written=tuple(written_layers),
        dequant_ms=dequant_ms,
        inject_ms=inject_ms,
        mamba_slot_idx=mamba_slot_idx,
    )


def inject_mhsp_into_pools(
    page: Qwen4StatePage,
    *,
    token_to_kv_pool: Any,
    req_to_token_pool: Any,
    req_pool_idx: int,
    slot_indices: torch.Tensor,
    logical_slot_indices: torch.Tensor | None = None,
    mamba_slot_idx: int,
    qsa_req_pool_idx: int | None = None,
    tp_rank: int = 0,
    tp_size: int = 1,
    staging_pool: Any | None = None,
    out_hydrated_entry: list[_HydratedPageEntry] | None = None,
) -> MongrelKvInjectResult:
    """Inject a Qwen4 ``MHSP`` v1/v2 page into SGLang ``MambaPool`` + QSA/KV/PLE
    pools via reusable pinned slabs, batched GPU/Triton dequant + scatter (<= 1
    host sync across all 30 GDN layers, F7/F10), and full Phase-2 rollback
    journaling (F2, F4)."""
    from sglang.srt.mem_cache.mongrelkv_kernels import compute_tensors_storage_bytes
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

    mamba_pool = req_to_token_pool.mamba_pool
    if mamba_pool is None:
        raise MongrelKvInjectionError(
            "MHSP injection requires a HybridReqToTokenPool with an active MambaPool"
        )
    conv_pool = mamba_pool.mamba_cache.conv[0]
    temporal_pool = mamba_pool.mamba_cache.temporal
    if mamba_slot_idx <= 0 or mamba_slot_idx >= int(temporal_pool.shape[1]):
        raise MongrelKvInjectionError(
            f"mamba_slot_idx {mamba_slot_idx} out of valid range [1, {temporal_pool.shape[1]})"
        )
    h = page.header
    if slot_indices.numel() != page.envelope.n_pos:
        raise MongrelKvInjectionError(
            f"slot_indices length {slot_indices.numel()} != MHSP n_pos {page.envelope.n_pos}"
        )
    full_bounds = _compute_slot_bounds(slot_indices)
    req_slots = (
        logical_slot_indices if logical_slot_indices is not None else slot_indices
    )
    _validate_req_to_token_slots(
        req_to_token_pool,
        req_pool_idx,
        0,
        req_slots,
        page.envelope.n_pos,
        prevalidated_min=(
            full_bounds[0]
            if (req_slots is slot_indices and full_bounds is not None)
            else None
        ),
    )

    gdn_layers = [l for l in page.layers if l.row.layer_type == MHSP_LAYER_TYPE_GDN]
    qsa_layers = [l for l in page.layers if l.row.layer_type == MHSP_LAYER_TYPE_QSA]
    if len(gdn_layers) != int(temporal_pool.shape[0]):
        raise MongrelKvInjectionError(
            f"MHSP GDN layer count ({len(gdn_layers)}) != MambaPool layers ({temporal_pool.shape[0]})"
        )

    slab_pool = (
        staging_pool if staging_pool is not None else _get_default_staging_pool()
    )
    t_dq0 = time.perf_counter()
    gdn_conv_specs = (
        (h.gdn_nk, h.gdn_dk, False),
        (h.gdn_nk, h.gdn_dk, False),
        (h.gdn_nv, h.gdn_dv, False),
    )
    pool_mamba_map = req_to_token_pool.mamba_map
    gdn_items: list[
        tuple[
            int,
            int,
            np.ndarray | None,
            bytes | memoryview | None,
            np.ndarray | None,
            bytes | memoryview | None,
        ]
    ] = []
    for idx, gl in enumerate(gdn_layers):
        has_conv = gl.gdn_conv_state is not None or gl.raw_gdn_conv_bytes is not None
        has_state = gl.gdn_state is not None or gl.raw_gdn_state_bytes is not None
        if not has_conv or not has_state:
            raise MongrelKvInjectionError(
                f"MHSP GDN layer {gl.row.layer_id} missing required conv_state or state "
                f"(presence=0x{gl.row.presence:02x}); refusing partial recurrent hydration"
            )
        if pool_mamba_map:
            if gl.row.layer_id not in pool_mamba_map:
                raise MongrelKvInjectionError(
                    f"MHSP GDN layer {gl.row.layer_id} absent from MambaPool mamba_map "
                    f"{sorted(pool_mamba_map)}"
                )
            pool_idx = pool_mamba_map[gl.row.layer_id]
        else:
            pool_idx = idx
        gdn_items.append(
            (
                pool_idx,
                gl.row.layer_id,
                gl.gdn_conv_state,
                gl.raw_gdn_conv_bytes,
                gl.gdn_state,
                gl.raw_gdn_state_bytes,
            )
        )
    staged_gdn = _stage_recurrent_layers_batched(
        gdn_items,
        conv_pool=conv_pool,
        temporal_pool=temporal_pool,
        recurrent_quant=page.envelope.recurrent_quant,
        kernel_minus_1=h.gdn_dconv - 1,
        conv_dim=h.gdn_c,
        ssm_wire_shape=(h.gdn_nv, h.gdn_dv, h.gdn_dk),
        conv_component_specs=gdn_conv_specs,
        tp_rank=tp_rank,
        tp_size=tp_size,
        staging_pool=slab_pool,
        label="MHSP GDN",
    )

    qsa_kv_specs: list[
        tuple[int, bytes | bytearray | memoryview, bytes | bytearray | memoryview]
    ] = []
    for ql in qsa_layers:
        if ql.k_bytes is None or ql.v_bytes is None:
            raise MongrelKvInjectionError(
                f"MHSP QSA layer {ql.row.layer_id} missing required K/V bytes "
                f"(presence=0x{ql.row.presence:02x}); refusing partial KV hydration"
            )
        qsa_kv_specs.append((ql.row.layer_id, ql.k_bytes, ql.v_bytes))
    staged_qsa_kv = _stage_hybrid_kv_layers_batched(
        qsa_kv_specs,
        token_to_kv_pool=token_to_kv_pool,
        slot_indices=slot_indices,
        full_bounds=full_bounds,
        kv_type=h.kv_type,
        n_pos=page.envelope.n_pos,
        n_kv_heads=h.n_kv_heads,
        head_dim=h.head_dim,
        label_prefix="MHSP QSA",
        tp_rank=tp_rank,
        tp_size=tp_size,
        staging_pool=slab_pool,
        validate_full_page_numeric=(tp_size > 1),
    )

    # Stage & validate QSA indexer buffers and PLE ShortConvPool BEFORE mutating any pool!
    eff_qsa_req_idx = (
        int(qsa_req_pool_idx) if qsa_req_pool_idx is not None else int(req_pool_idx)
    )
    staged_qsa_idx: list[
        tuple[
            int,
            torch.Tensor,
            torch.Tensor,
            tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        ]
    ] = []
    staged_qsa_rope: torch.Tensor | None = None
    if isinstance(token_to_kv_pool, QSATokenToKVPool):
        ring_size = token_to_kv_pool.qsa_ring_size
        ratio = token_to_kv_pool.qsa_compress_ratio
        if ring_size < ratio or ratio > MHSP_INDEXER_RING_ENTRIES:
            raise MongrelKvInjectionError(
                f"QSATokenToKVPool qsa_ring_size ({ring_size}) / qsa_compress_ratio ({ratio}) "
                f"incompatible with MHSP ring ({MHSP_INDEXER_RING_ENTRIES})"
            )
        if (
            eff_qsa_req_idx <= 0
            or eff_qsa_req_idx >= token_to_kv_pool.qsa_num_request_slots
        ):
            raise MongrelKvInjectionError(
                f"qsa_req_pool_idx {eff_qsa_req_idx} out of valid range "
                f"[1, {token_to_kv_pool.qsa_num_request_slots})"
            )
        if h.idx_kpool != ratio:
            raise MongrelKvInjectionError(
                f"MHSP idx_kpool ({h.idx_kpool}) != QSATokenToKVPool qsa_compress_ratio ({ratio})"
            )
        n_pos = page.envelope.n_pos
        p_start = max(0, n_pos - ring_size)
        active_pos_arr = np.arange(p_start, n_pos, dtype=np.int64)
        dst_ring_slots = active_pos_arr % ring_size
        src_ring_slots = active_pos_arr & (MHSP_INDEXER_RING_ENTRIES - 1)
        ring_rope_np = np.zeros((ring_size, 3), dtype=np.int64)
        if active_pos_arr.size > 0:
            ring_rope_np[dst_ring_slots, :] = active_pos_arr[:, None]

        qsa_comp_cache: dict[
            tuple[int, torch.device], tuple[torch.Tensor, int, int, bool]
        ] = {}
        qsa_raw_items: list[
            tuple[
                int,
                torch.Tensor,
                np.ndarray,
                tuple[torch.Tensor, torch.Tensor, np.ndarray] | None,
            ]
        ] = []
        for ql in qsa_layers:
            if ql.indexer_ring is None or ql.indexer_pooled_keys is None:
                raise MongrelKvInjectionError(
                    f"MHSP QSA layer {ql.row.layer_id} missing indexer state "
                    f"(presence=0x{ql.row.presence:02x}) required by QSATokenToKVPool"
                )
            if ql.row.pool_stride != ratio:
                raise MongrelKvInjectionError(
                    f"MHSP QSA layer {ql.row.layer_id} pool_stride ({ql.row.pool_stride}) != "
                    f"QSATokenToKVPool compress ratio ({ratio})"
                )
            if ql.row.layer_id not in token_to_kv_pool.full_attention_layer_id_mapping:
                raise MongrelKvInjectionError(
                    f"MHSP QSA layer {ql.row.layer_id} absent from QSATokenToKVPool mapping"
                )
            local_qsa_idx = token_to_kv_pool.full_attention_layer_id_mapping[
                ql.row.layer_id
            ]
            ring_buf = token_to_kv_pool.qsa_key_state_buffer_pool[local_qsa_idx]
            if int(ring_buf.shape[-1]) != h.idx_hd or int(ring_buf.shape[1]) != 1:
                raise MongrelKvInjectionError(
                    f"MHSP QSA layer {ql.row.layer_id} ring shape mismatch: "
                    f"pool={tuple(ring_buf.shape)}, expected (*, 1, {h.idx_hd})"
                )
            ring_arr = ql.indexer_ring.reshape(MHSP_INDEXER_RING_ENTRIES, h.idx_hd)
            target_ring = np.zeros((ring_size, h.idx_hd), dtype=np.float32)
            if active_pos_arr.size > 0:
                target_ring[dst_ring_slots] = ring_arr[src_ring_slots]
            pooled_entry = None
            if ql.row.n_pool > 0:
                comp_buf = token_to_kv_pool.qsa_compressed_k_buffer_pool[local_qsa_idx]
                if int(comp_buf.shape[-1]) != h.idx_hd or int(comp_buf.shape[1]) != 1:
                    raise MongrelKvInjectionError(
                        f"MHSP QSA layer {ql.row.layer_id} compressed key shape mismatch: "
                        f"pool={tuple(comp_buf.shape)}, expected (*, 1, {h.idx_hd})"
                    )
                ckey = (ql.row.n_pool, comp_buf.device)
                cached_comp = qsa_comp_cache.get(ckey)
                if cached_comp is None:
                    gs_src = slot_indices[::ratio][: ql.row.n_pool]
                    if gs_src.numel() != ql.row.n_pool:
                        raise MongrelKvInjectionError(
                            f"MHSP QSA layer {ql.row.layer_id} group_starts count "
                            f"({gs_src.numel()}) != n_pool ({ql.row.n_pool})"
                        )
                    group_starts = gs_src.to(
                        device=comp_buf.device, dtype=torch.int64, non_blocking=True
                    )
                    comp_slots = group_starts // ratio
                    if not group_starts.is_cuda:
                        unaligned = bool(torch.any((group_starts % ratio) != 0))
                        min_cs = int(comp_slots.min().item())
                        max_cs = int(comp_slots.max().item())
                    else:
                        unaligned_t = torch.any((group_starts % ratio) != 0).to(
                            torch.int64
                        )
                        lo_c, hi_c = torch.aminmax(comp_slots)
                        meta_vals = (
                            torch.stack((unaligned_t, lo_c, hi_c))
                            .to(device="cpu")
                            .tolist()
                        )
                        unaligned = bool(meta_vals[0])
                        min_cs = int(meta_vals[1])
                        max_cs = int(meta_vals[2])
                    cached_comp = (comp_slots, min_cs, max_cs, unaligned)
                    qsa_comp_cache[ckey] = cached_comp
                else:
                    comp_slots, min_cs, max_cs, unaligned = cached_comp
                if unaligned:
                    raise MongrelKvInjectionError(
                        f"MHSP QSA layer {ql.row.layer_id} slot_indices are not aligned "
                        f"to qsa_compress_ratio={ratio}"
                    )
                if min_cs <= 0 or max_cs >= int(comp_buf.shape[0]):
                    raise MongrelKvInjectionError(
                        f"MHSP QSA layer {ql.row.layer_id} compressed slots "
                        f"[{min_cs}, {max_cs}] out of valid range [1, {comp_buf.shape[0]})"
                    )
                pooled_arr = np.ascontiguousarray(
                    ql.indexer_pooled_keys.reshape(ql.row.n_pool, h.idx_hd),
                    dtype=np.float32,
                )
                pooled_entry = (comp_buf, comp_slots, pooled_arr)
            qsa_raw_items.append((local_qsa_idx, ring_buf, target_ring, pooled_entry))

        # Pack ALL QSA rings + pooled keys + rope positions into 1 slab H2D!
        if qsa_raw_items:
            qsa_dev = qsa_raw_items[0][1].device
            qsa_chunks: list[np.ndarray] = [ring_rope_np]
            ring_c_idx: list[int] = []
            pool_c_idx: list[int | None] = []
            for _lidx, _rbuf, r_arr, p_ent in qsa_raw_items:
                ring_c_idx.append(len(qsa_chunks))
                qsa_chunks.append(r_arr)
                if p_ent is not None:
                    pool_c_idx.append(len(qsa_chunks))
                    qsa_chunks.append(p_ent[2])
                else:
                    pool_c_idx.append(None)
            q_dev_u8, q_spans = slab_pool.copy_chunks_to_device(qsa_chunks, qsa_dev)
            rope_off, rope_ln = q_spans[0]
            rope_buf = token_to_kv_pool.qsa_rope_position_buffer
            if rope_buf.numel() > 0:
                staged_qsa_rope = (
                    q_dev_u8[rope_off : rope_off + rope_ln]
                    .view(torch.int64)
                    .reshape(ring_size, 3)
                    .to(device=rope_buf.device, dtype=rope_buf.dtype)
                )
            for idx_q, (local_qsa_idx, ring_buf, r_arr, p_ent) in enumerate(
                qsa_raw_items
            ):
                r_off, r_ln = q_spans[ring_c_idx[idx_q]]
                r_t = (
                    q_dev_u8[r_off : r_off + r_ln]
                    .view(torch.float32)
                    .reshape(r_arr.shape)
                    .to(device=ring_buf.device, dtype=ring_buf.dtype)
                )
                p_staged = None
                pi = pool_c_idx[idx_q]
                if pi is not None and p_ent is not None:
                    comp_buf, comp_slots, p_arr = p_ent
                    p_off, p_ln = q_spans[pi]
                    p_t = (
                        q_dev_u8[p_off : p_off + p_ln]
                        .view(torch.float32)
                        .reshape(p_arr.shape)
                        .to(device=comp_buf.device, dtype=comp_buf.dtype)
                    )
                    p_staged = (comp_buf, comp_slots, p_t)
                staged_qsa_idx.append((local_qsa_idx, ring_buf, r_t, p_staged))

    short_conv_pool = req_to_token_pool.short_conv_pool
    staged_short_conv: tuple[int, torch.Tensor] | None = None
    if short_conv_pool.enabled and short_conv_pool.conv_state is not None:
        if h.ple_index not in short_conv_pool.layer_map:
            raise MongrelKvInjectionError(
                f"MHSP ple_index ({h.ple_index}) not present in ShortConvPool layer_map "
                f"{sorted(short_conv_pool.layer_map)}"
            )
        sc_idx = short_conv_pool.layer_map[h.ple_index]
        sc = short_conv_pool.conv_state
        slot_view = sc[sc_idx, mamba_slot_idx]
        ple_len = (h.ple_conv_k - 1) * h.ple_ngram
        ple_dim = h.hc * h.hidden
        if page.ple_conv is None or page.ple_conv.size != ple_len * ple_dim:
            raise MongrelKvInjectionError(
                f"MHSP ple_conv element count mismatch: expected {ple_len} * {ple_dim}"
            )
        ple_wire_2d = page.ple_conv.reshape(ple_len, ple_dim)
        slot_shape = tuple(int(d) for d in slot_view.shape)
        if slot_shape == (ple_dim, ple_len):
            ple_adapted = np.ascontiguousarray(ple_wire_2d.T, dtype=np.float32)
        elif slot_shape == (ple_len, ple_dim):
            ple_adapted = np.ascontiguousarray(ple_wire_2d, dtype=np.float32)
        else:
            raise MongrelKvInjectionError(
                f"MHSP ple_conv shape mismatch: ShortConvPool slot={slot_shape}, "
                f"expected ({ple_dim}, {ple_len}) or ({ple_len}, {ple_dim})"
            )
        sc_dev_u8, sc_spans = slab_pool.copy_chunks_to_device((ple_adapted,), sc.device)
        sc_off, sc_ln = sc_spans[0]
        sc_t = (
            sc_dev_u8[sc_off : sc_off + sc_ln]
            .view(torch.float32)
            .reshape(ple_adapted.shape)
            .to(device=sc.device, dtype=sc.dtype)
        )
        staged_short_conv = (sc_idx, sc_t)

    dequant_ms = (time.perf_counter() - t_dq0) * 1000.0

    # Phase 2: Atomic commit under rollback journal (F2).
    t_inj0 = time.perf_counter()
    journal = _Phase2RollbackJournal()
    try:
        journal.record_req_to_token(
            req_to_token_pool, req_pool_idx, 0, page.envelope.n_pos
        )
        _write_req_to_token_slots(
            req_to_token_pool, req_pool_idx, 0, req_slots, skip_validation=True
        )
        journal.record_mamba_slot(
            req_to_token_pool,
            mamba_slot_idx,
            token_to_kv_pool,
            eff_qsa_req_idx if isinstance(token_to_kv_pool, QSATokenToKVPool) else None,
        )
        for pool_idx, conv_t, state_t in staged_gdn:
            conv_pool[pool_idx, mamba_slot_idx] = conv_t
            temporal_pool[pool_idx, mamba_slot_idx] = state_t
        if mamba_pool.replayssm_write_pos is not None:
            mamba_pool.replayssm_write_pos[mamba_slot_idx] = 0
        if mamba_pool.mamba_cache.replayssm_cursor is not None:
            mamba_pool.mamba_cache.replayssm_cursor[:, mamba_slot_idx] = 0

        written_layers = _commit_staged_kv_entries_batched(
            staged_qsa_kv, rollback_journal=journal
        )

        if isinstance(token_to_kv_pool, QSATokenToKVPool):
            ring_size = token_to_kv_pool.qsa_ring_size
            ring_base = eff_qsa_req_idx * ring_size
            if (
                staged_qsa_rope is not None
                and token_to_kv_pool.qsa_rope_position_buffer.numel() > 0
            ):
                token_to_kv_pool.qsa_rope_position_buffer[
                    ring_base : ring_base + ring_size
                ] = staged_qsa_rope
            for _lidx, ring_buf, r_t, p_staged in staged_qsa_idx:
                ring_buf[ring_base : ring_base + ring_size, 0, :] = r_t
                if p_staged is not None:
                    comp_buf, comp_slots, p_t = p_staged
                    comp_buf[comp_slots, 0, :] = p_t

        if staged_short_conv is not None:
            sc_idx, sc_tensor = staged_short_conv
            short_conv_pool.conv_state[sc_idx, mamba_slot_idx] = sc_tensor

        ngram_pool = req_to_token_pool.ngram_pool
        tok_hist_tail: tuple[int, ...] = ()
        if ngram_pool.enabled and ngram_pool.context is not None:
            ctx_len = ngram_pool.context_len
            tail = (
                page.tok_hist[-ctx_len:]
                if page.tok_hist.size >= ctx_len
                else page.tok_hist
            )
            tok_hist_tail = tuple(int(x) for x in tail.tolist())
            ctx_vec = np.full((ctx_len,), ngram_pool.eos_token_id, dtype=np.int64)
            if tail.size > 0:
                ctx_vec[ctx_len - tail.size :] = tail.astype(np.int64)
            ngram_pool.set_context(
                torch.tensor(
                    [mamba_slot_idx], dtype=torch.long, device=ngram_pool.device
                ),
                torch.from_numpy(ctx_vec).unsqueeze(0).to(device=ngram_pool.device),
            )
    except Exception:
        journal.rollback()
        raise

    inject_ms = (time.perf_counter() - t_inj0) * 1000.0

    if out_hydrated_entry is not None:
        kv_srcs = tuple(
            (lid, False, entry[3].clone(), entry[4].clone())
            for lid, entry in staged_qsa_kv
        )
        rec_srcs = tuple(
            (p_idx, c_t.clone(), s_t.clone()) for p_idx, c_t, s_t in staged_gdn
        )
        qsa_srcs = tuple(
            (
                local_qsa_idx,
                r_t.clone(),
                p_staged[2].clone() if p_staged is not None else None,
            )
            for local_qsa_idx, _rb, r_t, p_staged in staged_qsa_idx
        )
        rope_clone = staged_qsa_rope.clone() if staged_qsa_rope is not None else None
        sc_clone = (
            (staged_short_conv[0], staged_short_conv[1].clone())
            if staged_short_conv is not None
            else None
        )
        all_t: list[torch.Tensor | None] = (
            [t for _, _, k, v in kv_srcs for t in (k, v)]
            + [t for _, c, s in rec_srcs for t in (c, s)]
            + [r for _, r, _ in qsa_srcs]
            + [p for _, _, p in qsa_srcs if p is not None]
            + ([rope_clone] if rope_clone is not None else [])
            + ([sc_clone[1]] if sc_clone is not None else [])
        )
        out_hydrated_entry.append(
            _HydratedPageEntry(
                page_kind="mhsp",
                n_tokens=page.envelope.n_pos,
                layer_ids=tuple(written_layers),
                has_local_layers=False,
                kv_sources=kv_srcs,
                recurrent_sources=rec_srcs,
                qsa_sources=qsa_srcs,
                qsa_ring_rope=rope_clone,
                short_conv_source=sc_clone,
                tok_hist_tail=tok_hist_tail,
                total_bytes=compute_tensors_storage_bytes(all_t),
            )
        )

    return MongrelKvInjectResult(
        page_kind="mhsp",
        n_tokens=page.envelope.n_pos,
        pos_offset=0,
        layers_written=tuple(written_layers),
        dequant_ms=dequant_ms,
        inject_ms=inject_ms,
        mamba_slot_idx=mamba_slot_idx,
    )


def scrub_injected_hybrid_slot(
    *,
    req_to_token_pool: Any,
    mamba_slot_idx: int,
    token_to_kv_pool: Any | None = None,
    req_pool_idx: int | None = None,
) -> None:
    """Zero-scrub a recurrent state slot (plus PLE & QSA pending ring) on cleanup/eviction."""
    mamba_pool = req_to_token_pool.mamba_pool
    if mamba_pool is None:
        return
    if mamba_slot_idx <= 0 or mamba_slot_idx >= int(
        mamba_pool.mamba_cache.temporal.shape[1]
    ):
        raise MongrelKvInjectionError(
            f"cannot scrub invalid mamba_slot_idx {mamba_slot_idx}"
        )
    idx = torch.tensor([mamba_slot_idx], dtype=torch.int64, device=mamba_pool.device)
    mamba_pool.clear_slots(idx)
    for sibling in mamba_pool._slot_siblings:
        sibling.reset_slots(idx)
    if mamba_pool.replayssm_write_pos is not None:
        mamba_pool.replayssm_write_pos[mamba_slot_idx] = 0
    if mamba_pool.mamba_cache.replayssm_cursor is not None:
        mamba_pool.mamba_cache.replayssm_cursor[:, mamba_slot_idx] = 0
    if token_to_kv_pool is not None and req_pool_idx is not None:
        from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

        if isinstance(token_to_kv_pool, QSATokenToKVPool):
            ring_size = token_to_kv_pool.qsa_ring_size
            lo = req_pool_idx * ring_size
            hi = lo + ring_size
            for buf in token_to_kv_pool.qsa_key_state_buffer_pool:
                buf[lo:hi].zero_()
            if token_to_kv_pool.qsa_rope_position_buffer.numel() > 0:
                token_to_kv_pool.qsa_rope_position_buffer[lo:hi].zero_()


def extract_rope_params_from_model(model: Any) -> dict[int, RoPELayerParams]:
    """Extract per-layer RoPE rebasing metadata from a loaded SGLang model.

    Recognizes standard ``RotaryEmbedding``, ``Gemma4RotaryEmbedding``, and unit-scale
    ``LinearScalingRotaryEmbedding``; any unsupported scaling subclass (YaRN, Llama3,
    DynamicNTK, M-RoPE, DeepSeek, LongRoPE, Fourier, etc.) is recorded with
    ``unsupported_scaling`` so non-zero ``pos_offset`` fails closed instead of silently
    rebasing with the wrong frequencies.
    """
    from sglang.srt.layers.rotary_embedding.base import (
        LinearScalingRotaryEmbedding,
        RotaryEmbedding,
    )
    from sglang.srt.layers.rotary_embedding.rope_variant import (
        Gemma4RotaryEmbedding,
    )

    params: dict[int, RoPELayerParams] = {}
    # Unwrap VLM / CausalLM wrappers cleanly:
    # - Gemma4ForConditionalGeneration stores Gemma4TextModel in _modules["language_model"]
    #   (its .model attribute is a @property, not registered in _modules).
    # - Standard CausalLMs store the text backbone in _modules["model"] or _modules["backbone"].
    # - Nested VLMs may wrap language_model.model.layers or model.language_model.layers.
    inner: Any = model
    for _ in range(3):
        if not isinstance(inner, torch.nn.Module):
            break
        if "layers" in inner._modules:
            break
        nxt = (
            inner._modules.get("language_model")
            or inner._modules.get("model")
            or inner._modules.get("backbone")
        )
        if not isinstance(nxt, torch.nn.Module):
            break
        inner = nxt
    layers = (
        inner.layers
        if isinstance(inner, torch.nn.Module) and "layers" in inner._modules
        else ()
    )
    for layer_idx, layer in enumerate(layers):
        if not isinstance(layer, torch.nn.Module):
            continue
        attn = layer._modules.get("self_attn")
        if attn is None:
            mixer = layer._modules.get("mixer")
            # NemotronHAttentionDecoderLayer mounts pure-NoPE NemotronHAttention on .mixer
            # (never confuse with NemotronHMLP / NemotronHMoE / MambaMixer2).
            if isinstance(mixer, torch.nn.Module) and (
                "attn" in mixer._modules
                or "qkv_proj" in mixer._modules
                or "rotary_emb" in mixer._modules
            ):
                attn = mixer
        if attn is None:
            continue
        rotary = (
            attn._modules.get("rotary_emb")
            if isinstance(attn, torch.nn.Module)
            else None
        )
        if rotary is None:
            rotary = layer._modules.get("rotary_emb")
        if rotary is None:
            params[layer_idx] = RoPELayerParams(rope_dim=0, rope_base=10000.0)
            continue
        has_post_k_norm = (
            isinstance(attn, torch.nn.Module) and "k_norm_after_rope" in attn._modules
        )
        r_cls = type(rotary)
        if r_cls is Gemma4RotaryEmbedding:
            params[layer_idx] = RoPELayerParams(
                rope_dim=int(rotary.rope_angles * 2),
                rope_base=float(rotary.base),
                proportional=True,
                is_neox_style=bool(rotary.is_neox_style),
                freq_scale=1.0,
                has_k_norm_after_rope=has_post_k_norm,
            )
        elif r_cls is RotaryEmbedding:
            params[layer_idx] = RoPELayerParams(
                rope_dim=int(rotary.rotary_dim),
                rope_base=float(rotary.base),
                proportional=False,
                is_neox_style=bool(rotary.is_neox_style),
                freq_scale=1.0,
                has_k_norm_after_rope=has_post_k_norm,
            )
        elif (
            r_cls is LinearScalingRotaryEmbedding
            and len(rotary.scaling_factors) == 1
            and float(rotary.scaling_factors[0]) > 0.0
        ):
            params[layer_idx] = RoPELayerParams(
                rope_dim=int(rotary.rotary_dim),
                rope_base=float(rotary.base),
                proportional=False,
                is_neox_style=bool(rotary.is_neox_style),
                freq_scale=1.0 / float(rotary.scaling_factors[0]),
                has_k_norm_after_rope=has_post_k_norm,
            )
        else:
            params[layer_idx] = RoPELayerParams(
                rope_dim=int(rotary.rotary_dim)
                if isinstance(rotary, RotaryEmbedding)
                else 0,
                rope_base=float(rotary.base)
                if isinstance(rotary, RotaryEmbedding)
                else 10000.0,
                proportional=False,
                is_neox_style=True,
                freq_scale=1.0,
                has_k_norm_after_rope=has_post_k_norm,
                unsupported_scaling=r_cls.__name__,
            )
    return params


def _zero_kv_buffer_slots(buf: torch.Tensor, valid_slots: torch.Tensor) -> None:
    if valid_slots.numel() == 0:
        return
    idx = valid_slots.to(device=buf.device, dtype=torch.int64)
    if buf.ndim == 4:
        page_size = int(buf.shape[2])
        buf[idx // page_size, :, idx % page_size, :] = 0
    else:
        buf[idx] = 0


def _scrub_mapped_swa_peer_slots(
    token_to_kv_pool: Any,
    slot_indices: torch.Tensor,
    *,
    swa_slot_indices: torch.Tensor | None = None,
) -> None:
    """Zero ONLY this request's mapped SWA peer slots on ``SWAKVPool``.

    Prevents cross-tenant SWA KV leakage when a sparse global-only ``MKKV`` page
    uses freshly allocated slots whose SWA peer pages still hold recycled data from
    an earlier tenant, while leaving every other slot in ``swa_kv_pool`` untouched.
    """
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

    if not isinstance(token_to_kv_pool, SWAKVPool):
        return
    if swa_slot_indices is not None:
        swa_slots = swa_slot_indices
    elif token_to_kv_pool.full_to_swa_index_mapping is not None:
        swa_slots = token_to_kv_pool.translate_loc_from_full_to_swa(
            slot_indices.to(
                device=token_to_kv_pool.full_to_swa_index_mapping.device,
                dtype=torch.int64,
            )
        )
    else:
        return
    valid = swa_slots[swa_slots > 0]
    if valid.numel() == 0:
        return
    swa_sub = token_to_kv_pool.swa_kv_pool
    for buf in (*swa_sub.k_buffer, *swa_sub.v_buffer):
        _zero_kv_buffer_slots(buf, valid)


def _scrub_unpopulated_kv_layers(
    token_to_kv_pool: Any,
    populated_layer_ids: set[int],
    slot_indices: torch.Tensor,
    *,
    swa_slot_indices: torch.Tensor | None = None,
) -> None:
    """Zero this request's slots on all KV pool layers NOT populated by a partial MKKV page.

    Covers unpopulated SWA layers on global-only AND partial-SWA scopes (e.g.
    ``fa_plus_22``, ``donor_22_23``) as well as unpopulated full-attention layers
    (e.g. ``donor_23_only``, ``top_17_23``), while skipping any tensor aliased to a
    populated donor layer.
    """
    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, MHATokenToKVPool
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

    valid_full = slot_indices[slot_indices > 0]

    if isinstance(token_to_kv_pool, SWAKVPool):
        populated_buf_ids: set[int] = set()
        for lid in populated_layer_ids:
            entry = token_to_kv_pool.layers_mapping.get(lid)
            if entry is None:
                continue
            local_idx, is_swa = entry
            sub = (
                token_to_kv_pool.swa_kv_pool
                if is_swa
                else token_to_kv_pool.full_kv_pool
            )
            populated_buf_ids.add(id(sub.k_buffer[local_idx]))
            populated_buf_ids.add(id(sub.v_buffer[local_idx]))

        valid_swa: torch.Tensor | None = None
        if swa_slot_indices is not None:
            valid_swa = swa_slot_indices[swa_slot_indices > 0]
        elif token_to_kv_pool.full_to_swa_index_mapping is not None:
            translated = token_to_kv_pool.translate_loc_from_full_to_swa(
                slot_indices.to(
                    device=token_to_kv_pool.full_to_swa_index_mapping.device,
                    dtype=torch.int64,
                )
            )
            valid_swa = translated[translated > 0]

        seen_buf_ids = set(populated_buf_ids)
        for lid, (local_idx, is_swa) in token_to_kv_pool.layers_mapping.items():
            if lid in populated_layer_ids:
                continue
            sub = (
                token_to_kv_pool.swa_kv_pool
                if is_swa
                else token_to_kv_pool.full_kv_pool
            )
            valid = valid_swa if is_swa else valid_full
            if valid is None or valid.numel() == 0:
                continue
            for buf in (sub.k_buffer[local_idx], sub.v_buffer[local_idx]):
                if id(buf) in seen_buf_ids:
                    continue
                seen_buf_ids.add(id(buf))
                _zero_kv_buffer_slots(buf, valid)
        return

    if isinstance(token_to_kv_pool, HybridLinearKVPool):
        if valid_full.numel() == 0:
            return
        sub = token_to_kv_pool.full_kv_pool
        populated_buf_ids = set()
        for lid in populated_layer_ids:
            local_idx = token_to_kv_pool.full_attention_layer_id_mapping.get(lid)
            if local_idx is not None:
                populated_buf_ids.add(id(sub.k_buffer[local_idx]))
                populated_buf_ids.add(id(sub.v_buffer[local_idx]))
        seen_buf_ids = set(populated_buf_ids)
        for lid, local_idx in token_to_kv_pool.full_attention_layer_id_mapping.items():
            if lid in populated_layer_ids:
                continue
            for buf in (sub.k_buffer[local_idx], sub.v_buffer[local_idx]):
                if id(buf) in seen_buf_ids:
                    continue
                seen_buf_ids.add(id(buf))
                _zero_kv_buffer_slots(buf, valid_full)
        return

    if isinstance(token_to_kv_pool, MHATokenToKVPool):
        if valid_full.numel() == 0:
            return
        populated_buf_ids = set()
        for lid in populated_layer_ids:
            local_idx = lid - token_to_kv_pool.start_layer
            if 0 <= local_idx < token_to_kv_pool.layer_num:
                populated_buf_ids.add(id(token_to_kv_pool.k_buffer[local_idx]))
                populated_buf_ids.add(id(token_to_kv_pool.v_buffer[local_idx]))
        seen_buf_ids = set(populated_buf_ids)
        for local_idx in range(token_to_kv_pool.layer_num):
            lid = token_to_kv_pool.start_layer + local_idx
            if lid in populated_layer_ids:
                continue
            for buf in (
                token_to_kv_pool.k_buffer[local_idx],
                token_to_kv_pool.v_buffer[local_idx],
            ):
                if id(buf) in seen_buf_ids:
                    continue
                seen_buf_ids.add(id(buf))
                _zero_kv_buffer_slots(buf, valid_full)


def _pool_geometry_signature(
    token_to_kv_pool: Any, req_to_token_pool: Any
) -> tuple[Any, ...]:
    """Compute a lightweight geometry signature for worker hydrated cache keys."""
    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool, MHATokenToKVPool
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

    kv_sig: tuple[Any, ...]
    if isinstance(token_to_kv_pool, SWAKVPool):
        f_b = (
            token_to_kv_pool.full_kv_pool.k_buffer[0]
            if token_to_kv_pool.full_layer_nums > 0
            else None
        )
        s_b = (
            token_to_kv_pool.swa_kv_pool.k_buffer[0]
            if token_to_kv_pool.swa_layer_nums > 0
            else None
        )
        kv_sig = (
            "swa",
            tuple(sorted(token_to_kv_pool.layers_mapping.items())),
            (str(f_b.device), str(f_b.dtype), tuple(f_b.shape[1:]))
            if f_b is not None
            else None,
            (str(s_b.device), str(s_b.dtype), tuple(s_b.shape[1:]))
            if s_b is not None
            else None,
        )
    elif isinstance(token_to_kv_pool, HybridLinearKVPool):
        f_b = (
            token_to_kv_pool.full_kv_pool.k_buffer[0]
            if token_to_kv_pool.full_kv_pool.k_buffer
            else None
        )
        kv_sig = (
            type(token_to_kv_pool).__name__,
            tuple(sorted(token_to_kv_pool.full_attention_layer_id_mapping.items())),
            (str(f_b.device), str(f_b.dtype), tuple(f_b.shape[1:]))
            if f_b is not None
            else None,
        )
    elif isinstance(token_to_kv_pool, MHATokenToKVPool):
        f_b = token_to_kv_pool.k_buffer[0] if token_to_kv_pool.k_buffer else None
        kv_sig = (
            "mha",
            token_to_kv_pool.start_layer,
            token_to_kv_pool.layer_num,
            (str(f_b.device), str(f_b.dtype), tuple(f_b.shape[1:]))
            if f_b is not None
            else None,
        )
    else:
        kv_sig = (type(token_to_kv_pool).__name__,)

    m_pool = getattr(req_to_token_pool, "mamba_pool", None)
    if m_pool is not None:
        cp = m_pool.mamba_cache.conv[0]
        tp = m_pool.mamba_cache.temporal
        m_sig: Any = (
            str(cp.device),
            str(cp.dtype),
            tuple(cp.shape[0:1]) + tuple(cp.shape[2:]),
            str(tp.dtype),
            tuple(tp.shape[0:1]) + tuple(tp.shape[2:]),
        )
    else:
        m_sig = None
    return (kv_sig, m_sig)


def _materialize_hydrated_mkkv_entry(
    entry: _HydratedPageEntry,
    *,
    page: VerifiedMongrelKvPage,
    token_to_kv_pool: Any,
    req_to_token_pool: Any,
    req_pool_idx: int,
    slot_indices: torch.Tensor,
    logical_slot_indices: torch.Tensor | None,
    swa_slot_indices: torch.Tensor | None,
    rollback_journal: _Phase2RollbackJournal,
) -> MongrelKvInjectResult:
    """Materialize a cached immutable MKKV ``_HydratedPageEntry`` (or partial
    slice ``[src_start : src_start + load_tokens)``) onto fresh destination
    slots via batched GPU D2D scatter (zero parsing, zero H2D, zero aliasing)."""
    t_inj0 = time.perf_counter()
    src_start = int(page.source_token_start)
    load_tokens = page.effective_load_tokens
    t_end = src_start + load_tokens
    if src_start < 0 or load_tokens <= 0 or t_end > entry.n_tokens:
        raise MongrelKvInjectionError(
            f"hydrated MKKV slice [{src_start}, {t_end}) out of range for cached n_tokens={entry.n_tokens}"
        )
    dst_pos_offset = page.pos_offset + src_start
    full_bounds = _compute_slot_bounds(slot_indices)
    req_slots = (
        logical_slot_indices if logical_slot_indices is not None else slot_indices
    )
    _validate_req_to_token_slots(
        req_to_token_pool,
        req_pool_idx,
        dst_pos_offset,
        req_slots,
        load_tokens,
        prevalidated_min=(
            full_bounds[0]
            if (req_slots is slot_indices and full_bounds is not None)
            else None
        ),
    )

    resolved_swa_slots: torch.Tensor | None = None
    swa_bounds: tuple[int, int] | None = None
    dev_idx_cache: dict[tuple[torch.device, bool], torch.Tensor] = {}
    staged: list[
        tuple[
            int,
            tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                bool,
                int,
            ],
        ]
    ] = []
    for lid, is_swa_src, k_src, v_src in entry.kv_sources:
        k_buf, v_buf, is_swa = _resolve_target_kv_buffers(
            token_to_kv_pool, lid, expect_global=(not is_swa_src)
        )
        if is_swa:
            if resolved_swa_slots is None:
                resolved_swa_slots = _resolve_swa_slots_for_mkkv(
                    token_to_kv_pool, slot_indices, swa_slot_indices, load_tokens
                )
                swa_bounds = _compute_slot_bounds(resolved_swa_slots)
            target_slots = resolved_swa_slots
            target_bounds = swa_bounds
        else:
            target_slots = slot_indices
            target_bounds = full_bounds
        idx_key = (k_buf.device, is_swa)
        cached_idx = dev_idx_cache.get(idx_key)
        if cached_idx is None:
            cached_idx = target_slots.to(
                device=k_buf.device, dtype=torch.int64, non_blocking=True
            )
            dev_idx_cache[idx_key] = cached_idx
        idx_t, _h0, _h1, is_hnd, page_size = _validate_kv_slot_geometry(
            k_buf,
            v_buf,
            target_slots,
            n_tokens=load_tokens,
            page_heads=int(k_src.shape[1]),
            page_hd=int(k_src.shape[2]),
            layer_id=lid,
            prevalidated_bounds=target_bounds,
            precomputed_idx=cached_idx,
        )
        k_slice = (
            k_src[src_start:t_end]
            if (src_start > 0 or t_end < entry.n_tokens)
            else k_src
        )
        v_slice = (
            v_src[src_start:t_end]
            if (src_start > 0 or t_end < entry.n_tokens)
            else v_src
        )
        staged.append((lid, (k_buf, v_buf, idx_t, k_slice, v_slice, is_hnd, page_size)))

    rollback_journal.record_req_to_token(
        req_to_token_pool, req_pool_idx, dst_pos_offset, load_tokens
    )
    _write_req_to_token_slots(
        req_to_token_pool, req_pool_idx, dst_pos_offset, req_slots, skip_validation=True
    )
    written_layers = _commit_staged_kv_entries_batched(
        staged, rollback_journal=rollback_journal
    )
    inject_ms = (time.perf_counter() - t_inj0) * 1000.0
    return MongrelKvInjectResult(
        page_kind="mkkv",
        n_tokens=load_tokens,
        pos_offset=dst_pos_offset,
        layers_written=tuple(written_layers),
        dequant_ms=0.0,
        inject_ms=inject_ms,
    )


def _materialize_hydrated_hybrid_entry(
    entry: _HydratedPageEntry,
    *,
    token_to_kv_pool: Any,
    req_to_token_pool: Any,
    req_pool_idx: int,
    slot_indices: torch.Tensor,
    logical_slot_indices: torch.Tensor | None,
    mamba_slot_idx: int,
    qsa_req_pool_idx: int | None,
    rollback_journal: _Phase2RollbackJournal,
) -> MongrelKvInjectResult:
    """Materialize a cached immutable MHSP / CHSP ``_HydratedPageEntry`` onto
    fresh destination KV + Mamba + QSA + ShortConv slots via pure GPU D2D."""
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

    t_inj0 = time.perf_counter()
    mamba_pool = req_to_token_pool.mamba_pool
    if mamba_pool is None:
        raise MongrelKvInjectionError(
            f"{entry.page_kind.upper()} injection requires an active MambaPool"
        )
    conv_pool = mamba_pool.mamba_cache.conv[0]
    temporal_pool = mamba_pool.mamba_cache.temporal
    if mamba_slot_idx <= 0 or mamba_slot_idx >= int(temporal_pool.shape[1]):
        raise MongrelKvInjectionError(
            f"mamba_slot_idx {mamba_slot_idx} out of valid range [1, {temporal_pool.shape[1]})"
        )
    full_bounds = _compute_slot_bounds(slot_indices)
    req_slots = (
        logical_slot_indices if logical_slot_indices is not None else slot_indices
    )
    _validate_req_to_token_slots(
        req_to_token_pool,
        req_pool_idx,
        0,
        req_slots,
        entry.n_tokens,
        prevalidated_min=(
            full_bounds[0]
            if (req_slots is slot_indices and full_bounds is not None)
            else None
        ),
    )

    dev_idx_cache: dict[torch.device, torch.Tensor] = {}
    staged_kv: list[
        tuple[
            int,
            tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                bool,
                int,
            ],
        ]
    ] = []
    for lid, _, k_src, v_src in entry.kv_sources:
        k_buf, v_buf, _ = _resolve_target_kv_buffers(
            token_to_kv_pool, lid, expect_global=None
        )
        cached_idx = dev_idx_cache.get(k_buf.device)
        if cached_idx is None:
            cached_idx = slot_indices.to(
                device=k_buf.device, dtype=torch.int64, non_blocking=True
            )
            dev_idx_cache[k_buf.device] = cached_idx
        idx_t, _h0, _h1, is_hnd, page_size = _validate_kv_slot_geometry(
            k_buf,
            v_buf,
            slot_indices,
            n_tokens=entry.n_tokens,
            page_heads=int(k_src.shape[1]),
            page_hd=int(k_src.shape[2]),
            layer_id=lid,
            prevalidated_bounds=full_bounds,
            precomputed_idx=cached_idx,
        )
        staged_kv.append((lid, (k_buf, v_buf, idx_t, k_src, v_src, is_hnd, page_size)))

    eff_qsa_req_idx = (
        int(qsa_req_pool_idx) if qsa_req_pool_idx is not None else int(req_pool_idx)
    )
    qsa_comp_writes: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    if isinstance(token_to_kv_pool, QSATokenToKVPool) and entry.qsa_sources:
        ratio = token_to_kv_pool.qsa_compress_ratio
        for local_qsa_idx, _r_t, p_t in entry.qsa_sources:
            if p_t is not None:
                comp_buf = token_to_kv_pool.qsa_compressed_k_buffer_pool[local_qsa_idx]
                n_pool = int(p_t.shape[0])
                gs_src = slot_indices[::ratio][:n_pool]
                if gs_src.numel() != n_pool:
                    raise MongrelKvInjectionError(
                        f"MHSP cached QSA group_starts ({gs_src.numel()}) != n_pool ({n_pool})"
                    )
                group_starts = gs_src.to(
                    device=comp_buf.device, dtype=torch.int64, non_blocking=True
                )
                comp_slots = group_starts // ratio
                qsa_comp_writes.append((comp_buf, comp_slots, p_t))

    rollback_journal.record_req_to_token(
        req_to_token_pool, req_pool_idx, 0, entry.n_tokens
    )
    _write_req_to_token_slots(
        req_to_token_pool, req_pool_idx, 0, req_slots, skip_validation=True
    )
    rollback_journal.record_mamba_slot(
        req_to_token_pool,
        mamba_slot_idx,
        token_to_kv_pool,
        eff_qsa_req_idx if isinstance(token_to_kv_pool, QSATokenToKVPool) else None,
    )
    for p_idx, conv_t, ssm_t in entry.recurrent_sources:
        conv_pool[p_idx, mamba_slot_idx] = conv_t
        temporal_pool[p_idx, mamba_slot_idx] = ssm_t
    if mamba_pool.replayssm_write_pos is not None:
        mamba_pool.replayssm_write_pos[mamba_slot_idx] = 0
    if mamba_pool.mamba_cache.replayssm_cursor is not None:
        mamba_pool.mamba_cache.replayssm_cursor[:, mamba_slot_idx] = 0

    written_layers = _commit_staged_kv_entries_batched(
        staged_kv, rollback_journal=rollback_journal
    )

    if isinstance(token_to_kv_pool, QSATokenToKVPool) and entry.qsa_sources:
        ring_size = token_to_kv_pool.qsa_ring_size
        ring_base = eff_qsa_req_idx * ring_size
        if (
            entry.qsa_ring_rope is not None
            and token_to_kv_pool.qsa_rope_position_buffer.numel() > 0
        ):
            token_to_kv_pool.qsa_rope_position_buffer[
                ring_base : ring_base + ring_size
            ] = entry.qsa_ring_rope
        for local_qsa_idx, r_t, _p_t in entry.qsa_sources:
            ring_buf = token_to_kv_pool.qsa_key_state_buffer_pool[local_qsa_idx]
            ring_buf[ring_base : ring_base + ring_size, 0, :] = r_t
        for comp_buf, comp_slots, p_t in qsa_comp_writes:
            comp_buf[comp_slots, 0, :] = p_t

    if entry.short_conv_source is not None:
        sc_pool = req_to_token_pool.short_conv_pool
        if sc_pool.enabled and sc_pool.conv_state is not None:
            sc_idx, sc_t = entry.short_conv_source
            sc_pool.conv_state[sc_idx, mamba_slot_idx] = sc_t

    ngram_pool = req_to_token_pool.ngram_pool
    if ngram_pool.enabled and ngram_pool.context is not None and entry.tok_hist_tail:
        ctx_len = ngram_pool.context_len
        ctx_vec = np.full((ctx_len,), ngram_pool.eos_token_id, dtype=np.int64)
        tail_arr = np.asarray(entry.tok_hist_tail[-ctx_len:], dtype=np.int64)
        if tail_arr.size > 0:
            ctx_vec[ctx_len - tail_arr.size :] = tail_arr
        ngram_pool.set_context(
            torch.tensor([mamba_slot_idx], dtype=torch.long, device=ngram_pool.device),
            torch.from_numpy(ctx_vec).unsqueeze(0).to(device=ngram_pool.device),
        )

    inject_ms = (time.perf_counter() - t_inj0) * 1000.0
    return MongrelKvInjectResult(
        page_kind=entry.page_kind,
        n_tokens=entry.n_tokens,
        pos_offset=0,
        layers_written=tuple(written_layers),
        dequant_ms=0.0,
        inject_ms=inject_ms,
        mamba_slot_idx=mamba_slot_idx,
    )


def apply_mongrel_kv_plan(
    plan: MongrelKvRequestPlan,
    *,
    token_to_kv_pool: Any,
    req_to_token_pool: Any,
    req_pool_idx: int,
    slot_indices: torch.Tensor,
    logical_slot_indices: torch.Tensor | None = None,
    swa_slot_indices: torch.Tensor | None = None,
    mamba_slot_idx: int | None = None,
    qsa_req_pool_idx: int | None = None,
    policy: MongrelKvPolicy | None = None,
    parsed_pages_by_sha256: Mapping[
        str, MongrelKvPage | Qwen4StatePage | CascadeStatePage
    ]
    | None = None,
    rope_params_by_layer: Mapping[int, RoPELayerParams] | None = None,
    tp_rank: int = 0,
    tp_size: int = 1,
    scrub_unpopulated_swa: bool = True,
    allow_partial_global_layers: bool = False,
    staging_pool: Any | None = None,
    hydrated_cache: MongrelKvWorkerCache | None = None,
) -> list[MongrelKvInjectResult]:
    """Execute a verified ``MongrelKvRequestPlan`` against SGLang's live pools.

    Supports full and partial-overlap sliced MKKV plans, reusable pinned slabs,
    bounded tenant-isolated worker GPU hydrated caching (TOCTOU-safe on mutable
    paths), persistent ``swa_min_pos`` for sparse global-only MKKV (Issue 5),
    and atomic Phase-2 rollback journaling on mid-commit failure (F2).
    """
    from sglang.srt.mem_cache.mongrelkv_kernels import compute_tensors_storage_bytes
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

    expected_slots = plan.effective_load_tokens
    if slot_indices.numel() != expected_slots:
        raise MongrelKvInjectionError(
            f"slot_indices length {slot_indices.numel()} != plan effective_load_tokens "
            f"{expected_slots}"
        )
    if (
        logical_slot_indices is not None
        and logical_slot_indices.numel() != expected_slots
    ):
        raise MongrelKvInjectionError(
            f"logical_slot_indices length {logical_slot_indices.numel()} != "
            f"plan effective_load_tokens {expected_slots}"
        )
    if swa_slot_indices is not None and swa_slot_indices.numel() != expected_slots:
        raise MongrelKvInjectionError(
            f"swa_slot_indices length {swa_slot_indices.numel()} != "
            f"plan effective_load_tokens {expected_slots}"
        )

    slab_pool = (
        staging_pool if staging_pool is not None else _get_default_staging_pool()
    )
    policy_dig = policy.policy_digest() if policy is not None else ""
    geom_sig = (
        _pool_geometry_signature(token_to_kv_pool, req_to_token_pool)
        if hydrated_cache is not None
        else None
    )

    def _hydrated_cache_key(page: VerifiedMongrelKvPage) -> tuple[Any, ...]:
        assert hydrated_cache is not None
        delta_pos = (
            page.pos_offset - page.captured_token_origin
            if page.page_kind == "mkkv"
            else 0
        )
        return (
            page.tenant_id or "",
            page.sha256,
            page.crc32 & 0xFFFFFFFF,
            page.page_kind,
            policy_dig,
            hydrated_cache.generation,
            tp_rank,
            tp_size,
            geom_sig,
            delta_pos,
            allow_partial_global_layers,
        )

    # Phase 1: Check worker hydrated cache (with TOCTOU SHA-256 + CRC32 re-check
    # on mutable paths!) and load/verify any uncached pages before mutating any pool.
    loaded_entries: list[
        tuple[
            VerifiedMongrelKvPage,
            MongrelKvPage | Qwen4StatePage | CascadeStatePage | None,
            _HydratedPageEntry | None,
            tuple[Any, ...] | None,
        ]
    ] = []
    mkkv_layer_ids: tuple[int, ...] | None = None
    for page in plan.pages:
        h_key: tuple[Any, ...] | None = None
        h_entry: _HydratedPageEntry | None = None
        raw_blob_verified: bytes | None = None
        verified_digests: tuple[str, int] | None = None

        if hydrated_cache is not None and parsed_pages_by_sha256 is None:
            h_key = _hydrated_cache_key(page)
            if policy is not None and (
                not policy.immutable_page_cache or policy.strict_disk_reverify
            ):
                strict = bool(policy.strict_disk_reverify)
                eff_tenant = page.tenant_id or ""
                used_stat_fast_path = False
                if not strict and not policy.immutable_page_cache:
                    rel = _page_rel_path(policy, page)
                    canon_path, cur_fid = _stat_allowlisted_file(
                        policy.allowed_dir,
                        rel,
                        max_bytes=resolve_max_blob_bytes(),
                        allowed_extensions=ALLOWED_PAGE_EXTENSIONS,
                    )
                    w_meta_key = (eff_tenant, canon_path, policy_dig)
                    cached_wmeta = hydrated_cache.get_path_meta(w_meta_key)
                    if cached_wmeta is not None:
                        if cached_wmeta.file_id != cur_fid:
                            hydrated_cache.evict_stale_path_meta(w_meta_key)
                            hydrated_cache.stat_fast_path_misses += 1
                        else:
                            if not hmac.compare_digest(
                                cached_wmeta.sha256, page.sha256
                            ):
                                raise MongrelKvSecurityError(
                                    f"TOCTOU mismatch: MongrelKV page SHA-256 mismatch "
                                    f"(expected sha256={page.sha256})"
                                )
                            if not hmac.compare_digest(
                                f"{cached_wmeta.crc32 & 0xFFFFFFFF:08x}",
                                f"{page.crc32 & 0xFFFFFFFF:08x}",
                            ):
                                raise MongrelKvSecurityError(
                                    f"TOCTOU mismatch: MongrelKV CRC32 mismatch on worker stat-verified hit "
                                    f"(got 0x{cached_wmeta.crc32 & 0xFFFFFFFF:08x}, expected 0x{page.crc32 & 0xFFFFFFFF:08x})"
                                )
                            if cached_wmeta.page_kind != page.page_kind:
                                raise MongrelKvSecurityError(
                                    f"TOCTOU mismatch: page kind changed from {page.page_kind!r} to {cached_wmeta.page_kind!r}"
                                )
                            h_entry = hydrated_cache.lookup_hit_only(h_key)
                            if h_entry is not None:
                                hydrated_cache.stat_fast_path_hits += 1
                                used_stat_fast_path = True
                            else:
                                hydrated_cache.stat_fast_path_misses += 1
                    else:
                        hydrated_cache.stat_fast_path_misses += 1

                if not used_stat_fast_path:
                    w_epoch_before = hydrated_cache._path_meta_epoch(eff_tenant)
                    (
                        raw_blob_verified,
                        got_sha,
                        got_crc,
                        read_canon,
                        read_fid,
                    ) = _read_and_verify_pinned_blob_with_id(policy, page)
                    verified_digests = (got_sha, got_crc)
                    if not strict and read_fid is not None:
                        hydrated_cache.put_path_meta(
                            (eff_tenant, read_canon, policy_dig),
                            _WorkerPathMetaEntry(
                                file_id=read_fid,
                                canonical_path=read_canon,
                                sha256=got_sha,
                                crc32=got_crc,
                                page_kind=page.page_kind,
                            ),
                            tenant_id=eff_tenant,
                            expected_epoch=w_epoch_before,
                        )
                    h_entry = hydrated_cache.get(h_key)
            else:
                h_entry = hydrated_cache.get(h_key)

        if h_entry is not None:
            if page.page_kind == "mkkv":
                if mkkv_layer_ids is None:
                    mkkv_layer_ids = h_entry.layer_ids
                elif h_entry.layer_ids != mkkv_layer_ids:
                    raise MongrelKvInjectionError(
                        f"multi-page MKKV request mixes incompatible layer scopes: "
                        f"{mkkv_layer_ids} vs {h_entry.layer_ids}"
                    )
            loaded_entries.append((page, None, h_entry, h_key))
            continue

        if parsed_pages_by_sha256 is not None and page.sha256 in parsed_pages_by_sha256:
            parsed = parsed_pages_by_sha256[page.sha256]
        elif policy is not None:
            # Worker fast path: TOCTOU SHA-256 + CRC32 strictly verified; skip
            # CPU 30L GDN FP32 expansion via decode_recurrent_states=False so
            # GPU batched dequant validates + hydrates in <= 1 host sync!
            parsed = load_verified_page_payload(
                policy,
                page,
                validate_numeric=False,
                decode_recurrent_states=False,
                raw_blob_override=raw_blob_verified,
                precomputed_verified_digests=verified_digests,
            )
        else:
            raise MongrelKvSecurityError(
                "apply_mongrel_kv_plan requires either policy or parsed_pages_by_sha256"
            )
        if page.page_kind == "mkkv":
            assert isinstance(parsed, MongrelKvPage)
            if mkkv_layer_ids is None:
                mkkv_layer_ids = parsed.layer_ids
            elif parsed.layer_ids != mkkv_layer_ids:
                raise MongrelKvInjectionError(
                    f"multi-page MKKV request mixes incompatible layer scopes: "
                    f"{mkkv_layer_ids} vs {parsed.layer_ids}"
                )
        loaded_entries.append((page, parsed, None, h_key))

    # Build contiguous slot spans matching plan.pages order (supports both full
    # plans starting at 0 and partial-overlap sliced plans starting at > 0).
    slot_spans: list[tuple[int, int]] = []
    slot_cursor = 0
    for page, _, _, _ in loaded_entries:
        n_tok = page.effective_load_tokens
        slot_spans.append((slot_cursor, slot_cursor + n_tok))
        slot_cursor += n_tok

    # Phase 2 (MKKV): Stage ALL uncached MKKV pages before committing ANY pool
    # mutation, then commit all pages atomically under ONE _Phase2RollbackJournal!
    if loaded_entries and all(p.page_kind == "mkkv" for p, _, _, _ in loaded_entries):
        staged_mkkv_pages: list[
            tuple[
                VerifiedMongrelKvPage,
                MongrelKvPage | None,
                _HydratedPageEntry | None,
                tuple[Any, ...] | None,
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor | None,
                list[Any] | None,
                float,
            ]
        ] = []
        for (page, parsed, h_entry, h_key), (s0, s1) in zip(
            loaded_entries, slot_spans, strict=True
        ):
            page_slots = slot_indices[s0:s1]
            page_logical_slots = (
                logical_slot_indices[s0:s1]
                if logical_slot_indices is not None
                else None
            )
            page_swa_slots = (
                swa_slot_indices[s0:s1] if swa_slot_indices is not None else None
            )
            if h_entry is not None:
                staged_mkkv_pages.append(
                    (
                        page,
                        None,
                        h_entry,
                        h_key,
                        page_slots,
                        page_logical_slots,
                        page_swa_slots,
                        None,
                        None,
                        0.0,
                    )
                )
            else:
                assert isinstance(parsed, MongrelKvPage)
                req_slots, staged, dequant_ms = _stage_mkkv_into_kv_pool(
                    parsed,
                    token_to_kv_pool=token_to_kv_pool,
                    req_to_token_pool=req_to_token_pool,
                    req_pool_idx=req_pool_idx,
                    slot_indices=page_slots,
                    logical_slot_indices=page_logical_slots,
                    swa_slot_indices=page_swa_slots,
                    pos_offset=page.pos_offset,
                    captured_token_origin=page.captured_token_origin,
                    source_token_start=page.source_token_start,
                    load_token_count=page.load_token_count,
                    rope_params_by_layer=rope_params_by_layer,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    allow_partial_global_layers=allow_partial_global_layers,
                    staging_pool=slab_pool,
                    validate_full_page_numeric=(parsed_pages_by_sha256 is None),
                )
                staged_mkkv_pages.append(
                    (
                        page,
                        parsed,
                        None,
                        h_key,
                        page_slots,
                        page_logical_slots,
                        page_swa_slots,
                        req_slots,
                        staged,
                        dequant_ms,
                    )
                )

        journal = _Phase2RollbackJournal()
        results: list[MongrelKvInjectResult] = []
        new_cache_entries: list[tuple[tuple[Any, ...], _HydratedPageEntry]] = []
        all_global_only = True
        try:
            for (
                page,
                parsed,
                h_entry,
                h_key,
                page_slots,
                page_logical_slots,
                page_swa_slots,
                req_slots,
                staged,
                dequant_ms,
            ) in staged_mkkv_pages:
                if h_entry is not None:
                    if h_entry.has_local_layers:
                        all_global_only = False
                    res = _materialize_hydrated_mkkv_entry(
                        h_entry,
                        page=page,
                        token_to_kv_pool=token_to_kv_pool,
                        req_to_token_pool=req_to_token_pool,
                        req_pool_idx=req_pool_idx,
                        slot_indices=page_slots,
                        logical_slot_indices=page_logical_slots,
                        swa_slot_indices=page_swa_slots,
                        rollback_journal=journal,
                    )
                    populated_ids = set(h_entry.layer_ids)
                else:
                    assert (
                        parsed is not None
                        and req_slots is not None
                        and staged is not None
                    )
                    if parsed.has_local_layers:
                        all_global_only = False
                    dst_pos_offset = page.pos_offset + int(page.source_token_start)
                    res = _commit_staged_mkkv(
                        parsed,
                        req_to_token_pool=req_to_token_pool,
                        req_pool_idx=req_pool_idx,
                        pos_offset=dst_pos_offset,
                        req_slots=req_slots,
                        staged=staged,
                        dequant_ms=dequant_ms,
                        rollback_journal=journal,
                    )
                    populated_ids = set(parsed.layer_ids)
                    is_full_page = (
                        page.source_token_start == 0
                        and page.effective_load_tokens == parsed.n_tokens
                    )
                    if (
                        hydrated_cache is not None
                        and h_key is not None
                        and is_full_page
                    ):
                        layer_is_swa = {
                            layer.layer_id: (not layer.is_global)
                            for layer in parsed.layers
                        }
                        kv_srcs = tuple(
                            (
                                lid,
                                layer_is_swa.get(lid, False),
                                entry[3].clone(memory_format=torch.contiguous_format),
                                entry[4].clone(memory_format=torch.contiguous_format),
                            )
                            for lid, entry in staged
                        )
                        all_t = [t for _, _, k, v in kv_srcs for t in (k, v)]
                        new_cache_entries.append(
                            (
                                h_key,
                                _HydratedPageEntry(
                                    page_kind="mkkv",
                                    n_tokens=parsed.n_tokens,
                                    layer_ids=parsed.layer_ids,
                                    has_local_layers=parsed.has_local_layers,
                                    kv_sources=kv_srcs,
                                    total_bytes=compute_tensors_storage_bytes(all_t),
                                ),
                            )
                        )
                results.append(res)
                if scrub_unpopulated_swa:
                    _scrub_unpopulated_kv_layers(
                        token_to_kv_pool,
                        populated_ids,
                        page_slots,
                        swa_slot_indices=page_swa_slots,
                    )

            # Issue 5 (MKKV-v2 §7): set persistent swa_min_pos on sparse global-only
            # MKKV requests so SWA layers exclude unpopulated prefix slots with
            # zero softmax dilution while preserving CUDA/HIP decode graphs!
            if (
                all_global_only
                and isinstance(token_to_kv_pool, SWAKVPool)
                and plan.total_injected_tokens > 0
                and hasattr(req_to_token_pool, "set_swa_min_pos")
            ):
                journal.record_swa_min_pos(req_to_token_pool, req_pool_idx)
                req_to_token_pool.set_swa_min_pos(
                    req_pool_idx, plan.total_injected_tokens
                )
        except Exception:
            journal.rollback()
            raise

        if hydrated_cache is not None:
            for k_c, entry_c in new_cache_entries:
                hydrated_cache.put(k_c, entry_c)
        return results

    # Hybrid MHSP / CHSP path (single page per plan).
    results = []
    for (page, parsed, h_entry, h_key), (s0, s1) in zip(
        loaded_entries, slot_spans, strict=True
    ):
        page_slots = slot_indices[s0:s1]
        page_logical_slots = (
            logical_slot_indices[s0:s1] if logical_slot_indices is not None else None
        )
        if page.page_kind in ("chsp", "mhsp"):
            if mamba_slot_idx is None:
                raise MongrelKvInjectionError(
                    f"{page.page_kind.upper()} injection requires an allocated mamba_slot_idx"
                )
            if h_entry is not None:
                journal = _Phase2RollbackJournal()
                try:
                    results.append(
                        _materialize_hydrated_hybrid_entry(
                            h_entry,
                            token_to_kv_pool=token_to_kv_pool,
                            req_to_token_pool=req_to_token_pool,
                            req_pool_idx=req_pool_idx,
                            slot_indices=page_slots,
                            logical_slot_indices=page_logical_slots,
                            mamba_slot_idx=mamba_slot_idx,
                            qsa_req_pool_idx=qsa_req_pool_idx,
                            rollback_journal=journal,
                        )
                    )
                except Exception:
                    journal.rollback()
                    raise
            else:
                captured_entry: list[_HydratedPageEntry] | None = (
                    [] if (hydrated_cache is not None and h_key is not None) else None
                )
                if page.page_kind == "chsp":
                    assert isinstance(parsed, CascadeStatePage)
                    results.append(
                        inject_chsp_into_pools(
                            parsed,
                            token_to_kv_pool=token_to_kv_pool,
                            req_to_token_pool=req_to_token_pool,
                            req_pool_idx=req_pool_idx,
                            slot_indices=page_slots,
                            logical_slot_indices=page_logical_slots,
                            mamba_slot_idx=mamba_slot_idx,
                            tp_rank=tp_rank,
                            tp_size=tp_size,
                            staging_pool=slab_pool,
                            out_hydrated_entry=captured_entry,
                        )
                    )
                else:
                    assert isinstance(parsed, Qwen4StatePage)
                    results.append(
                        inject_mhsp_into_pools(
                            parsed,
                            token_to_kv_pool=token_to_kv_pool,
                            req_to_token_pool=req_to_token_pool,
                            req_pool_idx=req_pool_idx,
                            slot_indices=page_slots,
                            logical_slot_indices=page_logical_slots,
                            mamba_slot_idx=mamba_slot_idx,
                            qsa_req_pool_idx=qsa_req_pool_idx,
                            tp_rank=tp_rank,
                            tp_size=tp_size,
                            staging_pool=slab_pool,
                            out_hydrated_entry=captured_entry,
                        )
                    )
                if hydrated_cache is not None and h_key is not None and captured_entry:
                    hydrated_cache.put(h_key, captured_entry[0])
        else:
            raise MongrelKvCodecError(
                f"unsupported MongrelKV page_kind {page.page_kind!r}"
            )
    return results


# ---------------------------------------------------------------------------
# Symmetric Pool-to-Page Extractors (MKKV v1/v2, CHSP v1/v2, MHSP v1/v2)
# ---------------------------------------------------------------------------


def _read_kv_slots(
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    slot_indices: torch.Tensor,
    *,
    layer_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Read finite FP32 ``(n_tokens, n_kv_heads, head_dim)`` K/V from NHD 3D or HND 4D pool."""
    if (
        k_buf.ndim not in (3, 4)
        or v_buf.ndim != k_buf.ndim
        or k_buf.shape != v_buf.shape
    ):
        raise MongrelKvInjectionError(
            f"layer {layer_id} KV buffer must be matching 3D (NHD) or 4D (HND), "
            f"got K={tuple(k_buf.shape)}, V={tuple(v_buf.shape)}"
        )
    idx = slot_indices.to(device=k_buf.device, dtype=torch.int64).reshape(-1)
    if idx.numel() == 0:
        raise MongrelKvInjectionError(
            f"layer {layer_id} slot_indices must be non-empty"
        )
    is_hnd = k_buf.ndim == 4
    if is_hnd:
        page_size = int(k_buf.shape[2])
        pool_slots = int(k_buf.shape[0]) * page_size
    else:
        page_size = 1
        pool_slots = int(k_buf.shape[0])
    min_idx = int(idx.min().item())
    max_idx = int(idx.max().item())
    if min_idx <= 0 or max_idx >= pool_slots:
        raise MongrelKvInjectionError(
            f"layer {layer_id} slot indices [{min_idx}, {max_idx}] out of valid range [1, {pool_slots})"
        )
    if is_hnd:
        page_idx = idx // page_size
        page_off = idx % page_size
        k_sel = k_buf[page_idx, :, page_off, :]
        v_sel = v_buf[page_idx, :, page_off, :]
    else:
        k_sel = k_buf[idx]
        v_sel = v_buf[idx]
    k_f32 = k_sel.detach().to(device="cpu", dtype=torch.float32).numpy().copy()
    v_f32 = v_sel.detach().to(device="cpu", dtype=torch.float32).numpy().copy()
    if not bool(np.all(np.isfinite(k_f32))) or not bool(np.all(np.isfinite(v_f32))):
        raise MongrelKvCodecError(
            f"extracted KV for layer {layer_id} contains non-finite values"
        )
    return k_f32, v_f32


def extract_mkkv_from_kv_pool(
    *,
    token_to_kv_pool: Any,
    slot_indices: torch.Tensor,
    scope: str = "fa_5_11_17_23",
    quant: str | None = None,
    layer_quants: Mapping[int, str] | None = None,
    swa_slot_indices: torch.Tensor | None = None,
    strict_bolt_geometry: bool = False,
    tp_size: int = 1,
) -> tuple[bytes, MongrelKvPage]:
    """Extract an ``MKKV`` v1 (uniform ``quant``) or v2 (``layer_quants``) page from SGLang KV pools.

    Supports ``SWAKVPool`` (reading global layers from ``full_kv_pool`` and local layers
    via SWA slot translation), ``HybridLinearKVPool``, and ``MHATokenToKVPool`` (NHD 3D & HND 4D).
    When ``scope="generic_global"`` or ``scope="auto"``, dynamically discovers all global
    full-attention layer IDs from ``token_to_kv_pool`` (using ``fa_5_11_17_23`` under
    ``"auto"`` when the pool matches Bolt E4B's exact ``(5, 11, 17, 23)`` global layout,
    and ``generic_global`` ``scope_id=8`` for Gemma 4 30L/60L/E2B and pure-GQA models).
    """
    if tp_size != 1:
        raise MongrelKvInjectionError(
            f"single-rank MKKV extraction requires tp_size == 1 (got tp_size={tp_size})"
        )
    if scope not in SCOPE_TO_WIRE_ID and scope != "auto":
        raise MongrelKvCodecError(f"unknown MKKV scope: {scope!r}")
    if (quant is None) == (layer_quants is None):
        raise MongrelKvCodecError(
            "extract_mkkv_from_kv_pool requires exactly one of 'quant' (v1) or 'layer_quants' (v2)"
        )
    n_tokens = int(slot_indices.numel())
    if n_tokens <= 0:
        raise MongrelKvInjectionError(
            "extract_mkkv_from_kv_pool requires non-empty slot_indices"
        )

    if scope in ("generic_global", "auto"):
        pool_global_ids = _get_pool_global_layer_ids(token_to_kv_pool)
        if not pool_global_ids:
            raise MongrelKvInjectionError(
                f"cannot extract MKKV with scope={scope!r}: KV pool has no global full-attention layers"
            )
        if scope == "auto" and pool_global_ids == SCOPE_LAYERS_MAP["fa_5_11_17_23"]:
            effective_scope = "fa_5_11_17_23"
        else:
            effective_scope = "generic_global"
        if effective_scope == "generic_global" and strict_bolt_geometry:
            raise MongrelKvCodecError(
                "MKKV scope 'generic_global' (scope_id=8) is rejected under strict_bolt_geometry"
            )
        if len(pool_global_ids) > MAX_MONGREL_KV_LAYERS:
            raise MongrelKvCodecError(
                f"MKKV 'generic_global' n_layers ({len(pool_global_ids)}) exceeds max {MAX_MONGREL_KV_LAYERS}"
            )
        exp_layers = pool_global_ids
    else:
        effective_scope = scope
        exp_layers = SCOPE_LAYERS_MAP[scope]

    resolved_swa_slots: torch.Tensor | None = None
    layers_kv: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    n_kv_heads: int | None = None

    for lid in exp_layers:
        exp_global = (
            True if effective_scope == "generic_global" else is_global_layer(lid)
        )
        k_buf, v_buf, is_swa = _resolve_target_kv_buffers(
            token_to_kv_pool, lid, expect_global=exp_global
        )
        if is_swa:
            if resolved_swa_slots is None:
                resolved_swa_slots = _resolve_swa_slots_for_mkkv(
                    token_to_kv_pool, slot_indices, swa_slot_indices, n_tokens
                )
            target_slots = resolved_swa_slots
        else:
            target_slots = slot_indices
        k_f32, v_f32 = _read_kv_slots(k_buf, v_buf, target_slots, layer_id=lid)
        if n_kv_heads is None:
            n_kv_heads = int(k_f32.shape[1])
        elif int(k_f32.shape[1]) != n_kv_heads:
            raise MongrelKvInjectionError(
                f"inconsistent n_kv_heads across extracted MKKV layers: "
                f"layer {lid} has {k_f32.shape[1]} != {n_kv_heads}"
            )
        layers_kv[lid] = (k_f32, v_f32)

    assert n_kv_heads is not None
    if quant is not None:
        blob = encode_mongrel_kv_v1(
            scope=effective_scope,
            quant=quant,
            n_tokens=n_tokens,
            layers_kv=layers_kv,
            n_kv_heads=n_kv_heads,
            strict_bolt_geometry=strict_bolt_geometry,
        )
    else:
        assert layer_quants is not None
        blob = encode_mongrel_kv_v2(
            scope=effective_scope,
            n_tokens=n_tokens,
            layers_kv=layers_kv,
            layer_quants=layer_quants,
            n_kv_heads=n_kv_heads,
            strict_bolt_geometry=strict_bolt_geometry,
        )
    return blob, parse_mongrel_kv(
        blob, strict_bolt_geometry=strict_bolt_geometry, validate_numeric=True
    )


def _extract_conv_state_from_pool(
    conv_tensor: torch.Tensor,
    *,
    kernel_minus_1: int,
    conv_dim: int,
    layer_idx: int,
) -> np.ndarray:
    """Read one slot's conv state into canonical wire `(K-1, conv_dim)` finite FP32."""
    arr = conv_tensor.detach().to(device="cpu", dtype=torch.float32).numpy()
    if not bool(np.all(np.isfinite(arr))):
        raise MongrelKvCodecError(
            f"extracted conv_state for layer {layer_idx} contains non-finite values"
        )
    shape = tuple(int(d) for d in arr.shape)
    if shape == (conv_dim, kernel_minus_1):
        return np.ascontiguousarray(arr.T, dtype=np.float32).reshape(-1)
    if shape == (kernel_minus_1, conv_dim):
        return np.ascontiguousarray(arr, dtype=np.float32).reshape(-1)
    raise MongrelKvInjectionError(
        f"mamba layer {layer_idx} conv_state shape {shape} incompatible with "
        f"({conv_dim}, {kernel_minus_1}) / ({kernel_minus_1}, {conv_dim})"
    )


def extract_chsp_from_pools(
    *,
    token_to_kv_pool: Any,
    req_to_token_pool: Any,
    slot_indices: torch.Tensor,
    mamba_slot_idx: int,
    last_hidden: np.ndarray | torch.Tensor,
    tmax: int,
    model_fingerprint: str | bytes,
    tokenizer_fingerprint: str | bytes,
    adapter_fingerprint: str | bytes = b"\x00" * HYBRID_FINGERPRINT_BYTES,
    prefix_token_sha256: str | bytes = b"\x00" * HYBRID_FINGERPRINT_BYTES,
    n_heads: int,
    ssm_n_groups: int,
    ssm_conv_kernel: int,
    rope_dim: int = 0,
    kv_type: int = CHSP_KV_TYPE_Q8_0,
    recurrent_quant: str = "int8_g32",
    position_contract: bytes = b"pure_nope",
    layer_pattern: bytes = b"",
    attn_layer_ids: Sequence[int] | None = None,
    tp_size: int = 1,
) -> tuple[bytes, CascadeStatePage]:
    """Extract a Cascade 3 ``CHSP`` v1/v2 page from SGLang ``MambaPool`` + ``HybridLinearKVPool``."""
    from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool

    if tp_size != 1:
        raise MongrelKvInjectionError(
            f"single-rank CHSP extraction requires tp_size == 1 (got tp_size={tp_size})"
        )
    mamba_pool = req_to_token_pool.mamba_pool
    if mamba_pool is None:
        raise MongrelKvInjectionError(
            "CHSP extraction requires a HybridReqToTokenPool with an active MambaPool"
        )
    conv_pool = mamba_pool.mamba_cache.conv[0]
    temporal_pool = mamba_pool.mamba_cache.temporal
    if mamba_slot_idx <= 0 or mamba_slot_idx >= int(temporal_pool.shape[1]):
        raise MongrelKvInjectionError(
            f"mamba_slot_idx {mamba_slot_idx} out of valid range [1, {temporal_pool.shape[1]})"
        )
    n_pos = int(slot_indices.numel())
    if n_pos <= 0 or n_pos > tmax:
        raise MongrelKvInjectionError(f"CHSP n_pos={n_pos} outside [1, tmax={tmax}]")
    if ssm_conv_kernel < 1:
        raise MongrelKvCodecError(
            f"CHSP ssm_conv_kernel ({ssm_conv_kernel}) must be >= 1"
        )

    n_mamba = int(temporal_pool.shape[0])
    ssm_n_heads = int(temporal_pool.shape[2])
    ssm_head_dim = int(temporal_pool.shape[3])
    ssm_state_size = int(temporal_pool.shape[4])
    ssm_inner_size = ssm_n_heads * ssm_head_dim
    conv_dim = ssm_inner_size + 2 * ssm_n_groups * ssm_state_size

    pool_mamba_map = req_to_token_pool.mamba_map
    if pool_mamba_map:
        sorted_mamba = tuple(sorted(pool_mamba_map.keys()))
        mamba_pool_indices = tuple(pool_mamba_map[lid] for lid in sorted_mamba)
    else:
        mamba_pool_indices = tuple(range(n_mamba))

    if attn_layer_ids is not None:
        resolved_attn_ids = tuple(int(x) for x in attn_layer_ids)
    elif isinstance(token_to_kv_pool, HybridLinearKVPool):
        resolved_attn_ids = tuple(
            sorted(token_to_kv_pool.full_attention_layer_id_mapping.keys())
        )
    else:
        raise MongrelKvInjectionError(
            "CHSP extraction requires HybridLinearKVPool or explicit attn_layer_ids"
        )

    mamba_layers: list[CascadeMambaLayer] = []
    for idx, p_idx in enumerate(mamba_pool_indices):
        conv_f32 = _extract_conv_state_from_pool(
            conv_pool[p_idx, mamba_slot_idx],
            kernel_minus_1=ssm_conv_kernel - 1,
            conv_dim=conv_dim,
            layer_idx=idx,
        )
        ssm_f32 = (
            temporal_pool[p_idx, mamba_slot_idx]
            .detach()
            .to(device="cpu", dtype=torch.float32)
            .numpy()
            .reshape(-1)
            .copy()
        )
        if not bool(np.all(np.isfinite(ssm_f32))):
            raise MongrelKvCodecError(
                f"extracted CHSP ssm_state layer {idx} contains non-finite values"
            )
        mamba_layers.append(CascadeMambaLayer(conv_state=conv_f32, ssm_state=ssm_f32))

    attn_layers: list[CascadeAttnLayer] = []
    n_kv_heads: int | None = None
    head_dim: int | None = None
    for lid in resolved_attn_ids:
        k_buf, v_buf, _ = _resolve_target_kv_buffers(
            token_to_kv_pool, lid, expect_global=None
        )
        k_f32, v_f32 = _read_kv_slots(k_buf, v_buf, slot_indices, layer_id=lid)
        if n_kv_heads is None:
            n_kv_heads = int(k_f32.shape[1])
            head_dim = int(k_f32.shape[2])
        elif int(k_f32.shape[1]) != n_kv_heads or int(k_f32.shape[2]) != head_dim:
            raise MongrelKvInjectionError(
                f"inconsistent CHSP attention KV shape at layer {lid}"
            )
        attn_layers.append(
            CascadeAttnLayer(
                k_bytes=encode_hybrid_kv_tensor(
                    k_f32, kv_type=kv_type, label=f"CHSP attn layer {lid} K"
                ),
                v_bytes=encode_hybrid_kv_tensor(
                    v_f32, kv_type=kv_type, label=f"CHSP attn layer {lid} V"
                ),
            )
        )
    if n_kv_heads is None or head_dim is None:
        raise MongrelKvInjectionError(
            "CHSP extraction requires at least one attention layer to infer n_kv_heads/head_dim"
        )

    lh_arr = (
        last_hidden.detach().to(device="cpu", dtype=torch.float32).numpy()
        if isinstance(last_hidden, torch.Tensor)
        else np.ascontiguousarray(last_hidden, dtype=np.float32)
    ).reshape(-1)
    hidden = int(lh_arr.size)
    if hidden <= 0 or not bool(np.all(np.isfinite(lh_arr))):
        raise MongrelKvCodecError("CHSP last_hidden must be non-empty finite FP32")

    version, flags = _hybrid_quant_to_version_flags(recurrent_quant)
    header = CascadeHeader(
        hidden=hidden,
        n_mamba=n_mamba,
        n_attn=len(attn_layers),
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        rope_dim=rope_dim,
        ssm_conv_kernel=ssm_conv_kernel,
        ssm_inner_size=ssm_inner_size,
        ssm_n_groups=ssm_n_groups,
        ssm_state_size=ssm_state_size,
        ssm_n_heads=ssm_n_heads,
        ssm_head_dim=ssm_head_dim,
        kv_type=kv_type,
        last_hidden_valid=1,
        position_contract=bytes(position_contract),
        layer_pattern=bytes(layer_pattern),
    )
    envelope = HybridEnvelope(
        magic=CHSP_MAGIC,
        family="cascade",
        version=version,
        flags=flags,
        recurrent_quant=recurrent_quant,
        header_bytes=HYBRID_ENVELOPE_BYTES + header.encoded_len,
        payload_bytes=0,
        n_pos=n_pos,
        tmax=tmax,
        model_fingerprint=_normalize_fp32_bytes(model_fingerprint, "model_fingerprint"),
        tokenizer_fingerprint=_normalize_fp32_bytes(
            tokenizer_fingerprint, "tokenizer_fingerprint"
        ),
        adapter_fingerprint=_normalize_fp32_bytes(
            adapter_fingerprint, "adapter_fingerprint"
        ),
        prefix_token_sha256=_normalize_fp32_bytes(
            prefix_token_sha256, "prefix_token_sha256"
        ),
    )
    page = CascadeStatePage(
        envelope=envelope,
        header=header,
        mamba_layers=tuple(mamba_layers),
        attn_layers=tuple(attn_layers),
        last_hidden=lh_arr,
        sha256="",
        crc32=0,
    )
    blob = encode_chsp_page(page, recurrent_quant=recurrent_quant)
    return blob, decode_chsp_page(blob)


def extract_mhsp_from_pools(
    *,
    token_to_kv_pool: Any,
    req_to_token_pool: Any,
    slot_indices: torch.Tensor,
    mamba_slot_idx: int,
    qsa_req_pool_idx: int,
    tok_hist: np.ndarray | Sequence[int],
    last_h_nextn: np.ndarray | torch.Tensor,
    tmax: int,
    vocab: int,
    model_fingerprint: str | bytes,
    tokenizer_fingerprint: str | bytes,
    adapter_fingerprint: str | bytes = b"\x00" * HYBRID_FINGERPRINT_BYTES,
    hidden: int,
    hc: int,
    ple_index: int,
    ple_conv_k: int,
    ple_ngram: int,
    gdn_nk: int,
    gdn_dconv: int,
    kv_type: int = MHSP_KV_TYPE_Q8_0,
    recurrent_quant: str = "int8_g32",
    tp_size: int = 1,
) -> tuple[bytes, Qwen4StatePage]:
    """Extract a Qwen4 ``MHSP`` v1/v2 page from SGLang ``MambaPool`` + QSA/KV + PLE pools."""
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

    if tp_size != 1:
        raise MongrelKvInjectionError(
            f"single-rank MHSP extraction requires tp_size == 1 (got tp_size={tp_size})"
        )
    mamba_pool = req_to_token_pool.mamba_pool
    if mamba_pool is None:
        raise MongrelKvInjectionError(
            "MHSP extraction requires a HybridReqToTokenPool with an active MambaPool"
        )
    conv_pool = mamba_pool.mamba_cache.conv[0]
    temporal_pool = mamba_pool.mamba_cache.temporal
    if mamba_slot_idx <= 0 or mamba_slot_idx >= int(temporal_pool.shape[1]):
        raise MongrelKvInjectionError(
            f"mamba_slot_idx {mamba_slot_idx} out of valid range [1, {temporal_pool.shape[1]})"
        )
    n_pos = int(slot_indices.numel())
    if n_pos <= 0 or n_pos > tmax:
        raise MongrelKvInjectionError(f"MHSP n_pos={n_pos} outside [1, tmax={tmax}]")

    toks = np.ascontiguousarray(tok_hist, dtype=np.int32).reshape(-1)
    max_tok = min(vocab, 1 << 31)
    if toks.size != n_pos or bool(np.any((toks < 0) | (toks >= max_tok))):
        raise MongrelKvCodecError(
            f"MHSP tok_hist length ({toks.size}) != n_pos ({n_pos}) or token outside [0, {max_tok})"
        )
    prefix_token_sha = hashlib.sha256(toks.astype("<i4").tobytes()).digest()

    # Cross-check NGramPool tail consistency when active.
    ngram_pool = req_to_token_pool.ngram_pool
    if ngram_pool.enabled and ngram_pool.context is not None:
        ctx_len = ngram_pool.context_len
        expected_tail = toks[-ctx_len:] if toks.size >= ctx_len else toks
        expected_ctx = np.full((ctx_len,), ngram_pool.eos_token_id, dtype=np.int64)
        if expected_tail.size > 0:
            expected_ctx[ctx_len - expected_tail.size :] = expected_tail.astype(
                np.int64
            )
        actual_ctx = (
            ngram_pool.context[mamba_slot_idx]
            .detach()
            .to(device="cpu", dtype=torch.int64)
            .numpy()
        )
        if not np.array_equal(actual_ctx, expected_ctx):
            raise MongrelKvInjectionError(
                f"NGramPool context {actual_ctx.tolist()} does not match tok_hist tail {expected_ctx.tolist()}"
            )

    pool_mamba_map = req_to_token_pool.mamba_map
    if not pool_mamba_map:
        raise MongrelKvInjectionError(
            "MHSP extraction requires HybridReqToTokenPool.mamba_map with GDN layer IDs"
        )
    qsa_map = token_to_kv_pool.full_attention_layer_id_mapping
    if not qsa_map:
        raise MongrelKvInjectionError(
            "MHSP extraction requires full_attention_layer_id_mapping with QSA layer IDs"
        )
    gdn_ids = set(pool_mamba_map.keys())
    qsa_ids = set(qsa_map.keys())
    if gdn_ids & qsa_ids:
        raise MongrelKvInjectionError(
            f"overlapping GDN and QSA layer IDs: {sorted(gdn_ids & qsa_ids)}"
        )
    all_ids = sorted(gdn_ids | qsa_ids)
    n_layers = len(all_ids)
    if all_ids != list(range(n_layers)):
        raise MongrelKvInjectionError(
            f"MHSP layers must form contiguous 0..{n_layers - 1}, got {all_ids}"
        )

    gdn_nv = int(temporal_pool.shape[2])
    gdn_dv = int(temporal_pool.shape[3])
    gdn_dk = int(temporal_pool.shape[4])
    gdn_c = 2 * gdn_nk * gdn_dk + gdn_nv * gdn_dv

    is_qsa_pool = isinstance(token_to_kv_pool, QSATokenToKVPool)
    if is_qsa_pool:
        idx_hd = int(token_to_kv_pool.qsa_index_head_dim)
        idx_kpool = int(token_to_kv_pool.qsa_compress_ratio)
        ring_size = int(token_to_kv_pool.qsa_ring_size)
        if (
            qsa_req_pool_idx <= 0
            or qsa_req_pool_idx >= token_to_kv_pool.qsa_num_request_slots
        ):
            raise MongrelKvInjectionError(
                f"qsa_req_pool_idx {qsa_req_pool_idx} out of valid range "
                f"[1, {token_to_kv_pool.qsa_num_request_slots})"
            )
    else:
        idx_hd = 0
        idx_kpool = 1
        ring_size = 0

    layers_out: list[Qwen4LayerState] = []
    n_kv_heads: int | None = None
    head_dim: int | None = None
    for lid in all_ids:
        if lid in gdn_ids:
            p_idx = pool_mamba_map[lid]
            conv_f32 = _extract_conv_state_from_pool(
                conv_pool[p_idx, mamba_slot_idx],
                kernel_minus_1=gdn_dconv - 1,
                conv_dim=gdn_c,
                layer_idx=lid,
            )
            state_f32 = (
                temporal_pool[p_idx, mamba_slot_idx]
                .detach()
                .to(device="cpu", dtype=torch.float32)
                .numpy()
                .reshape(-1)
                .copy()
            )
            if not bool(np.all(np.isfinite(state_f32))):
                raise MongrelKvCodecError(
                    f"extracted MHSP GDN layer {lid} state contains non-finite values"
                )
            row = Qwen4LayerRow(
                layer_id=lid,
                layer_type=MHSP_LAYER_TYPE_GDN,
                presence=MHSP_PRESENCE_CONV | MHSP_PRESENCE_GDN,
                pool_stride=1,
                n_pool=n_pos,
                reserved=0,
            )
            layers_out.append(
                Qwen4LayerState(row=row, gdn_conv_state=conv_f32, gdn_state=state_f32)
            )
        else:
            k_buf, v_buf, _ = _resolve_target_kv_buffers(
                token_to_kv_pool, lid, expect_global=None
            )
            k_f32, v_f32 = _read_kv_slots(k_buf, v_buf, slot_indices, layer_id=lid)
            if n_kv_heads is None:
                n_kv_heads = int(k_f32.shape[1])
                head_dim = int(k_f32.shape[2])
            elif int(k_f32.shape[1]) != n_kv_heads or int(k_f32.shape[2]) != head_dim:
                raise MongrelKvInjectionError(
                    f"inconsistent MHSP QSA KV shape at layer {lid}"
                )
            k_b = encode_hybrid_kv_tensor(
                k_f32, kv_type=kv_type, label=f"MHSP QSA layer {lid} K"
            )
            v_b = encode_hybrid_kv_tensor(
                v_f32, kv_type=kv_type, label=f"MHSP QSA layer {lid} V"
            )
            if is_qsa_pool:
                local_qsa_idx = qsa_map[lid]
                ring_buf = token_to_kv_pool.qsa_key_state_buffer_pool[local_qsa_idx]
                ring_base = qsa_req_pool_idx * ring_size
                src_ring = (
                    ring_buf[ring_base : ring_base + ring_size, 0, :]
                    .detach()
                    .to(device="cpu", dtype=torch.float32)
                    .numpy()
                )
                ring_wire = np.zeros(
                    (MHSP_INDEXER_RING_ENTRIES, idx_hd), dtype=np.float32
                )
                p_start = max(0, n_pos - min(ring_size, MHSP_INDEXER_RING_ENTRIES))
                for p in range(p_start, n_pos):
                    ring_wire[p & (MHSP_INDEXER_RING_ENTRIES - 1)] = src_ring[
                        p % ring_size
                    ]
                n_pool = n_pos // idx_kpool
                if n_pool > 0:
                    comp_buf = token_to_kv_pool.qsa_compressed_k_buffer_pool[
                        local_qsa_idx
                    ]
                    group_starts = slot_indices[::idx_kpool][:n_pool].to(
                        device=comp_buf.device, dtype=torch.int64
                    )
                    if bool(torch.any((group_starts % idx_kpool) != 0)):
                        raise MongrelKvInjectionError(
                            f"MHSP QSA layer {lid} slot_indices are not aligned to qsa_compress_ratio={idx_kpool}"
                        )
                    comp_slots = group_starts // idx_kpool
                    min_cs = int(comp_slots.min().item())
                    max_cs = int(comp_slots.max().item())
                    if min_cs <= 0 or max_cs >= int(comp_buf.shape[0]):
                        raise MongrelKvInjectionError(
                            f"MHSP QSA layer {lid} compressed slots [{min_cs}, {max_cs}] out of bounds"
                        )
                    pooled_wire = (
                        comp_buf[comp_slots, 0, :]
                        .detach()
                        .to(device="cpu", dtype=torch.float32)
                        .numpy()
                        .reshape(-1)
                        .copy()
                    )
                else:
                    pooled_wire = np.empty((0,), dtype=np.float32)
                row = Qwen4LayerRow(
                    layer_id=lid,
                    layer_type=MHSP_LAYER_TYPE_QSA,
                    presence=MHSP_PRESENCE_KV | MHSP_PRESENCE_INDEXER,
                    pool_stride=idx_kpool,
                    n_pool=n_pool,
                    reserved=0,
                )
                layers_out.append(
                    Qwen4LayerState(
                        row=row,
                        k_bytes=k_b,
                        v_bytes=v_b,
                        indexer_ring=ring_wire.reshape(-1),
                        indexer_pooled_keys=pooled_wire,
                    )
                )
            else:
                row = Qwen4LayerRow(
                    layer_id=lid,
                    layer_type=MHSP_LAYER_TYPE_QSA,
                    presence=MHSP_PRESENCE_KV,
                    pool_stride=1,
                    n_pool=n_pos,
                    reserved=0,
                )
                layers_out.append(Qwen4LayerState(row=row, k_bytes=k_b, v_bytes=v_b))

    if n_kv_heads is None or head_dim is None:
        raise MongrelKvInjectionError(
            "MHSP extraction requires at least one QSA layer to infer n_kv_heads/head_dim"
        )

    ple_len = (ple_conv_k - 1) * ple_ngram
    ple_dim = hc * hidden
    short_conv_pool = req_to_token_pool.short_conv_pool
    if short_conv_pool.enabled and short_conv_pool.conv_state is not None:
        if ple_index not in short_conv_pool.layer_map:
            raise MongrelKvInjectionError(
                f"MHSP ple_index ({ple_index}) not present in ShortConvPool layer_map "
                f"{sorted(short_conv_pool.layer_map)}"
            )
        sc_idx = short_conv_pool.layer_map[ple_index]
        sc_arr = (
            short_conv_pool.conv_state[sc_idx, mamba_slot_idx]
            .detach()
            .to(device="cpu", dtype=torch.float32)
            .numpy()
        )
        sc_shape = tuple(int(d) for d in sc_arr.shape)
        if sc_shape == (ple_dim, ple_len):
            ple_conv_f32 = np.ascontiguousarray(sc_arr.T, dtype=np.float32).reshape(-1)
        elif sc_shape == (ple_len, ple_dim):
            ple_conv_f32 = np.ascontiguousarray(sc_arr, dtype=np.float32).reshape(-1)
        else:
            raise MongrelKvInjectionError(
                f"ShortConvPool slot shape {sc_shape} incompatible with ({ple_dim}, {ple_len})"
            )
    else:
        ple_conv_f32 = np.zeros((ple_len * ple_dim,), dtype=np.float32)

    nextn_arr = (
        last_h_nextn.detach().to(device="cpu", dtype=torch.float32).numpy()
        if isinstance(last_h_nextn, torch.Tensor)
        else np.ascontiguousarray(last_h_nextn, dtype=np.float32)
    ).reshape(-1)
    if nextn_arr.size != hc * hidden or not bool(np.all(np.isfinite(nextn_arr))):
        raise MongrelKvCodecError(
            f"MHSP last_h_nextn must be finite FP32 of length {hc * hidden}, got {nextn_arr.size}"
        )

    version, flags = _hybrid_quant_to_version_flags(recurrent_quant)
    header = Qwen4Header(
        hidden=hidden,
        n_layers=n_layers,
        n_qsa=len(qsa_ids),
        n_gdn=len(gdn_ids),
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        idx_hd=idx_hd,
        idx_kpool=idx_kpool,
        ple_index=ple_index,
        hc=hc,
        gdn_nk=gdn_nk,
        gdn_nv=gdn_nv,
        gdn_dk=gdn_dk,
        gdn_dv=gdn_dv,
        gdn_dconv=gdn_dconv,
        ple_conv_k=ple_conv_k,
        ple_ngram=ple_ngram,
        vocab=vocab,
        kv_type=kv_type,
        has_mtp=0,
        enable_thinking=0,
        reserved=0,
    )
    envelope = HybridEnvelope(
        magic=MHSP_MAGIC,
        family="qwen4",
        version=version,
        flags=flags,
        recurrent_quant=recurrent_quant,
        header_bytes=HYBRID_ENVELOPE_BYTES + MHSP_FIXED_HEADER_BYTES,
        payload_bytes=0,
        n_pos=n_pos,
        tmax=tmax,
        model_fingerprint=_normalize_fp32_bytes(model_fingerprint, "model_fingerprint"),
        tokenizer_fingerprint=_normalize_fp32_bytes(
            tokenizer_fingerprint, "tokenizer_fingerprint"
        ),
        adapter_fingerprint=_normalize_fp32_bytes(
            adapter_fingerprint, "adapter_fingerprint"
        ),
        prefix_token_sha256=prefix_token_sha,
    )
    page = Qwen4StatePage(
        envelope=envelope,
        header=header,
        layers=tuple(layers_out),
        ple_conv=ple_conv_f32,
        tok_hist=toks,
        last_h_nextn=nextn_arr,
        sha256="",
        crc32=0,
    )
    blob = encode_mhsp_page(page, recurrent_quant=recurrent_quant)
    return blob, decode_mhsp_page(blob)
