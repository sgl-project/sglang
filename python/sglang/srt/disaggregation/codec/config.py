"""YAML-driven codec deployment configuration.

The input contract YAML is the single source of truth for the codec: it names
the prefill service, optionally the decode service (parallelism and target
KV/state precision), the transfer mode (including layer-wise streaming) and
the conversion operator backend/vendor. This module turns YAML into typed
deployment facts shared by the session planner, operator selection and both
send/receive pipelines.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import msgspec
import yaml

from sglang.srt.disaggregation.codec.contract import (
    ContractError,
    ContractComponent,
    PdContract,
    load_pd_contract,
)

KNOWN_COMPONENTS = (
    "c_KV",
    "idx_k",
    "idx_tail",
    "kda_conv",
    "kda_state",
    "mtp_state",
    "plain_k",
    "plain_v",
)

# Canonical dtype names accepted by codec precision fields and their byte
# widths. "fp8" is an alias for the E4M3 wire format used by the contract.
DTYPE_BYTES = {
    "bf16": 2,
    "bfloat16": 2,
    "fp16": 2,
    "float16": 2,
    "fp32": 4,
    "float32": 4,
    "fp8": 1,
    "fp8_e4m3": 1,
    "fp8_e5m2": 1,
    "int8": 1,
}

NORMALIZED_DTYPE = {
    "bfloat16": "bf16",
    "float16": "fp16",
    "float32": "fp32",
    "fp8": "fp8_e4m3",
    "fp8_e4m3": "fp8_e4m3",
    "fp8_e5m2": "fp8_e5m2",
    "bf16": "bf16",
    "fp16": "fp16",
    "fp32": "fp32",
    "int8": "int8",
}

TRANSFER_MODES = ("after_prefill", "chunk", "layerwise")


class DeploymentError(ValueError):
    pass


class Parallelism(msgspec.Struct):
    dp: int = 1
    tp: int = 1
    ep: int = 1
    cp: int = 1


class ComponentPrecision(msgspec.Struct):
    """Target precision (decode native / wire) and optional geometry."""

    name: str
    dtype: str
    axis: str = ""
    dims: int = 0
    heads: int = 0
    inner: int = 0
    banks: int = 0
    tokens: int = 0
    page_tokens: int = 0
    operator: str = ""


class CodecDeploymentConfig(msgspec.Struct):
    """What the codec framework derives from one input YAML.

    Both directions consume this object: the prefill sender plans payloads
    from ``decode_tp`` and the target ``components``; the decode receiver
    validates and imports frames against the same precision table.
    """

    model_name: str = ""
    prefill_parallel: Parallelism = msgspec.field(default_factory=Parallelism)
    decode_parallel: Parallelism = msgspec.field(default_factory=Parallelism)
    prefill_page_size: int = 256
    decode_page_size: int = 0
    prefill_kv_dtype: str = "auto"
    decode_kv_dtype: str = ""
    components: dict[str, ComponentPrecision] = msgspec.field(default_factory=dict)
    transfer_mode: str = "after_prefill"
    layers_per_group: int = 0
    block_tokens: int = 1536
    min_message_bytes: int = 0
    max_message_bytes: int = 0
    mix_components: bool = False
    ring_slots: dict[str, int] = msgspec.field(default_factory=dict)
    payload_crc32c: bool = False
    contract_hash: bytes = b"\x00" * 16
    operator_vendor: str = ""
    operator_name: str = ""
    component_operators: dict[str, str] = msgspec.field(default_factory=dict)


def normalize_dtype(value: str, *, where: str = "dtype") -> str:
    key = str(value or "").strip().lower()
    if key not in NORMALIZED_DTYPE:
        raise DeploymentError(
            f"{where}: unsupported dtype {value!r}; expected one of "
            f"{sorted(set(NORMALIZED_DTYPE.values()))}"
        )
    return NORMALIZED_DTYPE[key]


def dtype_bytes(value: str, *, where: str = "dtype") -> int:
    key = str(value or "").strip().lower()
    if key not in DTYPE_BYTES:
        raise DeploymentError(
            f"{where}: unsupported dtype {value!r}; expected one of "
            f"{sorted(set(DTYPE_BYTES))}"
        )
    return DTYPE_BYTES[key]


def resolve_transfer_mode(mode: str, layers_per_group: int) -> tuple[str, int]:
    """Normalize transfer.mode + layers_per_group into one canonical pair.

    ``layerwise`` (alias ``layer``) always emits one layer per envelope so
    the receiver can import layer by layer; ``auto`` derives chunk grouping
    from layers_per_group (0 = whole-chunk envelopes).
    """
    mode = str(mode or "auto").strip().lower()
    if mode == "layer":
        mode = "layerwise"
    if mode not in ("auto", "after_prefill", "chunk", "layerwise"):
        raise DeploymentError(
            f"unsupported transfer.mode {mode!r}; expected one of "
            f"{sorted(('auto',) + TRANSFER_MODES)}"
        )
    lpg = int(layers_per_group or 0)
    if lpg < 0:
        raise DeploymentError(f"layers_per_group must be >= 0, got {lpg}")
    if mode == "layerwise":
        # Layer-wise is the strongest grouping constraint.
        return "layerwise", 1
    if mode == "chunk" and lpg == 0:
        raise DeploymentError(
            "transfer.mode=chunk requires transfer.layers_per_group > 0"
        )
    if mode == "auto":
        mode = "chunk" if lpg > 0 else "after_prefill"
    return mode, lpg


def _component_from_contract(
    comp: ContractComponent, operator: str = ""
) -> ComponentPrecision:
    dtype = normalize_dtype(comp.dtype, where=f"component {comp.name}")
    return ComponentPrecision(
        name=comp.name,
        dtype=dtype,
        axis=comp.axis,
        dims=comp.dims,
        heads=comp.heads,
        inner=comp.inner,
        banks=comp.banks,
        tokens=comp.tokens,
        page_tokens=comp.page_tokens,
        operator=operator or comp.operator,
    )


def deployment_from_pd_contract(
    contract: PdContract, *, operator_vendor: str = "", operator_name: str = ""
) -> CodecDeploymentConfig:
    """Build deployment facts from a parsed P-side contract.

    ``decode`` block, when present, supplies the decode parallelism and
    precision table. Legacy contracts without it fall back to the P-side
    conversion component table (which already declares the wire target) and
    leave ``decode_tp`` 0 so the caller can supply an out-of-band value.
    """
    parallel = Parallelism(
        dp=contract.dp, tp=contract.tp, ep=contract.ep, cp=contract.cp
    )
    decode_parallel = (
        Parallelism(
            dp=contract.decode_dp or 1,
            tp=contract.decode_tp,
            ep=contract.decode_ep or 1,
            cp=contract.decode_cp or 1,
        )
        if contract.decode_tp > 0
        else Parallelism(dp=0, tp=0, ep=0, cp=1)
    )
    mode, lpg = resolve_transfer_mode(contract.transfer_mode, contract.layers_per_group)
    target_components = {
        name: _component_from_contract(
            comp, contract.component_operators.get(name, "")
        )
        for name, comp in contract.components.items()
    }
    for name, comp in contract.decode_components.items():
        target_components[name] = _component_from_contract(
            comp, contract.component_operators.get(name, "")
        )
    return CodecDeploymentConfig(
        model_name=contract.model_name,
        prefill_parallel=parallel,
        decode_parallel=decode_parallel,
        prefill_page_size=contract.page_size,
        decode_page_size=contract.decode_page_size,
        prefill_kv_dtype=contract.kv_cache_dtype,
        decode_kv_dtype=contract.decode_kv_cache_dtype,
        components=target_components,
        transfer_mode=mode,
        layers_per_group=lpg,
        block_tokens=contract.block_tokens,
        min_message_bytes=contract.min_message_bytes,
        max_message_bytes=contract.max_message_bytes,
        mix_components=contract.mix_components,
        ring_slots=dict(contract.ring_slots),
        payload_crc32c=contract.payload_crc32c,
        contract_hash=contract.contract_hash_bytes(),
        operator_vendor=operator_vendor or contract.operator_vendor,
        operator_name=operator_name or contract.operator_name,
        component_operators=dict(contract.component_operators),
    )


def _load_document(path: str) -> dict[str, Any]:
    try:
        doc = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    except FileNotFoundError as exc:
        raise DeploymentError(f"codec config not found: {path}") from exc
    except yaml.YAMLError as exc:
        raise DeploymentError(f"failed to parse codec config {path}: {exc}") from exc
    if not isinstance(doc, dict):
        raise DeploymentError("codec config root must be a mapping")
    return doc


def load_codec_config(path: str) -> CodecDeploymentConfig:
    """Load the input YAML and extract prefill/decode deployment facts.

    Accepts either a P-side contract (``role: prefill`` with an optional
    ``decode`` block) or a standalone decode YAML (``role: decode`` with its
    own ``service.parallel`` and ``conversion.components``). This is the
    entry point callers use when a decode deployment description is supplied
    directly to the codec framework.
    """
    doc = _load_document(path)
    role = str(doc.get("role", "prefill"))
    if role == "decode":
        return _deployment_from_decode_document(doc)
    try:
        contract = load_pd_contract(path, expected_role="prefill")
    except ContractError as exc:
        raise DeploymentError(str(exc)) from exc
    return deployment_from_pd_contract(contract)


def _deployment_from_decode_document(doc: dict[str, Any]) -> CodecDeploymentConfig:
    model = doc.get("model") if isinstance(doc.get("model"), dict) else {}
    service = doc.get("service") if isinstance(doc.get("service"), dict) else {}
    parallel = service.get("parallel") if isinstance(service.get("parallel"), dict) else {}
    conversion = (
        doc.get("conversion") if isinstance(doc.get("conversion"), dict) else {}
    )
    raw_components = conversion.get("components") or {}
    if not isinstance(raw_components, dict) or not raw_components:
        raise DeploymentError("decode config needs conversion.components")
    components: dict[str, ComponentPrecision] = {}
    for name, spec in raw_components.items():
        if name not in KNOWN_COMPONENTS:
            raise DeploymentError(f"decode config: unknown component {name!r}")
        if not isinstance(spec, dict):
            raise DeploymentError(f"decode config: {name} must be a mapping")
        dtype = normalize_dtype(
            str(spec.get("dtype", "")), where=f"decode.components.{name}.dtype"
        )
        components[name] = ComponentPrecision(
            name=name,
            dtype=dtype,
            axis=str(spec.get("axis", "")),
            dims=int(spec.get("dims", 0)),
            heads=int(spec.get("heads", 0)),
            inner=int(spec.get("inner", 0)),
            banks=int(spec.get("banks", 0)),
            tokens=int(spec.get("tokens", 0)),
            page_tokens=int(spec.get("page_tokens", 0)),
            operator=str(spec.get("operator", "") or ""),
        )
    transfer = doc.get("transfer") if isinstance(doc.get("transfer"), dict) else {}
    handoff = doc.get("handoff") if isinstance(doc.get("handoff"), dict) else {}
    integrity = doc.get("integrity") if isinstance(doc.get("integrity"), dict) else {}
    mode, lpg = resolve_transfer_mode(
        str(transfer.get("mode", "auto") or "auto"),
        int(transfer.get("layers_per_group", 0) or 0),
    )
    decode_tp = int(parallel.get("tp", 0) or 0)
    if decode_tp <= 0:
        raise DeploymentError("decode config: service.parallel.tp must be positive")
    return CodecDeploymentConfig(
        model_name=str(model.get("name", "")),
        prefill_parallel=Parallelism(dp=0, tp=0, ep=0),
        decode_parallel=Parallelism(
            dp=int(parallel.get("dp", 1) or 1),
            tp=decode_tp,
            ep=int(parallel.get("ep", 1) or 1),
            cp=int(parallel.get("cp", parallel.get("pcp", 1)) or 1),
        ),
        prefill_page_size=int(service.get("page_size", 0) or 0),
        decode_page_size=int(service.get("page_size", 0) or 0),
        prefill_kv_dtype=str(service.get("kv_cache_dtype", "")),
        decode_kv_dtype=str(service.get("kv_cache_dtype", "")),
        components=components,
        transfer_mode=mode,
        layers_per_group=lpg,
        block_tokens=int(transfer.get("block_tokens", 1536) or 1536),
        min_message_bytes=int(transfer.get("min_message_bytes", 0) or 0),
        max_message_bytes=int(transfer.get("max_message_bytes", 0) or 0),
        mix_components=bool(transfer.get("mix_components", False)),
        ring_slots={
            str(k): int(v) for k, v in (handoff.get("ring_slots") or {}).items()
        },
        payload_crc32c=bool(integrity.get("payload_crc32c", False)),
        operator_vendor=str(conversion.get("vendor", "") or ""),
        operator_name=str(conversion.get("operator", "") or ""),
        component_operators={
            name: comp.operator for name, comp in components.items() if comp.operator
        },
    )


__all__ = [
    "ComponentPrecision",
    "CodecDeploymentConfig",
    "DTYPE_BYTES",
    "DeploymentError",
    "NORMALIZED_DTYPE",
    "Parallelism",
    "deployment_from_pd_contract",
    "dtype_bytes",
    "load_codec_config",
    "normalize_dtype",
    "resolve_transfer_mode",
]
