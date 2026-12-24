# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Load and validate PD disaggregation contract YAML files."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)

ROLES = {"prefill"}
SCHEMA_VERSION = "1.0"
KV_DTYPES = {"bf16", "fp8", "fp8_e4m3", "fp8_e5m2", "auto"}
COMPONENT_DTYPES = {
    "bf16",
    "fp16",
    "fp32",
    "fp8",
    "fp8_e4m3",
    "fp8_e5m2",
    "int8",
}
AXES = {"token-major", "head-major", "bank-token", "flat"}
TOP_LEVEL_KEYS = {
    "schema_version",
    "role",
    "model",
    "service",
    "handoff",
    "transfer",
    "conversion",
    "integrity",
    "decode",
}
REQUIRED_TOP_LEVEL_KEYS = {
    "schema_version",
    "role",
    "model",
    "service",
    "conversion",
}
KNOWN_COMPONENTS = {
    "c_KV",
    "idx_k",
    "idx_tail",
    "kda_conv",
    "kda_state",
    "mtp_state",
    "plain_k",
    "plain_v",
}
TRANSFER_FIELDS = (
    "block_tokens",
    "layers_per_group",
    "min_message_bytes",
    "max_message_bytes",
    "mix_components",
)
TRANSFER_MODES = {"auto", "after_prefill", "chunk", "layerwise", "layer"}
TRANSFER_KEYS = set(TRANSFER_FIELDS) | {"mode"}

__all__ = [
    "PDContract",
    "PDContractError",
    "load_pd_contract",
    "validate_pd_contract",
]


class PDContractError(ValueError):
    """Raised when a PD contract file cannot be loaded or validated."""


@dataclass(frozen=True)
class PDModel:
    name: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name}


@dataclass(frozen=True)
class PDParallel:
    dp: int
    tp: int
    ep: int
    cp: int = 1

    def to_dict(self) -> dict[str, Any]:
        out = {"dp": self.dp, "tp": self.tp, "ep": self.ep}
        if self.cp != 1:
            out["cp"] = self.cp
        return out


@dataclass(frozen=True)
class PDSpeculative:
    enabled: bool

    def to_dict(self) -> dict[str, Any]:
        return {"enabled": self.enabled}


@dataclass(frozen=True)
class PDService:
    parallel: PDParallel
    page_size: int
    kv_cache_dtype: str
    speculative: PDSpeculative | None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "parallel": self.parallel.to_dict(),
            "page_size": self.page_size,
            "kv_cache_dtype": self.kv_cache_dtype,
        }
        if self.speculative is not None:
            out["speculative"] = self.speculative.to_dict()
        return out


@dataclass(frozen=True)
class PDComponent:
    dtype: str
    axis: str
    dims: int | None = None
    heads: int | None = None
    tokens: int | None = None
    banks: int | None = None
    inner: int | None = None
    page_tokens: int | None = None
    operator: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"dtype": self.dtype, "axis": self.axis}
        for key in ("dims", "heads", "tokens", "banks", "inner", "page_tokens"):
            value = getattr(self, key)
            if value is not None:
                out[key] = value
        if self.operator:
            out["operator"] = self.operator
        return out


@dataclass(frozen=True)
class PDConversion:
    is_converter: bool
    components: dict[str, PDComponent]
    vendor: str = ""
    operator: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "is_converter": self.is_converter,
            "components": {
                name: comp.to_dict() for name, comp in self.components.items()
            },
        }
        if self.vendor:
            out["vendor"] = self.vendor
        if self.operator:
            out["operator"] = self.operator
        return out


@dataclass(frozen=True)
class PDTransfer:
    block_tokens: int
    layers_per_group: int
    min_message_bytes: int
    max_message_bytes: int
    mix_components: bool
    mode: str = "auto"

    def to_dict(self) -> dict[str, Any]:
        out = {
            "block_tokens": self.block_tokens,
            "layers_per_group": self.layers_per_group,
            "min_message_bytes": self.min_message_bytes,
            "max_message_bytes": self.max_message_bytes,
            "mix_components": self.mix_components,
        }
        if self.mode != "auto":
            out["mode"] = self.mode
        return out


@dataclass(frozen=True)
class PDHandoff:
    ring_slots: dict[str, int]

    def to_dict(self) -> dict[str, Any]:
        return {"ring_slots": dict(self.ring_slots)}


@dataclass(frozen=True)
class PDIntegrity:
    """D-side payload-integrity requirement the prefill sender executes."""

    payload_crc32c: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {"payload_crc32c": self.payload_crc32c}


@dataclass(frozen=True)
class PDDecode:
    """Decode-side deployment facts from the optional ``decode`` block:
    parallelism, page/KV dtype and target component precisions."""

    parallel: PDParallel
    page_size: int | None = None
    kv_cache_dtype: str | None = None
    components: dict[str, PDComponent] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"parallel": self.parallel.to_dict()}
        if self.page_size is not None:
            out["page_size"] = self.page_size
        if self.kv_cache_dtype is not None:
            out["kv_cache_dtype"] = self.kv_cache_dtype
        if self.components:
            out["components"] = {
                name: comp.to_dict() for name, comp in self.components.items()
            }
        return out


@dataclass(frozen=True)
class PDContractFields:
    """Typed, read-only view of the prefill YAML contract."""

    schema_version: str
    role: str
    model: PDModel
    service: PDService
    conversion: PDConversion
    transfer: PDTransfer | None
    handoff: PDHandoff | None
    integrity: PDIntegrity | None
    decode: PDDecode | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "role": self.role,
            "model": self.model.to_dict(),
            "service": self.service.to_dict(),
            "conversion": self.conversion.to_dict(),
        }
        if self.transfer is not None:
            out["transfer"] = self.transfer.to_dict()
        if self.handoff is not None:
            out["handoff"] = self.handoff.to_dict()
        if self.integrity is not None:
            out["integrity"] = self.integrity.to_dict()
        if self.decode is not None:
            out["decode"] = self.decode.to_dict()
        return out


@dataclass(frozen=True)
class PDContract:
    """Parsed PD contract, raw data, and typed fields."""

    path: Path
    data: dict[str, Any]
    fields: PDContractFields | None = None

    @property
    def role(self) -> str:
        if self.fields is not None:
            return self.fields.role
        return str(self.data.get("role", ""))

    def to_dict(self) -> dict[str, Any]:
        if self.fields is None:
            raise PDContractError("Contract has not been validated/built.")
        return self.fields.to_dict()

    def get(self, dotted: str, default: Any = None) -> Any:
        value: Any = self.data
        for part in dotted.split("."):
            if not isinstance(value, dict) or part not in value:
                return default
            value = value[part]
        return value

    def common_sections(self) -> dict[str, Any]:
        """Return the prefill sections covered by the contract hash."""
        sections: dict[str, Any] = {
            "model": {"name": self.get("model.name")},
            "handoff": {"ring_slots": self.get("handoff.ring_slots", {})},
            "conversion": {
                "components": {
                    name: {k: v for k, v in (comp or {}).items() if k != "operator"}
                    for name, comp in (self.get("conversion.components") or {}).items()
                }
            },
        }
        transfer = self.get("transfer")
        if transfer is not None:
            sections["transfer"] = {key: transfer.get(key) for key in TRANSFER_FIELDS}
        return sections

    def contract_hash(self) -> str:
        payload = json.dumps(
            self.common_sections(), sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _is_positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 1


def _validate_model(data: dict[str, Any], errors: list[str]) -> None:
    model = data.get("model")
    if not isinstance(model, dict) or not str(model.get("name", "")).strip():
        errors.append("model.name must be a non-empty string.")


def _validate_service(data: dict[str, Any], errors: list[str]) -> None:
    service = data.get("service")
    if not isinstance(service, dict):
        errors.append("service must be a mapping.")
        return
    parallel = service.get("parallel")
    if not isinstance(parallel, dict):
        errors.append("service.parallel must be a mapping.")
    else:
        for key in ("dp", "tp", "ep"):
            if not _is_positive_int(parallel.get(key)):
                errors.append(
                    f"service.parallel.{key} must be a positive integer, "
                    f"got {parallel.get(key)!r}."
                )
        for key in ("cp", "pcp"):
            if key in parallel and not _is_positive_int(parallel[key]):
                errors.append(
                    f"service.parallel.{key} must be a positive integer, "
                    f"got {parallel[key]!r}."
                )
    if not _is_positive_int(service.get("page_size")):
        errors.append(
            f"service.page_size must be a positive integer, "
            f"got {service.get('page_size')!r}."
        )
    if service.get("kv_cache_dtype") not in KV_DTYPES:
        errors.append(
            f"service.kv_cache_dtype must be one of {sorted(KV_DTYPES)}, "
            f"got {service.get('kv_cache_dtype')!r}."
        )
    speculative = service.get("speculative")
    if speculative is not None and not isinstance(speculative, dict):
        errors.append("service.speculative must be a mapping.")


def _validate_conversion(
    data: dict[str, Any], role: str, errors: list[str]
) -> dict[str, Any]:
    conversion = data.get("conversion")
    components: dict[str, Any] = {}
    if not isinstance(conversion, dict):
        errors.append("conversion must be a mapping.")
        return components
    for key in ("vendor", "operator"):
        if key in conversion and not isinstance(conversion[key], str):
            errors.append(f"conversion.{key} must be a string.")
    is_converter = conversion.get("is_converter")
    if not isinstance(is_converter, bool):
        errors.append("conversion.is_converter must be a boolean.")
    elif not is_converter:
        errors.append("conversion.is_converter must be true for prefill.")
    raw_components = conversion.get("components")
    if not isinstance(raw_components, dict) or not raw_components:
        errors.append("conversion.components must be a non-empty mapping.")
        return components
    components = raw_components
    for name, component in components.items():
        if name not in KNOWN_COMPONENTS:
            errors.append(
                f"Unknown component {name!r}; allowed: {sorted(KNOWN_COMPONENTS)}."
            )
        if not isinstance(component, dict):
            errors.append(f"{name} must be a mapping.")
            continue
        if component.get("dtype") not in COMPONENT_DTYPES:
            errors.append(
                f"{name}.dtype must be one of {sorted(COMPONENT_DTYPES)}, "
                f"got {component.get('dtype')!r}."
            )
        if "operator" in component and not isinstance(component["operator"], str):
            errors.append(f"{name}.operator must be a string.")
        if component.get("axis") not in AXES:
            errors.append(
                f"{name}.axis must be one of {sorted(AXES)}, "
                f"got {component.get('axis')!r}."
            )
        for key in ("dims", "heads", "tokens", "banks", "inner", "page_tokens"):
            if key in component and not _is_positive_int(component[key]):
                errors.append(
                    f"{name}.{key} must be a positive integer, got {component[key]!r}."
                )
    return components


def _validate_page_tokens(
    data: dict[str, Any], components: dict[str, Any], errors: list[str]
) -> None:
    service = data.get("service")
    if not isinstance(service, dict):
        return
    page_size = service.get("page_size")
    if not _is_positive_int(page_size):
        return
    for name, component in components.items():
        if not isinstance(component, dict):
            continue
        page_tokens = component.get("page_tokens")
        if not _is_positive_int(page_tokens):
            continue
        if page_tokens % page_size != 0:
            errors.append(
                f"{name}.page_tokens={page_tokens} must be a multiple of "
                f"service.page_size={page_size}."
            )


def _validate_transfer(
    data: dict[str, Any], components: dict[str, Any], errors: list[str]
) -> None:
    transfer = data.get("transfer")
    if transfer is None:
        return
    if not isinstance(transfer, dict):
        errors.append("transfer must be a mapping.")
        return
    unknown = sorted(set(transfer) - TRANSFER_KEYS)
    if unknown:
        errors.append(f"Unknown transfer keys: {unknown}.")
    block_tokens = transfer.get("block_tokens")
    layers_per_group = transfer.get("layers_per_group")
    min_bytes = transfer.get("min_message_bytes")
    max_bytes = transfer.get("max_message_bytes")
    mix_components = transfer.get("mix_components")
    mode = transfer.get("mode")
    if mode is not None and mode not in TRANSFER_MODES:
        errors.append(
            f"transfer.mode must be one of {sorted(TRANSFER_MODES)}, "
            f"got {mode!r}."
        )
    if not _is_positive_int(block_tokens):
        errors.append(
            f"transfer.block_tokens must be a positive integer, got {block_tokens!r}."
        )
    if (
        not isinstance(layers_per_group, int)
        or isinstance(layers_per_group, bool)
        or layers_per_group < 0
    ):
        errors.append(
            f"transfer.layers_per_group must be a non-negative integer, "
            f"got {layers_per_group!r}."
        )
    if not _is_positive_int(min_bytes):
        errors.append(
            f"transfer.min_message_bytes must be a positive integer, got {min_bytes!r}."
        )
    if not _is_positive_int(max_bytes):
        errors.append(
            f"transfer.max_message_bytes must be a positive integer, got {max_bytes!r}."
        )
    if (
        _is_positive_int(min_bytes)
        and _is_positive_int(max_bytes)
        and max_bytes < min_bytes
    ):
        errors.append(
            f"transfer.max_message_bytes ({max_bytes}) must be >= "
            f"transfer.min_message_bytes ({min_bytes})."
        )
    if not isinstance(mix_components, bool):
        errors.append(
            f"transfer.mix_components must be a boolean, got {mix_components!r}."
        )
    if _is_positive_int(block_tokens):
        for name, component in components.items():
            if not isinstance(component, dict):
                continue
            page_tokens = component.get("page_tokens")
            if not _is_positive_int(page_tokens):
                continue
            if block_tokens % page_tokens != 0:
                errors.append(
                    f"transfer.block_tokens={block_tokens} must be a multiple "
                    f"of {name}.page_tokens={page_tokens}."
                )


def _validate_handoff(
    data: dict[str, Any], components: dict[str, Any], errors: list[str]
) -> None:
    handoff = data.get("handoff")
    if handoff is None:
        return
    if not isinstance(handoff, dict):
        errors.append("handoff must be a mapping.")
        return
    slots = handoff.get("ring_slots")
    if slots is None:
        return
    if not isinstance(slots, dict):
        errors.append("handoff.ring_slots must be a mapping.")
        return
    for name, value in slots.items():
        if name not in components:
            errors.append(f"handoff.ring_slots references unknown component {name!r}.")
        if not _is_positive_int(value):
            errors.append(
                f"handoff.ring_slots.{name} must be a positive integer, got {value!r}."
            )


INTEGRITY_KEYS = {"payload_crc32c"}
# D-side YAMLs may still carry hdr_crc32c; accept it but do not consume it
# (the PDW2 header CRC is always on and not configurable).
INTEGRITY_COMPAT_KEYS = INTEGRITY_KEYS | {"hdr_crc32c"}


def _validate_integrity(data: dict[str, Any], errors: list[str]) -> None:
    integrity = data.get("integrity")
    if integrity is None:
        return
    if not isinstance(integrity, dict):
        errors.append("integrity must be a mapping.")
        return
    unknown = sorted(set(integrity) - INTEGRITY_COMPAT_KEYS)
    if unknown:
        errors.append(f"integrity unknown keys (fail-closed): {unknown}.")
    for key in sorted(INTEGRITY_COMPAT_KEYS):
        if key in integrity and not isinstance(integrity[key], bool):
            errors.append(
                f"integrity.{key} must be a boolean, got {integrity[key]!r}."
            )


def _validate_decode(data: dict[str, Any], errors: list[str]) -> None:
    decode = data.get("decode")
    if decode is None:
        return
    if not isinstance(decode, dict):
        errors.append("decode must be a mapping.")
        return
    allowed = {"parallel", "page_size", "kv_cache_dtype", "components"}
    unknown = sorted(set(decode) - allowed)
    if unknown:
        errors.append(f"Unknown decode keys: {unknown}.")
    parallel = decode.get("parallel")
    if not isinstance(parallel, dict):
        errors.append("decode.parallel must be a mapping.")
    else:
        unknown_p = sorted(set(parallel) - {"dp", "tp", "ep", "cp", "pcp"})
        if unknown_p:
            errors.append(f"Unknown decode.parallel keys: {unknown_p}.")
        if not _is_positive_int(parallel.get("tp")):
            errors.append(
                f"decode.parallel.tp must be a positive integer, got "
                f"{parallel.get('tp')!r}."
            )
        for key in ("dp", "ep"):
            if key in parallel and not _is_positive_int(parallel[key]):
                errors.append(
                    f"decode.parallel.{key} must be a positive integer, got "
                    f"{parallel[key]!r}."
                )
    if "page_size" in decode and not _is_positive_int(decode["page_size"]):
        errors.append(
            f"decode.page_size must be a positive integer, got "
            f"{decode['page_size']!r}."
        )
    if "kv_cache_dtype" in decode and decode["kv_cache_dtype"] not in KV_DTYPES:
        errors.append(
            f"decode.kv_cache_dtype must be one of {sorted(KV_DTYPES)}, got "
            f"{decode['kv_cache_dtype']!r}."
        )
    components = decode.get("components")
    if components is None:
        return
    if not isinstance(components, dict):
        errors.append("decode.components must be a mapping.")
        return
    for name, component in components.items():
        if name not in KNOWN_COMPONENTS:
            errors.append(f"decode.components: unknown component {name!r}.")
        if not isinstance(component, dict):
            errors.append(f"decode.components.{name} must be a mapping.")
            continue
        dtype = component.get("dtype")
        if dtype is None:
            errors.append(
                f"decode.components.{name}.dtype is required."
            )
        elif dtype not in COMPONENT_DTYPES:
            errors.append(
                f"decode.components.{name}.dtype must be one of "
                f"{sorted(COMPONENT_DTYPES)}, got {dtype!r}."
            )
        axis = component.get("axis")
        if axis is not None and axis not in AXES:
            errors.append(
                f"decode.components.{name}.axis must be one of {sorted(AXES)}, "
                f"got {axis!r}."
            )
        for key in ("dims", "heads", "tokens", "banks", "inner", "page_tokens"):
            if key in component and not _is_positive_int(component[key]):
                errors.append(
                    f"decode.components.{name}.{key} must be a positive integer, "
                    f"got {component[key]!r}."
                )


def validate_pd_contract(contract: PDContract) -> list[str]:
    """Return a list of validation errors. Empty means valid."""
    data = contract.data
    if not isinstance(data, dict):
        return ["The contract root must be a mapping."]
    errors: list[str] = []
    unknown = sorted(set(data) - TOP_LEVEL_KEYS)
    if unknown:
        errors.append(f"Unknown top-level keys: {unknown}.")
    missing = sorted(REQUIRED_TOP_LEVEL_KEYS - set(data))
    if missing:
        errors.append(f"Missing required top-level keys: {missing}.")
    role = data.get("role")
    if not isinstance(role, str) or role not in ROLES:
        errors.append(f"role must be one of {sorted(ROLES)}, got {role!r}.")
    if data.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"schema_version must be {SCHEMA_VERSION!r}, "
            f"got {data.get('schema_version')!r}."
        )
    _validate_model(data, errors)
    _validate_service(data, errors)
    components = _validate_conversion(data, str(role or ""), errors)
    _validate_page_tokens(data, components, errors)
    _validate_transfer(data, components, errors)
    _validate_handoff(data, components, errors)
    _validate_integrity(data, errors)
    _validate_decode(data, errors)
    return errors


def _build_fields(data: dict[str, Any]) -> PDContractFields:
    model_data = data["model"]
    service_data = data["service"]
    parallel_data = service_data["parallel"]
    speculative_data = service_data.get("speculative")
    speculative = (
        PDSpeculative(enabled=speculative_data["enabled"])
        if isinstance(speculative_data, dict) and "enabled" in speculative_data
        else None
    )
    components = {
        name: PDComponent(
            dtype=comp["dtype"],
            axis=comp["axis"],
            dims=comp.get("dims"),
            heads=comp.get("heads"),
            tokens=comp.get("tokens"),
            banks=comp.get("banks"),
            inner=comp.get("inner"),
            page_tokens=comp.get("page_tokens"),
            operator=str(comp.get("operator", "") or ""),
        )
        for name, comp in data["conversion"]["components"].items()
    }
    transfer = data.get("transfer")
    handoff = data.get("handoff")
    integrity = data.get("integrity")
    decode_data = data.get("decode")
    decode = None
    if isinstance(decode_data, dict):
        decode_parallel = decode_data.get("parallel") or {}
        decode_components = {}
        for name, comp in (decode_data.get("components") or {}).items():
            decode_components[name] = PDComponent(
                dtype=str(comp.get("dtype", "")),
                axis=str(comp.get("axis", "flat")),
                dims=comp.get("dims"),
                heads=comp.get("heads"),
                tokens=comp.get("tokens"),
                banks=comp.get("banks"),
                inner=comp.get("inner"),
                page_tokens=comp.get("page_tokens"),
                operator=str(comp.get("operator", "") or ""),
            )
        decode = PDDecode(
            parallel=PDParallel(
                dp=int(decode_parallel.get("dp", 1)),
                tp=int(decode_parallel["tp"]),
                ep=int(decode_parallel.get("ep", 1)),
                cp=int(decode_parallel.get("cp", decode_parallel.get("pcp", 1)) or 1),
            ),
            page_size=decode_data.get("page_size"),
            kv_cache_dtype=decode_data.get("kv_cache_dtype"),
            components=decode_components,
        )
    return PDContractFields(
        schema_version=str(data["schema_version"]),
        role=str(data["role"]),
        model=PDModel(name=str(model_data["name"])),
        service=PDService(
            parallel=PDParallel(
                dp=int(parallel_data["dp"]),
                tp=int(parallel_data["tp"]),
                ep=int(parallel_data["ep"]),
                cp=int(parallel_data.get("cp", parallel_data.get("pcp", 1)) or 1),
            ),
            page_size=int(service_data["page_size"]),
            kv_cache_dtype=str(service_data["kv_cache_dtype"]),
            speculative=speculative,
        ),
        conversion=PDConversion(
            is_converter=bool(data["conversion"]["is_converter"]),
            components=components,
            vendor=str(data["conversion"].get("vendor", "") or ""),
            operator=str(data["conversion"].get("operator", "") or ""),
        ),
        transfer=(
            PDTransfer(
                block_tokens=int(transfer["block_tokens"]),
                layers_per_group=int(transfer["layers_per_group"]),
                min_message_bytes=int(transfer["min_message_bytes"]),
                max_message_bytes=int(transfer["max_message_bytes"]),
                mix_components=bool(transfer["mix_components"]),
                mode=str(transfer.get("mode", "auto")),
            )
            if isinstance(transfer, dict)
            else None
        ),
        handoff=(
            PDHandoff(
                ring_slots={
                    str(name): int(value)
                    for name, value in handoff["ring_slots"].items()
                }
            )
            if isinstance(handoff, dict) and isinstance(handoff.get("ring_slots"), dict)
            else None
        ),
        integrity=(
            PDIntegrity(
                payload_crc32c=integrity.get("payload_crc32c", False) is True
            )
            if isinstance(integrity, dict)
            else None
        ),
        decode=decode,
    )


def load_pd_contract(path: str | Path, expected_role: str | None = None) -> PDContract:
    """Load and validate a PD contract YAML file."""
    contract_path = Path(path)
    try:
        text = contract_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise PDContractError(f"Contract file not found: {contract_path}") from exc
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise PDContractError(
            f"Failed to parse YAML file {contract_path}: {exc}"
        ) from exc
    raw_data = data if isinstance(data, dict) else {}
    contract = PDContract(path=contract_path, data=raw_data)
    errors = validate_pd_contract(contract)
    if errors:
        raise PDContractError(
            f"Invalid PD contract {contract_path}:\n  - " + "\n  - ".join(errors)
        )
    if expected_role is not None and contract.role != expected_role:
        raise PDContractError(
            f"Expected role {expected_role!r}, got {contract.role!r} "
            f"in {contract_path}."
        )
    contract = PDContract(
        path=contract_path,
        data=raw_data,
        fields=_build_fields(raw_data),
    )
    logger.info(
        "Loaded PD contract %s (role=%s, hash=%s)",
        contract_path,
        contract.role,
        contract.contract_hash(),
    )
    return contract
