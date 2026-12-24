"""P-side PD contract loader (configs/pd_contract/<model>-prefill/*.yaml).

Reads the self-contained contract delivered with the model handoff: role,
service parallelism, P page size and KV cache dtype, wire components,
transfer window and per-component ring slots. The delivery directory ships
its own validator (contract.py/read_prefill.py); this module loads only the
fields the codec needs and fails closed on anything missing or inconsistent,
so a malformed contract refuses the session instead of silently defaulting.
"""

from __future__ import annotations

import hashlib
import json
from typing import Optional

import msgspec
import yaml

KNOWN_COMPONENTS = (
    "c_KV", "idx_k", "idx_tail", "kda_conv", "kda_state", "mtp_state",
    "plain_k", "plain_v",
)
PREFILL_FORBIDDEN_TOP = ("hardware",)
INTEGRITY_KEYS = ("payload_crc32c",)
# D-side YAMLs may still carry hdr_crc32c; accept it but do not consume it
# (the PDW2 header CRC is always on and not configurable).
INTEGRITY_COMPAT_KEYS = INTEGRITY_KEYS + ("hdr_crc32c",)


class ContractError(ValueError):
    pass


class ContractComponent(msgspec.Struct):
    """One wire component as the contract declares it."""

    name: str
    dtype: str
    dims: int = 0
    heads: int = 0
    inner: int = 0
    banks: int = 0
    tokens: int = 0
    page_tokens: int = 0
    axis: str = ""
    # Optional per-component operator selection (vendor plugin name).
    operator: str = ""


class PdContract(msgspec.Struct):
    schema_version: str
    role: str
    model_name: str
    dp: int
    tp: int
    ep: int
    cp: int
    page_size: int
    kv_cache_dtype: str
    block_tokens: int
    layers_per_group: int
    min_message_bytes: int
    max_message_bytes: int
    mix_components: bool
    ring_slots: dict[str, int]
    components: dict[str, ContractComponent]
    payload_crc32c: bool = False
    raw_data: dict = msgspec.field(default_factory=dict)
    # Decode-side deployment facts from the optional `decode` block. When
    # absent the codec falls back to the out-of-band dst_tp/env argument.
    decode_dp: int = 1
    decode_tp: int = 0
    decode_ep: int = 1
    decode_cp: int = 1
    decode_page_size: int = 0
    decode_kv_cache_dtype: str = ""
    decode_components: dict[str, ContractComponent] = msgspec.field(
        default_factory=dict
    )
    # Transfer mode: auto | after_prefill | chunk | layerwise.
    transfer_mode: str = "auto"
    # Conversion operator selection (vendor / explicit name / per-component).
    operator_vendor: str = ""
    operator_name: str = ""
    component_operators: dict[str, str] = msgspec.field(default_factory=dict)

    def common_view(self) -> dict:
        """The P/D common segment, byte-for-byte as the delivered validator
        hashes it: raw YAML values (including unset keys), not the typed
        struct defaults."""
        data = self.raw_data
        view: dict = {
            "model": {"name": data.get("model", {}).get("name")},
            "handoff": {
                "ring_slots": data.get("handoff", {}).get("ring_slots", {})
            },
            "conversion": {
                "components": {
                    name: {k: v for k, v in (comp or {}).items() if k != "operator"}
                    for name, comp in (
                        data.get("conversion", {}).get("components", {}) or {}
                    ).items()
                }
            },
        }
        transfer = data.get("transfer")
        if transfer is not None:
            view["transfer"] = {
                key: transfer.get(key)
                for key in (
                    "block_tokens",
                    "layers_per_group",
                    "min_message_bytes",
                    "max_message_bytes",
                    "mix_components",
                )
            }
        return view

    def contract_hash(self) -> str:
        payload = json.dumps(
            self.common_view(), sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def contract_hash_bytes(self) -> bytes:
        """Wire form: the first 16 bytes of the sha256 hex digest."""
        return bytes.fromhex(self.contract_hash())[:16]


def _require(doc: dict, key: str, where: str):
    if key not in doc:
        raise ContractError(f"{where}: missing required key {key!r}")
    return doc[key]


def _pos_int(value, key: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ContractError(f"{key}: expected a positive integer, got {value!r}")
    return value


def _parse_components(
    components_doc: dict,
    where: str,
    *,
    require_dtype: bool = False,
) -> dict[str, ContractComponent]:
    if not isinstance(components_doc, dict):
        raise ContractError(f"{where} must be a mapping")
    components: dict[str, ContractComponent] = {}
    for name, spec in components_doc.items():
        if name not in KNOWN_COMPONENTS:
            raise ContractError(f"unknown component {name!r}")
        spec = spec or {}
        if not isinstance(spec, dict):
            raise ContractError(f"{where}.{name} must be a mapping")
        if require_dtype:
            dtype = str(_require(spec, "dtype", f"{where}.{name}")).lower()
        else:
            dtype = spec.get("dtype")
            if dtype is None:
                continue
            dtype = str(dtype).lower()
        components[name] = ContractComponent(
            name=name,
            dtype=dtype,
            dims=int(spec.get("dims", 0)),
            heads=int(spec.get("heads", 0)),
            inner=int(spec.get("inner", 0)),
            banks=int(spec.get("banks", 0)),
            tokens=int(spec.get("tokens", 0)),
            page_tokens=int(spec.get("page_tokens", 0)),
            axis=str(spec.get("axis", "")),
            operator=str(spec.get("operator", "")),
        )
    return components


def load_pd_contract(path: str, expected_role: Optional[str] = "prefill") -> PdContract:
    with open(path) as f:
        doc = yaml.safe_load(f) or {}
    if not isinstance(doc, dict):
        raise ContractError("contract root must be a mapping")
    for key in PREFILL_FORBIDDEN_TOP:
        if key in doc:
            raise ContractError(
                f"P-side contract must not declare {key!r} (owner: decode side)"
            )
    role = _require(doc, "role", "contract")
    if expected_role is not None and role != expected_role:
        raise ContractError(
            f"expected role={expected_role} for the P-side contract, got {role!r}"
        )
    if role not in ("prefill", "decode"):
        raise ContractError(f"unsupported contract role {role!r}")

    integrity = doc.get("integrity")
    payload_crc32c = False
    if integrity is not None:
        if not isinstance(integrity, dict):
            raise ContractError("integrity must be a mapping")
        unknown = sorted(set(integrity) - set(INTEGRITY_COMPAT_KEYS))
        if unknown:
            raise ContractError(
                f"integrity unknown keys (fail-closed): {unknown}"
            )
        for key in INTEGRITY_COMPAT_KEYS:
            if key in integrity and not isinstance(integrity[key], bool):
                raise ContractError(
                    f"integrity.{key} must be a boolean, got {integrity[key]!r}"
                )
        payload_crc32c = integrity.get("payload_crc32c", False) is True

    model = _require(doc, "model", "contract")
    service = _require(doc, "service", "contract")
    parallel = _require(service, "parallel", "service")
    conversion = _require(doc, "conversion", "contract")
    transfer = _require(doc, "transfer", "contract")
    handoff = _require(doc, "handoff", "contract")

    components_doc = _require(conversion, "components", "conversion")
    if not isinstance(components_doc, dict) or not components_doc:
        raise ContractError("conversion.components must be a non-empty mapping")
    components = _parse_components(components_doc, "components", require_dtype=True)

    ring_slots_doc = _require(handoff, "ring_slots", "handoff")
    ring_slots: dict[str, int] = {}
    for key, value in ring_slots_doc.items():
        if key not in components:
            raise ContractError(
                f"handoff.ring_slots.{key}: not a declared conversion component"
            )
        ring_slots[key] = _pos_int(value, f"handoff.ring_slots.{key}")
    for name in components:
        if name not in ring_slots:
            raise ContractError(f"handoff.ring_slots: missing entry for {name!r}")

    decode_doc = doc.get("decode")
    decode_dp = decode_tp = decode_ep = 0
    decode_page_size = 0
    decode_kv_dtype = ""
    decode_components: dict[str, ContractComponent] = {}
    if decode_doc is not None:
        if not isinstance(decode_doc, dict):
            raise ContractError("decode must be a mapping")
        unknown_decode = sorted(
            set(decode_doc) - {"parallel", "page_size", "kv_cache_dtype", "components"}
        )
        if unknown_decode:
            raise ContractError(f"decode unknown keys (fail-closed): {unknown_decode}")
        dpar = _require(decode_doc, "parallel", "decode")
        if not isinstance(dpar, dict):
            raise ContractError("decode.parallel must be a mapping")
        decode_dp = _pos_int(dpar.get("dp", 1), "decode.parallel.dp")
        decode_tp = _pos_int(_require(dpar, "tp", "decode.parallel"), "decode.parallel.tp")
        decode_ep = _pos_int(dpar.get("ep", 1), "decode.parallel.ep")
        decode_cp = _pos_int(
            dpar.get("cp", dpar.get("pcp", 1)) or 1, "decode.parallel.cp"
        )
        decode_page_size = int(decode_doc.get("page_size", 0) or 0)
        if decode_page_size < 0:
            raise ContractError("decode.page_size must be non-negative")
        decode_kv_dtype = str(decode_doc.get("kv_cache_dtype", "")).lower()
        if decode_doc.get("components") is not None:
            decode_components = _parse_components(
                decode_doc["components"], "decode.components", require_dtype=True
            )
    conversion_vendor = str(conversion.get("vendor", "") or "")
    conversion_operator = str(conversion.get("operator", "") or "")
    component_operators = {}
    for name in set(components) | set(decode_components):
        operator = (
            (decode_components[name].operator if name in decode_components else "")
            or (components[name].operator if name in components else "")
        )
        if operator:
            component_operators[name] = operator
    transfer_mode = str(transfer.get("mode", "auto") or "auto").lower()
    if transfer_mode not in ("auto", "after_prefill", "chunk", "layerwise", "layer"):
        raise ContractError(f"unsupported transfer.mode {transfer_mode!r}")

    min_msg = _pos_int(transfer.get("min_message_bytes", 1), "transfer.min_message_bytes")
    max_msg = _pos_int(transfer.get("max_message_bytes", min_msg), "transfer.max_message_bytes")
    if max_msg < min_msg:
        raise ContractError(
            f"transfer.max_message_bytes {max_msg} < min {min_msg}"
        )

    return PdContract(
        schema_version=str(_require(doc, "schema_version", "contract")),
        role=role,
        model_name=str(_require(model, "name", "model")),
        dp=_pos_int(parallel.get("dp", 1), "service.parallel.dp"),
        tp=_pos_int(_require(parallel, "tp", "service.parallel"), "service.parallel.tp"),
        ep=_pos_int(parallel.get("ep", 1), "service.parallel.ep"),
        cp=_pos_int(
            parallel.get("cp", parallel.get("pcp", 1)) or 1,
            "service.parallel.cp",
        ),
        page_size=_pos_int(_require(service, "page_size", "service"), "service.page_size"),
        kv_cache_dtype=str(_require(service, "kv_cache_dtype", "service")).lower(),
        block_tokens=_pos_int(
            _require(transfer, "block_tokens", "transfer"), "transfer.block_tokens"
        ),
        layers_per_group=int(transfer.get("layers_per_group", 0)),
        min_message_bytes=min_msg,
        max_message_bytes=max_msg,
        mix_components=transfer.get("mix_components", False) is True,
        payload_crc32c=payload_crc32c,
        ring_slots=ring_slots,
        components=components,
        raw_data=doc,
        decode_dp=decode_dp,
        decode_tp=decode_tp,
        decode_ep=decode_ep,
        decode_cp=decode_cp,
        decode_page_size=decode_page_size,
        decode_kv_cache_dtype=decode_kv_dtype,
        decode_components=decode_components,
        transfer_mode=transfer_mode,
        operator_vendor=conversion_vendor,
        operator_name=conversion_operator,
        component_operators=component_operators,
    )
