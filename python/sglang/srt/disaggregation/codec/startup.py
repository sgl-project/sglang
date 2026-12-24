"""Startup wiring: resolved --pd-config contract -> codec session.

The colleague's PD contract hook (`arg_groups/pd_disaggregation_hook.py`,
A) parses the P YAML into typed fields and stores the contract in the
resolved disagg config. This module maps those fields onto the codec
session config and builds the session once a model text config is
available. The decode-side TP is not part of the P contract, so it comes
from SGLANG_PD_CODEC_DECODE_TP; the chunk size (pool unit) comes from
SGLANG_PD_CODEC_CHUNK_TOKENS. The native source page comes from the running
serving pool (``page_size``); the contract value is only its default.
"""

from __future__ import annotations

from typing import Optional

from sglang.srt.disaggregation.codec.config import resolve_transfer_mode
from sglang.srt.disaggregation.codec.session import CodecSession, CodecSessionConfig
from sglang.srt.environ import envs


def session_config_from_fields(
    fields,
    *,
    dst_tp: Optional[int] = None,
    backend: str = "",
    device: str = "cpu",
    cuda_id: int = 0,
    chunk_tokens: Optional[int] = None,
    backend_device: str = "cuda",
    contract_hash: bytes = b"\x00" * 16,
    payload_crc32c: bool = False,
    page_size: Optional[int] = None,
    src_cp_rank: Optional[int] = None,
) -> CodecSessionConfig:
    """Map typed PD contract fields (A) onto the codec session config."""
    if fields.role != "prefill":
        raise ValueError(f"codec session needs a prefill contract, got {fields.role!r}")
    transfer = fields.transfer
    decode = getattr(fields, "decode", None)
    src_cp_size = int(getattr(fields.service.parallel, "cp", 1) or 1)
    if src_cp_rank is None:
        try:
            from sglang.srt.runtime_context import get_parallel

            src_cp_rank = int(get_parallel().attn_cp_rank)
        except Exception:  # noqa: BLE001 - standalone config tests have no runtime
            src_cp_rank = 0
    if fields.service.parallel.tp % src_cp_size:
        raise ValueError(
            f"service.parallel.tp={fields.service.parallel.tp} must be "
            f"divisible by service.parallel.cp={src_cp_size}"
        )
    src_tp = envs.SGLANG_PD_CODEC_SRC_TP.get() or (
        fields.service.parallel.tp // src_cp_size
    )
    decode_parallel = decode.parallel if decode is not None else None
    if dst_tp is not None:
        decode_tp = dst_tp
    elif decode_parallel is not None:
        decode_tp = decode_parallel.tp
    else:
        decode_tp = envs.SGLANG_PD_CODEC_DECODE_TP.get() or 1
    chunk = (
        envs.SGLANG_PD_CODEC_CHUNK_TOKENS.get()
        if chunk_tokens is None else chunk_tokens
    )
    ring_slots = dict(fields.handoff.ring_slots)
    target_components = dict(fields.conversion.components)
    if decode is not None:
        target_components.update(decode.components)
    mode, lpg = resolve_transfer_mode(
        getattr(transfer, "mode", "auto") if transfer else "auto",
        transfer.layers_per_group if transfer else 0,
    )
    component_operators = {
        name: comp.operator
        for name, comp in target_components.items()
        if getattr(comp, "operator", "")
    }
    return CodecSessionConfig(
        model_profile=fields.model.name,
        backend=backend or envs.SGLANG_PD_CODEC_BACKEND.get(),
        wire_profile="",
        placement="prefill",
        mode="chunk" if lpg > 0 else "after_prefill",
        transfer_mode=mode,
        src_tp=src_tp,
        src_cp_size=src_cp_size,
        src_cp_rank=int(src_cp_rank),
        dst_tp=decode_tp,
        dst_dp=decode_parallel.dp if decode_parallel is not None else 1,
        dst_ep=decode_parallel.ep if decode_parallel is not None else 1,
        dst_cp_size=decode_parallel.cp if decode_parallel is not None else 1,
        dst_dtype="",
        dst_quant="none",
        component_dtypes={
            name: comp.dtype for name, comp in target_components.items()
        },
        decode_component_dtypes={
            name: comp.dtype for name, comp in decode.components.items()
        }
        if decode is not None
        else {},
        operator_vendor=fields.conversion.vendor,
        operator_name=fields.conversion.operator,
        component_operators=component_operators,
        num_slots=ring_slots.get("c_KV", next(iter(ring_slots.values()), 2)),
        ring_slots=ring_slots,
        page_size=fields.service.page_size if page_size is None else page_size,
        block_tokens=transfer.block_tokens if transfer else 1536,
        chunk_tokens=chunk,
        layers_per_group=lpg,
        min_message_bytes=transfer.min_message_bytes if transfer else 0,
        max_message_bytes=transfer.max_message_bytes if transfer else 0,
        contract_hash=contract_hash,
        payload_crc32c=payload_crc32c,
        device=device,
        cuda_id=cuda_id,
        backend_device=backend_device,
    )


def create_codec_session_from_contract(
    contract,
    text_config,
    *,
    dst_tp: Optional[int] = None,
    backend: str = "",
    device: str = "cpu",
    cuda_id: int = 0,
    chunk_tokens: Optional[int] = None,
    backend_device: str = "cuda",
    src_cp_rank: Optional[int] = None,
) -> CodecSession:
    """Build the codec session from a resolved PD contract (A) and the
    model text config. Fails closed: a contract/model/capability mismatch
    raises here, before the server accepts requests."""
    if contract is None or getattr(contract, "fields", None) is None:
        raise ValueError("codec is enabled but no resolved --pd-config contract")
    integrity = contract.fields.integrity
    cfg = session_config_from_fields(
        contract.fields, dst_tp=dst_tp, backend=backend, device=device,
        cuda_id=cuda_id, chunk_tokens=chunk_tokens,
        backend_device=backend_device,
        contract_hash=bytes.fromhex(contract.contract_hash())[:16],
        payload_crc32c=integrity.payload_crc32c if integrity is not None else False,
        src_cp_rank=src_cp_rank,
    )
    return CodecSession.create(cfg, text_config)
