"""End-to-end KV cache page chain seal and opt-in physical content digest verification."""

from __future__ import annotations

import logging
import zlib
from array import array
from typing import TYPE_CHECKING, Any, List, Optional, Sequence, Union

import msgspec
import torch

from sglang.srt.environ import InvariantCheckLevel, envs
from sglang.srt.runtime_context import get_context, get_observability
from sglang.srt.utils.invariants import resolve_level

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req

logger = logging.getLogger(__name__)

_NS_ANCHOR = 0x53474C4B  # "SGLK"
_LEN_MASK = 0xFFFFFF
_NS_TAG_MASK = 0x3F
_VALID_SEAL_BIT = 1 << 62
_BOUNDARY_SAMPLE_BYTES = 16


class PageSealViolation(RuntimeError):
    """Raised when a logical KV chain seal or physical content digest fails verification."""


def should_raise_seal_violation() -> bool:
    return (
        envs.SGLANG_IS_IN_CI.get()
        or resolve_level() >= InvariantCheckLevel.STRICT
        or kv_lifecycle_checksum_mode() == "strict"
    )


def kv_lifecycle_checksum_mode() -> str:
    ctx = get_context()
    if ctx._config_bags is None:
        return "off"
    return get_observability().kv_lifecycle_checksum


def compute_namespace_seed(
    extra_key: Optional[str] = None,
    cache_salt: Optional[str] = None,
) -> int:
    crc = _NS_ANCHOR
    if extra_key:
        crc = zlib.crc32(b"\x01" + extra_key.encode("utf-8"), crc)
    else:
        crc = zlib.crc32(b"\x00", crc)
    if cache_salt:
        crc = zlib.crc32(b"\x02" + cache_salt.encode("utf-8"), crc)
    else:
        crc = zlib.crc32(b"\x00", crc)
    return crc & 0xFFFFFFFF


def _as_int64_array(
    token_ids: Union[array, Sequence[int]], length: Optional[int] = None
) -> memoryview:
    if isinstance(token_ids, array) and token_ids.typecode == "q":
        mv = memoryview(token_ids)
        return mv if length is None else mv[:length]
    sliced = token_ids if length is None else token_ids[:length]
    return memoryview(array("q", (int(x) for x in sliced)))


def extract_seal_mod_length(seal: int) -> int:
    if seal == 0:
        return 0
    return (seal >> 32) & _LEN_MASK


def extend_chain_seal(
    prev_seal: int,
    suffix_tokens: Union[array, Sequence[int]],
    length: Optional[int] = None,
    *,
    extra_key: Optional[str] = None,
    cache_salt: Optional[str] = None,
) -> int:
    """Extend a 63-bit positive prefix chain seal associatively across token chunks."""
    mv = _as_int64_array(suffix_tokens, length)
    suffix_len = len(mv)
    if suffix_len == 0:
        return prev_seal

    ns_seed = compute_namespace_seed(extra_key, cache_salt)
    ns_tag = (ns_seed >> 26) & _NS_TAG_MASK
    if prev_seal == 0:
        prev_crc = ns_seed
        prev_len = 0
    else:
        prev_tag = (prev_seal >> 56) & _NS_TAG_MASK
        if prev_tag != ns_tag:
            raise PageSealViolation(
                f"namespace tag mismatch extending chain seal: prev={prev_tag:#x}, cur={ns_tag:#x}"
            )
        prev_crc = prev_seal & 0xFFFFFFFF
        prev_len = (prev_seal >> 32) & _LEN_MASK

    crc = zlib.crc32(mv, prev_crc) & 0xFFFFFFFF
    new_len = (prev_len + suffix_len) & _LEN_MASK
    return _VALID_SEAL_BIT | (ns_tag << 56) | (new_len << 32) | crc


def compute_chain_seal(
    token_ids: Union[array, Sequence[int]],
    length: Optional[int] = None,
    *,
    extra_key: Optional[str] = None,
    cache_salt: Optional[str] = None,
) -> int:
    if length is not None and length <= 0:
        return 0
    return extend_chain_seal(
        0,
        token_ids,
        length,
        extra_key=extra_key,
        cache_salt=cache_salt,
    )


def compute_req_chain_seal(
    req: Req,
    token_ids: Optional[Union[array, Sequence[int]]] = None,
    length: Optional[int] = None,
) -> int:
    if not envs.SGLANG_ENABLE_KV_PAGE_SEAL.get():
        return 0
    if token_ids is None:
        token_ids = req.origin_input_ids
    if token_ids is None:
        return 0
    target_len = len(token_ids) if length is None else min(int(length), len(token_ids))
    if target_len <= 0:
        return 0
    return compute_chain_seal(
        token_ids,
        target_len,
        extra_key=req.extra_key,
        cache_salt=req.cache_salt,
    )


class _StridedLayerBuffer(msgspec.Struct, frozen=True):
    tensor: torch.Tensor
    slot_stride: int = 1


def _select_mode_layers(
    seq: Sequence[torch.Tensor], *, mode: str
) -> List[torch.Tensor]:
    non_empty = [buf for buf in seq if buf is not None and buf.shape[0] > 0]
    if not non_empty:
        return []
    if mode == "boundary":
        if len(non_empty) == 1:
            return [non_empty[0]]
        return [non_empty[0], non_empty[-1]]
    return non_empty


def extract_pool_layer_buffers(kvcache: Any, *, mode: str) -> List[_StridedLayerBuffer]:
    """Collect main and sidecar KV buffers with their token-slot stride."""
    if kvcache is None or mode == "off":
        return []

    from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
    from sglang.srt.mem_cache.memory_pool import (
        DSATokenToKVPool,
        HybridLinearKVPool,
        MHATokenToKVPool,
        MLATokenToKVPool,
    )
    from sglang.srt.mem_cache.pool_host.base import HostKVCache
    from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool

    out: List[_StridedLayerBuffer] = []
    if isinstance(kvcache, HybridLinearKVPool):
        out.extend(extract_pool_layer_buffers(kvcache.full_kv_pool, mode=mode))
        if isinstance(kvcache, QSATokenToKVPool):
            for buf in _select_mode_layers(
                kvcache.qsa_compressed_k_buffer_pool, mode=mode
            ):
                out.append(
                    _StridedLayerBuffer(
                        tensor=buf, slot_stride=kvcache.qsa_compress_ratio
                    )
                )
    elif isinstance(kvcache, DSATokenToKVPool):
        for buf in _select_mode_layers(list(kvcache.kv_buffer or ()), mode=mode):
            out.append(_StridedLayerBuffer(tensor=buf, slot_stride=1))
        for idx_buf in _select_mode_layers(kvcache.index_key_cache.buffer, mode=mode):
            reshaped = idx_buf.view(-1, kvcache.index_bytes_per_token)
            out.append(
                _StridedLayerBuffer(tensor=reshaped, slot_stride=kvcache.index_kpool)
            )
    elif isinstance(kvcache, MHATokenToKVPool):
        for buf in _select_mode_layers(list(kvcache.k_buffer or ()), mode=mode):
            out.append(_StridedLayerBuffer(tensor=buf, slot_stride=1))
        for buf in _select_mode_layers(list(kvcache.v_buffer or ()), mode=mode):
            out.append(_StridedLayerBuffer(tensor=buf, slot_stride=1))
    elif isinstance(kvcache, MLATokenToKVPool):
        for buf in _select_mode_layers(list(kvcache.kv_buffer or ()), mode=mode):
            out.append(_StridedLayerBuffer(tensor=buf, slot_stride=1))
    elif isinstance(kvcache, DeepSeekV4TokenToKVPool):
        if kvcache.swa_kv_pool is not None:
            out.extend(extract_pool_layer_buffers(kvcache.swa_kv_pool, mode=mode))
        if kvcache.unified_kv_pool is not None:
            out.extend(extract_pool_layer_buffers(kvcache.unified_kv_pool, mode=mode))
    elif isinstance(kvcache, HostKVCache):
        buf = kvcache.kv_buffer
        if isinstance(buf, torch.Tensor) and buf.shape[0] > 0:
            out.append(_StridedLayerBuffer(tensor=buf, slot_stride=1))
    elif isinstance(kvcache, BaseSWAKVPool):
        out.extend(extract_pool_layer_buffers(kvcache.full_kv_pool, mode=mode))
    return out


def extract_pool_layer_tensors(kvcache: Any, *, mode: str) -> List[torch.Tensor]:
    """Collect representative KV layer buffers from MHA, MLA, SWA, Hybrid, or Host pools."""
    return [entry.tensor for entry in extract_pool_layer_buffers(kvcache, mode=mode)]


def compute_slots_digest(
    kvcache: Any,
    slot_indices: torch.Tensor,
    *,
    mode: str,
) -> int:
    """Compute a non-zero 32-bit physical content digest over valid token slot rows."""
    if kvcache is None or mode == "off" or slot_indices.numel() == 0:
        return 0
    layers = extract_pool_layer_buffers(kvcache, mode=mode)
    if not layers:
        return 0

    idx_cpu = slot_indices.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
    adler = 1
    for layer_pos, entry in enumerate(layers):
        layer = entry.tensor
        num_slots = int(layer.shape[0])
        row_idx = (
            torch.div(idx_cpu, entry.slot_stride, rounding_mode="floor")
            if entry.slot_stride > 1
            else idx_cpu
        )
        flat = layer.detach().contiguous().view(torch.uint8).view(num_slots, -1)
        selected = flat.index_select(0, row_idx.to(device=flat.device))
        if mode == "boundary" and selected.shape[1] > 2 * _BOUNDARY_SAMPLE_BYTES:
            if layer_pos % 2 == 0:
                selected = selected[:, :_BOUNDARY_SAMPLE_BYTES]
            else:
                selected = selected[:, -_BOUNDARY_SAMPLE_BYTES:]
        raw_bytes = selected.contiguous().cpu().numpy().tobytes()
        adler = zlib.adler32(raw_bytes, adler) & 0xFFFFFFFF
    return adler if adler != 0 else 1


def compute_mamba_slot_digest(
    mamba_pool: Any,
    mamba_slot: Optional[Union[int, torch.Tensor]],
    *,
    mode: str,
) -> int:
    """Compute a non-zero 32-bit digest over a MambaPool slot's conv and SSM states."""
    if mamba_pool is None or mamba_slot is None or mode == "off":
        return 0
    from sglang.srt.mem_cache.memory_pool import MambaPool

    if not isinstance(mamba_pool, MambaPool):
        return 0
    slot_idx = (
        int(mamba_slot.item())
        if isinstance(mamba_slot, torch.Tensor)
        else int(mamba_slot)
    )
    if slot_idx <= 0:
        return 0

    state = mamba_pool.mamba_cache
    adler = 1
    state_tensors: List[torch.Tensor] = [*state.conv, state.temporal]
    for buf in state_tensors:
        if buf is None or buf.shape[0] == 0 or slot_idx >= buf.shape[1]:
            continue
        layer_indices = (
            [0, buf.shape[0] - 1]
            if mode == "boundary" and buf.shape[0] > 1
            else ([0] if mode == "boundary" else list(range(buf.shape[0])))
        )
        for l_idx in layer_indices:
            slice_bytes = (
                buf[l_idx, slot_idx]
                .detach()
                .contiguous()
                .view(torch.uint8)
                .cpu()
                .numpy()
                .tobytes()
            )
            adler = zlib.adler32(slice_bytes, adler) & 0xFFFFFFFF
    return adler if adler != 0 else 1


def compute_node_page_digests(
    kvcache: Any,
    slot_indices: Optional[torch.Tensor],
    page_size: int,
    *,
    mode: Optional[str] = None,
) -> Optional[List[int]]:
    effective_mode = kv_lifecycle_checksum_mode() if mode is None else mode
    if (
        effective_mode == "off"
        or kvcache is None
        or slot_indices is None
        or slot_indices.numel() == 0
    ):
        return None
    ps = max(1, int(page_size))
    total = int(slot_indices.numel())
    digests: List[int] = []
    for start in range(0, total, ps):
        chunk = slot_indices[start : min(start + ps, total)]
        digests.append(compute_slots_digest(kvcache, chunk, mode=effective_mode))
    return digests


def verify_node_page_digests(
    kvcache: Any,
    slot_indices: Optional[torch.Tensor],
    expected_digests: Optional[Sequence[int]],
    page_size: int,
    *,
    mode: Optional[str] = None,
    stage: str,
) -> bool:
    effective_mode = kv_lifecycle_checksum_mode() if mode is None else mode
    if (
        effective_mode == "off"
        or kvcache is None
        or slot_indices is None
        or not expected_digests
    ):
        return True
    actual = compute_node_page_digests(
        kvcache, slot_indices, page_size, mode=effective_mode
    )
    if actual is None or list(actual) != list(expected_digests):
        msg = (
            f"KV physical page digest mismatch at {stage} (mode={effective_mode}): "
            f"expected={list(expected_digests)}, got={actual}"
        )
        if should_raise_seal_violation():
            raise PageSealViolation(msg)
        logger.error(msg)
        return False
    return True
