"""Wire envelope for the heterogeneous PD codec.

Layout: 64B header + payload (payload starts at byte 64, no padding), 4KiB
chunkable. The header is the only format the framework owns; conversion
backends never build headers themselves. The D receiver's staging layout is
"64B header + payload" with no pad, so P must not insert one.

The header is the frozen P/D wire contract (PDW2, 2026-12-02 protocol
proposal): magic/version 0-7, component family/id 6-7, contract hash 8-23,
epoch 24-27, seq 28-31, request id 32-35, layer range 36-39, page range
40-49, payload bytes 44-47, src/dst rank 50-51, flags 52-53, payload CRC32C
56-59, header CRC32C 60-63. All fields little-endian. The D receiver
fail-closes on every check: magic/version, header CRC, contract hash, seq
window and component family/id.

Checksums are CRC32C (Castagnoli): the header CRC always covers the first
60 bytes; the payload CRC is opt-in via FLAG_PAYLOAD_CRC because the decode
contract disables it by default and the pure-Python fallback is slow on
multi-MiB frames. blake2b is retired with the old layout.

All length paths fail closed: packing rejects a payload beyond the wire
capacity instead of truncating, unpacking rejects declarations beyond the
format capacity, and payload verification rejects buffers shorter than the
declared length (no silent slicing).
"""

from __future__ import annotations

import struct
from typing import Optional

from sglang.srt.disaggregation.codec.spi import (
    BlockDescriptor,
    component_family,
)

HEADER_SIZE = 64
PAYLOAD_ALIGN = HEADER_SIZE
CHUNK_SIZE = 4 * 1024
MAGIC = b"PDW2"
# PDW2 is a new magic+version pair on purpose: the old GPDC/v2 layout (and
# the D-side PDW1) must be rejected outright rather than parsed as this one.
FORMAT_VERSION = 1
# Absolute wire-format ceiling (project policy). With C2 the envelope is a
# whole chunk per (component, target rank): the c_KV chunk at 8192 tokens is
# 88 MiB bf16, and KDA state per target shard is 17 MiB. Set high enough for
# the configured chunk plus headroom; deployments with a larger chunk size
# must raise this with the pool unit, and frames beyond the transport burst
# guideline (~2 MiB) may later need descriptor-bound sub-frame splitting.
MAX_PAYLOAD_BYTES = 128 * 1024 * 1024

# Header flag bits (frozen in the PDW2 table; changing them bumps the
# version). TAIL_BLOCK marks a final partial wire page.
FLAG_LAST = 1 << 0
FLAG_TAIL = 1 << 1
FLAG_PAYLOAD_CRC = 1 << 2
FLAG_OPAQUE = 1 << 3

# layer_first sentinel for a chunk-scope envelope: layer_count=0 means the
# envelope carries every layer of the component (geometry from the
# contract/descriptor, not the header).
LAYER_ALL = 0xFFFF

# Wire page granularity in tokens once the contract's block_tokens is not
# carried alongside a descriptor (receive-side default). P planners stamp
# the contract value onto BlockDescriptor.page_tokens.
DEFAULT_PAGE_TOKENS = 1536

_POLY = 0x82F63B78  # CRC32C (Castagnoli), reflected


def _crc32c_table() -> tuple:
    table = []
    for i in range(256):
        c = i
        for _ in range(8):
            c = (c >> 1) ^ (_POLY if c & 1 else 0)
        table.append(c)
    return tuple(table)


_CRC32C_TABLE = _crc32c_table()


def crc32c(data) -> int:
    """CRC32C (Castagnoli). Pure Python; used for the 60B header always and
    for payloads only when FLAG_PAYLOAD_CRC is enabled by the contract."""
    crc = 0xFFFFFFFF
    table = _CRC32C_TABLE
    for b in data:
        crc = (crc >> 8) ^ table[(crc ^ b) & 0xFF]
    return crc ^ 0xFFFFFFFF


def compute_checksum(payload: bytes) -> int:
    """Payload checksum (CRC32C); kept as the public name used by the pools."""
    return crc32c(payload)


# magic(4) ver(1) hdr_len(1) comp_family(1) comp_id(1) | contract_hash(16)
# epoch(4) seq(4) request_id(4) layer_first(2) layer_count(2) page_first(4)
# payload_bytes(4) n_pages(2) src_rank(1) dst_rank(1) flags(2) reserved(2)
# payload_crc32c(4) hdr_crc32c(4) = 64B
_HEADER = struct.Struct("<4sBBBB16sIIIHHIIHBBHHII")
assert _HEADER.size == HEADER_SIZE

_HEADER_CRC_OFFSET = 60
_ZERO_HASH = bytes(16)


def _layer_range(block: BlockDescriptor) -> tuple[int, int]:
    if block.layer_id == LAYER_ALL:
        # Chunk-scope envelope. D semantics: layer_count carries the explicit
        # covered-layer count; 0 keeps the legacy "all layers" sentinel.
        return 0, max(0, int(block.layer_count))
    return block.layer_id, max(1, int(block.layer_count))


def _page_range(block: BlockDescriptor) -> tuple[int, int]:
    page_tokens = block.page_tokens or DEFAULT_PAGE_TOKENS
    if page_tokens <= 0:
        raise ValueError(f"page_tokens must be positive, got {page_tokens}")
    # Planner overrides (chunk-local D semantics) win over the absolute
    # derivation: page numbering restarts per chunk, n_pages spans the
    # message's tokens rather than the absolute page grid.
    if block.page_first >= 0:
        if block.n_pages >= 0:
            return block.page_first, block.n_pages
        span = max(0, block.position_end - block.position_start)
        return block.page_first, -(-span // page_tokens)
    page_first = block.position_start // page_tokens
    if block.valid_len <= 0:
        return page_first, 0
    last_page = (block.position_end - 1) // page_tokens
    return page_first, last_page - page_first + 1


def build_header(
    block: BlockDescriptor,
    payload_bytes: int,
    payload_crc32c: int = 0,
    flags: int = 0,
) -> bytes:
    """Encode the 64B PDW2 header. Rejects out-of-range lengths and fields so
    a bad plan fails here instead of on the wire."""
    if not 0 <= payload_bytes <= MAX_PAYLOAD_BYTES:
        raise ValueError(
            f"payload_bytes {payload_bytes} outside [0, {MAX_PAYLOAD_BYTES}]"
        )
    if not 0 <= block.epoch < 1 << 32:
        raise ValueError(f"epoch out of u32 range: {block.epoch}")
    if not 0 <= block.seq < 1 << 32:
        raise ValueError(f"seq out of u32 range: {block.seq}")
    if not 0 <= block.request_id < 1 << 32:
        raise ValueError(f"request_id out of u32 range: {block.request_id}")
    if not 0 <= block.src_rank < 1 << 8:
        raise ValueError(f"src_rank out of u8 range: {block.src_rank}")
    if not 0 <= block.dst_rank < 1 << 8:
        raise ValueError(f"dst_rank out of u8 range: {block.dst_rank}")
    if not 0 <= flags < 1 << 16:
        raise ValueError(f"flags out of u16 range: {flags}")
    if not 0 <= payload_crc32c < 1 << 32:
        raise ValueError(f"payload_crc32c out of u32 range: {payload_crc32c}")
    contract_hash = block.contract_hash or _ZERO_HASH
    if len(contract_hash) != 16:
        raise ValueError(
            f"contract_hash must be 16B, got {len(contract_hash)}B"
        )
    layer_first, layer_count = _layer_range(block)
    if not 0 <= layer_first < 1 << 16 or not 0 <= layer_count < 1 << 16:
        raise ValueError(
            f"layer range out of u16: first={layer_first} count={layer_count}"
        )
    page_first, n_pages = _page_range(block)
    if not 0 <= page_first < 1 << 32:
        raise ValueError(f"page_first out of u32 range: {page_first}")
    if not 0 <= n_pages < 1 << 16:
        raise ValueError(f"n_pages out of u16 range: {n_pages}")
    family = component_family(block.component)
    raw = _HEADER.pack(
        MAGIC, FORMAT_VERSION, HEADER_SIZE, family, int(block.component),
        bytes(contract_hash), block.epoch, block.seq, block.request_id,
        layer_first, layer_count, page_first, payload_bytes, n_pages,
        block.src_rank, block.dst_rank, flags, 0, payload_crc32c, 0,
    )
    crc = crc32c(raw[:_HEADER_CRC_OFFSET])
    return raw[:_HEADER_CRC_OFFSET] + struct.pack("<I", crc)


def pack_envelope(
    block: BlockDescriptor,
    payload: bytes,
    flags: int = 0,
) -> bytes:
    """Full envelope (header + payload). The payload CRC is computed
    only when the caller asks for it via FLAG_PAYLOAD_CRC; the D contract
    leaves it off. Callers that stage the payload separately (wire slots, GPU
    buffers) use build_header + compute_checksum instead of concatenating a
    second copy."""
    payload = bytes(payload)
    if len(payload) > MAX_PAYLOAD_BYTES:
        raise ValueError(
            f"payload {len(payload)}B exceeds wire capacity {MAX_PAYLOAD_BYTES}B"
        )
    payload_crc = compute_checksum(payload) if flags & FLAG_PAYLOAD_CRC else 0
    return build_header(block, len(payload), payload_crc, flags) + payload


def unpack_header(buf: memoryview, page_tokens: Optional[int] = None) -> tuple[BlockDescriptor, int, int, int]:
    """Parse and validate the PDW2 header; return (descriptor, payload_bytes,
    payload_crc32c, flags). Rejects wrong magic/version/header-size, a bad
    header CRC, and any payload_bytes beyond the format capacity before the
    payload is read. Token coordinates are reconstructed from the wire page
    range using BlockDescriptor.page_tokens (default 1536)."""
    if len(buf) < HEADER_SIZE:
        raise ValueError(f"envelope too short for header: {len(buf)} bytes")
    (magic, ver, hsize, family, comp, contract_hash, epoch, seq, request_id,
     layer_first, layer_count, page_first, payload_bytes, n_pages,
     src_rank, dst_rank, flags, _rsv, payload_crc32c, hdr_crc) = (
        _HEADER.unpack_from(buf, 0)
    )
    if magic != MAGIC:
        raise ValueError(f"bad magic: {magic!r}")
    if ver != FORMAT_VERSION:
        raise ValueError(f"unsupported envelope version: {ver}")
    if hsize != HEADER_SIZE:
        raise ValueError(f"bad header size: {hsize}")
    if crc32c(memoryview(buf)[:_HEADER_CRC_OFFSET]) != hdr_crc:
        raise ValueError("header CRC32C mismatch")
    if payload_bytes > MAX_PAYLOAD_BYTES:
        raise ValueError(
            f"declared payload_bytes {payload_bytes} exceeds capacity "
            f"{MAX_PAYLOAD_BYTES}"
        )
    page_tokens = int(page_tokens or DEFAULT_PAGE_TOKENS)
    position_start = page_first * page_tokens
    position_end = (
        position_start + n_pages * page_tokens if n_pages else position_start
    )
    block = BlockDescriptor(
        layer_id=LAYER_ALL if layer_count == 0 else layer_first,
        component=comp,
        position_start=position_start,
        position_end=position_end,
        valid_len=position_end - position_start,
        epoch=epoch,
        codec_id=0,
        contract_hash=bytes(contract_hash),
        seq=seq,
        request_id=request_id,
        src_rank=src_rank,
        dst_rank=dst_rank,
        page_tokens=page_tokens,
        layer_count=int(layer_count),
    )
    return block, payload_bytes, payload_crc32c, flags


def verify_payload(
    buf: memoryview, payload_bytes: int, payload_crc32c: int, flags: int = 0
) -> None:
    """Verify the payload region. Requires the buffer to hold at least
    HEADER_SIZE + payload_bytes; truncation is an error, never a silent short
    read. The CRC32C is checked only when FLAG_PAYLOAD_CRC is set (the decode
    contract disables payload CRC by default)."""
    need = HEADER_SIZE + payload_bytes
    if len(buf) < need:
        raise ValueError(
            f"envelope truncated: {len(buf)}B available, {need}B required "
            f"(declared payload {payload_bytes}B)"
        )
    if flags & FLAG_PAYLOAD_CRC:
        payload = bytes(buf[HEADER_SIZE:need])
        if compute_checksum(payload) != payload_crc32c:
            raise ValueError("payload CRC32C mismatch")


def verify_envelope(buf: memoryview) -> BlockDescriptor:
    """Full receive-side check: header (including its CRC), declared length vs
    actual length, and the payload CRC when the frame asks for it. Returns the
    descriptor for further semantic validation against the contract."""
    block, payload_bytes, payload_crc32c, flags = unpack_header(buf)
    verify_payload(buf, payload_bytes, payload_crc32c, flags)
    return block
