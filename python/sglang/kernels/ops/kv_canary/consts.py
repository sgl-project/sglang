from __future__ import annotations

import struct
from enum import IntEnum, IntFlag
from typing import Final

CANARY_CHAIN_ANCHOR: Final[int] = 0xC0FFEE1234567890

# Mirrors SGLang's ReqToTokenPool contract: req_pool_idx 0 is the CUDA-graph padding row, while real
# request rows start at 1.
REQ_POOL_IDX_PADDING: Final[int] = 0

# Mirrors SGLang's TokenToKVPoolAllocator contract: token-to-KV slot 0 is reserved for padded-token dummy
# writes. Since req_to_token stores token-to-KV slot ids and is zero-initialized, canary slot 0 is skipped
# instead of treating unfilled entries as real KV slots.
TOKEN_TO_KV_SLOT_PADDING: Final[int] = 0

# An ID with no valid label row in this band. Never use it as a tensor index.
UNBOUND_ROW: Final[int] = -2

# Prefix observation states stored in observations[lane, 0]; nonnegative values
# hold the sealed prefix length.
OBS_PADDING: Final[int] = -1
OBS_PLANNED: Final[int] = -2
OBS_INCOMPLETE: Final[int] = -3
OBS_STAMPED: Final[int] = -4

# A token that is not known: a plan's expected token past the request's known
# tokens, or a label's for a row a draft wrote from its own guess. The token
# check skips a row whose expected token is unknown, and one whose stored token
# is only in a launch whose rows can hold guesses.
UNKNOWN_TOKEN: Final[int] = -1

CANARY_FIELDS_PER_SLOT: Final[int] = 4
CANARY_FIELD_TOKEN: Final[int] = 0
CANARY_FIELD_POSITION: Final[int] = 1
CANARY_FIELD_PREV_HASH: Final[int] = 2
CANARY_FIELD_REAL_KV_HASH: Final[int] = 3

CANARY_INFO_SAMPLING_DIGEST_SALT: Final[int] = 1

VIOLATION_FIELDS: Final[int] = 8
VIOLATION_FIELD_KERNEL_KIND: Final[int] = 0
VIOLATION_FIELD_SLOT_IDX: Final[int] = 1
VIOLATION_FIELD_POSITION: Final[int] = 2
VIOLATION_FIELD_STORED_TOKEN: Final[int] = 3
VIOLATION_FIELD_EXPECTED_TOKEN: Final[int] = 4
VIOLATION_FIELD_STORED_CHAIN_HASH: Final[int] = 5
VIOLATION_FIELD_EXPECTED_AUX: Final[int] = 6
VIOLATION_FIELD_FAIL_REASON_BITS: Final[int] = 7


class FailReason(IntFlag):
    VERIFY_CHAIN_HASH_MISMATCH = 1 << 0
    VERIFY_POSITION_MISMATCH = 1 << 1
    VERIFY_REAL_KV_HASH_MISMATCH = 1 << 2
    WRITE_TOKEN_MISMATCH = 1 << 3
    WRITE_POSITION_MISMATCH = 1 << 4
    VERIFY_TOKEN_MISMATCH = 1 << 5
    WRITE_ROW_UNBOUND = 1 << 6
    VERIFY_ROW_UNBOUND = 1 << 7
    VERIFY_PAGE_MISMATCH = 1 << 8


MAX_REAL_KV_SOURCES: Final[int] = 4

REAL_KV_SOURCE_FIELDS_PER_ENTRY: Final[int] = 5
REAL_KV_SOURCE_FIELD_PAGE_SIZE: Final[int] = 0
REAL_KV_SOURCE_FIELD_TOKEN_STRIDE_BYTES: Final[int] = 1
REAL_KV_SOURCE_FIELD_READ_BYTES_PER_SEGMENT: Final[int] = 2
REAL_KV_SOURCE_FIELD_NUM_SEGMENTS: Final[int] = 3
REAL_KV_SOURCE_FIELD_SEGMENT_STRIDE_BYTES: Final[int] = 4


class RealKvHashMode(IntEnum):
    NONE = 0
    PARTIAL = 1
    ALL = 2


U64_MASK: Final[int] = (1 << 64) - 1


def splitmix64(value: int) -> int:
    x = value & U64_MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & U64_MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & U64_MASK
    return (x ^ (x >> 31)) & U64_MASK


def splitmix64_mix3(a: int, b: int, c: int) -> int:
    h = splitmix64(a & U64_MASK)
    h = splitmix64(h ^ (b & U64_MASK))
    h = splitmix64(h ^ (c & U64_MASK))
    return h


def to_signed_int64(value: int) -> int:
    value &= U64_MASK
    return value - (1 << 64) if value >= (1 << 63) else value


def canary_chain_initial_hash() -> int:
    return splitmix64(CANARY_CHAIN_ANCHOR)


def canary_chain_extend_hash(digest: int, token_id: int, position: int) -> int:
    return splitmix64_mix3(digest, token_id, position)


def float_to_u32_bits(value: float) -> int:
    return struct.unpack("<I", struct.pack("<f", value))[0]


def sampling_digest_from_values(
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
) -> int:
    h = splitmix64(CANARY_CHAIN_ANCHOR ^ CANARY_INFO_SAMPLING_DIGEST_SALT)
    for value in (
        float_to_u32_bits(temperature),
        float_to_u32_bits(top_p),
        int(top_k),
        float_to_u32_bits(min_p),
    ):
        h = splitmix64(h ^ (value & U64_MASK))
    return h


def canary_info(prefix_digest: int, token_id: int, sampling: int) -> int:
    return splitmix64_mix3(prefix_digest, token_id, sampling)
