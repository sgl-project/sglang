"""Versioned wire types; independent of the serving engine and tensor libraries."""

from __future__ import annotations

from typing import Annotated, Literal

import msgspec

VERSION = 1

# Opaque identity of the computation stored in one KV token slot. Zero is invalid.
Origin = tuple[int, int]


class FeatureArray(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    name: str
    compatibility_id: str
    dtype: Literal["float32", "bfloat16"]
    shape: tuple[int, int]
    data: bytes


class RequestStart(msgspec.Struct, tag=True, frozen=True, forbid_unknown_fields=True):
    key: str
    rid: str
    bootstrap_room: str | None
    role: Literal["aggregated", "prefill", "decode"]
    token_ids: tuple[int, ...]
    cached_prefix_len: int
    compatibility_ids: tuple[str, ...]
    model_id: str
    prompt_len: int
    producer_id: str
    epoch: int = 0
    history_origins: tuple[Origin, ...] = ()
    input_scores: bool = False
    input_origins: bytes = (
        b""  # Packed little-endian int64 pairs, one per cached input.
    )
    # Optional retention hint from the originating engine's full KV pool.
    cache_page_size: Annotated[int, msgspec.Meta(gt=0)] | None = None


class Rows(msgspec.Struct, tag=True, frozen=True, forbid_unknown_fields=True):
    key: str
    start_position: int
    token_ids: tuple[int, ...]
    features: tuple[FeatureArray, ...]
    export_timestamp: float
    producer_id: str
    epoch: int = 0
    rid: str = ""
    prompt_len: int = 0
    origins: tuple[Origin, ...] = ()
    history_origins: tuple[Origin, ...] = ()
    # Final rows may include cached history beyond the visible score boundary.
    output_length: int | None = None


class RequestEnd(msgspec.Struct, tag=True, frozen=True, forbid_unknown_fields=True):
    key: str
    reason: Literal["finished", "aborted", "retracted", "handed_off"]
    output_length: int
    producer_id: str
    epoch: int = 0


class Gap(msgspec.Struct, tag=True, frozen=True, forbid_unknown_fields=True):
    # A transport-wide gap uses key="*" when disconnected or over budget.
    key: str
    position: int
    producer_id: str
    epoch: int = 0


Message = RequestStart | Rows | RequestEnd | Gap


class Envelope(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    version: Literal[1]
    sequence: int
    message: Message


decoder = msgspec.msgpack.Decoder(Envelope)
encoder = msgspec.msgpack.Encoder()
