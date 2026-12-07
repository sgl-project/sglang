# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from array import array
from collections.abc import Sequence
from typing import TYPE_CHECKING

from sglang.srt.disaggregation.kv_events import namespaced_block_hash
from sglang.srt.mem_cache.utils import (
    get_event_hash_str,
    get_storage_hash_str,
    hash_str_to_int64,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.multimodal.cache.prefix_identity import MediaPrefixIdentity


def verified_storage_span(
    key: RadixKey,
    page_size: int,
    matched_prefix_tokens: Sequence[int] | None,
    last_hash: str | None,
    *,
    media_identity: MediaPrefixIdentity | None = None,
) -> tuple[RadixKey, list[str], int] | None:
    """Rebuild the root-anchored key of a storage span that continues a prefix.

    Returns the full key, its storage page hashes and the number of prefix
    pages, or None when the prefix does not reproduce ``last_hash``.
    """
    prefix = matched_prefix_tokens or ()
    if len(prefix) % page_size or (last_hash is not None and not prefix):
        return None

    tokens = array("q", prefix)
    tokens.extend(key.raw_token_ids())
    if media_identity is None:
        # A suffix alone does not identify earlier media boundaries.
        if prefix and key.media_identity.boundaries:
            return None
        media_identity = key.media_identity
    elif media_identity.slice(len(prefix), len(tokens)) != key.media_identity.slice(
        0, len(tokens) - len(prefix)
    ):
        return None
    full_key = type(key)(
        tokens,
        extra_key=key.extra_key,
        cache_salt=key.cache_salt,
        is_bigram=key.is_bigram,
        media_identity=media_identity.slice(0, len(tokens)),
    )
    storage_hashes = get_storage_hash_str(full_key, page_size=page_size)
    prefix_pages = len(prefix) // page_size
    if prefix_pages and storage_hashes[prefix_pages - 1] != last_hash:
        return None
    return full_key, storage_hashes, prefix_pages


def storage_key_to_event_hashes(
    key: RadixKey,
    page_size: int,
    matched_prefix_tokens: Sequence[int] | None,
    last_hash: str | None,
    *,
    namespace_seed: bytes | None,
    media_identity: MediaPrefixIdentity | None = None,
) -> dict[str, int]:
    """Map namespaced storage pages to published event IDs.

    An empty result means the prefix needed to reproduce the event IDs could
    not be verified. A hint consumer must treat those pages as unbound.
    """
    span = verified_storage_span(
        key, page_size, matched_prefix_tokens, last_hash, media_identity=media_identity
    )
    if span is None:
        return {}
    full_key, storage_hashes, prefix_pages = span

    event_hashes = get_event_hash_str(full_key, page_size=page_size)
    return {
        storage_key: namespaced_block_hash(
            hash_str_to_int64(event_hash), namespace_seed=namespace_seed
        )
        & ((1 << 64) - 1)
        for storage_key, event_hash in zip(
            storage_hashes[prefix_pages:], event_hashes[prefix_pages:], strict=True
        )
    }
