"""Routed-experts rows a client supplies for forcing (``routed_experts_input``).

A session's rows normally stay in the engine. A client that holds them too (it
received them with earlier responses, or they sit in the output store) sends
them back with a turn the engine refused for missing rows. The field is a list of
segments which together cover rows ``[0, routed_experts_start_len)``:

- ``{"rows": payload}``: a payload as returned in ``meta_info["routed_experts"]``;
- ``{"output_store_ref": ref}``: the routed experts stored under an
  ``output_store_ref`` an earlier response returned.

Either takes ``"start"`` and ``"end"`` to use only rows ``[start, end)`` of what it
names, as a client does for the last turn of a prefix that ends inside it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Sequence

import numpy as np
import pybase64

from sglang.srt.state_capturer.routed_experts_codec import (
    decode_routed_experts,
    is_zstd_routed_experts,
)

if TYPE_CHECKING:
    from radix_transfer_plugins import OutputStore

_FIELD = "routed_experts"


def decode_routed_experts_input(
    segments: Sequence[dict[str, Any]],
    *,
    num_rows: int,
    num_layers: int,
    top_k: int,
    output_store: Optional[OutputStore],
) -> np.ndarray:
    """The ``[num_rows, num_layers, top_k]`` rows the segments hold, in order.

    Reads every stored segment in one output-store read. Raises ValueError for a
    malformed segment or rows of another shape.
    """
    stored = _read_stored(
        [s for s in segments if "output_store_ref" in s], output_store=output_store
    )
    parts = []
    for segment in segments:
        if "output_store_ref" in segment:
            rows = next(stored)
        elif "rows" in segment:
            rows = _decode_payload(segment["rows"], num_layers=num_layers, top_k=top_k)
        else:
            raise ValueError(
                "a routed_experts_input segment holds 'rows' or 'output_store_ref', "
                f"got keys {sorted(segment)}"
            )
        if rows.ndim != 3 or rows.shape[1:] != (num_layers, top_k):
            raise ValueError(
                f"a routed_experts_input segment has rows of shape {rows.shape}; "
                f"this model's are [n, {num_layers}, {top_k}]"
            )
        start, end = segment.get("start", 0), segment.get("end", rows.shape[0])
        if not 0 <= start <= end <= rows.shape[0]:
            raise ValueError(
                f"a routed_experts_input segment takes rows [{start}, {end}) "
                f"of the {rows.shape[0]} it names"
            )
        parts.append(rows[start:end])
    rows = (
        np.concatenate(parts) if parts else np.zeros((0, num_layers, top_k), np.int32)
    )
    if rows.shape[0] != num_rows:
        raise ValueError(
            f"routed_experts_input holds {rows.shape[0]} rows, "
            f"routed_experts_start_len is {num_rows}"
        )
    return rows


def _decode_payload(payload: str, *, num_layers: int, top_k: int) -> np.ndarray:
    if is_zstd_routed_experts(payload):
        return decode_routed_experts(payload)
    flat = np.frombuffer(pybase64.b64decode(payload, validate=True), dtype=np.int32)
    if flat.size % (num_layers * top_k):
        raise ValueError(
            f"a base64 int32 routed experts payload of {flat.size} ids is not rows "
            f"of [{num_layers}, {top_k}]"
        )
    return flat.reshape(-1, num_layers, top_k)


def _read_stored(segments: Sequence[dict[str, Any]], *, output_store):
    """Yield every row stored under each segment's ref, its layer blocks joined, from
    one read."""
    if not segments:
        return
    if output_store is None:
        raise ValueError(
            "routed_experts_input names an output_store_ref, but the server runs "
            "without --output-store-backend"
        )
    from radix_transfer_plugins import StoreRef
    from radix_transfer_plugins.stashes.token_output import TokenOutputStash

    requests = []
    for segment in segments:
        ref = StoreRef.from_builtins(segment["output_store_ref"])
        names = [f.name for f in ref.fields if f.name.startswith(f"{_FIELD}.")]
        if not names:
            raise ValueError(f"output_store_ref {ref.key!r} stores no routed experts")
        requests.append((ref, names))
    stashes = output_store.read_many(requests, stash_type=TokenOutputStash)
    for stash in stashes:
        blocks = stash.routed_experts
        yield np.concatenate([blocks[span] for span in sorted(blocks)], axis=1)
