"""A DFLASH draft whose KV lives in the target's sliding-window slots
(SGLANG_DFLASH_DRAFT_KV_IN_TARGET_SWA) under PD disaggregation.

The draft pool is an ``SWAKVPool`` with every draft layer on its SWA side,
indexed through the target allocator's full->SWA mapping, so its rows are the
target's SWA page ids. Under PD the draft's window travels as one more
``StateType.SWA`` state entry after the target's: it takes the same SWA page
payload as the target's window entry, and its layer ids sit in the band above
the target's layers, so it pairs entry by entry and never with a target layer.
Both PD roles must resolve the same layout; the decode's state-wire check and
the Mooncake prefill's per-entry stride check refuse a peer that does not.
"""

from typing import List, Optional, Tuple

from sglang.srt.environ import envs

# Names this entry in the PD state wire, so a peer without it fails the wire
# check with a message of its own.
DRAFT_WINDOW_WIRE_KEY = "dflash_draft_window"

# Validated on Mooncake only; NIXL and the other backends refuse the window.
DRAFT_WINDOW_PD_TRANSFER_BACKENDS = ("mooncake",)


def check_draft_kv_layouts_exclusive() -> None:
    """The draft KV ring and the draft KV in the target's SWA slots are two
    layouts of one draft pool; at most one may be asked for."""
    if (
        envs.SGLANG_ENABLE_DFLASH_DRAFT_KV_RING.get()
        and envs.SGLANG_DFLASH_DRAFT_KV_IN_TARGET_SWA.get()
    ):
        raise ValueError(
            "SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=1 and "
            "SGLANG_DFLASH_DRAFT_KV_IN_TARGET_SWA=1 both lay out the DFLASH draft "
            "KV pool; set at most one."
        )


def draft_window_pd_unsupported_reason(
    *,
    disaggregation_mode: str,
    transfer_backend: str,
    decode_host_receive_threshold: float,
    decode_enable_offload_kvcache: bool,
    pp_size: int,
) -> Optional[str]:
    """Why PD cannot carry a draft window, or None (also None without PD)."""
    if disaggregation_mode == "null":
        return None
    if transfer_backend not in DRAFT_WINDOW_PD_TRANSFER_BACKENDS:
        return (
            f"the {transfer_backend} PD transfer backend does not send the draft "
            f"window (supported: {', '.join(DRAFT_WINDOW_PD_TRANSFER_BACKENDS)})"
        )
    if pp_size > 1:
        return "pipeline parallelism places the draft on one stage only"
    if decode_host_receive_threshold < 1:
        return "decode host KV buffering has no host pool for the draft window"
    if decode_enable_offload_kvcache:
        return "decode KV offload does not back up the draft window"
    return None


def is_draft_window_pool(pool) -> bool:
    return pool is not None and pool.dflash_draft_window


def draft_window_state_entry(
    pool, *, total_kv_layers: int
) -> Tuple[List[int], List[int], List[int], List[int]]:
    """(ptrs, lens, item lens, layer ids) of the draft window's state entry:
    K of every draft layer then V, one item per SWA page."""
    from sglang.srt.disaggregation.utils import remap_draft_layer_ids

    full_ptrs, _, _ = pool.get_contiguous_buf_infos()
    if full_ptrs:
        raise RuntimeError(
            "The DFLASH draft window pool registered full-attention transfer "
            "buffers; every draft layer must sit on its sliding-window side."
        )
    ptrs, lens, item_lens = pool.get_state_buf_infos()
    num_layers = pool.swa_layer_nums
    if len(ptrs) != 2 * num_layers:
        raise RuntimeError(
            f"The DFLASH draft window pool registered {len(ptrs)} buffers for "
            f"{num_layers} layers; expected K and V per layer."
        )
    layer_ids = remap_draft_layer_ids(list(range(num_layers)) * 2, total_kv_layers)
    return list(ptrs), list(lens), list(item_lens), layer_ids


def check_draft_window_backend(backend) -> None:
    """The draft runner's attention backend must read the draft pool through
    its sliding-window page table: one reading it by full-attention ids would
    read other tokens' rows."""
    from sglang.srt.layers.attention.flashattention_backend import (
        FlashAttentionBackend,
    )

    if not (
        isinstance(backend, FlashAttentionBackend)
        and backend.use_sliding_window_kv_pool
    ):
        raise RuntimeError(
            f"The DFLASH draft attention backend {type(backend).__name__} does "
            "not read the draft pool through the sliding-window page table, "
            "which SGLANG_DFLASH_DRAFT_KV_IN_TARGET_SWA needs."
        )
