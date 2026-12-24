"""Helpers for Mori PD unit tests. Call them with mori_stub() active on runners
without the ``mori`` package: the Mori modules are imported on first use."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

from sglang.srt.disaggregation.common.peer import PeerLayout


def mori_peer_layout(**fields) -> PeerLayout:
    """A decode's PeerLayout: an empty TP1 layout with `fields` overriding it."""
    empty = dict(
        tp_rank=0,
        attn_tp_size=1,
        kv_item_len=0,
        state_item_lens=[],
        state_dim_per_tensor=[],
        kv_layer_ids=[],
        state_layer_ids=[],
    )
    return PeerLayout(**{**empty, **fields})


def mori_peer(
    engine_key: str = "peer",
    *,
    addr: Tuple[str, int] = ("127.0.0.1", 1234),
    remote=None,
    keys=None,
    num_kv: int = 0,
    num_aux: int = 0,
    num_state: Sequence[int] = (),
    layout: Optional[PeerLayout] = None,
    layout_rejection: Optional[str] = None,
    dcp_token_item_lens=None,
):
    """A MoriPeer whose keys follow the given buffer counts unless `keys` is
    given. `remote` is passed through untouched, so a test can use any
    sentinel for it."""
    from sglang.srt.disaggregation.mori.buffers import BufferKeys
    from sglang.srt.disaggregation.mori.peer import MoriPeer

    if keys is None:
        keys = BufferKeys.for_buffers(
            [0] * num_kv, [0] * num_aux, [[0] * n for n in num_state]
        )
    return MoriPeer(
        addr=addr,
        engine_key=engine_key,
        remote=remote,
        keys=keys,
        layout=mori_peer_layout() if layout is None else layout,
        layout_rejection=layout_rejection,
        dcp_token_item_lens=dcp_token_item_lens,
    )
