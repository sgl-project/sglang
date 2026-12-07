"""Kimi-K3.1 gfx950 DSA verify front fusion behind SGLANG_OPT_K3_DSA_FUSED_FRONT
(default off), after TokenSpeed #3755. Applies to target-verify forwards of a DSA layer
whose projection front ran in the monokernel (``_mono_pre``), with NoPE MLA, an FP8
index-K cache and no DCP.

The index key LayerNorm + FP8 index-K store, the index query quant + head gate and the
fp8_ds_mla latent KV store run in one launch (``dsa_fused_front.dsa_front_fp8``) instead
of the indexer prologue's launches before the top-k and the attention core's KV write
after it. The latent store moves ahead of the indexer:

1. ``forward_absorb_rocm_prepare`` arms a ``FrontKv`` on the indexer's NoPE prologue
   (``arm_front``) and disarms it after the indexer, also when that raises
   (``disarm_front``), which says
   whether the KV was stored; prepare hands that to ``forward_absorb_rocm_core`` in its
   inner state, and the core then attends with ``save_kv_cache=False``.
2. ``RocmNoPEPrologue.forward`` calls ``index_kv_prep``, which runs the layer's own
   KV write through the pool with ``_kv_capture`` open: the pool records the
   fp8_ds_mla write (``capture_kv_write``) instead of launching it, or writes it itself
   when it does not take the record. Either way the KV is stored exactly once.

Streams and threads: the front is armed in prepare and launched by the indexer's NoPE
prologue, which on the monokernel path runs on the calling stream (no side stream), and
the core reads the KV on that stream too. ``FrontKv`` records the stream it was armed on;
on any other stream the prologue leaves the front unused and the core stores the KV.
``_kv_capture`` is a process-global side channel, open only inside ``_capturing()`` on
the forward thread (one process drives one device).

Every decision depends on module setup, shapes and the current stream only (fixed
while a graph is captured), so a captured graph and its replays agree, and every
decline leaves the stock path to run. The switch is independent
of SGLANG_ENABLE_ROCM_K3_DSA_FUSED_PROLOGUE: the front makes its own index plan
(``dsa_prologue_hip.index_qk_prep_plan``, the ``index`` part's) even with that off.
"""

from __future__ import annotations

import contextlib
import functools
from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.utils import is_gfx95_supported

_is_gfx95 = is_gfx95_supported()


@functools.lru_cache(maxsize=1)
def front_enabled() -> bool:
    return _is_gfx95 and envs.SGLANG_OPT_K3_DSA_FUSED_FRONT.get()


def _current_stream() -> Optional[torch.cuda.Stream]:
    return torch.cuda.current_stream() if torch.cuda.is_available() else None


class FrontKv:
    """The latent rows a layer's verify forward stores, handed from prepare to the
    indexer prologue; ``stored`` once the KV write has been issued."""

    __slots__ = ("attn_mqa", "forward_batch", "k_nope", "k_pe", "stream", "stored")

    def __init__(self, attn_mqa, forward_batch, k_nope, k_pe) -> None:
        self.attn_mqa = attn_mqa
        self.forward_batch = forward_batch
        self.k_nope = k_nope
        self.k_pe = k_pe
        self.stream = _current_stream()
        self.stored = False

    def on_arming_stream(self) -> bool:
        return _current_stream() == self.stream


# the records of an open _capturing(), else None
_kv_capture: Optional[list] = None


def capture_kv_write(pool, dst_buffer, loc, cache_k_nope, cache_k_rope) -> bool:
    """MLATokenToKVPool's fp8_ds_mla write hook (Kimi-K3.1 rows, switch on): inside
    ``_capturing()``, record the write instead of launching it. False outside one, for a
    second write, or for a write the fused front does not take (the pool then writes it
    itself)."""
    if _kv_capture is None or _kv_capture:
        return False
    from sglang.kernels.ops.attention.dsa.dsa_fused_front import KvRowsStore
    from sglang.srt.layers.attention.dsa import dsa_prologue_hip

    plan = dsa_prologue_hip.fp8_ds_mla_store_plan(
        pool, dst_buffer, loc, cache_k_nope, cache_k_rope
    )
    if plan is None:
        return False
    _kv_capture.append(KvRowsStore(**plan))
    return True


@contextlib.contextmanager
def _capturing():
    global _kv_capture
    records: list = []
    _kv_capture = records
    try:
        yield records
    finally:
        _kv_capture = None


def _capture_latent_store(front: FrontKv):
    """The stock latent store of ``front``, recorded (a KvRowsStore) or, when the pool
    did not take the record, already issued (None)."""
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc
    from sglang.srt.model_executor.forward_context import get_kv_layers

    layer = front.attn_mqa
    with _capturing() as records:
        get_kv_layers().layer(layer.layer_id).store_mla(
            layer,
            KVWriteLoc.for_layer(front.forward_batch, layer),
            front.k_nope,
            front.k_pe,
        )
    return records[0] if records else None


def _index_layer(prologue, indexer):
    """The layer's static index plan (dsa_prologue_hip.index_layer), shared with the
    prologue's own fused index prep (``prologue.index_layer``) and resolved by the front
    at most once; None declines for good."""
    from sglang.srt.layers.attention.dsa import dsa_prologue_hip

    if not prologue.front_layer_resolved:
        if prologue.index_layer is None:
            prologue.index_layer = dsa_prologue_hip.index_layer(indexer)
        prologue.front_layer_resolved = True
    return prologue.index_layer


def arm_front(attn, forward_batch, latent_cache, k_nope) -> Optional[FrontKv]:
    """In the prepare of a monokernel forward, before the indexer: hand the indexer's
    NoPE prologue the latent rows to store. k_nope [T, 1, R] and latent_cache
    [T, R + rope] as prepare holds them; None leaves the KV store to the core."""
    if not (
        front_enabled()
        and forward_batch.forward_mode.is_target_verify()
        and attn.dcp_size == 1
        and attn.save_kv_cache
        and attn.use_dsa
        and attn.current_attention_backend == "dsa"
        # NoPE: the core attends through its plain absorbed attn_mqa call
        and attn.rotary_emb is None
    ):
        return None
    indexer = attn.indexer
    prologue = None if indexer is None else indexer.rocm_nope_prologue
    if prologue is None or indexer.fp4_index_k:
        return None
    layer = _index_layer(prologue, indexer)
    if layer is None:
        return None
    k_pe = latent_cache[..., attn.kv_lora_rank :].unsqueeze(1)
    front = FrontKv(attn.attn_mqa, forward_batch, k_nope, k_pe)
    prologue.front_kv = front
    return front


def disarm_front(attn, front: Optional[FrontKv]) -> bool:
    """After the indexer: whether the latent KV is already stored."""
    if front is None:
        return False
    attn.indexer.rocm_nope_prologue.front_kv = None
    return front.stored


def index_kv_prep(prologue, forward_batch, layer_id: int, query, gate, key, front):
    """RocmNoPEPrologue.forward's (q_fp8, weights) with the index key and the latent KV
    stored, on the stream ``front`` was armed on. The latent KV is stored exactly once
    whatever this returns; None: the index plan declined (as the prologue's own fused
    index prep would), so the stock index path runs."""
    from sglang.kernels.ops.attention.dsa import dsa_fused_front
    from sglang.kernels.ops.attention.dsa import dsa_prologue_hip as kernels
    from sglang.srt.layers.attention.dsa import dsa_prologue_hip

    record = _capture_latent_store(front)
    front.stored = True
    plan = dsa_prologue_hip.index_qk_prep_plan(
        prologue.index_layer, forward_batch, layer_id, query, gate, key
    )
    if plan is None:
        if record is not None:
            # the KV store alone
            kernels.fp8_ds_mla_store(
                record.kv_buffer,
                record.loc,
                record.k_nope,
                record.k_rope,
                scale_ue8m0=record.scale_ue8m0,
                dcp_size=record.dcp_size,
                dcp_rank=record.dcp_rank,
            )
        return None
    if record is None:
        # the pool wrote the KV itself: the index prep alone
        return kernels.index_qk_prep_fp8(**plan)
    return dsa_fused_front.dsa_front_fp8(kv=record, **plan)
