"""Golden byte layout of the unified KV pool, for every sub-pool chain.

PD prefill and decode peers address each other's page envelopes by physical
page id, and HiCache copies whole envelopes and state entries, so the values
pinned here include the wire format (chain order, bands, entry bytes, view
offsets and strides, the slot-0 sink, the regions PD registers, each host
layout and the L3 format tags) and capacity results (slot bounds and empty
pool capacity). Total-budget sizing charges the sink once and fixed request
storage outside the arena; capacity literals include that accounting. Nothing is recomputed from the implementation at test time:
the literals were produced once and are compared as data.
"""

import json
import math
import re
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Tuple
from unittest.mock import patch

import msgspec
import numpy
import torch

from sglang.srt.mem_cache.kv.decl import (
    FP8_DS_MLA,
    INDEX_K_PART,
    KV_PART,
    FullLayerParts,
    FullLifetime,
    IndexKeyGeometry,
    MHAGeometry,
    MLAGeometry,
    MLARowFormat,
    PartDecl,
    StateGeometry,
    StateReplay,
    WindowLayers,
    WindowLifetime,
    kv_layer_decls,
    target_lifetimes,
    with_state_ple,
    with_state_replay,
)
from sglang.srt.mem_cache.kv.layout.base import check_physical_id_bound
from sglang.srt.mem_cache.kv.layout.page import PageEnvelopeHostLayout
from sglang.srt.mem_cache.kv.layout.unit import (
    LAYER_MAJOR,
    REPLICATED,
    SLOTS,
    TOKEN_MAJOR,
    TypeRows,
    UnitLayout,
    encode_dtype,
    flat_rows,
    identity,
    place,
    rows_view,
    start_aligns,
    token_replicas,
)
from sglang.srt.mem_cache.kv.memory.arena import plan_bands
from sglang.srt.mem_cache.kv.plan import KVStoragePlan, plan_kv_storage
from sglang.srt.mem_cache.kv.storage import host_projects
from sglang.srt.mem_cache.layout.fused_draft import (
    LAYER_FULL,
    LAYER_STATE,
    LAYER_WINDOW,
    DraftKVGeometry,
    DraftKVProfile,
    DraftLayerSet,
    DraftMLAGeometry,
    FusedDraftPlacement,
    PlacementContext,
    describe_draft_parts,
    place_fused_draft,
)
from sglang.srt.mem_cache.layout.paged_view import paged_view
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import (
    UnifiedGeometry,
    bind_test_draft,
    build_declared_bundle,
    build_unified_bundle,
    fused_draft_layout_summary,
    setup_allocator_context,
    unified_layout_summary,
)

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


_DENSE_DRAFT = MHAGeometry(
    head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.float16
)
_STATE_DRAFT = StateGeometry(
    conv_state_shapes=((3, 8),),
    conv_dtype=torch.bfloat16,
    temporal_state_shape=(1, 4, 8),
    temporal_dtype=torch.float32,
)


def _draft(*hosts: str) -> FusedDraftPlacement:
    return FusedDraftPlacement.from_counts(
        counts={h: [1] for h in hosts},
        geometries={h: _STATE_DRAFT if h == "mamba" else _DENSE_DRAFT for h in hosts},
        # The target's window sub-pool hosts as a window.
    )


def _swa(**kw) -> UnifiedGeometry:
    return UnifiedGeometry(
        chain="swa", full_layer_ids=(0, 1), swa_layer_ids=(2, 3), **kw
    )


def _mamba(**kw) -> UnifiedGeometry:
    return UnifiedGeometry(
        chain="mamba", full_layer_ids=(0, 1), state_layer_ids=(2, 3), **kw
    )


def _tri(**kw) -> UnifiedGeometry:
    return UnifiedGeometry(
        chain="tri",
        full_layer_ids=kw.pop("full_layer_ids", (0, 1)),
        swa_layer_ids=kw.pop("swa_layer_ids", (2, 3)),
        state_layer_ids=kw.pop("state_layer_ids", (0, 2)),
        **kw,
    )


_CONFIGS = {
    # Entries align32(2 x (16 B K + 16 B V)) = 64 B. The arena contains
    # 64 full + 64 window entries and one shared 64 B sink.
    "swa_p1": _swa(page_size=1),
    "swa_p16": _swa(page_size=16, full_tokens=64 * 16, swa_tokens=64 * 16),
    "swa_p64": _swa(page_size=64, full_tokens=64 * 64, swa_tokens=64 * 64),
    # Asymmetric rows; the full entry's raw size (3 x 48 B) is not a multiple of 32.
    "swa_p16_asym": UnifiedGeometry(
        chain="swa",
        full_layer_ids=(0, 1, 2),
        swa_layer_ids=(3, 4),
        page_size=16,
        v_head_dim=16,
        swa_head_num=2,
        full_tokens=64 * 16,
        swa_tokens=64 * 16,
    ),
    # The same rows on layer-major pages: no entry pad, so the full page is
    # 3 x 16 x 48 B rather than 16 x 160 B.
    "swa_p16_asym_layer_major": UnifiedGeometry(
        chain="swa",
        full_layer_ids=(0, 1, 2),
        swa_layer_ids=(3, 4),
        page_size=16,
        v_head_dim=16,
        swa_head_num=2,
        full_tokens=64 * 16,
        swa_tokens=64 * 16,
        layer_major=True,
    ),
    "swa_p16_fp8": _swa(
        page_size=16,
        head_num=2,
        swa_head_num=2,
        kv_cache_dtype=torch.float8_e4m3fn,
        full_tokens=64 * 16,
        swa_tokens=64 * 16,
    ),
    "swa_p16_draft_full": _swa(
        page_size=16,
        fused_draft=_draft("full"),
        full_tokens=64 * 16,
        swa_tokens=64 * 16,
    ),
    "swa_p16_draft_full_swa": _swa(
        page_size=16,
        fused_draft=_draft("full", "window_32"),
        full_tokens=64 * 16,
        swa_tokens=64 * 16,
    ),
    "swa_p16_bytes": _swa(page_size=16, byte_budget=1 << 20),
    # The 96 B conv block is padded to 128 B before the two 128 B temporal rows.
    # The 384 B state entry/sink preserves 64 B temporal alignment across slots.
    "mamba_p1": _mamba(page_size=1),
    "mamba_p16": _mamba(page_size=16, full_tokens=64 * 16),
    "mamba_p64": _mamba(page_size=64, full_tokens=64 * 64),
    "mamba_p16_draft_full": _mamba(
        page_size=16, fused_draft=_draft("full"), full_tokens=64 * 16
    ),
    "mamba_p16_draft_state": _mamba(
        page_size=16, fused_draft=_draft("mamba"), full_tokens=64 * 16
    ),
    "mamba_p16_bytes": _mamba(page_size=16, byte_budget=1 << 20),
    "mamba_p16_slice_axis": _mamba(
        page_size=16, conv_slice_axis=1, full_tokens=64 * 16
    ),
    "mla_p1": _mamba(page_size=1, mla=True),
    "mla_p16": _mamba(page_size=16, mla=True, full_tokens=64 * 16),
    "mla_p64": _mamba(page_size=64, mla=True, full_tokens=64 * 64),
    "mla_p16_draft_full": _mamba(
        page_size=16, mla=True, fused_draft=_draft("full"), full_tokens=64 * 16
    ),
    "mla_p16_layer_major": _mamba(
        page_size=16, mla=True, layer_major=True, full_tokens=64 * 16
    ),
    # Full, window and state share one sink, sized to their largest unit.
    "tri_p1": _tri(page_size=1),
    "tri_p16": _tri(page_size=16, full_tokens=64 * 16, swa_tokens=64 * 16),
    "tri_p64": _tri(page_size=64, full_tokens=64 * 64, swa_tokens=64 * 64),
    "tri_p16_asym": _tri(
        page_size=16,
        v_head_dim=16,
        swa_head_num=2,
        full_tokens=64 * 16,
        swa_tokens=64 * 16,
    ),
    "tri_p16_draft_full": _tri(
        page_size=16,
        fused_draft=_draft("full"),
        full_tokens=64 * 16,
        swa_tokens=64 * 16,
    ),
    "tri_p16_draft_swa": _tri(
        page_size=16,
        fused_draft=_draft("window_32"),
        full_tokens=64 * 16,
        swa_tokens=64 * 16,
    ),
    "tri_p16_draft_state": _tri(
        page_size=16,
        fused_draft=_draft("mamba"),
        full_tokens=64 * 16,
        swa_tokens=64 * 16,
    ),
    "tri_p16_slice_axis": _tri(
        page_size=16,
        conv_slice_axis=1,
        full_tokens=64 * 16,
        swa_tokens=64 * 16,
    ),
    # Speculative verify scratch in the request entries beside each state
    # sub-pool: per-step SSM states laid out as the committed ones, on the
    # 4096-byte address granule, plus per-step conv windows and the accept
    # count. GDN-like: one conv window, fp32 [HV, V, K] states.
    "gdn_spec_p16": _mamba(
        page_size=16,
        conv_shapes=((3, 48),),
        temporal_shape=(2, 8, 8),
        speculative_num_draft_tokens=3,
        full_tokens=64 * 16,
    ),
    # KDA-like: q, k and v conv windows, bf16 states.
    "kda_spec_p16": _mamba(
        page_size=16,
        conv_shapes=((3, 16), (3, 16), (3, 16)),
        temporal_shape=(2, 8, 8),
        temporal_dtype=torch.bfloat16,
        speculative_num_draft_tokens=4,
        full_tokens=64 * 16,
    ),
    # Mamba2-like: one conv window, fp32 [heads, head_dim, state] states.
    "mamba2_spec_p16": _mamba(
        page_size=16,
        conv_shapes=((3, 24),),
        temporal_shape=(2, 4, 8),
        speculative_num_draft_tokens=2,
        full_tokens=64 * 16,
    ),
    # One state layer with a 96 B SSM step: the granule alone would give an
    # 8192 B entry; a whole number of steps too takes lcm(4096, 96) = 12288.
    "pitch_spec_p16": UnifiedGeometry(
        chain="mamba",
        full_layer_ids=(0, 1),
        state_layer_ids=(2,),
        page_size=16,
        temporal_shape=(1, 3, 8),
        speculative_num_draft_tokens=3,
        full_tokens=64 * 16,
    ),
    # A fused draft state band over a state pool that keeps verify scratch.
    "tri_spec_p16_draft_state": _tri(
        page_size=16,
        fused_draft=_draft("mamba"),
        speculative_num_draft_tokens=3,
        full_tokens=64 * 16,
        swa_tokens=64 * 16,
    ),
    # A pipeline stage holding layers 2 and 3 of a four-layer model.
    "tri_pp_stage": _tri(
        page_size=16,
        full_layer_ids=(2,),
        swa_layer_ids=(3,),
        state_layer_ids=(2,),
        start_layer=2,
        end_layer=4,
        full_tokens=64 * 16,
        swa_tokens=64 * 16,
    ),
}

# One configuration per chain whose bs=1 floor the golden pins. The full + state
# floor uses the three slots required by the radix state strategy.
_FLOOR_CONFIGS = {
    "swa_p16": _CONFIGS["swa_p16"],
    "mamba_p16": _mamba(page_size=16, state_slots=3),
    "tri_p16": _CONFIGS["tri_p16"],
}


# -- fused draft placements ------------------------------------------------------
#
# Every fused-draft placement the unified pool produces, through the placement
# production runs (`place_fused_draft`) over a target's declarations, then the
# production binders per draft runner. The summary is read off the built views,
# so it pins bytes, not the classes that lay them out.

_BF16, _FP16, _FP8, _U8 = (
    torch.bfloat16,
    torch.float16,
    torch.float8_e4m3fn,
    torch.uint8,
)
_F32 = torch.float32


def _mha(heads=1, dim=8, v=None, dtype=_BF16):
    return MHAGeometry(
        head_num=heads,
        head_dim=dim,
        v_head_dim=dim if v is None else v,
        kv_cache_dtype=dtype,
    )


def _mla(dtype=_BF16, rank=16, rope=8):
    return MLAGeometry(kv_lora_rank=rank, qk_rope_head_dim=rope, kv_cache_dtype=dtype)


def _state(conv=((3, 8),), conv_dtype=_BF16, temporal=(1, 4, 8), temporal_dtype=_F32):
    return StateGeometry(
        conv_state_shapes=conv,
        conv_dtype=conv_dtype,
        temporal_state_shape=temporal,
        temporal_dtype=temporal_dtype,
    )


def _state_params(layer_ids):
    return SimpleNamespace(layers=list(layer_ids))


class _Target(msgspec.Struct, frozen=True, kw_only=True):
    """A target model's declarations and the counts its pool is sized by."""

    full: Tuple[int, ...]
    full_geometry: object
    window: Tuple[int, ...] = ()
    window_geometry: object = None
    window_len: Optional[int] = None
    state: Tuple[int, ...] = ()
    state_geometry: object = None
    full_parts: Tuple[object, ...] = ()
    # Further window groups, one per length, each in a window sub-pool of
    # its own beside the one above.
    more_windows: Tuple[WindowLayers, ...] = ()
    page_size: int = 16
    # A speculative target's draft tokens per verify: its state's verify scratch.
    speculative_num_draft_tokens: Optional[int] = None
    # The sub-pools the plan lays out layer by layer.
    layer_major: Tuple[str, ...] = ()
    # Rows of an arithmetic shape no writer fills: the pool is built for its
    # placement and carriage alone, its writers unchecked (`check_writers`).
    layout_only: bool = False

    def windows(self) -> Tuple[int, ...]:
        """Every window length the target's layers attend through."""
        lengths = {w.window for w in self.more_windows}
        if self.window:
            lengths.add(self.window_len)
        return tuple(sorted(lengths))

    def decls(self):
        return kv_layer_decls(
            full_layer_ids=self.full,
            full_geometry=self.full_geometry,
            window_layer_ids=self.window,
            window_geometry=self.window_geometry,
            window=self.window_len,
            windows=self.more_windows,
            state_layer_ids=self.state,
            state_geometry=self.state_geometry,
            checkpoint_interval=64 if self.state else None,
            full_layer_parts=self.full_parts,
        )


_SWA = _Target(
    full=(0, 1),
    full_geometry=_mha(2, 8),
    window=(2, 3),
    window_geometry=_mha(1, 8),
    window_len=32,
)
_SWA_FP8 = msgspec.structs.replace(
    _SWA, full_geometry=_mha(2, 8, dtype=_FP8), window_geometry=_mha(2, 8, dtype=_FP8)
)
# An MLA trunk with KDA layers: three conv streams (q, k, v) per state layer.
_MLA_KDA = _Target(
    full=(1, 3),
    full_geometry=_mla(),
    state=(0, 2),
    state_geometry=_state(conv=((3, 16), (3, 16), (3, 16)), temporal=(2, 8, 8)),
)
# One 48 B latent row per token: the host block ends off the 32 B grid.
_MLA_ONE = _Target(full=(1,), full_geometry=_mla(), state=(0,), state_geometry=_state())
# A GDN trunk whose state also keeps a short-conv part.
_GDN_STATE = _state(conv=((3, 24),), temporal=(2, 8, 8))
_GDN_SHORT_CONV = dict(short_conv_layer_ids=(0, 2), short_conv_state_shape=(2, 16))
_GDN = _Target(
    full=(3,),
    full_geometry=_mha(2, 16),
    state=(0, 1, 2),
    state_geometry=with_state_ple(_GDN_STATE, **_GDN_SHORT_CONV),
)
_TRI = _Target(
    full=(0,),
    full_geometry=_mha(1, 8),
    window=(1,),
    window_geometry=_mha(1, 8),
    window_len=32,
    state=(2,),
    state_geometry=_state(),
)
# A sparse-attention trunk: layer-major FP8 latent rows with block scales and
# the indexer keys beside them, in one composite unit, beside KDA state. Its
# 160 B rows of 128 latent and 8 RoPE values are arithmetic, no writer's: a
# packing oracle, built `layout_only`.
_DSA = _Target(
    full=(1, 3),
    full_geometry=MLAGeometry(
        kv_lora_rank=128,
        qk_rope_head_dim=8,
        kv_cache_dtype=_FP8,
        row_format=MLARowFormat(name=FP8_DS_MLA, row_bytes=160, scale_ue8m0=True),
    ),
    full_parts=(
        FullLayerParts(layer_ids=(1, 3), geometry=IndexKeyGeometry(index_head_dim=128)),
    ),
    state=(0, 2),
    state_geometry=_state(conv=((3, 16), (3, 16), (3, 16)), temporal=(2, 8, 8)),
    layer_major=("full",),
    layout_only=True,
)
# DSA's FP4 index keys: 64 B of key pairs and 4 exponent bytes a token.
_DSA_FP4 = msgspec.structs.replace(
    _DSA,
    full_parts=(
        FullLayerParts(
            layer_ids=(1, 3),
            geometry=IndexKeyGeometry(index_head_dim=128, use_fp4=True),
        ),
    ),
)
# Index keys on one of the two latent layers, as a layer that skips top-k has.
_DSA_PARTIAL = msgspec.structs.replace(
    _DSA,
    full_parts=(
        FullLayerParts(layer_ids=(3,), geometry=IndexKeyGeometry(index_head_dim=128)),
    ),
)
# Two full layers of equal 64 B K and V rows.
_TWO_FULL = _Target(full=(0, 1), full_geometry=_mha(2, 16))
# Several window sub-pools: window 32 and window 128 layers beside full ones.
_TWO_WINDOWS = msgspec.structs.replace(
    _SWA,
    full=(0,),
    window=(1,),
    more_windows=(WindowLayers(layer_ids=(2, 3), geometry=_mha(2, 8), window=128),),
)
# Full and sliding-window layers beside short-conv state: six conv streams
# (full K/V, window K/V, attention and MLP outputs) and no temporal state.
# Three state layers of 6 x 104 B conv rows end the host block off the 32 B
# grid, where an empty temporal part must add no alignment of its own.
_SCONV = _Target(
    full=(0, 2),
    full_geometry=_mha(2, 16),
    window=(1,),
    window_geometry=_mha(1, 16),
    window_len=127,
    state=(0, 1, 2),
    state_geometry=_state(
        conv=((3, 32), (3, 32), (3, 16), (3, 16), (3, 4), (3, 4)),
        temporal=(0, 0, 0),
    ),
)


def _mxfp8(heads):
    return MHAGeometry(
        head_num=heads,
        head_dim=128,
        v_head_dim=128,
        kv_cache_dtype=_FP8,
        is_mxfp8=True,
    )


# MXFP8 K/V rows with their block scales, in the owner and the window sub-pool.
_MXFP8 = _Target(
    full=(0, 1),
    full_geometry=_mxfp8(1),
    window=(2, 3),
    window_geometry=_mxfp8(2),
    window_len=32,
)


def _gdn_rings(*, draft_tokens: Optional[int] = None, **replay) -> _Target:
    """The GDN trunk with ReplaySSM rings, declared as the configurator does:
    the rings (a decode ring in the slot, a speculative one in the request
    sub-pool), then the short-conv part. Unified memory keeps verify scratch
    per request and refuses per-layer-embedding side states that keep theirs
    per batch position, so a speculative trunk declares no short-conv part."""
    state = with_state_replay(
        _GDN_STATE,
        StateReplay(is_kda=False, cache_len=16, key_heads=1, **replay),
        layer_ids=_GDN.state,
        speculative_num_draft_tokens=draft_tokens,
    )
    if draft_tokens is None:
        state = with_state_ple(state, **_GDN_SHORT_CONV)
    return msgspec.structs.replace(
        _GDN,
        state_geometry=state,
        speculative_num_draft_tokens=draft_tokens,
    )


_KDA_SPEC_RING = msgspec.structs.replace(
    _MLA_KDA,
    state_geometry=with_state_replay(
        _MLA_KDA.state_geometry,
        StateReplay(
            decode=False, speculative=True, is_kda=True, cache_len=16, key_heads=2
        ),
        layer_ids=_MLA_KDA.state,
        speculative_num_draft_tokens=4,
    ),
    speculative_num_draft_tokens=4,
)


class _Draft(msgspec.Struct, frozen=True, kw_only=True):
    """A draft checkpoint as the placement sees it, the runners serving it, the
    widths and dtype it runs at, and its runners' model layer ids."""

    num_layers: int
    full: Tuple[int, ...] = ()
    full_geometry: object = None
    window: Tuple[int, ...] = ()
    window_geometry: object = None
    window_len: Optional[int] = None
    state: Tuple[int, ...] = ()
    state_geometry: object = None
    num_depths: int = 1
    num_runners: int = 1
    dcp_size: int = 1
    kv_dtype: torch.dtype = _BF16

    def profile(self):
        kinds = {}
        if self.full:
            kinds[LAYER_FULL] = DraftLayerSet(
                layer_ids=self.full, geometry=self.full_geometry
            )
        if self.window:
            kinds[LAYER_WINDOW] = DraftLayerSet(
                layer_ids=self.window,
                geometry=self.window_geometry,
                window=self.window_len,
            )
        if self.state:
            kinds[LAYER_STATE] = DraftLayerSet(
                layer_ids=self.state, geometry=self.state_geometry
            )
        return DraftKVProfile(
            num_layers=self.num_layers, num_depths=self.num_depths, kinds=kinds
        )

    def runner_layers(self, runner: int) -> Tuple[int, ...]:
        """A runner's attention layer ids: every layer of a replicated head,
        its own depth of a per-depth head (when the depth has attention)."""
        if self.num_depths <= 1:
            return tuple(sorted(self.full + self.window))
        return tuple(i for i in (runner,) if i in self.full + self.window)


def _kv(heads, dim, v=None):
    return DraftKVGeometry(
        head_num=heads, head_dim=dim, v_head_dim=dim if v is None else v
    )


_LATENT = DraftMLAGeometry(kv_lora_rank=16, qk_rope_head_dim=8)
_DRAFT_STATE = StateGeometry(
    conv_state_shapes=((3, 16), (3, 16), (3, 16)),
    conv_dtype=_BF16,
    temporal_state_shape=(2, 8, 8),
    temporal_dtype=_F32,
)

# name -> (target, draft or None)
_FUSED = {
    # No draft: the targets the shared layout engine will lay out.
    "plain_swa": (_SWA, None),
    "plain_mla_kda": (_MLA_KDA, None),
    "plain_gdn": (_GDN, None),
    "plain_dsa": (_DSA, None),
    "plain_mxfp8": (_MXFP8, None),
    # FP8 latent rows, which the MLA view stores as bytes.
    "plain_mla_fp8": (
        msgspec.structs.replace(_MLA_KDA, full_geometry=_mla(_FP8, rank=24)),
        None,
    ),
    "plain_dsa_fp4": (_DSA_FP4, None),
    "dsa_partial_index": (_DSA_PARTIAL, None),
    "gdn_decode_ring": (_gdn_rings(decode=True, speculative=False), None),
    "gdn_spec_ring": (
        _gdn_rings(decode=False, speculative=True, draft_tokens=4),
        None,
    ),
    "kda_spec_ring": (_KDA_SPEC_RING, None),
    # MHA drafts: an asymmetric V, then rows whose 3 x 8 x 2 = 48 B K row and
    # 3 x 4 x 2 = 24 B V row pad to the 16 B row grid.
    "mha_asym_v_in_mha": (
        _SWA,
        _Draft(num_layers=1, full=(0,), full_geometry=_kv(2, 16, 8)),
    ),
    "mha_padded_in_mha": (
        _SWA,
        _Draft(num_layers=2, full=(0, 1), full_geometry=_kv(3, 8, 4)),
    ),
    "mha_in_mla": (_MLA_KDA, _Draft(num_layers=1, full=(0,), full_geometry=_kv(2, 8))),
    "mla_in_mla": (_MLA_KDA, _Draft(num_layers=1, full=(0,), full_geometry=_LATENT)),
    "mha_after_odd_host": (
        _MLA_ONE,
        _Draft(num_layers=1, full=(0,), full_geometry=_kv(1, 8)),
    ),
    "replicas2_odd_host": (
        _MLA_ONE,
        _Draft(num_layers=1, full=(0,), full_geometry=_kv(1, 8), dcp_size=2),
    ),
    "mla_in_mha": (_SWA, _Draft(num_layers=1, full=(0,), full_geometry=_LATENT)),
    "mha_in_gdn": (_GDN, _Draft(num_layers=1, full=(0,), full_geometry=_kv(2, 16))),
    # Per-depth heads with recurrent state, in a KDA trunk's state entries.
    "state_per_depth": (
        _MLA_KDA,
        _Draft(
            num_layers=1,
            full=(0, 1),
            full_geometry=_kv(1, 8),
            state=(0, 1),
            state_geometry=_DRAFT_STATE,
            num_depths=2,
            num_runners=2,
        ),
    ),
    "state_mixed_dtypes": (
        _GDN,
        _Draft(
            num_layers=1,
            full=(0, 1),
            full_geometry=_kv(2, 16),
            state=(0, 1),
            state_geometry=StateGeometry(
                conv_state_shapes=((3, 24), (2, 8)),
                conv_dtype=_FP16,
                temporal_state_shape=(2, 8, 8),
                temporal_dtype=_F32,
            ),
            num_depths=2,
            num_runners=2,
        ),
    ),
    # Draft dtypes other than the host's.
    "fp8_draft_in_bf16": (
        _SWA,
        _Draft(num_layers=1, full=(0,), full_geometry=_kv(2, 8), kv_dtype=_FP8),
    ),
    "bf16_draft_in_fp8": (
        _SWA_FP8,
        _Draft(num_layers=1, full=(0,), full_geometry=_kv(2, 8)),
    ),
    "fp8_latent_in_bf16": (
        _MLA_KDA,
        _Draft(num_layers=1, full=(0,), full_geometry=_LATENT, kv_dtype=_FP8),
    ),
    # Rows replicated over every logical token of an owner DCP page.
    "replicas2_mha_host": (
        _GDN,
        _Draft(num_layers=1, full=(0,), full_geometry=_kv(2, 8), dcp_size=2),
    ),
    "replicas4_mha_host": (
        _GDN,
        _Draft(num_layers=1, full=(0,), full_geometry=_kv(2, 8), dcp_size=4),
    ),
    "replicas2_mla_host": (
        _MLA_KDA,
        _Draft(num_layers=1, full=(0,), full_geometry=_LATENT, dcp_size=2),
    ),
    "replicas4_mla_host": (
        _MLA_KDA,
        _Draft(num_layers=1, full=(0,), full_geometry=_kv(2, 8), dcp_size=4),
    ),
    # Two host layers of equal K and V widths: the balance's ties go by family
    # before layer, which moves rows but no size.
    "replicas2_two_mha_layers": (
        _TWO_FULL,
        _Draft(num_layers=1, full=(0,), full_geometry=_kv(2, 8), dcp_size=2),
    ),
    # A draft's rows after MXFP8 K and V rows and their scale rows.
    "mxfp8_draft": (_MXFP8, _Draft(num_layers=1, full=(0,), full_geometry=_kv(1, 8))),
    # Lanes across runners: a replicated head on three runners, a per-depth
    # head on two, and a per-depth head mixing full and window depths.
    "replicated_three_runners": (
        _GDN,
        _Draft(num_layers=2, full=(0, 1), full_geometry=_kv(1, 8), num_runners=3),
    ),
    "per_depth_two_runners": (
        _MLA_KDA,
        _Draft(
            num_layers=1,
            full=(0, 1),
            full_geometry=_LATENT,
            num_depths=2,
            num_runners=2,
        ),
    ),
    "per_depth_full_and_window": (
        _SWA,
        _Draft(
            num_layers=1,
            full=(0, 2),
            full_geometry=_kv(2, 8),
            window=(1,),
            window_geometry=_kv(1, 8),
            window_len=32,
            num_depths=3,
            num_runners=3,
        ),
    ),
    # Window layers: one sharing the target's window, ones in bands of their own.
    "matched_window": (
        _SWA,
        _Draft(
            num_layers=2,
            full=(0,),
            full_geometry=_kv(2, 8),
            window=(1,),
            window_geometry=_kv(1, 8),
            window_len=32,
        ),
    ),
    "unmatched_window_mha": (
        _TRI,
        _Draft(
            num_layers=2,
            full=(0,),
            full_geometry=_kv(1, 8),
            window=(1,),
            window_geometry=_kv(2, 8),
            window_len=64,
        ),
    ),
    "unmatched_window_mla": (
        _MLA_KDA,
        _Draft(
            num_layers=2,
            full=(0,),
            full_geometry=_LATENT,
            window=(1,),
            window_geometry=_LATENT,
            window_len=128,
        ),
    ),
    # Several target window sub-pools: a draft window equal to the longer one
    # shares that sub-pool; one equal to neither gets a band of its own.
    "two_windows_draft_in_longer": (
        _TWO_WINDOWS,
        _Draft(
            num_layers=2,
            full=(0,),
            full_geometry=_kv(2, 8),
            window=(1,),
            window_geometry=_kv(1, 8),
            window_len=128,
        ),
    ),
    "two_windows_draft_unmatched": (
        _TWO_WINDOWS,
        _Draft(
            num_layers=2,
            full=(0,),
            full_geometry=_kv(2, 8),
            window=(1,),
            window_geometry=_kv(1, 8),
            window_len=64,
        ),
    ),
    # A draft whose every layer attends through the target's window: it
    # rides in the window sub-pool alone, the full sub-pool carries nothing.
    "all_window_draft": (
        _SWA,
        _Draft(
            num_layers=3,
            window=(0, 1, 2),
            window_geometry=_kv(1, 8),
            window_len=32,
        ),
    ),
    "all_window_draft_in_shorter": (
        _TWO_WINDOWS,
        _Draft(
            num_layers=2,
            window=(0, 1),
            window_geometry=_kv(1, 8),
            window_len=32,
        ),
    ),
    # Full and window draft layers over a short-conv state trunk.
    "full_and_window_over_sconv": (
        _SCONV,
        _Draft(
            num_layers=2,
            full=(0,),
            full_geometry=_kv(2, 16),
            window=(1,),
            window_geometry=_kv(1, 16),
            window_len=127,
        ),
    ),
}


def _place(target: _Target, draft: _Draft) -> FusedDraftPlacement:
    decls = target.decls()
    decision = place_fused_draft(
        profile=draft.profile(),
        num_runners=draft.num_runners,
        ctx=PlacementContext(
            target_lifetimes=target_lifetimes(decls), dcp_size=draft.dcp_size
        ),
        store_dtype=_U8 if draft.kv_dtype == _FP8 else draft.kv_dtype,
        kv_dtype=draft.kv_dtype,
    )
    assert decision.placement is not None, decision.declined
    return decision.placement


def build_fused_case(name: str, *, source=None):
    """The built target pool of a case, its placement (whose draft checkpoint
    has version ``source``) and its runners' bindings."""
    target, draft = _FUSED[name]
    placement = None
    if draft is not None:
        placement = msgspec.structs.replace(_place(target, draft), source=source)
    bundle = build_declared_bundle(
        target.decls(),
        page_size=target.page_size,
        full_tokens=8 * target.page_size,
        window_tokens=8 * target.page_size if target.windows() else None,
        state_slots=4 if target.state else 0,
        state_cache_params=_state_params(target.state) if target.state else None,
        fused_draft=placement,
        speculative_num_draft_tokens=target.speculative_num_draft_tokens,
        layer_major=frozenset(target.layer_major),
        layout_only=target.layout_only,
    )
    bindings = []
    if draft is not None:
        for runner in range(draft.num_runners):
            bindings.append(
                bind_test_draft(
                    bundle,
                    placement,
                    runner,
                    kv_layer_ids=draft.runner_layers(runner),
                    window_layer_ids=draft.window,
                    state_layer_ids=draft.state,
                    num_depths=draft.num_depths,
                )
            )
    return bundle, placement, bindings


def fused_case_summary(name: str) -> dict:
    bundle, placement, bindings = build_fused_case(name)
    return fused_draft_layout_summary(bundle, placement, bindings)


# The storages whose L3 namespace tag is pinned, with their draft checkpoint's
# version: a target without a draft, one with layer-major pages (DSA), a dense,
# an MLA and a state draft, and one draft at two commits.
_TAGGED = (
    ("plain_swa", None),
    ("plain_dsa", None),
    ("mha_asym_v_in_mha", "a" * 40),
    ("mha_asym_v_in_mha", "b" * 40),
    ("mla_in_mla", "a" * 40),
    ("state_per_depth", "a" * 40),
)


def storage_format_tags() -> list:
    """[case, draft version, the storage's format tag] per `_TAGGED` entry."""
    tags = []
    for name, source in _TAGGED:
        bundle, _, _ = build_fused_case(name, source=source)
        tags.append([name, source, bundle.storage.storage_format_tag()])
    return tags


def _slot_views(spec, arena, rows: TypeRows) -> List[torch.Tensor]:
    """Per layer, in ``rows``' order, the tensor a slot's own entry layout
    (`TensorEntryLayout`) gives ``rows``; a draft runner's rows are its lanes
    of the draft's state block."""
    draft = rows.owner != "target"
    views = spec.part_views(arena)
    if draft:
        conv, temporal = spec.draft_views(arena)
        views = {f"conv.{i}": v for i, v in enumerate(conv)}
        views["temporal"] = temporal
    view = views[rows.family]
    live = list(view) if view.dim() == len(rows.row_shape) + 2 else [view]
    return [live[lane] for lane in rows.layer_ids] if draft else live


def _routed_layer_ids(router, sub_pool: str, rows: TypeRows):
    """The model layers the target's router sends to ``rows``' view, in that
    view's order; None for rows it routes none to (state, request, draft)."""
    if rows.owner != "target":
        return None
    if rows.part == KV_PART:
        indices = {
            layer_id: router.route(layer_id).index
            for layer_id in router.layer_ids()
            if router.route(layer_id).sub_pool == sub_pool
        }
    else:
        indices = router.part_indices(rows.part)
    return tuple(sorted(indices, key=indices.get)) or None


def _tensor_facts(tensor) -> tuple:
    first = tensor.data_ptr() if tensor.numel() else None
    return first, tuple(tensor.shape), tuple(tensor.stride()), tensor.dtype


_GOLDEN_PATH = Path(__file__).with_name("unified_layout_golden.json")


class TestUnifiedLayoutGolden(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.golden = json.loads(_GOLDEN_PATH.read_text())

    def setUp(self):
        setup_allocator_context()

    def test_layout_of_every_chain_matches_the_wire_format(self):
        layouts = self.golden["layouts"]
        self.assertEqual(set(layouts), set(_CONFIGS))
        for name, geometry in _CONFIGS.items():
            with self.subTest(config=name):
                summary = unified_layout_summary(build_unified_bundle(geometry))
                self.assertEqual(json.loads(json.dumps(summary)), layouts[name])

    def test_retention_floor_and_minimum_usable_budget(self):
        """Retention must fit, and the boot targets must leave a usable FULL page.
        A retention floor alone can leave zero FULL pages after reserving STATE.
        """
        self.assertEqual(set(self.golden["bs1_floors"]), set(_FLOOR_CONFIGS))
        for name, floor in self.golden["bs1_floors"].items():
            geometry = _FLOOR_CONFIGS[name]
            budget = floor["budget_at_floor"]
            with self.subTest(config=name):
                with self.assertRaises(RuntimeError) as ctx:
                    build_unified_bundle(
                        msgspec.structs.replace(geometry, byte_budget=budget - 1)
                    )
                for term, nbytes in floor["terms"]:
                    self.assertRegex(str(ctx.exception), re.escape(f"{term}={nbytes}"))
                minimum = floor["minimum_usable_budget"]
                if minimum > budget:
                    with self.assertRaisesRegex(
                        RuntimeError, "cannot serve one request"
                    ):
                        build_unified_bundle(
                            msgspec.structs.replace(geometry, byte_budget=minimum - 1)
                        )
                build_unified_bundle(
                    msgspec.structs.replace(geometry, byte_budget=minimum)
                )

    def test_every_fused_draft_layout_matches(self):
        """Every byte a target and its fused draft runners address: bands,
        chain, sink, placement, routed views, state blocks and id spaces."""
        layouts = self.golden["fused_draft_layouts"]
        self.assertEqual(set(layouts), set(_FUSED))
        for name in _FUSED:
            with self.subTest(case=name):
                summary = fused_case_summary(name)
                self.assertEqual(json.loads(json.dumps(summary)), layouts[name])

    def test_storage_format_tags_match(self):
        """The L3 namespace each storage files its pages under: the unit
        layouts and, with a fused draft, the draft checkpoint's version, so
        another commit files elsewhere; a target with neither a draft nor pages
        that require a layout identity keeps its host pools' own tags."""
        self.assertEqual(
            json.loads(json.dumps(storage_format_tags())),
            self.golden["storage_format_tags"],
        )

    def test_unit_layouts_bind_routed_layers_and_address_the_slots(self):
        """Every case's unit layouts against what reads their bytes. The
        target's rows serve the layers its router sends to their view, in that
        view's order, and a latent's value prefix is the width those layers'
        values read; token views read their rows through these layouts, so
        the pinned view facts above say where those rows lie. A slot's row
        types, read through `rows_view` by the layer (or draft lane) each
        serves, are the tensors the slot's own entry layout gives: first byte,
        shape, strides and dtype."""
        cases = [(n, lambda g=g: build_unified_bundle(g)) for n, g in _CONFIGS.items()]
        cases += [(n, lambda n=n: build_fused_case(n)[0]) for n in _FUSED]
        for name, build in cases:
            with self.subTest(case=name):
                bundle = build()
                arena, raw = bundle.arena, bundle.arena.raw
                plan = bundle.storage.plan
                router = bundle.token_to_kv_pool.layer_router
                for sub_pool in plan.sub_pools:
                    layout = plan.unit_layout(sub_pool.name)
                    for rows in layout.types:
                        where = (
                            f"{sub_pool.name} {rows.owner} {rows.part}.{rows.family}"
                        )
                        routed = _routed_layer_ids(router, sub_pool.name, rows)
                        if routed is not None:
                            self.assertEqual(rows.layer_ids, routed, where)
                        if routed is not None and rows.value_width is not None:
                            for layer in rows.layer_ids:
                                value = router.layer(layer).value_rows()
                                self.assertEqual(
                                    value.shape[-1], rows.value_width, where
                                )
                        if layout.strategy != SLOTS:
                            continue
                        live = _slot_views(sub_pool.spec, arena, rows)
                        self.assertEqual(len(live), len(rows.layer_offsets), where)
                        for layer, view in zip(rows.layer_ids or (None,), live):
                            expected = paged_view(view, 1)
                            got = rows_view(
                                raw=raw,
                                layout=layout,
                                rows=rows,
                                layer=layer,
                                pages=expected.shape[0],
                            )
                            self.assertEqual(
                                _tensor_facts(got),
                                _tensor_facts(expected),
                                f"{where} layer {layer}",
                            )

    def test_strategies_place_every_pinned_case(self):
        """Every token sub-pool of every case pinned in both sections, its parts
        as the planner normalizes them placed by the strategy its pinned layout
        names, is that pinned layout, field for field and in order, so it keeps
        its identity; a draft replicated over DCP ranks takes the replicated
        strategy, and only it. Every sub-pool's normalized parts name each part
        and writer its pinned layout holds. The oracle is the JSON, not the
        code that placed the cases."""
        cases = [
            ("layouts", n, lambda g=g: build_unified_bundle(g))
            for n, g in _CONFIGS.items()
        ]
        cases += [
            ("fused_draft_layouts", n, lambda n=n: build_fused_case(n)[0])
            for n in _FUSED
        ]
        self.assertEqual(
            sorted((section, name) for section, name, _ in cases),
            sorted(
                (section, name)
                for section in ("layouts", "fused_draft_layouts")
                for name in self.golden[section]
            ),
        )
        for section, name, build in cases:
            with self.subTest(case=name):
                plan = build().storage.plan
                pinned = self.golden[section][name]["unit_layouts"]
                self.assertEqual(sorted(pinned), sorted(s.name for s in plan.sub_pools))
                for sub_pool, layout in pinned.items():
                    parts = plan.sub_pool(sub_pool).parts
                    self.assertEqual(
                        {
                            (t["part"], t.get("owner", "target"))
                            for t in layout["types"]
                        },
                        {(part.name, part.owner) for part in parts},
                        sub_pool,
                    )
                    if layout["strategy"] == SLOTS:
                        continue
                    self.assertEqual(
                        layout["strategy"] == REPLICATED,
                        any(part.token_replicas > 1 for part in parts),
                        sub_pool,
                    )
                    placed = place(
                        parts,
                        page_size=layout["page_size"],
                        strategy=layout["strategy"],
                    )
                    self.assertEqual(
                        msgspec.json.decode(
                            msgspec.json.encode(placed, enc_hook=encode_dtype)
                        ),
                        layout,
                        sub_pool,
                    )

    def test_rows_view_follows_the_unit_formula_and_refuses_misfits(self):
        """Contract A's layer-major page (P = 4): K rows of 16 B from byte 0, V
        rows of 32 B from 64, label rows of 32 B from 192, 320 B a page, all of
        layer 7. Row ``r`` of unit ``u`` starts at ``u * 320 + offset + r *
        row_stride``. Rows of a layer they do not serve, read as a wider
        dtype, from a misaligned offset, past their unit or past the arena are
        refused."""

        def rows(family, offset, row_bytes, dtype=torch.uint8):
            return TypeRows(
                part="kv",
                family=family,
                layer_ids=(7,),
                layer_offsets=(offset,),
                row_stride=row_bytes,
                rows_per_page=4,
                row_shape=(row_bytes // dtype.itemsize,),
                dtype=dtype,
            )

        k, v = rows("k", 0, 16, torch.bfloat16), rows("v", 64, 32, torch.bfloat16)
        label = rows("label", 192, 32)
        layout = UnitLayout(
            strategy=LAYER_MAJOR, page_size=4, page_bytes=320, types=(k, v, label)
        )
        raw = torch.zeros(3 * 320, dtype=torch.uint8)
        for t in layout.types:
            view = rows_view(raw=raw, layout=layout, rows=t, layer=7, pages=3)
            self.assertEqual(view.shape, (3, 4, *t.row_shape), t.family)
            starts = [
                [view[u, r].data_ptr() - raw.data_ptr() for r in range(4)]
                for u in range(3)
            ]
            expected = [
                [u * 320 + t.layer_offsets[0] + r * t.row_stride for r in range(4)]
                for u in range(3)
            ]
            self.assertEqual(starts, expected, t.family)
        refused = {
            "another layer": (v, 6, None, 3),
            "wider dtype": (v, 7, torch.float32, 3),
            "misaligned": (rows("v", 65, 32, torch.bfloat16), 7, None, 3),
            "past the unit": (rows("label", 300, 32), 7, None, 3),
            "past the arena": (label, 7, None, 4),
        }
        for why, (t, layer, dtype, pages) in refused.items():
            with self.subTest(why), self.assertRaises(ValueError):
                rows_view(
                    raw=raw,
                    layout=layout,
                    rows=t,
                    layer=layer,
                    pages=pages,
                    dtype=dtype,
                )

    def test_a_unit_layout_refuses_rows_a_reader_could_not_take(self):
        """`UnitLayout.validate`, which every plan runs on each of its layouts:
        contract A's layer-major page passes, with label rows of 32 elements,
        of no dimensions (one element) or of a zero dimension (none); a page
        too short for its label rows, label rows of a negative dimension, V
        rows stepping back or off their element size, V rows starting inside
        an element and V rows starting inside the K region are refused, and
        so are K rows whose bytes are disjoint but whose layers a view could
        not tell apart by id, two records of one key, and a value prefix wider
        than its row."""

        def rows(family, offset, row_bytes, dtype=torch.uint8):
            return TypeRows(
                part="kv",
                family=family,
                layer_ids=(7,),
                layer_offsets=(offset,),
                row_stride=row_bytes,
                rows_per_page=4,
                row_shape=(row_bytes // dtype.itemsize,),
                dtype=dtype,
            )

        def page(*, v_offset=64, v_stride=32, page_bytes=320, label_shape=(32,)):
            v = rows("v", v_offset, 32, torch.bfloat16)
            label = rows("label", 192, 32)
            return UnitLayout(
                strategy=LAYER_MAJOR,
                page_size=4,
                page_bytes=page_bytes,
                types=(
                    rows("k", 0, 16, torch.bfloat16),
                    msgspec.structs.replace(v, row_stride=v_stride),
                    msgspec.structs.replace(label, row_shape=label_shape),
                ),
            )

        for label_shape in ((32,), (), (4, 0)):
            page(label_shape=label_shape).validate()
        refused = {
            "past the unit": (page(page_bytes=300), "does not fit"),
            # The eight bytes of a row of (8,), which a view would take as its
            # tensor's shape.
            "a negative dimension": (
                page(label_shape=(-1, -8)),
                r"target kv\.label rows have shape \(-1, -8\)",
            ),
            # V rows at bytes 160, 128, 96 and 64: inside the page and apart
            # from the others, but a view cannot step back.
            "stepping back": (
                page(v_offset=160, v_stride=-32),
                "step -32 B from row to row",
            ),
            "stepping off an element": (page(v_stride=33), "step 33 B from row to row"),
            "starting inside an element": (page(v_offset=65), "kv.v.*at byte 65"),
            "overlapping": (page(v_offset=48), "overlap"),
        }
        # Two layers' K regions whose bytes are disjoint, bound ambiguously.
        k = rows("k", 0, 16, torch.bfloat16)
        for why, layer_ids, layer_offsets in (
            ("one layer twice", (7, 7), (0, 256)),
            ("an offset without an id", (7,), (0, 256)),
            ("an id without an offset", (7, 9), (0,)),
        ):
            bound = msgspec.structs.replace(
                k, layer_ids=layer_ids, layer_offsets=layer_offsets
            )
            refused[why] = (
                msgspec.structs.replace(page(), types=(bound,)),
                "each offset needs an id of its own",
            )
        # Two disjoint records of one key in a page of one token: a view finds
        # only the first.
        latent = rows("kv", 0, 16, torch.bfloat16)
        refused["one key twice"] = (
            msgspec.structs.replace(
                page(),
                page_size=1,
                page_bytes=32,
                types=(
                    msgspec.structs.replace(latent, layer_ids=(0,), rows_per_page=1),
                    msgspec.structs.replace(
                        latent, layer_ids=(1,), layer_offsets=(16,), rows_per_page=1
                    ),
                ),
            ),
            "two target kv.kv row types",
        )
        # A value prefix wider than the eight elements of its row.
        refused["a value prefix past its row"] = (
            msgspec.structs.replace(
                page(), types=(msgspec.structs.replace(latent, value_width=12),)
            ),
            "value prefix of 12 elements in rows of 8",
        )
        for why, (layout, reason) in refused.items():
            with self.subTest(why), self.assertRaisesRegex(ValueError, reason):
                layout.validate()

    def test_the_synthetic_dsa_trunk_builds_as_an_arithmetic_shape(self):
        """The DSA trunk's 160 B rows of 128 latent and 8 RoPE values are a
        packing oracle no writer fills: its 9,440 B page builds because the
        case says so (`_Target.layout_only`), and the same declarations built
        as serving builds them are refused before any `KVArena`."""
        from unittest.mock import patch

        from sglang.srt.mem_cache.kv import build

        setup_allocator_context()
        bundle, _, _ = build_fused_case("plain_dsa")
        self.assertEqual(bundle.storage.plan.unit_layout("full").page_bytes, 9440)
        setup_allocator_context()
        with patch.object(build, "KVArena") as arena:
            with self.assertRaisesRegex(
                ValueError, "a RoPE part of 0 or 64 values; got qk_rope_head_dim=8"
            ):
                build_declared_bundle(
                    _DSA.decls(),
                    page_size=_DSA.page_size,
                    full_tokens=8 * _DSA.page_size,
                    state_slots=4,
                    state_cache_params=_state_params(_DSA.state),
                    layer_major=frozenset(_DSA.layer_major),
                )
            arena.assert_not_called()

    def test_an_invalid_layout_stops_the_pool_build(self):
        """The pool's build (`build_unified_pools`) plans before it builds any
        view, and planning validates each sub-pool's unit layout however the
        plan came to describe it (`KVStoragePlan.unit_layout`). A layout a view
        could not read stops the build there: V rows landing on K rows; a
        layer's K rows split into a second record of one (owner, part,
        family), which a view's lookup would never reach; a latent's value
        prefix one element wider than its row; in pages of one token, where
        no second row shows the stride, K rows a byte off their two-byte
        elements apart; window K rows of shape (-1, -8), the bytes of (1, 8),
        which a view would take as its tensor's shape; a layer-major page's
        latent rows one short of its 16 tokens, each still inside the page and
        apart from the others; and a draft's rows repeated over four DCP
        replicas, claimed by a runner that does not declare them. Their
        declared writer holds them, 64 a unit beside the target's 16, which
        only its declaration (`token_replicas`) admits. A state of no elements
        builds: the short-conv trunk's temporal state, of shape (0, 0, 0)."""
        describe = KVStoragePlan.unit_layout

        def changed(layout, change):
            return msgspec.structs.replace(
                layout, types=tuple(t for rows in layout.types for t in change(rows))
            )

        def v_on_k(layout):
            k = [rows for rows in layout.types if rows.family == "k"]
            return changed(
                layout,
                lambda rows: (
                    msgspec.structs.replace(rows, layer_offsets=k[0].layer_offsets)
                    if rows.family == "v"
                    else rows,
                ),
            )

        def k_split(layout):
            return changed(
                layout,
                lambda rows: (
                    tuple(
                        msgspec.structs.replace(
                            rows, layer_ids=(layer,), layer_offsets=(offset,)
                        )
                        for layer, offset in zip(rows.layer_ids, rows.layer_offsets)
                    )
                    if rows.family == "k" and len(rows.layer_ids) > 1
                    else (rows,)
                ),
            )

        def wide_value(layout):
            return changed(
                layout,
                lambda rows: (
                    msgspec.structs.replace(rows, value_width=rows.row_shape[-1] + 1)
                    if rows.value_width is not None
                    else rows,
                ),
            )

        def odd_stride(layout):
            return changed(
                layout,
                lambda rows: (
                    msgspec.structs.replace(rows, row_stride=rows.row_stride + 1)
                    if rows.family == "k"
                    else rows,
                ),
            )

        def negative_dims(layout):
            return changed(
                layout,
                lambda rows: (
                    msgspec.structs.replace(
                        rows, row_shape=tuple(-n for n in rows.row_shape)
                    )
                    if rows.family == "k"
                    else rows,
                ),
            )

        def short_page(layout):
            first = layout.types[0]
            return changed(
                layout,
                lambda rows: (
                    msgspec.structs.replace(rows, rows_per_page=rows.rows_per_page - 1)
                    if rows is first and layout.strategy == LAYER_MAJOR
                    else rows,
                ),
            )

        def other_writer(layout):
            return changed(
                layout,
                lambda rows: (
                    msgspec.structs.replace(rows, owner="draft.1")
                    if rows.owner == "draft.0"
                    else rows,
                ),
            )

        def fused(case):
            return lambda: build_fused_case(case)

        def chain(config):
            return lambda: build_unified_bundle(_CONFIGS[config])

        for build, change, reason in (
            (fused("plain_swa"), v_on_k, "overlap"),
            (fused("plain_swa"), k_split, "two target kv.k row types"),
            (
                fused("plain_mla_kda"),
                wide_value,
                "value prefix of 25 elements in rows of 24",
            ),
            # 64 B token entries.
            (chain("swa_p1"), odd_stride, "step 65 B from row to row"),
            (
                fused("plain_swa"),
                negative_dims,
                r"target kv\.k rows have shape \(-1, -8\)",
            ),
            (
                fused("plain_dsa"),
                short_page,
                "target kv.kv rows are 15 a layer_major unit of page size 16; "
                "their readers take 16",
            ),
            (
                fused("replicas4_mla_host"),
                other_writer,
                "draft.1 kv.k rows are 64 a replicated unit of page size 16; "
                "their readers take 16",
            ),
        ):
            setup_allocator_context()
            with (
                self.subTest(change.__name__),
                patch.object(
                    KVStoragePlan,
                    "unit_layout",
                    lambda plan, name, change=change: change(describe(plan, name)),
                ),
                self.assertRaisesRegex(ValueError, reason),
            ):
                build()
        setup_allocator_context()
        plan = build_fused_case("full_and_window_over_sconv")[0].storage.plan
        self.assertIn(
            ((0, 0, 0), torch.float32),
            [(rows.row_shape, rows.dtype) for rows in plan.unit_layout("mamba").types],
        )
        setup_allocator_context()
        plan = build_fused_case("replicas4_mla_host")[0].storage.plan
        layout = plan.unit_layout("full")
        self.assertEqual(
            [(rows.owner, rows.rows_per_page) for rows in layout.types],
            [("target", 16), ("draft.0", 64), ("draft.0", 64)],
        )
        layout.validate(replicas=token_replicas(plan.sub_pool("full").parts))
        with self.assertRaisesRegex(ValueError, "draft.0 kv.k rows are 64"):
            layout.validate()

    def test_a_unit_layout_refuses_regions_off_their_readers_alignment(self):
        """`UnitLayout.validate` with the start alignments a plan's parts
        declare (`start_aligns`), as a plan checks each token layout: K rows
        whose region starts at byte 8, or in units of 312 B, fit their BF16
        elements but not the 16 B their readers need."""

        def page(*, k_offset=0, page_bytes=320):
            return UnitLayout(
                strategy=LAYER_MAJOR,
                page_size=4,
                page_bytes=page_bytes,
                types=(
                    TypeRows(
                        part="kv",
                        family="k",
                        layer_ids=(7,),
                        layer_offsets=(k_offset,),
                        row_stride=16,
                        rows_per_page=4,
                        row_shape=(8,),
                        dtype=torch.bfloat16,
                    ),
                ),
            )

        aligns = start_aligns(
            (
                PartDecl(
                    name="kv",
                    lifetime=FullLifetime(),
                    geometry=_mha(1, 8),
                    layer_ids=(7,),
                ),
            )
        )
        self.assertEqual(aligns[("target", "kv", "k")], 16)
        page().validate(start_align=aligns)
        for layout in (page(k_offset=8), page(page_bytes=312)):
            layout.validate()
            with self.assertRaisesRegex(ValueError, "cannot start a region"):
                layout.validate(start_align=aligns)

    def test_a_unit_layout_holds_the_rows_its_readers_take(self):
        """`UnitLayout.validate` counts each row type's rows a unit: a
        four-token layer-major page of 64 B holds four K rows of 16 B, so
        three, each inside the page and apart, are refused; a slot holds one,
        even where its layout names four tokens. A draft repeated over DCP
        replicas: `test_an_invalid_layout_stops_the_pool_build`."""
        k = TypeRows(
            part="kv",
            family="k",
            layer_ids=(7,),
            layer_offsets=(0,),
            row_stride=16,
            rows_per_page=4,
            row_shape=(8,),
            dtype=torch.bfloat16,
        )
        page = UnitLayout(strategy=LAYER_MAJOR, page_size=4, page_bytes=64, types=(k,))
        page.validate()
        UnitLayout(
            strategy=SLOTS,
            page_size=1,
            page_bytes=16,
            types=(msgspec.structs.replace(k, rows_per_page=1),),
        ).validate()
        for layout, reason in (
            (
                msgspec.structs.replace(
                    page, types=(msgspec.structs.replace(k, rows_per_page=3),)
                ),
                "rows are 3 a layer_major unit of page size 4; their readers take 4",
            ),
            (
                msgspec.structs.replace(page, strategy=SLOTS),
                "rows are 4 a slots unit of page size 4; their readers take 1",
            ),
        ):
            with self.subTest(reason), self.assertRaisesRegex(ValueError, reason):
                layout.validate()

    def test_packed_rows_read_as_one_run(self):
        """Contract A's token-major entry (P = 4, 96 B, K rows of 16 B at
        byte 0): a view reads the K rows of three units as one run of 12, row
        ``t`` at byte ``t * 96``. The layer-major page's K rows (16 B apart
        in a 320 B page) do not continue across units, so they are refused."""
        k = TypeRows(
            part="kv",
            family="k",
            layer_ids=(7,),
            layer_offsets=(0,),
            row_stride=96,
            rows_per_page=4,
            row_shape=(8,),
            dtype=torch.bfloat16,
        )
        token_major = UnitLayout(
            strategy=TOKEN_MAJOR, page_size=4, page_bytes=384, types=(k,)
        )
        raw = torch.zeros(3 * 384, dtype=torch.uint8)
        run = flat_rows(raw=raw, layout=token_major, rows=k, layer=7, pages=3)
        self.assertEqual(run.shape, (12, 8))
        self.assertEqual(
            [run[t].data_ptr() - raw.data_ptr() for t in range(12)],
            [t * 96 for t in range(12)],
        )
        layer_major = msgspec.structs.replace(
            token_major,
            strategy=LAYER_MAJOR,
            page_bytes=320,
            types=(msgspec.structs.replace(k, row_stride=16),),
        )
        with self.assertRaises(ValueError):
            flat_rows(
                raw=raw,
                layout=layer_major,
                rows=layer_major.types[0],
                layer=7,
                pages=3,
            )

    def test_copies_follow_the_strategy_not_the_packing(self):
        """Packing says only whether a family's rows flatten across units. A
        page holding one layer of layer-major rows (64 x 656 B) packs like
        token entries, yet its pages are copied whole, host copies take whole
        envelopes and a peer must state its identity; MXFP8 entries pack and
        are copied by token, yet their host copies carry whole envelopes,
        scale rows included."""
        plan = plan_kv_storage(
            kv_layer_decls(
                full_layer_ids=(0,),
                full_geometry=MLAGeometry(
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    kv_cache_dtype=_FP8,
                    row_format=MLARowFormat(name=FP8_DS_MLA, row_bytes=656),
                ),
            ),
            page_size=64,
            layer_major={"full"},
        )
        layout = plan.unit_layout("full")
        (rows,) = layout.types
        self.assertEqual((layout.strategy, layout.page_bytes), (LAYER_MAJOR, 41984))
        self.assertTrue(layout.packed(rows))
        self.assertTrue(layout.whole_pages)
        self.assertTrue(plan_bands(plan)[0].copies_whole_units)
        self.assertFalse(host_projects(layout))
        self.assertTrue(plan.uses_new_features())

        bundle, _, _ = build_fused_case("plain_mxfp8")
        plan = bundle.storage.plan
        for sub_pool in plan.sub_pools:
            layout = plan.unit_layout(sub_pool.name)
            self.assertEqual(layout.strategy, TOKEN_MAJOR)
            self.assertIn("k_scale", [rows.family for rows in layout.types])
            self.assertTrue(all(layout.packed(rows) for rows in layout.types))
            self.assertFalse(layout.whole_pages)
            self.assertIsInstance(
                bundle.storage.host_layout(sub_pool.name), PageEnvelopeHostLayout
            )

    def test_identity_binds_rows_to_what_reads_them(self):
        """Two plans that lay out the same bytes for other readers get other
        identities: equal-width layers swapped between the full and window
        bands, one draft's lanes read by one runner rather than two, or MLA
        latents of one width whose value prefix ends elsewhere ((512, 64)
        against (448, 128)). Two copies of one model, the arena's capacity and
        a band's grow direction leave it as it was."""
        kv = MHAGeometry(
            head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.bfloat16
        )

        def decls(full, window):
            return kv_layer_decls(
                full_layer_ids=full,
                full_geometry=kv,
                windows=[WindowLayers(layer_ids=window, geometry=kv, window=32)],
            )

        def spans(plan):
            """Each sub-pool's rows in its unit, with nothing said of who reads
            them: where each starts, its bytes and their dtype."""
            return [
                (
                    s.name,
                    sorted(
                        (
                            offset + r * rows.row_stride,
                            math.prod(rows.row_shape) * rows.dtype.itemsize,
                            str(rows.dtype),
                        )
                        for rows in s.layout.types
                        for offset in rows.layer_offsets
                        for r in range(rows.rows_per_page)
                    ),
                )
                for s in plan.sub_pools
            ]

        def mla(rank, rope):
            geometry = MLAGeometry(
                kv_lora_rank=rank, qk_rope_head_dim=rope, kv_cache_dtype=torch.bfloat16
            )
            return plan_kv_storage(
                kv_layer_decls(full_layer_ids=(0,), full_geometry=geometry),
                page_size=16,
            )

        plan = plan_kv_storage(decls((0,), (1,)), page_size=16)
        swapped = plan_kv_storage(decls((1,), (0,)), page_size=16)
        self.assertEqual(spans(swapped), spans(plan))
        self.assertNotEqual(swapped.layout_identity(), plan.layout_identity())

        region = MHAGeometry(
            head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.bfloat16
        )
        one, two = (
            plan_kv_storage(
                decls((0,), (1,)),
                page_size=16,
                fused_draft=FusedDraftPlacement.from_counts(
                    counts={"full": counts}, geometries={"full": region}
                ),
            )
            for counts in ([2], [1, 1])
        )
        self.assertEqual(spans(two), spans(one))
        self.assertNotEqual(two.layout_identity(), one.layout_identity())

        latent, other_split = mla(512, 64), mla(448, 128)
        self.assertEqual(spans(other_split), spans(latent))
        self.assertNotEqual(other_split.layout_identity(), latent.layout_identity())
        self.assertEqual(mla(512, 64).layout_identity(), latent.layout_identity())

        floated = msgspec.structs.replace(
            plan,
            sub_pools=tuple(
                msgspec.structs.replace(s, grow_direction="float")
                for s in plan.sub_pools
            ),
        )
        self.assertEqual(floated.layout_identity(), plan.layout_identity())
        for tokens in (64, 256):
            bundle = build_declared_bundle(
                decls((0,), (1,)),
                page_size=16,
                full_tokens=tokens,
                window_tokens=tokens,
            )
            self.assertEqual(
                bundle.storage.plan.layout_identity(), plan.layout_identity()
            )

    def test_identity_encodes_field_values_without_defaults(self):
        """A plan's identity hashes its unit layouts' field names and values,
        defaults omitted: a field added with a default leaves it as it was,
        and a value set in that field moves it. A value JSON lacks that is no
        dtype is refused rather than encoded by its repr."""

        class LaterRows(TypeRows, frozen=True, kw_only=True, omit_defaults=True):
            later: Optional[int] = None

        class LaterLayout(UnitLayout, frozen=True, kw_only=True, omit_defaults=True):
            later: Optional[int] = None

        plan = build_unified_bundle(_CONFIGS["swa_p16_draft_full"]).storage.plan
        layouts = [
            (s.name, plan.unit_layout(s.name))
            for s in reversed(plan.cached_sub_pools())
        ]

        def later(**value):
            return [
                (
                    name,
                    LaterLayout(
                        **{
                            **msgspec.structs.asdict(layout),
                            "types": tuple(
                                LaterRows(**msgspec.structs.asdict(rows))
                                for rows in layout.types
                            ),
                        },
                        **value,
                    ),
                )
                for name, layout in layouts
            ]

        self.assertEqual(identity(layouts), plan.layout_identity())
        self.assertEqual(identity(later()), plan.layout_identity())
        self.assertNotEqual(identity(later(later=1)), plan.layout_identity())
        with self.assertRaises(TypeError):
            identity(later(later=numpy.int64(1)))

    def test_draft_bands_are_windows_only(self):
        """Full layers always ride in the target's full sub-pool and state in
        its state sub-pool, so a draft's own band only ever carries window
        layers whose length no target window matches."""
        for name, (target, draft) in _FUSED.items():
            if draft is None:
                continue
            with self.subTest(case=name):
                placement = _place(target, draft)
                for band_name in placement.own_bands(target_lifetimes(target.decls())):
                    lifetime = placement.parts[band_name].lifetime
                    self.assertIsInstance(lifetime, WindowLifetime, band_name)
                    self.assertTrue(band_name.startswith("window_"), band_name)
                    self.assertNotIn(lifetime.window, target.windows())

    def test_draft_ids_follow_the_sub_pool_storing_them(self):
        """A fused draft runner writes each sub-pool's rows at the physical
        ids of the target sub-pool storing them, not at another sub-pool's:
        with each band's pages bound to different physical pages, every draft
        id space that stores rows unreplicated matches the target's space of
        its storing sub-pool."""
        from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds

        def runner_ids(bundle, pool, is_draft_worker):
            allocator = bundle.token_to_kv_pool_allocator
            return RunnerIds(
                req_to_token=bundle.req_to_token_pool.req_to_token,
                token_to_kv_pool_allocator=allocator,
                token_to_kv_pool=pool,
                page_size=allocator.page_size,
                device="cpu",
                is_draft_worker=is_draft_worker,
            )

        for name, (target, draft) in _FUSED.items():
            if draft is None:
                continue
            with self.subTest(case=name):
                bundle, _, bindings = build_fused_case(name)
                allocator = bundle.token_to_kv_pool_allocator
                bands = [allocator.full_attn_allocator]
                bands += [b for _, b in sorted(allocator.window_allocators.items())]
                for i, band in enumerate(bands):
                    band.ids.reset()
                    band.ids.bind(
                        torch.tensor([1, 2, 3], dtype=torch.int64),
                        torch.tensor([5 + i, 3 + 2 * i, 7 + 3 * i], dtype=torch.int64),
                    )
                page = allocator.page_size
                virtual = torch.arange(page - 2, 3 * page + 2, dtype=torch.int64)
                spaces = runner_ids(bundle, bundle.token_to_kv_pool, False)._spaces
                for binding in bindings:
                    pool = binding.token_to_kv_pool
                    router = pool.layer_router
                    ids = runner_ids(bundle, pool, True)
                    for sub_pool in router.sub_pools():
                        if router.view(sub_pool.name).token_replicas > 1:
                            continue
                        stored = router.storage_name(sub_pool.name)
                        self.assertEqual(
                            ids._spaces[sub_pool.name].ids(virtual).tolist(),
                            spaces[stored].ids(virtual).tolist(),
                            f"{sub_pool.name} (stored in {stored})",
                        )
                for band in bands:
                    band.ids.reset()

    def test_physical_ids_stay_within_int32(self):
        check_physical_id_bound(sub_pool="full", n_rows=2**31 - 1)
        with self.assertRaises(AssertionError):
            check_physical_id_bound(sub_pool="full", n_rows=2**31)


class TestFusedDraftParts(CustomTestCase):
    """What readers take from a placement's declared parts."""

    def setUp(self):
        setup_allocator_context()

    def test_a_draft_only_window_never_becomes_the_primary_window(self):
        """A band holding only draft layers is not a window the target
        declares: the target's longest window stays primary even when the
        draft's is longer, and the draft's band is primary only when the
        target declares no window."""
        expected = {
            # case: (draft-only sub-pools, primary window)
            "unmatched_window_mha": (["window_64"], "window_32"),
            "two_windows_draft_unmatched": (["window_64"], "window_128"),
            "unmatched_window_mla": (["window_128"], "window_128"),
            "matched_window": ([], "window_32"),
        }
        for name, (draft_only, primary) in expected.items():
            with self.subTest(case=name):
                bundle, _, _ = build_fused_case(name)
                plan = bundle.token_to_kv_pool_allocator.plan
                self.assertEqual(sorted(plan.draft_only_names()), draft_only)
                self.assertEqual(plan.primary_window().name, primary)

    def test_boot_log_describes_each_part(self):
        expected = {
            ("mha_in_mla", "full"): (
                "fused draft region in 'full': 1 lane(s) x 2 kv head(s) x 8/8 "
                "k/v head_dim @ torch.bfloat16 = 64 B/token; runner lanes [(0,)]"
            ),
            ("fp8_draft_in_bf16", "full"): (
                "fused draft region in 'full': 1 lane(s) x 2 kv head(s) x 8/8 "
                "k/v head_dim @ torch.float8_e4m3fn (stored as torch.uint8) "
                "= 32 B/token; runner lanes [(0,)]"
            ),
            ("replicas4_mha_host", "full"): (
                "fused draft region in 'full': 1 lane(s) x 2 kv head(s) x 8/8 "
                "k/v head_dim @ torch.bfloat16 x 4 token replicas = 64 B/token; "
                "runner lanes [(0,)]"
            ),
            ("mla_in_mla", "full"): (
                "fused draft latent region in 'full': 1 lanes of 16+8 elements "
                "@ torch.bfloat16; 48 B/token; runner lanes [(0,)]"
            ),
            ("state_per_depth", "mamba"): (
                "fused draft state in 'mamba': 2 lane(s) x 3 conv stream(s) @ "
                "torch.bfloat16 + temporal (2, 8, 8) @ torch.float32 = 1600 "
                "B/slot; runner lanes [(0,), (1,)]"
            ),
            # Rows padded to the row grid: a 48 B K row and a 24 B V row take
            # 48 B and 32 B, 80 B a lane, as the regions reported them.
            ("mha_padded_in_mha", "full"): (
                "fused draft region in 'full': 2 lane(s) x 3 kv head(s) x 8/4 "
                "k/v head_dim @ torch.bfloat16 = 160 B/token; runner lanes "
                "[(0, 1)]"
            ),
            ("state_mixed_dtypes", "mamba"): (
                "fused draft state in 'mamba': 2 lane(s) x 2 conv stream(s) @ "
                "torch.float16 + temporal (2, 8, 8) @ torch.float32 = 1408 "
                "B/slot; runner lanes [(0,), (1,)]"
            ),
        }
        for (name, host), line in expected.items():
            with self.subTest(case=name, host=host):
                placement = _place(*_FUSED[name])
                lanes = [
                    tuple(placement.lanes_for(r, host))
                    for r in range(len(placement.runners))
                ]
                self.assertEqual(
                    describe_draft_parts(host, placement.parts[host], lanes), line
                )


def _at(tensor, raw, *, token_dim=0) -> Tuple[int, int]:
    """Where a tensor a reader takes starts in the arena, and the bytes from
    one of its tokens (or slots) to the next."""
    return (
        tensor.data_ptr() - raw.data_ptr(),
        tensor.stride(token_dim) * tensor.element_size(),
    )


class TestPackingRuleLiterals(CustomTestCase):
    """One case per packing rule, its bytes derived by hand from the rule and
    read off the tensors the pool's readers take (the router's layers, the
    index blobs, the state views), not off a unit layout or the JSON: however
    a sub-pool comes to be laid out, these bytes stay where they are."""

    def setUp(self):
        setup_allocator_context()

    def test_token_entries_keep_each_layers_k_then_v(self):
        """`swa_p16_asym`. Full: K rows of 1 x 8 and V rows of 1 x 16 fp16
        values (16 B and 32 B) side by side per layer, 48 B a layer; three
        layers end at 144 B, padded to a 160 B entry. Window: K and V rows of
        2 x 8 values (32 B each), 64 B a layer, a 128 B entry. A layout that
        put V before K, stepped layers by anything but their padded rows, or
        padded the entry otherwise turns this red."""
        bundle = build_unified_bundle(_CONFIGS["swa_p16_asym"])
        raw = bundle.arena.raw
        router = bundle.token_to_kv_pool.layer_router
        expected = {
            0: ("full", (0, 160), (16, 160)),
            1: ("full", (48, 160), (64, 160)),
            2: ("full", (96, 160), (112, 160)),
            3: ("window_32", (0, 128), (32, 128)),
            4: ("window_32", (64, 128), (96, 128)),
        }
        for layer_id, facts in expected.items():
            layer = router.layer(layer_id)
            self.assertEqual(
                (layer.route.sub_pool, _at(layer.key(), raw), _at(layer.value(), raw)),
                facts,
                layer_id,
            )

    def test_mxfp8_scale_rows_follow_each_layers_k_and_v(self):
        """`plain_mxfp8`. Full: E4M3 K and V rows of 128 values (128 B each),
        then their block scales, one exponent byte per 32 values (4 B, padded
        to 16 B): 288 B a layer, a 576 B entry. Window: two heads, so 256 B K
        and V rows and 8 B scale rows padded to 16 B: 544 B a layer, a
        1,088 B entry. Scale rows moved after every layer's K and V, or left
        unpadded, turn this red."""
        bundle, _, _ = build_fused_case("plain_mxfp8")
        raw = bundle.arena.raw
        router = bundle.token_to_kv_pool.layer_router
        expected = {
            0: ((0, 576), (128, 576), (256, 576), (272, 576)),
            1: ((288, 576), (416, 576), (544, 576), (560, 576)),
            2: ((0, 1088), (256, 1088), (512, 1088), (528, 1088)),
            3: ((544, 1088), (800, 1088), (1056, 1088), (1072, 1088)),
        }
        for layer_id, facts in expected.items():
            layer = router.layer(layer_id)
            # The scale views are paged: (pages, P, heads, 4).
            k_scale, v_scale = (_at(s, raw, token_dim=1) for s in layer.kv_scales())
            self.assertEqual(
                (_at(layer.key(), raw), _at(layer.value(), raw), k_scale, v_scale),
                facts,
                layer_id,
            )

    def test_token_entries_keep_each_layers_latent(self):
        """`mla_p16`: latent rows of 16 + 8 fp16 values (48 B) side by side,
        a 96 B entry; a layer's value is the first 16 values of its row. A
        latent split elsewhere or another entry pad turns this red."""
        bundle = build_unified_bundle(_CONFIGS["mla_p16"])
        raw = bundle.arena.raw
        router = bundle.token_to_kv_pool.layer_router
        for layer_id, offset in ((0, 0), (1, 48)):
            layer = router.layer(layer_id)
            key, value = layer.key(), layer.value()
            self.assertEqual(
                (_at(key, raw), key.shape[-1], _at(value, raw), value.shape[-1]),
                ((offset, 96), 24, (offset, 96), 16),
                layer_id,
            )

    def test_a_fused_draft_follows_its_host_on_the_row_grid(self):
        """`mha_padded_in_mha`. The host's two layers of 32 B K and V rows end
        at 128 B; the draft's two lanes follow, each a 48 B K row (3 x 8
        bf16) then a 24 B V row (3 x 4) padded to 32 B, 80 B a lane: K at 128
        and 208, V at 176 and 256; 288 B end the entry, already on the 32 B
        grid. A draft placed before the host, unpadded or interleaved with
        it turns this red."""
        bundle, _, (binding,) = build_fused_case("mha_padded_in_mha")
        raw = bundle.arena.raw
        target = bundle.token_to_kv_pool.layer_router
        for layer_id, k, v in ((0, 0, 32), (1, 64, 96)):
            layer = target.layer(layer_id)
            self.assertEqual(
                (_at(layer.key(), raw), _at(layer.value(), raw)),
                ((k, 288), (v, 288)),
                layer_id,
            )
        draft = binding.token_to_kv_pool.layer_router
        for layer_id, k, v in ((0, 128, 176), (1, 208, 256)):
            layer = draft.layer(layer_id)
            self.assertEqual(
                (_at(layer.key(), raw), _at(layer.value(), raw)),
                ((k, 288), (v, 288)),
                layer_id,
            )

    def test_replicas_balance_the_target_over_their_prefixes(self):
        """`replicas2_two_mha_layers`: two replicas of a draft over DCP ranks.
        The target's four 64 B rows go largest first, ties by family then
        layer, to the replica prefix holding fewest bytes: K0 to replica 0 at
        0, K1 to replica 1 at 0, V0 to replica 0 at 64, V1 to replica 1 at
        64, so 128 B prefixes. The draft's 32 B K and V rows follow at 128
        and 160, padding a replica's stride to 192 B; an owner token's entry
        is both strides, 384 B, and its draft rows lie one stride apart. Ties
        broken by layer first (K1 at 64, V0 at 192), or the draft before the
        prefix, turn this red."""
        bundle, _, (binding,) = build_fused_case("replicas2_two_mha_layers")
        raw = bundle.arena.raw
        target = bundle.token_to_kv_pool.layer_router
        for layer_id, k, v in ((0, 0, 64), (1, 192, 256)):
            layer = target.layer(layer_id)
            self.assertEqual(
                (_at(layer.key(), raw), _at(layer.value(), raw)),
                ((k, 384), (v, 384)),
                layer_id,
            )
        layer = binding.token_to_kv_pool.layer_router.layer(0)
        self.assertEqual(
            (_at(layer.key(), raw), _at(layer.value(), raw), layer.view.token_replicas),
            ((128, 192), (160, 192), 2),
        )

    def test_layer_major_k_v_and_latent_pages_pack_by_layer(self):
        """`swa_p16_asym_layer_major` and `mla_p16_layer_major`, 16 tokens a
        page. Each layer keeps a region of its page's K rows, then one of its
        V rows, each region starting where the one before it ends. Full: K
        rows of 16 B and V rows of 32 B, 768 B a layer, so K at 0, 768 and
        1,536, V 256 B after each; the page ends at 2,304 B, a multiple of the
        16 B grid. Window: K and V rows of 2 x 8 values (32 B), 1,024 B a
        layer, K at 0 and 1,024, V at 512 and 1,536, a 2,048 B page. MLA: one
        region of 48 B latent rows a layer, at 0 and 768, a 1,536 B page;
        its value is the row's first 16 values, a whole latent row apart. V
        before K, layers interleaved by token, or a padded page turns this
        red."""
        # Per layer: the page bytes, then for K and for V the region's first
        # byte, a row's (heads, values) and the bytes from one row to the next.
        rows = {
            "swa_p16_asym_layer_major": {
                0: (2304, (0, (1, 8), 16), (256, (1, 16), 32)),
                1: (2304, (768, (1, 8), 16), (1024, (1, 16), 32)),
                2: (2304, (1536, (1, 8), 16), (1792, (1, 16), 32)),
                3: (2048, (0, (2, 8), 32), (512, (2, 8), 32)),
                4: (2048, (1024, (2, 8), 32), (1536, (2, 8), 32)),
            },
            "mla_p16_layer_major": {
                0: (1536, (0, (1, 24), 48), (0, (1, 16), 48)),
                1: (1536, (768, (1, 24), 48), (768, (1, 16), 48)),
            },
        }
        for name, layers in rows.items():
            bundle = build_unified_bundle(_CONFIGS[name])
            raw = bundle.arena.raw
            router = bundle.token_to_kv_pool.layer_router
            for layer_id, (page, *k_and_v) in layers.items():
                for got, (start, row, row_bytes) in zip(
                    router.layer(layer_id).kv_rows(), k_and_v
                ):
                    self.assertEqual(
                        (
                            got.data_ptr() - raw.data_ptr(),
                            tuple(got.shape[1:]),
                            got.stride(0) * got.element_size(),
                            got.stride(1) * got.element_size(),
                        ),
                        (start, (16, *row), page, row_bytes),
                        f"{name} layer {layer_id}",
                    )

    def test_a_layer_major_page_packs_its_regions_in_order(self):
        """`plain_dsa`, 16 tokens a page. Per layer (1, 3) a region of 16 FP8
        latent rows of 160 B, at 0 and 2,560; then per indexer layer its 16
        key rows of 128 B and its 16 scale rows of 4 B: keys at 5,120 and
        scales at 7,168 for layer 1, keys at 7,232 and scales at 9,280 for
        layer 3, which end at 9,344; the page rounds up to 9,440 B, the next
        multiple of the 160 B row grid. The index kernels take a layer's blob
        from its first key and its scales 16 x 128 = 2,048 B into it. Scales
        moved off their keys, index keys moved before the latents, or a page
        off the row grid turns this red."""
        bundle, _, _ = build_fused_case("plain_dsa")
        raw = bundle.arena.raw
        router = bundle.token_to_kv_pool.layer_router
        self.assertEqual(bundle.arena.band("full").unit_bytes, 9440)
        for layer_id, latent, keys, scales in (
            (1, 0, 5120, 7168),
            (3, 2560, 7232, 9280),
        ):
            rows = router.layer(layer_id).key()
            self.assertEqual(
                (rows.data_ptr() - raw.data_ptr(), rows.shape[1:], rows.stride()),
                (latent, (16, 1, 160), (9440, 160, 160, 1)),
                layer_id,
            )
            index = router.layer(layer_id, INDEX_K_PART)
            blob = index.view.get_index_k_with_scale_buffer(index.view_layer_id)
            self.assertEqual(
                (blob.data_ptr() - raw.data_ptr(), blob.shape[1], blob.stride()),
                (keys, 16 * 132, (9440, 1)),
                layer_id,
            )
            # The bytes at the scales' offset in page 1 are the ones the kernel
            # reads 2,048 B into the blob, and no key byte.
            raw.zero_()
            raw[9440 + scales : 9440 + scales + 64] = 0xA5
            self.assertTrue(bool((blob[1, 2048:] == 0xA5).all()), layer_id)
            self.assertEqual(int(blob[1, :2048].count_nonzero()), 0, layer_id)

    def test_a_state_slot_keeps_each_draft_runners_block_after_the_targets(self):
        """`state_per_depth`. A slot holds the target's conv streams (3 x 16
        bf16, 96 B a layer) of layers 0 and 2 stream by stream: stream s at
        192 s, layer 2 96 B on; then their temporal states (2 x 8 x 8 fp32,
        512 B, on a 64 B grid) at 576 and 1,088. The target's block ends at
        1,600, where the draft's starts, laid out alike over its two lanes,
        one per runner: stream s of runner r at 1,600 + 192 s + 96 r, its
        temporal state at 2,176 + 512 r. A slot is 3,200 B. A draft block
        placed elsewhere, or lanes given to other runners, turns this red."""
        bundle, _, bindings = build_fused_case("state_per_depth")
        raw = bundle.arena.raw
        cache = bundle.token_to_kv_pool_allocator.state.pool.mamba_cache
        for stream, conv in enumerate(cache.conv):
            for layer, offset in enumerate((192 * stream, 192 * stream + 96)):
                self.assertEqual(_at(conv[layer], raw), (offset, 3200), (stream, layer))
        for layer, offset in enumerate((576, 1088)):
            self.assertEqual(_at(cache.temporal[layer], raw), (offset, 3200), layer)
        for runner, binding in enumerate(bindings):
            draft = binding.state.pool.mamba_cache
            self.assertEqual(
                [_at(conv[0], raw) for conv in draft.conv],
                [(1600 + 192 * stream + 96 * runner, 3200) for stream in range(3)],
                runner,
            )
            self.assertEqual(
                _at(draft.temporal[0], raw), (2176 + 512 * runner, 3200), runner
            )


if __name__ == "__main__":
    unittest.main()
