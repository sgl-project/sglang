"""Unit tests for full-attention KV transfer with prefill pp_size > 1 on
hybrid-linear models and NPU MLA pools."""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import KVArgs, StateType
from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.disaggregation.prefill import _transfer_start_layer
from sglang.srt.disaggregation.utils import (
    build_kv_layer_ids,
    build_transfer_entry_pairs,
    setup_state_kv_args,
)
from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMLATokenToKVPool
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.layout.mha import MHASubPoolSpec
from sglang.srt.mem_cache.kv.layout.stage_spans import EntryLayers
from sglang.srt.mem_cache.kv.layout.state import MambaSubPoolSpec
from sglang.srt.mem_cache.kv.router import PlainPoolRouter
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mooncake_utils import attach_mooncake_transport, engine_writes
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import (
    build_tri_pool,
    setup_allocator_context,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _full_attention_ids(*, num_layers: int, interval: int) -> list:
    return [i for i in range(num_layers) if i % interval == interval - 1]


def _hybrid_pool(*, start_layer: int) -> HybridLinearKVPool:
    pool = HybridLinearKVPool.__new__(HybridLinearKVPool)
    pool.start_layer = start_layer
    # The inner full-attention view its router reports as the wrapped view.
    pool.full_kv_pool = object()
    pool.full_attention_layer_id_mapping = {}
    return pool


class TestTransferStartLayer(CustomTestCase):
    """Bug regression: with prefill pp_size=2 on a 60-layer hybrid-linear model
    (full_attention_interval=4), stage 1's pool.start_layer is 30 — a global
    layer index counting linear layers. The decode peer's KV pointer list is
    dense over the 15 full-attention layers only, so slicing dst[30:38] yielded
    [] and an IndexError in mooncake send_kvcache_slice. The transfer offset
    must be the count of full-attention layers before the stage boundary."""

    def test_hybrid_stage1_translates_to_full_attention_offset(self):
        cfg = SimpleNamespace(
            full_attention_layer_ids=_full_attention_ids(num_layers=60, interval=4)
        )
        self.assertEqual(
            _transfer_start_layer(
                pool=_hybrid_pool(start_layer=30), hf_text_config=cfg
            ),
            7,
        )


class _RecordingKVManager:
    get_mha_kv_ptrs_with_pp = CommonKVManager.get_mha_kv_ptrs_with_pp
    get_mla_kv_ptrs_with_pp = CommonKVManager.get_mla_kv_ptrs_with_pp
    _generic_entry_pairs = MooncakeKVManager._generic_entry_pairs
    _transfer_copies = MooncakeKVManager._transfer_copies

    def __init__(self, *, prefill_start_layer: int, pp_size: int):
        self.is_mla_backend = False
        self.is_hybrid_mla_backend = False
        self.enable_custom_mem_pool = False
        self.max_transfer_batch_indices = 0
        self.pp_size = pp_size
        self.kv_args = SimpleNamespace(prefill_start_layer=prefill_start_layer)
        self.blocks = []

    def attach(self, **buffers):
        """Real transport over an engine that records every block it is handed."""
        attach_mooncake_transport(self, engine_writes(self._record), **buffers)

    def _record(self, session, blocks):
        self.blocks.extend(blocks)
        return 0


class TestMambaSlotTransfer(CustomTestCase):
    def test_slot_size_mismatch_rejected_before_transfer(self):
        manager = _RecordingKVManager(prefill_start_layer=0, pp_size=1)
        manager.attach(state=[[1000]], peer_state=[[2000]])
        with self.assertRaisesRegex(RuntimeError, "Mamba slot size mismatch"):
            MooncakeKVManager._send_mamba_state(
                manager,
                req=SimpleNamespace(mooncake_session_id="session"),
                prefill_mamba_index=[1],
                src_state_item_lens=[16],
                dst_mamba_index=[1],
                dst_state_item_lens=[32],
                src_keys=manager._local_keys.state[0],
                dst_keys=manager._peers["session"].keys.state[0],
            )
        self.assertEqual(manager.blocks, [])


class TestGetMhaKvPtrsWithPp(CustomTestCase):
    """Derived property: the modulo heuristic in get_mha_kv_ptrs_with_pp exists
    for the decode-has-draft-KV layout [K_main, V_main, draft_K, draft_V]. Pin
    that geometry (15 main + 1 draft layer) so a future rewrite of the
    heuristic (e.g. to fix the plain-MHA pp>1 F-not-dividing-N case) keeps the
    draft case intact."""

    def test_draft_kv_geometry_selects_main_v_block(self):
        manager = SimpleNamespace(kv_args=SimpleNamespace(prefill_start_layer=0))
        src_kv_ptrs = list(range(30))
        dst_kv_ptrs = list(range(100, 132))
        src_k, src_v, dst_k, dst_v, num_layers = (
            CommonKVManager.get_mha_kv_ptrs_with_pp(manager, src_kv_ptrs, dst_kv_ptrs)
        )
        self.assertEqual(src_k, src_kv_ptrs[:15])
        self.assertEqual(src_v, src_kv_ptrs[15:])
        self.assertEqual(dst_k, dst_kv_ptrs[:15])
        self.assertEqual(dst_v, dst_kv_ptrs[15:30])
        self.assertEqual(num_layers, 15)


class TestBuildTransferEntryPairsDuplicateIds(CustomTestCase):
    """Derived property: layer ids repeat across the K and V tensor groups, so
    pairing must consume dst occurrences in order (K with K, V with V) rather
    than by plain id lookup."""

    def test_k_then_v_occurrence_ordering(self):
        pairs = build_transfer_entry_pairs(
            src_layer_ids=[3, 7, 3, 7],
            dst_layer_ids=[3, 7, 11, 3, 7, 11],
            n_src=4,
            n_dst=6,
            allow_positional_fallback=False,
        )
        self.assertEqual(pairs, [(0, 0), (1, 1), (2, 3), (3, 4)])


def _plain_pool(*, layer_num: int) -> SimpleNamespace:
    """A one-sub-pool pool that is its own view."""
    pool = SimpleNamespace(layer_num=layer_num, start_layer=0)
    pool.layer_router = PlainPoolRouter(pool, IdSpaceKind.FULL)
    return pool


def _hybrid_pool_with_ids(*, layer_ids: list) -> HybridLinearKVPool:
    pool = HybridLinearKVPool.__new__(HybridLinearKVPool)
    pool.full_kv_pool = object()
    pool.full_attention_layer_id_mapping = {
        layer_id: index for index, layer_id in enumerate(layer_ids)
    }
    pool.use_mla = False
    # No buffers: the layer ids are what these tests read.
    pool.get_contiguous_buf_infos = lambda: ([], [], [])
    return pool


def _static_storage(pool) -> StaticKVStorage:
    """The storage a static pool registers with PD peers through."""
    allocator = SimpleNamespace(storage=None, state=None, get_kvcache=lambda: pool)
    return StaticKVStorage(None, allocator)


def _npu_mla_pool(
    start_layer,
    layer_num,
    *,
    fp8=False,
    combined=False,
    indexer_layer_ids=(),
    indexer_scale=False,
):
    # CPU tensors exercise the real registration methods without NPU allocation.
    pool = NPUMLATokenToKVPool.__new__(NPUMLATokenToKVPool)
    pool.start_layer, pool.layer_num = start_layer, layer_num
    pool.use_combined_kv_buffer = combined
    pool.dsa_kv_cache_store_c8 = fp8
    pool.is_draft_worker, pool.dcp_size = False, 1
    pool.index_head_dim = 128 if indexer_layer_ids else None
    pool.indexer_layer_ids = tuple(indexer_layer_ids)

    def buffers(layer_ids, group):
        # Distinct contents expose pairing the right layer with the wrong group.
        return [torch.full((2, 2, 1, 4), group * 16 + lid) for lid in layer_ids]

    layers = range(start_layer, start_layer + layer_num)
    pool.k_buffer = buffers(layers, 0)
    pool.v_buffer = buffers(layers, 1)
    pool.kv_buffer = buffers(layers, 2)
    pool.index_k_buffer = buffers(indexer_layer_ids, 3)
    pool.index_k_scale_buffer = (
        buffers(indexer_layer_ids, 4) if fp8 or indexer_scale else None
    )
    return pool


class TestNpuMlaLayerMetadata(CustomTestCase):
    def _ids(self, pool, draft=None):
        return build_kv_layer_ids(
            token_to_kv_pool=pool,
            storage=_static_storage(pool),
            draft_token_to_kv_pool=draft,
            num_draft_entries=(
                len(draft.get_contiguous_buf_infos()[0]) if draft is not None else 0
            ),
            num_hidden_layers=8,
        )

    def test_owner_ids_follow_registered_groups(self):
        layers, index_layers = [4, 5, 6, 7], [4, 6]
        cases = [
            ({}, ("k_buffer", "v_buffer"), layers * 2),
            (
                {"indexer_layer_ids": index_layers},
                ("k_buffer", "v_buffer", "index_k_buffer"),
                layers * 2 + index_layers,
            ),
            (
                {"fp8": True, "indexer_layer_ids": index_layers},
                ("k_buffer", "index_k_buffer", "index_k_scale_buffer"),
                layers + index_layers * 2,
            ),
            ({"combined": True}, ("kv_buffer",), layers),
            (
                {"combined": True, "indexer_layer_ids": index_layers},
                ("kv_buffer",),
                layers,
            ),
            (
                {
                    "combined": True,
                    "indexer_layer_ids": index_layers,
                    "indexer_scale": True,
                },
                ("kv_buffer",),
                layers,
            ),
        ]
        for options, groups, expected_ids in cases:
            with self.subTest(options=options):
                pool = _npu_mla_pool(4, 4, **options)
                buffers = [
                    buffer for group in groups for buffer in getattr(pool, group)
                ]
                ptrs, lens, strides = pool.get_contiguous_buf_infos()
                self.assertEqual(ptrs, [buffer.data_ptr() for buffer in buffers])
                self.assertEqual(lens, [buffer.nbytes for buffer in buffers])
                self.assertEqual(strides, [buffer[0].nbytes for buffer in buffers])
                self.assertEqual(self._ids(pool), expected_ids)
                self.assertEqual(len(expected_ids), len(ptrs))

    def test_pipeline_pairing_preserves_layer_and_tensor_group(self):
        layouts = [
            ((0, 8), (0, 8)),
            ((0, 4), (0, 8)),
            ((4, 4), (0, 8)),
            ((4, 4), (4, 4)),
        ]
        for fp8 in (False, True):
            for source, destination in layouts:
                with self.subTest(fp8=fp8, source=source, destination=destination):
                    pools = [
                        _npu_mla_pool(
                            start,
                            count,
                            fp8=fp8,
                            indexer_layer_ids=[
                                lid
                                for lid in range(start, start + count)
                                if lid % 3 == 0
                            ],
                        )
                        for start, count in (source, destination)
                    ]
                    src, dst = pools
                    src_buffers = [b for b, _, _ in src._get_disagg_buffer_entries()]
                    dst_buffers = [b for b, _, _ in dst._get_disagg_buffer_entries()]
                    pairs = build_transfer_entry_pairs(
                        self._ids(src),
                        self._ids(dst),
                        len(src_buffers),
                        len(dst_buffers),
                    )
                    self.assertEqual(len(pairs), len(src_buffers))
                    for i, j in pairs:
                        self.assertTrue(torch.equal(src_buffers[i], dst_buffers[j]))


class TestBuildKvLayerIds(CustomTestCase):
    """Bug regression: enabling EAGLE appended draft KV buffers to kv_data_ptrs
    while kv_layer_ids described only the target's entries, so the ids were
    suppressed entirely and the transfer fell back to positional slicing. Under
    prefill pp_size > 1 that slices the wrong layers -- prefill pp=2 + EAGLE
    produced garbled decode output while pp=1 + EAGLE did not."""

    def _stage1_ids(self) -> list:
        full = _full_attention_ids(num_layers=60, interval=4)
        return [lid for lid in full if lid >= 30]

    def test_hybrid_draft_pool_is_remapped_out_of_the_target_range(self):
        """The EAGLE draft pool for a hybrid-linear model is itself a
        HybridLinearKVPool that numbers its single MTP layer from zero, so its
        raw ids collide with target layer 0 and must be remapped into the band."""
        target = _hybrid_pool_with_ids(layer_ids=self._stage1_ids())
        ids = build_kv_layer_ids(
            token_to_kv_pool=target,
            storage=_static_storage(target),
            draft_token_to_kv_pool=_hybrid_pool_with_ids(layer_ids=[0]),
            num_draft_entries=2,
            num_hidden_layers=60,
        )
        stage1 = self._stage1_ids()
        self.assertEqual(ids, stage1 + stage1 + [60, 60])

    def test_ragged_draft_registration_is_rejected(self):
        target = _hybrid_pool_with_ids(layer_ids=self._stage1_ids())
        with self.assertRaises(RuntimeError):
            build_kv_layer_ids(
                token_to_kv_pool=target,
                storage=_static_storage(target),
                draft_token_to_kv_pool=_plain_pool(layer_num=2),
                num_draft_entries=3,
                num_hidden_layers=60,
            )


class TestDraftBandPairsAcrossPipelineStages(CustomTestCase):
    """Derived property: a pp=2 prefill stage and a pp=1 decode peer, both with
    an EAGLE draft pool, must pair on layer id -- the stage's 8 full-attention
    layers land on the decode peer's matching K and V entries, and the draft
    band lands on the decode peer's draft entries rather than on layer 0."""

    def test_stage1_pairs_onto_the_decode_layout(self):
        full = _full_attention_ids(num_layers=60, interval=4)
        stage1 = [lid for lid in full if lid >= 30]
        target = _hybrid_pool_with_ids(layer_ids=stage1)
        src = build_kv_layer_ids(
            token_to_kv_pool=target,
            storage=_static_storage(target),
            draft_token_to_kv_pool=_hybrid_pool_with_ids(layer_ids=[0]),
            num_draft_entries=2,
            num_hidden_layers=60,
        )
        target = _hybrid_pool_with_ids(layer_ids=full)
        dst = build_kv_layer_ids(
            token_to_kv_pool=target,
            storage=_static_storage(target),
            draft_token_to_kv_pool=_hybrid_pool_with_ids(layer_ids=[0]),
            num_draft_entries=2,
            num_hidden_layers=60,
        )
        pairs = build_transfer_entry_pairs(
            src, dst, len(src), len(dst), allow_positional_fallback=False
        )
        k_offset = len(full) - len(stage1)
        self.assertEqual(
            pairs,
            # K block, then V block, then the two draft entries at the tail.
            [(i, k_offset + i) for i in range(len(stage1))]
            + [(len(stage1) + i, len(full) + k_offset + i) for i in range(len(stage1))]
            + [
                (2 * len(stage1), 2 * len(full)),
                (2 * len(stage1) + 1, 2 * len(full) + 1),
            ],
        )


def _stage_mha(layer_num: int) -> MHASubPoolSpec:
    # 16-byte K and V rows: 32 bytes a layer, entries of 64 (stage) or 128 (decode).
    return MHASubPoolSpec(
        name="full",
        layer_num=layer_num,
        grow_direction="up",
        head_num=1,
        head_dim=8,
        store_dtype=torch.bfloat16,
    )


def _stage_mamba(layer_num: int) -> MambaSubPoolSpec:
    # A 32-byte conv row, then 64-byte temporal rows aligned to 64 bytes: slots
    # of 128 bytes (one layer) or 192 (two).
    return MambaSubPoolSpec(
        name="state",
        layer_num=layer_num,
        grow_direction="down",
        conv_state_shapes=((2, 8),),
        conv_dtype=torch.bfloat16,
        temporal_state_shape=(16,),
        temporal_dtype=torch.float32,
    )


class _StageKVManager(_RecordingKVManager):
    _publish_peer_registration = MooncakeKVManager._publish_peer_registration
    _kv_layout_mismatch = MooncakeKVManager._kv_layout_mismatch
    _validate_peer_state_layout = MooncakeKVManager._validate_peer_state_layout
    _state_stride_mismatch = MooncakeKVManager._state_stride_mismatch
    _import_peer = MooncakeKVManager._import_peer
    _unblacklist_session = MooncakeKVManager._unblacklist_session
    check_peer_aux_buffer_count = CommonKVManager.check_peer_aux_buffer_count
    _stage_spans_into = MooncakeKVManager._stage_spans_into
    _validate_envelope_kv_layout = MooncakeKVManager._validate_envelope_kv_layout
    _send_stage_spans = MooncakeKVManager._send_stage_spans
    send_kvcache = MooncakeKVManager.send_kvcache
    maybe_send_extra = MooncakeKVManager.maybe_send_extra
    _is_generic_kvcache_state_type = MooncakeKVManager._is_generic_kvcache_state_type
    _requires_exact_state_index_match = (
        MooncakeKVManager._requires_exact_state_index_match
    )

    def __init__(self, *, entry_layers):
        super().__init__(prefill_start_layer=0, pp_size=2)
        self.attn_tp_size = self.state_tp_size = 1
        self.batches = 0
        self.request_status = {}
        self.kv_args.kv_item_lens = [2 * 64]
        self.kv_args.aux_data_ptrs = []
        self.kv_args.state_types = []
        self.kv_args.entry_layers = entry_layers
        self.kv_shard_state_peer_only = False
        self.session_lock = threading.Lock()
        self.failed_sessions = set()
        self.session_failures = {}
        self.failed_session_probes = {}
        self.state_layout_rejections = {}
        self.state_strides_validated = set()
        self.decode_kv_args_table = {}

    def _record(self, session, blocks):
        self.batches += 1
        return super()._record(session, blocks)

    def register(self, info):
        """Take the decode's registration as the bootstrap thread does; the
        rejection reason, if any."""
        with patch(
            "sglang.srt.disaggregation.mooncake.conn.get_spec",
            return_value=SimpleNamespace(speculative_algorithm=None),
        ):
            return self._publish_peer_registration("session", info)


def _unified():
    return patch(
        "sglang.srt.disaggregation.mooncake.conn.get_memory",
        return_value=SimpleNamespace(enable_unified_memory=True),
    )


def _decode(**kw):
    """A decode holding layers 1, 3, 5, 7 of the KV owner in 2-token pages."""
    fields = dict(
        mooncake_session_id="session",
        dst_entry_layer_ids=[[1, 3, 5, 7]],
        dst_kv_ptrs=[50000],
        dst_kv_item_len=2 * 128,
        dst_kv_item_lens=[2 * 128],
        dst_kv_layer_ids=[],
        dst_aux_ptrs=[],
        dst_state_data_ptrs=[],
        dst_state_item_lens=[],
        dst_state_layer_ids=[],
        dst_attn_tp_size=1,
        dst_tp_rank=0,
        requires_dcp_relayout=False,
        staging_base_ptr=0,
    )
    fields.update(kw)
    return SimpleNamespace(**fields)


class TestUnifiedStageTransfer(CustomTestCase):
    """Under unified memory a prefill PP stage's entries hold only its layers,
    so its pages are shorter than the decode's. Each token's rows must land at
    the stage's layers inside the decode's entry, never as a whole page at the
    stage's page stride."""

    KV = [EntryLayers(spec=_stage_mha(2), layer_ids=(5, 7), unit_tokens=2)]

    def test_kv_pages_land_at_the_stage_layers(self):
        manager = _StageKVManager(entry_layers=tuple(self.KV))
        manager.max_transfer_batch_indices = 1
        manager.attach(kv=[1000], peer_kv=[50000])
        with _unified():
            self.assertIsNone(manager.register(_decode()))
            rc = manager.send_kvcache(
                mooncake_session_id="session",
                prefill_kv_indices=np.array([3, 0], dtype=np.int32),
                dst_kv_ptrs=[50000],
                dst_kv_indices=np.array([5, 1], dtype=np.int32),
                executor=None,
                dst_kv_item_len=2 * 128,
            )
        self.assertEqual(rc, 0)
        # Stage tokens 6, 7, 0, 1 to decode tokens 10, 11, 2, 3, past its
        # first two layers (64 bytes); a one-index cap sends a page per batch.
        self.assertEqual(
            manager.blocks,
            [
                (1384, 51344, 64),
                (1448, 51472, 64),
                (1000, 50320, 64),
                (1064, 50448, 64),
            ],
        )
        self.assertEqual(manager.batches, 2)

    def test_window_and_state_entries_land_at_the_stage_layers(self):
        window = EntryLayers(spec=_stage_mha(2), layer_ids=(5, 7), unit_tokens=2)
        state = EntryLayers(spec=_stage_mamba(1), layer_ids=(4,), unit_tokens=1)
        manager = _StageKVManager(entry_layers=(None, window, state))
        manager.kv_args.state_types = [StateType.SWA, StateType.MAMBA]
        manager.kv_args.state_sub_pools = ["window", "state"]
        manager.kv_args.state_item_lens = [[2 * 64], [128]]
        manager.kv_args.state_dim_per_tensor = [[], []]
        manager.kv_args.state_layer_ids = [[], []]
        manager.kv_args.state_data_ptrs = [[1000], [9000]]
        manager.attach(state=[[1000], [9000]], peer_state=[[50000], [90000]])
        decode = _decode(
            dst_entry_layer_ids=[[], [1, 3, 5, 7], [2, 4]],
            dst_kv_ptrs=[],
            dst_state_data_ptrs=[[50000], [90000]],
            dst_state_item_lens=[[2 * 128], [192]],
            dst_state_dim_per_tensor=[[], []],
            dst_state_layer_ids=[[], []],
        )
        req = SimpleNamespace(
            mooncake_session_id="session", room=7, dst_state_indices=[[1], [3]]
        )
        with _unified():
            # The window's decode pages are longer than this stage's: only its
            # spans may judge them, not the whole-entry stride check.
            self.assertIsNone(manager.register(decode))
            rc = manager.maybe_send_extra(req, [[0], [2]], None, decode)
        self.assertEqual(rc, 0)
        self.assertEqual(
            manager.blocks,
            [
                # Window page 0 to page 1, past the decode's first two layers.
                (1000, 50320, 64),
                (1064, 50448, 64),
                # Slot 2's conv and temporal rows to slot 3, behind layer 2's.
                (9256, 90608, 32),
                (9320, 90704, 64),
            ],
        )

    def test_unified_storage_registers_each_entry_layers(self):
        """Entry i + 1 describes state entry i, and one of its units is the
        item length the entry registers: a stage's spans for a window or state
        entry are built from it."""
        setup_allocator_context()
        _, allocator = build_tri_pool(page_size=2, ratio=(2, 3))
        storage = allocator.storage
        kv_args = KVArgs()
        setup_state_kv_args(kv_args, storage)

        owner, window, state = kv_args.entry_layers
        self.assertEqual(owner.layer_ids, (0, 1))
        self.assertEqual(window.layer_ids, (2, 3, 4))
        self.assertEqual([window.spec.name, state.spec.name], kv_args.state_sub_pools)
        item_lens = list(storage.regions(storage.owner).item_lens) + [
            lens[0] for lens in kv_args.state_item_lens
        ]
        self.assertEqual(
            [e.unit_tokens * e.spec.entry_bytes() for e in kv_args.entry_layers],
            item_lens,
        )
        self.assertEqual([owner.unit_tokens, state.unit_tokens], [2, 1])

    def test_a_decode_the_stage_cannot_place_is_refused(self):
        """Registration is the only check: a decode unit equal to the stage's
        would pass the whole-entry check at send time and misplace every row."""
        manager = _StageKVManager(entry_layers=tuple(self.KV))
        manager.attach(kv=[1000], peer_kv=[50000])
        for reason, decode in (
            ("published none", _decode(dst_entry_layer_ids=[])),
            ("not on the decode", _decode(dst_entry_layer_ids=[[]])),
            ("decode unit", _decode(dst_kv_item_len=2 * 64)),
            ("one run", _decode(dst_entry_layer_ids=[[1, 5, 3, 7]])),
            # One KV head a rank on both sides: the unit matches, but the
            # head-sliced path pairs no layers of a unified entry.
            ("attention TP", _decode(dst_attn_tp_size=2)),
        ):
            with self.subTest(reason), _unified():
                self.assertIn(reason, manager.register(decode))
                self.assertIn(reason, manager.state_layout_rejections["session"])
                self.assertEqual(manager._peers["session"].stage_spans, {})


if __name__ == "__main__":
    unittest.main()
