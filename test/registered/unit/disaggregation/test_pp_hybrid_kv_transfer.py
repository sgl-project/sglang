"""Unit tests for full-attention KV transfer with prefill pp_size > 1 on
hybrid-linear models, NPU MLA pools and MiniMax sparse pools."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.disaggregation.base.conn import KVArgs, StateType
from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.disaggregation.prefill import (
    _set_stage_list_offsets,
    _transfer_start_layer,
)
from sglang.srt.disaggregation.utils import (
    build_kv_layer_ids,
    build_staging_slot_metadata,
    build_transfer_entry_pairs,
    check_stage_state_wires,
    setup_state_kv_args,
    state_wire,
)
from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMLATokenToKVPool
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.router import PlainPoolRouter
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    MHATokenToKVPool,
    MiniMaxSparseKVPool,
    MLATokenToKVPool,
)
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mooncake_utils import attach_mooncake_transport, engine_writes
from sglang.test.mori_stub import mori_stub
from sglang.test.test_utils import CustomTestCase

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


class TestSwaHybridStageOffsets(CustomTestCase):
    """Bug regression: gpt-oss-20b (24 layers, sliding-window and full attention
    alternating) keeps the two kinds in two lists on both PD peers. Prefill
    pp_size=4 sliced the decode's lists by each stage's global start layer:
    stage 1 wrote its layers 3-5 onto 6-8 of either list, and stages 2 and 3 ran
    past the V block (IndexError in the transfer thread on the first request).
    A stage starts at the count of its own kind of layer before it, and a
    list's V block after the model's layers of that kind."""

    # (model layers, one full-attention layer per this many, layers per stage,
    #  each stage's start in the full-attention list, in the sliding-window list)
    LAYOUTS = (
        (24, 2, (12, 12), (0, 6), (0, 6)),
        (24, 2, (8, 8, 8), (0, 4, 8), (0, 4, 8)),
        (24, 2, (6, 6, 6, 6), (0, 3, 6, 9), (0, 3, 6, 9)),
        # Stages that end on a sliding-window layer, and a model with three
        # sliding-window layers per full one: the two lists start apart.
        (24, 2, (5, 6, 6, 7), (0, 2, 5, 8), (0, 3, 6, 9)),
        (24, 2, (5, 7, 12), (0, 2, 6), (0, 3, 6)),
        (48, 4, (12, 12, 12, 12), (0, 3, 6, 9), (0, 9, 18, 27)),
        # Stages whose entries do not divide the decode's list: the default
        # split of gpt-oss-120b's 36 layers, and an uneven one.
        (36, 2, (9, 9, 9, 9), (0, 4, 9, 13), (0, 5, 9, 14)),
        (24, 2, (7, 8, 9), (0, 3, 7), (0, 4, 8)),
    )

    def _stages(self):
        for num_layers, interval, stages, full_starts, swa_starts in self.LAYOUTS:
            full = _full_attention_ids(num_layers=num_layers, interval=interval)
            swa = [i for i in range(num_layers) if i not in full]
            start = 0
            for rank, stage_layers in enumerate(stages):
                owned = range(start, start + stage_layers)
                yield SimpleNamespace(
                    label=f"{num_layers}/{interval} {stages} stage {rank}",
                    num_layers=num_layers,
                    pp_size=len(stages),
                    start_layer=start,
                    full=full,
                    swa=swa,
                    full_start=full_starts[rank],
                    swa_start=swa_starts[rank],
                    owned=owned,
                )
                start += stage_layers

    def _kv_args(self, stage, **fields):
        kv_args = SimpleNamespace(**fields)
        pool = _plain_pool(layer_num=len(stage.owned))
        pool.start_layer = stage.start_layer
        _set_stage_list_offsets(
            kv_args,
            pool=pool,
            model_config=SimpleNamespace(
                hf_text_config=None,
                full_attention_layer_ids=stage.full,
                swa_attention_layer_ids=stage.swa,
            ),
            layer_shard_enabled=False,
        )
        return kv_args

    def test_stage_is_placed_in_both_lists(self):
        for stage in self._stages():
            kv_args = self._kv_args(stage)
            with self.subTest(stage=stage.label):
                self.assertEqual(
                    (kv_args.prefill_start_layer, kv_args.prefill_swa_start_layer),
                    (stage.full_start, stage.swa_start),
                )
                self.assertEqual(
                    (kv_args.hidden_full_kv_layers, kv_args.hidden_swa_kv_layers),
                    (len(stage.full), len(stage.swa)),
                )

    def test_other_models_keep_one_start_and_no_split(self):
        full = _full_attention_ids(num_layers=60, interval=4)
        swa = [i for i in range(60) if i not in full]
        no_lists = SimpleNamespace(
            hf_text_config=SimpleNamespace(full_attention_layer_ids=full),
            full_attention_layer_ids=None,
            swa_attention_layer_ids=None,
        )
        swa_hybrid = SimpleNamespace(
            hf_text_config=None,
            full_attention_layer_ids=full,
            swa_attention_layer_ids=swa,
        )
        shard_pool = _plain_pool(layer_num=6)
        shard_pool.layer_shard_start = 12
        for pool, model_config, layer_shard_enabled, expected in (
            (_plain_pool(layer_num=6), no_lists, False, 30),
            # A pool wrapping one view keeps its own full-attention list.
            (_hybrid_pool(start_layer=30), no_lists, False, 7),
            # A layer shard is placed by its shard start, whatever the model.
            (shard_pool, swa_hybrid, True, 12),
        ):
            pool.start_layer = 30
            kv_args = KVArgs()
            _set_stage_list_offsets(
                kv_args,
                pool=pool,
                model_config=model_config,
                layer_shard_enabled=layer_shard_enabled,
            )
            with self.subTest(pool=type(pool).__name__, shard=layer_shard_enabled):
                self.assertEqual(
                    (kv_args.prefill_start_layer, kv_args.prefill_swa_start_layer),
                    (expected, expected),
                )
                self.assertIsNone(kv_args.hidden_full_kv_layers)
                self.assertIsNone(kv_args.hidden_swa_kv_layers)

    def test_stage_entries_land_on_their_own_layers(self):
        for stage in self._stages():
            for state_type, ids, draft_layers in (
                (None, stage.full, 0),
                # A decode with draft KV lists it after the target's V block.
                (None, stage.full, 1),
                (None, stage.full, len(stage.swa)),
                (StateType.BLOCK_SCALE, stage.full, 0),
                (StateType.SWA, stage.swa, 0),
                (StateType.BLOCK_SCALE_SWA, stage.swa, 0),
            ):
                local = [lid for lid in ids if lid in stage.owned]
                # Both peers list a kind's K entries, then its V entries.
                src = [("k", lid) for lid in local] + [("v", lid) for lid in local]
                dst = [("k", lid) for lid in ids] + [("v", lid) for lid in ids]
                dst += [("draft", i) for i in range(2 * draft_layers)]
                manager = _RecordingKVManager(
                    prefill_start_layer=None, pp_size=stage.pp_size
                )
                manager.kv_args = self._kv_args(
                    stage, hidden_kv_layers=stage.num_layers
                )
                with self.subTest(
                    stage=stage.label, state_type=state_type, draft=draft_layers
                ):
                    _, _, dst_k, dst_v, num_layers = manager.get_mha_kv_ptrs_with_pp(
                        src, dst, state_type
                    )
                    self.assertEqual(num_layers, len(local))
                    self.assertEqual(dst_k + dst_v, src)
                    # Mooncake's generic send hands the helper the state type.
                    pairs = manager._generic_entry_pairs(
                        num_src_entries=len(src),
                        num_dst_entries=len(dst),
                        item_lens=[16] * len(src),
                        dst_item_lens=None,
                        state_type=state_type,
                        force_flat=False,
                        src_layer_ids=None,
                        dst_layer_ids=None,
                    )
                    self.assertEqual(
                        [(src[i], dst[j]) for i, j, _ in pairs],
                        [(entry, entry) for entry in src],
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
        self.kv_args = SimpleNamespace(
            prefill_start_layer=prefill_start_layer,
            hidden_full_kv_layers=None,
            hidden_swa_kv_layers=None,
        )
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


def _mha_stage_manager(*, pp_size: int, start_layer: int, model_layers: int):
    return SimpleNamespace(
        pp_size=pp_size,
        kv_args=SimpleNamespace(
            prefill_start_layer=start_layer,
            hidden_kv_layers=model_layers,
            hidden_full_kv_layers=None,
            hidden_swa_kv_layers=None,
        ),
    )


def _check_mha_stage_pairing(
    case, pair, *, stages, model_layers, draft_layers=0, hidden_layers=None
):
    """Each prefill stage's K lands on its own layers of a decode holding
    [K_main, V_main, draft_K, draft_V], and its V on the same layers of V_main.
    ``model_layers`` is the main list's layer count, ``hidden_layers`` the model's
    when the list holds only some of them."""
    if hidden_layers is None:
        hidden_layers = model_layers
    dst = list(range(1000, 1000 + 2 * (model_layers + draft_layers)))
    case.assertEqual(sum(stages), model_layers)
    start = 0
    for num_layers in stages:
        with case.subTest(
            stages=stages, start=start, model=model_layers, draft=draft_layers
        ):
            src = list(range(2 * num_layers))
            src_k, src_v, dst_k, dst_v, paired_layers = pair(
                _mha_stage_manager(
                    pp_size=len(stages), start_layer=start, model_layers=hidden_layers
                ),
                src,
                dst,
            )
            end = start + num_layers
            case.assertEqual(src_k, src[:num_layers])
            case.assertEqual(src_v, src[num_layers:])
            case.assertEqual(list(dst_k), dst[start:end])
            case.assertEqual(
                list(dst_v), dst[model_layers + start : model_layers + end]
            )
            case.assertEqual(paired_layers, num_layers)
        start += num_layers


class TestGetMhaKvPtrsWithPp(CustomTestCase):
    """Plain MHA pools publish no layer ids, so a prefill stage is placed in the
    decode's list by position."""

    def _check_stages(self, **layout):
        _check_mha_stage_pairing(
            self, CommonKVManager.get_mha_kv_ptrs_with_pp, **layout
        )

    def test_draft_kv_geometry_selects_main_v_block(self):
        self._check_stages(stages=[15], model_layers=15, draft_layers=1)

    def test_uneven_stages_keep_v_on_their_layers(self):
        """Bug regression: a stage whose layer count does not divide the decode's
        was taken for the decode-has-draft layout and wrote V onto other layers,
        so decode produced a correct first token and garbage after it."""
        # The default split of 32 layers over pp_size 3.
        self._check_stages(stages=[10, 11, 11], model_layers=32)

    def test_decode_draft_kv_stays_clear_of_every_stage(self):
        for model_layers, stages, draft_layers in (
            # Each 4-layer stage divides 15 + 1 and wrote V one layer late, the
            # last one onto the draft K.
            (15, [3, 4, 4, 4], 1),
            (4, [4], 4),  # a draft as deep as the target
            (4, [4], 9),
        ):
            self._check_stages(
                stages=stages, model_layers=model_layers, draft_layers=draft_layers
            )

    def test_main_list_shorter_than_the_model(self):
        """Derived property: an SWA-hybrid pool's main list holds full-attention
        layers only, so hidden_kv_layers over-counts the decode's K block. A PP1
        prefill places V after its own entries, and a PP stage no further than
        the midpoint of the decode's list."""
        for model_layers, stages, draft_layers in (
            (6, [6], 1),  # PP1, 6 of 12 layers full-attention, decode with a draft
            (10, [6, 4], 0),  # 6/6 split, sliding-window layers 10 and 11
        ):
            self._check_stages(
                stages=stages,
                model_layers=model_layers,
                draft_layers=draft_layers,
                hidden_layers=12,
            )

    def test_same_pp_layout_pairs_in_place(self):
        manager = _mha_stage_manager(pp_size=3, start_layer=10, model_layers=32)
        src, dst = list(range(22)), list(range(1000, 1022))
        src_k, src_v, dst_k, dst_v, num_layers = (
            CommonKVManager.get_mha_kv_ptrs_with_pp(manager, src, dst)
        )
        self.assertEqual((src_k, src_v), (src[:11], src[11:]))
        self.assertEqual((dst_k, dst_v), (dst[:11], dst[11:]))
        self.assertEqual(num_layers, 11)

    def test_generic_transfer_pairs_an_uneven_stage(self):
        manager = _RecordingKVManager(prefill_start_layer=10, pp_size=3)
        manager.kv_args.hidden_kv_layers = 32
        pairs = manager._generic_entry_pairs(
            num_src_entries=22,
            num_dst_entries=64,
            item_lens=[8] * 22,
            dst_item_lens=None,
            state_type=None,
            force_flat=False,
            src_layer_ids=[],
            dst_layer_ids=[],
        )
        self.assertEqual(
            pairs,
            [(i, 10 + i, 8) for i in range(11)]
            + [(11 + i, 32 + 10 + i, 8) for i in range(11)],
        )


class TestMoriMhaKvKeySlices(CustomTestCase):
    """Mori keeps its own copy of the positional MHA pairing."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        stub = mori_stub()
        if stub is not None:
            stub.start()
            cls.addClassCleanup(stub.stop)
        from sglang.srt.disaggregation.mori.conn import MoriKVManager

        cls.manager_cls = MoriKVManager

    def _pair(self, manager, src, dst):
        manager._local_keys = SimpleNamespace(kv=src)
        return self.manager_cls._get_mha_kv_key_slices(manager, dst)

    def test_uneven_stages_and_decode_draft_kv(self):
        for model_layers, stages, draft_layers, hidden_layers in (
            (32, [10, 11, 11], 0, None),
            (15, [3, 4, 4, 4], 1, None),
            (4, [4], 4, None),
            # A main list shorter than the model, at PP1 and on a PP stage.
            (6, [6], 1, 12),
            (10, [6, 4], 0, 12),
        ):
            _check_mha_stage_pairing(
                self,
                self._pair,
                stages=stages,
                model_layers=model_layers,
                draft_layers=draft_layers,
                hidden_layers=hidden_layers,
            )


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
    pool.dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    pool.use_combined_kv_buffer = combined
    pool.dsa_kv_cache_store_c8 = fp8
    pool.is_draft_worker, pool.dcp_size = False, 1
    pool.index_head_dim = 128 if indexer_layer_ids else None
    pool.indexer_layer_ids = tuple(indexer_layer_ids)

    def buffers(layer_ids, group):
        # Match the real stacked [layer, page, token, head, dim] storage.
        # Distinct contents expose pairing the right layer with the wrong group.
        result = torch.empty((len(layer_ids), 2, 2, 1, 4), dtype=torch.int64)
        for row, layer_id in zip(result, layer_ids):
            row.fill_(group * 16 + layer_id)
        return result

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
    def test_state_setup_selects_indexer_transfer_from_pool(self):
        indexed_pool = _npu_mla_pool(0, 2, indexer_layer_ids=[0])
        dense_pool = _npu_mla_pool(0, 2)
        indexed_pool.kpool_use_compress = dense_pool.kpool_use_compress = False
        gpu_pool = object.__new__(MLATokenToKVPool)
        gpu_pool.layer_num, gpu_pool.page_size = 2, 2
        gpu_pool.kv_buffer = torch.empty((2, 2, 2, 1, 4))

        # P/D creates fresh KVArgs for each manager before setting up its pool.
        for name, pool, replicated in (
            ("npu_indexer", indexed_pool, True),
            ("npu_dense", dense_pool, False),
            ("gpu_mla", gpu_pool, False),
        ):
            with self.subTest(pool=name):
                kv_args = KVArgs()
                mgr = object.__new__(MooncakeKVManager)
                mgr.kv_args = kv_args
                self.assertFalse(kv_args.dsa_index_k_replicated_on_decode)
                self.assertTrue(mgr._dsa_index_k_relayout)
                setup_state_kv_args(kv_args, _static_storage(pool), total_kv_layers=2)
                self.assertEqual(kv_args.dsa_index_k_replicated_on_decode, replicated)
                self.assertEqual(mgr._dsa_index_k_relayout, not replicated)
                self.assertEqual(StateType.DSA in kv_args.state_types, replicated)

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
                ("k_buffer", "v_buffer"),
                layers * 2,
            ),
            (
                {"fp8": True, "indexer_layer_ids": index_layers},
                ("k_buffer",),
                layers,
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
                state_ptrs, _, _ = pool.get_state_buf_infos()
                state_ids = list(pool.indexer_layer_ids) * (
                    2 if pool.index_k_scale_buffer is not None else 1
                )
                self.assertEqual(pool.get_state_layer_ids(), state_ids)
                self.assertEqual(len(state_ids), len(state_ptrs))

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
                    groups = ("k_buffer",) if fp8 else ("k_buffer", "v_buffer")
                    src_buffers = [b for group in groups for b in getattr(src, group)]
                    dst_buffers = [b for group in groups for b in getattr(dst, group)]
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


def _minimax_m3_stage(start_layer: int, end_layer: int) -> MiniMaxSparseKVPool:
    """MiniMax-M3 shape: dense layers 0-2, then K-only sparse layers 3-6."""
    return MiniMaxSparseKVPool(
        size=8,
        page_size=4,
        dtype=torch.float32,
        head_num=2,
        head_dim=8,
        idx_head_dim=16,
        dense_layer_ids=[0, 1, 2],
        sparse_layer_ids=[3, 4, 5, 6],
        disable_value_sparse_layer_ids=[3, 4, 5, 6],
        device="cpu",
        start_layer=start_layer,
        end_layer=end_layer,
    )


class TestMiniMaxStateEntriesAcrossPipelineStages(CustomTestCase):
    """Bug regression: peers pair state entries by position, but a MiniMax PP
    stage registered its index-K and dense-KV entries only when it held such
    layers. A stage holding only dense layers listed dense KV first, where a
    decode holding every layer lists index K, and the decode refused the
    prefill at the handshake."""

    def test_every_stage_lists_the_decode_entries(self):
        decode = KVArgs()
        setup_state_kv_args(decode, _static_storage(_minimax_m3_stage(0, 7)))
        for stages in (((0, 3), (3, 7)), ((0, 2), (2, 5), (5, 7))):
            with self.subTest(stages=stages):
                wires = []
                for start, end in stages:
                    stage = KVArgs()
                    setup_state_kv_args(
                        stage, _static_storage(_minimax_m3_stage(start, end))
                    )
                    self.assertEqual(stage.state_types, decode.state_types)
                    wires.append(state_wire(stage))
                check_stage_state_wires(wires, state_wire(decode))


class TestMiniMaxFp8StagingAcrossPipelineStages(CustomTestCase):
    """Bug regression: SGLANG_DISAGG_STAGING_BUFFER found no K/V tensors to stage
    for a MiniMax FP8 pool, which failed the decode at startup and left a TP1
    prefill sending one small write per token, layer and head. A PP stage's
    staged slots (and its DSpark draft's) must pair with the decode's by
    layer id."""

    LAYERS = 8
    DRAFT_LAYERS = 2
    STAGES = ((0, 4), (4, 8))

    def _pool(self, start, end, kv_heads, dense_layers=()):
        layers = [i for i in range(self.LAYERS) if i not in dense_layers]
        return MiniMaxSparseKVPool(
            size=16,
            page_size=4,
            dtype=torch.float8_e4m3fn,
            head_num=kv_heads,
            head_dim=8,
            idx_head_dim=8,
            dense_layer_ids=list(dense_layers),
            sparse_layer_ids=layers,
            disable_value_sparse_layer_ids=layers,
            device="cpu",
            start_layer=start,
            end_layer=end,
        )

    def _staging(self, pool, draft_dtype=None):
        draft = None
        if draft_dtype is not None:
            draft = MHATokenToKVPool(
                size=16,
                page_size=4,
                dtype=draft_dtype,
                head_num=pool.head_num,
                head_dim=8,
                layer_num=self.DRAFT_LAYERS,
                device="cpu",
                enable_memory_saver=False,
            )
        num_draft_entries = 2 * self.DRAFT_LAYERS if draft is not None else 0
        kv_layer_ids = build_kv_layer_ids(
            token_to_kv_pool=pool,
            storage=_static_storage(pool),
            draft_token_to_kv_pool=draft,
            num_draft_entries=num_draft_entries,
            num_hidden_layers=self.LAYERS,
        )
        return build_staging_slot_metadata(
            kv_layer_ids=kv_layer_ids,
            num_draft_entries=num_draft_entries,
            kv_pool=pool,
            draft_kv_pool=draft,
        )

    def test_stage_slots_pair_with_the_decode(self):
        draft_ids = list(range(self.LAYERS, self.LAYERS + self.DRAFT_LAYERS))
        decode_ids = self._staging(
            self._pool(0, self.LAYERS, 1), draft_dtype=torch.float8_e4m3fn
        )[2]
        for start, end in self.STAGES:
            with self.subTest(start=start):
                has_draft = end == self.LAYERS  # the draft runs on the last stage
                stage = self._pool(start, end, 4)
                k_buffers, v_buffers, slot_ids = self._staging(
                    stage, draft_dtype=torch.float8_e4m3fn if has_draft else None
                )
                local = list(range(start, end)) + (draft_ids if has_draft else [])
                # Gather order: every K buffer, then every V buffer.
                self.assertEqual(slot_ids, local + local)
                self.assertEqual(
                    v_buffers[end - start - 1].data_ptr(),
                    stage.get_value_buffer(end - 1).data_ptr(),
                )
                pairs = build_transfer_entry_pairs(
                    slot_ids, decode_ids, len(slot_ids), len(decode_ids)
                )
                self.assertEqual(len(pairs), len(slot_ids))
                self.assertEqual(
                    [slot_ids[i] for i, _ in pairs], [decode_ids[j] for _, j in pairs]
                )

    def test_draft_owning_stage_without_sparse_layers_stages_the_draft(self):
        # The last stage holds only dense layers (which ride the state channel)
        # and the draft: its staged slots are the draft's, sized by the draft.
        dense = range(4, 8)
        draft_ids = list(range(self.LAYERS, self.LAYERS + self.DRAFT_LAYERS))
        decode_ids = self._staging(
            self._pool(0, self.LAYERS, 1, dense), draft_dtype=torch.float8_e4m3fn
        )[2]
        k_buffers, v_buffers, slot_ids = self._staging(
            self._pool(4, 8, 4, dense), draft_dtype=torch.float8_e4m3fn
        )
        self.assertEqual(slot_ids, draft_ids + draft_ids)
        self.assertEqual((len(k_buffers), len(v_buffers)), (2, 2))
        pairs = build_transfer_entry_pairs(
            slot_ids, decode_ids, len(slot_ids), len(decode_ids)
        )
        self.assertEqual(
            [slot_ids[i] for i, _ in pairs], [decode_ids[j] for _, j in pairs]
        )
        self.assertEqual(len(pairs), len(slot_ids))

    def test_draft_of_another_geometry_is_rejected(self):
        # The gather sizes every slot by the first buffer: a bf16 draft behind
        # the FP8 target K/V would be staged at half its size.
        with self.assertRaisesRegex(RuntimeError, "cannot stage this draft KV"):
            self._staging(self._pool(4, 8, 4), draft_dtype=torch.bfloat16)


if __name__ == "__main__":
    unittest.main()
