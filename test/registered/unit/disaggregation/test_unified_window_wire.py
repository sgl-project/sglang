"""PD peers carry each window sub-pool of a unified pool as a state entry of its
own; peers pair entries by position and refuse mismatched entries up front."""

import asyncio
import dataclasses
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.kv_canary.consts import RealKvHashMode
from sglang.kernels.ops.kv_canary.verify import CANARY_SLOT_BYTES
from sglang.srt.disaggregation.base.conn import KVArgs, StateType
from sglang.srt.disaggregation.common.conn import (
    CommonKVBootstrapServer,
    CommonKVManager,
    PrefillServerInfo,
)
from sglang.srt.disaggregation.utils import (
    PeerIncompatibilityError,
    align_state_indices,
    check_stage_state_wires,
    check_state_wire,
    setup_state_kv_args,
    state_indices_per_entry,
    state_wire,
)
from sglang.srt.kv_canary.config import CanaryConfig, CanaryMode
from sglang.srt.kv_canary.pd_labels import (
    label_state_entries,
    with_draft_labels,
)
from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind
from sglang.srt.kv_canary.storage.static import StaticCanaryStorage
from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
from sglang.srt.mem_cache.kv.decl import (
    MHAGeometry,
    Region,
    WindowLayers,
    kv_layer_decls,
)
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.srt.mem_cache.memory_pool import (
    MHATokenToKVPool,
    MLATokenToKVPool,
    ReqToTokenPool,
)
from sglang.srt.mem_cache.static_kv_storage import LabelStateEntry, kv_storage_of
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import setup_allocator_context

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_MHA = MHAGeometry(head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.bfloat16)
_WINDOWS = (16, 8, 4)


def _storage(windows):
    setup_allocator_context()
    decls = kv_layer_decls(
        full_layer_ids=(0,),
        full_geometry=_MHA,
        windows=[
            WindowLayers(layer_ids=(i + 1,), geometry=_MHA, window=w)
            for i, w in enumerate(windows)
        ],
    )
    plan = plan_kv_storage(decls, page_size=4)
    sized = size_plan(
        plan,
        KVSizingInputs(
            full_tokens=128,
            window_tokens=64,
            state_slots=0,
            max_running_requests=3,
            context_len=64,
            req_to_token_row_width=64,
            alignment=1,
        ),
    )
    ctx = UnifiedBuildContext(
        device="cpu",
        start_layer=0,
        end_layer=len(windows) + 1,
        enable_memory_saver=False,
        need_sort=False,
        max_num_reqs=3,
        lazy_compaction=True,
    )
    return build_kv_storage(plan, sized, ctx)


def _registered(windows):
    storage = _storage(windows)
    kv_args = KVArgs()
    setup_state_kv_args(kv_args, storage)
    return storage, kv_args


class TestUnifiedWindowWire(CustomTestCase):
    def test_each_window_entry_carries_its_own_pages(self):
        _, kv_args = _registered(_WINDOWS)
        swa = Mock(return_value="type payload")
        indices = state_indices_per_entry(
            kv_args,
            kv_args.state_types,
            {StateType.SWA: swa},
            lambda sub_pool: f"pages of {sub_pool}",
        )
        self.assertEqual(
            indices, [f"pages of {sub_pool}" for sub_pool in kv_args.state_sub_pools]
        )
        swa.assert_not_called()

        # A static pool's entries name no sub-pool: its type's payload.
        static = SimpleNamespace(
            state_types=[StateType.SWA, StateType.MAMBA], state_sub_pools=[None, None]
        )
        self.assertEqual(
            state_indices_per_entry(
                static, static.state_types, {StateType.SWA: swa}, lambda _: "unused"
            ),
            ["type payload", None],
        )

    def test_peers_with_other_entries_are_refused(self):
        _, prefill = _registered(_WINDOWS)
        # Peers list the same entries whatever order the model declares its
        # windows in.
        _, decode = _registered(_WINDOWS[::-1])
        self.assertEqual(state_wire(prefill), state_wire(decode))
        check_state_wire(state_wire(prefill), state_wire(decode))
        # A peer that does not report its entries is not checked.
        check_state_wire(None, state_wire(decode))
        _, one_window = _registered(_WINDOWS[:1])
        with self.assertRaisesRegex(RuntimeError, "PD state entry mismatch"):
            check_state_wire(state_wire(prefill), state_wire(one_window))


def _wire(tails, *, sub_pools=True):
    return [
        ["swa", name if sub_pools else None] + ([tail] if sub_pools else [])
        for name, tail in tails.items()
    ]


class _Request:
    def __init__(self, data=None, query=None):
        self._data = data
        self.query = query or {}

    async def json(self):
        return self._data


def _register(server, *, pp_rank, pp_size, wire, tp_rank=0, tp_size=1, **extra):
    return asyncio.run(
        server._handle_route_put(
            _Request(
                {
                    "attn_tp_size": tp_size,
                    "attn_tp_rank": tp_rank,
                    "attn_cp_size": 1,
                    "attn_cp_rank": 0,
                    "attn_dp_size": 1,
                    "attn_dp_rank": 0,
                    "pp_size": pp_size,
                    "pp_rank": pp_rank,
                    "system_dp_size": 1,
                    "system_dp_rank": 0,
                    "rank_ip": "127.0.0.1",
                    "rank_port": 1000 + pp_rank * tp_size + tp_rank,
                    "page_size": 4,
                    "kv_cache_dtype": "auto",
                    "state_wire": wire,
                    **extra,
                }
            )
        )
    )


def _route_response(server):
    return asyncio.run(
        server._handle_route_get(
            _Request(
                query={
                    "prefill_dp_rank": "-1",
                    "prefill_cp_rank": "-1",
                    "target_tp_rank": "-1",
                    "target_pp_rank": "-1",
                }
            )
        )
    )


def _served_info(server):
    response = _route_response(server)
    return PrefillServerInfo(**json.loads(response.text))


def _refused(test, reason):
    return test.assertRaisesRegex(PeerIncompatibilityError, reason)


class TestStaticLabelEntries(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.full, self.window, self.draft = (
            CanaryBand(
                kind=kind,
                labels=torch.zeros(slots, CANARY_SLOT_BYTES, dtype=torch.uint8),
                real_kv_sources=(),
                kv_token_id_vs_position_offset=offset,
            )
            for kind, slots, offset in (
                (PoolKind.FULL, 16, 0),
                (PoolKind.SWA, 8, 0),
                (PoolKind.FULL, 16, 1),
            )
        )
        self.config = CanaryConfig(
            mode=CanaryMode.RAISE,
            ring_capacity=16,
            sweep_interval=0,
            real_kv_hash_mode=RealKvHashMode.NONE,
            enable_write_input_assert=False,
            enable_verify_token_assert=True,
            stats_print_every_n_steps=0,
        )
        self.key = "kv_canary.v2.none"

    def test_paged_label_regions_use_one_item_per_kv_page(self):
        def region(labels, page_size=4):
            band = CanaryBand(
                kind=PoolKind.FULL,
                labels=labels,
                real_kv_sources=(),
                kv_token_id_vs_position_offset=0,
            )
            return label_state_entries(
                (band,), page_size=page_size, hash_mode=RealKvHashMode.NONE
            )[0].region

        flat = self.full.labels
        paged = flat.view(4, 4, CANARY_SLOT_BYTES)
        self.assertEqual(region(paged).item_lens, (4 * CANARY_SLOT_BYTES,))
        self.assertEqual(region(paged).lens, region(flat).lens)
        with self.assertRaisesRegex(ValueError, "page size"):
            region(paged, 8)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            region(paged[::2])

    def test_label_format_describes_which_bytes_are_checked(self):
        setup_allocator_context()
        args = dict(
            size=16,
            page_size=4,
            layer_num=1,
            dtype=torch.bfloat16,
            device="cpu",
            enable_memory_saver=False,
        )

        def mla():
            return MLATokenToKVPool(**args, kv_lora_rank=64, qk_rope_head_dim=32)

        def mha():
            return MHATokenToKVPool(**args, head_num=1, head_dim=16)

        def registered(target, draft, mode, fold_v):
            config = dataclasses.replace(
                self.config, real_kv_hash_mode=mode, fold_v_into_fingerprint=fold_v
            )

            def entries(pool, offset):
                storage = StaticCanaryStorage.attach(
                    pool=pool,
                    config=config,
                    device=torch.device("cpu"),
                    kv_token_id_vs_position_offset=offset,
                )
                return label_state_entries(storage.bands(), page_size=4, hash_mode=mode)

            pool = target()
            draft_pool = draft() if draft else None
            labels = entries(pool, 0)
            if draft_pool is not None:
                labels = with_draft_labels(labels, entries(draft_pool, 1))
            alloc = SimpleNamespace(storage=None, state=None, get_kvcache=lambda: pool)
            table = ReqToTokenPool(
                size=1, row_width=16, device="cpu", enable_memory_saver=False
            )
            storage = kv_storage_of(table, alloc)
            storage.bind_label_entries(labels)
            kv_args = KVArgs()
            setup_state_kv_args(kv_args, storage, draft_pool)
            return kv_args

        def wire(*args):
            return state_wire(registered(*args))

        for mode in RealKvHashMode:
            for target, draft, uses_mha in (
                (mla, None, False),
                (mla, mla, False),
                (mha, None, True),
                (mha, mha, True),
                (mla, mha, True),
                (mha, mla, True),
            ):
                with self.subTest(mode=mode, target=target.__name__, draft=draft):
                    kv_args = registered(target, draft, mode, False)
                    off = state_wire(kv_args)
                    on = wire(target, draft, mode, True)
                    # K-only MHA drafts and MLA drafts share a key, but only
                    # the latter hold the same rows on every rank.
                    decode = SimpleNamespace(
                        attn_tp_size=1,
                        pp_size=1,
                        pp_rank=0,
                        kv_args=kv_args,
                    )
                    peer = SimpleNamespace(attn_tp_size=1, pp_size=1, state_wire=off)
                    check = CommonKVManager._check_prefill_canary_labels
                    check(decode, peer)
                    peer.attn_tp_size = 2
                    if mode is RealKvHashMode.NONE or not uses_mha:
                        check_state_wire(off, on)
                        check(decode, peer)
                    else:
                        with _refused(self, "KV canary labels"):
                            check_state_wire(off, on)
                        with _refused(self, "--kv-canary-real-data none"):
                            check(decode, peer)
            if mode is not RealKvHashMode.NONE:
                key = f"kv_canary.v2.{mode.name.lower()}"
                self.assertEqual(
                    wire(mla, None, mode, True), [["kv_canary", key + ".k"]]
                )
                self.assertEqual(
                    wire(mha, None, mode, True), [["kv_canary", key + ".kv"]]
                )
                with _refused(self, "KV canary labels"):
                    check_state_wire(
                        wire(mla, mha, mode, True), wire(mha, mla, mode, True)
                    )

    def test_regions_keep_band_order_and_draft_pages_across_request_tables(self):
        target = label_state_entries(
            (self.full, self.window), page_size=4, hash_mode=RealKvHashMode.NONE
        )
        draft = label_state_entries(
            (self.draft,), page_size=4, hash_mode=RealKvHashMode.NONE
        )
        merged = with_draft_labels(target, draft)

        def request_table():
            return ReqToTokenPool(
                size=4, row_width=8, device="cpu", enable_memory_saver=False
            )

        setup_allocator_context()
        pool = MHATokenToKVPool(
            size=12,
            page_size=4,
            dtype=torch.bfloat16,
            head_num=1,
            head_dim=8,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
        allocator = SimpleNamespace(storage=None, state=None, get_kvcache=lambda: pool)
        storage = kv_storage_of(request_table(), allocator)
        self.assertFalse(storage.wire_entries())
        storage.bind_label_entries(target)
        self.assertEqual(len(storage.wire_entries()), 2)
        storage.bind_label_entries(merged)
        self.assertEqual(
            storage.entry_wire_key(storage.wire_entries()[0]), self.key + "+draft"
        )
        storage = kv_storage_of(request_table(), allocator)
        full, window = storage.wire_entries()
        self.assertEqual(full.state_type, StateType.KV_CANARY)
        self.assertEqual(window.state_type, StateType.KV_CANARY_SWA)
        self.assertEqual(storage.entry_wire_key(full), self.key + "+draft")
        self.assertEqual(storage.entry_wire_key(window), self.key)
        for entry, bands in ((full, (self.full, self.draft)), (window, (self.window,))):
            region = storage.regions(entry.sub_pool)
            self.assertEqual(region.ptrs, tuple(b.labels.data_ptr() for b in bands))
            self.assertEqual(region.lens, tuple(b.labels.nbytes for b in bands))
            self.assertEqual(region.item_lens, (4 * CANARY_SLOT_BYTES,) * len(bands))

    def test_draft_labels_need_one_compatible_full_target(self):
        target = label_state_entries(
            (self.full, self.window), page_size=4, hash_mode=RealKvHashMode.NONE
        )
        draft = label_state_entries(
            (self.draft,), page_size=4, hash_mode=RealKvHashMode.NONE
        )
        self.assertEqual(with_draft_labels(target, ()), target)
        for entries, extra, reason in (
            (target[1:], draft, "full-band target"),
            (target, target[1:], "window labels"),
            (target, draft + draft, "one full-band draft"),
            (
                target,
                label_state_entries(
                    (self.draft,), page_size=4, hash_mode=RealKvHashMode.ALL
                ),
                "formats",
            ),
            (
                target,
                label_state_entries(
                    (self.draft,), page_size=8, hash_mode=RealKvHashMode.NONE
                ),
                "page sizes",
            ),
        ):
            with (
                self.subTest(reason=reason),
                self.assertRaisesRegex(ValueError, reason),
            ):
                with_draft_labels(entries, extra)

    def test_paired_peers_select_identical_logical_label_pages_from_single_declaration(
        self,
    ):
        """Different page IDs must transfer the same suffix and retained window."""
        from sglang.srt.disaggregation.decode import DecodePreallocQueue
        from sglang.srt.disaggregation.prefill import _send_state_indices
        from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool

        setup_allocator_context()
        page_size = 16
        window_size = 256
        max_tokens = 1056  # 66 pages

        def make_peer(
            *, full_page_offset: int, swa_page_offset: int, req_pool_idx: int
        ):
            num_pages = 320
            num_slots = num_pages * page_size
            req_to_token_pool = ReqToTokenPool(
                size=4, row_width=max_tokens, device="cpu", enable_memory_saver=False
            )
            full_to_swa = torch.zeros(num_slots, dtype=torch.int64)
            pos = torch.arange(max_tokens)
            pages, offsets = pos // page_size, pos % page_size
            full = (full_page_offset + pages * 2) * page_size + offsets
            swa = (swa_page_offset + pages * 3) * page_size + offsets
            req_to_token_pool.req_to_token[req_pool_idx] = full
            full_to_swa[full] = swa

            pool = MHATokenToKVPool(
                size=page_size * 4,
                page_size=page_size,
                dtype=torch.bfloat16,
                head_num=1,
                head_dim=8,
                layer_num=1,
                device="cpu",
                enable_memory_saver=False,
            )

            pool.request_window = None

            allocator = SimpleNamespace(
                storage=None,
                state=None,
                page_size=page_size,
                get_kvcache=lambda: pool,
                window_pool_names=lambda: (BaseSWAKVPool.WINDOW_SUB_POOL,),
                translate_kv_indices_for_transfer=lambda tokens: tokens,
                translate_swa_indices_for_transfer=lambda tokens: full_to_swa[
                    tokens.long()
                ],
            )
            storage = kv_storage_of(req_to_token_pool, allocator)
            storage.bind_window_retention(window_size, reaches=None)

            bands = tuple(
                CanaryBand(
                    kind=kind,
                    labels=torch.zeros(num_slots, CANARY_SLOT_BYTES, dtype=torch.uint8),
                    real_kv_sources=(),
                    kv_token_id_vs_position_offset=0,
                    sub_pool=name,
                )
                for kind, name in (
                    (PoolKind.FULL, None),
                    (PoolKind.SWA, BaseSWAKVPool.WINDOW_SUB_POOL),
                )
            )
            storage.bind_label_entries(
                label_state_entries(
                    bands, page_size=page_size, hash_mode=RealKvHashMode.NONE
                )
            )
            kv_args = KVArgs()
            setup_state_kv_args(kv_args, storage)
            return SimpleNamespace(
                req_to_token_pool=req_to_token_pool,
                token_to_kv_pool_allocator=allocator,
                token_to_kv_pool=pool,
                kv_manager=SimpleNamespace(kv_args=kv_args),
                req=SimpleNamespace(kv=SimpleNamespace(req_pool_idx=req_pool_idx)),
                slots=(full, swa),
                labels=tuple(band.labels for band in bands),
            )

        prefill = make_peer(full_page_offset=10, swa_page_offset=5, req_pool_idx=0)
        decode = make_peer(full_page_offset=120, swa_page_offset=90, req_pool_idx=2)

        prefill.disagg_prefill_bootstrap_queue = SimpleNamespace(
            kv_manager=prefill.kv_manager
        )
        for peer in (prefill, decode):
            self.assertEqual(
                state_wire(peer.kv_manager.kv_args),
                [["kv_canary", self.key], ["kv_canary_swa", self.key]],
            )

        # First full and window page in logical token coordinates, then page counts.
        for length, prefix, window_start, counts in (
            (1024, 512, 768, (32, 16)),
            (1024, 0, 768, (64, 16)),
            (1030, 512, 768, (33, 17)),  # Last page has only six live tokens.
            (1024, 1024, 1024, (0, 0)),
        ):
            prefill.req.disagg_decode_prefix_len = prefix
            prefill.req.extend_end = length
            prefill.req.origin_input_ids = range(length)
            _, sends, _ = _send_state_indices(prefill, prefill.req, host_indices=False)
            receives = DecodePreallocQueue.state_transfer_payloads(
                decode, decode.req, total_prefix_len=prefix, seq_len=length
            )
            for i, start in enumerate((prefix, window_start)):
                with self.subTest(length=length, prefix=prefix, band=i):
                    for peer, ids in ((prefill, sends[i]), (decode, receives[i])):
                        expected = peer.slots[i][start:length:page_size] // page_size
                        self.assertEqual(len(ids), counts[i])
                        self.assertEqual(ids.tolist(), expected.tolist())

                    # Stamp each logical position, copy whole pages, and compare
                    # all live rows, including the untouched prefix.
                    src, dst = prefill.labels[i], decode.labels[i]
                    tokens = (
                        torch.arange(length, dtype=torch.int32)
                        .view(torch.uint8)
                        .reshape(length, 4)
                    )
                    src[prefill.slots[i][:length], :4] = tokens
                    dst.fill_(0xAA)
                    src_pages = src.view(-1, page_size, CANARY_SLOT_BYTES)
                    dst_pages = dst.view_as(src_pages)
                    dst_pages[receives[i]] = src_pages[sends[i]]
                    tokens[:start] = 0xAA
                    torch.testing.assert_close(
                        dst[decode.slots[i][:length], :4], tokens
                    )


class TestStateEntryAgreement(CustomTestCase):
    def _register_stages(self, stage_wires):
        server = CommonKVBootstrapServer("127.0.0.1", 0)
        for pp_rank, wire in enumerate(stage_wires):
            self.assertEqual(
                _register(server, pp_rank=pp_rank, pp_size=2, wire=wire).status, 200
            )
        info = _served_info(server)
        return server, info

    def test_a_prefill_keeping_more_of_a_window_pairs(self):
        decode = _wire({"window_16": 16, "window_8": 8})
        check_state_wire(_wire({"window_16": 16, "window_8": 13}), decode)
        with self.assertRaisesRegex(RuntimeError, "shorter window tail"):
            check_state_wire(decode, _wire({"window_16": 16, "window_8": 13}))

    def test_unified_and_separate_pools_do_not_pair(self):
        unified = _wire({"window_16": 16})
        separate = _wire({"swa": None}, sub_pools=False)
        for prefill, decode in ((unified, separate), (separate, unified)):
            with self.assertRaisesRegex(RuntimeError, "mixed pool kinds"):
                check_state_wire(prefill, decode)

    def test_a_draft_ring_on_one_side_names_the_ring(self):
        storage = _wire({"window_16": 16})
        with_ring = storage + [["draft_ring", None], ["request_row", None]]
        for prefill, decode, role in (
            (with_ring, storage, "prefill"),
            (storage, with_ring, "decode"),
        ):
            with self.assertRaisesRegex(
                RuntimeError,
                f"only the {role} server registers a DFLASH draft KV ring.*"
                f"SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=0 on the {role} server",
            ):
                check_state_wire(prefill, decode)
        # Any other difference keeps the generic message.
        with self.assertRaisesRegex(RuntimeError, "Both servers must hold"):
            check_state_wire(with_ring, _wire({"window_8": 8}))

    def test_named_window_and_labels_keep_the_same_suffix(self):
        args = SimpleNamespace(
            state_types=[
                StateType.SWA,
                StateType.KV_CANARY_SWA,
                StateType.KV_CANARY_SWA,
            ],
            state_sub_pools=["swa_0", "swa_0", None],
        )
        self.assertEqual(
            align_state_indices(args, [[1, 2, 3]] * 3, [[0, 0]] * 3),
            [[2, 3], [2, 3], [1, 2, 3]],
        )

    def test_prefill_sends_the_tail_its_decode_keeps(self):
        kv_args = SimpleNamespace(
            state_types=[StateType.SWA, StateType.SWA, StateType.SWA],
            state_sub_pools=["window_16", "window_8", None],
        )
        aligned = align_state_indices(
            kv_args,
            [[1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 11, 12]],
            [[0, 0, 0, 0], [0, 0, 0], [0, 0]],
        )
        # A sub-pool window keeps its newest pages; a static pool's entry is unchanged.
        self.assertEqual(aligned, [[1, 2, 3, 4], [7, 8, 9], [10, 11, 12]])

    def test_bootstrap_compares_each_pipeline_stage(self):
        stage_wires = [
            _wire({"window_16": 16, "window_8": 8}),
            _wire({"window_16": 16}),
        ]
        server, info = self._register_stages(stage_wires)
        self.assertIsNone(info.state_wire)
        self.assertEqual(info.state_wires, stage_wires)

        def decode(pp_rank, wire, pp_size=2):
            return SimpleNamespace(
                pp_size=pp_size,
                pp_rank=pp_rank,
                kv_args=SimpleNamespace(
                    state_types=["swa"] * len(wire),
                    state_sub_pools=[entry[1] for entry in wire],
                    state_wire_keys=[entry[1] for entry in wire],
                    state_window_tails=[entry[2] for entry in wire],
                ),
            )

        for pp_rank, wire in enumerate(stage_wires):
            CommonKVManager._check_prefill_state_entries(decode(pp_rank, wire), info)
        with self.assertRaisesRegex(RuntimeError, "PD state entry mismatch"):
            CommonKVManager._check_prefill_state_entries(
                decode(1, stage_wires[0]), info
            )

    def test_a_one_stage_decode_compares_every_prefill_stage(self):
        """BUG REGRESSION. A one-stage decode must compare every stage of a
        prefill whose stages register different entries, refusing misordered ones."""
        decode_wire = [["mamba", "mamba"]] + _wire({"window_32": 32, "window_4": 4})
        stage_wires = [
            [["mamba", "mamba"]] + _wire({"window_4": 4, "window_32": 32}),
            decode_wire,
        ]
        server, info = self._register_stages(stage_wires)
        self.assertIsNone(info.state_wire)

        def decode(wire):
            return SimpleNamespace(
                pp_size=1,
                pp_rank=0,
                kv_args=SimpleNamespace(
                    state_types=[entry[0] for entry in wire],
                    state_sub_pools=[entry[1] for entry in wire],
                    state_wire_keys=[entry[1] for entry in wire],
                    state_window_tails=[
                        entry[2] if len(entry) > 2 else None for entry in wire
                    ],
                ),
            )

        with self.assertRaisesRegex(RuntimeError, "PD state entry mismatch"):
            CommonKVManager._check_prefill_state_entries(decode(decode_wire), info)
        # Stages that differ but each pair with the decode pass: one keeps
        # more of a window than the decode does.
        longer = [["mamba", "mamba"]] + _wire({"window_32": 32, "window_4": 8})
        server = CommonKVBootstrapServer("127.0.0.1", 0)
        for pp_rank, wire in enumerate([decode_wire, longer]):
            _register(server, pp_rank=pp_rank, pp_size=2, wire=wire)
        info = _served_info(server)
        self.assertEqual(info.state_wires, [decode_wire, longer])
        CommonKVManager._check_prefill_state_entries(decode(decode_wire), info)

    def test_a_stage_without_trailing_state_pairs_with_a_one_stage_decode(self):
        """BUG REGRESSION. A prefill stage registering only a leading subset of
        the decode's entries (its own layers' state) must still pair."""
        decode_wire = [["swa", None], ["c128_state", None]]
        stage_wires = [[["swa", None]], decode_wire]
        server, info = self._register_stages(stage_wires)
        self.assertEqual(info.state_wires, stage_wires)

        def decode(wire):
            return SimpleNamespace(
                pp_size=1,
                pp_rank=0,
                kv_args=SimpleNamespace(
                    state_types=[entry[0] for entry in wire],
                    state_wire_keys=[None] * len(wire),
                    state_window_tails=[None] * len(wire),
                ),
            )

        CommonKVManager._check_prefill_state_entries(decode(decode_wire), info)
        # Leading entries only: a stage's entry out of position is refused,
        # and so are stages that together miss a decode entry.
        with self.assertRaisesRegex(RuntimeError, "PD state entry mismatch"):
            check_stage_state_wires([[["c128_state", None]], decode_wire], decode_wire)
        with self.assertRaisesRegex(RuntimeError, "no stage registers"):
            check_stage_state_wires([[["swa", None]]] * 2, decode_wire)
        # A stage not registered yet leaves the coverage to be judged later.
        check_stage_state_wires([[["swa", None]], None], decode_wire)

    def test_canary_labels_pair_only_with_the_same_format(self):
        """A peer writing or checking labels another way would report every row
        it receives; one without labels, or with another label format or
        fingerprint recipe, is refused as a canary mismatch, from either side."""
        labels = [["kv_canary", "fmt.partial"], ["kv_canary_swa", "fmt.partial"]]
        ours = [["swa", None], *labels]
        check_state_wire(ours, ours)
        other_recipe = [["swa", None]] + [[t, "fmt.all"] for t, _ in labels]
        for theirs in ([["swa", None]], other_recipe):
            for prefill, decode in ((theirs, ours), (ours, theirs)):
                with self.subTest(prefill=prefill, decode=decode):
                    with _refused(self, "KV canary labels"):
                        check_state_wire(prefill, decode)

    def test_canary_labels_need_a_prefill_that_registers_them(self):
        """A peer without a wire is fine only if decode needs no labels."""
        decode = SimpleNamespace(
            attn_tp_size=1,
            pp_size=1,
            pp_rank=0,
            kv_args=SimpleNamespace(
                state_types=[StateType.KV_CANARY],
                state_wire_keys=["kv_canary.v2.partial.k"],
            ),
        )
        info = SimpleNamespace(
            attn_tp_size=1, pp_size=1, state_wire=None, state_wires=None
        )
        check = CommonKVManager._check_prefill_canary_labels
        with _refused(self, "registers no canary labels"):
            check(decode, info)
        info.pp_size = 2
        with _refused(self, "same PP size"):
            check(decode, info)
        info.pp_size = 1
        decode.kv_args = SimpleNamespace(state_types=[])
        check(decode, info)

    def test_canary_labels_need_the_stage_a_decode_rank_pairs_with(self):
        """Stage 0 matching cannot compensate for missing or wrong labels on stage 1."""
        decode = SimpleNamespace(
            attn_tp_size=1,
            pp_size=2,
            pp_rank=1,
            kv_args=SimpleNamespace(
                state_types=["swa", "kv_canary"], state_wire_keys=[None, "fmt.partial"]
            ),
        )
        wire = state_wire(decode.kv_args)
        stage0 = [*wire, ["c128_state", None]]
        info = SimpleNamespace(attn_tp_size=1, pp_size=2, state_wire=None)

        def check(wires):
            info.state_wires = wires
            CommonKVManager._check_prefill_state_entries(decode, info)
            CommonKVManager._check_prefill_canary_labels(decode, info)

        for wires in ([stage0], [stage0, None]):
            with (
                self.subTest(wires=wires),
                _refused(self, "registers no canary labels"),
            ):
                check(wires)
        for stage1 in ([["swa", None]], [["swa", None], ["kv_canary", "fmt.all"]]):
            with self.subTest(stage1=stage1), _refused(self, "KV canary labels"):
                check([stage0, stage1])
        check([stage0, wire])

    def test_a_draft_s_labels_pair_only_with_a_draft_s(self):
        """The extra draft rows must be present on both peers."""

        def entry(ptr):
            return LabelStateEntry(
                state_type=StateType.KV_CANARY,
                region=Region(ptrs=(ptr,), lens=(64,), item_lens=(32,)),
                wire_key="kv_canary.v2.partial.k",
            )

        full, draft = entry(1), entry(2)
        (merged,) = with_draft_labels((full,), (draft,))
        target = [[full.state_type.value, full.wire_key]]
        combined = [[merged.state_type.value, merged.wire_key]]
        for prefill, decode in ((target, combined), (combined, target)):
            with self.subTest(prefill=prefill), _refused(self, "KV canary labels"):
                check_state_wire(prefill, decode)

    def test_equal_length_canary_mismatch_does_not_misreport_unified_memory(self):
        """A static canary entry has a non-None wire key, which must report a
        canary mismatch rather than a unified-vs-static pool mismatch."""
        with _refused(self, "KV canary labels"):
            check_state_wire([["swa", None]], [["kv_canary", "kv_canary.v2.partial.k"]])
        # Matching canary labels still detect a real unified-vs-static mismatch.
        with self.assertRaisesRegex(RuntimeError, "mixed pool kinds"):
            check_state_wire(
                [["swa", None], ["kv_canary", "kv_canary.v2.partial.k"]],
                [["swa", "window_16"], ["kv_canary", "kv_canary.v2.partial.k"]],
            )

    def test_labels_alike_rejects_malformed_wire_keys_even_for_mla(self):
        from sglang.srt.kv_canary.pd_labels import labels_alike_on_every_rank

        for bad in (
            "kv_canary.v1.none",
            "kv_canary.v3.partial.k",
            "kv_canary.v2.partial",
            "kv_canary.v2.none+draft+draft",
            "kv_canary.v2.none.extra",
            "kv_canary.v2.partial.k.v",
            "other.none",
        ):
            with self.subTest(key=bad):
                self.assertFalse(labels_alike_on_every_rank(bad, replicated_rows=False))
                self.assertFalse(labels_alike_on_every_rank(bad, replicated_rows=True))

    def test_ranks_of_one_stage_must_agree(self):
        server = CommonKVBootstrapServer("127.0.0.1", 0)
        self.assertEqual(
            _register(
                server, pp_rank=0, pp_size=1, wire=_wire({"window_16": 16}), tp_size=2
            ).status,
            200,
        )
        response = _register(
            server,
            pp_rank=0,
            pp_size=1,
            wire=_wire({"window_16": 13}),
            tp_rank=1,
            tp_size=2,
        )
        self.assertEqual(response.status, 400)
        self.assertIn("one pipeline stage", response.text)

    def test_a_dense_prefill_answers_as_before_state_entries(self):
        """BUG REGRESSION. A prefill without state entries must answer only the
        fields a decode that predates state entries can read."""
        fields = {field.name for field in dataclasses.fields(PrefillServerInfo)}
        older = fields - {"state_wire", "state_wires"}
        for wire in ([], None):
            with self.subTest(wire=wire):
                server = CommonKVBootstrapServer("127.0.0.1", 0)
                self.assertEqual(
                    _register(server, pp_rank=0, pp_size=1, wire=wire).status, 200
                )
                response = _route_response(server)
                self.assertLessEqual(set(json.loads(response.text)), older)

    def test_bootstrap_merges_spec_ring_layout_across_pp_stages(self):
        ring_wire = [["draft_ring", None], ["request_row", None]]
        active = {"draft_ring": {"paged": True, "rows_per_req": 2176}}
        other = {"draft_ring": {"paged": True, "rows_per_req": 2240}}
        with patch.object(CommonKVBootstrapServer, "run"):
            for order in ((None, active), (active, None), (None, {})):
                with self.subTest(order=order):
                    server = CommonKVBootstrapServer("127.0.0.1", 0)
                    for pp_rank, layout in enumerate(order):
                        extra = (
                            {"spec_ring_layout": layout} if layout is not None else {}
                        )
                        self.assertEqual(
                            _register(
                                server,
                                pp_rank=pp_rank,
                                pp_size=2,
                                wire=ring_wire,
                                **extra,
                            ).status,
                            200,
                        )
                    info = _served_info(server)
                    expected = {} if order == (None, {}) else active
                    self.assertEqual(info.spec_ring_layout, expected)
                    self.assertEqual(info.state_wire, ring_wire)
                    self.assertIsNone(info.state_wires)

            server = CommonKVBootstrapServer("127.0.0.1", 0)
            self.assertEqual(
                _register(
                    server,
                    pp_rank=0,
                    pp_size=2,
                    wire=ring_wire,
                    spec_ring_layout=active,
                ).status,
                200,
            )
            conflict = _register(
                server, pp_rank=1, pp_size=2, wire=ring_wire, spec_ring_layout=other
            )
            self.assertEqual(conflict.status, 400)
            self.assertIn("Speculative ring layout differs", conflict.text)
            self.assertFalse(server._is_ready())


if __name__ == "__main__":
    unittest.main()
