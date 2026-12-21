"""PD peers carry each window sub-pool of a unified pool as a state entry of its
own; peers pair entries by position and refuse mismatched entries up front."""

import asyncio
import dataclasses
import json
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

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
    label_wire_key,
    with_draft_labels,
)
from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind
from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
from sglang.srt.mem_cache.kv.decl import (
    MHAGeometry,
    Region,
    WindowLayers,
    kv_layer_decls,
)
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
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


def _register(server, *, pp_rank, pp_size, wire, tp_rank=0, tp_size=1):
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


@contextmanager
def _refused(test, reason):
    """The block raises the decode's refusal of that prefill, matching ``reason``."""
    with test.assertRaisesRegex(RuntimeError, reason):
        yield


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
        self.key = label_wire_key(self.config)

    def test_paged_label_regions_use_one_item_per_kv_page(self):
        def region(labels, page_size=4):
            band = CanaryBand(
                kind=PoolKind.FULL,
                labels=labels,
                real_kv_sources=(),
                kv_token_id_vs_position_offset=0,
            )
            return label_state_entries((band,), page_size=page_size, wire_key=self.key)[
                0
            ].region

        flat = self.full.labels
        paged = flat.view(4, 4, CANARY_SLOT_BYTES)
        self.assertEqual(region(paged).item_lens, (4 * CANARY_SLOT_BYTES,))
        self.assertEqual(region(paged).lens, region(flat).lens)
        with self.assertRaisesRegex(ValueError, "page size"):
            region(paged, 8)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            region(paged[::2])

    def test_label_format_describes_which_bytes_are_checked(self):
        for mode in RealKvHashMode:
            for fold_v in (False, True):
                config = dataclasses.replace(
                    self.config,
                    real_kv_hash_mode=mode,
                    fold_v_into_fingerprint=fold_v,
                )
                suffix = (
                    "" if mode is RealKvHashMode.NONE else (".kv" if fold_v else ".k")
                )
                self.assertEqual(
                    label_wire_key(config), f"kv_canary.v2.{mode.name.lower()}{suffix}"
                )

    def test_regions_keep_band_order_and_draft_pages_across_request_tables(self):
        target = label_state_entries(
            (self.full, self.window), page_size=4, wire_key=self.key
        )
        draft = label_state_entries((self.draft,), page_size=4, wire_key=self.key)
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
            (self.full, self.window), page_size=4, wire_key=self.key
        )
        draft = label_state_entries((self.draft,), page_size=4, wire_key=self.key)
        self.assertEqual(with_draft_labels(target, ()), target)
        for entries, extra, reason in (
            (target[1:], draft, "full-band target"),
            (target, target[1:], "window labels"),
            (target, draft + draft, "one full-band draft"),
            (
                target,
                label_state_entries((self.draft,), page_size=4, wire_key="other"),
                "formats",
            ),
            (
                target,
                label_state_entries((self.draft,), page_size=8, wire_key=self.key),
                "page sizes",
            ),
        ):
            with (
                self.subTest(reason=reason),
                self.assertRaisesRegex(ValueError, reason),
            ):
                with_draft_labels(entries, extra)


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
        """A dense prefill without labels registers no state entries and sends
        no state wire, which the entry check accepts; a decode checking labels
        refuses it, and a prefill on another PP size, whose labels cover other
        layers. Across attention TP sizes a decode rank takes one prefill rank's
        labels, so only labels every rank writes alike pair: identity only, or
        a fingerprint of MLA latent rows, which every rank holds whole."""
        partial = "kv_canary.v2.partial.k"
        identity = "kv_canary.v2.none"

        def decode(state_types, *, key=partial, mla=False):
            return SimpleNamespace(
                attn_tp_size=1,
                pp_size=1,
                pp_rank=0,
                is_mla_backend=mla,
                is_hybrid_mla_backend=False,
                kv_args=SimpleNamespace(
                    state_types=state_types,
                    state_wire_keys=[key] * len(state_types),
                    state_window_tails=[None] * len(state_types),
                ),
            )

        stateless = PrefillServerInfo(
            attn_tp_size=1,
            attn_cp_size=1,
            dp_size=1,
            pp_size=1,
            page_size=4,
            kv_cache_dtype="auto",
            follow_bootstrap_room=True,
        )
        with_labels = dataclasses.replace(
            stateless, state_wire=[["kv_canary", partial]]
        )
        other_tp = dataclasses.replace(with_labels, attn_tp_size=2)
        check = CommonKVManager._check_prefill_canary_labels
        with _refused(self, "registers no canary labels"):
            check(decode(["kv_canary"]), stateless)
        with _refused(self, "same PP size"):
            check(decode(["kv_canary"]), dataclasses.replace(with_labels, pp_size=2))
        with _refused(self, "--kv-canary-real-data none"):
            check(decode(["kv_canary"]), other_tp)
        check(
            decode(["kv_canary"], key=identity),
            dataclasses.replace(other_tp, state_wire=[["kv_canary", identity]]),
        )
        check(decode(["kv_canary"], mla=True), other_tp)
        check(decode(["kv_canary"]), with_labels)
        check(decode([]), stateless)

    def test_canary_labels_need_the_stage_a_decode_rank_pairs_with(self):
        """Stages that register different entries send one wire per stage, and
        the entry check passes a stage that registered none. The stage a decode
        rank receives from must hold the decode's own label entries: one with
        no labels, or with labels of another format, is refused."""
        decode = SimpleNamespace(
            attn_tp_size=1,
            pp_size=2,
            pp_rank=1,
            is_mla_backend=False,
            is_hybrid_mla_backend=False,
            kv_args=SimpleNamespace(
                state_types=["swa", "kv_canary"],
                state_wire_keys=[None, "fmt.partial"],
                state_window_tails=[None, None],
            ),
        )
        info = PrefillServerInfo(
            attn_tp_size=1,
            attn_cp_size=1,
            dp_size=1,
            pp_size=2,
            page_size=4,
            kv_cache_dtype="auto",
            follow_bootstrap_room=True,
        )
        # Stage 0 registers one more entry, so the stages differ.
        stage0 = [["swa", None], ["kv_canary", "fmt.partial"], ["c128_state", None]]
        check = CommonKVManager._check_prefill_canary_labels
        for stage1, error in (
            (None, "registers no canary labels"),
            ([["swa", None]], "registers no canary labels"),
            ([["swa", None], ["kv_canary", "fmt.all"]], "registers canary labels"),
        ):
            with self.subTest(stage1=stage1):
                with _refused(self, error):
                    check(
                        decode, dataclasses.replace(info, state_wires=[stage0, stage1])
                    )
        with _refused(self, "registers no canary labels"):
            check(decode, dataclasses.replace(info, state_wires=[stage0]))
        check(
            decode,
            dataclasses.replace(
                info,
                state_wires=[stage0, [["swa", None], ["kv_canary", "fmt.partial"]]],
            ),
        )

    def test_a_draft_s_labels_pair_only_with_a_draft_s(self):
        """Under PD an EAGLE draft's label rows ride after the target's in the
        full band's component. A peer whose component holds the target's rows
        alone is refused, from either side; the merged key still names the
        fingerprint recipe, so identity-only labels pair across TP sizes."""

        def wire(key, *, draft):
            def entry(ptr):
                return LabelStateEntry(
                    state_type=StateType.KV_CANARY,
                    region=Region(ptrs=(ptr,), lens=(64,), item_lens=(32,)),
                    wire_key=key,
                )

            entries = (entry(1),)
            if draft:
                entries = with_draft_labels(entries, (entry(2),))
            return [[entry.state_type.value, entry.wire_key] for entry in entries]

        def decode(wire):
            return SimpleNamespace(
                attn_tp_size=1,
                pp_size=1,
                pp_rank=0,
                is_mla_backend=False,
                is_hybrid_mla_backend=False,
                kv_args=SimpleNamespace(
                    state_types=[state_type for state_type, _ in wire],
                    state_wire_keys=[key for _, key in wire],
                    state_window_tails=[None] * len(wire),
                ),
            )

        info = PrefillServerInfo(
            attn_tp_size=1,
            attn_cp_size=1,
            dp_size=1,
            pp_size=1,
            page_size=4,
            kv_cache_dtype="auto",
            follow_bootstrap_room=True,
        )
        check = CommonKVManager._check_prefill_canary_labels
        partial = "kv_canary.v2.partial.k"
        target_only = wire(partial, draft=False)
        with_draft = wire(partial, draft=True)
        check_state_wire(with_draft, with_draft)
        check(decode(with_draft), dataclasses.replace(info, state_wire=with_draft))
        for prefill, ours in ((target_only, with_draft), (with_draft, target_only)):
            with self.subTest(prefill=prefill, decode=ours):
                with _refused(self, "KV canary labels"):
                    check_state_wire(prefill, ours)
                with _refused(self, "registers canary labels"):
                    check(decode(ours), dataclasses.replace(info, state_wire=prefill))
        other_tp = dataclasses.replace(info, attn_tp_size=2)
        with _refused(self, "--kv-canary-real-data none"):
            check(
                decode(with_draft), dataclasses.replace(other_tp, state_wire=with_draft)
            )
        identity = wire("kv_canary.v2.none", draft=True)
        check(decode(identity), dataclasses.replace(other_tp, state_wire=identity))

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


if __name__ == "__main__":
    unittest.main()
