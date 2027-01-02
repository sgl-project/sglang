"""The EAGLE/NEXTN draft's DSA index cache and kpool tail of a hybrid DSA pool
(e.g. GLM-5.3-Flash) register behind the target's, in the same components."""

import json
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.disaggregation import utils
from sglang.srt.disaggregation.base.conn import KVArgs, StateType
from sglang.srt.disaggregation.utils import (
    check_spec_ring_layout,
    draft_kv_ring_row_pairs,
    get_spec_ring_layout,
    setup_state_kv_args,
    state_wire,
)
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, HybridLinearKVPool
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

NUM_LAYERS = 45


def _dsa_pool(tag, layers):
    pool = object.__new__(DSATokenToKVPool)
    pool.use_dsa = True
    pool.dtype = torch.float8_e4m3fn
    pool.dsa_kv_cache_store_fp8 = False
    pool.kv_lora_rank, pool.qk_rope_head_dim = 512, 64
    pool.layer_num = layers
    pool.index_kpool = 4
    pool.kpool_use_compress = True
    pool.index = [f"{tag}I{i}" for i in range(layers)]
    pool.tails = [f"{tag}TK{i}" for i in range(layers)] + [
        f"{tag}TS{i}" for i in range(layers)
    ]
    pool.get_state_buf_infos = lambda: (
        list(pool.index),
        [4096] * layers,
        [256] * layers,
    )
    pool.get_compress_tail_buf_infos = lambda: (
        list(pool.tails),
        [640] * len(pool.tails),
        [64] * len(pool.tails),
    )
    return pool


def _hybrid_pool(full_kv_pool, use_dsa=True):
    pool = object.__new__(HybridLinearKVPool)
    pool.use_dsa = use_dsa
    pool.use_mla = True
    layers = range(full_kv_pool.layer_num)
    pool.full_attention_layer_id_mapping = {4 * i + 3: i for i in layers}
    pool.full_kv_pool = full_kv_pool
    pool.layer_router = SimpleNamespace(
        sub_pool=lambda kind: None, wrapped_view=lambda: full_kv_pool
    )
    pool.get_state_buf_infos = lambda: (["mamba"], [8], [9])
    pool.get_state_dim_per_tensor = lambda: [1]
    pool.get_state_conv_shard_groups = lambda: [None]
    pool.get_state_slice_outer_counts = lambda: [1]
    pool.get_state_layer_ids = lambda: [0]
    return pool


class TestHybridDsaDraftDisaggStateKvArgs(CustomTestCase):
    def setUp(self):
        self.target_dsa = _dsa_pool("t", 11)
        self.target = _hybrid_pool(self.target_dsa)

    def _run(self, draft):
        allocator = SimpleNamespace(
            storage=None, state=None, get_kvcache=lambda: self.target
        )
        storage = StaticKVStorage(
            None,
            allocator,
            draft_token_to_kv_pool=draft,
            num_hidden_layers=NUM_LAYERS,
        )
        kv_args = KVArgs()
        setup_state_kv_args(
            kv_args, storage, draft_token_to_kv_pool=draft, total_kv_layers=NUM_LAYERS
        )
        return kv_args

    def test_draft_entries_follow_the_targets_in_the_same_components(self):
        from sglang.srt.disaggregation.utils import build_transfer_entry_pairs

        draft = _dsa_pool("d", 1)
        kv_args = self._run(draft)
        self.assertEqual(kv_args.dsa_kv_format, "raw_fp8:512:64")
        self.target_dsa.dsa_kv_cache_store_fp8 = True
        self.assertEqual(self._run(draft).dsa_kv_format, "fp8_ds_mla:512:64")
        self.assertEqual(
            kv_args.state_types, [StateType.MAMBA, StateType.DSA, StateType.DSA_TAIL]
        )
        self.assertEqual(kv_args.state_data_ptrs[1], self.target_dsa.index + ["dI0"])
        self.assertEqual(kv_args.state_item_lens[1], [256] * 12)
        self.assertEqual(kv_args.state_layer_ids[1], [*range(3, 44, 4), NUM_LAYERS])
        self.assertEqual(
            kv_args.state_data_ptrs[2], self.target_dsa.tails + ["dTK0", "dTS0"]
        )
        self.assertEqual(kv_args.state_item_lens[2], [64] * 24)
        # Set for every pool: a PP stage's MHA sender reads it to place V.
        self.assertEqual(kv_args.hidden_kv_layers, NUM_LAYERS)

        self.target_dsa.index_k_fp4 = True
        rows = self.target_dsa.get_state_buf_infos()
        self.target_dsa.get_state_buf_infos = lambda: tuple(group * 2 for group in rows)
        ids = self._run(draft).state_layer_ids[1]
        pairs = build_transfer_entry_pairs([7, 7, NUM_LAYERS], ids, 3, 23)
        self.assertEqual(pairs, [(0, 1), (1, 12), (2, 22)])

    def test_subpage_index_and_pending_request_row(self):
        self.enterContext(published_topology(device="cpu"))
        row = torch.zeros(4, dtype=torch.int32)
        entry = ([row.data_ptr()], [row.nbytes], [row.element_size()], [3])

        class _TailCache:
            nbytes = 16

            def cpu_copy(self, req_pool_index):
                return {}

            def load_cpu_copy(self, kv_cache_cpu_dict, req_pool_index):
                pass

            def on_disagg_decode_commit(self, *, slot, seq_len, is_fake_transfer):
                pass

            def qsa_pending_state_entries(self):
                return entry

        mla = dict(kv_lora_rank=16, qk_rope_head_dim=16, kv_cache_dim=32)
        cpu = dict(dtype=torch.bfloat16, device="cpu", enable_memory_saver=False)
        pages = dict(size=128, page_size=64, layer_num=1, index_head_dim=128)
        # A provider missing any unconditionally-called member is rejected at
        # construction instead of crashing the first host offload.
        with self.assertRaises(TypeError):
            DSATokenToKVPool(
                **mla,
                **cpu,
                **pages,
                index_kpool=4,
                request_tail_cache=SimpleNamespace(nbytes=16),
            )
        # Sub-64-token MLA pages stay rejected; only the 64-token page with
        # 16 or 64 index keys per page is admitted.
        with self.assertRaises(AssertionError):
            DSATokenToKVPool(**mla, **{**cpu, **pages, "page_size": 16}, index_kpool=1)
        pool = DSATokenToKVPool(
            **mla, **cpu, **pages, index_kpool=4, request_tail_cache=_TailCache()
        )
        self.target = _hybrid_pool(pool)
        args = self._run(None)
        self.assertEqual(args.state_types[1:], [StateType.DSA, StateType.QSA_PENDING])
        self.assertEqual(args.state_item_lens[1:], [[16 * 132], [4]])
        self.assertEqual(args.state_layer_ids[1:], [[3], [3]])
        self.assertEqual(args.state_data_ptrs[2], [row.data_ptr()])

    def test_corrector_window_then_draft_ring_follow_the_storage(self):
        allocator = SimpleNamespace(
            storage=None, state=None, get_kvcache=lambda: self.target
        )
        storage = StaticKVStorage(None, allocator, num_hidden_layers=NUM_LAYERS)
        ring = SimpleNamespace(
            paged=False,
            rows_per_req=131,
            window_left=1023,
            ring_buf_infos=lambda: (["ring"], [64], [8]),
            floor_buf_infos=lambda: (["ring_floor"], [16], [4]),
        )
        corrector = SimpleNamespace(
            ring=SimpleNamespace(rows_per_req=32),
            buf_infos=lambda: (["window"], [128], [32]),
            floor_buf_infos=lambda: (["window_floor"], [16], [4]),
        )
        tail = [
            StateType.CORRECTOR_RING,
            StateType.REQUEST_ROW,
            StateType.DRAFT_RING,
            StateType.REQUEST_ROW,
        ]
        for kwargs, ptrs in (
            (
                dict(draft_kv_ring=ring, corrector_context=corrector),
                [["window"], ["window_floor"], ["ring"], ["ring_floor"]],
            ),
            (dict(empty_draft_kv_ring=True, empty_corrector_context=True), [[]] * 4),
        ):
            kv_args = KVArgs()
            setup_state_kv_args(kv_args, storage, total_kv_layers=NUM_LAYERS, **kwargs)
            self.assertEqual(kv_args.state_types[-4:], tail)
            self.assertEqual(kv_args.state_data_ptrs[-4:], ptrs)
            self.assertNotIn(StateType.CORRECTOR_RING, kv_args.state_types[:-4])

    def _ring_kv_args(
        self,
        *,
        paged: bool = True,
        rows_per_req: int = 2176,
        window_left: int = 2047,
        empty_draft: bool = False,
        corrector_window: int | None = None,
        empty_corrector: bool = False,
    ):
        allocator = SimpleNamespace(
            storage=None, state=None, get_kvcache=lambda: self.target
        )
        storage = StaticKVStorage(None, allocator, num_hidden_layers=NUM_LAYERS)
        ring = (
            None
            if empty_draft
            else SimpleNamespace(
                paged=paged,
                pool=SimpleNamespace(head_num=4) if paged else None,
                rows_per_req=rows_per_req,
                window_left=window_left,
                ring_buf_infos=lambda: (["ring"], [64], [8]),
                floor_buf_infos=lambda: (["ring_floor"], [16], [4]),
            )
        )
        corrector = (
            None
            if corrector_window is None
            else SimpleNamespace(
                ring=SimpleNamespace(rows_per_req=corrector_window),
                buf_infos=lambda: (["window"], [128], [32]),
                floor_buf_infos=lambda: (["window_floor"], [16], [4]),
            )
        )
        kv_args = KVArgs()
        setup_state_kv_args(
            kv_args,
            storage,
            total_kv_layers=NUM_LAYERS,
            draft_kv_ring=ring,
            empty_draft_kv_ring=empty_draft,
            corrector_context=corrector,
            empty_corrector_context=empty_corrector,
        )
        layout = get_spec_ring_layout(kv_args)
        # Round-trip through JSON as the HTTP bootstrap route does.
        return kv_args, json.loads(json.dumps(layout)) if layout is not None else None

    def test_spec_ring_layout_handshake(self):
        paged_args, paged_a = self._ring_kv_args(
            paged=True, rows_per_req=2176, window_left=2047
        )
        _, paged_b = self._ring_kv_args(paged=True, rows_per_req=2240, window_left=2047)
        _, mla_dcp1 = self._ring_kv_args(
            paged=False, rows_per_req=1033, window_left=1023
        )
        _, mla_dcp8 = self._ring_kv_args(
            paged=False, rows_per_req=131, window_left=1023
        )
        _, mla_other = self._ring_kv_args(
            paged=False, rows_per_req=521, window_left=511
        )
        empty_args, empty_layout = self._ring_kv_args(
            empty_draft=True, empty_corrector=True
        )

        # state_wire keeps 2-element ring entries for new-prefill -> old-decode
        # rolling upgrades; ring geometry travels in optional spec_ring_layout.
        self.assertEqual(
            state_wire(paged_args)[-2:],
            [["draft_ring", None], ["request_row", None]],
        )
        self.assertEqual(paged_a, {"draft_ring": {"paged": True, "rows_per_req": 2176}})
        self.assertEqual(
            mla_dcp1, {"draft_ring": {"paged": False, "window_left": 1023}}
        )
        self.assertIsNone(empty_layout)
        self.assertIsNone(empty_args.draft_kv_ring_rows_per_req)
        self.assertIsNone(empty_args.corrector_ring_window)

        # Matching paged rows_per_req, unpaged MLA across DCP sizes, and None
        # (draftless PP stage or legacy peer) all pass.
        check_spec_ring_layout(paged_a, paged_a)
        check_spec_ring_layout(mla_dcp1, mla_dcp8)
        check_spec_ring_layout(None, paged_a)
        check_spec_ring_layout(paged_a, None)

        # Paged rows_per_req mismatch (either direction), paged vs unpaged, and
        # unpaged window_left mismatch are all refused at handshake.
        for prefill, decode in (
            (paged_a, paged_b),
            (paged_b, paged_a),
            (paged_a, mla_dcp1),
            (mla_dcp1, paged_a),
            (mla_dcp1, mla_other),
            (mla_other, mla_dcp1),
            ({}, paged_a),
            (paged_a, {}),
        ):
            with self.assertRaisesRegex(ValueError, "Speculative ring layout mismatch"):
                check_spec_ring_layout(prefill, decode)

        _, corr_32 = self._ring_kv_args(
            paged=False, rows_per_req=131, window_left=1023, corrector_window=32
        )
        _, corr_16 = self._ring_kv_args(
            paged=False, rows_per_req=131, window_left=1023, corrector_window=16
        )
        check_spec_ring_layout(corr_32, corr_32)
        for prefill, decode in ((corr_32, corr_16), (corr_16, corr_32)):
            with self.assertRaisesRegex(ValueError, "Speculative ring layout mismatch"):
                check_spec_ring_layout(prefill, decode)

    def test_try_ensure_parallel_info_isolates_bad_prefill_and_dense_one_sided_ring(
        self,
    ):
        from unittest.mock import Mock, patch

        from sglang.srt.disaggregation.common import conn as common_conn
        from sglang.srt.disaggregation.common.conn import CommonKVManager
        from sglang.srt.disaggregation.mode import DisaggregationMode
        from sglang.srt.runtime_context import get_context, get_parallel

        ring_wire = [["draft_ring", None], ["request_row", None]]
        corr_wire = [["corrector_ring", None], ["request_row", None]]
        paged_2176 = {"draft_ring": {"paged": True, "rows_per_req": 2176}}
        paged_2240 = {"draft_ring": {"paged": True, "rows_per_req": 2240}}
        corr_32 = {"corrector_ring": {"window": 32}}
        dflash_kv = {"algorithm": "DFLASH", "num_draft_entries": 4}

        def _make_decode_mgr(*, spec_ring_layout, spec_kv_layout=None, wire=None):
            kv_args = KVArgs()
            kv_args.kv_cache_dtype_str = "bfloat16"
            kv_args.kv_layout = None
            kv_args.watermark_policy = None
            kv_args.kv_item_lens = []
            kv_args.state_item_lens = []
            kv_args.system_dp_rank = 0
            kv_args.pp_rank = 0
            kv_args.page_size = 64
            kv_args.engine_rank = 0
            if wire == ring_wire:
                kv_args.state_types = [StateType.DRAFT_RING, StateType.REQUEST_ROW]
                kv_args.state_window_sizes = [None, None]
                kv_args.state_sub_pools = [None, None]
            elif wire == corr_wire:
                kv_args.state_types = [
                    StateType.CORRECTOR_RING,
                    StateType.REQUEST_ROW,
                ]
                kv_args.state_window_sizes = [None, None]
                kv_args.state_sub_pools = [None, None]
            else:
                kv_args.state_types = []
                kv_args.state_window_sizes = []
                kv_args.state_sub_pools = []
            with (
                get_context().override_server_args(
                    host="127.0.0.1",
                    disaggregation_bootstrap_port=8998,
                    disaggregation_transfer_backend="mooncake",
                    disaggregation_decode_allocation_policy="early",
                    speculative_algorithm=None,
                    enable_kv_cache_sharding=False,
                ),
                get_parallel().override(
                    attn_tp_size=1,
                    attn_tp_rank=0,
                    attn_cp_size=1,
                    attn_cp_rank=0,
                    attn_dcp_size=1,
                    attn_dcp_rank=0,
                    attn_dp_size=1,
                    attn_dp_rank=0,
                    dp_size=1,
                    pp_size=1,
                    pp_group=None,
                    dist_init_addr=None,
                    enable_kv_cache_sharding=False,
                    enable_cp_tp_group_sharing=False,
                ),
                patch(
                    "sglang.srt.disaggregation.common.conn.get_local_ip_auto",
                    return_value="127.0.0.1",
                ),
                patch(
                    "sglang.srt.disaggregation.common.conn.get_zmq_socket_on_host",
                    return_value=(1000, Mock()),
                ),
            ):
                mgr = CommonKVManager(
                    kv_args, DisaggregationMode.DECODE, SimpleNamespace()
                )
            self.addCleanup(mgr._zmq_ctx.destroy, linger=0)
            mgr.spec_kv_layout = spec_kv_layout
            mgr.spec_ring_layout = spec_ring_layout
            mgr._resolve_rank_mapping = lambda _info: None
            return mgr

        def _route_resp(payload):
            return SimpleNamespace(
                status_code=200, headers={}, json=lambda: payload, text=""
            )

        base = {
            "attn_tp_size": 1,
            "attn_cp_size": 1,
            "dp_size": 1,
            "pp_size": 1,
            "follow_bootstrap_room": True,
            "page_size": 64,
            "kv_cache_dtype": "bfloat16",
            "transfer_backend": "mooncake",
        }

        # 1. Router-pool isolation: incompatible prefill returns False (no crash,
        # not cached), while healthy prefill in the same pool succeeds.
        mgr = _make_decode_mgr(spec_ring_layout=paged_2176, wire=ring_wire)
        responses = {
            "bad:8998": {
                **base,
                "state_wire": ring_wire,
                "spec_ring_layout": paged_2240,
            },
            "good:8998": {
                **base,
                "state_wire": ring_wire,
                "spec_ring_layout": paged_2176,
            },
        }
        with patch.object(
            common_conn.requests,
            "get",
            side_effect=lambda url, **_kw: _route_resp(
                responses["bad:8998" if "bad:8998" in url else "good:8998"]
            ),
        ):
            with self.assertLogs(common_conn.logger, level="ERROR") as cm:
                self.assertFalse(mgr.try_ensure_parallel_info("bad:8998"))
            self.assertIn("Speculative ring layout mismatch", "\n".join(cm.output))
            self.assertNotIn("bad:8998", mgr.prefill_info_table)
            self.assertTrue(mgr.try_ensure_parallel_info("good:8998"))
            self.assertIn("good:8998", mgr.prefill_info_table)

        # 2. Dense & hybrid one-sided cases (both directions) plus malformed
        # non-dict spec_ring_layout: all isolated via False without raising.
        dsa_wire = [["dsa", None]]
        hybrid_ring_wire = [["dsa", None], *ring_wire]
        for label, decode_mgr, prefill_payload, expected_err in (
            (
                "dense_target_only_vs_draft_ring_decode",
                _make_decode_mgr(spec_ring_layout=paged_2176, wire=ring_wire),
                dict(base),
                "Speculative ring layout mismatch",
            ),
            (
                "dense_non_ring_dflash_vs_draft_ring_decode",
                _make_decode_mgr(spec_ring_layout=paged_2176, wire=ring_wire),
                {**base, "spec_kv_layout": dflash_kv, "spec_ring_layout": {}},
                "Speculative ring layout mismatch",
            ),
            (
                "dense_draft_ring_prefill_vs_non_ring_dflash_decode",
                _make_decode_mgr(
                    spec_ring_layout={}, spec_kv_layout=dflash_kv, wire=[]
                ),
                {**base, "state_wire": ring_wire, "spec_ring_layout": paged_2176},
                "Speculative ring layout mismatch",
            ),
            (
                "dense_correctorless_dflash_vs_corrector_decode",
                _make_decode_mgr(
                    spec_ring_layout=corr_32,
                    spec_kv_layout=dflash_kv,
                    wire=corr_wire,
                ),
                {**base, "spec_kv_layout": dflash_kv, "spec_ring_layout": {}},
                "Speculative ring layout mismatch",
            ),
            (
                "hybrid_target_only_vs_draft_ring_decode",
                _make_decode_mgr(spec_ring_layout=paged_2176, wire=ring_wire),
                {**base, "state_wire": dsa_wire},
                "Speculative ring layout mismatch",
            ),
            (
                "hybrid_draft_ring_prefill_vs_target_only_decode",
                _make_decode_mgr(spec_ring_layout=None, wire=[]),
                {
                    **base,
                    "state_wire": hybrid_ring_wire,
                    "spec_ring_layout": paged_2176,
                },
                "Speculative ring layout mismatch",
            ),
            (
                "old_ring_prefill_no_layout_vs_non_ring_dflash_decode",
                _make_decode_mgr(
                    spec_ring_layout={}, spec_kv_layout=dflash_kv, wire=[]
                ),
                {**base, "state_wire": ring_wire},
                "Speculative ring layout mismatch",
            ),
            (
                "malformed_list_spec_ring_layout",
                _make_decode_mgr(spec_ring_layout=paged_2176, wire=ring_wire),
                {**base, "state_wire": ring_wire, "spec_ring_layout": []},
                "Malformed prefill spec_ring_layout",
            ),
        ):
            with (
                self.subTest(label=label),
                patch.object(
                    common_conn.requests,
                    "get",
                    return_value=_route_resp(prefill_payload),
                ),
                self.assertLogs(common_conn.logger, level="ERROR") as cm,
            ):
                self.assertFalse(decode_mgr.try_ensure_parallel_info("peer:8998"))
                self.assertIn(expected_err, "\n".join(cm.output))
                self.assertNotIn("peer:8998", decode_mgr.prefill_info_table)

        # Rolling upgrade: older prefill predating spec_ring_layout with matching
        # ring state_wire still pairs with new ring-enabled decode.
        rolling_mgr = _make_decode_mgr(spec_ring_layout=paged_2176, wire=ring_wire)
        with patch.object(
            common_conn.requests,
            "get",
            return_value=_route_resp({**base, "state_wire": ring_wire}),
        ):
            self.assertTrue(rolling_mgr.try_ensure_parallel_info("old-ring:8998"))
            self.assertIn("old-ring:8998", rolling_mgr.prefill_info_table)

        # Draft-hosting non-ring DFLASH rank publishes {} (not None), while
        # draftless PP stage still publishes None.
        dense_kv = KVArgs()
        dense_kv.num_draft_entries = 4
        with patch.object(
            utils,
            "get_spec",
            return_value=SimpleNamespace(speculative_algorithm="DFLASH"),
        ):
            self.assertEqual(get_spec_ring_layout(dense_kv), {})
            dense_kv.spec_ring_draftless_pp_stage = True
            self.assertIsNone(get_spec_ring_layout(dense_kv))

    def test_draft_kv_ring_row_pairs_rejects_mismatched_lengths(self):
        self.assertEqual(draft_kv_ring_row_pairs([0, 2, 3], [4, 5, 0]), ([2], [5]))
        with self.assertRaisesRegex(ValueError, "length mismatch"):
            draft_kv_ring_row_pairs([1, 2, 3], [4, 5])


if __name__ == "__main__":
    unittest.main()
