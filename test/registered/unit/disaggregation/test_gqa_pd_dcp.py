"""Unit tests for non-MLA (GQA / Hybrid-Linear) PD disaggregation with DCP."""

from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.conn import CommonKVManager, PrefillServerInfo
from sglang.srt.disaggregation.common.utils import build_dcp_token_transfer_plan
from sglang.srt.disaggregation.mooncake.conn import (
    MooncakeKVManager,
    _dcp_draft_slice_copies,
)
from sglang.srt.disaggregation.nixl.conn import NixlKVManager
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _make_decode_mgr(
    *,
    attn_tp_size: int,
    dcp_size: int,
    engine_rank: int,
    total_kv_heads: int = 0,
    is_mla: bool = False,
    is_hybrid_mla: bool = False,
    main_kv_page_row: bool = False,
    kv_cache_layout: str = "nhd",
    state_types=(),
):
    mgr = object.__new__(CommonKVManager)
    mgr.is_mla_backend = is_mla
    mgr.is_hybrid_mla_backend = is_hybrid_mla
    mgr.attn_tp_size = attn_tp_size
    mgr.attn_tp_rank = engine_rank % attn_tp_size
    mgr.state_tp_size = attn_tp_size
    mgr.dcp_size = dcp_size
    mgr.dcp_rank = mgr.attn_tp_rank % dcp_size
    mgr.attn_cp_size = 1
    mgr.attn_cp_rank = 0
    mgr.pp_size = 1
    mgr.pp_rank = 0
    mgr.enable_all_cp_ranks_for_transfer = False
    mgr.kv_args = SimpleNamespace(
        engine_rank=engine_rank,
        total_kv_head_num=total_kv_heads,
        main_kv_page_row=main_kv_page_row,
        kv_cache_layout=kv_cache_layout,
        state_types=list(state_types),
    )
    return mgr


def _make_prefill_mgr(
    *,
    cls=CommonKVManager,
    attn_tp_size: int,
    engine_rank: int,
    dcp_size: int = 1,
    total_kv_heads: int = 4,
    page_size: int = 4,
    kv_item_lens=None,
    is_mla: bool = False,
    is_hybrid_mla: bool = False,
    main_kv_page_row: bool = False,
    kv_cache_layout: str = "nhd",
    pp_size: int = 1,
    prefill_start_layer: int = 0,
):
    mgr = object.__new__(cls)
    if cls is CommonKVManager:
        mgr._supports_non_mla_dcp_relayout = True
    mgr.is_mla_backend = is_mla
    mgr.is_hybrid_mla_backend = is_hybrid_mla
    mgr.attn_tp_size = attn_tp_size
    mgr.attn_tp_rank = engine_rank % attn_tp_size
    mgr.state_tp_size = attn_tp_size
    mgr.dcp_size = dcp_size
    mgr.dcp_rank = mgr.attn_tp_rank % dcp_size
    mgr.attn_cp_size = 1
    mgr.attn_cp_rank = 0
    mgr.pp_size = pp_size
    mgr.pp_rank = 0
    mgr.kv_shard_state_peer_only = False
    mgr.aux_writer_tp = (attn_tp_size, mgr.attn_tp_rank)
    src_kv_tp = attn_tp_size // dcp_size
    per_rank_heads = max(1, total_kv_heads // src_kv_tp)
    if kv_item_lens is None:
        kv_item_lens = [page_size * per_rank_heads * 512] * 4
    mgr.kv_args = SimpleNamespace(
        engine_rank=engine_rank,
        kv_head_num=per_rank_heads,
        total_kv_head_num=total_kv_heads,
        page_size=page_size,
        kv_item_lens=list(kv_item_lens),
        kv_data_ptrs=[0x10000 + i * 0x1000 for i in range(len(kv_item_lens))],
        kv_layer_ids=[],
        num_draft_entries=0,
        main_kv_page_row=main_kv_page_row,
        kv_cache_layout=kv_cache_layout,
        prefill_start_layer=prefill_start_layer,
        hidden_kv_layers=(len(kv_item_lens) // 2) * pp_size,
    )
    return mgr


def _make_prefill_info(*, attn_tp_size: int, dcp_size: int = 1) -> PrefillServerInfo:
    return PrefillServerInfo(
        attn_tp_size=attn_tp_size,
        attn_cp_size=1,
        dp_size=1,
        pp_size=1,
        page_size=16,
        kv_cache_dtype="auto",
        follow_bootstrap_room=False,
        dcp_size=dcp_size,
    )


class TestGqaPdDcpValidationAndTopology(CustomTestCase):
    def test_requires_dcp_relayout_for_non_mla(self):
        mgr = _make_prefill_mgr(attn_tp_size=2, engine_rank=0, dcp_size=1)
        self.assertTrue(mgr.requires_dcp_relayout(dst_dcp_size=2, dst_dcp_rank=0))
        self.assertTrue(mgr.requires_dcp_relayout(dst_dcp_size=4, dst_dcp_rank=3))

        matching = _make_prefill_mgr(attn_tp_size=2, engine_rank=1, dcp_size=2)
        self.assertFalse(matching.requires_dcp_relayout(dst_dcp_size=2, dst_dcp_rank=1))
        with self.assertRaisesRegex(RuntimeError, "matching DCP ranks"):
            matching.requires_dcp_relayout(dst_dcp_size=2, dst_dcp_rank=0)

        page_row = _make_prefill_mgr(
            attn_tp_size=2, engine_rank=0, dcp_size=1, main_kv_page_row=True
        )
        with self.assertRaisesRegex(RuntimeError, "page-row KV layouts"):
            page_row.requires_dcp_relayout(dst_dcp_size=2, dst_dcp_rank=0)

    def test_resolve_rank_mapping_all_topologies_and_peer_invariants(self):
        cases = [
            # (prefill_tp, prefill_dcp, decode_tp, decode_dcp, expected_targets_per_rank, req_dst, req_resp)
            (1, 1, 2, 2, [[0], [0]], 2, 1),
            (1, 1, 4, 4, [[0], [0], [0], [0]], 4, 1),
            (1, 1, 4, 2, [[0], [0], [0], [0]], 4, 1),
            (2, 1, 4, 2, [[0], [0], [1], [1]], 2, 1),
            (2, 1, 2, 2, [[0, 1], [0, 1]], 2, 2),
            (4, 1, 2, 2, [[0, 1, 2, 3], [0, 1, 2, 3]], 2, 4),
            (4, 1, 4, 2, [[0, 1], [0, 1], [2, 3], [2, 3]], 2, 2),
            (2, 1, 4, 4, [[0, 1], [0, 1], [0, 1], [0, 1]], 4, 2),
            (2, 2, 2, 2, [[0], [1]], 1, 1),
        ]
        for (
            p_tp,
            p_dcp,
            d_tp,
            d_dcp,
            expected_targets,
            expected_req_dst,
            expected_req_resp,
        ) in cases:
            with self.subTest(topology=f"TP{p_tp}/DCP{p_dcp}->TP{d_tp}/DCP{d_dcp}"):
                prefill_mgrs = [
                    _make_prefill_mgr(attn_tp_size=p_tp, engine_rank=r, dcp_size=p_dcp)
                    for r in range(p_tp)
                ]
                connected_dst_per_p = [0] * p_tp
                for d_rank in range(d_tp):
                    d_mgr = _make_decode_mgr(
                        attn_tp_size=d_tp,
                        dcp_size=d_dcp,
                        engine_rank=d_rank,
                        state_types=(StateType.MAMBA,),
                    )
                    info = _make_prefill_info(attn_tp_size=p_tp, dcp_size=p_dcp)
                    d_mgr._resolve_rank_mapping(info)
                    self.assertEqual(info.target_tp_ranks, expected_targets[d_rank])
                    self.assertEqual(info.required_dst_info_num, expected_req_dst)
                    self.assertEqual(
                        info.required_prefill_response_num, expected_req_resp
                    )
                    for p_rank in info.target_tp_ranks:
                        connected_dst_per_p[p_rank] += 1

                    # Every decode rank must have exactly 1 aux writer among its connected peers.
                    aux_writers = [
                        p_rank
                        for p_rank in info.target_tp_ranks
                        if prefill_mgrs[p_rank]._is_aux_writer(
                            dst_tp_rank=d_rank, dst_attn_tp_size=d_tp
                        )
                    ]
                    self.assertEqual(len(aux_writers), 1)

                    # Every decode rank must receive its exact state shard peer(s) from connected peers.
                    if p_dcp == 1:
                        state_peers = [
                            p_rank
                            for p_rank in info.target_tp_ranks
                            if prefill_mgrs[p_rank]._is_dcp_state_peer(
                                dst_tp_rank=d_rank, dst_attn_tp_size=d_tp
                            )
                        ]
                        expected_state_peers = (
                            [d_rank // (d_tp // p_tp)]
                            if p_tp <= d_tp
                            else list(
                                range(
                                    d_rank * (p_tp // d_tp),
                                    (d_rank + 1) * (p_tp // d_tp),
                                )
                            )
                        )
                        self.assertEqual(state_peers, expected_state_peers)

                # Every prefill rank must receive exactly required_dst_info_num decode registrations.
                self.assertEqual(connected_dst_per_p, [expected_req_dst] * p_tp)

    def test_prepare_dcp_token_item_lens_head_slicing_and_mismatch(self):
        # TP1 (4 heads, 2048 B/tok) -> TP4/DCP2 (2 heads, 1024 B/tok), page_size=4
        mgr_tp1 = _make_prefill_mgr(
            attn_tp_size=1, engine_rank=0, total_kv_heads=4, page_size=4
        )
        tok_lens = mgr_tp1.prepare_dcp_token_item_lens(
            [4 * 1024] * 4, dst_dcp_size=2, dst_attn_tp_size=4
        )
        self.assertEqual(tok_lens, [2048] * 4)

        # Mismatched per-head bytes (e.g. FP8 vs BF16) must fail.
        with self.assertRaisesRegex(RuntimeError, "KV geometry differs"):
            mgr_tp1.prepare_dcp_token_item_lens(
                [4 * 512] * 4, dst_dcp_size=2, dst_attn_tp_size=4
            )

        # TP2 (2 heads, 1024 B/tok) -> TP2/DCP2 (4 heads, 2048 B/tok), page_size=4
        mgr_tp2 = _make_prefill_mgr(
            attn_tp_size=2, engine_rank=1, total_kv_heads=4, page_size=4
        )
        tok_lens = mgr_tp2.prepare_dcp_token_item_lens(
            [4 * 2048] * 4, dst_dcp_size=2, dst_attn_tp_size=2
        )
        self.assertEqual(tok_lens, [1024] * 4)

    def test_compute_dcp_kv_head_slice_exact_offsets(self):
        # Shrink: TP1 -> TP4/DCP2 (4 heads -> 2 heads, 512 B/head)
        mgr_tp1 = _make_prefill_mgr(attn_tp_size=1, engine_rank=0, total_kv_heads=4)
        for dst_rank, expected in [
            (0, (0, 0, 1024)),
            (1, (0, 0, 1024)),
            (2, (1024, 0, 1024)),
            (3, (1024, 0, 1024)),
        ]:
            self.assertEqual(
                mgr_tp1.compute_dcp_kv_head_slice(
                    dst_tp_rank=dst_rank,
                    dst_attn_tp_size=4,
                    dst_dcp_size=2,
                    src_token_bytes=2048,
                    dst_token_bytes=1024,
                ),
                expected,
            )

        # Expand: TP2 -> TP2/DCP2 (2 heads -> 4 heads)
        for src_rank, expected_dst_off in [(0, 0), (1, 1024)]:
            mgr_tp2 = _make_prefill_mgr(
                attn_tp_size=2, engine_rank=src_rank, total_kv_heads=4
            )
            for dst_rank in (0, 1):
                self.assertEqual(
                    mgr_tp2.compute_dcp_kv_head_slice(
                        dst_tp_rank=dst_rank,
                        dst_attn_tp_size=2,
                        dst_dcp_size=2,
                        src_token_bytes=1024,
                        dst_token_bytes=2048,
                    ),
                    (0, expected_dst_off, 1024),
                )


class TestMooncakeAndNixlGqaDcpExecution(CustomTestCase):
    def test_mooncake_shrink_uses_gpu_pack_with_head_offset(self):
        mgr = _make_prefill_mgr(
            cls=MooncakeKVManager,
            attn_tp_size=1,
            engine_rank=0,
            total_kv_heads=4,
            page_size=4,
        )
        mgr._staging_keys = {0x9000: "pack_key"}
        plan = build_dcp_token_transfer_plan(
            np.array([2, 5], dtype=np.int32),
            np.array([7], dtype=np.int32),
            physical_page_size=4,
            dcp_size=2,
            dcp_rank=1,
            num_kv_tokens=8,
        )
        pack_buf = SimpleNamespace(get_ptr=lambda: 0x9000)
        with patch(
            "sglang.srt.disaggregation.common.dcp_pack.try_pack_dcp_src",
            return_value=([0x9000 + i * 4096 for i in range(4)], np.arange(4)),
        ) as pack_mock:
            copies, slices, packed_bytes = mgr._dcp_target_copies(
                plan=plan,
                pack_buffer=pack_buf,
                src_ptrs=mgr.kv_args.kv_data_ptrs,
                token_bytes=[2048] * 4,
                src_keys=["sk0", "sk1", "sk2", "sk3"],
                dst_keys=["dk0", "dk1", "dk2", "dk3"],
                dst_kv_item_lens=[4 * 1024] * 4,
                dst_dcp_size=2,
                dst_tp_rank=2,  # kv_group=1 -> heads [2, 4) -> src_offset=1024
                dst_attn_tp_size=4,
            )
        self.assertEqual(slices, [])
        self.assertEqual(len(copies), 4)
        self.assertEqual(packed_bytes, 4 * 4 * 1024)
        self.assertEqual(
            pack_mock.call_args.kwargs["kv_data_ptrs"],
            [p + 1024 for p in mgr.kv_args.kv_data_ptrs],
        )
        self.assertEqual(pack_mock.call_args.kwargs["token_item_lens"], [1024] * 4)
        self.assertEqual(pack_mock.call_args.kwargs["src_token_item_lens"], [2048] * 4)
        self.assertTrue(
            all(c.token_bytes == 1024 and c.dst_offset == 0 for c in copies)
        )

    def test_nixl_pack_cache_separates_head_slices_within_same_dcp_rank(self):
        mgr = _make_prefill_mgr(
            cls=NixlKVManager,
            attn_tp_size=1,
            engine_rank=0,
            total_kv_heads=4,
            page_size=4,
            kv_item_lens=[4 * 2048],
        )
        src_indices = np.array([0, 2, 4, 6], dtype=np.int64)
        # Buffer holds 2 DCP ranks x 4 tokens x 2048 B = 16384 B
        pack_buf = SimpleNamespace(get_size=lambda: 16384)
        d0 = SimpleNamespace(
            dst_dcp_rank=0,
            dst_dcp_size=2,
            dcp_token_item_lens=[2048],
            dcp_target_head_slices=[(0, 0, 1024, 2048, 1024)],
        )
        d2 = SimpleNamespace(
            dst_dcp_rank=0,
            dst_dcp_size=2,
            dcp_token_item_lens=[2048],
            dcp_target_head_slices=[(1024, 0, 1024, 2048, 1024)],
        )
        d0_dup = SimpleNamespace(
            dst_dcp_rank=0,
            dst_dcp_size=2,
            dcp_token_item_lens=[2048],
            dcp_target_head_slices=[(0, 0, 1024, 2048, 1024)],
        )
        cache = {}
        with patch(
            "sglang.srt.disaggregation.common.dcp_pack.try_pack_dcp_src",
            side_effect=[([0xA000], np.arange(4)), ([0xB000], np.arange(4))],
        ) as pack_mock:
            res_d0 = mgr._pack_dcp_rank_once(pack_buf, d0, src_indices, cache)
            res_d2 = mgr._pack_dcp_rank_once(pack_buf, d2, src_indices, cache)
            res_dup = mgr._pack_dcp_rank_once(pack_buf, d0_dup, src_indices, cache)

        self.assertEqual(pack_mock.call_count, 2)
        self.assertEqual(res_d0, res_dup)
        self.assertNotEqual(res_d0, res_d2)
        # Disjoint offsets inside dcp_rank=0 region: [0, 4096) and [4096, 8192)
        self.assertEqual(pack_mock.call_args_list[0].kwargs["pack_offset_bytes"], 0)
        self.assertEqual(
            pack_mock.call_args_list[0].kwargs["pack_capacity_bytes"], 4096
        )
        self.assertEqual(pack_mock.call_args_list[1].kwargs["pack_offset_bytes"], 4096)
        self.assertEqual(
            pack_mock.call_args_list[1].kwargs["pack_capacity_bytes"], 4096
        )
        self.assertEqual(
            pack_mock.call_args_list[1].kwargs["kv_data_ptrs"],
            [mgr.kv_args.kv_data_ptrs[0] + 1024],
        )

    def test_end_to_end_byte_reconstruction_expand_tp2_to_tp2_dcp2(self):
        """Simulate TP2/DCP1 -> TP2/DCP2 on synthetic KV tensors and verify bit-exact reconstruction."""
        page_size = 4
        total_kv_heads = 4
        head_bytes = 16
        num_tokens = 23  # non-page-aligned partial last page!
        src_pages = np.array([3, 1, 7, 2, 5, 0], dtype=np.int32)
        dst_pages = np.array([4, 1, 6], dtype=np.int32)

        # Ground truth logical KV: [num_tokens, total_kv_heads, head_bytes]
        rng = np.random.default_rng(42)
        golden = rng.integers(
            0, 256, size=(num_tokens, total_kv_heads, head_bytes), dtype=np.uint8
        )

        # Populate prefill buffers for P0 (heads 0..1) and P1 (heads 2..3)
        num_pool_pages = 10
        p_bufs = [
            np.zeros((num_pool_pages * page_size, 2, head_bytes), dtype=np.uint8)
            for _ in range(2)
        ]
        for pos in range(num_tokens):
            phys_row = int(src_pages[pos // page_size]) * page_size + (pos % page_size)
            p_bufs[0][phys_row] = golden[pos, 0:2]
            p_bufs[1][phys_row] = golden[pos, 2:4]

        # Destination buffers for D0 (dcp_rank=0, all 4 heads) and D1 (dcp_rank=1, all 4 heads)
        d_bufs = [
            np.zeros((num_pool_pages * page_size, 4, head_bytes), dtype=np.uint8)
            for _ in range(2)
        ]

        src_tok_bytes = 2 * head_bytes
        dst_tok_bytes = 4 * head_bytes
        for p_rank in range(2):
            mgr = _make_prefill_mgr(
                cls=MooncakeKVManager,
                attn_tp_size=2,
                engine_rank=p_rank,
                total_kv_heads=total_kv_heads,
                page_size=page_size,
                kv_item_lens=[page_size * src_tok_bytes],
            )
            src_flat = p_bufs[p_rank].reshape(-1)
            for d_rank in range(2):
                plan = build_dcp_token_transfer_plan(
                    src_pages,
                    dst_pages,
                    physical_page_size=page_size,
                    dcp_size=2,
                    dcp_rank=d_rank,
                    num_kv_tokens=num_tokens,
                )
                copies, slices, packed = mgr._dcp_target_copies(
                    plan=plan,
                    pack_buffer=None,
                    src_ptrs=[0x10000],
                    token_bytes=[src_tok_bytes],
                    src_keys=["sk0"],
                    dst_keys=["dk0"],
                    dst_kv_item_lens=[page_size * dst_tok_bytes],
                    dst_dcp_size=2,
                    dst_tp_rank=d_rank,
                    dst_attn_tp_size=2,
                )
                self.assertEqual(copies, [])
                self.assertEqual(packed, 0)
                self.assertEqual(len(slices), 1)
                copy_ops = _dcp_draft_slice_copies(
                    slices,
                    src_indices=plan.target_src_token_indices,
                    dst_indices=plan.target_dst_token_indices,
                    src_keys=["sk0"],
                    dst_keys=["dk0"],
                )
                dst_flat = d_bufs[d_rank].reshape(-1)
                for op in copy_ops:
                    for s_off, d_off, nbytes in op.ranges:
                        dst_flat[int(d_off) : int(d_off + nbytes)] = src_flat[
                            int(s_off) : int(s_off + nbytes)
                        ]

        # Verify every single logical token landed on the exact DCP rank & physical slot!
        for pos in range(num_tokens):
            d_rank = pos % 2
            local_pos = pos // 2
            dst_row = int(dst_pages[local_pos // page_size]) * page_size + (
                local_pos % page_size
            )
            np.testing.assert_array_equal(d_bufs[d_rank][dst_row], golden[pos])


class TestGqaPdDcpReplicationGuardsAndPp(CustomTestCase):
    def test_exhaustive_kv_state_aux_invariants_including_gqa_replication(self):
        """Exhaustively prove exact single-writer KV, state, and aux coverage
        across all power-of-2 (total_kv_heads, p_tp, d_tp, d_dcp) topologies,
        including GQA head replication (src_kv_tp > total_kv_heads)."""
        head_bytes = 256
        for total_kv_heads in (1, 2, 4, 8):
            for p_tp in (1, 2, 4, 8):
                for d_tp in (2, 4, 8):
                    for d_dcp in (2, 4, 8):
                        if d_dcp > d_tp:
                            continue
                        dst_kv_tp = d_tp // d_dcp
                        if p_tp % dst_kv_tp != 0 and dst_kv_tp % p_tp != 0:
                            continue
                        if p_tp % d_tp != 0 and d_tp % p_tp != 0:
                            continue
                        with self.subTest(
                            H=total_kv_heads,
                            p_tp=p_tp,
                            d_tp=d_tp,
                            d_dcp=d_dcp,
                        ):
                            p_mgrs = [
                                _make_prefill_mgr(
                                    attn_tp_size=p_tp,
                                    engine_rank=r,
                                    total_kv_heads=total_kv_heads,
                                )
                                for r in range(p_tp)
                            ]
                            src_heads = max(1, total_kv_heads // p_tp)
                            dst_heads = max(1, total_kv_heads // dst_kv_tp)
                            src_rep = max(1, p_tp // total_kv_heads)
                            dst_rep = max(1, dst_kv_tp // total_kv_heads)

                            connected_dst = [0] * p_tp
                            for d_rank in range(d_tp):
                                d_mgr = _make_decode_mgr(
                                    attn_tp_size=d_tp,
                                    dcp_size=d_dcp,
                                    engine_rank=d_rank,
                                    total_kv_heads=total_kv_heads,
                                    state_types=(StateType.MAMBA,),
                                )
                                info = _make_prefill_info(attn_tp_size=p_tp, dcp_size=1)
                                d_mgr._resolve_rank_mapping(info)
                                for p_rank in info.target_tp_ranks:
                                    connected_dst[p_rank] += 1

                                # 1. Exactly 1 aux writer
                                aux_writers = [
                                    p_rank
                                    for p_rank in info.target_tp_ranks
                                    if p_mgrs[p_rank]._is_aux_writer(
                                        dst_tp_rank=d_rank, dst_attn_tp_size=d_tp
                                    )
                                ]
                                self.assertEqual(len(aux_writers), 1)

                                # 2. Exact state peer(s)
                                state_peers = [
                                    p_rank
                                    for p_rank in info.target_tp_ranks
                                    if p_mgrs[p_rank]._is_dcp_state_peer(
                                        dst_tp_rank=d_rank, dst_attn_tp_size=d_tp
                                    )
                                ]
                                expected_state_peers = (
                                    [d_rank // (d_tp // p_tp)]
                                    if p_tp <= d_tp
                                    else list(
                                        range(
                                            d_rank * (p_tp // d_tp),
                                            (d_rank + 1) * (p_tp // d_tp),
                                        )
                                    )
                                )
                                self.assertEqual(state_peers, expected_state_peers)

                                # 3. Exact single-writer KV head coverage with matching global head IDs!
                                dst_kv_group = d_rank // d_dcp
                                expected_global_heads = [
                                    (dst_kv_group // dst_rep) * dst_heads + h
                                    for h in range(dst_heads)
                                ]
                                written_heads = {}
                                for p_rank in info.target_tp_ranks:
                                    if not p_mgrs[p_rank]._is_dcp_kv_peer(
                                        dst_attn_tp_size=d_tp,
                                        dst_dcp_size=d_dcp,
                                    ):
                                        continue
                                    s_off, d_off, c_bytes = p_mgrs[
                                        p_rank
                                    ].compute_dcp_kv_head_slice(
                                        dst_tp_rank=d_rank,
                                        dst_attn_tp_size=d_tp,
                                        dst_dcp_size=d_dcp,
                                        src_token_bytes=src_heads * head_bytes,
                                        dst_token_bytes=dst_heads * head_bytes,
                                    )
                                    s_start = s_off // head_bytes
                                    d_start = d_off // head_bytes
                                    n_heads = c_bytes // head_bytes
                                    p_base_global = (p_rank // src_rep) * src_heads
                                    for k in range(n_heads):
                                        dst_local = d_start + k
                                        self.assertNotIn(
                                            dst_local,
                                            written_heads,
                                            f"Duplicate KV write to dst head {dst_local}",
                                        )
                                        written_heads[dst_local] = (
                                            p_base_global + s_start + k
                                        )

                                actual_global_heads = [
                                    written_heads[h] for h in range(dst_heads)
                                ]
                                self.assertEqual(
                                    actual_global_heads, expected_global_heads
                                )

                            self.assertEqual(
                                connected_dst, [info.required_dst_info_num] * p_tp
                            )

    def test_rejects_non_nhd_layout_and_swa_and_block_scale(self):
        hnd_prefill = _make_prefill_mgr(
            attn_tp_size=2, engine_rank=0, kv_cache_layout="hnd"
        )
        with self.assertRaisesRegex(RuntimeError, "NHD KV cache layout"):
            hnd_prefill.requires_dcp_relayout(dst_dcp_size=2, dst_dcp_rank=0)

        for mgr_kwargs, pattern in [
            ({"kv_cache_layout": "hnd"}, "NHD KV cache layout"),
            ({"state_types": (StateType.SWA,)}, "sliding-window"),
            ({"state_types": (StateType.BLOCK_SCALE,)}, "block-scale"),
        ]:
            d_mgr = _make_decode_mgr(
                attn_tp_size=2, dcp_size=2, engine_rank=0, **mgr_kwargs
            )
            d_mgr.prefill_info_table = {}
            d_mgr.kv_layout = None
            d_mgr.spec_kv_layout = None
            d_mgr.dsv41_spec_layout = None
            d_mgr.kv_args.page_size = 16
            d_mgr.kv_args.kv_cache_dtype_str = "auto"
            d_mgr.kv_cache_dtype_str = "auto"
            d_mgr.decode_allocation_policy = "early"
            d_mgr.enable_kv_cache_sharding = False
            d_mgr.stores_to_linker = False
            d_mgr.kv_args.state_wire_keys = []
            d_mgr.kv_args.state_window_tails = []
            d_mgr.kv_args.state_sub_pools = []
            fake_resp = SimpleNamespace(
                status_code=200,
                json=lambda: {
                    "attn_tp_size": 2,
                    "attn_cp_size": 1,
                    "dp_size": 1,
                    "pp_size": 1,
                    "page_size": 16,
                    "kv_cache_dtype": "auto",
                    "follow_bootstrap_room": False,
                    "dcp_size": 1,
                },
            )
            with patch(
                "sglang.srt.disaggregation.common.conn.requests.get",
                return_value=fake_resp,
            ):
                with self.assertRaisesRegex(RuntimeError, pattern):
                    d_mgr.try_ensure_parallel_info("127.0.0.1:9000")

    def test_pure_mha_pp_entry_mapping_nixl_and_mooncake(self):
        """Plain MHA PP=2 (no kv_layer_ids) maps stage-1 K/V entries into full decode pool."""
        # 4 total layers -> PP stage 1 holds layers [2, 3] => 4 entries [K2, K3, V2, V3]
        # Decode holds 8 entries [K0, K1, K2, K3, V0, V1, V2, V3]
        nx_mgr = _make_prefill_mgr(
            cls=NixlKVManager,
            attn_tp_size=1,
            engine_rank=0,
            total_kv_heads=4,
            page_size=16,
            kv_item_lens=[16 * 2048] * 4,
            pp_size=2,
            prefill_start_layer=2,
        )
        nx_mgr.kv_args.kv_layer_ids = []
        nx_mgr.kv_args.hidden_kv_layers = 4
        peer_info = SimpleNamespace(
            unified_layout_error=None,
            requires_dcp_relayout=True,
            dst_kv_layer_ids=[],
            dst_kv_mem_kinds=["VRAM"] * 8,
            dst_kv_item_lens=[16 * 1024] * 8,
            dst_dcp_size=2,
            dst_draft_rows_dcp_collapsed=False,
            decode_tp_size=4,
            decode_tp_rank=2,
        )
        nx_mgr._prepare_payload_xfer(peer_info)
        self.assertEqual(peer_info.dcp_dst_region_indices, [2, 3, 6, 7])
        self.assertEqual(peer_info.dcp_token_item_lens, [2048] * 4)
        self.assertEqual(
            peer_info.dcp_target_head_slices,
            [(1024, 0, 1024, 2048, 1024)] * 4,
        )

    def test_fp8_kv_and_page_size_1_and_64_byte_reconstruction(self):
        """Verify FP8 KV width (1 B/elem) and both page_size=1 and page_size=64."""
        for page_size in (1, 64):
            with self.subTest(page_size=page_size):
                total_kv_heads = 4
                head_bytes = 128  # e.g. head_dim=128, fp8_e4m3 (1 B)
                num_tokens = 131
                src_tok_bytes = 2 * head_bytes
                dst_tok_bytes = 4 * head_bytes
                mgr = _make_prefill_mgr(
                    attn_tp_size=2,
                    engine_rank=1,
                    total_kv_heads=total_kv_heads,
                    page_size=page_size,
                    kv_item_lens=[page_size * src_tok_bytes],
                )
                tok_lens = mgr.prepare_dcp_token_item_lens(
                    [page_size * dst_tok_bytes],
                    dst_dcp_size=2,
                    dst_attn_tp_size=2,
                )
                self.assertEqual(tok_lens, [src_tok_bytes])
                self.assertEqual(
                    mgr.compute_dcp_kv_head_slice(
                        dst_tp_rank=1,
                        dst_attn_tp_size=2,
                        dst_dcp_size=2,
                        src_token_bytes=src_tok_bytes,
                        dst_token_bytes=dst_tok_bytes,
                    ),
                    (0, 2 * head_bytes, 2 * head_bytes),
                )

    def test_prefetch_staging_skips_dcp_relayout_peers_mooncake_and_nixl(self):
        """Prefill with SGLANG_DISAGG_STAGING_BUFFER=1 must not send STAGING_REQ
        to decode peers that use DCP relayout (which disables decode staging)."""
        # Mooncake
        mc_mgr = _make_prefill_mgr(cls=MooncakeKVManager, attn_tp_size=1, engine_rank=0)
        mc_mgr.enable_staging = True
        mc_mgr.kv_buffer_tensors = {"k_buffers": [], "v_buffers": [], "page_size": 16}
        mc_mgr.transfer_infos = {
            42: {"sess0": SimpleNamespace(is_dummy=False, mooncake_session_id="sess0")}
        }
        mc_mgr.decode_kv_args_table = {
            "sess0": SimpleNamespace(requires_dcp_relayout=True, dst_attn_tp_size=4)
        }
        with patch(
            "sglang.srt.disaggregation.common.staging_handler.prefetch_staging_reqs"
        ) as prefetch_mock:
            mc_mgr._prefetch_staging_reqs(42)
        prefetch_mock.assert_not_called()

        # NIXL
        nx_mgr = _make_prefill_mgr(cls=NixlKVManager, attn_tp_size=1, engine_rank=0)
        nx_mgr.enable_staging = True
        nx_mgr.kv_buffer_tensors = {"k_buffers": [], "v_buffers": [], "page_size": 16}
        nx_mgr._staging_ctx = SimpleNamespace(prefetched_rooms=set())
        nx_mgr.transfer_infos = {
            42: {"agent0": SimpleNamespace(is_dummy=False, agent_name="agent0")}
        }
        nx_mgr.decode_kv_args_table = {
            "agent0": SimpleNamespace(requires_dcp_relayout=True, decode_tp_size=4)
        }
        with patch(
            "sglang.srt.disaggregation.common.staging_handler.prefetch_staging_reqs"
        ) as prefetch_mock:
            nx_mgr._prefetch_staging_reqs(42)
        prefetch_mock.assert_not_called()
        self.assertIn(42, nx_mgr._staging_ctx.prefetched_rooms)

    def test_dcp_draft_peer_excludes_kv_only_links(self):
        """Under non-MLA TP2/DCP1 -> TP2/DCP2, target KV fans in from both P0 and P1,
        but draft KV is sharded over ordinary attn_tp so only P0->D0 and P1->D1
        may write draft rows (KV-only peers must not overwrite draft KV)."""
        for p_rank in range(2):
            mgr = _make_prefill_mgr(
                cls=MooncakeKVManager, attn_tp_size=2, engine_rank=p_rank
            )
            for d_rank in range(2):
                self.assertEqual(
                    mgr._is_dcp_draft_peer(dst_tp_rank=d_rank, dst_attn_tp_size=2),
                    p_rank == d_rank,
                )

        # Verify TP4 -> TP2/DCP2 maps P0,P1 -> D0 and P2,P3 -> D1
        for p_rank in range(4):
            mgr = _make_prefill_mgr(
                cls=NixlKVManager, attn_tp_size=4, engine_rank=p_rank
            )
            for d_rank in range(2):
                self.assertEqual(
                    mgr._is_dcp_draft_peer(dst_tp_rank=d_rank, dst_attn_tp_size=2),
                    (p_rank // 2) == d_rank,
                )

    def test_draft_only_peer_preserved_under_gqa_head_replication(self):
        """With H=2 in TP4/DCP1 -> TP4/DCP4, P1 and P3 are deduplicated from
        target KV (_is_dcp_kv_peer=False) yet remain the sole draft KV peers
        for D1 and D3 (_is_dcp_draft_peer=True)."""
        for p_rank in range(4):
            mgr = _make_prefill_mgr(
                cls=MooncakeKVManager,
                attn_tp_size=4,
                engine_rank=p_rank,
            )
            mgr.kv_args.total_kv_head_num = 2
            mgr.kv_args.kv_head_num = 1
            kv_peer = mgr._is_dcp_kv_peer(dst_attn_tp_size=4, dst_dcp_size=4)
            self.assertEqual(kv_peer, p_rank in (0, 2))
            for d_rank in range(4):
                draft_peer = mgr._is_dcp_draft_peer(
                    dst_tp_rank=d_rank, dst_attn_tp_size=4
                )
                self.assertEqual(draft_peer, p_rank == d_rank)

    def test_ascend_prepare_dcp_token_item_lens_accepts_dst_attn_tp_size(self):
        """AscendKVManager.prepare_dcp_token_item_lens override must accept
        dst_attn_tp_size passed by inherited MooncakeKVManager registration."""
        import inspect

        from sglang.srt.disaggregation.ascend.conn import AscendKVManager

        sig = inspect.signature(AscendKVManager.prepare_dcp_token_item_lens)
        self.assertIn("dst_attn_tp_size", sig.parameters)
        self.assertIsNone(sig.parameters["dst_attn_tp_size"].default)

    def test_uneven_pp_mha_kv_mapping_uses_hidden_kv_layers(self):
        """A 10-layer plain MHA model with PP3 middle stage [3, 6) must map
        V3/V4/V5 to destination indices 13/14/15 both with and without
        decode-only draft layers."""
        mgr = _make_prefill_mgr(cls=NixlKVManager, attn_tp_size=1, engine_rank=0)
        mgr.pp_size = 3
        mgr.kv_args.prefill_start_layer = 3
        mgr.kv_args.hidden_kv_layers = 10
        # No draft: 20 dst entries [K0..K9, V0..V9]
        _, _, dst_k, dst_v, n_layers = mgr.get_mha_kv_ptrs_with_pp(
            list(range(6)), list(range(20))
        )
        self.assertEqual(n_layers, 3)
        self.assertEqual(dst_k, [3, 4, 5])
        self.assertEqual(dst_v, [13, 14, 15])
        # Decode-only 1 draft layer: 22 dst entries [K0..K9, V0..V9, dK, dV]
        _, _, dst_k2, dst_v2, _ = mgr.get_mha_kv_ptrs_with_pp(
            list(range(6)), list(range(22))
        )
        self.assertEqual(dst_k2, [3, 4, 5])
        self.assertEqual(dst_v2, [13, 14, 15])

    def test_unported_backend_rejects_non_mla_dcp_relayout(self):
        """Backends that have not opted into _supports_non_mla_dcp_relayout
        (e.g. CommonKVManager / MoriKVManager) must reject non-MLA DCP relayout."""
        mgr = _make_prefill_mgr(cls=CommonKVManager, attn_tp_size=1, engine_rank=0)
        mgr._supports_non_mla_dcp_relayout = False
        with self.assertRaises(RuntimeError):
            mgr.requires_dcp_relayout(dst_dcp_size=2, dst_dcp_rank=0)

    def test_pp_mha_dcp_excludes_appended_draft_from_kv_half_split(self):
        """An 8-layer PP2 last stage [4, 8) with 1 appended draft layer (2 draft
        entries) must map target K/V to [4..7, 12..15] and draft K/V to [16, 17]."""
        nx_mgr = _make_prefill_mgr(
            cls=NixlKVManager,
            attn_tp_size=2,
            engine_rank=0,
            total_kv_heads=4,
            page_size=16,
            kv_item_lens=[16 * 2048] * 10,
            pp_size=2,
            prefill_start_layer=4,
        )
        nx_mgr.kv_args.num_draft_entries = 2
        nx_mgr.kv_args.hidden_kv_layers = 8
        peer_info = SimpleNamespace(
            unified_layout_error=None,
            requires_dcp_relayout=True,
            dst_kv_layer_ids=[],
            dst_kv_mem_kinds=["VRAM"] * 18,
            # Target entries (16): kv_tp_P=2 -> kv_tp_D=1 (2x head expand,
            # 16 * 2 * 2048). Draft entries (2): matching attn_tp=2 with
            # uncollapsed DCP2 rows widen page stride by dst_dcp_size.
            dst_kv_item_lens=[16 * 4096] * 16 + [16 * 2 * 2048] * 2,
            dst_dcp_size=2,
            dst_draft_rows_dcp_collapsed=False,
            decode_tp_size=2,
            decode_tp_rank=0,
        )
        nx_mgr._prepare_payload_xfer(peer_info)
        self.assertEqual(
            peer_info.dcp_dst_region_indices,
            [4, 5, 6, 7, 12, 13, 14, 15, 16, 17],
        )

        # Heterogeneous attention TP with non-MLA draft over NIXL must fail at
        # registration before any target RDMA writes are posted.
        hetero_peer = SimpleNamespace(
            unified_layout_error=None,
            requires_dcp_relayout=True,
            dst_kv_layer_ids=[],
            dst_kv_mem_kinds=["VRAM"] * 18,
            dst_kv_item_lens=[16 * 2048] * 16 + [16 * 2 * 2048] * 2,
            dst_dcp_size=2,
            dst_draft_rows_dcp_collapsed=False,
            decode_tp_size=4,
            decode_tp_rank=0,
        )
        with self.assertRaises(RuntimeError):
            nx_mgr._prepare_payload_xfer(hetero_peer)


if __name__ == "__main__":
    unittest.main()
