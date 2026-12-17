"""Unit tests for Block-Interleave CP (PoolKeyIndexer + SFA + reorder round-trips)."""

from __future__ import annotations

import math
import os
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

import sglang.srt.hf_transformers  # noqa: F401
from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.kernels.ops.memory import (  # noqa: E402
    interleave_rows as interleave_rows_mod,
)
from sglang.srt.hardware_backend.npu.attention import (  # noqa: E402
    ascend_dsa_backend as dsa_mod,
)
from sglang.srt.hardware_backend.npu.attention.ascend_backend import (  # noqa: E402
    AscendAttnBackend,
    ForwardMetadata,
)
from sglang.srt.hardware_backend.npu.attention.ascend_dsa_backend import (  # noqa: E402
    AscendDSAAttnBackend,
    AscendDSAForwardMetadata,
    AscendDSAIndexerMetadata,
    _get_topk_npu,
)
from sglang.srt.layers.cp import base as cp_base  # noqa: E402
from sglang.srt.layers.cp.interleave import (  # noqa: E402
    InterleaveCPStrategy,
    _AsyncH2DRingBuffer,
    cp_interleave_to_sequence_order,
    cp_interleave_to_sequence_order_and_split,
    cp_sequence_to_interleave_order,
    get_cp_interleave_block_size,
    interleave_contiguous_runs,
    interleave_prefix_count,
    interleave_rows_per_request,
    warmup_interleave_rows,
)
from sglang.srt.layers.cp.padding import pad_logical_token_to_physical  # noqa: E402
from sglang.srt.layers.cp.utils import cp_interleave_input_ids  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.runtime_context import get_parallel  # noqa: E402


def _make_batch(extend_lens, prefix_lens, cp_metadata, positions=None):
    if positions is None:
        positions = torch.cat(
            [
                torch.arange(p, p + e, dtype=torch.int64)
                for p, e in zip(prefix_lens, extend_lens)
            ]
        )
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        batch_size=len(extend_lens),
        extend_seq_lens_cpu=list(extend_lens),
        extend_prefix_lens_cpu=list(prefix_lens),
        extend_seq_lens=torch.tensor(extend_lens, dtype=torch.int32),
        positions=positions,
        input_ids=torch.arange(sum(extend_lens), dtype=torch.int64),
        attn_cp_metadata=cp_metadata,
    )


def _simulate_all_gather_roundtrip(
    x: torch.Tensor,
    extend_lens: list[int],
    cp_size: int,
    block_size: int,
) -> tuple[torch.Tensor, torch.Tensor, list[torch.Tensor], int]:
    """Shard ``x`` across all CP ranks, simulate all-gather, and run sequence/interleave reorders."""
    strategy = InterleaveCPStrategy(cp_size=cp_size, block_size=block_size)
    with (
        get_parallel().override(attn_cp_size=cp_size, attn_cp_rank=0),
        patch.object(cp_base, "_STRATEGY", strategy),
    ):
        cp_meta = strategy.build_metadata(sum(extend_lens), None, extend_lens)
        pad_logical_token_to_physical(cp_meta)

    batch = _make_batch(extend_lens, [0] * len(extend_lens), cp_meta)
    rank_shards: list[torch.Tensor] = []
    for r in range(cp_size):
        with (
            get_parallel().override(attn_cp_size=cp_size, attn_cp_rank=r),
            patch.object(cp_base, "_STRATEGY", strategy),
        ):
            rank_shards.append(strategy.shard_hidden_states(x, batch))

    # All-gather concatenates equal-length padded rank shards in rank-major order.
    gathered_rank_major = torch.cat(rank_shards, dim=0)
    with (
        get_parallel().override(attn_cp_size=cp_size, attn_cp_rank=0),
        patch.object(cp_base, "_STRATEGY", strategy),
    ):
        restored_seq = cp_interleave_to_sequence_order(gathered_rank_major, batch)
        roundtrip_rank_major = cp_sequence_to_interleave_order(
            restored_seq, batch, gathered_rank_major.shape[0]
        )
    return restored_seq, roundtrip_rank_major, rank_shards, cp_meta.block_size


class TestBlockInterleaveMathAndRoundTrip(CustomTestCase):
    def test_production_divisible_shapes_roundtrip(self):
        cases = [
            ([13312], 16, 64),
            ([13312], 16, 32),
            ([13312, 13312, 6144], 16, 64),
            ([13312, 13312, 6144], 16, 32),
            ([8192, 8192, 8192, 8192], 16, 64),
            ([13312], 16, 1),
        ]
        for extend_lens, cp_size, block_size in cases:
            total = sum(extend_lens)
            x = torch.arange(total * 4, dtype=torch.float32).view(total, 4)
            restored, rt_rank, shards, eff_blk = _simulate_all_gather_roundtrip(
                x, extend_lens, cp_size, block_size
            )
            self.assertEqual(eff_blk, block_size)
            torch.testing.assert_close(restored, x)
            torch.testing.assert_close(rt_rank, torch.cat(shards, dim=0))

    def test_unaligned_and_short_shapes_roundtrip(self):
        cases = [
            ([65, 63], 2, 64),
            ([65, 63], 2, 32),
            ([17, 100, 3], 2, 32),
            ([17, 100, 3], 4, 16),
            ([500], 16, 64),  # shrinks eff_block so every rank gets >=1 token
            ([500], 16, 32),
            ([17], 4, 32),
            ([7, 13, 29, 3], 4, 8),
            ([65, 63], 2, 1),
        ]
        for extend_lens, cp_size, block_size in cases:
            total = sum(extend_lens)
            x = torch.arange(total * 3, dtype=torch.float32).view(total, 3)
            restored, rt_rank, shards, eff_blk = _simulate_all_gather_roundtrip(
                x, extend_lens, cp_size, block_size
            )
            self.assertGreaterEqual(eff_blk, 1)
            torch.testing.assert_close(restored, x)
            torch.testing.assert_close(rt_rank, torch.cat(shards, dim=0))

    def test_gather_kv_cache_roundtrip_matches_sequence_order(self):
        for extend_lens, cp_size, block_size in (
            ([128, 64], 4, 16),
            ([65, 63], 2, 32),
            ([17, 100, 3], 4, 16),
        ):
            total = sum(extend_lens)
            x = torch.arange(total * 5, dtype=torch.float32).view(total, 5)
            strategy = InterleaveCPStrategy(cp_size=cp_size, block_size=block_size)
            with (
                get_parallel().override(attn_cp_size=cp_size, attn_cp_rank=0),
                patch.object(cp_base, "_STRATEGY", strategy),
            ):
                cp_meta = strategy.build_metadata(total, None, extend_lens)
                pad_logical_token_to_physical(cp_meta)
            batch = _make_batch(extend_lens, [0] * len(extend_lens), cp_meta)
            shards = []
            for r in range(cp_size):
                with (
                    get_parallel().override(attn_cp_size=cp_size, attn_cp_rank=r),
                    patch.object(cp_base, "_STRATEGY", strategy),
                ):
                    shards.append(strategy.shard_hidden_states(x, batch))

            def _fake_all_gather(output, local_in):
                output.copy_(torch.cat(shards, dim=0))

            fake_group = SimpleNamespace(
                world_size=cp_size, all_gather_into_tensor=_fake_all_gather
            )
            with (
                get_parallel().override(
                    attn_cp_size=cp_size, attn_cp_rank=1, attn_cp_group=fake_group
                ),
                patch.object(cp_base, "_STRATEGY", strategy),
            ):
                gathered = strategy.gather_kv_cache(shards[1], batch)
            torch.testing.assert_close(gathered, x)

    def test_cp_interleave_input_ids_1d_matches_rank_major(self):
        extend_lens = [65, 63]
        total = sum(extend_lens)
        input_ids = torch.arange(100, 100 + total, dtype=torch.int64)
        cp_size, block_size = 2, 32
        strategy = InterleaveCPStrategy(cp_size=cp_size, block_size=block_size)
        with (
            get_parallel().override(attn_cp_size=cp_size, attn_cp_rank=0),
            patch.object(cp_base, "_STRATEGY", strategy),
        ):
            cp_meta = strategy.build_metadata(total, None, extend_lens)
            pad_logical_token_to_physical(cp_meta)
            batch = _make_batch(extend_lens, [0, 0], cp_meta)
            none_a2a = SimpleNamespace(is_none=lambda: True)
            with patch(
                "sglang.srt.layers.cp.utils.get_moe_a2a_backend",
                return_value=none_a2a,
            ):
                interleaved_1d = cp_interleave_input_ids(input_ids, batch)
            restored = cp_interleave_to_sequence_order(interleaved_1d, batch)
        torch.testing.assert_close(restored, input_ids)

    def test_rows_per_request_local_q_indices_and_contiguous_runs(self):
        extend_lens = [17, 100, 3]
        total = sum(extend_lens)
        cp_size, block_size = 2, 32
        strategy = InterleaveCPStrategy(cp_size=cp_size, block_size=block_size)

        all_global_seen = []
        for r in range(cp_size):
            with (
                get_parallel().override(attn_cp_size=cp_size, attn_cp_rank=r),
                patch.object(cp_base, "_STRATEGY", strategy),
            ):
                cp_meta = strategy.build_metadata(total, None, extend_lens)
                batch = _make_batch(extend_lens, [0, 0, 0], cp_meta)
                q_idx = strategy.local_q_indices(total, batch)
                counts = interleave_rows_per_request(
                    extend_lens, r, cp_size, block_size=block_size
                )
                q_lens_cpu, q_lens, bs_idx_cpu, bs_idx = strategy.shard_per_request(
                    extend_lens, batch.extend_seq_lens
                )
                runs = interleave_contiguous_runs(
                    extend_lens, r, cp_size, block_size=block_size
                )

            self.assertEqual(
                q_idx.numel(), interleave_prefix_count(total, r, cp_size, block_size)
            )
            self.assertEqual(sum(counts), q_idx.numel())
            self.assertEqual(q_lens_cpu, [c for c in counts if c > 0])
            self.assertEqual(q_lens.tolist(), q_lens_cpu)
            self.assertEqual(bs_idx.tolist(), bs_idx_cpu)
            self.assertEqual(sum(length for _, length in runs), q_idx.numel())

            # Verify every run corresponds to strictly consecutive global indices
            # belonging to the single declared request!
            req_starts = [0, 17, 117]
            req_ends = [17, 117, 120]
            cursor = 0
            for req_id, run_len in runs:
                seg = q_idx[cursor : cursor + run_len].tolist()
                self.assertEqual(seg, list(range(seg[0], seg[0] + run_len)))
                self.assertGreaterEqual(seg[0], req_starts[req_id])
                self.assertLessEqual(seg[-1] + 1, req_ends[req_id])
                cursor += run_len
            all_global_seen.extend(q_idx.tolist())

        # Partition across all ranks must cover [0, total) exactly once.
        self.assertEqual(sorted(all_global_seen), list(range(total)))

    def test_env_var_default_and_override(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_CP_INTERLEAVE_BLOCK_SIZE", None)
            self.assertEqual(get_cp_interleave_block_size(), 1)
        with patch.dict(os.environ, {"SGLANG_CP_INTERLEAVE_BLOCK_SIZE": "64"}):
            self.assertEqual(get_cp_interleave_block_size(), 64)


class TestBlockInterleavePKIAndSFAMetadata(CustomTestCase):
    def test_production_bs3_pki_and_sfa_metadata(self):
        # BS=3 [13312, 13312, 6144], CP16, C=64 -> 32 runs of 64 for BOTH PKI and SFA!
        prefix_lens = [117760, 98304, 65536]
        extend_lens = [13312, 13312, 6144]
        cp_size, cp_rank, block_size = 16, 7, 64
        strategy = InterleaveCPStrategy(cp_size=cp_size, block_size=block_size)

        with (
            get_parallel().override(attn_cp_size=cp_size, attn_cp_rank=cp_rank),
            patch.object(cp_base, "_STRATEGY", strategy),
        ):
            cp_meta = strategy.build_metadata(sum(extend_lens), None, extend_lens)
            pad_logical_token_to_physical(cp_meta)
            batch = _make_batch(extend_lens, prefix_lens, cp_meta)

            pool_table = torch.stack(
                [
                    torch.full((1024,), 10, dtype=torch.int32),
                    torch.full((1024,), 20, dtype=torch.int32),
                    torch.full((1024,), 30, dtype=torch.int32),
                ]
            )
            kv_table = torch.stack(
                [
                    torch.full((1024,), 100, dtype=torch.int32),
                    torch.full((1024,), 200, dtype=torch.int32),
                    torch.full((1024,), 300, dtype=torch.int32),
                ]
            )
            backend = AscendDSAAttnBackend.__new__(AscendDSAAttnBackend)
            backend.use_dsa = True
            backend.dsa_index_kpool = 4
            backend.forward_metadata = AscendDSAForwardMetadata(
                pool_page_table=pool_table,
                block_tables=kv_table,
            )

            # Enforce ZERO D2H syncs inside prepare_dsa_cp_metadata!
            def _forbid(*args, **kwargs):
                raise AssertionError("No D2H sync allowed in prepare_dsa_cp_metadata")

            with (
                patch.object(torch.Tensor, "item", _forbid),
                patch.object(torch.Tensor, "tolist", _forbid),
                patch.object(torch.Tensor, "cpu", _forbid),
                patch.object(torch, "nonzero", _forbid),
            ):
                backend.prepare_dsa_cp_metadata(batch)

        meta = backend.forward_metadata
        read = meta.cp_read_metadata
        self.assertIsNotNone(read)
        assert read is not None
        self.assertTrue(read.skip_sentinel)
        # PKI: B=32, actS1=64
        self.assertEqual(read.pool_query_ends.shape, (32,))
        self.assertEqual(
            read.pool_query_ends.tolist(), [64 * (i + 1) for i in range(32)]
        )
        self.assertEqual(read.pool_page_table.shape, (32, 1024))
        self.assertTrue(torch.all(read.pool_page_table[:13] == 10))
        self.assertTrue(torch.all(read.pool_page_table[13:26] == 20))
        self.assertTrue(torch.all(read.pool_page_table[26:] == 30))
        # SFA: B=32, actS1=64 (NOT 2048!)
        self.assertEqual(meta.block_tables.shape, (32, 1024))
        self.assertTrue(torch.all(meta.block_tables[:13] == 100))
        self.assertTrue(torch.all(meta.block_tables[13:26] == 200))
        self.assertTrue(torch.all(meta.block_tables[26:] == 300))
        self.assertEqual(
            meta.actual_seq_lengths_q.tolist(), [64 * (i + 1) for i in range(32)]
        )
        self.assertEqual(meta.actual_seq_lengths_kv.shape, (32,))
        # Verify exact causal endpoint of run 0: req 0, stripe 7 -> pos [117760+448 .. 117760+511]
        self.assertEqual(int(meta.actual_seq_lengths_kv[0].item()), 117760 + 512)
        self.assertEqual(int(read.pool_key_lens[0].item()), (117760 + 512) // 4)
        self.assertEqual(int(read.pool_tail_lens[0].item()), (117760 + 512) % 4)

    def test_request_boundary_splitting_and_non_kpool_ascend_backend(self):
        # [65, 63] with cp_size=2, C=64: rank 1 owns [64, 65) of req 0 + [65, 128) of req 1
        prefix_lens = [101, 203]
        extend_lens = [65, 63]
        cp_size, cp_rank, block_size = 2, 1, 64
        strategy = InterleaveCPStrategy(cp_size=cp_size, block_size=block_size)

        with (
            get_parallel().override(attn_cp_size=cp_size, attn_cp_rank=cp_rank),
            patch.object(cp_base, "_STRATEGY", strategy),
        ):
            cp_meta = strategy.build_metadata(sum(extend_lens), None, extend_lens)
            pad_logical_token_to_physical(cp_meta)
            batch = _make_batch(extend_lens, prefix_lens, cp_meta)

            kv_table = torch.tensor([[11, 12], [21, 22]], dtype=torch.int32)
            backend = AscendAttnBackend.__new__(AscendAttnBackend)
            backend.use_dsa = True
            backend.forward_metadata = ForwardMetadata(block_tables=kv_table)
            backend.prepare_dsa_cp_metadata(batch)

        fm = backend.forward_metadata
        # Must split into 2 runs [1, 63], NEVER merged into 1 run of 64!
        self.assertEqual(fm.actual_seq_lengths_q.tolist(), [1, 64])
        self.assertEqual(fm.block_tables.tolist(), [[11, 12], [21, 22]])
        # Run 0 end pos = 101 + 64 = 165 -> causal len 166
        # Run 1 end pos = 203 + 62 = 265 -> causal len 266
        self.assertEqual(fm.actual_seq_lengths_kv.tolist(), [166, 266])

    def test_get_topk_npu_block_interleave_exact_causal_vs_single_query(self):
        # Unaligned prefixes (+1, +2, +3) and request boundary split inside stripe!
        prefix_lens = [101, 2, 307]
        extend_lens = [65, 37, 90]
        cp_size, cp_rank, block_size = 2, 1, 32
        pool_size, topk, head_dim, num_heads = 4, 64, 128, 8
        strategy = InterleaveCPStrategy(cp_size=cp_size, block_size=block_size)

        with (
            get_parallel().override(attn_cp_size=cp_size, attn_cp_rank=cp_rank),
            patch.object(cp_base, "_STRATEGY", strategy),
        ):
            cp_meta = strategy.build_metadata(sum(extend_lens), None, extend_lens)
            pad_logical_token_to_physical(cp_meta)
            batch = _make_batch(extend_lens, prefix_lens, cp_meta)

            page_table = torch.arange(3 * 16, dtype=torch.int32).view(3, 16)
            backend = AscendDSAAttnBackend.__new__(AscendDSAAttnBackend)
            backend.use_dsa = True
            backend.dsa_index_kpool = pool_size
            backend.forward_metadata = AscendDSAForwardMetadata(
                pool_page_table=page_table,
                block_tables=page_table.clone(),
            )
            backend.prepare_dsa_cp_metadata(batch)

        meta = backend.forward_metadata
        assert meta.cp_read_metadata is not None
        self.assertTrue(meta.cp_read_metadata.skip_sentinel)

        num_local = meta.cp_query_num_tokens
        assert num_local is not None
        local_pos_padded = batch.dsa_cp_local_positions
        output_rows = local_pos_padded.numel()

        gen = torch.Generator().manual_seed(777)
        pool_key = torch.randn(
            (48, 16, 1, head_dim), generator=gen, dtype=torch.bfloat16
        )
        query = torch.randn(
            (output_rows, num_heads, head_dim), generator=gen, dtype=torch.bfloat16
        )
        weights = torch.randn(
            (output_rows, num_heads), generator=gen, dtype=torch.float32
        )

        pool = SimpleNamespace(
            index_page_size=16,
            indexer_quant=False,
            indexer_kv_store_int8=False,
            layer_router=SimpleNamespace(
                read=lambda lid: SimpleNamespace(view=pool, view_layer_id=lid)
            ),
            get_index_k_buffer=lambda lid: pool_key,
        )
        prepare_mock = MagicMock(
            side_effect=AssertionError("sentinel prepare must be skipped")
        )
        indexer_mod = types.ModuleType("sgl_kernel_npu.operators.indexer")
        indexer_mod.prepare_pool_key_indexer_inputs = prepare_mock
        indexer_mod.pool_key_indexer = _reference_arch22_pool_key_indexer
        indexer_mod.pack_pool_key_indexer_indices = _reference_pack_indices

        with (
            patch.dict(sys.modules, {"sgl_kernel_npu.operators.indexer": indexer_mod}),
            patch.object(dsa_mod, "get_token_to_kv_pool", MagicMock(return_value=pool)),
        ):
            got = _get_topk_npu(
                layer_id=0,
                query=query,
                weights=weights,
                positions=local_pos_padded,
                metadata=AscendDSAIndexerMetadata(attn_metadata=meta),
                index_topk=topk,
                index_kpool=pool_size,
            )

        prepare_mock.assert_not_called()
        self.assertEqual(got.shape, (output_rows, topk + pool_size - 1))
        if output_rows > num_local:
            self.assertTrue(torch.all(got[num_local:] == -1))

        # Exact single-query reference (actS1=1) on the same local queries
        runs = interleave_contiguous_runs(
            extend_lens, cp_rank, cp_size, block_size=block_size
        )
        per_q_req = torch.tensor(
            [req_id for req_id, run_len in runs for _ in range(run_len)],
            dtype=torch.long,
        )
        local_pos = local_pos_padded[:num_local]
        causal = local_pos.to(torch.int64) + 1
        ref_raw, _ = _reference_arch22_pool_key_indexer(
            query=query[:num_local],
            pool_key=pool_key,
            weights=weights[:num_local].to(torch.bfloat16),
            pool_tail_k=causal % pool_size,
            actual_seq_q=torch.arange(1, num_local + 1, dtype=torch.int64),
            actual_seq_k=causal // pool_size,
            block_table=page_table.index_select(0, per_q_req),
            topk=topk,
            pool_size=pool_size,
            mask_mode=3,
            quant_mode=-1,
            return_value=False,
        )
        ref = _reference_pack_indices(
            ref_raw,
            local_pos,
            torch.arange(1, num_local + 1, dtype=torch.int64),
            topk,
            pool_size,
        )
        self.assertEqual(got[:num_local].tolist(), ref.tolist())


def _reference_arch22_pool_key_indexer(
    query: torch.Tensor,
    pool_key: torch.Tensor,
    weights: torch.Tensor,
    pool_tail_k: torch.Tensor,
    actual_seq_q: torch.Tensor,
    actual_seq_k: torch.Tensor,
    block_table: torch.Tensor,
    *,
    layout_q: str = "TND",
    layout_k: str = "PA_BBND",
    topk: int = 2048,
    pool_size: int = 4,
    mask_mode: int = 3,
    quant_mode: int = -1,
    return_value: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Faithful arch22 PoolKeyIndexer reference matching ops-transformer mask_mode=3."""
    assert layout_q == "TND" and layout_k == "PA_BBND"
    assert mask_mode == 3 and quant_mode == -1
    sparse_count = topk // pool_size
    width = topk + pool_size - 1
    head_dim = query.shape[-1]
    block_size = pool_key.shape[1]

    q_ends = [0, *actual_seq_q.tolist()]
    k_lens = actual_seq_k.tolist()
    tails = pool_tail_k.tolist()
    out_indices = []

    for req_idx, (q0, q1, k_len, tail_k) in enumerate(
        zip(q_ends, q_ends[1:], k_lens, tails)
    ):
        m = q1 - q0
        req_idx_out = torch.full((m, width), -1, dtype=torch.int32, device=query.device)
        if k_len > 0 and m > 0:
            num_pages = (k_len + block_size - 1) // block_size
            blocks = block_table[req_idx, :num_pages].to(torch.int64)
            keys = pool_key.index_select(0, blocks)[:, :, 0, :].reshape(-1, head_dim)[
                :k_len
            ]
            s = torch.einsum("qhd,kd->qhk", query[q0:q1].float(), keys.float()).relu()
            scores = (s * weights[q0:q1].float().unsqueeze(-1)).sum(dim=1) * (
                1.0 / math.sqrt(head_dim)
            )
            l_orig = k_len * pool_size + tail_k
            q_pos = torch.arange(m, device=query.device).unsqueeze(1) + l_orig - m
            valid_pools = torch.div(q_pos + 1, pool_size, rounding_mode="floor")
            p_idx = torch.arange(k_len, device=query.device).unsqueeze(0)
            scores = scores.masked_fill(p_idx >= valid_pools, -float("inf"))
            take = min(sparse_count, k_len)
            vals, pools = scores.topk(take, dim=-1, largest=True, sorted=True)
            offsets = torch.arange(pool_size, device=query.device)
            expanded = pools.unsqueeze(-1) * pool_size + offsets
            expanded = expanded.masked_fill(vals.unsqueeze(-1).isneginf(), -1)
            req_idx_out[:, : take * pool_size] = expanded.reshape(m, -1).to(torch.int32)
        if tail_k > 0 and m > 0:
            l_orig = k_len * pool_size + tail_k
            for row in range(m):
                gpos = l_orig - m + row
                vis_tail = max(0, min(tail_k, gpos - (l_orig - tail_k) + 1))
                for t in range(vis_tail):
                    req_idx_out[row, topk + t] = k_len * pool_size + t
        out_indices.append(req_idx_out)

    indices = torch.cat(out_indices, dim=0)
    values = query.new_empty((0,), dtype=torch.float32)
    return indices, values


def _reference_pack_indices(
    indices: torch.Tensor,
    positions: torch.Tensor,
    query_ends: torch.Tensor,
    topk: int,
    pool_size: int,
) -> torch.Tensor:
    width = topk + pool_size - 1
    if indices.shape[0] == 0:
        return indices[:, :width]
    valid = torch.arange(indices.shape[0], device=indices.device) < query_ends[-1]
    visible = torch.where(valid, positions, 0).to(torch.int64).unsqueeze(1) + 1
    tail_start = torch.div(visible, pool_size, rounding_mode="floor") * pool_size
    history = tail_start.clamp_max(topk)
    cols = torch.arange(width, device=indices.device).unsqueeze(0)
    result = torch.where(cols < history, indices[:, :width], -1)
    tail_col = cols - history
    tail_valid = (tail_col >= 0) & (tail_col < visible - tail_start)
    result = torch.where(tail_valid, (tail_start + tail_col).to(torch.int32), result)
    result = torch.where(valid.unsqueeze(1), result, -1)
    return result.to(torch.int32)


class _FakeNPUTensor(torch.Tensor):
    """CPU-backed tensor presenting ``device.type == 'npu'`` to Triton wrappers."""

    @property
    def device(self):
        return SimpleNamespace(type="npu")


def _as_fake_npu(t: torch.Tensor) -> _FakeNPUTensor:
    return torch.Tensor._make_subclass(_FakeNPUTensor, t, require_grad=False)


class _SimPtr:
    def __init__(self, buf: torch.Tensor, off: int | torch.Tensor = 0):
        self.buf = buf
        self.off = off

    def __add__(self, delta):
        return _SimPtr(self.buf, self.off + delta)


def _tensor_flat_storage(t: torch.Tensor) -> torch.Tensor:
    base = torch.Tensor.as_subclass(t, torch.Tensor)
    elems = (
        base.untyped_storage().nbytes() // base.element_size() - base.storage_offset()
    )
    return torch.empty(0, dtype=base.dtype).set_(
        base.untyped_storage(), base.storage_offset(), (max(1, elems),), (1,)
    )


def _run_triton_kernel_on_cpu(kernel, grid, args, kwargs):
    """Execute a Triton ``@triton.jit`` kernel body on CPU over ``grid``."""
    pid_box = [0, 0, 0]

    class _SimTL:
        int64 = torch.int64
        constexpr = int

        @staticmethod
        def program_id(axis: int) -> torch.Tensor:
            return torch.tensor(pid_box[axis], dtype=torch.int64)

        @staticmethod
        def arange(start: int, end: int) -> torch.Tensor:
            return torch.arange(start, end, dtype=torch.int64)

        @staticmethod
        def static_range(*r_args):
            return range(*r_args)

        @staticmethod
        def load(ptr: _SimPtr, mask, other=0):
            idx, m = torch.broadcast_tensors(
                torch.as_tensor(ptr.off, dtype=torch.int64),
                torch.as_tensor(mask, dtype=torch.bool),
            )
            safe_idx = torch.where(m, idx, 0)
            vals = ptr.buf[safe_idx]
            return torch.where(m, vals, torch.as_tensor(other, dtype=ptr.buf.dtype))

        @staticmethod
        def store(ptr: _SimPtr, val, mask):
            idx, m, v = torch.broadcast_tensors(
                torch.as_tensor(ptr.off, dtype=torch.int64),
                torch.as_tensor(mask, dtype=torch.bool),
                torch.as_tensor(val, dtype=ptr.buf.dtype),
            )
            ptr.buf[idx[m]] = v[m]

    sim_args = [
        _SimPtr(_tensor_flat_storage(a)) if isinstance(a, torch.Tensor) else a
        for a in args
    ]
    sim_kwargs = {k: v for k, v in kwargs.items() if k != "num_warps"}
    gx = grid[0]
    gy = grid[1] if len(grid) > 1 else 1
    gz = grid[2] if len(grid) > 2 else 1
    with patch.object(interleave_rows_mod, "tl", _SimTL):
        for px in range(gx):
            pid_box[0] = px
            for py in range(gy):
                pid_box[1] = py
                for pz in range(gz):
                    pid_box[2] = pz
                    kernel.fn(*sim_args, **sim_kwargs)


def _patch_triton_interleave_sim():
    launches: list[tuple[str, tuple[int, ...], dict]] = []

    def _make_mock(name, real_kernel):
        class _KernelProxy:
            def __getitem__(self, grid):
                def _launch(*args, **kwargs):
                    launches.append((name, tuple(grid), dict(kwargs)))
                    _run_triton_kernel_on_cpu(real_kernel, grid, args, kwargs)

                return _launch

        return _KernelProxy()

    return launches, patch.multiple(
        interleave_rows_mod,
        _interleave_rows_kernel=_make_mock(
            "interleave_rows", interleave_rows_mod._interleave_rows_kernel
        ),
        _interleave_rows_split3_kernel=_make_mock(
            "interleave_rows_split3",
            interleave_rows_mod._interleave_rows_split3_kernel,
        ),
    )


class TestDirection1Optimizations(CustomTestCase):
    def test_interleave_rows_block64_multirow_and_remainder_paths(self):
        cases = [
            # (tokens, cp_size, block_size, width, to_rank_major, pad_rank_rows, expect_rpp)
            (256, 4, 64, 512, False, 0, 4),
            (256, 4, 64, 512, True, 0, 4),
            # Unaligned tokens with rank_rows divisible by 4 -> multi-row + padding
            (259, 4, 64, 128, False, 68, 4),
            (259, 4, 64, 128, True, 68, 4),
            # Remainder path: to_rank_major=True with rank_rows % 4 != 0
            (259, 4, 64, 128, True, 67, 1),
            # Remainder path: width > 4096 falls back to ROWS_PER_PROG=1
            (128, 2, 64, 4200, False, 0, 1),
            (128, 2, 64, 4200, True, 0, 1),
            # Remainder path: block_size not divisible by 4
            (30, 3, 6, 32, False, 0, 1),
            (30, 3, 6, 32, True, 0, 1),
        ]
        launches, sim_ctx = _patch_triton_interleave_sim()
        with sim_ctx:
            for (
                tokens,
                cp_size,
                block_size,
                width,
                to_rank_major,
                rank_rows_override,
                expect_rpp,
            ) in cases:
                launches.clear()
                strategy = InterleaveCPStrategy(cp_size=cp_size, block_size=block_size)
                with (
                    get_parallel().override(attn_cp_size=cp_size, attn_cp_rank=0),
                    patch.object(cp_base, "_STRATEGY", strategy),
                ):
                    cp_meta = strategy.build_metadata(tokens, None, [tokens])
                    pad_logical_token_to_physical(cp_meta)
                    if rank_rows_override:
                        cp_meta.per_rank_actual_token = [rank_rows_override] * cp_size
                        cp_meta.max_rank_len = [rank_rows_override] * cp_size
                    batch = _make_batch([tokens], [0], cp_meta)

                    seq_cpu = torch.arange(tokens * width, dtype=torch.float32).view(
                        tokens, width
                    )
                    gathered_rows = cp_size * max(cp_meta.per_rank_actual_token)

                    if to_rank_major:
                        ref = cp_sequence_to_interleave_order(
                            seq_cpu, batch, gathered_rows
                        )
                        got = interleave_rows_mod.interleave_rows(
                            _as_fake_npu(seq_cpu.clone()),
                            cp_size,
                            gathered_rows,
                            to_rank_major=True,
                            block_size=block_size,
                        )
                    else:
                        rank_major_cpu = cp_sequence_to_interleave_order(
                            seq_cpu, batch, gathered_rows
                        )
                        ref = cp_interleave_to_sequence_order(rank_major_cpu, batch)
                        got = interleave_rows_mod.interleave_rows(
                            _as_fake_npu(rank_major_cpu.clone()),
                            cp_size,
                            tokens,
                            to_rank_major=False,
                            block_size=block_size,
                        )

                self.assertEqual(len(launches), 1)
                _, grid, kw = launches[0]
                self.assertEqual(kw["ROWS_PER_PROG"], expect_rpp)
                self.assertEqual(grid[0], math.ceil(got.shape[0] / expect_rpp))
                torch.testing.assert_close(
                    torch.Tensor.as_subclass(got, torch.Tensor), ref, rtol=0, atol=0
                )

    def test_interleave_rows_split_matches_interleave_plus_split(self):
        cases = [
            # Production KDA shape: [32768, 1796] -> [1536, 4, 256]
            (32768, 16, 64, (1536, 4, 256), 0, False),
            # Production KDA padded W8A8 slice: stride(0)=1808, width=1796
            (256, 4, 64, (1536, 4, 256), 12, True),
            # Unaligned + padded + strided input (simulating FP8 output slice)
            (131, 2, 64, (96, 4, 32), 16, True),
            (17, 4, 1, (12, 3, 8), 0, False),
            (0, 4, 64, (12, 3, 8), 0, False),
        ]
        launches, sim_ctx = _patch_triton_interleave_sim()
        with sim_ctx:
            for (
                tokens,
                cp_size,
                block_size,
                widths,
                col_pad,
                run_triton_sim,
            ) in cases:
                total_w = sum(widths)
                rank_rows = (
                    interleave_prefix_count(tokens, 0, cp_size, block_size)
                    if tokens > 0
                    else 0
                )
                gathered_rows = cp_size * rank_rows
                seq = torch.arange(tokens * total_w, dtype=torch.bfloat16).view(
                    tokens, total_w
                )

                strategy = InterleaveCPStrategy(cp_size=cp_size, block_size=block_size)
                with (
                    get_parallel().override(attn_cp_size=cp_size, attn_cp_rank=0),
                    patch.object(cp_base, "_STRATEGY", strategy),
                ):
                    cp_meta = strategy.build_metadata(tokens, None, [tokens])
                    if tokens > 0:
                        pad_logical_token_to_physical(cp_meta)
                    else:
                        cp_meta.per_rank_actual_token = [0] * cp_size
                        cp_meta.max_rank_len = [0] * cp_size
                    batch = (
                        _make_batch([tokens], [0], cp_meta)
                        if tokens > 0
                        else _make_batch(
                            [], [], cp_meta, positions=torch.empty(0, dtype=torch.int64)
                        )
                    )
                    rank_major = (
                        cp_sequence_to_interleave_order(seq, batch, gathered_rows)
                        if tokens > 0
                        else seq.new_empty((0, total_w))
                    )

                ref_splits = tuple(
                    t.contiguous() for t in torch.split(seq, list(widths), dim=-1)
                )
                cpu_splits = interleave_rows_mod.interleave_rows_split(
                    rank_major, cp_size, tokens, widths, block_size=block_size
                )
                for got_t, ref_t in zip(cpu_splits, ref_splits):
                    self.assertTrue(got_t.is_contiguous())
                    torch.testing.assert_close(got_t, ref_t, rtol=0, atol=0)

                if run_triton_sim or tokens <= 512:
                    launches.clear()
                    if col_pad > 0:
                        padded = torch.zeros(
                            (gathered_rows, total_w + col_pad), dtype=rank_major.dtype
                        )
                        padded[:, :total_w] = rank_major
                        triton_in = _as_fake_npu(padded[:, :total_w])
                    else:
                        triton_in = _as_fake_npu(rank_major.clone())

                    triton_splits = interleave_rows_mod.interleave_rows_split(
                        triton_in, cp_size, tokens, widths, block_size=block_size
                    )
                    if tokens > 0:
                        self.assertEqual(len(launches), 1)
                        _, _, kw = launches[0]
                        expect_rpp = (
                            4 if (block_size > 1 and block_size % 4 == 0) else 1
                        )
                        self.assertEqual(kw["ROWS_PER_PROG"], expect_rpp)
                    for got_t, ref_t in zip(triton_splits, ref_splits):
                        raw = torch.Tensor.as_subclass(got_t, torch.Tensor)
                        self.assertTrue(raw.is_contiguous())
                        torch.testing.assert_close(raw, ref_t, rtol=0, atol=0)

    def test_glm5_next_kda_pre_oproj_and_fused_input_split_equivalence(self):
        from sglang.srt.models.glm5_next import Glm5NextLinearAttention

        tokens, cp_size, block_size = 131, 2, 64
        hidden_size, num_heads, head_dim = 64, 4, 8
        proj_size = num_heads * head_dim  # 32
        split_sizes = [3 * proj_size, num_heads, 2 * head_dim]  # [96, 4, 16]

        torch.manual_seed(42)
        w_in = torch.randn(sum(split_sizes), hidden_size, dtype=torch.float32)
        w_fg = torch.randn(2, proj_size, head_dim, dtype=torch.float32)
        w_out = torch.randn(hidden_size, proj_size, dtype=torch.float32)
        bias_out = torch.randn(hidden_size, dtype=torch.float32)

        def _make_kda_stub(with_bias: bool = False, reduce_results: bool = False):
            mod = Glm5NextLinearAttention.__new__(Glm5NextLinearAttention)
            torch.nn.Module.__init__(mod)
            mod.hidden_size = hidden_size
            mod.head_dim = head_dim
            mod.num_heads = num_heads
            mod.local_num_heads = num_heads
            mod.do_fuse_qkvbfg = True
            mod.fuse_bfg = False
            mod.split_sizes = split_sizes
            mod._kda_fused_decode_max_tokens = 0
            mod.fused_qkvbfg_a_proj = lambda x: x @ w_in.t()
            mod.fused_fg_b_proj = lambda x: torch.bmm(x, w_fg.transpose(-1, -2))
            mod.o_norm = lambda y, g: y * torch.sigmoid(g)

            def _o_proj(x):
                out = x @ w_out.t()
                if with_bias:
                    out = out + bias_out
                return out, None

            class _OProj:
                def __init__(self):
                    self.bias = bias_out if with_bias else None
                    self.reduce_results = reduce_results

                def __call__(self, x):
                    return _o_proj(x)

            mod.o_proj = _OProj()

            def _fake_attn(forward_batch, mixed_qkv, a, b):
                q, k, v = torch.split(mixed_qkv, proj_size, dim=-1)
                return (q + 0.5 * k - 0.25 * v + a.squeeze(0) * 0.1).view(
                    1, mixed_qkv.shape[0], num_heads, head_dim
                )

            mod.attn = _fake_attn
            return mod

        strategy = InterleaveCPStrategy(cp_size=cp_size, block_size=block_size)
        with (
            get_parallel().override(attn_cp_size=cp_size, attn_cp_rank=0),
            patch.object(cp_base, "_STRATEGY", strategy),
        ):
            cp_meta = strategy.build_metadata(tokens, None, [tokens])
            pad_logical_token_to_physical(cp_meta)
            batch = _make_batch([tokens], [0], cp_meta)
            batch.logical_forward_mode = batch.forward_mode
            gathered_rows = cp_size * max(cp_meta.per_rank_actual_token)

            seq_hidden = torch.randn(tokens, hidden_size, dtype=torch.float32)
            rank_major_hidden = cp_sequence_to_interleave_order(
                seq_hidden, batch, gathered_rows
            )

            # Reference: sequence-order input + post-o_proj reorder
            kda_ref = _make_kda_stub(with_bias=False, reduce_results=False)
            seq_qkv, seq_beta, seq_fg, seq_g = kda_ref.forward_qkvbfg_fused(
                seq_hidden, batch
            )
            seq_attn_out = kda_ref.attn(
                batch, mixed_qkv=seq_qkv, a=seq_fg.unsqueeze(0), b=seq_beta.unsqueeze(0)
            )
            seq_attn_out = kda_ref.o_norm(
                seq_attn_out, seq_g.unflatten(-1, (-1, head_dim))
            )
            ref_no_bias = cp_sequence_to_interleave_order(
                kda_ref.o_proj(seq_attn_out.squeeze(0).flatten(-2))[0],
                batch,
                gathered_rows,
            )

            # 1) Pre-o_proj interleave on CPU: verify cp_sequence_to_interleave_order
            # receives [tokens, proj_size] (smaller) instead of [tokens, hidden_size].
            seen_widths: list[int] = []
            orig_seq_to_interleave = cp_sequence_to_interleave_order

            def _spy_seq_to_interleave(t, fb, gr):
                seen_widths.append(t.shape[-1])
                return orig_seq_to_interleave(t, fb, gr)

            with patch(
                "sglang.srt.layers.cp.interleave.cp_sequence_to_interleave_order",
                side_effect=_spy_seq_to_interleave,
            ):
                got_cpu = kda_ref.forward(rank_major_hidden, batch)
            self.assertEqual(seen_widths, [proj_size])
            torch.testing.assert_close(got_cpu, ref_no_bias, rtol=1e-5, atol=1e-5)

            # 2) Bias/reduce_results fallback still reorders AFTER o_proj and stays exact.
            kda_bias = _make_kda_stub(with_bias=True, reduce_results=False)
            seen_widths.clear()
            with patch(
                "sglang.srt.layers.cp.interleave.cp_sequence_to_interleave_order",
                side_effect=_spy_seq_to_interleave,
            ):
                got_bias = kda_bias.forward(rank_major_hidden, batch)
            self.assertEqual(seen_widths, [hidden_size])
            ref_bias = cp_sequence_to_interleave_order(
                kda_bias.o_proj(seq_attn_out.squeeze(0).flatten(-2))[0],
                batch,
                gathered_rows,
            )
            torch.testing.assert_close(got_bias, ref_bias, rtol=1e-5, atol=1e-5)

            # 3) Fused input-side split + pre-o_proj interleave via Triton simulator
            launches, sim_ctx = _patch_triton_interleave_sim()
            with sim_ctx:
                got_fused = kda_ref.forward(
                    _as_fake_npu(rank_major_hidden.clone()), batch
                )
            self.assertEqual(
                [name for name, _, _ in launches],
                ["interleave_rows_split3", "interleave_rows"],
            )
            torch.testing.assert_close(
                torch.Tensor.as_subclass(got_fused, torch.Tensor),
                ref_no_bias,
                rtol=1e-5,
                atol=1e-5,
            )

    def test_warmup_interleave_rows_warms_kda_oproj_and_split(self):
        hf_cfg = SimpleNamespace(
            model_type="glm5_next_text",
            kv_lora_rank=512,
            qk_rope_head_dim=0,
            linear_attn_config={"num_heads": 4, "head_dim": 128},
        )
        model_cfg = SimpleNamespace(
            hidden_size=4096,
            dtype=torch.bfloat16,
            hf_config=hf_cfg,
            hf_text_config=hf_cfg,
        )
        strategy = InterleaveCPStrategy(cp_size=16, block_size=64)
        with (
            get_parallel().override(
                attn_cp_size=16,
                attn_cp_rank=0,
                attn_tp_size=1,
                enable_cp_tp_group_sharing=False,
            ),
            patch(
                "sglang.srt.layers.cp.interleave.get_cp_strategy", return_value=strategy
            ),
            patch(
                "torch.empty",
                side_effect=lambda shape, **kw: SimpleNamespace(shape=shape, **kw),
            ),
            patch(
                "sglang.kernels.ops.memory.interleave_rows.interleave_rows"
            ) as mock_ir,
            patch(
                "sglang.kernels.ops.memory.interleave_rows.interleave_rows_split"
            ) as mock_irs,
        ):
            warmup_interleave_rows(model_cfg, torch.device("cuda", 0), 16)

        ir_specs = [
            (
                c.args[0].shape,
                c.kwargs.get("to_rank_major", False),
                c.kwargs.get("block_size", 1),
            )
            for c in mock_ir.call_args_list
        ]
        self.assertIn(((16, 512), True, 1), ir_specs)
        self.assertIn(((1024, 512), True, 64), ir_specs)
        irs_specs = [
            (c.args[0].shape, tuple(c.args[3]), c.kwargs.get("block_size", 1))
            for c in mock_irs.call_args_list
        ]
        self.assertEqual(
            irs_specs,
            [
                ((16, 1796), (1536, 4, 256), 1),
                ((1024, 1796), (1536, 4, 256), 64),
            ],
        )

    def test_prepare_dsa_cp_metadata_avoids_repeat_interleave(self):
        extend_lens = [133, 65, 19]
        prefix_lens = [10, 20, 30]
        cp_size, cp_rank = 4, 2

        for block_size in (64, 1):
            strategy = InterleaveCPStrategy(cp_size=cp_size, block_size=block_size)
            with (
                get_parallel().override(attn_cp_size=cp_size, attn_cp_rank=cp_rank),
                patch.object(cp_base, "_STRATEGY", strategy),
            ):
                cp_meta = strategy.build_metadata(sum(extend_lens), None, extend_lens)
                pad_logical_token_to_physical(cp_meta)
                batch = _make_batch(extend_lens, prefix_lens, cp_meta)

                pool_table = torch.arange(3 * 8, dtype=torch.int32).view(3, 8)
                kv_table = pool_table + 100
                backend = AscendDSAAttnBackend.__new__(AscendDSAAttnBackend)
                backend.use_dsa = True
                backend.dsa_index_kpool = 4
                backend.forward_metadata = AscendDSAForwardMetadata(
                    pool_page_table=pool_table,
                    block_tables=kv_table,
                )

                def _forbid_repeat(*args, **kwargs):
                    raise AssertionError("torch.repeat_interleave must not be called")

                with (
                    patch.object(torch, "repeat_interleave", _forbid_repeat),
                    patch.object(torch.Tensor, "repeat_interleave", _forbid_repeat),
                ):
                    backend.prepare_dsa_cp_metadata(batch)

                if block_size == 1:
                    total = sum(extend_lens)
                    local_idx = strategy.local_q_indices(total, batch)
                    expected_batch_ids = torch.cat(
                        [
                            torch.full((e,), i, dtype=torch.long)
                            for i, e in enumerate(extend_lens)
                        ]
                    ).index_select(0, local_idx)
                    torch.testing.assert_close(
                        backend.forward_metadata.cp_read_metadata.pool_page_table,
                        pool_table.index_select(0, expected_batch_ids),
                    )

    def test_cp_interleave_to_sequence_order_and_split_accepts_strided_kda_slice(self):
        # Simulate padded KDA [rows, 1808][:, :1796] view (stride=(1808, 1), non-contiguous)
        tokens, cp_size, block_size = 256, 4, 64
        widths = (1536, 4, 256)
        total_w = sum(widths)  # 1796
        col_pad = 12  # -> 1808
        strategy = InterleaveCPStrategy(cp_size=cp_size, block_size=block_size)
        with (
            get_parallel().override(attn_cp_size=cp_size, attn_cp_rank=0),
            patch.object(cp_base, "_STRATEGY", strategy),
        ):
            cp_meta = strategy.build_metadata(tokens, None, [tokens])
            pad_logical_token_to_physical(cp_meta)
            batch = _make_batch([tokens], [0], cp_meta)
            seq = torch.arange(tokens * total_w, dtype=torch.bfloat16).view(
                tokens, total_w
            )
            rank_major = cp_sequence_to_interleave_order(seq, batch, tokens)
            padded = torch.zeros((tokens, total_w + col_pad), dtype=torch.bfloat16)
            padded[:, :total_w] = rank_major
            strided_view = _as_fake_npu(padded[:, :total_w])
            self.assertEqual(strided_view.stride(), (1808, 1))
            self.assertFalse(strided_view.is_contiguous())

            launches, sim_ctx = _patch_triton_interleave_sim()
            with sim_ctx:
                outs = cp_interleave_to_sequence_order_and_split(
                    strided_view, batch, widths
                )
            self.assertEqual(
                [name for name, _, _ in launches], ["interleave_rows_split3"]
            )
            self.assertEqual(launches[0][2].get("ROWS_PER_PROG"), 4)
            refs = torch.split(seq, list(widths), dim=-1)
            for got_t, ref_t in zip(outs, refs):
                raw = torch.Tensor.as_subclass(got_t, torch.Tensor)
                self.assertTrue(raw.is_contiguous())
                torch.testing.assert_close(raw, ref_t, rtol=0, atol=0)

    def test_maybe_warmup_npu_triton_kernels(self):
        from sglang.srt.model_executor import model_runner as mr_mod
        from sglang.srt.model_executor.model_runner import ModelRunner
        from sglang.srt.platforms import current_platform

        runner = ModelRunner.__new__(ModelRunner)
        runner.device = "cpu"
        runner.page_size = 128
        runner.model_config = SimpleNamespace(vocab_size=154880)

        # No-op on CPU or non-NPU
        with patch.object(mr_mod, "_is_npu", False):
            runner.maybe_warmup_npu_triton_kernels()

        runner.device = "npu:0"
        alloc_kernel_launches = []
        alloc_indices_calls = []
        row_argmax_calls = []

        class _FakeAllocKernel:
            def __getitem__(self, grid):
                def _launch(*args):
                    alloc_kernel_launches.append(tuple(grid))

                return _launch

        def _fake_alloc_indices(
            pre_lens,
            seq_lens,
            last_loc,
            free_pages,
            page_size,
            out_indices,
            max_tok,
            num_new_pages=None,
        ):
            alloc_indices_calls.append((pre_lens.numel(), page_size, num_new_pages))

        def _fake_row_argmax(x):
            row_argmax_calls.append(tuple(x.shape))
            return torch.empty(x.shape[0], dtype=torch.int64)

        fake_mem_cache_mod = types.ModuleType("sgl_kernel_npu.operators.mem_cache")
        fake_mem_cache_mod.alloc_extend_indices = _fake_alloc_indices
        fake_sample_mod = types.ModuleType("sgl_kernel_npu.operators.sample")
        fake_sample_mod.row_argmax = _fake_row_argmax
        fake_alloc_mod = types.ModuleType("sglang.kernels.ops.memory.allocator")
        fake_alloc_mod.alloc_extend_kernel = _FakeAllocKernel()

        orig_empty = torch.empty
        orig_zeros = torch.zeros
        orig_ones = torch.ones
        orig_full = torch.full
        orig_arange = torch.arange

        with (
            patch.object(mr_mod, "_is_npu", True),
            patch.object(
                type(current_platform.capabilities),
                "supports_triton",
                new_callable=unittest.mock.PropertyMock,
                return_value=True,
            ),
            patch("torch.device", return_value=SimpleNamespace(type="npu")),
            patch(
                "torch.zeros",
                side_effect=lambda *a, **kw: orig_zeros(a[0], dtype=kw.get("dtype")),
            ),
            patch(
                "torch.ones",
                side_effect=lambda *a, **kw: orig_ones(a[0], dtype=kw.get("dtype")),
            ),
            patch(
                "torch.full",
                side_effect=lambda shape, fill, **kw: orig_full(
                    shape, fill, dtype=kw.get("dtype")
                ),
            ),
            patch(
                "torch.arange",
                side_effect=lambda *a, **kw: orig_arange(
                    a[0], a[1], dtype=kw.get("dtype")
                ),
            ),
            patch(
                "torch.empty",
                side_effect=lambda shape, **kw: orig_empty(
                    shape, dtype=kw.get("dtype")
                ),
            ),
            patch.dict(
                sys.modules,
                {
                    "sglang.kernels.ops.memory.allocator": fake_alloc_mod,
                    "sgl_kernel_npu.operators.mem_cache": fake_mem_cache_mod,
                    "sgl_kernel_npu.operators.sample": fake_sample_mod,
                },
            ),
        ):
            runner.maybe_warmup_npu_triton_kernels()

        self.assertEqual(alloc_kernel_launches, [(bs,) for bs in range(1, 9)])
        self.assertEqual(
            alloc_indices_calls,
            [(bs, 128, nnp) for bs in range(1, 9) for nnp in (1, 200)],
        )
        self.assertEqual(row_argmax_calls, [(bs, 154880) for bs in range(1, 9)])

    def test_async_h2d_ring_buffer_rotates_slots_and_grows(self):
        buf = _AsyncH2DRingBuffer(num_slots=4, min_capacity=4)
        to_calls = []
        created_caps = []

        class _MockHostTensor(torch.Tensor):
            @staticmethod
            def __new__(cls, data):
                return torch.Tensor._make_subclass(cls, data, require_grad=False)

            def to(self, *args, **kwargs):
                device = kwargs.get("device", args[0] if args else None)
                non_blocking = kwargs.get("non_blocking", False)
                to_calls.append(
                    (self.data_ptr(), str(device), non_blocking, self.clone())
                )
                return torch.tensor(self.tolist(), dtype=self.dtype)

        orig_empty = torch.empty

        def _fake_empty(size, *args, **kwargs):
            created_caps.append((size, kwargs.get("pin_memory", False)))
            return _MockHostTensor(orig_empty(size, dtype=kwargs.get("dtype")))

        fake_npu_dev = SimpleNamespace(type="npu", __str__=lambda s: "npu:0")

        with patch("torch.empty", side_effect=_fake_empty):
            r0 = buf.copy_to([1, 2, 3], fake_npu_dev, torch.int64)
            r1 = buf.copy_to([4, 5], fake_npu_dev, torch.int64)
            r2 = buf.copy_to([6, 7, 8, 9], fake_npu_dev, torch.int64)
            r3 = buf.copy_to([10], fake_npu_dev, torch.int64)
            # 5th call wraps to slot 0 and grows capacity cleanly when size > 4.
            r4 = buf.copy_to([11, 12, 13, 14, 15, 16], fake_npu_dev, torch.int64)
            # 6th call wraps to slot 1 and reuses slot 1 without reallocating.
            r5 = buf.copy_to([17, 18], fake_npu_dev, torch.int64)

        self.assertEqual(len({c[0] for c in to_calls[:4]}), 4)
        self.assertNotIn(to_calls[4][0], {c[0] for c in to_calls[:4]})
        self.assertEqual(to_calls[5][0], to_calls[1][0])
        self.assertTrue(all(nb for _, _, nb, _ in to_calls))
        self.assertEqual(created_caps[0], (4, True))
        self.assertEqual(created_caps[-1], (6, True))
        self.assertEqual(len(created_caps), 5)
        self.assertEqual(r0.tolist(), [1, 2, 3])
        self.assertEqual(r1.tolist(), [4, 5])
        self.assertEqual(r2.tolist(), [6, 7, 8, 9])
        self.assertEqual(r3.tolist(), [10])
        self.assertEqual(r4.tolist(), [11, 12, 13, 14, 15, 16])
        self.assertEqual(r5.tolist(), [17, 18])

    def test_moe_num_token_non_padded_caches_device_scalar(self):
        strategy = InterleaveCPStrategy(cp_size=8, block_size=64)
        with get_parallel().override(attn_cp_size=8, attn_cp_rank=3):
            cp_meta = SimpleNamespace(
                per_rank_logical_token=[2048] * 8,
                per_rank_actual_token=[2048] * 8,
                moe_local_token_count=None,
            )
            batch1 = SimpleNamespace(
                attn_cp_metadata=cp_meta,
                input_ids=torch.zeros(4, dtype=torch.int64),
            )
            cp_meta2 = SimpleNamespace(
                per_rank_logical_token=[2048] * 8,
                per_rank_actual_token=[2048] * 8,
                moe_local_token_count=None,
            )
            batch2 = SimpleNamespace(
                attn_cp_metadata=cp_meta2,
                input_ids=torch.zeros(4, dtype=torch.int64),
            )
            with patch(
                "torch.tensor", side_effect=AssertionError("sync H2D forbidden")
            ):
                out1 = strategy.moe_num_token_non_padded(batch1)
                out2 = strategy.moe_num_token_non_padded(batch2)
            self.assertIs(out1, out2)
            self.assertEqual(int(out1.item()), 2048)
            self.assertEqual(out1.dtype, torch.int32)

    def test_prepare_dsa_cp_metadata_packs_nonblocking_h2d(self):
        extend_lens = [13312, 3072]
        prefix_lens = [117760, 117760]
        cp_size, cp_rank = 8, 0
        strategy = InterleaveCPStrategy(cp_size=cp_size, block_size=64)
        with (
            get_parallel().override(attn_cp_size=cp_size, attn_cp_rank=cp_rank),
            patch.object(cp_base, "_STRATEGY", strategy),
        ):
            cp_meta = strategy.build_metadata(sum(extend_lens), None, extend_lens)
            pad_logical_token_to_physical(cp_meta)
            batch = _make_batch(extend_lens, prefix_lens, cp_meta)
            pool_table = torch.arange(2 * 8, dtype=torch.int32).view(2, 8)
            kv_table = pool_table + 100
            backend = AscendDSAAttnBackend.__new__(AscendDSAAttnBackend)
            backend.use_dsa = True
            backend.dsa_index_kpool = 4
            backend.forward_metadata = AscendDSAForwardMetadata(
                pool_page_table=pool_table,
                block_tables=kv_table,
            )

            def _forbid_cumsum(*args, **kwargs):
                raise AssertionError("run_lens.cumsum on device must be avoided")

            with patch.object(torch.Tensor, "cumsum", _forbid_cumsum):
                backend.prepare_dsa_cp_metadata(batch)

            runs = interleave_contiguous_runs(
                extend_lens, cp_rank, cp_size, block_size=64
            )
            expected_q_ends = []
            acc = 0
            for _, ln in runs:
                acc += ln
                expected_q_ends.append(acc)
            expected_req_ids = torch.tensor(
                [req_idx for req_idx, _ in runs], dtype=torch.long
            )
            self.assertEqual(
                backend.forward_metadata.cp_read_metadata.pool_query_ends.tolist(),
                expected_q_ends,
            )
            torch.testing.assert_close(
                backend.forward_metadata.cp_read_metadata.pool_page_table,
                pool_table.index_select(0, expected_req_ids),
            )


if __name__ == "__main__":
    unittest.main()
