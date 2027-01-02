"""TP row sharding for the V4.1 prefill and verify indexers."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4.index_logits import (
    flat_index_logits_row_alignment,
    flat_index_logits_rows_per_tile,
)
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.attention.dsv4.v41_indexer import dense_blocks
from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import DeepGEMMPrefillData
from sglang.srt.layers.attention.dsv4.v41_indexer.selector import TopKSelector
from sglang.srt.layers.attention.dsv4.v41_indexer.types import RowShard
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class IndexerInputSink:
    """Stop at the GPU backend boundary, retaining the actual dispatch inputs."""

    def topk_prefill(self, inputs):
        self.inputs = inputs

    def publish_prefill(self, inputs):
        self.inputs = inputs

    def publish_prefill_graph(self, inputs, padded_rows, table):
        self.inputs = inputs


class TestPrefillQueryView(CustomTestCase):
    def test_narrow_preserves_global_k_and_slices_all_row_operands(self):
        data = DeepGEMMPrefillData(
            k_slots=torch.arange(30),
            request_starts=torch.tensor([0] * 5 + [10] * 3),
            lens_per_request=[10, 0, 20],
            rows_per_request=[5, 0, 3],
            compress_lens=torch.arange(8),
            q_fp4=torch.arange(8 * 2 * 64).view(8, 2, 64),
            q_sf=torch.arange(16).view(8, 2),
            weights=torch.arange(16).view(8, 2).float(),
        )
        for rows, counts in ((slice(3, 7), [2, 0, 2]), (slice(8, 8), [0, 0, 0])):
            with self.subTest(rows=rows):
                local = data.narrow(rows)
                self.assertEqual(local.rows_per_request, counts)
                self.assertEqual(local.num_rows, sum(counts))
                self.assertIs(local.k_slots, data.k_slots)
                self.assertIs(local.lens_per_request, data.lens_per_request)
                for field in (
                    "request_starts",
                    "compress_lens",
                    "q_fp4",
                    "q_sf",
                    "weights",
                ):
                    original = getattr(data, field)
                    view = getattr(local, field)
                    torch.testing.assert_close(view, original[rows])
                    self.assertEqual(
                        view.untyped_storage().data_ptr(),
                        original.untyped_storage().data_ptr(),
                    )
        self.assertEqual(data.rows_per_request, [5, 0, 3])

    @patch("torch.version.cuda", None)
    def test_shard_and_budget_tiles_share_mma_alignment(self):
        # Test the host-side alignment math, not GPU-specific wave rounding.
        # A CUDA-built torch can be present in CPU CI; probing its SM count
        # would initialize CUDA in the fork worker.
        for heads in (16, 32, 64):
            alignment = flat_index_logits_row_alignment(heads)
            tile = flat_index_logits_rows_per_tile(
                1024, 4096, heads=heads, budget_bytes=4096 * 4 * 13
            )
            self.assertEqual(tile % alignment, 0)
            self.assertLessEqual(tile, 13)


class TestVerifyRowShard(CustomTestCase):
    def shard(self, rows, rank, *, overlap=False, topk=2, tp=8, ratio=1, verify=True):
        selector = TopKSelector(DSATopKBackend.SGL_KERNEL)
        inputs = SimpleNamespace(
            req_rows=torch.empty(rows), compress_ratio=ratio, is_verify=verify
        )
        parallel = SimpleNamespace(
            attn_tp_rank=rank, attn_tp_group=None, attn_tp_size=8, tp_size=tp
        )
        with (
            patch.object(
                dense_blocks,
                "get_platform",
                return_value=SimpleNamespace(is_sm120=True),
            ),
            patch.object(dense_blocks, "get_parallel", return_value=parallel),
            envs.SGLANG_OPT_DSV4_INDEXER_TP_SHARD.override(True),
            envs.SGLANG_RAGGED_VERIFY_MODE.override("static"),
            envs.SGLANG_TOPK_V2_MODE.override(topk),
            envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.override(overlap),
        ):
            return dense_blocks._verify_row_shard(inputs, selector)

    def test_contiguous_rows(self):
        for rows, per_rank in ((72, 9), (102, 13), (120, 15)):
            for rank in range(8):
                with self.subTest(rows=rows, rank=rank):
                    shard = self.shard(rows, rank)
                    self.assertEqual(shard.rows_per_rank(rows), per_rank)
                    self.assertEqual(
                        shard.local_rows(rows),
                        slice(rank * per_rank, min(rows, (rank + 1) * per_rank)),
                    )

    def test_replicated_fallback(self):
        # At 42 rows the last rank would be empty. All ranks must skip the gather.
        for rank in range(8):
            self.assertIsNone(self.shard(42, rank))
        for kwargs in (
            dict(overlap=True),
            dict(topk=1),
            dict(tp=16),
            dict(verify=False),
            dict(ratio=2),
        ):
            with self.subTest(**kwargs):
                self.assertIsNone(self.shard(72, 0, **kwargs))


class TestDenseBlocksPrefillRowShard(CustomTestCase):
    def test_sharded_publish_and_consume_match_unsharded(self):
        import threading

        # 10 rows across world=4 with row_align=2 -> rows_per_rank=4:
        #   rank 0: [0:4] (4 rows)
        #   rank 1: [4:8] (4 rows)
        #   rank 2: [8:10] (2 rows + 2 padded -1 rows)
        #   rank 3: [10:10] (0 rows + 4 padded -1 rows)
        num_rows = 10
        topk = 4
        topk_blocks = 3
        block_size = 8
        world = 4

        full_sel = (
            torch.arange(num_rows * topk, dtype=torch.int32).view(num_rows, topk) + 10
        )
        full_blk = (
            torch.arange(num_rows * topk_blocks, dtype=torch.int32).view(
                num_rows, topk_blocks
            )
            + 50
        )
        full_con = full_sel + 100

        class FakePool:
            def get_low_ratio_index_k_fp4(self, layer_id, slots):
                return (slots, slots)

        base_data = DeepGEMMPrefillData(
            k_slots=torch.arange(64, dtype=torch.int32),
            request_starts=torch.zeros(num_rows, dtype=torch.int32),
            lens_per_request=[32, 32],
            rows_per_request=[6, 4],
            compress_lens=torch.full((num_rows,), 32, dtype=torch.int32),
            q_fp4=torch.zeros((num_rows, 2, 64), dtype=torch.uint8),
            q_sf=torch.zeros((num_rows, 2), dtype=torch.uint8),
            weights=torch.ones((num_rows, 2), dtype=torch.float32),
        )

        selector = TopKSelector(DSATopKBackend.SGL_KERNEL)
        backend = dense_blocks.DenseBlocksBackend(
            token_to_kv_pool=FakePool(),
            req_to_token=torch.zeros((2, 64), dtype=torch.int32),
            candidate_topk_blocks=topk_blocks,
            candidate_block_size=block_size,
            use_deep_gemm_publish=True,
            use_deep_gemm_consume=True,
            selector=selector,
        )

        def fake_publish(*, data, fast_block_topk, **kwargs):
            self.assertTrue(fast_block_topk)
            off = data.q_fp4.storage_offset() // (2 * 64)
            n = data.num_rows
            return full_sel[off : off + n].clone(), full_blk[off : off + n].clone()

        def fake_consume(*, data, blocks, **kwargs):
            off = data.q_fp4.storage_offset() // (2 * 64)
            n = data.num_rows
            torch.testing.assert_close(blocks, full_blk[off : off + n])
            return full_con[off : off + n].clone()

        written_by_inputs = {}

        def record_write(self_d, sel, inp):
            written_by_inputs[id(inp)] = sel.clone()

        with (
            patch.object(
                dense_blocks, "get_deep_gemm_prefill_data", return_value=base_data
            ),
            patch.object(
                dense_blocks, "_publish_prefill_blocks", side_effect=fake_publish
            ),
            patch.object(
                dense_blocks, "_consume_prefill_blocks", side_effect=fake_consume
            ),
            patch.object(DeepGEMMPrefillData, "write_selection", record_write),
        ):
            # 1) Unsharded baseline (row_shard=None)
            unsharded_pub_in = SimpleNamespace(
                layer_id=20,
                row_shard=None,
                indexer=SimpleNamespace(index_topk=topk),
                reset_outputs=lambda: None,
            )
            ref_published = backend._deep_gemm_publish_prefill(unsharded_pub_in)
            ref_pub_sel = written_by_inputs[id(unsharded_pub_in)]
            ref_pub_blk = ref_published.blocks

            unsharded_con_in = SimpleNamespace(
                layer_id=24,
                row_shard=None,
                indexer=SimpleNamespace(index_topk=topk),
                reset_outputs=lambda: None,
            )
            backend._deep_gemm_consume_prefill(unsharded_con_in, ref_published)
            ref_con_sel = written_by_inputs[id(unsharded_con_in)]

            # 2) Real RowShard across 4 simulated TP ranks synchronized via a barrier
            barrier = threading.Barrier(world)
            sent_buffers = [None] * world
            recorded_sends = [[] for _ in range(world)]

            class SyncGroup:
                def __init__(self, rank: int):
                    self.rank = rank

                def all_gather_into_tensor(
                    self, gathered: torch.Tensor, local: torch.Tensor
                ) -> None:
                    sent_buffers[self.rank] = local.clone()
                    recorded_sends[self.rank].append(local.clone())
                    barrier.wait()
                    gathered.copy_(torch.cat(sent_buffers, dim=0))
                    barrier.wait()

            rank_results = [None] * world
            rank_errors = []

            def run_rank(r: int):
                try:
                    shard = RowShard(
                        group=SyncGroup(r), rank=r, world=world, row_align=2
                    )
                    pub_in = SimpleNamespace(
                        layer_id=20,
                        row_shard=shard,
                        indexer=SimpleNamespace(index_topk=topk),
                        reset_outputs=lambda: None,
                    )
                    published = backend._deep_gemm_publish_prefill(pub_in)
                    pub_sel = written_by_inputs[id(pub_in)]

                    con_in = SimpleNamespace(
                        layer_id=24,
                        row_shard=shard,
                        indexer=SimpleNamespace(index_topk=topk),
                        reset_outputs=lambda: None,
                    )
                    backend._deep_gemm_consume_prefill(con_in, published)
                    con_sel = written_by_inputs[id(con_in)]
                    rank_results[r] = (pub_sel, published.blocks, con_sel)
                except BaseException as exc:  # pragma: no cover
                    rank_errors.append(exc)
                    barrier.abort()

            threads = [
                threading.Thread(target=run_rank, args=(r,)) for r in range(world)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10)
            if rank_errors:
                raise rank_errors[0]

        # Inspect actual local tensors transmitted by each rank (including -1 tail padding)
        self.assertTrue(torch.all(recorded_sends[2][0][2:] == -1))
        self.assertTrue(torch.all(recorded_sends[2][1][2:] == -1))
        self.assertTrue(torch.all(recorded_sends[3][0] == -1))
        self.assertTrue(torch.all(recorded_sends[3][1] == -1))
        torch.testing.assert_close(recorded_sends[0][0][:, :topk], full_sel[0:4])
        torch.testing.assert_close(recorded_sends[0][0][:, topk:], full_blk[0:4])
        torch.testing.assert_close(recorded_sends[0][1], full_con[0:4])

        # Every rank's gathered result must match the unsharded reference
        for r in range(world):
            pub_sel, pub_blk, con_sel = rank_results[r]
            torch.testing.assert_close(pub_sel, ref_pub_sel)
            torch.testing.assert_close(pub_blk, ref_pub_blk)
            torch.testing.assert_close(con_sel, ref_con_sel)

    def test_fast_vs_slow_publish_prefill_blocks_parity(self):
        # Verify fast_block_topk=True produces identical sorted candidate blocks and
        # token selections to fast_block_topk=False across ragged causal lengths
        # (including partial tail blocks and rows shorter than topk_blocks * 8).
        torch.manual_seed(1234)
        num_rows = 6
        max_lc = 48
        topk = 6
        topk_blocks = 3
        block_size = 8
        compress_lens = torch.tensor([11, 24, 37, 48, 8, 19], dtype=torch.int32)
        logits_full = torch.randn((num_rows, max_lc), dtype=torch.float32) * 5.0
        # Ensure distinct values so top-k tie-breaking is deterministic
        logits_full += torch.arange(max_lc, dtype=torch.float32)[None, :] * 1e-4

        data = DeepGEMMPrefillData(
            k_slots=torch.arange(max_lc * 2, dtype=torch.int32),
            request_starts=torch.tensor([0, 0, 0, 0, 48, 48], dtype=torch.int32),
            lens_per_request=[48, 24],
            rows_per_request=[4, 2],
            compress_lens=compress_lens,
            q_fp4=torch.zeros((num_rows, 2, 64), dtype=torch.uint8),
            q_sf=torch.zeros((num_rows, 2), dtype=torch.uint8),
            weights=torch.ones((num_rows, 2), dtype=torch.float32),
        )

        class CpuSelector:
            def zero_offsets(self, lens):
                return torch.zeros_like(lens)

            def dense(self, scores, k, *, sorted=False):
                return scores.topk(k, dim=-1, sorted=sorted)

            def ragged(self, scores, lens, *, out, offsets=None):
                out.fill_(-1)
                for i in range(scores.shape[0]):
                    L = int(lens[i].item())
                    if L <= 0:
                        continue
                    k_eff = min(out.shape[1], L)
                    _, idx = scores[i, :L].topk(k_eff, sorted=True)
                    off = 0 if offsets is None else int(offsets[i].item())
                    out[i, :k_eff] = idx.to(torch.int32) + off

            def amax_blocks_ragged(
                self, logits, seq_lens, nblocks, *, out, offsets=None
            ):
                keys = torch.full(
                    (logits.shape[0], (logits.shape[1] + 7) // 8),
                    -torch.inf,
                    dtype=torch.float32,
                )
                for i in range(logits.shape[0]):
                    L = int(seq_lens[i].item())
                    nb = int(nblocks[i].item())
                    for b in range(nb):
                        end = min((b + 1) * 8, L)
                        keys[i, b] = logits[i, b * 8 : end].max()
                    if nb > 0:
                        keys[i, nb - 1] = torch.inf
                self.ragged(keys, nblocks, out=out, offsets=offsets)

            def order_candidates(self, blocks):
                padding = torch.iinfo(blocks.dtype).max
                ordered = torch.where(blocks < 0, padding, blocks).sort(dim=-1).values
                return ordered.masked_fill_(ordered == padding, -1)

        def fake_score_tiles(d, kv):
            yield slice(0, 3), logits_full[0:3].clone()
            yield slice(3, 6), logits_full[3:6].clone()

        def cpu_candidate_row_lens(lens, width):
            nb = (lens + 7) // 8
            kept = torch.minimum(nb, torch.tensor(width, dtype=torch.int32))
            valid = torch.where(lens > 0, 8 * (kept - 1) + (lens - 1) % 8 + 1, 0)
            return nb, valid

        selector = CpuSelector()
        with (
            patch.object(dense_blocks, "score_tiles", side_effect=fake_score_tiles),
            patch.object(
                dense_blocks, "candidate_row_lens", side_effect=cpu_candidate_row_lens
            ),
        ):
            sel_slow, blk_slow = dense_blocks._publish_prefill_blocks(
                data=data,
                kv=(data.k_slots, data.k_slots),
                topk=topk,
                topk_blocks=topk_blocks,
                block_size=block_size,
                selector=selector,
                fast_block_topk=False,
            )
            sel_fast, blk_fast = dense_blocks._publish_prefill_blocks(
                data=data,
                kv=(data.k_slots, data.k_slots),
                topk=topk,
                topk_blocks=topk_blocks,
                block_size=block_size,
                selector=selector,
                fast_block_topk=True,
            )

        torch.testing.assert_close(sel_fast, sel_slow)
        torch.testing.assert_close(blk_fast, blk_slow)
        # Also confirm newest block (len - 1) // 8 is present in every row
        for i, L in enumerate(compress_lens.tolist()):
            newest_blk = (L - 1) // 8
            self.assertIn(newest_blk, blk_fast[i].tolist())


if __name__ == "__main__":
    unittest.main()
