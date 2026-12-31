"""Verify query-row sharding invariants for DeepSeek-V4.1 NPU A2/A3 prefill indexers:

- Right-aligned causal visibility (mask_mode=3) matches unsharded execution for
  arbitrary TP widths, multi-request uneven splits, and ratio=1/2 compression.
- Sharded LightningIndexerV2 + SparseLightningIndexer produce exact unsharded
  top-k selections while keeping candidate_blocks rank-local and index-K writes
  replicated.
- Empty tail ranks skip scoring yet participate symmetrically in all-gather,
  and candidate/consumer shard mismatches raise RuntimeError.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")

maybe_stub_npu()  # must precede any import that pulls in torch_npu

import sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend as dsv4_backend
import sglang.srt.hardware_backend.npu.attention.dsv4_indexer_shard as shard_mod
import sglang.srt.hardware_backend.npu.dsv4.dsv4_rope as rope_mod
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (
    LowRatioCompressAscendBackendMixin,
)
from sglang.srt.hardware_backend.npu.attention.dsv4_indexer_shard import (
    Dsv41IndexerRowShard,
    plan_dsv41_indexer_row_shard,
)
from sglang.srt.model_executor.forward_mode import ForwardMode


class _NoopRope:
    @staticmethod
    def for_freqs(freqs_cis, rotary_emb=None):
        return _NoopRope()

    def get_cos_sin(self, positions, dtype, *, view_4d=True, **kwargs):
        n = int(positions.numel())
        shape = (n, 1, 1, 8) if view_4d else (n, 8)
        return torch.ones(shape, dtype=dtype), torch.zeros(shape, dtype=dtype)

    @staticmethod
    def apply_rotary_mul_inplace(*args, **kwargs):
        return None


class _LowRatioIndexerTestBackend(LowRatioCompressAscendBackendMixin):
    """Minimal concrete harness exercising LowRatioCompressAscendBackendMixin."""

    def __init__(
        self, *, topk: int = 4, cand_blocks: int = 3, cand_block_size: int = 2
    ):
        self._dsv4_compress_ratios = (0, 2, 1, 1)
        self._dsv4_unique_compress_ratios = [0, 2, 1]
        self._dsv4_has_low_ratio = True
        self._dsv4_index_topk = topk
        self._dsv4_index_n_heads = 4
        self._dsv4_index_head_dim = 16
        self._dsv41_candidate_source_layer = 2
        self._dsv41_candidate_topk_blocks = cand_blocks
        self._dsv41_candidate_block_size = cand_block_size
        self._dsv41_index_source_layers = (1, 2, 3)
        self.page_size = 8
        self.graph_mode = False
        self.forward_metadata = SimpleNamespace()
        self.token_to_kv_pool = SimpleNamespace()


def _ref_gather_k(k_pool, block_table_row, num_k):
    """Gather compressed index K for one request from PA_BBND [pages, page_size, 1, dim]."""
    page_size = int(k_pool.shape[1])
    if num_k == 0:
        return k_pool.new_empty((0, k_pool.shape[-1]))
    pos = torch.arange(num_k, dtype=torch.long)
    pages = block_table_row[pos // page_size].long()
    offs = pos % page_size
    return k_pool[pages, offs, 0, :]


def _ref_lightning_indexer_v2(
    q,
    k_pool,
    w,
    topk,
    *,
    cu_seqlens_q,
    seqused_k,
    cmp_residual_k,
    block_table,
    layout_q,
    layout_k,
    mask_mode,
    cmp_ratio,
    candidate_topk_blocks=None,
    candidate_block_size=None,
):
    """Reference A2/A3 LightningIndexerV2 with mask_mode=3 causal scoring."""
    assert layout_q == "TND" and layout_k == "PA_BBND" and mask_mode == 3
    total_q = int(q.shape[0])
    assert int(cu_seqlens_q[-1].item()) == total_q
    out_indices = torch.full((total_q, 1, topk), -1, dtype=torch.int32)
    out_blocks = (
        torch.full((total_q, 1, candidate_topk_blocks), -1, dtype=torch.int32)
        if candidate_topk_blocks is not None
        else None
    )

    num_reqs = int(cu_seqlens_q.numel()) - 1
    assert int(seqused_k.numel()) == num_reqs
    assert int(block_table.shape[0]) == num_reqs
    if cmp_ratio > 1:
        assert cmp_residual_k is not None and int(cmp_residual_k.numel()) == num_reqs
    else:
        assert cmp_residual_k is None

    for b in range(num_reqs):
        q_start = int(cu_seqlens_q[b].item())
        q_end = int(cu_seqlens_q[b + 1].item())
        q_len = q_end - q_start
        assert q_len > 0, "active-request filtering must not pass zero-length requests"
        k_cmp = int(seqused_k[b].item())
        residual = int(cmp_residual_k[b].item()) if cmp_residual_k is not None else 0
        seq_orig = k_cmp * cmp_ratio + residual
        k_req = _ref_gather_k(k_pool, block_table[b], k_cmp).float()
        for local_i in range(q_len):
            row = q_start + local_i
            orig_pos = (seq_orig - q_len) + local_i
            visible_k = (orig_pos + 1) // cmp_ratio
            assert visible_k <= k_cmp
            if visible_k == 0:
                continue
            scores = torch.relu(q[row].float() @ k_req[:visible_k].T)
            scores = (scores * w[row].float().unsqueeze(-1)).sum(dim=0)
            k_pick = min(topk, visible_k)
            picked = torch.topk(scores, k_pick, largest=True, sorted=True).indices
            out_indices[row, 0, :k_pick] = picked.to(torch.int32)
            if out_blocks is not None:
                n_blocks = (
                    visible_k + candidate_block_size - 1
                ) // candidate_block_size
                block_scores = torch.full((n_blocks,), float("-inf"))
                for blk in range(n_blocks):
                    s0 = blk * candidate_block_size
                    s1 = min(s0 + candidate_block_size, visible_k)
                    block_scores[blk] = scores[s0:s1].max()
                b_pick = min(candidate_topk_blocks, n_blocks)
                picked_blks = torch.topk(
                    block_scores, b_pick, largest=True, sorted=True
                ).indices
                out_blocks[row, 0, :b_pick] = picked_blks.to(torch.int32)

    if out_blocks is not None:
        return out_indices, None, out_blocks, torch.empty((0,), dtype=torch.int32)
    return out_indices, None


def _ref_sparse_lightning_indexer(
    q,
    k_pool,
    w,
    topk,
    candidate_indices,
    *,
    candidate_block_size,
    cu_seqlens_q,
    seqused_k,
    cmp_residual_k,
    block_table,
    layout_q,
    layout_k,
    mask_mode,
    cmp_ratio,
):
    """Reference A2/A3 SparseLightningIndexer scoring only inside candidate blocks."""
    assert layout_q == "TND" and layout_k == "PA_BBND" and mask_mode == 3
    total_q = int(q.shape[0])
    assert int(cu_seqlens_q[-1].item()) == total_q
    assert int(candidate_indices.shape[0]) == total_q
    out_indices = torch.full((total_q, 1, topk), -1, dtype=torch.int32)

    num_reqs = int(cu_seqlens_q.numel()) - 1
    assert int(seqused_k.numel()) == num_reqs
    assert int(block_table.shape[0]) == num_reqs

    for b in range(num_reqs):
        q_start = int(cu_seqlens_q[b].item())
        q_end = int(cu_seqlens_q[b + 1].item())
        q_len = q_end - q_start
        assert q_len > 0
        k_cmp = int(seqused_k[b].item())
        residual = int(cmp_residual_k[b].item()) if cmp_residual_k is not None else 0
        seq_orig = k_cmp * cmp_ratio + residual
        k_req = _ref_gather_k(k_pool, block_table[b], k_cmp).float()
        for local_i in range(q_len):
            row = q_start + local_i
            orig_pos = (seq_orig - q_len) + local_i
            visible_k = (orig_pos + 1) // cmp_ratio
            if visible_k == 0:
                continue
            cand_positions = []
            for blk_id in candidate_indices[row, 0].tolist():
                if blk_id < 0:
                    continue
                s0 = blk_id * candidate_block_size
                s1 = min(s0 + candidate_block_size, visible_k)
                if s0 < s1:
                    cand_positions.extend(range(s0, s1))
            if not cand_positions:
                continue
            pos_t = torch.tensor(cand_positions, dtype=torch.long)
            scores = torch.relu(q[row].float() @ k_req[pos_t].T)
            scores = (scores * w[row].float().unsqueeze(-1)).sum(dim=0)
            k_pick = min(topk, pos_t.numel())
            top_local = torch.topk(scores, k_pick, largest=True, sorted=True).indices
            out_indices[row, 0, :k_pick] = pos_t[top_local].to(torch.int32)
    return out_indices, None


class TestDsv41IndexerRowShardPlan(CustomTestCase):
    """Arithmetic invariants for right-aligned causal masking under row sharding."""

    def test_mask_mode3_causal_positions_match_unsharded_across_ratios(self):
        cases = [
            # Single-request odd-length split (hits ratio=2 odd-position boundaries).
            ([0], [11], 2),
            ([5], [11], 2),
            # Multi-request boundary where a prefix=0 token lands at rank 0's tail
            # (seqused_k=0, cmp_residual_k=1 under ratio=2).
            ([0, 0, 7], [2, 1, 8], 2),
            # 4-way split spanning one request across multiple ranks.
            ([3, 0, 12], [5, 7, 9], 4),
        ]
        for prefix_lens, extend_lens, tp_size in cases:
            seq_lens = [p + e for p, e in zip(prefix_lens, extend_lens)]
            cu = [0]
            for e in extend_lens:
                cu.append(cu[-1] + e)
            expected_tokens = [
                (req_idx, p + off)
                for req_idx, (p, e) in enumerate(zip(prefix_lens, extend_lens))
                for off in range(e)
            ]

            for ratio in (1, 2):
                with self.subTest(
                    prefix_lens=prefix_lens,
                    extend_lens=extend_lens,
                    tp_size=tp_size,
                    ratio=ratio,
                ):
                    reconstructed = []
                    full_seq_t = torch.tensor(seq_lens, dtype=torch.int32)
                    full_bt = torch.arange(len(seq_lens), dtype=torch.int32).view(-1, 1)
                    for rank in range(tp_size):
                        plan = plan_dsv41_indexer_row_shard(cu, tp_size, rank)
                        shard = Dsv41IndexerRowShard.from_plan(
                            plan, torch.device("cpu")
                        )
                        if shard.num_real == 0:
                            continue
                        local_seq = shard.local_seq_lens(full_seq_t)
                        local_bt = shard.select_block_table(full_bt)
                        seqused_k = local_seq // ratio
                        residual_k = local_seq % ratio if ratio > 1 else None
                        local_cu = shard.local_cu_seqlens_q.tolist()
                        self.assertEqual(local_cu[0], 0)
                        self.assertEqual(local_cu[-1], shard.num_real)
                        for idx in range(len(local_cu) - 1):
                            q_len = local_cu[idx + 1] - local_cu[idx]
                            self.assertGreater(q_len, 0)
                            orig_req = int(local_bt[idx, 0].item())
                            res = (
                                int(residual_k[idx].item())
                                if residual_k is not None
                                else 0
                            )
                            eff_seq = int(seqused_k[idx].item()) * ratio + res
                            for local_i in range(q_len):
                                orig_pos = (eff_seq - q_len) + local_i
                                reconstructed.append(
                                    (orig_req, orig_pos, (orig_pos + 1) // ratio)
                                )
                    self.assertEqual(
                        reconstructed,
                        [(r, p, (p + 1) // ratio) for r, p in expected_tokens],
                    )

    def test_empty_tail_ranks_and_non_contiguous_active_requests(self):
        # 5 tokens over TP=4 -> ranks own [2, 2, 1, 0] rows.
        plans = [plan_dsv41_indexer_row_shard([0, 5], 4, r) for r in range(4)]
        self.assertEqual([p.num_real for p in plans], [2, 2, 1, 0])
        self.assertEqual([p.rows_per_rank for p in plans], [2, 2, 2, 2])
        self.assertEqual(plans[3].active_req_ids, ())
        self.assertEqual(plans[3].local_cu_seqlens_q, (0,))

        # A zero-length middle request produces non-contiguous active_req_ids.
        plan = plan_dsv41_indexer_row_shard([0, 3, 3, 7], 2, 0)
        self.assertEqual(plan.active_req_ids, (0, 2))
        self.assertEqual(plan.local_cu_seqlens_q, (0, 3, 4))
        self.assertEqual(plan.local_tail_trim, (0, 3))
        shard = Dsv41IndexerRowShard.from_plan(plan, torch.device("cpu"))
        self.assertIsInstance(shard.req_selector, torch.Tensor)
        bt = torch.tensor([[10, 11], [20, 21], [30, 31]], dtype=torch.int32)
        self.assertEqual(shard.select_block_table(bt).tolist(), [[10, 11], [30, 31]])
        seq = torch.tensor([10, 99, 14], dtype=torch.int32)
        self.assertEqual(shard.local_seq_lens(seq).tolist(), [10, 11])


class TestDsv41A3IndexerRowShardBackend(CustomTestCase):
    """Multi-rank equivalence and gating checks for the A2/A3 low-ratio indexer path."""

    def _make_layer(
        self,
        *,
        layer_id,
        ratio,
        owns_k,
        is_candidate_source,
        uses_candidates,
        wq_weight,
        w_weight,
        wk_weight,
        topk=4,
        cand_blocks=3,
        cand_block_size=2,
        recorded_q_rows=None,
    ):
        def wq_b(ql):
            if recorded_q_rows is not None:
                recorded_q_rows.append(int(ql.shape[0]))
            return ql @ wq_weight.T, None

        def head_weights(x):
            return x @ w_weight.T

        indexer = SimpleNamespace(
            n_heads=4,
            index_head_dim=16,
            rope_head_dim=8,
            index_topk=topk,
            owns_k=owns_k,
            is_candidate_source=is_candidate_source,
            uses_candidates=uses_candidates,
            candidate_topk_blocks=cand_blocks,
            candidate_block_size=cand_block_size,
            wq_b=wq_b,
            head_weights=head_weights,
            wk=lambda latent: latent @ wk_weight.T,
            k_norm=lambda k: k,
        )
        return SimpleNamespace(
            layer_id=layer_id,
            compress_ratio=ratio,
            freqs_cis=torch.ones(64, 4, dtype=torch.complex64),
            rotary_emb=None,
            indexer=indexer,
        )

    def _run_pipeline(
        self,
        *,
        prefix_lens,
        extend_lens,
        tp_size,
        shard_enabled,
        min_rows=1,
    ):
        """Run ratio-2 full, ratio-1 candidate source, and ratio-1 consumer across ranks."""
        torch.manual_seed(20261224)
        seq_lens = [p + e for p, e in zip(prefix_lens, extend_lens)]
        cu_list = [0]
        for e in extend_lens:
            cu_list.append(cu_list[-1] + e)
        total_rows = cu_list[-1]
        num_reqs = len(extend_lens)

        hidden_dim = 12
        q_lora_dim = 10
        head_dim = 16
        n_heads = 4
        latent_dim = 16
        page_size = 4
        num_pages = 32

        x = torch.randn(total_rows, hidden_dim, dtype=torch.bfloat16)
        q_lora = torch.randn(total_rows, q_lora_dim, dtype=torch.bfloat16)
        positions = torch.tensor(
            [p + i for p, e in zip(prefix_lens, extend_lens) for i in range(e)],
            dtype=torch.int64,
        )
        latent_c2 = torch.randn(
            max(1, total_rows // 2 + num_reqs), latent_dim, dtype=torch.bfloat16
        )
        latent_c1 = torch.randn(total_rows, latent_dim, dtype=torch.bfloat16)

        k_pools_init = {
            lid: torch.randn(num_pages, page_size, 1, head_dim, dtype=torch.bfloat16)
            for lid in (1, 2, 3)
        }
        # Give each request disjoint pages so any wrong request-row lookup diverges.
        max_pages = max((s + page_size - 1) // page_size for s in seq_lens)
        bt_c1 = torch.arange(num_reqs * max_pages, dtype=torch.int32).view(
            num_reqs, max_pages
        )
        bt_c2 = torch.arange(num_reqs * max_pages, dtype=torch.int32).view(
            num_reqs, max_pages
        )

        weights = {
            lid: (
                torch.randn(n_heads * head_dim, q_lora_dim, dtype=torch.bfloat16) * 0.2,
                torch.randn(n_heads, hidden_dim, dtype=torch.bfloat16) * 0.2,
                torch.randn(head_dim, latent_dim, dtype=torch.bfloat16) * 0.2,
            )
            for lid in (1, 2, 3)
        }

        backends = []
        k_store_rows = [[] for _ in range(tp_size)]
        q_proj_rows = [[] for _ in range(tp_size)]
        op_calls = [{"indexer": 0, "sparse_indexer": 0} for _ in range(tp_size)]
        for r in range(tp_size):
            b = _LowRatioIndexerTestBackend()
            k_pools = {lid: t.clone() for lid, t in k_pools_init.items()}
            written = k_store_rows[r]
            b.token_to_kv_pool = SimpleNamespace(
                get_index_k=lambda lid, kp=k_pools: kp[lid],
                set_compress_buffer=lambda lid, slot, val, scale, is_idx, w=written: (
                    w.append((lid, int(val.shape[0])))
                ),
            )
            b.forward_metadata = SimpleNamespace(
                actual_seq_lengths_q_pa=torch.tensor(cu_list, dtype=torch.int32),
                actual_seq_lengths_q_pa_cpu=torch.tensor(cu_list, dtype=torch.int32),
                c1_index_page_table=bt_c1.clone(),
                c2_index_page_table=bt_c2.clone(),
                c1_loc=torch.full((total_rows,), -1, dtype=torch.int32),
                c2_loc=torch.full((latent_c2.shape[0],), -1, dtype=torch.int32),
                positions_cmp_padding_c1=positions.clone(),
                positions_cmp_padding_c2=torch.zeros(
                    latent_c2.shape[0], dtype=torch.int64
                ),
            )
            backends.append(b)

        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
            batch_size=num_reqs,
        )

        # Two-phase collective emulation: collect every rank's local shard first,
        # then copy the concatenated full buffer back into each rank's output.
        gather_count = 0
        layer_specs = [
            (1, 2, True, False, False, latent_c2),
            (2, 1, True, True, False, latent_c1),
            (3, 1, False, False, True, None),
        ]

        results_per_layer = {}
        with (
            envs.SGLANG_OPT_DSV4_INDEXER_TP_SHARD.override(shard_enabled),
            patch.object(dsv4_backend, "is_npu_arch35", return_value=False),
            patch.object(dsv4_backend, "_DSV41_INDEXER_TP_SHARD_MIN_ROWS", min_rows),
            patch.object(
                dsv4_backend, "is_in_breakable_cuda_graph", return_value=False
            ),
            patch.object(
                dsv4_backend,
                "get_attn_tp_context",
                return_value=SimpleNamespace(input_scattered=False),
            ),
            patch.object(rope_mod, "Dsv4NpuRoPE", _NoopRope),
        ):
            for lid, ratio, owns_k, is_cand, uses_cand, latent in layer_specs:
                rank_buffers = {}
                rank_outputs = {}

                def make_fake_all_gather(rank_id):
                    def _all_gather(output, inp):
                        nonlocal gather_count
                        rank_buffers[rank_id] = (output, inp.clone())
                        gather_count += 1

                    return _all_gather

                for r in range(tp_size):
                    wq_w, w_w, wk_w = weights[lid]
                    layer = self._make_layer(
                        layer_id=lid,
                        ratio=ratio,
                        owns_k=owns_k,
                        is_candidate_source=is_cand,
                        uses_candidates=uses_cand,
                        wq_weight=wq_w,
                        w_weight=w_w,
                        wk_weight=wk_w,
                        recorded_q_rows=q_proj_rows[r],
                    )

                    def _wrap_indexer(*args, _r=r, **kwargs):
                        op_calls[_r]["indexer"] += 1
                        return _ref_lightning_indexer_v2(*args, **kwargs)

                    def _wrap_sparse(*args, _r=r, **kwargs):
                        op_calls[_r]["sparse_indexer"] += 1
                        return _ref_sparse_lightning_indexer(*args, **kwargs)

                    fake_ops = SimpleNamespace(
                        indexer=_wrap_indexer,
                        sparse_indexer=_wrap_sparse,
                    )
                    fake_parallel = SimpleNamespace(
                        attn_tp_size=tp_size,
                        attn_tp_rank=r,
                        attn_cp_size=1,
                        attn_dcp_size=1,
                    )
                    with (
                        patch.object(
                            dsv4_backend, "_dsv41_a3_ops", return_value=fake_ops
                        ),
                        patch.object(
                            dsv4_backend, "get_parallel", return_value=fake_parallel
                        ),
                        patch.object(
                            shard_mod,
                            "attn_tp_all_gather_into_tensor",
                            side_effect=make_fake_all_gather(r),
                        ),
                    ):
                        backends[r]._low_ratio_index_topk(
                            layer, latent, x, q_lora, positions, forward_batch
                        )
                    rank_outputs[r] = getattr(
                        backends[r].forward_metadata, f"c{ratio}_topk_indices"
                    )

                if rank_buffers:
                    self.assertEqual(set(rank_buffers.keys()), set(range(tp_size)))
                    full_gathered = torch.cat(
                        [rank_buffers[r][1] for r in range(tp_size)], dim=0
                    )
                    for r in range(tp_size):
                        rank_buffers[r][0].copy_(full_gathered)
                results_per_layer[lid] = [
                    rank_outputs[r].clone() for r in range(tp_size)
                ]

        return SimpleNamespace(
            results=results_per_layer,
            backends=backends,
            k_store_rows=k_store_rows,
            q_proj_rows=q_proj_rows,
            op_calls=op_calls,
            gather_count=gather_count,
        )

    def test_sharded_full_pipeline_matches_unsharded_exact_topk(self):
        # Multi-request uneven total rows (T=11) under TP=2 (6+5) and TP=4 (3+3+3+2).
        prefix_lens = [2, 0, 5]
        extend_lens = [3, 4, 4]
        ref = self._run_pipeline(
            prefix_lens=prefix_lens,
            extend_lens=extend_lens,
            tp_size=1,
            shard_enabled=False,
        )
        for tp_size in (2, 4):
            with self.subTest(tp_size=tp_size):
                sharded = self._run_pipeline(
                    prefix_lens=prefix_lens,
                    extend_lens=extend_lens,
                    tp_size=tp_size,
                    shard_enabled=True,
                    min_rows=4,
                )
                # Only top-k is all-gathered (3 layers * tp_size);
                # candidate_blocks stays local.
                self.assertEqual(sharded.gather_count, 3 * tp_size)
                for lid in (1, 2, 3):
                    expected = ref.results[lid][0]
                    for r in range(tp_size):
                        torch.testing.assert_close(sharded.results[lid][r], expected)

                expected_real = [
                    plan_dsv41_indexer_row_shard([0, 3, 7, 11], tp_size, r).num_real
                    for r in range(tp_size)
                ]
                for r in range(tp_size):
                    self.assertEqual(sharded.k_store_rows[r], ref.k_store_rows[0])
                    self.assertEqual(sharded.q_proj_rows[r], [expected_real[r]] * 3)
                    cand_blocks = sharded.backends[
                        r
                    ].forward_metadata.dsv41_candidate_blocks[0]
                    self.assertEqual(cand_blocks.shape[0], expected_real[r])

    def test_empty_rank_skips_projection_and_still_participates_in_all_gather(self):
        # T=2 across TP=4 -> ranks 2 and 3 have 0 real rows.
        ref = self._run_pipeline(
            prefix_lens=[4],
            extend_lens=[2],
            tp_size=1,
            shard_enabled=False,
        )
        sharded = self._run_pipeline(
            prefix_lens=[4],
            extend_lens=[2],
            tp_size=4,
            shard_enabled=True,
            min_rows=1,
        )
        self.assertEqual(sharded.gather_count, 3 * 4)
        for lid in (1, 2, 3):
            for r in range(4):
                torch.testing.assert_close(sharded.results[lid][r], ref.results[lid][0])
        for r in (2, 3):
            self.assertEqual(sharded.q_proj_rows[r], [])
            self.assertEqual(sharded.op_calls[r], {"indexer": 0, "sparse_indexer": 0})

    def test_candidate_blocks_shard_mismatch_raises(self):
        # Even when row counts coincide (512 sharded vs 512 unsharded), a shard
        # identity mismatch between source and consumer must raise RuntimeError.
        backend = _LowRatioIndexerTestBackend()
        cu = torch.tensor([0, 1024], dtype=torch.int32)
        backend.forward_metadata = SimpleNamespace(
            actual_seq_lengths_q_pa=cu,
            actual_seq_lengths_q_pa_cpu=cu,
            c1_index_page_table=torch.zeros((1, 8), dtype=torch.int32),
        )
        fb = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            seq_lens=torch.tensor([1024], dtype=torch.int32),
        )
        parallel = SimpleNamespace(
            attn_tp_size=2, attn_tp_rank=0, attn_cp_size=1, attn_dcp_size=1
        )
        with (
            envs.SGLANG_OPT_DSV4_INDEXER_TP_SHARD.override(True),
            patch.object(dsv4_backend, "is_npu_arch35", return_value=False),
            patch.object(
                dsv4_backend, "is_in_breakable_cuda_graph", return_value=False
            ),
            patch.object(dsv4_backend, "get_parallel", return_value=parallel),
            patch.object(
                dsv4_backend,
                "get_attn_tp_context",
                return_value=SimpleNamespace(input_scattered=False),
            ),
        ):
            shard = backend._dsv41_a3_indexer_row_shard(fb, 1024)
            self.assertIsNotNone(shard)
            backend.forward_metadata.dsv41_candidate_blocks = (
                torch.zeros((512, 1, 3), dtype=torch.int32),
                torch.empty((0,), dtype=torch.int32),
            )
            backend.forward_metadata.dsv41_candidate_blocks_shard = shard
            layer = SimpleNamespace(
                layer_id=3,
                compress_ratio=1,
                indexer=SimpleNamespace(candidate_block_size=2),
            )
            with self.assertRaisesRegex(RuntimeError, "shard mismatch"):
                backend._dsv41_index_qsli_topk(
                    layer,
                    torch.zeros(512, 12),
                    torch.zeros(512, 10),
                    torch.arange(512),
                    fb,
                )

    def test_negative_gates_disable_sharding(self):
        cases = [
            ("env_off", {"env": False}),
            ("arch35_a5", {"arch35": True}),
            ("tp1", {"attn_tp_size": 1}),
            ("cp_active", {"attn_cp_size": 2}),
            ("dcp_active", {"attn_dcp_size": 2}),
            ("input_scattered", {"input_scattered": True}),
            ("graph_mode", {"graph_mode": True}),
            ("breakable_graph", {"breakable": True}),
            ("prefill_graph_state", {"prefill_graph_state": object()}),
            ("mode_decode", {"mode": ForwardMode.DECODE}),
            ("mode_verify", {"mode": ForwardMode.TARGET_VERIFY}),
            ("mode_draft_extend", {"mode": ForwardMode.DRAFT_EXTEND_V2}),
            ("mode_idle", {"mode": ForwardMode.IDLE}),
            ("below_min_rows", {"num_rows": 511, "cu": [0, 511]}),
            ("row_count_mismatch", {"num_rows": 512, "cu": [0, 513]}),
        ]
        for name, overrides in cases:
            with self.subTest(gate=name):
                backend = _LowRatioIndexerTestBackend()
                backend.graph_mode = overrides.get("graph_mode", False)
                cu = overrides.get("cu", [0, 512])
                num_rows = overrides.get("num_rows", 512)
                backend.forward_metadata = SimpleNamespace(
                    actual_seq_lengths_q_pa_cpu=torch.tensor(cu, dtype=torch.int32),
                    dsv4_prefill_graph_state=overrides.get("prefill_graph_state"),
                )
                fb = SimpleNamespace(
                    forward_mode=overrides.get("mode", ForwardMode.EXTEND),
                    seq_lens=torch.tensor([max(512, cu[-1])], dtype=torch.int32),
                )
                parallel = SimpleNamespace(
                    attn_tp_size=overrides.get("attn_tp_size", 2),
                    attn_tp_rank=0,
                    attn_cp_size=overrides.get("attn_cp_size", 1),
                    attn_dcp_size=overrides.get("attn_dcp_size", 1),
                )
                with (
                    envs.SGLANG_OPT_DSV4_INDEXER_TP_SHARD.override(
                        overrides.get("env", True)
                    ),
                    patch.object(
                        dsv4_backend,
                        "is_npu_arch35",
                        return_value=overrides.get("arch35", False),
                    ),
                    patch.object(
                        dsv4_backend,
                        "is_in_breakable_cuda_graph",
                        return_value=overrides.get("breakable", False),
                    ),
                    patch.object(dsv4_backend, "get_parallel", return_value=parallel),
                    patch.object(
                        dsv4_backend,
                        "get_attn_tp_context",
                        return_value=SimpleNamespace(
                            input_scattered=overrides.get("input_scattered", False)
                        ),
                    ),
                ):
                    self.assertIsNone(backend._dsv41_a3_indexer_row_shard(fb, num_rows))


if __name__ == "__main__":
    unittest.main()
