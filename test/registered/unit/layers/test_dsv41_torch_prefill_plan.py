"""CPU and CUDA unit regressions for the V4.1 torch prefill indexer plan caching
and batched candidate-consumer path (Issue #53123)."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.dsa.dsa_topk_backend import DSATopKBackend
from sglang.srt.layers.attention.dsv4.v41_indexer.dense_blocks import (
    BlockIds,
    DenseBlocksBackend,
)
from sglang.srt.layers.attention.dsv4.v41_indexer.full_topk import FullTopKIndexer
from sglang.srt.layers.attention.dsv4.v41_indexer.scoring import (
    _get_torch_prefill_plan,
    prefill_index_plan,
    prefill_k_slots,
    prefill_requests,
)
from sglang.srt.layers.attention.dsv4.v41_indexer.selector import TopKSelector
from sglang.srt.layers.attention.dsv4.v41_indexer.types import PrefillInputs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _make_cpu_fixture(
    *,
    req_pool_indices,
    seq_lens_cpu,
    positions,
    rows_per_request,
    req_rows=None,
    ratio=2,
    index_topk=4,
    index_plans=None,
    device_counts=True,
):
    rows = positions.numel()
    max_pool = int(req_pool_indices.max().item()) + 1
    max_seq = max(
        max(seq_lens_cpu, default=0), int(positions.max().item()) + 1 if rows else 1
    )
    req_to_token = (
        torch.arange(max_pool * max_seq, dtype=torch.int32).view(max_pool, max_seq) * 2
    )
    k_slots = prefill_k_slots(
        req_to_token=req_to_token,
        req_pool_indices=req_pool_indices,
        seq_lens_cpu=seq_lens_cpu,
        ratio=ratio,
    )
    pool = SimpleNamespace(
        get_low_ratio_index_k_dequant=lambda layer_id, slots: slots.float()[:, None]
    )
    indexer = SimpleNamespace(
        index_topk=index_topk,
        queries=lambda q, freqs: q[:, None, :],
        head_weights=lambda x: x.new_ones((x.shape[0], 1)),
        scores=lambda q, k, weights: q[:, 0, 0, None] * k[None, :, 0],
    )
    inputs = PrefillInputs(
        indexer=indexer,
        layer_id=0,
        compress_ratio=ratio,
        freqs_cis=torch.zeros(max_seq + 4, 1),
        x=torch.ones(rows, 1),
        q_lora=torch.ones(rows, 1),
        positions=positions,
        req_rows=req_rows,
        req_pool_indices=req_pool_indices,
        k_slots=k_slots,
        index_plans=index_plans,
        kv_page_table=torch.zeros(rows, 1, dtype=torch.int32),
        seq_lens_cpu=seq_lens_cpu,
        rows_per_request=rows_per_request,
        rows_per_request_device=(
            torch.tensor(rows_per_request, dtype=torch.int32)
            if rows_per_request is not None and device_counts
            else None
        ),
        out_raw_indices=torch.full((rows + 2, index_topk), 99, dtype=torch.int32),
        out_page_indices=torch.full((rows + 2, index_topk), 99, dtype=torch.int32),
    )
    return inputs, pool, req_to_token


class TestDSV41TorchPrefillPlan(CustomTestCase):
    def _reference_topk(self, inputs, req_rows, req_to_token):
        topk = inputs.indexer.index_topk
        expected_raw = torch.full_like(inputs.out_raw_indices, -1)
        expected_page = torch.full_like(inputs.out_page_indices, -1)
        for row, (request, position) in enumerate(
            zip(req_rows.tolist(), inputs.positions.tolist())
        ):
            visible = (position + 1) // inputs.compress_ratio
            picks = torch.arange(max(0, visible - topk), visible)
            expected_raw[row, : len(picks)] = picks.to(torch.int32)
            slots = (
                req_to_token[request, picks * inputs.compress_ratio]
                // inputs.compress_ratio
            )
            expected_page[row, : len(picks)] = slots.to(torch.int32)
        return expected_raw, expected_page

    def test_plan_caches_across_layers_and_eliminates_per_request_syncs(self):
        num_reqs = 16
        seq_lens_cpu = [40] * num_reqs
        rows_per_request = [6] * num_reqs
        req_pool_indices = torch.arange(num_reqs, dtype=torch.int32)
        positions = torch.cat(
            [torch.arange(34, 40, dtype=torch.int64) for _ in range(num_reqs)]
        )
        req_rows = torch.repeat_interleave(
            req_pool_indices.to(torch.int64),
            torch.tensor(rows_per_request, dtype=torch.int64),
        )
        plans = {}
        orig_tolist = torch.Tensor.tolist
        orig_item = torch.Tensor.item
        orig_nonzero = torch.Tensor.nonzero
        layer_counts = []

        for lid in range(4):
            counts = {"tolist": 0, "item": 0, "nonzero": 0}
            inputs, pool, _ = _make_cpu_fixture(
                req_pool_indices=req_pool_indices,
                seq_lens_cpu=seq_lens_cpu,
                positions=positions,
                rows_per_request=rows_per_request,
                req_rows=req_rows,
                index_plans=plans,
            )

            def wrap_tolist(self, _orig=orig_tolist, _c=counts):
                _c["tolist"] += 1
                return _orig(self)

            def wrap_item(self, _orig=orig_item, _c=counts):
                _c["item"] += 1
                return _orig(self)

            def wrap_nonzero(self, *args, _orig=orig_nonzero, _c=counts, **kwargs):
                _c["nonzero"] += 1
                return _orig(self, *args, **kwargs)

            with (
                patch.object(torch.Tensor, "tolist", wrap_tolist),
                patch.object(torch.Tensor, "item", wrap_item),
                patch.object(torch.Tensor, "nonzero", wrap_nonzero),
            ):
                for _req, chunks in prefill_requests(
                    inputs=inputs, token_to_kv_pool=pool
                ):
                    for _chunk in chunks:
                        pass
            layer_counts.append(counts)

        # Layer 0 builds the plan with a single batched .tolist() (0 .item/.nonzero).
        self.assertEqual(layer_counts[0], {"tolist": 1, "item": 0, "nonzero": 0})
        # Subsequent layers reuse the cached plan with zero host transfers.
        for lid in range(1, 4):
            self.assertEqual(layer_counts[lid], {"tolist": 0, "item": 0, "nonzero": 0})

    def test_index_plans_disjoint_from_deep_gemm_prefill_plan(self):
        req_pool_indices = torch.tensor([3, 1], dtype=torch.int32)
        seq_lens_cpu = [24, 18]
        rows_per_request = [4, 3]
        positions = torch.cat(
            [
                torch.arange(20, 24, dtype=torch.int64),
                torch.arange(15, 18, dtype=torch.int64),
            ]
        )
        plans = {}
        inputs, _, _ = _make_cpu_fixture(
            req_pool_indices=req_pool_indices,
            seq_lens_cpu=seq_lens_cpu,
            positions=positions,
            rows_per_request=rows_per_request,
            index_plans=plans,
        )
        dg_plan = prefill_index_plan(inputs)
        plans[inputs.compress_ratio] = dg_plan
        torch_plan = _get_torch_prefill_plan(inputs)
        self.assertIn(inputs.compress_ratio, plans)
        self.assertIn(("torch", inputs.compress_ratio), plans)
        self.assertIs(plans[inputs.compress_ratio], dg_plan)
        self.assertIs(plans[("torch", inputs.compress_ratio)], torch_plan)

    def test_plan_cache_invalidates_when_inputs_change(self):
        req_pool_indices = torch.tensor([5, 2], dtype=torch.int32)
        plans = {}
        inputs_a, _, _ = _make_cpu_fixture(
            req_pool_indices=req_pool_indices,
            seq_lens_cpu=[20, 20],
            positions=torch.tensor([10, 12, 14, 16], dtype=torch.int64),
            rows_per_request=[2, 2],
            index_plans=plans,
        )
        plan_a = _get_torch_prefill_plan(inputs_a)
        self.assertIs(_get_torch_prefill_plan(inputs_a), plan_a)

        # Late-layer tail swaps positions / rows_per_request on the same ratio.
        inputs_b, _, _ = _make_cpu_fixture(
            req_pool_indices=req_pool_indices,
            seq_lens_cpu=[20, 20],
            positions=torch.tensor([12, 16], dtype=torch.int64),
            rows_per_request=[1, 1],
            index_plans=plans,
        )
        plan_b = _get_torch_prefill_plan(inputs_b)
        self.assertIsNot(plan_b, plan_a)
        self.assertEqual([r.lc for r in plan_b.requests], [6, 8])

    def test_noncontiguous_interleaved_req_rows_deduplicated(self):
        req_pool_indices = torch.tensor([5, 2, 7], dtype=torch.int32)
        seq_lens_cpu = [24, 0, 28]
        req_rows = torch.tensor([7, 5, 7, 5, 7], dtype=torch.int64)
        positions = torch.tensor([12, 10, 18, 16, 22], dtype=torch.int64)
        inputs, pool, req_to_token = _make_cpu_fixture(
            req_pool_indices=req_pool_indices,
            seq_lens_cpu=seq_lens_cpu,
            positions=positions,
            rows_per_request=[2, 0, 3],
            req_rows=req_rows,
            index_plans={},
        )
        plan = _get_torch_prefill_plan(inputs)
        # Interleaved [7, 5, 7, 5, 7] must deduplicate to 2 requests, not 5 runs.
        self.assertEqual(len(plan.requests), 2)
        self.assertIsNone(plan.row_k_starts)

        with patch(
            "sglang.srt.layers.attention.dsv4.v41_indexer.full_topk.is_deep_select_supported",
            return_value=False,
        ):
            full_topk = FullTopKIndexer(
                token_to_kv_pool=pool,
                req_to_token=req_to_token,
                use_deep_gemm_prefill=False,
                use_deep_gemm_decode=False,
                selector=TopKSelector(DSATopKBackend.SGL_KERNEL),
            )
        full_topk.topk_prefill(inputs)
        expected_raw, expected_page = self._reference_topk(
            inputs, req_rows, req_to_token
        )
        torch.testing.assert_close(inputs.out_raw_indices, expected_raw)
        torch.testing.assert_close(inputs.out_page_indices, expected_page)

        # DenseBlocks publish + consume must also match on interleaved req_rows.
        dense = DenseBlocksBackend(
            token_to_kv_pool=pool,
            req_to_token=req_to_token,
            candidate_topk_blocks=8,
            candidate_block_size=8,
            use_deep_gemm_publish=False,
            use_deep_gemm_consume=False,
            selector=TopKSelector(DSATopKBackend.SGL_KERNEL),
        )
        published = dense.publish_prefill(inputs)
        self.assertIsInstance(published, BlockIds)
        torch.testing.assert_close(inputs.out_raw_indices, expected_raw)
        torch.testing.assert_close(inputs.out_page_indices, expected_page)
        inputs.out_raw_indices.fill_(99)
        inputs.out_page_indices.fill_(99)
        dense.consume_prefill(inputs, published)
        torch.testing.assert_close(inputs.out_raw_indices, expected_raw)
        torch.testing.assert_close(inputs.out_page_indices, expected_page)

    def test_mixed_empty_and_zero_visible_requests_including_trailing(self):
        req_pool_indices = torch.tensor([9, 2, 15, 4], dtype=torch.int32)
        seq_lens_cpu = [24, 0, 30, 1]
        rows_per_request = [3, 0, 4, 1]
        positions = torch.tensor([12, 14, 16, 10, 12, 20, 26, 0], dtype=torch.int64)
        req_rows = torch.repeat_interleave(
            req_pool_indices.to(torch.int64),
            torch.tensor(rows_per_request, dtype=torch.int64),
        )
        inputs, pool, req_to_token = _make_cpu_fixture(
            req_pool_indices=req_pool_indices,
            seq_lens_cpu=seq_lens_cpu,
            positions=positions,
            rows_per_request=rows_per_request,
            req_rows=req_rows,
            index_plans={},
        )
        dense = DenseBlocksBackend(
            token_to_kv_pool=pool,
            req_to_token=req_to_token,
            candidate_topk_blocks=8,
            candidate_block_size=8,
            use_deep_gemm_publish=False,
            use_deep_gemm_consume=False,
            selector=TopKSelector(DSATopKBackend.SGL_KERNEL),
        )
        published = dense.publish_prefill(inputs)
        expected_raw, expected_page = self._reference_topk(
            inputs, req_rows, req_to_token
        )
        torch.testing.assert_close(inputs.out_raw_indices, expected_raw)
        torch.testing.assert_close(inputs.out_page_indices, expected_page)
        dense.consume_prefill(inputs, published)
        torch.testing.assert_close(inputs.out_raw_indices, expected_raw)
        torch.testing.assert_close(inputs.out_page_indices, expected_page)


if __name__ == "__main__":
    unittest.main()
