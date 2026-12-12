import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention.triton_backend import TritonMultiStepDraftBackend
from sglang.srt.layers.dp_attention import DpPaddingMode
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

FORWARD_BATCH_MODULE = "sglang.srt.model_executor.forward_batch_info"
TRITON_BACKEND_MODULE = "sglang.srt.layers.attention.triton_backend"


def make_draft_batch(counts, *, topk=1, device="cpu"):
    return ForwardBatch(
        forward_mode=ForwardMode.DECODE,
        batch_size=1,
        input_ids=torch.zeros(topk, dtype=torch.int64, device=device),
        req_pool_indices=torch.zeros(1, dtype=torch.int64, device=device),
        seq_lens=torch.tensor([5], dtype=torch.int32, device=device),
        seq_lens_cpu=torch.tensor([5], dtype=torch.int32),
        out_cache_loc=torch.arange(21, 21 + 3 * topk, device=device),
        seq_lens_sum=5,
        positions=torch.full((topk,), 5, device=device),
        global_num_tokens_cpu=counts,
        spec_info=SimpleNamespace(
            num_tokens_per_req=topk,
            is_draft_input=lambda: True,
            kv_indptr=None,
            kv_indices=None,
        ),
    )


def prepare_plan_batch(forward_batch, attn_tp_size):
    worker = EagleDraftWorker.__new__(EagleDraftWorker)
    worker.draft_runner = SimpleNamespace(
        enable_elastic_ep=False,
        is_draft_worker=True,
        model_config=SimpleNamespace(hf_config=SimpleNamespace()),
        attn_backend=SimpleNamespace(
            get_cpu_graph_seq_len_fill_value=lambda: 1,
            get_cuda_graph_seq_len_fill_value=lambda: 1,
        ),
    )
    module = FORWARD_BATCH_MODULE
    with (
        patch(
            f"{module}.get_parallel",
            return_value=SimpleNamespace(attn_tp_size=attn_tp_size),
        ),
        patch(
            f"{module}.get_exec",
            return_value=SimpleNamespace(
                graph=SimpleNamespace(
                    cuda_graph_config=SimpleNamespace(prefill=SimpleNamespace(bs=[]))
                )
            ),
        ),
        patch.object(
            DpPaddingMode, "get_dp_padding_mode", return_value=DpPaddingMode.MAX_LEN
        ),
        patch(f"{module}.dp_slot_in", return_value=0),
        patch(f"{module}.mambaish_config", return_value=None),
    ):
        return worker._prepare_eager_draft_metadata_batch(forward_batch)


def make_triton_backend(*, device, pool_size, attn_tp_size, runner_ids=None):
    runner = SimpleNamespace(
        device=device,
        req_to_token_pool=SimpleNamespace(size=pool_size),
        model_config=SimpleNamespace(
            get_max_num_attention_heads=lambda: 2 * attn_tp_size
        ),
        runner_ids=runner_ids,
        token_to_kv_pool=None,
        sliding_window_size=None,
    )
    module = TRITON_BACKEND_MODULE
    with (
        patch(
            f"{module}.TritonAttnBackend",
            return_value=Mock(max_kv_len=16, use_sliding_window_kv_pool=False),
        ),
        patch(f"{module}.resolve_draft_decode_window", return_value=(0, 0)),
        patch(
            f"{module}.get_parallel",
            return_value=SimpleNamespace(attn_tp_size=attn_tp_size),
        ),
        patch(f"{module}.get_schedule", return_value=SimpleNamespace(page_size=16)),
    ):
        return TritonMultiStepDraftBackend(runner, topk=1, speculative_num_steps=3)


class TestEagleEagerDPAttnTriton(CustomTestCase):
    def test_prepare_eager_draft_metadata_batch_pads_attn_tp_and_max_len(self):
        with self.subTest(padding="attention TP"):
            batch = make_draft_batch([1, 0])
            spec_info = batch.spec_info
            spec_fields = vars(spec_info).copy()
            plan_batch = prepare_plan_batch(batch, attn_tp_size=2)

            self.assertIsNot(plan_batch, batch)
            self.assertIsNot(plan_batch.spec_info, spec_info)
            self.assertEqual(plan_batch.batch_size, 2)
            self.assertEqual(plan_batch.seq_lens.tolist(), [5, 1])
            self.assertEqual(plan_batch.seq_lens_cpu.tolist(), [5, 1])
            self.assertEqual(plan_batch.positions.tolist(), [5, 1])
            self.assertEqual(plan_batch.req_pool_indices.tolist(), [0, 0])
            self.assertEqual(plan_batch.seq_lens_sum, 6)
            self.assertEqual(plan_batch.out_cache_loc.shape, (2 * 3,))

            self.assertEqual(batch.batch_size, 1)
            self.assertEqual(batch.seq_lens.tolist(), [5])
            self.assertEqual(batch.seq_lens_cpu.tolist(), [5])
            self.assertEqual(batch.positions.tolist(), [5])
            self.assertEqual(batch.req_pool_indices.tolist(), [0])
            self.assertEqual(batch.seq_lens_sum, 5)
            self.assertEqual(batch.out_cache_loc.tolist(), [21, 22, 23])
            self.assertEqual(batch.global_num_tokens_cpu, [1, 0])
            self.assertIs(batch.spec_info, spec_info)
            self.assertEqual(vars(batch.spec_info), spec_fields)

        for topk in (1, 2):
            with self.subTest(padding="DP MAX_LEN", topk=topk):
                batch = make_draft_batch([topk, 3 * topk], topk=topk)
                plan_batch = prepare_plan_batch(batch, attn_tp_size=1)
                self.assertEqual(plan_batch.batch_size, 3)
                self.assertEqual(plan_batch.positions.shape, (3 * topk,))
                self.assertEqual(
                    plan_batch.positions.tolist(), [5] * topk + [1] * (2 * topk)
                )

        for counts in (None, [1, 1]):
            with self.subTest(padding="none", counts=counts):
                batch = make_draft_batch(counts)
                self.assertIs(prepare_plan_batch(batch, attn_tp_size=1), batch)

    def test_triton_multistep_draft_kv_indptr_aligns_to_attn_tp_size(self):
        backend = make_triton_backend(device="cpu", pool_size=1, attn_tp_size=2)
        self.assertEqual(backend.kv_indptr.shape, (3, 3))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_triton_draft_decode_with_dp_padding(self):
        from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd

        # Both rows can read page 1, including the dummy row that aliases request 0.
        source = SimpleNamespace(
            row_ids=torch.zeros(2, dtype=torch.int64, device="cuda"),
            ids=torch.tensor([[1]], dtype=torch.int32, device="cuda"),
            row_stride=1,
            entry_page_size=16,
            v2p=None,
        )
        runner_ids = SimpleNamespace(read_source=Mock(return_value=source))
        rng = torch.Generator(device="cuda").manual_seed(0)
        num_q_heads, head_dim = 2, 32
        q = torch.randn((2, num_q_heads, head_dim), device="cuda", generator=rng)
        q[1].zero_()
        k = torch.randn((32, num_q_heads, head_dim), device="cuda", generator=rng)
        v = torch.randn(k.shape, device="cuda", generator=rng)

        def decode(queries, spec_info, page_size):
            output = torch.empty_like(queries)
            scratch_shape = (*queries.shape[:2], 1)
            decode_attention_fwd(
                queries,
                k,
                v,
                output,
                spec_info.kv_indptr,
                spec_info.kv_indices,
                torch.empty((*scratch_shape, head_dim), device="cuda"),
                torch.empty(scratch_shape, device="cuda"),
                torch.ones(queries.shape[0], dtype=torch.int32, device="cuda"),
                1,
                head_dim**-0.5,
                1.0,
                1.0,
                page_size=page_size,
            )
            return output

        for attn_tp_size, pool_size, counts in ((2, 1, [1, 0]), (1, 2, [1, 2])):
            with self.subTest(attn_tp_size=attn_tp_size, counts=counts):
                batch = make_draft_batch(counts, device="cuda")
                plan_batch = prepare_plan_batch(batch, attn_tp_size)
                self.assertEqual(plan_batch.batch_size, 2)
                backend = make_triton_backend(
                    device="cuda",
                    pool_size=pool_size,
                    attn_tp_size=attn_tp_size,
                    runner_ids=runner_ids,
                )
                self.assertEqual(backend.kv_indptr.shape, (3, 3))

                backend.init_forward_metadata(batch)
                self.assertEqual(batch.spec_info.kv_indptr.shape, (2,))
                with self.assertRaises(AssertionError):
                    decode(q, batch.spec_info, backend.page_size)
                expected = decode(q[:1], batch.spec_info, backend.page_size)

                backend.init_forward_metadata(plan_batch)
                self.assertEqual(plan_batch.spec_info.kv_indptr.tolist(), [0, 7, 10])
                actual = decode(q, plan_batch.spec_info, backend.page_size)
                torch.testing.assert_close(actual[:1], expected, rtol=0, atol=0)
                self.assertTrue(torch.isfinite(actual[1:]).all())


if __name__ == "__main__":
    unittest.main()
