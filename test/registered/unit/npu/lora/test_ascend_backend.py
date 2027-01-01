"""Unit tests for sglang.srt.lora.backend.ascend_backend."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch

from sglang.srt.lora.backend import ascend_backend as mod
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")


def _backend(max_loras=2):
    return mod.AscendLoRABackend(max_loras, torch.device("cpu"))


def _batch_info(*, ranks=(2, 1), scalings=(1.0, 0.5), weight_indices=(0, 1)) -> Any:
    """A LoRABatchInfo stand-in exposing only the fields the backend reads."""
    return SimpleNamespace(
        weight_indices=torch.tensor(weight_indices, dtype=torch.int32),
        seg_lens=torch.tensor([2, 1], dtype=torch.int32),
        lora_ranks=torch.tensor(ranks, dtype=torch.int32),
        scalings=torch.tensor(scalings, dtype=torch.float32),
    )


class TestEmbedding(CustomTestCase):
    def test_rejects_extra_embeddings(self):
        with self.assertRaisesRegex(AssertionError, "extra embeddings"):
            _backend().run_lora_a_embedding(
                torch.tensor([0]),
                torch.zeros(1, 1, 1),
                1,
                extra_embeddings=object(),
            )

    def test_empty_weights_return_empty_rows(self):
        out = _backend().run_lora_a_embedding(
            torch.tensor([0, 1]), torch.zeros(0, 0, 0), 4
        )
        self.assertEqual(out.shape, (2, 0))
        self.assertEqual(out.dtype, torch.zeros(0, 0, 0).dtype)

    def test_gathers_rank_slices_with_scaling(self):
        backend = _backend()
        backend.batch_info = _batch_info()
        weights = torch.arange(2 * 2 * 3, dtype=torch.float32).reshape(2, 2, 3)
        out = backend.run_lora_a_embedding(
            torch.tensor([0, 1, 2]), weights, vocab_size=3
        )
        expected = torch.tensor([[0.0, 3.0], [1.0, 4.0], [4.0, 0.0]])
        self.assertTrue(torch.allclose(out, expected))

    def test_ids_are_clamped_to_weight_vocab(self):
        backend = _backend()
        backend.batch_info = _batch_info()
        weights = torch.arange(2 * 2 * 3, dtype=torch.float32).reshape(2, 2, 3)
        out = backend.run_lora_a_embedding(
            torch.tensor([0, 1, 99]), weights, vocab_size=100
        )
        self.assertEqual(out[2, 0].item(), 4.0)


class TestSgemm(CustomTestCase):
    def setUp(self):
        self.backend = _backend()
        self.backend.batch_info = _batch_info()

    def test_lora_a_sgemm_dispatches_shrink(self):
        x = torch.zeros(3, 4)
        weights = torch.zeros(2, 5, 4)
        with patch.object(mod, "sgemmv_shrink", create=True) as shrink:
            out = self.backend.run_lora_a_sgemm(x, weights)
        self.assertEqual(out.shape, (3, 5))
        self.assertEqual(out.dtype, torch.float32)
        shrink.assert_called_once()
        self.assertEqual(shrink.call_args.args[0].shape, (3, 4))

    def test_lora_b_sgemm_allocates_output(self):
        x = torch.zeros(3, 5)
        weights = torch.zeros(2, 7, 5)
        with patch.object(mod, "sgemmv_expand", create=True) as expand:
            out = self.backend.run_lora_b_sgemm(x, weights, torch.zeros(3))
        self.assertEqual(out.shape, (3, 7))
        expand.assert_called_once()
        self.assertEqual(expand.call_args.args[0].dtype, torch.float32)

    def test_lora_b_sgemm_uses_base_output(self):
        x = torch.zeros(3, 5)
        weights = torch.zeros(2, 7, 5)
        base = torch.ones(3, 7)
        with patch.object(mod, "sgemmv_expand", create=True):
            out = self.backend.run_lora_b_sgemm(x, weights, torch.zeros(3), base)
        self.assertIs(out, base)

    def test_qkv_lora_uses_three_slices(self):
        x = torch.zeros(3, 4)
        a = torch.zeros(2, 6, 4)
        b = torch.zeros(2, 9, 6)
        with (
            patch.object(mod, "sgemmv_shrink", create=True) as shrink,
            patch.object(mod, "sgemmv_expand", create=True) as expand,
        ):
            out = self.backend.run_qkv_lora(x, a, b, torch.zeros(3))
        self.assertEqual(out.shape, (3, 9))
        self.assertEqual(shrink.call_args.args[-1], 3)
        expand.assert_called_once()

    def test_gate_up_lora_uses_two_slices(self):
        x = torch.zeros(3, 4)
        a = torch.zeros(2, 6, 4)
        b = torch.zeros(2, 8, 6)
        with (
            patch.object(mod, "sgemmv_shrink", create=True) as shrink,
            patch.object(mod, "sgemmv_expand", create=True),
        ):
            out = self.backend.run_gate_up_lora(x, a, b, torch.zeros(3))
        self.assertEqual(out.shape, (3, 8))
        self.assertEqual(shrink.call_args.args[-1], 2)

    def test_qkv_rejects_tensor_list_b(self):
        with self.assertRaises(AssertionError):
            self.backend.run_qkv_lora(
                torch.zeros(1, 1),
                torch.zeros(1, 1, 1),
                [torch.zeros(1)],
                torch.zeros(1),
            )


class TestBatchInfo(CustomTestCase):
    def test_init_decode_graph_info(self):
        backend = _backend(max_loras=3)
        backend.init_decode_cuda_graph_batch_info(4, 2)
        info = backend.npu_graph_batch_info
        self.assertIsNotNone(info)
        self.assertEqual(info.bs, 4)
        self.assertTrue(info.use_cuda_graph)
        self.assertIsNotNone(info.seg_lens)
        self.assertEqual(info.seg_lens.tolist(), [2, 2, 2, 2])
        self.assertEqual(info.seg_indptr.tolist(), [0, 2, 4, 6, 8])
        for tensor, expected_dtype in (
            (info.seg_lens, torch.int32),
            (info.seg_indptr, torch.int32),
            (info.weight_indices, torch.int32),
            (info.lora_ranks, torch.int32),
            (info.scalings, torch.float16),
        ):
            self.assertEqual(tensor.device, backend.device)
            self.assertEqual(tensor.dtype, expected_dtype)
        self.assertEqual(info.lora_ranks.shape, (3,))

    def test_init_decode_graph_info_zeroes_seg_indptr_start(self):
        real_empty = torch.empty

        def poisoned_empty(*args, **kwargs):
            out = real_empty(*args, **kwargs)
            out.fill_(0x5A5A5A5A if out.dtype == torch.int32 else 1)
            return out

        with patch.object(mod.torch, "empty", side_effect=poisoned_empty):
            for max_bs, tokens_per_req, expected in (
                (4, 2, [0, 2, 4, 6, 8]),
                (1, 3, [0, 3]),
                (0, 1, [0]),
            ):
                backend = _backend(max_loras=2)
                backend.init_decode_cuda_graph_batch_info(max_bs, tokens_per_req)
                seg_indptr = backend.npu_graph_batch_info.seg_indptr
                self.assertEqual(seg_indptr.dtype, torch.int32)
                self.assertEqual(seg_indptr.tolist(), expected)

    def test_init_decode_graph_info_honors_backend_device(self):
        target_device = torch.device("cuda", 3)
        backend = mod.AscendLoRABackend(2, target_device)
        with patch.object(
            mod.torch, "device", side_effect=lambda *a, **k: nullcontext()
        ) as device_ctx:
            backend.init_decode_cuda_graph_batch_info(2, 1)
        device_ctx.assert_called_once_with(target_device)

        meta_device = torch.device("meta")
        meta_backend = mod.AscendLoRABackend(2, meta_device)
        meta_backend.init_decode_cuda_graph_batch_info(2, 1)
        meta_info = meta_backend.npu_graph_batch_info
        for tensor in (
            meta_info.seg_lens,
            meta_info.seg_indptr,
            meta_info.weight_indices,
            meta_info.lora_ranks,
            meta_info.scalings,
        ):
            self.assertEqual(tensor.device, meta_device)

    def _prepare(self, backend, forward_batch, use_graph=False):
        real_tensor = torch.tensor

        def fake_tensor(*args, **kwargs):
            kwargs.pop("pin_memory", None)
            return real_tensor(*args, **kwargs)

        with patch.object(mod.torch, "tensor", side_effect=fake_tensor):
            backend.prepare_lora_batch(
                forward_batch,
                weight_indices=[0, 1],
                lora_ranks=[2, 1],
                scalings=[1.0, 0.5],
                use_cuda_graph=use_graph,
            )

    def test_prepare_extend_batch(self):
        backend = _backend()
        forward_batch = SimpleNamespace(
            batch_size=2,
            forward_mode=SimpleNamespace(is_extend=lambda: True),
            extend_seq_lens=torch.tensor([2, 3], dtype=torch.int32),
            extend_seq_lens_cpu=[2, 3],
        )
        self._prepare(backend, forward_batch)
        info = backend.batch_info
        self.assertIsNotNone(info)
        self.assertEqual(info.bs, 2)
        self.assertEqual(info.max_len, 3)
        self.assertEqual(info.seg_indptr.tolist(), [0, 2, 5])
        self.assertEqual(info.weight_indices.tolist(), [0, 1])

    def test_prepare_decode_batch(self):
        backend = _backend()
        forward_batch = SimpleNamespace(
            batch_size=2,
            forward_mode=SimpleNamespace(is_extend=lambda: False),
            extend_seq_lens=None,
            extend_seq_lens_cpu=None,
        )
        self._prepare(backend, forward_batch)
        info = backend.batch_info
        self.assertIsNotNone(info)
        self.assertEqual(info.max_len, 1)
        self.assertIsNotNone(info.seg_lens)
        self.assertEqual(info.seg_lens.tolist(), [1, 1])
        self.assertEqual(info.seg_indptr.tolist(), [0, 1, 2])

    def test_prepare_graph_batch_reuses_static_info(self):
        backend = _backend()
        backend.init_decode_cuda_graph_batch_info(2, 1)
        static_info = backend.npu_graph_batch_info
        self.assertIsNotNone(static_info)
        orig_seg_indptr = static_info.seg_indptr
        orig_ptr = orig_seg_indptr.data_ptr()
        forward_batch = SimpleNamespace(batch_size=2)
        self._prepare(backend, forward_batch, use_graph=True)
        self.assertIs(backend.batch_info, static_info)
        self.assertIs(static_info.seg_indptr, orig_seg_indptr)
        self.assertEqual(static_info.seg_indptr.data_ptr(), orig_ptr)
        self.assertEqual(static_info.seg_indptr.dtype, torch.int32)
        self.assertEqual(static_info.bs, 2)
        self.assertEqual(static_info.num_segments, 2)
        self.assertEqual(static_info.seg_indptr.tolist(), [0, 1, 2])
        self.assertEqual(static_info.weight_indices.tolist(), [0, 1])

        real_tensor = torch.tensor
        with patch.object(
            mod.torch,
            "tensor",
            side_effect=lambda *a, **k: real_tensor(
                *a, **{kk: vv for kk, vv in k.items() if kk != "pin_memory"}
            ),
        ):
            backend.prepare_lora_batch(
                SimpleNamespace(batch_size=1),
                weight_indices=[1],
                lora_ranks=[4, 2],
                scalings=[0.25, 0.75],
                use_cuda_graph=True,
            )
        self.assertIs(backend.batch_info, static_info)
        self.assertIs(static_info.seg_indptr, orig_seg_indptr)
        self.assertEqual(static_info.seg_indptr.data_ptr(), orig_ptr)
        self.assertEqual(static_info.seg_indptr.dtype, torch.int32)
        self.assertEqual(static_info.bs, 1)
        self.assertEqual(static_info.num_segments, 1)
        self.assertEqual(static_info.seg_indptr.tolist(), [0, 1, 2])
        self.assertEqual(static_info.weight_indices[:1].tolist(), [1])
        self.assertEqual(static_info.lora_ranks.tolist(), [4, 2])


if __name__ == "__main__":
    unittest.main()
