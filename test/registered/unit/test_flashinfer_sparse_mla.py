import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.flash_mla_sm120 import (
    _validate_flashinfer_sparse_mla_backend,
    flashinfer_sparse_mla_forward,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0, suite="base-a-test-cpu")


class TestFlashInferSparseMLAAdapter(unittest.TestCase):
    def _mock_flashinfer(self, op):
        flashinfer = ModuleType("flashinfer")
        flashinfer.__path__ = []
        mla = ModuleType("flashinfer.mla")
        mla.trtllm_batch_decode_with_kv_cache_mla = op
        flashinfer.mla = mla
        return patch.dict(
            sys.modules,
            {"flashinfer": flashinfer, "flashinfer.mla": mla},
        )

    def test_maps_sglang_layout_to_public_flashinfer_api(self):
        captured = {}

        def fake_op(**kwargs):
            captured.update(kwargs)
            query = kwargs["query"]
            return query.new_full((*query.shape[:-1], kwargs["kv_lora_rank"]), 2)

        with self._mock_flashinfer(fake_op):
            output = flashinfer_sparse_mla_forward(
                q=torch.zeros((2, 8, 576), dtype=torch.bfloat16),
                kv_cache=torch.zeros((128, 1, 656), dtype=torch.uint8),
                indices=torch.tensor(
                    [[7, 9, -1, -1], [4, 6, 8, -1]], dtype=torch.int32
                ),
                seq_lens=torch.tensor([2, 3], dtype=torch.int32),
                workspace_buffer=torch.zeros(1024, dtype=torch.uint8),
                page_size=64,
                kv_cache_dim=656,
                qk_nope_head_dim=192,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                sm_scale=0.125,
                skip_softmax_threshold_scale_factor=0.25,
            )

        self.assertEqual(tuple(captured["query"].shape), (2, 1, 8, 576))
        self.assertEqual(tuple(captured["kv_cache"].shape), (2, 1, 64, 656))
        self.assertEqual(tuple(captured["block_tables"].shape), (2, 1, 4))
        self.assertEqual(
            captured["block_tables"].tolist(),
            [[[7, 9, -1, -1]], [[4, 6, 8, -1]]],
        )
        self.assertEqual(captured["seq_lens"].tolist(), [2, 3])
        self.assertEqual(captured["max_seq_len"], 4)
        self.assertEqual(captured["sparse_mla_top_k"], 4)
        self.assertEqual(captured["qk_nope_head_dim"], 192)
        self.assertEqual(captured["bmm1_scale"], 0.125)
        self.assertEqual(captured["bmm2_scale"], 1.0)
        self.assertEqual(captured["kv_scale_format"], "arbitrary_fp32")
        self.assertEqual(captured["skip_softmax_threshold_scale_factor"], 0.25)
        self.assertNotIn("backend", captured)
        self.assertEqual(tuple(output.shape), (2, 8, 512))
        self.assertTrue(torch.all(output == 2))


class TestGLM53SparseMLASelection(unittest.TestCase):
    def test_target_and_nextn_architectures_are_supported_only_on_sm12_fp8(self):
        for arch in (
            "Glm5NextForConditionalGeneration",
            "Glm5NextForConditionalGenerationNextN",
        ):
            for sm, dtype in (
                (12, torch.float8_e4m3fn),
                (9, torch.float8_e4m3fn),
                (12, torch.bfloat16),
            ):
                with (
                    self.subTest(arch=arch, sm=sm, dtype=dtype),
                    patch(
                        "sglang.kernels.ops.attention.flash_mla_sm120._is_hip", False
                    ),
                ):
                    kwargs = dict(
                        model_arch=arch,
                        device_sm_major=sm,
                        kv_cache_dtype=dtype,
                        prefill_impl="flashinfer_sparse_mla",
                        decode_impl="flashinfer_sparse_mla",
                    )
                    if sm == 12 and dtype == torch.float8_e4m3fn:
                        self.assertTrue(
                            _validate_flashinfer_sparse_mla_backend(**kwargs)
                        )
                    else:
                        with self.assertRaises(ValueError):
                            _validate_flashinfer_sparse_mla_backend(**kwargs)

    def test_sm12_fp8_defaults_preserve_explicit_backends(self):
        from sglang.srt.arg_groups import overrides

        config = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["Glm5NextForConditionalGeneration"], index_topk=2048
            )
        )
        platform = SimpleNamespace(is_npu=False, is_xpu=False, is_hip=False)
        for prefill, decode in (
            (None, None),
            ("triton_sparse_mla", None),
            (None, "flashinfer_sparse_mla"),
        ):
            view = SimpleNamespace(
                kv_cache_dtype="fp8_e4m3",
                dsa_prefill_backend=prefill,
                dsa_decode_backend=decode,
            )
            with (
                self.subTest(prefill=prefill, decode=decode),
                patch.object(overrides, "model_config_of", return_value=config),
                patch.object(overrides, "get_platform", return_value=platform),
                patch("torch.cuda.get_device_capability", return_value=(12, 0)),
            ):
                self.assertEqual(
                    overrides._dsa_split_backend_resolution(view),
                    {
                        key: "flashinfer_sparse_mla"
                        for key, value in (
                            ("dsa_prefill_backend", prefill),
                            ("dsa_decode_backend", decode),
                        )
                        if value is None
                    },
                )


class TestFlashInferSparseMLAWidthPadding(unittest.TestCase):
    def setUp(self):
        from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

        self.backend = DeepseekSparseAttnBackend.__new__(DeepseekSparseAttnBackend)
        self.backend.__dict__.update(
            _q8kv8_topk_pad_buf=None,
            _q8kv8_topk_pad_width=None,
            workspace_buffer=torch.zeros(16, dtype=torch.uint8),
            physical_page_size=64,
            kv_cache_dim=528,
            qk_nope_head_dim=256,
            kv_lora_rank=512,
            qk_rope_head_dim=0,
        )

    def _dispatch(self, indices, *, prefill=False, capturing=False):
        rows = indices.shape[0]
        lengths = torch.full((rows,), indices.shape[-1], dtype=torch.int32)
        with (
            patch(
                "sglang.kernels.ops.attention.flash_mla_sm120.flashinfer_sparse_mla_forward"
            ) as forward,
            patch("torch.cuda.is_current_stream_capturing", return_value=capturing),
        ):
            self.backend._forward_flashinfer_sparse_mla(
                q_all=torch.zeros((rows, 8, 512 + self.backend.qk_rope_head_dim)),
                kv_cache=torch.zeros((1, 1, 64, 528), dtype=torch.uint8),
                page_table_1=indices,
                seq_lens=lengths,
                sm_scale=512**-0.5,
                skip_softmax_threshold_scale_factor=None,
                pad_topk_width=prefill,
            )
        self.assertIs(forward.call_args.kwargs["seq_lens"], lengths)
        return forward.call_args.kwargs["indices"]

    def _assert_padded(self, sent, original):
        width = original.shape[-1]
        self.assertEqual(tuple(sent.shape), (original.shape[0], 2176))
        self.assertTrue(torch.equal(sent[:, :width], original))
        self.assertTrue((sent[:, width:] == -1).all())

    def test_glm_decode_and_prefill_preserve_kpool_tail_and_lengths(self):
        for rows in (1, 64, 65, 128):
            for prefill in (False, True):
                with self.subTest(rows=rows, prefill=prefill):
                    indices = torch.arange(2051, dtype=torch.int32).repeat(rows, 1)
                    self._assert_padded(
                        self._dispatch(indices, prefill=prefill), indices
                    )

    def test_other_decode_geometry_pads_only_above_small_row_envelope(self):
        self.backend.qk_rope_head_dim = 64
        for rows in (64, 65):
            indices = torch.arange(2051, dtype=torch.int32).repeat(rows, 1)
            sent = self._dispatch(indices)
            if rows == 64:
                self.assertIs(sent, indices)
            else:
                self._assert_padded(sent, indices)

    def test_eager_reuse_does_not_leave_stale_ids_in_padding(self):
        indices = torch.arange(2051, dtype=torch.int32).repeat(4, 1)
        self._dispatch(indices)
        first_buffer = self.backend._q8kv8_topk_pad_buf
        self._assert_padded(self._dispatch(indices[:2] + 1), indices[:2] + 1)
        self.assertIs(self.backend._q8kv8_topk_pad_buf, first_buffer)
        for width in (2100, 2051):
            indices = torch.arange(width, dtype=torch.int32).repeat(2, 1)
            self._assert_padded(self._dispatch(indices), indices)
        aligned = torch.zeros((2, 2048), dtype=torch.int32)
        self.assertIs(self._dispatch(aligned), aligned)

    def test_capture_uses_private_padding_without_mutating_eager_buffer(self):
        from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

        eager_indices = torch.zeros((4, 2051), dtype=torch.int32)
        self._dispatch(eager_indices)
        eager_buffer = self.backend._q8kv8_topk_pad_buf
        cuda_initialized = torch.cuda.is_initialized()
        # A fake CUDA tensor selects the actual capture branch without a CUDA
        # context; the padding operation is evaluated on its meta tensor.
        mode = FakeTensorMode()
        indices = FakeTensor(
            mode,
            torch.empty((4, 2051), dtype=torch.int32, device="meta"),
            torch.device("cuda:0"),
        )
        sent = self._dispatch(indices, capturing=True)
        self.assertEqual(tuple(sent.shape), (4, 2176))
        self.assertIsNot(sent, indices)
        self.assertIs(self.backend._q8kv8_topk_pad_buf, eager_buffer)
        self.assertEqual(torch.cuda.is_initialized(), cuda_initialized)


if __name__ == "__main__":
    unittest.main()
