"""CPU unit tests for QSA Top-K Blackwell FlashInfer gvr_2 dispatch & fallbacks."""

from __future__ import annotations

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention.qsa import kernel as qsa_kernel  # noqa: E402
from sglang.srt.layers.attention.qsa import qsa_indexer as qsa_indexer_mod  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _FakeCudaTensor:
    """Minimal stand-in exposing CUDA tensor metadata for CPU dispatch tests."""

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        dtype: torch.dtype = torch.float32,
        strides: tuple[int, ...] | None = None,
        data_ptr_val: int = 0x1000,
    ) -> None:
        self.shape = shape
        self.dtype = dtype
        self.ndim = len(shape)
        self.is_cuda = True
        self.device = torch.device("cpu")
        if strides is None:
            if len(shape) == 2:
                strides = (shape[1], 1)
            else:
                strides = (1,)
        self._strides = strides
        self._ptr = data_ptr_val

    def stride(self, dim: int) -> int:
        return self._strides[dim]

    def data_ptr(self) -> int:
        return self._ptr

    def to(self, *args, **kwargs):
        return self

    def __getitem__(self, _item):
        return self


class TestQsaTopkGvr2Dispatch(CustomTestCase):
    def test_blackwell_regular_mode_uses_flashinfer_gvr2(self):
        logits = _FakeCudaTensor((8, 1024), dtype=torch.float32)
        lengths = torch.full((8,), 1024, dtype=torch.int32)
        expected = torch.zeros((8, 512), dtype=torch.int32)

        gvr2_calls: list[tuple] = []

        def fake_top_k_varlen(*args, **kwargs):
            gvr2_calls.append((args, kwargs))
            return expected, None

        for cc in ((10, 0), (10, 3), (10, 7)):
            gvr2_calls.clear()
            with self.subTest(cc=cc):
                with (
                    mock.patch.object(qsa_kernel, "_is_npu", False),
                    mock.patch.object(qsa_kernel, "is_hip", return_value=False),
                    mock.patch.object(
                        qsa_kernel,
                        "is_batch_invariant_mode_enabled",
                        return_value=False,
                    ),
                    mock.patch.object(
                        torch.cuda, "get_device_capability", return_value=cc
                    ),
                    mock.patch.object(
                        qsa_kernel,
                        "_get_flashinfer_gvr2_topk",
                        return_value=(fake_top_k_varlen, lambda *a, **kw: True),
                    ),
                ):
                    out = qsa_kernel.qsa_fast_topk_zero_start(logits, lengths, topk=512)

                self.assertIs(out, expected)
                self.assertEqual(len(gvr2_calls), 1)
                args, kwargs = gvr2_calls[0]
                self.assertIs(args[0], logits)
                self.assertEqual(args[2], 512)
                self.assertEqual(kwargs["compress_ratio"], 1)
                self.assertEqual(kwargs["backend"], "gvr_2")

    def test_batch_invariant_mode_keeps_ragged_deterministic_and_zero_min_scored_len(
        self,
    ):
        logits = _FakeCudaTensor((4, 1024), dtype=torch.float32)
        lengths = torch.full((4,), 1024, dtype=torch.int32)
        expected = torch.zeros((4, 512), dtype=torch.int32)

        ragged_calls: list[dict] = []
        seen_min_scored: list[int] = []

        fake_fi = ModuleType("flashinfer")
        fake_fi.TopKTieBreak = SimpleNamespace(SMALL="small")

        def fake_ragged(*args, **kwargs):
            ragged_calls.append(kwargs)
            return expected

        fake_fi.top_k_ragged_transform = fake_ragged

        def fake_mqa_decode(*args, min_scored_len: int, **_kwargs):
            seen_min_scored.append(min_scored_len)
            return logits

        indexer = SimpleNamespace(block_topk=512, index_n_heads=4)
        with (
            mock.patch.dict(sys.modules, {"flashinfer": fake_fi}),
            mock.patch.object(qsa_kernel, "_is_npu", False),
            mock.patch.object(qsa_indexer_mod, "_is_npu", False),
            mock.patch.object(qsa_kernel, "is_hip", return_value=False),
            mock.patch.object(
                qsa_kernel, "is_batch_invariant_mode_enabled", return_value=True
            ),
            mock.patch.object(
                qsa_indexer_mod, "is_batch_invariant_mode_enabled", return_value=True
            ),
            mock.patch.object(qsa_indexer_mod, "qsa_mqa_decode", fake_mqa_decode),
            mock.patch.object(
                qsa_kernel,
                "_get_flashinfer_gvr2_topk",
                side_effect=AssertionError(
                    "gvr_2 must not run in batch-invariant mode"
                ),
            ),
        ):
            out = qsa_indexer_mod.QSAIndexer.select_decode_tokens(
                indexer,
                q=logits,
                compressed_cache=logits,
                compressed_page_table=lengths,
                compressed_lengths=lengths,
                max_model_len=1024,
                query_positions=lengths,
                sequence_lengths=lengths,
                defer_expansion=True,
            )

        self.assertIs(out, expected)
        self.assertEqual(seen_min_scored, [0])
        self.assertEqual(len(ragged_calls), 1)
        self.assertTrue(ragged_calls[0]["deterministic"])

    def test_fallbacks_to_jit_fast_topk_when_gvr2_ineligible(self):
        lengths = torch.full((4,), 1024, dtype=torch.int32)
        expected = torch.full((4, 512), 7, dtype=torch.int32)
        jit_calls: list[tuple] = []

        fake_fast_topk_mod = ModuleType("sglang.kernels.ops.attention.fast_topk")

        def fake_fast_topk(*args, **kwargs):
            jit_calls.append((args, kwargs))
            return expected

        fake_fast_topk_mod.fast_topk = fake_fast_topk

        cases = [
            ("hopper_sm90", _FakeCudaTensor((4, 1024)), (9, 0), False, True),
            ("hip_device", _FakeCudaTensor((4, 1024)), (10, 0), True, True),
            (
                "non_fp32_logits",
                _FakeCudaTensor((4, 1024), dtype=torch.bfloat16),
                (10, 3),
                False,
                True,
            ),
            (
                "unaligned_stride",
                _FakeCudaTensor((4, 1026), strides=(1026, 1)),
                (10, 3),
                False,
                True,
            ),
            (
                "unaligned_ptr",
                _FakeCudaTensor((4, 1024), data_ptr_val=0x1004),
                (10, 3),
                False,
                True,
            ),
            (
                "flashinfer_check_false",
                _FakeCudaTensor((4, 1024)),
                (10, 3),
                False,
                False,
            ),
        ]

        for name, logits, cc, hip, check_ok in cases:
            jit_calls.clear()
            with self.subTest(case=name):
                with (
                    mock.patch.dict(
                        sys.modules,
                        {"sglang.kernels.ops.attention.fast_topk": fake_fast_topk_mod},
                    ),
                    mock.patch.object(qsa_kernel, "_is_npu", False),
                    mock.patch.object(qsa_kernel, "is_hip", return_value=hip),
                    mock.patch.object(
                        qsa_kernel,
                        "is_batch_invariant_mode_enabled",
                        return_value=False,
                    ),
                    mock.patch.object(
                        torch.cuda, "get_device_capability", return_value=cc
                    ),
                    mock.patch.object(
                        qsa_kernel,
                        "_get_flashinfer_gvr2_topk",
                        return_value=(
                            lambda *a, **kw: (_ for _ in ()).throw(
                                AssertionError("gvr_2 should not be invoked")
                            ),
                            lambda *a, **kw: check_ok,
                        ),
                    ),
                ):
                    out = qsa_kernel.qsa_fast_topk_zero_start(logits, lengths, topk=512)

                self.assertIs(out, expected)
                self.assertEqual(len(jit_calls), 1)
                self.assertEqual(jit_calls[0][1]["topk"], 512)
                self.assertIsNone(jit_calls[0][1]["row_starts"])

    def test_select_decode_tokens_preserves_min_scored_len_on_gvr2(self):
        logits = _FakeCudaTensor((8, 2048), dtype=torch.float32)
        lengths = torch.full((8,), 2048, dtype=torch.int32)
        expected = torch.zeros((8, 512), dtype=torch.int32)
        seen_min_scored: list[int] = []
        gvr2_calls: list[dict] = []

        def fake_mqa_decode(*args, min_scored_len: int, **_kwargs):
            seen_min_scored.append(min_scored_len)
            return logits

        def fake_top_k_varlen(*args, **kwargs):
            gvr2_calls.append(kwargs)
            return expected, None

        indexer = SimpleNamespace(block_topk=512, index_n_heads=4)
        with (
            mock.patch.object(qsa_kernel, "_is_npu", False),
            mock.patch.object(qsa_indexer_mod, "_is_npu", False),
            mock.patch.object(qsa_kernel, "is_hip", return_value=False),
            mock.patch.object(
                qsa_kernel, "is_batch_invariant_mode_enabled", return_value=False
            ),
            mock.patch.object(
                qsa_indexer_mod, "is_batch_invariant_mode_enabled", return_value=False
            ),
            mock.patch.object(
                torch.cuda, "get_device_capability", return_value=(10, 3)
            ),
            mock.patch.object(
                qsa_kernel,
                "_get_flashinfer_gvr2_topk",
                return_value=(fake_top_k_varlen, lambda *a, **kw: True),
            ),
            mock.patch.object(qsa_indexer_mod, "qsa_mqa_decode", fake_mqa_decode),
        ):
            out = qsa_indexer_mod.QSAIndexer.select_decode_tokens(
                indexer,
                q=logits,
                compressed_cache=logits,
                compressed_page_table=lengths,
                compressed_lengths=lengths,
                max_model_len=2048,
                query_positions=lengths,
                sequence_lengths=lengths,
                defer_expansion=True,
            )

        self.assertIs(out, expected)
        self.assertEqual(seen_min_scored, [512])
        self.assertEqual(len(gvr2_calls), 1)
        self.assertEqual(gvr2_calls[0]["backend"], "gvr_2")

    def test_empty_logits_short_circuit_and_reject_gvr2(self):
        cases = [
            (
                "zero_rows",
                _FakeCudaTensor((0, 1024)),
                torch.empty(0, dtype=torch.int32),
            ),
            ("zero_cols", _FakeCudaTensor((4, 0)), torch.zeros(4, dtype=torch.int32)),
        ]
        for name, logits, lengths in cases:
            with self.subTest(case=name):
                with (
                    mock.patch.object(qsa_kernel, "_is_npu", False),
                    mock.patch.object(qsa_kernel, "is_hip", return_value=False),
                    mock.patch.object(
                        qsa_kernel,
                        "is_batch_invariant_mode_enabled",
                        return_value=False,
                    ),
                    mock.patch.object(
                        torch.cuda, "get_device_capability", return_value=(10, 3)
                    ),
                    mock.patch.object(
                        qsa_kernel,
                        "_get_flashinfer_gvr2_topk",
                        side_effect=AssertionError(
                            "gvr_2 must not be probed for empty logits"
                        ),
                    ),
                ):
                    self.assertFalse(
                        qsa_kernel.can_use_flashinfer_gvr2_topk(logits, lengths, 512)
                    )
                    out = qsa_kernel.qsa_fast_topk_zero_start(logits, lengths, topk=512)
                self.assertEqual(out.shape, (logits.shape[0], 512))
                self.assertEqual(out.dtype, torch.int32)
                self.assertTrue((out == -1).all().item())

    def test_noncontiguous_lengths_rejected_directly_and_normalized_in_zero_start(
        self,
    ):
        logits = _FakeCudaTensor((4, 1024), dtype=torch.float32)
        noncontig_lengths = torch.tensor(
            [1024, 0, 1024, 0, 1024, 0, 1024, 0], dtype=torch.int32
        )[::2]
        self.assertFalse(noncontig_lengths.is_contiguous())
        wrong_ndim = torch.full((4, 1), 1024, dtype=torch.int32)
        wrong_len = torch.full((3,), 1024, dtype=torch.int32)
        wrong_dtype = torch.full((4,), 1024, dtype=torch.int64)

        expected = torch.zeros((4, 512), dtype=torch.int32)
        seen_lengths: list[torch.Tensor] = []

        def fake_top_k_varlen(_logits, lens, _topk, **_kwargs):
            seen_lengths.append(lens)
            return expected, None

        with (
            mock.patch.object(qsa_kernel, "_is_npu", False),
            mock.patch.object(qsa_kernel, "is_hip", return_value=False),
            mock.patch.object(
                qsa_kernel, "is_batch_invariant_mode_enabled", return_value=False
            ),
            mock.patch.object(
                torch.cuda, "get_device_capability", return_value=(10, 3)
            ),
            mock.patch.object(
                qsa_kernel,
                "_get_flashinfer_gvr2_topk",
                return_value=(fake_top_k_varlen, lambda *a, **kw: True),
            ),
        ):
            for bad_lens in (noncontig_lengths, wrong_ndim, wrong_len, wrong_dtype):
                self.assertFalse(
                    qsa_kernel.can_use_flashinfer_gvr2_topk(logits, bad_lens, 512)
                )
            out = qsa_kernel.qsa_fast_topk_zero_start(
                logits, noncontig_lengths, topk=512
            )

        self.assertIs(out, expected)
        self.assertEqual(len(seen_lengths), 1)
        self.assertTrue(seen_lengths[0].is_contiguous())
        self.assertEqual(seen_lengths[0].dtype, torch.int32)

    def test_missing_check_fn_falls_back_safely_to_jit_fast_topk(self):
        logits = _FakeCudaTensor((4, 1024), dtype=torch.float32)
        lengths = torch.full((4,), 1024, dtype=torch.int32)
        expected = torch.full((4, 512), 3, dtype=torch.int32)
        jit_calls: list[tuple] = []

        fake_fast_topk_mod = ModuleType("sglang.kernels.ops.attention.fast_topk")

        def fake_fast_topk(*args, **kwargs):
            jit_calls.append((args, kwargs))
            return expected

        fake_fast_topk_mod.fast_topk = fake_fast_topk

        with (
            mock.patch.dict(
                sys.modules,
                {"sglang.kernels.ops.attention.fast_topk": fake_fast_topk_mod},
            ),
            mock.patch.object(qsa_kernel, "_is_npu", False),
            mock.patch.object(qsa_kernel, "is_hip", return_value=False),
            mock.patch.object(
                qsa_kernel, "is_batch_invariant_mode_enabled", return_value=False
            ),
            mock.patch.object(
                torch.cuda, "get_device_capability", return_value=(10, 3)
            ),
            mock.patch.object(
                qsa_kernel,
                "_get_flashinfer_gvr2_topk",
                return_value=(
                    lambda *a, **kw: (_ for _ in ()).throw(
                        AssertionError("gvr_2 must not run without check_fn")
                    ),
                    None,
                ),
            ),
        ):
            self.assertFalse(
                qsa_kernel.can_use_flashinfer_gvr2_topk(logits, lengths, 512)
            )
            out = qsa_kernel.qsa_fast_topk_zero_start(logits, lengths, topk=512)

        self.assertIs(out, expected)
        self.assertEqual(len(jit_calls), 1)
        self.assertEqual(jit_calls[0][1]["topk"], 512)

    def test_select_prefill_tokens_aligns_relative_width_to_4(self):
        rows = 4
        q = _FakeCudaTensor((rows, 4, 128), dtype=torch.bfloat16)
        compressed_keys = _FakeCudaTensor((2048, 1, 128), dtype=torch.bfloat16)
        row_starts = torch.zeros(rows, dtype=torch.int32)
        query_positions = torch.arange(rows, dtype=torch.int32)
        seq_lens_rows = torch.full((rows,), 2048, dtype=torch.int32)

        seen_widths: list[int] = []
        gvr2_widths: list[int] = []

        def fake_prefill_relative(
            _q,
            _ck,
            _starts,
            _ends,
            width: int,
            _score_scale=None,
            _min_scored_len: int = 0,
        ):
            seen_widths.append(width)
            return _FakeCudaTensor((rows, width), dtype=torch.float32)

        def fake_top_k_varlen(logits, _lens, topk, **_kwargs):
            gvr2_widths.append(logits.shape[1])
            return torch.full((rows, topk), 5, dtype=torch.int32), None

        indexer = SimpleNamespace(block_topk=512, token_topk=2048, compress_ratio=4)
        inputs = [1, 513, 1025, 1026, 1027, 1028]
        with (
            mock.patch.object(qsa_kernel, "_is_npu", False),
            mock.patch.object(qsa_indexer_mod, "_is_npu", False),
            mock.patch.object(qsa_indexer_mod, "HAS_TILELANG", True),
            mock.patch.object(qsa_kernel, "is_hip", return_value=False),
            mock.patch.object(
                qsa_kernel, "is_batch_invariant_mode_enabled", return_value=False
            ),
            mock.patch.object(
                torch.cuda, "get_device_capability", return_value=(10, 3)
            ),
            mock.patch.object(
                qsa_kernel,
                "_get_flashinfer_gvr2_topk",
                return_value=(fake_top_k_varlen, lambda *a, **kw: True),
            ),
            mock.patch.object(
                qsa_indexer_mod, "qsa_mqa_prefill_relative", fake_prefill_relative
            ),
        ):
            for max_row_keys in inputs:
                row_ends = torch.full((rows,), max_row_keys, dtype=torch.int32)
                out = qsa_indexer_mod.QSAIndexer.select_prefill_tokens(
                    indexer,
                    q=q,
                    compressed_keys=compressed_keys,
                    row_starts=row_starts,
                    row_ends=row_ends,
                    query_positions=query_positions,
                    sequence_lengths_for_rows=seq_lens_rows,
                    max_row_keys=max_row_keys,
                    defer_expansion=True,
                )
                self.assertEqual(out.shape, (rows, 512))
                self.assertTrue((out == 5).all().item())

        expected_widths = [4, 516, 1028, 1028, 1028, 1028]
        self.assertEqual(seen_widths, expected_widths)
        self.assertEqual(gvr2_widths, expected_widths)


if __name__ == "__main__":
    unittest.main(verbosity=2)
