"""Bit-exact CUDA coverage for the BF16 prefill indexer score epilogue."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.attention.dsv4.index_score_reduce import (
    _fused_32_heads,
    _reduce_32_heads,
    fused_head_scores,
    reduce_head_scores,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


class TestReduceHeadScoresCPU(unittest.TestCase):
    def test_cpu_fallback(self):
        gen = torch.Generator().manual_seed(42)
        for dtype in (torch.bfloat16, torch.float32):
            with self.subTest(dtype=dtype):
                scores = torch.randn(3, 32, 257, dtype=dtype, generator=gen)
                weights = torch.randn(3, 32, dtype=dtype, generator=gen)
                expected = (scores.relu() * weights.unsqueeze(-1)).sum(1).float()
                with mock.patch.object(
                    _reduce_32_heads, "run", side_effect=AssertionError("CUDA launch")
                ):
                    actual = reduce_head_scores(scores, weights)
                self.assertTrue(torch.equal(actual, expected))


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.hip is None, "requires NVIDIA CUDA"
)
class TestReduceHeadScoresCUDA(CustomTestCase):
    def _check(self, scores, weights, *, launches=True):
        expected = (scores.relu() * weights.unsqueeze(-1)).sum(1).float()
        with mock.patch.object(
            _reduce_32_heads, "run", wraps=_reduce_32_heads.run
        ) as run:
            actual = reduce_head_scores(scores, weights)
        self.assertEqual(run.call_count, int(launches))
        self.assertEqual(actual.dtype, torch.float32)
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(
            torch.equal(actual, expected),
            f"shape={tuple(scores.shape)}, strides={scores.stride()}",
        )
        return actual

    def test_fused_shapes(self):
        for rows in (1, 3):
            for width in (2, 3, 31, 255, 256, 257, 511, 2049, 65537):
                for seed in (0, 42, 2026):
                    with self.subTest(rows=rows, width=width, seed=seed):
                        gen = torch.Generator(device="cuda").manual_seed(seed)
                        scores = torch.randn(
                            rows,
                            32,
                            width,
                            device="cuda",
                            dtype=torch.bfloat16,
                            generator=gen,
                        )
                        weights = torch.randn(
                            rows,
                            32,
                            device="cuda",
                            dtype=torch.bfloat16,
                            generator=gen,
                        )
                        self._check(scores, weights)

    def test_non_contiguous_inputs(self):
        for width in (255, 257, 2049):
            gen = torch.Generator(device="cuda").manual_seed(width)
            weights = torch.randn(
                6, 64, device="cuda", dtype=torch.bfloat16, generator=gen
            )[::2, ::2]
            sliced = torch.randn(
                6,
                64,
                width * 2,
                device="cuda",
                dtype=torch.bfloat16,
                generator=gen,
            )[::2, ::2, ::2]
            transposed = torch.randn(
                32,
                3,
                width,
                device="cuda",
                dtype=torch.bfloat16,
                generator=gen,
            ).transpose(0, 1)
            self.assertFalse(weights.is_contiguous())
            for scores in (sliced, transposed):
                with self.subTest(width=width, strides=scores.stride()):
                    self.assertFalse(scores.is_contiguous())
                    self._check(scores, weights)

    def test_bf16_halfway_rounding(self):
        scores = torch.ones(8, 32, 257, device="cuda", dtype=torch.bfloat16)
        weights = torch.zeros(8, 32, device="cuda", dtype=torch.bfloat16)
        # Exact halfway sums: even and odd BF16 mantissas, with both signs.
        weights[0, :2] = torch.tensor([1.0, 2**-8], device="cuda")
        weights[1, :2] = torch.tensor([1.0 + 2**-7, 2**-8], device="cuda")
        weights[2] = -weights[0]
        weights[3] = -weights[1]
        # The product is halfway too; omitting its BF16 cast changes the sum.
        scores[4:6, 0] = 1.0 + 2**-7
        weights[4, :2] = torch.tensor([1.5, -(2**-9)], device="cuda")
        weights[5] = -weights[4]
        # Cancellation exposes a different head accumulation tree.
        weights[6, :4] = torch.tensor([2**24, -(2**24), 1.0, 2**-8], device="cuda")
        weights[7] = -weights[6]
        actual = self._check(scores, weights)
        expected = torch.tensor(
            [1.0, 1.015625, -1.0, -1.015625, 1.515625, -1.515625, 1.0, -1.0],
            device="cuda",
        )
        self.assertTrue(torch.equal(actual, expected[:, None].expand_as(actual)))

    @staticmethod
    def _cancellation_weights():
        weights = torch.zeros(2, 32, device="cuda", dtype=torch.bfloat16)
        weights[0, :4] = torch.tensor([2**24, -(2**24), 1.0, 2**-8], device="cuda")
        weights[1] = -weights[0]
        return weights

    def test_head_contiguous_fallback(self):
        scores = torch.ones(2, 257, 32, device="cuda", dtype=torch.bfloat16).transpose(
            1, 2
        )
        self.assertFalse(scores.is_contiguous())
        actual = self._check(scores, self._cancellation_weights(), launches=False)
        self.assertTrue(torch.equal(actual, torch.zeros_like(actual)))

    def test_zero_and_one_width_fallback(self):
        weights = self._cancellation_weights()
        for width in (0, 1):
            with self.subTest(width=width):
                scores = torch.ones(2, 32, width, device="cuda", dtype=torch.bfloat16)
                self._check(scores, weights, launches=False)

    def test_unsupported_heads_and_dtypes(self):
        for heads, score_dtype, weight_dtype in (
            (16, torch.bfloat16, torch.bfloat16),
            (33, torch.bfloat16, torch.bfloat16),
            (64, torch.bfloat16, torch.bfloat16),
            (32, torch.float16, torch.float16),
            (32, torch.float32, torch.float32),
            (32, torch.bfloat16, torch.float32),
        ):
            with self.subTest(
                heads=heads, score_dtype=score_dtype, weight_dtype=weight_dtype
            ):
                scores = torch.randn(3, heads, 257, device="cuda", dtype=score_dtype)
                weights = torch.randn(3, heads, device="cuda", dtype=weight_dtype)
                self._check(scores, weights, launches=False)

    def test_torch_fallback_reuses_score_storage(self):
        # A 64-head prefill chunk uses the Torch fallback. Its epilogue must
        # fit without allocating another full score chunk.
        gen = torch.Generator(device="cuda").manual_seed(42)
        scores = torch.randn(
            8, 64, 2048, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        weights = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16, generator=gen)
        expected = (scores.relu() * weights.unsqueeze(-1)).sum(1).float()
        torch.cuda.reset_peak_memory_stats()
        allocated_before = torch.cuda.memory_allocated()
        actual = reduce_head_scores(scores, weights, overwrite_scores=True)
        extra_peak = torch.cuda.max_memory_allocated() - allocated_before
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertLess(extra_peak, scores.nbytes)

    def test_fused_head_scores_fallback_reuses_score_storage(self):
        gen = torch.Generator(device="cuda").manual_seed(42)
        q = torch.randn(8, 64, 128, device="cuda", dtype=torch.bfloat16, generator=gen)
        k = torch.randn(2048, 128, device="cuda", dtype=torch.bfloat16, generator=gen)
        weights = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16, generator=gen)
        scores = torch.einsum("bhd,nd->bhn", q, k)
        expected = reduce_head_scores(scores, weights)

        # Keep GEMM workspace outside the epilogue's allocation window.
        with mock.patch.object(torch, "einsum", return_value=scores):
            torch.cuda.reset_peak_memory_stats()
            allocated_before = torch.cuda.memory_allocated()
            actual = fused_head_scores(q, k, weights)
            extra_peak = torch.cuda.max_memory_allocated() - allocated_before

        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertLess(extra_peak, scores.nbytes)

    def test_empty_rows(self):
        scores = torch.empty(0, 32, 257, device="cuda", dtype=torch.bfloat16)
        weights = torch.empty(0, 32, device="cuda", dtype=torch.bfloat16)
        self._check(scores, weights, launches=False)


def _einsum_scores(q, k, weights):
    return reduce_head_scores(torch.einsum("bhd,nd->bhn", q, k), weights)


def _oracle_scores(q, k, weights):
    """Independent of the GPU's GEMM: the dot products in float64 on the CPU,
    rounded once to BF16, then the same head reduction. Also returns how far a
    float32-accumulated result may be from it: each dot may round to the
    neighbouring BF16 value, which moves its product by up to two BF16 steps of
    the dot times |weight|, plus one BF16 rounding of the sum."""
    dots = torch.einsum("bhd,nd->bhn", q.cpu().double(), k.cpu().double())
    oracle = reduce_head_scores(dots.bfloat16().to(q.device), weights)
    step = torch.exp2(torch.floor(torch.log2(dots.abs().clamp_min(2.0**-126))) - 7)
    w = weights.cpu().double().abs().unsqueeze(-1)
    bound = (2 * step * w).sum(dim=1) + oracle.cpu().double().abs() * 2.0**-7
    return oracle, bound.to(q.device)


class TestIndexerScoresDispatch(unittest.TestCase):
    def test_sm80_takes_fused_scores(self):
        from sglang.srt.layers.attention.dsv4 import dsv41_sparse

        gen = torch.Generator().manual_seed(0)
        q = torch.randn(3, 32, 128, generator=gen).bfloat16()
        k = torch.randn(65, 128, generator=gen).bfloat16()
        weights = torch.randn(3, 32, generator=gen).bfloat16()
        scores = dsv41_sparse.DeepseekV41Indexer.scores
        for device_sm, fused in ((80, True), (90, False), (100, False)):
            with (
                self.subTest(device_sm=device_sm),
                mock.patch.object(
                    dsv41_sparse,
                    "get_platform",
                    return_value=SimpleNamespace(device_sm=device_sm),
                ),
                mock.patch.object(
                    dsv41_sparse, "fused_head_scores", wraps=fused_head_scores
                ) as call,
            ):
                actual = scores(None, q, k, weights)
            self.assertEqual(call.call_count, int(fused))
            self.assertTrue(torch.equal(actual, _einsum_scores(q, k, weights)))


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.hip is None, "requires NVIDIA CUDA"
)
class TestFusedHeadScoresCUDA(unittest.TestCase):
    def _check(self, q, k, weights, *, launches=True, exact=False):
        expected = _einsum_scores(q, k, weights)
        with mock.patch.object(
            _fused_32_heads, "run", wraps=_fused_32_heads.run
        ) as run:
            actual = fused_head_scores(q, k, weights)
        self.assertEqual(run.call_count, int(launches))
        self.assertEqual(actual.dtype, torch.float32)
        self.assertEqual(actual.shape, expected.shape)
        where = f"q={tuple(q.shape)}, k={tuple(k.shape)}, strides={q.stride()}"
        if not launches or torch.cuda.get_device_capability() == (8, 0):
            # Where the model takes it (SM80), the same bits as einsum + reduce.
            self.assertTrue(torch.equal(actual, expected), where)
        if not launches:
            return
        # Elsewhere einsum's GEMM is not a reference (cuBLAS may reduce in
        # another order or in BF16), so compare with the float64 oracle.
        oracle, bound = _oracle_scores(q, k, weights)
        if exact:
            # Every dot product is exact in float32, so any order gives its bits.
            self.assertTrue(torch.equal(actual, oracle), where)
        else:
            err = (actual.double() - oracle.double()).abs()
            self.assertTrue(bool((err <= bound).all()), f"{where}: {err.max()}")

    @staticmethod
    def _inputs(rows, width, dim, seed):
        gen = torch.Generator(device="cuda").manual_seed(seed)

        def randn(*shape):
            return torch.randn(
                *shape, device="cuda", dtype=torch.bfloat16, generator=gen
            )

        return randn(rows, 32, dim), randn(width, dim), randn(rows, 32)

    @staticmethod
    def _exact_inputs(rows, width, dim, seed):
        # Integers in [-8, 8]: |dot| <= 64 * dim < 2**24, exact in float32.
        gen = torch.Generator(device="cuda").manual_seed(seed)

        def ints(*shape):
            x = torch.randint(-8, 9, shape, device="cuda", generator=gen)
            return x.to(torch.bfloat16)

        weights = torch.randn(
            rows, 32, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        return ints(rows, 32, dim), ints(width, dim), weights

    _SHAPES = [
        (rows, width, dim, seed)
        for rows in (1, 3, 16, 17)
        for width in (2, 3, 63, 64, 65, 257, 2049)
        for dim in (64, 128)
        for seed in (0, 42)
    ]

    def test_fused_shapes(self):
        for rows, width, dim, seed in self._SHAPES:
            with self.subTest(rows=rows, width=width, dim=dim, seed=seed):
                self._check(*self._inputs(rows, width, dim, seed))

    def test_fused_shapes_exact(self):
        # Bit-exact against the oracle on every GPU.
        for rows, width, dim, seed in self._SHAPES:
            with self.subTest(rows=rows, width=width, dim=dim, seed=seed):
                self._check(*self._exact_inputs(rows, width, dim, seed), exact=True)

    def test_strided_rows(self):
        q, k, weights = self._inputs(34, 1000, 128, 7)
        self.assertFalse(q[::2].is_contiguous())
        self._check(q[::2], k, weights[::2])
        self._check(q, k[::3], weights)

    def test_fallbacks(self):
        q, k, weights = self._inputs(3, 257, 128, 1)
        for name, args in (
            ("width 0", (q, k[:0], weights)),
            ("width 1", (q, k[:1], weights)),
            ("16 heads", (q[:, :16], k, weights[:, :16])),
            ("float32", (q.float(), k.float(), weights.float())),
            ("dim 96", (q[..., :96], k[:, :96].contiguous(), weights)),
        ):
            with self.subTest(name):
                self._check(*args, launches=False)

    def test_empty_rows(self):
        q, k, weights = self._inputs(0, 257, 128, 0)
        self._check(q, k, weights, launches=False)


if __name__ == "__main__":
    unittest.main()
