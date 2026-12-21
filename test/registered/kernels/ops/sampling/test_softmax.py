from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

# SM100 runs exercise the JIT softmax kernel for eligible shapes.
register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
# backend-specific: ROCm uses the temperature_softmax kernel for per-row scaling.
register_amd_ci(est_time=10, stage="base-b", runner_config="1-gpu-small-amd")

import unittest
from itertools import product

import torch

from sglang.kernels.ops.sampling import softmax
from sglang.test.test_utils import CustomTestCase


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
class TestTemperatureSoftmax(CustomTestCase):
    @staticmethod
    def temperatures(rows: int) -> torch.Tensor:
        return torch.linspace(
            0.5, 1.5, rows, dtype=torch.float32, device="cuda"
        ).unsqueeze(1)

    def assert_matches_torch(
        self, logits: torch.Tensor, temperatures: torch.Tensor | None
    ):
        scaled_logits = logits if temperatures is None else logits / temperatures
        expected = torch.softmax(scaled_logits, dim=-1)
        actual = softmax(logits, temperatures=temperatures)

        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-7)

    def test_dense_logits(self):
        generator = torch.Generator(device="cuda").manual_seed(0)
        for rows, vocab_size in (
            (0, 1024),
            (1, 0),
            (1, 1024),
            (1, 32000),
            (1, 131072),
            (4, 154880),
            (64, 131072),
            (1, 262144),
            (7, 65537),
            (32, 128257),
            (33, 4096),
            (48, 154880),
            (384, 154880),
        ):
            with self.subTest(rows=rows, vocab_size=vocab_size):
                logits = torch.randn(
                    (rows, vocab_size),
                    dtype=torch.float32,
                    device="cuda",
                    generator=generator,
                )
                self.assert_matches_torch(logits, None)
                self.assert_matches_torch(logits, self.temperatures(rows))

    def test_noncontiguous_logits_fall_back(self):
        logits = torch.randn((4096, 3), dtype=torch.float32, device="cuda").T
        self.assert_matches_torch(logits, self.temperatures(logits.shape[0]))

    def test_misaligned_view_falls_back(self):
        # Row stride and vocab size are vector multiples, but the base address is not.
        logits = torch.randn((2, 1032), dtype=torch.float32, device="cuda")[:, 1:1025]
        self.assert_matches_torch(logits, None)

    def test_one_dimensional_temperatures_fall_back(self):
        """The fallback path must scale rows, including after expanding requests to rows."""
        for logits_shape, temperatures_shape, rows_per_request in (
            ((4, 3), (4,), 1),
            ((4, 4), (4,), 1),
            ((4, 4), (2,), 2),
            ((4, 4), (1, 2), 2),
        ):
            with self.subTest(
                logits_shape=logits_shape,
                temperatures_shape=temperatures_shape,
                rows_per_request=rows_per_request,
            ):
                logits = torch.randn(logits_shape, dtype=torch.float32, device="cuda")
                num_requests = logits_shape[0] // rows_per_request
                temperatures = torch.linspace(
                    0.5, 1.5, num_requests, dtype=torch.float32, device="cuda"
                ).reshape(temperatures_shape)
                per_row = (
                    temperatures.reshape(-1)
                    .repeat_interleave(rows_per_request)
                    .reshape(-1, 1)
                )
                expected = torch.softmax(logits / per_row, dim=-1)
                actual = softmax(
                    logits,
                    temperatures=temperatures,
                    rows_per_request=rows_per_request,
                )
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-7)

    def test_sanitized_nan_sentinels(self):
        # SGLANG_SANITIZE_NAN_LOGITS maps +-inf / NaN to +-1e30.
        logits = torch.randn((4, 32000), dtype=torch.float32, device="cuda")
        logits[0, 7] = 1e30
        logits[1, 7] = 1e30
        logits[1, 100:200] = -1e30
        logits[2, :] = -1e30
        logits[3, 31999] = 1e30
        self.assert_matches_torch(logits, None)
        self.assert_matches_torch(logits, self.temperatures(4))

    def test_sparse_grammar_mask_with_fully_masked_splits(self):
        for vocab_size, rows in product((65537, 131072), (1, 3, 16, 32, 384)):
            with self.subTest(vocab_size=vocab_size, rows=rows):
                allowed = torch.tensor(
                    [0, vocab_size // 2, vocab_size - 1],
                    device="cuda",
                    dtype=torch.long,
                )
                logits = torch.full(
                    (rows, vocab_size),
                    -float("inf"),
                    dtype=torch.float32,
                    device="cuda",
                )
                values = torch.arange(
                    rows * allowed.numel(), dtype=torch.float32, device="cuda"
                ).reshape(rows, allowed.numel())
                values = values.remainder(7).sub_(3)
                logits[:, allowed] = values
                self.assert_matches_torch(logits, self.temperatures(rows))


if __name__ == "__main__":
    unittest.main()
