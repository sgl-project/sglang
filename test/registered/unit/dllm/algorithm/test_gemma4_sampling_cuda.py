"""DiffusionGemma denoiser statistics and sampling parity."""

import math
import unittest

import torch

from sglang.srt.dllm.algorithm.gemma4_renoise import (
    _denoiser_statistics,
    _denoiser_statistics_cuda,
    _sample_denoiser,
)
from sglang.srt.utils import is_cuda
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
register_amd_ci(est_time=50, stage="base-a-jit-kernel-unit", runner_config="amd")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TestGemma4SamplingCUDA(CustomTestCase):
    def test_statistics_bf16_output_and_changed_input_graph_replay(self):
        if torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("Split statistics dispatch requires Blackwell")
        logits = torch.zeros(2, 33, 65537, device="cuda")
        temperatures = torch.tensor([0.4, 0.8], device="cuda")
        _denoiser_statistics_cuda(logits, temperatures, write_soft=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = _denoiser_statistics_cuda(logits, temperatures, write_soft=True)
        for kind in (
            "uniform",
            "ties",
            "masked_chunk",
            "all_masked",
            "infinity",
            "nan",
        ):
            with self.subTest(kind=kind):
                logits.zero_()
                temperatures.copy_(temperatures.flip(0))
                if kind == "ties":
                    logits[:, :, 0] = logits[:, :, -1] = 5
                elif kind == "masked_chunk":
                    logits[:, :, :8192] = -float("inf")
                elif kind == "all_masked":
                    logits.fill_(-float("inf"))
                elif kind == "infinity":
                    logits[:, :, 123] = float("inf")
                elif kind == "nan":
                    logits[:, :, 123] = logits[:, :, 45000] = float("nan")
                graph.replay()
                expected = _denoiser_statistics(logits, temperatures)
                for got, want in zip(actual, expected):
                    torch.testing.assert_close(
                        got, want, rtol=2e-5, atol=2e-6, equal_nan=True
                    )
                if kind == "masked_chunk":
                    torch.testing.assert_close(
                        actual[1],
                        torch.full_like(actual[1], math.log(65537 - 8192)),
                        rtol=2e-5,
                        atol=2e-6,
                    )
                torch.testing.assert_close(
                    actual[3], actual[0].bfloat16(), rtol=0, atol=0, equal_nan=True
                )

    def test_full_vocabulary_statistics_and_sampling(self):
        generator = torch.Generator(device="cuda").manual_seed(123)
        for batch_size in (1, 3):
            with self.subTest(batch_size=batch_size):
                logits = torch.randn(
                    batch_size, 32, 262144, device="cuda", generator=generator
                )
                temperatures = torch.linspace(0.4, 0.8, batch_size, device="cuda")
                expected = _denoiser_statistics(logits, temperatures)
                actual = _denoiser_statistics_cuda(logits, temperatures)
                for got, want in zip(actual, expected):
                    torch.testing.assert_close(got, want, rtol=2e-5, atol=2e-6)
                a = torch.Generator(device="cuda").manual_seed(42)
                b = torch.Generator(device="cuda").manual_seed(42)
                probabilities = actual[0].reshape(-1, logits.shape[-1])
                torch.testing.assert_close(
                    _sample_denoiser(probabilities, a),
                    torch.multinomial(probabilities, 1, generator=b).squeeze(-1),
                )
                torch.testing.assert_close(a.get_state(), b.get_state())

    def test_in_range_neginf_logits_have_finite_entropy(self):
        """In-range -inf logits with surviving finite tokens must yield finite entropy,
        while all--inf rows remain NaN."""
        vocab = 65537
        logits = torch.zeros(1, 3, vocab, device="cuda", dtype=torch.float32)
        logits[0, 1, :8192] = -float("inf")
        logits[0, 2, :] = -float("inf")
        temperatures = torch.ones(1, device="cuda", dtype=torch.float32)

        fns = [("eager", _denoiser_statistics)]
        if is_cuda():
            from sglang.kernels.ops.sampling.denoiser_statistics import (
                denoiser_statistics,
            )

            fns.append(("triton", denoiser_statistics))

        for name, fn in fns:
            with self.subTest(impl=name):
                probs, entropies, _ = fn(logits, temperatures)
                torch.testing.assert_close(
                    entropies[0, 0],
                    torch.tensor(math.log(vocab), device="cuda"),
                    rtol=2e-5,
                    atol=2e-6,
                )
                torch.testing.assert_close(
                    entropies[0, 1],
                    torch.tensor(math.log(vocab - 8192), device="cuda"),
                    rtol=2e-5,
                    atol=2e-6,
                )
                self.assertTrue(bool(torch.isnan(entropies[0, 2])))
                torch.testing.assert_close(
                    probs[0, 1].sum(),
                    torch.tensor(1.0, device="cuda"),
                    rtol=1e-5,
                    atol=1e-5,
                )


if __name__ == "__main__":
    unittest.main()
