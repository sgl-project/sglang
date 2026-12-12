"""DiffusionGemma denoiser statistics and sampling parity."""

import unittest

import torch

from sglang.srt.dllm.algorithm.gemma4_renoise import (
    _compiled_denoiser_statistics,
    _denoiser_statistics,
    _denoiser_statistics_cuda,
    _sample_denoiser,
    _use_split_denoiser_statistics,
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
        if not is_cuda() or torch.cuda.get_device_capability()[0] < 8:
            self.skipTest("Split statistics dispatch requires NVIDIA SM80+")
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
                torch.testing.assert_close(
                    actual[3], actual[0].bfloat16(), rtol=0, atol=0, equal_nan=True
                )

    def test_split_statistics_peak_memory_below_compiled(self):
        if not is_cuda() or torch.cuda.get_device_capability()[0] < 8:
            self.skipTest("Split statistics dispatch requires NVIDIA SM80+")
        logits = torch.randn(2, 64, 262144, device="cuda")
        temperatures = torch.linspace(0.4, 0.8, logits.shape[0], device="cuda")
        self.assertTrue(_use_split_denoiser_statistics(logits, temperatures))
        # Warm both paths so compilation and kernel loading are not measured.
        _compiled_denoiser_statistics(logits, temperatures)
        _denoiser_statistics_cuda(logits, temperatures, write_soft=True)
        torch.cuda.synchronize()

        def peak_memory(fn):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            result = fn()
            torch.cuda.synchronize()
            return torch.cuda.max_memory_allocated() - base, result

        compiled_peak, compiled = peak_memory(
            lambda: _compiled_denoiser_statistics(logits, temperatures)
        )
        del compiled
        split_peak, split = peak_memory(
            lambda: _denoiser_statistics_cuda(logits, temperatures, write_soft=True)
        )
        del split
        # The compiled path materializes processed logits and log-probabilities
        # (2 x 128 MiB here) before exponentiating; the split Triton kernel
        # merges the statistics in partial passes and only writes probabilities
        # plus BF16 soft probabilities, so its peak must be clearly lower.
        self.assertLess(split_peak, compiled_peak)
        self.assertLess(split_peak, compiled_peak * 0.8)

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


if __name__ == "__main__":
    unittest.main()
