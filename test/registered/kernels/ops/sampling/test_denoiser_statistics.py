import sys

import pytest
import torch

from sglang.kernels.ops.sampling.denoiser_statistics import denoiser_statistics
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _reference(logits: torch.Tensor, temperatures: torch.Tensor):
    scaled = logits / temperatures[:, None, None]
    log_probs = torch.log_softmax(scaled, dim=-1, dtype=torch.float32)
    probs = log_probs.exp()
    entropy = -(log_probs * probs).sum(dim=-1)
    return probs, entropy, logits.argmax(dim=-1)


@pytest.mark.parametrize("vocab", (65_536, 151_936, 262_144))
@pytest.mark.parametrize("write_soft", (False, True))
def test_denoiser_statistics_parity(vocab: int, write_soft: bool):
    rng = torch.Generator(device="cuda").manual_seed(123)
    logits = torch.randn(
        (2, 32, vocab), dtype=torch.float32, device="cuda", generator=rng
    )
    temperatures = torch.tensor([0.4, 0.8], dtype=torch.float32, device="cuda")
    soft = torch.empty_like(logits, dtype=torch.bfloat16) if write_soft else None

    probs, entropy, argmax = denoiser_statistics(logits, temperatures, soft)
    ref_probs, ref_entropy, ref_argmax = _reference(logits, temperatures)

    torch.testing.assert_close(probs, ref_probs, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(entropy, ref_entropy, rtol=2e-5, atol=2e-6)
    torch.testing.assert_close(argmax, ref_argmax)
    if write_soft:
        torch.testing.assert_close(soft, probs.bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize("vocab", (65_536, 151_936, 262_144))
def test_denoiser_statistics_nan_and_edge_argmax_across_chunks(vocab: int):
    rng = torch.Generator(device="cuda").manual_seed(427)
    logits = torch.randn(
        (2, 8, vocab), dtype=torch.float32, device="cuda", generator=rng
    )
    temperatures = torch.tensor([0.4, 0.8], dtype=torch.float32, device="cuda")

    # Row 0: tie across first and last chunks.
    logits[0, 0, 3] = logits[0, 0, vocab - 17] = 32.0
    # Row 1: NaN in chunk 0 while a later chunk holds a strictly larger finite max.
    logits[0, 1, 17] = float("nan")
    logits[0, 1, 12_345] = 50.0
    # Row 2: NaNs in multiple later chunks while chunk 0 holds a larger finite max.
    logits[0, 2, 5] = 100.0
    logits[0, 2, 8_200] = logits[0, 2, vocab - 17] = float("nan")
    # Row 3: NaN in the last chunk vs +inf in chunk 0 (PyTorch argmax picks NaN).
    logits[0, 3, 7] = float("inf")
    logits[0, 3, vocab - 1] = float("nan")
    # Row 4: all -inf.
    logits[0, 4].fill_(-float("inf"))
    # Row 5: all NaN.
    logits[0, 5].fill_(float("nan"))
    # Row 6: +inf only in chunk 0.
    logits[0, 6, 7] = float("inf")

    soft = torch.empty_like(logits, dtype=torch.bfloat16)
    probs, entropy, argmax = denoiser_statistics(logits, temperatures, soft)
    ref_probs, ref_entropy, ref_argmax = _reference(logits, temperatures)

    torch.testing.assert_close(probs, ref_probs, rtol=2e-5, atol=2e-6, equal_nan=True)
    torch.testing.assert_close(
        entropy, ref_entropy, rtol=2e-5, atol=2e-6, equal_nan=True
    )
    torch.testing.assert_close(argmax, ref_argmax)
    torch.testing.assert_close(soft, probs.bfloat16(), rtol=0, atol=0, equal_nan=True)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
