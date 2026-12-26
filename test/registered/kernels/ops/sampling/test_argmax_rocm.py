import sys

import pytest
import torch

from sglang.kernels.ops.sampling import _can_rocm_split_argmax
from sglang.kernels.ops.sampling import argmax as sampling_argmax
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(
    not is_gfx95_supported(), reason="ROCm split-vocab argmax"
)


def _reference(logits: torch.Tensor) -> torch.Tensor:
    # numpy returns the first maximum, the tie-break `sampling.argmax` promises;
    # NaN never wins, as in the CUDA JIT kernel.
    inf = float("inf")
    x = logits.float().cpu().nan_to_num(nan=-inf, posinf=inf, neginf=-inf)
    return torch.from_numpy(x.numpy().argmax(axis=1))


def _check(logits: torch.Tensor) -> None:
    assert _can_rocm_split_argmax(logits)
    got = sampling_argmax(logits)
    assert got.dtype == torch.int64
    torch.testing.assert_close(got.cpu(), _reference(logits))


@pytest.mark.parametrize("rows", [64, 108, 257, 512])
@pytest.mark.parametrize("vocab", [128000, 128256, 129280, 151936])
def test_matches_first_max(rows, vocab) -> None:
    _check(torch.randn(rows, vocab, device="cuda"))


def test_padded_rows() -> None:
    _check(torch.randn(64, 151936, device="cuda")[:, :129280])


def test_ties_take_lowest_index_across_slices() -> None:
    logits = torch.zeros(64, 129280, device="cuda")
    logits[:, 5000] = 1.0
    logits[:, 9000] = 1.0
    logits[:, 100000] = 1.0
    assert torch.all(sampling_argmax(logits).cpu() == 5000)


def test_nan_never_wins() -> None:
    logits = torch.randn(64, 129280, device="cuda")
    logits[:, 7] = float("nan")
    logits[3] = float("nan")
    logits[3, 4242] = -1.0
    _check(logits)
    assert sampling_argmax(logits)[3].item() == 4242


def test_masked_and_all_neg_inf_rows() -> None:
    logits = torch.full((64, 129280), float("-inf"), device="cuda")
    live = torch.arange(63, device="cuda") * 2011 + 5
    logits[torch.arange(63, device="cuda"), live] = 1.0
    got = sampling_argmax(logits).cpu()
    torch.testing.assert_close(got[:63], live.cpu())
    assert got[63].item() == 0


@pytest.mark.parametrize(
    "logits",
    [
        torch.randn(0, 129280),
        torch.randn(63, 129280),
        torch.randn(64, 127999),
        torch.randn(64, 129280, dtype=torch.bfloat16),
        torch.randn(129280, 64).t(),
    ],
    ids=["no-rows", "few-rows", "narrow", "bf16", "strided"],
)
def test_other_inputs_keep_torch_argmax(logits) -> None:
    logits = logits.cuda()
    assert not _can_rocm_split_argmax(logits)
    torch.testing.assert_close(sampling_argmax(logits), torch.argmax(logits, dim=-1))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
