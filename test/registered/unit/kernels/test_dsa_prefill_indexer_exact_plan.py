"""CPU invariants for FP8 prefill indexer sample strides and UMMA fallback coverage."""

import math
import re
import sys
from pathlib import Path

import pytest

from sglang.kernels.ops.attention.dsa.litetopk_prefill.fp8_indexer_exact_fallback import (
    compute_eff_slots,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

_CSRC_DIR = (
    Path(__file__).resolve().parents[4]
    / "python"
    / "sglang"
    / "kernels"
    / "jit"
    / "csrc"
    / "dsa"
    / "litetopk_prefill"
)


def _parse_cuh_strides() -> tuple[int, int, int]:
    src = (_CSRC_DIR / "fp8_indexer.cuh").read_text()
    match = re.search(
        r"sample_stride\(uint32_t m\)\s*\{\s*return\s+m\s*==\s*0\s*\?\s*(\d+)u\s*:\s*m\s*==\s*1\s*\?\s*(\d+)u\s*:\s*(\d+)u;",
        src,
    )
    assert match is not None, "could not parse sample_stride() in fp8_indexer.cuh"
    return tuple(int(match.group(i)) for i in (1, 2, 3))


def _parse_max_umma_batches() -> int:
    src = (_CSRC_DIR / "fp8_indexer_exact_fallback.cuh").read_text()
    match = re.search(r"constexpr\s+uint32_t\s+kMaxUmmaBatches\s*=\s*(\d+);", src)
    assert match is not None, "could not parse kMaxUmmaBatches"
    return int(match.group(1))


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    return all(n % d != 0 for d in range(2, math.isqrt(n) + 1))


def test_indexer_sample_strides_are_prime_and_fit_sample_tiles():
    """Composite strides alias periodic prompts (e.g., 25-tok log lines with stride 65)."""
    strides = _parse_cuh_strides()
    max_samples = 32 * 256  # kMaxSampleTiles * kSplitKV
    span_caps = (524288, 1048576, 2097152)

    for stride, cap in zip(strides, span_caps):
        assert _is_prime(stride), f"sample_stride {stride} must be prime"
        assert math.ceil(cap / stride) <= max_samples, (
            f"stride {stride} exceeds {max_samples} sample slots at span={cap}"
        )

    for period in range(2, min(strides)):
        for stride in strides:
            assert math.gcd(stride, period) == 1


@pytest.mark.parametrize("rows", [4096, 8192])
@pytest.mark.parametrize("num_keys", [32768, 262144, 524288, 945154, 1048576])
def test_exact_fallback_umma_covers_full_chunk_without_tail_kernel(
    rows: int, num_keys: int
):
    """All rows up to 8192 at <=1M keys must stay on UMMA and never hit scalar tail_kernel."""
    max_batches = _parse_max_umma_batches()
    eff_slots = compute_eff_slots(rows, num_keys)
    assert eff_slots > 0
    assert max_batches * eff_slots >= rows, (
        f"rows={rows} keys={num_keys}: {max_batches}*{eff_slots} < {rows} would drop to tail_kernel"
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
