"""Contract tests for the MQA-logits chunk budget shared by the DSA and DSV4
indexers."""

import types
from unittest import mock

import pytest

torch = pytest.importorskip("torch")

from sglang.srt.layers.attention import mqa_logits_utils  # noqa: E402
from sglang.srt.layers.attention.mqa_logits_utils import (  # noqa: E402
    MQA_LOGITS_BF16_BYTES_PER_ELEM,
    MQA_LOGITS_BYTES_PER_ELEM,
    MQA_LOGITS_SCRATCH_MAX_BYTES,
    mqa_logits_aligned_rows_per_chunk,
    mqa_logits_alloc_bytes,
    mqa_logits_scratch_pool_ctx,
    reset_mqa_logits_scratch_pools,
)
from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def test_aligned_chunk_sizing_fits_within_budget_for_fp32_and_bf16():
    budget = MQA_LOGITS_SCRATCH_MAX_BYTES
    for num_cols in (32_768, 524_288, 983_040, 1_048_576):
        for elem_bytes in (MQA_LOGITS_BYTES_PER_ELEM, MQA_LOGITS_BF16_BYTES_PER_ELEM):
            rows = mqa_logits_aligned_rows_per_chunk(
                num_rows=4096,
                num_cols=num_cols,
                budget_bytes=budget,
                elem_bytes=elem_bytes,
            )
            assert rows >= 1
            assert (
                mqa_logits_alloc_bytes(
                    num_rows=rows, num_cols=num_cols, elem_bytes=elem_bytes
                )
                <= budget
            )
            # Tail chunks smaller than max_rows also stay strictly inside budget.
            tail = max(1, rows - 3)
            assert (
                mqa_logits_alloc_bytes(
                    num_rows=tail, num_cols=num_cols, elem_bytes=elem_bytes
                )
                <= budget
            )
    # BF16 halves per-row bytes, so it fits more rows and fewer chunks at 1M context.
    rows_fp32 = mqa_logits_aligned_rows_per_chunk(
        num_rows=8192,
        num_cols=1_048_576,
        budget_bytes=budget,
        elem_bytes=MQA_LOGITS_BYTES_PER_ELEM,
    )
    rows_bf16 = mqa_logits_aligned_rows_per_chunk(
        num_rows=8192,
        num_cols=1_048_576,
        budget_bytes=budget,
        elem_bytes=MQA_LOGITS_BF16_BYTES_PER_ELEM,
    )
    assert rows_bf16 > rows_fp32
    # Balanced chunking eliminates tiny tail waves (8192 / 5 -> 1640, last chunk 1632).
    rows_dep8_512k = mqa_logits_aligned_rows_per_chunk(
        num_rows=8192,
        num_cols=524_288,
        budget_bytes=budget,
        elem_bytes=MQA_LOGITS_BYTES_PER_ELEM,
    )
    assert 8192 % rows_dep8_512k >= rows_dep8_512k - 64


def test_sm_wave_aligned_chunking_minimizes_waves_within_budget():
    budget = MQA_LOGITS_SCRATCH_MAX_BYTES
    sm_count, block_q = 152, 4
    wave_rows = sm_count * block_q
    for num_rows, num_cols in (
        (4096, 524_288),
        (4096, 623_000),
        (4096, 983_040),
        (8192, 524_288),
    ):
        chunk = mqa_logits_aligned_rows_per_chunk(
            num_rows=num_rows,
            num_cols=num_cols,
            budget_bytes=budget,
            elem_bytes=MQA_LOGITS_BYTES_PER_ELEM,
            block_q=block_q,
            sm_count=sm_count,
        )
        assert chunk % wave_rows == 0
        assert (
            mqa_logits_alloc_bytes(
                num_rows=chunk, num_cols=num_cols, elem_bytes=MQA_LOGITS_BYTES_PER_ELEM
            )
            <= budget
        )
        total_waves = 0
        rem = num_rows
        while rem > 0:
            take = min(chunk, rem)
            total_waves += (take + wave_rows - 1) // wave_rows
            rem -= take
        assert total_waves == (num_rows + wave_rows - 1) // wave_rows


def test_scratch_pool_ctx_reuses_pool_and_respects_cap_and_capture():
    reset_mqa_logits_scratch_pools()
    created_pools = []
    used_pools = []

    class _FakePool:
        def __init__(self):
            created_pools.append(self)

    class _UsePool:
        def __init__(self, pool):
            self.pool = pool

        def __enter__(self):
            used_pools.append(self.pool)
            return self.pool

        def __exit__(self, *exc):
            return False

    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        ),
        mock.patch.object(torch.cuda, "MemPool", _FakePool, create=True),
        mock.patch.object(torch.cuda, "use_mem_pool", _UsePool, create=True),
        mock.patch.object(torch, "empty", return_value=torch.empty(0)),
    ):
        cap = 512 * (1 << 20)
        # Below min_bytes before creation: stays on default allocator.
        with mqa_logits_scratch_pool_ctx(0, alloc_bytes=1 << 20, cap_bytes=cap):
            pass
        assert len(created_pools) == 0

        # First large call creates and pre-warms one pool; second reuses it.
        with mqa_logits_scratch_pool_ctx(0, alloc_bytes=300 * (1 << 20), cap_bytes=cap):
            pass
        with mqa_logits_scratch_pool_ctx(0, alloc_bytes=128 * (1 << 20), cap_bytes=cap):
            pass
        assert len(created_pools) == 1
        # 1 pre-warm + 2 live uses = 3 enters on the same pool.
        assert len(used_pools) == 3
        assert all(p is created_pools[0] for p in used_pools)

        # Exceeding cap falls back to default allocator without growing pool.
        with mqa_logits_scratch_pool_ctx(0, alloc_bytes=cap + 1, cap_bytes=cap):
            pass
        assert len(used_pools) == 3

        # Capture mode bypasses the scratch pool.
        with mqa_logits_scratch_pool_ctx(
            0, alloc_bytes=300 * (1 << 20), cap_bytes=cap, is_capture_mode=True
        ):
            pass
        assert len(used_pools) == 3

        with mock.patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=True
        ):
            with mqa_logits_scratch_pool_ctx(
                0, alloc_bytes=300 * (1 << 20), cap_bytes=cap
            ):
                pass
        assert len(used_pools) == 3
    reset_mqa_logits_scratch_pools()


def _budget(*, deterministic, free_bytes):
    """`mqa_logits_budget_bytes` on a stubbed 192 GiB device at
    mem_fraction_static 0.9, with `free_bytes` reported free; also whether
    free memory was queried."""
    total = 192 * 2**30
    props = types.SimpleNamespace(total_memory=total)
    mem_get_info = mock.Mock(return_value=(free_bytes, total))
    device_module = types.SimpleNamespace(
        get_device_properties=lambda index: props, mem_get_info=mem_get_info
    )
    schedule = types.SimpleNamespace(mem_fraction_static=0.9)
    exec_config = types.SimpleNamespace(
        deterministic=types.SimpleNamespace(
            enable_deterministic_inference=deterministic
        )
    )
    with (
        mock.patch.object(mqa_logits_utils, "get_device_module", lambda: device_module),
        mock.patch.object(mqa_logits_utils, "get_schedule", lambda: schedule),
        mock.patch.object(mqa_logits_utils, "get_exec", lambda: exec_config),
        mock.patch.object(mqa_logits_utils, "is_xpu", lambda: False),
        mock.patch.object(mqa_logits_utils, "is_hip", lambda: False),
    ):
        budget = mqa_logits_utils.mqa_logits_budget_bytes(
            device_index=0, allow_sync=True
        )
    return budget, mem_get_info.called


def test_free_memory_caps_the_budget():
    roomy, _ = _budget(deterministic=False, free_bytes=64 * 2**30)
    tight, queried = _budget(deterministic=False, free_bytes=2**20)
    assert queried
    assert tight < roomy


def test_deterministic_inference_budget_ignores_free_memory():
    """Free memory changes from run to run; a budget that followed it would
    change how the indexers split the logits into row chunks, and the logits
    kernel does not give a row the same result for every chunk size."""
    results = {
        _budget(deterministic=True, free_bytes=free)
        for free in (2**20, 2**30, 64 * 2**30)
    }
    assert len(results) == 1
    ((budget, queried),) = results
    assert not queried
    assert budget == _budget(deterministic=False, free_bytes=64 * 2**30)[0]


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
