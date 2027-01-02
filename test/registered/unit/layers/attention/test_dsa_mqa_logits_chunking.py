"""Contract tests for the MQA-logits chunk budget shared by the DSA and DSV4
indexers."""

import types
from unittest import mock

import pytest
import torch

from sglang.srt.layers.attention import mqa_logits_utils
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _budget(
    *,
    deterministic,
    free_bytes,
    total_gb=192,
    mem_fraction_static=0.9,
    is_integrated=False,
):
    """`mqa_logits_budget_bytes` on a stubbed device, with `free_bytes`
    reported free; also whether free memory was queried."""
    total = total_gb * 2**30
    props = types.SimpleNamespace(total_memory=total, is_integrated=is_integrated)
    mem_get_info = mock.Mock(return_value=(free_bytes, total))
    device_module = types.SimpleNamespace(
        get_device_properties=lambda index: props, mem_get_info=mem_get_info
    )
    schedule = types.SimpleNamespace(mem_fraction_static=mem_fraction_static)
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


def test_torch_packed_mqa_scores_respect_request_boundaries():
    """Packed prefill must honor the Torch fallback and mask adjacent keys in each chunk."""
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention import sparse_mqa_backend as mqa
    from sglang.srt.layers.attention.dsa.utils import resolve_fp8_mqa_logits_fn

    lens = torch.tensor([2049, 2], dtype=torch.int32)
    keys = torch.zeros(2051, 128)
    keys[[0, 2048, 2049, 2050], 0] = torch.tensor([1.0, 2.0, -4.0, float("nan")])
    scales = torch.ones(2051, 1)
    scales[2048:2050, 0] = torch.tensor([2.0, 4.0])
    keys_u8 = keys.to(torch.float8_e4m3fn).view(torch.uint8)
    scales_u8 = scales.view(torch.uint8)
    rows = mqa.SparseMqaRows(torch.arange(2), torch.tensor([2049, 1]))
    q = torch.zeros(2, 2, 128)
    q[:, 0, 0], q[:, 1, 0] = 1, -1
    index_q = q.to(torch.float8_e4m3fn)
    index_weights = torch.tensor([[2.0, 3.0], [2.0, 3.0]])
    chunks = []
    resolve_fp8_mqa_logits_fn.cache_clear()
    try:
        with envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.override(True):
            fp8_mqa_logits, width, kv, starts, ends = mqa._prepare_packed_mqa_scorer(
                keys_u8, scales_u8, lens, rows
            )
            assert width == 2052
            for start in range(rows.requests.numel()):
                part = slice(start, start + 1)
                chunks.append(
                    fp8_mqa_logits(
                        index_q[part],
                        kv,
                        index_weights[part],
                        starts[part],
                        ends[part],
                        clean_logits=False,
                    )
                )
    finally:
        resolve_fp8_mqa_logits_fn.cache_clear()
    expected = torch.zeros(2, 2052)
    expected[0, 0], expected[0, 2048], expected[1, 2049] = 2, 8, 48
    torch.testing.assert_close(torch.cat(chunks), expected)


def test_integrated_gpu_caps_static_and_runtime_budget():
    """Integrated/unified-memory GPUs share DRAM with the host OS, so both
    recorded auto-KV reservation (mem_fraction_static=None) and 1M-context
    prefill chunking must cap the fp32 MQA-logits scratch budget."""
    cap = mqa_logits_utils.MQA_LOGITS_MAX_BYTES_UMA
    discrete, _ = _budget(
        deterministic=False,
        free_bytes=32 * 2**30,
        total_gb=128,
        mem_fraction_static=0.85,
        is_integrated=False,
    )
    uma_roomy, _ = _budget(
        deterministic=False,
        free_bytes=32 * 2**30,
        total_gb=128,
        mem_fraction_static=0.85,
        is_integrated=True,
    )
    uma_auto_kv, queried_det = _budget(
        deterministic=True,
        free_bytes=32 * 2**30,
        total_gb=128,
        mem_fraction_static=None,
        is_integrated=True,
    )
    uma_tight, queried_tight = _budget(
        deterministic=False,
        free_bytes=64 * 2**20,
        total_gb=128,
        mem_fraction_static=0.85,
        is_integrated=True,
    )

    assert discrete > cap
    assert uma_roomy == cap
    assert uma_auto_kv == cap
    assert not queried_det
    assert queried_tight
    assert uma_tight < cap

    row_bytes = mqa_logits_utils.mqa_logits_row_bytes(1_048_576)
    assert row_bytes == 4 * 2**20
    assert (
        mqa_logits_utils.mqa_logits_rows_per_chunk(
            num_rows=1024, row_bytes=row_bytes, budget_bytes=uma_roomy
        )
        == 64
    )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
