"""Contract tests for the MQA-logits chunk budget shared by the DSA and DSV4
indexers."""

import contextlib
import sys
import types
from types import SimpleNamespace as NS
from unittest import mock

import pytest
import torch

from sglang.srt.layers.attention import mqa_logits_utils
from sglang.srt.layers.attention.dsa import dsa_indexer
from sglang.srt.layers.attention.dsa.dsa_fp4_indexer import Fp4Indexer
from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.layers.attention.dsa_backend import _eager_max_seqlen_k
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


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


def test_1m_aligned_chunking_int32_guard_and_capture_seqlen():
    u, ctx = mqa_logits_utils, 1_048_576
    b = u.MQA_LOGITS_SCRATCH_MAX_BYTES
    akw = dict(num_rows=8192, num_cols=ctx, budget_bytes=b)
    r32 = u.mqa_logits_aligned_rows_per_chunk(elem_bytes=4, **akw)
    r16 = u.mqa_logits_aligned_rows_per_chunk(elem_bytes=2, **akw)
    assert r16 > r32 and u.mqa_logits_alloc_bytes(num_rows=r32, num_cols=ctx) <= b
    skw = dict(num_rows=4096, num_cols=524_288, budget_bytes=b, block_q=4, sm_count=152)
    assert u.mqa_logits_aligned_rows_per_chunk(**skw) % 608 == 0
    for bs, nn, bb, sm, exp in (
        (256, 4, 4_600_000_000, 148, 148),
        (512, 4, 64 << 30, None, 511),
        (2047, 1, 64 << 30, None, None),
    ):
        kw = dict(num_units=bs, unit_rows=nn, max_seq_len=ctx, rocm=False)
        got = u.mqa_logits_paged_chunk_units(
            get_budget_bytes=lambda v=bb: v, max_units_per_call=sm, **kw
        )
        assert got == exp
        elems = (bs if got is None else got) * nn * (u.mqa_logits_row_bytes(ctx) // 4)
        assert elems <= u.MQA_LOGITS_MAX_INT32_ELEMS
    bad_max = lambda: (_ for _ in ()).throw(AssertionError())
    fb = NS(seq_lens=NS(is_cuda=True, numel=lambda: 1, max=bad_max), seq_lens_cpu=None)
    with mock.patch("torch.cuda.is_current_stream_capturing", return_value=True):
        assert _eager_max_seqlen_k(fb, 0, ctx, allow_device_sync=True) == ctx


def test_fp4_indexer_alloc_ctx_and_cp_store_slice():
    from sglang.srt.layers.cp import utils as cp_utils

    ev, wr = [], []

    @contextlib.contextmanager
    def _ctx():
        ev.append(1)
        yield

    dg = types.ModuleType("deep_gemm")
    dg.fp8_fp4_mqa_logits = lambda *_, clean_logits: (
        ev.append(clean_logits) or torch.ones(2, 4)
    )
    z = lambda *s: torch.zeros(*s, dtype=torch.uint8)
    fp4 = NS(
        softmax_scale=1.0,
        _quantize_fp4=lambda _: (z(2, 6, 64), torch.zeros(2, 4, dtype=torch.int32)),
        _pad_heads_for_deep_gemm=lambda q, w: (q, w, w.shape[1]),
    )
    with mock.patch.dict(sys.modules, {"deep_gemm": dg}):
        q, kv, w, i = (
            torch.zeros(2, 4, 128),
            (z(4, 64), z(4, 4)),
            torch.ones(2, 4),
            torch.zeros(2, dtype=torch.int32),
        )
        out = Fp4Indexer._mqa_logits(fp4, q, kv, w, i, i + 4, alloc_ctx=_ctx())
    assert ev == [1, False] and out.shape == (2, 4)

    idx = NS(
        _write_index_k_cache=lambda _f, _p, _l, k, _q, loc: wr.append(
            (k.shape[0], loc.shape[0])
        )
    )
    cp = NS(total_seq_lens=100)
    fb = NS(
        forward_mode=ForwardMode.EXTEND,
        input_ids=torch.zeros(128),
        out_cache_loc=torch.arange(128),
        attn_cp_metadata=cp,
    )
    st = lambda: NS(can_apply=lambda *_: True)
    with (
        mock.patch.object(cp_utils, "get_cp_strategy", st),
        mock.patch.object(dsa_indexer, "get_token_to_kv_pool", lambda: NS()),
    ):
        Indexer._store_index_k_cache(idx, fb, 0, torch.zeros(128, 128))
    assert wr == [(100, 100)]


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
