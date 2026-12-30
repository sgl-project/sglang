"""Contract tests for the MQA-logits chunk budget shared by the DSA and DSV4
indexers."""

import sys
import types
from types import SimpleNamespace as NS
from unittest import mock

import pytest
import torch

from sglang.srt.layers.attention import mqa_logits_utils
from sglang.srt.layers.attention.dsa import dsa_indexer
from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnBackend,
    DSAMetadata,
    _build_paged_mqa_schedules_and_plans,
    _eager_max_seqlen_k,
)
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


def test_cp_store_score_and_chunked_paged_metadata_reuse():
    from sglang.srt.layers.cp import utils as cp_utils

    wr = []
    idx = NS(_write_index_k_cache=lambda _f, _p, _l, k, _q, loc: wr.append((k.shape[0], loc.shape[0])))  # fmt: skip
    fb = NS(
        forward_mode=ForwardMode.EXTEND, input_ids=torch.zeros(128),
        out_cache_loc=torch.arange(128), attn_cp_metadata=NS(total_seq_lens=100),
    )  # fmt: skip
    p1 = mock.patch.object(
        cp_utils, "get_cp_strategy", lambda: NS(can_apply=lambda *_: True)
    )
    p2 = mock.patch.object(dsa_indexer, "get_token_to_kv_pool", lambda: NS())
    with p1, p2:
        Indexer._store_index_k_cache(idx, fb, 0, torch.zeros(128, 128))
    assert wr == [(100, 100)]
    be = NS(
        _uses_paged_mqa_indexer=True, _paged_mqa_logits_backend=NS(is_aiter=lambda: False),
        physical_page_size=64, attn_dcp_size=1, _uses_flashinfer_paged_mqa_logits=lambda _m: False,
        _build_topk_v2_plan=lambda l: torch.cat([l[:1] * 0 + l.numel(), l]),
    )  # fmt: skip
    seq, pt = torch.arange(1, 7, dtype=torch.int32), torch.zeros(12, 2, dtype=torch.int32)  # fmt: skip
    exp, ctx = seq.repeat_interleave(2), seq.unsqueeze(1).expand(-1, 2).contiguous()
    m = "sglang.srt.layers.attention.dsa_backend."
    m_sched = mock.patch(m + "resolve_paged_mqa_logits_metadata_fn", lambda: lambda c, _b, _s: c.sum(1, True))  # fmt: skip
    m_bud = mock.patch(m + "mqa_logits_static_budget_bytes", lambda **_k: 1 << 30)
    m_plan = mock.patch(
        "sglang.kernels.ops.attention.dsv4.topk.plan_topk_v2",
        lambda l, _t=-1, *, out=None: out.copy_(torch.cat([l[:1] * 0 + l.numel(), l])),
    )
    with mock.patch(m + "is_cuda", lambda: True), mock.patch(m + "resolve_num_sms", lambda: 4), m_sched, m_bud, m_plan:  # fmt: skip
        ext_pl = _build_paged_mqa_schedules_and_plans(
            be, ForwardMode.EXTEND, TopkTransformMethod.PAGED, seq, exp,
            [2] * 6, pt, None, build_schedule=False, in_graph=False,
        )  # fmt: skip
        assert set(ext_pl) == {"topk_v2_plan"}
        pl = _build_paged_mqa_schedules_and_plans(
            be, ForwardMode.TARGET_VERIFY, TopkTransformMethod.PAGED, seq, exp,
            [2] * 6, pt, ctx, build_schedule=True, in_graph=True,
        )  # fmt: skip
        assert (pl["paged_mqa_schedule_metadata"], pl["topk_v2_plan"], pl["paged_mqa_chunk_units"]) == (None, None, 4)  # fmt: skip
        md = DSAMetadata(
            64, seq, 1, 128, seq, seq, None, pt, exp, exp, exp, [2] * 6, exp + 10, **pl
        )
        ptrs = [t.data_ptr() for t in (*md.paged_mqa_chunk_schedules, *md.topk_v2_chunk_plans)]  # fmt: skip
        DeepseekSparseAttnBackend._refresh_paged_mqa_schedule_metadata(be, md, ctx + 5)
        DeepseekSparseAttnBackend._refresh_topk_v2_plan(be, md)
        assert [t.data_ptr() for t in (*md.paged_mqa_chunk_schedules, *md.topk_v2_chunk_plans)] == ptrs  # fmt: skip
        assert [s.tolist() for s in md.paged_mqa_chunk_schedules] == [(ctx[a:b] + 5).sum(1, True).tolist() for a, b in ((0, 4), (4, 6))]  # fmt: skip
        assert [p[1:].tolist() for p in md.topk_v2_chunk_plans] == [(exp[a:b] + 10).tolist() for a, b in ((0, 8), (8, 12))]  # fmt: skip
        fi_be = NS(
            **{**be.__dict__, "_uses_flashinfer_paged_mqa_logits": lambda _m: True},
            _compute_flashinfer_paged_mqa_schedule=lambda _m, l, out=None: out.copy_(l + 1) if out is not None else l + 1,
        )  # fmt: skip
        with mock.patch(m + "mqa_logits_paged_chunk_units", lambda **_k: 4):
            fpl = _build_paged_mqa_schedules_and_plans(
                fi_be, ForwardMode.TARGET_VERIFY, TopkTransformMethod.PAGED, seq, exp,
                [2] * 6, pt, ctx, build_schedule=True, in_graph=True,
            )  # fmt: skip
        fmd = DSAMetadata(64, seq + 3, 1, 128, seq, seq, None, pt, exp, exp, exp, [2] * 6, exp, **fpl)  # fmt: skip
        fptrs = [t.data_ptr() for t in fmd.paged_mqa_chunk_schedules]
        DeepseekSparseAttnBackend._refresh_paged_mqa_schedule_metadata(fi_be, fmd, ctx, forward_mode=ForwardMode.TARGET_VERIFY)  # fmt: skip
        assert fmd.paged_mqa_schedule_metadata is None
        assert [t.data_ptr() for t in fmd.paged_mqa_chunk_schedules] == fptrs
        assert [s.tolist() for s in fmd.paged_mqa_chunk_schedules] == [(seq[a:b] + 4).tolist() for a, b in ((0, 4), (4, 6))]  # fmt: skip


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
