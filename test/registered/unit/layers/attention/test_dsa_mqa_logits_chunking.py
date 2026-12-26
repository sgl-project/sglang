"""Contract tests for the MQA-logits chunk budget shared by the DSA and DSV4
indexers."""

import contextlib
import sys
import types
from types import SimpleNamespace as NS
from unittest import mock

import pytest
import torch

torch = pytest.importorskip("torch")

from sglang.srt.layers.attention import mqa_logits_utils  # noqa: E402
from sglang.srt.layers.attention.dsa import dsa_indexer  # noqa: E402
from sglang.srt.layers.attention.dsa.dsa_fp4_indexer import Fp4Indexer  # noqa: E402
from sglang.srt.layers.attention.dsa.dsa_indexer import (  # noqa: E402
    Indexer,
    _record_stream,
)
from sglang.srt.layers.attention.dsa_backend import _eager_max_seqlen_k  # noqa: E402
from sglang.srt.layers.attention.mqa_logits_utils import (  # noqa: E402
    MQA_LOGITS_BF16_BYTES_PER_ELEM,
    MQA_LOGITS_BYTES_PER_ELEM,
    MQA_LOGITS_MAX_INT32_ELEMS,
    MQA_LOGITS_SCRATCH_MAX_BYTES,
    mqa_logits_aligned_rows_per_chunk,
    mqa_logits_alloc_bytes,
    mqa_logits_paged_chunk_units,
    mqa_logits_row_bytes,
)
from sglang.srt.mem_cache.kv.sizing import (  # noqa: E402
    estimate_default_max_running_requests,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.test.ci.ci_register import register_cpu_ci  # noqa: E402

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
    b, ctx = MQA_LOGITS_SCRATCH_MAX_BYTES, 1_048_576
    akw = dict(num_rows=8192, num_cols=ctx, budget_bytes=b)
    r32 = mqa_logits_aligned_rows_per_chunk(elem_bytes=MQA_LOGITS_BYTES_PER_ELEM, **akw)
    r16 = mqa_logits_aligned_rows_per_chunk(
        elem_bytes=MQA_LOGITS_BF16_BYTES_PER_ELEM, **akw
    )
    assert r16 > r32 and mqa_logits_alloc_bytes(num_rows=r32, num_cols=ctx) <= b
    skw = dict(num_rows=4096, num_cols=524_288, budget_bytes=b, block_q=4, sm_count=152)
    assert mqa_logits_aligned_rows_per_chunk(**skw) % 608 == 0
    for bs, nn, bb, sm, exp in (
        (256, 4, 4_600_000_000, 148, 148),
        (512, 4, 64 << 30, None, 511),
        (2047, 1, 64 << 30, None, None),
    ):
        kw = dict(num_units=bs, unit_rows=nn, max_seq_len=ctx, rocm=False)
        got = mqa_logits_paged_chunk_units(
            get_budget_bytes=lambda v=bb: v, max_units_per_call=sm, **kw
        )
        assert got == exp
        elems = (bs if got is None else got) * nn * (mqa_logits_row_bytes(ctx) // 4)
        assert elems <= MQA_LOGITS_MAX_INT32_ELEMS
    assert estimate_default_max_running_requests(10_000_000, ctx) == 512
    bad_max = lambda: (_ for _ in ()).throw(AssertionError())
    fb = NS(seq_lens=NS(is_cuda=True, numel=lambda: 1, max=bad_max), seq_lens_cpu=None)
    with mock.patch("torch.cuda.is_current_stream_capturing", return_value=True):
        assert _eager_max_seqlen_k(fb, 0, ctx, allow_device_sync=True) == ctx


def test_fp4_indexer_ragged_alloc_ctx_uncompressed_ks_and_record_stream():
    ks = torch.tensor([2, 2], dtype=torch.int32)
    ke = torch.tensor([4, 4], dtype=torch.int32)
    seen_bytes, seen_ks, z_u8 = [], [], lambda *s: torch.zeros(*s, dtype=torch.uint8)

    @contextlib.contextmanager
    def _rctx(_dev, *, alloc_bytes, cap_bytes, is_capture_mode=False):
        seen_bytes.append(alloc_bytes)
        yield

    dg = types.ModuleType("deep_gemm")
    l_out = torch.tensor([[0.0, 0.0, 3.0, 9.0], [0.0, 0.0, 8.0, 4.0]])
    dg.fp8_fp4_mqa_logits = lambda *_, clean_logits: l_out
    q_fp4 = lambda _q: (z_u8(2, 4, 64), torch.zeros(2, 4, dtype=torch.int32))
    sd = dict(
        _INDEX_K_DTYPE=Fp4Indexer._INDEX_K_DTYPE, fp4_index_k=Fp4Indexer.fp4_index_k
    )
    sd.update(_MQA_LOGITS_BYTES_PER_ELEM=MQA_LOGITS_BYTES_PER_ELEM, index_topk=1)
    sd.update(sm_count=148, linear_gate=None, sampled_prefill_topk=None)
    sd.update(use_sm120_fused_indexer=False)
    sd.update(_quantize_fp4=q_fp4, _indexer_tp_split=lambda **_: None)
    sd.update(_pad_heads_for_deep_gemm=lambda q, w: (q, w, q.shape[1]))
    sd.update(_get_mqa_logits_budget_bytes=lambda _: 64 << 30)
    sd.update(_with_real_sm_count=contextlib.nullcontext)
    sd.update(_mask_init_and_local_tokens=lambda _l, _s, k: seen_ks.append(k.clone()))
    standin = NS(**sd)
    standin._mqa_logits = types.MethodType(Fp4Indexer._mqa_logits, standin)
    pool = NS(
        index_page_size=64,
        get_index_k_scale_buffer=lambda *_: (z_u8(4, 64), z_u8(4, 4)),
    )
    tfn = lambda lg, _k, *, ks: (
        seen_ks.append(ks.clone()) or lg[:, 2:].argmax(-1, True).int() + ks[:, None]
    )
    i32 = lambda *v: torch.tensor(v, dtype=torch.int32)
    md = dict(get_logical_page_table=lambda: torch.zeros(1, 1, dtype=torch.int32))
    md.update(get_indexer_kvcache_range=lambda: (ks, ke))
    md.update(get_indexer_kvcache_start_cpu=lambda: ks)
    md.update(
        get_indexer_seq_len_cpu=lambda: i32(4), get_indexer_seq_len=lambda: i32(4)
    )
    md.update(
        get_seqlens_expanded=lambda: i32(3, 4), get_token_to_batch_idx=lambda: i32(0, 0)
    )
    md.update(
        topk_backend=NS(is_sgl_kernel=lambda: False, should_use_topk_v2=lambda: True)
    )
    md.update(force_unfused_topk=False, topk_transform=tfn)
    fb = NS(forward_mode=ForwardMode.EXTEND, seq_lens_cpu=[4], extend_seq_lens_cpu=[2])
    QCls = type(
        "_Q",
        (),
        {
            "shape": (2, 4, 128),
            "device": NS(index=0),
            "__getitem__": lambda _, i: torch.zeros(2, 4, 128)[i],
        },
    )
    pm = dict(_is_cuda=True, _is_hip=False, _is_mlu=False, _is_xpu=False)
    pm.update(_is_gfx95_supported=False, dsa_shards_index_k=lambda: False)
    pm.update(get_token_to_kv_pool=lambda: pool, use_mx_indexer_logits=lambda: True)
    pm.update(use_bf16_indexer_logits=lambda: False, get_is_capture_mode=lambda: False)
    pm.update(mqa_logits_should_chunk=lambda **kw: (False, kw["get_budget_bytes"]()))
    pm.update(mqa_logits_scratch_pool_ctx=_rctx)
    out = torch.full((2, 1), -1, dtype=torch.int32)
    with (
        mock.patch.dict(sys.modules, {"deep_gemm": dg}),
        mock.patch.multiple(dsa_indexer, **pm),
    ):
        got = Indexer._get_topk_ragged(
            standin, fb, 0, QCls(), torch.ones(2, 4, 1), NS(**md), out
        )
    assert seen_bytes == [
        mqa_logits_alloc_bytes(
            num_rows=2, num_cols=4, elem_bytes=MQA_LOGITS_BYTES_PER_ELEM
        )
    ]
    assert len(seen_ks) == 2 and all(torch.equal(k, ks) for k in seen_ks)
    assert torch.equal(got, i32([3], [2]))

    rec = []
    CCls = type(
        "_C",
        (torch.Tensor,),
        {
            "is_cuda": property(lambda _: True),
            "record_stream": lambda s, st: rec.append((s.data_ptr(), st)),
        },
    )
    t0 = torch.zeros(2).as_subclass(CCls)
    _record_stream("s0", None, torch.zeros(2), t0)
    assert rec == [(t0.data_ptr(), "s0")]


def test_store_index_k_slices_cp_rows_and_mx_logits_guards_pow2_and_nope():
    from sglang.srt.layers.cp import utils as cp_utils

    written, seen, dispatched = [], [], []
    idx = NS(
        _write_index_k_cache=lambda _f, _p, _l, k, _q, loc: written.append(
            (k.shape[0], loc.shape[0])
        )
    )
    fb_cp = NS(
        forward_mode=ForwardMode.EXTEND, input_ids=torch.zeros(128, dtype=torch.long)
    )
    fb_cp.out_cache_loc = torch.arange(128, dtype=torch.int64)
    fb_cp.attn_cp_metadata = NS(total_seq_lens=100)
    with (
        mock.patch.object(
            cp_utils, "get_cp_strategy", lambda: NS(can_apply=lambda *_: True)
        ),
        mock.patch.object(dsa_indexer, "get_token_to_kv_pool", lambda: NS()),
    ):
        Indexer._store_index_k_cache(idx, fb_cp, 0, torch.zeros(128, 128))
    assert written == [(100, 100)]

    def _leg(k, c, loc, w, b, eps, cs, pos, ps, *, hadamard=False, neox_style=False):
        seen.append(("legacy", None))

    def _p2(
        k,
        c,
        loc,
        w,
        b,
        eps,
        cs,
        pos,
        ps,
        *,
        hadamard=False,
        neox_style=False,
        pow2_scale=False,
    ):
        seen.append(("pow2", pow2_scale))

    pool = NS(
        index_page_size=64,
        get_index_k_with_scale_buffer=lambda _: torch.zeros(
            (2, 8448), dtype=torch.uint8
        ),
    )
    fb = NS(
        forward_mode=ForwardMode.EXTEND,
        out_cache_loc=torch.arange(2, dtype=torch.int64),
    )
    kn = NS(weight=torch.ones(128), bias=torch.zeros(128), variance_epsilon=1e-6)

    def _mk(skip, fmt):
        d = dict(skip_rope=skip, scale_fmt=fmt, fp4_index_k=False, is_neox_style=True)
        d.update(fused_indexer_hadamard=True, k_norm=kn)
        d.update(_fused_rope_args=lambda pos: (torch.zeros(4, 64), pos))
        return NS(_pad_heads_for_deep_gemm=lambda q, w: (q, w, q.shape[1]), **d)

    rope_ue8m0, nope_l, rope_fp32 = (
        _mk(False, "ue8m0"),
        _mk(True, None),
        _mk(False, None),
    )
    bpm = dict(_is_fp8_fnuz=False, dsa_shards_index_k=lambda: False)
    bpm.update(
        can_use_dsa_fused_store=lambda *_: True, use_mx_indexer_logits=lambda: True
    )
    bpm.update(_index_k_write_targets=lambda _p, _l, loc: [(torch.zeros(1), loc, None)])
    bpm.update(get_token_to_kv_pool=lambda: pool)
    s_args = (torch.zeros(2, 128), torch.arange(2), fb, 0, None)
    cs_kw = dict(cos_sin_cache=torch.zeros(4, 64))

    with (
        mock.patch.object(
            dsa_indexer, "fused_k_indexer_norm_rope_store", _leg, create=True
        ),
        mock.patch.multiple(dsa_indexer, **bpm),
    ):
        assert Indexer._use_mx_indexer_logits(rope_ue8m0) is False
        Indexer._fused_k_prepare_and_store(rope_ue8m0, *s_args, **cs_kw)
    assert seen == [("legacy", None)]

    seen.clear()
    mpm = dict(bpm, use_bf16_indexer_logits=lambda: False)
    mpm.update(fp8_mqa_logits_mx=lambda *a, **kw: dispatched.append("mx") or "mx_out")
    mpm.update(
        resolve_fp8_mqa_logits_fn=lambda: (
            lambda *a, **kw: dispatched.append("fp32") or "fp32_out"
        )
    )
    with (
        mock.patch.object(
            dsa_indexer, "fused_k_indexer_norm_rope_store", _p2, create=True
        ),
        mock.patch.multiple(dsa_indexer, **mpm),
    ):
        flags = [
            Indexer._use_mx_indexer_logits(x) for x in (nope_l, rope_fp32, rope_ue8m0)
        ]
        assert flags == [False, False, True]
        for m in (rope_ue8m0, rope_fp32):
            Indexer._fused_k_prepare_and_store(m, *s_args, **cs_kw)
        la = (
            torch.zeros(2, 32, 128),
            (torch.zeros(4, 128), torch.ones(4)),
            torch.ones(2, 32),
            torch.zeros(2, dtype=torch.int32),
            torch.full((2,), 4, dtype=torch.int32),
        )
        assert (
            Indexer._mqa_logits(nope_l, *la),
            Indexer._mqa_logits(rope_ue8m0, *la),
        ) == ("fp32_out", "mx_out")
    assert seen == [("pow2", True), ("pow2", False)] and dispatched == ["fp32", "mx"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
