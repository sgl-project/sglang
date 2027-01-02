"""Regular FlashInfer MLA prefill builds unpinned CPU int32 indptrs without host
syncs, skips paged planning on ragged/MHA paths, and plans absorbed MLA once."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.attention import flashinfer_mla_backend as mla
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


@contextmanager
def _mla_env(*, chunk_kv=True, cp=False, piecewise_cg=False, breakable_cg=False):
    def _ragged(*_a, **_kw):
        return NS(
            begin_forward=Mock(),
            forward=Mock(side_effect=lambda q, k, v, **kw: q[..., :128].clone()),
            forward_return_lse=Mock(
                side_effect=lambda q, k, v, **kw: (
                    torch.zeros_like(q[..., :128]),
                    torch.zeros(q.shape[:2], dtype=torch.float32),
                )
            ),
        )

    def _paged(*_a, **_kw):
        return NS(plan=Mock(), run=Mock(side_effect=lambda *a, out=None: out))

    with patch.multiple(
        mla,
        create=True,
        get_disagg=lambda: NS(disaggregation_mode=None),
        get_schedule=lambda: NS(disable_chunked_prefix_cache=not chunk_kv),
        get_exec=lambda: NS(kernel=NS(flashinfer_mla_disable_ragged=False)),
        get_parallel=lambda: NS(attn_tp_size=1, attn_dcp_size=1),
        get_platform=lambda: NS(is_sm100=False),
        get_buffer=lambda _n, _f: torch.empty(1, dtype=torch.uint8),
        get_cuda_graph_max_batch_size=lambda n: n,
        BatchPrefillWithRaggedKVCacheWrapper=_ragged,
        BatchMLAPagedAttentionWrapper=_paged,
        is_cp_active=lambda _fb: cp,
        is_in_tc_piecewise_cuda_graph=lambda: piecewise_cg,
        is_in_breakable_cuda_graph=lambda: breakable_cg,
    ):
        yield


def _make_backend(*, chunk_kv: bool = True):
    kv_buf = torch.zeros(64, 1, 576, dtype=torch.float16)
    pack = Mock(
        side_effect=lambda _p, *, out, **_kw: (
            out.copy_(torch.arange(out.numel(), dtype=torch.int32))
            if out.numel()
            else None
        )
    )
    runner = NS(
        device="cpu",
        dtype=torch.float16,
        page_size=1,
        model=torch.nn.Module(),
        req_to_token_pool=NS(size=8, row_width=64),
        token_to_kv_pool=NS(layer_router=NS(read=lambda _i: NS(key=lambda: kv_buf))),
        runner_ids=NS(pack_read_stream=pack),
        model_config=NS(
            num_attention_heads=4,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            scaling=192**-0.5,
        ),
    )
    orig_zeros = torch.zeros

    def _cpu_zeros(*a, **kw):
        if not torch.cuda.is_available():
            kw.pop("pin_memory", None)
        return orig_zeros(*a, **kw)

    with _mla_env(chunk_kv=chunk_kv), patch.object(torch, "zeros", _cpu_zeros):
        return mla.FlashInferMLAAttnBackend(runner)


def _make_batch(prefix=(0, 0), extend=(3, 5), mode=ForwardMode.EXTEND, **ov):
    bs, seq = len(prefix), [p + e for p, e in zip(prefix, extend)]
    nc = ov.get("num_prefix_chunks")
    fields = dict(
        batch_size=bs,
        forward_mode=mode,
        req_pool_indices=torch.arange(bs, dtype=torch.int32),
        seq_lens=torch.tensor(seq, dtype=torch.int32),
        seq_lens_sum=sum(seq),
        extend_prefix_lens=torch.tensor(prefix, dtype=torch.int32),
        extend_prefix_lens_cpu=list(prefix),
        extend_seq_lens_cpu=list(extend),
        seq_lens_cpu=torch.tensor(seq, dtype=torch.int64),
        spec_info=None,
        attn_dcp_metadata=None,
        iteration_ids=None,
        mha_return_lse=False,
        num_prefix_chunks=nc,
        prefix_chunk_idx=0 if nc is not None else None,
        prefix_chunk_max_seq_lens=[1] * nc if nc is not None else None,
    )
    fields.update(ov)
    return NS(**fields)


def _layer(layer_id: int = 0, absorbed: bool = False):
    hd, vd = (576, 512) if absorbed else (192, 128)
    return NS(
        layer_id=layer_id,
        logit_cap=0.0,
        tp_q_head_num=4,
        tp_k_head_num=4,
        tp_v_head_num=4,
        head_dim=hd,
        v_head_dim=vd,
        scaling=hd**-0.5,
        attn_type=mla.AttentionType.DECODER,
    )


def _fast_ptrs(b):
    return {
        b.fast_plan_qo_indptr_cpu.data_ptr(),
        b.fast_plan_kv_indptr_cpu.data_ptr(),
        b.fast_plan_kv_len_arr_cpu.data_ptr(),
    }


def _check_i32(tc, t, expected, forbidden=()):
    tc.assertIsNotNone(t)
    tc.assertEqual((t.device.type, t.dtype, t.is_pinned()), ("cpu", torch.int32, False))
    tc.assertNotIn(t.data_ptr(), forbidden)
    torch.testing.assert_close(t, torch.tensor(expected, dtype=torch.int32))


class TestFlashInferMLAPrefillHostPlanCPU(CustomTestCase):
    def test_host_helpers_and_ragged_zero_sync(self):
        for bad in (None, [1], torch.tensor([1]), torch.empty(2, device="meta")):
            self.assertIsNone(mla._to_cpu_i32_prefix(bad, 2))
        fb = NS(seq_lens_cpu=torch.tensor([7, 10]), extend_prefix_lens_cpu=[2, 4])
        i1 = mla._resolve_extend_qo_indptr_cpu(fb, 2)
        _check_i32(self, i1, [0, 5, 11])
        _check_i32(
            self, mla._resolve_extend_qo_indptr_cpu(fb, 2), [0, 5, 11], {i1.data_ptr()}
        )

        b, batch = _make_backend(), _make_batch((0, 0), (3, 5))
        ptrs = _fast_ptrs(b)
        with _mla_env(), patch.object(torch.Tensor, "sum", side_effect=AssertionError):
            b.init_forward_metadata(batch)
            self.assertEqual(
                b.forward_metadata,
                mla.PrefillMetadata(b.prefill_wrapper_paged, True, False),
            )
            b.init_forward_metadata(batch)
        self.assertEqual(b.runner_ids.pack_read_stream.call_count, 0)
        self.assertEqual(b.prefill_wrapper_paged.plan.call_count, 0)
        c1, c2 = (
            c.kwargs for c in b.prefill_wrapper_ragged.begin_forward.call_args_list
        )
        _check_i32(self, c1["qo_indptr_cpu"], [0, 3, 8], ptrs)
        _check_i32(self, c1["kv_indptr_cpu"], [0, 3, 8], ptrs)
        torch.testing.assert_close(c1["qo_indptr_cpu"], c1["qo_indptr"])
        torch.testing.assert_close(c1["kv_indptr_cpu"], c1["kv_indptr"])
        _check_i32(
            self,
            c2["qo_indptr_cpu"],
            [0, 3, 8],
            ptrs | {c1["qo_indptr_cpu"].data_ptr()},
        )

        # Empty batch yields [0]; short host lengths fall back to None.
        b.prefill_wrapper_ragged.begin_forward.reset_mock()
        short = _make_batch((0, 0), (4, 6), extend_seq_lens_cpu=[4], seq_lens_cpu=[4])
        with _mla_env():
            b.init_forward_metadata(_make_batch((), ()))
            b.init_forward_metadata(short)
        z, s = (c.kwargs for c in b.prefill_wrapper_ragged.begin_forward.call_args_list)
        _check_i32(self, z["qo_indptr_cpu"], [0], ptrs)
        self.assertEqual((s["qo_indptr_cpu"], s["kv_indptr_cpu"]), (None, None))

    def test_mha_one_shot_and_chunked_kv_skip_paged_plan(self):
        b = _make_backend()
        ptrs = _fast_ptrs(b)
        one = _make_batch((4, 6), (5, 3), mha_one_shot=True, num_prefix_chunks=0)
        b.kv_indptr[1:3] = 999
        q = torch.randn(8, 4, 192, dtype=torch.float16)
        k = torch.randn(18, 4, 192, dtype=torch.float16)
        with _mla_env():
            b.init_forward_metadata(one)
            b.init_mha_chunk_metadata(one)
            one.attn_attend_prefix_cache = False
            b.forward_extend(q, k, k[..., :128], _layer(), one, False)
        self.assertFalse(b.forward_metadata.paged_planned)
        self.assertEqual(b.prefill_wrapper_paged.plan.call_count, 0)
        self.assertEqual(b.runner_ids.pack_read_stream.call_count, 0)
        kw = b.prefill_wrapper_ragged.begin_forward.call_args.kwargs
        _check_i32(self, kw["qo_indptr_cpu"], [0, 5, 8], ptrs)
        _check_i32(self, kw["kv_indptr_cpu"], [0, 9, 18], ptrs)
        torch.testing.assert_close(kw["qo_indptr_cpu"], kw["qo_indptr"])
        torch.testing.assert_close(kw["kv_indptr_cpu"], kw["kv_indptr"])
        torch.testing.assert_close(kw["kv_indptr_cpu"], b.kv_indptr[:3])

        c_lens = torch.tensor([[4, 2], [0, 0]], dtype=torch.int32)
        c_cu = torch.zeros((2, 3), dtype=torch.int32)
        c_cu[:, 1:] = torch.cumsum(c_lens, dim=1)
        chk = _make_batch(
            (4, 2),
            (3, 5),
            num_prefix_chunks=2,
            prefix_chunk_seq_lens_cpu=c_lens,
            prefix_chunk_cu_seq_lens=c_cu,
        )
        with _mla_env():
            b.init_forward_metadata(chk)
            b.init_mha_chunk_metadata(chk)
            ws = b.mha_chunk_kv_cache.chunk_ragged_wrappers
            for idx in range(2):
                chk.attn_attend_prefix_cache, chk.prefix_chunk_idx = True, idx
                ck = torch.randn(int(c_lens[idx].sum()), 4, 192, dtype=torch.float16)
                b.forward_extend(q, ck, ck[..., :128], _layer(), chk, False)
                ckw = ws[idx].begin_forward.call_args.kwargs
                _check_i32(self, ckw["qo_indptr_cpu"], [0, 3, 8], ptrs)
                _check_i32(self, ckw["kv_indptr_cpu"], c_cu[idx].tolist(), ptrs)
                torch.testing.assert_close(ckw["qo_indptr_cpu"], ckw["qo_indptr"])
                torch.testing.assert_close(ckw["kv_indptr_cpu"], ckw["kv_indptr"])
            chk.prefix_chunk_seq_lens_cpu = [torch.tensor([4], dtype=torch.int32)]
            b.init_mha_chunk_metadata(chk)
            self.assertIsNone(ws[0].begin_forward.call_args.kwargs["kv_indptr_cpu"])
        self.assertEqual(b.prefill_wrapper_paged.plan.call_count, 0)

    def test_deferred_paged_plan_and_cross_batch_reset(self):
        b = _make_backend()
        ptrs = _fast_ptrs(b)

        def _run_absorbed(batch):
            n = sum(batch.extend_seq_lens_cpu)
            q = torch.randn(n, 4, 512, dtype=torch.float16)
            qr = torch.randn(n, 4, 64, dtype=torch.float16)
            b.init_forward_metadata(batch)
            self.assertFalse(b.forward_metadata.paged_planned)
            for lid in (5, 7):
                b.forward_extend(q, None, None, _layer(lid, True), batch, False, qr)

        with _mla_env():
            _run_absorbed(_make_batch((4, 6), (3, 2)))
            self.assertEqual(b.prefill_wrapper_paged.plan.call_count, 1)

            b_rag = _make_batch((0, 0), (3, 2))
            q_rag = torch.randn(5, 4, 192, dtype=torch.float16)
            b.init_forward_metadata(b_rag)
            b.forward_extend(q_rag, q_rag, q_rag[..., :128], _layer(5), b_rag, False)
            self.assertEqual(b.prefill_wrapper_paged.plan.call_count, 1)

            _run_absorbed(_make_batch((4, 6), (3, 2), mode=ForwardMode.MIXED))
            self.assertEqual(b.prefill_wrapper_paged.plan.call_count, 2)

            b_bs3 = _make_batch((2, 3, 4), (2, 2, 2))
            _run_absorbed(b_bs3)
            self.assertEqual(b.prefill_wrapper_paged.plan.call_count, 3)
            args = b.prefill_wrapper_paged.plan.call_args.args
            for idx, dev in (
                (0, b.qo_indptr[:4]),
                (1, b.kv_indptr[:4]),
                (3, b_bs3.seq_lens),
            ):
                _check_i32(self, args[idx], dev.tolist(), ptrs)

    def test_negative_guards_plan_immediately_and_leave_draft_untouched(self):
        dcp = NS(
            dcp_kv_indptr=torch.tensor([0, 3, 7], dtype=torch.int32),
            dcp_kv_indices=torch.arange(7, dtype=torch.int32),
            dcp_kv_buffer=None,
        )
        draft_kw = dict(
            mode=ForwardMode.DRAFT_EXTEND_V2,
            spec_info=NS(num_tokens_per_req=3),
            extend=(3, 3),
        )
        cases = [
            ("tbo", dict(tbo_parent_token_range=(0, 8)), {}),
            ("cp", {}, dict(cp=True)),
            ("dcp", dict(attn_dcp_metadata=dcp), {}),
            ("breakable_cg", {}, dict(breakable_cg=True)),
            ("piecewise_cg", {}, dict(piecewise_cg=True)),
            ("dllm_extend", dict(mode=ForwardMode.DLLM_EXTEND), {}),
            ("draft_v2", draft_kw, {}),
            ("chunk_kv_off", {}, dict(chunk_kv=False)),
        ]
        for name, bkw, ekw in cases:
            with self.subTest(case=name):
                b, bkw = _make_backend(chunk_kv=ekw.get("chunk_kv", True)), dict(bkw)
                batch = _make_batch((4, 6), bkw.pop("extend", (3, 2)), **bkw)
                with _mla_env(**ekw):
                    b.init_forward_metadata(batch)
                self.assertTrue(b.forward_metadata.paged_planned)
                self.assertEqual(b.prefill_wrapper_paged.plan.call_count, 1)
                self.assertEqual(b.runner_ids.pack_read_stream.call_count, 1)
                args = b.prefill_wrapper_paged.plan.call_args.args
                if name == "dcp":
                    self.assertIs(args[1], dcp.dcp_kv_indptr)
                    self.assertIs(args[2], dcp.dcp_kv_indices)
                elif name == "draft_v2":
                    for idx, exp in ((0, [0, 3, 6]), (1, [0, 7, 16]), (3, [7, 9])):
                        self.assertEqual(args[idx].device.type, "cpu")
                        torch.testing.assert_close(
                            args[idx], torch.tensor(exp, dtype=torch.int32)
                        )
                elif name == "dllm_extend":
                    self.assertEqual(args[0].data_ptr(), b.qo_indptr.data_ptr())
                    self.assertEqual(args[1].data_ptr(), b.kv_indptr.data_ptr())
                else:
                    for idx, exp in ((0, [0, 3, 5]), (1, [0, 7, 15]), (3, [7, 8])):
                        _check_i32(self, args[idx], exp, _fast_ptrs(b))


if __name__ == "__main__":
    unittest.main()
