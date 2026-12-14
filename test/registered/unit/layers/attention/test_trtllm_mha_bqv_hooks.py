# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""trtllm_mha hooks of the bqv BF16-Q x FP8-KV kernel: SGLANG_OPT_BQV_VERIFY and
SGLANG_OPT_XK_EXTEND.

Which calls the hooks take (BF16 Q over an FP8 K/V global layer; plain target
verify with rows == batch x q_len, or a plain EXTEND of >= 256 new tokens) and
what they pass to the kernel modules; the kernel modules themselves are faked.
CPU-only.
"""

import importlib
import sys
import unittest
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention import trtllm_mha_backend
from sglang.srt.layers.attention.trtllm_mha_backend import (
    TRTLLMHAAttnBackend,
    TRTLLMMHAMetadata,
)
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

FP8, BF16 = torch.float8_e4m3fn, torch.bfloat16
_PKG = "sglang.srt.layers.attention.bf16q_fp8kv_verify"


def _fake_verify_module():
    mod = SimpleNamespace(MAX_QT=10, MERGE_ROWS_MIN_ITEMS=16)
    mod.paged_view = lambda cache, kv_heads: cache
    mod.unsupported = mock.Mock(return_value=None)
    mod.compile_verify = mock.Mock()
    mod.vs_verify_attn = mock.Mock(side_effect=lambda q, *a, **k: a[4])
    return mod


def _layer(*, window=-1, attn_type=AttentionType.DECODER, kv_heads=1):
    return SimpleNamespace(
        attn_type=attn_type,
        sliding_window_size=window,
        tp_q_head_num=8 * kv_heads,
        tp_k_head_num=kv_heads,
        tp_v_head_num=kv_heads,
        head_dim=128,
    )


def _verify_backend(bs=2, q_len=8, mod=None):
    backend = TRTLLMHAAttnBackend.__new__(TRTLLMHAAttnBackend)
    backend.forward_metadata = TRTLLMMHAMetadata(
        cache_seqlens_int32=torch.tensor([300, 200, 100][:bs], dtype=torch.int32),
        max_seq_len_q=q_len,
    )
    backend._bqv = (mod or _fake_verify_module(), 1)
    return backend


def _verify_args(rows=16, q_dtype=BF16, kv_dtype=FP8):
    q = torch.zeros(rows, 8, 128, dtype=q_dtype)
    k = torch.zeros(4, 1, 64, 128, dtype=kv_dtype)
    v = torch.zeros(4, 1, 64, 128, dtype=kv_dtype)
    page_table = torch.zeros(4, 8, dtype=torch.int32)
    return q, k, v, page_table


class TestBqvVerifyHook(CustomTestCase):
    def test_serves_bf16_q_over_fp8_global_layer(self):
        backend = _verify_backend()
        mod = backend._bqv[0]
        q, k, v, page_table = _verify_args()
        o = backend._run_bqv_verify(q, k, v, page_table, _layer(), 0.5, 2.0)
        self.assertIsNotNone(o)
        self.assertEqual(tuple(o.shape), (16, 8 * 128))
        (q2, k4, v4, pt, seq_lens, out, s1, ks, s2), _ = mod.vs_verify_attn.call_args
        self.assertEqual(tuple(q2.shape), (16, 1024))
        self.assertEqual(q2.dtype, BF16)
        self.assertEqual(tuple(pt.shape), (2, 8))
        self.assertIs(seq_lens, backend.forward_metadata.cache_seqlens_int32)
        self.assertEqual((s1, ks, s2), (0.5, 1.0, 2.0))
        mod.unsupported.assert_called_once_with(k, v, 8, 8, 2)

    def test_declines_other_calls(self):
        q, k, v, page_table = _verify_args()
        cases = {
            "fp8 q": dict(q=q.to(FP8)),
            "bf16 kv": dict(k=k.to(BF16)),
            "window layer": dict(layer=_layer(window=127)),
            "encoder-only layer": dict(
                layer=_layer(attn_type=AttentionType.ENCODER_ONLY)
            ),
            "tensor scale": dict(s1=torch.tensor(0.5)),
            "pad rows": dict(q=torch.zeros(24, 8, 128, dtype=BF16)),
            "strided page table": dict(page_table=torch.zeros(4, 16).int()[:, ::2]),
        }
        for name, kw in cases.items():
            with self.subTest(name):
                backend = _verify_backend()
                o = backend._run_bqv_verify(
                    kw.get("q", q),
                    kw.get("k", k),
                    kw.get("v", v),
                    kw.get("page_table", page_table),
                    kw.get("layer", _layer()),
                    kw.get("s1", 0.5),
                    2.0,
                )
                self.assertIsNone(o)
                backend._bqv[0].vs_verify_attn.assert_not_called()
        backend = _verify_backend()
        backend.forward_metadata.is_ragged_verify = True
        self.assertIsNone(
            backend._run_bqv_verify(q, k, v, page_table, _layer(), 1.0, 1.0)
        )
        backend = _verify_backend()
        backend._bqv[0].unsupported.return_value = "q_tokens=11 outside 1..10"
        self.assertIsNone(
            backend._run_bqv_verify(q, k, v, page_table, _layer(), 1.0, 1.0)
        )

    def test_precompile_covers_every_graph_variant(self):
        mod = _fake_verify_module()
        backend = _verify_backend(mod=mod)
        backend._bqv_precompile(8)
        self.assertEqual(
            [c.args for c in mod.compile_verify.call_args_list],
            [(8, 1, 1), (8, 2, 1), (8, 16, 1)],
        )
        mod.compile_verify.reset_mock()
        backend._bqv_precompile(0)
        backend._bqv_precompile(11)
        mod.compile_verify.assert_not_called()


@contextmanager
def _init_env(cc=(10, 7), module="verify_attention"):
    """SM ``cc``, attention TP 8, and a fake kernel module (no CuTe DSL import)."""
    fake = SimpleNamespace(__name__=f"{_PKG}.{module}", compile_extend=mock.Mock())
    with ExitStack() as stack:
        stack.enter_context(
            mock.patch.object(torch.cuda, "get_device_capability", return_value=cc)
        )
        stack.enter_context(
            mock.patch.object(
                trtllm_mha_backend,
                "get_parallel",
                return_value=SimpleNamespace(attn_tp_size=8),
            )
        )
        stack.enter_context(mock.patch.dict(sys.modules, {f"{_PKG}.{module}": fake}))
        pkg = importlib.import_module(_PKG)
        stack.enter_context(mock.patch.object(pkg, module, fake, create=True))
        yield fake


def _init_backend(*, draft=False, kv=FP8, q=BF16, page=64, transform=None):
    backend = TRTLLMHAAttnBackend.__new__(TRTLLMHAAttnBackend)
    backend.is_draft_runner = draft
    backend.device = "cpu"
    backend.data_type = kv
    backend.q_data_type = q
    backend.page_size = page
    if transform is not None:
        backend._bf16q_fp8kv_transform = transform
    return backend


def _runner(q_heads=64, kv_heads=8):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            head_dim=128,
            num_attention_heads=q_heads,
            get_num_kv_heads=lambda tp: max(1, kv_heads // tp),
        )
    )


class TestBqvInit(CustomTestCase):
    def test_off_by_default(self):
        self.assertFalse(envs.SGLANG_OPT_BQV_VERIFY.get())
        self.assertIsNone(_init_backend()._init_bqv(_runner()))

    def test_on_for_the_target_runner(self):
        with envs.SGLANG_OPT_BQV_VERIFY.override(True), _init_env() as fake:
            self.assertEqual(_init_backend()._init_bqv(_runner()), (fake, 1))
            self.assertIsNone(_init_backend(draft=True)._init_bqv(_runner()))

    def test_ignored_where_it_cannot_apply(self):
        cases = {
            "sm90": (dict(), dict(cc=(9, 0)), _runner()),
            "bf16 kv": (dict(kv=BF16), dict(), _runner()),
            "separate_kv": (dict(transform="separate_kv"), dict(), _runner()),
            "page 32": (dict(page=32), dict(), _runner()),
            "4 kv heads": (dict(), dict(), _runner(q_heads=128, kv_heads=32)),
            "4 q heads per kv head": (dict(), dict(), _runner(q_heads=32)),
        }
        for name, (backend_kw, env_kw, runner) in cases.items():
            with (
                self.subTest(name),
                envs.SGLANG_OPT_BQV_VERIFY.override(True),
                _init_env(**env_kw),
            ):
                self.assertIsNone(_init_backend(**backend_kw)._init_bqv(runner))


def _fake_extend_module():
    mod = SimpleNamespace(VA=SimpleNamespace(paged_view=lambda cache, kv_heads: cache))
    mod.unsupported = mock.Mock(return_value=None)
    mod.build_plan = mock.Mock(
        side_effect=lambda prefix, new, page_table, device: SimpleNamespace(
            chunks=sum(-(-int(n) // 16) for n in new)
        )
    )
    mod.xk_extend_attn = mock.Mock()
    return mod


def _extend_backend(mod=None):
    backend = TRTLLMHAAttnBackend.__new__(TRTLLMHAAttnBackend)
    backend.forward_metadata = TRTLLMMHAMetadata()
    backend._xk = mod or _fake_extend_module()
    return backend


def _extend_batch(prefix=(1000, 0), new=(200, 100), mode=ForwardMode.EXTEND):
    return SimpleNamespace(
        forward_mode=mode,
        extend_prefix_lens_cpu=list(prefix),
        extend_seq_lens_cpu=list(new),
        batch_size=len(new),
        seq_lens_cpu=None,
    )


def _extend_args(rows=300, q_dtype=BF16, kv_dtype=FP8):
    q = torch.zeros(rows, 8, 128, dtype=q_dtype)
    k = torch.zeros(40, 1, 64, 128, dtype=kv_dtype)
    v = torch.zeros(40, 1, 64, 128, dtype=kv_dtype)
    page_table = torch.zeros(2, 40, dtype=torch.int32)
    return q, k, v, page_table


class TestXkExtendHook(CustomTestCase):
    def test_serves_with_one_plan_per_forward(self):
        backend = _extend_backend()
        mod = backend._xk
        q, k, v, page_table = _extend_args()
        out = torch.empty(300, 8 * 128, dtype=BF16)
        batch = _extend_batch()
        for _ in range(2):  # two global layers of one forward
            o = backend._run_xk_extend(
                q, k, v, page_table, _layer(), batch, 0.5, 2.0, out
            )
            self.assertEqual(tuple(o.shape), tuple(q.shape))
            self.assertEqual(o.data_ptr(), out.data_ptr())
        mod.build_plan.assert_called_once()
        self.assertEqual(mod.build_plan.call_args.args[:2], ([1000, 0], [200, 100]))
        self.assertEqual(mod.xk_extend_attn.call_count, 2)
        (q2, k4, v4, plan, o2, s1, ks, s2), _ = mod.xk_extend_attn.call_args
        self.assertEqual((tuple(q2.shape), q2.dtype), ((300, 1024), BF16))
        self.assertEqual(plan.chunks, 13 + 7)
        self.assertEqual((s1, ks, s2), (0.5, 1.0, 2.0))
        backend.forward_metadata = TRTLLMMHAMetadata()  # the next forward
        backend._run_xk_extend(q, k, v, page_table, _layer(), batch, 0.5, 2.0, None)
        self.assertEqual(mod.build_plan.call_count, 2)

    def test_declines_other_calls(self):
        q, k, v, page_table = _extend_args()
        mismatch = _extend_batch()
        mismatch.seq_lens_cpu = torch.tensor([1201, 100])
        cases = {
            "< 256 new tokens": dict(batch=_extend_batch(new=(150, 100)), q=q[:250]),
            "target verify": dict(batch=_extend_batch(mode=ForwardMode.TARGET_VERIFY)),
            "draft extend": dict(batch=_extend_batch(mode=ForwardMode.DRAFT_EXTEND_V2)),
            "host lengths disagree": dict(batch=mismatch),
            "fp8 q": dict(q=q.to(FP8)),
            "bf16 kv": dict(k=k.to(BF16)),
            "window layer": dict(layer=_layer(window=127)),
            "tensor scale": dict(s1=torch.tensor(0.5)),
            "q rows": dict(q=q[:299]),
            "page table rows": dict(page_table=page_table[:1]),
        }
        for name, kw in cases.items():
            with self.subTest(name):
                backend = _extend_backend()
                o = backend._run_xk_extend(
                    kw.get("q", q),
                    kw.get("k", k),
                    kw.get("v", v),
                    kw.get("page_table", page_table),
                    kw.get("layer", _layer()),
                    kw.get("batch", _extend_batch()),
                    kw.get("s1", 0.5),
                    2.0,
                    None,
                )
                self.assertIsNone(o)
                backend._xk.xk_extend_attn.assert_not_called()
        backend = _extend_backend()
        backend._xk.unsupported.return_value = "2 KV heads per rank"
        self.assertIsNone(
            backend._run_xk_extend(
                q, k, v, page_table, _layer(), _extend_batch(), 1.0, 1.0, None
            )
        )


class TestXkInit(CustomTestCase):
    def test_off_by_default(self):
        self.assertFalse(envs.SGLANG_OPT_XK_EXTEND.get())
        self.assertIsNone(_init_backend()._init_xk_extend(_runner()))

    def test_on_for_the_target_runner(self):
        with (
            envs.SGLANG_OPT_XK_EXTEND.override(True),
            _init_env(module="extend_attention") as fake,
        ):
            self.assertIs(_init_backend()._init_xk_extend(_runner()), fake)
            fake.compile_extend.assert_called_once_with()
            self.assertIsNone(_init_backend(draft=True)._init_xk_extend(_runner()))

    def test_ignored_where_it_cannot_apply(self):
        cases = {
            "sm90": (dict(), dict(cc=(9, 0)), _runner()),
            "bf16 kv": (dict(kv=BF16), dict(), _runner()),
            "separate_kv": (dict(transform="separate_kv"), dict(), _runner()),
            "2 kv heads": (dict(), dict(), _runner(q_heads=128, kv_heads=16)),
        }
        for name, (backend_kw, env_kw, runner) in cases.items():
            with (
                self.subTest(name),
                envs.SGLANG_OPT_XK_EXTEND.override(True),
                _init_env(module="extend_attention", **env_kw) as fake,
            ):
                self.assertIsNone(_init_backend(**backend_kw)._init_xk_extend(runner))
                fake.compile_extend.assert_not_called()


if __name__ == "__main__":
    unittest.main()
