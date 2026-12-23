"""Portable numerical tests for the Ascend DeepSeek-V4 BF16 path."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.attention.dsv4_bf16 import (
    bf16_sparse_attention,
    gather_paged,
    write_rows,
)
from sglang.srt.hardware_backend.npu.attention.dsv4_bf16_indexer import bf16_c4_topk
from sglang.srt.hardware_backend.npu.dsv4.bf16_weights import (
    checked_bf16_weights,
    configure_bf16,
    validate_rollout,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (
    NPUDSV4KVLayout as Layout,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestBF16Attention(CustomTestCase):
    def test_ragged_prefill_and_decode(self):
        # Two requests with different prefixes, an empty request, and a
        # padded row. Physical pages are deliberately out of logical order.
        rng = torch.Generator().manual_seed(950)

        def rand(*shape):
            return torch.randn(*shape, generator=rng, dtype=torch.bfloat16)

        lengths = torch.tensor([129, 0, 257], dtype=torch.int32)
        swa = rand(6, 128, 1, 16)
        pages = torch.tensor([[4, 0, -1], [-1, -1, -1], [2, 5, 1]], dtype=torch.int32)
        sidecar = torch.tensor([[1], [-1], [0]], dtype=torch.int32)
        sinks = torch.tensor([0.2, -1.0])
        for n0, n1 in ((129, 257), (4, 7), (1, 1)):
            cu = torch.tensor([0, n0, n0, n0 + n1], dtype=torch.int32)
            q = rand(n0 + n1 + 1, 2, 16)
            for ratio in (0, 4, 128):
                with self.subTest(queries=(n0, n1), ratio=ratio):
                    cmp = table = topk = None
                    if ratio == 4:
                        cmp, table = rand(6, 32, 1, 16), pages
                        topk = bf16_c4_topk(
                            q,
                            rand(6, 32, 1, 16),
                            rand(len(q), 2),
                            cu,
                            lengths,
                            pages,
                            5,
                        )
                    if ratio == 128:
                        cmp, table = rand(2, 16, 1, 16), sidecar
                    got = bf16_sparse_attention(
                        q,
                        swa,
                        pages,
                        cu,
                        lengths,
                        scale=0.25,
                        window=128,
                        sinks=sinks,
                        ratio=ratio,
                        compressed=cmp,
                        compressed_table=table,
                        topk=topk,
                    )
                    expected = torch.zeros_like(q)
                    for b in (0, 2):
                        full = swa[pages[b][pages[b] >= 0].long()].reshape(-1, 16)
                        if ratio:
                            history = cmp[table[b][table[b] >= 0].long()].reshape(
                                -1, 16
                            )
                        for row in range(int(cu[b]), int(cu[b + 1])):
                            end = int(lengths[b] - cu[b + 1]) + row + 1
                            kv = full[max(0, end - 128) : end]
                            if ratio == 4:
                                ids = topk[row][topk[row] >= 0].long()
                                self.assertTrue((ids < end // 4).all())
                                kv = torch.cat((kv, history[ids]))
                            if ratio == 128:
                                kv = torch.cat((kv, history[: end // 128]))
                            scores = (q[row] @ kv.T).float() * 0.25
                            probs = torch.cat((scores, sinks[:, None]), dim=1).softmax(
                                1
                            )
                            expected[row] = probs[:, :-1].bfloat16() @ kv
                    torch.testing.assert_close(got, expected, rtol=0.01, atol=0.005)

    def test_invalid_rows_never_read_nan_or_wrap_around(self):
        cache = torch.full((1, 2, 1, 2), float("nan"), dtype=torch.bfloat16)
        cache[0, 1] = 2
        table = torch.tensor([[0, -1, 9]])
        kv, valid = gather_paged(
            cache, table, torch.tensor([0]), torch.tensor([[-1, 1, 2, 4, 6]])
        )
        self.assertEqual(valid.tolist(), [[False, True, False, False, False]])
        self.assertTrue(kv.isfinite().all())
        self.assertEqual(kv.sum().item(), 4)

    def test_sliding_window_and_sink(self):
        kv = torch.tensor([[[[8.0]], [[3.0]], [[6.0]]]], dtype=torch.bfloat16)
        out = bf16_sparse_attention(
            torch.zeros(1, 1, 1, dtype=torch.bfloat16),
            kv,
            torch.tensor([[0]]),
            torch.tensor([0, 1]),
            torch.tensor([3]),
            scale=1.0,
            window=2,
            sinks=torch.zeros(1),
        )
        # Sum of two values divided by two positions plus the zero-valued sink.
        self.assertEqual(out.item(), 3.0)

    def test_write_preserves_slot_zero_and_ignores_padding(self):
        for dim in (128, 512):
            cache = torch.zeros(2, 2, 1, dim, dtype=torch.bfloat16)
            rows = torch.arange(1, 5, dtype=torch.bfloat16)[:, None].expand(-1, dim)
            write_rows(cache, torch.tensor([-1, 0, 3, -1]), rows)
            write_rows(cache, torch.tensor([2, -1, -1, -1]), rows)
            self.assertEqual(cache.view(-1, dim)[:, 0].tolist(), [2, 0, 1, 3])
            with self.assertRaises(TypeError):
                write_rows(cache, torch.arange(4), rows.to(torch.float8_e4m3fn))
            with self.assertRaises(ValueError):
                write_rows(cache, torch.arange(3), rows)

    def test_reject_packed_cache(self):
        with self.assertRaisesRegex(ValueError, "BF16"):
            bf16_sparse_attention(
                torch.zeros(1, 1, 2, dtype=torch.bfloat16),
                torch.zeros(1, 1, 1, 2, dtype=torch.int8),
                torch.tensor([[0]]),
                torch.tensor([0, 1]),
                torch.tensor([1]),
                scale=1.0,
                window=1,
                sinks=None,
            )


class TestBF16Weights(CustomTestCase):
    def test_v4_layout_opt_in(self):
        plain = SimpleNamespace(model_type="deepseek_v4")
        self.assertIs(Layout.for_v4(True, plain), Layout.V4_FP8)
        self.assertIs(Layout.for_v4(False, plain), Layout.V4_BF16)
        hf = SimpleNamespace(model_type="deepseek_v4")
        configure_bf16(
            SimpleNamespace(hf_config=hf, dtype=torch.bfloat16, quantization=None)
        )
        with envs.SGLANG_ENABLE_DSV4_NPU_BF16.override(False):
            with self.assertRaisesRegex(ValueError, "Ascend 950"):
                Layout.for_v4(False, hf)
            layout = Layout.for_v4(True, hf)
            self.assertEqual(layout.kv_info(448, 64), (512, torch.bfloat16))
            self.assertEqual(
                layout.indexer_kv_info(128), (128, 0, torch.bfloat16, torch.float32)
            )
            self.assertEqual(
                Layout.for_v4(True, plain).indexer_kv_info(128),
                (128, 1, torch.float8_e4m3fn, torch.float32),
            )

    def test_rollout_options(self):
        from sglang.srt.arg_groups.model_override_base import resolving_view
        from sglang.srt.server_args import ServerArgs

        options = dict(
            kv_cache_dtype="auto",
            moe_a2a_backend="none",
            enable_deepseek_v4_fp4_indexer=False,
            speculative_algorithm=None,
            disaggregation_mode="null",
            enable_hierarchical_cache=False,
            enable_dsa_cache_layer_split=False,
            enable_prefill_cp=False,
            attn_cp_size=1,
            dcp_size=1,
        )

        def validate(**overrides):
            args = ServerArgs(model_path="dummy", **{**options, **overrides})
            validate_rollout(resolving_view(args))

        with (
            envs.SGLANG_ENABLE_DSV4_NPU_BF16.override(False),
            envs.SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT.override(False),
            envs.SGLANG_OPT_USE_FUSED_HASH_TOPK.override(True),
            envs.SGLANG_DSV4_FP4_EXPERTS.override(False),
            envs.SGLANG_DSV4_FP4_DEQUANT.override(False),
            envs.SGLANG_OPT_USE_ONLINE_COMPRESS.override(False),
            envs.SGLANG_DSV4_COMPRESS_STATE_DTYPE.override("float32"),
        ):
            with envs.SGLANG_ENABLE_DSV4_NPU_BF16.override(True):
                with self.assertRaisesRegex(
                    ValueError, "SGLANG_OPT_USE_FUSED_HASH_TOPK"
                ):
                    validate()
                self.assertFalse(envs.SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT.get())
                self.assertTrue(envs.SGLANG_OPT_USE_FUSED_HASH_TOPK.get())
                with (
                    envs.SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT.override(True),
                    envs.SGLANG_OPT_USE_FUSED_HASH_TOPK.override(False),
                    envs.SGLANG_OPT_FUSE_WQA_WKV.override(False),
                    envs.SGLANG_OPT_FP8_WO_A_GEMM.override(False),
                    envs.SGLANG_OPT_BF16_FP32_GEMM_ALGO.override("torch"),
                    envs.SGLANG_OPT_USE_TILELANG_MHC_PRE.override(False),
                    envs.SGLANG_OPT_USE_TILELANG_MHC_POST.override(False),
                    envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(False),
                ):
                    validate()
                    for name, value in (
                        ("kv_cache_dtype", "fp8_e4m3"),
                        ("enable_deepseek_v4_fp4_indexer", True),
                        ("enable_dsa_cache_layer_split", True),
                        ("dcp_size", 2),
                    ):
                        with self.subTest(name=name), self.assertRaises(ValueError):
                            validate(**{name: value})
                    validate()
            self.assertFalse(envs.SGLANG_ENABLE_DSV4_NPU_BF16.get())
            self.assertFalse(envs.SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT.get())
            self.assertTrue(envs.SGLANG_OPT_USE_FUSED_HASH_TOPK.get())

    def test_refit_weight_stream(self):
        name = "layers.2.attn.wo_a.weight"

        def stream():
            yield name, torch.ones(2, 2, dtype=torch.bfloat16)
            self.fail("BF16 projection must not wait for a scale")

        self.assertEqual(next(checked_bf16_weights(stream(), is_nextn=False))[0], name)

    def test_config(self):
        hf = SimpleNamespace(model_type="deepseek_v4")
        model = SimpleNamespace(hf_config=hf, dtype=torch.bfloat16, quantization=None)
        configure_bf16(model)
        self.assertTrue(hf.router_fp32)
        self.assertFalse(model.is_fp4_experts)
        for target, field, value in (
            (hf, "model_type", "deepseek_v41"),
            (hf, "expert_dtype", "fp4"),
            (hf, "quantization_config", {"quant_method": "fp8"}),
            (model, "quantization", "modelslim"),
            (model, "dtype", torch.float16),
        ):
            with self.subTest(field=field):
                old = getattr(target, field, None)
                setattr(target, field, value)
                with self.assertRaises(ValueError):
                    configure_bf16(model)
                setattr(target, field, old)

    def test_checked_stream(self):
        tensors = [
            ("layers.0.attn.wo_a.weight", torch.ones(2, 2, dtype=torch.bfloat16)),
            ("layers.0.hc_attn_scale", torch.ones(3)),
            ("layers.0.ffn.gate.tid2eid", torch.zeros(4, 2, dtype=torch.int32)),
        ]
        self.assertEqual(list(checked_bf16_weights(tensors, is_nextn=False)), tensors)
        for name, dtype in (
            ("layers.0.ffn.experts.1.w2.weight", torch.uint8),
            ("layers.0.attn.wo_a.scale", torch.float32),
            ("layers.0.attn.wq_a.weight", torch.float8_e4m3fn),
            ("layers.0.ffn.gate.tid2eid", torch.bfloat16),
            ("layers.0.ffn.experts.1.w1.input_scale", torch.float32),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                list(
                    checked_bf16_weights(
                        [(name, torch.empty(2, 2, dtype=dtype))], is_nextn=False
                    )
                )


if __name__ == "__main__":
    unittest.main()
