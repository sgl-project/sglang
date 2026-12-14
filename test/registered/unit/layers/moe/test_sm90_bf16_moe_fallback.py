import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.moe.moe_runner.triton_utils import (  # noqa: E402
    fused_moe,
    fused_moe_triton_config as cfg,
)
from sglang.srt.layers.moe.moe_runner.triton_utils import (  # noqa: E402
    override_config,
)
from sglang.srt.runtime_context import get_context  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestSm90Bf16MoeFallback(CustomTestCase):
    def setUp(self):
        super().setUp()
        ctx = get_context().override_server_args(enable_deterministic_inference=False)
        ctx.install()
        self.addCleanup(ctx.restore)
        self.files = self.enterContext(
            patch.object(cfg, "get_moe_configs", return_value=None)
        )
        self.sm90 = self.enterContext(
            patch.object(cfg, "is_sm90_supported", return_value=True)
        )
        self.backend = self.enterContext(patch.object(cfg, "get_moe_a2a_backend"))
        self.backend.return_value.is_none.return_value = True
        self.parallel = SimpleNamespace(moe_ep_size=2, dwdp_size=1)
        self.enterContext(patch.object(cfg, "get_parallel", return_value=self.parallel))

    def resolve(self, *, m=64, activation_dtype=torch.bfloat16, dtype=None, **kwargs):
        return cfg.try_get_optimal_moe_config(
            w1_shape=(64, 1536, 2048),
            w2_shape=(64, 2048, 768),
            top_k=8,
            dtype=dtype,
            M=m,
            activation_dtype=activation_dtype,
            return_down_config=True,
            **kwargs,
        )[0]

    def test_standard_dispatcher_ep2(self):
        for m, expected in ((64, 16), (65, 32), (256, 32), (257, 64)):
            with self.subTest(m=m):
                self.assertEqual(self.resolve(m=m)["BLOCK_SIZE_M"], expected)
        self.assertEqual(self.resolve(m=64)["BLOCK_SIZE_K"], 128)

    def test_unaffected_paths(self):
        for args in (
            dict(activation_dtype=torch.float16),
            dict(activation_dtype=None),
            dict(is_marlin=True),
            dict(dtype="int8_w8a8"),
            dict(block_shape=[128, 128]),
            dict(per_channel_quant=True),
        ):
            with self.subTest(args=args):
                self.assertEqual(self.resolve(**args)["BLOCK_SIZE_N"], 32)
        self.assertEqual(
            self.resolve(dtype="fp8_w8a8", block_shape=[128, 128])["BLOCK_SIZE_M"],
            64,
        )
        self.backend.return_value.is_none.return_value = False
        self.assertEqual(self.resolve()["BLOCK_SIZE_N"], 32)
        self.backend.return_value.is_none.return_value = True
        self.sm90.return_value = False
        self.assertEqual(self.resolve()["BLOCK_SIZE_N"], 32)

    def test_dwdp_uses_full_local_weights(self):
        self.assertEqual(self.resolve(m=256)["BLOCK_SIZE_M"], 32)
        self.parallel.dwdp_size = 2
        config = self.resolve(m=256)
        self.assertEqual(config["BLOCK_SIZE_M"], 64)
        self.assertEqual(config["BLOCK_SIZE_K"], 32)

    def prepare(self, *, dtype):
        value = torch.empty(1, dtype=dtype)
        ids = torch.zeros((65, 8), dtype=torch.int32)
        with (
            patch.object(fused_moe, "_moe_support_tma", return_value=False),
            patch.object(
                fused_moe, "moe_align_block_size", return_value=(None, None, None)
            ) as align,
        ):
            up, down, *_ = fused_moe._prepare_fused_moe_run(
                hidden_states=value.expand(65, 2048),
                w1=value.expand(64, 1536, 2048),
                w2=value.expand(64, 2048, 768),
                topk_ids=ids,
                use_fp8_w8a8=False,
                use_int8_w8a8=False,
                use_int8_w8a16=False,
                use_int4_w4a16=False,
                per_channel_quant=False,
                block_shape=None,
            )
        align.assert_called_once_with(ids, up["BLOCK_SIZE_M"], 64)
        return up, down

    def test_prepare_distinguishes_activation_dtypes(self):
        for dtype, expected in ((torch.bfloat16, 32), (torch.float16, 64)):
            with self.subTest(dtype=dtype):
                up, down = self.prepare(dtype=dtype)
                self.assertEqual(up["BLOCK_SIZE_M"], expected)
                self.assertIsNone(down)

    def test_prepare_respects_down_only_tuning(self):
        tuned = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_K": 256, "num_stages": 2}
        original = tuned.copy()
        self.files.side_effect = [None, {65: tuned}]
        up, down = self.prepare(dtype=torch.bfloat16)
        self.assertEqual(up["BLOCK_SIZE_M"], 64)
        self.assertEqual(down, dict(original, BLOCK_SIZE_M=64))
        self.assertIsNot(down, tuned)
        self.assertEqual(tuned, original)

    def test_deterministic(self):
        ctx = get_context().override_server_args(enable_deterministic_inference=True)
        ctx.install()
        try:
            self.assertEqual(self.resolve()["BLOCK_SIZE_K"], 32)
        finally:
            ctx.restore()

    def test_tuned_and_override_precedence(self):
        tuned = {"BLOCK_SIZE_M": 16, "BLOCK_SIZE_K": 256}
        self.files.side_effect = [{64: tuned}, None, None, {64: tuned}]
        self.assertEqual(self.resolve(), tuned)
        self.assertEqual(self.resolve()["BLOCK_SIZE_K"], 64)
        with override_config(tuned):
            self.assertEqual(self.resolve(), tuned)


if __name__ == "__main__":
    unittest.main()
