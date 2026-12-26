"""CPU unit tests for M_eff-driven block-wise FP8 Triton MoE tile sizing."""

import os
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.layers.moe.moe_runner.triton_utils import (
    fused_moe_triton_config as fmtc,
)
from sglang.srt.layers.moe.moe_runner.triton_utils import (
    override_config_lookup,
)
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config import (
    get_default_config,
    get_moe_configs,
    try_get_optimal_moe_config,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# Qwen3.8-Flash-Next-FP8: E=512, topk=10, N=640, H=2560, block=[128, 128].
QWEN38_MOE = dict(E=512, N=640, K=2560, topk=10)


def _fp8_block_config(M, block_shape=None, **overrides):
    shape = {**QWEN38_MOE, **overrides}
    return get_default_config(
        M=M,
        E=shape["E"],
        N=shape["N"],
        K=shape["K"],
        topk=shape["topk"],
        dtype="fp8_w8a8",
        is_marlin=False,
        block_shape=block_shape if block_shape is not None else [128, 128],
    )


class TestFusedMoeTritonConfig(CustomTestCase):
    def setUp(self):
        get_moe_configs.cache_clear()
        self._ctx = get_context().override_server_args(
            enable_deterministic_inference=False
        )
        self._ctx.install()

    def tearDown(self):
        self._ctx.restore()
        get_moe_configs.cache_clear()

    def _ep(self, ep_size: int, a2a_none: bool = True):
        return (
            patch.object(
                fmtc, "get_parallel", return_value=SimpleNamespace(moe_ep_size=ep_size)
            ),
            patch.object(
                fmtc,
                "get_moe_a2a_backend",
                return_value=SimpleNamespace(is_none=lambda: a2a_none),
            ),
        )

    def test_block_size_m_boundaries(self):
        # M * 10 / 512 rows per expert: <=4 (M<=204)->16, <=16 (M<=819)->32, >16->64.
        cases = [(1, 16, 1), (204, 16, 1), (205, 32, 16), (819, 32, 16), (820, 64, 16)]
        for M, block_m, group_m in cases:
            with self.subTest(M=M):
                cfg = _fp8_block_config(M=M)
                self.assertEqual(cfg["BLOCK_SIZE_M"], block_m)
                self.assertEqual(cfg["GROUP_SIZE_M"], group_m)
                self.assertEqual((cfg["BLOCK_SIZE_N"], cfg["BLOCK_SIZE_K"]), (128, 128))

    def test_small_m_fp8_block_wise_enables_sm90_swap_ab(self):
        # should_enable_swap_ab needs BLOCK_SIZE_M < 64 and BLOCK_SIZE_N >= 64.
        for block_shape in ([128, 128], [64, 128]):
            for M in (1, 16, 64, 128, 256):
                with self.subTest(block_shape=block_shape, M=M):
                    cfg = _fp8_block_config(M=M, block_shape=block_shape)
                    self.assertLess(cfg["BLOCK_SIZE_M"], 64)
                    self.assertGreaterEqual(cfg["BLOCK_SIZE_N"], 64)

    def test_ep_aware_standard_dispatcher_vs_a2a(self):
        # E_local=128 of 512 experts at EP=4, M=64, topk=10.
        std_parallel, std_a2a = self._ep(ep_size=4, a2a_none=True)
        with std_parallel, std_a2a:
            # Non-local slots masked to -1: 640 / 512 = 1.25 rows per expert -> BM=16.
            self.assertEqual(_fp8_block_config(M=64, E=128)["BLOCK_SIZE_M"], 16)
        a2a_parallel, a2a_backend = self._ep(ep_size=4, a2a_none=False)
        with a2a_parallel, a2a_backend:
            # A2A delivers rank-local tokens only: 640 / 128 = 5.0 rows per expert -> BM=32.
            self.assertEqual(_fp8_block_config(M=64, E=128)["BLOCK_SIZE_M"], 32)

    def test_override_config_lookup_uses_meff_default(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            os.makedirs(os.path.join(tmpdir, "configs"), exist_ok=True)
            with (
                patch.dict(os.environ, {"SGLANG_MOE_CONFIG_DIR": tmpdir}),
                patch.object(fmtc, "get_device_name", return_value="NVIDIA H200"),
                override_config_lookup(num_tokens=1024, top_k=10),
            ):
                cfg = try_get_optimal_moe_config(
                    w1_shape=(512, 1280, 2560),
                    w2_shape=(512, 2560, 640),
                    top_k=2,
                    dtype="fp8_w8a8",
                    M=1,
                    block_shape=[128, 128],
                )
                self.assertEqual(cfg["BLOCK_SIZE_M"], 64)

    def test_deterministic_inference_ignores_meff(self):
        with get_context().override_server_args(enable_deterministic_inference=True):
            cfg = _fp8_block_config(M=1)
            self.assertEqual(
                (cfg["BLOCK_SIZE_M"], cfg["BLOCK_SIZE_N"], cfg["BLOCK_SIZE_K"]),
                (64, 64, 32),
            )
