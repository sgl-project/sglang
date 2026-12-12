"""Default Triton MoE configs for int4 W4A16 on gfx950 (ROCM-33951).

The one-warp defaults apply only to the measured scope (HIP gfx950, a Triton
3.9-family build, int4 group 32 without zero points, the Kimi-K2.5/K2.6 expert
shapes at TP4/TP8, deterministic inference off) and only when neither a user
override nor a tuned config file applies. The real two-GEMM caller must use
them with a shared BLOCK_SIZE_M.
"""

import json
import os
import tempfile
import unittest
from unittest import mock

import torch

from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe_triton_config as cfg
from sglang.srt.layers.moe.moe_runner.triton_utils import (
    override_config,
)
from sglang.srt.runtime_context import get_context, reset_context
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=240, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

INT4 = "int4_w4a16"
GROUP_32 = [0, 32]
# Kimi-K2.6 routed experts, packed int4 shapes [E, N, K // 2] per TP rank.
TP4_W1, TP4_W2 = (384, 1024, 3584), (384, 7168, 256)
TP8_W1, TP8_W2 = (384, 512, 3584), (384, 7168, 128)
TOP_K = 8
MEASURED_TRITON = "3.9.0+git0a6e13e6.rocm10.3.0a20261202"
# A 3.9 version whose tuned-config directory name (triton_3_9_0) the config
# loader can parse when it scans for fallbacks.
PLAIN_39 = "3.9.0"
_REAL_IS_GFX950 = cfg._is_gfx950

SMALL = {
    "BLOCK_SIZE_M": 16,
    "BLOCK_SIZE_N": 32,
    "BLOCK_SIZE_K": 64,
    "GROUP_SIZE_M": 1,
    "num_warps": 1,
    "num_stages": 1,
}
TINY_M_UP = {
    "BLOCK_SIZE_M": 16,
    "BLOCK_SIZE_N": 16,
    "BLOCK_SIZE_K": 128,
    "GROUP_SIZE_M": 1,
    "num_warps": 1,
    "num_stages": 2,
}
LARGE = {
    "BLOCK_SIZE_M": 64,
    "BLOCK_SIZE_N": 128,
    "BLOCK_SIZE_K": 128,
    "GROUP_SIZE_M": 8,
    "num_warps": 1,
    "num_stages": 1,
}
# get_default_config for int4 (previous policy).
OLD_SMALL = {
    "BLOCK_SIZE_M": 16,
    "BLOCK_SIZE_N": 32,
    "BLOCK_SIZE_K": 64,
    "GROUP_SIZE_M": 1,
}
OLD_LARGE = {
    "BLOCK_SIZE_M": 64,
    "BLOCK_SIZE_N": 64,
    "BLOCK_SIZE_K": 32,
    "GROUP_SIZE_M": 8,
}


class _Base(CustomTestCase):
    """A published dummy config, no tuned config files, gfx950 forced on."""

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        ctx = get_context().override_server_args()
        ctx.install()
        self.addCleanup(ctx.restore)
        self.config_dir = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.config_dir, "configs"))
        env = mock.patch.dict(os.environ, {"SGLANG_MOE_CONFIG_DIR": self.config_dir})
        env.start()
        self.addCleanup(env.stop)
        cfg.get_moe_configs.cache_clear()
        self.addCleanup(cfg.get_moe_configs.cache_clear)
        for name, value in (
            ("_is_hip", True),
            ("_is_gfx950", lambda: True),
        ):
            p = mock.patch.object(cfg, name, value)
            p.start()
            self.addCleanup(p.stop)
        p = mock.patch.object(cfg.triton, "__version__", PLAIN_39)
        p.start()
        self.addCleanup(p.stop)

    def lookup(
        self,
        M,
        w1=TP4_W1,
        w2=TP4_W2,
        dtype=INT4,
        block=GROUP_32,
        has_zp=False,
        top_k=TOP_K,
    ):
        return cfg.try_get_optimal_moe_config(
            w1,
            w2,
            top_k,
            dtype,
            M,
            block_shape=block,
            return_down_config=True,
            has_zp=has_zp,
        )

    def write_tuned(self, configs, down):
        name = cfg.get_config_file_name(384, 256, INT4, GROUP_32, False, down_moe=down)
        d = os.path.join(
            self.config_dir,
            "configs",
            f"triton_{cfg.triton.__version__.replace('.', '_')}",
        )
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, name), "w") as f:
            json.dump({str(m): c for m, c in configs.items()}, f)
        cfg.get_moe_configs.cache_clear()


class TestTritonVersionGate(CustomTestCase):
    def test_parse(self):
        parse = cfg._parse_triton_major_minor
        self.assertEqual(parse("3.8.0+gita3c5afb7.rocm10.3.0a20261027"), (3, 8))
        self.assertEqual(parse(MEASURED_TRITON), (3, 9))
        self.assertEqual(parse("3.10.0"), (3, 10))
        self.assertIsNone(parse("unknown"))
        self.assertIsNone(parse(""))

    def test_family_gate(self):
        families = cfg._HIP_INT4_W4A16_TRITON_FAMILIES
        for version, ok in (
            ("3.8.0+gita3c5afb7.rocm10.3.0a20261027", False),
            (MEASURED_TRITON, True),
            ("3.9.1", True),  # family gate: other 3.9 builds pass too
            ("3.10.0", False),
            ("unknown", False),
        ):
            with self.subTest(version=version):
                self.assertEqual(cfg._parse_triton_major_minor(version) in families, ok)


class TestEligibility(_Base):
    args = dict(
        E=384,
        top_k=8,
        w1_nk=(1024, 7168),
        w2_nk=(7168, 512),
        dtype=INT4,
        block_shape=GROUP_32,
        has_zp=False,
    )

    def eligible(self, **changes):
        return cfg._hip_int4_w4a16_defaults_eligible(**{**self.args, **changes})

    def test_measured_scope(self):
        self.assertTrue(self.eligible())
        self.assertTrue(self.eligible(w1_nk=(512, 7168), w2_nk=(7168, 256)))  # TP8
        self.assertTrue(self.eligible(block_shape=(0, 32)))

    def test_outside_scope(self):
        for name, changes in (
            ("int8_w8a16", dict(dtype="int8_w8a16")),
            ("bf16", dict(dtype=None)),
            ("fp8", dict(dtype="fp8_w8a8")),
            ("group 64", dict(block_shape=[0, 64])),
            ("group 128", dict(block_shape=[0, 128])),
            ("no group", dict(block_shape=None)),
            ("block n", dict(block_shape=[128, 32])),
            ("zero points", dict(has_zp=True)),
            ("zero points unknown", dict(has_zp=None)),
            ("E", dict(E=256)),
            ("top_k", dict(top_k=6)),
            ("TP2 shape", dict(w1_nk=(2048, 7168), w2_nk=(7168, 1024))),
            ("mixed TP shapes", dict(w2_nk=(7168, 256))),
        ):
            with self.subTest(name):
                self.assertFalse(self.eligible(**changes))

    def test_backend_and_arch(self):
        with mock.patch.object(cfg, "_is_hip", False):
            self.assertFalse(self.eligible())
        with mock.patch.object(cfg, "_is_gfx950", lambda: False):
            self.assertFalse(self.eligible())

    def test_triton_version(self):
        for version, ok in (
            ("3.8.0+gita3c5afb7.rocm10.3.0a20261027", False),
            ("3.10.0", False),
            ("unknown", False),
            (MEASURED_TRITON, True),
        ):
            with (
                self.subTest(version=version),
                mock.patch.object(cfg.triton, "__version__", version),
            ):
                self.assertEqual(self.eligible(), ok)

    def test_deterministic_inference(self):
        with get_context().override_server_args(enable_deterministic_inference=True):
            self.assertFalse(self.eligible())
            config, (down, _) = self.lookup(32)
        # Deterministic inference keeps its fixed default config.
        self.assertEqual(config, OLD_LARGE)
        self.assertIsNone(down)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires a GPU")
    def test_real_device(self):
        _REAL_IS_GFX950.cache_clear()
        with mock.patch.object(cfg, "_is_gfx950", _REAL_IS_GFX950):
            gcn = torch.cuda.get_device_properties(0).gcnArchName if is_hip() else ""
            with mock.patch.object(cfg, "_is_hip", is_hip()):
                self.assertEqual(self.eligible(), gcn.startswith("gfx950"))


class TestDefaultConfigs(_Base):
    def test_boundaries(self):
        for M, up, down in (
            (1, TINY_M_UP, SMALL),
            (4, TINY_M_UP, SMALL),
            (5, SMALL, SMALL),
            (32, SMALL, SMALL),
            (384, SMALL, SMALL),  # M == E
            (385, LARGE, LARGE),  # M == E + 1
            (16384, LARGE, LARGE),
        ):
            with self.subTest(M=M):
                config, (down_config, max_block_m) = self.lookup(M)
                self.assertEqual(config, up)
                self.assertEqual(down_config, down)
                self.assertEqual(config["BLOCK_SIZE_M"], down_config["BLOCK_SIZE_M"])
                self.assertIsNone(max_block_m)

    def test_tp8(self):
        config, (down, _) = self.lookup(32, w1=TP8_W1, w2=TP8_W2)
        self.assertEqual((config, down), (SMALL, SMALL))

    def test_independent_dicts(self):
        config, (down, _) = self.lookup(32)
        self.assertIsNot(config, down)
        config["BLOCK_SIZE_N"] = 999
        down["num_warps"] = 999
        again, (again_down, _) = self.lookup(32)
        self.assertEqual((again, again_down), (SMALL, SMALL))

    def test_old_policy_outside_scope(self):
        for name, kwargs in (
            ("zero points", dict(has_zp=True)),
            ("zero points unknown", dict(has_zp=None)),
            ("other shape", dict(w1=(256, 1024, 3584), w2=(256, 7168, 256))),
        ):
            with self.subTest(name):
                small, (small_down, _) = self.lookup(32, **kwargs)
                large, (large_down, _) = self.lookup(1024, **kwargs)
                self.assertEqual((small, large), (OLD_SMALL, OLD_LARGE))
                self.assertIsNone(small_down)
                self.assertIsNone(large_down)

    def test_up_only_callers(self):
        config = cfg.try_get_optimal_moe_config(
            TP4_W1, TP4_W2, TOP_K, INT4, 2, block_shape=GROUP_32, has_zp=False
        )
        self.assertEqual(config, TINY_M_UP)


class TestPrecedence(_Base):
    def test_user_override(self):
        override = {
            "BLOCK_SIZE_M": 32,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 1,
        }
        with override_config(override):
            config, (down, _) = self.lookup(32)
        self.assertEqual(config, override)
        self.assertIsNone(down)

    def test_tuned_up_file(self):
        tuned = {
            "BLOCK_SIZE_M": 32,
            "BLOCK_SIZE_N": 64,
            "BLOCK_SIZE_K": 128,
            "GROUP_SIZE_M": 1,
            "num_warps": 2,
        }
        self.write_tuned({16: tuned, 4096: tuned}, down=False)
        config, (down, max_block_m) = self.lookup(32)
        self.assertEqual(config, tuned)
        # Without a down file the tuned up file is reused for the down GEMM.
        self.assertEqual(down, tuned)
        self.assertEqual(max_block_m, 32)

    def test_tuned_down_file_only(self):
        tuned_down = {
            "BLOCK_SIZE_M": 32,
            "BLOCK_SIZE_N": 128,
            "BLOCK_SIZE_K": 64,
            "GROUP_SIZE_M": 1,
            "num_warps": 2,
        }
        self.write_tuned({16: tuned_down}, down=True)
        config, (down, _) = self.lookup(2)
        # The up GEMM keeps the default; the tuned down config wins over the
        # default down config but takes the up config's BLOCK_SIZE_M.
        self.assertEqual(config, TINY_M_UP)
        self.assertEqual(down, {**tuned_down, "BLOCK_SIZE_M": 16})


def _dequant(qweight, scale, group_size=32):
    """Packed int4 [E, N, K // 2] (symmetric, q - 8) -> bf16 [E, N, K]."""
    q = torch.stack([qweight & 0xF, qweight >> 4], dim=-1).flatten(-2)
    s = scale.repeat_interleave(group_size, -1)
    return (q.to(torch.bfloat16) - 8) * s


@unittest.skipUnless(
    is_hip()
    and torch.cuda.is_available()
    and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950"),
    "Requires gfx950",
)
class TestFusedExpertsKimiShapes(CustomTestCase):
    """fused_experts_impl at Kimi-K2.6 TP4 shapes: both GEMMs, real selection."""

    @classmethod
    def setUpClass(cls):
        from sglang.srt.layers.moe.moe_runner.triton_utils import fused_moe

        cls.fused_moe = fused_moe
        g = torch.Generator(device="cuda").manual_seed(0)
        e, hidden, inter = 384, 7168, 512
        cls.w1 = torch.randint(
            0,
            256,
            (e, 2 * inter, hidden // 2),
            device="cuda",
            dtype=torch.uint8,
            generator=g,
        )
        cls.w2 = torch.randint(
            0,
            256,
            (e, hidden, inter // 2),
            device="cuda",
            dtype=torch.uint8,
            generator=g,
        )
        cls.s1 = (
            torch.rand(e, 2 * inter, hidden // 32, device="cuda", generator=g) / 64
            + 1 / 256
        ).to(torch.bfloat16)
        cls.s2 = (
            torch.rand(e, hidden, inter // 32, device="cuda", generator=g) / 64
            + 1 / 256
        ).to(torch.bfloat16)
        cls.gen = g

    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        ctx = get_context().override_server_args()
        ctx.install()
        self.addCleanup(ctx.restore)
        cfg.get_moe_configs.cache_clear()
        self.addCleanup(cfg.get_moe_configs.cache_clear)
        p = mock.patch.object(cfg.triton, "__version__", MEASURED_TRITON)
        p.start()
        self.addCleanup(p.stop)
        tmp = tempfile.mkdtemp()
        os.makedirs(os.path.join(tmp, "configs"))
        env = mock.patch.dict(os.environ, {"SGLANG_MOE_CONFIG_DIR": tmp})
        env.start()
        self.addCleanup(env.stop)

    def run_int4(self, x, topk_weights, topk_ids, w1_zp=None, w2_zp=None):
        launches = []
        real = self.fused_moe.invoke_fused_moe_kernel

        def spy(*args, **kwargs):
            launches.append(dict(args[14] if len(args) > 14 else kwargs["config"]))
            return real(*args, **kwargs)

        with mock.patch.object(self.fused_moe, "invoke_fused_moe_kernel", spy):
            out = self.fused_moe.fused_experts_impl(
                x.clone(),
                self.w1,
                self.w2,
                topk_weights,
                topk_ids,
                use_int4_w4a16=True,
                w1_scale=self.s1,
                w2_scale=self.s2,
                w1_zp=w1_zp,
                w2_zp=w2_zp,
                block_shape=GROUP_32,
                # In place on a copy: the out-of-place output is allocated for
                # the TP group's all-reduce, which this test has none of.
                inplace=True,
            )
        return out, launches

    def test_two_gemms(self):
        w1_bf16, w2_bf16 = _dequant(self.w1, self.s1), _dequant(self.w2, self.s2)
        for M, up, down in (
            (4, TINY_M_UP, SMALL),
            (5, SMALL, SMALL),
            (385, LARGE, LARGE),
        ):
            with self.subTest(M=M):
                x = (
                    torch.randn(
                        M, 7168, device="cuda", dtype=torch.bfloat16, generator=self.gen
                    )
                    / 4
                )
                logits = torch.randn(M, 384, device="cuda", generator=self.gen)
                topk_weights, topk_ids = torch.topk(logits.softmax(-1), TOP_K, dim=-1)
                topk_ids = topk_ids.to(torch.int32)
                out, launches = self.run_int4(x, topk_weights, topk_ids)
                self.assertEqual(launches, [up, down])
                self.assertEqual(
                    launches[0]["BLOCK_SIZE_M"], launches[1]["BLOCK_SIZE_M"]
                )
                ref = self.fused_moe.fused_experts_impl(
                    x.clone(), w1_bf16, w2_bf16, topk_weights, topk_ids, inplace=True
                )
                self.assertTrue(torch.isfinite(out).all())
                err = (out.float() - ref.float()).abs()
                bound = (
                    2**-6 * ref.float().abs() + 2**-6 * ref.float().pow(2).mean().sqrt()
                )
                self.assertTrue(
                    bool((err <= bound).all()), f"max err {err.max().item()}"
                )

    def test_zero_points_keep_old_policy(self):
        # The caller passes has_zp: AWQ-style weights keep get_default_config.
        M = 4
        x = (
            torch.randn(
                M, 7168, device="cuda", dtype=torch.bfloat16, generator=self.gen
            )
            / 4
        )
        topk_ids = torch.stack(
            [
                torch.randperm(384, device="cuda", generator=self.gen)[:TOP_K]
                for _ in range(M)
            ]
        ).to(torch.int32)
        topk_weights = torch.full((M, TOP_K), 1 / TOP_K, device="cuda")
        z1 = torch.full(
            (384, 1024 // 2, 7168 // 32), 0x88, device="cuda", dtype=torch.uint8
        )
        z2 = torch.full(
            (384, 7168 // 2, 512 // 32), 0x88, device="cuda", dtype=torch.uint8
        )
        zp_out, zp_launches = self.run_int4(
            x, topk_weights, topk_ids, w1_zp=z1, w2_zp=z2
        )
        self.assertEqual(zp_launches, [OLD_SMALL, OLD_SMALL])
        # Zero points of 8 are the symmetric case: same values as without them.
        out, launches = self.run_int4(x, topk_weights, topk_ids)
        self.assertEqual(launches, [TINY_M_UP, SMALL])
        err = (zp_out.float() - out.float()).abs()
        bound = 2**-6 * out.float().abs() + 2**-6 * out.float().pow(2).mean().sqrt()
        self.assertTrue(bool((err <= bound).all()), f"max err {err.max().item()}")


if __name__ == "__main__":
    unittest.main()
