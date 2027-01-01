"""CPU contracts for the GLM-5.3 MXFP4 HIP attention dispatcher."""

import unittest
from unittest import mock

import torch

from sglang.kernels.ops.attention.dsa import mxfp4_glm53_hip as hip
from sglang.kernels.ops.attention.dsa import mxfp4_glm53_validate as validate
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestGLM53MXFP4HipPlan(CustomTestCase):
    def test_plans_are_launchable_and_roles_never_share_a_kernel(self):
        expected = {"decode": hip.KERNEL_DECODE, "prefill": hip.KERNEL_PREFILL}
        for topk in (512, 1024, 2048):
            for role, role_kernel in expected.items():
                for n in range(1, 5000):
                    kernel, splits = hip.select_glm53_mxfp4_hip_plan(n, topk, role)
                    self.assertEqual(kernel, role_kernel, (role, n))
                    self.assertTrue(1 <= splits <= 16, (n, splits))
                    if topk != 2048:
                        # Off the tuned table, splits are powers of two that divide the key blocks.
                        self.assertEqual(topk // 64 % splits, 0, (topk, n, splits))
                    if splits > 1:
                        self.assertLessEqual(n * splits, hip._SPLIT_ROWS, (n, splits))
        with self.assertRaises(ValueError):
            hip.select_glm53_mxfp4_hip_plan(4, 2048, "verify")

    def test_serving_entry_uses_the_planner_for_decode_and_prefill(self):
        for heads in (16, 32):
            for role in ("decode", "prefill"):
                shape = (1000, heads, 512)
                q, q_rope = (
                    torch.zeros(shape, dtype=torch.bfloat16),
                    torch.zeros((1000, heads, 64), dtype=torch.bfloat16),
                )
                fixtures = (
                    q,
                    q_rope,
                    torch.empty((64, 256), dtype=torch.uint8),
                    torch.empty((64, 16), dtype=torch.uint8),
                    torch.empty((64, 64), dtype=torch.bfloat16),
                    torch.zeros((1000, 1024), dtype=torch.int32),
                )
                out = torch.empty(shape, dtype=torch.bfloat16)
                workspace = mock.Mock(
                    partials=torch.empty((4096, 16, 512)),
                    no_sink=torch.empty((0,), dtype=torch.bfloat16),
                )
                launches = []

                class Module:
                    def attention(self, *args):
                        payload, scales, rope, indices = args[2:6]
                        self.assertEqual(payload.shape, (64, 256))
                        self.assertEqual(scales.shape, (64, 16))
                        self.assertEqual(rope.shape, (64, 64))
                        self.assertEqual(indices.shape, (1000, 1024))
                        launched_q, launched_q_rope, launched_indices = args[:3]
                        self.assertEqual(launched_q.shape[0], 1000)
                        self.assertIn(launched_q.shape[1], (16, 32))
                        self.assertEqual(
                            launched_q_rope.shape, (1000, launched_q.shape[1], 64)
                        )
                        self.assertEqual(launched_indices.shape, (1000, 1024))
                        extent = launched_q_rope.data_ptr() - q_rope.data_ptr()
                        self.assertEqual(
                            extent % (q_rope.stride(0) * q_rope.element_size()), 0
                        )
                        self.assertIn(
                            extent // (q_rope.stride(0) * q_rope.element_size()),
                            (0, 16),
                        )
                        launches.append((args[-4], args[-3]))

                def launch(*args, **kwargs):
                    self.assertEqual(
                        set(kwargs),
                        {"plan", "role", "sink", "out", "softmax_scale", "workspace"},
                    )
                    launches.append((kwargs["plan"], kwargs["role"]))

                with (
                    self.subTest(heads=heads, role=role),
                    mock.patch.object(
                        hip, "glm53_hip_workspace", return_value=workspace
                    ),
                    mock.patch.object(hip, "_module", return_value=Module()),
                    mock.patch.object(
                        hip, "glm53_mxfp4_hip_attention", side_effect=launch
                    ),
                ):
                    hip.glm53_mxfp4_sparse_mla(
                        *fixtures, out=out, softmax_scale=0.1, role=role
                    )
                expected = hip.select_glm53_mxfp4_hip_plan(1000, 1024, role)
                self.assertEqual(
                    launches, [(expected, role)] * (2 if heads == 32 else 1)
                )

    def test_workspace_is_shared_per_device(self):
        self.assertIs(
            hip.glm53_hip_workspace("cpu"), hip.glm53_hip_workspace(torch.device("cpu"))
        )


class TestGLM53MXFP4HipInputChecks(CustomTestCase):
    def fixture(self, n=2, slots=64):
        return dict(
            q=torch.zeros((n, 16, 512), dtype=torch.bfloat16),
            q_rope=torch.zeros((n, 16, 64), dtype=torch.bfloat16),
            payload=torch.zeros((slots, 256), dtype=torch.uint8),
            scales=torch.zeros((slots, 16), dtype=torch.uint8),
            rope=torch.zeros((slots, 64), dtype=torch.bfloat16),
            indices=torch.zeros((n, 2048), dtype=torch.int32),
            out=torch.zeros((n, 16, 512), dtype=torch.bfloat16),
            sink=None,
        )

    def attend(self, f, ws, **kw):
        return hip.glm53_mxfp4_hip_attention(
            f["q"],
            f["q_rope"],
            f["payload"],
            f["scales"],
            f["rope"],
            f["indices"],
            out=f["out"],
            softmax_scale=0.1,
            workspace=ws,
            **kw,
        )

    def test_rejects_bad_layouts(self):
        hip._check(*self.fixture().values())
        bad = [
            ("indices", torch.zeros((2, 2048), dtype=torch.int64)),
            ("indices", torch.zeros((2, 100), dtype=torch.int32)),
            ("indices", torch.zeros((2, 0), dtype=torch.int32)),
            ("payload", torch.zeros((64, 288), dtype=torch.uint8)),
            ("rope", torch.zeros((64, 64), dtype=torch.float16)),
            ("q", torch.zeros((2, 32, 512), dtype=torch.bfloat16)),
            (
                "q_rope",
                torch.zeros((2, 16, 128), dtype=torch.bfloat16)[..., ::2],
            ),
            ("out", torch.zeros((2, 16, 512), dtype=torch.float32)),
            ("sink", torch.zeros((16,), dtype=torch.bfloat16)),
            ("sink", torch.zeros((32,), dtype=torch.float32)[::2]),
        ]
        for name, value in bad:
            f = self.fixture()
            f[name] = value
            with self.assertRaises(ValueError, msg=name):
                hip._check(*f.values())

    def test_ds_mla_row_views_feed_the_kernels_without_copies(self):
        kv_cache = torch.zeros((64, 1, 400), dtype=torch.uint8)
        validate.validate_cache(kv_cache, phase="decode")
        payload, scales, rope = validate.split_kv_cache(kv_cache)
        for view in (payload, scales, rope):
            self.assertEqual(view.untyped_storage().data_ptr(), kv_cache.data_ptr())
        self.assertEqual(scales.data_ptr() - kv_cache.data_ptr(), 256)
        self.assertEqual(rope.data_ptr() - kv_cache.data_ptr(), 272)
        f = self.fixture()
        f.update(payload=payload, scales=scales, rope=rope)
        hip._check(*f.values())
        for bad in (
            torch.zeros((64, 1, 576), dtype=torch.uint8),
            torch.zeros((64, 1, 400), dtype=torch.bfloat16),
            torch.zeros((64, 2, 400), dtype=torch.uint8)[:, :1],
            torch.zeros((0, 1, 400), dtype=torch.uint8),
        ):
            with self.assertRaises(ValueError, msg=tuple(bad.shape)):
                validate.validate_cache(bad, phase="decode")

    def test_launcher_checks_plan_and_skips_empty_batch_without_building(self):
        f = self.fixture()
        ws = mock.Mock(
            partials=torch.empty((4096, 16, 512)), device=torch.device("cpu")
        )
        empty = self.fixture(n=0)
        with mock.patch.object(
            hip, "_module", side_effect=AssertionError("must not load")
        ):
            for plan, role in (
                ((hip.KERNEL_PREFILL, 16), "decode"),
                ((hip.KERNEL_DECODE, 16), "prefill"),
            ):
                with self.subTest(role=role), self.assertRaises(ValueError):
                    self.attend(f, ws, plan=plan, role=role)
            with self.assertRaisesRegex(ValueError, "unknown GLM-5.3"):
                self.attend(f, ws, plan=(hip.KERNEL_PREFILL, 1), role="verify")
            with self.assertRaisesRegex(RuntimeError, "gfx950"):
                self.attend(f, ws, plan=(hip.KERNEL_PREFILL, 1), role="prefill")
            self.assertIs(self.attend(empty, ws), empty["out"])


if __name__ == "__main__":
    unittest.main()
