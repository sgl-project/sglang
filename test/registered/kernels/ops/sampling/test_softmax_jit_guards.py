from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.sampling import softmax as dispatch_softmax
from sglang.kernels.ops.sampling import softmax_jit
from sglang.test.test_utils import CustomTestCase


def _fake_arch(
    *, major: int, minor: int = 0, supports_cluster: bool = True, num_sms: int = 132
):
    max_vec_bytes = 32 if major >= 10 else 16
    cuda = SimpleNamespace(
        major=major,
        minor=minor,
        capability=(major, minor),
        supports_cluster=supports_cluster,
        max_vec_bytes=max_vec_bytes,
    )
    return SimpleNamespace(
        cuda=cuda,
        max_vec_bytes=max_vec_bytes,
        num_sms=num_sms,
    )


class TestSoftmaxJitGuards(CustomTestCase):
    def test_vec_size_matches_cuda_toolkit_version(self):
        with (
            patch.object(
                softmax_jit, "current_arch", return_value=_fake_arch(major=10)
            ),
            patch.object(softmax_jit, "_jit_cuda_version", return_value=(12, 8)),
        ):
            self.assertEqual(softmax_jit._vec_size(), 4)

        with (
            patch.object(
                softmax_jit, "current_arch", return_value=_fake_arch(major=10)
            ),
            patch.object(softmax_jit, "_jit_cuda_version", return_value=(12, 9)),
        ):
            self.assertEqual(softmax_jit._vec_size(), 8)

        with (
            patch.object(
                softmax_jit, "current_arch", return_value=_fake_arch(major=10)
            ),
            patch.object(softmax_jit, "_jit_cuda_version", return_value=(13, 2)),
        ):
            self.assertEqual(softmax_jit._vec_size(), 8)

        with (
            patch.object(softmax_jit, "current_arch", return_value=_fake_arch(major=9)),
            patch.object(softmax_jit, "_jit_cuda_version", return_value=(13, 2)),
        ):
            self.assertEqual(softmax_jit._vec_size(), 4)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
    def test_cluster_capacity_guards_vocab_size(self):
        qwen4_logits = torch.empty((1, 248320), dtype=torch.float32, device="cuda")
        fit_4sm_logits = torch.empty((1, 180224), dtype=torch.float32, device="cuda")

        # 4-SM MIG partition: max cluster = 4 -> max softmax vocab = 4 * 512 * 88 = 180224.
        with (
            patch.object(
                softmax_jit, "current_arch", return_value=_fake_arch(major=10)
            ),
            patch.object(softmax_jit, "_jit_cuda_version", return_value=(13, 2)),
            patch.object(
                softmax_jit,
                "_cluster_capacity",
                side_effect=lambda c, b: (4 // c) if c <= 4 else 0,
            ),
        ):
            self.assertFalse(softmax_jit.can_softmax(qwen4_logits))
            self.assertTrue(softmax_jit.can_softmax(fit_4sm_logits))
            self.assertFalse(softmax_jit.can_softmax_sample(248320))
            self.assertTrue(softmax_jit.can_softmax_sample(90112))
            self.assertFalse(softmax_jit.can_softmax_sample(90120))

        # 8-SM GPC: max cluster = 8 -> softmax fits 248320 (cap 360448),
        # while softmax_sample (256 threads) caps at 8 * 256 * 88 = 180224 < 248320.
        with (
            patch.object(
                softmax_jit, "current_arch", return_value=_fake_arch(major=10)
            ),
            patch.object(softmax_jit, "_jit_cuda_version", return_value=(13, 2)),
            patch.object(
                softmax_jit,
                "_cluster_capacity",
                side_effect=lambda c, b: (132 // c) if c <= 8 else 0,
            ),
        ):
            self.assertTrue(softmax_jit.can_softmax(qwen4_logits))
            self.assertFalse(softmax_jit.can_softmax_sample(248320))
            self.assertTrue(softmax_jit.can_softmax_sample(180224))

        # Pre-Hopper GPU without clusters: max cluster = 1 -> cap 45056.
        fit_1cta = torch.empty((1, 45056), dtype=torch.float32, device="cuda")
        over_1cta = torch.empty((1, 45060), dtype=torch.float32, device="cuda")
        with (
            patch.object(
                softmax_jit,
                "current_arch",
                return_value=_fake_arch(major=8, supports_cluster=False),
            ),
            patch.object(
                softmax_jit,
                "_cluster_capacity",
                side_effect=lambda c, b: 108 if c == 1 else 0,
            ),
        ):
            self.assertTrue(softmax_jit.can_softmax(fit_1cta))
            self.assertFalse(softmax_jit.can_softmax(over_1cta))
            self.assertFalse(softmax_jit.can_softmax(qwen4_logits))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
    def test_num_rows_grid_limit_fallback(self):
        at_limit = torch.empty((65535, 128), dtype=torch.bfloat16, device="cuda")
        self.assertTrue(softmax_jit.can_softmax(at_limit))

        over_limit = torch.randn((65536, 128), dtype=torch.bfloat16, device="cuda")
        self.assertFalse(softmax_jit.can_softmax(over_limit))

        with patch("sglang.kernels.ops.sampling._use_jit_softmax", return_value=True):
            actual = dispatch_softmax(over_limit)
        expected = torch.softmax(over_limit, dim=-1)
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-3)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
    def test_qwen4_vocab_248320_cuda_parity(self):
        gen = torch.Generator(device="cuda").manual_seed(42)
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                logits = torch.randn(
                    (2, 248320), dtype=dtype, device="cuda", generator=gen
                )
                temps = torch.tensor([[0.7], [1.3]], dtype=torch.float32, device="cuda")
                with patch(
                    "sglang.kernels.ops.sampling._use_jit_softmax", return_value=True
                ):
                    actual = dispatch_softmax(logits, temperatures=temps)
                expected = torch.softmax(logits.float() / temps, dim=-1)
                rtol, atol = (2e-5, 1e-7) if dtype == torch.float32 else (2e-3, 1e-5)
                torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)

        # In-place fp32 path (mirrors sampler.py: sampler_softmax(logits, temps, out=logits)).
        logits_ip = torch.randn(
            (2, 248320), dtype=torch.float32, device="cuda", generator=gen
        )
        temps = torch.tensor([[0.8], [1.1]], dtype=torch.float32, device="cuda")
        expected_ip = torch.softmax(logits_ip / temps, dim=-1)
        with patch("sglang.kernels.ops.sampling._use_jit_softmax", return_value=True):
            ret = dispatch_softmax(logits_ip, temperatures=temps, out=logits_ip)
        self.assertEqual(ret.data_ptr(), logits_ip.data_ptr())
        torch.testing.assert_close(ret, expected_ip, rtol=2e-5, atol=1e-7)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
    def test_incompatible_temperatures_and_rows_per_request_fallback(self):
        gen = torch.Generator(device="cuda").manual_seed(7)
        logits = torch.randn(
            (4, 1024), dtype=torch.float32, device="cuda", generator=gen
        )

        # Valid rows_per_request=2 path stays eligible and matches PyTorch.
        valid_temps = torch.tensor([[0.6], [1.2]], dtype=torch.float32, device="cuda")
        self.assertTrue(
            softmax_jit.can_softmax(
                logits, temperatures=valid_temps, rows_per_request=2
            )
        )
        with patch("sglang.kernels.ops.sampling._use_jit_softmax", return_value=True):
            actual_rpr = dispatch_softmax(
                logits, temperatures=valid_temps, rows_per_request=2
            )
        expected_rpr = torch.softmax(
            logits / valid_temps.repeat_interleave(2, dim=0), dim=-1
        )
        torch.testing.assert_close(actual_rpr, expected_rpr, rtol=2e-5, atol=1e-7)

        # Invalid rows_per_request rejected by guard.
        self.assertFalse(softmax_jit.can_softmax(logits, rows_per_request=0))
        self.assertFalse(softmax_jit.can_softmax(logits, rows_per_request=-1))

        # Incompatible temperature dtypes / layouts / shapes fall back cleanly.
        cases = [
            ("bf16", torch.full((4, 1), 0.75, dtype=torch.bfloat16, device="cuda")),
            ("broadcast", torch.tensor([[0.75]], dtype=torch.float32, device="cuda")),
            (
                "non_contiguous",
                torch.full((4, 2), 0.75, dtype=torch.float32, device="cuda")[:, 0:1],
            ),
        ]
        for name, temps in cases:
            with self.subTest(case=name):
                self.assertFalse(softmax_jit.can_softmax(logits, temperatures=temps))
                with patch(
                    "sglang.kernels.ops.sampling._use_jit_softmax", return_value=True
                ):
                    actual = dispatch_softmax(logits, temperatures=temps)
                expected = torch.softmax(logits / temps, dim=-1)
                torch.testing.assert_close(actual, expected, rtol=1e-3, atol=1e-5)

        cpu_temps = torch.full((4, 1), 0.75, dtype=torch.float32, device="cpu")
        self.assertFalse(softmax_jit.can_softmax(logits, temperatures=cpu_temps))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is required for this test.")
    def test_out_device_mismatch_rejected(self):
        logits = torch.randn((2, 1024), dtype=torch.float32, device="cuda")
        cpu_out = torch.empty((2, 1024), dtype=torch.float32, device="cpu")
        self.assertFalse(softmax_jit.can_softmax(logits, out=cpu_out))
        if torch.cuda.device_count() >= 2:
            other_out = torch.empty((2, 1024), dtype=torch.float32, device="cuda:1")
            self.assertFalse(softmax_jit.can_softmax(logits, out=other_out))

    def test_build_dispatch_filters_zero_occupancy_candidates(self):
        fake_cands = [
            softmax_jit._Config(cluster_size=1, vecs_per_thread=4, threads=512),
            softmax_jit._Config(cluster_size=2, vecs_per_thread=2, threads=512),
        ]
        zero_mod = SimpleNamespace(occupancy=lambda: 0)
        valid_mod = SimpleNamespace(occupancy=lambda: 2)

        def fake_build(threads, vecs_per_thread, max_cluster, *_):
            return zero_mod if max_cluster == 1 else valid_mod

        with (
            patch.object(softmax_jit, "_candidates", return_value=fake_cands),
            patch.object(
                softmax_jit,
                "_cluster_capacity",
                side_effect=lambda c, b: (132 * b) // c if b > 0 else 0,
            ),
            patch.object(
                softmax_jit,
                "parallel_compile",
                side_effect=lambda fns: [fn() for fn in fns],
            ),
        ):
            dispatch = softmax_jit._build_dispatch(
                8192,
                4,
                softmax_jit._THREADS_OPTIONS,
                softmax_jit._module_key,
                fake_build,
                torch.float32,
            )
        cluster_size, mod = dispatch(1)
        self.assertEqual(cluster_size, 2)
        self.assertIs(mod, valid_mod)


if __name__ == "__main__":
    unittest.main()
