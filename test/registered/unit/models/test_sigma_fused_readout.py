import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch import nn

from sglang.srt.dllm.algorithm.sigma import SigmaDiffusion
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.models.nemotron_labs_sigma import SigmaLatentOutputProjection
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cuda_ci(est_time=25, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestSigmaReadoutModes(CustomTestCase):
    def test_logits_only_does_not_normalize_or_compute_mean(self):
        torch.manual_seed(42)
        head = SigmaLatentOutputProjection(
            nn.Linear(4, 9, bias=False), torch.randn(9, 16)
        )
        h, z, g = torch.randn(2, 3, 4), torch.randn(2, 3, 16), torch.tensor(0.0)
        expected, mean = head(h, z, g)
        with patch.object(
            torch.Tensor,
            "softmax",
            side_effect=AssertionError("Final readout normalized"),
        ):
            logits, unused = head(h, z, g, output_mode="logits")
        self.assertIsNone(unused)
        torch.testing.assert_close(logits, expected, rtol=0, atol=0)
        unused, actual = head(h, z, g, output_mode="mean")
        self.assertIsNone(unused)
        torch.testing.assert_close(actual, mean, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            head(h, z, g, output_mode="invalid")
        with self.assertRaises(ValueError):
            head(h, z, g, output_mode="logits", fused=True)
        with self.assertRaises(RuntimeError):
            head(h, z, g, output_mode="mean", fused=True)

    def test_sampler_uses_mean_then_final_logits(self):
        for batched, guidance in ((False, 1.0), (False, 3.0), (True, 3.0)):
            model = Mock(
                config=SimpleNamespace(embed_dim=2),
                gamma_bounds=torch.tensor([-2.0, 2.0]),
            )
            model.prepare_latents.side_effect = lambda z, g, p: (z.float(), z.float())
            model.encode.side_effect = lambda x, p, b: x

            def readout(h, z, g, *, output_mode, fused):
                if output_mode == "mean":
                    self.assertTrue(fused)
                    return None, h.tanh()
                self.assertEqual(output_mode, "logits")
                self.assertFalse(fused)
                return h, None

            model.readout.side_effect = readout
            runner = Mock(model=model)
            runner.forward.side_effect = lambda b: SimpleNamespace(
                logits_output=SimpleNamespace(hidden_states=b.input_embeds)
            )
            batch = SimpleNamespace(
                forward_mode=Mock(is_dllm_extend=lambda: True),
                batch_size=1,
                rids=["a"],
                extend_prefix_lens_cpu=[3],
                input_ids=torch.zeros(32, dtype=torch.long),
                positions=torch.arange(32),
            )
            algorithm = SigmaDiffusion(
                DllmConfig(
                    "SigmaDiffusion",
                    dict(
                        steps=2,
                        guidance_scale=guidance,
                        batch_cfg=batched,
                        fused_readout=True,
                    ),
                    32,
                    -1,
                    1,
                )
            )
            _, tokens, *_ = algorithm.run(runner, batch)
            self.assertEqual(len(tokens), 1)
            calls = model.readout.call_args_list
            self.assertEqual(calls[-1].kwargs, dict(output_mode="logits", fused=False))
            self.assertTrue(
                all(
                    c.kwargs == dict(output_mode="mean", fused=True) for c in calls[:-1]
                )
            )
            self.assertEqual(len(calls), 5 if guidance != 1 and not batched else 3)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_triton_mean_tails_prior_and_peaky_scores(self):
        from torch.nn import functional as F

        from sglang.srt.layers.sigma_fused_expectation import fused_sigma_expectation

        torch.manual_seed(7)
        for m, v, d, scale in (
            (3, 267, 129, 0.1),
            (17, 1009, 3072, 0.1),
            (64, 4097, 3072, 0.3),
        ):
            h = torch.randn(m, d, device="cuda", dtype=torch.bfloat16) * scale
            w = torch.randn(v, d, device="cuda", dtype=torch.bfloat16) * scale
            e = F.normalize(torch.randn(v, 16, device="cuda"), dim=-1)
            for prior in (False, True):
                z = torch.randn(m, 16, device="cuda") * 0.2 if prior else None
                # Match the exercise's FP32-accumulating BF16 GEMM reference;
                # restore the application's default immediately afterwards.
                saved_precision = (
                    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
                )
                try:
                    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
                    logits = F.linear(h, w).float()
                finally:
                    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = saved_precision
                if z is not None:
                    logits = logits + z @ e.T
                expected = logits.softmax(-1) @ e
                actual = fused_sigma_expectation(h, w, e, z)
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-4)
                self.assertEqual(actual.dtype, torch.float32)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_readout_integration_and_final_kernel_bypass(self):
        torch.manual_seed(1)
        head = SigmaLatentOutputProjection(
            nn.Linear(128, 257, bias=False, device="cuda", dtype=torch.bfloat16),
            torch.randn(257, 16, device="cuda"),
        )
        h = torch.randn(2, 32, 128, device="cuda", dtype=torch.bfloat16) * 0.1
        z = torch.randn(2, 32, 16, device="cuda", dtype=torch.float64)
        for prior in (False, True):
            head.use_output_prior = prior
            with torch.no_grad():
                logits, ref = head(h, z, torch.tensor(-2.0, device="cuda"))
                unused, mean = head(
                    h,
                    z,
                    torch.tensor(-2.0, device="cuda"),
                    output_mode="mean",
                    fused=True,
                )
                self.assertIsNone(unused)
                torch.testing.assert_close(mean, ref, atol=1e-5, rtol=1e-4)
                with patch(
                    "sglang.srt.layers.sigma_fused_expectation.fused_sigma_expectation",
                    side_effect=AssertionError("Final step called fused kernel"),
                ):
                    final, unused = head(
                        h, z, torch.tensor(-2.0, device="cuda"), output_mode="logits"
                    )
                self.assertIsNone(unused)
                torch.testing.assert_close(final, logits, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
