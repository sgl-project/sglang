"""Exact native T1 distribution/sampling and request-row staging contracts."""

import itertools
import json
import unittest

import torch

from sglang.kernels.ops.speculative.dmtp import dmtp_sample_scatter
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-large")


class TestDMTPFusions(CustomTestCase):
    def test_t1_exact(self):
        torch.manual_seed(123)
        for bs, temperature in itertools.product(
            (1, 4, 8, 32), (0.6, 0.8, 1.0e-5, 1.0e5)
        ):
            k, h = 16, 2048
            logits = torch.randn(bs, k, device="cuda", dtype=torch.float32)
            # Ties must select the lowest candidate slot.
            logits[0, :3] = 10
            ids = torch.randperm(bs * k, device="cuda").view(bs, k).long()
            temps = torch.full((bs,), temperature, device="cuda")
            residual = torch.randn(bs, h, device="cuda", dtype=torch.bfloat16)
            rows = torch.randperm(bs + 3, device="cuda")[:bs]
            for mode in ("greedy", "rs", "mixed"):
                greedy = torch.full(
                    (bs,), mode == "greedy", device="cuda", dtype=torch.bool
                )
                if mode == "mixed":
                    greedy[::2] = True
                argmax = logits.argmax(-1, keepdim=True)
                q = torch.where(
                    greedy[:, None],
                    (torch.arange(k, device="cuda") == argmax).float(),
                    torch.softmax(logits / temps[:, None], -1),
                )
                cdf = q.cumsum(-1)
                for edge in (False, True):
                    uniforms = (
                        cdf[:, k // 2].clone()
                        if edge
                        else torch.rand(bs, device="cuda")
                    )
                    sample = (
                        (cdf < uniforms[:, None])
                        .sum(-1, keepdim=True)
                        .clamp_max_(k - 1)
                    )
                    choice = torch.where(greedy[:, None], argmax, sample)
                    tokens_out = torch.full(
                        (bs + 3,), -1, device="cuda", dtype=torch.int64
                    )
                    candidates_out = torch.full(
                        (bs + 3, k), -1, device="cuda", dtype=torch.int64
                    )
                    q_out = torch.full((bs + 3, k), -1.0, device="cuda")
                    residual_out = torch.full(
                        (bs + 3, h), -1.0, device="cuda", dtype=torch.bfloat16
                    )
                    dmtp_sample_scatter(
                        logits,
                        ids,
                        temps,
                        greedy,
                        uniforms,
                        rows,
                        residual,
                        tokens_out,
                        candidates_out,
                        q_out,
                        residual_out,
                    )
                    diff = (q_out[rows] - q).abs()
                    evidence = {
                        "bs": bs,
                        "temperature": temperature,
                        "mode": mode,
                        "edge": edge,
                        "max_abs_diff": diff.max().item(),
                        "mismatches": (diff != 0).sum().item(),
                    }
                    print(json.dumps(evidence))
                    self.assertTrue(torch.equal(q_out[rows], q), evidence)
                    self.assertTrue(
                        torch.equal(tokens_out[rows], ids.gather(1, choice)[:, 0]),
                        evidence,
                    )
                    self.assertTrue(torch.equal(candidates_out[rows], ids))
                    self.assertTrue(torch.equal(residual_out[rows], residual))

    def test_all_cdf_boundaries(self):
        """Random uniforms hide a different scan tree; test each exact boundary."""
        torch.manual_seed(481)
        for bs, scale in itertools.product((1, 4, 8, 32), (0.01, 1.0, 10.0, 100.0)):
            for repeat in range(10):
                k, h = 16, 32
                logits = torch.randn(bs, k, device="cuda") * scale
                ids = torch.arange(bs * k, device="cuda").view(bs, k)
                temps = torch.full((bs,), 0.6 if repeat % 2 else 0.8, device="cuda")
                greedy = torch.zeros(bs, device="cuda", dtype=torch.bool)
                residual = torch.randn(bs, h, device="cuda", dtype=torch.bfloat16)
                rows = torch.randperm(bs + 1, device="cuda")[:bs]
                tokens_out = torch.zeros(bs + 1, device="cuda", dtype=torch.int64)
                candidates_out = torch.zeros(
                    bs + 1, k, device="cuda", dtype=torch.int64
                )
                q_out = torch.zeros(bs + 1, k, device="cuda")
                residual_out = torch.zeros(
                    bs + 1, h, device="cuda", dtype=torch.bfloat16
                )
                q = (logits / temps[:, None]).softmax(-1)
                cdf = q.cumsum(-1)
                for slot in range(k):
                    uniforms = cdf[:, slot].contiguous()
                    dmtp_sample_scatter(
                        logits,
                        ids,
                        temps,
                        greedy,
                        uniforms,
                        rows,
                        residual,
                        tokens_out,
                        candidates_out,
                        q_out,
                        residual_out,
                    )
                    err = (q_out[rows] - q).abs()
                    self.assertTrue(
                        torch.equal(q_out[rows], q),
                        (
                            bs,
                            scale,
                            repeat,
                            slot,
                            err.max().item(),
                            (err != 0).sum().item(),
                        ),
                    )
                    expected = (
                        (cdf < uniforms[:, None])
                        .sum(-1, keepdim=True)
                        .clamp_max_(k - 1)
                    )
                    self.assertTrue(
                        torch.equal(tokens_out[rows], ids.gather(1, expected)[:, 0]),
                        (bs, scale, repeat, slot),
                    )


if __name__ == "__main__":
    unittest.main()
