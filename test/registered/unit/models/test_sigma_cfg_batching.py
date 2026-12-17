"""Batched CFG must preserve both branch mathematics and attention isolation."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from torch import nn
from torch.nn import functional as F

from sglang.srt.dllm.algorithm.sigma import SigmaDiffusion
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.models.nemotron_labs_sigma import SigmaAttention
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class FakePagedAttention(nn.Module):
    def __init__(self, prefix_k, prefix_v):
        super().__init__()
        self.prefix_k, self.prefix_v = prefix_k, prefix_v

    def forward(self, q, k, v, batch):
        b, n, d = batch.batch_size, batch.length, 4
        h = q.shape[-1] // d
        q = q.reshape(b, n, h, d).transpose(1, 2)
        k, v = [
            t.reshape(b, n, self.prefix_k.shape[1], d).transpose(1, 2) for t in (k, v)
        ]
        self.last_rows = b * n
        k = torch.cat((self.prefix_k, k), dim=2)
        v = torch.cat((self.prefix_v, v), dim=2)
        return (
            F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
            .transpose(1, 2)
            .reshape(b * n, h * d)
        )


class TestSigmaCFGBatching(unittest.TestCase):
    def test_attention_parity_and_prefix_isolation(self):
        torch.manual_seed(1)
        b, n, d, h = 2, 3, 4, 2
        a = SigmaAttention.__new__(SigmaAttention)
        nn.Module.__init__(a)
        a.native_fusions = False
        a.dim, a.heads, a.kv_heads = d, h, h
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            setattr(a, name, nn.Linear(h * d, h * d, bias=False))
        a.block = FakePagedAttention(torch.randn(b, h, 5, d), torch.randn(b, h, 5, d))
        batch = SimpleNamespace(
            batch_size=b, length=n, forward_mode=Mock(is_dllm_extend=lambda: True)
        )
        cond, uncond = torch.randn(b, n, h * d), torch.randn(b, n, h * d)
        cos, sin = torch.ones(b * n, 1, d), torch.zeros(b * n, 1, d)
        expected_c = a(cond.flatten(0, 1), cos, sin, batch)
        expected_u = a(uncond, cos.reshape(b, n, 1, d), sin.reshape(b, n, 1, d), None)
        packed = torch.cat((cond, uncond)).flatten(0, 1)
        actual = a(packed, torch.cat((cos, cos)), torch.cat((sin, sin)), batch, b)
        torch.testing.assert_close(actual[: b * n], expected_c)
        torch.testing.assert_close(actual[b * n :].reshape_as(expected_u), expected_u)
        self.assertEqual(a.block.last_rows, b * n)
        a.block.prefix_v += 20
        changed = a(packed, torch.cat((cos, cos)), torch.cat((sin, sin)), batch, b)
        torch.testing.assert_close(changed[b * n :], actual[b * n :])
        self.assertFalse(torch.allclose(changed[: b * n], actual[: b * n]))
        packed[n] += 10  # change request 2's conditional block only
        other = a(packed, torch.cat((cos, cos)), torch.cat((sin, sin)), batch, b)
        torch.testing.assert_close(other[:n], changed[:n])
        torch.testing.assert_close(other[b * n :], changed[b * n :])

    def test_grouped_query_attention_parity(self):
        torch.manual_seed(7)
        b, n, d = 2, 3, 4
        a = SigmaAttention.__new__(SigmaAttention)
        nn.Module.__init__(a)
        a.native_fusions = False
        a.dim, a.heads, a.kv_heads = d, 4, 2
        a.q_proj, a.o_proj = (
            nn.Linear(16, 16, bias=False),
            nn.Linear(16, 16, bias=False),
        )
        a.k_proj, a.v_proj = nn.Linear(16, 8, bias=False), nn.Linear(16, 8, bias=False)
        a.block = FakePagedAttention(torch.randn(b, 2, 5, d), torch.randn(b, 2, 5, d))
        batch = SimpleNamespace(
            batch_size=b, length=n, forward_mode=Mock(is_dllm_extend=lambda: True)
        )
        cond, uncond = torch.randn(b, n, 16), torch.randn(b, n, 16)
        cos, sin = torch.ones(b * n, 1, d), torch.zeros(b * n, 1, d)
        ref_c = a(cond.flatten(0, 1), cos, sin, batch)
        ref_u = a(uncond, cos.reshape(b, n, 1, d), sin.reshape(b, n, 1, d), None)
        actual = a(
            torch.cat((cond, uncond)).flatten(0, 1),
            torch.cat((cos, cos)),
            torch.cat((sin, sin)),
            batch,
            b,
        )
        torch.testing.assert_close(actual, torch.cat((ref_c, ref_u.flatten(0, 1))))

    def test_sampler_parity_both_samplers_and_no_cfg(self):
        for sampler in ("ddim", "ddpm"):
            for guidance in (1.0, 3.0):
                traces = []
                for batched in (False, True):
                    model = Mock(
                        config=SimpleNamespace(embed_dim=2),
                        gamma_bounds=torch.tensor([-2.0, 2.0]),
                    )

                    trace = []

                    def prepare(z, g, p, trace=trace):
                        trace.append(z.clone())
                        x = z.float()
                        return (x if p is None else x + p), x

                    model.prepare_latents.side_effect = prepare
                    model.encode.side_effect = lambda x, p, b: x
                    model.readout.side_effect = lambda h, z, g: (h, h.tanh())
                    runner = Mock(model=model)
                    runner.forward.side_effect = lambda b: SimpleNamespace(
                        logits_output=SimpleNamespace(hidden_states=b.input_embeds)
                    )
                    batch = SimpleNamespace(
                        forward_mode=Mock(is_dllm_extend=lambda: True),
                        batch_size=2,
                        rids=["a", "b"],
                        extend_prefix_lens_cpu=[3, 7],
                        input_ids=torch.zeros(64, dtype=torch.long),
                        positions=torch.arange(32).repeat(2),
                    )
                    alg = SigmaDiffusion(
                        DllmConfig(
                            "SigmaDiffusion",
                            {
                                "steps": 2,
                                "sampler": sampler,
                                "guidance_scale": guidance,
                                "batch_cfg": batched,
                            },
                            32,
                            -1,
                            2,
                        )
                    )
                    traces.append(trace)
                    alg.run(runner, batch)
                    self.assertEqual(batch.sigma_cfg_batch_size, 0)
                    self.assertEqual(
                        model.encode.call_count, 0 if batched or guidance == 1 else 2
                    )
                torch.testing.assert_close(
                    torch.stack(traces[0]), torch.stack(traces[1]), rtol=0, atol=0
                )

    def test_runner_batch_copy_preserves_cfg_metadata(self):
        from dataclasses import replace

        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_mode import ForwardMode

        t = torch.zeros(1, dtype=torch.long)
        batch = ForwardBatch(
            ForwardMode.EXTEND, 1, t, t, t, t, 1, sigma_cfg_batch_size=1
        )
        self.assertEqual(replace(batch).sigma_cfg_batch_size, 1)

    def test_bad_config(self):
        with self.assertRaises(ValueError):
            SigmaDiffusion(
                DllmConfig("SigmaDiffusion", {"batch_cfg": "yes"}, 32, -1, 1)
            )


if __name__ == "__main__":
    unittest.main()
