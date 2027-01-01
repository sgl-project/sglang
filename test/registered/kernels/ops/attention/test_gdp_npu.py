"""Ascend GDP against an FP32 CPU recurrence, including ACLGraph replay."""

import unittest
from itertools import accumulate
from types import SimpleNamespace

import torch

from sglang.srt.hardware_backend.npu.attention.gdp_triton import (
    gdp_decode_npu,
    gdp_prefill_npu,
    gdp_verify_npu,
)
from sglang.srt.hardware_backend.npu.utils import init_npu_backend
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=60, suite="extra-b-test-1-npu-a3")

H = 2


def _rel(x, ref):
    return ((x.float() - ref).norm() / (ref.norm() + 1e-12)).item()


def _reference(q, k, v, alpha, beta, state):
    def norm(x):
        return x * torch.rsqrt(x.square().sum(-1, keepdim=True) + 1e-6)

    q, k = norm(q) * q.shape[-1] ** -0.5, norm(k)
    states = []
    for t in range(len(q)):
        state = state * alpha[t, :, None, None]
        for j in range(k.shape[1]):
            key = k[t, j, :, None, :]
            delta = v[t, j] - (state * key).sum(-1)
            state = state + (beta[t, j, :, None] * delta).unsqueeze(-1) * key
        states.append(state)
    states = torch.stack(states)
    return (states * q[:, :, None, :]).sum(-1), states


class TestGDPAscend(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        init_npu_backend()
        from sglang.srt.layers.attention.linear import gdp_backend

        cls.gdp = gdp_backend

    def _inputs(self, tokens, n, *, prefill=False):
        torch.manual_seed(42)
        # Exercise both tile sizes and partial key/value tiles.
        K, V = (48, 80) if n == 2 else (128, 64)
        mixed = torch.randn(tokens, H * (n * (V + K) + K), dtype=torch.bfloat16).npu()
        q, k, v = self.gdp.gdp_split_conv_output(
            mixed, num_householder=n, num_heads=H, head_k_dim=K, head_v_dim=V
        )
        b, a = (
            torch.randn(tokens, (n + 1) * H, dtype=torch.bfloat16)
            .npu()
            .split([n * H, H], -1)
        )
        layer = SimpleNamespace(
            A_log=torch.randn(H).npu(), dt_bias=torch.randn(H).npu() - 2
        )
        if not prefill:
            # On head 0, 1 + exp(-20) rounds to 1 in FP32, but alpha is ~1/e.
            a[:, 0].fill_(-20)
            layer.dt_bias[0] = 0
            layer.A_log[0] = 20
        alpha, beta = self.gdp.gdp_gates(
            A_log=layer.A_log, dt_bias=layer.dt_bias, a=a, b=b, num_householder=n
        )
        pool = torch.randn(6, H, V, K) * 0.05
        ref = [x.cpu().float() for x in (q, k, v, alpha, beta.view(tokens, n, H))]
        inputs = {"query": q, "key": k, "value": v, "ssm_states": pool.npu()}
        if prefill:
            inputs.update(alpha=alpha, beta=beta)
        else:
            inputs.update(layer=layer, a=a, b=b)
        return inputs, pool, ref

    def test_prefill(self):
        cu = list(accumulate([1, 7, 64, 300], initial=0))
        slots = [3, 1, 4, 0]
        for n in (2, 3):
            inputs, pool, ref = self._inputs(cu[-1], n, prefill=True)
            out = gdp_prefill_npu(
                **inputs,
                cache_indices=torch.IntTensor(slots).npu(),
                query_start_loc=torch.IntTensor(cu).npu(),
            ).cpu()
            live = inputs["ssm_states"].cpu()
            for slot, lo, hi in zip(slots, cu, cu[1:]):
                y, s = _reference(*(x[lo:hi] for x in ref), pool[slot])
                self.assertLess(_rel(out[lo:hi], y), 2e-2)
                self.assertLess(_rel(live[slot], s[-1]), 2e-2)
            self.assertTrue(torch.equal(live[[2, 5]], pool[[2, 5]]))

    def test_decode(self):
        self._check_graph(gdp_decode_npu, 1)

    def test_verify(self):
        self._check_graph(gdp_verify_npu, 3)

    def _check_graph(self, kernel, steps):
        inputs, pool, ref = self._inputs(3 * steps, 3)
        slots = inputs["cache_indices"] = torch.IntTensor([2, 0, -1]).npu()
        rows = [3, 1, 0]
        if steps > 1:
            scratch = torch.zeros(4, steps, *pool.shape[1:], device="npu")
            inputs.update(
                scratch=scratch,
                scratch_rows=torch.IntTensor(rows).npu(),
                num_draft_tokens=steps,
            )

        kernel(**inputs)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            out = kernel(**inputs)

        for mapping in ([2, 0, -1], [-1, 2, 0]):
            slots.copy_(torch.IntTensor(mapping))
            live = inputs["ssm_states"]
            live.copy_(pool)
            if steps > 1:
                scratch.fill_(1)
            graph.replay()
            actual = out.cpu()
            self.assertEqual(actual.dtype, inputs["query"].dtype)
            for i, slot in enumerate(mapping):
                span = slice(i * steps, (i + 1) * steps)
                if slot < 0:
                    self.assertEqual(actual[span].count_nonzero().item(), 0)
                    if steps > 1:
                        self.assertTrue((scratch[rows[i]].cpu() == 1).all())
                    continue
                y, s = _reference(*(x[span] for x in ref), pool[slot])
                self.assertLess(_rel(actual[span], y), 2e-2)
                if steps == 1:
                    self.assertLess(_rel(live[slot].cpu(), s[-1]), 2e-2)
                else:
                    for state, expected in zip(scratch[rows[i]].cpu(), s):
                        self.assertLess(_rel(state, expected), 2e-2)
            if steps > 1:
                self.assertTrue(torch.equal(live.cpu(), pool))
            else:
                untouched = [s for s in range(pool.shape[0]) if s not in mapping]
                self.assertTrue(torch.equal(live.cpu()[untouched], pool[untouched]))


if __name__ == "__main__":
    unittest.main()
