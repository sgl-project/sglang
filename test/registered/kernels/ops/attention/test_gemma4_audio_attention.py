"""Gemma 4 local relative-position attention parity and graph replay."""

import math
import unittest

import torch
import torch.nn.functional as F
import triton

from sglang.kernels.ops.attention.gemma4_audio import gemma4_audio_local_attention
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def reference(q, k, v, pos, scale, mask, causal, cap, chunk, left, right):
    b, t, _ = q.shape
    _, h, d = pos.shape
    n = triton.cdiv(t, chunk)
    c = chunk + left + right
    span = left + right + 1
    qs = d**-0.5 / math.log(2)
    ks = math.log(1 + math.e) / math.log(2)
    q = (q.float().reshape(b, t, h, d) * qs) * scale
    k = k.float().reshape(b, t, h, d) * ks
    v = v.float().reshape(b, t, h, d)
    qb = (
        F.pad(q, (0, 0, 0, 0, 0, n * chunk - t)).reshape(b, n, chunk, h, d).contiguous()
    )

    def context(x):
        return (
            F.pad(x, (0, 0, 0, 0, left, right + chunk - 1))
            .unfold(1, c, chunk)
            .movedim(-1, 2)
            .contiguous()
        )

    kb, vb = context(k), context(v)
    qp = qb.permute(0, 3, 1, 2, 4)
    ac = torch.matmul(qp, kb.permute(0, 3, 1, 4, 2))
    bd = torch.matmul(qp.reshape(b, h, n * chunk, d), pos.permute(1, 2, 0)).reshape(
        b, h, n, chunk, span
    )
    bd = (
        F.pad(bd, (0, c + 1 - span))
        .reshape(b, h, n, chunk * (c + 1))[..., : chunk * c]
        .reshape(b, h, n, chunk, c)
    )
    logits = ac + bd
    valid = F.pad(~mask, (left, right + chunk - 1)).unfold(1, c, chunk)
    valid = valid[:, None, :, None, :] & causal[None, None, None, :, :]
    logits = torch.tanh(logits / cap) * cap
    logits = torch.where(valid, logits, -1e9)
    p = torch.softmax(logits, dim=-1, dtype=torch.float32)
    y = torch.bmm(
        p.permute(0, 2, 1, 3, 4).reshape(-1, chunk, c),
        vb.permute(0, 1, 3, 2, 4).reshape(-1, c, d),
    )
    return (
        y.reshape(b, n, h, chunk, d)
        .permute(0, 1, 3, 2, 4)
        .reshape(b, n * chunk, h, d)[:, :t]
    )


def make(
    b,
    t,
    d=128,
    h=8,
    chunk=12,
    left=12,
    right=0,
    dtype=torch.bfloat16,
    padding="tail",
    noncontig=False,
):
    q, k, v = [torch.randn(b, t, h * d, device="cuda", dtype=dtype) for _ in range(3)]
    if noncontig:
        q, k, v = [torch.stack([x, x], dim=2)[:, :, 0, :] for x in (q, k, v)]
    pos = torch.randn(left + right + 1, h, d, device="cuda", dtype=torch.float32) * 0.1
    scale = F.softplus(torch.randn(d, device="cuda"))
    mask = torch.zeros(b, t, device="cuda", dtype=torch.bool)
    if padding == "tail":
        mask[:, -max(1, t // 3) :] = True
    if padding == "all":
        mask[:] = True
    if padding == "holes":
        mask[:, ::3] = True
    keys = torch.arange(chunk + left + right, device="cuda")[None, :]
    query = torch.arange(chunk, device="cuda")[:, None]
    causal = (keys >= query) & (keys <= query + left + right)
    cap = torch.tensor(50.0, device="cuda")
    args = (q, k, v, pos, scale, mask, causal, cap)

    def eager():
        return reference(*args, chunk, left, right)

    def fused():
        return gemma4_audio_local_attention(
            *args,
            chunk_size=chunk,
            left_context=left,
            right_context=right,
            q_scale=d**-0.5 / math.log(2),
            k_scale=math.log(1 + math.e) / math.log(2),
            invalid_logits=-1e9,
        )

    return args, eager, fused


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.version.hip is None
    and torch.cuda.get_device_capability()[0] >= 8,
    "NVIDIA SM80 or newer is required",
)
class TestGemma4AudioAttention(CustomTestCase):
    def test_attention_and_graph_replay(self):
        torch.manual_seed(20261130)
        cases = [
            (1, 1, 128, 8, 12, 12, 0, torch.bfloat16, "none", False),
            (1, 11, 128, 8, 12, 12, 0, torch.bfloat16, "tail", False),
            (1, 12, 128, 8, 12, 12, 0, torch.bfloat16, "all", False),
            (2, 13, 128, 8, 12, 12, 0, torch.bfloat16, "holes", True),
            (2, 97, 128, 8, 12, 12, 0, torch.bfloat16, "tail", False),
            (1, 384, 128, 8, 12, 12, 0, torch.float32, "tail", False),
            (1, 23, 64, 4, 8, 7, 3, torch.float16, "tail", True),
            (1, 35, 256, 2, 16, 31, 0, torch.bfloat16, "none", False),
        ]
        with torch.inference_mode():
            for case in cases:
                with self.subTest(case=case):
                    args, eager, fused = make(*case)
                    torch.testing.assert_close(fused(), eager(), rtol=3e-5, atol=3e-5)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        output = fused()
                    args[0].normal_()
                    graph.replay()
                    torch.testing.assert_close(output, eager(), rtol=3e-5, atol=3e-5)


if __name__ == "__main__":
    unittest.main()
