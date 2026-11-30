import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.beam_shared_context import shared_context_attention
from sglang.kernels.ops.attention.fla.fused_recurrent import (
    fused_recurrent_gated_delta_rule_packed_decode,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-large")


class TestBeamSharedContext(CustomTestCase):
    def test_ragged_mla_suffix_matches_independent_attention(self):
        device = "cuda"
        torch.manual_seed(0)
        width = 73
        q = torch.randn(2 * width, 4, 576, dtype=torch.bfloat16, device=device)
        k = torch.randn(503, 2, 576, dtype=q.dtype, device=device)
        v = k[:, :, :512]
        rows = torch.randperm(2 * width, device=device).reshape(2, width)
        slots = torch.randperm(k.shape[0], device=device, dtype=torch.int32)
        prompts = (slots[:65], slots[65:211])
        suffix = slots[211:503].reshape(2, 2, width)
        out = shared_context_attention(
            q,
            k,
            v,
            rows,
            slots[:211],
            torch.tensor([0, 65, 211], dtype=torch.int32, device=device),
            suffix.reshape(2, -1),
            torch.tensor([1, 2], dtype=torch.int32, device=device),
            softmax_scale=q.shape[-1] ** -0.5,
        )

        expected = q.new_empty((2 * width, q.shape[1], v.shape[-1]))
        for group, (prompt, decode_len) in enumerate(zip(prompts, (1, 2), strict=True)):
            beam_slots = torch.cat(
                [prompt.expand(width, -1), suffix[group, :decode_len].T], dim=1
            ).long()
            query = q[rows[group]].unsqueeze(2).float()
            keys, values = (
                buf[beam_slots].transpose(1, 2).repeat_interleave(2, dim=1).float()
                for buf in (k, v)
            )
            expected[rows[group]] = (
                F.scaled_dot_product_attention(query, keys, values)
                .squeeze(2)
                .to(q.dtype)
            )
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=5e-3)

    def test_wide_gdn_batch_matches_split_launch(self):
        torch.manual_seed(0)
        width, hv, k, v = 5120, 16, 16, 48
        state = torch.randn(width, hv, v, k, device="cuda")
        qkv = torch.randn(width, 8 * k + hv * v, device="cuda", dtype=torch.bfloat16)
        a, b = torch.randn(2, width, hv, device="cuda", dtype=qkv.dtype)
        a_log, dt_bias = torch.randn(2, hv, device="cuda")
        slots = torch.randperm(width, device="cuda")

        def decode(chunk_size):
            cache = state.clone()
            out = qkv.new_empty((width, 1, hv, v))
            for start in range(0, width, chunk_size):
                s = slice(start, start + chunk_size)
                fused_recurrent_gated_delta_rule_packed_decode(
                    qkv[s], a[s], b[s], a_log, dt_bias, k**-0.5, cache, out[s], slots[s]
                )
            return out, cache

        torch.testing.assert_close(decode(width), decode(width // 2), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
