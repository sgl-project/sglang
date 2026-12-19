# SPDX-License-Identifier: Apache-2.0
"""Check the gfx950 sparse MQA index and attention without loading the model."""

import unittest

import torch

from sglang.kernels.ops.attention.dsa.sparse_mqa_hip import topk_slots
from sglang.kernels.ops.attention.dsa.triton_sparse_mqa import triton_sparse_mqa_fwd
from sglang.srt.mem_cache.sparse_mqa_kv_pool import _store_fp8_index_k
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=12, suite="base-b-test-1-gpu-small-amd-mi35x")

TOPK, PAGE, HEAD_DIM = 2048, 64, 256


@unittest.skipUnless(
    torch.version.hip is not None
    and torch.cuda.is_available()
    and torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx950",
    "requires gfx950",
)
class TestSparseMqaGfx950(unittest.TestCase):
    def test_causal_boundary_and_forced_slots(self):
        device = "cuda"
        g = torch.Generator(device=device).manual_seed(7)
        p = TOPK // PAGE + 1
        # Reverse every other page for request 0. Request 1 occupies other pages.
        pages = torch.arange(1, 2 * p + 1, dtype=torch.int32, device=device)
        pages = torch.stack((pages[::2].flip(0), pages[1::2]))
        cols = torch.arange(TOPK + 1, dtype=torch.int32, device=device)
        physical = pages[:, cols // PAGE] * PAGE + cols % PAGE
        nslots = (2 * p + 1) * PAGE

        index_keys = torch.zeros(
            (2 * p + 1, PAGE * 132), dtype=torch.uint8, device=device
        )
        keys = torch.zeros((TOPK + 1, 128), dtype=torch.bfloat16, device=device)
        keys[1:, 0] = 4
        _store_fp8_index_k(index_keys, physical[0], keys)
        index_q = torch.zeros((3, 32, 128), dtype=torch.bfloat16, device=device)
        index_q[:, 0, 0] = 1
        index_q = index_q.to(torch.float8_e4m3fn)
        weights = torch.zeros((3, 32), dtype=torch.float32, device=device)
        weights[:, 0] = 1
        requests = torch.tensor([0, 0, 1], dtype=torch.int32, device=device)
        lengths = torch.tensor([TOPK, TOPK + 1, 13], dtype=torch.int32, device=device)
        dense_only = topk_slots(
            index_q[:1],
            weights[:1],
            index_keys,
            pages[:, :-1],
            requests[:1],
            lengths[:1],
            TOPK,
        )
        torch.testing.assert_close(dense_only[0], physical[0, :TOPK])
        slots = topk_slots(index_q, weights, index_keys, pages, requests, lengths, TOPK)
        expected = (physical[0, :TOPK], physical[0, 1:], physical[1, :13])
        torch.testing.assert_close(slots[0], expected[0])
        torch.testing.assert_close(slots[1].sort().values, expected[1].sort().values)
        torch.testing.assert_close(slots[2, :13], expected[2])
        self.assertTrue((slots[2, 13:] == -1).all().item())

        kv = torch.randn(
            nslots, 1, 2 * HEAD_DIM, dtype=torch.bfloat16, device=device, generator=g
        )
        q = torch.randn(
            4, 8, HEAD_DIM, dtype=torch.bfloat16, device=device, generator=g
        )
        scale = HEAD_DIM**-0.5
        forced = torch.full_like(slots[:1], -1)
        forced[0, 0] = physical[0, TOPK]
        forced[0, 2] = physical[0, 0]
        forced[0, 3] = nslots  # Positive but outside the cache.
        forced[0, 4] = physical[1, 0]  # Outside this row's length.
        counts = torch.cat((lengths.clamp(max=TOPK), lengths.new_tensor([4])))
        indices = torch.cat((slots, forced)).unsqueeze(1)
        expected = (*expected, forced[0, [0, 2]])
        reference = []
        for qi, selected in zip(q, expected, strict=True):
            k, v = kv[selected, 0].float().split(HEAD_DIM, dim=-1)
            reference.append(torch.softmax(qi.float() @ k.T * scale, dim=-1) @ v)
        reference = torch.stack(reference)
        for splits in (1, 4):
            out, _, _ = triton_sparse_mqa_fwd(
                q, kv, indices, scale, topk_length=counts, num_splits=splits
            )
            torch.testing.assert_close(out.float(), reference, rtol=0.02, atol=0.002)


if __name__ == "__main__":
    unittest.main()
