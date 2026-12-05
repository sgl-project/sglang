"""The grouped Triton decode kernel's pipeline depth (three stages on SM86) leaves its
results unchanged: outputs and LSE bitwise equal to the two-stage launch, at the
grouped-query shapes of a TP2 Inkling 2 rank (12 query heads, 4 KV heads, head dim
128, relative-bias score_mod)."""

import unittest
from unittest import mock

import torch

from sglang.kernels.ops.attention import decode_attention as da
from sglang.kernels.ops.attention.metadata import get_num_kv_splits_triton
from sglang.kernels.ops.attention.score_mod import relative_bias_score_mod
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

HQ, HKV, D, MAX_SPLITS = 12, 4, 128, 8


def _run(batch, keys, extent, stages, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    total = batch * keys
    k = torch.randn(total + 8, HKV, D, device="cuda", generator=g).to(torch.bfloat16)
    v = torch.randn(total + 8, HKV, D, device="cuda", generator=g).to(torch.bfloat16)
    q = torch.randn(batch, HQ, D, device="cuda", generator=g).to(torch.bfloat16)
    kv_indptr = torch.arange(0, batch + 1, device="cuda", dtype=torch.int32) * keys
    kv_indices = torch.randperm(total, device="cuda", generator=g).to(torch.int64)
    seq_lens = torch.full((batch,), keys, device="cuda", dtype=torch.int32)
    num_kv_splits = torch.empty(batch, device="cuda", dtype=torch.int32)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    get_num_kv_splits_triton[(1,)](
        num_kv_splits, seq_lens, batch, 1, HQ, HKV, MAX_SPLITS, sms, MAX_NUM_SEQ=256
    )
    logits = torch.empty(batch, HQ, MAX_SPLITS, D, device="cuda")
    lse = torch.empty(batch, HQ, MAX_SPLITS, device="cuda")
    lse_out = torch.empty(batch, HQ, device="cuda")
    rel = torch.randn(batch, HQ, extent, device="cuda", generator=g) * 0.5
    o = torch.empty(batch, HQ, D, device="cuda", dtype=torch.bfloat16)
    with mock.patch.object(da, "_grouped_decode_stages", return_value=stages):
        da.decode_attention_fwd(
            q,
            k,
            v,
            o,
            kv_indptr,
            kv_indices,
            logits,
            lse,
            num_kv_splits,
            MAX_SPLITS,
            D**-0.5,
            1.0,
            1.0,
            score_mod=relative_bias_score_mod,
            aux_tensors=[rel],
            lse_out=lse_out,
        )
    return o, lse_out


class TestGroupedDecodeStages(CustomTestCase):
    def test_three_stages_match_two_bitwise(self):
        for batch in (1, 3, 16, 64):
            for keys in (37, 1024, 1600):
                with self.subTest(batch=batch, keys=keys):
                    o2, lse2 = _run(batch, keys, 1024, stages=2, seed=batch + keys)
                    o3, lse3 = _run(batch, keys, 1024, stages=3, seed=batch + keys)
                    self.assertTrue(torch.equal(o2, o3))
                    self.assertTrue(torch.equal(lse2, lse3))
                    self.assertTrue(bool(torch.isfinite(o3.float()).all()))

    def test_stage_count_by_arch(self):
        expected = 3 if torch.cuda.get_device_capability() == (8, 6) else 2
        self.assertEqual(da._grouped_decode_stages(), expected)


if __name__ == "__main__":
    unittest.main()
