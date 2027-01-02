# SPDX-License-Identifier: Apache-2.0
"""Numerical correctness of learnable attention sinks and per-row lengths in
the Triton split-K sparse-MLA decode kernel against an fp32 reference."""

import math
import unittest

import torch

from sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode import (
    triton_sparse_mla_decode_splitk,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-large")

D_QK, D_V, SM_SCALE = 576, 512, 0.0625


def _reference(q, kv, indices, attn_sink=None):
    """Each token attends over its valid selected rows with an optional
    zero-value per-head sink logit in the softmax denominator; returns
    (out_bf16, natural_lse_without_sink)."""
    T, h, _ = q.shape
    out = torch.zeros(T, h, D_V, dtype=torch.float32, device=q.device)
    lse = torch.full((T, h), float("-inf"), dtype=torch.float32, device=q.device)
    qf, kf = q.float(), kv.float()
    for t in range(T):
        idx = indices[t]
        idx = idx[idx >= 0]
        if idx.numel() == 0:
            continue
        k = kf[idx]
        scores = (qf[t] @ k.T) * SM_SCALE
        lse[t] = torch.logsumexp(scores, dim=-1)
        if attn_sink is not None:
            scores = torch.cat([scores, attn_sink[:, None]], dim=-1)
        out[t] = torch.softmax(scores, dim=-1)[:, : k.shape[0]] @ k[:, :D_V]
    return out.to(torch.bfloat16), lse


def _inputs(T, S, h, topk, seed, valid_frac=1.0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(T, h, D_QK, dtype=torch.bfloat16, device="cuda", generator=g)
    kv = torch.randn(S, D_QK, dtype=torch.bfloat16, device="cuda", generator=g)
    idx = torch.full((T, topk), -1, dtype=torch.int32, device="cuda")
    n = max(1, int(topk * valid_frac))
    for t in range(T):
        idx[t, :n] = torch.randperm(S, device="cuda", generator=g)[:n].to(torch.int32)
    sink = torch.randn(h, dtype=torch.float32, device="cuda", generator=g) * 4.0
    return q, kv, idx, sink


def _assert_matches(case, out, ref, tag):
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    mabs = (out.float() - ref.float()).abs().max().item()
    case.assertGreater(cos, 0.999, f"{tag}: cosine {cos:.6f}")
    case.assertLess(mabs, 0.05, f"{tag}: max_abs {mabs:.4f}")


def _decode(q, kv, idx, sink=None, **kw):
    res = triton_sparse_mla_decode_splitk(
        q_nope=q[..., :D_V],
        q_rope=q[..., D_V:],
        kv=kv.unsqueeze(1),
        indices=idx.unsqueeze(1),
        sm_scale=SM_SCALE,
        d_v=D_V,
        attn_sink=sink,
        **kw,
    )
    if kw.get("return_lse"):
        out, lse = res
        return out.squeeze(0), lse
    return res.squeeze(0)


@unittest.skipIf(not torch.cuda.is_available(), "Test requires CUDA")
class TestTritonSparseMLADecodeSink(CustomTestCase):
    def test_single_pass_and_split_reduce_with_sink(self):
        # kv_splits=1 runs the fused single-pass kernel; more splits run the
        # split + reduce pair. Both fold the sink into the softmax denominator
        # while keeping the returned LSE free of the sink.
        for h, topk, bs, kv_splits in (
            (4, 2048, 6, 1),
            (4, 2048, 6, 16),
            (8, 2048, 6, 16),
            (16, 512, 24, 1),
            (16, 512, 24, 4),
            (32, 512, 6, 4),
        ):
            with self.subTest(h=h, topk=topk, bs=bs, kv_splits=kv_splits):
                q, kv, idx, sink = _inputs(
                    bs, topk * 2, h, topk, seed=bs + h, valid_frac=0.8
                )
                lengths = (idx >= 0).sum(dim=-1).to(torch.int32)
                out, lse_nat = _decode(
                    q,
                    kv,
                    idx,
                    sink,
                    kv_splits=kv_splits,
                    lengths=lengths,
                    return_lse=True,
                    natural_lse=True,
                )
                ref_out, ref_lse = _reference(q, kv, idx, sink)
                _assert_matches(self, out, ref_out, f"h={h} bs={bs} splits={kv_splits}")
                torch.testing.assert_close(lse_nat, ref_lse, atol=2e-2, rtol=2e-2)

                _, lse_log2 = _decode(
                    q,
                    kv,
                    idx,
                    sink,
                    kv_splits=kv_splits,
                    lengths=lengths,
                    return_lse=True,
                    natural_lse=False,
                )
                torch.testing.assert_close(
                    lse_log2, ref_lse / math.log(2.0), atol=3e-2, rtol=2e-2
                )

    def test_without_sink_unchanged(self):
        h, topk, bs = 8, 1024, 6
        q, kv, idx, _ = _inputs(bs, topk * 2, h, topk, seed=19, valid_frac=0.75)
        lengths = (idx >= 0).sum(dim=-1).to(torch.int32)
        ref_out, _ = _reference(q, kv, idx, attn_sink=None)
        for kv_splits in (1, 4):
            with self.subTest(kv_splits=kv_splits):
                out = _decode(q, kv, idx, None, kv_splits=kv_splits, lengths=lengths)
                _assert_matches(self, out, ref_out, f"no-sink splits={kv_splits}")

    def test_stale_tail_past_lengths_is_ignored(self):
        # Only the stale slots past lengths[i] carry nonzero values; both the
        # fused and split-K paths must mask them inside the final KV tile.
        h, topk, bs, keep = 8, 1024, 6, 515
        q = torch.zeros(bs, h, D_QK, dtype=torch.bfloat16, device="cuda")
        kv = torch.zeros(topk, D_QK, dtype=q.dtype, device=q.device)
        kv[keep:, :D_V] = 1
        idx = torch.arange(topk, dtype=torch.int32, device=q.device).repeat(bs, 1)
        lengths = torch.full((bs,), keep, dtype=torch.int32, device="cuda")
        sink = torch.zeros(h, dtype=torch.float32, device=q.device)
        for kv_splits in (1, 4):
            with self.subTest(kv_splits=kv_splits):
                out = _decode(
                    q,
                    kv,
                    idx,
                    sink,
                    kv_splits=kv_splits,
                    lengths=lengths,
                    lengths_tail_invalid=False,
                )
                torch.testing.assert_close(out, torch.zeros_like(out), rtol=0, atol=0)

    def test_empty_rows_stay_zero_with_sink(self):
        # Both fused (kv_splits=1) and split-K reduce must return exact zeros
        # without NaNs for lengths=0 (0 tiles) and all -1 slots (nonzero tiles),
        # including under extreme sink logits.
        h, topk, bs = 8, 1024, 4
        q, kv, idx, sink = _inputs(bs, topk * 2, h, topk, seed=42, valid_frac=0.5)
        sink[0] = -100.0
        sink[1] = 100.0
        lengths = (idx >= 0).sum(dim=-1).to(torch.int32)
        lengths[0] = 0
        idx[1] = -1
        visible = idx.clone()
        visible[0] = -1
        ref_out, _ = _reference(q, kv, visible, sink)
        for kv_splits in (1, 4):
            with self.subTest(kv_splits=kv_splits):
                out = _decode(
                    q,
                    kv,
                    idx,
                    sink,
                    kv_splits=kv_splits,
                    lengths=lengths,
                    lengths_tail_invalid=False,
                )
                self.assertTrue(torch.isfinite(out).all())
                self.assertEqual(out[0].abs().max().item(), 0.0)
                self.assertEqual(out[1].abs().max().item(), 0.0)
                _assert_matches(
                    self, out[2:], ref_out[2:], f"empty-mix splits={kv_splits}"
                )


if __name__ == "__main__":
    unittest.main()
