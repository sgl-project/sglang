# SPDX-License-Identifier: Apache-2.0
"""Triton, FlashMLA SM100 and gfx950 sparse MQA kernels must match FP32 attention on BF16 and 528B FP8 rows."""

import functools
import sys
import unittest

import pytest
import torch

from sglang.kernels.ops.attention.dsa.sparse_mqa_prefill_gfx950 import (
    sparse_mqa_prefill_gfx950,
)
from sglang.kernels.ops.attention.dsa.triton_sparse_mqa import (
    triton_sparse_mqa_fp8_fwd,
    triton_sparse_mqa_fwd,
)
from sglang.kernels.ops.quantization.dsa_quant_k_cache import (
    quantize_k_cache_separate,
)
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="4-gpu-b200")
register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

HEAD_DIM, TOPK = 256, 2048


def _flashmla_kernels():
    if torch.cuda.get_device_capability()[0] != 10:
        return None
    from sglang.kernels.ops.attention.flash_mla_interface import (
        flash_mla_sparse_mqa_fp8_fwd,
        flash_mla_sparse_mqa_fwd,
        has_sparse_mqa,
    )

    if not has_sparse_mqa():
        return None
    return flash_mla_sparse_mqa_fwd, flash_mla_sparse_mqa_fp8_fwd


def _fp8_rows(kv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    nope, _ = quantize_k_cache_separate(kv, None, scale_ue8m0=True)
    rows = nope.reshape(kv.shape[0], 1, -1).contiguous()
    values = rows[:, 0, : 2 * HEAD_DIM].view(torch.float8_e4m3fn).float()
    scales = rows[:, 0, 2 * HEAD_DIM :].contiguous().view(torch.float32)
    return rows, (values.view(-1, 4, 128) * scales[:, :, None]).view(kv.shape[0], -1)


def _reference(q, kv, indices, lengths, scale):
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    for t in range(q.shape[0]):
        idx = indices[t, : lengths[t]]
        idx = idx[idx >= 0].long()
        k, v = kv[idx, :HEAD_DIM], kv[idx, HEAD_DIM:]
        out[t] = torch.softmax(q[t].float() @ k.T * scale, dim=-1) @ v
    return out


@unittest.skipUnless(torch.cuda.is_available(), "requires a CUDA device")
class TestSparseMqa(CustomTestCase):
    def _case(self, *, heads, num_rows=48, num_slots=6000, seed=0):
        g = torch.Generator(device="cuda").manual_seed(seed)
        q = torch.randn(
            num_rows, heads, HEAD_DIM, dtype=torch.bfloat16, device="cuda", generator=g
        )
        kv = torch.randn(
            num_slots, 2 * HEAD_DIM, dtype=torch.bfloat16, device="cuda", generator=g
        )
        # Decode-like rows keep a few keys, long rows all top-k; slots past a
        # row's length and some inside it are -1.
        lengths = torch.randint(1, TOPK + 1, (num_rows,), device="cuda", generator=g)
        lengths[:4] = torch.tensor([1, 7, 128, TOPK], device="cuda")
        indices = torch.full((num_rows, TOPK), -1, dtype=torch.int32, device="cuda")
        for t in range(num_rows):
            n = int(lengths[t])
            indices[t, :n] = torch.randperm(num_slots, device="cuda", generator=g)[:n]
        indices[8:, ::97] = -1
        return q, kv, indices, lengths.int()

    def _check(self, kernel, rows, ref_kv, q, indices, lengths, name):
        scale = HEAD_DIM**-0.5
        out = kernel(q, rows, indices.unsqueeze(1), scale, None, lengths)[0]
        ref = _reference(q, ref_kv, indices, lengths.tolist(), scale)
        err = ((out.float() - ref).norm() / ref.norm()).item()
        self.assertLess(err, 1e-2, name)

    def test_kernels_match_reference(self):
        """Split-K, single-pass, and FlashMLA paths must agree on masked BF16 and 528B FP8 rows."""
        kernels = [
            (
                f"triton splits={s}",
                functools.partial(triton_sparse_mqa_fwd, num_splits=s),
                functools.partial(triton_sparse_mqa_fp8_fwd, num_splits=s),
            )
            for s in (None, 1, 64)
        ]
        if (flashmla := _flashmla_kernels()) is not None:
            kernels.append(("flashmla", *flashmla))
        for heads in (8, 16, 32):
            q, kv, indices, lengths = self._case(heads=heads, seed=heads)
            fp8_rows, fp8_values = _fp8_rows(kv)
            for name, bf16_fn, fp8_fn in kernels:
                self._check(
                    bf16_fn, kv.unsqueeze(1), kv.float(), q, indices, lengths, name
                )
                self._check(
                    fp8_fn, fp8_rows, fp8_values, q, indices, lengths, f"{name} fp8"
                )

    @unittest.skipUnless(is_gfx95_supported(), "gfx950 kernel")
    def test_gfx950_prefill_matches_reference(self):
        """Unused slots must not pass on the NaN in cache row 0; a row without slots gives 0."""
        scale = HEAD_DIM**-0.5
        for heads in (16, 32):
            q, kv, indices, lengths = self._case(heads=heads, seed=heads)
            kv[0] = torch.nan
            indices[indices == 0] = -1
            lengths[5] = 0
            args = q, kv.unsqueeze(1), indices.unsqueeze(1)
            out = torch.empty_like(q)
            stats = torch.empty((2, *q.shape[:2]), device="cuda")
            sparse_mqa_prefill_gfx950(*args, lengths, scale, out, *stats)
            ref = _reference(q, kv.float(), indices, lengths.tolist(), scale)
            self.assertLess(((out.float() - ref).norm() / ref.norm()).item(), 1e-2)
            triton = triton_sparse_mqa_fwd(*args, scale, None, lengths, num_splits=1)
            torch.testing.assert_close(
                stats, torch.stack(triton[1:]), rtol=0, atol=1e-2
            )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
