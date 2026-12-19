# SPDX-License-Identifier: Apache-2.0
"""Sparse MQA over ``[K (256) | V (256)]`` rows (Mistral 5): the Triton kernels,
and FlashMLA's SM100 kernels where installed, against an fp32 reference, on
BF16 rows and on the 528-byte fp8_ds_mla rows the sparse MQA KV pool writes."""

import functools
import unittest

import torch

from sglang.kernels.ops.attention.dsa.triton_sparse_mqa import (
    triton_sparse_mqa_fp8_fwd,
    triton_sparse_mqa_fwd,
)
from sglang.kernels.ops.quantization.dsa_quant_k_cache import (
    quantize_k_cache_separate,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

HEAD_DIM, TOPK = 256, 2048


def _flashmla_kernels():
    """``(bf16, fp8)`` FlashMLA sparse MQA, or None without an SM100 build."""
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
    """The pool's fp8_ds_mla rows of bf16 [S, 512] K|V, and their dequantized values."""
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
        flashmla = _flashmla_kernels()
        # 48 rows leave SMs idle, so Triton splits the keys unless told not to;
        # one split runs the single-pass kernels that serve prefill.
        kernels = [
            (
                f"triton num_splits={num_splits}",
                functools.partial(triton_sparse_mqa_fwd, num_splits=num_splits),
                functools.partial(triton_sparse_mqa_fp8_fwd, num_splits=num_splits),
            )
            for num_splits in (None, 1)
        ]
        if flashmla is not None:
            kernels.append(("flashmla", *flashmla))
        # Mistral 5 Flash at TP4 (8), Nano (16), Flash at TP1 (32).
        for heads in (8, 16, 32):
            q, kv, indices, lengths = self._case(heads=heads, seed=heads)
            fp8_rows, fp8_values = _fp8_rows(kv)
            for name, bf16_kernel, fp8_kernel in kernels:
                self._check(
                    bf16_kernel,
                    kv.unsqueeze(1),
                    kv.float(),
                    q,
                    indices,
                    lengths,
                    f"{name} bf16, {heads} heads",
                )
                self._check(
                    fp8_kernel,
                    fp8_rows,
                    fp8_values,
                    q,
                    indices,
                    lengths,
                    f"{name} fp8, {heads} heads",
                )


if __name__ == "__main__":
    unittest.main()
