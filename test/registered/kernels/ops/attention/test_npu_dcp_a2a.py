# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Single-NPU correctness tests for Ascend Triton DCP pack/all-to-all/combine."""

from __future__ import annotations

import unittest
from typing import Literal
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.npu_dcp import (
    can_sfa_dcp_exchange,
    combine_npu_dcp_lse,
    is_triton_ascend_available,
    merge_sfa_dcp_exchange,
    pack_npu_dcp_output_lse,
    pack_sfa_dcp_exchange,
    sfa_exchange,
)
from sglang.srt.utils.device import is_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=45, suite="extra-b-test-1-npu-a3")


def _reference_dcp_merge(
    rank_outputs: list[torch.Tensor],
    rank_lses: list[torch.Tensor],
    dcp_size: int,
) -> list[torch.Tensor]:
    """FP32 online-softmax oracle handling empty (-inf) and NaN/Inf shards."""
    local_heads = rank_outputs[0].shape[1] // dcp_size
    results = []
    for dst_rank in range(dcp_size):
        h0 = dst_rank * local_heads
        h1 = h0 + local_heads
        outs = torch.stack([o[:, h0:h1, :].float() for o in rank_outputs], dim=0)
        lses = torch.stack([l[:, h0:h1, 0].float() for l in rank_lses], dim=0)
        finite = torch.isfinite(lses)
        safe_lse = torch.where(finite, lses, torch.full_like(lses, float("-inf")))
        max_lse = safe_lse.max(dim=0, keepdim=True).values
        safe_max = torch.where(
            torch.isfinite(max_lse), max_lse, torch.zeros_like(max_lse)
        )
        weights = torch.where(
            finite, torch.exp(safe_lse - safe_max), torch.zeros_like(lses)
        )
        denom = weights.sum(dim=0, keepdim=True)
        safe_denom = torch.where(denom > 0, denom, torch.ones_like(denom))
        norm_weights = (weights / safe_denom).unsqueeze(-1)
        clean_outs = torch.where(finite.unsqueeze(-1), outs, torch.zeros_like(outs))
        merged = (clean_outs * norm_weights).sum(dim=0)
        results.append(merged.to(rank_outputs[0].dtype))
    return results


def _simulate_all_to_all(sends: list[torch.Tensor]) -> list[torch.Tensor]:
    """Deterministic single-device simulation of HCCL all_to_all_single."""
    world_size = len(sends)
    return [
        torch.stack([sends[src][dst] for src in range(world_size)], dim=0).contiguous()
        for dst in range(world_size)
    ]


@unittest.skipUnless(
    is_npu() and is_triton_ascend_available(),
    "Requires Ascend NPU with Triton-Ascend installed",
)
class TestNpuDcpA2AKernels(CustomTestCase):
    def _run_fast_path(
        self,
        tokens: int,
        local_heads: int,
        head_dim: int,
        dcp_size: int,
        *,
        stats_layout: Literal["1TH", "HT1"] | None,
        out_dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        torch.manual_seed(0)
        total_heads = local_heads * dcp_size
        device = torch.device("npu")
        rank_outputs = [
            torch.randn(
                tokens, total_heads, head_dim, dtype=torch.bfloat16, device=device
            )
            for _ in range(dcp_size)
        ]
        if stats_layout is not None:
            from sglang.srt.hardware_backend.npu.attention.dsa_dcp import (
                _normalize_sparse_stats_view,
            )

            shape = (
                (1, tokens, total_heads)
                if stats_layout == "1TH"
                else (total_heads, tokens, 1)
            )
            raw_max = [
                torch.randn(shape, dtype=torch.float32, device=device)
                for _ in range(dcp_size)
            ]
            raw_sum = [
                torch.rand(shape, dtype=torch.float32, device=device) + 0.1
                for _ in range(dcp_size)
            ]
            if stats_layout == "1TH":
                # One empty shard must not contaminate the other ranks' output.
                raw_sum[0][0, 0, 0] = 0
                rank_outputs[0][0, 0].fill_(float("nan"))

            # Compute the oracle in the producer layout, independently of the view.
            raw_lses = [m + torch.log(s) for m, s in zip(raw_max, raw_sum)]
            rank_lses = [
                lse[0].unsqueeze(-1) if stats_layout == "1TH" else lse.transpose(0, 1)
                for lse in raw_lses
            ]
            rank_max = [_normalize_sparse_stats_view(m) for m in raw_max]
            rank_sum = [_normalize_sparse_stats_view(s) for s in raw_sum]
        else:
            rank_max = [
                torch.randn(tokens, total_heads, 1, dtype=torch.float32, device=device)
                for _ in range(dcp_size)
            ]
            rank_sum = [None] * dcp_size
            rank_lses = rank_max

        expected = _reference_dcp_merge(rank_outputs, rank_lses, dcp_size)
        sends = []
        token_dim = None
        for out, lse_or_max, s in zip(rank_outputs, rank_max, rank_sum):
            self.assertTrue(can_sfa_dcp_exchange(out, lse_or_max, dcp_size))
            send, td = pack_sfa_dcp_exchange(out, lse_or_max, dcp_size, softmax_sum=s)
            token_dim = td
            sends.append(send)
        recvs = _simulate_all_to_all(sends)
        for rank in range(dcp_size):
            actual = merge_sfa_dcp_exchange(
                recvs[rank],
                tokens=tokens,
                local_heads=local_heads,
                head_dim=head_dim,
                token_dim=token_dim,
                out_dtype=out_dtype,
            )
            self.assertEqual(actual.dtype, out_dtype)
            ref = expected[rank].to(out_dtype)
            torch.testing.assert_close(actual, ref, atol=1e-2, rtol=1e-2)

    def test_fast_path_glm52_shapes(self):
        for dcp_size, local_heads in ((2, 8), (4, 8), (8, 8), (4, 16)):
            for tokens in (1, 2, 16, 256):
                for stats_layout in (None, "HT1"):
                    with self.subTest(
                        dcp_size=dcp_size,
                        local_heads=local_heads,
                        tokens=tokens,
                        stats_layout=stats_layout,
                    ):
                        self._run_fast_path(
                            tokens=tokens,
                            local_heads=local_heads,
                            head_dim=512,
                            dcp_size=dcp_size,
                            stats_layout=stats_layout,
                        )

    def test_fast_path_sfa_stats_and_tiled_pack(self):
        # SFA emits [1, T, H]. With 128 local heads each peer packs 32,768
        # output words per token, exceeding the 16,384-word full-vector limit.
        for tokens, local_heads, dcp_size, kernel in (
            (1, 8, 4, sfa_exchange._pack_t1_peer),
            (4, 16, 4, sfa_exchange._pack_token_peer),
            (1, 128, 2, sfa_exchange._pack_token_peer_tiled),
            (2, 128, 2, sfa_exchange._pack_token_peer_tiled),
        ):
            with (
                self.subTest(tokens=tokens, local_heads=local_heads, dcp_size=dcp_size),
                patch.object(kernel, "run", wraps=kernel.run) as launches,
            ):
                self._run_fast_path(
                    tokens=tokens,
                    local_heads=local_heads,
                    head_dim=512,
                    dcp_size=dcp_size,
                    stats_layout="1TH",
                )
                self.assertEqual(launches.call_count, dcp_size)

    def test_fast_path_fp32_out_dtype_option(self):
        self._run_fast_path(
            tokens=8,
            local_heads=8,
            head_dim=512,
            dcp_size=4,
            stats_layout="HT1",
            out_dtype=torch.float32,
        )

    def test_general_path_dtypes_and_non_power_of_two_shapes(self):
        torch.manual_seed(1)
        device = torch.device("npu")
        cases = [
            (torch.float16, 4, 8, 512, 4, False),
            (torch.float16, 16, 8, 512, 4, True),
            (torch.float32, 4, 8, 512, 2, False),
            (torch.bfloat16, 4, 12, 512, 3, True),
            (torch.bfloat16, 128, 12, 512, 3, True),
            (torch.bfloat16, 4, 8, 384, 4, False),
        ]
        for dtype, tokens, local_heads, head_dim, dcp_size, from_stats in cases:
            with self.subTest(
                dtype=dtype,
                tokens=tokens,
                local_heads=local_heads,
                head_dim=head_dim,
                dcp_size=dcp_size,
                from_stats=from_stats,
            ):
                total_heads = local_heads * dcp_size
                rank_outputs = [
                    torch.randn(
                        tokens, total_heads, head_dim, dtype=dtype, device=device
                    )
                    for _ in range(dcp_size)
                ]
                if from_stats:
                    rank_max = [
                        torch.randn(
                            total_heads, tokens, 1, dtype=torch.float32, device=device
                        ).permute(1, 0, 2)
                        for _ in range(dcp_size)
                    ]
                    rank_sum = [
                        (
                            torch.rand(
                                total_heads,
                                tokens,
                                1,
                                dtype=torch.float32,
                                device=device,
                            )
                            + 0.1
                        ).permute(1, 0, 2)
                        for _ in range(dcp_size)
                    ]
                    rank_lses = [m + torch.log(s) for m, s in zip(rank_max, rank_sum)]
                else:
                    rank_max = [
                        torch.randn(
                            tokens, total_heads, 1, dtype=torch.float32, device=device
                        )
                        for _ in range(dcp_size)
                    ]
                    rank_sum = [None] * dcp_size
                    rank_lses = rank_max

                expected = _reference_dcp_merge(rank_outputs, rank_lses, dcp_size)
                sends = [
                    pack_npu_dcp_output_lse(out, m, dcp_size, softmax_sum=s)
                    for out, m, s in zip(rank_outputs, rank_max, rank_sum)
                ]
                recvs = _simulate_all_to_all(sends)
                tol = 1e-4 if dtype == torch.float32 else 1e-2
                for rank in range(dcp_size):
                    actual = combine_npu_dcp_lse(recvs[rank], head_dim)
                    self.assertEqual(actual.dtype, dtype)
                    torch.testing.assert_close(
                        actual, expected[rank], atol=tol, rtol=tol
                    )

    def test_empty_shard_and_nan_isolation_both_paths(self):
        # Empty KV shards produce softmax_sum=0 (lse=-inf) and potentially NaN
        # partial outputs; all-empty rows must yield zeros without NaN.
        torch.manual_seed(2)
        device = torch.device("npu")
        for use_fast, dtype, dcp_size, local_heads in (
            (True, torch.bfloat16, 4, 8),
            (False, torch.bfloat16, 3, 12),
            (False, torch.float16, 4, 8),
        ):
            with self.subTest(use_fast=use_fast, dtype=dtype, dcp_size=dcp_size):
                tokens, head_dim = 4, 512
                total_heads = local_heads * dcp_size
                rank_outputs = [
                    torch.randn(
                        tokens, total_heads, head_dim, dtype=dtype, device=device
                    )
                    for _ in range(dcp_size)
                ]
                rank_max = [
                    torch.randn(
                        tokens, total_heads, 1, dtype=torch.float32, device=device
                    )
                    for _ in range(dcp_size)
                ]
                rank_sum = [
                    torch.rand(
                        tokens, total_heads, 1, dtype=torch.float32, device=device
                    )
                    + 0.25
                    for _ in range(dcp_size)
                ]
                # Row 0: rank 0 empty with NaN partial output.
                rank_outputs[0][0].fill_(float("nan"))
                rank_max[0][0].zero_()
                rank_sum[0][0].zero_()
                # Row 1: all ranks empty.
                for r in range(dcp_size):
                    rank_outputs[r][1].fill_(float("nan"))
                    rank_max[r][1].zero_()
                    rank_sum[r][1].zero_()
                # Row 2: exact zero and negative LSE values (4-lane encoding edge case).
                rank_max[0][2].zero_()
                rank_sum[0][2].fill_(1.0)
                rank_max[1][2].fill_(-12.5)
                rank_sum[1][2].fill_(1.0)

                rank_lses = [m + torch.log(s) for m, s in zip(rank_max, rank_sum)]
                expected = _reference_dcp_merge(rank_outputs, rank_lses, dcp_size)

                if use_fast:
                    sends, token_dim = [], None
                    for out, m, s in zip(rank_outputs, rank_max, rank_sum):
                        send, token_dim = pack_sfa_dcp_exchange(
                            out, m, dcp_size, softmax_sum=s
                        )
                        sends.append(send)
                    recvs = _simulate_all_to_all(sends)
                    actuals = [
                        merge_sfa_dcp_exchange(
                            recvs[r],
                            tokens=tokens,
                            local_heads=local_heads,
                            head_dim=head_dim,
                            token_dim=token_dim,
                            out_dtype=dtype,
                        )
                        for r in range(dcp_size)
                    ]
                else:
                    sends = [
                        pack_npu_dcp_output_lse(out, m, dcp_size, softmax_sum=s)
                        for out, m, s in zip(rank_outputs, rank_max, rank_sum)
                    ]
                    recvs = _simulate_all_to_all(sends)
                    actuals = [
                        combine_npu_dcp_lse(recvs[r], head_dim) for r in range(dcp_size)
                    ]

                for r in range(dcp_size):
                    self.assertFalse(torch.isnan(actuals[r]).any())
                    self.assertTrue(
                        torch.equal(actuals[r][1], torch.zeros_like(actuals[r][1]))
                    )
                    torch.testing.assert_close(
                        actuals[r], expected[r], atol=1e-2, rtol=1e-2
                    )


if __name__ == "__main__":
    unittest.main()
