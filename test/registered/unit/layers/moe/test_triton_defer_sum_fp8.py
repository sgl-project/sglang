"""GPU numerical equivalence tests for Triton BF16 and FP8 W8A8 ``defer_sum=True``."""

from __future__ import annotations

import os
import socket
import unittest

import torch

from sglang.srt.distributed.parallel_state import (
    init_distributed_environment,
    initialize_model_parallel,
    model_parallel_is_initialized,
)
from sglang.srt.layers.layer_boundary.fusions.moe_finalize import MoeDeferredFinalize
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
    fused_experts,
    moe_combine_topk,
)
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase, publish_build_topology

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def _quantize_block_fp8(weight: torch.Tensor, block_n: int = 128, block_k: int = 128):
    """Block-wise FP8 E4M3 quantization matching DeepSeek/GLM-4 block_shape=[128, 128]."""
    e, n, k = weight.shape
    assert n % block_n == 0 and k % block_k == 0
    w_blocks = weight.float().view(e, n // block_n, block_n, k // block_k, block_k)
    amax = w_blocks.abs().amax(dim=(2, 4)).clamp(min=1e-12)
    scale = (amax / 448.0).to(torch.float32)
    q = (
        (w_blocks / scale[:, :, None, :, None])
        .clamp(-448.0, 448.0)
        .to(torch.float8_e4m3fn)
        .view(e, n, k)
    )
    return q.contiguous(), scale.contiguous()


class TestTritonDeferSumFP8(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is not available")
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        if not torch.distributed.is_initialized():
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
            os.environ.setdefault("MASTER_PORT", str(port))
            os.environ.setdefault("RANK", "0")
            os.environ.setdefault("WORLD_SIZE", "1")
            os.environ.setdefault("LOCAL_RANK", "0")
            init_distributed_environment(
                world_size=1, rank=0, local_rank=0, backend="gloo"
            )
        if not model_parallel_is_initialized():
            publish_build_topology(tp_size=1, ep_size=1, pp_size=1)
            initialize_model_parallel(backend="gloo")

    def _make_routing(
        self,
        num_tokens: int,
        top_k: int,
        num_local_experts: int,
        *,
        drop_some: bool,
    ) -> StandardTopKOutput:
        g = torch.Generator(device="cuda").manual_seed(101 + num_tokens)
        topk_ids = torch.randint(
            0, num_local_experts, (num_tokens, top_k), device="cuda", generator=g
        ).to(torch.int32)
        if drop_some:
            # Simulate EP-filtered non-local experts (-1 slots must zero out in cache3).
            topk_ids[:, ::3] = -1
        raw_w = torch.rand((num_tokens, top_k), device="cuda", generator=g)
        topk_weights = (raw_w / raw_w.sum(dim=-1, keepdim=True)).to(torch.float32)
        return StandardTopKOutput(
            topk_weights=topk_weights, topk_ids=topk_ids, router_logits=None
        )

    def test_bf16_defer_sum_matches_unfused(self):
        torch.manual_seed(7)
        num_local_experts, hidden_size, inter_size = 8, 512, 256
        top_k = 4
        w1 = (
            torch.randn(
                num_local_experts,
                2 * inter_size,
                hidden_size,
                device="cuda",
                dtype=torch.bfloat16,
            )
            * 0.05
        )
        w2 = (
            torch.randn(
                num_local_experts,
                hidden_size,
                inter_size,
                device="cuda",
                dtype=torch.bfloat16,
            )
            * 0.05
        )

        for num_tokens in (1, 16, 48):
            for routed_scale in (1.0, 2.5):
                for drop_some in (False, True):
                    with self.subTest(
                        num_tokens=num_tokens,
                        routed_scale=routed_scale,
                        drop_some=drop_some,
                    ):
                        x = torch.randn(
                            num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16
                        )
                        topk = self._make_routing(
                            num_tokens,
                            top_k,
                            num_local_experts,
                            drop_some=drop_some,
                        )
                        cfg = MoeRunnerConfig(
                            num_experts=num_local_experts * (2 if drop_some else 1),
                            num_local_experts=num_local_experts,
                            inplace=False,
                            routed_scaling_factor=routed_scale,
                        )
                        ref = fused_experts(
                            x, w1, w2, topk, moe_runner_config=cfg, defer_sum=False
                        )
                        partial = fused_experts(
                            x, w1, w2, topk, moe_runner_config=cfg, defer_sum=True
                        )
                        self.assertEqual(
                            partial.shape, (num_tokens, top_k, hidden_size)
                        )
                        self.assertEqual(partial.dtype, torch.bfloat16)

                        # Direct moe_combine_topk matches unfused exactly.
                        combined = moe_combine_topk(
                            intermediate_cache3=partial,
                            out_hidden_states=torch.empty_like(x),
                            routed_scaling_factor=routed_scale,
                            no_combine=False,
                            use_fused_moe_sum_all_reduce=False,
                            _use_intermediate=True,
                        )
                        torch.testing.assert_close(combined, ref, rtol=1e-2, atol=1e-2)

                        # MoeDeferredFinalize.from_topk_sum fallback matches unfused + shared.
                        shared = torch.randn_like(x)
                        handoff = MoeDeferredFinalize.from_topk_sum(
                            partial,
                            routed_scaling_factor=routed_scale,
                            shared_output=shared,
                            reduce=lambda t: t,
                        )
                        torch.testing.assert_close(
                            handoff.finish(), ref + shared, rtol=1e-2, atol=1e-2
                        )

    def test_fp8_w8a8_block_quant_defer_sum_matches_unfused(self):
        torch.manual_seed(11)
        num_local_experts, hidden_size, inter_size = 8, 512, 256
        top_k = 4
        block_shape = [128, 128]
        w1_bf16 = (
            torch.randn(
                num_local_experts,
                2 * inter_size,
                hidden_size,
                device="cuda",
                dtype=torch.bfloat16,
            )
            * 0.05
        )
        w2_bf16 = (
            torch.randn(
                num_local_experts,
                hidden_size,
                inter_size,
                device="cuda",
                dtype=torch.bfloat16,
            )
            * 0.05
        )
        w1_q, w1_scale = _quantize_block_fp8(w1_bf16, *block_shape)
        w2_q, w2_scale = _quantize_block_fp8(w2_bf16, *block_shape)

        for num_tokens in (1, 16, 48):
            for routed_scale in (1.0, 2.5):
                for drop_some in (False, True):
                    with self.subTest(
                        num_tokens=num_tokens,
                        routed_scale=routed_scale,
                        drop_some=drop_some,
                    ):
                        x = torch.randn(
                            num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16
                        )
                        topk = self._make_routing(
                            num_tokens,
                            top_k,
                            num_local_experts,
                            drop_some=drop_some,
                        )
                        cfg = MoeRunnerConfig(
                            num_experts=num_local_experts * (2 if drop_some else 1),
                            num_local_experts=num_local_experts,
                            inplace=False,
                            routed_scaling_factor=routed_scale,
                        )
                        ref = fused_experts(
                            x,
                            w1_q,
                            w2_q,
                            topk,
                            moe_runner_config=cfg,
                            use_fp8_w8a8=True,
                            w1_scale=w1_scale,
                            w2_scale=w2_scale,
                            block_shape=block_shape,
                            defer_sum=False,
                        )
                        partial = fused_experts(
                            x,
                            w1_q,
                            w2_q,
                            topk,
                            moe_runner_config=cfg,
                            use_fp8_w8a8=True,
                            w1_scale=w1_scale,
                            w2_scale=w2_scale,
                            block_shape=block_shape,
                            defer_sum=True,
                        )
                        self.assertEqual(
                            partial.shape, (num_tokens, top_k, hidden_size)
                        )
                        self.assertEqual(partial.dtype, torch.bfloat16)

                        # Dropped expert slots must remain exactly zero.
                        if drop_some:
                            dropped = topk.topk_ids < 0
                            self.assertTrue(
                                torch.all(partial[dropped] == 0).item(),
                                "inactive EP slots in deferred partial must be zero",
                            )

                        combined = moe_combine_topk(
                            intermediate_cache3=partial,
                            out_hidden_states=torch.empty_like(x),
                            routed_scaling_factor=routed_scale,
                            no_combine=False,
                            use_fused_moe_sum_all_reduce=False,
                            _use_intermediate=True,
                        )
                        torch.testing.assert_close(combined, ref, rtol=1e-2, atol=1e-2)

                        shared = torch.randn_like(x)
                        handoff = MoeDeferredFinalize.from_topk_sum(
                            partial,
                            routed_scaling_factor=routed_scale,
                            shared_output=shared,
                            reduce=lambda t: t,
                        )
                        torch.testing.assert_close(
                            handoff.finish(), ref + shared, rtol=1e-2, atol=1e-2
                        )


if __name__ == "__main__":
    unittest.main()
