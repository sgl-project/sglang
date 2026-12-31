"""Every rank's shared expert must keep its own local slot after fallback.

Other ranks' fused shared experts must not alias local routed experts, and
unfused deployments must retain their routed/global-shared mapping.
"""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
from sglang.srt.layers.moe.topk import (
    StandardTopKOutput,
    TopKConfig,
    remap_topk_for_per_rank_shared_slots,
)
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

EP_SIZE = 8
LOCAL_ROUTED = 32
LOCAL_SHARED = 1
LOCAL_EXPERTS = LOCAL_ROUTED + LOCAL_SHARED


def _dispatcher(moe_ep_rank: int, *, num_fused_shared: int = LOCAL_SHARED):
    num_local = LOCAL_ROUTED + num_fused_shared
    with (
        patch(
            "sglang.srt.layers.moe.token_dispatcher.standard.get_device",
            return_value="cpu",
        ),
        get_context().override_server_args(model_path="dummy", device="cpu"),
        get_flags().moe.override(
            a2a_backend=MoeA2ABackend.MEGAMOE,
            runner_backend=MoeRunnerBackend.AUTO,
        ),
        get_parallel().override(
            tp_size=EP_SIZE,
            tp_rank=moe_ep_rank,
            attn_tp_size=EP_SIZE,
            attn_tp_rank=moe_ep_rank,
            moe_ep_size=EP_SIZE,
            moe_ep_rank=moe_ep_rank,
            moe_tp_size=1,
            moe_tp_rank=0,
        ),
    ):
        dispatcher = StandardDispatcher(
            MoeRunnerConfig(
                num_experts=EP_SIZE * num_local,
                num_local_experts=num_local,
                num_fused_shared_experts=num_fused_shared,
                runner_backend=MoeRunnerBackend.TRITON,
            )
        )
        dispatcher.prebuild()
    return dispatcher


class TestPerRankSharedSlotMapping(CustomTestCase):
    def test_router_and_dispatcher_agree_on_every_rank(self):
        """The router's owned IDs reach local slots; other IDs are dropped."""
        ids = torch.arange(EP_SIZE * LOCAL_ROUTED, dtype=torch.int32).reshape(2, -1)
        with get_parallel().override(moe_ep_size=EP_SIZE, moe_ep_rank=0):
            remapped_ids, weights = remap_topk_for_per_rank_shared_slots(
                ids,
                torch.ones_like(ids, dtype=torch.float32),
                LOCAL_SHARED,
                EP_SIZE * LOCAL_ROUTED,
                TopKConfig(top_k=ids.shape[1] + LOCAL_SHARED),
            )
        for rank in range(EP_SIZE):
            with (
                self.subTest(moe_ep_rank=rank),
                get_parallel().override(moe_ep_size=EP_SIZE, moe_ep_rank=rank),
            ):
                dispatcher = _dispatcher(rank)
                base = rank * LOCAL_EXPERTS
                expected = remapped_ids - base
                expected[(remapped_ids // LOCAL_EXPERTS) != rank] = -1
                actual = dispatcher.dispatch(
                    torch.ones((ids.shape[0], 4)),
                    StandardTopKOutput(weights, remapped_ids, router_logits=None),
                ).topk_output.topk_ids
                self.assertTrue(torch.equal(actual, expected))

    def test_unfused_layout_is_unchanged(self):
        for rank in (0, EP_SIZE - 1):
            with self.subTest(moe_ep_rank=rank):
                mapping = _dispatcher(rank, num_fused_shared=0).local_expert_mapping
                expected = torch.full((EP_SIZE * LOCAL_ROUTED,), -1, dtype=torch.int32)
                expected[rank * LOCAL_ROUTED : (rank + 1) * LOCAL_ROUTED] = (
                    torch.arange(LOCAL_ROUTED, dtype=torch.int32)
                )
                self.assertTrue(torch.equal(mapping, expected))


if __name__ == "__main__":
    unittest.main()
