"""The standard dispatcher must translate per-rank fused shared-slot ids.

DeepEP-class backends (including MegaMoE) with fused shared experts route
the shared expert as slot ``L`` of each rank's local expert block, so the
router emits rank-major ids ``r * (L + S) + j`` (see
``remap_topk_for_per_rank_shared_slots``).  The ``StandardDispatcher``
serves every batch that leaves the mega path — the above-cap fallback on
``moe_a2a_backend=megamoe`` — and its local mapping must agree with that
layout.  The pre-fix mapping translated contiguous routed blocks
``r * L .. (r+1) * L`` plus a single global tail slot, so 7 of 8 ranks'
shared columns (ids ``r * 33 + 32``, ``r > 0``) landed outside every
rank's block and were silently dropped, while the global tail id aliased
rank 0's routed slot.
"""

from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.moe.token_dispatcher import standard
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

# DSV4-shaped: 8 ranks x 32 routed + 1 shared slot per rank = 264 ids, 33 local.
EP_SIZE = 8
NUM_ROUTED = 256
NUM_FUSED_SHARED = 1
NUM_EXPERTS = NUM_ROUTED + EP_SIZE * NUM_FUSED_SHARED
NUM_LOCAL_EXPERTS = NUM_ROUTED // EP_SIZE + NUM_FUSED_SHARED


def _dispatcher(moe_ep_rank: int) -> "standard.StandardDispatcher":
    """Build a megamoe-configured dispatcher the way the layer would."""
    with patch.object(standard, "get_device", lambda: "cpu"), patch.object(
        standard,
        "get_lora",
        lambda: SimpleNamespace(enable_lora=False, lora_paths=None),
    ):
        with (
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
            dispatcher = standard.StandardDispatcher(
                SimpleNamespace(
                    num_experts=NUM_EXPERTS,
                    num_local_experts=NUM_LOCAL_EXPERTS,
                    num_fused_shared_experts=NUM_FUSED_SHARED,
                    top_k=7,
                    runner_backend=MoeRunnerBackend.TRITON,
                    routed_scaling_act="none",
                    no_combine=False,
                    num_token_non_padded=None,
                    inplace_shared_experts=False,
                )
            )
            dispatcher.prebuild()
            return dispatcher


def _mapping(moe_ep_rank: int) -> torch.Tensor:
    return _dispatcher(moe_ep_rank).local_expert_mapping


class TestPerRankSharedSlotMapping(CustomTestCase):
    def test_every_rank_maps_its_own_shared_slot(self):
        """ids r*33+32 must land on local slot 32 on their home rank."""
        for rank in range(EP_SIZE):
            with self.subTest(moe_ep_rank=rank):
                mapping = _mapping(rank)
                shared_id = rank * NUM_LOCAL_EXPERTS + 32
                self.assertEqual(int(mapping[shared_id]), 32)

    def test_foreign_shared_slots_are_dropped_not_aliased(self):
        """A remote rank's shared id must be -1 everywhere, never a slot."""
        for rank in range(EP_SIZE):
            mapping = _mapping(rank)
            for other in range(EP_SIZE):
                if other == rank:
                    continue
                with self.subTest(home=rank, foreign=other):
                    foreign_shared = other * NUM_LOCAL_EXPERTS + 32
                    self.assertEqual(int(mapping[foreign_shared]), -1)

    def test_routed_block_still_maps_contiguously(self):
        """Each rank's own routed ids r*33..r*33+31 map to local 0..31."""
        for rank in (0, 3, 7):
            mapping = _mapping(rank)
            base = rank * NUM_LOCAL_EXPERTS
            expected = torch.arange(0, 32, dtype=torch.int32)
            self.assertTrue(
                torch.equal(mapping[base : base + 32], expected),
                f"rank {rank} routed block mis-mapped: {mapping[base : base + 32]}",
            )

    def test_unfused_layout_is_unchanged(self):
        """Without fused shared experts the contiguous layout must stay."""
        with (
            get_context().override_server_args(model_path="dummy", device="cpu"),
            get_flags().moe.override(
                a2a_backend=MoeA2ABackend.MEGAMOE,
                runner_backend=MoeRunnerBackend.AUTO,
            ),
            get_parallel().override(
                tp_size=EP_SIZE,
                tp_rank=2,
                attn_tp_size=EP_SIZE,
                attn_tp_rank=2,
                moe_ep_size=EP_SIZE,
                moe_ep_rank=2,
                moe_tp_size=1,
                moe_tp_rank=0,
            ),
        ):
            dispatcher = standard.StandardDispatcher(
                SimpleNamespace(
                    num_experts=NUM_ROUTED,
                    num_local_experts=NUM_ROUTED // EP_SIZE,
                    num_fused_shared_experts=0,
                    top_k=7,
                    runner_backend=MoeRunnerBackend.TRITON,
                    routed_scaling_act="none",
                    no_combine=False,
                    num_token_non_padded=None,
                    inplace_shared_experts=False,
                )
            )
            dispatcher.prebuild()
        mapping = dispatcher.local_expert_mapping
        self.assertEqual(int(mapping[64]), 0)
        self.assertEqual(int(mapping[65]), 1)
        self.assertEqual(int(mapping[32]), -1)


class TestPerRankSharedSlotDispatch(CustomTestCase):
    """End-to-end through dispatch(): remapped ids must survive translation."""

    def _dispatch_ids(self, dispatcher, topk_ids):
        topk_output = StandardTopKOutput(
            topk_weights=torch.ones(topk_ids.shape, dtype=torch.float32),
            topk_ids=topk_ids,
            router_logits=torch.zeros(topk_ids.shape[0], NUM_EXPERTS),
        )
        hidden_states = torch.zeros(topk_ids.shape[0], 16)
        return dispatcher.dispatch(hidden_states, topk_output).topk_output.topk_ids

    def test_shared_column_survives_dispatch_on_every_home_rank(self):
        for rank in (0, 3, 7):
            with self.subTest(moe_ep_rank=rank):
                dispatcher = _dispatcher(rank)
                with patch.object(standard, "get_device", lambda: "cpu"), patch.object(
                    standard,
                    "get_lora",
                    lambda: SimpleNamespace(enable_lora=False, lora_paths=None),
                ):
                    base = rank * NUM_LOCAL_EXPERTS
                    topk_ids = torch.tensor(
                        [[base, base + 31, base + 32]], dtype=torch.int32
                    )
                    local_ids = self._dispatch_ids(dispatcher, topk_ids)
                    self.assertEqual(local_ids.tolist(), [[0, 31, 32]])

    def test_foreign_shared_id_is_dropped_in_dispatch(self):
        dispatcher = _dispatcher(1)
        with patch.object(standard, "get_device", lambda: "cpu"), patch.object(
            standard,
            "get_lora",
            lambda: SimpleNamespace(enable_lora=False, lora_paths=None),
        ):
            # rank 0's shared id 32 must NOT alias any rank-1 slot, and
            # rank 0's routed id 0 must not map into rank 1 either
            # (rank 1's own ids start at 33 = 1 * 33 + 0).
            topk_ids = torch.tensor([[32, 0]], dtype=torch.int32)
            local_ids = self._dispatch_ids(dispatcher, topk_ids)
            self.assertEqual(local_ids.tolist(), [[-1, -1]])
            # ... while rank 1's own first routed id does map.
            topk_ids = torch.tensor([[33]], dtype=torch.int32)
            local_ids = self._dispatch_ids(dispatcher, topk_ids)
            self.assertEqual(local_ids.tolist(), [[0]])
