"""Unit tests for hybrid EP x DWDP (DP_k x EP_m x DWDP_k) layout and hooks."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.arg_groups import mega_moe_hook, parallel_hook
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.utils import (
    cal_padded_tokens,
    dsa_cache_seqlens_may_be_padded,
)
from sglang.srt.layers.communication.kda_dwdp.layout import shard_group_layout
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _dwdp_server_args(
    *,
    tp_size: int = 8,
    dwdp_size: int = 2,
    moe_a2a_backend: str = "none",
    disaggregation_mode: str = "prefill",
):
    return SimpleNamespace(
        tp_size=tp_size,
        dwdp_size=dwdp_size,
        disaggregation_mode=disaggregation_mode,
        enable_eplb=False,
        speculative_algorithm=None,
        pp_size=1,
        enable_two_batch_overlap=False,
        moe_a2a_backend=moe_a2a_backend,
        attn_dp_size=1,
        dp_size=1,
        ep_size=1,
        moe_dp_size=1,
        moe_dense_tp_size=None,
        enable_dp_attention_local_control_broadcast=False,
        enable_dp_lm_head=False,
        disable_cuda_graph=False,
    )


def _apply_resolution(sa, _source, **kwargs):
    for k, v in kwargs.items():
        setattr(sa, k, v)


class TestHybridEpDwdp(CustomTestCase):
    def test_handle_dwdp_hybrid_none_and_megamoe(self):
        prev_skip = envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.get()
        try:
            # Hybrid DP2 x EP4 x DWDP2 without MegaMoE
            sa = _dwdp_server_args(tp_size=8, dwdp_size=2, moe_a2a_backend="none")
            with (
                patch.object(parallel_hook, "resolving_view", side_effect=lambda x: x),
                patch.object(
                    parallel_hook, "declare_resolution", side_effect=_apply_resolution
                ),
            ):
                parallel_hook.handle_dwdp(sa)
            self.assertEqual(sa.attn_dp_size, 2)
            self.assertEqual(sa.ep_size, 8)
            self.assertEqual(sa.moe_a2a_backend, "none")
            self.assertIsNone(sa.moe_dense_tp_size)
            self.assertTrue(sa.enable_dp_lm_head)
            self.assertTrue(sa.disable_cuda_graph)

            # Hybrid DP2 x EP4 x DWDP2 with intra-tray MegaMoE
            sa_mega = _dwdp_server_args(
                tp_size=8, dwdp_size=2, moe_a2a_backend="megamoe"
            )
            with (
                patch.object(parallel_hook, "resolving_view", side_effect=lambda x: x),
                patch.object(
                    parallel_hook, "declare_resolution", side_effect=_apply_resolution
                ),
            ):
                parallel_hook.handle_dwdp(sa_mega)
            self.assertEqual(sa_mega.attn_dp_size, 2)
            self.assertEqual(sa_mega.ep_size, 8)
            self.assertEqual(sa_mega.moe_a2a_backend, "megamoe")

            # Full DWDP8 (local_ep_size == 1) forces moe_a2a_backend="none" & moe_dense_tp_size=1
            sa_full = _dwdp_server_args(
                tp_size=8, dwdp_size=8, moe_a2a_backend="megamoe"
            )
            with (
                patch.object(parallel_hook, "resolving_view", side_effect=lambda x: x),
                patch.object(
                    parallel_hook, "declare_resolution", side_effect=_apply_resolution
                ),
            ):
                parallel_hook.handle_dwdp(sa_full)
            self.assertEqual(sa_full.moe_a2a_backend, "none")
            self.assertEqual(sa_full.moe_dense_tp_size, 1)

            # Non-dividing dwdp_size is rejected
            sa_bad = _dwdp_server_args(tp_size=8, dwdp_size=3)
            with (
                patch.object(parallel_hook, "resolving_view", side_effect=lambda x: x),
                patch.object(
                    parallel_hook, "declare_resolution", side_effect=_apply_resolution
                ),
                pytest.raises(AssertionError, match="must divide tp_size"),
            ):
                parallel_hook.handle_dwdp(sa_bad)
        finally:
            envs.SGLANG_SCHEDULER_SKIP_ALL_GATHER.set(prev_skip)

    def test_hybrid_expert_storage_rank_contiguous_subgroups(self):
        # Verify that for both DP2 x EP4 x DWDP2 and DP4 x EP2 x DWDP4,
        # each DWDP subgroup collects a contiguous [local_ep * E_g, (local_ep+1) * E_g)
        # expert slice and all tp_size ranks form a bijection over [0, tp_size).
        num_experts = 896
        for tp_size, dwdp_size in ((8, 2), (8, 4)):
            local_ep_size = tp_size // dwdp_size
            e_per_rank = num_experts // tp_size
            e_per_group = num_experts // local_ep_size
            all_storage_ranks = set()
            members_list, _, _ = shard_group_layout(
                list(range(tp_size)), local_ep_size, dwdp_size, 0
            )
            self.assertEqual(len(members_list), local_ep_size)
            for local_ep_rank, members in enumerate(members_list):
                covered = []
                for dp_rank, global_rank in enumerate(members):
                    attn_dp_rank = global_rank // local_ep_size
                    attn_tp_rank = global_rank % local_ep_size
                    self.assertEqual(attn_dp_rank, dp_rank)
                    self.assertEqual(attn_tp_rank, local_ep_rank)
                    storage_rank = attn_tp_rank * dwdp_size + attn_dp_rank
                    all_storage_ranks.add(storage_rank)
                    start = storage_rank * e_per_rank
                    covered.extend(range(start, start + e_per_rank))
                self.assertEqual(
                    covered,
                    list(
                        range(
                            local_ep_rank * e_per_group,
                            (local_ep_rank + 1) * e_per_group,
                        )
                    ),
                )
            self.assertEqual(all_storage_ranks, set(range(tp_size)))

    def test_validate_mega_moe_token_budget_hybrid_sp_rows(self):
        cfg = SimpleNamespace(
            moe_a2a_backend="megamoe",
            disaggregation_mode="prefill",
            pp_size=1,
            enable_dynamic_chunking=False,
            chunked_prefill_size=16384,
            max_prefill_tokens=16384,
            cuda_graph_config=None,
            ep_size=8,
            tp_size=8,
            attn_dp_size=2,
            attn_cp_size=1,
            dwdp_size=2,
            enable_prefill_cp=False,
        )
        with (
            patch.object(mega_moe_hook, "resolving_view", side_effect=lambda x: x),
            patch.object(
                mega_moe_hook,
                "get_platform",
                return_value=SimpleNamespace(is_hip=False),
            ),
            patch.object(mega_moe_hook, "attn_dp_enabled_of", return_value=True),
        ):
            # Per-rank SP rows = 16384 / 4 = 4096 -> fits 4096, fails 2048.
            with patch.object(
                envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK,
                "get",
                return_value=4096,
            ):
                mega_moe_hook.validate_mega_moe_token_budget(
                    cfg, "KimiK31ForConditionalGeneration"
                )
            with (
                patch.object(
                    envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK,
                    "get",
                    return_value=2048,
                ),
                pytest.raises(ValueError, match="required_per_rank=4096"),
            ):
                mega_moe_hook.validate_mega_moe_token_budget(
                    cfg, "KimiK31ForConditionalGeneration"
                )

    def test_dsa_cache_seqlens_padding_hybrid_dwdp(self):
        hybrid_par = SimpleNamespace(
            attn_cp_size=1,
            dwdp_size=2,
            attn_tp_size=4,
        )
        padded_batch = SimpleNamespace(
            global_num_tokens_cpu=None,
            _original_num_tokens=16331,
            input_ids=torch.zeros(16332, dtype=torch.int32),
        )
        unpadded_batch = SimpleNamespace(
            global_num_tokens_cpu=None,
            _original_num_tokens=None,
            input_ids=torch.zeros(16384, dtype=torch.int32),
        )
        with (
            patch(
                "sglang.srt.layers.attention.dsa.utils.get_parallel",
                return_value=hybrid_par,
            ),
            patch(
                "sglang.srt.layers.attention.dsa.utils.can_dsa_prefill_cp_interleave",
                return_value=False,
            ),
            patch(
                "sglang.srt.layers.cp.utils.is_cp_active",
                return_value=False,
            ),
        ):
            self.assertTrue(dsa_cache_seqlens_may_be_padded(padded_batch))
            self.assertFalse(dsa_cache_seqlens_may_be_padded(unpadded_batch))
            self.assertEqual(cal_padded_tokens(padded_batch), 16332)


if __name__ == "__main__":
    import unittest

    unittest.main()
