"""Unit tests for reserving DFLASH draft KV ring budget only on the last PP rank."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.mem_cache import kv_cache_configurator as kcc
from sglang.srt.speculative import dflash_draft_ring
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDFlashDraftRingPPBudget(CustomTestCase):
    def _make_configurator(self, *, is_draft_worker: bool = False):
        cfg = kcc.KVCacheConfigurator.__new__(kcc.KVCacheConfigurator)
        cfg.is_draft_worker = is_draft_worker
        cfg.attn_dp_size = 1
        cfg.dflash_draft_loc_space_scale = 1
        cfg.dflash_draft_cell_size_per_token = 5 * 576 * 2
        cfg.spec_aux_config = SimpleNamespace(
            draft_model_config=SimpleNamespace(
                hf_config={
                    "architectures": ["DFlashDraftModel"],
                    "num_hidden_layers": 5,
                    "dflash_config": {"attention_mode": "mla"},
                    "layer_types": ["sliding_attention"] * 5,
                    "sliding_window": 1024,
                }
            )
        )
        return cfg

    def test_dflash_draft_kv_ring_bytes_charged_only_on_last_pp_rank(self):
        cfg = self._make_configurator()
        spec = SimpleNamespace(
            speculative_dflash_draft_kv_ring=True,
            speculative_num_draft_tokens=8,
        )
        sched = SimpleNamespace(max_running_requests=32, page_size=64)

        with (
            patch.object(kcc, "get_spec", return_value=spec),
            patch.object(dflash_draft_ring, "get_spec", return_value=spec),
            patch.object(
                dflash_draft_ring,
                "get_parallel",
                return_value=SimpleNamespace(attn_dcp_size=1),
            ),
            patch.object(kcc, "get_schedule", return_value=sched),
            patch.object(kcc.KVCacheConfigurator, "_req_pool_rows", lambda _self, n: n),
            patch.object(
                kcc.KVCacheConfigurator, "_req_pool_pre_alloc_size", lambda _self: 0
            ),
        ):
            # Non-last PP ranks do not host the draft worker -> 0 bytes reserved.
            cfg.pp_group = SimpleNamespace(is_last_rank=False)
            self.assertEqual(cfg._dflash_draft_kv_ring_bytes(), 0)

            # Last PP rank (and PP=1) hosts the draft worker -> full ring bytes reserved.
            cfg.pp_group = SimpleNamespace(is_last_rank=True)
            last_rank_bytes = cfg._dflash_draft_kv_ring_bytes()
            self.assertGreater(last_rank_bytes, 0)

            # When pp_group is unset, default to preserving full ring reservation.
            cfg.pp_group = None
            self.assertEqual(cfg._dflash_draft_kv_ring_bytes(), last_rank_bytes)

            # Draft worker itself never double-charges the target worker ring budget.
            draft_cfg = self._make_configurator(is_draft_worker=True)
            draft_cfg.pp_group = SimpleNamespace(is_last_rank=True)
            self.assertEqual(draft_cfg._dflash_draft_kv_ring_bytes(), 0)


if __name__ == "__main__":
    unittest.main()
