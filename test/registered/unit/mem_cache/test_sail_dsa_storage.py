"""CPU contracts for SAIL DSA request sizing, hybrid PD and staging rollback."""

from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.utils import dsa_seed_backend_enabled
from sglang.srt.hardware_backend.sail.dsa_storage import (
    dsa_request_table_bytes,
    init_dcp_pack_buffers,
    register_staging_memory,
)
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, HybridLinearKVPool
from sglang.srt.mem_cache.static_kv_storage import _static_state_entries
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestSailDSAStorage(CustomTestCase):
    def test_request_table_uses_final_concurrency_policy_and_extra_rows(self):
        config = Mock()
        config.model_config.context_len = 256
        config.resolve_max_num_reqs.return_value = 8
        config._req_pool_rows.side_effect = lambda requests: requests
        config._req_pool_pre_alloc_size.return_value = 3
        with patch(
            "sglang.srt.mem_cache.allocation_sizing.get_req_to_token_row_width",
            return_value=265,
        ) as width:
            self.assertEqual(
                dsa_request_table_bytes(config, 4096), (8 + 3 + 1) * 265 * 4
            )
        width.assert_called_once_with(256)
        config.resolve_max_num_reqs.assert_called_once_with(4096)

    def test_hybrid_and_plain_draft_layer_ids(self):
        def index_pool(ptrs):
            pool = Mock(
                spec=DSATokenToKVPool,
                layer_num=len(ptrs),
                index_k_fp4=False,
                layer_shard_enabled=False,
                request_tail_cache=None,
            )
            pool.get_state_buf_infos.return_value = (
                ptrs,
                [4096] * len(ptrs),
                [256] * len(ptrs),
            )
            pool.get_compress_tail_buf_infos.return_value = ([], [], [])
            return pool

        target_pool = index_pool([10, 11])
        target = SimpleNamespace(
            use_dsa=True,
            full_kv_pool=target_pool,
            layer_router=SimpleNamespace(
                sub_pool=lambda kind: None, wrapped_view=lambda: target_pool
            ),
            get_state_buf_infos=lambda: ([1], [8], [8]),
            get_state_layer_ids=lambda: [0],
            get_kv_layer_ids=lambda: [2, 5],
        )
        draft = index_pool([20, 21])
        hybrid = Mock(spec=HybridLinearKVPool, use_dsa=True, full_kv_pool=draft)

        def dsa_region(pool, total):
            states = _static_state_entries(
                target,
                draft_token_to_kv_pool=pool,
                total_kv_layers=total,
                state_pool=None,
            )
            return next(
                states.regions[entry.sub_pool]
                for entry in states.wire_entries
                if entry.state_type == StateType.DSA
            )

        with override_platform(is_sail=True):
            for pool in (draft, hybrid):
                with self.subTest(pool=pool):
                    region = dsa_region(pool, 8)
                    self.assertEqual(region.ptrs, (10, 11, 20, 21))
                    self.assertEqual(region.layer_ids, (2, 5, 8, 9))
            self.assertEqual(dsa_region(None, None).layer_ids, (2, 5))
            with self.assertRaisesRegex(ValueError, "total_kv_layers"):
                dsa_region(hybrid, None)
        with override_platform(is_sail=False):
            self.assertEqual(dsa_region(hybrid, None).layer_ids, ())

    def test_failed_pack_registration_preserves_existing_staging(self):
        manager = Mock()
        manager._staging_keys = {10: "existing"}
        manager.transport.register.side_effect = [None, RuntimeError("registration")]

        def allocate(dcp_size, include_draft):
            for ptr, key in ((11, "first"), (12, "failed")):
                register_staging_memory(manager, key, ptr, 1024)
                manager._staging_keys[ptr] = key

        manager._init_dcp_pack_buffers_once.side_effect = allocate
        self.assertIn("registration", init_dcp_pack_buffers(manager, 2))
        manager._init_dcp_pack_buffers_once.assert_called_once_with(
            2, include_draft=True
        )
        self.assertEqual(manager._staging_keys, {10: "existing"})
        self.assertEqual(
            manager.transport.deregister.call_args_list,
            [call(["failed"]), call(["first"])],
        )

    def test_seed_backend_restrictions_are_sail_only(self):
        spec = SimpleNamespace(
            speculative_draft_attention_backend=None,
            speculative_attention_mode="prefill",
        )
        with (
            patch("sglang.srt.disaggregation.utils.get_spec", return_value=spec),
            patch(
                "sglang.srt.disaggregation.utils.attention_backends",
                return_value=("flashmla", "dsa"),
            ) as backends,
        ):
            with override_platform(is_sail=False):
                self.assertTrue(dsa_seed_backend_enabled())
                backends.assert_not_called()
            with override_platform(is_sail=True):
                self.assertFalse(dsa_seed_backend_enabled())
                spec.speculative_attention_mode = "decode"
                self.assertTrue(dsa_seed_backend_enabled())


if __name__ == "__main__":
    import unittest

    unittest.main()
