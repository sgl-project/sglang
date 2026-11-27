import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=13, suite="base-a-test-cpu")


def _pp_mgr(start, end, ratios):
    mgr = object.__new__(CommonKVManager)
    mgr.kv_args = SimpleNamespace(
        prefill_start_layer=start,
        prefill_end_layer=end,
        mla_compression_ratios=ratios,
    )
    return mgr


class TestDSV4UnifiedFp8PpSlice(CustomTestCase):
    RATIOS = [4, 4, 128, 4]
    # kv_data groups: 2*c4 + c128 bf16, 3*c4 + 2*c128 under the fp8 two-pool
    BF16_KV_LEN = 7
    FP8_KV_LEN = 11

    def test_layout_mismatch_preserves_the_relevant_configuration_hint(self):
        manager = object.__new__(CommonKVManager)
        manager.kv_args = SimpleNamespace(page_size=1, state_types=[])
        manager.prefill_info_table = {}
        response = Mock(status_code=200)
        for local, remote, hint in (
            ("v4", "v41", "--dsv4-attn-backend and SGLANG_DSV4_KV_LAYOUT"),
            ("mha-nhd-origins-v1", None, "same KV representation and token metadata"),
            (None, "mha-nhd-origins-v1", "same KV representation and token metadata"),
            (
                "mha-unified-origins-v1",
                None,
                "same KV representation and token metadata",
            ),
            (
                None,
                "mha-unified-origins-v1",
                "same KV representation and token metadata",
            ),
            (
                "mha-unified-origins-v1",
                "mha-nhd-origins-v1",
                "same KV representation and token metadata",
            ),
        ):
            manager.kv_layout = local
            response.json.return_value = dict(
                attn_tp_size=1,
                attn_cp_size=1,
                dp_size=1,
                pp_size=1,
                page_size=1,
                kv_cache_dtype=None,
                kv_layout=remote,
                follow_bootstrap_room=True,
            )
            with (
                self.subTest(local=local, remote=remote),
                patch(
                    "sglang.srt.disaggregation.common.conn.requests.get",
                    return_value=response,
                ),
                self.assertRaisesRegex(RuntimeError, hint),
            ):
                manager.try_ensure_parallel_info("prefill:8998")

    def _slice(self, dst, start, end, state_type=None, src=None):
        mgr = _pp_mgr(start, end, self.RATIOS)
        if src is None:
            src = list(range(100, 100 + 8))
        return mgr._mla_slice_ptrs_for_pp(src, dst, self.RATIOS, state_type)

    def test_mixed_fp8_and_bf16_peers_are_rejected(self):
        cases = (
            (None, self.BF16_KV_LEN, self.FP8_KV_LEN),
            (None, self.FP8_KV_LEN, self.BF16_KV_LEN),
            (StateType.SWA_RING, len(self.RATIOS), 2 * len(self.RATIOS)),
            (StateType.SWA_RING, 2 * len(self.RATIOS), len(self.RATIOS)),
        )
        for state_type, src_len, dst_len in cases:
            with self.subTest(state_type=state_type, src_len=src_len):
                with self.assertRaisesRegex(ValueError, "SGLANG_DSV4_UNIFIED_KV_FP8"):
                    self._slice(
                        list(range(dst_len)),
                        1,
                        3,
                        state_type,
                        src=list(range(100, 100 + src_len)),
                    )


class TestMonitorOriginParallelInfo(CustomTestCase):
    def test_origins_require_matching_attention_tp(self):
        for layout, prefill_tp, decode_tp in (
            ("mha-nhd-origins-v1", 2, 4),
            ("mha-nhd-origins-v1", 4, 2),
            ("mha-nhd-origins-v1", 1, 1),
            ("mha-nhd-origins-v1", 4, 4),
            ("mha-unified-origins-v1", 2, 4),
            ("mha-unified-origins-v1", 4, 2),
            ("mha-unified-origins-v1", 1, 1),
            ("mha-unified-origins-v1", 4, 4),
            (None, 2, 4),
            (None, 4, 2),
        ):
            with self.subTest(layout=layout, prefill=prefill_tp, decode=decode_tp):
                manager = object.__new__(CommonKVManager)
                manager.kv_args = SimpleNamespace(page_size=1, state_types=[])
                manager.kv_layout = layout
                manager.attn_tp_size = decode_tp
                manager.is_mla_backend = manager.is_hybrid_mla_backend = False
                manager.dcp_size = 1
                manager.prefill_info_table = {}
                manager._resolve_rank_mapping = Mock()
                response = Mock(status_code=200)
                response.json.return_value = dict(
                    attn_tp_size=prefill_tp,
                    attn_cp_size=1,
                    dp_size=1,
                    pp_size=1,
                    page_size=1,
                    kv_cache_dtype=None,
                    kv_layout=layout,
                    follow_bootstrap_room=True,
                )
                with patch(
                    "sglang.srt.disaggregation.common.conn.requests.get",
                    return_value=response,
                ):
                    if layout is not None and prefill_tp != decode_tp:
                        with self.assertRaisesRegex(
                            RuntimeError,
                            "Activation-monitor origins PD requires matching attention "
                            f"TP sizes: prefill={prefill_tp}, decode={decode_tp}",
                        ):
                            manager.try_ensure_parallel_info("prefill:8998")
                        self.assertEqual(manager.prefill_info_table, {})
                        manager._resolve_rank_mapping.assert_not_called()
                    else:
                        self.assertTrue(
                            manager.try_ensure_parallel_info("prefill:8998")
                        )
                        info = manager.prefill_info_table["prefill:8998"]
                        self.assertEqual(info.attn_tp_size, prefill_tp)
                        manager._resolve_rank_mapping.assert_called_once_with(info)


if __name__ == "__main__":
    unittest.main()
