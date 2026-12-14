from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import dataclasses
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from sglang.srt.disaggregation.common.conn import CommonKVManager, PrefillServerInfo
from sglang.srt.disaggregation.decode import DecodePreallocQueue, DecodeRequest
from sglang.srt.disaggregation.utils import get_pd_kv_cache_dtype
from sglang.test.test_utils import CustomTestCase

PAGE = 16


def _decode_manager(kv_cache_dtype_str: str) -> CommonKVManager:
    manager = CommonKVManager.__new__(CommonKVManager)
    manager.prefill_info_table = {}
    manager.kv_args = SimpleNamespace(page_size=PAGE, engine_rank=0)
    manager.kv_cache_dtype_str = kv_cache_dtype_str
    manager.kv_layout = None
    manager.dsv41_spec_layout = None
    manager.spec_kv_layout = None
    manager.attn_tp_size = manager.attn_cp_size = manager.pp_size = 1
    manager.dcp_size = 1
    manager.attn_cp_rank = manager.pp_rank = 0
    manager.is_mla_backend = manager.is_hybrid_mla_backend = False
    return manager


def _prefill_route_response(kv_cache_dtype: str) -> MagicMock:
    info = PrefillServerInfo(
        attn_tp_size=1,
        attn_cp_size=1,
        dp_size=1,
        pp_size=1,
        page_size=PAGE,
        kv_cache_dtype=kv_cache_dtype,
        follow_bootstrap_room=True,
    )
    response = MagicMock(status_code=200)
    response.json.return_value = dataclasses.asdict(info)
    return response


class TestPDKVCacheDtype(CustomTestCase):
    def test_get_pd_kv_cache_dtype_resolves_auto_and_aliases(self):
        cases = [
            ("auto", SimpleNamespace(dtype=torch.float16), None, "fp16"),
            ("auto", SimpleNamespace(dtype=torch.bfloat16), None, "bf16"),
            ("auto", SimpleNamespace(dtype=torch.float32), None, "fp32"),
            ("auto", SimpleNamespace(), torch.float16, "fp16"),
            ("auto", SimpleNamespace(), torch.bfloat16, "bf16"),
            ("bfloat16", SimpleNamespace(dtype=torch.bfloat16), None, "bf16"),
            ("bf16", SimpleNamespace(dtype=torch.bfloat16), None, "bf16"),
            ("fp8_e4m3", SimpleNamespace(dtype=torch.float8_e4m3fn), None, "fp8_e4m3"),
            ("mxfp8", SimpleNamespace(dtype=torch.float8_e4m3fn), None, "mxfp8"),
            ("fp8_e5m2", SimpleNamespace(dtype=torch.float8_e5m2), None, "fp8_e5m2"),
            ("int8", SimpleNamespace(dtype=torch.int8), None, "int8"),
            ("nvfp4", SimpleNamespace(dtype=torch.uint8), None, "nvfp4"),
        ]
        for label, pool, fallback, expected in cases:
            with self.subTest(label=label, pool=pool, fallback=fallback):
                self.assertEqual(
                    get_pd_kv_cache_dtype(label, pool, fallback_dtype=fallback),
                    expected,
                )

    def test_try_ensure_parallel_info_rejects_mismatched_and_unresolved_auto(self):
        cases = {
            "matched bf16": ("bf16", "bf16", False),
            "matched fp16": ("fp16", "fp16", False),
            "fp16 prefill vs bf16 decode": ("bf16", "fp16", True),
            "bf16 prefill vs fp16 decode": ("fp16", "bf16", True),
            "both auto rejected": ("auto", "auto", True),
            "auto prefill vs bf16 decode": ("bf16", "auto", True),
            "bf16 prefill vs auto decode": ("auto", "bf16", True),
        }
        for name, (decode_dtype, prefill_dtype, should_reject) in cases.items():
            with self.subTest(name):
                manager = _decode_manager(decode_dtype)
                with patch(
                    "sglang.srt.disaggregation.common.conn.requests.get",
                    return_value=_prefill_route_response(prefill_dtype),
                ):
                    if should_reject:
                        with self.assertRaisesRegex(
                            RuntimeError, "KV cache dtype mismatch"
                        ):
                            manager.try_ensure_parallel_info("prefill:30002")
                        self.assertEqual(manager.prefill_info_table, {})
                    else:
                        self.assertTrue(
                            manager.try_ensure_parallel_info("prefill:30002")
                        )
                        self.assertIn("prefill:30002", manager.prefill_info_table)

    def test_ensure_prefill_info_aborts_only_incompatible_peer_requests(self):
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue._max_ensure_retries = 3
        queue._ensure_retry_interval = 3600
        queue._ensure_last_attempt_time = {}

        mismatch_msg = (
            "KV cache dtype mismatch: prefill server has kv_cache_dtype=fp16, "
            "but decode server has kv_cache_dtype=bf16."
        )
        recorded_failures = {}

        class _FakeKVManager:
            def has_parallel_info(self, addr):
                return False

            def try_ensure_parallel_info(self, addr):
                if addr == "bad-prefill:30002":
                    raise RuntimeError(mismatch_msg)
                return True

            def record_failure(self, bootstrap_room, reason):
                recorded_failures[bootstrap_room] = reason

        queue.kv_manager = _FakeKVManager()

        bad_receiver = MagicMock()
        good_receiver = MagicMock()
        bad_req = DecodeRequest(
            req=SimpleNamespace(rid="bad-req", bootstrap_room=101),
            kv_receiver=bad_receiver,
            awaiting_prefill_dp_rank=True,
        )
        good_req = DecodeRequest(
            req=SimpleNamespace(rid="good-req", bootstrap_room=202),
            kv_receiver=good_receiver,
            awaiting_prefill_dp_rank=True,
        )

        ready = queue._ensure_prefill_info(
            {
                "bad-prefill:30002": [bad_req],
                "good-prefill:30002": [good_req],
            }
        )

        self.assertEqual(ready, {"good-prefill:30002": [good_req]})
        self.assertFalse(bad_req.awaiting_prefill_dp_rank)
        bad_receiver.abort.assert_called_once()
        good_receiver.abort.assert_not_called()
        self.assertEqual(recorded_failures, {101: mismatch_msg})
        self.assertNotIn("bad-prefill:30002", queue._ensure_last_attempt_time)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
