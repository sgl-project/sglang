import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import torch

from sglang.srt.disaggregation.common.conn import (
    CommonKVBootstrapServer,
    CommonKVManager,
)
from sglang.srt.disaggregation.utils import get_pd_resolved_kv_cache_dtype
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

PAGE = 64
SENTINEL_QUERY = dict.fromkeys(
    ("prefill_dp_rank", "prefill_cp_rank", "target_tp_rank", "target_pp_rank"), "-1"
)


def _bootstrap_server() -> CommonKVBootstrapServer:
    with patch.object(CommonKVBootstrapServer, "run"):
        return CommonKVBootstrapServer("127.0.0.1", 0)


def _register_raw(server: CommonKVBootstrapServer, row: dict, **fields):
    request = SimpleNamespace(json=AsyncMock(return_value={**row, **fields}))
    return asyncio.run(server._handle_route_put(request))


def _route(server: CommonKVBootstrapServer):
    query = dict(SENTINEL_QUERY)
    response = asyncio.run(server._handle_route_get(SimpleNamespace(query=query)))
    return response.status, (
        json.loads(response.text) if response.status == 200 else None
    )


def _prefill_manager(
    kv_cache_dtype_str: str,
    pool_dtype=None,
    runner_kv_cache_dtype=None,
) -> CommonKVManager:
    manager = CommonKVManager.__new__(CommonKVManager)
    manager.dist_init_addr = None
    manager.bootstrap_host = "127.0.0.1"
    manager.bootstrap_port = 8998
    manager.attn_tp_size = 1
    manager.attn_tp_rank = 0
    manager.attn_cp_size = 1
    manager.attn_cp_rank = 0
    manager.attn_dp_size = 1
    manager.attn_dp_rank = 0
    manager.pp_size = 1
    manager.pp_rank = 0
    manager.system_dp_size = 1
    manager.system_dp_rank = 0
    manager.local_ip = "10.0.0.1"
    manager.rank_port = 17000
    manager.kv_args = SimpleNamespace(
        page_size=PAGE,
        engine_rank=0,
        watermark_policy=None,
        state_types=None,
        aux_item_lens=[],
    )
    manager.kv_cache_dtype_str = kv_cache_dtype_str
    pool = SimpleNamespace(dtype=pool_dtype) if pool_dtype is not None else None
    manager.resolved_kv_cache_dtype = get_pd_resolved_kv_cache_dtype(
        kv_cache_dtype_str, pool, runner_kv_cache_dtype
    )
    manager.transfer_backend = None
    manager.kv_layout = None
    manager.dsv41_spec_layout = None
    manager.spec_kv_layout = None
    manager.supported_versions = {0: (0, 0)}
    return manager


def _decode_manager(
    kv_cache_dtype_str: str,
    pool_dtype=None,
    runner_kv_cache_dtype=None,
    *,
    legacy: bool = False,
) -> CommonKVManager:
    manager = CommonKVManager.__new__(CommonKVManager)
    manager.prefill_info_table = {}
    manager.kv_args = SimpleNamespace(
        page_size=PAGE, engine_rank=0, watermark_policy=None
    )
    manager.kv_cache_dtype_str = kv_cache_dtype_str
    if legacy:
        manager.resolved_kv_cache_dtype = None
    else:
        pool = SimpleNamespace(dtype=pool_dtype) if pool_dtype is not None else None
        manager.resolved_kv_cache_dtype = get_pd_resolved_kv_cache_dtype(
            kv_cache_dtype_str, pool, runner_kv_cache_dtype
        )
    manager.kv_layout = None
    manager.dsv41_spec_layout = None
    manager.spec_kv_layout = None
    manager.attn_tp_size = manager.attn_cp_size = manager.pp_size = 1
    manager.dcp_size = 1
    manager.attn_cp_rank = manager.pp_rank = 0
    manager.is_mla_backend = manager.is_hybrid_mla_backend = False
    manager.supported_versions = {0: (0, 0)}
    return manager


def _publish_and_fetch(prefill_manager: CommonKVManager) -> dict:
    """Run real register_to_bootstrap -> CommonKVBootstrapServer PUT/GET round trip."""
    server = _bootstrap_server()
    captured = {}

    def fake_put(url, json=None, **kwargs):
        captured["url"] = url
        captured["payload"] = json
        resp = asyncio.run(
            server._handle_route_put(SimpleNamespace(json=AsyncMock(return_value=json)))
        )
        out = MagicMock(status_code=resp.status)
        out.text = resp.text
        return out

    with (
        published_topology(),
        patch(
            "sglang.srt.disaggregation.common.conn.requests.put", side_effect=fake_put
        ),
    ):
        prefill_manager.register_to_bootstrap()

    status, payload = _route(server)
    assert status == 200
    assert payload is not None
    return payload


def _handshake(decode_manager: CommonKVManager, payload: dict) -> bool:
    resp = MagicMock(status_code=200)
    resp.json.return_value = payload
    with patch("sglang.srt.disaggregation.common.conn.requests.get", return_value=resp):
        return decode_manager.try_ensure_parallel_info("prefill:8998")


class TestResolvedAutoKVCacheDtypeHelper(CustomTestCase):
    def test_auto_resolves_canonical_torch_dtype(self):
        self.assertEqual(
            get_pd_resolved_kv_cache_dtype(
                "auto", SimpleNamespace(dtype=torch.float16)
            ),
            "float16",
        )
        self.assertEqual(
            get_pd_resolved_kv_cache_dtype("auto", SimpleNamespace(dtype=torch.half)),
            "float16",
        )
        self.assertEqual(
            get_pd_resolved_kv_cache_dtype(
                "auto", SimpleNamespace(dtype=torch.bfloat16)
            ),
            "bfloat16",
        )
        self.assertEqual(
            get_pd_resolved_kv_cache_dtype(
                "auto", SimpleNamespace(dtype=torch.float32)
            ),
            "float32",
        )

    def test_auto_falls_back_to_model_runner_dtype_or_none(self):
        self.assertEqual(
            get_pd_resolved_kv_cache_dtype("auto", object(), torch.bfloat16),
            "bfloat16",
        )
        self.assertEqual(
            get_pd_resolved_kv_cache_dtype(
                "auto", SimpleNamespace(dtype=None), torch.float16
            ),
            "float16",
        )
        self.assertIsNone(
            get_pd_resolved_kv_cache_dtype(
                "auto", SimpleNamespace(dtype="not_a_dtype"), None
            )
        )

    def test_explicit_labels_return_none(self):
        for label in ("bf16", "fp8_e4m3", "fp8_e5m2", "mxfp8", "int8", "nvfp4"):
            with self.subTest(label=label):
                self.assertIsNone(
                    get_pd_resolved_kv_cache_dtype(
                        label, SimpleNamespace(dtype=torch.bfloat16), torch.bfloat16
                    )
                )

    def test_hybrid_mla_and_quantized_pools_with_auto_match_canonically(self):
        # Identically configured pools carrying "auto" (logical dtype vs uint8 storage)
        # must report the same resolved logical dtype.
        for pool in (
            SimpleNamespace(dtype=torch.bfloat16, store_dtype=torch.bfloat16),
            SimpleNamespace(dtype=torch.bfloat16, store_dtype=torch.uint8),
            SimpleNamespace(dtype=torch.float8_e4m3fn, store_dtype=torch.uint8),
        ):
            resolved_p = get_pd_resolved_kv_cache_dtype("auto", pool, pool.dtype)
            resolved_d = get_pd_resolved_kv_cache_dtype("auto", pool, pool.dtype)
            self.assertEqual(resolved_p, resolved_d)
            self.assertIsNotNone(resolved_p)


class TestPDAutoKVCacheDtypeHandshake(CustomTestCase):
    def test_fp16_auto_vs_bf16_auto_rejected_end_to_end(self):
        payload = _publish_and_fetch(_prefill_manager("auto", torch.float16))
        self.assertEqual(payload["kv_cache_dtype"], "auto")
        self.assertEqual(payload["resolved_kv_cache_dtype"], "float16")

        decode = _decode_manager("auto", torch.bfloat16)
        # Returning False lets _ensure_prefill_info skip only this mismatched
        # prefill while healthy peers keep serving.
        self.assertFalse(_handshake(decode, payload))
        self.assertEqual(decode.prefill_info_table, {})

    def test_bf16_auto_vs_bf16_auto_accepted_end_to_end(self):
        payload = _publish_and_fetch(_prefill_manager("auto", torch.bfloat16))
        self.assertEqual(payload["kv_cache_dtype"], "auto")
        self.assertEqual(payload["resolved_kv_cache_dtype"], "bfloat16")

        decode = _decode_manager("auto", torch.bfloat16)
        self.assertTrue(_handshake(decode, payload))
        self.assertIn("prefill:8998", decode.prefill_info_table)

    def test_older_prefill_without_resolved_dtype_still_accepted(self):
        payload = _publish_and_fetch(_prefill_manager("auto", torch.bfloat16))
        payload.pop("resolved_kv_cache_dtype")

        decode = _decode_manager("auto", torch.bfloat16)
        self.assertTrue(_handshake(decode, payload))
        self.assertIn("prefill:8998", decode.prefill_info_table)

    def test_older_decode_without_resolved_dtype_still_accepted(self):
        payload = _publish_and_fetch(_prefill_manager("auto", torch.bfloat16))

        decode = _decode_manager("auto", legacy=True)
        self.assertTrue(_handshake(decode, payload))
        self.assertIn("prefill:8998", decode.prefill_info_table)

    def test_auto_vs_explicit_fp8_e4m3_still_rejected(self):
        # Both a new prefill (with resolved_kv_cache_dtype) and an older prefill
        # (without it) advertising "auto" must still be rejected by explicit fp8_e4m3.
        for strip_resolved in (False, True):
            with self.subTest(strip_resolved=strip_resolved):
                payload = _publish_and_fetch(_prefill_manager("auto", torch.bfloat16))
                if strip_resolved:
                    payload.pop("resolved_kv_cache_dtype")
                decode = _decode_manager("fp8_e4m3", torch.float8_e4m3fn)
                with self.assertRaisesRegex(RuntimeError, "KV cache dtype mismatch"):
                    _handshake(decode, payload)
                self.assertEqual(decode.prefill_info_table, {})

    def test_explicit_bf16_omits_resolved_dtype_from_bootstrap_payload(self):
        payload = _publish_and_fetch(_prefill_manager("bf16", torch.bfloat16))
        self.assertEqual(payload["kv_cache_dtype"], "bf16")
        self.assertNotIn("resolved_kv_cache_dtype", payload)


class TestResolvedAutoKVCacheDtypeBootstrap(CustomTestCase):
    def setUp(self):
        self.row = dict(
            attn_tp_size=1,
            attn_tp_rank=0,
            attn_cp_size=1,
            attn_cp_rank=0,
            attn_dp_size=1,
            attn_dp_rank=0,
            pp_size=2,
            pp_rank=0,
            system_dp_size=1,
            system_dp_rank=0,
            rank_ip="10.0.0.1",
            rank_port=17000,
            page_size=PAGE,
            kv_cache_dtype="auto",
        )

    def test_matching_ranks_succeed_and_publish_resolved_dtype(self):
        server = _bootstrap_server()
        for pp_rank in (0, 1):
            resp = _register_raw(
                server,
                self.row,
                pp_rank=pp_rank,
                resolved_kv_cache_dtype="bfloat16",
            )
            self.assertEqual(resp.status, 200)
        status, payload = _route(server)
        self.assertEqual(status, 200)
        self.assertEqual(payload["resolved_kv_cache_dtype"], "bfloat16")

    def test_disagreeing_ranks_are_rejected(self):
        server = _bootstrap_server()
        self.assertEqual(
            _register_raw(
                server, self.row, pp_rank=0, resolved_kv_cache_dtype="float16"
            ).status,
            200,
        )
        self.assertEqual(
            _register_raw(
                server, self.row, pp_rank=1, resolved_kv_cache_dtype="bfloat16"
            ).status,
            400,
        )
        self.assertEqual(_route(server)[0], 503)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
