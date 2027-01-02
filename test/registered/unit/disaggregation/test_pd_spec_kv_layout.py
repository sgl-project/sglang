from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

import asyncio
import dataclasses
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from sglang.srt.disaggregation.common.conn import (
    CommonKVBootstrapServer,
    CommonKVManager,
    PrefillServerInfo,
)
from sglang.srt.disaggregation.common.negotiation import negotiate_versions
from sglang.srt.disaggregation.nixl.conn import NixlKVManager
from sglang.srt.disaggregation.utils import get_spec_kv_layout
from sglang.test.test_utils import CustomTestCase, published_topology

PAGE = 64
DSPARK = {
    "algorithm": "DSPARK",
    "num_draft_entries": 6,
}
SENTINEL_QUERY = dict.fromkeys(
    ("prefill_dp_rank", "prefill_cp_rank", "target_tp_rank", "target_pp_rank"), "-1"
)


def layout(algorithm, *, num_draft_entries=6, num_draft_tokens=5, block_size_flag=4):
    kv_args = SimpleNamespace(num_draft_entries=num_draft_entries)
    with published_topology(
        speculative_algorithm=algorithm,
        speculative_num_draft_tokens=num_draft_tokens,
        speculative_dspark_block_size=block_size_flag,
        speculative_dflash_block_size=None,
    ):
        return get_spec_kv_layout(kv_args)


def decode_manager(spec_kv_layout):
    manager = CommonKVManager.__new__(CommonKVManager)
    manager.prefill_info_table = {}
    manager.kv_args = SimpleNamespace(
        page_size=PAGE, engine_rank=0, watermark_policy=None
    )
    manager.kv_cache_dtype_str = "bf16"
    manager.kv_layout = None
    manager.dsv41_spec_layout = None
    manager.spec_kv_layout = spec_kv_layout
    manager.attn_tp_size = manager.attn_cp_size = manager.pp_size = 1
    manager.dcp_size = 1
    manager.attn_cp_rank = manager.pp_rank = 0
    manager.is_mla_backend = manager.is_hybrid_mla_backend = False
    return manager


def prefill_info(spec_kv_layout, **extra):
    info = PrefillServerInfo(
        attn_tp_size=1,
        attn_cp_size=1,
        dp_size=1,
        pp_size=1,
        page_size=PAGE,
        kv_cache_dtype="bf16",
        follow_bootstrap_room=True,
        spec_kv_layout=spec_kv_layout,
    )
    payload = dataclasses.asdict(info)
    if spec_kv_layout is None:
        payload.pop("spec_kv_layout")
    payload.update(extra)
    response = MagicMock(status_code=200)
    response.json.return_value = payload
    return response


def bootstrap_server():
    with patch.object(CommonKVBootstrapServer, "run"):
        return CommonKVBootstrapServer("127.0.0.1", 0)


def register(server, row, **fields):
    request = SimpleNamespace(json=AsyncMock(return_value={**row, **fields}))
    return asyncio.run(server._handle_route_put(request))


def route(server):
    query = dict(SENTINEL_QUERY)
    response = asyncio.run(server._handle_route_get(SimpleNamespace(query=query)))
    return response.status, json.loads(
        response.text
    ) if response.status == 200 else None


class TestSpecKVLayout(CustomTestCase):
    def test_only_prefill_injected_draft_kv_publishes_a_layout(self):
        for algorithm in (None, "EAGLE", "NEXTN"):
            with self.subTest(algorithm=algorithm):
                self.assertEqual(layout(algorithm), {})
        self.assertEqual(layout("DSPARK"), DSPARK)
        self.assertEqual(layout("DSPARK", block_size_flag=None), DSPARK)
        self.assertEqual(
            layout("DSPARK", num_draft_tokens=9, block_size_flag=8), DSPARK
        )
        self.assertEqual(layout("DSPARK", num_draft_entries=0), None)
        self.assertEqual(
            layout("DFLASH", num_draft_tokens=4, block_size_flag=None),
            {**DSPARK, "algorithm": "DFLASH"},
        )

    def test_decode_compares_only_published_layouts(self):
        cases = {
            "ordinary PD or decode-only EAGLE": ({}, None, None),
            "matched DSpark": (DSPARK, DSPARK, None),
            "legacy, target-only, or draftless prefill": (DSPARK, None, None),
            "DSpark prefill, draftless decode PP stage": (None, DSPARK, None),
            "DSpark prefill, target-only decode": ({}, DSPARK, "mismatch"),
            "different draft entries": (
                DSPARK,
                {**DSPARK, "num_draft_entries": 4},
                "mismatch",
            ),
            "different algorithm": (
                DSPARK,
                {**DSPARK, "algorithm": "DFLASH"},
                "mismatch",
            ),
        }
        for name, (local, remote, error) in cases.items():
            with self.subTest(name):
                manager = decode_manager(local)
                with patch(
                    "sglang.srt.disaggregation.common.conn.requests.get",
                    return_value=prefill_info(remote),
                ) as get:
                    if error:
                        with self.assertRaisesRegex(
                            RuntimeError, "Speculative KV layout mismatch"
                        ):
                            manager.try_ensure_parallel_info("prefill:8998")
                        self.assertEqual(manager.prefill_info_table, {})
                    else:
                        self.assertTrue(
                            manager.try_ensure_parallel_info("prefill:8998")
                        )
                    self.assertNotIn("spec_kv_layout", get.call_args.args[0])

    def test_decode_discovers_only_compatible_watermark_peers(self):
        for local, remote in (("x", "x"), ("x", None), (None, "x"), ("x", "y")):
            manager = decode_manager({})
            manager.kv_args.watermark_policy = local
            with patch(
                "sglang.srt.disaggregation.common.conn.requests.get",
                return_value=prefill_info(None, watermark_policy=remote),
            ):
                self.assertEqual(
                    manager.try_ensure_parallel_info("peer"), local == remote
                )
                self.assertEqual("peer" in manager.prefill_info_table, local == remote)

    def test_bad_page_peer_does_not_prevent_a_later_decode(self):
        """Reject incompatible routes per address, even with the same auto label."""
        manager = decode_manager(None)
        manager.transfer_backend = "nixl"
        manager.supported_versions = NixlKVManager.supported_versions
        manager.attn_tp_size = manager.dcp_size = 2
        manager.kv_args.dcp_interleave = PAGE
        manager.kv_args.num_draft_entries = 0
        manager.kv_args.state_types = []
        manager.kv_args.kv_storage_dtype = "torch.bfloat16"
        manager.kv_cache_dtype_str = "auto"
        dense = dict(
            transfer_backend="nixl",
            header_vers=[0, 1],
            transport_vers=[[0, 0], [1, 3]],
            dcp_layout=[1, 1],
            kv_storage_dtype="torch.bfloat16",
            kv_cache_dtype="auto",
        )
        with patch("sglang.srt.disaggregation.common.conn.requests.get") as get:
            for fields in (
                dict(transport_vers=[[0, 0], [1, 2]]),
                dict(dcp_layout=None),
                dict(dcp_layout=[None, PAGE]),
                dict(dcp_layout=[3, PAGE]),
                dict(kv_storage_dtype=None),
                dict(kv_storage_dtype="torch.float16"),
                dict(enable_kv_cache_sharding=True),
                dict(enable_cp_tp_group_sharing=True),
                dict(attn_cp_size=2),
            ):
                with self.subTest(fields=fields):
                    get.return_value = prefill_info(None, **(dense | fields))
                    self.assertFalse(manager.try_ensure_parallel_info("bad"))
                    self.assertNotIn("bad", manager.prefill_info_table)
            # Different labels can resolve to the same storage dtype.
            get.return_value = prefill_info(
                None, **(dense | dict(kv_cache_dtype="bf16"))
            )
            self.assertTrue(manager.try_ensure_parallel_info("good"))
            self.assertEqual(manager.prefill_info_table["good"].target_tp_ranks, [0])

    def test_decode_ignores_fields_it_does_not_know(self):
        manager = decode_manager({})
        with patch(
            "sglang.srt.disaggregation.common.conn.requests.get",
            return_value=prefill_info(None, future_field={"v": 2}),
        ):
            self.assertTrue(manager.try_ensure_parallel_info("prefill:8998"))
        self.assertEqual(len(manager.prefill_info_table), 1)


class TestSpecKVLayoutBootstrap(CustomTestCase):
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
            kv_cache_dtype="bf16",
        )

    def test_draftless_ranks_are_compatible(self):
        cases = [
            ((None, DSPARK), DSPARK),
            ((DSPARK, None), DSPARK),
            ((None, None), None),
        ]
        for order, expected in cases:
            with self.subTest(order=order):
                server = bootstrap_server()
                for pp_rank, spec_kv_layout in enumerate(order):
                    status = register(
                        server, self.row, pp_rank=pp_rank, spec_kv_layout=spec_kv_layout
                    ).status
                    self.assertEqual(status, 200)
                status, payload = route(server)
                self.assertEqual(status, 200)
                self.assertEqual(payload.get("spec_kv_layout"), expected)
                self.assertEqual("spec_kv_layout" in payload, expected is not None)

    def test_dcp_layout_must_agree_before_publishing_routes(self):
        """A rank with token striping must not overwrite a whole-page registration."""
        server = bootstrap_server()
        fields = dict(dcp_layout=[2, PAGE], kv_storage_dtype="torch.bfloat16")
        row = self.row | fields
        self.assertEqual(register(server, row).status, 200)
        for conflict in (
            dict(dcp_layout=[2, 1]),
            dict(kv_storage_dtype="torch.float16"),
            dict(enable_kv_cache_sharding=True),
            dict(enable_cp_tp_group_sharing=True),
        ):
            with self.subTest(conflict=conflict):
                self.assertEqual(
                    register(server, row, pp_rank=1, **conflict).status, 400
                )
                self.assertEqual(route(server)[0], 503)
        self.assertEqual(register(server, row, pp_rank=1).status, 200)
        payload = route(server)[1]
        for key, value in fields.items():
            self.assertEqual(payload[key], value)

    def test_a_retried_registration_counts_once(self):
        server = bootstrap_server()
        for _ in range(2):
            self.assertEqual(register(server, self.row).status, 200)
        self.assertFalse(server._is_ready())

    def test_known_layouts_must_agree_across_ranks(self):
        server = bootstrap_server()
        self.assertEqual(register(server, self.row, spec_kv_layout=DSPARK).status, 200)
        incompatible = {**DSPARK, "num_draft_entries": 7}
        self.assertEqual(
            register(server, self.row, pp_rank=1, spec_kv_layout=incompatible).status,
            400,
        )
        self.assertEqual(route(server)[0], 503)


class TestVersionNegotiation(CustomTestCase):
    def test_decode_picks_the_highest_common_version_pair(self):
        v0_v1 = {0: (0, 0), 1: (1, 2)}
        cases = {
            "prefill predates negotiation": (v0_v1, None, (0, 0)),
            "highest common Header Ver and Transport Ver": (
                v0_v1,
                {0: (0, 0), 1: (1, 1)},
                (1, 1),
            ),
            "Header Ver whose transport ranges are disjoint is skipped": (
                {0: (0, 0), 1: (2, 2)},
                {0: (0, 0), 1: (1, 1)},
                (0, 0),
            ),
            "no common Header Ver": ({1: (1, 1)}, {0: (0, 0)}, None),
        }
        for name, (local, remote, expected) in cases.items():
            with self.subTest(name):
                self.assertEqual(
                    negotiate_versions(local=local, remote=remote), expected
                )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
