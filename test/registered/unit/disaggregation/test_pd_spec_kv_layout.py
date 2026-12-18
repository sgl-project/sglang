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


class TestDSparkAttentionTPAdmission(CustomTestCase):
    """A DSpark decode admits a prefill with a different attention TP size when both
    run CP 1 on an MLA pool (every attention-TP rank holds the whole target/draft KV
    and state) or when the prefill's CP ranks make up the decode's TP size (MLA)."""

    LAYOUT = {"block_size": 5}  # a published DSpark PD layout, the same on both

    def admit(self, decode_tp, prefill_tp, *, decode_cp=1, prefill_cp=1, pool="mla"):
        manager = decode_manager(None)
        manager.dsv41_spec_layout = self.LAYOUT
        manager.attn_tp_size, manager.attn_cp_size = decode_tp, decode_cp
        manager.is_mla_backend = pool == "mla"
        manager.is_hybrid_mla_backend = pool == "hybrid_mla"
        manager.enable_all_cp_ranks_for_transfer = False
        response = prefill_info(
            None,
            attn_tp_size=prefill_tp,
            attn_cp_size=prefill_cp,
            dsv41_spec_layout=self.LAYOUT,
        )
        with patch(
            "sglang.srt.disaggregation.common.conn.requests.get", return_value=response
        ):
            admitted = manager.try_ensure_parallel_info("prefill:8998")
        self.assertTrue(admitted)
        return manager.prefill_info_table["prefill:8998"]

    def test_cp1_mla_pools_admit_a_different_attention_tp(self):
        # (decode TP, prefill TP, pool) -> (target TP ranks, decode ranks per prefill rank)
        cases = {
            (4, 2, "mla"): ([0], 2),
            (2, 4, "mla"): ([0, 1], 1),
            (4, 2, "hybrid_mla"): ([0], 2),
            (4, 4, "mla"): ([0], 1),
        }
        for (decode_tp, prefill_tp, pool), (ranks, dst) in cases.items():
            with self.subTest(decode_tp=decode_tp, prefill_tp=prefill_tp, pool=pool):
                info = self.admit(decode_tp, prefill_tp, pool=pool)
                self.assertEqual(info.target_tp_ranks, ranks)
                self.assertEqual(info.required_dst_info_num, dst)

    def test_prefill_cp_ranks_that_make_up_the_decode_tp_are_admitted(self):
        info = self.admit(4, 2, prefill_cp=2)
        self.assertEqual(info.target_cp_ranks, [0])

    def test_other_layouts_with_a_different_attention_tp_are_refused(self):
        cases = {
            "non-MLA pool": dict(decode_tp=4, prefill_tp=2, pool="mha"),
            "prefill CP ranks short of the decode TP": dict(
                decode_tp=4, prefill_tp=1, prefill_cp=2
            ),
            "decode CP 2": dict(decode_tp=2, prefill_tp=4, decode_cp=2),
        }
        for name, case in cases.items():
            with self.subTest(name):
                with self.assertRaisesRegex(
                    RuntimeError, "requires the same attention TP size"
                ):
                    self.admit(**case)

    def test_the_same_attention_tp_needs_no_mla_pool(self):
        self.assertEqual(self.admit(4, 4, pool="mha").target_tp_ranks, [0])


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
