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
from sglang.srt.distributed.pipeline_layout import (
    PipelineLayout,
    UnequalPipelineGroup,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

PAGE = 64
SENTINEL_QUERY = dict.fromkeys(
    ("prefill_dp_rank", "prefill_cp_rank", "target_tp_rank", "target_pp_rank"), "-1"
)


def bootstrap_server():
    with patch.object(CommonKVBootstrapServer, "run"):
        return CommonKVBootstrapServer("127.0.0.1", 0)


def register(server, *, pp_rank, attn_tp_size, attn_tp_rank, pp_size=3, **fields):
    row = dict(
        attn_tp_size=attn_tp_size,
        attn_tp_rank=attn_tp_rank,
        attn_cp_size=1,
        attn_cp_rank=0,
        attn_dp_size=1,
        attn_dp_rank=0,
        pp_size=pp_size,
        pp_rank=pp_rank,
        system_dp_size=1,
        system_dp_rank=0,
        rank_ip="192.0.2.1",
        rank_port=17000 + 10 * pp_rank + attn_tp_rank,
        page_size=PAGE,
        kv_cache_dtype="bf16",
    )
    row.update(fields)
    request = SimpleNamespace(json=AsyncMock(return_value=row))
    return asyncio.run(server._handle_route_put(request)).status


def route(server, stage_aware=True, **query):
    query = {**SENTINEL_QUERY, **{k: str(v) for k, v in query.items()}}
    if stage_aware:
        query["stage_aware"] = "1"
    response = asyncio.run(server._handle_route_get(SimpleNamespace(query=query)))
    return response.status, (
        json.loads(response.text) if response.status == 200 else None
    )


def decode_manager(*, attn_tp_size=1, engine_rank=0, pp_size=1, mla=True):
    class _DecodeManager(CommonKVManager):
        def __init__(self):
            self.prefill_info_table = {}
            self.kv_args = SimpleNamespace(
                page_size=PAGE, engine_rank=engine_rank, watermark_policy=None
            )
            self.kv_cache_dtype_str = "bf16"
            self.kv_layout = self.dsv41_spec_layout = self.spec_kv_layout = None
            self.dcp_size = 1
            self.attn_tp_size = attn_tp_size
            self.attn_cp_size = 1
            self.attn_cp_rank = 0
            self.pp_size = pp_size
            self.pp_rank = 0
            self.is_mla_backend = mla
            self.is_hybrid_mla_backend = False
            self.enable_all_cp_ranks_for_transfer = False

    return _DecodeManager()


def prefill_info(*, attn_tp_size, pp_size=3, stage_attn_tp_sizes=None):
    return PrefillServerInfo(
        attn_tp_size=attn_tp_size,
        attn_cp_size=1,
        dp_size=1,
        pp_size=pp_size,
        page_size=PAGE,
        kv_cache_dtype="bf16",
        follow_bootstrap_room=True,
        stage_attn_tp_sizes=stage_attn_tp_sizes,
    )


class TestUnequalStageBootstrap(CustomTestCase):
    def test_ready_only_once_every_stage_width_has_registered(self):
        """A QP4 2/4/2 prefill registers 8 ranks; the first registrant's TP2
        would make the old dp*cp*tp*pp count ready at 6, before the loop stage."""
        server = bootstrap_server()
        order = [(0, 2, 0), (0, 2, 1), (2, 2, 0), (2, 2, 1)] + [
            (1, 4, r) for r in range(4)
        ]
        for i, (pp_rank, width, tp_rank) in enumerate(order):
            self.assertFalse(server._is_ready(), f"ready after {i} registrations")
            self.assertEqual(
                register(
                    server, pp_rank=pp_rank, attn_tp_size=width, attn_tp_rank=tp_rank
                ),
                200,
            )
        self.assertTrue(server._is_ready())
        status, payload = route(server)
        self.assertEqual(status, 200)
        self.assertEqual(payload["stage_attn_tp_sizes"], [2, 4, 2])
        status, rank = route(
            server,
            prefill_dp_rank=0,
            prefill_cp_rank=0,
            target_tp_rank=3,
            target_pp_rank=1,
        )
        self.assertEqual((status, rank["rank_port"]), (200, 17013))

    def test_equal_stages_answer_without_stage_widths(self):
        """An equal-width prefill must look like one that predates the field."""
        server = bootstrap_server()
        for pp_rank in range(3):
            for tp_rank in range(2):
                register(server, pp_rank=pp_rank, attn_tp_size=2, attn_tp_rank=tp_rank)
        self.assertTrue(server._is_ready())
        status, payload = route(server)
        self.assertEqual(status, 200)
        self.assertNotIn("stage_attn_tp_sizes", payload)
        self.assertNotIn("target_tp_rank_by_pp", payload)
        self.assertNotIn("target_tp_ranks_by_pp", payload)

    def test_decode_without_stage_mapping_is_refused(self):
        """A decode that predates per-stage widths drops the field and maps every
        stage with one width, leaving ranks uncontacted or nonexistent."""
        server = bootstrap_server()
        for pp_rank, width in enumerate((2, 4, 2)):
            for tp_rank in range(width):
                register(
                    server, pp_rank=pp_rank, attn_tp_size=width, attn_tp_rank=tp_rank
                )
        self.assertEqual(route(server, stage_aware=False)[0], 409)
        self.assertEqual(route(server)[0], 200)

        equal = bootstrap_server()
        for pp_rank in range(3):
            for tp_rank in range(2):
                register(equal, pp_rank=pp_rank, attn_tp_size=2, attn_tp_rank=tp_rank)
        self.assertEqual(route(equal, stage_aware=False)[0], 200)

    def test_out_of_range_registrations_are_rejected(self):
        """An out-of-range rank must not count toward readiness: it would let
        the server answer before a real stage registered."""
        server = bootstrap_server()
        stage0 = dict(pp_rank=0, attn_tp_size=2)
        for kwargs in (
            dict(pp_rank=3, attn_tp_size=2, attn_tp_rank=0),
            dict(stage0, attn_tp_rank=2),
            dict(pp_rank=-1, attn_tp_size=2, attn_tp_rank=0),
            dict(stage0, attn_tp_rank=1.0),
            dict(stage0, attn_tp_rank=0, attn_cp_rank=1),
            dict(stage0, attn_tp_rank=0, attn_dp_rank=1),
            dict(stage0, attn_tp_rank=0, system_dp_size=2, system_dp_rank=2),
        ):
            with self.subTest(**kwargs):
                self.assertEqual(register(server, **kwargs), 400)
        self.assertEqual(register(server, **stage0, attn_tp_rank=0), 200)
        for kwargs in (
            dict(pp_size=4),
            dict(attn_cp_size=2),
            dict(attn_dp_size=2),
        ):
            with self.subTest(after_first=kwargs):
                self.assertEqual(
                    register(
                        server, pp_rank=1, attn_tp_size=4, attn_tp_rank=0, **kwargs
                    ),
                    400,
                )
        self.assertEqual(server._registered_count, 1)

    def test_invalid_port_does_not_pin_the_stage_width(self):
        server = bootstrap_server()
        self.assertEqual(
            register(
                server,
                pp_rank=1,
                attn_tp_size=2,
                attn_tp_rank=0,
                prefill_http_port="bad",
            ),
            400,
        )
        self.assertEqual(server.stage_attn_tp_sizes, {})
        self.assertEqual(server._registered_count, 0)
        self.assertEqual(
            register(server, pp_rank=1, attn_tp_size=4, attn_tp_rank=0), 200
        )

    def test_rejected_registration_leaves_state_unchanged(self):
        """A registration rejected for its stage width must not store its
        speculative layout, which would then fail the stage's valid ranks."""
        server = bootstrap_server()
        stage1 = dict(pp_rank=1, attn_tp_size=4)
        self.assertEqual(register(server, **stage1, attn_tp_rank=0), 200)
        self.assertEqual(
            register(
                server,
                pp_rank=1,
                attn_tp_size=2,
                attn_tp_rank=1,
                spec_kv_layout={"draft": "bad"},
                state_wire=[["bad", None, None]],
            ),
            400,
        )
        self.assertIsNone(server.spec_kv_layout)
        self.assertIsNone(server.state_wire_by_stage[1])
        self.assertEqual(
            register(
                server, **stage1, attn_tp_rank=1, spec_kv_layout={"draft": "good"}
            ),
            200,
        )
        self.assertEqual(server._registered_count, 2)

    def test_ranks_of_one_stage_must_agree_on_width(self):
        server = bootstrap_server()
        self.assertEqual(
            register(server, pp_rank=1, attn_tp_size=4, attn_tp_rank=0), 200
        )
        self.assertEqual(
            register(server, pp_rank=1, attn_tp_size=2, attn_tp_rank=1), 400
        )


class TestStageRankMapping(CustomTestCase):
    def test_tp2_decode_selects_different_senders_on_the_wider_stage(self):
        """Decode rank 1 reads TP1 on the outer stages and TP2 on the loop."""
        server = bootstrap_server()
        for pp_rank, width in ((1, 4), (0, 2), (2, 2)):
            for tp_rank in range(width):
                register(
                    server, pp_rank=pp_rank, attn_tp_size=width, attn_tp_rank=tp_rank
                )
        status, payload = route(server)
        response = MagicMock(status_code=status)
        response.json.return_value = payload
        manager = decode_manager(attn_tp_size=2, engine_rank=1)
        with patch(
            "sglang.srt.disaggregation.common.conn.requests.get", return_value=response
        ):
            self.assertTrue(manager.try_ensure_parallel_info("prefill:8998"))
        info = manager.prefill_info_table["prefill:8998"]
        self.assertEqual(info.target_tp_rank_by_pp, {0: 1, 1: 2, 2: 1})
        self.assertEqual(info.target_tp_ranks_by_pp, {0: [1], 1: [2, 3], 2: [1]})
        self.assertEqual(info.required_prefill_response_num, 3)

    def test_dep8_decode_rank_pulls_one_sender_per_stage(self):
        for engine_rank in range(8):
            with self.subTest(engine_rank=engine_rank):
                info = prefill_info(attn_tp_size=2, stage_attn_tp_sizes=[2, 4, 2])
                decode_manager(engine_rank=engine_rank)._resolve_stage_rank_mapping(
                    info
                )
                self.assertEqual(info.target_tp_rank_by_pp, {0: 0, 1: 0, 2: 0})
                self.assertEqual(
                    info.target_tp_ranks_by_pp, {0: [0, 1], 1: [0, 1, 2, 3], 2: [0, 1]}
                )
                self.assertEqual(info.target_pp_ranks, [0, 1, 2])
                self.assertEqual(info.target_cp_ranks, [0])
                self.assertEqual(info.required_prefill_response_num, 3)
                self.assertEqual(info.required_dst_info_num, 1)

    def test_stage_mapping_matches_the_uniform_mapping_for_equal_widths(self):
        """Per-stage mapping of w/w/w must give what the single-shape path gives,
        for every decode TP the stage path admits (a divisor of the width)."""
        for mla in (True, False):
            for decode_tp in (1, 2, 4):
                for width in (1, 2, 4, 8):
                    if decode_tp > width:
                        continue
                    with self.subTest(mla=mla, decode_tp=decode_tp, width=width):
                        manager = decode_manager(
                            attn_tp_size=decode_tp, engine_rank=decode_tp - 1, mla=mla
                        )
                        uniform = prefill_info(attn_tp_size=width)
                        manager._resolve_rank_mapping(uniform)
                        staged = prefill_info(
                            attn_tp_size=width, stage_attn_tp_sizes=[width] * 3
                        )
                        manager._resolve_stage_rank_mapping(staged)
                        for pp_rank in range(3):
                            self.assertEqual(
                                staged.target_tp_rank_by_pp[pp_rank],
                                uniform.target_tp_rank,
                            )
                            self.assertEqual(
                                staged.target_tp_ranks_by_pp[pp_rank],
                                uniform.target_tp_ranks,
                            )
                        self.assertEqual(
                            staged.required_prefill_response_num,
                            uniform.required_prefill_response_num,
                        )
                        self.assertEqual(
                            staged.required_dst_info_num, uniform.required_dst_info_num
                        )

    def test_rejects_widths_decode_tp_does_not_divide(self):
        """Floor division would leave prefill ranks uncontacted ([3, 6, 3] from
        decode TP2) or address nonexistent ones ([2, 4, 2] from decode TP3)."""
        for decode_tp, widths, pp_size in (
            (2, [3, 6, 3], 3),
            (3, [2, 4, 2], 3),
            (4, [2, 4, 2], 3),
        ):
            with self.subTest(decode_tp=decode_tp, widths=widths, pp_size=pp_size):
                info = prefill_info(
                    attn_tp_size=widths[0], pp_size=pp_size, stage_attn_tp_sizes=widths
                )
                with self.assertRaisesRegex(RuntimeError, "multiple of the decode"):
                    decode_manager(attn_tp_size=decode_tp)._resolve_stage_rank_mapping(
                        info
                    )
        info = prefill_info(attn_tp_size=2, stage_attn_tp_sizes=[2, 4, 2])
        with self.assertRaises(RuntimeError):
            decode_manager(pp_size=3)._resolve_stage_rank_mapping(info)

    def test_rejects_malformed_stage_widths(self):
        """Widths must be one positive integer per stage: an empty list with
        pp_size 0 would map no stage, and int() would truncate 2.9 to 2."""
        for widths, pp_size in (
            ([], 0),
            ([2, 4, 2], 3.5),
            ([2], True),
            ([2.9, 4, 2], 3),
            ([2, 4, 2], 2),
            ([0, 4, 2], 3),
            ([True, 4, 2], 3),
        ):
            with self.subTest(widths=widths, pp_size=pp_size):
                info = prefill_info(
                    attn_tp_size=2, pp_size=pp_size, stage_attn_tp_sizes=widths
                )
                with self.assertRaisesRegex(RuntimeError, "invalid pipeline stage"):
                    decode_manager()._resolve_stage_rank_mapping(info)

    def test_incompatible_prefill_fails_only_its_own_requests(self):
        """Discovery returns False for a prefill whose stages this decode cannot
        map, instead of raising out of the scheduling pass shared by every
        prefill."""
        mismatched_wires = [[["dsa", None]], None, None]
        for decode_tp, widths, pp_size, wires in (
            (4, [2, 4, 2], 3, None),
            (1, [], 0, None),
            (1, [2, 4, 2], 3.5, None),
            (1, [2, 4, 2], 1, mismatched_wires),
            (1, [2, 4, 2], 3, mismatched_wires),
        ):
            with self.subTest(decode_tp=decode_tp, widths=widths, pp_size=pp_size):
                payload = dataclasses.asdict(
                    prefill_info(attn_tp_size=2, stage_attn_tp_sizes=widths)
                )
                payload["pp_size"] = pp_size
                # A state mismatch must also stay local to this peer, whether
                # or not it advertises the right number of stages.
                payload["state_wires"] = wires
                response = MagicMock(status_code=200)
                response.json.return_value = payload
                manager = decode_manager(attn_tp_size=decode_tp)
                manager.kv_args.state_types = []
                with patch(
                    "sglang.srt.disaggregation.common.conn.requests.get",
                    return_value=response,
                ) as get:
                    self.assertFalse(manager.try_ensure_parallel_info("prefill:8998"))
                self.assertEqual(manager.prefill_info_table, {})
                self.assertIn("stage_aware=1", get.call_args.args[0])


class TestQueryParallelStageRegistration(CustomTestCase):
    def test_registered_tp_rank_is_the_position_in_the_stage(self):
        """Every GPU of a QP stage holds the whole KV, so it registers as the TP
        rank at its position in the stage, as attention_group_ranks lays it out."""
        for widths, cp_sizes in (((2, 4, 2), (1, 4, 1)), ((2, 8, 2), (1, 4, 1))):
            layout = PipelineLayout(widths)
            tp_groups, cp_groups = layout.attention_group_ranks(cp_sizes)
            start, width = layout.offsets[1], widths[1]
            for rank in range(start, start + width):
                tp_group = next(g for g in tp_groups if rank in g)
                cp_group = next(g for g in cp_groups if rank in g)
                manager = SimpleNamespace()
                manager.query_parallel_stage = True
                manager.attn_tp_size = len(tp_group)
                manager.attn_tp_rank = tp_group.index(rank)
                manager.attn_cp_size = len(cp_group)
                manager.attn_cp_rank = cp_group.index(rank)
                with self.subTest(widths=widths, rank=rank):
                    self.assertEqual(
                        CommonKVManager._registered_attn_tp_cp(manager),
                        ((width, rank - start), (1, 0)),
                    )

    def test_sender_ids_are_unique_across_unequal_stages(self):
        widths = [2, 4, 2]
        ids = []
        with published_topology():
            for stage, width in enumerate(widths):
                for lane in range(width):
                    with get_parallel().override(
                        tp_size=width,
                        attn_tp_size=width,
                        moe_tp_size=width,
                        pp_size=len(widths),
                        pp_stage_tp_sizes=widths,
                        pp_rank=stage,
                        tp_rank=lane,
                        attn_tp_rank=lane,
                        moe_tp_rank=lane,
                    ):
                        ids.append(CommonKVManager._prefill_unique_rank(None))
        self.assertEqual(sorted(ids), list(range(sum(widths))))


class TestGlmLoopStageTransferOffset(CustomTestCase):
    def test_stage_offsets_skip_window_only_later_cycle_slots(self):
        """With the window sub-pool a GLM loop's later-cycle slots hold only window
        rows, so a decode's full-length KV and index lists have 78 entries for a
        26/28/2/24 layout. Slot offsets 0/26/82 must become 0/26/54 in the full
        list and 0/0/28 in the window list, or the coda's slice runs off the end."""
        from sglang.srt.configs.glm_loop import (
            GLM_LOOP_ARCHITECTURE,
            GlmLoopTextConfig,
        )
        from sglang.srt.configs.model_config import get_hybrid_layer_ids
        from sglang.srt.disaggregation.prefill import _set_stage_list_offsets

        text = SimpleNamespace(
            model_type=GlmLoopTextConfig.model_type,
            loop_prelude_layers=26,
            loop_layers=28,
            loop_cycles=2,
            loop_coda_layers=24,
            num_hidden_layers=106,
        )
        swa_ids, full_ids = get_hybrid_layer_ids([GLM_LOOP_ARCHITECTURE], text)
        model_config = SimpleNamespace(
            hf_text_config=text,
            full_attention_layer_ids=full_ids,
            swa_attention_layer_ids=swa_ids,
        )
        router = SimpleNamespace(wrapped_view=lambda: None)
        for start, full, window in ((0, 0, 0), (26, 26, 0), (82, 54, 28)):
            with self.subTest(start=start):
                kv_args = SimpleNamespace()
                _set_stage_list_offsets(
                    kv_args,
                    pool=SimpleNamespace(start_layer=start, layer_router=router),
                    model_config=model_config,
                    layer_shard_enabled=False,
                )
                self.assertEqual(
                    (kv_args.prefill_start_layer, kv_args.prefill_swa_start_layer),
                    (full, window),
                )


class TestUnequalPipelineBroadcast(CustomTestCase):
    def test_each_rank_receives_its_lane_source_on_the_first_stage(self):
        layout = PipelineLayout((2, 4, 2))
        objects = [f"r{rank}" for rank in range(8)]
        transport = SimpleNamespace(
            cpu_group=None,
            device_group=None,
            all_gather_object=lambda obj: list(objects),
        )
        received = [
            UnequalPipelineGroup(transport, layout, rank).broadcast_object(
                objects[rank], src=0
            )
            for rank in range(8)
        ]
        self.assertEqual(received, ["r0", "r1", "r0", "r1", "r0", "r1", "r0", "r1"])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
