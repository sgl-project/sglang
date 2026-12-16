"""Unit tests for Attn-DP2 + CP8 + EP16 topology, contracts, HiCache, and PD."""

from __future__ import annotations

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups import cp_tp_group_sharing_hook as hook
from sglang.srt.disaggregation.base.conn import KVArgs
from sglang.srt.disaggregation.common.conn import CommonKVManager, CommonKVReceiver
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.layers.layer_boundary import (
    BatchVariant,
    SumGroup,
    TokenAxis,
    append_stages,
    declare_attn,
    declare_ffn,
    layer_stack,
)
from sglang.srt.layers.layer_boundary.layout import Layout
from sglang.srt.layers.linear import (
    ReplicatedParallelGroup,
    resolve_linear_parallel_group,
)
from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.storage.mooncake_store import mooncake_store
from sglang.srt.runtime_context import (
    get_context,
    get_parallel,
    linear_attn_parallel_group,
    linear_attn_tp_rank,
    linear_attn_tp_size,
)
from sglang.test import boundary_fixtures as fixture
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")


def _resolve_cp_tp_sharing(
    *,
    arch: str = "Glm5NextForConditionalGeneration",
    tp_size: int = 16,
    attn_dp_size: int = 2,
    attn_cp_size: int = 8,
    ep_size: int = 16,
    cp_strategy: str = "interleave",
    disaggregation_mode: str = "prefill",
    num_key_heads: int = 16,
    num_value_heads: int = 16,
    is_npu: bool = True,
):
    cfg = SimpleNamespace(
        enable_prefill_cp=True,
        tp_size=tp_size,
        dp_size=1,
        cp_strategy=cp_strategy,
        speculative_algorithm=None,
        enable_dsa_cache_layer_split=False,
        dcp_size=1,
        enable_mixed_chunk=False,
        moe_dp_size=1,
        enable_waterfill=False,
        pp_size=1,
        disaggregation_mode=disaggregation_mode,
        disaggregation_transfer_backend="mooncake",
        cuda_graph_config=None,
        model_path="zai-org/GLM-5.3-Flash",
    )
    view = SimpleNamespace(
        attn_cp_size=attn_cp_size,
        attn_dp_size=attn_dp_size,
        ep_size=ep_size,
        moe_a2a_backend="ascend_ops" if is_npu else "none",
    )
    model = SimpleNamespace(hf_config=SimpleNamespace(architectures=[arch]))
    linear = SimpleNamespace(
        linear_num_key_heads=num_key_heads,
        linear_num_value_heads=num_value_heads,
    )
    platform = SimpleNamespace(is_npu=is_npu, is_sm100_or_sm110=False)
    with (
        patch.object(hook, "resolving_view", return_value=cfg),
        patch.object(hook, "resolved_view", return_value=view),
        patch.object(hook, "mambaish_config", return_value=linear),
        patch.object(hook, "get_platform", return_value=platform),
        patch.object(hook.envs.SGLANG_DISAGG_STAGING_BUFFER, "get", return_value=False),
        patch.object(hook, "with_phase", return_value=None),
        patch.object(hook, "declare_resolution") as declare,
    ):
        hook.resolve_cp_tp_group_sharing(object(), model)
        return declare.call_args.kwargs


class TestCpTpGroupSharingDp2Cp8(CustomTestCase):
    def test_accepts_glm5_next_dp2_cp8_and_dp1_cp16(self):
        dp2_cp8 = _resolve_cp_tp_sharing(
            tp_size=16, attn_dp_size=2, attn_cp_size=8, ep_size=16
        )
        self.assertTrue(dp2_cp8["enable_cp_tp_group_sharing"])

        dp1_cp16 = _resolve_cp_tp_sharing(
            tp_size=16, attn_dp_size=1, attn_cp_size=16, ep_size=16
        )
        self.assertTrue(dp1_cp16["enable_cp_tp_group_sharing"])

    def test_rejects_invalid_dp2_cp4_and_head_mismatch(self):
        with self.assertRaisesRegex(
            ValueError, "attn-cp-size \\* --attn-dp-size == --tp-size"
        ):
            _resolve_cp_tp_sharing(tp_size=16, attn_dp_size=2, attn_cp_size=4)

        with self.assertRaisesRegex(
            ValueError, "must be divisible by --attn-cp-size=8"
        ):
            _resolve_cp_tp_sharing(
                tp_size=16, attn_dp_size=2, attn_cp_size=8, num_key_heads=12
            )

        with self.assertRaisesRegex(ValueError, "--attn-cp-size == --tp-size"):
            _resolve_cp_tp_sharing(
                arch="Qwen4ExpForConditionalGeneration",
                tp_size=16,
                attn_dp_size=2,
                attn_cp_size=8,
                cp_strategy="zigzag",
                ep_size=16,
                is_npu=False,
            )


class TestLinearGroupAndLayerBoundaryDp2Cp8(CustomTestCase):
    def test_linear_attn_parallel_group_and_linear_resolution(self):
        with get_context().override_server_args(
            tp_size=16,
            attn_dp_size=2,
            attn_cp_size=8,
            enable_prefill_cp=True,
            enable_cp_tp_group_sharing=True,
        ):
            with get_parallel().override(
                tp_size=16,
                tp_rank=11,
                attn_dp_size=2,
                attn_dp_rank=1,
                attn_cp_size=8,
                attn_cp_rank=3,
                attn_tp_size=1,
                attn_tp_rank=0,
                enable_cp_tp_group_sharing=True,
                attn_cp_group=SimpleNamespace(
                    name="attn_cp_dp1",
                    rank_in_group=3,
                    world_size=8,
                    ranks=list(range(8, 16)),
                ),
            ):
                self.assertEqual(linear_attn_parallel_group(), "attn_cp")
                self.assertEqual(linear_attn_tp_size(), 8)
                self.assertEqual(linear_attn_tp_rank(), 3)
                self.assertEqual(resolve_linear_parallel_group("attn_cp"), (3, 8))
                self.assertEqual(
                    resolve_linear_parallel_group(
                        ReplicatedParallelGroup("attn_cp", 2)
                    ),
                    (1, 4),
                )

        with get_context().override_server_args(
            tp_size=16,
            attn_dp_size=1,
            attn_cp_size=16,
            enable_prefill_cp=True,
            enable_cp_tp_group_sharing=True,
        ):
            with get_parallel().override(
                tp_size=16,
                tp_rank=5,
                attn_dp_size=1,
                attn_dp_rank=0,
                attn_cp_size=16,
                attn_cp_rank=5,
                attn_tp_size=1,
                attn_tp_rank=0,
                enable_cp_tp_group_sharing=True,
            ):
                self.assertEqual(linear_attn_parallel_group(), "tp")
                self.assertEqual(linear_attn_tp_size(), 16)
                self.assertEqual(linear_attn_tp_rank(), 5)

    def test_layer_boundary_kda_and_dsa_contracts_dp2_cp8(self):
        parallel = fixture.parallel_of(
            attn_dp=2,
            attn_tp=1,
            attn_cp=8,
            attn_dp_rank=1,
            attn_cp_rank=2,
            tp_rank=10,
            enable_prefill_cp=True,
            enable_cp_tp_group_sharing=True,
            moe_dense_tp_size=1,
            moe_ep_size=16,
            moe_tp_size=1,
            attn_cp_group=SimpleNamespace(name="attn_cp", ranks=list(range(8, 16))),
        )
        with (
            fixture.planning(parallel, a2a=True, dsa_cp=True),
            get_parallel().override(enable_cp_tp_group_sharing=True),
            layer_stack(),
        ):
            kda_attn = declare_attn(tp_group=SumGroup.ATTN_CP)
            kda_moe = declare_ffn(sparse=True)
            dsa_attn = declare_attn(tp_group=SumGroup.ATTN_TP)
            dsa_moe = declare_ffn(sparse=True)
            norm = fixture.Norm()
            b_kda, b_kda_moe, b_dsa, _ = append_stages(
                (kda_attn, norm),
                (kda_moe, norm),
                (dsa_attn, norm),
                (dsa_moe, norm),
            )

        dp_local_seq = Layout(frozenset({TokenAxis.ATTN_DP}))
        rank_local_cp = Layout(frozenset({TokenAxis.ATTN_DP, TokenAxis.ATTN_CP}))

        kda_edge = b_kda.plan.edges[BatchVariant.CONTEXT_PARALLEL].incoming
        self.assertEqual(kda_edge.need.layout, dp_local_seq)
        kda_moe_edge = b_kda_moe.plan.edges[BatchVariant.CONTEXT_PARALLEL].incoming
        self.assertEqual(kda_moe_edge.produced.layout, dp_local_seq)
        self.assertEqual(kda_moe_edge.need.layout, rank_local_cp)
        self.assertEqual(kda_moe_edge.produced.group, SumGroup.ATTN_CP)
        self.assertTrue(kda_moe_edge.produced.always_partial)

        dsa_edge = b_dsa.plan.edges[BatchVariant.CONTEXT_PARALLEL].incoming
        self.assertEqual(dsa_edge.need.layout, rank_local_cp)
        self.assertIsNone(dsa_edge.produced.group)

        # Token-order KDA with ATTN_CP also resolves cleanly under DP2+CP8.
        with (
            fixture.planning(parallel, a2a=True, dsa_cp=True),
            get_parallel().override(enable_cp_tp_group_sharing=True),
            layer_stack(),
        ):
            tok_kda = declare_attn(tp_group=SumGroup.ATTN_CP, in_token_order=True)
            b_tok, b_tok_moe = append_stages(
                (tok_kda, norm), (declare_ffn(sparse=True), norm)
            )
        tok_edge = b_tok.plan.edges[BatchVariant.CONTEXT_PARALLEL].incoming
        self.assertEqual(tok_edge.need.layout, dp_local_seq)
        self.assertTrue(tok_edge.need.in_token_order)
        tok_moe_edge = b_tok_moe.plan.edges[BatchVariant.CONTEXT_PARALLEL].incoming
        self.assertEqual(tok_moe_edge.produced.layout, dp_local_seq)
        self.assertEqual(tok_moe_edge.produced.group, SumGroup.ATTN_CP)

        # Invalid combinations remain guarded (binding happens when layer_stack exits).
        with self.assertRaises(NotImplementedError):
            with (
                fixture.planning(parallel, a2a=True, dsa_cp=True),
                get_parallel().override(enable_cp_tp_group_sharing=True),
                layer_stack(),
            ):
                append_stages((declare_attn(tp_group=SumGroup.TP), norm))
        with self.assertRaises(NotImplementedError):
            with (
                fixture.planning(parallel, a2a=True, dsa_cp=True),
                get_parallel().override(enable_cp_tp_group_sharing=True),
                layer_stack(),
            ):
                append_stages(
                    (declare_attn(tp_group=SumGroup.ATTN_TP, in_token_order=True), norm)
                )


class TestDisaggregationDp2Cp8ToDp16(CustomTestCase):
    @staticmethod
    def _make_prefill_manager(engine_rank: int, *, kv_shard_size: int = 1):
        mgr = object.__new__(MooncakeKVManager)
        mgr.attn_tp_size = 1
        mgr.attn_tp_rank = 0
        mgr.attn_cp_size = 8
        mgr.attn_cp_rank = engine_rank % 8
        mgr.attn_dp_size = 2
        mgr.attn_dp_rank = engine_rank // 8
        mgr.state_tp_size = 8
        mgr.kv_shard_size = kv_shard_size
        mgr.kv_shard_rank = engine_rank % kv_shard_size if kv_shard_size > 1 else 0
        mgr.kv_shard_state_peer_only = kv_shard_size > 1
        mgr.is_mla_backend = True
        mgr.is_hybrid_mla_backend = True
        mgr.pp_size = 1
        mgr.pp_rank = 0
        mgr.kv_args = KVArgs()
        mgr.kv_args.engine_rank = engine_rank
        mgr.aux_writer_tp = None
        return mgr

    def test_prefill_registration_peer_matching_and_skip_flags(self):
        with get_parallel().override(
            tp_size=16,
            attn_dp_size=2,
            attn_cp_size=8,
            attn_tp_size=1,
            moe_ep_size=16,
            moe_dp_size=1,
            moe_tp_size=1,
            enable_cp_tp_group_sharing=True,
            enable_dsa_cache_layer_split=False,
        ):
            for rank in range(16):
                mgr = self._make_prefill_manager(rank)
                mgr.aux_writer_tp = mgr._resolve_aux_writer_tp()
                self.assertEqual(mgr._registered_attn_tp_cp(), ((8, rank % 8), (1, 0)))

                # Both DP0 (0..7) and DP1 (8..15) match decode dst_tp_rank % 8.
                matched = [d for d in range(16) if mgr._is_request_peer(d)]
                self.assertEqual(matched, [rank % 8, (rank % 8) + 8])

                # Only CP rank 0 in each DP group sends replicated KV and aux.
                peer_info = SimpleNamespace(dst_attn_tp_size=1)
                skip_kv, skip_state = mgr._get_dsa_cache_transfer_skip_flags(peer_info)
                self.assertEqual(skip_kv, (rank % 8) != 0)
                self.assertFalse(skip_state)
                self.assertEqual(
                    mgr._is_aux_writer(dst_tp_rank=0, dst_attn_tp_size=1),
                    (rank % 8) == 0,
                )

                # With KV page sharding, every CP rank owns disjoint pages and sends KV.
                sharded_mgr = self._make_prefill_manager(rank, kv_shard_size=8)
                sharded_skip_kv, _ = sharded_mgr._get_dsa_cache_transfer_skip_flags(
                    peer_info
                )
                self.assertFalse(sharded_skip_kv)

    def test_decode_dp16_pairs_all_8_hybrid_prefill_ranks_as_real_senders(self):
        decode = object.__new__(CommonKVManager)
        decode.attn_tp_size = 1
        decode.attn_tp_rank = 0
        decode.attn_cp_size = 1
        decode.attn_cp_rank = 0
        decode.pp_size = 1
        decode.pp_rank = 0
        decode.is_mla_backend = True
        decode.is_hybrid_mla_backend = True
        decode.enable_all_cp_ranks_for_transfer = True
        decode.kv_args = SimpleNamespace(engine_rank=0)

        prefill_info = SimpleNamespace(
            attn_tp_size=8,
            attn_cp_size=1,
            pp_size=1,
            enable_kv_cache_sharding=False,
            enable_dsa_cache_layer_split=False,
        )
        decode._resolve_rank_mapping(prefill_info)
        self.assertEqual(prefill_info.target_tp_ranks, list(range(8)))
        self.assertEqual(prefill_info.target_tp_rank, 0)
        self.assertEqual(prefill_info.required_dst_info_num, 1)
        self.assertEqual(prefill_info.required_prefill_response_num, 8)

        # Verify CommonKVReceiver._setup_bootstrap_infos marks all 8 as non-dummy.
        decode.connection_lock = threading.Lock()
        decode.connection_pool = {}
        decode.bootstrap_infos = {}
        receiver = object.__new__(CommonKVReceiver)
        receiver.kv_mgr = decode
        receiver.bootstrap_addr = "127.0.0.1:8998"
        receiver.prefill_dp_rank = 1
        receiver.target_tp_rank = prefill_info.target_tp_rank
        receiver.target_tp_ranks = prefill_info.target_tp_ranks
        receiver.target_cp_ranks = prefill_info.target_cp_ranks
        receiver.target_pp_ranks = prefill_info.target_pp_ranks
        receiver._connection_pool_entries = {}
        receiver._register_kv_args = lambda: True
        receiver._get_bootstrap_info_from_server = lambda dp, cp, tp, pp: {
            "rank_ip": f"10.0.0.{tp}",
            "rank_port": 9000 + tp,
        }
        receiver._setup_bootstrap_infos()
        self.assertEqual(len(receiver.bootstrap_infos), 8)
        self.assertTrue(all(not info["is_dummy"] for info in receiver.bootstrap_infos))

        # Pure MLA (non-hybrid) preserves dummy marking for ranks 1..7.
        decode.is_hybrid_mla_backend = False
        decode._resolve_rank_mapping(prefill_info)
        self.assertEqual(prefill_info.required_prefill_response_num, 1)
        decode.connection_pool.clear()
        receiver.target_tp_ranks = prefill_info.target_tp_ranks
        receiver._setup_bootstrap_infos()
        self.assertEqual(
            [info["is_dummy"] for info in receiver.bootstrap_infos],
            [False] + [True] * 7,
        )


class TestHiCacheMooncakeStorageConfigDp2Cp8(CustomTestCase):
    def test_storage_config_and_mooncake_segment_scaling(self):
        controller = object.__new__(HiCacheController)
        controller.enable_storage_metrics = False
        controller.page_size = 64
        controller.mem_pool_device = SimpleNamespace(
            layer_router=None, dtype=torch.bfloat16
        )
        controller.storage_host_pool = SimpleNamespace(
            layout="page_first", storage_format_tag=None
        )
        controller.mem_pool_host = controller.storage_host_pool

        parallel = SimpleNamespace(
            tp_rank=11,
            tp_size=16,
            attn_tp_rank=0,
            attn_tp_size=1,
            attn_cp_rank=3,
            attn_cp_size=8,
            attn_dp_rank=1,
            attn_dp_size=2,
            attn_dcp_size=1,
            attn_dcp_rank=0,
            pp_rank=0,
            pp_size=1,
            enable_cp_tp_group_sharing=True,
        )
        with (
            patch(
                "sglang.srt.managers.cache_controller.get_parallel",
                return_value=parallel,
            ),
            patch(
                "sglang.srt.managers.cache_controller.is_dp_attention_enabled",
                return_value=True,
            ),
            patch(
                "sglang.srt.managers.cache_controller.get_memory",
                return_value=SimpleNamespace(hicache_storage_key_scheme="legacy"),
            ),
            patch.object(controller, "get_attn_cp_rank_and_size", return_value=(3, 8)),
            patch.object(controller, "_build_unified_plan", return_value=None),
        ):
            cfg = controller._generate_storage_config("zai-org/GLM-5.3-Flash")

        self.assertEqual((cfg.tp_rank, cfg.tp_size), (3, 8))
        self.assertEqual((cfg.dp_rank, cfg.dp_size), (1, 2))
        self.assertEqual((cfg.attn_cp_rank, cfg.attn_cp_size), (3, 8))

        # Standard DP attention (without CP-TP sharing) preserves attn_tp_size.
        parallel_std_dp = SimpleNamespace(**vars(parallel))
        parallel_std_dp.enable_cp_tp_group_sharing = False
        parallel_std_dp.attn_tp_size = 4
        parallel_std_dp.attn_tp_rank = 2
        with (
            patch(
                "sglang.srt.managers.cache_controller.get_parallel",
                return_value=parallel_std_dp,
            ),
            patch(
                "sglang.srt.managers.cache_controller.is_dp_attention_enabled",
                return_value=True,
            ),
            patch(
                "sglang.srt.managers.cache_controller.get_memory",
                return_value=SimpleNamespace(hicache_storage_key_scheme="legacy"),
            ),
            patch.object(controller, "get_attn_cp_rank_and_size", return_value=(0, 1)),
            patch.object(controller, "_build_unified_plan", return_value=None),
        ):
            std_cfg = controller._generate_storage_config("zai-org/GLM-5.3-Flash")
        self.assertEqual((std_cfg.tp_rank, std_cfg.tp_size), (2, 4))
        self.assertEqual((std_cfg.dp_rank, std_cfg.dp_size), (1, 2))

        # Verify MooncakeStore divides global_segment_size across tp_size * dp_size * pp_size = 16.
        captured_setup = {}

        class FakeDistributedStore:
            def setup(
                self,
                local_hostname,
                metadata_server,
                global_segment_size,
                local_buffer_size,
                protocol,
                device_name,
                master_server_address,
                transfer_engine=None,
                **kwargs,
            ):
                captured_setup["per_rank_global_segment_size"] = global_segment_size
                return 0

            def register_buffer(self, *args, **kwargs):
                return 0

            def is_exist(self, key):
                return 0

        fake_cfg = mooncake_store.MooncakeStoreConfig(
            local_hostname="127.0.0.1",
            metadata_server="http://127.0.0.1:8080/metadata",
            global_segment_size=128 << 30,  # 128 GiB total across 16 NPUs
            protocol="tcp",
            device_name="",
            master_server_address="127.0.0.1:50051",
            master_metrics_port=0,
            standalone_storage=False,
            client_server_address="",
            local_buffer_size=0,
            check_server=False,
        )
        with (
            patch.object(
                mooncake_store.MooncakeStore,
                "_import_mooncake_store",
                return_value=FakeDistributedStore,
            ),
            patch.object(
                mooncake_store.MooncakeStore,
                "_import_mooncake_group_semantics",
                return_value=(None, False),
            ),
            patch.object(
                mooncake_store.MooncakeStore,
                "_replicate_config_supports",
                return_value=False,
            ),
            patch.object(
                mooncake_store.MooncakeStore,
                "_load_config",
                return_value=fake_cfg,
            ),
            patch.object(
                mooncake_store.MooncakeStore,
                "_validate_egm_store_pool",
                return_value=None,
            ),
            patch.object(
                mooncake_store.MooncakeStore,
                "_mount_hbm_segment",
                return_value=None,
            ),
        ):
            store = mooncake_store.MooncakeStore(cfg, mem_pool=None)
            self.assertEqual(store.local_rank, 3)
        self.assertEqual(
            captured_setup["per_rank_global_segment_size"], (128 << 30) // 16
        )

    def test_ascend_ops_fused_op_shards_dp_rows_by_attn_cp_size(self):
        from sglang.srt.layers.moe.token_dispatcher import ascend_ops as disp
        from sglang.srt.layers.moe.utils import AscendOpsConfig
        from sglang.srt.runtime_context import get_forward

        d = object.__new__(disp.AscendOpsDispatcher)
        d.ep_group = None
        d.ep_size = 16
        d._fused_prefill_capacity = 2048
        d._fused_decode_capacity = 96
        d._fused_buffer_capacity = 2048
        d.moe_ascend_ops_config = AscendOpsConfig(prefill="fused_op", decode="fused_op")

        hs = torch.zeros(2048, 8)
        ids = torch.zeros(2048, 2, dtype=torch.int32)
        weights = torch.ones(2048, 2)
        with (
            patch.object(disp, "is_dp_attention_enabled", return_value=True),
            patch.object(
                disp,
                "get_parallel",
                return_value=SimpleNamespace(attn_tp_size=1, attn_cp_size=8),
            ),
            get_forward().scoped(moe_input_attn_tp_sliced=False),
        ):
            with patch.object(
                disp, "get_dp_global_num_tokens", return_value=[16384, 16384]
            ):
                out = d._dispatch_fused_op(hs, weights, ids, is_prefill=True)
            self.assertEqual(out.hidden_states.shape[0], 2048)

            with (
                patch.object(
                    disp, "get_dp_global_num_tokens", return_value=[16392, 16384]
                ),
                self.assertRaisesRegex(ValueError, "2049"),
            ):
                d._dispatch_fused_op(hs, weights, ids, is_prefill=True)


if __name__ == "__main__":
    unittest.main()
