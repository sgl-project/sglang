"""Transitional inline parity suite; not evidence of runtime support."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.disaggregation.role_switch.local import role_switch_dsv4 as adapter
from sglang.srt.disaggregation.role_switch.local.role_switch_config import (
    dsv4_role_switch_enabled,
    fixed_deepep_reject_reason,
    local_carry_enabled,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def config(**changes):
    values = dict(
        enable_pd_role_switch=True,
        pd_role_switch_local=True,
        disaggregation_mode="prefill",
        device="cuda",
        nnodes=1,
        dp_size=1,
        tp_size=4,
        ep_size=4,
        moe_dp_size=1,
        enable_dp_attention_local_control_broadcast=False,
        attn_cp_size=4,
        attn_dp_size=1,
        enable_prefill_cp=True,
        cp_strategy="interleave",
        moe_a2a_backend="deepep",
        deepep_mode="auto",
        enable_kv_cache_sharding=False,
        enable_two_batch_overlap=False,
        enable_single_batch_overlap=False,
        elastic_ep_backend=None,
        enable_eplb=False,
        pp_size=1,
        dcp_size=1,
        speculative_algorithm=None,
    )
    values.update(changes)
    return SimpleNamespace(**values)


class TestFixedDeepEPConfig(unittest.TestCase):
    def test_supported(self):
        self.assertIsNone(fixed_deepep_reject_reason(config(), is_dsv4=True))

    def test_guards(self):
        for changes in (
            dict(enable_pd_role_switch=False),
            dict(disaggregation_mode="decode"),
            dict(device="cpu"),
            dict(nnodes=2),
            dict(dp_size=2),
            dict(tp_size=8),
            dict(ep_size=1),
            dict(moe_dp_size=2),
            dict(enable_dp_attention_local_control_broadcast=True),
            dict(attn_cp_size=2),
            dict(attn_dp_size=4),
            dict(enable_prefill_cp=False),
            dict(cp_strategy="zigzag"),
            dict(moe_a2a_backend="deepep_v2"),
            dict(deepep_mode="normal"),
            dict(enable_kv_cache_sharding=True),
            dict(enable_two_batch_overlap=True),
            dict(enable_single_batch_overlap=True),
            dict(elastic_ep_backend="native"),
            dict(enable_eplb=True),
        ):
            with self.subTest(changes=changes):
                self.assertIsNotNone(
                    fixed_deepep_reject_reason(config(**changes), is_dsv4=True)
                )
        self.assertIsNotNone(fixed_deepep_reject_reason(config(), is_dsv4=False))

    def test_local_flag_includes_carry_and_ignores_removed_envs(self):
        with patch(
            "sglang.srt.disaggregation.role_switch.local.role_switch_config.get_disagg",
            return_value=config(pd_role_switch_local=False),
        ):
            self.assertFalse(local_carry_enabled())
            self.assertFalse(dsv4_role_switch_enabled())
        with patch(
            "sglang.srt.disaggregation.role_switch.local.role_switch_config.get_disagg",
            return_value=config(),
        ):
            self.assertTrue(dsv4_role_switch_enabled())
            self.assertTrue(local_carry_enabled())


class TestStartupHook(unittest.TestCase):
    def test_unverified_role_specific_cache_and_offload_are_rejected(self):
        for name in (
            "enable_hierarchical_cache",
            "enable_lmcache",
            "enable_session_radix_cache",
            "disaggregation_decode_enable_radix_cache",
            "disaggregation_decode_enable_offload_kvcache",
            "enable_mixed_chunk",
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, name):
                self.run_hook(**{name: True})

    def setUp(self):
        from sglang.srt.environ import envs

        self.enterContext(envs.SGLANG_RUST_SERVER.override(False))
        self.enterContext(
            patch(
                "sglang.srt.disaggregation.role_switch.local.resolution.model_config_of",
                return_value=SimpleNamespace(
                    hf_config=SimpleNamespace(architectures=["DeepseekV4ForCausalLM"])
                ),
            )
        )

    def run_hook(self, **changes):
        from sglang.srt.disaggregation.role_switch import bootstrap

        # A process entry installs the provider before args are resolved.
        bootstrap.install()
        from sglang.srt.arg_groups.overrides import declare_resolution
        from sglang.srt.arg_groups.pd_disaggregation_hook import (
            handle_pd_disaggregation,
        )
        from sglang.srt.server_args import ServerArgs

        # Test the real hook and resolution layer without model downloads or
        # CP platform validation, which belong to the earlier startup passes.
        sa = ServerArgs(model_path="dummy")
        values = config(**changes).__dict__.copy()
        values.setdefault("disaggregation_transfer_backend", "mooncake_tcp")
        declare_resolution(sa, "test_fixed_deepep", **values)
        from sglang.srt.disaggregation.role_switch.local.resolution import pd

        pd(sa, handle_pd_disaggregation)
        return sa

    def test_implicit_ep4_is_normalized_and_accepted(self):
        from sglang.srt.arg_groups.model_override_base import resolved_view

        self.assertEqual(resolved_view(self.run_hook(ep_size=1)).ep_size, 4)

    def test_unreviewed_transport_and_missing_graph_are_rejected_early(self):
        for changes, message in (
            ({"disaggregation_transfer_backend": "mori"}, "Mooncake"),
            ({"disaggregation_transfer_backend": "nixl"}, "Mooncake"),
            ({"language_only": True}, "encoder disaggregation"),
            ({"disable_cuda_graph": True}, "decode CUDA graphs"),
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaisesRegex(ValueError, message),
            ):
                self.run_hook(**changes)

    def test_unsupported_combinations_still_rejected(self):
        for changes, marker in (
            ({"pp_size": 2}, "pipeline parallelism"),
            ({"dcp_size": 2}, "decode context parallelism"),
            ({"speculative_algorithm": "EAGLE3"}, "speculative decoding"),
            (
                {"enable_dp_attention_local_control_broadcast": True},
                "local control broadcast",
            ),
            ({"enable_pd_role_switch": False}, "requires --enable-pd-role-switch"),
            ({"deepep_mode": "normal"}, "requires --deepep-mode auto"),
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaisesRegex(ValueError, marker),
            ):
                self.run_hook(**changes)

    def test_disabled_switch_keeps_original_deepep_rejection(self):
        with self.assertRaisesRegex(ValueError, "expert parallelism"):
            self.run_hook(pd_role_switch_local=False)

    def test_local_startup_matrix(self):
        for changes in (
            {"tp_size": 8},
            {"ep_size": 8},
            {"nnodes": 2},
            {"dp_size": 2},
            {"disaggregation_mode": "decode"},
            {"disaggregation_mode": "null"},
        ):
            with (
                self.subTest(changes=changes),
                self.assertRaisesRegex(ValueError, "--pd-role-switch-local"),
            ):
                self.run_hook(**changes)
        with patch(
            "sglang.srt.disaggregation.role_switch.local.resolution.model_config_of",
            return_value=SimpleNamespace(
                hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"])
            ),
        ):
            with self.assertRaisesRegex(ValueError, "DeepSeek-V4"):
                self.run_hook()

    def test_basic_remote_switch_not_auto_enabled_for_dsv4(self):
        self.run_hook(
            pd_role_switch_local=False,
            moe_a2a_backend="none",
            ep_size=1,
            attn_cp_size=1,
            enable_prefill_cp=False,
            cp_strategy=None,
        )

    def test_controller_requires_local_and_one_decision_maker(self):
        for changes in ({"pd_role_switch_local": False}, {"tokenizer_worker_num": 2}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.run_hook(
                    pd_role_switch_controller_config={"decode_cuda_graph_memory_gb": 2},
                    **changes,
                )


class TestRoleAdapter(unittest.TestCase):
    def test_model_embedding_layout_is_replicated_only_for_dp_or_new_switch(self):
        from sglang.srt.models import deepseek_v4 as model

        cfg = SimpleNamespace(hidden_size=16, vocab_size=64)
        parallel = SimpleNamespace(pp_group=SimpleNamespace(is_first_rank=True))
        for switch, dp, expected_tp in (
            (False, False, True),
            (True, False, False),
            (False, True, False),
        ):
            with (
                self.subTest(switch=switch, dp=dp),
                patch(
                    "sglang.srt.models.deepseek_v4.get_parallel",
                    return_value=parallel,
                ),
                patch.object(
                    parallel,
                    "requires_rank_local_token_rows",
                    return_value=switch,
                    create=True,
                ),
                patch.object(model, "is_dp_attention_enabled", return_value=dp),
                patch.object(
                    model,
                    "VocabParallelEmbedding",
                    side_effect=RuntimeError("stop after embedding"),
                ) as embedding,
            ):
                with self.assertRaisesRegex(RuntimeError, "stop after embedding"):
                    model.DeepseekV4Model(cfg)
                self.assertEqual(embedding.call_args.kwargs["enable_tp"], expected_tp)

    def test_output_state_gathers_dp_hidden_states_and_restores_sampling_groups(self):
        chunk_group, tp_group, singleton = object(), object(), object()
        logits = SimpleNamespace(
            do_tensor_parallel_all_gather=True,
            use_attn_tp_group=False,
            do_tensor_parallel_all_gather_dp_attn=False,
            _sharded_verify_eligible=True,
            input_logprob_processor=SimpleNamespace(chunking_group=chunk_group),
        )
        sampler = SimpleNamespace(tp_sync_group=tp_group, cp_sync_group=None)
        runner = SimpleNamespace(
            model=SimpleNamespace(logits_processor=logits), sampler=sampler
        )
        parallel = SimpleNamespace(
            attn_tp_group=SimpleNamespace(device_group=singleton)
        )
        with patch.object(adapter, "get_parallel", return_value=parallel):
            for _ in range(2):
                adapter.sync_output_state(runner, "decode")
                self.assertTrue(logits.do_tensor_parallel_all_gather_dp_attn)
                self.assertIsNone(logits.input_logprob_processor.chunking_group)
                self.assertIs(sampler.tp_sync_group, singleton)
                adapter.sync_output_state(runner, "prefill")
                self.assertFalse(logits.do_tensor_parallel_all_gather_dp_attn)
                self.assertTrue(logits._sharded_verify_eligible)
                self.assertIs(
                    logits.input_logprob_processor.chunking_group, chunk_group
                )
                self.assertIs(sampler.tp_sync_group, tp_group)

    def test_width_repoint_and_adapter_roundtrip_restore_groups(self):
        from sglang.srt.disaggregation.role_switch.local import topology as layout

        cp_group, singleton, ep_group = object(), object(), object()
        parallel = SimpleNamespace(
            tp_size=4,
            tp_rank=2,
            attn_tp_size=1,
            attn_tp_group=singleton,
            attn_cp_size=4,
            attn_cp_rank=2,
            attn_cp_group=cp_group,
            attn_dp_size=1,
            attn_dp_rank=0,
            cp_strategy="interleave",
            moe_dp_rank=2,
            moe_dp_group=cp_group,
            moe_ep_size=4,
            moe_ep_group=ep_group,
        )
        parallel.override_permanently = lambda **values: parallel.__dict__.update(
            values
        )
        flags = SimpleNamespace(dp=SimpleNamespace(enabled=False))
        scheduler = SimpleNamespace()
        with (
            patch.object(adapter, "dsv4_role_switch_enabled", return_value=True),
            patch.object(adapter, "get_parallel", return_value=parallel),
            patch.object(adapter, "get_flags", return_value=flags),
            patch.object(layout, "get_parallel", return_value=parallel),
            patch.object(layout, "_set_cp_strategy"),
            patch("sglang.srt.layers.dp_attention.require_mlp_sync", return_value=True),
        ):
            for _ in range(2):
                layout._repoint_parallel_width_for_role_switch("decode", scheduler)
                adapter.sync_role_state(scheduler, "decode")
                self.assertEqual(parallel.attn_dp_rank, 2)
                self.assertIs(parallel.attn_cp_group, singleton)
                layout._repoint_parallel_width_for_role_switch("prefill", scheduler)
                adapter.sync_role_state(scheduler, "prefill")
                self.assertIs(parallel.attn_cp_group, cp_group)
                self.assertIs(parallel.moe_dp_group, cp_group)
                self.assertIs(parallel.moe_ep_group, ep_group)
                self.assertEqual(parallel.attn_cp_rank, 2)

    def test_idle_preflight_observes_busy_remote_rank(self):
        scheduler = SimpleNamespace(
            is_fully_idle=lambda: True, request_lists=lambda: {}
        )
        parallel = SimpleNamespace(tp_group=SimpleNamespace(cpu_group=object()))
        with (
            patch.object(adapter, "dsv4_role_switch_enabled", return_value=True),
            patch.object(adapter, "get_parallel", return_value=parallel),
            patch(
                "torch.distributed.all_reduce",
                side_effect=lambda tensor, **kw: tensor.zero_(),
            ),
        ):
            self.assertFalse(adapter.globally_idle(scheduler))
            self.assertEqual(adapter.minimum_graph_headroom(2.0), 0.0)

    def test_disabled_is_noop(self):
        with patch.object(adapter, "dsv4_role_switch_enabled", return_value=False):
            scheduler = SimpleNamespace(is_fully_idle=lambda: True)
            self.assertTrue(adapter.globally_idle(scheduler))
            adapter.sync_role_state(scheduler, "decode")
            adapter.release_drained_carry(scheduler, "prefill")

    def test_sync_restores_cp_alias_and_updates_dp_flags(self):
        group, ep, singleton = object(), object(), object()
        parallel = SimpleNamespace(
            moe_dp_rank=2,
            moe_dp_group=group,
            moe_ep_size=4,
            moe_ep_group=ep,
            attn_tp_group=singleton,
            attn_cp_size=1,
            attn_dp_size=4,
        )
        parallel.override_permanently = lambda **values: parallel.__dict__.update(
            values
        )
        flags = SimpleNamespace(dp=SimpleNamespace(enabled=False))
        scheduler = SimpleNamespace()
        with (
            patch.object(adapter, "dsv4_role_switch_enabled", return_value=True),
            patch.object(adapter, "get_parallel", return_value=parallel),
            patch.object(adapter, "get_flags", return_value=flags),
            patch("sglang.srt.layers.dp_attention.require_mlp_sync", return_value=True),
        ):
            adapter.sync_role_state(scheduler, "decode")
            self.assertTrue(flags.dp.enabled)
            self.assertTrue(scheduler.attn_dp_enabled)
            self.assertTrue(scheduler.require_mlp_sync)
            self.assertEqual(parallel.num_dp_ranks, 4)
            self.assertIs(parallel.moe_dp_group, singleton)
            self.assertIs(parallel.attn_cp_group, singleton)
            self.assertIs(parallel.moe_ep_group, ep)
            parallel.attn_cp_size, parallel.attn_dp_size = 4, 1
            adapter.sync_role_state(scheduler, "prefill")
            self.assertFalse(flags.dp.enabled)
            self.assertEqual(parallel.num_dp_ranks, 1)
            self.assertEqual(parallel.moe_dp_rank, 2)
            self.assertIs(parallel.moe_dp_group, group)

    def test_release_copies_does_not_send_abort_output(self):
        reqs = [MagicMock(), MagicMock()]
        scheduler = SimpleNamespace(
            disagg_carry_queue=reqs, request_retirer=MagicMock()
        )
        with (
            patch.object(adapter, "dsv4_role_switch_enabled", return_value=True),
            patch.object(adapter, "live_owner_rids", return_value=set()),
        ):
            adapter.release_drained_carry(scheduler, "decode")
            scheduler.request_retirer.release.assert_not_called()
            adapter.release_drained_carry(scheduler, "prefill")
        self.assertEqual(scheduler.request_retirer.release.call_count, 2)
        scheduler.request_retirer.abort.assert_not_called()


if __name__ == "__main__":
    unittest.main()
