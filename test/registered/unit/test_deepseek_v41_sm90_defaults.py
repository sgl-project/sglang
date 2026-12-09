"""Unit tests for DeepSeek-V4.1 SM90 (Hopper/H200) serving defaults, DSpark
DP-attention deadlock/CUDA-graph safeguards, and SWA window eviction metrics."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

import time
import unittest
from collections import OrderedDict
from types import SimpleNamespace
from unittest.mock import patch

from prometheus_client import CollectorRegistry

from sglang.srt.arg_groups import deepseek_v4_hook, overrides, speculative_hook
from sglang.srt.arg_groups.engram_config import EngramConfig, EngramPlacement
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.model_overrides import deepseek_v4 as dsv4_override
from sglang.srt.arg_groups.overrides import validate_declarations
from sglang.srt.entrypoints.openai.serving_base import (
    SESSION_LINEAGE_SEP,
    extract_session_routing_key,
)
from sglang.srt.environ import envs
from sglang.srt.managers import data_parallel_controller as dpc_module
from sglang.srt.managers.data_parallel_controller import (
    DataParallelController,
    DPBudget,
)
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache
from sglang.srt.model_executor.cuda_graph_config import (
    CudaGraphConfig,
    Phase,
    with_phase,
)
from sglang.srt.observability.metrics_collector import RadixCacheMetricsCollector
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.test_utils import CustomTestCase


def _fake_dsv41_model_config(*, is_fp4_experts: bool = True):
    hf_config = SimpleNamespace(
        architectures=["DeepseekV4ForCausalLM"],
        model_type="deepseek_v41",
        hidden_size=5120,
        moe_intermediate_size=2304,
        engram_n_heads=8,
        engram_max_ngram_size=4,
    )
    return SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=hf_config,
        nvfp4_moe_meta=None,
        is_fp4_experts=is_fp4_experts,
    )


class TestDeepSeekV41Sm90Overrides(CustomTestCase):
    def _run_overrides(
        self,
        *,
        tp_size: int = 4,
        ep_size: int = 1,
        attn_dp_size: int = 1,
        is_sm90: bool = True,
        is_sm100: bool = False,
        has_humming: bool = True,
        has_flashinfer: bool = True,
        moe_runner_backend: str = "auto",
        prefill_decode_interval=None,
    ):
        server_args = ServerArgs(
            model_path="dummy-dsv41",
            device="cuda",
            tp_size=tp_size,
            ep_size=ep_size,
            dp_size=attn_dp_size,
            attn_dp_size=attn_dp_size,
            moe_runner_backend=moe_runner_backend,
            prefill_decode_interval=prefill_decode_interval,
        )
        model_cfg = _fake_dsv41_model_config()
        with (
            override_platform(
                is_cuda=True,
                is_hip=False,
                is_sm90=is_sm90,
                is_sm100=is_sm100,
                is_sm120=False,
            ),
            patch.object(dsv4_override, "model_config_of", return_value=model_cfg),
            patch.object(
                dsv4_override, "_is_humming_available", return_value=has_humming
            ),
            patch.object(
                dsv4_override, "is_flashinfer_available", return_value=has_flashinfer
            ),
        ):
            updates = dsv4_override._deepseek_v4_overrides(
                server_args, model_cfg.hf_config
            )
        validate_declarations(server_args, [("_deepseek_v4_overrides", updates)])
        return updates

    def test_sm90_prefers_humming_and_sets_prefill_decode_interval(self):
        tp4 = self._run_overrides(
            tp_size=4, ep_size=1, attn_dp_size=1, has_humming=True
        )
        self.assertEqual(tp4["moe_runner_backend"], "humming")
        self.assertEqual(tp4["prefill_decode_interval"], 8)

        dep4 = self._run_overrides(
            tp_size=4, ep_size=4, attn_dp_size=4, has_humming=True
        )
        self.assertEqual(dep4["moe_runner_backend"], "humming")
        self.assertEqual(dep4["prefill_decode_interval"], 4)

    def test_sm90_without_humming_avoids_unaligned_flashinfer_mxfp4_crash(self):
        # 2304 // 4 = 576 and 2304 // 8 = 288 are not multiples of 128;
        # flashinfer_mxfp4 raises ValueError at weight creation.
        for tp_size in (4, 8):
            with self.subTest(tp_size=tp_size):
                updates = self._run_overrides(
                    tp_size=tp_size, ep_size=1, has_humming=False, has_flashinfer=True
                )
                self.assertEqual(updates["moe_runner_backend"], "marlin")

        # Under EP=4 (moe_tp_size=1), intermediate_per_partition=2304 is 128-aligned.
        ep4 = self._run_overrides(
            tp_size=4, ep_size=4, has_humming=False, has_flashinfer=True
        )
        self.assertEqual(ep4["moe_runner_backend"], "flashinfer_mxfp4")

    def test_sm100_keeps_flashinfer_mxfp4_and_respects_explicit_user_flags(self):
        sm100 = self._run_overrides(
            tp_size=4, ep_size=1, is_sm90=False, is_sm100=True, has_humming=True
        )
        self.assertEqual(sm100["moe_runner_backend"], "flashinfer_mxfp4")
        self.assertNotIn("prefill_decode_interval", sm100)

        explicit = self._run_overrides(
            tp_size=4,
            ep_size=1,
            moe_runner_backend="marlin",
            prefill_decode_interval=16,
        )
        self.assertNotIn("moe_runner_backend", explicit)
        self.assertNotIn("prefill_decode_interval", explicit)


class TestDeepSeekV41DefaultsAndDSparkHooks(CustomTestCase):
    def setUp(self):
        super().setUp()
        for env_var in (
            envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION,
            envs.SGLANG_RAGGED_VERIFY_MODE,
            envs.SGLANG_OPT_DSV41_VERIFY_INDEXER_BF16_K_REUSE,
            envs.SGLANG_ENABLE_FP8_BLOCK_GEMV,
            envs.SGLANG_JIT_DEEPGEMM_PRECOMPILE,
            envs.SGLANG_SHARED_EXPERT_TP1,
        ):
            self.addCleanup(env_var.clear)
            env_var.clear()

    def test_sm90_4xh200_auto_offloads_engram_and_scales_dp_prefill_chunk(self):
        model_cfg = _fake_dsv41_model_config()
        args = ServerArgs(
            model_path="dummy-dsv41",
            device="cuda",
            tp_size=4,
            ep_size=4,
            dp_size=4,
            attn_dp_size=4,
            chunked_prefill_size=8192,
            max_running_requests=None,
            speculative_algorithm="DSPARK",
        )
        args._raw_input = {}
        with (
            override_platform(is_cuda=True, is_hip=False, is_sm90=True, is_sm100=False),
            patch.object(deepseek_v4_hook, "model_config_of", return_value=model_cfg),
            patch.object(overrides, "model_config_of", return_value=model_cfg),
            patch.object(
                deepseek_v4_hook, "get_device_memory_capacity", return_value=141 * 1024
            ),
            patch("sglang.srt.utils.device.is_sm100_supported", return_value=False),
        ):
            deepseek_v4_hook.apply_deepseek_v4_defaults(args, "DeepseekV4ForCausalLM")

        view = resolving_view(args)
        self.assertIsInstance(view.engram_config, EngramConfig)
        self.assertEqual(view.engram_config.placement, EngramPlacement.CPU)
        self.assertEqual(view.chunked_prefill_size, 32768)
        self.assertEqual(view.max_prefill_tokens, 32768)
        self.assertEqual(view.mem_fraction_static, 0.89)
        self.assertEqual(view.swa_full_tokens_ratio, 0.09)
        self.assertTrue(view._swa_full_tokens_ratio_explicitly_set)
        self.assertEqual(view.swa_prefix_tails, 1024)
        self.assertEqual(view.load_balance_method, "total_requests")
        self.assertEqual(view.tokenizer_worker_num, 4)
        self.assertTrue(envs.SGLANG_OPT_DSV41_VERIFY_INDEXER_BF16_K_REUSE.get())
        self.assertTrue(envs.SGLANG_ENABLE_FP8_BLOCK_GEMV.get())
        self.assertFalse(envs.SGLANG_JIT_DEEPGEMM_PRECOMPILE.get())
        self.assertTrue(envs.SGLANG_SHARED_EXPERT_TP1.get())
        # Must stay None so _handle_dspark resolves speculative max_running_requests.
        self.assertIsNone(view.max_running_requests)

        # Also check TP4 (attn_dp_size=1) defaults: uniboost, 0.90 mem, 1536 SWA tails
        tp4_args = ServerArgs(
            model_path="dummy-dsv41",
            device="cuda",
            tp_size=4,
            attn_dp_size=1,
            chunked_prefill_size=8192,
            max_running_requests=None,
            speculative_algorithm="DSPARK",
        )
        tp4_args._raw_input = {}
        envs.SGLANG_SHARED_EXPERT_TP1.clear()
        with (
            override_platform(is_cuda=True, is_hip=False, is_sm90=True, is_sm100=False),
            patch.object(deepseek_v4_hook, "model_config_of", return_value=model_cfg),
            patch.object(overrides, "model_config_of", return_value=model_cfg),
            patch.object(
                deepseek_v4_hook, "get_device_memory_capacity", return_value=141 * 1024
            ),
            patch("sglang.srt.utils.device.is_sm100_supported", return_value=False),
        ):
            deepseek_v4_hook.apply_deepseek_v4_defaults(
                tp4_args, "DeepseekV4ForCausalLM"
            )

        tp4_view = resolving_view(tp4_args)
        self.assertEqual(tp4_view.schedule_policy, "uniboost")
        self.assertEqual(tp4_view.mem_fraction_static, 0.90)
        self.assertEqual(tp4_view.swa_prefix_tails, 1536)
        self.assertEqual(tp4_view.max_prefill_tokens, 8192)
        self.assertEqual(tp4_view.tokenizer_worker_num, 4)
        self.assertFalse(envs.SGLANG_SHARED_EXPERT_TP1.get())

    def test_sm90_8xh200_keeps_gpu_engram_when_world_hbm_is_sufficient(self):
        model_cfg = _fake_dsv41_model_config()
        args = ServerArgs(
            model_path="dummy-dsv41",
            device="cuda",
            tp_size=8,
            max_running_requests=None,
            speculative_algorithm=None,
        )
        args._raw_input = {}
        with (
            override_platform(is_cuda=True, is_hip=False, is_sm90=True, is_sm100=False),
            patch.object(deepseek_v4_hook, "model_config_of", return_value=model_cfg),
            patch.object(overrides, "model_config_of", return_value=model_cfg),
            patch.object(
                deepseek_v4_hook, "get_device_memory_capacity", return_value=141 * 1024
            ),
            patch("sglang.srt.utils.device.is_sm100_supported", return_value=False),
        ):
            deepseek_v4_hook.apply_deepseek_v4_defaults(args, "DeepseekV4ForCausalLM")

        view = resolving_view(args)
        self.assertEqual(view.engram_config.placement, EngramPlacement.GPU)
        self.assertEqual(view.max_running_requests, 256)

    def test_dspark_tp4_and_dep4_clamps_decode_graphs_and_coordinates_dp_prefill(self):
        model_cfg = _fake_dsv41_model_config()
        fake_draft_cfg = SimpleNamespace(resolve_gamma=lambda default=None: 5)
        base_cg = with_phase(
            CudaGraphConfig(),
            Phase.DECODE,
            max_bs=512,
            bs=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
        )

        # Case 1: TP4 (attn_dp_size=1)
        tp4_args = ServerArgs(
            model_path="dummy-dsv41",
            device="cuda",
            tp_size=4,
            attn_dp_size=1,
            speculative_algorithm="DSPARK",
            max_running_requests=None,
            cuda_graph_config=base_cg,
        )
        tp4_args._cuda_graph_config_locked = set()
        with (
            override_platform(is_cuda=True, is_hip=False, is_sm90=True),
            patch.object(speculative_hook, "model_config_of", return_value=model_cfg),
            patch.object(
                speculative_hook,
                "_target_checkpoint_bundles_dspark_draft",
                return_value=True,
            ),
            patch(
                "sglang.srt.speculative.dspark_components.dspark_config.read_draft_checkpoint_config",
                return_value=fake_draft_cfg,
            ),
            patch.object(speculative_hook, "_publish_dspark_mla_draft_backend"),
        ):
            speculative_hook._handle_dspark(tp4_args)

        tp4_view = resolving_view(tp4_args)
        self.assertEqual(tp4_view.max_running_requests, 48)
        self.assertEqual(tp4_view.speculative_num_draft_tokens, 6)
        self.assertEqual(tp4_view.cuda_graph_config.decode.max_bs, 32)
        self.assertEqual(
            tp4_view.cuda_graph_config.decode.bs[:8], [1, 2, 3, 4, 5, 6, 7, 8]
        )
        self.assertEqual(tp4_view.cuda_graph_config.decode.bs[-1], 32)
        self.assertFalse(envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get())

        # Case 2: DEP4 (attn_dp_size=4)
        dep4_args = ServerArgs(
            model_path="dummy-dsv41",
            device="cuda",
            tp_size=4,
            ep_size=4,
            dp_size=4,
            attn_dp_size=4,
            enable_dp_lm_head=True,
            moe_a2a_backend="none",
            speculative_algorithm="DSPARK",
            max_running_requests=None,
            cuda_graph_config=base_cg,
        )
        dep4_args._cuda_graph_config_locked = set()
        with (
            override_platform(is_cuda=True, is_hip=False, is_sm90=True),
            patch.object(speculative_hook, "model_config_of", return_value=model_cfg),
            patch.object(
                speculative_hook,
                "_target_checkpoint_bundles_dspark_draft",
                return_value=True,
            ),
            patch(
                "sglang.srt.speculative.dspark_components.dspark_config.read_draft_checkpoint_config",
                return_value=fake_draft_cfg,
            ),
            patch.object(speculative_hook, "_publish_dspark_mla_draft_backend"),
        ):
            speculative_hook._handle_dspark(dep4_args)

        dep4_view = resolving_view(dep4_args)
        self.assertTrue(envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get())
        self.assertEqual(envs.SGLANG_RAGGED_VERIFY_MODE.get(), "static")
        self.assertEqual(dep4_view.max_running_requests, 128)
        self.assertEqual(dep4_view.cuda_graph_config.decode.max_bs, 32)
        self.assertEqual(dep4_view.cuda_graph_config.decode.bs[-1], 32)

    def test_dspark_dep4_resolves_prefill_coordination_and_ragged_verify_independently(
        self,
    ):
        model_cfg = _fake_dsv41_model_config()
        fake_draft_cfg = SimpleNamespace(resolve_gamma=lambda default=None: 5)
        base_cg = with_phase(
            CudaGraphConfig(),
            Phase.DECODE,
            max_bs=512,
            bs=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512],
        )

        def _make_dep4_args():
            args = ServerArgs(
                model_path="dummy-dsv41",
                device="cuda",
                tp_size=4,
                ep_size=4,
                dp_size=4,
                attn_dp_size=4,
                enable_dp_lm_head=True,
                moe_a2a_backend="none",
                speculative_algorithm="DSPARK",
                max_running_requests=None,
                cuda_graph_config=base_cg,
            )
            args._cuda_graph_config_locked = set()
            return args

        def _run(args):
            with (
                override_platform(is_cuda=True, is_hip=False, is_sm90=True),
                patch.object(
                    speculative_hook, "model_config_of", return_value=model_cfg
                ),
                patch.object(
                    speculative_hook,
                    "_target_checkpoint_bundles_dspark_draft",
                    return_value=True,
                ),
                patch(
                    "sglang.srt.speculative.dspark_components.dspark_config.read_draft_checkpoint_config",
                    return_value=fake_draft_cfg,
                ),
                patch.object(speculative_hook, "_publish_dspark_mla_draft_backend"),
            ):
                speculative_hook._handle_dspark(args)

        # 1. Deployment pins SGLANG_RAGGED_VERIFY_MODE=static only -> still enables coordination.
        envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.clear()
        envs.SGLANG_RAGGED_VERIFY_MODE.set("static")
        _run(_make_dep4_args())
        self.assertTrue(envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get())
        self.assertEqual(envs.SGLANG_RAGGED_VERIFY_MODE.get(), "static")

        # 2. Deployment pins SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=1 only -> defaults verify mode to static.
        envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.set(True)
        envs.SGLANG_RAGGED_VERIFY_MODE.clear()
        _run(_make_dep4_args())
        self.assertTrue(envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get())
        self.assertEqual(envs.SGLANG_RAGGED_VERIFY_MODE.get(), "static")

        # 3. Deployment explicitly disables SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=0 -> respected.
        envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.set(False)
        envs.SGLANG_RAGGED_VERIFY_MODE.set("static")
        _run(_make_dep4_args())
        self.assertFalse(envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get())
        self.assertEqual(envs.SGLANG_RAGGED_VERIFY_MODE.get(), "static")

        # 4. Deployment explicitly pins non-static SGLANG_RAGGED_VERIFY_MODE=compact -> respected without forcing coordination.
        envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.clear()
        envs.SGLANG_RAGGED_VERIFY_MODE.set("compact")
        _run(_make_dep4_args())
        self.assertFalse(envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get())
        self.assertEqual(envs.SGLANG_RAGGED_VERIFY_MODE.get(), "compact")


class TestWindowEvictionMetrics(CustomTestCase):
    def test_window_eviction_counter_is_exported_separately_from_full_evictions(self):
        reg = CollectorRegistry()
        with patch("prometheus_client.REGISTRY", reg):
            # Bind isolated counters to a private registry via patch on metrics module.
            pass
        # Test RadixCacheMetricsCollector + BasePrefixCache wiring directly using mocks
        # so global Prometheus registry state stays clean across tests.
        events = []
        cache = SimpleNamespace(
            metrics_collector=SimpleNamespace(
                increment_eviction_num_tokens=lambda n: events.append(("full", n)),
                increment_window_eviction_num_tokens=lambda n, pool: events.append(
                    ("window", pool, n)
                ),
                observe_eviction_duration=lambda d: events.append(("dur", d >= 0.0)),
            )
        )
        t0 = time.perf_counter()
        BasePrefixCache.update_eviction_metrics(cache, 0, t0)
        BasePrefixCache.update_window_eviction_metrics(
            cache, {"window_128": 4096, "window_512": 0}, t0, full_recorded=False
        )
        self.assertEqual(
            events,
            [("window", "window_128", 4096), ("dur", True)],
        )

        events.clear()
        BasePrefixCache.update_eviction_metrics(cache, 1024, t0)
        BasePrefixCache.update_window_eviction_metrics(
            cache, {"window_128": 2048}, t0, full_recorded=True
        )
        self.assertEqual(
            events,
            [("dur", True), ("full", 1024), ("window", "window_128", 2048)],
        )

        # Also verify RadixCacheMetricsCollector defines window_evicted_tokens_total
        # with the expected 'pool' label.
        with (
            patch("prometheus_client.Counter") as mock_counter,
            patch("prometheus_client.Histogram"),
            patch("prometheus_client.Gauge"),
        ):
            RadixCacheMetricsCollector(labels={"model_name": "dsv41", "tp_rank": "0"})
            counter_calls = {
                call.kwargs["name"]: call.kwargs["labelnames"]
                for call in mock_counter.call_args_list
            }
        self.assertIn("sglang:window_evicted_tokens_total", counter_calls)
        self.assertEqual(
            list(counter_calls["sglang:window_evicted_tokens_total"]),
            ["model_name", "tp_rank", "pool"],
        )


class TestDPSessionAffinityRouting(CustomTestCase):
    def test_extract_session_routing_key_and_parent_lineage(self):
        self.assertEqual(
            extract_session_routing_key(
                {
                    "x-dynamo-session-id": "child_42",
                    "x-dynamo-parent-session-id": "parent_7",
                }
            ),
            f"child_42{SESSION_LINEAGE_SEP}parent_7",
        )
        self.assertEqual(
            extract_session_routing_key(
                {"x-session-id": "sess_abc"}, fallback_key="u1"
            ),
            "sess_abc",
        )
        self.assertEqual(
            extract_session_routing_key({}, fallback_key="openai_user_9"),
            "openai_user_9",
        )
        self.assertIsNone(extract_session_routing_key({}, fallback_key=None))

    def test_dp_controller_pins_sessions_and_colocates_subagent_lineage(self):
        dpc = object.__new__(DataParallelController)
        dpc.workers = ["sock0", "sock1", "sock2", "sock3"]
        dpc._active_workers = [0, 1, 2, 3]
        dpc._draining_slots = set()
        dpc.round_robin_counter = 0
        dpc.dp_budget = DPBudget(4)
        dpc.refresh_load_budget_on_dispatch = True
        dpc._disable_radix_cache = False
        dpc._session_affinity = OrderedDict()
        dpc._session_affinity_max_entries = 64

        sent = []
        with patch.object(
            dpc_module,
            "sock_send",
            side_effect=lambda sock, req: sent.append((sock, req.routing_key)),
        ):
            # 1. Four distinct cold sessions spread evenly across DP0..DP3
            for i in range(4):
                req = SimpleNamespace(
                    routed_dp_rank=None,
                    routing_key=f"s{i}",
                    input_ids=[1, 2, 3],
                )
                dpc.total_requests_scheduler(req)
            self.assertEqual([s for s, _ in sent], ["sock0", "sock1", "sock2", "sock3"])

            # 2. Follow-up turns stick to their cached DP rank regardless of current load
            sent.clear()
            dpc.dp_budget.total_requests = [10, 0, 0, 0]
            follow = SimpleNamespace(
                routed_dp_rank=None, routing_key="s0", input_ids=[1, 2, 3, 4]
            )
            dpc.total_requests_scheduler(follow)
            self.assertEqual(sent, [("sock0", "s0")])

            # 3. Forked subagent turn co-locates onto parent session s2's DP rank (sock2)
            # and strips internal lineage separator before forwarding to Scheduler.
            sent.clear()
            child = SimpleNamespace(
                routed_dp_rank=None,
                routing_key=f"s2_sub1{SESSION_LINEAGE_SEP}s2",
                input_ids=[1, 2],
            )
            dpc.total_requests_scheduler(child)
            self.assertEqual(sent, [("sock2", "s2_sub1")])

            # 4. Child-before-parent arrival pre-binds parent so siblings & parent co-locate
            sent.clear()
            dpc.dp_budget.total_requests = [5, 1, 5, 5]  # sock1 is least loaded
            early_child = SimpleNamespace(
                routed_dp_rank=None,
                routing_key=f"early_c1{SESSION_LINEAGE_SEP}unseen_parent",
                input_ids=[1],
            )
            dpc.total_requests_scheduler(early_child)
            dpc.dp_budget.total_requests = [0, 9, 0, 0]
            late_parent = SimpleNamespace(
                routed_dp_rank=None,
                routing_key="unseen_parent",
                input_ids=[1],
            )
            dpc.total_requests_scheduler(late_parent)
            self.assertEqual(
                sent,
                [("sock1", "early_c1"), ("sock1", "unseen_parent")],
            )


if __name__ == "__main__":
    unittest.main()
