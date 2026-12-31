import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups import auto_kv_sizing
from sglang.srt.arg_groups.auto_kv_sizing import (
    VALIDATED_ARCHITECTURES,
    VALIDATED_MODELS,
    AutoKVSizingDecision,
    AutoKVSizingInputs,
)
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, stage="base-a", runner_config="cpu")

_VALID = dict(
    caller_set_mem_fraction=False,
    env_switch=None,
    is_cuda=True,
    is_datacenter_blackwell=True,
    tp_size=4,
    ep_size=4,
    pp_size=1,
    attn_dp_size=1,
    dcp_size=1,
    nnodes=1,
    disaggregation_mode="null",
    enable_unified_memory=False,
    architectures=("GptOssForCausalLM",),
    speculative_algorithm=SpeculativeAlgorithm.NONE,
    enable_scala=False,
    enable_kv_cache_sharding=False,
    kv_canary="none",
    enable_memory_saver=False,
    prefill_only_disable_kv_cache=False,
    mla_enabled=False,
    enable_hisparse=False,
    enable_dsa_cache_layer_split=False,
    kv_cache_dtype="auto",
    use_fabric_backend=False,
    mooncake_custom_mem_pool=False,
    disaggregation_transfer_backend="mooncake",
    mooncake_protocol="rdma",
    compressed_kv_or_minimax_sparse=False,
    max_running_requests=None,
    decode_graph_backend=Backend.FULL,
    decode_graph_max_bs=512,
    prefill_graph_backend=Backend.BREAKABLE,
    prefill_graph_max_tokens=16384,
    chunked_prefill_size=16384,
    max_prefill_buffer_tokens=16384,
)


def _decide(check_graphs=True, **overrides):
    return auto_kv_sizing._decide(
        AutoKVSizingInputs(**{**_VALID, **overrides}), check_graphs=check_graphs
    )


class TestAutoKVSizingDecision(CustomTestCase):
    def test_every_validated_architecture_is_enabled(self):
        self.assertEqual(VALIDATED_ARCHITECTURES, frozenset(VALIDATED_MODELS))
        for architecture in VALIDATED_ARCHITECTURES:
            with self.subTest(architecture=architecture):
                decision = _decide(architectures=(architecture,))
                self.assertTrue(decision.active)
                self.assertFalse(decision.outside_allowlist)
                self.assertIn(architecture, decision.reason)

    def test_per_model_parallelism_allowlist(self):
        axes = (
            ("attn_dp", dict(attn_dp_size=2), "DP attention"),
            ("dcp", dict(dcp_size=2), "decode context parallelism"),
            ("arbitrary_ep", dict(ep_size=2), "expert parallelism"),
        )
        for arch, scope in VALIDATED_MODELS.items():
            for attr, overrides, reason in axes:
                allowed = getattr(scope, attr)
                with self.subTest(model=arch, axis=attr):
                    decision = _decide(architectures=(arch,), **overrides)
                    self.assertEqual(decision.active, allowed)
                    if allowed:
                        self.assertFalse(decision.outside_allowlist)
                    else:
                        self.assertIn(reason, decision.reason)
                        self.assertIn(arch, decision.reason)
                        opt_in = _decide(
                            architectures=(arch,), env_switch=True, **overrides
                        )
                        self.assertTrue(opt_in.active)
                        self.assertTrue(opt_in.outside_allowlist)

        # Combined validated parallelisms on KimiK31 stay inside the allowlist.
        k31 = _decide(
            architectures=("KimiK31ForConditionalGeneration",),
            attn_dp_size=2,
            dcp_size=2,
            ep_size=2,
        )
        self.assertTrue(k31.active)
        self.assertFalse(k31.outside_allowlist)

    def test_validated_speculative_algorithms(self):
        for algorithm in (
            SpeculativeAlgorithm.EAGLE,
            SpeculativeAlgorithm.EAGLE3,
            SpeculativeAlgorithm.DFLASH,
        ):
            with self.subTest(algorithm=algorithm):
                self.assertTrue(_decide(speculative_algorithm=algorithm).active)

    def test_each_miss_keeps_the_fraction_with_its_reason(self):
        cases = {
            "caller fraction": (
                dict(caller_set_mem_fraction=True),
                "--mem-fraction-static is set",
            ),
            "env off": (dict(env_switch=False), "=0"),
            "platform": (dict(is_datacenter_blackwell=False), "datacenter Blackwell"),
            "dp attention": (dict(attn_dp_size=2), "DP attention"),
            "pp": (dict(pp_size=2), "pipeline parallelism"),
            "dcp": (dict(dcp_size=2), "decode context parallelism"),
            "ep": (dict(ep_size=2), "expert parallelism"),
            "pd": (dict(disaggregation_mode="prefill"), "PD disaggregation"),
            "multi-node": (dict(nnodes=2), "multi-node"),
            "unified memory": (dict(enable_unified_memory=True), "unified memory"),
            "architecture": (
                dict(architectures=("LlamaForCausalLM",)),
                "LlamaForCausalLM is not validated",
            ),
            "speculative": (
                dict(speculative_algorithm=SpeculativeAlgorithm.DSPARK),
                "speculative algorithm",
            ),
            "not cuda": (dict(is_cuda=False), "CUDA VMM"),
            "scala": (dict(enable_scala=True), "SCALA"),
            "sharding": (dict(enable_kv_cache_sharding=True), "sharding"),
            "memory saver": (dict(enable_memory_saver=True), "memory saver"),
            "prefill only": (dict(prefill_only_disable_kv_cache=True), "prefill-only"),
            "mla layout": (dict(mla_enabled=True, enable_hisparse=True), "MLA"),
            "fabric pool": (dict(use_fabric_backend=True), "FABRIC-backed"),
            "mooncake pool": (
                dict(mooncake_custom_mem_pool=True),
                "custom memory pool",
            ),
            "mooncake efa": (dict(mooncake_protocol="efa"), "EFA"),
            "compressed kv": (dict(compressed_kv_or_minimax_sparse=True), "compressed"),
            "decode graphs": (
                dict(decode_graph_backend=Backend.DISABLED),
                "decode CUDA graphs",
            ),
            "running limit": (
                dict(max_running_requests=513),
                "exceeds the largest decode CUDA graph",
            ),
            "prefill coverage": (
                dict(prefill_graph_max_tokens=8192),
                "does not cover a 16384-token prefill",
            ),
        }
        for name, (overrides, reason) in cases.items():
            with self.subTest(case=name):
                decision = _decide(**overrides)
                self.assertFalse(decision.active)
                self.assertIn(reason, decision.reason)

    def test_running_limit_is_per_dp_rank(self):
        inputs = dict(env_switch=True, decode_graph_max_bs=64)
        self.assertTrue(_decide(max_running_requests=64, **inputs).active)
        self.assertFalse(_decide(max_running_requests=65, **inputs).active)
        self.assertTrue(
            _decide(max_running_requests=128, attn_dp_size=2, **inputs).active
        )

    def test_speculative_step_needs_a_measurable_worker(self):
        dflash = dict(
            env_switch=True, speculative_algorithm=SpeculativeAlgorithm.DFLASH
        )
        uno = dict(env_switch=True, speculative_algorithm=SpeculativeAlgorithm.UNO)
        for name, case in {
            "pp": dict(pp_size=2, **dflash),
            "unified memory": dict(enable_unified_memory=True, **dflash),
            "uno with dp attention": dict(attn_dp_size=2, **uno),
        }.items():
            with self.subTest(case=name):
                decision = _decide(**case)
                self.assertFalse(decision.active)
                self.assertIn("speculative step", decision.reason)
        self.assertTrue(_decide(**uno).active)
        self.assertTrue(
            _decide(pp_size=2, disaggregation_mode="prefill", **dflash).active
        )

    def test_graph_coverage_follows_the_pd_role(self):
        on = dict(env_switch=True)
        no_decode = dict(decode_graph_backend=Backend.DISABLED, **on)
        no_prefill = dict(prefill_graph_backend=Backend.DISABLED, **on)
        self.assertTrue(_decide(disaggregation_mode="prefill", **no_decode).active)
        self.assertFalse(_decide(disaggregation_mode="prefill", **no_prefill).active)
        self.assertTrue(_decide(disaggregation_mode="decode", **no_prefill).active)
        self.assertFalse(_decide(disaggregation_mode="decode", **no_decode).active)

    def test_disabled_prefill_graphs_suggest_breakable_capture(self):
        decision = _decide(
            architectures=("DeepseekV3ForCausalLM",),
            prefill_graph_backend=Backend.DISABLED,
        )
        self.assertFalse(decision.active)
        self.assertIn("--cuda-graph-backend-prefill breakable", decision.reason)

    def test_env_on_enables_outside_the_allowlist_only(self):
        decision = _decide(env_switch=True, architectures=("LlamaForCausalLM",))
        self.assertTrue(decision.active)
        self.assertTrue(decision.outside_allowlist)
        self.assertIn("LlamaForCausalLM", decision.reason)
        # Capability conditions and an explicit fraction still win.
        self.assertFalse(_decide(env_switch=True, enable_kv_cache_sharding=True).active)
        self.assertFalse(_decide(env_switch=True, caller_set_mem_fraction=True).active)

    def test_scala_keeps_pre_capture_sizing_with_dcp(self):
        # SCALA needs fixed pools even when native DCP is allowlisted or forced on.
        for check_graphs in (False, True):
            for case in (
                dict(architectures=("KimiK31ForConditionalGeneration",)),
                dict(env_switch=True),
            ):
                with self.subTest(check_graphs=check_graphs, **case):
                    inputs = dict(check_graphs=check_graphs, dcp_size=2, **case)
                    self.assertTrue(_decide(**inputs).active)
                    decision = _decide(enable_scala=True, **inputs)
                    self.assertFalse(decision.active)
                    self.assertIn("SCALA", decision.reason)

    def test_unified_memory_capabilities_under_env_on(self):
        # Unified memory with DCP works under env=1; NIXL cannot register a
        # unified arena.
        self.assertTrue(
            _decide(env_switch=True, dcp_size=2, enable_unified_memory=True).active
        )
        self.assertFalse(
            _decide(
                env_switch=True,
                enable_unified_memory=True,
                disaggregation_mode="decode",
                disaggregation_transfer_backend="nixl",
            ).active
        )

    def test_candidate_skips_only_the_graph_coverage(self):
        self.assertTrue(
            _decide(check_graphs=False, prefill_graph_max_tokens=8192).active
        )
        self.assertFalse(_decide(check_graphs=False, attn_dp_size=2).active)


class TestRecordedDecision(CustomTestCase):
    def test_recorded_decision_must_match_runtime(self):
        server_args = SimpleNamespace()
        for active in (True, False):
            recorded = AutoKVSizingDecision(active, "recorded")
            auto_kv_sizing.record_auto_kv_sizing(server_args, recorded)
            with self.subTest(active=active):
                with patch.object(
                    auto_kv_sizing,
                    "decide_auto_kv_sizing",
                    return_value=AutoKVSizingDecision(active, "now"),
                ):
                    self.assertIs(
                        auto_kv_sizing.recorded_auto_kv_sizing(server_args), recorded
                    )
                with patch.object(
                    auto_kv_sizing,
                    "decide_auto_kv_sizing",
                    return_value=AutoKVSizingDecision(not active, "now"),
                ):
                    with self.assertRaises(RuntimeError):
                        auto_kv_sizing.recorded_auto_kv_sizing(server_args)

    def test_off_decision_is_logged_with_its_reason(self):
        with self.assertLogs(auto_kv_sizing.logger, "INFO") as logs:
            auto_kv_sizing.record_auto_kv_sizing(
                SimpleNamespace(), AutoKVSizingDecision(False, "PP is not validated")
            )
        self.assertTrue(any("PP is not validated" in line for line in logs.output))


if __name__ == "__main__":
    unittest.main()
