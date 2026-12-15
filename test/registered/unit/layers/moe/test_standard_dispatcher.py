import sys
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.layers.moe.topk as topk_module
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.environ import envs
from sglang.srt.layers.moe.ep_remap import (
    EpRemapPolicy,
    build_ep_remap_kwargs,
    can_fuse_ep_local_expert_remap,
    prepare_biased_topk_ep_kwargs,
    prepare_softmax_topk_kwargs,
    resolve_ep_remap_policy,
)
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import (
    StandardDispatcher,
)
from sglang.srt.layers.moe.topk import (
    StandardTopKOutput,
    StandardTopKOutputLocalMapped,
    TopK,
    TopKConfig,
    TopKOutputFormat,
)
from sglang.srt.layers.moe.utils import (
    MoeA2ABackend,
    MoeRunnerBackend,
    RoutingMethodType,
)
from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_flags,
    get_model,
    get_parallel,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _ep_dispatcher(*, moe_ep_rank: int, num_shared: int = 0):
    dispatcher = object.__new__(StandardDispatcher)
    dispatcher.moe_ep_size = 2
    dispatcher.moe_ep_rank = moe_ep_rank
    dispatcher.num_experts = 8 + num_shared
    dispatcher.num_local_shared_experts = num_shared
    dispatcher.num_local_routed_experts = 4
    dispatcher.num_local_experts = 4 + num_shared
    dispatcher.skip_local_expert_mapping = False
    dispatcher.use_aiter_moe_runner = False
    dispatcher.fp4_allgather = False
    dispatcher.local_expert_mapping = None
    dispatcher.expert_mask_gpu = None
    return dispatcher


class TestStandardDispatcherPrebuild(CustomTestCase):
    def setUp(self):
        standard = "sglang.srt.layers.moe.token_dispatcher.standard."
        self.enterContext(patch(standard + "get_device", return_value="cpu"))
        self.enterContext(
            patch(
                standard + "should_use_flashinfer_cutlass_moe_fp4_allgather",
                return_value=False,
            )
        )

    def test_prebuilt_mapping_matches_the_first_dispatch(self):
        """EP2 output was garbage when a capture recorded the expert-mapping fill;
        the prebuilt mapping must equal the lazy one, or stay unbuilt like it."""
        topk_ids = torch.tensor([[0, 5], [8, 3]], dtype=torch.int32)
        topk_output = StandardTopKOutput(
            topk_weights=torch.ones_like(topk_ids, dtype=torch.float32),
            topk_ids=topk_ids,
            router_logits=None,
        )
        for rank in (0, 1):
            with self.subTest(moe_ep_rank=rank):
                lazy = _ep_dispatcher(moe_ep_rank=rank, num_shared=1)
                lazy.dispatch(torch.ones((2, 4)), topk_output)
                eager = _ep_dispatcher(moe_ep_rank=rank, num_shared=1)
                self.assertTrue(eager.prebuild_pending)
                eager.prebuild()
                self.assertFalse(eager.prebuild_pending)
                mapping = eager.local_expert_mapping
                self.assertTrue(torch.equal(mapping, lazy.local_expert_mapping))
                out = eager.dispatch(torch.ones((2, 4)), topk_output)
                self.assertIs(eager.local_expert_mapping, mapping)
                self.assertTrue(
                    torch.equal(out.topk_output.topk_ids, mapping[topk_ids.long()])
                )
        for field, value in (
            ("moe_ep_size", 1),
            ("skip_local_expert_mapping", True),
            ("use_aiter_moe_runner", True),
        ):
            with self.subTest(unbuilt_layout=field):
                dispatcher = _ep_dispatcher(moe_ep_rank=0)
                setattr(dispatcher, field, value)
                self.assertFalse(dispatcher.prebuild_pending)
                dispatcher.prebuild()
                self.assertIsNone(dispatcher.local_expert_mapping)


class TestLayerRunnerDispatch(CustomTestCase):
    def setUp(self):
        self.enterContext(
            patch(
                "sglang.srt.layers.moe.token_dispatcher.standard.get_device",
                return_value="cpu",
            )
        )
        self.enterContext(
            get_context().override_server_args(model_path="dummy", device="cpu")
        )
        self.enterContext(
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.TRITON,
                a2a_backend=MoeA2ABackend.NONE,
            )
        )
        self.enterContext(
            get_parallel().override(
                tp_size=2,
                tp_rank=1,
                tp_group=None,
                attn_dp_size=1,
                attn_dp_rank=0,
                attn_cp_size=1,
                attn_cp_rank=0,
                attn_tp_size=2,
                attn_tp_rank=1,
                moe_ep_size=2,
                moe_ep_rank=1,
                moe_tp_size=1,
                moe_tp_rank=0,
            )
        )

    @staticmethod
    def _config():
        return MoeRunnerConfig(
            num_experts=4,
            num_local_experts=2,
            num_fused_shared_experts=0,
            hidden_size=4,
            intermediate_size_per_partition=96,
            top_k=2,
        )

    def _build_layer(self, method, *, scheme=None, routing_method_type=None):
        def create_weights(*, layer, **kwargs):
            if scheme is not None:
                layer.scheme = scheme

        with patch.object(method, "create_weights", side_effect=create_weights):
            return FusedMoE(
                num_experts=4,
                top_k=2,
                hidden_size=4,
                intermediate_size=96,
                layer_id=0,
                quant_method=method,
                routing_method_type=routing_method_type,
            )

    def _assert_local_routes(self, config):
        dispatcher = StandardDispatcher(config)
        routes = StandardTopKOutput(
            topk_weights=torch.ones((2, 2)),
            topk_ids=torch.tensor([[-1, 3], [2, 0]], dtype=torch.int32),
            router_logits=None,
        )
        with patch(
            "sglang.srt.layers.moe.token_dispatcher.standard."
            "should_use_flashinfer_cutlass_moe_fp4_allgather",
            return_value=False,
        ):
            output = dispatcher.dispatch(torch.ones((2, 4)), routes)
        self.assertTrue(
            torch.equal(
                output.topk_output.topk_ids,
                torch.tensor([[-1, 1], [0, -1]], dtype=torch.int32),
            )
        )
        topk = TopK(top_k=2, layer_id=0, allow_routed_experts_capture=False)
        topk.bind_runner_backend(config.runner_backend)
        self.assertEqual(topk.topk_config.output_format, TopKOutputFormat.STANDARD)
        self.assertFalse(dispatcher.use_aiter_moe_runner)

    def test_compressed_routes_apply_scale_once_for_the_effective_runner(self):
        """Wrapped FP8/NVFP4 experts consume final materialized route weights."""
        from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
            CompressedTensorsFusedMoEMethod,
        )
        from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w4a4_nvfp4_moe import (
            CompressedTensorsW4A4Nvfp4MoE,
        )
        from sglang.srt.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_fp8_moe import (
            CompressedTensorsW8A8Fp8MoE,
        )

        with (
            get_flags().moe.override(runner_backend=MoeRunnerBackend.FLASHINFER_TRTLLM),
            get_parallel().override(
                tp_size=1,
                tp_rank=0,
                attn_tp_size=1,
                attn_tp_rank=0,
                moe_ep_size=1,
                moe_ep_rank=0,
            ),
            get_model().override(shared_experts=SharedExpertsConfig()),
            patch.object(
                topk_module,
                "grouped_topk_gpu",
                topk_module.grouped_topk_gpu.__wrapped__,
            ),
            patch(
                "sglang.srt.layers.quantization.compressed_tensors.schemes."
                "compressed_tensors_w4a4_nvfp4_moe.get_platform",
                return_value=SimpleNamespace(is_blackwell=True),
            ),
        ):
            schemes = (
                CompressedTensorsW8A8Fp8MoE(
                    SimpleNamespace(
                        strategy="block", block_structure=[128, 128], dynamic=False
                    ),
                    SimpleNamespace(strategy="token", dynamic=True),
                ),
                CompressedTensorsW4A4Nvfp4MoE(),
            )
            hidden = torch.ones((1, 128))
            logits = torch.tensor([[3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0]])
            expert_outputs = torch.tensor(
                [4.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0]
            )
            for scheme in schemes:
                for renormalize in (True, False):
                    for factor in (1.0, 2.5):
                        with self.subTest(
                            scheme=type(scheme).__name__,
                            renormalize=renormalize,
                            factor=factor,
                        ):
                            method = CompressedTensorsFusedMoEMethod(None)

                            def select_method(layer, prefix):
                                layer.scheme = scheme
                                return method

                            layer = FusedMoE(
                                num_experts=8,
                                top_k=2,
                                hidden_size=128,
                                intermediate_size=128,
                                layer_id=0,
                                quant_config=SimpleNamespace(
                                    get_quant_method=select_method,
                                    get_name=lambda: "compressed-tensors",
                                ),
                                routed_scaling_factor=factor,
                                routing_method_type=RoutingMethodType.DeepSeekV3,
                            )
                            topk = TopK(
                                top_k=2,
                                layer_id=0,
                                use_grouped_topk=True,
                                num_expert_group=2,
                                topk_group=1,
                                renormalize=renormalize,
                                routed_scaling_factor=factor,
                                apply_routed_scaling_factor_on_output=layer.should_fuse_routed_scaling_factor_in_topk,
                                allow_routed_experts_capture=False,
                            )
                            topk.bind_runner_backend(
                                layer.runner_backend,
                                routing_method_type=layer.routing_method_type,
                            )
                            routes = topk.forward_cuda(hidden, logits)
                            self.assertEqual(routes.format, TopKOutputFormat.STANDARD)
                            dispatched = layer.dispatcher.dispatch(hidden, routes)
                            actual = (
                                expert_outputs[dispatched.topk_output.topk_ids.long()]
                                * dispatched.topk_output.topk_weights
                            ).sum()
                            reference = logits.softmax(-1)[:, :2]
                            if renormalize:
                                reference = reference / reference.sum(-1, keepdim=True)
                            expected = factor * (reference * expert_outputs[:2]).sum()
                            torch.testing.assert_close(actual, expected)

    def test_materialized_router_scale_is_independent_of_renormalization(self):
        """Folding a routed factor does not require selected-weight normalization."""
        hidden = torch.ones((1, 4))
        logits = torch.tensor([[3.0, 2.0, 1.0, 0.0, -1.0, -2.0, -3.0, -4.0]])
        for name in ("grouped_topk_gpu", "biased_topk_impl"):
            router = getattr(topk_module, name).__wrapped__
            for renormalize in (True, False):
                for fold in (True, False):
                    with self.subTest(router=name, renormalize=renormalize, fold=fold):
                        kwargs = dict(
                            hidden_states=hidden,
                            gating_output=logits,
                            topk=2,
                            renormalize=renormalize,
                            routed_scaling_factor=2.5,
                            apply_routed_scaling_factor_on_output=fold,
                        )
                        if name == "grouped_topk_gpu":
                            kwargs.update(num_expert_group=2, topk_group=1)
                            scores = logits.softmax(-1)
                        else:
                            kwargs["correction_bias"] = torch.zeros(8)
                            scores = logits.sigmoid()
                        weights, ids = router(**kwargs)
                        expected = scores.gather(1, ids.long())
                        if renormalize:
                            expected = expected / expected.sum(-1, keepdim=True)
                        if fold:
                            expected *= 2.5
                        torch.testing.assert_close(weights, expected)
                        kwargs.update(topk=3, num_fused_shared_experts=1)
                        shared_weights, shared_ids = router(**kwargs)
                        torch.testing.assert_close(shared_weights[:, :2], expected)
                        self.assertEqual(int(shared_ids[0, -1]), logits.shape[-1])
                        torch.testing.assert_close(
                            shared_weights[:, -1],
                            torch.tensor([1.0 if fold else 1.0 / 2.5]),
                        )

    def test_fp8_fallback_uses_local_ids_and_materialized_routes(self):
        """FP8 experts under an FP4 runner request must not receive global IDs."""
        for requested in (
            MoeRunnerBackend.FLASHINFER_CUTLASS,
            MoeRunnerBackend.FLASHINFER_CUTEDSL,
        ):
            with (
                self.subTest(requested=requested),
                get_flags().moe.override(runner_backend=requested),
            ):
                method = object.__new__(Fp8MoEMethod)
                method.is_fp4_expert = False
                method.use_mxfp8 = False
                layer = self._build_layer(method)
                self._assert_local_routes(layer.moe_runner_config)

    def test_router_rebinding_rejects_conflicting_contract_before_mutation(self):
        for first, second in (
            (MoeRunnerBackend.FLASHINFER_TRTLLM, MoeRunnerBackend.TRITON),
            (MoeRunnerBackend.FLASHINFER_MXFP4, None),
            (None, MoeRunnerBackend.FLASHINFER_MXFP4),
        ):
            with self.subTest(first=first, second=second):
                topk = TopK(
                    top_k=2,
                    layer_id=0,
                    fused_gate_packed_ids=True,
                    allow_routed_experts_capture=False,
                )
                topk.bind_runner_backend(first)
                original = vars(topk.topk_config).copy()
                with self.assertRaisesRegex(RuntimeError, "different MoE runner"):
                    topk.bind_runner_backend(second)
                self.assertEqual(vars(topk.topk_config), original)
                topk.bind_runner_backend(first)
                self.assertEqual(vars(topk.topk_config), original)

    def test_implicit_router_without_a_layer_contract_fails_closed(self):
        """A forgotten model association must fail before invoking a wrong kernel."""
        topk = TopK(top_k=2, layer_id=0)
        with self.assertRaisesRegex(RuntimeError, "owning experts"):
            topk.forward_cuda(torch.ones((1, 4)), torch.ones((1, 4)))

    def test_megamoe_router_materializes_trtllm_routing(self):
        for backend, expected in (
            (MoeA2ABackend.MEGAMOE, TopKOutputFormat.STANDARD),
            (MoeA2ABackend.NONE, TopKOutputFormat.BYPASSED),
        ):
            with (
                self.subTest(backend=backend),
                get_flags().moe.override(
                    a2a_backend=backend,
                    runner_backend=MoeRunnerBackend.AUTO,
                ),
            ):
                topk = TopK(
                    top_k=2,
                    layer_id=0,
                    use_grouped_topk=True,
                    num_expert_group=2,
                    topk_group=1,
                    renormalize=True,
                    correction_bias=torch.zeros(8),
                )
                topk.bind_runner_backend(
                    MoeRunnerBackend.FLASHINFER_TRTLLM,
                    routing_method_type=RoutingMethodType.DeepSeekV3,
                )
                self.assertEqual(topk.topk_config.output_format, expected)

    def test_megamoe_router_preserves_explicit_output_format(self):
        with get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE):
            for output_format in (
                TopKOutputFormat.STANDARD,
                TopKOutputFormat.BYPASSED,
            ):
                with self.subTest(output_format=output_format):
                    topk = TopK(top_k=2, layer_id=0, output_format=output_format)
                    topk.bind_runner_backend(MoeRunnerBackend.FLASHINFER_TRTLLM)
                    self.assertEqual(topk.topk_config.output_format, output_format)


class TestEpStandardDispatcherRemapFusion(CustomTestCase):
    def setUp(self):
        self.enterContext(
            patch(
                "sglang.srt.layers.moe.token_dispatcher.standard.get_device",
                return_value="cpu",
            )
        )
        self.enterContext(
            patch(
                "sglang.srt.layers.moe.token_dispatcher.standard."
                "should_use_flashinfer_cutlass_moe_fp4_allgather",
                return_value=False,
            )
        )
        self.enterContext(
            patch(
                "sglang.srt.layers.moe.utils."
                "should_use_flashinfer_cutlass_moe_fp4_allgather",
                return_value=False,
            )
        )
        self.enterContext(
            patch(
                "sglang.srt.layers.moe.ep_remap."
                "should_use_flashinfer_cutlass_moe_fp4_allgather",
                return_value=False,
            )
        )
        self.enterContext(
            get_context().override_server_args(model_path="dummy", device="cpu")
        )
        self.enterContext(
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.TRITON,
                a2a_backend=MoeA2ABackend.NONE,
            )
        )
        self.enterContext(
            get_parallel().override(
                tp_size=2,
                tp_rank=1,
                tp_group=None,
                attn_dp_size=1,
                attn_dp_rank=0,
                attn_cp_size=1,
                attn_cp_rank=0,
                attn_tp_size=2,
                attn_tp_rank=1,
                moe_ep_size=2,
                moe_ep_rank=1,
                moe_tp_size=1,
                moe_tp_rank=0,
                dwdp_size=1,
            )
        )
        self.enterContext(envs.SGLANG_DISABLE_FUSED_EP_REMAP.override(False))
        self.enterContext(envs.SGLANG_ENABLE_EP_INTERLEAVED_EXPERTS.override(False))

    @staticmethod
    def _resolve_policy(topk_config: TopKConfig):
        return resolve_ep_remap_policy(
            topk_config=topk_config,
            is_cuda=True,
            use_aiter=False,
            is_xpu=False,
            is_expert_remapping_enabled_fn=lambda: False,
        )

    def test_ep_remap_kwargs_and_policy_caching(self):
        base_cfg = TopKConfig(
            top_k=8, runner_backend=MoeRunnerBackend.TRITON, layer_id=0
        )
        with patch(
            "sglang.srt.layers.moe.ep_remap.get_global_experts_capturer",
            return_value=None,
        ):
            policy = self._resolve_policy(base_cfg)
            self.assertTrue(
                can_fuse_ep_local_expert_remap(
                    policy=policy,
                    allow_routed_experts_capture=base_cfg.allow_routed_experts_capture,
                    num_routed_experts=128,
                    expert_location_dispatch_info=None,
                    routing_overridden=False,
                )
            )
            self.assertEqual(
                build_ep_remap_kwargs(policy=policy, num_routed_experts=128),
                {"ep_start": 64, "ep_end": 128},
            )
            with envs.SGLANG_ENABLE_EP_INTERLEAVED_EXPERTS.override(True):
                interleaved_policy = self._resolve_policy(base_cfg)
                self.assertEqual(
                    build_ep_remap_kwargs(
                        policy=interleaved_policy, num_routed_experts=128
                    ),
                    {"ep_interleaved_size": 2, "ep_rank": 1},
                )
            with envs.SGLANG_DISABLE_FUSED_EP_REMAP.override(True):
                disabled_policy = self._resolve_policy(base_cfg)
                self.assertFalse(
                    can_fuse_ep_local_expert_remap(
                        policy=disabled_policy,
                        allow_routed_experts_capture=base_cfg.allow_routed_experts_capture,
                        num_routed_experts=128,
                        expert_location_dispatch_info=None,
                        routing_overridden=False,
                    )
                )
            with patch.object(topk_module, "_is_cuda", True), patch.object(
                topk_module, "_use_aiter", False
            ), patch.object(topk_module, "_is_xpu", False), patch.object(
                topk_module, "is_expert_remapping_enabled", return_value=False
            ):
                topk = TopK(top_k=8, layer_id=0, allow_routed_experts_capture=False)
                topk.bind_runner_backend(MoeRunnerBackend.TRITON)
                self.assertIsNotNone(topk.topk_config.ep_remap_policy)
                self.assertTrue(topk.topk_config.ep_remap_policy.can_fuse_static)

    def test_ep_remap_eligibility_negative_guards(self):
        base_cfg = TopKConfig(
            top_k=8, runner_backend=MoeRunnerBackend.TRITON, layer_id=0
        )
        with patch(
            "sglang.srt.layers.moe.ep_remap.get_global_experts_capturer",
            return_value=None,
        ):
            policy = self._resolve_policy(base_cfg)
            self.assertFalse(
                can_fuse_ep_local_expert_remap(
                    policy=policy,
                    allow_routed_experts_capture=base_cfg.allow_routed_experts_capture,
                    num_routed_experts=129,
                    expert_location_dispatch_info=None,
                    routing_overridden=False,
                )
            )
            with get_parallel().override(dwdp_size=2):
                self.assertFalse(
                    can_fuse_ep_local_expert_remap(
                        policy=self._resolve_policy(base_cfg),
                        allow_routed_experts_capture=base_cfg.allow_routed_experts_capture,
                        num_routed_experts=128,
                        expert_location_dispatch_info=None,
                        routing_overridden=False,
                    )
                )
            wf_cfg = TopKConfig(
                top_k=8,
                runner_backend=MoeRunnerBackend.TRITON,
                shared_experts=SharedExpertsConfig(use_waterfill=True),
                layer_id=0,
            )
            self.assertFalse(
                can_fuse_ep_local_expert_remap(
                    policy=self._resolve_policy(wf_cfg),
                    allow_routed_experts_capture=wf_cfg.allow_routed_experts_capture,
                    num_routed_experts=128,
                    expert_location_dispatch_info=None,
                    routing_overridden=False,
                )
            )
            with get_exec().moe.override(ep_join_mode="scale"):
                self.assertFalse(
                    can_fuse_ep_local_expert_remap(
                        policy=self._resolve_policy(base_cfg),
                        allow_routed_experts_capture=base_cfg.allow_routed_experts_capture,
                        num_routed_experts=128,
                        expert_location_dispatch_info=None,
                        routing_overridden=False,
                    )
                )
            custom_cfg = TopKConfig(
                top_k=8,
                runner_backend=MoeRunnerBackend.TRITON,
                use_custom_local_expert_mapping=True,
                layer_id=0,
            )
            self.assertFalse(self._resolve_policy(custom_cfg).can_fuse_static)
            self.assertFalse(
                can_fuse_ep_local_expert_remap(
                    policy=policy,
                    allow_routed_experts_capture=base_cfg.allow_routed_experts_capture,
                    num_routed_experts=128,
                    expert_location_dispatch_info=None,
                    routing_overridden=False,
                    use_custom_local_expert_mapping=True,
                )
            )
            for global_backend in (
                MoeRunnerBackend.FLASHINFER_TRTLLM,
                MoeRunnerBackend.FLASHINFER_CUTLASS,
            ):
                bad_cfg = TopKConfig(top_k=8, runner_backend=global_backend, layer_id=0)
                self.assertFalse(
                    can_fuse_ep_local_expert_remap(
                        policy=self._resolve_policy(bad_cfg),
                        allow_routed_experts_capture=bad_cfg.allow_routed_experts_capture,
                        num_routed_experts=128,
                        expert_location_dispatch_info=None,
                        routing_overridden=False,
                    )
                )

    def test_ep_remap_skips_ep_rank_when_ep_size_le_1(self):
        class _ServerOnlyParallel:
            moe_ep_size = 1

            @property
            def moe_ep_rank(self):
                raise RuntimeError("moe_ep_rank not published")

        base_cfg = TopKConfig(
            top_k=8, runner_backend=MoeRunnerBackend.TRITON, layer_id=0
        )
        with patch(
            "sglang.srt.layers.moe.ep_remap.get_parallel",
            return_value=_ServerOnlyParallel(),
        ):
            policy = self._resolve_policy(base_cfg)
        self.assertEqual(
            policy,
            EpRemapPolicy(
                allow_padded_row_mask=True,
                can_fuse_static=False,
                ep_size=1,
                ep_rank=0,
            ),
        )

    def test_ep_remap_crossover_prefers_warp_plus_triton_remap(self):
        cfg_softmax = TopKConfig(
            top_k=8,
            runner_backend=MoeRunnerBackend.TRITON,
            allow_routed_experts_capture=False,
            layer_id=0,
        )
        cfg_sigmoid = TopKConfig(
            top_k=8,
            scoring_func="sigmoid",
            runner_backend=MoeRunnerBackend.TRITON,
            allow_routed_experts_capture=False,
            layer_id=0,
        )
        non_pad = torch.tensor([1], dtype=torch.int32)
        with (
            patch(
                "sglang.srt.layers.moe.ep_remap.get_global_experts_capturer",
                return_value=None,
            ),
            patch(
                "sglang.kernels.ops.moe.moe_route_warp.covered",
                return_value=True,
            ),
            patch(
                "sglang.kernels.ops.moe.moe_route_warp.bias_layout_ok",
                return_value=True,
            ),
        ):
            policy = self._resolve_policy(cfg_softmax)
            for num_experts, m_rows, expected_fused in (
                (128, 8, True),
                (128, 4096, True),
                (128, 8192, False),
                (256, 512, True),
                (256, 1024, False),
                (512, 1, False),
            ):
                with self.subTest(
                    path="softmax", num_experts=num_experts, m_rows=m_rows
                ):
                    logits = torch.empty((m_rows, num_experts), dtype=torch.bfloat16)
                    kwargs, padded_masked, remapped = prepare_softmax_topk_kwargs(
                        policy=policy,
                        topk_config=cfg_softmax,
                        router_logits=logits,
                        scoring_func="softmax",
                        top_k_for_gate=8,
                        num_shared_topk_slots_for_gate=0,
                        num_token_non_padded=non_pad,
                        expert_location_dispatch_info=None,
                        routing_overridden=False,
                    )
                    self.assertTrue(padded_masked)
                    self.assertIs(kwargs["num_token_non_padded"], non_pad)
                    self.assertEqual(remapped, expected_fused)
                    self.assertEqual("ep_start" in kwargs, expected_fused)

            bias_128 = torch.zeros(128, dtype=torch.float32)
            for m_rows, expected_fused in ((8, True), (8192, False)):
                with self.subTest(path="sigmoid", m_rows=m_rows):
                    logits = torch.empty((m_rows, 128), dtype=torch.bfloat16)
                    kwargs, remapped = prepare_biased_topk_ep_kwargs(
                        policy=policy,
                        topk_config=cfg_sigmoid,
                        router_logits=logits,
                        correction_bias=bias_128,
                        scoring_func="sigmoid",
                        top_k_for_gate=8,
                        num_shared_topk_slots_for_gate=0,
                        num_token_non_padded=non_pad,
                        expert_location_dispatch_info=None,
                        routing_overridden=False,
                        packed_topk=None,
                        router_logits_partials=None,
                    )
                    self.assertTrue(kwargs["mask_padded_rows"])
                    self.assertEqual(remapped, expected_fused)
                    self.assertEqual("ep_start" in kwargs, expected_fused)

            with envs.SGLANG_ENABLE_EP_INTERLEAVED_EXPERTS.override(True):
                interleaved_policy = self._resolve_policy(cfg_softmax)
                kwargs, _, remapped = prepare_softmax_topk_kwargs(
                    policy=interleaved_policy,
                    topk_config=cfg_softmax,
                    router_logits=torch.empty((8192, 128), dtype=torch.bfloat16),
                    scoring_func="softmax",
                    top_k_for_gate=8,
                    num_shared_topk_slots_for_gate=0,
                    num_token_non_padded=None,
                    expert_location_dispatch_info=None,
                    routing_overridden=False,
                )
                self.assertTrue(remapped)
                self.assertEqual(kwargs["ep_interleaved_size"], 2)

    def test_ep_local_mapped_no_double_remap_on_default_mapping(self):
        cfg = MoeRunnerConfig(
            num_experts=128,
            num_local_experts=64,
            top_k=8,
            num_fused_shared_experts=0,
            runner_backend=MoeRunnerBackend.TRITON,
        )
        dispatcher = StandardDispatcher(cfg)

        # Warm lazy default mapping on an un-fused StandardTopKOutput (e.g. M=0).
        dispatcher.dispatch(
            torch.empty((0, 16)),
            StandardTopKOutput(
                torch.empty((0, 8), dtype=torch.float32),
                torch.full((0, 8), -1, dtype=torch.int32),
                torch.empty((0, 128)),
            ),
        )
        self.assertIsNotNone(dispatcher.local_expert_mapping)
        self.assertIs(
            dispatcher.local_expert_mapping, dispatcher._default_local_expert_mapping
        )

        # Rank 1 local IDs [0..63] must not be double-remapped through [64..127]->[0..63].
        local_ids = torch.tensor(
            [[0, 1, -1, -1, 63, -1, -1, 2], [5, -1, 10, 20, -1, 30, -1, 63]],
            dtype=torch.int32,
        )
        out = dispatcher.dispatch(
            torch.ones((2, 16)),
            StandardTopKOutputLocalMapped(
                torch.ones((2, 8), dtype=torch.float32) / 8.0,
                local_ids.clone(),
                torch.ones((2, 128)),
            ),
        )
        self.assertTrue(torch.equal(out.topk_output.topk_ids, local_ids))

    def test_ep_custom_local_expert_mapping_preserves_global_ids_and_rejects_local_mapped(
        self,
    ):
        cfg = MoeRunnerConfig(
            num_experts=128,
            num_local_experts=64,
            top_k=8,
            num_fused_shared_experts=0,
            runner_backend=MoeRunnerBackend.TRITON,
        )
        warmed = StandardDispatcher(cfg)
        warmed.dispatch(
            torch.empty((0, 16)),
            StandardTopKOutput(
                torch.empty((0, 8), dtype=torch.float32),
                torch.full((0, 8), -1, dtype=torch.int32),
                torch.empty((0, 128)),
            ),
        )

        # Custom global-indexed table: [0..63] -> [63..0], [64..127] -> -1.
        custom_map = torch.full((128,), -1, dtype=torch.int32)
        custom_map[:64] = torch.arange(63, -1, -1, dtype=torch.int32)
        global_ids = torch.tensor(
            [[0, 1, 63, 64, 65, 127, -1, 2], [64, 0, -1, 127, 63, 1, 10, -1]],
            dtype=torch.int32,
        )
        expected = torch.where(
            global_ids < 0, -1, custom_map[global_ids.clamp_min(0)]
        )
        self.assertEqual(int(expected[0, 0].item()), 63)
        self.assertEqual(int(expected[0, 3].item()), -1)

        for disp in (StandardDispatcher(cfg), warmed):
            disp.local_expert_mapping = custom_map
            with self.assertRaisesRegex(ValueError, "custom local_expert_mapping"):
                disp.dispatch(
                    torch.ones((2, 16)),
                    StandardTopKOutputLocalMapped(
                        torch.ones((2, 8), dtype=torch.float32) / 8.0,
                        torch.zeros_like(global_ids),
                        torch.ones((2, 128)),
                    ),
                )
            out = disp.dispatch(
                torch.ones((2, 16)),
                StandardTopKOutput(
                    torch.ones((2, 8), dtype=torch.float32) / 8.0,
                    global_ids.clone(),
                    torch.ones((2, 128)),
                ),
            )
            self.assertTrue(torch.equal(out.topk_output.topk_ids, expected))

    def test_ep_local_mapped_populates_mapping_and_dwdp_reset(self):
        cfg = MoeRunnerConfig(
            num_experts=129,
            num_local_experts=65,
            top_k=9,
            num_fused_shared_experts=1,
            runner_backend=MoeRunnerBackend.MARLIN,
        )
        dispatcher = StandardDispatcher(cfg)
        local_ids = torch.tensor([[0, 1, -1, -1, 63, -1, -1, 2, 64]], dtype=torch.int32)
        out = dispatcher.dispatch(
            torch.ones((1, 16)),
            StandardTopKOutputLocalMapped(
                torch.ones((1, 9), dtype=torch.float32) / 8.0,
                local_ids.clone(),
                torch.ones((1, 129)),
            ),
        )
        self.assertTrue(torch.equal(out.topk_output.topk_ids, local_ids))
        self.assertIsNotNone(dispatcher.local_expert_mapping)
        self.assertTrue(
            torch.equal(
                dispatcher.local_expert_mapping[:64],
                torch.full((64,), -1, dtype=torch.int32),
            )
        )
        self.assertTrue(
            torch.equal(
                dispatcher.local_expert_mapping[64:128],
                torch.arange(64, dtype=torch.int32),
            )
        )
        self.assertEqual(int(dispatcher.local_expert_mapping[128].item()), 64)

        fake_layer = SimpleNamespace(
            moe_ep_size=2,
            moe_ep_rank=1,
            _num_global_routed=128,
            _num_local_routed=64,
            num_local_experts=65,
            num_experts=129,
            moe_runner_config=cfg,
            dispatcher=dispatcher,
            replace_expert_tensor=lambda *a, **kw: None,
            _dwdp_bound=False,
        )
        FusedMoE.bind_full_expert_weights(fake_layer, {})
        self.assertIsNone(dispatcher.local_expert_mapping)
        out_after_dwdp = dispatcher.dispatch(
            torch.ones((1, 16)),
            StandardTopKOutput(
                torch.ones((1, 9), dtype=torch.float32) / 8.0,
                local_ids.clone(),
                torch.ones((1, 129)),
            ),
        )
        self.assertIsNone(dispatcher.local_expert_mapping)
        self.assertTrue(torch.equal(out_after_dwdp.topk_output.topk_ids, local_ids))

    def test_interleaved_ep_weight_loader_mapping(self):
        fake_moe = SimpleNamespace(
            moe_ep_size=2,
            _expert_storage_rank=1,
            _interleaved_experts=True,
            _num_global_routed=8,
            _num_local_routed=4,
            num_experts=9,
            num_local_experts=5,
            _has_fused_shared=True,
            scheme=None,
            quant_method=SimpleNamespace(apply=None),
            quant_config=None,
            use_flashinfer_trtllm_moe=False,
        )
        self.assertEqual(
            FusedMoE._map_global_expert_id_to_local_expert_id(fake_moe, 0), -1
        )
        self.assertEqual(
            FusedMoE._map_global_expert_id_to_local_expert_id(fake_moe, 1), 0
        )
        self.assertEqual(
            FusedMoE._map_global_expert_id_to_local_expert_id(fake_moe, 7), 3
        )
        self.assertEqual(
            FusedMoE._map_global_expert_id_to_local_expert_id(fake_moe, 8), 4
        )
        self.assertEqual(
            FusedMoE._local_routed_expert_ids(fake_moe, list(range(9))),
            [1, 3, 5, 7],
        )
        full_w = (
            torch.arange(9, dtype=torch.float32)[:, None, None]
            .expand(9, 4, 4)
            .clone()
        )
        param = torch.nn.Parameter(torch.zeros((5, 4, 4)), requires_grad=False)
        fake_moe._load_model_weight_or_group_weight_scale = (
            lambda shard_id, shard_dim, loaded_weight, expert_data, is_bias: (
                expert_data.copy_(loaded_weight)
            )
        )
        FusedMoE.weight_loader_fused(fake_moe, param, full_w, "w13_weight", "w13")
        self.assertTrue(
            torch.equal(param[:, 0, 0], torch.tensor([1.0, 3.0, 5.0, 7.0, 8.0]))
        )

        # FusedMoE.__init__ caches SGLANG_ENABLE_EP_INTERLEAVED_EXPERTS at construction.
        with envs.SGLANG_ENABLE_EP_INTERLEAVED_EXPERTS.override(True):
            method = UnquantizedFusedMoEMethod()
            with patch.object(method, "create_weights"):
                layer = FusedMoE(
                    num_experts=4,
                    top_k=2,
                    hidden_size=4,
                    intermediate_size=96,
                    layer_id=0,
                    quant_method=method,
                )
            self.assertTrue(layer._interleaved_experts)

    def test_interleaved_ep_gated_to_standard_dispatcher(self):
        with envs.SGLANG_ENABLE_EP_INTERLEAVED_EXPERTS.override(True):
            method = UnquantizedFusedMoEMethod()
            with patch.object(method, "create_weights"):
                with (
                    get_flags().moe.override(
                        runner_backend=MoeRunnerBackend.FLASHINFER_CUTLASS,
                        a2a_backend=MoeA2ABackend.NONE,
                    ),
                    patch.object(
                        method,
                        "get_moe_runner_backend",
                        return_value=MoeRunnerBackend.FLASHINFER_CUTLASS,
                    ),
                ):
                    global_id_layer = FusedMoE(
                        num_experts=4,
                        top_k=2,
                        hidden_size=4,
                        intermediate_size=96,
                        layer_id=0,
                        quant_method=method,
                    )
                    self.assertTrue(global_id_layer.dispatcher.skip_local_expert_mapping)
                    self.assertFalse(global_id_layer._interleaved_experts)
                    self.assertFalse(global_id_layer.dispatcher._interleaved_experts)

                with get_exec().moe.override(ep_join_mode="scale"), get_parallel().override(
                    elastic_ep_initial_size=2,
                    ep_join_rank_offset=0,
                ):
                    scale_layer = FusedMoE(
                        num_experts=4,
                        top_k=2,
                        hidden_size=4,
                        intermediate_size=96,
                        layer_id=0,
                        quant_method=method,
                    )
                    self.assertFalse(scale_layer._interleaved_experts)
                    self.assertFalse(scale_layer.dispatcher._interleaved_experts)

                with (
                    get_flags().moe.override(
                        runner_backend=MoeRunnerBackend.TRITON,
                        a2a_backend=MoeA2ABackend.DEEPEP,
                    ),
                    patch(
                        "sglang.srt.layers.moe.fused_moe_triton.layer."
                        "MaybeTboDeepEPDispatcher",
                        return_value=SimpleNamespace(skip_local_expert_mapping=False),
                    ),
                    patch(
                        "sglang.srt.layers.moe.fused_moe_triton.layer."
                        "_get_deepep_comm_group",
                        return_value=None,
                    ),
                    patch(
                        "sglang.srt.layers.moe.fused_moe_triton.layer.get_deepep_mode",
                        return_value=None,
                    ),
                ):
                    deepep_layer = FusedMoE(
                        num_experts=4,
                        top_k=2,
                        hidden_size=4,
                        intermediate_size=96,
                        layer_id=0,
                        quant_method=method,
                    )
                    self.assertFalse(deepep_layer._interleaved_experts)

    def test_map_topk_ids_skips_triton_when_not_nvidia_cuda(self):
        from sglang.srt.layers.moe.token_dispatcher import standard as standard_mod

        class _FakeCudaTensor(torch.Tensor):
            @property
            def is_cuda(self):
                return True

        fake_ids = torch.tensor([[0, 2, -1]], dtype=torch.int32).as_subclass(
            _FakeCudaTensor
        )
        mapping = torch.tensor([-1, -1, 0], dtype=torch.int32)
        expected = torch.tensor([[-1, 0, -1]], dtype=torch.int32)

        with patch.object(
            standard_mod, "map_topk_ids_to_local_experts", return_value=expected
        ) as mock_triton:
            with patch.object(standard_mod, "_is_cuda", False):
                out_eager = standard_mod._map_topk_ids_to_local_experts(
                    topk_ids=fake_ids, local_expert_mapping=mapping
                )
            mock_triton.assert_not_called()
            self.assertTrue(
                torch.equal(out_eager.as_subclass(torch.Tensor), expected)
            )

            with patch.object(standard_mod, "_is_cuda", True):
                out_triton = standard_mod._map_topk_ids_to_local_experts(
                    topk_ids=fake_ids, local_expert_mapping=mapping
                )
            mock_triton.assert_called_once_with(
                topk_ids=fake_ids, local_expert_mapping=mapping
            )
            self.assertTrue(torch.equal(out_triton, expected))


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
