"""Routing follows the owning layer and active batch across target/draft and TBO."""

import inspect
import sys
import unittest
from enum import IntEnum
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.plugin_kernels.megakernel.spec import MegakernelSlots
from sglang.srt.batch_overlap.operations import (
    ExecutionOperation,
    _StageExecutor,
)
from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.environ import envs
from sglang.srt.eplb import expert_location_dispatch
from sglang.srt.eplb.expert_location import ExpertLocationMetadata
from sglang.srt.layers.dp_attention import DpPaddingMode
from sglang.srt.layers.moe import topk as topk_module
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.hash_topk import HashTopK
from sglang.srt.layers.moe.token_dispatcher.flashinfer import FlashinferDispatcher
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
from sglang.srt.layers.moe.topk import (
    TopK,
    TopKConfig,
    TopKOutputFormat,
    fused_topk_torch_native,
)
from sglang.srt.layers.moe.utils import (
    MoeRunnerBackend,
    initialize_moe_config,
)
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    ForwardContext,
    forward_context,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.multimodal.dsv41.vl_routing import vision_topk
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_forward,
    get_model,
    get_parallel,
    get_resources,
)
from sglang.srt.speculative.eagle_info import EagleDraftInput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _draft_build():
    """Build as the speculative draft: select the draft role's MoE choices."""
    from sglang.srt.configs.model_execution import ModelRole, build_moe_backends
    from sglang.srt.runtime_context import get_model

    return get_model().override(moe_backends=build_moe_backends(ModelRole.DRAFT))


def _batch(real):
    empty = torch.empty(0, dtype=torch.int32)
    batch = ForwardBatch(
        forward_mode=ForwardMode.DECODE,
        batch_size=4,
        input_ids=torch.arange(4),
        req_pool_indices=empty,
        seq_lens=empty,
        out_cache_loc=empty,
        seq_lens_sum=0,
    )
    batch.num_token_non_padded = torch.tensor(real, dtype=torch.int32)
    batch.global_num_token_non_padded = batch.num_token_non_padded
    batch.dp_padding_mode = DpPaddingMode.SUM_LEN
    batch.global_dp_buffer_len = batch.tbo_padded_len = 4
    return batch


def _placement(num_layers=1):
    logical_to_physical = torch.tensor([[2, 0, 3, 1]], dtype=torch.int64).repeat(
        num_layers, 1
    )
    physical_to_logical = logical_to_physical.argsort(dim=-1)
    all_physical = torch.full((num_layers, 4, 4), -1, dtype=torch.int64)
    all_physical[:, :, 0] = logical_to_physical
    return ExpertLocationMetadata(
        physical_to_logical_map=physical_to_logical,
        physical_to_logical_map_cpu=physical_to_logical.clone(),
        logical_to_all_physical_map=all_physical,
        logical_to_all_physical_map_cpu=all_physical.clone(),
        logical_to_all_physical_map_num_valid=torch.ones(
            (num_layers, 4), dtype=torch.int64
        ),
        ep_size=1,
        logical_to_rank_dispatch_physical_map=logical_to_physical,
    )


class TestTopKRoutingInputs(CustomTestCase):
    def setUp(self):
        super().setUp()
        config = get_context().override_server_args(
            ep_dispatch_algorithm="static", enable_eplb=True
        )
        config.install()
        self.addCleanup(config.restore)
        initialize_moe_config()
        topology = get_parallel().override(
            attn_dp_size=1, attn_cp_size=1, attn_tp_size=1, attn_tp_rank=0
        )
        topology.__enter__()
        self.addCleanup(topology.__exit__, None, None, None)
        for name in ("_is_cuda", "_is_hip", "_use_aiter"):
            scope = patch.object(topk_module, name, False)
            scope.start()
            self.addCleanup(scope.stop)
        self.metadata = _placement()
        get_resources().expert_location_metadata = self.metadata
        self.addCleanup(setattr, get_resources(), "expert_location_metadata", None)
        self.hidden = torch.ones((4, 2))
        self.logits = torch.tensor([[9.0, 8.0, 1.0, 0.0]]).repeat(4, 1)

    def _router(self, **kwargs):
        shared_slots = kwargs.pop("num_fused_shared_experts", 0)
        layer_id = kwargs.pop("layer_id", 0)
        with get_model().override(
            shared_experts=SharedExpertsConfig(num_fused_shared_experts=shared_slots)
        ):
            return TopK(
                top_k=2 - shared_slots,
                layer_id=layer_id,
                custom_routing_function=fused_topk_torch_native,
                **kwargs,
            )

    def test_target_and_draft_remap_only_the_target_and_keep_mask(self):
        """Draft routes must not use the target placement or lose every live row."""
        target = self._router()
        with _draft_build():
            draft = self._router()
        batch = _batch(2)
        with forward_context(
            ForwardContext(attn_backend=object()), forward_batch=batch
        ):
            target_ids = target.forward_native(self.hidden, self.logits).topk_ids
            draft_ids = draft.forward_native(self.hidden, self.logits).topk_ids
        self.assertEqual(target_ids.tolist(), [[2, 0], [2, 0], [-1, -1], [-1, -1]])
        self.assertEqual(draft_ids.tolist(), [[0, 1], [0, 1], [-1, -1], [-1, -1]])
        self.assertFalse(draft.topk_config.allow_routed_experts_capture)
        self.assertTrue(target.topk_config.allow_routed_experts_capture)

    def test_precomputed_routes_match_ordinary_routing(self):
        """The fused front must apply the same placement and live batch mask."""
        for draft in (False, True):
            with self.subTest(draft=draft):
                if draft:
                    with _draft_build():
                        router = self._router()
                else:
                    router = self._router()
                batch = _batch(2)
                with forward_context(
                    ForwardContext(attn_backend=object()), forward_batch=batch
                ):
                    for real in (2, 3):
                        batch.num_token_non_padded.fill_(real)
                        expected = router.forward_native(self.hidden, self.logits)
                        weights, logical_ids = fused_topk_torch_native(
                            self.hidden, self.logits, topk=2, renormalize=True
                        )
                        num_valid, dispatch = router.routing_inputs()
                        actual = topk_module.build_precomputed_topk_output(
                            weights,
                            logical_ids,
                            router.topk_config,
                            router.layer_id,
                            num_token_non_padded=num_valid,
                            expert_location_dispatch_info=dispatch,
                        )
                        torch.testing.assert_close(
                            actual.topk_ids, expected.topk_ids, rtol=0, atol=0
                        )
                        torch.testing.assert_close(
                            actual.topk_weights, expected.topk_weights, rtol=0, atol=0
                        )

    def test_late_preparation_and_in_place_rebalance(self):
        """Forward preparation and rebalance must be observed after scope entry."""
        router = self._router()
        batch = _batch(1)
        with forward_context(
            ForwardContext(attn_backend=object()), forward_batch=batch
        ):
            before = router.forward_native(self.hidden, self.logits).topk_ids
            batch.num_token_non_padded = torch.tensor(3)
            self.metadata.logical_to_rank_dispatch_physical_map.copy_(
                torch.tensor([[1, 3, 0, 2]])
            )
            after = router.forward_native(self.hidden, self.logits).topk_ids
        self.assertEqual(before[0].tolist(), [2, 0])
        self.assertEqual(before[1].tolist(), [-1, -1])
        self.assertEqual(after.tolist(), [[1, 3], [1, 3], [1, 3], [-1, -1]])

    def test_tbo_children_bind_bounds_without_tbo_attention_backend(self):
        router = self._router()
        seen = []

        def read_bound(state, forward_batch):
            seen.append(int(router.routing_inputs()[0]))
            return {"forward_batch": forward_batch}

        stages = [[ExecutionOperation("route", read_bound)]] * 2
        parent, child_a, child_b = _batch(4), _batch(1), _batch(3)
        with forward_context(
            ForwardContext(attn_backend=object()), forward_batch=parent
        ):
            a = _StageExecutor("a", stages, {"forward_batch": child_a})
            b = _StageExecutor("b", stages, {"forward_batch": child_b})
            a.next()
            b.next()
            a.next()
            b.next()
            self.assertEqual(int(router.routing_inputs()[0]), 4)
        self.assertEqual(seen, [1, 3, 1, 3])

    def test_hash_router_uses_same_placement_and_bound(self):
        router = HashTopK(2, 4, vocab_size=4, scoring_func="softmax", layer_id=0)
        with envs.SGLANG_OPT_USE_FUSED_HASH_TOPK.override(False):
            with forward_context(
                ForwardContext(attn_backend=object()), forward_batch=_batch(2)
            ):
                output = router(self.hidden, self.logits, torch.arange(4))
        self.assertEqual(output.topk_ids.tolist(), [[2, 0], [0, 3], [-1, -1], [-1, -1]])

    def test_vision_router_maps_routed_columns_and_masks_shared_rows_last(self):
        router = self._router(
            num_fused_shared_experts=1,
            routed_scaling_factor=2.0,
            fused_shared_experts_scaling_factor=0.25,
        )
        moe = SimpleNamespace(
            topk=router,
            layer_id=0,
            config=SimpleNamespace(image_token_id=99),
            gate=SimpleNamespace(
                e_score_correction_bias=torch.zeros(4),
                e_score_correction_bias_vl=torch.zeros(4),
            ),
        )
        with patch(
            "sglang.srt.multimodal.dsv41.vl_routing.is_cuda", return_value=False
        ):
            with forward_context(
                ForwardContext(attn_backend=object()), forward_batch=_batch(2)
            ):
                output = vision_topk(moe, self.logits, torch.tensor([1, 99, 1, 99]))
        self.assertEqual(output.topk_ids.tolist(), [[2, 4], [2, 4], [-1, -1], [-1, -1]])
        torch.testing.assert_close(output.topk_weights[:2, -1], torch.full((2,), 0.125))
        torch.testing.assert_close(output.topk_weights[2:], torch.zeros((2, 2)))

    def test_draft_without_input_ids_retains_prepared_live_width(self):
        """Deferred draft IDs must not turn a live draft's padding bound into zero."""
        batch = _batch(0)
        batch.input_ids = None
        batch.spec_info = EagleDraftInput(num_tokens_per_req=2)
        with get_parallel().override(tp_size=4, attn_tp_size=4, moe_ep_size=4):
            batch._init_num_token_non_padded(device="cpu", is_draft_worker=True)
        self.assertEqual(batch.global_num_token_non_padded_cpu, 8)
        self.assertEqual(int(batch.global_num_token_non_padded), 8)
        batch.forward_mode = ForwardMode.IDLE
        with get_parallel().override(tp_size=4, attn_tp_size=4, moe_ep_size=4):
            batch._init_num_token_non_padded(device="cpu", is_draft_worker=True)
        self.assertEqual(int(batch.global_num_token_non_padded), 0)

    def test_in_kernel_formats_do_not_silently_ignore_expert_placement(self):
        router = self._router(output_format=TopKOutputFormat.BYPASSED)
        output = router.forward_cuda(self.hidden, self.logits)
        with self.assertRaisesRegex(
            NotImplementedError, "placement remapping requires"
        ):
            _ = output.router_logits

    def test_bypassed_materialization_preserves_placement_and_padding(self):
        """A dispatcher can remap lazy routes before sending physical expert IDs."""
        router = self._router(output_format=TopKOutputFormat.BYPASSED)
        with forward_context(
            ForwardContext(attn_backend=object()), forward_batch=_batch(2)
        ):
            output = router.forward_cuda(self.hidden, self.logits)
            materialized = output.to_standard(layer_id=0)
        self.assertEqual(
            materialized.topk_ids.tolist(), [[2, 0], [2, 0], [-1, -1], [-1, -1]]
        )
        self.assertIs(materialized.router_logits, self.logits)
        layer = SimpleNamespace(
            _use_ascend_fuseep=False,
            forward_impl=lambda hidden, routes, **kwargs: routes.to_standard(
                layer_id=0
            ),
        )
        with patch(
            "sglang.srt.layers.moe.fused_moe_triton.layer.is_in_tc_piecewise_cuda_graph",
            return_value=True,
        ):
            piecewise = FusedMoE.forward(layer, self.hidden, output)
        torch.testing.assert_close(piecewise.topk_ids, materialized.topk_ids)

    def test_piecewise_lazy_routing_keeps_a_bound_without_placement(self):
        """A logits-only opaque op must not drop a row bound on graph entry."""
        router = self._router(output_format=TopKOutputFormat.BYPASSED)
        with get_exec().moe.override(ep_dispatch_algorithm=None):
            output = router.forward_cuda(
                self.hidden, self.logits, num_token_non_padded=torch.tensor(2)
            )
        self.assertIsNone(output.expert_location_dispatch_info)
        layer = SimpleNamespace(
            _use_ascend_fuseep=False,
            forward_impl=lambda hidden, routes, **kwargs: routes.to_standard(),
        )
        with patch(
            "sglang.srt.layers.moe.fused_moe_triton.layer.is_in_tc_piecewise_cuda_graph",
            return_value=True,
        ):
            materialized = FusedMoE.forward(layer, self.hidden, output)
        self.assertEqual(
            materialized.topk_ids.tolist(), [[0, 1], [0, 1], [-1, -1], [-1, -1]]
        )

    def test_piecewise_lazy_routing_with_capture_keeps_the_full_config(self):
        """The opaque op rebuilds a partial TopK config, so capture must bypass it."""
        router = self._router(output_format=TopKOutputFormat.BYPASSED)
        with get_exec().moe.override(ep_dispatch_algorithm=None):
            output = router.forward_cuda(self.hidden, self.logits)
        self.assertIsNone(output.num_token_non_padded)
        self.assertIsNone(output.expert_location_dispatch_info)
        layer = SimpleNamespace(
            _use_ascend_fuseep=False,
            forward_impl=lambda hidden, routes, **kwargs: routes,
        )
        get_resources().experts_capturer = object()
        self.addCleanup(setattr, get_resources(), "experts_capturer", None)
        with (
            patch(
                "sglang.srt.layers.moe.fused_moe_triton.layer.is_in_tc_piecewise_cuda_graph",
                return_value=True,
            ),
            patch(
                "sglang.srt.layers.moe.fused_moe_triton.layer.fused_moe_bypassed_piecewise_cuda_graph_impl",
                side_effect=AssertionError("opaque op drops the TopK config"),
            ),
        ):
            self.assertIs(FusedMoE.forward(layer, self.hidden, output), output)

    def test_fp8_route_scores_preserve_values_and_supported_storage(self):
        """FP16 external scores widen exactly; native BF16/FP32 scores keep storage."""
        from torch.utils._python_dispatch import TorchDispatchMode

        from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        class ObserveScoreCopies(TorchDispatchMode):
            def __init__(self):
                self.copies = []

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                if func in (
                    torch.ops.aten._to_copy.default,
                    torch.ops.aten.clone.default,
                ):
                    self.copies.append(func)
                return func(*args, **(kwargs or {}))

        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for strided in (False, True):
                with self.subTest(dtype=dtype, strided=strided):
                    # Values expose FP16-to-BF16 double rounding and preserve the
                    # payload of dropped routes for the consumer to ignore.
                    storage = torch.tensor(
                        [
                            [0.333251953125, 9.0, 2.0**-20, 9.0],
                            [float("nan"), 9.0, float("inf"), 9.0],
                        ],
                        dtype=dtype,
                    )
                    weights = (
                        storage[:, ::2] if strided else storage[:, ::2].contiguous()
                    )
                    ids = torch.tensor([[0, 1], [-1, -1]], dtype=torch.int32)
                    original = weights.clone()
                    with ObserveScoreCopies() as observed:
                        routing = flashinfer_trtllm._get_routing_for_flashinfer_routed(
                            StandardTopKOutput(weights, ids, self.logits[:2]),
                            promote_half_scores=True,
                        )
                    if dtype == torch.float16:
                        self.assertEqual(
                            observed.copies, [torch.ops.aten._to_copy.default]
                        )
                    else:
                        self.assertEqual(len(observed.copies), int(strided))
                    actual_ids, actual_weights = routing
                    self.assertIs(actual_ids, ids)
                    expected_dtype = torch.float32 if dtype == torch.float16 else dtype
                    self.assertEqual(actual_weights.dtype, expected_dtype)
                    self.assertTrue(actual_weights.is_contiguous())
                    torch.testing.assert_close(
                        actual_weights.float(),
                        original.float(),
                        rtol=0,
                        atol=0,
                        equal_nan=True,
                    )
                    torch.testing.assert_close(
                        weights, original, rtol=0, atol=0, equal_nan=True
                    )
                    if dtype != torch.float16 and not strided:
                        self.assertIs(actual_weights, weights)

    def test_fp8_padding_bound_still_runs_select_experts_hooks(self):
        """A padding bound without a placement remap keeps the in-kernel router, since
        materializing costs a TopK and a mask per layer each decode step; routed-expert
        capture, distribution recording and routing simulation still see the routes."""
        from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            StandardDispatchOutput,
        )
        from sglang.srt.layers.moe.utils import RoutingMethodType

        provider = ModuleType("flashinfer.fused_moe")
        provider.Fp8QuantizationType = IntEnum(
            "Fp8QuantizationType", {"DeepSeekFp8": 0, "MxFp8": 1}
        )
        kernels = []

        def routed_kernel(*, output, **kwargs):
            kernels.append("routed")
            output.zero_()

        def logits_kernel(*, output, **kwargs):
            kernels.append("logits")
            output.zero_()

        provider.trtllm_fp8_block_scale_routed_moe = routed_kernel
        provider.trtllm_fp8_block_scale_moe = logits_kernel
        quant_info = flashinfer_trtllm.FlashInferTrtllmFp8MoeQuantInfo(
            w13_weight=torch.empty((4, 4, 2)),
            w2_weight=torch.empty((4, 2, 2)),
            global_num_experts=4,
            local_expert_offset=0,
            local_num_experts=4,
            intermediate_size=2,
            routing_method_type=RoutingMethodType.RenormalizeNaive,
            block_quant=True,
            weight_block_k=128,
            w13_weight_scale_inv=torch.ones((4, 1, 1)),
            w2_weight_scale_inv=torch.ones((4, 1, 1)),
        )

        class Hook:
            ids = None

            def capture(self, *, layer_id, topk_indices):
                self.ids = topk_indices.clone()

            def on_select_experts(self, topk_ids):
                self.ids = topk_ids.clone()

        def run_layer():
            kernels.clear()
            router = self._router(output_format=TopKOutputFormat.BYPASSED)
            with get_exec().moe.override(ep_dispatch_algorithm=None):
                lazy = router.forward_cuda(
                    self.hidden, self.logits, num_token_non_padded=torch.tensor(2)
                )
            self.assertIsNone(lazy.expert_location_dispatch_info)
            with (
                get_parallel().override(tp_group=None),
                patch.dict(sys.modules, {"flashinfer.fused_moe": provider}),
                patch.object(
                    flashinfer_trtllm,
                    "trtllm_fp8_block_scale_moe_out_wrapper",
                    inspect.unwrap(
                        flashinfer_trtllm.trtllm_fp8_block_scale_moe_out_wrapper
                    ),
                ),
                patch.object(
                    flashinfer_trtllm,
                    "trtllm_fp8_block_scale_routed_moe_out_wrapper",
                    inspect.unwrap(
                        flashinfer_trtllm.trtllm_fp8_block_scale_routed_moe_out_wrapper
                    ),
                ),
                patch.object(
                    flashinfer_trtllm,
                    "per_token_group_quant_fp8",
                    return_value=(self.hidden, torch.ones((1, 1))),
                ),
            ):
                flashinfer_trtllm.fused_experts_none_to_flashinfer_trtllm_fp8(
                    StandardDispatchOutput(self.hidden, None, lazy),
                    quant_info,
                    MoeRunnerConfig(activation="silu"),
                )

        with self.subTest(hook=None):
            run_layer()
            self.assertEqual(kernels, ["logits"])

        with self.subTest(hook="capture"):
            hook = Hook()
            get_resources().experts_capturer = hook
            try:
                run_layer()
            finally:
                get_resources().experts_capturer = None
            self.assertEqual(kernels, ["routed"])
            self.assertEqual(hook.ids[:2].tolist(), [[0, 1], [0, 1]])

        with self.subTest(hook="recording"):
            hook = Hook()
            previous = get_resources().expert_distribution_recorder
            get_resources().expert_distribution_recorder = hook
            try:
                with get_exec().moe.override(expert_distribution_recorder_mode="stat"):
                    run_layer()
            finally:
                get_resources().expert_distribution_recorder = previous
            self.assertEqual(kernels, ["routed"])
            self.assertEqual(hook.ids[:2].tolist(), [[0, 1], [0, 1]])

        with self.subTest(hook="simulation"):
            with (
                envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.override(True),
                patch.object(topk_module, "apply_routing_simulation") as simulate,
            ):
                run_layer()
            self.assertEqual(kernels, ["routed"])
            simulate.assert_called_once()

    def test_in_range_draft_loads_experts_in_its_routing_order(self):
        """Draft expert weights stay in logical order despite a permuted target map."""
        outputs = []
        for is_draft in (False, True):
            method = UnquantizedFusedMoEMethod()
            scope = _draft_build() if is_draft else get_parallel().override()
            with (
                scope,
                patch.object(method, "create_weights"),
                get_parallel().override(
                    tp_size=1,
                    moe_ep_size=1,
                    moe_ep_rank=0,
                    moe_tp_size=1,
                    moe_tp_rank=0,
                ),
            ):
                layer = FusedMoE(
                    num_experts=4,
                    hidden_size=2,
                    intermediate_size=2,
                    layer_id=0,
                    top_k=2,
                    quant_method=method,
                )
            weights = torch.nn.Parameter(torch.zeros((4, 2, 2)), requires_grad=False)
            for expert_id in range(4):
                layer.weight_loader(
                    param=weights,
                    loaded_weight=torch.eye(2) * (expert_id + 1),
                    weight_name="experts.w2_weight",
                    shard_id="w2",
                    expert_id=expert_id,
                )
            self.assertEqual(
                weights[:, 0, 0].tolist(), [1, 2, 3, 4] if is_draft else [2, 4, 1, 3]
            )
            router = self._router(is_draft=is_draft)
            topk = router.forward_native(self.hidden, self.logits)
            expert_outputs = torch.einsum(
                "tkij,tj->tki", weights[topk.topk_ids], self.hidden
            )
            outputs.append((expert_outputs * topk.topk_weights[..., None]).sum(dim=1))
        torch.testing.assert_close(outputs[0], outputs[1])
        expected_scale = torch.softmax(self.logits[:, :2], dim=-1) @ torch.tensor(
            [1.0, 2.0]
        )
        torch.testing.assert_close(outputs[1], self.hidden * expected_scale[:, None])

    def test_lp_keeps_global_shared_columns_outside_routed_domain(self):
        router = self._router(num_fused_shared_experts=1)
        ids = torch.tensor([[0, 4], [1, 4], [2, 4], [3, 4]], dtype=torch.int32)
        weights = torch.tensor([[0.8, 0.2]]).repeat(4, 1)
        solved = []

        def solve(routed_ids):
            self.assertEqual(routed_ids.tolist(), [[0], [1], [2], [3]])
            solved.append(routed_ids.clone())
            return torch.ones(4, 1)

        def dispatch(routed_ids, info, probability=None):
            self.assertTrue(bool(((routed_ids >= 0) & (routed_ids < 4)).all()))
            return info.partial_logical_to_rank_dispatch_physical_map[routed_ids]

        get_resources().lplb_solvers[0] = SimpleNamespace(solve=solve)
        self.addCleanup(get_resources().lplb_solvers.pop, 0)
        with (
            get_exec().moe.override(ep_dispatch_algorithm="lp"),
            patch.object(topk_module, "_is_cuda", True),
            patch.object(topk_module, "topk_ids_logical_to_physical", dispatch),
        ):
            _, info = router.routing_inputs()
            output_ids, output_weights, _ = topk_module._post_process_topk_ids(
                ids,
                weights,
                topk_config=router.topk_config,
                router_logits=self.logits,
                layer_id=0,
                num_token_non_padded=torch.tensor(2),
                expert_location_dispatch_info=info,
            )
        self.assertEqual(len(solved), 1)
        self.assertEqual(output_ids.tolist(), [[2, 4], [0, 4], [-1, -1], [-1, -1]])
        torch.testing.assert_close(output_weights[:2], weights[:2])

    def test_lazy_lp_materialization_uses_its_owner_or_explicit_override(self):
        """Lazy dispatcher materialization must retain the layer's solver and capture slot."""
        get_resources().expert_location_metadata = _placement(num_layers=8)
        hidden = self.hidden.to(torch.bfloat16)
        group = SimpleNamespace(all_gatherv=lambda tensors, sizes: tensors)
        dispatcher = object.__new__(FlashinferDispatcher)
        dispatcher.ep_size = 1
        dispatcher.ep_rank = 0
        with get_parallel().override(moe_ep_size=1, moe_ep_rank=0):
            dispatcher.prefill_dispatcher = StandardDispatcher(
                SimpleNamespace(
                    runner_backend=MoeRunnerBackend.FLASHINFER_TRTLLM,
                    num_experts=4,
                    num_local_experts=4,
                    num_fused_shared_experts=0,
                )
            )
        for owner, override, expected_owner in (
            (7, None, 7),
            (0, None, 0),
            (7, 0, 0),
            (0, 7, 7),
        ):
            with self.subTest(owner=owner, override=override):
                solved = []
                captured = {}

                def solver(layer_id):
                    def solve(ids):
                        self.assertEqual(ids.tolist(), [[0, 1]] * 4)
                        solved.append(layer_id)
                        return torch.ones((4, 1))

                    return SimpleNamespace(solve=solve)

                class Capture:
                    def capture(self, *, layer_id, topk_indices):
                        captured[layer_id] = topk_indices.clone()

                def dispatch_probability(ids, info, probability):
                    return info.partial_logical_to_rank_dispatch_physical_map[ids]

                with (
                    get_exec().moe.override(ep_dispatch_algorithm="lp"),
                    get_parallel().override(
                        tp_group=group, moe_ep_size=1, moe_ep_rank=0
                    ),
                    patch.dict(
                        get_resources().lplb_solvers,
                        {0: solver(0), 7: solver(7)},
                        clear=True,
                    ),
                    patch.object(get_resources(), "experts_capturer", Capture()),
                    patch.object(topk_module, "_is_cuda", True),
                    patch.object(
                        expert_location_dispatch,
                        "_topk_ids_logical_to_physical_probability",
                        dispatch_probability,
                    ),
                    patch(
                        "sglang.srt.layers.moe.token_dispatcher.flashinfer.get_dp_global_num_tokens",
                        return_value=None,
                    ),
                ):
                    router = self._router(
                        layer_id=owner, output_format=TopKOutputFormat.BYPASSED
                    )
                    output = router.forward_cuda(
                        hidden, self.logits, num_token_non_padded=torch.tensor(2)
                    )
                    self.assertEqual(len(output), 5)
                    if override is not None:
                        output = output.to_standard(layer_id=override)
                    dispatched = dispatcher._dispatch_prefill_allgather(hidden, output)
                self.assertEqual(solved, [expected_owner])
                self.assertEqual(set(captured), {expected_owner})
                self.assertEqual(captured[expected_owner].tolist(), [[0, 1]] * 4)
                self.assertEqual(
                    dispatched.topk_output.topk_ids.tolist(),
                    [[2, 0], [2, 0], [-1, -1], [-1, -1]],
                )
                self.assertIs(dispatched.hidden_states, hidden)

    def test_empty_target_participates_in_lp_without_caller_layer_id(self):
        class Solver:
            def __init__(self):
                self.participations = []

            def solve(self, ids):
                self.participations.append(tuple(ids.shape))

        solver = Solver()
        get_resources().lplb_solvers[0] = solver
        self.addCleanup(get_resources().lplb_solvers.pop, 0)
        target = self._router()
        with _draft_build():
            draft = self._router()
        with get_parallel().override(tp_group=SimpleNamespace(world_size=1)):
            output = target.empty_topk_output(torch.device("cpu"))
            draft_output = draft.empty_topk_output(torch.device("cpu"))
        self.assertEqual(output.topk_ids.shape, (0, 2))
        self.assertEqual(draft_output.topk_ids.shape, (0, 2))
        self.assertEqual(solver.participations, [(0, 2)])

    def test_compile_reads_current_buffer(self):
        router = self._router(is_draft=True)
        batch = _batch(3)

        def mask_rows(x):
            bound, _ = router.routing_inputs()
            return x * (torch.arange(x.shape[0]) < bound)

        compiled = torch.compile(mask_rows, backend="eager", fullgraph=True)
        with forward_context(
            ForwardContext(attn_backend=object()), forward_batch=batch
        ):
            self.assertEqual(compiled(torch.ones(4)).tolist(), [1.0, 1.0, 1.0, 0.0])
            batch.num_token_non_padded.fill_(1)
            self.assertEqual(compiled(torch.ones(4)).tolist(), [1.0, 0.0, 0.0, 0.0])


class TestRouterMasksPaddedRows(CustomTestCase):
    def setUp(self):
        super().setUp()
        config = get_context().override_server_args()
        config.install()
        self.addCleanup(config.restore)
        for name, value in (
            ("_is_cuda", True),
            ("_is_hip", False),
            ("_use_aiter", False),
            ("biased_grouped_topk", topk_module.biased_grouped_topk_gpu),
            # FlashInfer's DeepSeek router, imported on CUDA only.
            ("fused_topk_deepseek", None),
        ):
            scope = patch.object(topk_module, name, value, create=True)
            scope.start()
            self.addCleanup(scope.stop)

    def _route(self, slots, num_experts=256):
        """The count the router got and the count the post-route mask got."""
        rows, top_k = 4, 8
        count = torch.tensor(2, dtype=torch.int32)
        gate_kwargs, mask_counts = {}, []

        def gate(scores, bias, topk, **kwargs):
            gate_kwargs.update(kwargs)
            return (
                torch.zeros(rows, topk),
                torch.zeros(rows, topk, dtype=torch.int32),
            )

        def mask(topk_ids, expert_location_dispatch_info, num_token_non_padded):
            mask_counts.append(num_token_non_padded)
            return topk_ids

        config = TopKConfig(
            top_k=top_k,
            use_grouped_topk=True,
            topk_group=1,
            num_expert_group=1,
            correction_bias=torch.zeros(num_experts),
            scoring_func="sigmoid",
            allow_routed_experts_capture=False,
        )
        with (
            patch(
                "sglang.kernels.ops.moe.moe_fused_gate.moe_fused_gate", side_effect=gate
            ),
            patch.object(topk_module, "_biased_grouped_topk_postprocess", mask),
            get_forward().scoped(megakernel_slots=slots),
        ):
            topk_module.select_experts(
                torch.zeros(rows, 4),
                torch.zeros(rows, num_experts),
                config,
                num_token_non_padded=count,
            )
        (mask_count,) = mask_counts
        return count, gate_kwargs.get("num_token_non_padded"), mask_count

    def test_a_covered_step_hands_the_count_to_the_ungrouped_sigmoid_gate(self):
        """The fused gate routes the padded rows to no expert itself, so the separate
        mask runs without a count; elsewhere the mask keeps its count."""
        covered = MegakernelSlots(moe_router_masks_padded_rows=True)
        count, gate_count, mask_count = self._route(covered)
        self.assertIs(gate_count, count)
        self.assertIsNone(mask_count)

        for slots in (None, MegakernelSlots()):
            with self.subTest(slots=slots):
                count, gate_count, mask_count = self._route(slots)
                self.assertIsNone(gate_count)
                self.assertIs(mask_count, count)

        # The JIT gate's route (e.g. 384 experts) takes no count, so the mask stays.
        count, gate_count, mask_count = self._route(covered, num_experts=384)
        self.assertIsNone(gate_count)
        self.assertIs(mask_count, count)


class TestTopKSymbolicShapes(CustomTestCase):
    def test_static_bias_with_unbacked_routing_shape(self):
        """A static expert bias must not infer a symbolic token dimension."""
        torch.manual_seed(0)
        self.addCleanup(torch.compiler.reset)

        for name, decorated, extra_kwargs in (
            ("biased_topk_impl", topk_module.biased_topk_impl, {}),
            (
                "biased_grouped_topk_impl",
                topk_module.biased_grouped_topk_impl,
                {"num_expert_group": 1, "topk_group": 1},
            ),
        ):
            with self.subTest(router=name):
                torch.compiler.reset()
                router = decorated.__wrapped__
                hidden_states = torch.randn(95, 4)
                gating_output = torch.randn(95, 8)
                correction_bias = torch.randn(8)
                kwargs = {
                    "topk": 2,
                    "renormalize": True,
                    **extra_kwargs,
                }

                expected_weights, expected_ids = router(
                    hidden_states, gating_output, correction_bias, **kwargs
                )

                torch._dynamo.decorators.mark_unbacked(
                    gating_output, (0, 1), strict=True
                )
                torch._dynamo.mark_static(correction_bias, 0)
                compiled_router = torch.compile(
                    router, backend="eager", dynamic=True, fullgraph=True
                )
                actual_weights, actual_ids = compiled_router(
                    hidden_states, gating_output, correction_bias, **kwargs
                )

                torch.testing.assert_close(actual_weights, expected_weights)
                torch.testing.assert_close(actual_ids, expected_ids)
                self.assertEqual(actual_weights.dtype, torch.float32)
                self.assertEqual(actual_ids.dtype, torch.int32)
                torch.testing.assert_close(actual_weights.sum(dim=-1), torch.ones(95))


if __name__ == "__main__":
    unittest.main()
