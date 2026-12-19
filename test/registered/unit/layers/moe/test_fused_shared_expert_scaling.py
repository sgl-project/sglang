"""Routed and shared contributions must each receive their scale exactly once."""

from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_model
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=62, suite="base-a-test-cpu")

import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.batch_overlap.operations import _StateDict
from sglang.srt.layers.moe import topk as topk_module
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import (
    StandardCombineInput,
    StandardDispatchOutput,
)
from sglang.srt.layers.moe.topk import StandardTopKOutput, TopK, TopKConfig
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.model_executor.model_runner_components import moe_ep_setup
from sglang.srt.models import deepseek_v2 as deepseek_v2_module
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.test_utils import CustomTestCase


class TestFusedSharedExpertScaling(CustomTestCase):
    # 256 physical routed experts over ep_size=8 -> 32 local routed per rank.
    NUM_PHYSICAL_ROUTED = 256
    EP_SIZE = 8
    EP_RANK = 0
    ROUTED_SCALING_FACTOR = 2.5
    # DeepSeek-V3-style grouped routing with a correction bias, the route that
    # aiter folds rsf into whatever the flag says.
    ROUTING = {"use_grouped_topk": True, "correction_bias": torch.zeros(256)}
    UNBIASED_ROUTING = {"use_grouped_topk": True, "correction_bias": None}

    def _run_remap(self, *, use_aiter, folded_in_topk=False):
        # The remap appends the fused shared column after the routed ones.
        topk_ids = torch.tensor([[5, 40, 100]], dtype=torch.int32)
        routed_weights = torch.tensor([1.0, 0.5, 0.25], dtype=torch.float32)
        topk_weights = routed_weights.unsqueeze(0)

        topk_config = TopKConfig(
            top_k=4,
            shared_experts=SharedExpertsConfig(num_fused_shared_experts=1),
            routed_scaling_factor=self.ROUTED_SCALING_FACTOR,
            apply_routed_scaling_factor_on_output=folded_in_topk,
            **self.ROUTING,
        )

        with (
            patch.object(topk_module, "_use_aiter", use_aiter),
            patch.object(
                topk_module,
                "get_parallel",
                return_value=SimpleNamespace(
                    moe_ep_size=self.EP_SIZE, moe_ep_rank=self.EP_RANK
                ),
            ),
        ):
            _out_ids, out_weights = topk_module.remap_topk_for_per_rank_shared_slots(
                topk_ids.clone(),
                topk_weights.clone(),
                num_fused_shared_experts=1,
                num_physical_routed_experts=self.NUM_PHYSICAL_ROUTED,
                topk_config=topk_config,
            )

        # Routed weights must never be touched by the shared-weight override.
        self.assertTrue(torch.equal(out_weights[0, :-1], routed_weights))
        return out_weights[0, -1].item()

    def _waterfill_shared_weight(self, *, use_aiter, folded_in_topk):
        # Waterfill takes the shared column out of TopK and appends it itself.
        topk = TopK.__new__(TopK)
        torch.nn.Module.__init__(topk)
        topk.layer_id = 0
        topk.enable_waterfill = True
        topk.waterfill_balancer = None
        topk.topk_config = TopKConfig(
            top_k=8,
            routed_scaling_factor=self.ROUTED_SCALING_FACTOR,
            apply_routed_scaling_factor_on_output=folded_in_topk,
            **self.ROUTING,
        )
        model_config = SimpleNamespace(
            hf_config=SimpleNamespace(n_routed_experts=self.NUM_PHYSICAL_ROUTED)
        )
        with (
            patch.object(topk_module, "_use_aiter", use_aiter),
            patch.object(
                moe_ep_setup,
                "get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(ep_num_redundant_experts=0)
                ),
            ),
            get_parallel().override(moe_ep_size=self.EP_SIZE, moe_ep_rank=self.EP_RANK),
        ):
            moe_ep_setup.prepare_moe_topk(
                model=torch.nn.ModuleList([topk]), model_config=model_config
            )
        return topk.waterfill_balancer.shared_weight

    def test_two_batch_overlap_epilogue_applies_factor_once(self):
        """The overlap epilogue must apply the routed scale exactly once."""
        torch.manual_seed(0)
        routed = torch.randn(4, 6)
        shared = torch.randn(4, 6)
        for folded_in_topk in (False, True):
            for has_shared in (False, True):
                with self.subTest(folded_in_topk=folded_in_topk, has_shared=has_shared):
                    moe = SimpleNamespace(
                        routed_scaling_factor=self.ROUTED_SCALING_FACTOR,
                        routed_scaling_factor_fused_in_topk=folded_in_topk,
                        moe_a2a_backend=MoeA2ABackend.DEEPEP,
                    )
                    state = _StateDict()
                    state.hidden_states_after_combine = routed.clone()
                    state.shared_output = shared.clone() if has_shared else None
                    DeepseekV2MoE.op_output(moe, state)

                    expected = routed * (
                        1.0 if folded_in_topk else self.ROUTED_SCALING_FACTOR
                    )
                    if has_shared:
                        expected = expected + shared
                    torch.testing.assert_close(state.hidden_states_mlp_output, expected)

    def _build_deepseek_moe(
        self,
        *,
        folded_in_topk,
        use_aiter,
        correction_bias=True,
        deepseek_v4=False,
        hash_layer=False,
        fused_shared=0,
        ep_size=1,
    ):
        config = SimpleNamespace(
            routed_scaling_factor=self.ROUTED_SCALING_FACTOR,
            n_shared_experts=fused_shared or None,
            n_routed_experts=16,
            num_experts_per_tok=2,
            hidden_act="silu",
            hidden_size=8,
            moe_intermediate_size=8,
            norm_topk_prob=True,
            n_group=4,
            topk_group=2,
            scoring_func="sqrtsoftplus" if deepseek_v4 else "sigmoid",
            num_hash_layers=1 if hash_layer else 0,
            vocab_size=4,
        )
        gate = SimpleNamespace(
            e_score_correction_bias=torch.zeros(16) if correction_bias else None
        )
        experts = SimpleNamespace(
            should_fuse_routed_scaling_factor_in_topk=folded_in_topk,
            runner_backend=None,
            routing_method_type=None,
        )
        exec_config = SimpleNamespace(
            moe=SimpleNamespace(enable_waterfill=False, ep_num_redundant_experts=0)
        )
        module = deepseek_v2_module
        with (
            get_context().override_server_args(),
            patch.object(module, "_use_aiter", use_aiter),
            patch.object(topk_module, "_use_aiter", use_aiter),
            patch.object(
                module,
                "get_parallel",
                return_value=SimpleNamespace(tp_size=1, moe_ep_size=ep_size),
            ),
            patch.object(module, "get_exec", return_value=exec_config),
            patch.object(topk_module, "get_exec", return_value=exec_config),
            get_model().override(
                shared_experts=SharedExpertsConfig(
                    num_fused_shared_experts=fused_shared
                )
            ),
            patch.object(module, "MoEGate", return_value=gate),
            patch.object(
                module, "get_moe_impl_class", return_value=lambda **kwargs: experts
            ),
            patch.object(
                module,
                "SboFlags",
                SimpleNamespace(fuse_shared_experts_inside_sbo=lambda: False),
            ),
        ):
            return module.DeepseekV2MoE(
                config=config, layer_id=0, is_deepseek_v4=deepseek_v4
            )

    def test_dynamic_bias_preserves_the_final_routed_scale(self):
        """Per-token bias must preserve the final scale of the static AITER route."""
        hidden = torch.ones(2, 4)
        logits = torch.zeros(2, 16)
        rsf = self.ROUTED_SCALING_FACTOR

        def aiter_route(
            logits, bias, weights, ids, groups, selected, renormalize, scale
        ):
            weights.fill_((1.0 / weights.shape[1] if renormalize else 0.5) * scale)
            ids.copy_(torch.arange(ids.shape[1]).expand_as(ids))

        with (
            get_context().override_server_args(),
            patch.object(topk_module, "_use_aiter", True),
            patch.object(topk_module, "_is_cuda", False),
            patch.object(topk_module, "_is_hip", False),
            patch.object(
                topk_module, "biased_grouped_topk", topk_module.biased_grouped_topk_gpu
            ),
            patch.object(
                topk_module, "aiter_biased_grouped_topk", aiter_route, create=True
            ),
        ):
            for renormalize in (False, True):
                config = TopKConfig(
                    top_k=4,
                    use_grouped_topk=True,
                    num_expert_group=4,
                    topk_group=2,
                    renormalize=renormalize,
                    correction_bias=torch.zeros(16),
                    routed_scaling_factor=rsf,
                    scoring_func="sigmoid",
                    allow_routed_experts_capture=False,
                )
                for dynamic in (False, True):
                    with self.subTest(renormalize=renormalize, dynamic=dynamic):
                        output = topk_module.select_experts(
                            hidden,
                            logits,
                            config,
                            dynamic_expert_bias=torch.zeros_like(logits)
                            if dynamic
                            else None,
                        )
                        routed = output.topk_weights.sum(dim=-1, keepdim=True)
                        final = deepseek_v2_module._scale_routed_and_add_shared(
                            routed,
                            None,
                            routed_scaling_factor=rsf,
                            fused_in_topk=topk_module.is_routed_scaling_factor_fused_in_topk(
                                config
                            ),
                        )
                        expected = torch.full_like(
                            final, rsf if renormalize else 2.0 * rsf
                        )
                        torch.testing.assert_close(final, expected)

    def test_per_token_bias_keeps_the_shared_coefficient_independent(self):
        """Dynamic routing must not scale shared output by the selected-score sum."""
        logits = torch.zeros(2, 16)
        rsf = self.ROUTED_SCALING_FACTOR
        for renormalize in (False, True):
            for folded in (False, True):
                with self.subTest(renormalize=renormalize, folded=folded):
                    weights, _ = topk_module.biased_grouped_topk_impl(
                        logits,
                        logits,
                        torch.zeros_like(logits),
                        topk=5,
                        renormalize=renormalize,
                        num_expert_group=4,
                        topk_group=2,
                        num_fused_shared_experts=1,
                        routed_scaling_factor=rsf,
                        apply_routed_scaling_factor_on_output=folded,
                    )
                    shared = weights[:, -1] * (1.0 if folded else rsf)
                    torch.testing.assert_close(shared, torch.ones_like(shared))

    def test_unbiased_aiter_global_shared_output_is_scaled_once(self):
        """Restoring the routed scale must retain one shared contribution, including EP."""
        from sglang.kernels.ops.moe import fused_moe_triton_kernels

        def append(ids, weights, count, scale, base, **kwargs):
            return (
                torch.cat((ids, ids.new_full((ids.shape[0], count), base)), dim=-1),
                torch.cat(
                    (weights, weights.new_full((weights.shape[0], count), scale)),
                    dim=-1,
                ),
            )

        with (
            get_context().override_server_args(),
            patch.object(topk_module, "_use_aiter", True),
            patch.object(topk_module, "_is_cuda", False),
            patch.object(topk_module, "_is_hip", False),
            patch.object(topk_module, "grouped_topk", topk_module.grouped_topk_gpu),
            patch.object(
                fused_moe_triton_kernels, "fused_append_shared_experts", append
            ),
        ):
            for ep_size in (1, 4):
                with self.subTest(ep_size=ep_size):
                    moe = self._build_deepseek_moe(
                        folded_in_topk=False,
                        use_aiter=True,
                        correction_bias=False,
                        fused_shared=1,
                        ep_size=ep_size,
                    )
                    moe.topk.topk_config.allow_routed_experts_capture = False
                    output = topk_module.select_experts(
                        torch.ones(1, 8),
                        torch.zeros(1, 16),
                        moe.topk.topk_config,
                    )
                    # Orthogonal expert outputs expose routed and shared coefficients.
                    combined = torch.stack(
                        (
                            output.topk_weights[:, :-1].sum(dim=-1),
                            output.topk_weights[:, -1],
                        ),
                        dim=-1,
                    )
                    final = deepseek_v2_module._scale_routed_and_add_shared(
                        combined,
                        None,
                        routed_scaling_factor=self.ROUTED_SCALING_FACTOR,
                        fused_in_topk=moe.routed_scaling_factor_fused_in_topk,
                    )
                    torch.testing.assert_close(
                        final,
                        torch.tensor([[self.ROUTED_SCALING_FACTOR, 1.0 / ep_size]]),
                    )

    def _run_post_process_standard_path(self, *, scaling_factor):
        topk_ids = torch.tensor([[5, 40, 100, 256]], dtype=torch.int32)
        topk_weights = torch.tensor([[1.0, 0.5, 0.25, 1.0]], dtype=torch.float32)
        topk_config = TopKConfig(
            top_k=4,
            shared_experts=SharedExpertsConfig(num_fused_shared_experts=1),
            fused_shared_experts_scaling_factor=scaling_factor,
            allow_routed_experts_capture=False,
        )
        router_logits = torch.zeros((1, 256), dtype=torch.float32)
        with (
            patch.object(topk_module, "_is_cuda", False),
            patch.object(topk_module, "_is_hip", False),
            patch.object(topk_module, "_use_aiter", False),
            patch.object(
                topk_module, "has_per_rank_fused_shared_slots", return_value=False
            ),
        ):
            _out_ids, out_weights, _recorder_ids = topk_module._post_process_topk_ids(
                topk_ids.clone(),
                topk_weights.clone(),
                topk_config,
                router_logits,
                layer_id=0,
            )
        self.assertTrue(torch.equal(out_weights[0, :-1], topk_weights[0, :-1]))
        return out_weights[0, -1].item()

    def _route_with_per_rank_slots(self, *, num_fused_shared_experts, logits, bias):
        topk_config = TopKConfig(
            top_k=8 + num_fused_shared_experts,
            shared_experts=SharedExpertsConfig(
                num_fused_shared_experts=num_fused_shared_experts
            ),
            renormalize=True,
            correction_bias=bias,
            torch_native=True,
            scoring_func="sigmoid",
            routed_scaling_factor=self.ROUTED_SCALING_FACTOR,
            allow_routed_experts_capture=False,
        )
        with (
            patch.object(topk_module, "_use_aiter", False),
            patch.object(
                topk_module,
                "has_per_rank_fused_shared_slots",
                side_effect=lambda num_fused: num_fused > 0,
            ),
            get_parallel().override(moe_ep_size=self.EP_SIZE, moe_ep_rank=self.EP_RANK),
        ):
            out = topk_module.select_experts(
                torch.empty(logits.shape[0], 1), logits, topk_config
            )
        return out.topk_ids, out.topk_weights

    def test_hash_topk_fold_with_a_fused_shared_slot_matches_later_scaling(self):
        """Folding scales the whole row, shared column included, by the factor
        the runner or model applies later without it, so the fused shared
        expert keeps the weight it has without folding."""
        from sglang.srt.layers.moe import hash_topk as hash_topk_module

        logits = torch.randn(3, 8)
        input_ids = torch.tensor([0, 5, 9])
        for per_rank in (False, True):
            outputs = {}
            for fold in (False, True):
                with (
                    self.subTest(per_rank=per_rank, fold=fold),
                    get_context().override_server_args(
                        model_path="dummy", device="cpu"
                    ),
                    get_model().override(
                        shared_experts=SharedExpertsConfig(num_fused_shared_experts=1)
                    ),
                    get_parallel().override(moe_ep_size=1, moe_ep_rank=0),
                    patch.object(
                        hash_topk_module,
                        "has_per_rank_fused_shared_slots",
                        return_value=per_rank,
                    ),
                    envs.SGLANG_OPT_USE_FUSED_HASH_TOPK.override(False),
                ):
                    router = hash_topk_module.HashTopK(
                        2,
                        8,
                        vocab_size=16,
                        routed_scaling_factor=self.ROUTED_SCALING_FACTOR,
                        apply_routed_scaling_factor_on_output=fold,
                        layer_id=0,
                        is_draft=True,
                    )
                    outputs[fold] = router(torch.zeros(3, 4), logits, input_ids)
            self.assertEqual(
                outputs[True].topk_ids.tolist(), outputs[False].topk_ids.tolist()
            )
            torch.testing.assert_close(
                outputs[True].topk_weights,
                outputs[False].topk_weights * self.ROUTED_SCALING_FACTOR,
            )

    def test_per_rank_slot_routes_like_no_fusion(self):
        """With per-rank shared slots the router must pick and renormalize the
        routed experts alone. Asked for top_k with the shared slot counted, it
        renormalized over one routed expert too many, which the shared column
        then overwrote, so the kept routed weights summed to about 0.9."""
        torch.manual_seed(0)
        logits = torch.randn(16, self.NUM_PHYSICAL_ROUTED)
        bias = 0.1 * torch.randn(self.NUM_PHYSICAL_ROUTED)
        ref_ids, ref_weights = self._route_with_per_rank_slots(
            num_fused_shared_experts=0, logits=logits, bias=bias
        )
        ids, weights = self._route_with_per_rank_slots(
            num_fused_shared_experts=1, logits=logits, bias=bias
        )

        self.assertEqual(ids.shape, (16, 9))
        torch.testing.assert_close(weights[:, :8].sum(-1), torch.ones(16))
        # Rank r's routed block starts at r * (num_local_routed + 1).
        num_local_routed = self.NUM_PHYSICAL_ROUTED // self.EP_SIZE
        expected_ids = ref_ids + ref_ids // num_local_routed
        order, ref_order = ids[:, :8].argsort(-1), expected_ids.argsort(-1)
        self.assertTrue(
            torch.equal(
                ids[:, :8].gather(-1, order), expected_ids.gather(-1, ref_order)
            )
        )
        torch.testing.assert_close(
            weights[:, :8].gather(-1, order), ref_weights.gather(-1, ref_order)
        )


class TestKtRoutedScaling(CustomTestCase):
    """KTEPWrapperMethod scales the CPU experts' sum the way the wrapped GPU
    method scales its own output, so models need no KT special case."""

    ROUTED_SCALING_FACTOR = 2.5
    NUM_GPU_EXPERTS = 4

    @contextmanager
    def _cpu_tp1(self):
        with (
            get_context().override_server_args(model_path="dummy", device="cpu"),
            get_parallel().override(tp_size=1, tp_rank=0),
        ):
            yield

    def _wrap(self, gpu_method):
        from sglang.srt.layers.moe import kt_ep_wrapper

        with patch.object(kt_ep_wrapper, "KTRANSFORMERS_AVAILABLE", True):
            return kt_ep_wrapper.KTEPWrapperMethod(
                gpu_method, SimpleNamespace(num_gpu_experts=self.NUM_GPU_EXPERTS)
            )

    def _ct_nvfp4_cutlass_scheme(self):
        from sglang.srt.layers.quantization.compressed_tensors.schemes import (
            compressed_tensors_w4a4_nvfp4_moe as ct_nvfp4,
        )

        # The scheme refuses to build off Blackwell and reads its backend at init.
        with (
            patch.object(
                ct_nvfp4,
                "get_platform",
                return_value=SimpleNamespace(is_blackwell=True),
            ),
            patch.object(
                ct_nvfp4,
                "get_moe_runner_backend",
                return_value=MoeRunnerBackend.FLASHINFER_CUTLASS,
            ),
        ):
            return ct_nvfp4.CompressedTensorsW4A4Nvfp4MoE()

    def test_cpu_experts_get_the_scale_the_gpu_runner_applies(self):
        torch.manual_seed(0)
        x = torch.randn(3, 8)
        gpu_out = torch.randn(3, 8)
        cpu_out = torch.randn(3, 8)
        dispatch_output = StandardDispatchOutput(
            hidden_states=x,
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(
                topk_weights=torch.rand(3, 2),
                topk_ids=torch.tensor([[0, 5], [1, 2], [6, 7]], dtype=torch.int32),
                router_logits=torch.randn(3, 8),
            ),
        )
        for fused_in_topk in (False, True):
            with self.subTest(fused_in_topk=fused_in_topk), self._cpu_tp1():
                method = self._wrap(
                    SimpleNamespace(
                        apply=lambda layer, d: StandardCombineInput(gpu_out.clone())
                    )
                )
                method.moe_runner_config = MoeRunnerConfig(
                    routed_scaling_factor=self.ROUTED_SCALING_FACTOR
                )
                layer = SimpleNamespace(
                    should_fuse_routed_scaling_factor_in_topk=fused_in_topk
                )
                with (
                    patch.object(method, "submit"),
                    patch.object(method, "sync", return_value=cpu_out),
                ):
                    output = method.apply(layer, dispatch_output).hidden_states

                # Top-k fusion already scaled the weights the CPU experts used.
                cpu_scale = 1.0 if fused_in_topk else self.ROUTED_SCALING_FACTOR
                torch.testing.assert_close(output, gpu_out + cpu_scale * cpu_out)

    def test_topk_fusion_follows_the_wrapped_method(self):
        from sglang.srt.layers.moe.fused_moe_triton.layer import (
            _fuses_routed_scaling_factor_in_topk,
        )
        from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod

        with self._cpu_tp1():
            gpu = Fp8MoEMethod(
                Fp8Config(
                    is_checkpoint_fp8_serialized=True, weight_block_size=[128, 128]
                )
            )
            wrapped = self._wrap(gpu)
        for backend in (MoeRunnerBackend.CUTLASS, MoeRunnerBackend.TRITON):
            self.assertEqual(
                _fuses_routed_scaling_factor_in_topk(wrapped, backend),
                _fuses_routed_scaling_factor_in_topk(gpu, backend),
            )
        # Fp8 + CUTLASS folds the factor into top-k; it must under KT too.
        self.assertTrue(
            _fuses_routed_scaling_factor_in_topk(wrapped, MoeRunnerBackend.CUTLASS)
        )

    def test_ct_nvfp4_cutlass_applies_the_scale_unless_topk_fused(self):
        """The CUTLASS runner scales exactly when top-k did not fold the factor."""
        scheme = self._ct_nvfp4_cutlass_scheme()
        scheme.moe_runner_config = MoeRunnerConfig()
        scheme.runner = SimpleNamespace(run=lambda d, quant_info: quant_info)
        weights = {
            name: torch.zeros(1)
            for name in (
                "w13_weight",
                "w2_weight",
                "w13_input_scale_quant",
                "w13_weight_scale",
                "g1_alphas",
                "w2_input_scale_quant",
                "w2_weight_scale",
                "g2_alphas",
            )
        }
        for fused_in_topk in (False, True):
            with self.subTest(fused_in_topk=fused_in_topk):
                layer = SimpleNamespace(
                    _cutlass_swiglu_params=(None, None, None),
                    should_fuse_routed_scaling_factor_in_topk=fused_in_topk,
                    **weights,
                )
                quant_info = scheme.apply_weights(
                    layer, SimpleNamespace(hidden_states=torch.zeros(2, 4))
                )
                self.assertIs(quant_info.apply_routed_scaling_factor, not fused_in_topk)

    def test_ct_nvfp4_cutlass_folds_the_scale_into_topk(self):
        """On CUTLASS, compressed-tensors NVFP4 folds the factor into top-k, as
        ModelOpt NVFP4 does, so A2A model epilogues do not apply it again."""
        from sglang.srt.layers.moe.fused_moe_triton.layer import (
            _fuses_routed_scaling_factor_in_topk,
        )
        from sglang.srt.layers.quantization.compressed_tensors import (
            compressed_tensors as ct,
        )
        from sglang.srt.layers.quantization.compressed_tensors.schemes import (
            compressed_tensors_w4a4_nvfp4_moe as ct_nvfp4,
        )

        backend = MoeRunnerBackend.FLASHINFER_CUTLASS
        scheme = self._ct_nvfp4_cutlass_scheme()
        layer = SimpleNamespace(scheme=scheme)
        method = ct.CompressedTensorsFusedMoEMethod(quantization_config=None)
        with patch.object(ct_nvfp4, "MoeRunner"):
            method.create_moe_runner(layer, MoeRunnerConfig())
        self.assertTrue(_fuses_routed_scaling_factor_in_topk(method, backend))
        with self._cpu_tp1():
            wrapped = self._wrap(method)
        self.assertTrue(_fuses_routed_scaling_factor_in_topk(wrapped, backend))

    def test_cutlass_runner_honors_the_flag_for_every_quant_type(self):
        """The CUTLASS runner scales fp4 output exactly when the flag is set."""
        from sglang.srt.layers.moe.moe_runner import flashinfer_cutlass

        kernel_out = torch.full((2, 4), 3.0)

        def fake_kernel(*, output, **_):
            return [output.copy_(kernel_out)]

        runner_config = SimpleNamespace(
            apply_router_weight_on_input=False,
            is_gated=True,
            routed_scaling_factor=self.ROUTED_SCALING_FACTOR,
            moe_ep_size=1,
            moe_ep_rank=0,
            moe_tp_size=1,
            moe_tp_rank=0,
        )
        dispatch_output = StandardDispatchOutput(
            hidden_states=torch.zeros(2, 4, dtype=torch.bfloat16),
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(
                topk_weights=torch.ones(2, 1),
                topk_ids=torch.zeros(2, 1, dtype=torch.int32),
                router_logits=torch.zeros(2, 1),
            ),
        )
        scales = [torch.zeros(1)] * 6
        with (
            patch.object(
                flashinfer_cutlass,
                "_flashinfer_cutlass_fused_moe",
                return_value=(fake_kernel, None),
            ),
            patch.object(flashinfer_cutlass, "_activation_type", return_value=None),
            patch.object(
                flashinfer_cutlass, "_cutlass_moe_tune_max_num_tokens", return_value=8
            ),
            patch.object(flashinfer_cutlass, "is_sm120", return_value=False),
        ):
            for apply_scale in (True, False):
                with self.subTest(apply_routed_scaling_factor=apply_scale):
                    quant_info = flashinfer_cutlass.FlashInferCutlassMoeQuantInfo(
                        quant_type="fp4",
                        w13_weight=torch.zeros(8, dtype=torch.uint8),
                        w2_weight=torch.zeros(8, dtype=torch.uint8),
                        quant_scales=scales,
                        output_dtype=torch.float32,
                        apply_routed_scaling_factor=apply_scale,
                    )
                    output = flashinfer_cutlass._run_flashinfer_cutlass(
                        dispatch_output=dispatch_output,
                        quant_info=quant_info,
                        runner_config=runner_config,
                        output=torch.empty(2, 4),
                    )
                    scale = self.ROUTED_SCALING_FACTOR if apply_scale else 1.0
                    torch.testing.assert_close(output, kernel_out * scale)

    def test_mxfp4_marlin_and_flashinfer_fold_the_scale_into_topk(self):
        """The MXFP4 Marlin and FlashInfer runners never apply the factor, so
        top-k must."""
        from sglang.srt.layers.moe.fused_moe_triton.layer import (
            _fuses_routed_scaling_factor_in_topk,
        )
        from sglang.srt.layers.quantization import mxfp4

        cases = [
            (MoeRunnerBackend.MARLIN, MoeA2ABackend.NONE, True),
            (MoeRunnerBackend.MARLIN, MoeA2ABackend.MEGAMOE, True),
            (MoeRunnerBackend.FLASHINFER_MXFP4, MoeA2ABackend.NONE, True),
            (MoeRunnerBackend.FLASHINFER_MXFP4, MoeA2ABackend.MEGAMOE, False),
            (MoeRunnerBackend.TRITON, MoeA2ABackend.NONE, False),
        ]
        # The FlashInfer MXFP4 method picks its kernel from the GPU at init.
        sm100 = SimpleNamespace(is_sm100=True, is_sm120=False, is_sm90=False)
        for runner_backend, a2a_backend, expected in cases:
            with (
                self.subTest(runner=runner_backend, a2a=a2a_backend),
                self._cpu_tp1(),
                patch.object(
                    mxfp4, "get_moe_runner_backend", return_value=runner_backend
                ),
                patch.object(mxfp4, "get_moe_a2a_backend", return_value=a2a_backend),
                patch.object(mxfp4, "get_platform", return_value=sm100),
            ):
                method = mxfp4.Mxfp4MoEMethod(prefix="")
                wrapped = self._wrap(method)
            for quant_method in (method, wrapped):
                self.assertIs(
                    _fuses_routed_scaling_factor_in_topk(quant_method, runner_backend),
                    expected,
                )

    def test_gguf_gpu_experts_get_the_scale_from_the_wrapper(self):
        """GGUF MoE never applies the factor, so the wrapper scales both parts."""
        from sglang.srt.layers.quantization.gguf import GGUFConfig, GGUFMoEMethod

        torch.manual_seed(0)
        gpu_out = torch.randn(3, 8)
        cpu_out = torch.randn(3, 8)
        dispatch_output = StandardDispatchOutput(
            hidden_states=torch.randn(3, 8),
            hidden_states_scale=None,
            topk_output=StandardTopKOutput(
                topk_weights=torch.rand(3, 2),
                topk_ids=torch.tensor([[0, 5], [1, 2], [6, 7]], dtype=torch.int32),
                router_logits=torch.randn(3, 8),
            ),
        )
        for fused_in_topk in (False, True):
            with self.subTest(fused_in_topk=fused_in_topk), self._cpu_tp1():
                gpu = GGUFMoEMethod(GGUFConfig())
                gpu.apply = lambda layer, d: StandardCombineInput(gpu_out.clone())
                method = self._wrap(gpu)
                method.moe_runner_config = MoeRunnerConfig(
                    routed_scaling_factor=self.ROUTED_SCALING_FACTOR
                )
                layer = SimpleNamespace(
                    should_fuse_routed_scaling_factor_in_topk=fused_in_topk
                )
                with (
                    patch.object(method, "submit"),
                    patch.object(method, "sync", return_value=cpu_out),
                ):
                    output = method.apply(layer, dispatch_output).hidden_states

                scale = 1.0 if fused_in_topk else self.ROUTED_SCALING_FACTOR
                torch.testing.assert_close(output, scale * (gpu_out + cpu_out))

    def test_models_leave_kt_scaling_to_the_wrapper(self):
        """A model-side KT multiply scales the GPU experts a second time."""
        import sglang.srt.models

        offenders = [
            path.name
            for models_dir in map(Path, sglang.srt.models.__path__)
            for path in sorted(models_dir.rglob("*.py"))
            if "KTEPWrapperMethod" in path.read_text()
        ]
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
