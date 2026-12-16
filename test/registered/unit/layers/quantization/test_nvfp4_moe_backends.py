"""Numerics for the NVFP4 FusedMoE runner backends (--moe-runner-backend).

Real FusedMoE path (NVFP4 checkpoint shards through the real weight_loader
-> weight processing -> forward) per backend vs a dequantized torch MoE
reference. Single GPU, tp=ep=1.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization import modelopt_quant
from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4Config
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.srt.utils import get_device_sm, round_up
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.layer_ut_utils import assert_output_close, init_single_process_dist
from sglang.test.quant_ref_utils import (
    FLOAT4_E2M1_MAX,
    FLOAT8_E4M3_MAX,
    dequantize_nvfp4_to_dtype,
    quantize_nvfp4_shard,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=32, stage="base-b", runner_config="4-gpu-b200")

E, H, I, TOPK, M = 8, 1024, 1024, 2, 32


@unittest.skipIf(get_device_sm() < 100, "NVFP4 MoE backends require SM100+")
class TestNvFp4MoeBackends(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        init_single_process_dist(master_port=29631)
        torch.set_default_device("cuda")

    def _run_backend(
        self,
        backend: str,
        intermediate_size: int = I,
        swiglu_limit: float | None = None,
        *,
        top_k: int = TOPK,
        is_w4a16: bool = False,
        apply_router_weight_on_input: bool = False,
        check_magnitude: bool = False,
    ):
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        from sglang.srt.layers.moe.topk import TopKConfig, select_experts

        torch.manual_seed(7)
        quant_config = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True, group_size=16
        )
        quant_config.is_w4a16 = is_w4a16
        with (
            get_context().override_server_args(model_path="dummy"),
            # As a launch records it: a backend other than auto was passed.
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend(backend),
                runner_backend_explicit=backend != "auto",
            ),
            get_parallel().override(
                moe_ep_size=1,
                moe_ep_rank=0,
                moe_tp_size=1,
                moe_tp_rank=0,
                tp_size=1,
                tp_rank=0,
            ),
        ):
            layer = FusedMoE(
                num_experts=E,
                hidden_size=H,
                intermediate_size=intermediate_size,
                layer_id=0,
                top_k=top_k,
                params_dtype=torch.bfloat16,
                quant_config=quant_config,
                swiglu_limit=swiglu_limit,
                gate_up_interleaved=False,
                apply_router_weight_on_input=apply_router_weight_on_input,
            ).cuda()

            # Checkpoint-format shards through the real weight_loader;
            # gate/up placement stays the loader's job.
            refs = {
                "w1": torch.zeros(
                    E, intermediate_size, H, dtype=torch.float32, device="cuda"
                ),
                "w3": torch.zeros(
                    E, intermediate_size, H, dtype=torch.float32, device="cuda"
                ),
                "w2": torch.zeros(
                    E, H, intermediate_size, dtype=torch.float32, device="cuda"
                ),
            }
            act_scale = 1.0 / (FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX)
            for e in range(E):
                ws = {}
                for shard_id in ("w1", "w3", "w2"):
                    rows, cols = (
                        (intermediate_size, H)
                        if shard_id in ("w1", "w3")
                        else (H, intermediate_size)
                    )
                    ws[shard_id] = (
                        torch.randn(rows, cols, dtype=torch.bfloat16, device="cuda")
                        / 10
                    )
                # auto runs flashinfer_cutlass on SM110/SM120, which refuses
                # differing w1 and w3 global scales unless it was passed, so there
                # the auto cases quantize both with one scale that fits either.
                gs13 = None
                if backend == "auto" and get_device_sm() // 10 != 10:
                    amax = torch.maximum(ws["w1"].abs().max(), ws["w3"].abs().max())
                    gs13 = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / amax.to(torch.float32)
                for shard_id, w in ws.items():
                    w_q, sf_linear, gs, w_dequant = quantize_nvfp4_shard(
                        w, gs=gs13 if shard_id in ("w1", "w3") else None
                    )
                    prefix = "w13" if shard_id in ("w1", "w3") else "w2"
                    shards = [
                        ("weight", w_q),
                        ("weight_scale", sf_linear),
                        ("weight_scale_2", (1.0 / gs).clone()),
                    ]
                    if not is_w4a16:
                        # W4A16 checkpoints carry no activation scales.
                        shards.append(
                            ("input_scale", torch.tensor(act_scale, device="cuda"))
                        )
                    for suffix, loaded in shards:
                        name = f"{prefix}_{suffix}"
                        param = getattr(layer, name)
                        layer.weight_loader(
                            param, loaded, name, shard_id=shard_id, expert_id=e
                        )
                    refs[shard_id][e] = w_dequant
            if backend == "flashinfer_cutedsl":
                canonical_w13 = layer.w13_weight.clone()
                swap_ab = get_device_sm() in (100, 103)
                group_size = 16 if swap_ab else 64
                expected_w13 = torch.cat(
                    [
                        canonical_w13[:, offset + start : offset + start + group_size]
                        for start in range(0, intermediate_size, group_size)
                        for offset in (0, intermediate_size)
                    ],
                    dim=1,
                )
            layer.quant_method.process_weights_after_loading(layer)
            if backend == "flashinfer_cutedsl":
                torch.testing.assert_close(layer.w13_weight, expected_w13)
            if backend == "flashinfer_trtllm":
                expected_intermediate = round_up(intermediate_size, 64)
                self.assertEqual(
                    layer.intermediate_size_per_partition, expected_intermediate
                )
                self.assertEqual(
                    layer.moe_runner_config.intermediate_size_per_partition,
                    expected_intermediate,
                )
                self.assertEqual(
                    layer.w13_weight.shape, (E, 2 * expected_intermediate, H // 2)
                )
                self.assertEqual(
                    layer.w2_weight.shape, (E, H, expected_intermediate // 2)
                )

            x = torch.randn(M, H, dtype=torch.bfloat16, device="cuda") / 10
            router_logits = torch.randn(M, E, dtype=torch.float32, device="cuda")
            # Route through the real topk compute path, not a hand-rolled one.
            topk_output = select_experts(
                hidden_states=x,
                router_logits=router_logits,
                # Renormalized top-1 weights are all 1, which would hide where
                # a router-on-input layer applies them.
                topk_config=TopKConfig(
                    top_k=top_k, renormalize=not apply_router_weight_on_input
                ),
            )
            if apply_router_weight_on_input:
                # Llama 4's router returns its weights in the activation dtype.
                topk_output = topk_output._replace(
                    topk_weights=topk_output.topk_weights.to(torch.bfloat16)
                )
            topk_weights, topk_ids = topk_output.topk_weights, topk_output.topk_ids

            out = layer.forward(x, topk_output)
            if backend == "flashinfer_cutedsl":
                self.assertEqual(layer._cutedsl_wrapper.swap_ab, swap_ab)
            if not isinstance(out, torch.Tensor):
                out = out[0] if isinstance(out, tuple) else out.hidden_states

            backend_used = layer.quant_method.get_moe_runner_backend(layer)
            ref = self._torch_moe_reference(
                x,
                topk_weights,
                topk_ids,
                refs["w1"],
                refs["w3"],
                refs["w2"],
                swiglu_limit,
                # A W4A16 layer's activations are quantized with the default
                # activation scale of 1.
                act_scale=1.0 if is_w4a16 else act_scale,
                apply_router_weight_on_input=apply_router_weight_on_input,
                # Marlin keeps 16-bit activations.
                fp4_activations=not backend_used.is_marlin(),
            )
            assert_output_close(self, out, ref)
            if check_magnitude:
                # The cosine check cannot see a scale error, such as a router
                # weight applied twice or not at all.
                norm_ratio = (out.float().norm() / ref.norm()).item()
                self.assertLess(abs(norm_ratio - 1), 0.1)
            return layer

    @staticmethod
    def _torch_moe_reference(
        x,
        topk_weights,
        topk_ids,
        w1_ref,
        w3_ref,
        w2_ref,
        swiglu_limit,
        act_scale=1.0 / (FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX),
        apply_router_weight_on_input=False,
        fp4_activations=True,
    ):
        from flashinfer import fp4_quantize

        def quant_roundtrip(t2d, gs):
            if not fp4_activations:
                return t2d.to(torch.bfloat16).float()
            q, sf = fp4_quantize(t2d.to(torch.bfloat16), gs)
            return dequantize_nvfp4_to_dtype(q, sf, gs, torch.float32)

        # Mirror the kernels' two fp4 activation round trips (input and
        # GEMM1->GEMM2) or the comparison carries ~7% noise. The reference
        # stays in checkpoint semantics (w1=gate, w3=up).
        act_gs = torch.tensor(1.0 / act_scale, dtype=torch.float32, device="cuda")
        m, h = x.shape
        ref = torch.zeros(m, h, dtype=torch.float32, device="cuda")
        for t in range(m):
            for j in range(topk_ids.shape[1]):
                e = int(topk_ids[t, j])
                weight = float(topk_weights[t, j])
                x_t = x[t : t + 1].float()
                if apply_router_weight_on_input:
                    # The runner scales the BF16 input before quantizing it;
                    # Marlin weights GEMM1's output rows, which equals weighting
                    # the input up to rounding.
                    x_t = (x_t * weight).to(torch.bfloat16).float()
                    weight = 1.0
                x_dq = quant_roundtrip(x_t, act_gs)[0]
                gate = x_dq @ w1_ref[e].T
                up = x_dq @ w3_ref[e].T
                if swiglu_limit is not None:
                    gate = gate.clamp(max=swiglu_limit)
                    up = up.clamp(-swiglu_limit, swiglu_limit)
                act = torch.nn.functional.silu(gate) * up
                act_dq = quant_roundtrip(act.unsqueeze(0), act_gs)[0]
                ref[t] += weight * (act_dq @ w2_ref[e].T)
        return ref

    def test_flashinfer_cutlass(self):
        self._run_backend("flashinfer_cutlass")

    def test_auto(self):
        """auto must prepare the weights for the runner it resolves to (TRT-LLM
        on SM100, FlashInfer CUTLASS on SM110/SM120); a layer prepared for one
        runner and dispatched to another fails in its first forward."""
        layer = self._run_backend("auto")
        expected = (
            MoeRunnerBackend.FLASHINFER_TRTLLM
            if get_device_sm() // 10 == 10
            else MoeRunnerBackend.FLASHINFER_CUTLASS
        )
        self.assertIs(layer.quant_method.get_moe_runner_backend(layer), expected)

    def test_flashinfer_cutlass_router_weight_on_input(self):
        """A layer that applies its top-1 router weight to the input (Llama 4)
        dispatches BF16, since flashinfer_cutlass scales that input before
        quantizing it, while the launch's other layers still dispatch FP4."""
        with mock.patch.object(
            modelopt_quant, "_use_nvfp4_dispatch", return_value=True
        ):
            layer = self._run_backend(
                "flashinfer_cutlass",
                top_k=1,
                apply_router_weight_on_input=True,
                check_magnitude=True,
            )
            self.assertIsNone(layer.dispatcher.quant_config["input_global_scale"])
            layer = self._run_backend("flashinfer_cutlass")
            self.assertIsNotNone(layer.dispatcher.quant_config["input_global_scale"])

    def test_marlin_router_weight_on_input(self):
        """Marlin applies a router-on-input layer's weight (Llama 4) in its
        first GEMM, also when the router returns BF16 weights."""
        self._run_backend(
            "marlin",
            top_k=1,
            apply_router_weight_on_input=True,
            check_magnitude=True,
        )

    def test_auto_w4a16(self):
        """W4A16 layers resolve under auto like W4A4 ones: TRT-LLM on SM100,
        FlashInfer CUTLASS on SM110/SM120, both quantizing their activations
        to FP4 with the default activation scale."""
        layer = self._run_backend("auto", is_w4a16=True, check_magnitude=True)
        expected = (
            MoeRunnerBackend.FLASHINFER_TRTLLM
            if get_device_sm() // 10 == 10
            else MoeRunnerBackend.FLASHINFER_CUTLASS
        )
        self.assertIs(layer.quant_method.get_moe_runner_backend(layer), expected)

    def test_flashinfer_trtllm(self):
        self._run_backend("flashinfer_trtllm")

    def test_flashinfer_trtllm_intermediate_alignment(self):
        """Gated NVFP4 keeps 64-aligned expert widths without padding to 128."""
        for intermediate_size in (160, 192, 256):
            with self.subTest(intermediate_size=intermediate_size):
                self._run_backend("flashinfer_trtllm", intermediate_size)

    def test_flashinfer_cutedsl(self):
        self._run_backend("flashinfer_cutedsl")

    def test_flashinfer_cutedsl_swiglu_limit(self):
        """The limit sits inside the GEMM1 outputs' spread (std ~0.3), so the clamp binds."""
        self._run_backend("flashinfer_cutedsl", swiglu_limit=0.1)

    @staticmethod
    def _capture_nvfp4_quant_info(backend: MoeRunnerBackend):
        """Run CompressedTensorsW4A4Nvfp4MoE.apply_weights with a captured runner.

        Returns the layer's top-k fusion flag and the quant payload the runner
        would receive, i.e. exactly what the real forward path sees.
        """
        from sglang.srt.layers.moe.fused_moe_triton.layer import (
            _fuses_routed_scaling_factor_in_topk,
        )
        from sglang.srt.layers.quantization.compressed_tensors.schemes import (
            compressed_tensors_w4a4_nvfp4_moe as nvfp4_mod,
        )

        scheme = object.__new__(nvfp4_mod.CompressedTensorsW4A4Nvfp4MoE)
        scheme.use_flashinfer_trtllm = backend.is_flashinfer_trtllm()
        scheme.moe_runner_config = SimpleNamespace(
            apply_router_weight_on_input=False,
            activation="silu",
            gemm1_clamp_limit=None,
            swiglu_limit=None,
        )
        fused_in_topk = _fuses_routed_scaling_factor_in_topk(scheme, backend)

        layer = torch.nn.Module()
        layer.should_fuse_routed_scaling_factor_in_topk = fused_in_topk
        layer.routing_method_type = 0
        layer.num_experts = E
        layer.num_local_experts = E
        layer.moe_ep_rank = 0
        layer.intermediate_size_per_partition = I
        layer.w13_weight_packed = torch.nn.Parameter(
            torch.zeros((E, 2, 2), dtype=torch.uint8), requires_grad=False
        )
        layer.w2_weight_packed = torch.nn.Parameter(
            torch.zeros((E, 2, 2), dtype=torch.uint8), requires_grad=False
        )
        layer.w13_weight_scale = torch.nn.Parameter(
            torch.zeros((E, 2, 2), dtype=torch.uint8), requires_grad=False
        )
        layer.w2_weight_scale = torch.nn.Parameter(
            torch.zeros((E, 2, 2), dtype=torch.uint8), requires_grad=False
        )
        layer.w13_weight_global_scale = torch.nn.Parameter(
            torch.ones((E, 2), dtype=torch.float32), requires_grad=False
        )
        layer.w2_weight_global_scale = torch.nn.Parameter(
            torch.ones((E,), dtype=torch.float32), requires_grad=False
        )
        layer.w13_input_global_scale = torch.nn.Parameter(
            torch.ones((E, 2), dtype=torch.float32), requires_grad=False
        )
        layer.w2_input_global_scale = torch.nn.Parameter(
            torch.ones((E,), dtype=torch.float32), requires_grad=False
        )

        with (
            mock.patch.object(nvfp4_mod, "swizzle_blockscale", side_effect=lambda x: x),
            mock.patch.object(
                nvfp4_mod,
                "prepare_static_weights_for_trtllm_fp4_moe",
                side_effect=lambda w13, w2, s13, s2, *_: (
                    w13.data,
                    s13.data,
                    w2.data,
                    s2.data,
                ),
            ),
        ):
            scheme.process_weights_after_loading(layer)

        z = torch.empty(0, dtype=torch.bfloat16)
        captured = {}
        scheme.runner = SimpleNamespace(
            run=lambda dispatch_output, quant_info: captured.setdefault("q", quant_info)
        )
        scheme.apply_weights(layer, SimpleNamespace(hidden_states=z))
        return fused_in_topk, captured["q"]

    def test_compressed_tensors_nvfp4_routed_scaling_factor_exactly_once(self):
        """routed_scaling_factor must be applied once, in the top-k or the runner.

        flashinfer_cutlass does not fuse it into the top-k, so it must receive
        apply_routed_scaling_factor=True and honor it in _run_flashinfer_cutlass
        for quant_type='fp4'; flashinfer_trtllm fuses it into the top-k and owns
        no runner-side post-scale.
        """
        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        from sglang.srt.layers.moe.topk import TopKConfig, select_experts
        from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
            CompressedTensorsConfig,
        )
        from sglang.srt.layers.quantization.compressed_tensors.schemes import (
            CompressedTensorsW4A4Nvfp4MoE,
        )

        for backend, expect_fused_in_topk in (
            (MoeRunnerBackend.FLASHINFER_CUTLASS, False),
            (MoeRunnerBackend.FLASHINFER_TRTLLM, True),
            (MoeRunnerBackend.CUTLASS, False),
            (MoeRunnerBackend.TRITON, False),
        ):
            with self.subTest(backend=backend.value):
                fused_in_topk, quant_info = self._capture_nvfp4_quant_info(backend)
                self.assertIs(fused_in_topk, expect_fused_in_topk)
                if backend.is_flashinfer_trtllm():
                    # No post-scale hook on the TRT-LLM payload: no double-scale.
                    self.assertFalse(hasattr(quant_info, "apply_routed_scaling_factor"))
                    runner_scales = False
                else:
                    self.assertTrue(quant_info.apply_routed_scaling_factor)
                    runner_scales = quant_info.apply_routed_scaling_factor
                self.assertEqual(int(fused_in_topk) + int(runner_scales), 1)

        # End-to-end B200 forward through CompressedTensorsW4A4Nvfp4MoE ->
        # _run_flashinfer_cutlass(quant_type="fp4"): comparing factors 1.0 and
        # 2.5 on the same layer and inputs catches a skipped runner post-scale.
        torch.manual_seed(7)
        nvfp4_weights = {
            "num_bits": 4,
            "type": "float",
            "symmetric": True,
            "strategy": "tensor_group",
            "group_size": 16,
            "dynamic": False,
        }
        quant_config = CompressedTensorsConfig.from_config(
            {
                "quant_method": "compressed-tensors",
                "format": "nvfp4-pack-quantized",
                "config_groups": {
                    "group_0": {
                        "targets": ["Linear"],
                        "weights": nvfp4_weights,
                        "input_activations": dict(nvfp4_weights, dynamic=True),
                    }
                },
                "ignore": [],
            }
        )
        with (
            get_context().override_server_args(model_path="dummy"),
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.FLASHINFER_CUTLASS,
                runner_backend_explicit=True,
            ),
            get_parallel().override(
                moe_ep_size=1,
                moe_ep_rank=0,
                moe_tp_size=1,
                moe_tp_rank=0,
                tp_size=1,
                tp_rank=0,
            ),
        ):
            layer = FusedMoE(
                num_experts=E,
                hidden_size=H,
                intermediate_size=I,
                layer_id=0,
                top_k=TOPK,
                params_dtype=torch.bfloat16,
                quant_config=quant_config,
                prefix="model.layers.0.block_sparse_moe.experts",
                inplace=False,
                routed_scaling_factor=1.0,
                gate_up_interleaved=False,
            ).cuda()
            self.assertIsInstance(layer.scheme, CompressedTensorsW4A4Nvfp4MoE)
            self.assertFalse(layer.should_fuse_routed_scaling_factor_in_topk)

            act_gs = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX
            for e in range(E):
                w1 = torch.randn(I, H, dtype=torch.bfloat16, device="cuda") / 10
                w3 = torch.randn(I, H, dtype=torch.bfloat16, device="cuda") / 10
                w2 = torch.randn(H, I, dtype=torch.bfloat16, device="cuda") / 10
                amax = torch.maximum(w1.abs().max(), w3.abs().max())
                gs13 = FLOAT8_E4M3_MAX * FLOAT4_E2M1_MAX / amax.to(torch.float32)
                w1_q, s1, _, _ = quantize_nvfp4_shard(w1, gs=gs13)
                w3_q, s3, _, _ = quantize_nvfp4_shard(w3, gs=gs13)
                w2_q, s2, gs2, _ = quantize_nvfp4_shard(w2)
                layer.w13_weight_packed.data[e, :I] = w3_q
                layer.w13_weight_packed.data[e, I:] = w1_q
                layer.w13_weight_scale.data[e, :I] = s3
                layer.w13_weight_scale.data[e, I:] = s1
                layer.w13_weight_global_scale.data[e] = gs13
                layer.w13_input_global_scale.data[e] = act_gs
                layer.w2_weight_packed.data[e] = w2_q
                layer.w2_weight_scale.data[e] = s2
                layer.w2_weight_global_scale.data[e] = gs2
                layer.w2_input_global_scale.data[e] = act_gs

            layer.quant_method.process_weights_after_loading(layer)
            self.assertTrue(layer._cutlass_apply_routed_scaling_factor)

            x = torch.randn(M, H, dtype=torch.bfloat16, device="cuda") / 10
            router_logits = torch.randn(M, E, dtype=torch.float32, device="cuda")
            topk_output = select_experts(
                hidden_states=x,
                router_logits=router_logits,
                topk_config=TopKConfig(top_k=TOPK, renormalize=True),
            )

            def _run(factor: float) -> torch.Tensor:
                layer.moe_runner_config.routed_scaling_factor = factor
                out = layer.forward(x.clone(), topk_output)
                if not isinstance(out, torch.Tensor):
                    out = out[0] if isinstance(out, tuple) else out.hidden_states
                return out

            out_1 = _run(1.0)
            out_25 = _run(2.5)
            self.assertGreater(out_1.float().norm().item(), 0.0)
            torch.testing.assert_close(
                out_25.float(), out_1.float() * 2.5, rtol=2e-2, atol=2e-2
            )
            norm_ratio = (out_25.float().norm() / out_1.float().norm()).item()
            self.assertLess(abs(norm_ratio - 2.5), 0.05)


class TestFlashInferCutlassRoutedScalingFactor(CustomTestCase):
    def test_unit_routed_scaling_factor_skips_mul(self):
        """routed_scaling_factor == 1.0 must skip the no-op output.mul_ launch."""
        from sglang.srt.layers.moe.moe_runner import flashinfer_cutlass as runner

        quant_info = SimpleNamespace(apply_routed_scaling_factor=True)
        spy_out = mock.MagicMock(spec=torch.Tensor)
        runner._maybe_apply_routed_scaling_factor(
            spy_out, quant_info, SimpleNamespace(routed_scaling_factor=1.0)
        )
        spy_out.mul_.assert_not_called()

        out = torch.ones((2, 4), dtype=torch.bfloat16, device="cpu")
        runner._maybe_apply_routed_scaling_factor(
            out, quant_info, SimpleNamespace(routed_scaling_factor=2.5)
        )
        torch.testing.assert_close(out, torch.full_like(out, 2.5))

    def test_flashinfer_a2a_skips_runner_post_scaling(self):
        """FlashInfer A2A paths leave routed_scaling_factor to model combine."""
        from sglang.srt.layers.moe.moe_runner import flashinfer_cutlass as runner
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
        from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
            FlashinferDispatchOutput,
        )
        from sglang.srt.layers.moe.token_dispatcher.standard import (
            StandardDispatchOutput,
        )
        from sglang.srt.layers.moe.topk import StandardTopKOutput

        layer = SimpleNamespace(
            moe_tp_size=1, moe_tp_rank=0, moe_ep_size=4, moe_ep_rank=0
        )
        config = MoeRunnerConfig(layer=layer, routed_scaling_factor=2.5)
        quant_info = runner.FlashInferCutlassMoeQuantInfo(
            quant_type="fp4",
            w13_weight=torch.empty((0,), dtype=torch.int64, device="cpu"),
            w2_weight=torch.empty((0,), dtype=torch.int64, device="cpu"),
            quant_scales=[torch.empty((0,), dtype=torch.int32, device="cpu")] * 6,
            apply_routed_scaling_factor=True,
        )
        hidden = torch.zeros((2, 128), dtype=torch.bfloat16, device="cpu")
        topk = StandardTopKOutput(
            torch.ones((2, 1), device="cpu"),
            torch.zeros((2, 1), dtype=torch.int32, device="cpu"),
            None,
        )

        def kernel(**kwargs):
            kwargs["output"].fill_(1.0)
            return (kwargs["output"],)

        with (
            get_context().override_server_args(model_path="dummy"),
            get_parallel().override(tp_group=None),
            mock.patch.object(
                runner, "_flashinfer_cutlass_fused_moe", return_value=(kernel, None)
            ),
            mock.patch.object(runner, "_activation_type", return_value=None),
        ):
            none_out = runner.fused_experts_none_to_flashinfer_cutlass(
                StandardDispatchOutput(hidden, None, topk), quant_info, config
            )
            torch.testing.assert_close(
                none_out.hidden_states, torch.full_like(hidden, 2.5)
            )

            workspace = torch.empty_like(hidden)
            a2a_decode_out = runner.fused_experts_flashinfer_to_flashinfer_cutlass(
                FlashinferDispatchOutput(hidden, None, topk, workspace),
                quant_info,
                config,
            )
            torch.testing.assert_close(
                a2a_decode_out.hidden_states, torch.ones_like(hidden)
            )

            a2a_prefill_out = runner.fused_experts_flashinfer_to_flashinfer_cutlass(
                StandardDispatchOutput(hidden, None, topk), quant_info, config
            )
            torch.testing.assert_close(
                a2a_prefill_out.hidden_states, torch.ones_like(hidden)
            )


if __name__ == "__main__":
    unittest.main()
