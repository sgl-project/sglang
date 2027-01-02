"""CPU unit tests for NVFP4 fused-MoE GEMM1 global-scale handling.

w13 fuses the gate (w1) and up (w3) projections, which can carry separate NVFP4
weight scales. These tests cover their checkpoint loading, the gate/up split
in _compute_gemm1_alphas, the TRT-LLM up-half output scalar in _compute_g1_scale_c,
the fold onto one scale for the runners that take one (_share_w13_scale),
and the post-load SwiGLU/SiTU parameters. GPU weight packing is stubbed.

The full TRT-LLM path only runs on Blackwell, and most checkpoints ship
near-equal gate/up scales, so this regression wouldn't surface in an accuracy
eval -- hence the direct contract tests with distinct scales. Kernel execution
and end-to-end model accuracy are not covered here.

Shapes and scale magnitudes follow real NVFP4 MoE checkpoints rather than toy
sizes, so a failure looks like one a real checkpoint would hit.

The TRT-LLM weight padding is pinned here too: Nemotron 3 (hidden 2688,
intermediate 1856, ReLU2 experts) needs a 128-aligned intermediate and a
256-aligned hidden (512 for per-token non-gated); padding must be zero-filled.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cpu_ci(est_time=10, stage="nightly", runner_config="cpu-intel-ut")

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

# Import modelopt_quant before flashinfer_trtllm. Importing flashinfer_trtllm
# first hits a pre-existing circular import through the compressed_tensors
# schemes package; the quantization-package-first order masks it. The isort
# guards keep that order.
# isort: off
from sglang.srt.layers.quantization import modelopt_quant
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptNvFp4FusedMoEMethod,
    _compute_gemm1_alphas,
)
from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
    _align_fp4_moe_weights,
    _compute_g1_scale_c,
)

# isort: on
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl import (
    ensure_cutedsl_wrapper,
    refresh_cutedsl_standard_scales_for_weight_update,
    resolve_cutedsl_standard_scales,
)
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.muse_spark.muse_spark_nvfp4_moe import (
    MuseSparkNvFp4FusedMoEMethod,
)
from sglang.srt.runtime_context import get_flags
from sglang.test.test_utils import CustomTestCase

# Representative NVFP4 MoE shapes (name, num_experts, hidden, intermediate,
# is_gated). Only num_experts and is_gated matter to the scale helpers; hidden
# and intermediate just feed the reconstruct GEMM.
REAL_MOE_CONFIGS = [
    ("deepseek-r1", 256, 7168, 2048, True),
    ("llama4-maverick", 128, 5120, 8192, True),
    ("qwen3-235b", 128, 4096, 1536, True),
    ("mixtral-8x7b", 8, 4096, 14336, True),
    ("relu2-nongated", 128, 4096, 4096, False),
]
GATED_CONFIGS = [c for c in REAL_MOE_CONFIGS if c[-1]]
NONGATED_CONFIG = next(c for c in REAL_MOE_CONFIGS if not c[-1])


def _global_scales(num_experts: int, num_cols: int, seed: int) -> torch.Tensor:
    """Small positive fp32 weight scales, distinct per expert and column.

    Real NVFP4 global scales are amax/(448*6)-style values, ~O(1e-2). Keeping
    them distinct makes a gate/up swap visible. A local generator avoids
    touching the global RNG.
    """
    g = torch.Generator().manual_seed(seed)
    scales = torch.rand((num_experts, num_cols), generator=g) * 0.19 + 0.01
    return scales if num_cols > 1 else scales.squeeze(1)


def _nvfp4_method(cls=ModelOptNvFp4FusedMoEMethod, **config):
    """The quant method built through its constructor with a stub quant config."""
    with (
        # A Blackwell platform on any host, as the CPU CI sees it.
        mock.patch.object(modelopt_quant, "is_cuda", return_value=False),
        mock.patch.object(
            modelopt_quant,
            "get_platform",
            return_value=SimpleNamespace(is_blackwell=True),
        ),
        # The backends here are passed explicitly.
        mock.patch.object(
            modelopt_quant, "is_moe_runner_backend_explicit", return_value=True
        ),
    ):
        return cls(
            SimpleNamespace(use_per_token_activation=False, is_w4a16=False, **config)
        )


def _nvfp4_loader_layer(*, is_gated=True, tp_rank=0, hidden_size=4096, num_experts=1):
    """Small CPU buffers with the real quant method and checkpoint loader.

    `hidden_size` is the model dim the layer reports; the buffers stay small.
    """
    config = MoeRunnerConfig(is_gated=is_gated)
    method = _nvfp4_method()
    method.moe_runner_config = config
    layer = FusedMoE.__new__(FusedMoE)
    torch.nn.Module.__init__(layer)
    layer.quant_method = method
    layer.quant_config = method.quant_config
    layer.moe_runner_config = config
    layer.scheme = None
    layer._has_fused_shared = False
    layer.use_flashinfer_trtllm_moe = method.enable_flashinfer_trtllm_moe
    layer.use_presharded_weights = False
    layer.moe_tp_size = 2
    layer.moe_tp_rank = tp_rank
    layer.hidden_size = hidden_size
    layer.num_experts = layer.num_local_experts = num_experts
    layer.moe_ep_size, layer.moe_ep_rank = 1, 0
    layer.dispatcher = SimpleNamespace(set_quant_config=lambda config: None)
    num_shards = 2 if is_gated else 1
    for name, data in {
        "w13_weight": torch.zeros(num_experts, num_shards * 64, 32, dtype=torch.uint8),
        "w13_weight_scale": torch.zeros(
            num_experts, num_shards * 64, 4, dtype=torch.float8_e4m3fn
        ),
        "w13_weight_scale_2": torch.zeros(num_experts, num_shards),
        "w13_input_scale": torch.full((num_experts, num_shards), 0.5),
        "w2_weight": torch.zeros(num_experts, 64, 32, dtype=torch.uint8),
        "w2_weight_scale": torch.zeros(num_experts, 64, 4, dtype=torch.float8_e4m3fn),
        "w2_weight_scale_2": torch.ones(num_experts),
        "w2_input_scale": torch.ones(num_experts),
    }.items():
        layer.register_parameter(name, torch.nn.Parameter(data, requires_grad=False))
    layer._w13_scales_folded = False  # as create_weights sets it
    return layer


class TestNvfp4MoeScaleLoading(CustomTestCase):
    def test_global_scales_keep_gate_up_order_across_weight_layouts(self):
        """Changing backend layout must not change which projection an alpha scales.

        Exercise the full shard dispatch, including TP slicing and a second load
        in reverse order, so a loader-wide w1/w3 swap cannot hide behind tied scales.
        """
        layouts = [
            (MoeRunnerBackend.FLASHINFER_TRTLLM, MoeA2ABackend.NONE, True),
            (MoeRunnerBackend.FLASHINFER_TRTLLM_ROUTED, MoeA2ABackend.NONE, True),
            (MoeRunnerBackend.FLASHINFER_TRTLLM, MoeA2ABackend.MEGAMOE, False),
            (MoeRunnerBackend.FLASHINFER_CUTLASS, MoeA2ABackend.NONE, True),
            (MoeRunnerBackend.FLASHINFER_CUTEDSL, MoeA2ABackend.NONE, True),
            (MoeRunnerBackend.FLASHINFER_CUTEDSL, MoeA2ABackend.DEEPEP, False),
        ]
        for backend, a2a, up_first in layouts:
            for tp_rank in (0, 1):
                with (
                    self.subTest(backend=backend, a2a=a2a, tp_rank=tp_rank),
                    get_flags().moe.override(runner_backend=backend, a2a_backend=a2a),
                ):
                    layer = _nvfp4_loader_layer(tp_rank=tp_rank)
                    gate = torch.arange(128, dtype=torch.uint8)[:, None].expand(128, 32)
                    up = gate + 128
                    for reload, shards in enumerate((("w1", "w3"), ("w3", "w1"))):
                        for shard in shards:
                            is_gate = shard == "w1"
                            values = {
                                "w13_weight": gate if is_gate else up,
                                "w13_weight_scale": torch.full(
                                    (128, 4),
                                    1.0 if is_gate else 2.0,
                                    dtype=torch.float8_e4m3fn,
                                ),
                                "w13_weight_scale_2": torch.tensor(
                                    (0.25 if is_gate else 1.0) * (reload + 1)
                                ),
                            }
                            for name, value in values.items():
                                layer._weight_loader_impl(
                                    getattr(layer, name), value, name, shard, 0
                                )
                        halves = (up, gate) if up_first else (gate, up)
                        expected = torch.cat(
                            [half[tp_rank * 64 : (tp_rank + 1) * 64] for half in halves]
                        )
                        torch.testing.assert_close(layer.w13_weight[0], expected)
                        expected_blocks = (
                            torch.tensor([2.0, 1.0] if up_first else [1.0, 2.0])
                            .repeat_interleave(64)[:, None]
                            .expand(128, 4)
                        )
                        torch.testing.assert_close(
                            layer.w13_weight_scale[0].float(), expected_blocks
                        )
                        gate_alpha, up_alpha = _compute_gemm1_alphas(
                            layer.w13_weight_scale_2, torch.tensor(0.5), True
                        )
                        torch.testing.assert_close(
                            gate_alpha, torch.tensor([0.125 * (reload + 1)])
                        )
                        torch.testing.assert_close(
                            up_alpha, torch.tensor([0.5 * (reload + 1)])
                        )

    def test_lora_loaders_keep_checkpoint_scales_without_swizzled_copies(self):
        from sglang.srt.lora.moe.quant_info import MoeLoraNvFp4QuantInfo

        for backend in (
            MoeRunnerBackend.FLASHINFER_CUTLASS,
            MoeRunnerBackend.LORA_CUTEDSL,
            MoeRunnerBackend.LORA_MARLIN,
        ):
            with (
                self.subTest(backend=backend),
                get_flags().moe.override(
                    runner_backend=backend, a2a_backend=MoeA2ABackend.NONE
                ),
                mock.patch.object(
                    modelopt_quant,
                    "get_platform",
                    return_value=SimpleNamespace(is_blackwell=True),
                ),
                mock.patch.object(modelopt_quant, "is_cuda", return_value=False),
                # Weight creation makes swizzled copies only for an offloader.
                mock.patch.object(
                    modelopt_quant, "get_offloader", return_value=object()
                ),
            ):
                layer = torch.nn.Module()
                layer.moe_runner_config = MoeRunnerConfig(is_gated=True)
                layer.num_experts = layer.num_local_experts = 2
                method = ModelOptNvFp4FusedMoEMethod(
                    modelopt_quant.ModelOptFp4Config(
                        is_checkpoint_nvfp4_serialized=True,
                        group_size=16,
                        use_per_token_activation=False,
                    )
                )
                method.create_weights(layer, 2, 128, 128, torch.bfloat16)
                for stage in ("w13", "w2"):
                    scale = getattr(layer, f"{stage}_weight_scale")
                    swizzled = getattr(layer, f"{stage}_blockscale_swizzled")
                    self.assertEqual(scale.dtype, torch.float8_e4m3fn)
                    if backend is MoeRunnerBackend.FLASHINFER_CUTLASS:
                        self.assertEqual(swizzled.shape, scale.shape)
                    else:
                        self.assertIsNone(swizzled)

                if backend is MoeRunnerBackend.LORA_CUTEDSL:
                    layer.quant_method = method
                    layer.hidden_size = 128
                    layer.w13_weight_scale_2.data.copy_(
                        torch.tensor([[0.5, 1.0], [2.0, 4.0]])
                    )
                    layer.w2_weight_scale_2.data.copy_(torch.tensor([1.0, 2.0]))
                    layer.w13_input_scale.data.copy_(
                        torch.tensor([[0.25, 0.5], [0.125, 0.25]])
                    )
                    layer.w2_input_scale.data.copy_(torch.tensor([0.25, 0.0]))
                    static = MoeLoraNvFp4QuantInfo.from_layer(layer)
                    method.quant_config.use_per_token_activation = True
                    per_token = MoeLoraNvFp4QuantInfo.from_layer(layer)
                    self.assertEqual(
                        (per_token.w13_input_scale, per_token.w2_input_scale),
                        (None, None),
                    )
                    torch.testing.assert_close(
                        static.alpha,
                        (
                            torch.tensor([[0.25, 0.5], [1.0, 2.0]]),
                            torch.tensor([[0.25], [0.5]]),
                        ),
                    )
                    torch.testing.assert_close(
                        per_token.alpha,
                        (
                            torch.tensor([[0.5, 1.0], [2.0, 4.0]]),
                            torch.tensor([[1.0], [2.0]]),
                        ),
                    )

                    method.quant_config.use_per_token_activation = False
                    for name, bad in (
                        ("w13_input_scale", float("inf")),
                        ("w2_input_scale", 0.0),
                    ):
                        scale = getattr(layer, name).data
                        saved = scale.clone()
                        scale.fill_(bad)
                        with (
                            self.subTest(scale=name),
                            self.assertRaisesRegex(ValueError, name),
                        ):
                            MoeLoraNvFp4QuantInfo.from_layer(layer)
                        scale.copy_(saved)

                    # Load-time NVFP4 (no checkpoint metadata) has no is_w4a16.
                    method.quant_config = modelopt_quant.ModelOptFp4Config.for_online_weight_quantization()
                    torch.testing.assert_close(
                        MoeLoraNvFp4QuantInfo.from_layer(layer).alpha, static.alpha
                    )

                    prefix = "model.layers.0.mlp.experts"
                    w4a16 = {"quant_algo": "W4A16_NVFP4"}
                    for config in (
                        modelopt_quant.ModelOptFp4Config.from_config(w4a16),
                        modelopt_quant.ModelOptMixedPrecisionConfig.from_config(
                            {
                                "quant_algo": "MIXED_PRECISION",
                                "quantized_layers": {prefix: w4a16},
                            }
                        ),
                    ):
                        with self.subTest(config=type(config).__name__):
                            layer.quant_method = config.get_quant_method(
                                FusedMoE.__new__(FusedMoE), prefix
                            )
                            with self.assertRaisesRegex(ValueError, "W4A16_NVFP4"):
                                MoeLoraNvFp4QuantInfo.from_layer(layer)

    def test_non_gated_trtllm_loads_one_projection(self):
        with get_flags().moe.override(
            runner_backend=MoeRunnerBackend.FLASHINFER_TRTLLM,
            a2a_backend=MoeA2ABackend.NONE,
        ):
            layer = _nvfp4_loader_layer(is_gated=False, tp_rank=1)
            weight = torch.arange(128, dtype=torch.uint8)[:, None].expand(128, 32)
            layer._weight_loader_impl(layer.w13_weight, weight, "w13_weight", "w1", 0)
            layer._weight_loader_impl(
                layer.w13_weight_scale_2,
                torch.tensor(0.25),
                "w13_weight_scale_2",
                "w1",
                0,
            )
            torch.testing.assert_close(layer.w13_weight[0], weight[64:])
            gate_alpha, up_alpha = _compute_gemm1_alphas(
                layer.w13_weight_scale_2, torch.tensor(0.5), False
            )
            torch.testing.assert_close(gate_alpha, torch.tensor([0.125]))
            torch.testing.assert_close(up_alpha, gate_alpha)

    def test_trtllm_post_load_activation_parameters(self):
        """Beta adds one in dequantized up units and the shared clamp limit is L in
        both halves' units without changing their weights; SiTU keeps its scale."""
        for activation in ("silu", "situ"):
            with (
                self.subTest(activation=activation),
                get_flags().moe.override(
                    runner_backend=MoeRunnerBackend.FLASHINFER_TRTLLM,
                    a2a_backend=MoeA2ABackend.NONE,
                ),
                mock.patch.object(modelopt_quant, "reorder_rows_for_gated_act_gemm"),
                mock.patch.object(modelopt_quant, "shuffle_matrix_sf_a"),
            ):
                layer = _nvfp4_loader_layer()
                layer.w13_weight_scale_2.data.copy_(torch.tensor([[0.25, 1.0]]))
                # TRT-LLM block-scale rows are [up, gate].
                layer.w13_weight_scale.data.copy_(
                    torch.tensor([2.0, 1.0]).repeat_interleave(64)[None, :, None]
                )
                config = layer.moe_runner_config
                config.activation = activation
                config.gemm1_alpha = 1.702 if activation == "silu" else 4.0
                config.gemm1_clamp_limit = None if activation == "silu" else 25.0
                config.swiglu_limit = 7.0
                # Only GPU packing is stubbed; scale conversion and registration run.
                with mock.patch.object(
                    layer.quant_method, "_align_fp4_moe_weights_for_flashinfer_trtllm"
                ):
                    layer.quant_method.process_weights_after_loading(layer)
                torch.testing.assert_close(
                    layer.gemm1_alpha, torch.tensor([config.gemm1_alpha])
                )
                up_blocks, gate_blocks = layer.w13_weight_scale[0].float().chunk(2)
                torch.testing.assert_close(
                    up_blocks * layer.g1_alphas_up, torch.full((64, 4), 2.0 * 0.5)
                )
                torch.testing.assert_close(
                    gate_blocks * layer.g1_alphas, torch.full((64, 4), 1.0 * 0.125)
                )
                if activation == "silu":
                    torch.testing.assert_close(
                        layer.gemm1_beta * layer.g1_alphas_up, torch.ones(1)
                    )
                    for alphas in (layer.g1_alphas, layer.g1_alphas_up):
                        torch.testing.assert_close(
                            layer.gemm1_clamp_limit * alphas, torch.tensor([7.0])
                        )
                else:
                    self.assertFalse(hasattr(layer, "gemm1_clamp_limit"))
                    torch.testing.assert_close(layer.gemm1_beta, torch.tensor([25.0]))


class TestGemm1Alphas(CustomTestCase):
    """w13 gate/up global-scale split feeding g1_alphas / g1_alphas_up."""

    def test_columns_are_decoupled(self):
        # Bump one column and the other alpha must not move. Catches a column
        # swap or coupling that a formula-mirroring check would wave through.
        w13_input_scale = torch.tensor(0.05)
        for i, (name, num_experts, _, _, _) in enumerate(GATED_CONFIGS):
            with self.subTest(config=name):
                base = _global_scales(num_experts, 2, seed=i)
                gate_col, up_col = base[:, 0], base[:, 1]
                bumped_up = torch.stack([gate_col, up_col * 10], dim=1)
                bumped_gate = torch.stack([gate_col * 10, up_col], dim=1)

                g1_alphas, g1_alphas_up = _compute_gemm1_alphas(
                    base, w13_input_scale, is_gated=True
                )
                g1_alphas_bu, g1_alphas_up_bu = _compute_gemm1_alphas(
                    bumped_up, w13_input_scale, is_gated=True
                )
                g1_alphas_bg, g1_alphas_up_bg = _compute_gemm1_alphas(
                    bumped_gate, w13_input_scale, is_gated=True
                )

                torch.testing.assert_close(g1_alphas, g1_alphas_bu)
                self.assertFalse(torch.allclose(g1_alphas_up, g1_alphas_up_bu))
                torch.testing.assert_close(g1_alphas_up, g1_alphas_up_bg)
                self.assertFalse(torch.allclose(g1_alphas, g1_alphas_bg))

    def test_per_expert_input_scale(self):
        # The non-TRT-LLM backends pass a per-expert w13_input_scale (rather than
        # the scalar the TRT-LLM path uses); it should scale each column
        # element-wise.
        num_experts = GATED_CONFIGS[0][1]
        w13_weight_scale_2 = _global_scales(num_experts, 2, seed=0)
        w13_input_scale = _global_scales(num_experts, 1, seed=5)  # per-expert [E]

        g1_alphas, g1_alphas_up = _compute_gemm1_alphas(
            w13_weight_scale_2, w13_input_scale, is_gated=True
        )

        torch.testing.assert_close(
            g1_alphas, w13_input_scale * w13_weight_scale_2[:, 0]
        )
        torch.testing.assert_close(
            g1_alphas_up, w13_input_scale * w13_weight_scale_2[:, 1]
        )

    def test_alphas_reconstruct_each_gemm1_half(self):
        # The alphas dequantize the GEMM1 accumulator back to full precision, one
        # per half. Fake a GEMM in the quantized domain (block scales omitted --
        # only the global-scale split is under test) and check each half
        # reconstructs with its own alpha; the gate alpha would mis-scale the up
        # half. Real expert counts, but k/n are capped (the reconstruction math
        # doesn't depend on them) and tokens kept small to fit CPU CI. atol
        # covers fp32 accumulation, not the split -- a wrong alpha is off by an
        # O(1) factor, far above it.
        m, k_cap, n_cap = 8, 128, 128
        a_scale = torch.tensor(0.05)
        for i, (name, num_experts, hidden, inter, _) in enumerate(GATED_CONFIGS):
            with self.subTest(config=name):
                k, n = min(hidden, k_cap), min(inter, n_cap)
                gen = torch.Generator().manual_seed(100 + i)
                a = torch.randn(num_experts, m, k, generator=gen)
                w_gate = torch.randn(num_experts, n, k, generator=gen)
                w_up = torch.randn(num_experts, n, k, generator=gen)

                w13_weight_scale_2 = _global_scales(num_experts, 2, seed=i)
                gate_wscale = w13_weight_scale_2[:, 0]
                up_wscale = w13_weight_scale_2[:, 1]

                a_q = a / a_scale
                acc_gate = torch.einsum(
                    "emk,enk->emn", a_q, w_gate / gate_wscale[:, None, None]
                )
                acc_up = torch.einsum(
                    "emk,enk->emn", a_q, w_up / up_wscale[:, None, None]
                )

                g1_alphas, g1_alphas_up = _compute_gemm1_alphas(
                    w13_weight_scale_2, a_scale, is_gated=True
                )

                ref_gate = torch.einsum("emk,enk->emn", a, w_gate)
                ref_up = torch.einsum("emk,enk->emn", a, w_up)
                torch.testing.assert_close(
                    acc_gate * g1_alphas[:, None, None], ref_gate, rtol=1e-3, atol=1e-3
                )
                torch.testing.assert_close(
                    acc_up * g1_alphas_up[:, None, None], ref_up, rtol=1e-3, atol=1e-3
                )

    def test_shared_scale_forms_are_equivalent(self):
        # A shared w1/w3 scale can arrive 1-D, [E, 1], or [E, 2] with equal
        # columns. All three should give gate == up, and the single-column form
        # must not reach for the missing column 1.
        w13_input_scale = torch.tensor(0.05)
        for i, (name, num_experts, _, _, _) in enumerate(GATED_CONFIGS):
            shared = _global_scales(num_experts, 1, seed=i)
            expected = w13_input_scale * shared
            forms = {
                "1d": shared,
                "single_column": shared.unsqueeze(1),
                "equal_columns": torch.stack([shared, shared], dim=1),
            }
            for form_name, w13_weight_scale_2 in forms.items():
                with self.subTest(config=name, form=form_name):
                    g1_alphas, g1_alphas_up = _compute_gemm1_alphas(
                        w13_weight_scale_2, w13_input_scale, is_gated=True
                    )
                    torch.testing.assert_close(g1_alphas, expected)
                    torch.testing.assert_close(g1_alphas_up, expected)


class TestShareW13Scale(CustomTestCase):
    """FlashInfer CUTLASS and CuTe DSL, which take one GEMM1 scale for w1 and
    w3, and TRT-LLM under a GEMM1 clamp fold the two halves onto the larger
    scale; each half must still dequantize as loaded."""

    # Per expert: w1 > w3, w3 > w1, equal, both zero.
    W1_SCALE = (0.03, 0.01, 0.02, 0.0)
    W3_SCALE = (0.01, 0.03, 0.02, 0.0)

    def _load(self, layer, interleaved: bool, load_globals: bool = True):
        """Distinct per-expert block and global scales through the real loader
        (only the block scales when ``load_globals`` is False, as a refit that
        leaves the unchanged globals out); returns each expert's per-block
        dequant scales (w1, w3) as loaded."""
        torch.manual_seed(0)
        experts = len(self.W1_SCALE)
        expected = []
        for e in range(experts):
            # 128 rows per shard; the loader keeps TP rank 0's 64.
            w1_blocks, w3_blocks = (
                (torch.rand(128, 4) * 400 + 1).to(torch.float8_e4m3fn) for _ in range(2)
            )
            if interleaved:
                # Inkling loads its fused w13 as is, rows alternating w1, w3.
                fused = torch.stack([w1_blocks[:64], w3_blocks[:64]], dim=1)
                layer.w13_weight_scale.data[e] = fused.flatten(0, 1)
            for shard, blocks, scale in (
                ("w1", w1_blocks, self.W1_SCALE[e]),
                ("w3", w3_blocks, self.W3_SCALE[e]),
            ):
                if not interleaved:
                    layer._weight_loader_impl(
                        layer.w13_weight_scale, blocks, "w13_weight_scale", shard, e
                    )
                if load_globals:
                    layer._weight_loader_impl(
                        layer.w13_weight_scale_2,
                        torch.tensor(scale),
                        "w13_weight_scale_2",
                        shard,
                        e,
                    )
            expected.append(
                (
                    w1_blocks[:64].float() * self.W1_SCALE[e],
                    w3_blocks[:64].float() * self.W3_SCALE[e],
                )
            )
        return expected

    def _check_halves(self, layer, expected, up_first: bool, folds: bool):
        # Every expert's input scale is 0.5.
        gate_scale = layer.g1_alphas / 0.5
        up_scale = layer.g1_alphas_up / 0.5
        if folds:
            torch.testing.assert_close(gate_scale, up_scale, rtol=0, atol=0)
        for e, (w1, w3) in enumerate(expected):
            halves = layer.w13_weight_scale[e].float().chunk(2)
            w3_blocks, w1_blocks = halves if up_first else halves[::-1]
            with self.subTest(expert=e):
                # One more E4M3 rounding (3 mantissa bits) at most.
                torch.testing.assert_close(
                    w1_blocks * gate_scale[e], w1, rtol=2**-4, atol=0
                )
                torch.testing.assert_close(
                    w3_blocks * up_scale[e], w3, rtol=2**-4, atol=0
                )
        # The checkpoint's w1 and w3 columns stay as loaded.
        torch.testing.assert_close(
            layer.w13_weight_scale_2,
            torch.tensor([self.W1_SCALE, self.W3_SCALE]).T,
            rtol=0,
            atol=0,
        )

    def test_each_half_dequantizes_as_loaded(self):
        class _Stop(Exception):
            pass

        runners, a2as = MoeRunnerBackend, MoeA2ABackend
        cases = (
            # runner, a2a, w13 interleaved, w3 rows first, folds
            (runners.FLASHINFER_CUTLASS, a2as.NONE, False, True, True),
            (runners.FLASHINFER_CUTLASS, a2as.NONE, True, False, True),
            (runners.FLASHINFER_CUTEDSL, a2as.NONE, False, True, True),
            (runners.FLASHINFER_CUTEDSL, a2as.DEEPEP, False, False, True),
            # TRT-LLM folds only for its clamp, and splits the halves otherwise.
            (runners.FLASHINFER_TRTLLM, a2as.NONE, False, True, True),
            (runners.FLASHINFER_TRTLLM, a2as.NONE, False, True, False),
        )
        for runner, a2a, interleaved, up_first, folds in cases:
            with (
                self.subTest(
                    runner=runner.value, a2a=a2a.value, interleaved=interleaved
                ),
                get_flags().moe.override(runner_backend=runner, a2a_backend=a2a),
            ):
                layer = _nvfp4_loader_layer(num_experts=len(self.W1_SCALE))
                layer.inference_moe_w13_interleaved = interleaved
                if runner.is_flashinfer_trtllm() and folds:
                    layer.moe_runner_config.swiglu_limit = 7.0
                expected = self._load(layer, interleaved)
                # Stop after the scale handling, before layout and packing.
                layer.dispatcher = SimpleNamespace(
                    set_quant_config=mock.Mock(side_effect=_Stop)
                )
                with self.assertRaises(_Stop):
                    layer.quant_method.process_weights_after_loading(layer)
                self._check_halves(layer, expected, up_first, folds)

    def test_shared_scale_forms_skip_the_fold(self):
        """A 1-D or single-column w13 global scale is already shared, so
        CUTLASS and CuTe DSL take it as is: no fold, block scales unchanged,
        and no read of a missing column 1."""

        class _Stop(Exception):
            pass

        runners = MoeRunnerBackend
        shared = torch.tensor(self.W1_SCALE)
        for runner in (runners.FLASHINFER_CUTLASS, runners.FLASHINFER_CUTEDSL):
            for form_name, form in (
                ("1d", shared),
                ("single_column", shared.unsqueeze(1)),
            ):
                with (
                    self.subTest(runner=runner.value, form=form_name),
                    get_flags().moe.override(
                        runner_backend=runner, a2a_backend=MoeA2ABackend.NONE
                    ),
                ):
                    layer = _nvfp4_loader_layer(num_experts=len(self.W1_SCALE))
                    layer.inference_moe_w13_interleaved = False
                    layer.dispatcher = SimpleNamespace(
                        set_quant_config=mock.Mock(side_effect=_Stop)
                    )
                    self._load(layer, interleaved=False, load_globals=False)
                    layer.w13_weight_scale_2 = torch.nn.Parameter(
                        form.clone(), requires_grad=False
                    )
                    blocks = layer.w13_weight_scale.data.clone()
                    with self.assertRaises(_Stop):
                        layer.quant_method.process_weights_after_loading(layer)
                    self.assertFalse(layer._w13_scales_folded)
                    torch.testing.assert_close(
                        layer.w13_weight_scale.data.float(),
                        blocks.float(),
                        rtol=0,
                        atol=0,
                    )
                    torch.testing.assert_close(
                        layer.g1_alphas, shared * 0.5, rtol=0, atol=0
                    )

    def test_refit_without_global_scales_keeps_each_half(self):
        """A tensor refit re-runs weight prep after loading fresh block scales;
        the global scales it leaves out are still the checkpoint's own, so each
        half dequantizes as loaded again, and the CuTe DSL wrapper's GEMM1 alpha
        matches g1_alphas (the fold's larger scale)."""

        class _Stop(Exception):
            pass

        runners = MoeRunnerBackend
        for runner, up_first in (
            (runners.FLASHINFER_CUTLASS, True),
            (runners.FLASHINFER_CUTEDSL, True),
        ):
            with (
                self.subTest(runner=runner.value),
                get_flags().moe.override(
                    runner_backend=runner, a2a_backend=MoeA2ABackend.NONE
                ),
            ):
                layer = _nvfp4_loader_layer(num_experts=len(self.W1_SCALE))
                layer.inference_moe_w13_interleaved = False
                layer.dispatcher = SimpleNamespace(
                    set_quant_config=mock.Mock(side_effect=_Stop)
                )
                self._load(layer, interleaved=False)
                with self.assertRaises(_Stop):
                    layer.quant_method.process_weights_after_loading(layer)
                layer.quant_method.restore_weights_before_loading(layer)
                expected = self._load(layer, interleaved=False, load_globals=False)
                with self.assertRaises(_Stop):
                    layer.quant_method.process_weights_after_loading(layer)
                self._check_halves(layer, expected, up_first, folds=True)
                if runner.is_flashinfer_cutedsl():
                    w1_alpha = resolve_cutedsl_standard_scales(layer)[0]
                    torch.testing.assert_close(
                        w1_alpha, layer.g1_alphas, rtol=0, atol=0
                    )

    def test_restore_warns_only_after_a_fold(self):
        """The fold has no inverse, so a refit that skips w13's block scales
        folds them again; restore must warn on a folded layer and stay silent
        once a full refit loads equal w1 and w3 scales."""

        class _Stop(Exception):
            pass

        with get_flags().moe.override(
            runner_backend=MoeRunnerBackend.FLASHINFER_CUTLASS,
            a2a_backend=MoeA2ABackend.NONE,
        ):
            layer = _nvfp4_loader_layer(num_experts=len(self.W1_SCALE))
        layer.inference_moe_w13_interleaved = False
        layer.dispatcher = SimpleNamespace(
            set_quant_config=mock.Mock(side_effect=_Stop)
        )
        # Untied scales first, then a full refit of the same layer with tied ones.
        for w3_scales, folds in ((self.W3_SCALE, True), (self.W1_SCALE, False)):
            with (
                self.subTest(folds=folds),
                get_flags().moe.override(
                    runner_backend=MoeRunnerBackend.FLASHINFER_CUTLASS,
                    a2a_backend=MoeA2ABackend.NONE,
                ),
                mock.patch.object(self, "W3_SCALE", w3_scales),
                mock.patch.object(modelopt_quant.logger, "warning_once") as warn,
            ):
                self._load(layer, interleaved=False)
                with self.assertRaises(_Stop):
                    layer.quant_method.process_weights_after_loading(layer)
                self.assertIs(layer._w13_scales_folded, folds)
                layer.quant_method.restore_weights_before_loading(layer)
                self.assertEqual(warn.call_count, int(folds))

    def test_muse_layer_restores_without_a_fold(self):
        """Muse Spark allocates its own expert tensors without the base
        create_weights; the inherited restore must stay silent on a layer with
        no fold state."""
        method = _nvfp4_method(MuseSparkNvFp4FusedMoEMethod, group_size=16)
        layer = torch.nn.Module()
        method.create_weights(layer, 2, 128, 64, torch.bfloat16)
        with mock.patch.object(modelopt_quant.logger, "warning_once") as warn:
            method.restore_weights_before_loading(layer)
        warn.assert_not_called()

    def test_trtllm_weight_prep_needs_no_method_runner_config(self):
        """Muse Spark's FP4 experts (rocm_muse_spark/fp4_moe.py) run this weight
        prep on TRT-LLM without calling create_moe_runner; with no clamp there
        is no fold, so nothing reads the method's runner config."""

        class _Stop(Exception):
            pass

        with get_flags().moe.override(
            runner_backend=MoeRunnerBackend.FLASHINFER_TRTLLM
        ):
            layer = _nvfp4_loader_layer(num_experts=len(self.W1_SCALE))
            self._load(layer, interleaved=False)
            del layer.quant_method.moe_runner_config
            layer.dispatcher = SimpleNamespace(
                set_quant_config=mock.Mock(side_effect=_Stop)
            )
            with self.assertRaises(_Stop):
                layer.quant_method.process_weights_after_loading(layer)

    def test_marlin_weight_prep_needs_no_method_runner_config(self):
        """Muse Spark runs this weight prep on Marlin without ever calling
        create_moe_runner, so the method has no runner config of its own."""
        with (
            get_flags().moe.override(runner_backend=MoeRunnerBackend.MARLIN),
            mock.patch.object(
                modelopt_quant, "prepare_moe_nvfp4_layer_for_marlin"
            ) as prepare,
        ):
            layer = _nvfp4_loader_layer()
            del layer.quant_method.moe_runner_config
            layer.quant_method.process_weights_after_loading(layer)
        prepare.assert_called_once_with(layer)


class TestG1ScaleC(CustomTestCase):
    """TRT-LLM up-half output scalar derived from g1_alphas_up."""

    def test_gated_tracks_up_and_ignores_gate(self):
        # g1_scale_c scales the up half, so it tracks g1_alphas_up and ignores the
        # gate alpha (the old bug used the gate alpha here). The real path passes a
        # scalar w2_input_scale_quant = 1 / w2_input_scale.max(), which broadcasts
        # to one value per expert.
        w2_input_scale_quant = torch.tensor(20.0)  # ~ 1 / 0.05, scalar
        for i, (name, num_experts, _, _, _) in enumerate(GATED_CONFIGS):
            with self.subTest(config=name):
                gate = _global_scales(num_experts, 1, seed=i)
                up = _global_scales(num_experts, 1, seed=100 + i)

                g1_scale_c = _compute_g1_scale_c(
                    w2_input_scale_quant, gate, up, is_gated=True
                )
                self.assertEqual(g1_scale_c.shape, (num_experts,))
                torch.testing.assert_close(g1_scale_c, w2_input_scale_quant * up)

                # Moving only the gate alpha must not move the result.
                g1_scale_c_other_gate = _compute_g1_scale_c(
                    w2_input_scale_quant, gate * 5, up, is_gated=True
                )
                torch.testing.assert_close(g1_scale_c, g1_scale_c_other_gate)

    def test_gated_accepts_per_expert_a2_scale(self):
        # A per-expert (not scalar) w2_input_scale_quant should still broadcast.
        num_experts = GATED_CONFIGS[0][1]
        w2_input_scale_quant = _global_scales(num_experts, 1, seed=7)
        gate = _global_scales(num_experts, 1, seed=8)
        up = _global_scales(num_experts, 1, seed=9)

        g1_scale_c = _compute_g1_scale_c(w2_input_scale_quant, gate, up, is_gated=True)

        self.assertEqual(g1_scale_c.shape, (num_experts,))
        torch.testing.assert_close(g1_scale_c, w2_input_scale_quant * up)

    def test_gated_reduces_to_single_scale_when_up_equals_gate(self):
        # Shared-scale checkpoints pass g1_alphas as g1_alphas_up, recovering the
        # old single-scale value.
        num_experts = GATED_CONFIGS[0][1]
        w2_input_scale_quant = torch.tensor(20.0)
        g1_alphas = _global_scales(num_experts, 1, seed=3)

        g1_scale_c = _compute_g1_scale_c(
            w2_input_scale_quant, g1_alphas, g1_alphas, is_gated=True
        )

        torch.testing.assert_close(g1_scale_c, w2_input_scale_quant * g1_alphas)


def _generate_fp4_moe_weights(
    num_experts: int, hidden: int, inter: int, is_gated: bool, seed: int = 0
):
    """Packed FP4 weights + E4M3 block scales in checkpoint layout, no zeros."""
    gate_up = (2 if is_gated else 1) * inter
    gen = torch.Generator().manual_seed(seed)

    def u8(*shape):
        return torch.randint(1, 255, shape, dtype=torch.uint8, generator=gen)

    w13 = u8(num_experts, gate_up, hidden // 2)
    w13_scale = u8(num_experts, gate_up, hidden // 16).view(torch.float8_e4m3fn)
    w2 = u8(num_experts, hidden, inter // 2)
    w2_scale = u8(num_experts, hidden, inter // 16).view(torch.float8_e4m3fn)
    return w13, w13_scale, w2, w2_scale


def _byte_sum(t: torch.Tensor) -> int:
    return t.view(torch.uint8).to(torch.int64).sum().item()


def _assert_w13_halves_padded(
    test_case: unittest.TestCase,
    padded: torch.Tensor,
    original: torch.Tensor,
    inter: int,
    padded_inter: int,
    orig_k: int,
) -> None:
    """Assert gated W13 (or its row-aligned scale) keeps both halves intact."""
    # Compare raw uint8 bytes so FP8 NaN bit patterns (0x7f) check bit-exact.
    padded_u8 = padded.view(torch.uint8)
    original_u8 = original.view(torch.uint8)
    torch.testing.assert_close(
        padded_u8[:, :inter, :orig_k], original_u8[:, :inter, :], rtol=0, atol=0
    )
    torch.testing.assert_close(
        padded_u8[:, padded_inter : padded_inter + inter, :orig_k],
        original_u8[:, inter:, :],
        rtol=0,
        atol=0,
    )
    test_case.assertEqual(
        torch.count_nonzero(padded_u8[:, inter:padded_inter, :]).item(),
        0,
    )
    test_case.assertEqual(
        torch.count_nonzero(padded_u8[:, padded_inter + inter :, :]).item(),
        0,
    )
    if padded.shape[2] > orig_k:
        test_case.assertEqual(
            torch.count_nonzero(padded_u8[:, :, orig_k:]).item(),
            0,
        )
    test_case.assertEqual(_byte_sum(padded), _byte_sum(original))


class TestAlignFp4MoeWeights(CustomTestCase):
    def test_nemotron_pads_intermediate_and_hidden_with_zero_fill(self):
        num_experts, hidden, inter = 4, 2688, 1856
        padded_hidden, padded_inter = 3072, 1920
        w13, w13_scale, w2, w2_scale = _generate_fp4_moe_weights(
            num_experts, hidden, inter, is_gated=False
        )

        p_w13, p_w13_scale, p_w2, p_w2_scale, out_inter, out_hidden = (
            _align_fp4_moe_weights(
                w13,
                w13_scale,
                w2,
                w2_scale,
                is_gated=False,
                intermediate_alignment=128,
                hidden_alignment=512,
            )
        )

        self.assertEqual((out_inter, out_hidden), (padded_inter, padded_hidden))
        # GEMM1: rows are intermediate, K is hidden (2 values/byte, 16/scale).
        self.assertEqual(p_w13.shape, (num_experts, padded_inter, padded_hidden // 2))
        self.assertEqual(
            p_w13_scale.shape, (num_experts, padded_inter, padded_hidden // 16)
        )
        # GEMM2: rows are hidden, K is intermediate.
        self.assertEqual(p_w2.shape, (num_experts, padded_hidden, padded_inter // 2))
        self.assertEqual(
            p_w2_scale.shape, (num_experts, padded_hidden, padded_inter // 16)
        )
        torch.testing.assert_close(p_w13[:, :inter, : hidden // 2], w13)
        torch.testing.assert_close(p_w2[:, :hidden, : inter // 2], w2)
        # Equal byte sums with the originals embedded means the padding is zero.
        for padded, original in [
            (p_w13, w13),
            (p_w13_scale, w13_scale),
            (p_w2, w2),
            (p_w2_scale, w2_scale),
        ]:
            self.assertEqual(padded.dtype, original.dtype)
            self.assertEqual(_byte_sum(padded), _byte_sum(original))

    def test_gated_pads_only_intermediate_by_default(self):
        num_experts, hidden, inter = 2, 2688, 1000
        w13, w13_scale, w2, w2_scale = _generate_fp4_moe_weights(
            num_experts, hidden, inter, is_gated=True
        )

        p_w13, p_w13_scale, p_w2, p_w2_scale, out_inter, out_hidden = (
            _align_fp4_moe_weights(
                w13, w13_scale, w2, w2_scale, is_gated=True, intermediate_alignment=16
            )
        )

        self.assertEqual((out_inter, out_hidden), (1008, hidden))
        self.assertEqual(p_w13.shape, (num_experts, 2 * 1008, hidden // 2))
        self.assertEqual(p_w13_scale.shape, (num_experts, 2 * 1008, hidden // 16))
        self.assertEqual(p_w2.shape, (num_experts, hidden, 1008 // 2))
        self.assertEqual(p_w2_scale.shape, (num_experts, hidden, 1008 // 16))
        _assert_w13_halves_padded(self, p_w13, w13, inter, 1008, hidden // 2)
        _assert_w13_halves_padded(
            self, p_w13_scale, w13_scale, inter, 1008, hidden // 16
        )
        torch.testing.assert_close(p_w2[:, :, : inter // 2], w2, rtol=0, atol=0)
        self.assertEqual(_byte_sum(p_w2), _byte_sum(w2))
        self.assertEqual(_byte_sum(p_w2_scale), _byte_sum(w2_scale))

    def test_gated_pads_intermediate_and_hidden_preserving_halves(self):
        # Covers combined intermediate+hidden padding and hidden-only padding
        # (padded_intermediate == intermediate) with 16-aligned NVFP4 blocks.
        for hidden, inter, inter_align, hidden_align, exp_h, exp_i in (
            (256, 112, 128, 512, 512, 128),
            (2688, 240, 128, 256, 2816, 256),
            (2688, 256, 16, 256, 2816, 256),
        ):
            with self.subTest(hidden=hidden, inter=inter, inter_align=inter_align):
                w13, w13_scale, w2, w2_scale = _generate_fp4_moe_weights(
                    2, hidden, inter, is_gated=True
                )
                p_w13, p_w13_scale, p_w2, p_w2_scale, out_inter, out_hidden = (
                    _align_fp4_moe_weights(
                        w13,
                        w13_scale,
                        w2,
                        w2_scale,
                        is_gated=True,
                        intermediate_alignment=inter_align,
                        hidden_alignment=hidden_align,
                    )
                )
                self.assertEqual((out_inter, out_hidden), (exp_i, exp_h))
                self.assertEqual(p_w13.shape, (2, 2 * exp_i, exp_h // 2))
                self.assertEqual(p_w13_scale.shape, (2, 2 * exp_i, exp_h // 16))
                self.assertEqual(p_w2.shape, (2, exp_h, exp_i // 2))
                self.assertEqual(p_w2_scale.shape, (2, exp_h, exp_i // 16))
                self.assertEqual(p_w13_scale.dtype, w13_scale.dtype)
                self.assertEqual(p_w2_scale.dtype, w2_scale.dtype)
                _assert_w13_halves_padded(self, p_w13, w13, inter, exp_i, hidden // 2)
                _assert_w13_halves_padded(
                    self, p_w13_scale, w13_scale, inter, exp_i, hidden // 16
                )
                torch.testing.assert_close(
                    p_w2[:, :hidden, : inter // 2], w2, rtol=0, atol=0
                )
                self.assertEqual(_byte_sum(p_w2), _byte_sum(w2))
                self.assertEqual(_byte_sum(p_w2_scale), _byte_sum(w2_scale))


class TestCuteDslPerTokenFc2Scale(CustomTestCase):
    """Per-token CuTe-DSL W4A4 must convert fc2_input_scale alongside a1 scale."""

    def test_per_token_w4a4_converts_fc2_input_scale_on_init_and_reload(self):
        import sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl as fic

        expected = torch.tensor([1.0 / (448.0 * 6.0)], dtype=torch.float32)
        w1_ws2 = torch.tensor([0.05], dtype=torch.float32)
        w2_ws2 = torch.tensor([0.04], dtype=torch.float32)
        layer = SimpleNamespace(
            _cutedsl_wrapper=None,
            quant_config=SimpleNamespace(use_per_token_activation=True),
            moe_runner_config=MoeRunnerConfig(
                is_gated=True, activation="silu", top_k=1, params_dtype=torch.bfloat16
            ),
            intermediate_size_per_partition=64,
            hidden_size=128,
            num_experts=1,
            num_local_experts=1,
            moe_ep_rank=0,
            top_k=1,
            dispatcher=SimpleNamespace(max_num_tokens=16, ep_size=1),
            w13_weight=torch.zeros((1, 128, 64), dtype=torch.uint8),
            w13_weight_scale_2=w1_ws2,
            w2_weight_scale_2=w2_ws2,
            w13_input_scale_quant=torch.ones(1),
            w2_input_scale_quant=torch.ones(1),
            g1_alphas=w1_ws2.clone(),
            g2_alphas=w2_ws2.clone(),
        )
        fake_fi = SimpleNamespace(
            ActivationType=SimpleNamespace(Swiglu="Swiglu"),
            CuteDslMoEWrapper=lambda **kw: SimpleNamespace(quant_mode=kw["quant_mode"]),
        )
        with (
            mock.patch.dict("sys.modules", {"flashinfer": fake_fi}),
            mock.patch.object(
                fic, "_make_per_token_global_scale", return_value=expected
            ),
            mock.patch.object(fic, "cuda_graph_fully_disabled", return_value=True),
            mock.patch.object(
                fic,
                "get_exec",
                return_value=SimpleNamespace(
                    deterministic=SimpleNamespace(enable_deterministic_inference=False)
                ),
            ),
        ):
            ensure_cutedsl_wrapper(layer)
            torch.testing.assert_close(layer._cutedsl_input_scale, expected)
            torch.testing.assert_close(layer._cutedsl_scales[1], expected)
            torch.testing.assert_close(layer._cutedsl_scales[2], w2_ws2)

            fc2_ptr = layer._cutedsl_scales[1].data_ptr()
            refresh_cutedsl_standard_scales_for_weight_update(layer)
            self.assertEqual(layer._cutedsl_scales[1].data_ptr(), fc2_ptr)
            torch.testing.assert_close(layer._cutedsl_scales[1], expected)


if __name__ == "__main__":
    unittest.main()
