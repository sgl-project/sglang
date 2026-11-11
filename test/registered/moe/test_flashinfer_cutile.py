# SPDX-License-Identifier: Apache-2.0
"""MiniMax SM12x backend selection, request boundaries and prepared weights."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.model_overrides.minimax_m3 import _minimax_m3_overrides
from sglang.srt.arg_groups.moe_hook import (
    _validate_flashinfer_cutile_config,
    handle_moe_kernel_config,
)
from sglang.srt.arg_groups.serving_hook import handle_missing_default_values
from sglang.srt.layers.moe.moe_runner import flashinfer_cutile as cutile
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.quantization.minimax_m3_nvfp4 import MiniMaxM3Nvfp4MoE
from sglang.srt.model_executor.model_runner_components.weight_exporter import (
    WeightExporter,
)
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_flags,
    get_parallel,
    get_schedule,
    override_platform,
    reset_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="extra-a", runner_config="1-gpu-small")

ARCH = ["MiniMaxM3SparseForConditionalGeneration"]
NVFP4 = SimpleNamespace(
    architectures=ARCH,
    quantization_config={"quant_method": "minimax_m3_nvfp4"},
    num_key_value_heads=4,
)
PACKED = SimpleNamespace(
    architectures=ARCH,
    quantization_config={
        "quant_method": "mxfp8",
        "moe_quant_algo": "NVFP4",
        "moe_quant_format": "nvfp4-pack-quantized",
        "group_size": 16,
    },
    num_key_value_heads=4,
)


def _model_args(**kwargs):
    args = ServerArgs(model_path="dummy", device="cuda", random_seed=17, **kwargs)
    handle_missing_default_values(args)
    return args


def _args(**settings):
    defaults = dict(
        moe_runner_backend="flashinfer_cutile",
        quantization="minimax_m3_nvfp4",
        ep_size=1,
        moe_a2a_backend="none",
    )
    return ServerArgs(model_path="dummy", **(defaults | settings))


class TestMiniMaxBackend(CustomTestCase):
    def test_explicit_backends_preserve_attention_and_kv(self):
        for sm in (120, 121):
            for backend in ("marlin", "flashinfer_cutile"):
                for checkpoint in (NVFP4, PACKED):
                    with (
                        self.subTest(sm=sm, backend=backend, checkpoint=checkpoint),
                        override_platform(
                            device_sm=sm, is_blackwell=True, is_hip=False
                        ),
                    ):
                        args = _model_args(
                            moe_runner_backend=backend,
                            attention_backend="flashinfer",
                            kv_cache_dtype="bf16",
                        )
                        self.assertEqual(
                            _minimax_m3_overrides(args, checkpoint),
                            dict(quantization="minimax_m3_nvfp4", page_size=128),
                        )

    def test_incompatible_model_modes(self):
        cases = (
            (dict(moe_a2a_backend="megamoe"), "moe-a2a-backend none"),
            (dict(moe_a2a_backend="deepep"), "moe-a2a-backend none"),
            (dict(page_size=64), "page-size 128"),
            (dict(speculative_algorithm="DSPARK"), "speculative decoding"),
            (dict(speculative_algorithm="DFLASH"), "speculative decoding"),
        )
        for backend in ("marlin", "flashinfer_cutile"):
            for settings, error in cases:
                with (
                    self.subTest(backend=backend, settings=settings),
                    override_platform(device_sm=120, is_blackwell=True, is_hip=False),
                    self.assertRaisesRegex(ValueError, error),
                ):
                    _minimax_m3_overrides(
                        _model_args(moe_runner_backend=backend, **settings), NVFP4
                    )
        for sm in (0, 90, 100, 110):
            with self.subTest(sm=sm), override_platform(device_sm=sm, is_hip=False):
                with self.assertRaisesRegex(ValueError, "SM120 or SM121"):
                    _minimax_m3_overrides(_args(), NVFP4)
                with self.assertRaisesRegex(ValueError, "SM120 or SM121"):
                    _validate_flashinfer_cutile_config(_args())

    def test_cutile_opt_in_keeps_existing_auto_defaults(self):
        with override_platform(device_sm=120, is_blackwell=True, is_hip=False):
            overrides = _minimax_m3_overrides(_model_args(), NVFP4)
        self.assertEqual(
            overrides,
            dict(
                quantization="minimax_m3_nvfp4",
                page_size=128,
                moe_a2a_backend="megamoe",
                moe_runner_backend="deep_gemm",
                fp8_gemm_runner_backend="flashinfer_cutlass",
                kv_cache_dtype="fp8_e4m3",
                attention_backend="trtllm_mha",
            ),
        )

    def test_reject_before_backend_rewrite(self):
        cases = (
            (dict(quantization="mxfp8"), "minimax_m3_nvfp4"),
            (dict(ep_size=2), "ep-size 1"),
            (dict(moe_a2a_backend="deepep"), "moe-a2a-backend none"),
            (dict(enable_lora=True), "LoRA"),
            (dict(dtype="float16"), "BF16"),
            (dict(speculative_algorithm="DSPARK"), "speculative decoding"),
            (dict(enable_paged_experts=True), "paged experts"),
            (dict(cpu_offload_gb=1), "cpu-offload-gb"),
            (dict(offload_group_size=2), "offload-group-size"),
            (dict(enable_memory_saver=True), "enable-weights-cpu-backup"),
            (
                dict(remote_instance_weight_loader_start_seed_via_transfer_engine=True),
                "start-seed-via-transfer-engine",
            ),
        )
        with override_platform(device_sm=120):
            for settings, error in cases:
                with (
                    self.subTest(settings=settings),
                    self.assertRaisesRegex(ValueError, error),
                ):
                    handle_moe_kernel_config(_args(**settings))

    def test_checkpoint_formats_and_cpu_backup(self):
        for sm in (120, 121):
            with self.subTest(sm=sm), override_platform(device_sm=sm):
                for fmt in (
                    "dummy",
                    "presharded",
                    "sharded_state",
                    "remote_instance",
                    "SHARDED_STATE",
                ):
                    with (
                        self.subTest(load_format=fmt),
                        self.assertRaisesRegex(
                            ValueError, f"load-format {fmt.lower()}"
                        ),
                    ):
                        handle_moe_kernel_config(_args(load_format=fmt))
                    for backend in ("auto", "marlin"):
                        _validate_flashinfer_cutile_config(
                            _args(
                                moe_runner_backend=backend,
                                load_format=fmt,
                                enable_memory_saver=True,
                            )
                        )
                for fmt in ("auto", "safetensors", "remote", "pt"):
                    for dtype in ("auto", "bfloat16"):
                        _validate_flashinfer_cutile_config(
                            _args(load_format=fmt, dtype=dtype)
                        )
                _validate_flashinfer_cutile_config(
                    _args(enable_memory_saver=True, enable_weights_cpu_backup=True)
                )

    def test_marlin_opt_in_preserves_existing_expert_selection(self):
        cases = (
            (120, MoeRunnerBackend.MARLIN, MoeA2ABackend.NONE, True),
            (121, MoeRunnerBackend.MARLIN, MoeA2ABackend.NONE, True),
            (120, MoeRunnerBackend.FLASHINFER_CUTILE, MoeA2ABackend.NONE, False),
            (121, MoeRunnerBackend.FLASHINFER_CUTILE, MoeA2ABackend.NONE, False),
            (90, MoeRunnerBackend.MARLIN, MoeA2ABackend.NONE, True),
            (100, MoeRunnerBackend.DEEP_GEMM, MoeA2ABackend.MEGAMOE, False),
            (100, MoeRunnerBackend.MARLIN, MoeA2ABackend.MEGAMOE, False),
            (120, MoeRunnerBackend.DEEP_GEMM, MoeA2ABackend.MEGAMOE, False),
        )
        for device_sm, backend, a2a, use_marlin in cases:
            with (
                self.subTest(sm=device_sm, backend=backend),
                override_platform(device_sm=device_sm, is_blackwell=device_sm >= 100),
                get_flags().moe.override(runner_backend=backend, a2a_backend=a2a),
            ):
                scheme = MiniMaxM3Nvfp4MoE()
                self.assertEqual(scheme.use_marlin, use_marlin)
                self.assertEqual(
                    scheme.use_flashinfer_cutile,
                    backend == MoeRunnerBackend.FLASHINFER_CUTILE,
                )

    def test_experimental_marlin_does_not_enable_the_sm12x_opt_in(self):
        with (
            override_platform(device_sm=120, is_blackwell=True, is_hip=False),
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.EXPERIMENTAL_SGL_MARLIN
            ),
            self.assertRaisesRegex(ValueError, "experts require"),
        ):
            MiniMaxM3Nvfp4MoE()


def _config(**overrides):
    layer = torch.nn.Module()
    layer.moe_ep_size = layer.moe_tp_size = 1
    layer.moe_ep_rank = layer.moe_tp_rank = 0
    values = dict(
        num_experts=2,
        num_local_experts=2,
        hidden_size=64,
        intermediate_size_per_partition=64,
        top_k=2,
        params_dtype=torch.bfloat16,
        num_fused_shared_experts=0,
        gemm1_alpha=1.702,
        gemm1_beta=1.0,
        gemm1_clamp_limit=7.0,
        gate_up_interleaved=False,
        layer=layer,
    )
    values.update(overrides)
    return MoeRunnerConfig(**values)


class _ModelWithExperts(torch.nn.Module):
    """Keep one ordinary parameter beside experts to detect partial mutations."""

    def __init__(self, experts):
        super().__init__()
        self.dense = torch.nn.Linear(2, 2, bias=False)
        self.experts = experts

    def load_weights(self, named_tensors):
        # A real write exposes a misplaced update guard; counting calls cannot.
        parameters = dict(self.named_parameters())
        with torch.no_grad():
            for name, value in named_tensors:
                parameters[name].copy_(value)

    def get_weights_by_name(self, name, truncate_size, tp_size):
        return self.get_parameter(name)[:truncate_size]


class TestFlashInferCuTile(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        self.enterContext(
            get_context().override_server_args(
                max_prefill_tokens=16384, disable_cuda_graph=True
            )
        )
        self.enterContext(get_exec().graph.override(cuda_graph_config=None))
        self.enterContext(get_parallel().override(moe_ep_size=1))
        self.enterContext(
            get_flags().moe.override(
                a2a_backend=MoeA2ABackend.NONE,
                runner_backend=MoeRunnerBackend.FLASHINFER_CUTILE,
            )
        )
        if not torch.cuda.is_available():
            self.enterContext(
                override_platform(is_blackwell=True, is_hip=False, device_sm=120)
            )

    def test_unsupported_runner_config_is_rejected(self):
        for overrides in [
            {"params_dtype": torch.float16},
            {"activation": "relu"},
            {"is_gated": False},
            {"no_combine": True},
            {"apply_router_weight_on_input": True},
            {"num_fused_shared_experts": 1},
            {"silu_mul_keep_fp32": True},
            {"num_local_experts": 1},
            {"hidden_size": 65},
            {"intermediate_size_per_partition": 65},
        ]:
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValueError):
                    cutile.validate_flashinfer_cutile_config(_config(**overrides))

    def test_admitted_batch_can_exceed_the_execution_budget(self):
        # A single scratch buffer exposes a missing copy between chunks.
        cfg = _config(routed_scaling_factor=2.0)
        runner = cutile.FlashInferCuTileRunnerCore(cfg)
        prepared = cutile.FlashInferCuTileMoeQuantInfo(
            weight_pack=object(), device=torch.device("cpu")
        )
        scratch = torch.empty(8192, 64, dtype=torch.bfloat16)

        def kernel(inputs, pack):
            x, ids, weights = inputs
            out = scratch[: len(x)]
            out.copy_(x * (weights * (ids + 1)).sum(dim=1, keepdim=True))
            return out

        with (
            patch.object(cutile, "_create_moe_layer", return_value=kernel),
            patch.object(cutile, "_activation_pack", lambda x, ids, w: (x, ids, w)),
            patch.object(cutile, "_check_device_support"),
            patch.object(cutile, "_is_capturing", return_value=False),
            patch.object(
                torch.cuda,
                "current_stream",
                return_value=SimpleNamespace(cuda_stream=1),
            ),
        ):
            for capacity, tokens in (
                (4096, 4097),
                (8192, 8192),
                (8192, 8193),
                (16384, 16384),
                (16384, 16385),
            ):
                with (
                    self.subTest(capacity=capacity, tokens=tokens),
                    get_schedule().override(max_prefill_tokens=capacity),
                ):
                    rows = torch.arange(tokens)
                    x = (rows % 7 + 1).bfloat16()[:, None].expand(tokens, 64)
                    ids = torch.stack((rows % 2, 1 - rows % 2), dim=1)
                    weights = torch.stack((rows % 5 + 1, rows % 3 + 1), dim=1).float()
                    dispatch = StandardDispatchOutput(
                        hidden_states=x,
                        hidden_states_scale=None,
                        topk_output=StandardTopKOutput(
                            topk_ids=ids, topk_weights=weights, router_logits=None
                        ),
                    )
                    actual = runner.run_from_dispatch(
                        dispatch, prepared, cfg
                    ).hidden_states
                    expected = x * (weights * (ids + 1)).sum(dim=1, keepdim=True) * 2
                    torch.testing.assert_close(
                        actual, expected.bfloat16(), rtol=0, atol=0
                    )
                    self.assertEqual(
                        runner._get_execution(x.device).chunk_size, min(capacity, 8192)
                    )

    def _check_update_and_export(self, layer):
        model = _ModelWithExperts(layer)
        before = model.dense.weight.detach().clone()
        updater = WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=None,
            custom_weight_loaders={},
            get_model=lambda: model,
            update_model_fields=lambda **kwargs: None,
            recapture_cuda_graph=lambda: None,
            get_model_runner=lambda: None,
        )
        tensors = [("dense.weight", torch.zeros_like(model.dense.weight))]
        reason = layer._derived_weight_cache_error
        self.assertIn("flashinfer_cutile", reason)
        self.assertEqual(updater.load_rejection("plugin_weight_update"), reason)
        for result in (
            updater.update_weights_from_disk("/unused/checkpoint", "auto"),
            updater.update_weights_from_tensor(tensors),
            updater.update_weights_from_tensor(tensors, load_format="direct"),
            updater.load_weights_from_distributed(tensors),
            updater.update_weights_from_ipc(None),
        ):
            self.assertEqual(result, (False, reason))
        torch.testing.assert_close(model.dense.weight, before, rtol=0, atol=0)

        with TemporaryDirectory() as directory:
            exporter = WeightExporter(
                tp_rank=0,
                tp_size=1,
                gpu_id=0,
                get_model_path=lambda: self.fail("export reached storage"),
                get_model=lambda: model,
            )
            with self.assertRaisesRegex(
                RuntimeError, "Weight export.*flashinfer_cutile"
            ):
                exporter.save_sharded_model(directory)
            with self.assertRaisesRegex(
                RuntimeError, "Weight export.*flashinfer_cutile"
            ):
                exporter.save_remote_model("redis://unused/checkpoint")
            self.assertEqual(list(Path(directory).iterdir()), [])
            self.assertIsNone(exporter.get_weights_by_name("dense.weight"))

    def test_dynamic_input_scale_defaults_and_load_guards(self):
        scheme = MiniMaxM3Nvfp4MoE()
        layer = _config().layer
        scheme.create_weights(layer, 2, 64, 64, torch.bfloat16)
        scheme.restore_weights_before_loading(layer)
        torch.testing.assert_close(layer.w13_input_global_scale, torch.ones(2, 2))
        torch.testing.assert_close(layer.w2_input_global_scale, torch.ones(2))
        self._check_update_and_export(layer)

    @unittest.skipUnless(
        torch.cuda.is_available()
        and torch.cuda.get_device_capability() in ((12, 0), (12, 1)),
        "requires an SM120/SM121 GPU",
    )
    def test_prepared_weights_and_graph_replay(self):
        from sglang.test.kernels import flashinfer_cutile_nvfp4 as helpers

        torch.manual_seed(17)
        layer = helpers._synthetic_layer(distinct_gate_up_scales=True)
        cfg = layer.moe_runner_config
        reference, weights = helpers._direct_flashinfer(layer, capacity=8192)
        dispatch = helpers._dispatch(layer, 8193)
        routes = dispatch.topk_output
        routes.topk_ids[0, -1] = -1
        routes.topk_weights[-1].mul_(0.25)
        cfg.routed_scaling_factor = 1.75

        scheme = MiniMaxM3Nvfp4MoE()
        checkpoint = layer.state_dict()
        with torch.device("cuda"):
            scheme.create_weights(
                layer,
                layer.num_experts,
                layer.hidden_size,
                layer.intermediate_size_per_partition,
                torch.bfloat16,
            )
        layer.load_state_dict(checkpoint)
        scheme.create_moe_runner(layer, cfg)
        layer.w2_input_global_scale.fill_(2)
        with self.assertRaisesRegex(ValueError, "non-unit"):
            scheme.process_weights_after_loading(layer)
        layer.w2_input_global_scale.fill_(1)
        scheme.process_weights_after_loading(layer)
        self._check_update_and_export(layer)
        for op in (
            scheme.restore_weights_before_loading,
            scheme.process_weights_after_loading,
        ):
            with self.assertRaisesRegex(RuntimeError, "Online weight updates"):
                op(layer)

        def expected():
            return (
                helpers._direct_dispatch(reference, weights, dispatch, chunk_size=8192)
                * cfg.routed_scaling_factor
            )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with (
            torch.cuda.stream(stream),
            get_schedule().override(max_prefill_tokens=8192),
        ):
            eager = scheme.apply_weights(layer, dispatch).hidden_states.clone()
            torch.testing.assert_close(eager, expected(), rtol=0, atol=0)
            graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(graph, stream=stream):
                    actual = scheme.apply_weights(layer, dispatch).hidden_states
                routes.topk_weights[-1].zero_()
                graph.replay()
                torch.testing.assert_close(actual, expected(), rtol=0, atol=0)
                self.assertGreater(torch.count_nonzero(eager[-1]).item(), 0)
                self.assertEqual(torch.count_nonzero(actual[-1]).item(), 0)
            finally:
                graph.reset()
        torch.cuda.current_stream().wait_stream(stream)


if __name__ == "__main__":
    unittest.main()
