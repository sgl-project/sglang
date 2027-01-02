"""CPU unit tests for how ModelOptNvFp4FusedMoEMethod resolves ``auto``.

The flags that pick the weight layout (create_weights,
process_weights_after_loading) and the runner create_moe_runner builds must
come from one resolution: a layer prepared for one runner and dispatched to
another fails on its first forward. The device and parallel state are stubbed
so the tests stay on CPU.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import itertools
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.utils import (
    MoeRunnerBackend,
)
from sglang.srt.layers.quantization import modelopt_quant
from sglang.srt.layers.quantization.modelopt_quant import ModelOptNvFp4FusedMoEMethod
from sglang.test.test_utils import CustomTestCase


@contextmanager
def _device(
    capability: tuple,
    live: MoeRunnerBackend,
    tp_ep: tuple = (1, 1),
    device_0_capability: tuple | None = None,
):
    """``_worker_gpu`` with ``live`` as the process-wide backend."""
    with (
        _worker_gpu(capability, tp_ep, device_0_capability),
        mock.patch.object(modelopt_quant, "get_moe_runner_backend", return_value=live),
    ):
        yield


@contextmanager
def _worker_gpu(
    capability: tuple,
    tp_ep: tuple = (1, 1),
    device_0_capability: tuple | None = None,
):
    """The worker's CUDA device 1 of ``capability`` (device 0 may differ), with
    ``tp_ep`` as the tensor and expert parallel sizes."""
    # The platform flags describe device 0.
    is_blackwell = (device_0_capability or capability) >= (10, 0)
    platform = SimpleNamespace(is_blackwell=is_blackwell)
    parallel = SimpleNamespace(tp_size=tp_ep[0], moe_ep_size=tp_ep[1])
    capabilities = {0: device_0_capability or capability, 1: capability}
    with (
        mock.patch.object(modelopt_quant, "get_platform", return_value=platform),
        mock.patch.object(modelopt_quant, "get_parallel", return_value=parallel),
        mock.patch.object(modelopt_quant, "is_cuda", return_value=True),
        mock.patch.object(modelopt_quant, "get_cuda_version", return_value=(12, 8)),
        mock.patch.object(modelopt_quant.torch.cuda, "current_device", return_value=1),
        mock.patch.object(
            modelopt_quant,
            "get_device_capability",
            side_effect=lambda device_id=0: capabilities[device_id],
        ),
    ):
        yield


def _method(
    is_w4a16: bool = False, per_token: bool = False
) -> ModelOptNvFp4FusedMoEMethod:
    return ModelOptNvFp4FusedMoEMethod(
        SimpleNamespace(use_per_token_activation=per_token, is_w4a16=is_w4a16)
    )


def _create_runner(method: ModelOptNvFp4FusedMoEMethod) -> MoeRunnerBackend:
    """Run create_moe_runner and return the backend it built MoeRunner with."""
    with mock.patch.object(modelopt_quant, "MoeRunner") as runner:
        method.create_moe_runner(
            SimpleNamespace(),
            MoeRunnerConfig(
                num_experts=8,
                num_local_experts=8,
                hidden_size=64,
                intermediate_size_per_partition=32,
                activation="silu",
                is_gated=True,
            ),
        )
    runner.assert_called_once()
    return runner.call_args.args[0]


def _a2a(name: str) -> SimpleNamespace:
    return SimpleNamespace(
        is_none=lambda: name == "none",
        is_deepep=lambda: name == "deepep",
        is_megamoe=lambda: False,
    )


def _create_layer(
    live: MoeRunnerBackend | None,
    intermediate_size_per_partition: int,
    is_gated: bool = True,
    capability: tuple = (12, 0),
    hidden_size: int = 64,
) -> tuple:
    """Run the real create_weights on ``capability`` (SM120 by default) with
    ``live`` as the process-wide backend (None: the real MoE flags) and return
    the method and the layer it built."""
    with (
        _worker_gpu(capability) if live is None else _device(capability, live),
        mock.patch.object(
            modelopt_quant, "get_offloader", return_value=modelopt_quant.NoopOffloader()
        ),
    ):
        method = ModelOptNvFp4FusedMoEMethod(
            modelopt_quant.ModelOptFp4Config(
                is_checkpoint_nvfp4_serialized=True, group_size=16
            )
        )
        layer = torch.nn.Module()
        layer.moe_runner_config = MoeRunnerConfig(
            is_gated=is_gated,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
        )
        method.moe_runner_config = layer.moe_runner_config
        layer.dispatcher = mock.Mock()
        layer.num_experts = layer.num_local_experts = 4
        method.create_weights(
            layer=layer,
            num_experts=4,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size_per_partition,
            params_dtype=torch.bfloat16,
        )
    return method, layer


class _ReachedWeightPrep(Exception):
    pass


def _process_until_weight_prep(
    method: ModelOptNvFp4FusedMoEMethod, layer: torch.nn.Module
) -> None:
    """Run process_weights_after_loading up to its backend weight prep, which
    needs FlashInfer, and stop there with _ReachedWeightPrep."""
    with (
        mock.patch.object(
            modelopt_quant, "get_moe_a2a_backend", return_value=_a2a("none")
        ),
        mock.patch.object(
            modelopt_quant, "_use_nvfp4_dispatch", side_effect=_ReachedWeightPrep
        ),
    ):
        method.process_weights_after_loading(layer)


def _process_until_marlin_prep(
    method: ModelOptNvFp4FusedMoEMethod, layer: torch.nn.Module
) -> mock.Mock:
    """Run process_weights_after_loading up to the Marlin weight prep, which
    needs CUDA, and stop there with _ReachedWeightPrep; return the prep mock."""
    with (
        mock.patch.object(
            modelopt_quant, "get_moe_a2a_backend", return_value=_a2a("none")
        ),
        mock.patch.object(modelopt_quant, "_use_nvfp4_dispatch", return_value=False),
        mock.patch.object(
            modelopt_quant,
            "prepare_moe_nvfp4_layer_for_marlin",
            side_effect=_ReachedWeightPrep,
        ) as prep,
    ):
        method.process_weights_after_loading(layer)
    return prep


class TestNvFp4MoeAutoBackend(CustomTestCase):
    def test_auto_on_blackwell_prepares_trtllm_weights_for_the_trtllm_runner(self):
        """W4A4 and W4A16 layers alike resolve to TRT-LLM on SM100-family GPUs."""
        for capability, is_w4a16 in itertools.product(
            ((10, 0), (10, 3)), (False, True)
        ):
            with self.subTest(capability=capability, w4a16=is_w4a16):
                with _device(capability, MoeRunnerBackend.AUTO):
                    method = _method(is_w4a16)
                    runner = _create_runner(method)
                # The weight prep flags and the runner must agree.
                self.assertTrue(method.enable_flashinfer_trtllm_moe)
                self.assertTrue(method.use_flashinfer_trtllm_weight_layout)
                self.assertTrue(runner.is_flashinfer_trtllm())

    def test_auto_on_hopper_falls_back_to_marlin(self):
        for is_w4a16 in (False, True):
            with self.subTest(w4a16=is_w4a16):
                with _device((9, 0), MoeRunnerBackend.AUTO):
                    method = _method(is_w4a16)
                    runner = _create_runner(method)
                self.assertFalse(method.enable_flashinfer_trtllm_moe)
                self.assertFalse(method.use_flashinfer_trtllm_weight_layout)
                self.assertTrue(runner.is_marlin())

    def test_hopper_rejects_model_selected_nvfp4_cutlass(self):
        with (
            _device((9, 0), MoeRunnerBackend.FLASHINFER_CUTLASS, explicitly_set=False),
            self.assertRaisesRegex(ValueError, "does not support NVFP4"),
        ):
            _method()

    def test_auto_outside_sm100_avoids_trtllm_gen(self):
        """trtllm-gen MoE kernels are SM100-only: on SM110 and SM120 W4A4 and
        W4A16 layers alike run on FlashInfer CUTLASS, the W4A16 ones with the
        warning, and the weight prep follows the same resolution."""
        cutlass = MoeRunnerBackend.FLASHINFER_CUTLASS
        for capability, is_w4a16, tp_ep in (
            ((12, 0), False, (1, 1)),
            ((12, 1), False, (4, 4)),
            ((12, 0), False, (4, 1)),
            ((12, 1), True, (1, 1)),
            ((12, 0), True, (4, 4)),
            ((11, 0), False, (1, 1)),
            ((11, 0), True, (1, 1)),
        ):
            with self.subTest(capability=capability, w4a16=is_w4a16, tp_ep=tp_ep):
                with (
                    _device(capability, MoeRunnerBackend.AUTO, tp_ep),
                    mock.patch.object(modelopt_quant.logger, "warning_once") as warn,
                ):
                    method = _method(is_w4a16)
                    runner = _create_runner(method)
                self.assertIs(runner, cutlass)
                self.assertIs(method.get_moe_runner_backend(None), cutlass)
                self.assertFalse(method.enable_flashinfer_trtllm_moe)
                self.assertFalse(method.use_flashinfer_trtllm_weight_layout)
                self.assertTrue(method.enable_flashinfer_cutlass_moe)
                self.assertTrue(method.load_up_proj_weight_first)
                self.assertEqual(warn.called, is_w4a16)

    def test_auto_stops_at_startup_where_no_runner_fits(self):
        """At an expert parallel size flashinfer_cutlass rejects, auto has no
        runner on SM110/SM120 (Marlin runs the layers only when asked), so the
        method stops with the sizes instead of picking one silently."""
        for capability, is_w4a16 in itertools.product(
            ((12, 0), (11, 0)), (False, True)
        ):
            with self.subTest(capability=capability, w4a16=is_w4a16):
                with _device(capability, MoeRunnerBackend.AUTO, tp_ep=(4, 2)):
                    with self.assertRaisesRegex(
                        ValueError, r"1 or 4 \(the tensor parallel size\), not 2"
                    ):
                        _method(is_w4a16)

    def test_auto_reads_the_workers_gpu(self):
        """With --base-gpu-id, the worker's GPU is not device 0, for the
        support check as for the resolution."""
        with _device((12, 0), MoeRunnerBackend.AUTO, device_0_capability=(9, 0)):
            method = _method()
        self.assertIs(
            method.get_moe_runner_backend(None), MoeRunnerBackend.FLASHINFER_CUTLASS
        )
        with _device((12, 0), MoeRunnerBackend.AUTO, device_0_capability=(10, 0)):
            method = _method()
        self.assertIs(
            method.get_moe_runner_backend(None), MoeRunnerBackend.FLASHINFER_CUTLASS
        )
        with _device((10, 0), MoeRunnerBackend.AUTO, device_0_capability=(12, 0)):
            method = _method()
        self.assertIs(
            method.get_moe_runner_backend(None), MoeRunnerBackend.FLASHINFER_TRTLLM
        )

    def test_per_token_activation_refuses_flashinfer_cutlass(self):
        """Weight prep replaces the static activation scales with ones for
        per-token scaling, which flashinfer_cutlass never computes, so its
        layers stop before the weights are allocated."""
        layer = SimpleNamespace(moe_runner_config=SimpleNamespace(is_gated=True))
        for capability, live in (
            ((12, 0), MoeRunnerBackend.AUTO),
            ((10, 0), MoeRunnerBackend.FLASHINFER_CUTLASS),
        ):
            with self.subTest(capability=capability, live=live.value):
                with _device(capability, live):
                    method = _method(per_token=True)
                with self.assertRaisesRegex(ValueError, "per-token NVFP4"):
                    method.create_weights(
                        layer=layer,
                        num_experts=8,
                        hidden_size=64,
                        intermediate_size_per_partition=128,
                        params_dtype=None,
                    )
        with _device((10, 0), MoeRunnerBackend.AUTO):
            method = _method(per_token=True)
        self.assertIs(
            method.get_moe_runner_backend(None), MoeRunnerBackend.FLASHINFER_TRTLLM
        )
        self.assertFalse(method.enable_flashinfer_cutlass_moe)

    def test_swizzled_scales_are_allocated_only_for_an_offloader(self):
        """Weight prep binds the swizzled block scales for every runner that
        reads them, so create_weights allocates none (36 MiB per Qwen3-30B-A3B
        layer), under auto or an explicit flashinfer_cutlass, unless an
        offloader registers them by name before loading."""
        for live, offloader, allocated in (
            (MoeRunnerBackend.AUTO, modelopt_quant.NoopOffloader(), False),
            (
                MoeRunnerBackend.FLASHINFER_CUTLASS,
                modelopt_quant.NoopOffloader(),
                False,
            ),
            (MoeRunnerBackend.AUTO, mock.Mock(), True),
            (MoeRunnerBackend.FLASHINFER_CUTLASS, mock.Mock(), True),
        ):
            with self.subTest(live=live.value, offloader=type(offloader).__name__):
                with (
                    _device((12, 0), live),
                    mock.patch.object(
                        modelopt_quant, "get_offloader", return_value=offloader
                    ),
                ):
                    method = ModelOptNvFp4FusedMoEMethod(
                        modelopt_quant.ModelOptFp4Config(
                            is_checkpoint_nvfp4_serialized=True, group_size=16
                        )
                    )
                    layer = torch.nn.Module()
                    layer.moe_runner_config = SimpleNamespace(is_gated=True)
                    layer.num_experts = layer.num_local_experts = 2
                    method.create_weights(
                        layer=layer,
                        num_experts=2,
                        hidden_size=64,
                        intermediate_size_per_partition=64,
                        params_dtype=torch.bfloat16,
                    )
                self.assertIs(method.enable_flashinfer_cutlass_moe, True)
                self.assertIs(layer.w13_blockscale_swizzled is not None, allocated)
                self.assertIs(layer.w2_blockscale_swizzled is not None, allocated)

    def test_cutlass_pads_gated_shards_after_loading(self):
        """Create logical TP shards and preserve both halves through swizzling."""
        cutlass = MoeRunnerBackend.FLASHINFER_CUTLASS
        backends = (MoeRunnerBackend.AUTO, cutlass)
        sizes = ((96, 128, 128), (352, 2816, 384), (128, 128, 128), (704, 128, 704))
        for live, (size, hidden_size, aligned) in itertools.product(backends, sizes):
            with self.subTest(backend=live.value, size=size):
                method, layer = _create_layer(live, size, hidden_size=hidden_size)
                self.assertTrue(method.enable_flashinfer_cutlass_moe)
                experts = layer.num_local_experts
                self.assertEqual(
                    layer.w13_weight.shape, (experts, 2 * size, hidden_size // 2)
                )
                self.assertEqual(
                    layer.w13_weight_scale.shape, (experts, 2 * size, hidden_size // 16)
                )
                self.assertEqual(
                    layer.w2_weight.shape, (experts, hidden_size, size // 2)
                )
                self.assertEqual(
                    layer.w2_weight_scale.shape, (experts, hidden_size, size // 16)
                )
                params = {
                    name: getattr(layer, name)
                    for name in (
                        "w13_weight",
                        "w13_weight_scale",
                        "w2_weight",
                        "w2_weight_scale",
                    )
                }
                # CUTLASS loads [up, gate]. Distinct markers detect a shifted
                # split and zero tails detect padding applied to only one half.
                for name, markers in (
                    ("w13_weight", (0x11, 0x77)),
                    ("w13_weight_scale", (1, 2)),
                ):
                    params[name].data[:, :size].fill_(markers[0])
                    params[name].data[:, size:].fill_(markers[1])
                for name in ("w2_weight", "w2_weight_scale"):
                    param = params[name]
                    columns = torch.arange(1, param.shape[-1] + 1, dtype=torch.int32)
                    param.data.copy_(columns.to(param.dtype))
                layer.w13_weight_scale_2.data.fill_(0.5)
                layer.w13_weight_scale_2.data[2, 1] = 0.25
                layer.w2_weight_scale_2.data.fill_(0.5)
                weight_ptrs = (layer.w13_weight.data_ptr(), layer.w2_weight.data_ptr())

                swizzle = modelopt_quant.swizzle_blockscale
                swizzle_inputs = []

                def record_swizzle_input(scale):
                    swizzle_inputs.append(scale.detach().clone())
                    return swizzle(scale)

                with (
                    mock.patch.object(
                        modelopt_quant, "get_moe_a2a_backend", return_value=_a2a("none")
                    ),
                    mock.patch.object(
                        modelopt_quant, "_use_nvfp4_dispatch", return_value=False
                    ),
                    mock.patch.object(
                        modelopt_quant,
                        "should_use_flashinfer_cutlass_moe_fp4_allgather",
                        return_value=False,
                    ),
                    mock.patch.object(
                        modelopt_quant,
                        "swizzle_blockscale",
                        side_effect=record_swizzle_input,
                    ),
                ):
                    method.process_weights_after_loading(layer)

                w13_scale, w2_scale = swizzle_inputs
                for tensor, cols, markers in (
                    (layer.w13_weight, hidden_size // 2, (0x11, 0x77)),
                    (w13_scale, hidden_size // 16, (1, 2)),
                ):
                    expected = torch.zeros(
                        (experts, 2 * aligned, cols), dtype=tensor.dtype
                    )
                    expected[:, :size].fill_(markers[0])
                    expected[:, aligned : aligned + size].fill_(markers[1])
                    if tensor is w13_scale:
                        # Expert 2 folds its smaller up scale into the first half.
                        expected[2, :size].fill_(0.5)
                    torch.testing.assert_close(
                        tensor.view(torch.uint8), expected.view(torch.uint8)
                    )

                for tensor, divisor in ((layer.w2_weight, 2), (w2_scale, 16)):
                    expected = torch.zeros(
                        (experts, hidden_size, aligned // divisor), dtype=tensor.dtype
                    )
                    columns = torch.arange(1, size // divisor + 1, dtype=torch.int32)
                    expected[..., : size // divisor] = columns.to(tensor.dtype)
                    torch.testing.assert_close(
                        tensor.view(torch.uint8), expected.view(torch.uint8)
                    )

                for name, param in params.items():
                    self.assertIs(getattr(layer, name), param, name)
                self.assertIs(layer.w13_blockscale_swizzled, layer.w13_weight_scale)
                self.assertIs(layer.w2_blockscale_swizzled, layer.w2_weight_scale)
                self.assertEqual(layer.w13_blockscale_swizzled.shape, w13_scale.shape)
                self.assertEqual(layer.w2_blockscale_swizzled.shape, w2_scale.shape)
                if size == aligned:
                    self.assertEqual(
                        (layer.w13_weight.data_ptr(), layer.w2_weight.data_ptr()),
                        weight_ptrs,
                    )
                self.assertEqual(
                    layer.moe_runner_config.intermediate_size_per_partition, size
                )

    def test_cutlass_takes_unequal_gate_up_global_scales(self):
        """flashinfer_cutlass weight prep folds w1 and w3 onto one global
        scale per expert, so a layer whose w1 and w3 scales differ goes on to
        weight prep whether or not the user passed the CUTLASS backend."""
        cutlass = MoeRunnerBackend.FLASHINFER_CUTLASS
        for live in (MoeRunnerBackend.AUTO, cutlass):
            with self.subTest(live=live.value):
                method, layer = _create_layer(live, intermediate_size_per_partition=128)
                layer.w13_weight_scale_2.data.fill_(0.5)
                layer.w13_weight_scale_2.data[2, 1] = 0.25
                with self.assertRaises(_ReachedWeightPrep):
                    _process_until_weight_prep(method, layer)

    def test_marlin_refuses_padded_gated_shards_with_unequal_global_scales(self):
        """Marlin applies w1's global scale to both halves of w13, and pads a
        gated shard whose intermediate size is not a multiple of 64; such a
        layer whose w1 and w3 scales are not exactly equal stops before any
        weight is touched, under auto on Hopper and an explicit marlin alike,
        including scales 2e-9 and 8e-9 that torch.allclose calls equal. Equal
        scales, an aligned shard (handed to prep with the gate column), a
        24-wide shard (prep refuses its split block-scale group itself) and
        non-gated layers go on to weight prep."""
        marlin = MoeRunnerBackend.MARLIN
        for live, size, is_gated, (w1, w3), raises in (
            (MoeRunnerBackend.AUTO, 96, True, (0.5, 0.25), True),
            (marlin, 96, True, (0.5, 0.25), True),
            (MoeRunnerBackend.AUTO, 96, True, (2e-9, 8e-9), True),
            (MoeRunnerBackend.AUTO, 96, True, (0.5, 0.5), False),
            (MoeRunnerBackend.AUTO, 128, True, (0.5, 0.25), False),
            (MoeRunnerBackend.AUTO, 24, True, (0.5, 0.25), False),
            (MoeRunnerBackend.AUTO, 96, False, (0.5, 0.5), False),
        ):
            with self.subTest(
                live=live.value, size=size, is_gated=is_gated, w1=w1, w3=w3
            ):
                method, layer = _create_layer(
                    live,
                    intermediate_size_per_partition=size,
                    is_gated=is_gated,
                    capability=(9, 0),
                )
                self.assertTrue(method.get_moe_runner_backend(None).is_marlin())
                for param in layer.parameters():
                    # Below 448, the largest finite E4M3FN scale.
                    param.data.copy_(
                        (torch.arange(param.numel()) % 256).view(param.shape)
                    )
                layer.w13_weight_scale_2.data.fill_(w1)
                if is_gated:
                    layer.w13_weight_scale_2.data[2, 1] = w3
                before = {
                    name: param.detach().clone()
                    for name, param in layer.named_parameters()
                }
                if raises:
                    with self.assertRaisesRegex(
                        ValueError, r"size per partition 96 is padded to 128"
                    ):
                        _process_until_marlin_prep(method, layer)
                    after = dict(layer.named_parameters())
                    self.assertEqual(after.keys(), before.keys())
                    for name, value in before.items():
                        self.assertTrue(torch.equal(after[name], value), name)
                else:
                    with self.assertRaises(_ReachedWeightPrep):
                        _process_until_marlin_prep(method, layer)
                    self.assertEqual(layer.w13_weight_scale_2.dim(), 1)
                    self.assertTrue(
                        torch.equal(
                            layer.w13_weight_scale_2,
                            before["w13_weight_scale_2"].reshape(4, -1)[:, 0],
                        )
                    )


if __name__ == "__main__":
    unittest.main()
