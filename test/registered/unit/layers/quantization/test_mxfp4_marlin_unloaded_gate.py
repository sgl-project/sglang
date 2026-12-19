"""A dummy load validates the padded expert width; a real per-expert load
does not."""

import contextlib
import itertools
import types
import unittest
from unittest import mock

import torch

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.environ import envs
from sglang.srt.layers.moe import kt_ep_wrapper
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.kt_ep_wrapper import KTConfig, KTEPWrapperMethod
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization import marlin_utils, marlin_utils_fp4
from sglang.srt.layers.quantization.marlin_utils import (
    check_moe_marlin_supports_layer,
)
from sglang.srt.layers.quantization.mxfp4 import (
    Mxfp4Config,
    Mxfp4MoEMethod,
    Mxfp4OnlineMoEMethod,
)
from sglang.srt.model_loader import loader as loader_module
from sglang.srt.model_loader.loader import DummyModelLoader
from sglang.srt.runtime_context import (
    get_context,
    get_flags,
    get_parallel,
    override_platform,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MXFP4_BLOCK = 32
GPT_OSS_INTERMEDIATE = 2880
GPT_OSS_HIDDEN = 2880


@contextlib.contextmanager
def _marlin_runtime(tp_size, tp_rank=0, **server_args):
    with (
        get_context().override_server_args(model_path="dummy", **server_args),
        get_flags().moe.override(runner_backend=MoeRunnerBackend.MARLIN),
        get_parallel().override(
            moe_ep_size=1,
            moe_ep_rank=0,
            moe_tp_size=tp_size,
            moe_tp_rank=tp_rank,
            moe_dp_size=1,
            tp_size=tp_size,
            tp_rank=tp_rank,
            attn_tp_size=tp_size,
            attn_tp_rank=tp_rank,
            attn_dp_size=1,
            attn_dp_rank=0,
            attn_cp_size=1,
            attn_cp_rank=0,
        ),
        override_platform(is_sm90=True, is_sm100=False, is_sm120=False),
    ):
        yield


class _KTMoEWrapper:
    """kt_kernel's CPU-expert wrapper, which needs AMX and a real checkpoint."""

    def __init__(self, **kwargs):
        pass

    def load_weights(self, physical_to_logical_map_cpu):
        pass


KT_WEIGHT_PATH = "/kt/weights"
KT_SERVER_ARGS = dict(
    # The CPU experts' weights are never read here; the layer count only bounds a config.
    _model_config=types.SimpleNamespace(
        hf_config=types.SimpleNamespace(num_hidden_layers=1)
    ),
    kt_weight_path=KT_WEIGHT_PATH,
    kt_num_gpu_experts=2,
    kt_cpuinfer=1,
    kt_threadpool_count=1,
    kt_method="int4",
)


@contextlib.contextmanager
def _kt_kernel():
    """kt_kernel is not installed in CI: stub its CPU-expert wrapper and the flag."""
    with (
        mock.patch.object(kt_ep_wrapper, "KTRANSFORMERS_AVAILABLE", True),
        mock.patch.object(kt_ep_wrapper, "KTMoEWrapper", _KTMoEWrapper, create=True),
    ):
        yield


@contextlib.contextmanager
def _kt_runtime(tp_size, tp_rank):
    """--kt-weight-path set, so ``FusedMoE`` wraps its GPU method."""
    with _kt_kernel(), _marlin_runtime(tp_size, tp_rank, **KT_SERVER_ARGS):
        yield


def _kt_config():
    return KTConfig(
        layer_idx=0,
        num_gpu_experts=2,
        cpuinfer_threads=1,
        threadpool_count=1,
        weight_path=KT_WEIGHT_PATH,
        chunked_prefill_size=1,
        max_deferred_experts_per_token=0,
        method="int4",
    )


class _NoFlagMoEMethod:
    """A GPU method whose post-load step takes no ``dummy_weights`` (any non-MXFP4)."""

    def __init__(self):
        self.calls = []

    def process_weights_after_loading(self, layer):
        self.calls.append(layer)


def _recording_gate():
    """The real Marlin gate, recording the expert width it validates."""
    widths = []
    real = marlin_utils.check_moe_marlin_supports_layer

    def gate(layer, group_size, **kwargs):
        width = getattr(layer, "loaded_intermediate_size", None)
        if width is None:
            width = kwargs.get("padded_intermediate_size")
        widths.append(layer.intermediate_size_per_partition if width is None else width)
        return real(layer, group_size, **kwargs)

    return widths, gate


class TestMxfp4MarlinUnloadedGate(CustomTestCase):
    def _marlin_layer(self, tp_size):
        method = object.__new__(Mxfp4MoEMethod)
        method.use_marlin = True
        method.use_mega_moe = False
        layer = torch.nn.Module()
        layer.num_local_experts = 2
        layer.hidden_size = GPT_OSS_HIDDEN
        layer.intermediate_size_per_partition = GPT_OSS_INTERMEDIATE // tp_size
        # gpt-oss sets gemm1_alpha, so the real path de-interleaves w13 first.
        layer.moe_runner_config = types.SimpleNamespace(
            gemm1_alpha=1.702,
            apply_router_weight_on_input=False,
            is_gated=True,
            activation="silu",
        )
        method.moe_runner_config = layer.moe_runner_config
        with override_platform(is_sm90=True, is_sm100=False):
            method.create_weights(
                layer,
                num_experts=2,
                hidden_size=GPT_OSS_HIDDEN,
                intermediate_size_per_partition=GPT_OSS_INTERMEDIATE // tp_size,
                params_dtype=torch.bfloat16,
                with_bias=True,
            )
        return method, layer

    def test_dummy_width_is_validated_at_the_padded_size(self):
        # tp 1/2 are controls: their logical shard width is already whole groups.
        for tp_size, padded in ((1, None), (2, None), (4, 768), (8, 384), (16, 256)):
            with self.subTest(tp_size=tp_size):
                method, layer = self._marlin_layer(tp_size)
                self.assertFalse(hasattr(layer, "loaded_intermediate_size"))
                logical = layer.intermediate_size_per_partition
                if padded is None:
                    self.assertEqual(logical % MXFP4_BLOCK, 0)
                    padded = layer.w13_weight.shape[1] // 2
                else:
                    # No loader ran, so the whole-block shard size is unknown and
                    # the logical shard width is not a whole number of groups.
                    self.assertNotEqual(logical % MXFP4_BLOCK, 0)
                    self.assertEqual(layer.w13_weight.shape[1] // 2, padded)
                # The repack needs CUDA (workspace); this test covers the gate it
                # runs after, plus the de-interleave that precedes it.
                with (
                    override_platform(is_sm90=True, is_sm100=False),
                    mock.patch.object(
                        marlin_utils_fp4, "prepare_moe_mxfp4_layer_for_marlin"
                    ),
                ):
                    method.process_weights_after_loading(layer, dummy_weights=True)
                self.assertEqual(layer._mxfp4_backend, "marlin")
                # The de-interleave permutes rows, it does not drop any.
                self.assertEqual(layer.w13_weight.shape[1], 2 * padded)

    def test_dummy_model_loader_requests_the_padded_width(self):
        for cpu_quantization, tp_size in itertools.product((False, True), (4, 8, 16)):
            with self.subTest(cpu_quantization=cpu_quantization, tp_size=tp_size):
                method, layer = self._marlin_layer(tp_size)
                layer.quant_method = method
                model = torch.nn.Module()
                model.add_module("experts", layer)
                with (
                    envs.SGLANG_CPU_QUANTIZATION.override(cpu_quantization),
                    override_platform(is_sm90=True, is_sm100=False),
                    mock.patch.object(
                        loader_module, "_initialize_model", return_value=model
                    ),
                    mock.patch.object(
                        DummyModelLoader, "model_quant_config", return_value=None
                    ),
                    mock.patch.object(
                        marlin_utils_fp4, "prepare_moe_mxfp4_layer_for_marlin"
                    ) as repack,
                ):
                    loaded = DummyModelLoader(
                        LoadConfig(load_format="dummy")
                    ).load_model(
                        model_config=types.SimpleNamespace(dtype=torch.bfloat16),
                        device_config=types.SimpleNamespace(device="cpu"),
                    )
                self.assertIs(loaded, model)
                repack.assert_called_once()
                self.assertEqual(layer._mxfp4_backend, "marlin")

    def test_a_real_expert_load_keeps_the_whole_group_check(self):
        # Kimi-K3 (moe_intermediate_size 3072) at MoE TP64: the per-expert
        # loader writes 48 channels but only one 32-channel scale per
        # down-projection row.
        tp_size, intermediate, hidden = 64, 3072, 256
        gen = torch.Generator().manual_seed(7)
        w2 = torch.randint(
            1, 256, (hidden, intermediate // 2), generator=gen, dtype=torch.uint8
        )
        w2_scale = torch.randint(
            120, 124, (hidden, intermediate // 32), generator=gen, dtype=torch.uint8
        )
        with _marlin_runtime(tp_size):
            layer = FusedMoE(
                num_experts=2,
                hidden_size=hidden,
                intermediate_size=intermediate,
                layer_id=0,
                top_k=1,
                params_dtype=torch.bfloat16,
                quant_config=Mxfp4Config(is_checkpoint_mxfp4_serialized=True),
                prefix="model.layers.0.mlp.experts",
                with_bias=True,
                gemm1_alpha=1.702,
            )
            # CPU always takes the padded loader branch; a GPU load does not.
            layer.use_padded_loading = False
            self.assertFalse(hasattr(layer, "loaded_intermediate_size"))
            layer.weight_loader(
                layer.w2_weight,
                w2,
                "model.layers.0.mlp.experts.0.w2_weight",
                shard_id="w2",
                expert_id=0,
            )
            layer.weight_loader(
                layer.w2_weight_scale,
                w2_scale,
                "model.layers.0.mlp.experts.0.w2_weight_scale",
                shard_id="w2",
                expert_id=0,
            )
            self.assertEqual(int((layer.w2_weight[0] != 0).any(dim=0).sum()) * 2, 48)
            self.assertEqual(int((layer.w2_weight_scale[0] != 0).any(dim=0).sum()), 1)
            with (
                override_platform(is_sm90=True, is_sm100=False, is_sm120=False),
                mock.patch.object(
                    marlin_utils_fp4, "prepare_moe_mxfp4_layer_for_marlin"
                ) as repack,
            ):
                with self.assertRaises(RuntimeError):
                    layer.quant_method.process_weights_after_loading(layer)
            repack.assert_not_called()

    def test_online_dummy_load_agrees_with_the_real_online_load(self):
        """Online quantization cuts experts evenly: 1440 is whole groups, 720 is not."""
        hidden = 256
        w2 = torch.ones(hidden, GPT_OSS_INTERMEDIATE, dtype=torch.bfloat16)
        for tp_size, fits in ((2, True), (4, False)):
            with self.subTest(tp_size=tp_size), _marlin_runtime(tp_size):
                layer = FusedMoE(
                    num_experts=2,
                    hidden_size=hidden,
                    intermediate_size=GPT_OSS_INTERMEDIATE,
                    layer_id=0,
                    top_k=1,
                    params_dtype=torch.bfloat16,
                    quant_config=Mxfp4Config(),
                    prefix="model.layers.0.mlp.experts",
                )
                self.assertIsInstance(layer.quant_method, Mxfp4OnlineMoEMethod)
                param = layer.w2_weight
                name = "model.layers.0.mlp.experts.0.w2_weight"
                with (
                    contextlib.nullcontext()
                    if fits
                    else self.assertRaisesRegex(ValueError, r"w2_weight: \(256, 720\)")
                ):
                    param.weight_loader(param, w2, name, "w2", 0)

                model = torch.nn.Module()
                model.add_module("experts", layer)
                with (
                    mock.patch.object(
                        loader_module, "_initialize_model", return_value=model
                    ),
                    mock.patch.object(
                        DummyModelLoader, "model_quant_config", return_value=None
                    ),
                    mock.patch.object(
                        marlin_utils_fp4, "prepare_moe_mxfp4_layer_for_marlin"
                    ) as repack,
                    (
                        contextlib.nullcontext()
                        if fits
                        else self.assertRaisesRegex(RuntimeError, "not supported")
                    ),
                ):
                    DummyModelLoader(LoadConfig(load_format="dummy")).load_model(
                        model_config=types.SimpleNamespace(dtype=torch.bfloat16),
                        device_config=types.SimpleNamespace(device="cpu"),
                    )
                self.assertEqual(repack.call_count, int(fits))

    def _kt_layer(self, tp_size, online=False):
        """GPT-OSS's MoE layer under --kt-weight-path: 720 logical, 768 allocated."""
        layer = FusedMoE(
            num_experts=2,
            hidden_size=GPT_OSS_HIDDEN,
            intermediate_size=GPT_OSS_INTERMEDIATE,
            layer_id=0,
            top_k=1,
            params_dtype=torch.bfloat16,
            quant_config=Mxfp4Config(is_checkpoint_mxfp4_serialized=not online),
            prefix="model.layers.0.mlp.experts",
            with_bias=True,
            gemm1_alpha=1.702,
        )
        self.assertIsInstance(layer.quant_method, KTEPWrapperMethod)
        return layer

    def _dummy_load(self, layer):
        model = torch.nn.Module()
        model.add_module("experts", layer)
        with (
            mock.patch.object(loader_module, "_initialize_model", return_value=model),
            mock.patch.object(
                DummyModelLoader, "model_quant_config", return_value=None
            ),
        ):
            DummyModelLoader(LoadConfig(load_format="dummy")).load_model(
                model_config=types.SimpleNamespace(dtype=torch.bfloat16),
                device_config=types.SimpleNamespace(device="cpu"),
            )

    def test_a_wrapped_dummy_load_checks_the_padded_width(self):
        """The wrapper's GPU method allocated 768; a dummy load validates that."""
        widths, gate = _recording_gate()
        with (
            _kt_runtime(4, tp_rank=1),
            mock.patch.object(marlin_utils, "check_moe_marlin_supports_layer", gate),
            mock.patch.object(
                marlin_utils_fp4, "prepare_moe_mxfp4_layer_for_marlin"
            ) as repack,
        ):
            layer = self._kt_layer(4)
            gpu_method = layer.quant_method.gpu_method
            self.assertIsInstance(gpu_method, Mxfp4MoEMethod)
            self.assertEqual(layer.intermediate_size_per_partition, 720)
            self.assertEqual(gpu_method.intermediate_size_per_partition, 768)
            self._dummy_load(layer)
        self.assertEqual(widths, [768])
        self.assertEqual(repack.call_count, 1)
        self.assertEqual(layer._mxfp4_backend, "marlin")

    def test_a_wrapped_real_load_still_checks_its_own_width(self):
        """No flag: the same layer is refused at 720, and a partial group at 730."""
        for loaded, refused in ((None, True), (730, True), (736, False)):
            with self.subTest(loaded=loaded):
                widths, gate = _recording_gate()
                with (
                    _kt_runtime(4, tp_rank=1),
                    mock.patch.object(
                        marlin_utils, "check_moe_marlin_supports_layer", gate
                    ),
                    mock.patch.object(
                        marlin_utils_fp4, "prepare_moe_mxfp4_layer_for_marlin"
                    ) as repack,
                    (
                        self.assertRaisesRegex(RuntimeError, "not supported")
                        if refused
                        else contextlib.nullcontext()
                    ),
                ):
                    layer = self._kt_layer(4)
                    if loaded is not None:
                        layer.loaded_intermediate_size = loaded
                    layer.quant_method.process_weights_after_loading(layer)
                self.assertEqual(widths, [720 if loaded is None else loaded])
                self.assertEqual(repack.call_count, int(not refused))

    def test_the_wrapper_calls_a_method_without_the_flag_as_before(self):
        """Every other GPU method takes one argument; the flag must not reach it."""
        gpu_method = _NoFlagMoEMethod()
        layer = torch.nn.Module()
        with (
            _kt_kernel(),
            get_parallel().override(tp_size=1, tp_rank=0),
        ):
            wrapper = KTEPWrapperMethod(gpu_method, _kt_config())
            wrapper.process_weights_after_loading(layer, dummy_weights=True)
            wrapper.process_weights_after_loading(layer)
        self.assertEqual(gpu_method.calls, [layer, layer])

    def test_a_wrapped_online_dummy_load_still_checks_its_own_width(self):
        """The online method ignores the flag: its dummy load keeps the logical width."""
        for tp_size, fits in ((2, True), (4, False)):
            with self.subTest(tp_size=tp_size):
                widths, gate = _recording_gate()
                with (
                    _kt_runtime(tp_size, tp_rank=1),
                    mock.patch.object(
                        marlin_utils, "check_moe_marlin_supports_layer", gate
                    ),
                    mock.patch.object(
                        marlin_utils_fp4, "prepare_moe_mxfp4_layer_for_marlin"
                    ) as repack,
                    (
                        contextlib.nullcontext()
                        if fits
                        else self.assertRaisesRegex(RuntimeError, "not supported")
                    ),
                ):
                    layer = self._kt_layer(tp_size, online=True)
                    self.assertIsInstance(
                        layer.quant_method.gpu_method, Mxfp4OnlineMoEMethod
                    )
                    self._dummy_load(layer)
                self.assertEqual(widths, [GPT_OSS_INTERMEDIATE // tp_size])
                self.assertEqual(repack.call_count, int(fits))

    def test_a_loaded_size_still_takes_precedence(self):
        # The whole-block loader writes whole 32-element blocks, so its size is
        # the one the repack pads against when it is known.
        # The padded width (768) alone would pass, so a rejected 730 shows the
        # loader-recorded width is the one checked.
        _, layer = self._marlin_layer(4)
        for loaded, admitted in ((736, True), (730, False)):
            with self.subTest(loaded=loaded):
                layer.loaded_intermediate_size = loaded
                self.assertEqual(
                    check_moe_marlin_supports_layer(
                        layer,
                        MXFP4_BLOCK,
                        allow_tile_padding=True,
                        has_w13_bias=True,
                        padded_intermediate_size=768,
                    ),
                    admitted,
                )


if __name__ == "__main__":
    unittest.main()
