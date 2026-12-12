"""CPU unit tests for which method runs serialized ModelOpt NVFP4 linear and MoE
layers on SM90.

With --fp4-gemm-backend and --moe-runner-backend left at auto, Hopper runs them
on Humming as W4A16 (FP4 weights, 16-bit activations). An explicit backend, an
all-to-all MoE backend, an excluded layer and every other GPU keep the ModelOpt
methods. The device and server flags are stubbed so the tests stay on CPU.
"""

import itertools
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from humming.schema import HummingInputSchema  # noqa: E402
from humming.schema.modelopt import (  # noqa: E402
    ModeloptNvfp4InputSchema,
    ModeloptNvfp4WeightSchema,
)

from sglang.srt.layers.linear import LinearBase  # noqa: E402
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE  # noqa: E402
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig  # noqa: E402
from sglang.srt.layers.moe.utils import MoeRunnerBackend  # noqa: E402
from sglang.srt.layers.quantization import modelopt_quant  # noqa: E402
from sglang.srt.layers.quantization.humming import (  # noqa: E402
    HummingLayerQuantizationConfig,
    HummingLinearMethod,
    HummingMoEMethod,
)
from sglang.srt.layers.quantization.modelopt_quant import (  # noqa: E402
    ModelOptFp4Config,
    ModelOptMixedPrecisionConfig,
)
from sglang.srt.layers.quantization.unquant import (  # noqa: E402
    UnquantizedLinearMethod,
)
from sglang.srt.model_executor.weight_checker_comparator import (  # noqa: E402
    select_comparable_weight,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@contextmanager
def _gpu(
    capability=(9, 0),
    fp4_gemm="auto",
    moe=MoeRunnerBackend.AUTO,
    a2a="none",
    paged_experts=False,
    kt_weight_path=None,
    tp_size=1,
    pp_size=1,
    deterministic=False,
    lora_target_modules=None,
    lora_paths=None,
    uno_lora_path=None,
):
    """A worker on a GPU of ``capability`` with the given GEMM, MoE runner and
    all-to-all backends. The ModelOpt methods are replaced by mocks, so a test
    sees which class the config picked without building it. LoRA is on when
    ``lora_target_modules`` or ``lora_paths`` is given, and UNO speculative
    decoding when ``uno_lora_path`` is."""
    modelopt_quant._lora_target_names.cache_clear()
    exec_flags = SimpleNamespace(
        kernel=SimpleNamespace(fp4_gemm_runner_backend=fp4_gemm),
        moe=SimpleNamespace(
            enable_paged_experts=paged_experts, kt_weight_path=kt_weight_path
        ),
        deterministic=SimpleNamespace(enable_deterministic_inference=deterministic),
    )
    with (
        mock.patch.object(modelopt_quant, "is_cuda", return_value=True),
        mock.patch.object(
            modelopt_quant, "_worker_device_capability", return_value=capability
        ),
        mock.patch.object(
            modelopt_quant.torch.cuda, "get_device_capability", return_value=capability
        ),
        mock.patch.object(modelopt_quant, "get_exec", return_value=exec_flags),
        mock.patch.object(
            modelopt_quant,
            "get_parallel",
            return_value=SimpleNamespace(tp_size=tp_size, pp_size=pp_size),
        ),
        mock.patch.object(
            modelopt_quant,
            "get_lora",
            return_value=SimpleNamespace(
                enable_lora=lora_target_modules is not None or bool(lora_paths),
                lora_target_modules=lora_target_modules,
                lora_paths=lora_paths,
            ),
        ),
        mock.patch.object(
            modelopt_quant,
            "get_spec",
            return_value=SimpleNamespace(
                speculative_algorithm="UNO" if uno_lora_path else None,
                uno_lora_path=uno_lora_path,
            ),
        ),
        mock.patch.object(modelopt_quant, "get_moe_runner_backend", return_value=moe),
        mock.patch.object(
            modelopt_quant,
            "get_moe_a2a_backend",
            return_value=SimpleNamespace(is_none=lambda: a2a == "none"),
        ),
        mock.patch.object(modelopt_quant, "ModelOptFp4LinearMethod") as linear,
        mock.patch.object(modelopt_quant, "ModelOptNvFp4A16LinearMethod") as linear_a16,
        mock.patch.object(modelopt_quant, "ModelOptNvFp4FusedMoEMethod") as moe_method,
    ):
        yield SimpleNamespace(linear=linear, linear_a16=linear_a16, moe=moe_method)


def _linear():
    return mock.MagicMock(spec=LinearBase)


def _moe(**runner_config):
    """A FusedMoE layer whose runner config sets ``runner_config``."""
    layer = mock.MagicMock(spec=FusedMoE)
    layer.moe_runner_config = MoeRunnerConfig(**runner_config)
    return layer


def _fp4_config(is_w4a16=False, exclude_modules=(), is_awq=False):
    config = ModelOptFp4Config(
        is_checkpoint_nvfp4_serialized=True,
        group_size=16,
        exclude_modules=list(exclude_modules),
        use_per_token_activation=False,
        is_awq=is_awq,
    )
    config.is_w4a16 = is_w4a16
    # The model loader sets the model's mapping before building its layers.
    config.packed_modules_mapping = {}
    return config


def _mixed_config():
    config = ModelOptMixedPrecisionConfig.from_config(
        {
            "quant_algo": "MIXED_PRECISION",
            "quantized_layers": {
                "model.layers.0.mlp.experts": {
                    "quant_algo": "W4A16_NVFP4",
                    "group_size": 16,
                },
                "model.layers.0.self_attn.o_proj": {"quant_algo": "FP8"},
                "model.layers.1.mlp.experts": {"quant_algo": "NVFP4", "group_size": 16},
                "model.layers.1.self_attn.o_proj": {
                    "quant_algo": "NVFP4",
                    "group_size": 16,
                },
            },
        }
    )
    config.packed_modules_mapping = {}
    return config


class TestModelOptNvFp4Sm90Humming(CustomTestCase):
    def assert_humming_w4a16(self, method, cls, has_input_scale):
        self.assertIsInstance(method, cls)
        self.assertIsInstance(method.weight_schema, ModeloptNvfp4WeightSchema)
        if has_input_scale:
            # The checkpoint's input_scale loads, then 16-bit activations run.
            self.assertIsInstance(method.input_schema, ModeloptNvfp4InputSchema)
            self.assertIsInstance(method.force_input_schema, HummingInputSchema)
            self.assertIsNone(method.force_input_schema.a_dtype)
        else:
            self.assertIsInstance(method.input_schema, HummingInputSchema)
            self.assertIsNone(method.input_schema.a_dtype)
            self.assertIsNone(method.force_input_schema)

    def test_auto_on_sm90_runs_linear_and_moe_on_humming_w4a16(self):
        for is_w4a16 in (False, True):
            with self.subTest(w4a16=is_w4a16), _gpu() as modelopt:
                config = _fp4_config(is_w4a16)
                linear = config.get_quant_method(_linear(), "model.layers.0.mlp")
                moe = config.get_quant_method(_moe(), "model.layers.0.mlp.experts")
                self.assert_humming_w4a16(
                    linear, HummingLinearMethod, has_input_scale=not is_w4a16
                )
                self.assert_humming_w4a16(
                    moe, HummingMoEMethod, has_input_scale=not is_w4a16
                )
                modelopt.linear.assert_not_called()
                modelopt.linear_a16.assert_not_called()
                modelopt.moe.assert_not_called()

    def test_explicit_backends_keep_the_modelopt_methods(self):
        with _gpu(fp4_gemm="marlin", moe=MoeRunnerBackend.MARLIN) as modelopt:
            config = _fp4_config()
            linear = config.get_quant_method(_linear(), "model.layers.0.mlp")
            moe = config.get_quant_method(_moe(), "model.layers.0.mlp.experts")
        self.assertIs(linear, modelopt.linear.return_value)
        self.assertIs(moe, modelopt.moe.return_value)

    def test_each_backend_is_its_own_choice(self):
        """An explicit MoE runner keeps MoE on ModelOpt and still runs the dense
        layers on Humming, and the other way round."""
        with _gpu(moe=MoeRunnerBackend.MARLIN) as modelopt:
            config = _fp4_config()
            linear = config.get_quant_method(_linear(), "model.layers.0.mlp")
            moe = config.get_quant_method(_moe(), "model.layers.0.mlp.experts")
        self.assertIsInstance(linear, HummingLinearMethod)
        self.assertIs(moe, modelopt.moe.return_value)
        with _gpu(fp4_gemm="marlin") as modelopt:
            config = _fp4_config()
            linear = config.get_quant_method(_linear(), "model.layers.0.mlp")
            moe = config.get_quant_method(_moe(), "model.layers.0.mlp.experts")
        self.assertIs(linear, modelopt.linear.return_value)
        self.assertIsInstance(moe, HummingMoEMethod)

    def test_a2a_moe_keeps_the_modelopt_method(self):
        with _gpu(a2a="deepep") as modelopt:
            moe = _fp4_config().get_quant_method(_moe(), "model.layers.0.mlp.experts")
        self.assertIs(moe, modelopt.moe.return_value)

    def test_moe_humming_cannot_run_keeps_the_modelopt_method(self):
        """Non-gated ReLU2 experts (Nemotron-H), paged experts and KT CPU experts."""
        for name, layer, flags in (
            ("relu2", _moe(activation="relu2", is_gated=False), {}),
            ("paged experts", _moe(), {"paged_experts": True}),
            ("kt", _moe(), {"kt_weight_path": "/kt"}),
        ):
            with self.subTest(name), _gpu(**flags) as modelopt:
                moe = _fp4_config().get_quant_method(
                    layer, "model.layers.0.mlp.experts"
                )
                self.assertIs(moe, modelopt.moe.return_value)

    def test_moe_options_humming_does_not_apply_keep_the_modelopt_method(self):
        """Each MoE runner option the Humming runner never reads. Llama 4 applies
        the router weight on the input, gpt-oss and others clamp or scale
        gemm1, and no_combine leaves the top-k sum to the caller."""
        for field, value in (
            ("apply_router_weight_on_input", True),
            ("no_combine", True),
            ("no_combine_keep_router_weight", True),
            ("gemm1_alpha", 1.702),
            ("gemm1_beta", 1.0),
            ("gemm1_clamp_limit", 7.0),
            ("swiglu_limit", 7.0),
            ("use_tp_all_gather_activation", True),
            ("silu_mul_keep_fp32", True),
            ("num_fused_shared_experts", 1),
            ("activation", "relu2"),
            ("is_gated", False),
        ):
            with self.subTest(field), _gpu() as modelopt:
                moe = _fp4_config().get_quant_method(
                    _moe(**{field: value}), "model.layers.0.mlp.experts"
                )
                self.assertIs(moe, modelopt.moe.return_value)

    def test_awq_linears_keep_the_modelopt_method(self):
        """Humming does not apply NVFP4_AWQ's per-input-channel pre-quant scale."""
        with _gpu() as modelopt:
            linear = _fp4_config(is_awq=True).get_quant_method(
                _linear(), "model.layers.0.mlp"
            )
        self.assertIs(linear, modelopt.linear.return_value)

    def test_tensor_parallel_keeps_the_modelopt_methods(self):
        with _gpu(tp_size=2) as modelopt:
            config = _fp4_config()
            linear = config.get_quant_method(_linear(), "model.layers.0.mlp")
            moe = config.get_quant_method(_moe(), "model.layers.0.mlp.experts")
        self.assertIs(linear, modelopt.linear.return_value)
        self.assertIs(moe, modelopt.moe.return_value)

    def test_deterministic_inference_keeps_the_modelopt_methods(self):
        """Humming's tile and stream-K split follow the batch size, so
        batch-invariant mode keeps Marlin."""
        with _gpu(deterministic=True) as modelopt:
            config = _fp4_config()
            linear = config.get_quant_method(_linear(), "model.layers.0.mlp")
            moe = config.get_quant_method(_moe(), "model.layers.0.mlp.experts")
        self.assertIs(linear, modelopt.linear.return_value)
        self.assertIs(moe, modelopt.moe.return_value)

    def test_pipeline_parallel_keeps_the_modelopt_methods(self):
        with _gpu(pp_size=2) as modelopt:
            config = _fp4_config()
            linear = config.get_quant_method(_linear(), "model.layers.0.mlp")
            moe = config.get_quant_method(_moe(), "model.layers.0.mlp.experts")
        self.assertIs(linear, modelopt.linear.return_value)
        self.assertIs(moe, modelopt.moe.return_value)

    def test_lora_wrapped_linear_layers_keep_the_modelopt_methods(self):
        """LoRA over Humming's linear layers is unmeasured, so the linear
        layers LoRAManager wraps keep ModelOpt. Linear layers its targets leave
        unwrapped stay on Humming."""
        cases = (
            ({"q_proj", "o_proj"}, "model.layers.0.self_attn.qkv_proj", True),
            ({"q_proj", "o_proj"}, "model.layers.0.self_attn.o_proj", True),
            ({"q_proj", "o_proj"}, "model.layers.0.mlp.gate_up_proj", False),
            ({"q_proj", "o_proj"}, "model.layers.0.mlp.down_proj", False),
            ({"gate_proj", "up_proj"}, "model.layers.0.mlp.gate_up_proj", True),
            ({"gate_proj", "up_proj"}, "model.layers.0.mlp.down_proj", False),
            ({"gate_up_proj", "down_proj"}, "model.layers.0.self_attn.o_proj", False),
            ({"gate_up_proj", "down_proj"}, "model.layers.0.mlp.down_proj", True),
            ({"mlp.down_proj"}, "model.layers.0.mlp.down_proj", True),
            ({"all"}, "model.layers.0.self_attn.o_proj", True),
            ({"q_proj", "o_proj"}, "", True),
        )
        for targets, prefix, wrapped in cases:
            for is_w4a16 in (False, True):
                with (
                    self.subTest(
                        targets=sorted(targets), prefix=prefix, w4a16=is_w4a16
                    ),
                    _gpu(lora_target_modules=targets) as modelopt,
                ):
                    config = _fp4_config(is_w4a16)
                    linear = config.get_quant_method(_linear(), prefix)
                    dense = modelopt.linear_a16 if is_w4a16 else modelopt.linear
                    if wrapped:
                        self.assertIs(linear, dense.return_value)
                    else:
                        self.assertIsInstance(linear, HummingLinearMethod)

    def test_lora_on_the_experts_keeps_the_modelopt_moe_method(self):
        """FusedMoEWithLoRA wraps the experts when the targets hold both
        gate_up_proj and down_proj, or all, or name the experts layer, and reads the ModelOpt method's
        Marlin quant info, so those experts keep ModelOpt. Targets that leave
        the experts unwrapped keep them on Humming."""
        cases = (
            ({"q_proj", "o_proj"}, False),
            ({"q_proj", "k_proj", "v_proj", "o_proj"}, False),
            ({"gate_up_proj"}, False),
            ({"down_proj"}, False),
            ({"gate_proj", "up_proj", "down_proj"}, True),
            ({"gate_up_proj", "down_proj"}, True),
            ({"q_proj", "gate_up_proj", "down_proj"}, True),
            ({"experts"}, True),
            ({"mlp.experts"}, True),
            ({"all"}, True),
        )
        for targets, wrapped in cases:
            for is_w4a16 in (False, True):
                with (
                    self.subTest(targets=sorted(targets), w4a16=is_w4a16),
                    _gpu(lora_target_modules=targets) as modelopt,
                ):
                    config = _fp4_config(is_w4a16)
                    moe = config.get_quant_method(_moe(), "model.layers.0.mlp.experts")
                    if wrapped:
                        self.assertIs(moe, modelopt.moe.return_value)
                    else:
                        self.assertIsInstance(moe, HummingMoEMethod)

    def test_lora_adapter_targets_decide_the_moe_method(self):
        """Without --lora-target-modules, the adapters' own targets decide, as
        the LoRA manager unions them. all-linear covers the experts."""
        configs = {
            "/a/attn": {"target_modules": ["q_proj", "o_proj"]},
            "/a/experts": {"target_modules": ["gate_proj", "up_proj", "down_proj"]},
            "/a/all": {"target_modules": "all-linear"},
        }
        cases = (
            (["/a/attn"], False),
            (["attn=/a/attn"], False),
            ([{"lora_name": "attn", "lora_path": "/a/attn"}], False),
            (["/a/experts"], True),
            (["/a/attn", "/a/experts"], True),
            (["/a/all"], True),
        )
        for paths, wrapped in cases:
            with (
                self.subTest(paths=str(paths)),
                mock.patch(
                    "sglang.srt.lora.lora_config.load_adapter_config",
                    side_effect=configs.__getitem__,
                ),
                _gpu(lora_paths=paths) as modelopt,
            ):
                moe = _fp4_config().get_quant_method(
                    _moe(), "model.layers.0.mlp.experts"
                )
                if wrapped:
                    self.assertIs(moe, modelopt.moe.return_value)
                else:
                    self.assertIsInstance(moe, HummingMoEMethod)

    def test_uno_draft_adapter_counts_as_lora(self):
        """UNO wraps the target model's layers with its draft adapter through
        its own LoRAManager, without --enable-lora: the layers that adapter
        targets keep ModelOpt, and the rest stay on Humming."""
        configs = {
            "/u/attn": {"target_modules": ["q_proj", "o_proj"]},
            "/u/experts": {"target_modules": ["gate_proj", "up_proj", "down_proj"]},
        }
        for path, wrapped in (("/u/attn", False), ("/u/experts", True)):
            with (
                self.subTest(path=path),
                mock.patch(
                    "sglang.srt.lora.lora_config.load_adapter_config",
                    side_effect=configs.__getitem__,
                ),
                _gpu(uno_lora_path=path) as modelopt,
            ):
                config = _fp4_config()
                o_proj = config.get_quant_method(
                    _linear(), "model.layers.0.self_attn.o_proj"
                )
                down_proj = config.get_quant_method(
                    _linear(), "model.layers.0.mlp.down_proj"
                )
                moe = config.get_quant_method(_moe(), "model.layers.0.mlp.experts")
                if wrapped:
                    self.assertIsInstance(o_proj, HummingLinearMethod)
                    self.assertIs(down_proj, modelopt.linear.return_value)
                else:
                    self.assertIs(o_proj, modelopt.linear.return_value)
                    self.assertIsInstance(down_proj, HummingLinearMethod)
                if wrapped:
                    self.assertIs(moe, modelopt.moe.return_value)
                else:
                    self.assertIsInstance(moe, HummingMoEMethod)

    def test_unreadable_targets_or_prefix_keep_the_modelopt_moe_method(self):
        """Targets LoRAManager refuses (a PEFT regex string) and an experts
        layer without a prefix to match keep ModelOpt, so a wrap is never
        missed and LoRAManager still reports its own error."""
        with (
            mock.patch(
                "sglang.srt.lora.lora_config.load_adapter_config",
                return_value={"target_modules": r".*\.(q|o)_proj"},
            ),
            _gpu(lora_paths=["/a/regex"]) as modelopt,
        ):
            moe = _fp4_config().get_quant_method(_moe(), "model.layers.0.mlp.experts")
            self.assertIs(moe, modelopt.moe.return_value)
        with _gpu(lora_target_modules={"q_proj", "o_proj"}) as modelopt:
            moe = _fp4_config().get_quant_method(_moe(), "")
            self.assertIs(moe, modelopt.moe.return_value)

    def test_selection_matrix(self):
        """Every combination of GPU, layout, LoRA, deterministic mode and
        backend flags, for each config that routes NVFP4 layers here. Humming
        runs exactly where one SM90 GPU serves the model with auto backends
        and without deterministic inference, each layer only while no LoRA
        target covers it."""
        layers = (
            (
                "nvfp4",
                _fp4_config,
                "model.layers.0.mlp.down_proj",
                "model.layers.0.mlp.experts",
            ),
            (
                "w4a16",
                lambda: _fp4_config(is_w4a16=True),
                "model.layers.0.mlp.down_proj",
                "model.layers.0.mlp.experts",
            ),
            (
                "mixed nvfp4",
                _mixed_config,
                "model.layers.1.self_attn.o_proj",
                "model.layers.1.mlp.experts",
            ),
            ("mixed w4a16", _mixed_config, None, "model.layers.0.mlp.experts"),
        )
        for capability, tp, pp, lora, det, a2a, fp4, moe_backend in itertools.product(
            ((9, 0), (8, 0), (10, 0)),
            (1, 2),
            (1, 2),
            (None, "attention", "experts"),
            (False, True),
            ("none", "deepep"),
            ("auto", "marlin"),
            (MoeRunnerBackend.AUTO, MoeRunnerBackend.MARLIN),
        ):
            on = capability == (9, 0) and tp == 1 and pp == 1 and not det
            linear_on = on and fp4 == "auto" and lora != "experts"
            expect_moe = (
                on and moe_backend.is_auto() and a2a == "none" and lora != "experts"
            )
            flags = dict(
                capability=capability,
                tp_size=tp,
                pp_size=pp,
                lora_target_modules={
                    None: None,
                    "attention": {"q_proj", "o_proj"},
                    "experts": {"all"},
                }[lora],
                deterministic=det,
                a2a=a2a,
                fp4_gemm=fp4,
                moe=moe_backend,
            )
            for name, make, linear_prefix, moe_prefix in layers:
                with self.subTest(name, **{k: str(v) for k, v in flags.items()}):
                    with _gpu(**flags):
                        config = make()
                        moe = config.get_quant_method(_moe(), moe_prefix)
                        linear = linear_prefix and config.get_quant_method(
                            _linear(), linear_prefix
                        )
                    self.assertEqual(isinstance(moe, HummingMoEMethod), expect_moe)
                    if linear_prefix:
                        # The attention adapter wraps o_proj but not down_proj.
                        expect_linear = linear_on and not (
                            lora == "attention" and linear_prefix.endswith("o_proj")
                        )
                        self.assertEqual(
                            isinstance(linear, HummingLinearMethod), expect_linear
                        )

    def test_other_gpus_keep_the_modelopt_methods(self):
        for capability in ((8, 0), (8, 9), (10, 0), (12, 0)):
            with self.subTest(capability=capability), _gpu(capability) as modelopt:
                config = _fp4_config()
                linear = config.get_quant_method(_linear(), "model.layers.0.mlp")
                moe = config.get_quant_method(_moe(), "model.layers.0.mlp.experts")
                self.assertIs(linear, modelopt.linear.return_value)
                self.assertIs(moe, modelopt.moe.return_value)

    def test_excluded_layers_stay_unquantized(self):
        with _gpu():
            config = _fp4_config(exclude_modules=["lm_head", "model.layers.0.mlp.gate"])
            gate = config.get_quant_method(_linear(), "model.layers.0.mlp.gate")
        self.assertIsInstance(gate, UnquantizedLinearMethod)

    def test_mixed_precision_routes_only_its_nvfp4_layers(self):
        with _gpu():
            config = _mixed_config()
            w4a16_moe = config.get_quant_method(_moe(), "model.layers.0.mlp.experts")
            nvfp4_moe = config.get_quant_method(_moe(), "model.layers.1.mlp.experts")
            nvfp4_linear = config.get_quant_method(
                _linear(), "model.layers.1.self_attn.o_proj"
            )
            fp8_linear = config.get_quant_method(
                _linear(), "model.layers.0.self_attn.o_proj"
            )
        self.assert_humming_w4a16(w4a16_moe, HummingMoEMethod, has_input_scale=False)
        self.assert_humming_w4a16(nvfp4_moe, HummingMoEMethod, has_input_scale=True)
        self.assert_humming_w4a16(
            nvfp4_linear, HummingLinearMethod, has_input_scale=True
        )
        self.assertIsInstance(fp8_linear, modelopt_quant.ModelOptFp8LinearMethod)

    def test_weight_checker_treats_routed_layers_like_modelopt(self):
        # Each routed layer gets the weight checker's answer for the ModelOpt
        # method it replaces: NVFP4 MoE and W4A4 linear methods raise, the
        # W4A16_NVFP4 linear method compares raw.
        def answer(method):
            try:
                return select_comparable_weight(method)
            except NotImplementedError:
                return NotImplementedError

        def bare(cls):
            return cls.__new__(cls)

        modelopt = {
            (False, "linear"): bare(modelopt_quant.ModelOptFp4LinearMethod),
            (True, "linear"): bare(modelopt_quant.ModelOptNvFp4A16LinearMethod),
            (False, "moe"): bare(modelopt_quant.ModelOptNvFp4FusedMoEMethod),
            (True, "moe"): bare(modelopt_quant.ModelOptNvFp4FusedMoEMethod),
        }
        for is_w4a16 in (False, True):
            with _gpu():
                config = _fp4_config(is_w4a16)
                routed = {
                    "linear": config.get_quant_method(_linear(), "model.layers.0.mlp"),
                    "moe": config.get_quant_method(
                        _moe(), "model.layers.0.mlp.experts"
                    ),
                }
            for kind, method in routed.items():
                with self.subTest(w4a16=is_w4a16, layer=kind):
                    self.assertIsInstance(
                        method, (HummingLinearMethod, HummingMoEMethod)
                    )
                    self.assertIs(answer(method), answer(modelopt[is_w4a16, kind]))
        # Main compares the W4A16_NVFP4 linear method raw, so that case is real.
        self.assertIsNone(answer(modelopt[True, "linear"]))
        # Humming layers from any other config keep main's raw compare.
        for cls in (HummingLinearMethod, HummingMoEMethod):
            other = mock.MagicMock(spec=cls)
            other.quant_config = HummingLayerQuantizationConfig.__new__(
                HummingLayerQuantizationConfig
            )
            self.assertIsNone(select_comparable_weight(other))


if __name__ == "__main__":
    unittest.main()
