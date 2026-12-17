"""The resolved linear-attention backends of a GDN model name the kernels that
run: the resolver substitutes Triton where the chosen kernel cannot run on the
device, and GDNKernelDispatcher builds exactly what it is given."""

import sys
import types
import unittest
from unittest import mock
from unittest.mock import patch

import torch

from sglang.srt.configs.model_execution import ModelExecutionConfig, ModelRole
from sglang.srt.layers.attention.linear import gdn_backend
from sglang.srt.layers.attention.linear.gdn_backend import (
    GDNAttnBackend,
    GDNKernelDispatcher,
)
from sglang.srt.layers.attention.linear.kernels import gdn_flashinfer
from sglang.srt.layers.attention.linear.kernels.gdn_triton import TritonGDNKernel
from sglang.srt.layers.attention.linear.selection import (
    GDN_ATTN_BACKEND_CLASS,
    LinearAttnFamily,
    LinearAttnLaunch,
    LinearAttnModelFacts,
    LinearAttnPlatformFacts,
    backend_builds_gdn_dispatcher,
    cutedsl_gdn_prefill_supported,
    flashinfer_gdn_verify_supported,
    select_linear_attn_backends,
)
from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend as B
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

GDN = LinearAttnModelFacts(
    family=LinearAttnFamily.GDN,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    state_dtype=torch.bfloat16,
)
GDN_FP32 = LinearAttnModelFacts(
    family=LinearAttnFamily.GDN,
    linear_key_head_dim=128,
    linear_value_head_dim=128,
    state_dtype=torch.float32,
)
# A registered model whose backend is GDNAttnBackend.
REGISTERED_GDN = LinearAttnModelFacts(
    family=LinearAttnFamily.OTHER,
    registered_gdn_backend=True,
    state_dtype=torch.bfloat16,
)
REGISTERED_GDN_FP32 = LinearAttnModelFacts(
    family=LinearAttnFamily.OTHER,
    registered_gdn_backend=True,
    state_dtype=torch.float32,
)
KDA = LinearAttnModelFacts(family=LinearAttnFamily.KDA)
OTHER = LinearAttnModelFacts(family=LinearAttnFamily.OTHER)


def cuda(capability):
    return LinearAttnPlatformFacts(
        is_cuda=True,
        is_npu=False,
        device_capability=capability,
        cuda_version="13.0",
        # Keeps the FlashInfer prefill auto-default out of these cases.
        flashinfer_gdn_prefill_available=lambda: False,
    )


def not_cuda(*, is_npu=False):
    return LinearAttnPlatformFacts(
        is_cuda=False,
        is_npu=is_npu,
        device_capability=None,
        cuda_version=None,
        flashinfer_gdn_prefill_available=lambda: False,
    )


SM90, SM100, SM120 = cuda((9, 0)), cuda((10, 0)), cuda((12, 0))
HIP, NPU = not_cuda(), not_cuda(is_npu=True)


def launch(**flags):
    fields = dict(
        backend="triton",
        decode_backend=None,
        prefill_backend=None,
        verify_backend=None,
        deterministic_inference=False,
        chunked_prefill_size=8192,
        dynamic_chunking=False,
        two_batch_overlap=False,
        full_prefill_cuda_graph=False,
    )
    fields.update(flags)
    return LinearAttnLaunch(**fields)


def resolve(platform, model=GDN, **flags):
    backends = select_linear_attn_backends(
        launch=launch(**flags), model=model, platform=platform
    )
    return backends.decode, backends.prefill, backends.verify


# (flags, platform, the decode / prefill / verify kernels a GDN model runs).
# Each row is what GDNKernelDispatcher ran for these flags before the resolver
# decided the substitutions, so the table also pins that nothing else moved.
GDN_TABLE = (
    ({}, SM90, (B.TRITON, B.TRITON, B.TRITON)),
    ({}, SM100, (B.TRITON, B.TRITON, B.TRITON)),
    ({}, HIP, (B.TRITON, B.TRITON, B.TRITON)),
    ({}, NPU, (B.TRITON, B.TRITON, B.TRITON)),
    # CuTe DSL prefill runs on SM10x only.
    ({"backend": "cutedsl"}, SM90, (B.CUTEDSL, B.TRITON, B.TRITON)),
    ({"backend": "cutedsl"}, SM100, (B.CUTEDSL, B.CUTEDSL, B.TRITON)),
    ({"backend": "cutedsl"}, SM120, (B.CUTEDSL, B.TRITON, B.TRITON)),
    ({"prefill_backend": "cutedsl"}, SM90, (B.TRITON, B.TRITON, B.TRITON)),
    # Off CUDA the dispatcher refuses CuTe DSL; nothing is substituted.
    ({"backend": "cutedsl"}, HIP, (B.CUTEDSL, B.CUTEDSL, B.TRITON)),
    # An unset verify follows a FlashInfer decode where FlashInfer can verify
    # (SM90 needs float32 state; SM100 needs bfloat16 state).
    ({"decode_backend": "flashinfer"}, SM90, (B.FLASHINFER, B.TRITON, B.TRITON)),
    ({"decode_backend": "flashinfer"}, SM100, (B.FLASHINFER, B.TRITON, B.FLASHINFER)),
    ({"decode_backend": "flashinfer"}, SM120, (B.FLASHINFER, B.TRITON, B.TRITON)),
    (
        {"decode_backend": "flashinfer", "verify_backend": "triton"},
        SM100,
        (B.FLASHINFER, B.TRITON, B.TRITON),
    ),
    (
        {"backend": "flashinfer"},
        SM90,
        (B.FLASHINFER, B.FLASHINFER, B.TRITON),
    ),
    # A FlashInfer prefill alone does not change an unset verify.
    ({"prefill_backend": "flashinfer"}, SM90, (B.TRITON, B.FLASHINFER, B.TRITON)),
    # A FlashInfer verify reuses the decode or prefill FlashInfer kernel when supported.
    (
        {"prefill_backend": "flashinfer", "verify_backend": "flashinfer"},
        SM90,
        (B.TRITON, B.FLASHINFER, B.TRITON),
    ),
    (
        {"prefill_backend": "flashinfer", "verify_backend": "flashinfer"},
        SM100,
        (B.TRITON, B.FLASHINFER, B.FLASHINFER),
    ),
    (
        {"prefill_backend": "flashinfer", "verify_backend": "flashinfer"},
        SM120,
        (B.TRITON, B.FLASHINFER, B.TRITON),
    ),
    ({"verify_backend": "flashinfer"}, SM90, (B.TRITON, B.TRITON, B.TRITON)),
    # A verify choice with no GDN verify kernel of its own.
    (
        {"backend": "cutedsl", "verify_backend": "cutedsl"},
        SM100,
        (B.CUTEDSL, B.CUTEDSL, B.TRITON),
    ),
    (
        {"decode_backend": "flashinfer", "verify_backend": "cutedsl"},
        SM100,
        (B.FLASHINFER, B.TRITON, B.FLASHINFER),
    ),
    ({"verify_backend": "aiter"}, HIP, (B.TRITON, B.TRITON, B.AITER)),
    ({"backend": "intel_xpu"}, HIP, (B.INTEL_XPU, B.INTEL_XPU, B.INTEL_XPU)),
    ({"verify_backend": "intel_xpu"}, HIP, (B.TRITON, B.TRITON, B.INTEL_XPU)),
)


def _platform_name(platform):
    if not platform.is_cuda:
        return "npu" if platform.is_npu else "not cuda"
    return "sm%d%d" % platform.device_capability


class TestGDNKernelResolution(CustomTestCase):
    def test_gdn_models_resolve_to_the_kernels_that_run(self):
        for flags, platform, expected in GDN_TABLE:
            for model in (GDN, REGISTERED_GDN):
                with self.subTest(
                    flags=flags, platform=_platform_name(platform), model=model
                ):
                    self.assertEqual(resolve(platform, model, **flags), expected)

    def test_flashinfer_verify_follows_ssm_state_dtype(self):
        cases = (
            (
                {"decode_backend": "flashinfer"},
                SM90,
                (B.FLASHINFER, B.TRITON, B.FLASHINFER),
                False,
            ),
            (
                {"backend": "flashinfer"},
                SM90,
                (B.FLASHINFER, B.FLASHINFER, B.FLASHINFER),
                False,
            ),
            (
                {"prefill_backend": "flashinfer", "verify_backend": "flashinfer"},
                SM90,
                (B.TRITON, B.FLASHINFER, B.FLASHINFER),
                False,
            ),
            (
                {"decode_backend": "flashinfer"},
                SM100,
                (B.FLASHINFER, B.TRITON, B.TRITON),
                True,
            ),
            (
                {"backend": "flashinfer"},
                SM100,
                (B.FLASHINFER, B.FLASHINFER, B.TRITON),
                True,
            ),
            (
                {"prefill_backend": "flashinfer", "verify_backend": "flashinfer"},
                SM100,
                (B.TRITON, B.FLASHINFER, B.TRITON),
                True,
            ),
        )
        for flags, platform, expected, substituted in cases:
            for model in (GDN_FP32, REGISTERED_GDN_FP32):
                with self.subTest(
                    flags=flags, platform=_platform_name(platform), model=model
                ):
                    backends = select_linear_attn_backends(
                        launch=launch(**flags), model=model, platform=platform
                    )
                    self.assertEqual(
                        (backends.decode, backends.prefill, backends.verify), expected
                    )
                    self.assertIs(backends.verify_substituted, substituted)

    def test_other_families_keep_the_flags(self):
        # KDA and non-GDN mixers have their own dispatchers.
        for model in (KDA, OTHER):
            with self.subTest(family=model.family):
                self.assertEqual(
                    resolve(SM90, model, backend="cutedsl", verify_backend="cutedsl"),
                    (B.CUTEDSL, B.CUTEDSL, B.CUTEDSL),
                )
                self.assertEqual(
                    resolve(SM120, model, decode_backend="flashinfer"),
                    (B.FLASHINFER, B.TRITON, B.FLASHINFER),
                )

    def test_kernel_support_matches_the_resolver(self):
        cases = {
            (9, 0): (False, True, True, False, False),
            (10, 0): (True, True, False, True, False),
            (10, 3): (True, True, False, True, False),
            (12, 0): (False, False, False, False, False),
            (8, 9): (False, False, False, False, False),
            None: (False, False, False, False, False),
        }
        for capability, (
            prefill,
            verify_any,
            verify_fp32,
            verify_bf16,
            verify_fp16,
        ) in cases.items():
            with self.subTest(capability=capability):
                self.assertIs(cutedsl_gdn_prefill_supported(capability), prefill)
                self.assertIs(flashinfer_gdn_verify_supported(capability), verify_any)
                self.assertIs(
                    flashinfer_gdn_verify_supported(capability, torch.float32),
                    verify_fp32,
                )
                self.assertIs(
                    flashinfer_gdn_verify_supported(capability, torch.bfloat16),
                    verify_bf16,
                )
                self.assertIs(
                    flashinfer_gdn_verify_supported(capability, torch.float16),
                    verify_fp16,
                )

    def test_registered_gdn_backend_is_named_by_its_class(self):
        self.assertEqual(
            GDN_ATTN_BACKEND_CLASS,
            f"{GDNAttnBackend.__module__}.{GDNAttnBackend.__qualname__}",
        )

    def test_registered_subclass_keeps_the_substitutions_unless_it_owns_the_dispatcher(
        self,
    ):
        # An out-of-tree model may register a GDNAttnBackend subclass. One that
        # keeps the dispatcher factory builds the kernels this resolver
        # chooses; one that overrides it owns its kernels and its validation.
        self.assertTrue(backend_builds_gdn_dispatcher(GDN_ATTN_BACKEND_CLASS))
        self.assertTrue(
            backend_builds_gdn_dispatcher(
                f"{__name__}.{_InheritingGDNBackend.__qualname__}"
            )
        )
        self.assertFalse(
            backend_builds_gdn_dispatcher(
                f"{__name__}.{_OwnDispatcherGDNBackend.__qualname__}"
            )
        )
        self.assertFalse(
            backend_builds_gdn_dispatcher(
                "sglang.srt.layers.attention.linear.kda_backend.KDAAttnBackend"
            )
        )
        # The inheriting subclass resolves like GDNAttnBackend itself: a
        # cutedsl prefill the GPU cannot run becomes Triton.
        backends = select_linear_attn_backends(
            launch=launch(backend="cutedsl"),
            model=REGISTERED_GDN,
            platform=SM90,
        )
        self.assertIs(backends.prefill, B.TRITON)

    def test_platform_replacement_backend_decides_the_substitutions(self):
        """An out-of-tree platform can replace GDNAttnBackend. A replacement
        with its own dispatcher gets the launch's choices as they are; one that
        keeps the dispatcher gets the substitutions."""
        from sglang.srt.configs.qwen3_next import Qwen3NextConfig
        from sglang.srt.layers.attention import attention_registry
        from sglang.srt.layers.attention.linear.selection import (
            linear_attn_model_facts,
        )

        config = Qwen3NextConfig()
        model_config = types.SimpleNamespace(
            hf_config=config,
            hf_text_config=config,
            linear_attn_registry_result=None,
            is_draft_model=False,
        )
        platform = types.SimpleNamespace(
            is_out_of_tree=lambda: True, get_dispatch_key_name=lambda: "vendor"
        )
        cases = (
            (_PlatformGDNBackend, False, B.CUSTOM),
            (_PlatformInheritingGDNBackend, True, B.TRITON),
            # A factory function is taken to own its dispatcher.
            (lambda runner: _PlatformInheritingGDNBackend(runner), False, B.CUSTOM),
        )
        for factory, runs_gdn_kernels, verify in cases:
            with (
                self.subTest(getattr(factory, "__name__", "factory")),
                mock.patch.dict(
                    attention_registry.OOT_LINEAR_ATTENTION_BACKENDS, clear=True
                ),
                mock.patch("sglang.srt.platforms.current_platform", platform),
            ):
                attention_registry.register_oot_linear_attention_backend(
                    GDN_ATTN_BACKEND_CLASS, factory, "vendor"
                )
                facts = linear_attn_model_facts(
                    model_config, state_dtype_of=lambda: torch.float32
                )
                self.assertIs(facts.family, LinearAttnFamily.GDN)
                self.assertIs(facts.runs_gdn_kernels, runs_gdn_kernels)
                backends = select_linear_attn_backends(
                    launch=launch(verify_backend="custom"), model=facts, platform=SM90
                )
                self.assertIs(backends.verify, verify)
                self.assertIs(backends.verify_substituted, runs_gdn_kernels)
                # The backend the runner builds is the one the facts describe.
                runner = object()
                backend = attention_registry._create_linear_attention_backend(
                    runner, GDNAttnBackend
                )
                self.assertIs(backend.runner, runner)
                self.assertIsNot(type(backend), GDNAttnBackend)

        # Without a replacement the model keeps the substitutions.
        facts = linear_attn_model_facts(
            model_config, state_dtype_of=lambda: torch.float32
        )
        self.assertTrue(facts.runs_gdn_kernels)

    def test_models_that_build_gdn_attention_run_gdn_kernels(self):
        from sglang.srt.configs.gigachat35 import GigaChat35Config
        from sglang.srt.configs.lfm3 import Lfm3Config
        from sglang.srt.configs.linear_attn_model_registry import (
            get_linear_attn_config,
        )
        from sglang.srt.configs.qwen3_next import Qwen3NextConfig
        from sglang.srt.layers.attention.linear.selection import (
            linear_attn_model_facts,
        )

        cases = (
            (Qwen3NextConfig, LinearAttnFamily.GDN, True),
            # Registered with GDNAttnBackend: GDN kernels, no GDN auto-default.
            (GigaChat35Config, LinearAttnFamily.OTHER, True),
            # Registered with Mamba2AttnBackend.
            (Lfm3Config, LinearAttnFamily.OTHER, False),
        )
        for config_class, family, runs_gdn_kernels in cases:
            with self.subTest(config_class.__name__):
                config = config_class()
                # The fields of ModelConfig that the facts read.
                model_config = types.SimpleNamespace(
                    hf_config=config,
                    hf_text_config=config,
                    linear_attn_registry_result=get_linear_attn_config(config),
                    is_draft_model=False,
                )
                facts = linear_attn_model_facts(
                    model_config, state_dtype_of=lambda: torch.float32
                )
                self.assertIs(facts.family, family)
                self.assertIs(facts.runs_gdn_kernels, runs_gdn_kernels)
                self.assertEqual(
                    facts.state_dtype, torch.float32 if runs_gdn_kernels else None
                )

    def test_registered_gdn_execution_config_resolves_actual_pool_dtype(self):
        """Registered GDN models (in-tree, plain external, and ``config_view``)
        resolve their actual ``mamba2_cache_params`` pool dtype and agree with
        ``_check_runner_linear_attn_facts``."""
        from transformers.configuration_utils import PretrainedConfig

        from sglang.srt.configs import linear_attn_model_registry as registry
        from sglang.srt.configs.gigachat35 import GigaChat35Config
        from sglang.srt.configs.mamba_utils import (
            Mamba2CacheParams,
            Mamba2StateShape,
            mamba2_state_dtype,
        )
        from sglang.srt.configs.model_execution import resolve_model_execution_configs
        from sglang.srt.configs.shared_experts import SharedExpertsConfig
        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.attention_registry import (
            _check_runner_linear_attn_facts,
        )
        from sglang.srt.runtime_context import get_context, get_model, get_parallel

        def _make_shape():
            return Mamba2StateShape.create(
                tp_world_size=get_parallel().attn_tp_size,
                intermediate_size=512,
                n_groups=4,
                num_heads=4,
                head_dim=128,
                state_size=128,
                conv_kernel=4,
            )

        class _DefaultPoolGDNConfig(PretrainedConfig):
            model_type = "default_pool_gdn_test"

            def __init__(self, mamba_ssm_dtype="bfloat16", **kwargs):
                self.mamba_ssm_dtype = mamba_ssm_dtype
                self.num_attention_heads = 4
                super().__init__(architectures=["DefaultPoolGDNForCausalLM"], **kwargs)

            @property
            def mamba2_cache_params(self):
                return Mamba2CacheParams(shape=_make_shape(), layers=[0])

        class _ViewBaseConfig(PretrainedConfig):
            model_type = "view_gdn_test"

            def __init__(self, mamba_ssm_dtype="bfloat16", **kwargs):
                self.mamba_ssm_dtype = mamba_ssm_dtype
                self.num_attention_heads = 4
                super().__init__(architectures=["ViewGDNForCausalLM"], **kwargs)

        class _CheckpointView:
            def __init__(self, inner):
                self.text_config = inner

            @property
            def mamba2_cache_params(self):
                return Mamba2CacheParams(
                    shape=_make_shape(),
                    layers=[0],
                    dtype=mamba2_state_dtype(self.text_config),
                )

        def _runner(model_config, pool_dtype):
            part = types.SimpleNamespace(
                mamba_cache=types.SimpleNamespace(
                    temporal=types.SimpleNamespace(dtype=pool_dtype)
                )
            )
            return types.SimpleNamespace(
                model_role=ModelRole.TARGET,
                model_config=model_config,
                token_to_kv_pool=types.SimpleNamespace(
                    layer_router=types.SimpleNamespace(part_view=lambda _part: part)
                ),
            )

        extra_specs = [
            registry.LinearAttnModelSpec(
                config_class=_DefaultPoolGDNConfig,
                backend_class_name=GDN_ATTN_BACKEND_CLASS,
            ),
            registry.LinearAttnModelSpec(
                config_class=_ViewBaseConfig,
                backend_class_name=GDN_ATTN_BACKEND_CLASS,
                config_view=_CheckpointView,
            ),
        ]
        cases = (
            (
                "gigachat35 bf16 checkpoint",
                lambda: GigaChat35Config(
                    num_hidden_layers=4, mamba_ssm_dtype="bfloat16"
                ),
                torch.bfloat16,
                B.TRITON,
                True,
            ),
            (
                "plain registered default fp32 pool",
                lambda: _DefaultPoolGDNConfig(mamba_ssm_dtype="bfloat16"),
                torch.float32,
                B.FLASHINFER,
                False,
            ),
            (
                "config_view bf16 pool",
                lambda: _ViewBaseConfig(mamba_ssm_dtype="bfloat16"),
                torch.bfloat16,
                B.TRITON,
                True,
            ),
        )

        with (
            get_context().override_server_args(linear_attn_decode_backend="flashinfer"),
            envs.SGLANG_MAMBA_SSM_DTYPE.override(None),
            mock.patch.object(
                registry,
                "_LINEAR_ATTN_MODEL_REGISTRY",
                [*registry._LINEAR_ATTN_MODEL_REGISTRY, *extra_specs],
            ),
            mock.patch.object(LinearAttnPlatformFacts, "probe", return_value=SM90),
            mock.patch(
                "sglang.srt.configs.model_execution.resolve_role_shared_experts",
                return_value=SharedExpertsConfig(),
            ),
            mock.patch("sglang.srt.utils.is_cuda", return_value=True),
        ):
            for label, make_cfg, expected_dtype, expected_verify, substituted in cases:
                with self.subTest(case=label):
                    hf_config = make_cfg()
                    model_config = types.SimpleNamespace(
                        hf_config=hf_config,
                        hf_text_config=hf_config,
                        linear_attn_registry_result=registry.get_linear_attn_config(
                            hf_config
                        ),
                        is_draft_model=False,
                        quantization=None,
                    )
                    table = resolve_model_execution_configs(
                        {ModelRole.TARGET: model_config}
                    )
                    entry = table[ModelRole.TARGET]
                    self.assertEqual(
                        entry.linear_attn_facts.state_dtype, expected_dtype
                    )
                    self.assertIs(entry.linear_attn_backends.verify, expected_verify)
                    self.assertIs(
                        entry.linear_attn_backends.verify_substituted, substituted
                    )
                    with get_model().override(execution_configs=table):
                        _check_runner_linear_attn_facts(
                            _runner(model_config, expected_dtype)
                        )
                        wrong_dtype = (
                            torch.float32
                            if expected_dtype == torch.bfloat16
                            else torch.bfloat16
                        )
                        with self.assertRaisesRegex(
                            RuntimeError, "SSM state pool holds"
                        ):
                            _check_runner_linear_attn_facts(
                                _runner(model_config, wrong_dtype)
                            )


class _InheritingGDNBackend(GDNAttnBackend):
    pass


class _OwnDispatcherGDNBackend(GDNAttnBackend):
    def _create_kernel_dispatcher(self, backends):
        raise NotImplementedError


class _PlatformGDNBackend(GDNAttnBackend):
    """A platform's replacement backend with its own kernels."""

    def __init__(self, runner):
        self.runner = runner

    def _create_kernel_dispatcher(self, backends):
        raise NotImplementedError


class _PlatformInheritingGDNBackend(GDNAttnBackend):
    def __init__(self, runner):
        self.runner = runner


class _FakeCuteDSLKernel:
    """Stands in for the CuTe DSL kernel, which needs a CUDA toolchain."""

    capability = None

    def __init__(self):
        self.supports_prefill = cutedsl_gdn_prefill_supported(self.capability)


class _FakeFlashInferKernel:
    """Stands in for the FlashInfer kernel, which needs a GPU."""

    capability = None

    def __init__(self, ssm_state_dtype=None):
        self.supports_target_verify = flashinfer_gdn_verify_supported(
            self.capability, ssm_state_dtype
        )


def build_dispatcher(capability, decode, prefill, verify, *, ssm_state_dtype=None):
    """GDNKernelDispatcher on a CUDA GPU of ``capability``, with stand-ins for
    the kernels that need one."""
    cutedsl = types.ModuleType("gdn_cutedsl")
    cutedsl.CuteDSLGDNKernel = type(
        "CuteDSLGDNKernel", (_FakeCuteDSLKernel,), {"capability": capability}
    )
    flashinfer = type(
        "FlashInferGDNKernel", (_FakeFlashInferKernel,), {"capability": capability}
    )
    with (
        patch.dict(
            sys.modules,
            {"sglang.srt.layers.attention.linear.kernels.gdn_cutedsl": cutedsl},
        ),
        patch.object(gdn_flashinfer, "FlashInferGDNKernel", flashinfer),
        patch.object(gdn_backend, "is_cuda", return_value=True),
    ):
        return GDNKernelDispatcher(
            decode, prefill, verify, ssm_state_dtype=ssm_state_dtype
        )


def kernel_backend(kernel):
    if isinstance(kernel, TritonGDNKernel):
        return B.TRITON
    if isinstance(kernel, _FakeCuteDSLKernel):
        return B.CUTEDSL
    if isinstance(kernel, _FakeFlashInferKernel):
        return B.FLASHINFER
    raise AssertionError(f"unexpected kernel {kernel!r}")


class TestGDNKernelDispatcher(CustomTestCase):
    def test_builds_the_resolved_kernels(self):
        for flags, platform, expected in GDN_TABLE:
            if not platform.is_cuda:
                continue
            with self.subTest(flags=flags, platform=_platform_name(platform)):
                dispatcher = build_dispatcher(
                    platform.device_capability,
                    *resolve(platform, **flags),
                    ssm_state_dtype=GDN.state_dtype,
                )
                self.assertEqual(
                    tuple(
                        kernel_backend(kernel)
                        for kernel in (
                            dispatcher.decode_kernel,
                            dispatcher.extend_kernel,
                            dispatcher.verify_kernel,
                        )
                    ),
                    expected,
                )
                self.assertIs(
                    dispatcher.verify_kernel_is_flashinfer,
                    expected[2] is B.FLASHINFER,
                )

        # SM90 with float32 state keeps FlashInfer verify.
        dispatcher = build_dispatcher(
            SM90.device_capability,
            *resolve(SM90, GDN_FP32, decode_backend="flashinfer"),
            ssm_state_dtype=GDN_FP32.state_dtype,
        )
        self.assertIs(kernel_backend(dispatcher.verify_kernel), B.FLASHINFER)
        self.assertTrue(dispatcher.verify_kernel_is_flashinfer)

    def test_raises_on_a_choice_it_cannot_run(self):
        cases = (
            ("cutedsl prefill on SM90", (9, 0), (B.CUTEDSL, B.CUTEDSL, B.TRITON), None),
            (
                "flashinfer verify on SM120",
                (12, 0),
                (B.FLASHINFER, B.TRITON, B.FLASHINFER),
                None,
            ),
            (
                "flashinfer verify on SM90 with bf16 state",
                (9, 0),
                (B.FLASHINFER, B.TRITON, B.FLASHINFER),
                torch.bfloat16,
            ),
            (
                "flashinfer verify on SM100 with fp32 state",
                (10, 0),
                (B.FLASHINFER, B.TRITON, B.FLASHINFER),
                torch.float32,
            ),
            (
                "flashinfer verify without a FlashInfer kernel",
                (9, 0),
                (B.TRITON, B.TRITON, B.FLASHINFER),
                torch.float32,
            ),
            ("cutedsl verify", (10, 0), (B.CUTEDSL, B.CUTEDSL, B.CUTEDSL), None),
        )
        for name, capability, backends, ssm_state_dtype in cases:
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    build_dispatcher(
                        capability, *backends, ssm_state_dtype=ssm_state_dtype
                    )


class TestLosslessVerifyDefault(CustomTestCase):
    """Tuple replay needs an explicit Triton verify and a supported chain."""

    @staticmethod
    def _resolve(
        *,
        gdn=True,
        spec=True,
        ragged="static",
        platform=None,
        capability=(9, 0),
        model=GDN,
        **fields,
    ):
        from sglang.srt import runtime_context as rc
        from sglang.srt.environ import envs
        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator

        fake = types.SimpleNamespace(
            hybrid_gdn_config=object() if gdn else None,
            spec_algorithm=types.SimpleNamespace(is_none=lambda: not spec),
        )
        args = dict(speculative_eagle_topk=1, speculative_num_draft_tokens=4)
        args.update(fields)
        platform = platform or dict(is_cuda=True, is_hip=False)
        with (
            rc.get_context().override_server_args(**args),
            rc.override_platform(**platform),
            envs.SGLANG_RAGGED_VERIFY_MODE.override(ragged),
        ):
            backends = select_linear_attn_backends(
                launch=LinearAttnLaunch.from_published(),
                model=model,
                platform=cuda(capability) if platform["is_cuda"] else not_cuda(),
            )
            rc.install_model_execution_configs(
                {ModelRole.TARGET: ModelExecutionConfig(linear_attn_backends=backends)}
            )
            enabled = KVCacheConfigurator._linear_lossless_verify_enabled(fake)
            return enabled, backends.verify_substituted

    def test_on_for_linear_chain_triton_verify(self):
        for name, kwargs in (
            ("default", {}),
            ("ROCm", dict(platform=dict(is_cuda=False, is_hip=True))),
            # An explicit Triton verify wins over a FlashInfer decode.
            (
                "explicit triton",
                dict(
                    linear_attn_decode_backend="flashinfer",
                    linear_attn_verify_backend="triton",
                ),
            ),
        ):
            with self.subTest(name):
                enabled, substituted = self._resolve(**kwargs)
                self.assertTrue(enabled)
                self.assertFalse(substituted)

    def test_off_where_unsupported(self):
        for name, kwargs, substituted in (
            ("no speculative decoding", dict(spec=False), None),
            ("not GDN", dict(gdn=False), None),
            ("other platform", dict(platform=dict(is_cuda=False, is_hip=False)), None),
            ("tree verify", dict(speculative_eagle_topk=4), None),
            ("replayssm", dict(enable_linear_replayssm=True), None),
            ("replayssm spec", dict(enable_linear_replayssm_spec=True), None),
            (
                "flashinfer decode on SM100 bf16",
                dict(linear_attn_decode_backend="flashinfer", capability=(10, 0)),
                False,
            ),
            (
                "flashinfer decode on SM90 fp32",
                dict(
                    linear_attn_decode_backend="flashinfer",
                    capability=(9, 0),
                    model=GDN_FP32,
                ),
                False,
            ),
            (
                "flashinfer verify on SM100 bf16",
                dict(
                    linear_attn_decode_backend="flashinfer",
                    linear_attn_verify_backend="flashinfer",
                    capability=(10, 0),
                ),
                False,
            ),
            (
                "flashinfer verify on SM90 fp32",
                dict(
                    linear_attn_decode_backend="flashinfer",
                    linear_attn_verify_backend="flashinfer",
                    capability=(9, 0),
                    model=GDN_FP32,
                ),
                False,
            ),
            # A substituted Triton verify keeps the snapshots.
            (
                "triton in place of flashinfer verify on SM90 bf16",
                dict(linear_attn_decode_backend="flashinfer", capability=(9, 0)),
                True,
            ),
            (
                "triton in place of flashinfer verify",
                dict(linear_attn_verify_backend="flashinfer"),
                True,
            ),
            (
                "triton in place of flashinfer verify, no kernel on the GPU",
                dict(linear_attn_decode_backend="flashinfer", capability=(12, 0)),
                True,
            ),
            ("unified memory", dict(enable_unified_memory=True), None),
            ("ragged verify", dict(ragged="compact"), None),
            ("amd monokernel", dict(enable_amd_monokernel=True), None),
        ):
            with self.subTest(name):
                enabled, actual_substituted = self._resolve(**kwargs)
                self.assertFalse(enabled)
                if substituted is not None:
                    self.assertIs(actual_substituted, substituted)


if __name__ == "__main__":
    unittest.main()
