"""SAIL backend fallbacks preserve gates, replay buffers and plugin contracts."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch, sentinel

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context, override_platform
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=10, suite="extra-test-1-gpu-ppu")


class TestSailBackendFallbacks(CustomTestCase):
    def setUp(self):
        self.enterContext(get_context().override_server_args())

    def test_kda_packed_decode_keeps_lower_bound_and_replay_on_triton(self):
        from sglang.srt.hardware_backend.sail.attention.kda_triton import (
            SailTritonKDAKernel,
        )
        from sglang.srt.hardware_backend.sail.kernels import kda as sail_kda
        from sglang.srt.layers.attention.linear.kernels.kda_triton import (
            TritonKDAKernel,
        )

        for enabled in (False, True):
            for dtype in (torch.float32, torch.bfloat16):
                for lower_bound in (None, -5.0):
                    for ring in (None, sentinel.ring):
                        with (
                            self.subTest(
                                enabled=enabled,
                                dtype=dtype,
                                lower_bound=lower_bound,
                                ring=ring,
                            ),
                            envs.SGLANG_SAIL_PLA.override(enabled),
                            patch.object(TritonKDAKernel, "packed_decode") as native,
                            patch.object(sail_kda, "packed_decode") as vendor,
                        ):
                            kwargs = dict(
                                A_log=sentinel.A_log,
                                dt_bias=sentinel.dt_bias,
                                scale=0.25,
                                ssm_states=torch.empty(1, dtype=dtype),
                                cache_indices=sentinel.slots,
                                num_v_heads=24,
                                head_v_dim=128,
                                lower_bound=lower_bound,
                                replayssm_d=ring,
                            )
                            actual = SailTritonKDAKernel().packed_decode(
                                sentinel.qkv, sentinel.a, sentinel.b, **kwargs
                            )
                            self.assertIs(actual, native.return_value)
                            native.assert_called_once_with(
                                sentinel.qkv, sentinel.a, sentinel.b, **kwargs
                            )
                            vendor.assert_not_called()

    def test_gdn_verify_tuple_buffers_keep_triton_and_all_arguments(self):
        from sglang.srt.hardware_backend.sail.attention.gdn_triton import (
            SailTritonGDNKernel,
        )
        from sglang.srt.hardware_backend.sail.kernels import kda as sail_kda
        from sglang.srt.layers.attention.linear.kernels.gdn_triton import (
            TritonGDNKernel,
        )

        names = ("u_states_buffer", "k_states_buffer", "g_states_buffer")
        for buffers in ((), *[(name,) for name in names], names):
            with (
                self.subTest(buffers=buffers),
                patch.object(sail_kda, "recurrent_update_supported", return_value=True),
                patch.object(sail_kda, "recurrent_update") as vendor,
                patch.object(TritonGDNKernel, "target_verify") as native,
            ):
                args = (
                    sentinel.A_log,
                    sentinel.dt_bias,
                    sentinel.q,
                    sentinel.k,
                    sentinel.v,
                    sentinel.a,
                    sentinel.b,
                )
                kwargs = dict(
                    ssm_states=torch.empty(1, dtype=torch.float32),
                    cache_indices=sentinel.slots,
                    query_start_loc=sentinel.offsets,
                    intermediate_states_buffer=sentinel.states,
                    intermediate_state_indices=sentinel.indices,
                    cache_steps=4,
                    retrieve_parent_token=None,
                    **{
                        name: sentinel.tuples if name in buffers else None
                        for name in names
                    },
                )
                actual = SailTritonGDNKernel().target_verify(*args, **kwargs)
                if buffers:
                    self.assertIs(actual, native.return_value)
                    native.assert_called_once_with(*args, **kwargs)
                    vendor.assert_not_called()
                else:
                    self.assertIs(actual, vendor.return_value)
                    native.assert_not_called()
                    self.assertFalse(vendor.call_args.kwargs["is_kda"])

    def test_recurrent_pla_preserves_gate_mode_and_parameter_dtypes(self):
        from sglang.srt.hardware_backend.sail.kernels import kda as sail_kda

        for is_kda in (False, True):
            for verify in (False, True):
                for lower_bound in (None, -5.0):
                    for param_dtype in (torch.float32, torch.bfloat16):
                        with self.subTest(
                            is_kda=is_kda,
                            verify=verify,
                            lower_bound=lower_bound,
                            param_dtype=param_dtype,
                        ):
                            q = torch.empty(1, 1, 1, 128, dtype=torch.bfloat16)
                            a_log = torch.full((1,), 0.125, dtype=param_dtype)
                            dt_bias = torch.full(
                                (128 if is_kda else 1,), 0.25, dtype=param_dtype
                            )
                            before = (a_log.clone(), dt_bias.clone())
                            vendor = Mock(return_value=sentinel.output)
                            with patch.object(
                                sail_kda, "_load_decode", return_value=(vendor, Mock())
                            ):
                                actual = sail_kda.recurrent_update(
                                    a_log,
                                    sentinel.a,
                                    dt_bias,
                                    1.0,
                                    20.0,
                                    q,
                                    sentinel.k,
                                    sentinel.v,
                                    sentinel.b,
                                    sentinel.state,
                                    sentinel.slots,
                                    is_kda=is_kda,
                                    lower_bound=lower_bound,
                                    disable_state_update=verify,
                                    intermediate_states_buffer=sentinel.cache
                                    if verify
                                    else None,
                                    intermediate_state_indices=sentinel.indices
                                    if verify
                                    else None,
                                    cache_steps=3 if verify else None,
                                    retrieve_parent_token=sentinel.parent
                                    if verify
                                    else None,
                                )
                            self.assertIs(actual, sentinel.output)
                            args = vendor.call_args.args
                            self.assertEqual(
                                args[0].dtype, param_dtype if verify else q.dtype
                            )
                            self.assertEqual(
                                args[2].dtype,
                                torch.float32 if is_kda and verify else q.dtype,
                            )
                            self.assertEqual(args[14], is_kda)
                            self.assertEqual(args[15], verify)
                            self.assertEqual(args[20], lower_bound if is_kda else None)
                            if verify:
                                self.assertIs(args[16], sentinel.cache)
                                self.assertIs(args[17], sentinel.indices)
                                self.assertEqual(args[18], 3)
                                self.assertIs(args[19], sentinel.parent)
                            torch.testing.assert_close(a_log, before[0], atol=0, rtol=0)
                            torch.testing.assert_close(
                                dt_bias, before[1], atol=0, rtol=0
                            )

    def test_kda_recurrent_bias_dtype_follows_the_native_token_layout(self):
        from sglang.srt.hardware_backend.sail.kernels import kda as sail_kda

        for shape, offsets, expected_dtype in (
            ((2, 1), None, torch.bfloat16),
            ((1, 2), torch.tensor([0, 1, 2]), torch.bfloat16),
            ((1, 4), torch.tensor([0, 2, 4]), torch.float32),
            ((1, 2), None, torch.float32),
            ((1, 2), torch.tensor([0, 1, 2, 2]), torch.float32),
        ):
            with self.subTest(shape=shape, offsets=offsets):
                q = torch.empty(*shape, 1, 128, dtype=torch.bfloat16)
                vendor = Mock()
                with patch.object(
                    sail_kda, "_load_decode", return_value=(vendor, Mock())
                ):
                    sail_kda.recurrent_update(
                        torch.zeros(1),
                        sentinel.a,
                        torch.zeros(128),
                        1.0,
                        20.0,
                        q,
                        q,
                        q,
                        sentinel.b,
                        sentinel.state,
                        sentinel.slots,
                        cu_seqlens=offsets,
                        is_kda=True,
                    )
                self.assertEqual(vendor.call_args.args[2].dtype, expected_dtype)
                self.assertIsNone(vendor.call_args.args[20])

    def test_gdn_packed_pla_casts_gate_parameters_at_the_abi_boundary(self):
        from sglang.srt.hardware_backend.sail.kernels import kda as sail_kda

        for activation_dtype in (torch.float16, torch.bfloat16):
            for param_dtype in (torch.float32, activation_dtype):
                with self.subTest(
                    activation_dtype=activation_dtype, param_dtype=param_dtype
                ):
                    qkv = torch.empty(2, 384, dtype=activation_dtype)
                    a = torch.empty(2, 1, dtype=activation_dtype)
                    a_log = torch.full((1,), 0.12345, dtype=param_dtype)
                    dt_bias = torch.full((1,), 0.23456, dtype=param_dtype)
                    before = (a_log.clone(), dt_bias.clone())
                    vendor = Mock(return_value=sentinel.output)
                    with patch.object(
                        sail_kda, "_load_decode", return_value=(Mock(), vendor)
                    ):
                        actual, state = sail_kda.packed_decode(
                            qkv,
                            a,
                            sentinel.b,
                            a_log,
                            dt_bias,
                            0.25,
                            sentinel.state,
                            sentinel.out,
                            sentinel.slots,
                        )
                    self.assertIs(actual, sentinel.output)
                    self.assertIs(state, sentinel.state)
                    args = vendor.call_args.args
                    torch.testing.assert_close(
                        args[3], a_log.to(activation_dtype), atol=0, rtol=0
                    )
                    torch.testing.assert_close(
                        args[4], dt_bias.to(activation_dtype), atol=0, rtol=0
                    )
                    self.assertEqual(args[7], 0.25)
                    self.assertTrue(args[11])
                    self.assertIsNone(args[12])
                    self.assertFalse(args[13])
                    torch.testing.assert_close(a_log, before[0], atol=0, rtol=0)
                    torch.testing.assert_close(dt_bias, before[1], atol=0, rtol=0)

    def test_linear_attention_plugin_uses_the_model_spec_class_name(self):
        from sglang.srt.hardware_backend.sail.attention import kda_backend
        from sglang.srt.layers.attention import attention_registry as registry
        from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
        from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend

        platform = SimpleNamespace(
            is_out_of_tree=lambda: True, get_dispatch_key_name=lambda: "test-plugin"
        )
        for base in (GDNAttnBackend, KDAAttnBackend):
            for registered in (False, True):
                vendor, plugin = Mock(), Mock()
                name = f"{base.__module__}.{base.__qualname__}"
                table = {"test-plugin": {name: plugin}} if registered else {}
                with (
                    self.subTest(base=name, registered=registered),
                    patch.object(registry, "_is_sail", True),
                    patch.dict(
                        registry.OOT_LINEAR_ATTENTION_BACKENDS, table, clear=True
                    ),
                    patch("sglang.srt.platforms.current_platform", platform),
                    patch.object(
                        kda_backend, "get_linear_attention_backend", return_value=vendor
                    ),
                ):
                    actual = registry._create_linear_attention_backend(
                        sentinel.runner, base
                    )
                    selected, unused = (
                        (plugin, vendor) if registered else (vendor, plugin)
                    )
                    self.assertIs(actual, selected.return_value)
                    selected.assert_called_once_with(sentinel.runner)
                    unused.assert_not_called()

    def test_mamba_strategy_sees_the_sail_fa3_decode_fallback(self):
        from sglang.srt.arg_groups import model_hook, overrides, platform_hook
        from sglang.srt.arg_groups.model_override_base import resolving_view

        model = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["KimiK3ForConditionalGeneration"])
        )
        for sail in (False, True):
            args = SimpleNamespace(
                model_path="test-kimi-k3",
                attention_backend="fa3",
                prefill_attention_backend=None,
                decode_attention_backend=None,
                speculative_draft_attention_backend=None,
                page_size=1,
                speculative_algorithm=None,
                speculative_attention_mode="decode",
                cuda_graph_config=None,
                disable_chunked_prefix_cache=False,
                disable_radix_cache=False,
                mamba_radix_cache_strategy="auto",
                disable_overlap_schedule=True,
                linear_attn_backend="triton",
                uses_mamba_radix_cache=False,
                decode_state_free_radix_default=False,
            )
            with (
                self.subTest(sail=sail),
                override_platform(is_sail=sail, is_xpu=False),
                patch.object(model_hook, "model_config_of", return_value=model),
                patch.object(overrides, "model_config_of", return_value=model),
                patch.object(platform_hook, "model_config_of", return_value=model),
                patch.object(platform_hook, "use_mla_backend", return_value=True),
                patch(
                    "sglang.srt.arg_groups.mamba_hook.validate_mamba_extra_buffer"
                ) as extra,
                patch(
                    "sglang.srt.arg_groups.mamba_hook.validate_mamba_no_buffer"
                ) as no_buffer,
            ):
                overrides.run_post_process_pass(
                    args, platform_hook._sail_fa3_qv_fallbacks
                )
                model_hook.handle_mamba_radix_cache(args, model.hf_config)
                view = resolving_view(args)
                self.assertEqual(
                    view.mamba_radix_cache_strategy,
                    "extra_buffer" if sail else "no_buffer",
                )
                self.assertEqual(
                    view.decode_attention_backend, "flashmla" if sail else None
                )
                if sail:
                    extra.assert_called_once()
                    no_buffer.assert_not_called()
                    overrides.run_post_process_pass(
                        args, overrides._mla_backend_page_constraints
                    )
                    model_hook.handle_mamba_radix_cache(args, model.hf_config)
                    self.assertEqual(resolving_view(args).page_size, 64)
                    self.assertEqual(
                        resolving_view(args).mamba_radix_cache_strategy, "extra_buffer"
                    )
                else:
                    no_buffer.assert_called_once()
                    extra.assert_not_called()

    def test_fp8_disabled_dense_never_calls_the_sail_helper(self):
        from sglang.srt.layers.quantization import fp8_utils as fp8

        for jit, dense in ((False, False), (False, True), (True, False)):
            with (
                self.subTest(jit=jit, dense=dense),
                patch.object(fp8.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", jit),
                envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(dense),
                patch.object(
                    fp8,
                    "_sail_channelwise_fp8_linear",
                    side_effect=AssertionError("disabled SAIL helper"),
                ) as helper,
                patch.object(fp8, "gemm_nt_f8f8bf16") as gemm,
                patch.object(
                    fp8, "_apply_fallback_scaled_mm", return_value=sentinel.output
                ) as fallback,
            ):
                actual = fp8.apply_fp8_linear(
                    torch.ones(2, 4).to(torch.float8_e4m3fn),
                    torch.ones(4, 8).to(torch.float8_e4m3fn),
                    torch.ones(8, 1),
                    torch.ones(2, 1),
                    cutlass_fp8_supported=False,
                    pad_output=False,
                )
                self.assertIs(actual, sentinel.output)
                helper.assert_not_called()
                gemm.assert_not_called()
                fallback.assert_called_once()

    def test_fp8_channelwise_dense_requires_unpadded_row_scales(self):
        from sglang.srt.hardware_backend.sail.quantization import fp8 as sail_fp8
        from sglang.srt.layers.quantization import fp8_utils as fp8

        weight = torch.ones(4, 8).to(torch.float8_e4m3fn)
        weight_scale = torch.ones(8, 1)
        for shape, scale in (
            ((2, 3, 4), torch.ones(6)),
            ((2, 3, 4), torch.ones(())),
            ((1, 4), torch.ones(())),
        ):
            with (
                self.subTest(shape=shape, scale_shape=scale.shape),
                patch.object(
                    fp8,
                    "_sail_channelwise_fp8_linear",
                    sail_fp8.try_channelwise_fp8_linear,
                ),
                patch.object(fp8.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
                envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True),
                patch.object(sail_fp8, "get_device_sm", return_value=90),
                patch.object(fp8, "gemm_nt_f8f8bf16") as gemm,
                patch.object(fp8, "_apply_fallback_scaled_mm") as fallback,
            ):
                x = torch.ones(shape).to(torch.float8_e4m3fn)
                fallback.return_value = torch.zeros(*shape[:-1], 8, dtype=torch.float16)
                gemm.side_effect = lambda *args: args[-1].fill_(2)
                actual = fp8.apply_fp8_linear(
                    x,
                    weight,
                    weight_scale,
                    scale,
                    cutlass_fp8_supported=False,
                    pad_output=False,
                    pre_quant_output_dtype=torch.float16,
                )
                self.assertEqual(actual.shape, (*shape[:-1], 8))
                self.assertEqual(actual.dtype, torch.float16)
                if scale.numel() == x.numel() // 4:
                    gemm.assert_called_once()
                    self.assertEqual(gemm.call_args.args[-1].shape, (x.numel() // 4, 8))
                    self.assertEqual(gemm.call_args.args[1].shape, (x.numel() // 4, 1))
                    fallback.assert_not_called()
                else:
                    gemm.assert_not_called()
                    fallback.assert_called_once()
        with (
            patch.object(
                fp8, "_sail_channelwise_fp8_linear", sail_fp8.try_channelwise_fp8_linear
            ),
            patch.object(fp8.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
            envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True),
            patch.object(sail_fp8, "get_device_sm", return_value=90),
            patch.object(
                fp8,
                "scaled_fp8_quant",
                return_value=(
                    torch.ones(17, 4).to(torch.float8_e4m3fn),
                    torch.ones(17, 1),
                ),
            ),
            patch.object(fp8, "gemm_nt_f8f8bf16") as gemm,
            patch.object(
                fp8, "_apply_fallback_scaled_mm", return_value=sentinel.output
            ) as fallback,
        ):
            actual = fp8.apply_fp8_linear(
                torch.ones(2, 3, 4, dtype=torch.bfloat16),
                weight,
                weight_scale,
                cutlass_fp8_supported=False,
                compressed_tensor_quant=True,
            )
            self.assertIs(actual, sentinel.output)
            gemm.assert_not_called()
            fallback.assert_called_once()

    def test_unquant_moe_bias_and_activation_guard(self):
        from sglang.srt.hardware_backend.sail.moe import deepgemm_moe as sail_moe
        from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
        from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
        from sglang.srt.layers.quantization import unquant

        for bias, gated, activation in (
            (False, True, "silu"),
            (True, True, "silu"),
            (False, False, "silu"),
            (False, True, "gelu"),
        ):
            for backend in (MoeRunnerBackend.AUTO, MoeRunnerBackend.DEEP_GEMM):
                method = object.__new__(unquant.UnquantizedFusedMoEMethod)
                method.with_bias = bias
                method.use_deep_gemm = backend.is_deep_gemm()
                method.use_flashinfer_cutlass = False
                method.use_flashinfer_trtllm_moe = False
                config = MoeRunnerConfig(activation=activation, is_gated=gated)
                unsupported = bias or not gated or activation != "silu"
                with (
                    self.subTest(
                        bias=bias, gated=gated, activation=activation, backend=backend
                    ),
                    patch.object(unquant, "is_sail", return_value=True),
                    patch.object(unquant, "_is_npu", False),
                    patch.object(unquant, "_use_aiter", False),
                    patch.object(
                        unquant.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True
                    ),
                    patch.object(
                        unquant, "get_moe_runner_backend", return_value=backend
                    ),
                    patch.object(
                        unquant, "get_moe_a2a_backend", return_value=MoeA2ABackend.NONE
                    ),
                    patch.object(
                        sail_moe, "deepgemm_moe_selected_for_auto", return_value=True
                    ),
                    patch.object(
                        sail_moe, "deepgemm_moe_selected_for_a2a", return_value=False
                    ),
                    patch.object(unquant, "MoeRunner") as runner,
                ):
                    if unsupported and backend.is_deep_gemm():
                        with self.assertRaisesRegex(
                            ValueError, "cannot run this layer"
                        ):
                            method.create_moe_runner(SimpleNamespace(), config)
                        runner.assert_not_called()
                    else:
                        method.create_moe_runner(SimpleNamespace(), config)
                        selected = (
                            MoeRunnerBackend.TRITON
                            if unsupported
                            else MoeRunnerBackend.DEEP_GEMM
                        )
                        runner.assert_called_once_with(selected, config)


class TestSailStartupContracts(CustomTestCase):
    def test_sail_defaults_preserve_explicit_opt_outs(self):
        from sglang.srt.arg_groups import platform_hook
        from sglang.srt.hardware_backend.sail.kernels import kda

        for explicitly_set in (False, True):
            with (
                self.subTest(explicitly_set=explicitly_set),
                override_platform(is_sail=True),
                envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(
                    False if explicitly_set else ""
                ),
                envs.SGLANG_SAIL_DEEPGEMM_MOE.override(False if explicitly_set else ""),
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.override(False),
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA.override(False),
                envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(True),
                envs.SGLANG_OPT_USE_FLASHINFER_MHC.override(True),
                patch.object(platform_hook, "use_mla_backend", return_value=False),
                patch.object(platform_hook.logger, "warning") as warn,
                patch.object(kda, "configure_pla") as configure,
                patch.object(
                    envs.SGLANG_SAIL_DEEPGEMM_DENSE,
                    "set",
                    wraps=envs.SGLANG_SAIL_DEEPGEMM_DENSE.set,
                ) as dense_set,
                patch.object(
                    envs.SGLANG_SAIL_DEEPGEMM_MOE,
                    "set",
                    wraps=envs.SGLANG_SAIL_DEEPGEMM_MOE.set,
                ) as moe_set,
            ):
                platform_hook.handle_sail_backends(
                    SimpleNamespace(moe_runner_backend="auto", moe_a2a_backend="none")
                )
                configure.assert_called_once_with()
                for setter in (dense_set, moe_set):
                    if explicitly_set:
                        setter.assert_not_called()
                    else:
                        setter.assert_called_once_with(True)
                self.assertEqual(
                    envs.SGLANG_SAIL_DEEPGEMM_DENSE.get(), not explicitly_set
                )
                self.assertEqual(
                    envs.SGLANG_SAIL_DEEPGEMM_MOE.get(), not explicitly_set
                )
                self.assertFalse(envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get())
                self.assertFalse(envs.SGLANG_OPT_USE_FLASHINFER_MHC.get())
                self.assertEqual(warn.call_count, 2)

    def test_non_sail_mxfp4_never_calls_the_platform_policy(self):
        from sglang.srt.hardware_backend.sail.quantization import mxfp4 as sail_mxfp4
        from sglang.srt.layers.quantization import mxfp4

        with (
            patch.object(mxfp4, "_is_sail", False),
            patch.object(mxfp4, "_is_hip", False),
            patch.object(
                sail_mxfp4,
                "make_mixed_mxfp4_config",
                side_effect=AssertionError("SAIL parser"),
            ),
            patch.object(
                sail_mxfp4,
                "resolve_mixed_mxfp4_method",
                side_effect=AssertionError("SAIL method"),
            ),
        ):
            config = mxfp4.Mxfp4Config.from_config({"quant_method": "mxfp4"})
            with self.assertRaises(NotImplementedError):
                config.get_quant_method(torch.nn.Module(), "self_attn")

    def test_mixed_mxfp4_config_keeps_sail_mapping_only(self):
        from sglang.srt.layers.quantization import mxfp4

        mapping = {"in_proj_ba": ["in_proj_b", "in_proj_a"]}
        config = {
            "quant_method": "mxfp4",
            "ignored_layers": ["in_proj_b", "in_proj_a"],
            "fp8_channelwise_layers": ["in_proj_qkv", "in_proj_z"],
            "packed_modules_mapping": mapping,
        }
        for sail in (False, True):
            with (
                self.subTest(sail=sail),
                patch.object(mxfp4, "_is_sail", sail),
                patch.object(mxfp4, "_is_hip", False),
            ):
                actual = mxfp4.Mxfp4Config.from_config(config)
                self.assertEqual(actual.packed_modules_mapping, mapping if sail else {})
                self.assertEqual(
                    actual.ignored_layers, config["ignored_layers"] if sail else None
                )
                self.assertEqual(
                    actual.fp8_channelwise_layers,
                    config["fp8_channelwise_layers"] if sail else None,
                )
        with (
            patch.object(mxfp4, "_is_sail", True),
            patch.object(mxfp4, "_is_hip", False),
        ):
            self.assertEqual(
                mxfp4.Mxfp4Config.from_config(
                    {"quant_method": "mxfp4"}
                ).packed_modules_mapping,
                {},
            )

    def test_mxfp4_non_weight_layers_keep_other_platform_behavior(self):
        from sglang.srt.layers.quantization import mxfp4

        config = mxfp4.Mxfp4Config(is_checkpoint_mxfp4_serialized=True)
        for sail in (False, True):
            with self.subTest(sail=sail), patch.object(mxfp4, "_is_sail", sail):
                if sail:
                    self.assertIsNone(
                        config.get_quant_method(torch.nn.Module(), "self_attn")
                    )
                else:
                    with self.assertRaises(NotImplementedError):
                        config.get_quant_method(torch.nn.Module(), "self_attn")

    def test_mxfp4_fused_projections_select_bf16_fp8_and_packed_methods(self):
        from sglang.srt.hardware_backend.sail.quantization import mxfp4 as sail_mxfp4
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.quantization import mxfp4, w8a8_fp8
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

        layer = object.__new__(LinearBase)
        config = mxfp4.Mxfp4Config(
            ignored_layers=["in_proj_b", "in_proj_a"],
            is_checkpoint_mxfp4_serialized=True,
            fp8_channelwise_layers=["in_proj_qkv", "in_proj_z"],
            packed_modules_mapping={
                "in_proj_ba": ["in_proj_b", "in_proj_a"],
                "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"],
            },
        )
        with (
            patch.object(mxfp4, "_is_sail", True),
            patch.object(mxfp4, "_is_hip", False),
            patch.object(
                w8a8_fp8.W8A8Fp8Config, "get_quant_method", return_value=sentinel.fp8
            ) as fp8,
            patch.object(
                sail_mxfp4, "Mxfp4LinearMethod", return_value=sentinel.packed
            ) as packed,
        ):
            self.assertIsInstance(
                config.get_quant_method(layer, "model.layers.0.in_proj_ba"),
                UnquantizedLinearMethod,
            )
            self.assertIs(
                config.get_quant_method(layer, "model.layers.0.in_proj_qkvz"),
                sentinel.fp8,
            )
            self.assertIs(
                config.get_quant_method(layer, "model.layers.0.other_proj"),
                sentinel.packed,
            )
            fp8.assert_called_once_with(layer, "model.layers.0.in_proj_qkvz")
            packed.assert_called_once_with(prefix="model.layers.0.other_proj")

    def test_mxfp4_ignored_draft_moe_preserves_bf16_on_sail_only(self):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
        from sglang.srt.layers.quantization import mxfp4, unquant

        layer = object.__new__(FusedMoE)
        for sail in (False, True):
            config = mxfp4.Mxfp4Config(
                ignored_layers=["mtp.layers.0.mlp.experts"],
                is_checkpoint_mxfp4_serialized=True,
            )
            with (
                self.subTest(sail=sail),
                patch.object(mxfp4, "_is_sail", sail),
                patch.object(
                    mxfp4, "Mxfp4MoEMethod", return_value=sentinel.packed
                ) as packed,
                patch.object(
                    unquant, "UnquantizedFusedMoEMethod", return_value=sentinel.bf16
                ) as bf16,
            ):
                actual = config.get_quant_method(
                    layer, "model.mtp.layers.0.mlp.experts"
                )
                self.assertIs(actual, sentinel.bf16 if sail else sentinel.packed)
                self.assertEqual(bf16.call_count, int(sail))
                self.assertEqual(packed.call_count, int(not sail))
                self.assertIs(
                    config.get_quant_method(layer, "model.layers.0.mlp.experts"),
                    sentinel.packed,
                )

    def test_qsa_head_alignment_preserves_cuda_and_hip(self):
        from sglang.srt.layers.attention.qsa import mqa

        for hip, sail, alignment in (
            (False, False, 8),
            (True, False, 16),
            (False, True, 16),
        ):
            with (
                self.subTest(hip=hip, sail=sail),
                patch.object(mqa, "is_hip", return_value=hip),
                patch.object(mqa, "is_sail", return_value=sail),
            ):
                for heads in (1, 4, 8, 9, 16, 24, 32):
                    self.assertEqual(
                        mqa._qsa_decode_padded_heads(heads),
                        ((heads + alignment - 1) // alignment) * alignment,
                    )

    def test_qsa_wrapper_zero_padding_preserves_sum_and_reuses_prepared_q(self):
        from sglang.srt.layers.attention.qsa import mqa

        for sail, heads, padded in (
            (False, 8, 8),
            (True, 4, 16),
            (True, 16, 16),
            (True, 24, 32),
        ):
            q = (
                (torch.arange(2 * heads * 128) % 7 - 3)
                .reshape(2, heads, 128)
                .to(torch.bfloat16)
            )
            cache = (
                (torch.arange(4 * 8 * 128) % 11 - 5)
                .reshape(4, 8, 1, 128)
                .to(torch.bfloat16)
            )
            table = torch.tensor([[0, 2], [1, 3]], dtype=torch.int32)
            lengths = torch.tensor([5, 13], dtype=torch.int32)

            def execute(q_kernel, k_kernel, pages, lens, output, scale):
                self.assertEqual(q_kernel.shape, (2, 1, padded, 128))
                torch.testing.assert_close(q_kernel[:, 0, :heads], q)
                self.assertFalse(torch.count_nonzero(q_kernel[:, 0, heads:]).item())
                if heads == padded:
                    self.assertEqual(q_kernel.data_ptr(), q.data_ptr())
                output.copy_(
                    mqa.torch_qsa_mqa_decode(
                        q_kernel[:, 0], k_kernel, pages, lens, 20, scale
                    )
                )

            factory = Mock(return_value=execute)
            with (
                self.subTest(sail=sail, heads=heads),
                patch.object(mqa, "is_sail", return_value=sail),
                patch.object(mqa, "is_hip", return_value=False),
                patch.object(mqa, "is_gfx95_supported", return_value=False),
                patch.object(mqa, "_decode_ctas_per_row", return_value=1),
                patch.object(mqa, "HAS_TILELANG", True),
                patch.object(
                    mqa, "_tilelang_qsa_mqa_decode_kernel", factory, create=True
                ),
            ):
                actual = mqa.tilelang_qsa_mqa_decode(q, cache, table, lengths, 20, 3.0)
            self.assertEqual(factory.call_args.kwargs["heads"], padded)
            torch.testing.assert_close(
                actual, mqa.torch_qsa_mqa_decode(q, cache, table, lengths, 20, 3.0)
            )

    def test_qsa_query_preparation_matches_decode_verify_and_draft_alignment(self):
        from sglang.srt.layers.attention.qsa import mqa
        from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer

        positions = torch.arange(2)
        lengths = torch.tensor([8, 16], dtype=torch.int32)
        expected = torch.zeros((2, 4), dtype=torch.int32)
        for hip, sail, padded in (
            (False, False, 8),
            (True, False, 16),
            (False, True, 16),
        ):
            for mode in ("decode", "verify", "draft", "prefill"):
                forward_mode = SimpleNamespace(
                    is_decode=lambda: mode == "decode",
                    is_target_verify=lambda: mode == "verify",
                    is_draft_extend_v2=lambda: mode == "draft",
                )

                def project(hidden, rope_positions, *, q_heads_padded, **kwargs):
                    return (
                        torch.zeros(2, q_heads_padded or 8, 128),
                        torch.zeros(2, 1, 128),
                        True,
                    )

                indexer = SimpleNamespace(
                    layer_id=0,
                    index_n_heads=8,
                    index_head_dim=128,
                    project_qk=Mock(side_effect=project),
                    update_key_state_and_compress=Mock(),
                    select_decode_tokens=Mock(return_value=expected),
                    select_prefill_tokens=Mock(return_value=expected),
                )
                metadata = SimpleNamespace(
                    decode_logical_positions=positions,
                    get_token_to_batch_idx=lambda: torch.arange(2),
                    pending_ring_slots=torch.zeros(2, dtype=torch.int64),
                    token_to_kv_pool=object(),
                    prefill_tp_layout=None,
                    is_cuda_graph=False,
                    get_decode_mqa_inputs=lambda _: (object(), object(), lengths, 20),
                    get_seqlens_int32=lambda: lengths,
                    prefill_max_row_keys=lambda _: 20,
                    get_prefill_mqa_inputs=lambda *args, **kwargs: (
                        object(),
                        object(),
                        object(),
                        lengths,
                    ),
                )
                batch = SimpleNamespace(forward_mode=forward_mode, positions=positions)
                with (
                    self.subTest(hip=hip, sail=sail, mode=mode),
                    patch.object(mqa, "is_hip", return_value=hip),
                    patch.object(mqa, "is_sail", return_value=sail),
                ):
                    self.assertIs(
                        QSAIndexer._forward_impl(
                            indexer, torch.zeros(2, 4), positions, batch, metadata
                        ),
                        expected,
                    )
                self.assertEqual(
                    indexer.project_qk.call_args.kwargs["q_heads_padded"],
                    None if mode == "prefill" else padded,
                )
                if mode == "prefill":
                    indexer.select_decode_tokens.assert_not_called()
                else:
                    self.assertEqual(
                        indexer.select_decode_tokens.call_args.args[0].shape[1], padded
                    )

    def test_qsa_idle_bridge_skips_stale_mapping_but_nonempty_still_runs(self):
        from sglang.srt.models import qwen4_exp

        layer = SimpleNamespace(
            _compute_qsa_topk_indices_eager=Mock(), _qsa_prefill_topk_bridges=[]
        )
        for previous_rows in (484, 923, 967, 1024):
            batch = SimpleNamespace(global_num_token_non_padded_cpu=0)
            bridge = torch.full((48, 8), 7, dtype=torch.int32)
            layer._compute_qsa_topk_indices_eager.side_effect = RuntimeError(
                f"positions=48, mapping={previous_rows}"
            )
            with (
                self.subTest(previous_rows=previous_rows),
                patch.object(
                    qwen4_exp,
                    "get_tc_piecewise_forward_context",
                    return_value=SimpleNamespace(forward_batch=batch),
                ),
            ):
                qwen4_exp._breakable_qsa_indexer.__wrapped__(
                    layer, torch.empty(48, 4), torch.arange(48), bridge
                )
                self.assertFalse(torch.count_nonzero(bridge).item())
                with self.assertRaisesRegex(AssertionError, "bridge not allocated"):
                    qwen4_exp._breakable_qsa_indexer.__wrapped__(
                        layer, None, None, None
                    )
        layer._compute_qsa_topk_indices_eager.assert_not_called()
        layer._compute_qsa_topk_indices_eager.side_effect = None
        layer._compute_qsa_topk_indices_eager.return_value = torch.full(
            (2, 8), 5, dtype=torch.int32
        )
        for real_tokens in (2, None):
            bridge.fill_(7)
            batch = SimpleNamespace(global_num_token_non_padded_cpu=real_tokens)
            with patch.object(
                qwen4_exp,
                "get_tc_piecewise_forward_context",
                return_value=SimpleNamespace(forward_batch=batch),
            ):
                qwen4_exp._breakable_qsa_indexer.__wrapped__(
                    layer, torch.empty(48, 4), torch.arange(48), bridge
                )
            torch.testing.assert_close(
                bridge[:2], torch.full((2, 8), 5, dtype=torch.int32)
            )
            self.assertFalse(torch.count_nonzero(bridge[2:]).item())
        self.assertEqual(layer._compute_qsa_topk_indices_eager.call_count, 2)


if __name__ == "__main__":
    unittest.main()
