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

    def test_fp8_channelwise_dense_requires_unpadded_row_scales(self):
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
                patch.object(fp8, "_is_sail", True),
                patch.object(fp8.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
                envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True),
                patch.object(fp8, "get_device_sm", return_value=90),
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
            patch.object(fp8, "_is_sail", True),
            patch.object(fp8.deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True),
            envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(True),
            patch.object(fp8, "get_device_sm", return_value=90),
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


if __name__ == "__main__":
    unittest.main()
