"""SAIL linear attention fallbacks preserve gates, replay buffers and plugins."""

import unittest
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch, sentinel

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.kernels import kda as sail_kda
from sglang.srt.runtime_context import get_context, override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=10, suite="extra-test-1-gpu-ppu")


def _pla_args(*args):
    """Expose the positional ABI seen by the external PLA operator."""
    return args


class TestSailBackendFallbacks(CustomTestCase):
    def setUp(self):
        self.enterContext(get_context().override_server_args())
        self.enterContext(envs.SGLANG_SAIL_PLA.override(True))

    def test_kda_packed_decode_preserves_lower_bound_and_ring_writes(self):
        from sglang.srt.hardware_backend.sail.attention.kda_triton import (
            SailTritonKDAKernel,
        )
        from sglang.srt.layers.attention.linear.kernels import kda_triton

        def packed(*, out, lower_bound, **kwargs):
            out.fill_(lower_bound)

        def replay(*, out, d_cache, is_kda, **kwargs):
            self.assertTrue(is_kda)
            d_cache.fill_(1)
            out.zero_()

        for bound in (-5.0, None):
            ring = torch.zeros(1)
            with (
                self.subTest(bound=bound),
                patch.object(kda_triton, "fused_recurrent_kda_packed_decode", packed),
                patch.object(
                    kda_triton, "fused_recurrent_linear_replayssm_decode", replay
                ),
            ):
                output = SailTritonKDAKernel().packed_decode(
                    torch.zeros(2, 384),
                    torch.zeros(2, 128),
                    torch.zeros(2, 1),
                    A_log=torch.zeros(1),
                    dt_bias=torch.zeros(128),
                    scale=0.25,
                    ssm_states=torch.empty(2, 1, 128, 128),
                    cache_indices=torch.arange(2),
                    num_v_heads=1,
                    head_v_dim=128,
                    lower_bound=bound,
                    replayssm_d=ring,
                    replayssm_k=sentinel.k,
                    replayssm_g=sentinel.g,
                    replayssm_write_pos=sentinel.cursor,
                )
                self.assertEqual(output.shape, (1, 2, 1, 128))
                self.assertTrue(torch.all(output == (bound or 0)))
                self.assertEqual(ring.item(), int(bound is None))

    def test_gdn_verify_writes_every_requested_tuple_buffer(self):
        from sglang.srt.hardware_backend.sail.attention.gdn_triton import (
            SailTritonGDNKernel,
        )
        from sglang.srt.layers.attention.linear.kernels import gdn_triton

        names = ("u_states_buffer", "k_states_buffer", "g_states_buffer")

        def update(**kwargs):
            for i, name in enumerate(names):
                if kwargs.get(name) is not None:
                    kwargs[name].fill_(i + 1)
            return sentinel.triton

        for buffers in ((), *((name,) for name in names), names):
            outputs = {name: torch.zeros(1) for name in buffers}
            with (
                self.subTest(buffers=buffers),
                patch.object(
                    gdn_triton, "fused_sigmoid_gating_delta_rule_update", update
                ),
                patch.object(sail_kda, "recurrent_update", return_value=sentinel.pla),
            ):
                result = SailTritonGDNKernel().target_verify(
                    sentinel.A_log,
                    sentinel.dt_bias,
                    sentinel.q,
                    sentinel.k,
                    sentinel.v,
                    sentinel.a,
                    sentinel.b,
                    ssm_states=torch.empty(1),
                    cache_indices=sentinel.slots,
                    query_start_loc=sentinel.offsets,
                    intermediate_states_buffer=torch.empty(1),
                    intermediate_state_indices=sentinel.indices,
                    cache_steps=4,
                    retrieve_parent_token=None,
                    **outputs,
                )
                self.assertIs(result, sentinel.triton if buffers else sentinel.pla)
                for name, output in outputs.items():
                    self.assertEqual(output.item(), names.index(name) + 1)

    def test_recurrent_pla_preserves_gate_mode_and_parameter_dtypes(self):
        verify_buffers = dict(
            intermediate_states_buffer=sentinel.cache,
            intermediate_state_indices=sentinel.indices,
            cache_steps=3,
            retrieve_parent_token=sentinel.parent,
        )
        for is_kda, verify, bound, dtype in product(
            (False, True), (False, True), (None, -5.0), (torch.float32, torch.bfloat16)
        ):
            with (
                self.subTest(kda=is_kda, verify=verify, bound=bound, dtype=dtype),
                patch.object(sail_kda, "_load_decode", return_value=(_pla_args, None)),
            ):
                q = torch.empty(1, 1, 1, 128, dtype=torch.bfloat16)
                a_log = torch.full((1,), 0.125, dtype=dtype)
                dt_bias = torch.full((128 if is_kda else 1,), 0.25, dtype=dtype)
                before = (a_log.clone(), dt_bias.clone())
                args = sail_kda.recurrent_update(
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
                    lower_bound=bound,
                    disable_state_update=verify,
                    **(verify_buffers if verify else {}),
                )
                self.assertEqual(args[0].dtype, dtype if verify else q.dtype)
                self.assertEqual(
                    args[2].dtype, torch.float32 if is_kda and verify else q.dtype
                )
                self.assertEqual(args[14:16], (is_kda, verify))
                self.assertEqual(args[20], bound if is_kda else None)
                if verify:
                    self.assertEqual(args[16:20], tuple(verify_buffers.values()))
                torch.testing.assert_close((a_log, dt_bias), before, atol=0, rtol=0)

    def test_kda_recurrent_bias_dtype_follows_the_native_token_layout(self):
        for shape, offsets, expected_dtype in (
            ((2, 1), None, torch.bfloat16),
            ((1, 2), torch.tensor([0, 1, 2]), torch.bfloat16),
            ((1, 4), torch.tensor([0, 2, 4]), torch.float32),
            ((1, 2), None, torch.float32),
            ((1, 2), torch.tensor([0, 1, 2, 2]), torch.float32),
        ):
            with (
                self.subTest(shape=shape, offsets=offsets),
                patch.object(sail_kda, "_load_decode", return_value=(_pla_args, None)),
            ):
                q = torch.empty(*shape, 1, 128, dtype=torch.bfloat16)
                args = sail_kda.recurrent_update(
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
                self.assertEqual(args[2].dtype, expected_dtype)
                self.assertIsNone(args[20])

    def test_gdn_packed_pla_uses_live_gate_weight_and_activation_dtype_bias(self):
        for activation, parameter in (
            (torch.float16, torch.float32),
            (torch.float16, torch.float16),
            (torch.bfloat16, torch.float32),
            (torch.bfloat16, torch.bfloat16),
        ):
            with (
                self.subTest(activation=activation, parameter=parameter),
                patch.object(sail_kda, "_load_decode", return_value=(None, _pla_args)),
            ):
                a_log = torch.full((1,), 0.12345, dtype=parameter)
                dt_bias = torch.full((1,), 0.23456, dtype=parameter)
                before = (a_log.clone(), dt_bias.clone())
                args, state = sail_kda.packed_decode(
                    torch.empty(2, 384, dtype=activation),
                    torch.empty(2, 1, dtype=activation),
                    sentinel.b,
                    a_log,
                    dt_bias,
                    0.25,
                    sentinel.state,
                    sentinel.out,
                    sentinel.slots,
                )
                self.assertIs(state, sentinel.state)
                self.assertIs(args[3], a_log)
                torch.testing.assert_close(
                    args[4], dt_bias.to(activation), atol=0, rtol=0
                )
                self.assertEqual(args[7], 0.25)
                self.assertEqual(args[11:], (True, None, False))
                torch.testing.assert_close((a_log, dt_bias), before, atol=0, rtol=0)

    def test_linear_attention_plugin_uses_the_model_spec_class_name(self):
        from sglang.srt.layers.attention import attention_registry as registry
        from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
        from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend

        platform = SimpleNamespace(
            is_out_of_tree=lambda: True, get_dispatch_key_name=lambda: "test-plugin"
        )
        with (
            patch.dict(registry.OOT_LINEAR_ATTENTION_BACKENDS, clear=True),
            patch("sglang.srt.platforms.current_platform", platform),
        ):
            for base in (GDNAttnBackend, KDAAttnBackend):
                with self.subTest(backend=base.__name__):
                    registry.register_oot_linear_attention_backend(
                        f"{base.__module__}.{base.__qualname__}",
                        lambda runner: runner,
                        "test-plugin",
                    )
                    self.assertIs(
                        registry._create_linear_attention_backend(
                            sentinel.runner, base
                        ),
                        sentinel.runner,
                    )


class TestSailStartupContracts(CustomTestCase):
    def test_mamba_strategy_sees_the_sail_fa3_decode_fallback(self):
        from sglang.srt.arg_groups import overrides, platform_hook
        from sglang.srt.arg_groups.model_override_base import resolving_view
        from sglang.srt.configs.model_config import AttentionArch

        for sail, backend, strategy, page_size in (
            (False, None, "no_buffer", 1),
            (True, "flashmla", "extra_buffer", 64),
        ):
            # Post-process passes require an unpublished record.
            args = ServerArgs(
                model_path="dummy",
                attention_backend="fa3",
                page_size=1,
                disable_overlap_schedule=True,
            )
            args._model_config = SimpleNamespace(
                attention_arch=AttentionArch.MLA,
                hf_config=SimpleNamespace(
                    architectures=["KimiK3ForConditionalGeneration"]
                ),
            )
            with (
                self.subTest(sail=sail),
                override_platform(is_sail=sail, is_xpu=False),
            ):
                for step in (
                    platform_hook._sail_fa3_qv_fallbacks,
                    overrides._mamba_radix_cache_resolution,
                    overrides._mla_backend_page_constraints,
                ):
                    overrides.run_post_process_pass(args, step)
                view = resolving_view(args)
                self.assertEqual(view.decode_attention_backend, backend)
                self.assertEqual(view.mamba_radix_cache_strategy, strategy)
                self.assertEqual(view.page_size, page_size)

    def test_sail_defaults_preserve_explicit_opt_outs(self):
        from sglang.srt.arg_groups import platform_hook

        for setting, enabled in (("", True), (False, False)):
            with (
                self.subTest(setting=setting),
                get_context().override_server_args(
                    moe_runner_backend="auto", moe_a2a_backend="none"
                ) as args,
                override_platform(is_sail=True),
                envs.SGLANG_SAIL_DEEPGEMM_DENSE.override(setting),
                envs.SGLANG_SAIL_DEEPGEMM_MOE.override(setting),
                envs.SGLANG_SAIL_PLA.override(setting),
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16.override(False),
                envs.SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA.override(False),
                envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.override(True),
                envs.SGLANG_OPT_USE_FLASHINFER_MHC.override(True),
                patch.object(platform_hook, "use_mla_backend", return_value=False),
            ):
                platform_hook.handle_sail_backends(args)
                self.assertEqual(envs.SGLANG_SAIL_DEEPGEMM_DENSE.get(), enabled)
                self.assertEqual(envs.SGLANG_SAIL_DEEPGEMM_MOE.get(), enabled)
                self.assertEqual(envs.SGLANG_SAIL_PLA.get(), enabled)
                self.assertFalse(envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get())
                self.assertFalse(envs.SGLANG_OPT_USE_FLASHINFER_MHC.get())


if __name__ == "__main__":
    unittest.main()
