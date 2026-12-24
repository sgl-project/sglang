"""PLA dispatch for the SAIL KDA/GDN backends: kernel slots, layout, fallback.

The PLA operators are out-of-tree; these cases pin which kernel slot serves
which mode, what the operators are handed, and when a batch stays on the
community Triton implementation.
"""

import builtins
import inspect
import sys
import unittest
from types import MethodType, ModuleType, SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch, sentinel

import torch

from sglang.kernels.ops.attention import kda_fused_decode
from sglang.kernels.ops.attention.linear import kda_replayssm_spec_decode as replayssm
from sglang.kernels.ops.mamba import mamba_state_scatter_triton as scatter
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.attention import gdn_backend as sail_gdn_backend
from sglang.srt.hardware_backend.sail.attention import gdn_triton as sail_gdn_triton
from sglang.srt.hardware_backend.sail.attention import kda_backend as sail_kda_backend
from sglang.srt.hardware_backend.sail.attention import kda_flashkda as sail_flashkda
from sglang.srt.hardware_backend.sail.kernels import kda as sail_kda
from sglang.srt.layers.attention.linear.kernels import gdn_triton as base_gdn_triton
from sglang.srt.layers.attention.linear.kernels import kda_flashkda, kda_triton
from sglang.srt.layers.attention.linear.utils import (
    LinearAttnBackends,
    LinearAttnKernelBackend,
)
from sglang.srt.models import kimi_k3
from sglang.srt.platforms.interface import SRTPlatform
from sglang.srt.runtime_context import get_context, get_model
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _fused_decode_coverage_inputs(num_heads):
    head_dim = 128
    seg = num_heads * head_dim
    batch_size = 2
    num_slots = 3
    return (
        torch.empty(batch_size, 3 * seg, dtype=torch.bfloat16),
        torch.empty(batch_size, seg, dtype=torch.bfloat16),
        torch.empty(batch_size, num_heads, dtype=torch.bfloat16),
        torch.empty(num_slots, 3, 3 * seg, dtype=torch.bfloat16),
        torch.empty(num_slots, num_heads, head_dim, head_dim, dtype=torch.float32),
        torch.arange(batch_size, dtype=torch.int32),
        torch.empty(batch_size, seg, dtype=torch.bfloat16),
    )


def _fused_decode_attention(num_heads):
    head_dim = 128
    seg = num_heads * head_dim
    layer = SimpleNamespace(
        conv_weights=torch.empty(3 * seg, 4, dtype=torch.float32),
        bias=None,
        A_log=torch.empty(num_heads, dtype=torch.float32),
        dt_bias=torch.empty(seg, dtype=torch.float32),
        num_v_heads=num_heads,
        _k3_fused_decode_args=None,
    )
    attention = SimpleNamespace(
        attn=layer,
        local_num_heads=num_heads,
        o_norm=SimpleNamespace(
            weight=torch.empty(head_dim, dtype=torch.float32), eps=1e-5
        ),
        _kda_fused_decode_ready=False,
    )
    attention._prepare_fused_decode_cuda = MethodType(
        kimi_k3.KimiK3DeltaAttention._prepare_fused_decode_cuda, attention
    )
    return attention, layer


def _pla_decode_modules(fused_packed):
    pla_module = ModuleType("pla")
    decode_module = ModuleType("pla.decode")
    pla_module.decode = decode_module
    decode_module.fused_sigmoid_gating_delta_rule_forward_k_last = Mock()
    decode_module.fused_sigmoid_gating_delta_rule_forward_k_last_packed = fused_packed
    return {"pla": pla_module, "pla.decode": decode_module}


def _flashkda_pla_modules(flashkda_fwd):
    pla_module = ModuleType("pla")
    prefill_module = ModuleType("pla.prefill")
    flashkda_module = ModuleType("pla.prefill.flashkdapro")
    pla_module.prefill = prefill_module
    prefill_module.flashkdapro = flashkda_module
    flashkda_module.flashkda_fwd = flashkda_fwd
    return {
        "pla": pla_module,
        "pla.prefill": prefill_module,
        "pla.prefill.flashkdapro": flashkda_module,
    }


class TestPLAKDADispatch(CustomTestCase):
    def setUp(self):
        self.server_args = self.enterContext(get_context().override_server_args())

    def _build_kda_backend(self, backend_cls, runner):
        """Build the real CPU backend with a small state pool and no DP padding."""
        from sglang.srt.layers.attention.linear import utils as linear_utils

        runner.server_args = self.server_args
        runner.device = "cpu"
        runner.is_draft_worker = False
        runner.req_to_token_pool.size = 16
        pool = runner.token_to_kv_pool.layer_router.part_view.return_value
        pool.verify_scratch_by_request_unit = False
        pool.mamba_cache = SimpleNamespace(conv=[torch.empty(16, 3, 384)])
        triton = LinearAttnKernelBackend.TRITON
        with (
            get_model().override(
                linear_attn_backends=LinearAttnBackends(triton, triton, triton)
            ),
            patch.object(linear_utils, "max_verify_batch_size", return_value=16),
        ):
            return backend_cls(runner)

    def test_kda_backend_checks_see_the_bound_kernels(self):
        sail_backend = sail_kda_backend.SailKDAAttnBackend
        for requested, expected, kernel_cls in (
            ("flashinfer", "triton", kda_triton.TritonKDAKernel),
            ("flashkda", "flashkda", sail_flashkda.SailFlashKDAKernel),
        ):
            with self.subTest(prefill=requested):
                effective = sail_backend._effective_backends(
                    LinearAttnBackends(
                        decode=LinearAttnKernelBackend.FLASHINFER,
                        prefill=LinearAttnKernelBackend(requested),
                        verify=LinearAttnKernelBackend.FLASHINFER,
                    )
                )
                # Triton verify does not seed from the accepted checkpoint.
                self.assertFalse(sail_backend._can_fuse_accept_state(effective.verify))
                self.assertEqual(effective.decode, LinearAttnKernelBackend.TRITON)
                self.assertEqual(effective.verify, LinearAttnKernelBackend.TRITON)
                self.assertEqual(effective.prefill.value, expected)
                dispatcher = sail_backend._create_kernel_dispatcher(None, effective)
                self.assertIs(dispatcher.prefill_backend, effective.prefill)
                self.assertIsInstance(dispatcher.extend_kernel, kernel_cls)
                self.assertIsInstance(
                    dispatcher.decode_kernel, sail_kda_backend.SailTritonKDAKernel
                )
                self.assertIs(dispatcher.decode_kernel, dispatcher.verify_kernel)

    def test_flashkda_fallback_preserves_return_contract(self):
        for track_ssm, lower_bound, is_spec_decode, enabled in (
            (True, -5.0, False, True),
            (False, None, False, True),
            (False, -5.0, True, True),
            (False, -5.0, False, False),
        ):
            with self.subTest(
                enabled=enabled,
                track_ssm=track_ssm,
                lower_bound=lower_bound,
                is_spec_decode=is_spec_decode,
            ):
                kernel = sail_flashkda.SailFlashKDAKernel()
                output = torch.zeros((1, 64, 12, 128), dtype=torch.bfloat16)
                result = (output, sentinel.intermediate_states) if track_ssm else output
                track_state = sentinel.track_state if track_ssm else None
                track_chunk_idx = sentinel.track_chunk_idx if track_ssm else None
                with (
                    envs.SGLANG_SAIL_PLA.override(enabled),
                    patch(
                        "sglang.kernels.ops.attention.fla.kda.chunk_kda",
                        return_value=result,
                    ) as chunk_kda,
                ):
                    actual = kernel.extend(
                        sentinel.q,
                        sentinel.k,
                        sentinel.v,
                        sentinel.g,
                        sentinel.beta,
                        ssm_states=sentinel.ssm_states,
                        cache_indices=sentinel.cache_indices,
                        query_start_loc=sentinel.query_start_loc,
                        A_log=sentinel.A_log,
                        dt_bias=sentinel.dt_bias,
                        lower_bound=lower_bound,
                        beta_is_raw=True,
                        is_spec_decode=is_spec_decode,
                        return_intermediate_states=track_ssm,
                        track_state=track_state,
                        track_chunk_idx=track_chunk_idx,
                    )
                self.assertIs(actual, result)
                kwargs = chunk_kda.call_args.kwargs
                self.assertIs(kwargs["A_log"], sentinel.A_log)
                self.assertIs(kwargs["dt_bias"], sentinel.dt_bias)
                self.assertEqual(kwargs["lower_bound"], lower_bound)
                self.assertTrue(kwargs["beta_is_raw"])
                self.assertEqual(kwargs["output_intermediate_states"], track_ssm)
                self.assertIs(kwargs["track_state"], track_state)
                self.assertIs(kwargs["track_chunk_idx"], track_chunk_idx)

    @patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True)
    def test_fused_decode_coverage_covers_pla_head_counts(self, _is_cuda):
        """The backend binds the matching kernel and coverage at construction."""
        for enabled, supported, rejected in (
            (True, (12, 24, 48, 96), 6),
            (False, (6, 12), 24),
        ):
            with (
                self.subTest(pla=enabled),
                envs.SGLANG_SAIL_PLA.override(enabled),
            ):
                backend = self._build_kda_backend(
                    sail_kda_backend.SailKDAAttnBackend, Mock()
                )
            with (
                envs.SGLANG_SAIL_PLA.override(not enabled),
                patch.object(kda_fused_decode, "current_arch") as arch,
            ):
                arch.return_value.is_sm_at_least.return_value = not enabled
                covered = backend._fused_decode_covered
                for heads in supported:
                    self.assertTrue(covered(*_fused_decode_coverage_inputs(heads)))
                self.assertFalse(covered(*_fused_decode_coverage_inputs(rejected)))
                inputs = list(_fused_decode_coverage_inputs(supported[0]))
                inputs[4] = inputs[4].bfloat16()
                self.assertEqual(covered(*inputs), not enabled)
                inputs[4] = inputs[4].float()
                inputs[5] = inputs[5].long()
                self.assertFalse(covered(*inputs))
                if enabled:
                    arch.assert_not_called()
                else:
                    arch.return_value.is_sm_at_least.return_value = False
                    self.assertFalse(covered(*_fused_decode_coverage_inputs(12)))

    def test_fused_decode_coverage_rejects_cpu_tensors(self):
        self.assertFalse(
            sail_kda.fused_decode_covered(*_fused_decode_coverage_inputs(24))
        )
        self.assertFalse(kda_fused_decode.covered(*_fused_decode_coverage_inputs(6)))

    def test_fused_decode_skips_graph_padding_rows(self):
        num_heads, head_dim = 24, 128
        seg = num_heads * head_dim
        mixed_qkv, a, b, conv_states, ssm_states, cache_indices, onorm_gate = (
            _fused_decode_coverage_inputs(num_heads)
        )
        cache_indices[1] = -1
        pla_forward = Mock(side_effect=lambda **kwargs: kwargs["out"].fill_(0.25))
        pla_module = ModuleType("pla")
        decode_module = ModuleType("pla.decode")
        kda_module = ModuleType("pla.decode.kda")
        pla_module.decode = decode_module
        decode_module.kda = kda_module
        kda_module.fused_kda_decode_mega_forward = pla_forward
        with (
            envs.SGLANG_SAIL_PLA.override(True),
            patch.dict(
                sys.modules,
                {
                    "pla": pla_module,
                    "pla.decode": decode_module,
                    "pla.decode.kda": kda_module,
                },
            ),
        ):
            output = sail_kda.fused_decode(
                mixed_qkv,
                a,
                b,
                conv_states,
                torch.empty(3 * seg, dtype=torch.float32),
                torch.empty(num_heads, dtype=torch.float32),
                torch.empty(seg, dtype=torch.float32),
                onorm_gate,
                torch.empty(head_dim, dtype=torch.float32),
                ssm_states,
                cache_indices,
                onorm_eps=1e-5,
                fused_weight=torch.empty(3, 4, seg, dtype=torch.float32),
                actual_batch_size=1,
                lower_bound=-5.0,
            )
        self.assertEqual(output.shape, (1, 2, num_heads, head_dim))
        self.assertTrue(torch.all(output[:, :1] == 0.25))
        self.assertEqual(torch.count_nonzero(output[:, 1:]).item(), 0)
        pla_forward.assert_called_once()
        kwargs = pla_forward.call_args.kwargs
        self.assertEqual(kwargs["x"].shape, (1, 3 * seg))
        self.assertEqual(kwargs["state_indices"].tolist(), [0])
        self.assertEqual(kwargs["out"].shape, (1, 1, num_heads, head_dim))

    def test_packed_decode_returns_the_decode_output_layout(self):
        batch_size, num_heads, head_v_dim = 3, 24, 128
        seg = num_heads * head_v_dim

        # The operator fills the caller's [B, 1, HV, V] buffer in place.
        def fused_packed(*args):
            self.assertEqual(args[7], 0.25)
            self.assertIsNone(args[12])  # Match release's one-token-per-row ABI.
            out = args[10]
            out.fill_(0.5)
            return out

        with (
            envs.SGLANG_SAIL_PLA.override(True),
            patch.dict(sys.modules, _pla_decode_modules(fused_packed)),
        ):
            output = sail_gdn_triton.SailTritonGDNKernel().packed_decode(
                torch.zeros(batch_size, 3 * seg, dtype=torch.bfloat16),
                torch.zeros(batch_size, seg, dtype=torch.bfloat16),
                torch.zeros(batch_size, num_heads, dtype=torch.bfloat16),
                A_log=torch.zeros(1, num_heads, dtype=torch.float32),
                dt_bias=torch.zeros(seg, dtype=torch.float32),
                scale=0.25,
                ssm_states=torch.zeros(
                    2, num_heads, head_v_dim, head_v_dim, dtype=torch.float32
                ),
                cache_indices=torch.zeros(batch_size, dtype=torch.int32),
                num_v_heads=num_heads,
                head_v_dim=head_v_dim,
            )
        # Packed decode hands back [1, B, HV, V], not the [B, 1, ...]
        # buffer the operator fills.
        self.assertEqual(output.shape, (1, batch_size, num_heads, head_v_dim))
        self.assertTrue(torch.all(output == 0.5))

    def test_gdn_dispatcher_swaps_every_triton_slot(self):
        dispatcher = sail_gdn_backend.SailGDNKernelDispatcher(
            LinearAttnKernelBackend.TRITON,
            LinearAttnKernelBackend.TRITON,
            LinearAttnKernelBackend.TRITON,
        )
        sail_kernel = dispatcher.decode_kernel
        self.assertIsInstance(sail_kernel, sail_gdn_triton.SailTritonGDNKernel)
        self.assertIs(dispatcher.extend_kernel, sail_kernel)
        self.assertIs(dispatcher.verify_kernel, sail_kernel)
        self.assertIs(dispatcher.tree_verify_kernel, sail_kernel)
        self.assertEqual(
            dispatcher.supports_packed_decode,
            base_gdn_triton.TritonGDNKernel.supports_packed_decode,
        )

    def test_gdn_kernel_falls_back_without_the_pla_switch(self):
        kernel = sail_gdn_triton.SailTritonGDNKernel()
        with (
            envs.SGLANG_SAIL_PLA.override(False),
            patch.object(
                base_gdn_triton,
                "fused_sigmoid_gating_delta_rule_update",
                return_value=sentinel.community_output,
            ) as community_update,
        ):
            output = kernel.decode(
                sentinel.q,
                sentinel.k,
                sentinel.v,
                sentinel.a,
                sentinel.b,
                A_log=sentinel.A_log,
                dt_bias=sentinel.dt_bias,
                ssm_states=sentinel.ssm_states,
                cache_indices=sentinel.cache_indices,
                query_start_loc=sentinel.query_start_loc,
            )
        self.assertIs(output, sentinel.community_output)
        community_update.assert_called_once()

    def test_prepares_fused_decode_handoff_for_k3_tp_layouts(self):
        with (
            patch.object(
                kimi_k3, "get_platform", return_value=SimpleNamespace(is_cuda=True)
            ),
            patch.object(kimi_k3, "_is_sail", True),
            patch(
                "sglang.srt.layers.attention.attention_registry.linear_attention_backend_factory",
                return_value=sail_kda_backend.SailKDAAttnBackend,
            ),
            patch.object(kimi_k3, "_is_hip", False),
            patch.object(kimi_k3, "_is_npu", False),
            envs.SGLANG_SAIL_PLA.override(True),
        ):
            for num_heads in (12, 24, 48, 96):
                with self.subTest(num_heads=num_heads):
                    attention, layer = _fused_decode_attention(num_heads)
                    kimi_k3.KimiK3DeltaAttention._prepare_fused_decode(attention)
                    self.assertTrue(attention._kda_fused_decode_ready)
                    weight = layer._k3_fused_decode_weight
                    self.assertEqual(weight.shape, (3, 4, num_heads * 128))
                    # A weight reload refreshes the buffer a captured graph reads.
                    fused_args = layer._k3_fused_decode_args
                    layer.conv_weights.fill_(0.75)
                    kimi_k3.KimiK3DeltaAttention._prepare_fused_decode(attention)
                    self.assertIs(layer._k3_fused_decode_weight, weight)
                    self.assertIs(layer._k3_fused_decode_args, fused_args)
                    self.assertTrue(torch.all(weight == 0.75))

    def test_community_preparation_keeps_its_head_limit(self):
        with (
            patch.object(
                kimi_k3, "get_platform", return_value=SimpleNamespace(is_cuda=True)
            ),
            patch.object(kimi_k3, "_is_sail", False),
            patch(
                "sglang.srt.layers.attention.attention_registry.linear_attention_backend_factory",
                return_value=sail_kda_backend.KDAAttnBackend,
            ),
            patch.object(kimi_k3, "_is_hip", False),
            patch.object(kimi_k3, "_is_npu", False),
            patch.object(kimi_k3, "rank0_log"),
        ):
            attention, layer = _fused_decode_attention(24)
            kimi_k3.KimiK3DeltaAttention._prepare_fused_decode(attention)
            self.assertFalse(attention._kda_fused_decode_ready)
            self.assertIsNone(layer._k3_fused_decode_args)
            attention, layer = _fused_decode_attention(12)
            kimi_k3.KimiK3DeltaAttention._prepare_fused_decode(attention)
            self.assertTrue(attention._kda_fused_decode_ready)
            self.assertFalse(hasattr(layer, "_k3_fused_decode_weight"))

    def test_fused_decode_preparation_stays_disabled_without_cuda(self):
        with (
            patch.object(
                kimi_k3, "get_platform", return_value=SimpleNamespace(is_cuda=False)
            ),
            patch.object(kimi_k3, "_is_hip", False),
        ):
            attention, layer = _fused_decode_attention(12)
            kimi_k3.KimiK3DeltaAttention._prepare_fused_decode(attention)
        self.assertFalse(attention._kda_fused_decode_ready)
        self.assertIsNone(layer._k3_fused_decode_args)

    def test_mtp_override_preserves_the_parent_interface_and_ring_fallback(self):
        parent = sail_kda_backend.KDAAttnBackend
        override = sail_kda_backend.SailKDAAttnBackend._run_dspark_cutedsl_mtp
        signature = inspect.signature(parent._run_dspark_cutedsl_mtp)
        self.assertEqual(signature, inspect.signature(override, eval_str=True))
        kwargs = {name: getattr(sentinel, name) for name in signature.parameters}
        for enabled in (False, True):
            for ring in (None, sentinel.ring):
                with self.subTest(enabled=enabled, ring=ring):
                    kwargs["replayssm_ring_indices"] = ring
                    with (
                        envs.SGLANG_SAIL_PLA.override(enabled),
                        patch.object(parent, "_run_dspark_cutedsl_mtp") as native,
                        patch.object(sail_kda, "decode_mtp") as pla,
                    ):
                        actual = override(**kwargs)
                    if not enabled or ring is not None:
                        self.assertIs(actual, native.return_value)
                        native.assert_called_once_with(**kwargs)
                        pla.assert_not_called()
                    else:
                        self.assertIs(actual, pla.return_value)
                        pla.assert_called_once_with(
                            **{
                                k: v
                                for k, v in kwargs.items()
                                if k != "replayssm_ring_indices"
                            }
                        )
                        native.assert_not_called()

    def test_tracking_schedule_is_platform_specific(self):
        from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata

        backend = self._build_kda_backend(sail_kda_backend.SailKDAAttnBackend, Mock())
        for source, tracking, needs_snapshot in (
            (None, True, False),
            (torch.empty(0), True, False),
            (torch.tensor([1]), True, True),
            (torch.tensor([1]), False, False),
        ):
            backend.forward_metadata = ForwardMetadata(
                query_start_loc=torch.tensor([0, 64]),
                mamba_cache_indices=torch.tensor([0]),
                track_ssm_h_src=source,
            )
            self.assertEqual(
                backend._needs_intermediate_states(tracking), needs_snapshot
            )
            self.assertEqual(
                sail_kda_backend.KDAAttnBackend._needs_intermediate_states(
                    backend, tracking
                ),
                tracking,
            )

    def test_kda_prefill_default_respects_gate_and_launch_flags(self):
        """Only a bounded Triton launch can opt into a faster prefill default."""
        from sglang.srt.layers.attention.linear.selection import (
            LinearAttnFamily,
            LinearAttnLaunch,
            LinearAttnModelFacts,
            LinearAttnPlatformFacts,
            select_linear_attn_backends,
        )

        for is_cuda, capability, bound, base, explicit, expected in (
            (False, None, -5.0, "triton", None, "triton"),
            (False, "flashkda", -5.0, "triton", None, "flashkda"),
            (False, "flashkda", None, "triton", None, "triton"),
            (False, "flashkda", -5.0, "flashinfer", None, "flashinfer"),
            (False, "flashkda", -5.0, "triton", "triton", "triton"),
            (False, "flashkda", None, "triton", "flashkda", "flashkda"),
            (True, None, -5.0, "triton", None, "flashinfer"),
            (True, None, None, "triton", None, "triton"),
            (True, None, -5.0, "triton", "triton", "triton"),
        ):
            with self.subTest(cuda=is_cuda, bound=bound, base=base, explicit=explicit):
                chosen = select_linear_attn_backends(
                    launch=LinearAttnLaunch(
                        backend=base,
                        decode_backend=None,
                        prefill_backend=explicit,
                        verify_backend=None,
                        deterministic_inference=False,
                        chunked_prefill_size=8192,
                        dynamic_chunking=False,
                        two_batch_overlap=False,
                        full_prefill_cuda_graph=False,
                    ),
                    model=LinearAttnModelFacts(
                        family=LinearAttnFamily.KDA, kda_gate_lower_bound=bound
                    ),
                    platform=LinearAttnPlatformFacts(
                        has_flashinfer=is_cuda,
                        is_cuda=is_cuda,
                        is_npu=False,
                        device_capability=(10, 0) if is_cuda else None,
                        cuda_version="13.0",
                        flashinfer_gdn_prefill_available=lambda: True,
                        kda_prefill_backend=capability,
                    ),
                )
                self.assertEqual(chosen.prefill.value, expected)
                self.assertEqual(chosen.decode.value, base)

    def test_sail_platform_probe_does_not_advertise_nvidia_kernels(self):
        from sglang.srt.layers.attention.linear.selection import LinearAttnPlatformFacts
        from sglang.srt.platforms.sail import SailSRTPlatform

        for enabled in (False, True):
            with (
                envs.SGLANG_SAIL_PLA.override(enabled),
                patch("sglang.srt.platforms.current_platform", SailSRTPlatform()),
                patch("sglang.srt.utils.is_sail", return_value=True),
                patch("sglang.srt.utils.is_cuda", return_value=True),
                patch("sglang.srt.utils.is_npu", return_value=False),
                patch.object(
                    torch.cuda,
                    "get_device_capability",
                    side_effect=AssertionError("NVIDIA probe"),
                ),
            ):
                platform = LinearAttnPlatformFacts.probe()
            self.assertFalse(platform.is_cuda)
            self.assertIsNone(platform.device_capability)
            self.assertEqual(
                platform.kda_prefill_backend, "flashkda" if enabled else None
            )

    def test_extra_buffer_support_comes_from_platform_capabilities(self):
        from sglang.srt.arg_groups import overrides
        from sglang.srt.arg_groups.model_override_base import resolved_view
        from sglang.srt.platforms.sail import SailSRTPlatform

        for backend, platform, kda_layers, expected in (
            ("triton", SRTPlatform(), [], True),
            ("flashkda", SRTPlatform(), [0], False),
            ("flashkda", SailSRTPlatform(), [0], True),
            ("flashkda", SailSRTPlatform(), [], False),
            ("flashinfer", SailSRTPlatform(), [0], False),
        ):
            config = SimpleNamespace(
                architectures=["KimiK31ForConditionalGeneration"],
                linear_attn_config={"kda_layers": kda_layers},
            )
            with (
                self.subTest(backend=backend, platform=platform, kda_layers=kda_layers),
                get_context().override_server_args(linear_attn_backend=backend) as args,
                patch("sglang.srt.platforms.current_platform", platform),
            ):
                self.assertEqual(
                    overrides.supports_mamba_cache_extra_buffer(
                        resolved_view(args), config
                    ),
                    expected,
                )

    def test_sail_pla_configuration_respects_opt_out_and_missing_wheel(self):
        with (
            envs.SGLANG_SAIL_PLA.override(False),
            patch.dict(sys.modules, {"pla": ModuleType("pla")}),
        ):
            sail_kda.configure_pla()
            self.assertFalse(envs.SGLANG_SAIL_PLA.get())
            envs.SGLANG_SAIL_PLA.clear()
            sail_kda.configure_pla()
            self.assertTrue(envs.SGLANG_SAIL_PLA.get())
        with (
            envs.SGLANG_SAIL_PLA.override(True),
            patch.dict(sys.modules, {"pla": None}),
        ):
            sail_kda.configure_pla()
            self.assertFalse(envs.SGLANG_SAIL_PLA.get())

    def test_scatter_validates_nonempty_cpu_tensors(self):
        for name in (
            "fused_mamba_state_scatter_with_mask",
            "fused_conv_window_scatter_with_mask",
        ):
            consumer = getattr(scatter, name)
            consumer(
                None,
                None,
                torch.empty(0, dtype=torch.int32),
                torch.empty(0, dtype=torch.int32),
            )
            with self.assertRaisesRegex(ValueError, "CUDA/XPU"):
                consumer(
                    torch.empty(1, 2, 3, 4),
                    torch.empty(1, 2, 1, 3, 4),
                    torch.tensor([1]),
                    torch.tensor([0]),
                )

    def test_sail_backend_selection_needs_no_registration(self):
        from sglang.srt.layers.attention import attention_registry

        with (
            patch.object(attention_registry, "_is_sail", True),
            patch.dict(
                attention_registry.OOT_LINEAR_ATTENTION_BACKENDS, {}, clear=True
            ),
            patch("sglang.srt.platforms.current_platform", SRTPlatform()),
        ):
            for base, module, name in (
                (
                    sail_kda_backend.KDAAttnBackend,
                    sail_kda_backend,
                    "SailKDAAttnBackend",
                ),
                (
                    sail_gdn_backend.GDNAttnBackend,
                    sail_gdn_backend,
                    "SailGDNAttnBackend",
                ),
            ):
                with patch.object(module, name) as factory:
                    actual = attention_registry._create_linear_attention_backend(
                        sentinel.runner, base
                    )
                    self.assertIs(actual, factory.return_value)
                    factory.assert_called_once_with(sentinel.runner)
            self.assertFalse(attention_registry.OOT_LINEAR_ATTENTION_BACKENDS)

        class CustomKDA(sail_kda_backend.KDAAttnBackend):
            pass

        class CustomGDN(sail_gdn_backend.GDNAttnBackend):
            pass

        for backend in (CustomKDA, CustomGDN):
            self.assertIs(
                sail_kda_backend.get_linear_attention_backend(backend), backend
            )

    def test_cuda_backend_selection_does_not_import_sail_or_pla(self):
        from sglang.srt.layers.attention import attention_registry

        original_import = builtins.__import__

        def import_without_sail(name, *args, **kwargs):
            if name.startswith("sglang.srt.hardware_backend.sail") or name == "pla":
                raise AssertionError(f"Unexpected CUDA import: {name}")
            return original_import(name, *args, **kwargs)

        with (
            envs.SGLANG_SAIL_PLA.override(True),
            patch.object(attention_registry, "_is_sail", False),
            patch("sglang.srt.platforms.current_platform", SRTPlatform()),
            patch("builtins.__import__", side_effect=import_without_sail),
        ):
            for backend in (
                sail_kda_backend.KDAAttnBackend,
                sail_gdn_backend.GDNAttnBackend,
            ):
                with patch.object(
                    backend, "__init__", return_value=None
                ) as constructor:
                    actual = attention_registry._create_linear_attention_backend(
                        sentinel.runner, backend
                    )
                self.assertIsInstance(actual, backend)
                constructor.assert_called_once_with(sentinel.runner)

    def test_sail_commit_and_native_fallback_preserve_all_indices(self):
        kwargs = dict(
            spec_state=SimpleNamespace(
                temporal=sentinel.temporal,
                replayssm_rawv=torch.empty(1, 2, 1, 4, 128),
                replayssm_rawk=torch.empty(1, 2, 1, 4, 128),
                replayssm_g=sentinel.g,
                replayssm_beta=sentinel.beta,
                conv=[sentinel.conv0, sentinel.conv1],
                intermediate_conv_window=[sentinel.window0, sentinel.window1],
            ),
            state_batch_indices=sentinel.slots,
            accept_lens=sentinel.accept_lens,
            last_correct_step_indices=sentinel.last_step,
            mamba_track_indices=sentinel.track_slots,
            mamba_steps_to_track=sentinel.track_steps,
            ring_indices=sentinel.ring,
            src_indices_raw=sentinel.source,
            null_block_id=7,
        )
        for covered in (True, False):
            with (
                patch.object(
                    sail_kda, "commit_after_verify", return_value=covered
                ) as pla,
                patch.object(replayssm, "commit_kda_replayssm_spec_all_layers") as fold,
                patch.object(
                    scatter, "fused_conv_window_scatter_with_mask"
                ) as conv_scatter,
            ):
                sail_kda_backend.SailKDAAttnBackend.commit_replayssm_after_verify(
                    **kwargs
                )
            pla.assert_called_once_with(**kwargs)
            if covered:
                fold.assert_not_called()
                conv_scatter.assert_not_called()
            else:
                fold.assert_called_once()
                self.assertIs(fold.call_args.kwargs["ring_indices"], sentinel.ring)
                self.assertIs(
                    fold.call_args.kwargs["mamba_track_indices"], sentinel.track_slots
                )
                self.assertIs(
                    fold.call_args.kwargs["accept_lens"], sentinel.accept_lens
                )
                self.assertEqual(conv_scatter.call_count, 4)
                for i in range(2):
                    for offset, slots, steps in (
                        (0, sentinel.slots, sentinel.last_step),
                        (1, sentinel.track_slots, sentinel.track_steps),
                    ):
                        self.assertEqual(
                            conv_scatter.call_args_list[2 * i + offset].args,
                            (
                                kwargs["spec_state"].conv[i],
                                kwargs["spec_state"].intermediate_conv_window[i],
                                slots,
                                steps,
                                sentinel.source,
                            ),
                        )

    def test_inplace_verify_commit_skips_pla_fold_and_preserves_tracking(self):
        backend_cls = sail_kda_backend.SailKDAAttnBackend
        kwargs = dict(
            spec_state=SimpleNamespace(
                temporal=sentinel.temporal,
                replayssm_rawv=torch.empty(1, 2, 1, 4, 128),
                replayssm_rawk=torch.empty(1, 2, 1, 4, 128),
                conv=[sentinel.conv],
                intermediate_conv_window=[sentinel.window],
            ),
            state_batch_indices=torch.tensor([1, 2]),
            accept_lens=torch.tensor([1, 1]),
            last_correct_step_indices=torch.tensor([0, 0]),
            mamba_track_indices=torch.tensor([3, 4]),
            mamba_steps_to_track=torch.tensor([0, -1]),
            ssm_committed_in_verify=True,
        )
        self.assertEqual(
            inspect.signature(backend_cls.commit_replayssm_after_verify, eval_str=True),
            inspect.signature(
                sail_kda_backend.KDAAttnBackend.commit_replayssm_after_verify,
                eval_str=True,
            ),
        )
        with (
            patch.object(sail_kda, "commit_after_verify") as pla,
            patch.object(replayssm, "commit_kda_replayssm_spec_all_layers") as fold,
            patch.object(scatter, "track_ssm_states_all_layers") as track,
            patch.object(scatter, "fused_conv_window_scatter_with_mask") as conv,
        ):
            backend_cls.commit_replayssm_after_verify(**kwargs)
        pla.assert_not_called()
        fold.assert_not_called()
        track.assert_called_once()
        self.assertIs(track.call_args.args[0], sentinel.temporal)
        torch.testing.assert_close(track.call_args.args[2], torch.tensor([True, False]))
        self.assertEqual(conv.call_count, 2)

    def test_raw_indices_use_shared_commit(self):
        with (
            patch.object(sail_kda, "commit_after_verify") as pla,
            patch.object(replayssm, "commit_kda_replayssm_after_verify") as native,
        ):
            sail_kda_backend.SailKDAAttnBackend.commit_replayssm_after_verify(
                sentinel.state,
                sentinel.indices,
                sentinel.lens,
                sentinel.steps,
                conv_raw_indices=True,
            )
        pla.assert_not_called()
        native.assert_called_once()
        self.assertTrue(native.call_args.kwargs["conv_raw_indices"])

    def test_both_commit_callers_keep_cuda_and_sail_separate(self):
        from sglang.srt.layers.attention import hybrid_linear_attn_backend as hybrid
        from sglang.srt.layers.attention.linear import utils as linear_utils
        from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardStateSlots
        from sglang.srt.speculative import spec_utils

        pool = SimpleNamespace(
            verify_scratch_by_request_unit=False,
            replayssm_is_mamba2=False,
            replayssm_is_kda=True,
            replayssm_spec_fold=True,
            replayssm_request_ring=True,
            replayssm_cache_base=None,
            get_speculative_mamba2_params_all_layers=lambda: sentinel.state,
        )
        slots = ForwardStateSlots(
            torch.tensor([3, 4]), torch.tensor([8, 9]), torch.tensor([1, 2])
        )
        steps, track_steps = torch.tensor([1, 0]), torch.tensor([0, -1])
        request_rows = torch.tensor([11, 12])
        target_worker = Mock()
        target_worker.model_runner.token_to_kv_pool.layer_router.part_view.return_value = pool
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            req_pool_indices=request_rows,
            mamba_track_indices=slots.track,
        )
        for sail in (False, True):
            for direct in (False, True):
                with (
                    self.subTest(sail=sail, direct=direct),
                    patch.object(
                        linear_utils, "pp_spec_stable_rows_enabled", return_value=True
                    ),
                    patch.object(spec_utils, "mambaish_config", return_value=True),
                    patch.object(spec_utils, "built_megakernel", return_value=None),
                    patch.object(
                        replayssm, "commit_kda_replayssm_after_verify"
                    ) as native,
                    patch.object(
                        sail_kda_backend.SailKDAAttnBackend,
                        "commit_replayssm_after_verify",
                    ) as pla,
                ):
                    backend_cls = (
                        sail_kda_backend.SailKDAAttnBackend
                        if sail
                        else sail_kda_backend.KDAAttnBackend
                    )
                    backend = hybrid.HybridLinearAttnBackend(
                        full_attn_backend=Mock(needs_cpu_seq_lens=False),
                        linear_attn_backend=self._build_kda_backend(
                            backend_cls, target_worker.model_runner
                        ),
                        full_attn_layers=[],
                    )
                    target_worker.model_runner.attn_backend = backend
                    if direct:
                        backend.update_mamba_state_after_mtp_verify(
                            steps,
                            slots.track,
                            track_steps,
                            None,
                            req_pool_indices=request_rows,
                            state_slots=slots,
                        )
                    else:
                        spec_utils.commit_mamba_states_after_verify(
                            target_worker,
                            batch,
                            steps + 1,
                            torch.tensor([[0, 1], [2, -1]]),
                            2,
                            prepared_step_indices=(steps, track_steps),
                            state_slots=slots,
                        )
                selected, unused = (pla, native) if sail else (native, pla)
                selected.assert_called_once()
                unused.assert_not_called()
                kwargs = selected.call_args.kwargs
                self.assertIs(kwargs["spec_state"], sentinel.state)
                for name, expected in (
                    ("state_batch_indices", slots.working),
                    ("mamba_track_indices", slots.track),
                    ("ring_indices", slots.request_units),
                    ("src_indices_raw", request_rows),
                    ("accept_lens", steps + 1),
                    ("mamba_steps_to_track", track_steps),
                ):
                    torch.testing.assert_close(kwargs[name], expected)

    def test_sail_commit_rejects_uncovered_indexing_before_mutation(self):
        kwargs = dict(
            spec_state=sentinel.spec_state,
            state_batch_indices=sentinel.slots,
            accept_lens=sentinel.accept_lens,
            last_correct_step_indices=sentinel.last_step,
        )
        with envs.SGLANG_SAIL_PLA.override(True):
            for extra in (
                {"ring_indices": sentinel.ring},
                {"src_indices_raw": sentinel.source},
            ):
                self.assertFalse(sail_kda.commit_after_verify(**kwargs, **extra))
        with envs.SGLANG_SAIL_PLA.override(False):
            self.assertFalse(sail_kda.commit_after_verify(**kwargs))


class TestFlashKDAStridedInputs(CustomTestCase):
    def test_backend_layout_and_state_writeback(self):
        """PLA keeps input views; external FlashKDA receives contiguous buffers."""
        num_tokens, num_heads, head_dim = 128, 2, 128
        generator = torch.Generator().manual_seed(236)
        qkv = torch.randn(
            1, num_tokens, 3 * num_heads, head_dim, generator=generator
        ).to(torch.bfloat16)
        q, k, v = qkv.split(num_heads, dim=2)
        gate_beta = torch.rand(
            1, num_tokens, num_heads * (head_dim + 1), generator=generator
        ).to(torch.bfloat16)
        g = gate_beta[..., : num_heads * head_dim].unflatten(-1, (num_heads, head_dim))
        beta = gate_beta[..., num_heads * head_dim :]
        packed_inputs = dict(q=q, k=k, v=v, g=g, beta=beta)
        A_log = torch.arange(2 * num_heads, dtype=torch.float32)[::2].reshape(
            1, 1, num_heads, 1
        )
        dt_bias = torch.arange(2 * num_heads * head_dim, dtype=torch.float32)[::2]
        initial_pool = torch.arange(5, dtype=torch.float32).view(5, 1, 1, 1)
        initial_pool = initial_pool.expand(5, num_heads, head_dim, head_dim).clone()
        initial_pool = initial_pool.transpose(-1, -2)
        cache_indices = torch.tensor([3, 1], dtype=torch.int32)
        expected_states = initial_pool.clone()
        expected_states[cache_indices] += 1

        for layout in ("packed", "dense_transposed"):
            inputs = packed_inputs
            if layout == "dense_transposed":
                inputs = {
                    name: tensor.transpose(1, 2).contiguous().transpose(1, 2)
                    for name, tensor in packed_inputs.items()
                }
            for tensor in inputs.values():
                self.assertFalse(tensor.is_contiguous())
            for use_pla in (True, False):
                # PLA also accepts sequences shorter than the CUDA chunk size.
                lengths = [32, 96] if use_pla else [64, 64]
                offsets = torch.tensor([0, lengths[0], num_tokens], dtype=torch.int32)
                offsets_i64 = offsets.long()
                for beta_is_raw in (True, False):
                    for use_dt_bias in (True, False):
                        with self.subTest(
                            layout=layout,
                            use_pla=use_pla,
                            beta_is_raw=beta_is_raw,
                            use_dt_bias=use_dt_bias,
                        ):
                            states = initial_pool.clone()
                            expected_beta = inputs["beta"]
                            if not beta_is_raw:
                                expected_beta = torch.logit(
                                    expected_beta.float().clamp_(1e-7, 1.0 - 1e-7)
                                ).to(torch.bfloat16)
                            expected_output = (
                                inputs["q"]
                                + inputs["k"]
                                + inputs["v"]
                                + inputs["g"]
                                + expected_beta.unsqueeze(-1)
                            )

                            def run_kernel(
                                q,
                                k,
                                v,
                                g,
                                beta,
                                scale,
                                out,
                                A_log,
                                dt_bias,
                                lower_bound,
                                initial_state,
                                final_state,
                                cu_seqlens,
                            ):
                                for name, tensor in dict(
                                    q=q, k=k, v=v, g=g, beta=beta
                                ).items():
                                    source = inputs[name]
                                    expected = (
                                        expected_beta if name == "beta" else source
                                    )
                                    self.assertTrue(
                                        torch.equal(tensor.reshape_as(source), expected)
                                    )
                                    if use_pla and (name != "beta" or beta_is_raw):
                                        self.assertEqual(
                                            tensor.data_ptr(), source.data_ptr()
                                        )
                                        self.assertEqual(
                                            tensor.stride(), source.stride()[1:]
                                        )
                                    elif not use_pla:
                                        self.assertTrue(tensor.is_contiguous())
                                self.assertEqual(beta.dtype, torch.bfloat16)
                                self.assertEqual(A_log.dtype, torch.float32)
                                self.assertEqual(A_log.shape, (num_heads,))
                                if use_pla:
                                    self.assertEqual(A_log.stride(), (2,))
                                else:
                                    self.assertTrue(A_log.is_contiguous())
                                if use_dt_bias:
                                    self.assertEqual(dt_bias.dtype, torch.float32)
                                    self.assertEqual(
                                        dt_bias.shape, (num_heads, head_dim)
                                    )
                                    if use_pla:
                                        self.assertEqual(
                                            dt_bias.stride(), (2 * head_dim, 2)
                                        )
                                    else:
                                        self.assertTrue(dt_bias.is_contiguous())
                                else:
                                    self.assertIsNone(dt_bias)
                                self.assertEqual(scale, head_dim**-0.5)
                                self.assertEqual(lower_bound, -5.0)
                                if use_pla:
                                    self.assertIs(cu_seqlens, offsets_i64)
                                self.assertEqual(cu_seqlens.dtype, torch.int64)
                                self.assertTrue(torch.equal(cu_seqlens, offsets_i64))
                                self.assertTrue(out.is_contiguous())
                                self.assertTrue(final_state.is_contiguous())
                                if not use_pla:
                                    self.assertTrue(initial_state.is_contiguous())
                                self.assertTrue(
                                    torch.equal(
                                        initial_state, initial_pool[cache_indices]
                                    )
                                )
                                out.copy_(q + k + v + g + beta.unsqueeze(-1))
                                final_state.copy_(initial_state + 1)

                            kernel = (
                                sail_flashkda.SailFlashKDAKernel()
                                if use_pla
                                else kda_flashkda.FlashKDAKernel()
                            )
                            with (
                                envs.SGLANG_SAIL_PLA.override(True),
                                patch.object(
                                    kda_flashkda,
                                    "_load_flash_kda",
                                    return_value=SimpleNamespace(fwd=run_kernel),
                                ),
                                patch.dict(
                                    sys.modules, _flashkda_pla_modules(run_kernel)
                                ),
                            ):
                                output = kernel.extend(
                                    **inputs,
                                    ssm_states=states,
                                    cache_indices=cache_indices,
                                    query_start_loc=offsets,
                                    query_start_loc_i64=(
                                        offsets_i64
                                        if kernel.wants_int64_query_start_loc
                                        else None
                                    ),
                                    A_log=A_log,
                                    dt_bias=dt_bias if use_dt_bias else None,
                                    lower_bound=-5.0,
                                    beta_is_raw=beta_is_raw,
                                    extend_seq_lens_cpu=lengths,
                                )
                            self.assertEqual(output.shape, inputs["v"].shape)
                            self.assertTrue(output.is_contiguous())
                            self.assertTrue(torch.equal(output, expected_output))
                            self.assertTrue(torch.equal(states, expected_states))


if __name__ == "__main__":
    unittest.main()
