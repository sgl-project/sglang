"""Packed GDN raw-gating, aliasing, state and semantic-fallback contracts."""

import sys
import unittest
from contextlib import ExitStack
from itertools import product
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import torch

from sglang.srt.hardware_backend.sail.kernels import gdn as gdn_pla
from sglang.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase
from sglang.srt.layers.attention.linear import gdn_backend
from sglang.srt.layers.attention.linear.gdn_backend import (
    GDNAttnBackend,
    GDNKernelDispatcher,
)
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=20, suite="extra-test-1-gpu-ppu")

DOUBLE_ROUND_PROBE = 1.0 + 2.0**-11 + 2.0**-23


def inputs(tokens=5, hq=4, hv=16):
    width = (2 * hq + hv) * 128
    # Both storage offset and token pitch differ from an ordinary dense tensor.
    packed = torch.randn(tokens, width + 16, dtype=torch.bfloat16)[:, 8 : 8 + width]
    b, a = torch.randn(tokens, 2 * hv, dtype=packed.dtype).split(hv, dim=-1)
    return packed, a, b, torch.randn(hv), torch.randn(hv)


class TestPLAPrefillContract(CustomTestCase):
    def test_raw_inputs_are_aliases_and_strided_pool_writes_back(self):
        packed, a, b, a_log, bias = inputs()
        expected = torch.randn(1, 5, 16, 128, dtype=packed.dtype)
        for dtype in (torch.float32, torch.bfloat16):
            for strided in (False, True):
                for values in ([3, 1], [0, -1], [3, -1], [3, 0]):
                    with self.subTest(dtype=dtype, strided=strided, slots=values):
                        pool = torch.randn(5, 16, 128, 128, dtype=dtype)
                        pool[0].fill_(7)  # Padding must not consume or overwrite it.
                        if strided:
                            backing = torch.empty(*pool.shape, 2, dtype=dtype)
                            backing[..., 0] = pool
                            pool = backing[..., 0]
                        before = pool.clone()
                        original = [x.clone() for x in (packed, a, b, a_log, bias)]
                        slots = torch.tensor(values)

                        def forward(**kw):
                            for key, value in (
                                ("packed_qkv", packed),
                                ("raw_gate_a", a),
                                ("raw_beta_b", b),
                                ("A_log", a_log),
                                ("dt_bias", bias),
                            ):
                                self.assertIs(kw[key], value)
                            self.assertNotIn("g", kw)
                            self.assertNotIn("beta", kw)
                            self.assertNotIn("normalize_qk", kw)
                            self.assertEqual(kw["num_qk_heads"], 4)
                            self.assertEqual(kw["num_v_heads"], 16)
                            self.assertEqual(kw["raw_cu_seqlens"], (0, 3, 5))
                            self.assertFalse(kw["output_final_state"])
                            self.assertEqual(kw["final_state_dtype"], dtype)
                            self.assertTrue(kw["initial_state"].is_contiguous())
                            torch.testing.assert_close(
                                kw["initial_state"][slots <= 0],
                                torch.zeros_like(kw["initial_state"][slots <= 0]),
                            )
                            for key in ("initial_state_indices", "cu_seqlens"):
                                self.assertEqual(kw[key].dtype, torch.int32)
                                self.assertTrue(kw[key].is_contiguous())
                            kw["initial_state"].add_(2)
                            return None, None, expected, None, None

                        module = ModuleType("pla.prefill.flashqla")
                        module.gdn_prefill_packed_qkv_fwd = forward
                        with patch.dict(sys.modules, {"pla.prefill.flashqla": module}):
                            result = gdn_pla.pla_gdn_prefill(
                                packed,
                                a,
                                b,
                                A_log=a_log,
                                dt_bias=bias,
                                num_qk_heads=4,
                                num_v_heads=16,
                                ssm_states=pool,
                                cache_indices=slots,
                                query_start_loc=torch.tensor([0, 3, 5]),
                                raw_cu_seqlens=(0, 3, 5),
                            )
                        self.assertIs(result[0], expected)
                        self.assertEqual(result[1:], (None, None))
                        live = slots > 0
                        before[slots[live]] += 2
                        torch.testing.assert_close(pool, before, atol=0, rtol=0)
                        for x, copy in zip((packed, a, b, a_log, bias), original):
                            torch.testing.assert_close(x, copy, atol=0, rtol=0)

    def test_transposed_state_pool_is_packed_before_native_entry(self):
        packed, a, b, a_log, bias = inputs()
        pool = torch.randn(3, 16, 128, 128).transpose(-1, -2)
        pool[0].zero_()
        before = pool.clone()
        self.assertFalse(pool.is_contiguous())
        module = ModuleType("pla.prefill.flashqla")

        def native(**kw):
            scratch = kw["initial_state"]
            self.assertTrue(scratch.is_contiguous())
            torch.testing.assert_close(scratch[0], before[1], atol=0, rtol=0)
            scratch.add_(1)
            return None, None, packed, None, None

        module.gdn_prefill_packed_qkv_fwd = native
        with patch.dict(sys.modules, {"pla.prefill.flashqla": module}):
            gdn_pla.pla_gdn_prefill(
                packed,
                a,
                b,
                A_log=a_log,
                dt_bias=bias,
                num_qk_heads=4,
                num_v_heads=16,
                ssm_states=pool,
                cache_indices=torch.tensor([1]),
                query_start_loc=torch.tensor([0, 5]),
                raw_cu_seqlens=(0, 5),
            )
        before[1] += 1
        torch.testing.assert_close(pool, before, atol=0, rtol=0)
        self.assertFalse(pool.is_contiguous())

    def test_parameter_promotion_matches_original_fp32_gate_arithmetic(self):
        packed, a, b, a_log, bias = inputs()
        a_log = a_log.bfloat16()
        bias = bias.half()
        pool = torch.zeros(2, 16, 128, 128, dtype=torch.bfloat16)
        module = ModuleType("pla.prefill.flashqla")
        seen = {}

        def native(**kw):
            seen.update(kw)
            return None, None, packed, None, None

        module.gdn_prefill_packed_qkv_fwd = native
        with patch.dict(sys.modules, {"pla.prefill.flashqla": module}):
            gdn_pla.pla_gdn_prefill(
                packed,
                a,
                b,
                A_log=a_log,
                dt_bias=bias,
                num_qk_heads=4,
                num_v_heads=16,
                ssm_states=pool,
                cache_indices=torch.tensor([1]),
                query_start_loc=torch.tensor([0, 5]),
                raw_cu_seqlens=(0, 5),
            )
        self.assertEqual(seen["A_log"].dtype, torch.float32)
        self.assertEqual(seen["dt_bias"].dtype, torch.float32)
        torch.testing.assert_close(seen["A_log"], a_log.float(), atol=0, rtol=0)
        torch.testing.assert_close(seen["dt_bias"], bias.float(), atol=0, rtol=0)
        self.assertEqual(a_log.dtype, torch.bfloat16)
        self.assertEqual(bias.dtype, torch.float16)
        self.assertEqual(pool.dtype, torch.bfloat16)
        self.assertIs(seen["raw_gate_a"], a)
        self.assertIs(seen["raw_beta_b"], b)

    def test_admission_enforces_packed_layout_and_raw_gate_dtypes(self):
        packed, a, b, a_log, bias = inputs()
        pool = torch.zeros(3, 16, 128, 128)
        ops = ModuleType("pla.prefill.flashqla.ops")
        ops.SUPPORTED_HEAD_CONFIGS = {(16, 4)}
        base = dict(
            packed_qkv=packed,
            a=a,
            b=b,
            A_log=a_log,
            dt_bias=bias,
            ssm_states=pool,
            num_qk_heads=4,
            num_v_heads=16,
        )
        with patch.dict(sys.modules, {"pla.prefill.flashqla.ops": ops}):
            self.assertTrue(gdn_pla.pla_gdn_prefill_supported(**base))
            for update in (
                {"packed_qkv": packed.float()},
                {"packed_qkv": packed[:, :-1]},
                {
                    "packed_qkv": torch.empty(
                        5, packed.shape[1] * 2, dtype=packed.dtype
                    )[:, ::2]
                },
                {"packed_qkv": packed[:1].expand(5, -1)},
                {"a": a.float()},
                {"b": b.float()},
                {"a": a[:1]},
                {"a": torch.zeros(5, 32, dtype=a.dtype)[:, ::2]},
                {"dt_bias": bias.double()},
                {"A_log": a_log.view(1, -1)},
                {"ssm_states": pool.half()},
                {"num_qk_heads": 0},
            ):
                with self.subTest(update=list(update)):
                    self.assertFalse(
                        gdn_pla.pla_gdn_prefill_supported(**(base | update))
                    )
            ops.SUPPORTED_HEAD_CONFIGS = {(8, 4)}
            self.assertFalse(gdn_pla.pla_gdn_prefill_supported(**base))

    def test_state_staging_does_not_read_device_values_on_host(self):
        packed, a, b, a_log, bias = inputs()
        pool = torch.zeros(3, 16, 128, 128)
        module = ModuleType("pla.prefill.flashqla")
        module.gdn_prefill_packed_qkv_fwd = lambda **kw: (
            None,
            None,
            packed,
            None,
            None,
        )
        with (
            patch.dict(sys.modules, {"pla.prefill.flashqla": module}),
            patch.object(
                torch.Tensor, "__bool__", side_effect=AssertionError("host bool")
            ),
            patch.object(torch.Tensor, "item", side_effect=AssertionError("host item")),
            patch.object(
                torch.Tensor, "tolist", side_effect=AssertionError("host list")
            ),
        ):
            gdn_pla.pla_gdn_prefill(
                packed,
                a,
                b,
                A_log=a_log,
                dt_bias=bias,
                num_qk_heads=4,
                num_v_heads=16,
                ssm_states=pool,
                cache_indices=torch.tensor([2, -1]),
                query_start_loc=torch.tensor([0, 3, 5]),
                raw_cu_seqlens=(0, 3, 5),
            )

    def test_host_offsets_reject_empty_stale_and_padded_batches(self):
        cu = torch.empty(3, dtype=torch.int32)
        self.assertEqual(gdn_pla.pla_host_offsets([3, 2], cu, 5), (0, 3, 5))
        self.assertEqual(
            gdn_pla.pla_host_offsets(torch.tensor([3, 2]), cu, 5), (0, 3, 5)
        )
        for lengths, offsets, tokens in (
            ([], torch.empty(1), 0),
            ([5], torch.empty(1), 5),
            ([3, 2], cu, 8),
            ([5], cu, 5),
            ([3, -1], cu, 2),
            ([3, 2.0], cu, 5),
            ([True, 4], cu, 5),
            (None, cu, 5),
        ):
            self.assertIsNone(gdn_pla.pla_host_offsets(lengths, offsets, tokens))

    def test_dispatch_rejects_semantic_fallbacks_and_preserves_aliases(self):
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.sail.attention import gdn_triton

        packed, a, b, a_log, bias = inputs()
        kernel = gdn_triton.SailTritonGDNKernel()
        args = dict(
            A_log=a_log,
            dt_bias=bias,
            num_qk_heads=4,
            num_v_heads=16,
            ssm_states=torch.zeros(3, 16, 128, 128),
            cache_indices=torch.tensor([1]),
            query_start_loc=torch.tensor([0, 5]),
            seq_lens_cpu=[5],
        )
        ops = ModuleType("pla.prefill.flashqla.ops")
        ops.SUPPORTED_HEAD_CONFIGS = {(16, 4)}
        with ExitStack() as stack:
            stack.enter_context(envs.SGLANG_SAIL_PLA.override(True))
            stack.enter_context(
                patch.object(torch.Tensor, "is_cuda", property(lambda _: True))
            )
            capture = stack.enter_context(
                patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=False
                )
            )
            stack.enter_context(
                patch.dict(sys.modules, {"pla.prefill.flashqla.ops": ops})
            )
            warm = stack.enter_context(patch.object(kernel, "_prepare_triton_capture"))
            native = stack.enter_context(
                patch.object(
                    gdn_pla, "pla_gdn_prefill", return_value=(packed, None, None)
                )
            )
            for extra in (
                {"use_qk_l2norm_in_kernel": False},
                {"inplace_update": False},
                {"requires_intermediate_states": True},
                {"needs_track_state": True},
                {"track_state": object()},
                {"num_state_checkpoints": 1},
                {"seq_lens_cpu": [4]},
                {"out": object()},
                {"output_indices": object()},
                {"chunk_indices": object()},
                {"query_start_loc": torch.tensor([0])},
                {"a": a.float()},
            ):
                with self.subTest(extra=list(extra)):
                    call_args = args | extra
                    raw_a = call_args.pop("a", a)
                    self.assertIsNone(
                        kernel.packed_prefill(packed, raw_a, b, **call_args)
                    )
            capture.return_value = True
            self.assertIsNone(kernel.packed_prefill(packed, a, b, **args))
            capture.return_value = False
            with envs.SGLANG_SAIL_PLA.override(False):
                self.assertIsNone(kernel.packed_prefill(packed, a, b, **args))
            rounded_kernel = gdn_triton.SailTritonGDNKernel(
                round_beta_to_input_dtype=True
            )
            self.assertIsNone(rounded_kernel.packed_prefill(packed, a, b, **args))
            native.assert_not_called()
            warm.assert_not_called()
            self.assertIs(kernel.packed_prefill(packed, a, b, **args)[0], packed)
            self.assertIs(native.call_args.args[0], packed)
            self.assertIs(native.call_args.args[1], a)
            self.assertIs(native.call_args.args[2], b)
            warm.assert_not_called()
            # A graph runner's warmup still prepares the fallback before capture.
            with patch.object(
                gdn_triton,
                "get_flags",
                return_value=SimpleNamespace(
                    dp=SimpleNamespace(capturing_prefill_graph=True)
                ),
            ):
                kernel.packed_prefill(packed, a, b, **args)
            warm.assert_called_once()
            q, k, v = warm.call_args.args[:3]
            self.assertEqual(q.data_ptr(), packed.data_ptr())
            self.assertEqual(
                k.data_ptr(), packed.data_ptr() + 4 * 128 * packed.element_size()
            )
            self.assertEqual(
                v.data_ptr(), packed.data_ptr() + 8 * 128 * packed.element_size()
            )
            self.assertEqual(q.stride()[1:], (packed.stride(0), 128, 1))

    def test_srt_routes_post_conv_buffer_before_split_and_gating(self):
        from sglang.srt.layers.attention.linear.gdn_backend import GDNKernelDispatcher
        from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
        from sglang.srt.model_executor.forward_mode import ForwardMode

        hq, hv, tokens = 4, 16, 5
        packed, a, b, a_log, bias = inputs(tokens, hq, hv)
        convolved = packed + 1
        layer = SimpleNamespace(
            layer_id=0,
            q_dim=hq * 128,
            k_dim=hq * 128,
            v_dim=hv * 128,
            num_q_heads=hq,
            num_k_heads=hq,
            num_v_heads=hv,
            head_q_dim=128,
            head_k_dim=128,
            head_v_dim=128,
            A_log=a_log,
            dt_bias=bias,
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens_cpu=[tokens],
            extend_prefix_lens=torch.tensor([0]),
        )
        pool = torch.zeros(3, hv, 128, 128)
        from sglang.srt.hardware_backend.sail.attention.gdn_backend import (
            SailGDNAttnBackend,
        )

        backend = object.__new__(SailGDNAttnBackend)
        backend.forward_metadata = ForwardMetadata(
            query_start_loc=torch.tensor([0, tokens]),
            mamba_cache_indices=torch.tensor([1]),
        )
        backend.mis_metadata = None
        backend.requires_contiguous_prefill_state = False
        backend.state_layer_cache = Mock(
            return_value=SimpleNamespace(
                conv=[torch.zeros(3, packed.shape[1], 2)], temporal=pool
            )
        )
        backend._convolve_prefill = Mock(return_value=convolved)
        backend._prefill_gates = Mock(side_effect=AssertionError("duplicate gating"))
        output = torch.zeros(1, tokens, hv, 128, dtype=packed.dtype)
        packed_call = Mock(return_value=(output, None, None))
        backend.kernel_dispatcher = object.__new__(GDNKernelDispatcher)

        class ExtendKernel:
            pass

        backend.kernel_dispatcher.extend_kernel = ExtendKernel()
        with (
            patch.object(
                ExtendKernel,
                "packed_prefill",
                new_callable=PropertyMock,
                create=True,
                return_value=packed_call,
            ) as lookup,
            patch.object(
                torch, "split", side_effect=AssertionError("unnecessary split")
            ),
        ):
            backend._packed_prefill = backend.kernel_dispatcher.packed_prefill
            for _ in range(2):
                self.assertIs(
                    backend.forward_extend(layer, batch, packed, a, b), output
                )
            lookup.assert_called_once_with()
        self.assertIs(packed_call.call_args.args[0], convolved)
        self.assertIs(packed_call.call_args.args[1], a)
        self.assertIs(packed_call.call_args.args[2], b)
        self.assertIs(packed_call.call_args.kwargs["A_log"], a_log)
        self.assertIs(packed_call.call_args.kwargs["dt_bias"], bias)
        self.assertIs(packed_call.call_args.kwargs["ssm_states"], pool)
        backend._prefill_gates.assert_not_called()
        self.assertEqual(backend.state_layer_cache.call_count, 2)

    def test_missing_packed_kernel_skips_shape_checks_on_cuda_and_hip(self):
        class HeadCount(int):
            def __eq__(self, other):
                raise AssertionError("unnecessary packed shape check")

        layer = SimpleNamespace(
            layer_id=0,
            q_dim=2,
            k_dim=2,
            v_dim=2,
            num_q_heads=HeadCount(1),
            num_k_heads=1,
            num_v_heads=1,
            head_q_dim=2,
            head_k_dim=2,
            head_v_dim=2,
            A_log=torch.zeros(1),
            dt_bias=torch.zeros(1),
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens_cpu=[2],
            extend_prefix_lens=torch.tensor([0]),
        )
        qkv = torch.arange(12, dtype=torch.float32).view(2, 6)
        q, k, v = [part.view(1, 2, 1, 2) for part in qkv.split(2, dim=-1)]
        for cuda in (False, True):
            with self.subTest(cuda=cuda, hip=not cuda):
                backend = object.__new__(GDNAttnBackend)
                backend.forward_metadata = ForwardMetadata(
                    query_start_loc=torch.tensor([0, 2]),
                    mamba_cache_indices=torch.tensor([1]),
                )
                backend.mis_metadata = None
                backend.kernel_prefill_metadata = None
                backend.requires_contiguous_prefill_state = False
                backend._use_strided_target_verify_qkv = False
                backend.state_layer_cache = Mock(
                    return_value=SimpleNamespace(
                        conv=[torch.zeros(2, 6, 2)], temporal=torch.zeros(2, 1, 2, 2)
                    )
                )
                backend._convolve_prefill = Mock(return_value=qkv)
                backend._prefill_gates = Mock(return_value=(None, None))
                extend = Mock(return_value=(v, None, None))
                backend.kernel_dispatcher = object.__new__(GDNKernelDispatcher)
                backend.kernel_dispatcher.extend_kernel = SimpleNamespace(
                    defers_prefill_gates=False, extend=extend
                )
                with (
                    patch.object(gdn_backend, "is_cuda", return_value=cuda),
                    patch.object(gdn_backend, "is_hip", return_value=not cuda),
                    patch.object(gdn_backend, "is_xpu", return_value=False),
                    patch.object(gdn_backend, "is_npu", return_value=False),
                    patch.object(
                        GDNKernelDispatcher,
                        "packed_prefill",
                        new_callable=PropertyMock,
                        return_value=None,
                    ) as lookup,
                    patch.object(
                        gdn_backend,
                        "fused_qkv_split_gdn_prefill",
                        create=True,
                        return_value=(q, k, v),
                    ) as split,
                ):
                    self.assertIs(
                        backend.forward_extend(layer, batch, qkv, None, None), v
                    )
                lookup.assert_not_called()
                split.assert_called_once()
                extend.assert_called_once()
                backend._prefill_gates.assert_called_once_with(layer, None, None)

    def test_packed_prefill_capability_follows_the_selected_kernel(self):
        from sglang.srt.hardware_backend.sail.attention.gdn_triton import (
            SailTritonGDNKernel,
        )
        from sglang.srt.layers.attention.linear.kernels.gdn_triton import (
            TritonGDNKernel,
        )

        dispatcher = object.__new__(GDNKernelDispatcher)
        dispatcher.extend_kernel = TritonGDNKernel()
        self.assertIsNone(dispatcher.packed_prefill)
        dispatcher.extend_kernel = SailTritonGDNKernel()
        self.assertEqual(
            dispatcher.packed_prefill, dispatcher.extend_kernel.packed_prefill
        )
        for value in (None, False):
            dispatcher.extend_kernel = SimpleNamespace(packed_prefill=value)
            self.assertIsNone(dispatcher.packed_prefill)

    def test_prefill_callable_is_bound_after_platform_kernel_installation(self):
        from sglang.srt.hardware_backend.sail.attention.gdn_backend import (
            SailGDNAttnBackend,
        )
        from sglang.srt.layers.attention.linear.utils import (
            LinearAttnBackends,
            LinearAttnKernelBackend,
        )

        backends = LinearAttnBackends(
            decode=LinearAttnKernelBackend.TRITON,
            prefill=LinearAttnKernelBackend.TRITON,
            verify=LinearAttnKernelBackend.TRITON,
        )
        for backend_cls in (GDNAttnBackend, SailGDNAttnBackend):
            backend = object.__new__(backend_cls)
            backend._model_runner = SimpleNamespace(
                model_config=SimpleNamespace(hf_config=SimpleNamespace())
            )
            backend.state_pool = SimpleNamespace(
                mamba_cache=SimpleNamespace(
                    temporal=torch.empty(1, dtype=torch.bfloat16)
                )
            )
            with patch.object(
                GDNKernelDispatcher,
                "packed_prefill",
                new_callable=PropertyMock,
                return_value=Mock(),
            ) as lookup:
                dispatcher = backend._create_kernel_dispatcher(backends)
                if backend_cls is SailGDNAttnBackend:
                    self.assertIs(backend._packed_prefill, lookup.return_value)
                    lookup.assert_called_once_with()
                else:
                    self.assertFalse(hasattr(backend, "_packed_prefill"))
                    lookup.assert_not_called()
            if backend_cls is SailGDNAttnBackend:
                self.assertEqual(
                    dispatcher.packed_prefill, dispatcher.extend_kernel.packed_prefill
                )

    def test_capture_warmup_uses_independent_scratch_and_bounded_cache(self):
        from sglang.kernels.ops.attention.fla import chunk, index
        from sglang.kernels.ops.attention.linear import fused_gdn_gating as gating
        from sglang.srt.hardware_backend.sail.attention.gdn_triton import (
            SailTritonGDNKernel,
        )

        kernel = SailTritonGDNKernel()
        pool = torch.full((3, 1, 4, 4), 7.0)
        before = pool.clone()
        offsets = torch.tensor([0, 1], dtype=torch.int32)
        a = b = torch.zeros(1, 1)
        parameter = torch.zeros(1)

        def warm(**kw):
            self.assertNotEqual(kw["initial_state"].data_ptr(), pool.data_ptr())
            self.assertEqual(kw["initial_state"].shape[0], 2)
            torch.testing.assert_close(
                kw["initial_state_indices"], torch.tensor([1], dtype=torch.int32)
            )
            kw["initial_state"].fill_(9)

        def prepare(tokens):
            q = torch.zeros(1, tokens, 1, 4)
            kernel._prepare_triton_capture(
                q, q, q, a, b, parameter, parameter, pool, offsets
            )

        with (
            patch.object(index, "prepare_chunk_indices") as indices,
            patch.object(index, "prepare_chunk_offsets") as chunk_offsets,
            patch.object(gating, "fused_gdn_gating", return_value=(a, b)) as gates,
            patch.object(chunk, "chunk_gated_delta_rule", side_effect=warm) as launch,
        ):
            prepare(1)
            prepare(1)
            self.assertEqual(launch.call_count, 1)
            self.assertEqual(gates.call_count, 1)
            self.assertEqual(indices.call_count, 4)
            self.assertEqual(chunk_offsets.call_count, 2)
            for tokens in range(2, 66):
                prepare(tokens)
            self.assertEqual(len(kernel._triton_capture_signatures), 64)
            self.assertEqual(launch.call_count, 65)
            prepare(1)
            self.assertEqual(launch.call_count, 66)
            self.assertEqual(len(kernel._triton_capture_signatures), 64)
        torch.testing.assert_close(pool, before, atol=0, rtol=0)

    def test_community_kernel_stays_platform_free(self):
        from sglang.srt.layers.attention.linear.gdn_backend import GDNKernelDispatcher
        from sglang.srt.layers.attention.linear.kernels.gdn_triton import (
            TritonGDNKernel,
        )
        from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend

        dispatcher = GDNKernelDispatcher(
            LinearAttnKernelBackend.TRITON,
            LinearAttnKernelBackend.TRITON,
            LinearAttnKernelBackend.TRITON,
        )
        self.assertIs(type(dispatcher.extend_kernel), TritonGDNKernel)
        self.assertFalse(hasattr(dispatcher.extend_kernel, "packed_prefill"))
        with patch.object(gdn_pla, "pla_gdn_prefill") as native:
            self.assertIsNone(dispatcher.packed_prefill)
        native.assert_not_called()

    def test_sail_dispatcher_preserves_beta_rounding_contract(self):
        from sglang.srt.hardware_backend.sail.attention.gdn_backend import (
            SailGDNAttnBackend,
            SailGDNKernelDispatcher,
        )
        from sglang.srt.hardware_backend.sail.attention.gdn_triton import (
            SailTritonGDNKernel,
        )
        from sglang.srt.layers.attention.linear.utils import (
            LinearAttnBackends,
            LinearAttnKernelBackend,
        )

        backend = object.__new__(SailGDNAttnBackend)
        backend._model_runner = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(gdn_round_beta_to_input_dtype=True)
            )
        )
        backend.state_pool = SimpleNamespace(
            mamba_cache=SimpleNamespace(temporal=torch.empty(1, dtype=torch.bfloat16))
        )
        with patch(
            "sglang.srt.layers.attention.linear.gdn_backend.is_cpu", return_value=False
        ):
            dispatcher = backend._create_kernel_dispatcher(
                LinearAttnBackends(
                    decode=LinearAttnKernelBackend.TRITON,
                    prefill=LinearAttnKernelBackend.TRITON,
                    verify=LinearAttnKernelBackend.TRITON,
                )
            )
        self.assertIsInstance(dispatcher, SailGDNKernelDispatcher)
        self.assertTrue(backend._round_beta_to_input_dtype)
        for slot in (
            "decode_kernel",
            "extend_kernel",
            "verify_kernel",
            "tree_verify_kernel",
        ):
            kernel = getattr(dispatcher, slot)
            self.assertIsInstance(kernel, SailTritonGDNKernel)
            self.assertEqual(
                kernel._recurrent_kwargs, {"round_beta_to_input_dtype": True}
            )

    def test_sail_dispatcher_forwards_pool_dtype_to_community_kernels(self):
        from sglang.srt.hardware_backend.sail.attention.gdn_backend import (
            SailGDNKernelDispatcher,
        )
        from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend

        def initialize(dispatcher, *args, **kwargs):
            for slot in (
                "decode_kernel",
                "extend_kernel",
                "verify_kernel",
                "tree_verify_kernel",
            ):
                setattr(dispatcher, slot, Mock())

        for dtype in (None, torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                with patch.object(
                    GDNKernelDispatcher,
                    "__init__",
                    autospec=True,
                    side_effect=initialize,
                ) as init:
                    SailGDNKernelDispatcher(
                        LinearAttnKernelBackend.TRITON,
                        LinearAttnKernelBackend.TRITON,
                        LinearAttnKernelBackend.TRITON,
                        ssm_state_dtype=dtype,
                    )
                init.assert_called_once()
                self.assertIs(init.call_args.kwargs["ssm_state_dtype"], dtype)


class TestGDNPrefillStateContracts(CustomTestCase):
    def test_gdn_prefill_hooks_and_checkpoint_routing(self):
        layer = SimpleNamespace(
            layer_id=3,
            q_dim=2,
            k_dim=2,
            v_dim=2,
            num_q_heads=1,
            num_k_heads=1,
            num_v_heads=1,
            head_q_dim=2,
            head_k_dim=2,
            head_v_dim=2,
            A_log=torch.zeros(1),
            dt_bias=torch.zeros(1),
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens_cpu=[2, 2],
            extend_prefix_lens=torch.tensor([0, 64]),
        )
        qkv = torch.arange(24, dtype=torch.float32).view(4, 6)
        indices = torch.tensor([6, 2])
        for snapshot, with_intermediate, contiguous in product((False, True), repeat=3):
            with self.subTest(
                snapshot=snapshot,
                contiguous=contiguous,
                with_intermediate=with_intermediate,
            ):
                metadata = ForwardMetadata(
                    query_start_loc=torch.tensor([0, 2, 4]),
                    mamba_cache_indices=indices,
                    has_mamba_track_mask=True,
                    conv_states_mask_indices=torch.tensor([4, 5]),
                    track_conv_indices=torch.tensor([[0, 1], [2, 3]]),
                    track_ssm_h_src=torch.tensor([0]) if with_intermediate else None,
                    track_ssm_h_dst=torch.tensor([4]),
                    track_ssm_h_batch_src=torch.tensor([1]),
                    track_chunk_idx=torch.tensor([-1, 0]),
                    track_ssm_final_src=torch.tensor([6]),
                    track_ssm_final_dst=torch.tensor([5]),
                )
                backend = object.__new__(GDNAttnBackend)
                backend.forward_metadata = metadata
                backend.mis_metadata = None
                backend.kernel_prefill_metadata = None
                backend.requires_contiguous_prefill_state = contiguous
                backend._prefill_kernels_follow_slot_pitch = Mock(return_value=False)
                conv_states = torch.zeros(16, 6, 2)[::2]
                ssm_states = torch.zeros(16, 1, 2, 2)[::2]
                backend.state_layer_cache = Mock(
                    return_value=SimpleNamespace(
                        conv=[conv_states], temporal=ssm_states
                    )
                )
                # Current staging reserves row zero for padding.
                expected_indices = torch.tensor([1, 2]) if contiguous else indices

                def convolve(_layer, _batch, x, states, slots):
                    torch.testing.assert_close(slots, expected_indices)
                    self.assertEqual(states.is_contiguous(), contiguous)
                    states[slots] = 7
                    return x + 10

                def extend(q, k, v, g, beta, **kwargs):
                    self.assertEqual(kwargs["layer_id"], layer.layer_id)
                    self.assertEqual(kwargs["seq_lens_cpu"], [2, 2])
                    self.assertEqual(
                        kwargs["requires_intermediate_states"], with_intermediate
                    )
                    self.assertIs(
                        kwargs["extend_prefix_lens"], batch.extend_prefix_lens
                    )
                    torch.testing.assert_close(
                        kwargs["cache_indices"], expected_indices
                    )
                    self.assertEqual(kwargs["ssm_states"].is_contiguous(), contiguous)
                    kwargs["ssm_states"][kwargs["cache_indices"]] = 5
                    if snapshot and with_intermediate:
                        self.assertIs(
                            kwargs["track_chunk_idx"], metadata.track_chunk_idx
                        )
                        track = kwargs["track_state"]
                        self.assertEqual(track.dtype, torch.float32)
                        self.assertEqual(track.shape, (2, 1, 2, 2))
                        track[0] = 42
                        track[1] = DOUBLE_ROUND_PROBE
                        h = None
                    else:
                        self.assertIsNone(kwargs["track_state"])
                        self.assertIsNone(kwargs["track_chunk_idx"])
                        h = torch.full((1, 1, 1, 2, 2), 2.0)
                    return v, None, h

                backend._convolve_prefill = Mock(side_effect=convolve)
                backend._prefill_gates = Mock(return_value=(None, None))
                backend.kernel_dispatcher = object.__new__(GDNKernelDispatcher)
                backend.kernel_dispatcher.extend_kernel = SimpleNamespace(
                    supports_track_state_snapshot=snapshot,
                    defers_prefill_gates=False,
                    extend=extend,
                )
                with (
                    patch.object(gdn_backend, "is_cpu", return_value=False),
                    patch.object(gdn_backend, "is_cuda", return_value=False),
                    patch.object(gdn_backend, "is_hip", return_value=False),
                    patch.object(gdn_backend, "is_xpu", return_value=False),
                    patch.object(gdn_backend, "is_npu", return_value=False),
                    patch.object(
                        gdn_backend, "use_track_state_snapshot", return_value=snapshot
                    ),
                ):
                    output = backend.forward_extend(layer, batch, qkv, None, None)
                backend._prefill_gates.assert_called_once_with(layer, None, None)
                torch.testing.assert_close(output.flatten(0, 2), qkv[:, 4:] + 10)
                torch.testing.assert_close(
                    conv_states[[4, 5]], qkv.view(2, 2, 6).transpose(1, 2)
                )
                self.assertTrue(torch.all(conv_states[indices] == 7))
                self.assertTrue(torch.all(ssm_states[[6, 2, 5]] == 5))
                expected = (
                    (DOUBLE_ROUND_PROBE if snapshot else 2.0)
                    if with_intermediate
                    else 0.0
                )
                self.assertTrue(torch.all(ssm_states[4] == expected))

    def test_strided_prefill_padding_never_scatter_writes_the_last_slot(self):
        layer = SimpleNamespace(
            layer_id=3,
            q_dim=2,
            k_dim=2,
            v_dim=2,
            num_q_heads=1,
            num_k_heads=1,
            num_v_heads=1,
            head_q_dim=2,
            head_k_dim=2,
            head_v_dim=2,
            A_log=torch.zeros(1),
            dt_bias=torch.zeros(1),
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens_cpu=[2, 2],
            extend_prefix_lens=torch.tensor([0, 0]),
        )
        for padding in (0, -1):
            with self.subTest(padding=padding):
                slots = torch.tensor([1, padding])
                conv = torch.arange(8 * 6 * 2, dtype=torch.float32).view(8, 6, 2)[::2]
                state = torch.arange(8 * 4, dtype=torch.float32).view(8, 1, 2, 2)[::2]
                conv[0].zero_()
                state[0].zero_()
                before_conv, before_state = conv.clone(), state.clone()
                backend = object.__new__(GDNAttnBackend)
                backend.forward_metadata = ForwardMetadata(
                    query_start_loc=torch.tensor([0, 2, 4]), mamba_cache_indices=slots
                )
                backend.mis_metadata = None
                backend.kernel_prefill_metadata = None
                backend._prefill_kernels_follow_slot_pitch = Mock(return_value=False)
                backend.state_layer_cache = Mock(
                    return_value=SimpleNamespace(conv=[conv], temporal=state)
                )

                def convolve(_layer, _batch, x, states, indices):
                    torch.testing.assert_close(
                        states[indices[1]], torch.zeros_like(states[indices[1]])
                    )
                    states[indices[indices > 0]] = 7
                    return x

                def extend(q, k, v, g, beta, **kw):
                    torch.testing.assert_close(
                        kw["ssm_states"][0], torch.zeros_like(kw["ssm_states"][0])
                    )
                    rows = kw["cache_indices"]
                    kw["ssm_states"][rows[rows > 0]] = 5
                    return v, None, None

                backend._convolve_prefill = Mock(side_effect=convolve)
                backend._prefill_gates = Mock(return_value=(None, None))
                backend.kernel_dispatcher = object.__new__(GDNKernelDispatcher)
                backend.kernel_dispatcher.extend_kernel = SimpleNamespace(
                    supports_track_state_snapshot=False,
                    defers_prefill_gates=False,
                    extend=extend,
                )
                with (
                    patch.object(gdn_backend, "is_cpu", return_value=False),
                    patch.object(gdn_backend, "is_cuda", return_value=False),
                    patch.object(gdn_backend, "is_hip", return_value=False),
                    patch.object(gdn_backend, "is_xpu", return_value=False),
                    patch.object(gdn_backend, "is_npu", return_value=False),
                ):
                    backend.forward_extend(
                        layer,
                        batch,
                        torch.arange(24, dtype=torch.float32).view(4, 6),
                        None,
                        None,
                    )
                torch.testing.assert_close(
                    conv[[0, 2, 3]], before_conv[[0, 2, 3]], atol=0, rtol=0
                )
                torch.testing.assert_close(
                    state[[0, 2, 3]], before_state[[0, 2, 3]], atol=0, rtol=0
                )
                self.assertTrue(torch.all(conv[1] == 7))
                self.assertTrue(torch.all(state[1] == 5))

    def test_missing_intermediate_source_keeps_final_state_tracking(self):
        metadata = ForwardMetadata(
            query_start_loc=torch.tensor([0, 1]),
            mamba_cache_indices=torch.tensor([1]),
            has_mamba_track_mask=True,
            track_ssm_h_src=None,
            track_ssm_final_src=torch.tensor([1]),
            track_ssm_final_dst=torch.tensor([2]),
        )
        states = torch.tensor([[[[0.0]]], [[[7.0]]], [[[0.0]]]])
        MambaAttnBackendBase._track_mamba_state_extend(
            object.__new__(GDNAttnBackend), None, None, states, metadata
        )
        torch.testing.assert_close(states.flatten(), torch.tensor([0.0, 7.0, 7.0]))


if __name__ == "__main__":
    unittest.main()
