"""Packed GDN raw-gating, aliasing, state and semantic-fallback contracts."""

import sys
import unittest
from contextlib import ExitStack
from itertools import product
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.kernels import gdn as gdn_pla
from sglang.srt.layers.attention.linear import gdn_backend
from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
from sglang.srt.layers.attention.linear.utils import (
    LinearAttnBackends,
    LinearAttnKernelBackend,
)
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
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


def _extend_batch(lengths, prefixes):
    tokens = sum(lengths)
    return ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=len(lengths),
        input_ids=torch.zeros(tokens, dtype=torch.long),
        req_pool_indices=torch.arange(len(lengths)),
        seq_lens=torch.tensor(lengths) + torch.tensor(prefixes),
        out_cache_loc=torch.arange(tokens),
        seq_lens_sum=tokens + sum(prefixes),
        extend_seq_lens_cpu=lengths,
        extend_prefix_lens=torch.tensor(prefixes),
    )


def _small_layer():
    return SimpleNamespace(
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


def _backend(cls, conv, temporal, round_beta=False):
    """Construct the backend on one CPU state layer without a distributed runner."""
    triton = LinearAttnKernelBackend.TRITON
    backends = LinearAttnBackends(decode=triton, prefill=triton, verify=triton)
    cache = MambaPool.State(conv=[conv], temporal=temporal)
    with (
        get_context().override_server_args() as args,
        patch.object(gdn_backend, "bound_linear_attn_backends", return_value=backends),
        patch.object(gdn_backend, "build_verify_intermediate_state_indices"),
        patch.object(gdn_backend, "is_cpu", return_value=False),
    ):
        runner = Mock(device="cpu", server_args=args, is_draft_worker=False)
        runner.spec_algorithm.supports_ragged_verify.return_value = False
        runner.model_config.hf_config.gdn_round_beta_to_input_dtype = round_beta
        runner.req_to_token_pool.size = temporal.shape[0]
        router = runner.token_to_kv_pool.layer_router
        router.part_view.return_value.mamba_cache = cache
        router.read.return_value.view.mamba2_layer_cache.return_value = cache
        return cls(runner)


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
                                metadata=gdn_pla.PLAGDNPrefillMetadata(
                                    [3, 2], torch.tensor([0, 3, 5]), 5
                                ),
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
                metadata=gdn_pla.PLAGDNPrefillMetadata([5], torch.tensor([0, 5]), 5),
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
                metadata=gdn_pla.PLAGDNPrefillMetadata([5], torch.tensor([0, 5]), 5),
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
                metadata=gdn_pla.PLAGDNPrefillMetadata(
                    [3, 2], torch.tensor([0, 3, 5]), 5
                ),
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
            with (
                patch.object(ops, "SUPPORTED_HEAD_CONFIGS", {(8, 4)}),
                patch.object(
                    gdn_pla, "pla_host_offsets", side_effect=AssertionError("offsets")
                ),
            ):
                self.assertIsNone(kernel.packed_prefill(packed, a, b, **args))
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
            q, k, v = warm.call_args.args[:3]
            self.assertEqual(q.data_ptr(), packed.data_ptr())
            self.assertEqual(
                k.data_ptr(), packed.data_ptr() + 4 * 128 * packed.element_size()
            )
            self.assertEqual(
                v.data_ptr(), packed.data_ptr() + 8 * 128 * packed.element_size()
            )
            self.assertEqual(q.stride()[1:], (packed.stride(0), 128, 1))

    def test_packed_prefill_shares_offsets_and_scratch_rows_across_layers(self):
        from sglang.srt.hardware_backend.sail.attention.gdn_backend import (
            SailGDNAttnBackend,
        )

        packed, a, b, a_log, bias = inputs()
        layer = SimpleNamespace(
            layer_id=0,
            num_q_heads=4,
            num_k_heads=4,
            num_v_heads=16,
            head_q_dim=128,
            head_k_dim=128,
            head_v_dim=128,
            A_log=a_log,
            dt_bias=bias,
        )
        pool = torch.zeros(3, 16, 128, 128)
        backend = _backend(SailGDNAttnBackend, torch.zeros(3, 1, 2), pool)
        backend.forward_metadata = ForwardMetadata(
            query_start_loc=torch.tensor([0, 3, 5]),
            mamba_cache_indices=torch.tensor([2, 1]),
        )
        convolved = packed + 1
        backend._convolve_prefill = Mock(return_value=convolved)
        output = torch.zeros(1, 5, 16, 128, dtype=packed.dtype)
        calls = []

        def native(**kw):
            calls.append(kw)
            kw["initial_state"].add_(1)
            return None, None, output, None, None

        module = ModuleType("pla.prefill.flashqla")
        module.gdn_prefill_packed_qkv_fwd = native
        ops = ModuleType("pla.prefill.flashqla.ops")
        ops.SUPPORTED_HEAD_CONFIGS = {(16, 4)}
        batch = _extend_batch([3, 2], [0, 0])
        with (
            envs.SGLANG_SAIL_PLA.override(True),
            patch.object(torch.Tensor, "is_cuda", property(lambda _: True)),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.dict(sys.modules, {module.__name__: module, ops.__name__: ops}),
        ):
            for _ in range(2):
                self.assertIs(
                    backend.forward_extend(layer, batch, packed, a, b), output
                )
        self.assertIs(calls[0]["packed_qkv"], convolved)
        self.assertIs(calls[0]["raw_gate_a"], a)
        self.assertIs(calls[0]["raw_beta_b"], b)
        self.assertEqual(calls[0]["raw_cu_seqlens"], (0, 3, 5))
        for name in ("raw_cu_seqlens", "cu_seqlens", "initial_state_indices"):
            self.assertIs(calls[0][name], calls[1][name])
        self.assertTrue(torch.all(pool[1:] == 2))
        self.assertTrue(torch.all(pool[0] == 0))

    def test_cuda_graph_prefill_split_does_not_need_eager_verify_metadata(self):
        """Graph replay can start without initializing an eager verify batch."""
        layer = _small_layer()
        packed = torch.arange(12).view(2, 6)
        with (
            patch.object(gdn_backend, "is_cuda", return_value=True),
            patch.object(
                gdn_backend,
                "fused_qkv_split_gdn_prefill",
                create=True,
                side_effect=lambda x, *_: x.split(2, dim=-1),
            ),
        ):
            parts = GDNAttnBackend._split_prefill_qkv(layer, packed)
        torch.testing.assert_close(torch.cat(parts, dim=-1), packed)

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

    def test_sail_dispatcher_preserves_beta_rounding_contract(self):
        from sglang.srt.hardware_backend.sail.attention.gdn_backend import (
            SailGDNAttnBackend,
            SailGDNKernelDispatcher,
        )
        from sglang.srt.hardware_backend.sail.attention.gdn_triton import (
            SailTritonGDNKernel,
        )

        backend = _backend(
            SailGDNAttnBackend,
            torch.zeros(3, 6, 2),
            torch.zeros(3, 1, 2, 2, dtype=torch.bfloat16),
            round_beta=True,
        )
        dispatcher = backend.kernel_dispatcher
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


class TestGDNPrefillStateContracts(CustomTestCase):
    def test_gdn_prefill_hooks_and_checkpoint_routing(self):
        layer = _small_layer()
        batch = _extend_batch([2, 2], [0, 64])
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
                conv_states = torch.zeros(16, 6, 2)[::2]
                ssm_states = torch.zeros(16, 1, 2, 2)[::2]
                backend = _backend(GDNAttnBackend, conv_states, ssm_states)
                backend.forward_metadata = metadata
                backend.requires_contiguous_prefill_state = contiguous
                backend._prefill_kernels_follow_slot_pitch = Mock(return_value=False)
                # Current staging reserves row zero for padding.
                expected_indices = torch.tensor([1, 2]) if contiguous else indices

                def convolve(_layer, _batch, x, states, slots):
                    torch.testing.assert_close(slots, expected_indices)
                    self.assertEqual(states.is_contiguous(), contiguous)
                    states[slots] = 7
                    return x + 10

                def extend(q, k, v, g, beta, **kwargs):
                    self.assertEqual(kwargs["layer_id"], layer.layer_id)
                    self.assertEqual(kwargs["needs_track_state"], with_intermediate)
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
                backend.kernel_dispatcher.extend_kernel.extend = extend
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
        layer = _small_layer()
        batch = _extend_batch([2, 2], [0, 0])
        for padding in (0, -1):
            with self.subTest(padding=padding):
                slots = torch.tensor([1, padding])
                conv = torch.arange(8 * 6 * 2, dtype=torch.float32).view(8, 6, 2)[::2]
                state = torch.arange(8 * 4, dtype=torch.float32).view(8, 1, 2, 2)[::2]
                conv[0].zero_()
                state[0].zero_()
                before_conv, before_state = conv.clone(), state.clone()
                backend = _backend(GDNAttnBackend, conv, state)
                backend.forward_metadata = ForwardMetadata(
                    query_start_loc=torch.tensor([0, 2, 4]), mamba_cache_indices=slots
                )
                backend._prefill_kernels_follow_slot_pitch = Mock(return_value=False)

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
                backend.kernel_dispatcher.extend_kernel.extend = extend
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
        backend = _backend(GDNAttnBackend, torch.zeros(3, 1, 2), states)
        backend._track_mamba_state_extend(None, None, states, metadata)
        torch.testing.assert_close(states.flatten(), torch.tensor([0.0, 7.0, 7.0]))


if __name__ == "__main__":
    unittest.main()
