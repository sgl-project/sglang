"""CPU unit tests for SM12x 128x128 block-FP8 small-M MoE dispatch."""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import sglang.kernels.arch as arch_module  # noqa: E402
from sglang.kernels.arch._cuda import CudaArch  # noqa: E402
from sglang.kernels.arch._hip import HipArch  # noqa: E402
from sglang.kernels.arch.base import DeviceArch  # noqa: E402
from sglang.kernels.ops.moe import sm120_fp8_block128_moe as sm120_moe_mod  # noqa: E402
from sglang.kernels.ops.moe.sm120_fp8_block128_moe import (  # noqa: E402
    SM120_FP8_BLOCK128_MOE_MAX_M,
    sm120_fp8_block128_moe,
    use_sm120_fp8_block128_moe,
)
from sglang.srt.layers.moe.moe_runner.triton_utils import (  # noqa: E402
    fused_moe,
    override_config,
    override_config_lookup,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend  # noqa: E402
from sglang.srt.utils import device as device_utils  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_inputs(
    *,
    m: int = 2,
    e: int = 8,
    i: int = 256,
    h: int = 512,
    k_top: int = 2,
    hidden_dtype: torch.dtype = torch.bfloat16,
    weight_dtype: torch.dtype = torch.float8_e4m3fn,
    scale_dtype: torch.dtype = torch.float32,
    ids_dtype: torch.dtype = torch.int32,
    weights_dtype: torch.dtype = torch.float32,
):
    hidden_states = torch.zeros((m, h), dtype=hidden_dtype)
    w1 = torch.zeros((e, 2 * i, h), dtype=weight_dtype)
    w2 = torch.zeros((e, h, i), dtype=weight_dtype)
    w1_scale = torch.ones((e, (2 * i) // 128, h // 128), dtype=scale_dtype)
    w2_scale = torch.ones((e, h // 128, i // 128), dtype=scale_dtype)
    topk_ids = torch.zeros((m, k_top), dtype=ids_dtype)
    topk_weights = torch.full((m, k_top), 1.0 / k_top, dtype=weights_dtype)
    return hidden_states, w1, w2, w1_scale, w2_scale, topk_ids, topk_weights


class TestFp8Sm120Block128MoeDispatch(CustomTestCase):
    def _run_dispatch(
        self,
        *,
        m: int = 2,
        e: int = 8,
        i: int = 256,
        h: int = 512,
        k_top: int = 2,
        inplace: bool = False,
        is_sm120: bool = True,
        env_enabled: bool = True,
        batch_invariant: bool = False,
        exec_published: bool = True,
        deterministic_exec: bool = False,
        fused_sum_ar: bool = False,
        compiling: bool = False,
        symmetric_alloc: bool = True,
        moe_runner_backend: MoeRunnerBackend = MoeRunnerBackend.AUTO,
        moe_runner_backend_explicit: bool = False,
        override_triton_config=None,
        override_triton_lookup=None,
        hidden_dtype: torch.dtype = torch.bfloat16,
        ids_dtype: torch.dtype = torch.int32,
        weights_dtype: torch.dtype = torch.float32,
        block_shape=None,
        w2_block_shape=None,
        extra_kwargs=None,
        w1_meta_device: bool = False,
    ):
        if block_shape is None:
            block_shape = [128, 128]
        hidden_states, w1, w2, w1s, w2s, topk_ids, topk_weights = _make_inputs(
            m=m,
            e=e,
            i=i,
            h=h,
            k_top=k_top,
            hidden_dtype=hidden_dtype,
            ids_dtype=ids_dtype,
            weights_dtype=weights_dtype,
        )
        if w1_meta_device:
            w1 = torch.empty(w1.shape, dtype=w1.dtype, device="meta")

        sym_state = {"entered": False, "active": False, "disabled": None}
        kernel_saw_sym_active = []

        @contextmanager
        def fake_use_symmetric_memory(group, disabled=False):
            sym_state["entered"] = True
            sym_state["disabled"] = disabled
            sym_state["active"] = True
            try:
                yield
            finally:
                sym_state["active"] = False

        def fake_sm120_moe(
            hs,
            w1_,
            w2_,
            w1s_,
            w2s_,
            ids_,
            wts_,
            *,
            routed_scaling_factor=None,
            inplace=False,
            out=None,
        ):
            kernel_saw_sym_active.append(sym_state["active"])
            target = hs if inplace else out
            target.fill_(3.0)
            return target

        fake_ctx = SimpleNamespace(
            is_config_namespace_published=lambda name: exec_published and name == "exec"
        )
        fake_exec = SimpleNamespace(
            deterministic=SimpleNamespace(
                enable_deterministic_inference=deterministic_exec
            ),
            moe=SimpleNamespace(enable_fused_moe_sum_all_reduce=fused_sum_ar),
        )
        fake_parallel = SimpleNamespace(tp_group=object())
        triton_out = torch.full((m, h), 7.0, dtype=hidden_dtype)
        triton_ret = triton_out.clone()

        real_empty = torch.empty
        real_empty_like = torch.empty_like
        alloc_stats = {"empty_calls": 0, "empty_like_sym_active": []}

        def spy_empty(*args, **kwargs):
            alloc_stats["empty_calls"] += 1
            return real_empty(*args, **kwargs)

        def spy_empty_like(*args, **kwargs):
            alloc_stats["empty_like_sym_active"].append(sym_state["active"])
            return real_empty_like(*args, **kwargs)

        kwargs = dict(
            inplace=inplace,
            use_fp8_w8a8=True,
            w1_scale=w1s,
            w2_scale=w2s,
            block_shape=block_shape,
            w2_block_shape=w2_block_shape,
        )
        if extra_kwargs:
            kwargs.update(extra_kwargs)

        with (
            mock.patch.object(
                fused_moe,
                "is_sm120",
                return_value=is_sm120,
            ) as mock_is_sm120,
            fused_moe.envs.SGLANG_ENABLE_SM120_FP8_BLOCK128_MOE.override(env_enabled),
            mock.patch.object(
                fused_moe,
                "is_batch_invariant_mode_enabled",
                return_value=batch_invariant,
            ),
            mock.patch.object(
                fused_moe,
                "get_moe_runner_backend",
                return_value=moe_runner_backend,
            ),
            mock.patch.object(
                fused_moe,
                "is_moe_runner_backend_explicit",
                return_value=moe_runner_backend_explicit,
            ),
            mock.patch.object(fused_moe, "get_context", return_value=fake_ctx),
            mock.patch.object(fused_moe, "get_exec", return_value=fake_exec),
            mock.patch.object(fused_moe, "get_parallel", return_value=fake_parallel),
            mock.patch.object(
                fused_moe,
                "is_allocation_symmetric",
                return_value=symmetric_alloc,
            ),
            mock.patch.object(
                fused_moe,
                "use_symmetric_memory",
                side_effect=fake_use_symmetric_memory,
            ),
            mock.patch.object(torch.compiler, "is_compiling", return_value=compiling),
            mock.patch.object(
                torch.Tensor,
                "is_cuda",
                new_callable=mock.PropertyMock,
                return_value=True,
            ),
            mock.patch.object(torch, "empty", side_effect=spy_empty),
            mock.patch.object(torch, "empty_like", side_effect=spy_empty_like),
            mock.patch.object(
                fused_moe,
                "_use_sm120_fp8_block128_moe",
                wraps=fused_moe._use_sm120_fp8_block128_moe,
            ) as spy_pred,
            mock.patch.object(
                fused_moe,
                "use_sm120_fp8_block128_moe",
                wraps=fused_moe.use_sm120_fp8_block128_moe,
            ) as spy_shape_pred,
            mock.patch.object(
                fused_moe,
                "sm120_fp8_block128_moe",
                side_effect=fake_sm120_moe,
            ) as mock_sm120,
            mock.patch.object(
                fused_moe,
                "_prepare_fused_moe_run",
                return_value=(None, None, False, False, None, None, None),
            ) as mock_prepare,
            mock.patch.object(
                fused_moe,
                "_fused_moe_kernel_sequence",
                return_value=triton_ret,
            ) as mock_triton,
        ):
            if override_triton_config is not None:
                with override_config(override_triton_config):
                    out = fused_moe.fused_experts_impl(
                        hidden_states, w1, w2, topk_weights, topk_ids, **kwargs
                    )
            elif override_triton_lookup is not None:
                with override_config_lookup(*override_triton_lookup):
                    out = fused_moe.fused_experts_impl(
                        hidden_states, w1, w2, topk_weights, topk_ids, **kwargs
                    )
            else:
                out = fused_moe.fused_experts_impl(
                    hidden_states, w1, w2, topk_weights, topk_ids, **kwargs
                )

        if compiling:
            mock_is_sm120.assert_not_called()

        self._last_spy_pred = spy_pred
        self._last_spy_shape_pred = spy_shape_pred
        return (
            out,
            hidden_states,
            mock_sm120,
            mock_prepare,
            mock_triton,
            sym_state,
            kernel_saw_sym_active,
            alloc_stats,
        )

    def test_routes_outplace_with_symmetric_memory_output_only(self):
        for m in (2, SM120_FP8_BLOCK128_MOE_MAX_M):
            with self.subTest(m=m):
                (
                    out,
                    hidden_states,
                    mock_sm120,
                    mock_prepare,
                    mock_triton,
                    sym_state,
                    kernel_saw_sym_active,
                    alloc_stats,
                ) = self._run_dispatch(m=m, inplace=False, symmetric_alloc=True)
                mock_sm120.assert_called_once()
                mock_prepare.assert_not_called()
                mock_triton.assert_not_called()
                self.assertIsNot(out, hidden_states)
                self.assertTrue(sym_state["entered"])
                self.assertFalse(sym_state["disabled"])
                # Output allocates once inside symmetric pool; kernel scratch runs outside.
                self.assertEqual(alloc_stats["empty_calls"], 0)
                self.assertEqual(alloc_stats["empty_like_sym_active"], [True])
                self.assertEqual(kernel_saw_sym_active, [False])
                self.assertTrue(torch.equal(out, torch.full_like(hidden_states, 3.0)))

    def test_routes_inplace_without_symmetric_memory_and_accepts_int64_ids(self):
        (
            out,
            hidden_states,
            mock_sm120,
            mock_prepare,
            mock_triton,
            sym_state,
            _,
            alloc_stats,
        ) = self._run_dispatch(
            m=1,
            inplace=True,
            ids_dtype=torch.int64,
            exec_published=False,
        )
        mock_sm120.assert_called_once()
        mock_prepare.assert_not_called()
        mock_triton.assert_not_called()
        self.assertIs(out, hidden_states)
        self.assertFalse(sym_state["entered"])
        self.assertEqual(alloc_stats["empty_calls"], 0)
        self.assertEqual(alloc_stats["empty_like_sym_active"], [])
        self.assertTrue(torch.equal(out, torch.full_like(hidden_states, 3.0)))

    def test_respects_kill_switch_and_runtime_guards(self):
        for label, opts, reaches_shape_pred in [
            ("env_disabled", dict(env_enabled=False), False),
            ("non_sm120", dict(is_sm120=False), False),
            ("batch_invariant", dict(batch_invariant=True), False),
            ("deterministic_exec", dict(deterministic_exec=True), False),
            ("fused_sum_ar", dict(fused_sum_ar=True), False),
            (
                "explicit_triton_backend",
                dict(
                    moe_runner_backend=MoeRunnerBackend.TRITON,
                    moe_runner_backend_explicit=True,
                ),
                False,
            ),
            ("compiling", dict(compiling=True), False),
            (
                "override_config",
                dict(override_triton_config={"BLOCK_SIZE_M": 16}),
                False,
            ),
            ("override_config_lookup", dict(override_triton_lookup=(32, 8)), False),
            ("m_above_max", dict(m=SM120_FP8_BLOCK128_MOE_MAX_M + 1), True),
            (
                "m_above_max_inplace",
                dict(m=SM120_FP8_BLOCK128_MOE_MAX_M + 1, inplace=True),
                True,
            ),
            ("m_16_fallback", dict(m=16), True),
            ("large_m_33", dict(m=33), True),
            ("fp16_hidden", dict(hidden_dtype=torch.float16), False),
            ("bf16_topk_weights", dict(weights_dtype=torch.bfloat16), False),
            ("bad_w2_block_shape", dict(w2_block_shape=[64, 64]), True),
            ("cross_device_w1", dict(w1_meta_device=True), False),
        ]:
            with self.subTest(case=label):
                (
                    _,
                    _,
                    mock_sm120,
                    mock_prepare,
                    mock_triton,
                    sym_state,
                    _,
                    alloc_stats,
                ) = self._run_dispatch(**opts)
                mock_sm120.assert_not_called()
                mock_prepare.assert_called_once()
                mock_triton.assert_called_once()
                self.assertEqual(self._last_spy_pred.call_count, 1)
                self.assertEqual(
                    self._last_spy_shape_pred.call_count,
                    1 if reaches_shape_pred else 0,
                )
                self.assertFalse(sym_state["entered"])
                self.assertEqual(alloc_stats["empty_calls"], 0)
                self.assertEqual(alloc_stats["empty_like_sym_active"], [])

    def test_skips_unsupported_quant_and_moe_modifiers(self):
        m, e, i, h = 2, 8, 256, 512
        dummy_bias1 = torch.zeros((e, 2 * i), dtype=torch.bfloat16)
        dummy_bias2 = torch.zeros((e, h), dtype=torch.bfloat16)
        dummy_a1_q = torch.zeros((m, h), dtype=torch.float8_e4m3fn)
        dummy_a1_s = torch.ones((m, h // 128), dtype=torch.float32)
        dummy_zp = torch.zeros((e, 2 * i), dtype=torch.int32)

        for label, extra in [
            ("b1", dict(b1=dummy_bias1)),
            ("b2", dict(b2=dummy_bias2)),
            ("a1_q", dict(a1_q=dummy_a1_q)),
            ("a1_scale", dict(a1_scale=dummy_a1_s)),
            ("a2_scale", dict(a2_scale=dummy_a1_s)),
            ("w1_zp", dict(w1_zp=dummy_zp)),
            ("w2_zp", dict(w2_zp=dummy_zp)),
            ("per_channel_quant", dict(per_channel_quant=True)),
            ("gelu", dict(activation="gelu")),
            ("ungated", dict(is_gated=False)),
            ("router_weight_on_input", dict(apply_router_weight_on_input=True)),
            ("gemm1_alpha", dict(gemm1_alpha=1.702, gemm1_limit=7.0)),
            ("gemm1_limit", dict(gemm1_limit=7.0)),
            ("swiglu_limit", dict(swiglu_limit=10.0)),
            ("no_combine", dict(no_combine=True)),
            ("defer_sum", dict(defer_sum=True)),
            ("fuse_swiglu_interleaved", dict(fuse_swiglu_interleaved=True)),
            (
                "no_combine_keep_router_weight",
                dict(no_combine_keep_router_weight=True),
            ),
        ]:
            with self.subTest(case=label):
                (
                    _,
                    _,
                    mock_sm120,
                    mock_prepare,
                    mock_triton,
                    sym_state,
                    _,
                    alloc_stats,
                ) = self._run_dispatch(extra_kwargs=extra)
                mock_sm120.assert_not_called()
                mock_prepare.assert_called_once()
                mock_triton.assert_called_once()
                self.assertEqual(self._last_spy_pred.call_count, 1)
                self.assertEqual(self._last_spy_shape_pred.call_count, 0)
                self.assertFalse(sym_state["entered"])
                self.assertEqual(alloc_stats["empty_calls"], 0)
                self.assertEqual(alloc_stats["empty_like_sym_active"], [])

    def test_explicit_triton_backend_and_sm121_auto_dispatch_gate(self):
        # auto, non-explicit triton, and explicit non-triton fallback (e.g. flashinfer_cutlass
        # falling back to TritonRunnerCore for FP8 layers) must all route to SM120 fast path.
        for label, backend, explicit in [
            ("auto", MoeRunnerBackend.AUTO, False),
            ("auto_resolved_triton", MoeRunnerBackend.TRITON, False),
            (
                "explicit_flashinfer_cutlass_fallback",
                MoeRunnerBackend.FLASHINFER_CUTLASS,
                True,
            ),
        ]:
            with self.subTest(backend_case=label):
                _, _, mock_sm120, mock_prepare, mock_triton, _, _, _ = (
                    self._run_dispatch(
                        moe_runner_backend=backend,
                        moe_runner_backend_explicit=explicit,
                    )
                )
                mock_sm120.assert_called_once()
                mock_prepare.assert_not_called()
                mock_triton.assert_not_called()

        # Auto-dispatch uses exact is_sm120() (12, 0) and excludes untested GB10 (12, 1).
        hs, w1, w2, w1s, w2s, ids, wts = _make_inputs(m=2, e=8, i=256, h=512, k_top=2)
        base_kwargs = dict(
            b1=None,
            b2=None,
            activation="silu",
            is_gated=True,
            apply_router_weight_on_input=False,
            use_fp8_w8a8=True,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
            w1_scale=w1s,
            w2_scale=w2s,
            w1_zp=None,
            w2_zp=None,
            a1_scale=None,
            a2_scale=None,
            block_shape=[128, 128],
            no_combine=False,
            gemm1_alpha=None,
            gemm1_limit=None,
            swiglu_limit=None,
            a1_q=None,
            fuse_swiglu_interleaved=False,
            defer_sum=False,
            no_combine_keep_router_weight=False,
            w2_block_shape=None,
        )
        fake_ctx = SimpleNamespace(is_config_namespace_published=lambda _: False)
        for cap, expected in [
            ((12, 0), True),
            ((12, 1), False),
            ((9, 0), False),
            ((10, 0), False),
        ]:
            with self.subTest(capability=cap):
                device_utils.is_sm120.cache_clear()
                try:
                    with (
                        mock.patch.object(device_utils, "is_cuda", return_value=True),
                        mock.patch.object(
                            torch.cuda, "get_device_capability", return_value=cap
                        ),
                        fused_moe.envs.SGLANG_ENABLE_SM120_FP8_BLOCK128_MOE.override(
                            True
                        ),
                        mock.patch.object(
                            fused_moe,
                            "is_batch_invariant_mode_enabled",
                            return_value=False,
                        ),
                        mock.patch.object(
                            fused_moe,
                            "get_moe_runner_backend",
                            return_value=MoeRunnerBackend.AUTO,
                        ),
                        mock.patch.object(
                            fused_moe,
                            "is_moe_runner_backend_explicit",
                            return_value=False,
                        ),
                        mock.patch.object(
                            fused_moe, "get_context", return_value=fake_ctx
                        ),
                        mock.patch.object(
                            torch.Tensor,
                            "is_cuda",
                            new_callable=mock.PropertyMock,
                            return_value=True,
                        ),
                    ):
                        self.assertIs(
                            fused_moe._use_sm120_fp8_block128_moe(
                                hs, w1, w2, wts, ids, **base_kwargs
                            ),
                            expected,
                        )
                finally:
                    device_utils.is_sm120.cache_clear()

    def test_alignment_contiguity_and_ndim_guards(self):
        hs, w1, w2, w1s, w2s, ids, wts = _make_inputs(m=2, e=8, i=256, h=512, k_top=2)
        # Contiguous views offset by 1 element so they actually exercise data_ptr() % 16 == 0.
        hs_misaligned = torch.zeros(2 * 512 + 1, dtype=torch.bfloat16)[1:].view(2, 512)
        self.assertTrue(hs_misaligned.is_contiguous())
        self.assertNotEqual(hs_misaligned.data_ptr() % 16, 0)

        w1_misaligned = (
            torch.zeros(8 * 512 * 512 + 1, dtype=torch.uint8)[1:]
            .view(8, 512, 512)
            .view(torch.float8_e4m3fn)
        )
        self.assertTrue(w1_misaligned.is_contiguous())
        self.assertNotEqual(w1_misaligned.data_ptr() % 16, 0)

        w2_misaligned = (
            torch.zeros(8 * 512 * 256 + 1, dtype=torch.uint8)[1:]
            .view(8, 512, 256)
            .view(torch.float8_e4m3fn)
        )
        self.assertTrue(w2_misaligned.is_contiguous())
        self.assertNotEqual(w2_misaligned.data_ptr() % 16, 0)

        hs_non_contig = torch.zeros((2, 513), dtype=torch.bfloat16)[:, 1:]
        self.assertFalse(hs_non_contig.is_contiguous())
        w1s_non_contig = w1s.transpose(1, 2)

        base_kwargs = dict(
            b1=None,
            b2=None,
            activation="silu",
            is_gated=True,
            apply_router_weight_on_input=False,
            use_fp8_w8a8=True,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
            w1_scale=w1s,
            w2_scale=w2s,
            w1_zp=None,
            w2_zp=None,
            a1_scale=None,
            a2_scale=None,
            block_shape=[128, 128],
            no_combine=False,
            gemm1_alpha=None,
            gemm1_limit=None,
            swiglu_limit=None,
            a1_q=None,
            fuse_swiglu_interleaved=False,
            defer_sum=False,
            no_combine_keep_router_weight=False,
            w2_block_shape=None,
        )
        fake_ctx = SimpleNamespace(is_config_namespace_published=lambda _: False)

        with (
            mock.patch.object(fused_moe, "is_sm120", return_value=True),
            fused_moe.envs.SGLANG_ENABLE_SM120_FP8_BLOCK128_MOE.override(True),
            mock.patch.object(
                fused_moe, "is_batch_invariant_mode_enabled", return_value=False
            ),
            mock.patch.object(
                fused_moe,
                "get_moe_runner_backend",
                return_value=MoeRunnerBackend.AUTO,
            ),
            mock.patch.object(
                fused_moe,
                "is_moe_runner_backend_explicit",
                return_value=False,
            ),
            mock.patch.object(fused_moe, "get_context", return_value=fake_ctx),
            mock.patch.object(
                torch.Tensor,
                "is_cuda",
                new_callable=mock.PropertyMock,
                return_value=True,
            ),
        ):
            self.assertTrue(
                fused_moe._use_sm120_fp8_block128_moe(
                    hs, w1, w2, wts, ids, **base_kwargs
                )
            )
            self.assertFalse(
                fused_moe._use_sm120_fp8_block128_moe(
                    hs_misaligned, w1, w2, wts, ids, **base_kwargs
                )
            )
            self.assertFalse(
                fused_moe._use_sm120_fp8_block128_moe(
                    hs, w1_misaligned, w2, wts, ids, **base_kwargs
                )
            )
            self.assertFalse(
                fused_moe._use_sm120_fp8_block128_moe(
                    hs, w1, w2_misaligned, wts, ids, **base_kwargs
                )
            )
            self.assertFalse(
                fused_moe._use_sm120_fp8_block128_moe(
                    hs_non_contig, w1, w2, wts, ids, **base_kwargs
                )
            )
            self.assertFalse(
                fused_moe._use_sm120_fp8_block128_moe(
                    hs.unsqueeze(0), w1, w2, wts, ids, **base_kwargs
                )
            )
            self.assertFalse(
                fused_moe._use_sm120_fp8_block128_moe(
                    hs, w1, w2, wts, ids.to(torch.int16), **base_kwargs
                )
            )
            self.assertFalse(
                fused_moe._use_sm120_fp8_block128_moe(
                    hs, w1, w2, wts, ids, **{**base_kwargs, "w1_scale": w1s_non_contig}
                )
            )
            self.assertFalse(
                fused_moe._use_sm120_fp8_block128_moe(
                    hs, w1, w2, wts, ids, **{**base_kwargs, "w1_scale": w1s[:, :1, :]}
                )
            )
            self.assertFalse(
                fused_moe._use_sm120_fp8_block128_moe(
                    hs, w1, w2, wts, ids, **{**base_kwargs, "w2_scale": w2s[:, :1, :]}
                )
            )

    def test_jit_module_requires_sm12x_arch(self):
        def _cuda_arch(major: int, minor: int) -> CudaArch:
            arch = CudaArch()
            arch.props = SimpleNamespace(major=major, minor=minor)
            return arch

        def _hip_arch(gcn_arch: str) -> HipArch:
            arch = HipArch()
            arch.props = SimpleNamespace(gcnArchName=gcn_arch)
            return arch

        cases = [
            ("sm90", _cuda_arch(9, 0), False),
            ("sm100", _cuda_arch(10, 0), False),
            ("sm120", _cuda_arch(12, 0), True),
            ("sm121", _cuda_arch(12, 1), True),
            ("sm130", _cuda_arch(13, 0), False),
            ("gfx950", _hip_arch("gfx950"), False),
            ("cpu", DeviceArch(), False),
        ]
        for label, arch, expected in cases:
            with self.subTest(arch=label):
                fake_mod = object()
                with (
                    mock.patch.object(arch_module, "_DEVICE_ARCH", arch),
                    mock.patch.object(
                        sm120_moe_mod, "is_arch_support_pdl", return_value=True
                    ),
                    mock.patch.object(
                        sm120_moe_mod, "load_jit", return_value=fake_mod
                    ) as mock_load_jit,
                ):
                    if expected:
                        res = sm120_moe_mod._jit_sm120_fp8_block128_moe_module.__wrapped__(
                            False
                        )
                        self.assertIs(res, fake_mod)
                        mock_load_jit.assert_called_once()
                    else:
                        with self.assertRaisesRegex(RuntimeError, "SM12x"):
                            sm120_moe_mod._jit_sm120_fp8_block128_moe_module.__wrapped__(
                                False
                            )
                        mock_load_jit.assert_not_called()

        # Direct call on CPU tensors fails cleanly with RuntimeError before JIT.
        hs, w1, w2, w1s, w2s, ids, wts = _make_inputs(m=1, e=4, i=128, h=256, k_top=2)
        with self.assertRaisesRegex(RuntimeError, "CUDA"):
            sm120_fp8_block128_moe(hs, w1, w2, w1s, w2s, ids, wts)

        # Direct call pre-validation rejects invalid M/K_top/ids dtype before JIT load or scratch alloc.
        for label, bad_hs, bad_ids, bad_wts in [
            (
                "m_zero",
                torch.zeros((0, 256), dtype=torch.bfloat16),
                torch.zeros((0, 2), dtype=torch.int32),
                torch.ones((0, 2), dtype=torch.float32),
            ),
            (
                "m_17",
                torch.zeros((17, 256), dtype=torch.bfloat16),
                torch.zeros((17, 2), dtype=torch.int32),
                torch.ones((17, 2), dtype=torch.float32),
            ),
            (
                "k_top_17",
                hs,
                torch.zeros((1, 17), dtype=torch.int32),
                torch.ones((1, 17), dtype=torch.float32),
            ),
            ("ids_int16", hs, ids.to(torch.int16), wts),
        ]:
            with self.subTest(prevalidate=label):
                with (
                    mock.patch.object(
                        torch.Tensor,
                        "is_cuda",
                        new_callable=mock.PropertyMock,
                        return_value=True,
                    ),
                    mock.patch.object(
                        sm120_moe_mod, "_jit_sm120_fp8_block128_moe_module"
                    ) as mock_jit,
                    mock.patch.object(torch, "empty") as mock_empty,
                ):
                    with self.assertRaises(RuntimeError):
                        sm120_moe_mod._launch_sm120_fp8_block128_moe(
                            bad_hs, w1, w2, w1s, w2s, bad_ids, bad_wts, bad_hs, 1.0
                        )
                    mock_jit.assert_not_called()
                    mock_empty.assert_not_called()

    def test_wrapper_zero_scale_and_inplace_out_conflict(self):
        hs, w1, w2, w1s, w2s, ids, wts = _make_inputs(m=1, e=4, i=128, h=256, k_top=2)
        seen_scale = []

        def fake_out_op(*args):
            seen_scale.append(args[-1])

        with mock.patch(
            "sglang.kernels.ops.moe.sm120_fp8_block128_moe._sm120_fp8_block128_moe_out",
            side_effect=fake_out_op,
        ):
            sm120_fp8_block128_moe(
                hs, w1, w2, w1s, w2s, ids, wts, routed_scaling_factor=0.0
            )
        self.assertEqual(seen_scale, [0.0])

        with self.assertRaises(ValueError):
            sm120_fp8_block128_moe(
                hs,
                w1,
                w2,
                w1s,
                w2s,
                ids,
                wts,
                inplace=True,
                out=torch.empty_like(hs),
            )

    def test_predicate_boundaries_and_registry(self):
        from sglang.kernels.ops import moe as _moe_ops  # noqa: F401
        from sglang.kernels.registry import registry
        from sglang.kernels.spec import KernelBackend, PlatformInfo

        # Accepted shapes (Qwen4/3.5, TP=2/4, Qwen3-235B, DeepSeek-V3, exact 47 KB dynamic SMEM)
        self.assertTrue(use_sm120_fp8_block128_moe(1, 256, 512, 2048, 8, [128, 128]))
        self.assertTrue(use_sm120_fp8_block128_moe(1, 256, 128, 2048, 8, [128, 128]))
        self.assertTrue(use_sm120_fp8_block128_moe(1, 256, 2048, 7168, 8, [128, 128]))
        self.assertTrue(
            use_sm120_fp8_block128_moe(
                SM120_FP8_BLOCK128_MOE_MAX_M,
                256,
                2048,
                7168,
                8,
                [128, 128],
                [128, 128],
            )
        )
        # Max K_top at MAX_M (M = 8, K_top = 16 -> R = 128 <= 256).
        self.assertTrue(
            use_sm120_fp8_block128_moe(
                SM120_FP8_BLOCK128_MOE_MAX_M, 256, 512, 2048, 16, [128, 128]
            )
        )
        # Exact M=1 K1 47 KB dynamic SMEM boundary: H=24064 -> 48128 B == 47 * 1024
        self.assertTrue(use_sm120_fp8_block128_moe(1, 8, 128, 24064, 1, [128, 128]))
        # Exact M=1 K2 SMEM boundary for K_top=8: 8*2944*2 + 32 + 32 = 47168 <= 48128
        self.assertTrue(use_sm120_fp8_block128_moe(1, 16, 2944, 2048, 8, [128, 128]))
        # Path B (M>=2) K-slabbing caps dynamic SMEM at <= 16 KB for arbitrary H/I.
        self.assertTrue(use_sm120_fp8_block128_moe(4, 16, 6144, 6144, 4, [128, 128]))
        self.assertTrue(use_sm120_fp8_block128_moe(2, 8, 24576, 24576, 2, [128, 128]))

        # Rejected shapes (bounds, multiples, SMEM overflow, bad block_shape)
        self.assertFalse(use_sm120_fp8_block128_moe(0, 256, 512, 2048, 8, [128, 128]))
        self.assertFalse(
            use_sm120_fp8_block128_moe(
                SM120_FP8_BLOCK128_MOE_MAX_M + 1, 256, 512, 2048, 8, [128, 128]
            )
        )
        self.assertFalse(use_sm120_fp8_block128_moe(16, 256, 512, 2048, 8, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_moe(33, 256, 512, 2048, 8, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_moe(1, 0, 512, 2048, 8, [128, 128]))
        self.assertFalse(
            use_sm120_fp8_block128_moe(1, 1 << 31, 512, 2048, 8, [128, 128])
        )
        self.assertFalse(use_sm120_fp8_block128_moe(1, 256, 64, 2048, 8, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_moe(1, 256, 512, 64, 8, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_moe(1, 256, 192, 2048, 8, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_moe(1, 256, 512, 2048, 0, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_moe(1, 256, 512, 2048, 17, [128, 128]))
        # M=1 K1/K2 dynamic SMEM > 47 KB (48128 B): H=24192 (48384 B), H=24576 (49152 B),
        # and K_top=8 I=3072 (49216 B).
        self.assertFalse(use_sm120_fp8_block128_moe(1, 16, 3072, 2048, 8, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_moe(1, 8, 512, 24192, 1, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_moe(1, 8, 512, 24576, 2, [128, 128]))
        # Path B (M>=2) K-slabbing handles arbitrarily large H/I in <= 16 KB dynamic SMEM.
        self.assertTrue(use_sm120_fp8_block128_moe(2, 8, 24704, 24704, 2, [128, 128]))
        self.assertFalse(use_sm120_fp8_block128_moe(1, 256, 512, 2048, 8, [64, 64]))
        self.assertFalse(use_sm120_fp8_block128_moe(1, 256, 512, 2048, 8, None))
        self.assertFalse(
            use_sm120_fp8_block128_moe(1, 256, 512, 2048, 8, [128, 128], [64, 128])
        )

        spec = registry.get_backend("moe.sm120_fp8_block128_moe", KernelBackend.JIT)
        self.assertIs(spec.load(), sm120_fp8_block128_moe)
        sm120 = PlatformInfo(device_type="cuda", cuda_arch_major=12, cuda_arch_minor=0)
        sm121 = PlatformInfo(device_type="cuda", cuda_arch_major=12, cuda_arch_minor=1)
        sm90 = PlatformInfo(device_type="cuda", cuda_arch_major=9, cuda_arch_minor=0)
        sm100 = PlatformInfo(device_type="cuda", cuda_arch_major=10, cuda_arch_minor=0)
        sm130 = PlatformInfo(device_type="cuda", cuda_arch_major=13, cuda_arch_minor=0)
        hip = PlatformInfo(device_type="hip")
        self.assertTrue(spec.is_available(sm120))
        self.assertTrue(spec.is_available(sm121))
        self.assertFalse(spec.is_available(sm90))
        self.assertFalse(spec.is_available(sm100))
        self.assertFalse(spec.is_available(sm130))
        self.assertFalse(spec.is_available(hip))


if __name__ == "__main__":
    unittest.main()
