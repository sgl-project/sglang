"""CPU routing, ABI-compatibility and fallback contracts for GDN ReplaySSM PLA."""

import ast
import inspect
import sys
import textwrap
import unittest
from contextlib import ExitStack
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode as gdn_mod
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.kernels import gdn_replayssm as sail_mod
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=10, suite="extra-test-1-gpu-ppu")


class TestNonSailArgumentCollection(CustomTestCase):
    def test_all_dispatch_wrappers_short_circuit_before_locals(self):
        for name in (
            "gdn_replayssm_spec_decode",
            "commit_gdn_replayssm_spec",
            "commit_gdn_replayssm_circular",
            "commit_gdn_replayssm_after_verify",
        ):
            with self.subTest(entry=name):
                tree = ast.parse(
                    textwrap.dedent(inspect.getsource(getattr(gdn_mod, name)))
                )
                checks = [
                    node.test
                    for node in ast.walk(tree)
                    if isinstance(node, ast.If)
                    and any(
                        isinstance(call, ast.Call)
                        and isinstance(call.func, ast.Name)
                        and call.func.id == "_try_sail_replayssm"
                        for call in ast.walk(node.test)
                    )
                ]
                self.assertEqual(len(checks), 1)
                guard = checks[0]
                self.assertIsInstance(guard, ast.BoolOp)
                self.assertIsInstance(guard.op, ast.And)
                self.assertEqual(ast.unparse(guard.values[0]), "is_sail()")

    def test_dispatch_helper_does_not_repeat_the_platform_check(self):
        with (
            patch.object(
                gdn_mod,
                "is_sail",
                side_effect=AssertionError("duplicate platform check"),
            ),
            patch.object(sail_mod, "try_dispatch", return_value=True) as dispatch,
        ):
            self.assertTrue(
                gdn_mod._try_sail_replayssm("commit_gdn_replayssm_spec", {})
            )
        dispatch.assert_called_once_with("commit_gdn_replayssm_spec", {})


class _FakeTritonKernel:
    def __init__(self, launcher):
        self._launcher = launcher

    def __getitem__(self, _grid):
        return self._launcher


def _make_fake_pla_module(*, legacy_cursor=False):
    mod = ModuleType("pla.decode.gdn_replayssm_sglang")
    calls = {}

    def verify(**kwargs):
        calls["verify"] = kwargs
        kwargs["out"].fill_(3.25)
        return kwargs["out"]

    if legacy_cursor:

        def cursors(
            write_pos,
            cache_base,
            is_flush,
            num_accepted,
            replay_indices,
            max_cache_len,
            max_spec_len,
            fold_every_commit=False,
            cache_buf_len=None,
            null_block_id=0,
        ):
            calls["cursors"] = dict(replay_indices=replay_indices)

    else:

        def cursors(
            write_pos,
            cache_base,
            is_flush,
            num_accepted,
            replay_indices,
            state_batch_indices,
            max_cache_len,
            max_spec_len,
            fold_every_commit=False,
            cache_buf_len=None,
            null_block_id=0,
        ):
            calls["cursors"] = dict(
                write_pos=write_pos,
                cache_base=cache_base,
                is_flush=is_flush,
                num_accepted=num_accepted,
                replay_indices=replay_indices,
                state_batch_indices=state_batch_indices,
                max_cache_len=max_cache_len,
                max_spec_len=max_spec_len,
                fold_every_commit=fold_every_commit,
                cache_buf_len=cache_buf_len,
                null_block_id=null_block_id,
            )
            write_pos.add_(1)

    def circular(**kwargs):
        calls["circular"] = kwargs
        kwargs["checkpoint_state"].add_(1.0)

    def after_verify(**kwargs):
        calls["after_verify"] = kwargs
        kwargs["write_pos"].add_(2)
        kwargs["spec_state"].temporal.add_(2.0)

    mod.gdn_replayssm_spec_decode = verify
    mod.commit_gdn_replayssm_spec = cursors
    mod.commit_gdn_replayssm_circular = circular
    mod.commit_gdn_replayssm_after_verify = after_verify
    return mod, calls


def _make_verify_inputs(
    *,
    B=3,
    H=2,
    HV=4,
    K=128,
    V=128,
    T=4,
    L=16,
    state_dtype=torch.float32,
    bias_dtype=torch.bfloat16,
    strided_qkv=True,
    with_residuals=False,
    with_beta=False,
    is_flush_dtype=torch.int8,
    launch_mode="verify",
):
    tokens = B * T
    if strided_qkv:
        packed = torch.randn(tokens, (2 * H * K + HV * V), dtype=torch.bfloat16)
        q_raw, k_raw, v_raw = torch.split(packed, [H * K, H * K, HV * V], dim=-1)
        q = q_raw.reshape(tokens, H, K)
        k = k_raw.reshape(tokens, H, K)
        v = v_raw.reshape(tokens, HV, V)
    else:
        q = torch.randn(tokens, H, K, dtype=torch.bfloat16)
        k = torch.randn(tokens, H, K, dtype=torch.bfloat16)
        v = torch.randn(tokens, HV, V, dtype=torch.bfloat16)
    slots = B + 2
    replay_slots = B + 3
    return dict(
        q=q,
        k=k,
        v=v,
        a=torch.randn(tokens, HV, dtype=torch.bfloat16),
        b=torch.randn(tokens, HV, dtype=torch.bfloat16),
        A_log=torch.randn(HV, dtype=bias_dtype),
        dt_bias=torch.randn(HV, dtype=bias_dtype),
        checkpoint_state=torch.zeros(slots, HV, V, K, dtype=state_dtype),
        d_cache=torch.zeros(replay_slots, HV, L, V, dtype=torch.bfloat16),
        k_cache=torch.zeros(replay_slots, H, L, K, dtype=torch.bfloat16),
        g_cache=torch.zeros(replay_slots, HV, L, dtype=torch.float32),
        rawv_cache=(
            torch.zeros(replay_slots, HV, L, V, dtype=torch.bfloat16)
            if (with_residuals or with_beta)
            else None
        ),
        rawk_cache=(
            torch.zeros(replay_slots, H, L, K, dtype=torch.bfloat16)
            if (with_residuals or with_beta)
            else None
        ),
        beta_cache=(
            torch.zeros(replay_slots, HV, L, dtype=torch.float32) if with_beta else None
        ),
        out=torch.zeros(tokens, HV, V, dtype=torch.bfloat16),
        query_start_loc=torch.arange(0, tokens + 1, T, dtype=torch.int32),
        ssm_state_indices=torch.tensor([1, -1, 2][:B], dtype=torch.int32),
        replay_indices=torch.arange(B, dtype=torch.int32),
        write_pos=torch.zeros(replay_slots, dtype=torch.int32),
        cache_base=torch.zeros(replay_slots, dtype=torch.int32),
        is_flush=torch.zeros(replay_slots, dtype=is_flush_dtype),
        max_cache_len=L,
        max_spec_len=T,
        null_block_id=-1,
        launch_mode=launch_mode,
        dot_precision="tf32",
    )


def _make_commit_inputs(
    *,
    layers=2,
    B=3,
    H=2,
    HV=4,
    K=128,
    V=128,
    L=16,
    state_dtype=torch.float32,
    with_residuals=False,
    with_tracking=False,
    is_flush_dtype=torch.int8,
):
    slots = B + 2
    replay_slots = B + 3
    return dict(
        checkpoint_state=torch.zeros(layers, slots, HV, V, K, dtype=state_dtype),
        d_cache=torch.zeros(layers, replay_slots, HV, L, V, dtype=torch.bfloat16),
        k_cache=torch.zeros(layers, replay_slots, H, L, K, dtype=torch.bfloat16),
        g_cache=torch.zeros(layers, replay_slots, HV, L, dtype=torch.float32),
        d_residual_cache=(
            torch.zeros(layers, replay_slots, HV, L, V, dtype=torch.bfloat16)
            if with_residuals
            else None
        ),
        k_residual_cache=(
            torch.zeros(layers, replay_slots, H, L, K, dtype=torch.bfloat16)
            if with_residuals
            else None
        ),
        state_batch_indices=torch.tensor([1, -1, 2][:B], dtype=torch.int32),
        replay_indices=torch.arange(B, dtype=torch.int32),
        write_pos=torch.zeros(replay_slots, dtype=torch.int32),
        cache_base=torch.zeros(replay_slots, dtype=torch.int32),
        is_flush=torch.zeros(replay_slots, dtype=is_flush_dtype),
        accept_lens=torch.tensor([2, 0, 4][:B], dtype=torch.int32),
        mamba_track_indices=(
            torch.tensor([3, -1, 4][:B], dtype=torch.int32) if with_tracking else None
        ),
        mamba_steps_to_track=(
            torch.tensor([1, -1, 2][:B], dtype=torch.int32) if with_tracking else None
        ),
        null_block_id=-1,
    )


def _make_after_verify_inputs(
    *,
    layers=2,
    B=3,
    H=2,
    HV=4,
    K=128,
    V=128,
    L=16,
    T=4,
    fold_every_commit=True,
    max_spec_len=None,
    with_tracking=True,
    with_src_remap=True,
):
    commit = _make_commit_inputs(
        layers=layers,
        B=B,
        H=H,
        HV=HV,
        K=K,
        V=V,
        L=L,
        state_dtype=torch.bfloat16,
        with_residuals=True,
        with_tracking=with_tracking,
    )
    slots = commit["checkpoint_state"].shape[1]
    dim, width = 16, 3
    pool = torch.zeros(layers, slots, dim, width, dtype=torch.bfloat16)
    window = torch.zeros(layers, B + 1, T, dim, width, dtype=torch.bfloat16)
    spec_state = SimpleNamespace(
        temporal=commit["checkpoint_state"],
        replayssm_d=commit["d_cache"],
        replayssm_k=commit["k_cache"],
        replayssm_g=commit["g_cache"],
        replayssm_rawv=commit["d_residual_cache"],
        replayssm_rawk=commit["k_residual_cache"],
        conv=[pool],
        intermediate_conv_window=[window],
    )
    return dict(
        spec_state=spec_state,
        write_pos=commit["write_pos"],
        cache_base=commit["cache_base"],
        is_flush=commit["is_flush"],
        state_batch_indices=commit["state_batch_indices"],
        replay_indices=commit["replay_indices"],
        accept_lens=commit["accept_lens"],
        last_correct_step_indices=torch.tensor([1, -1, 3][:B], dtype=torch.int32),
        fold_every_commit=fold_every_commit,
        max_spec_len=max_spec_len,
        mamba_track_indices=commit["mamba_track_indices"],
        mamba_steps_to_track=commit["mamba_steps_to_track"],
        src_indices_raw=(
            torch.tensor([2, 0, 1][:B], dtype=torch.int32) if with_src_remap else None
        ),
        null_block_id=-1,
    )


class TestGDNReplaySSMPLADispatch(CustomTestCase):
    def _pla_env(
        self,
        *,
        pla_mod,
        sail=True,
        enabled=True,
        pla_device=True,
    ):
        stack = ExitStack()
        sail_mod._get_pla_gdn_replayssm_module_cached.cache_clear()
        stack.callback(sail_mod._get_pla_gdn_replayssm_module_cached.cache_clear)
        stack.enter_context(envs.SGLANG_SAIL_PLA.override(enabled))
        stack.enter_context(patch.object(gdn_mod, "is_sail", return_value=sail))
        stack.enter_context(patch.object(sail_mod, "is_sail", return_value=sail))
        if pla_device:
            stack.enter_context(
                patch.object(sail_mod, "_is_pla_device", return_value=True)
            )
        if pla_mod is not None:
            stack.enter_context(
                patch.dict(sys.modules, {"pla.decode.gdn_replayssm_sglang": pla_mod})
            )
        else:
            stack.enter_context(
                patch.dict(sys.modules, {"pla.decode.gdn_replayssm_sglang": None})
            )
        return stack

    def test_verify_routes_to_pla_widens_bf16_params_and_respects_env_switch(self):
        pla_mod, calls = _make_fake_pla_module()
        kwargs = _make_verify_inputs(bias_dtype=torch.bfloat16, strided_qkv=True)
        triton_spec = Mock(side_effect=lambda *a, **kw: kwargs["out"].fill_(-2.0))

        with (
            self._pla_env(pla_mod=pla_mod, enabled=True),
            patch.object(gdn_mod, "_launch_gdn_spec", triton_spec),
        ):
            out = gdn_mod.gdn_replayssm_spec_decode(**kwargs)

        self.assertIs(out, kwargs["out"])
        self.assertTrue(torch.equal(out, torch.full_like(out, 3.25)))
        self.assertEqual(triton_spec.call_count, 0)
        # Strided QKV passes through zero-copy; BF16 A_log/dt_bias widen exactly.
        self.assertIs(calls["verify"]["q"], kwargs["q"])
        self.assertEqual(calls["verify"]["A_log"].dtype, torch.float32)
        self.assertEqual(calls["verify"]["dt_bias"].dtype, torch.float32)
        self.assertTrue(
            torch.equal(calls["verify"]["dt_bias"], kwargs["dt_bias"].float())
        )
        self.assertEqual(kwargs["dt_bias"].dtype, torch.bfloat16)

        # Repeated hot-path probes hit the lru_cache without re-importing.
        with (
            self._pla_env(pla_mod=pla_mod, enabled=True),
            patch.object(
                sail_mod.importlib, "import_module", return_value=pla_mod
            ) as import_mock,
        ):
            self.assertIs(sail_mod._pla_gdn_replayssm_module(), pla_mod)
            self.assertIs(sail_mod._pla_gdn_replayssm_module(), pla_mod)
            self.assertEqual(import_mock.call_count, 1)

        # Disabling SGLANG_SAIL_PLA routes back to Triton.
        calls.clear()
        with (
            self._pla_env(pla_mod=pla_mod, enabled=False),
            patch.object(gdn_mod, "_launch_gdn_spec", triton_spec),
        ):
            out = gdn_mod.gdn_replayssm_spec_decode(**kwargs)
        self.assertEqual(calls, {})
        self.assertEqual(triton_spec.call_count, 1)
        self.assertTrue(torch.equal(out, torch.full_like(out, -2.0)))

        # Real CPU tensors never enter PLA even on a SAIL host with the switch on.
        triton_spec.reset_mock()
        with (
            self._pla_env(pla_mod=pla_mod, enabled=True, pla_device=False),
            patch.object(gdn_mod, "_launch_gdn_spec", triton_spec),
        ):
            gdn_mod.gdn_replayssm_spec_decode(**kwargs)
        self.assertEqual(calls, {})
        self.assertEqual(triton_spec.call_count, 1)

    def test_verify_falls_back_on_unsupported_shapes_and_legacy_pla(self):
        cases = (
            ("non_power_of_two_K", dict(K=96, V=128)),
            ("non_power_of_two_L", dict(L=12)),
            ("oversized_K", dict(K=512, V=128)),
            ("shared_mem_overflow", dict(K=256, V=128, T=16, L=16)),
            ("too_many_spec_steps", dict(T=33, L=64)),
        )
        for label, overrides in cases:
            with self.subTest(case=label):
                pla_mod, calls = _make_fake_pla_module()
                kwargs = _make_verify_inputs(**overrides)
                triton_spec = Mock(
                    side_effect=lambda *a, **kw: kwargs["out"].fill_(-5.0)
                )
                with (
                    self._pla_env(pla_mod=pla_mod, enabled=True),
                    patch.object(gdn_mod, "_launch_gdn_spec", triton_spec),
                ):
                    out = gdn_mod.gdn_replayssm_spec_decode(**kwargs)
                self.assertEqual(calls, {})
                self.assertEqual(triton_spec.call_count, 1)
                self.assertTrue(torch.equal(out, torch.full_like(out, -5.0)))

        # Legacy PLA lacking state_batch_indices on commit_gdn_replayssm_spec falls back.
        legacy_mod, legacy_calls = _make_fake_pla_module(legacy_cursor=True)
        kwargs = _make_verify_inputs()
        triton_spec = Mock()
        with (
            self._pla_env(pla_mod=legacy_mod, enabled=True),
            patch.object(gdn_mod, "_launch_gdn_spec", triton_spec),
        ):
            gdn_mod.gdn_replayssm_spec_decode(**kwargs)
        self.assertEqual(legacy_calls, {})
        self.assertEqual(triton_spec.call_count, 1)

        # Missing exact-fold raw buffers raises before entering either backend.
        pla_mod, calls = _make_fake_pla_module()
        bad = _make_verify_inputs(launch_mode="both", with_beta=False)
        with (
            self._pla_env(pla_mod=pla_mod, enabled=True),
            self.assertRaisesRegex(ValueError, "raw replay buffers are required"),
        ):
            gdn_mod.gdn_replayssm_spec_decode(**bad)
        self.assertEqual(calls, {})

    def test_non_sail_never_imports_the_vendor_backend(self):
        pla_mod, calls = _make_fake_pla_module()
        kwargs = _make_verify_inputs()
        with (
            self._pla_env(pla_mod=pla_mod, sail=False),
            patch.object(
                gdn_mod,
                "locals",
                create=True,
                side_effect=AssertionError("Non-SAIL must not collect PLA arguments"),
            ),
            patch.object(sail_mod, "try_dispatch") as dispatch,
            patch.object(gdn_mod, "_launch_gdn_spec") as triton_spec,
        ):
            result = gdn_mod.gdn_replayssm_spec_decode(**kwargs)
        self.assertIs(result, kwargs["out"])
        dispatch.assert_not_called()
        triton_spec.assert_called_once()
        self.assertEqual(calls, {})

    def test_cursors_dispatch_and_validation(self):
        pla_mod, calls = _make_fake_pla_module()
        wp = torch.zeros(5, dtype=torch.int32)
        cb = torch.zeros(5, dtype=torch.int32)
        fl = torch.zeros(5, dtype=torch.int8)
        acc = torch.tensor([1, 2, 3], dtype=torch.int32)
        replay = torch.tensor([0, 1, 2], dtype=torch.int32)
        slots = torch.tensor([4, -1, 5], dtype=torch.int32)

        with self._pla_env(pla_mod=pla_mod, enabled=True):
            gdn_mod.commit_gdn_replayssm_spec(
                wp, cb, fl, acc, replay, slots, 16, None, fold_every_commit=True
            )
        self.assertIs(calls["cursors"]["state_batch_indices"], slots)
        self.assertIsNone(calls["cursors"]["max_spec_len"])
        self.assertTrue(torch.equal(wp, torch.ones_like(wp)))

        # Lazy fold without max_spec_len still raises ValueError before dispatch.
        calls.clear()
        with (
            self._pla_env(pla_mod=pla_mod, enabled=True),
            self.assertRaisesRegex(ValueError, "lazy fold needs max_spec_len"),
        ):
            gdn_mod.commit_gdn_replayssm_spec(
                wp, cb, fl, acc, replay, slots, 16, None, fold_every_commit=False
            )
        self.assertEqual(calls, {})

        # Bool flush tensor is unsupported by PLA's in-place ABI -> falls back to Triton.
        triton_cursor = Mock()
        triton_launcher = Mock(return_value=triton_cursor)
        with (
            self._pla_env(pla_mod=pla_mod, enabled=True),
            patch.object(
                gdn_mod,
                "_advance_gdn_spec_cursors_kernel",
                _FakeTritonKernel(triton_launcher),
            ),
        ):
            gdn_mod.commit_gdn_replayssm_spec(
                wp,
                cb,
                torch.zeros(5, dtype=torch.bool),
                acc,
                replay,
                slots,
                16,
                4,
                fold_every_commit=False,
            )
        self.assertEqual(calls, {})
        self.assertEqual(triton_launcher.call_count, 1)

    def test_circular_commit_routes_and_guards_shared_memory(self):
        pla_mod, calls = _make_fake_pla_module()
        kwargs = _make_commit_inputs(
            state_dtype=torch.bfloat16, with_residuals=True, with_tracking=True
        )
        with self._pla_env(pla_mod=pla_mod, enabled=True):
            gdn_mod.commit_gdn_replayssm_circular(**kwargs)
        self.assertIn("circular", calls)
        self.assertTrue(
            torch.equal(
                kwargs["checkpoint_state"],
                torch.ones_like(kwargs["checkpoint_state"]),
            )
        )

        # K=256, L=64 exceeds PLA commit's 48KiB shared memory -> falls back to Triton.
        calls.clear()
        oversized = _make_commit_inputs(K=256, V=128, L=64)
        compact_launcher = Mock()
        finish_launcher = Mock()
        with (
            self._pla_env(pla_mod=pla_mod, enabled=True),
            patch.object(
                gdn_mod,
                "gdn_replayssm_compact_commit_kernel",
                _FakeTritonKernel(compact_launcher),
            ),
            patch.object(
                gdn_mod,
                "_finish_gdn_replayssm_circular_fold_kernel",
                _FakeTritonKernel(finish_launcher),
            ),
        ):
            gdn_mod.commit_gdn_replayssm_circular(**oversized)
        self.assertEqual(calls, {})
        self.assertEqual(compact_launcher.call_count, 1)
        self.assertEqual(finish_launcher.call_count, 1)

    def test_after_verify_routes_to_pla_and_falls_back_on_oversized_ring(self):
        pla_mod, calls = _make_fake_pla_module()
        kwargs = _make_after_verify_inputs(
            fold_every_commit=True,
            max_spec_len=None,
            with_tracking=True,
            with_src_remap=True,
        )
        with self._pla_env(pla_mod=pla_mod, enabled=True):
            gdn_mod.commit_gdn_replayssm_after_verify(**kwargs)
        self.assertIn("after_verify", calls)
        self.assertIs(
            calls["after_verify"]["src_indices_raw"], kwargs["src_indices_raw"]
        )
        self.assertTrue(
            torch.equal(kwargs["write_pos"], torch.full_like(kwargs["write_pos"], 2))
        )
        self.assertTrue(
            torch.equal(
                kwargs["spec_state"].temporal,
                torch.full_like(kwargs["spec_state"].temporal, 2.0),
            )
        )

        # K=256, L=64 exceeds PLA commit's 48KiB shared memory -> Triton path.
        calls.clear()
        oversized = _make_after_verify_inputs(K=256, V=128, L=64)
        scatter_mock = Mock()
        scatter_mod = ModuleType("sglang.kernels.ops.mamba.mamba_state_scatter_triton")
        scatter_mod.fused_conv_window_scatter_with_mask = scatter_mock
        with (
            self._pla_env(pla_mod=pla_mod, enabled=True),
            patch.dict(sys.modules, {scatter_mod.__name__: scatter_mod}),
            patch.object(gdn_mod, "commit_gdn_replayssm_spec") as spec_mock,
            patch.object(gdn_mod, "commit_gdn_replayssm_circular") as circ_mock,
        ):
            gdn_mod.commit_gdn_replayssm_after_verify(**oversized)
        self.assertEqual(calls, {})
        self.assertEqual(spec_mock.call_count, 1)
        self.assertEqual(circ_mock.call_count, 1)
        self.assertEqual(scatter_mock.call_count, 2)

        # Lazy fold without max_spec_len still raises ValueError before mutating state.
        calls.clear()
        invalid_lazy = _make_after_verify_inputs(
            fold_every_commit=False, max_spec_len=None
        )
        with (
            self._pla_env(pla_mod=pla_mod, enabled=True),
            patch.dict(sys.modules, {scatter_mod.__name__: scatter_mod}),
            self.assertRaisesRegex(ValueError, "lazy fold needs max_spec_len"),
        ):
            gdn_mod.commit_gdn_replayssm_after_verify(**invalid_lazy)
        self.assertEqual(calls, {})


if __name__ == "__main__":
    unittest.main()
