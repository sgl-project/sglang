import unittest
from unittest.mock import MagicMock, patch

import torch

import sglang.srt
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class TestNgramMambaVerifyUpdate(CustomTestCase):
    def _make_mock_target_worker(self):
        target_worker = MagicMock()
        target_worker.model_runner.model = MagicMock()
        target_worker.model_runner.attn_backend.update_mamba_state_after_mtp_verify = (
            MagicMock()
        )
        mamba_pool = MagicMock()
        # The runner's KV pool router binds the state pool.
        router = target_worker.model_runner.token_to_kv_pool.layer_router
        router.part_view.return_value = mamba_pool
        mamba_pool.replayssm_spec_fold = False
        mamba_pool.replayssm_is_mamba2 = False
        mamba_pool.verify_scratch_by_request_unit = False
        mamba_pool.replayssm_cache_base = None
        return target_worker

    def test_mamba_verify_update_called_with_correct_indices(self):
        from sglang.srt.speculative.spec_utils import commit_mamba_states_after_verify

        target_worker = self._make_mock_target_worker()
        batch = MagicMock()
        batch.forward_mode.is_idle.return_value = False
        batch.mamba_track_indices = None
        batch.seq_lens = torch.tensor([10, 20, 30], dtype=torch.int32)
        accept_lens = torch.tensor([3, 1, 5], dtype=torch.int32)
        accept_index = torch.tensor(
            [
                [0, 1, 2, -1, -1],
                [5, -1, -1, -1, -1],
                [10, 11, 12, 13, 14],
            ],
            dtype=torch.int32,
        )

        with patch(
            "sglang.srt.speculative.spec_utils.mambaish_config",
            return_value={"some": "config"},
        ):
            commit_mamba_states_after_verify(
                target_worker,
                batch,
                accept_lens,
                accept_index,
                draft_token_num=5,
            )

        update_call = (
            target_worker.model_runner.attn_backend.update_mamba_state_after_mtp_verify
        )
        update_call.assert_called_once()
        call_kwargs = update_call.call_args[1]
        self.assertTrue(
            torch.equal(
                call_kwargs["last_correct_step_indices"],
                torch.tensor([2, 0, 4], dtype=torch.int32),
            )
        )
        self.assertIsNone(call_kwargs["mamba_track_indices"])
        self.assertIsNone(call_kwargs["mamba_steps_to_track"])


class TestPPReplaySSMVerifySourceRows(CustomTestCase):
    @staticmethod
    def _spec_state():
        state = torch.empty((1, 8, 4, 2), dtype=torch.float32)
        spec_state = MagicMock()
        for name in "temporal replayssm_d replayssm_k replayssm_rawv replayssm_g replayssm_beta".split():  # noqa: SIM905
            setattr(spec_state, name, state)
        spec_state.replayssm_rawk = state.unsqueeze(2)
        spec_state.conv = spec_state.intermediate_conv_window = [state]
        return spec_state

    def test_fold_helpers_read_pp_request_rows(self):
        from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_fold import (
            commit_gdn_replayssm_fold_after_verify,
        )
        from sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode import (
            commit_kda_replayssm_after_verify,
        )

        cases = (
            (
                commit_gdn_replayssm_fold_after_verify,
                "sglang.kernels.ops.attention.linear.gdn_replayssm_spec_fold",
                "commit_gdn_replayssm_fold_all_layers",
            ),
            (
                commit_kda_replayssm_after_verify,
                "sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode",
                "commit_kda_replayssm_spec_all_layers",
            ),
        )
        for commit, module, fold_name in cases:
            with (
                self.subTest(module=module),
                patch(f"{module}.{fold_name}"),
                patch(
                    "sglang.kernels.ops.mamba.mamba_state_scatter_triton."
                    "fused_conv_window_scatter_with_mask"
                ) as scatter,
            ):
                source_rows = torch.tensor([17, 23])
                commit(
                    spec_state=self._spec_state(),
                    state_batch_indices=torch.tensor([5, 7]),
                    accept_lens=torch.tensor([3, 1]),
                    last_correct_step_indices=torch.tensor([2, 0]),
                    src_indices_raw=source_rows,
                )

                scatter.assert_called_once()
                torch.testing.assert_close(scatter.call_args.args[4], source_rows)

    def test_circular_commit_reads_pp_request_rows(self):
        from sglang.srt.layers.attention.mamba.mamba2_metadata import (
            ForwardStateSlots,
        )
        from sglang.srt.speculative.spec_utils import commit_mamba_states_after_verify

        target_worker = MagicMock()
        target_worker.model_runner.attn_backend.forward_state_slots.return_value = (
            ForwardStateSlots(
                torch.tensor([5, 7], dtype=torch.int32),
                request_units=torch.tensor([2, 3], dtype=torch.int32),
            )
        )
        mamba_pool = MagicMock()
        router = target_worker.model_runner.token_to_kv_pool.layer_router
        router.part_view.return_value = mamba_pool
        mamba_pool.replayssm_spec_fold = False
        mamba_pool.replayssm_is_mamba2 = False
        mamba_pool.verify_scratch_by_request_unit = False
        mamba_pool.replayssm_is_kda = False
        mamba_pool.replayssm_cache_base = torch.empty(1)
        mamba_pool.get_speculative_mamba2_params_all_layers.return_value = (
            self._spec_state()
        )
        batch = MagicMock()
        batch.forward_mode.is_idle.return_value = False
        batch.req_pool_indices = torch.tensor([17, 23], dtype=torch.int64)
        batch.mamba_track_indices = None
        batch.seq_lens = torch.tensor([10, 20], dtype=torch.int32)
        accept_lens = torch.tensor([2, 1], dtype=torch.int32)
        accept_index = torch.tensor([[0, 1, -1], [3, -1, -1]], dtype=torch.int32)

        with (
            patch(
                "sglang.srt.speculative.spec_utils.mambaish_config",
                return_value={"some": "config"},
            ),
            patch(
                "sglang.srt.layers.attention.linear.utils.pp_spec_stable_rows_enabled",
                return_value=True,
            ),
            patch(
                "sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode."
                "commit_gdn_replayssm_spec"
            ),
            patch(
                "sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode."
                "commit_gdn_replayssm_circular"
            ),
            patch(
                "sglang.kernels.ops.mamba.mamba_state_scatter_triton."
                "fused_conv_window_scatter_with_mask"
            ) as scatter,
            patch(
                "sglang.srt.layers.attention.hybrid_linear_attn_backend."
                "commit_ple_states_after_verify"
            ),
        ):
            commit_mamba_states_after_verify(
                target_worker,
                batch,
                accept_lens,
                accept_index,
                draft_token_num=3,
            )

        scatter.assert_called_once()
        torch.testing.assert_close(scatter.call_args.args[4], batch.req_pool_indices)


class TestDelayedMambaCommitBatchPairing(CustomTestCase):
    def test_flashinfer_gdn_positional_scratch_moves_to_request_rows(self):
        from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
            copy_verify_intermediate_rows,
        )

        destination = torch.zeros((8, 2, 3), dtype=torch.float32)
        positional = torch.arange(18, dtype=torch.float32).reshape(3, 2, 3)
        rows = torch.tensor([5, 2, 7], dtype=torch.int32)

        copy_verify_intermediate_rows(destination, positional, rows)

        torch.testing.assert_close(destination[rows.long()], positional)

    def test_ple_commit_reads_stable_request_rows(self):
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            HybridLinearAttnBackend,
        )

        dst = torch.zeros((1, 8, 2), dtype=torch.float32)
        src = torch.zeros((1, 16, 4, 2), dtype=torch.float32)
        src[0, 11, 2] = torch.tensor([3.0, 7.0])

        HybridLinearAttnBackend._scatter_speculative_state_with_mask(
            dst,
            src,
            torch.tensor([5], dtype=torch.int32),
            torch.tensor([2], dtype=torch.int32),
            torch.tensor([11], dtype=torch.int64),
        )

        torch.testing.assert_close(dst[0, 5], torch.tensor([3.0, 7.0]))

    def test_pp_verify_scratch_uses_stable_request_rows_for_all_backends(self):
        from sglang.srt.layers.attention.linear.utils import (
            select_verify_intermediate_state_indices,
        )

        default = torch.arange(8, dtype=torch.int32)
        req_rows = torch.tensor([17, 23, 31], dtype=torch.int64)
        cache_indices = torch.tensor([4, -1, 9], dtype=torch.int32)

        with patch(
            "sglang.srt.layers.attention.linear.utils.pp_spec_stable_rows_enabled",
            return_value=True,
        ):
            result = select_verify_intermediate_state_indices(
                default, req_rows, cache_indices >= 0, pool_size=64
            )

        # The padded entry goes to row 0, which no request holds.
        torch.testing.assert_close(result, torch.tensor([17, 0, 31], dtype=torch.int32))


class TestMtpVerifyHookSignature(CustomTestCase):
    """Every ``update_mamba_state_after_mtp_verify`` override must accept the full
    keyword call the spec workers make, or it raises TypeError at verify time on
    whatever hardware it serves.

    Parses sources rather than importing: the accelerator backends defining
    overrides are exactly the ones whose deps are absent on most hosts, so an
    import-based check would skip the cases that matter.
    """

    CALL_KWARGS = {
        "last_correct_step_indices",
        "mamba_track_indices",
        "mamba_steps_to_track",
        "model",
        "req_pool_indices",
        "state_slots",
    }
    HOOK = "update_mamba_state_after_mtp_verify"

    def test_all_overrides_accept_the_call_kwargs(self):
        import ast
        import pathlib

        srt = pathlib.Path(next(iter(sglang.srt.__path__)))
        found = []
        for path in srt.rglob("*.py"):
            source = path.read_text()
            # A definition of the hook names it; parse only the files that do.
            if self.HOOK not in source:
                continue
            try:
                tree = ast.parse(source)
            except SyntaxError:
                continue
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if node.name != self.HOOK:
                    continue
                args = node.args
                if args.kwarg is not None:
                    continue  # **kwargs passthrough accepts everything
                names = {a.arg for a in args.args} | {a.arg for a in args.kwonlyargs}
                found.append((path.relative_to(srt), node.lineno, names))

        self.assertTrue(found, f"no {self.HOOK} definitions found under sglang.srt")
        for rel, lineno, names in found:
            missing = self.CALL_KWARGS - names
            self.assertFalse(
                missing,
                f"{rel}:{lineno} {self.HOOK} is missing {sorted(missing)}; "
                "the spec workers call this hook by keyword.",
            )


class TestZeroStepGdnDecodeVerify(CustomTestCase):
    """At steps=0 the GDN layers may run forward_decode inside target verify
    (SGLANG_OPT_ZERO_STEP_GDN_DECODE). The forward then updates conv/ssm states
    in place, so the post-verify commit must be skipped for exactly the same
    batches; a commit after an in-place decode applies the token twice."""

    MODULE = "sglang.srt.layers.attention.hybrid_linear_attn_backend"

    @staticmethod
    def _linear_backend(supported=True):
        pool = MagicMock()
        pool.enable_linear_replayssm = False
        pool.enable_linear_replayssm_spec = False
        linear = MagicMock()
        linear.supports_zero_step_decode_verify = supported
        linear.state_pool = pool
        # No PLE side-state parts are bound.
        linear.token_to_kv_pool.layer_router.part_view.return_value = None
        return linear

    def _backend(self, linear):
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            HybridLinearAttnBackend,
        )

        backend = object.__new__(HybridLinearAttnBackend)
        backend.linear_attn_backend = linear
        backend._zero_step_decode_verify = None
        return backend

    def _gate(self, linear, env=True, algorithm="EAGLE", extra_buffer=False):
        from sglang.srt.environ import envs
        from sglang.srt.speculative.ragged_verify import RaggedVerifyMode

        backend = self._backend(linear)
        with (
            envs.SGLANG_OPT_ZERO_STEP_GDN_DECODE.override(env),
            patch(f"{self.MODULE}.get_platform") as platform,
            patch(f"{self.MODULE}.get_spec") as spec,
            patch(f"{self.MODULE}.get_exec") as exec_ctx,
            patch(f"{self.MODULE}.pp_spec_stable_rows_enabled", return_value=False),
            patch(
                "sglang.srt.speculative.ragged_verify.read_ragged_verify_mode",
                return_value=RaggedVerifyMode.STATIC,
            ),
        ):
            platform.return_value.is_cuda = True
            spec.return_value.speculative_algorithm = algorithm
            exec_ctx.return_value.mamba.enable_mamba_extra_buffer = extra_buffer
            return backend.zero_step_verify_runs_as_decode()

    def test_gate_is_off_where_verify_states_are_committed(self):
        self.assertTrue(self._gate(self._linear_backend()))
        replayssm = self._linear_backend()
        replayssm.state_pool.enable_linear_replayssm = True
        replayssm_spec = self._linear_backend()
        replayssm_spec.state_pool.enable_linear_replayssm_spec = True
        cases = {
            "env off": dict(linear=self._linear_backend(), env=False),
            "not GDN": dict(linear=self._linear_backend(supported=False)),
            "prefix-cache tracking": dict(
                linear=self._linear_backend(), extra_buffer=True
            ),
            "ReplaySSM decode ring": dict(linear=replayssm),
            "ReplaySSM spec verify": dict(linear=replayssm_spec),
            "DFlash commits through the hook directly": dict(
                linear=self._linear_backend(), algorithm="DFLASH"
            ),
        }
        for name, kwargs in cases.items():
            with self.subTest(name):
                self.assertFalse(self._gate(**kwargs))

    def test_commit_skip_matches_forward_dispatch(self):
        from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
        from sglang.srt.speculative.spec_utils import commit_mamba_states_after_verify

        verify_backend = self._backend(self._linear_backend())
        verify_backend._zero_step_decode_verify = True
        verify_backend.update_mamba_state_after_mtp_verify = MagicMock()
        # A prefill/decode split wraps the hybrid backend; verify runs on prefill.
        wrapper = object.__new__(HybridAttnBackend)
        wrapper.prefill_backend = verify_backend
        wrapper.decode_backend = MagicMock()
        wrapper.spec_attn_is_decode = False
        wrapper.update_mamba_state_after_mtp_verify = (
            verify_backend.update_mamba_state_after_mtp_verify
        )

        target_worker = MagicMock()
        target_worker.model_runner.attn_backend = wrapper
        router = target_worker.model_runner.token_to_kv_pool.layer_router
        router.part_view.return_value.replayssm_spec_fold = False
        router.part_view.return_value.replayssm_cache_base = None

        def run(draft_token_num, track_indices=None):
            batch = MagicMock()
            batch.forward_mode.is_idle.return_value = False
            batch.mamba_track_indices = track_indices
            batch.seq_lens = torch.tensor([10, 20], dtype=torch.int32)
            forward_batch = MagicMock()
            forward_batch.forward_mode.is_target_verify.return_value = True
            forward_batch.spec_info.draft_token_num = draft_token_num
            runs_as_decode = verify_backend._verify_runs_as_decode(forward_batch)
            hook = verify_backend.update_mamba_state_after_mtp_verify
            hook.reset_mock()
            with (
                patch(
                    "sglang.srt.speculative.spec_utils.mambaish_config",
                    return_value={"some": "config"},
                ),
                patch(
                    "sglang.srt.speculative.spec_utils.built_megakernel",
                    return_value=None,
                ),
                patch(
                    "sglang.srt.speculative.spec_utils.mamba_track_grid",
                    return_value=64,
                ),
            ):
                commit_mamba_states_after_verify(
                    target_worker,
                    batch,
                    accept_lens=torch.ones(2, dtype=torch.int32),
                    accept_index=torch.arange(2, dtype=torch.int32).view(2, 1)
                    * draft_token_num,
                    draft_token_num=draft_token_num,
                )
            return runs_as_decode, hook.called

        # steps=0: decode in place, no commit.
        self.assertEqual(run(1), (True, False))
        # steps>0: verify writes per-step states, and they are committed.
        self.assertEqual(run(2), (False, True))
        # Prefix-cache tracking needs the verify states; fail loudly.
        with self.assertRaises(RuntimeError):
            run(1, track_indices=torch.tensor([3, 4]))


if __name__ == "__main__":
    unittest.main()
