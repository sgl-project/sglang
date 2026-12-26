import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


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


class TestCheckpointCommitDispatch(CustomTestCase):
    def test_commit_decline_takeover_and_failure_preserve_launch_order(self):
        from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode as op

        kwargs = dict(
            checkpoint_state=torch.zeros((1, 2, 1, 128, 128), dtype=torch.bfloat16),
            d_cache=torch.zeros((1, 2, 1, 16, 128), dtype=torch.bfloat16),
            k_cache=torch.zeros((1, 2, 1, 16, 128), dtype=torch.bfloat16),
            g_cache=torch.zeros((1, 2, 1, 16)),
            d_residual_cache=None,
            k_residual_cache=None,
            state_batch_indices=torch.tensor([0], dtype=torch.int32),
            replay_indices=torch.tensor([1], dtype=torch.int64),
            write_pos=torch.tensor([0, 3], dtype=torch.int32),
            cache_base=torch.tensor([0, 0], dtype=torch.int32),
            is_flush=torch.tensor([0, 1], dtype=torch.int8),
            accept_lens=torch.tensor([3], dtype=torch.int32),
        )

        class Launch:
            def __init__(self, name, calls):
                self.name, self.calls = name, calls

            def __getitem__(self, grid):
                def launch(*args, **kw):
                    self.calls.append(self.name)
                    if self.name == "stock":
                        args[0].add_(1)
                    else:
                        args[0].zero_()

                return launch

        for mode, expected in (
            ("absent", ["stock", "finish"]),
            ("decline", ["hook", "stock", "finish"]),
            ("takeover", ["hook", "finish"]),
            ("failure", ["hook"]),
        ):
            calls = []
            kwargs["checkpoint_state"].zero_()
            kwargs["write_pos"].copy_(torch.tensor([0, 3], dtype=torch.int32))

            def hook():
                calls.append("hook")
                self.assertEqual(kwargs["checkpoint_state"].count_nonzero(), 0)
                self.assertEqual(kwargs["write_pos"][1], 3)
                if mode in ("takeover", "failure"):
                    kwargs["checkpoint_state"].fill_(7)
                if mode == "failure":
                    raise RuntimeError("owned launch failed")
                return mode == "takeover"

            with (
                self.subTest(mode=mode),
                patch.object(
                    op, "gdn_replayssm_compact_commit_kernel", Launch("stock", calls)
                ),
                patch.object(
                    op,
                    "_finish_gdn_replayssm_circular_fold_kernel",
                    Launch("finish", calls),
                ),
            ):
                if mode == "failure":
                    with self.assertRaisesRegex(RuntimeError, "owned launch failed"):
                        op.commit_gdn_replayssm_circular(**kwargs, compact_commit=hook)
                else:
                    op.commit_gdn_replayssm_circular(
                        **kwargs, compact_commit=None if mode == "absent" else hook
                    )
                self.assertEqual(calls, expected)
                self.assertTrue(
                    torch.all(
                        kwargs["checkpoint_state"]
                        == (7 if mode in ("takeover", "failure") else 1)
                    )
                )
                self.assertEqual(kwargs["write_pos"][1], 3 if mode == "failure" else 0)


def _ring_cache(ring_len):
    # [layers, slots, heads, ring, dim] D/K cache stand-in for the dispatch gate
    return SimpleNamespace(
        dtype=torch.bfloat16,
        is_cuda=True,
        device=SimpleNamespace(index=0),
        shape=(36, 8, 48, ring_len, 128),
    )


class TestGdnTiledCommitDispatch(CustomTestCase):
    def test_tiled_commit_needs_enough_programs_per_sm(self):
        from sglang.kernels.ops.attention.linear import (
            gdn_replayssm_spec_decode as replay,
        )

        # Qwen3.8 at TP1 and TP4: 36 GDN layers, 16 / 4 key and 48 / 12 value heads.
        ring = _ring_cache(16)
        # 4 V tiles x B x 36 * HV / 4 programs against 16 per SM, 4 with track rows
        cases = (
            (16, 48, False, ((1, False), (2, True), (64, True))),
            (16, 48, True, ((1, True), (64, True))),
            (4, 12, False, ((4, False), (8, True))),
            (4, 12, True, ((1, False), (2, True))),
        )
        with (
            patch.object(torch.version, "hip", None),
            patch.dict(os.environ, {"TRITON_DEFAULT_FP_FUSION": "1"}),
            patch.object(replay, "_bitwise_checked_arch", return_value=True),
            patch.object(replay, "_sm_count", return_value=212),
        ):
            for H, HV, track, batches in cases:
                state = SimpleNamespace(
                    dtype=torch.bfloat16, shape=(36, 8, HV, 128, 128)
                )
                for batch, tiled in batches:
                    self.assertEqual(
                        replay._use_tiled_commit(
                            state, ring, ring, H, HV, 128, 128, batch, track
                        ),
                        tiled,
                        (H, HV, track, batch),
                    )

    def test_tiled_commit_only_where_checked_bit_for_bit(self):
        from sglang.kernels.ops.attention.linear import (
            gdn_replayssm_spec_decode as replay,
        )

        state = SimpleNamespace(dtype=torch.bfloat16, shape=(36, 8, 48, 128, 128))
        # (SM 10.x, ring length, TRITON_DEFAULT_FP_FUSION) -> tiled
        cases = (
            (True, 16, "1", True),
            (False, 16, "1", False),
            (True, 32, "1", False),
            (True, 64, "1", False),
            (True, 16, "0", False),
        )
        with (
            patch.object(torch.version, "hip", None),
            patch.object(replay, "_sm_count", return_value=212),
        ):
            for checked, ring_len, fusion, tiled in cases:
                ring = _ring_cache(ring_len)
                with (
                    patch.object(replay, "_bitwise_checked_arch", return_value=checked),
                    patch.dict(os.environ, {"TRITON_DEFAULT_FP_FUSION": fusion}),
                ):
                    self.assertEqual(
                        replay._use_tiled_commit(
                            state, ring, ring, 16, 48, 128, 128, 64, False
                        ),
                        tiled,
                        (checked, ring_len, fusion),
                    )


if __name__ == "__main__":
    unittest.main()
