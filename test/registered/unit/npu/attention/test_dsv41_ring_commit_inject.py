"""Parity, graph-capture, and dispatch tests for the fused DSpark ring commit-inject layout."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")

try:  # pragma: no cover - import guard for CPU-only hosts
    import torch_npu  # noqa: F401

    _HAS_NPU = torch.npu.is_available()
except Exception:  # pragma: no cover
    _HAS_NPU = False


class TestRingCommitInjectLayoutDispatch(unittest.TestCase):
    def test_env_flag_default_off(self):
        flag = envs.SGLANG_NPU_DSV41_FUSED_RING_COMMIT_INJECT
        self.assertIs(flag.default, False)
        with flag.override(True):
            self.assertIs(flag.get(), True)

    def test_torch_reference_wraparound_sentinel_and_empty(self):
        from sglang.kernels.ops.speculative.dspark.dspark_verify_window import (
            BuildRingCommitInjectLayout,
            build_ring_commit_inject_layout,
        )

        bs, stride, ring_stride = 4, 4, 64
        req_pool = torch.tensor([0, 2, 1, 3], dtype=torch.int64)
        prefix = torch.tensor([-1, 0, 63, 128], dtype=torch.int32)
        block_pos = torch.arange(stride, dtype=torch.int64)
        commit = torch.tensor([2, 0, 4, 1], dtype=torch.int32)

        with envs.SGLANG_NPU_DSV41_FUSED_RING_COMMIT_INJECT.override(True):
            got = BuildRingCommitInjectLayout.execute(
                req_pool_indices=req_pool,
                prefix_lens=prefix,
                block_pos_offsets=block_pos,
                commit_lens=commit,
                stride=stride,
                ring_stride=ring_stride,
            )
        ref = build_ring_commit_inject_layout(
            req_pool_indices=req_pool,
            prefix_lens=prefix,
            block_pos_offsets=block_pos,
            commit_lens=commit,
            stride=stride,
            ring_stride=ring_stride,
        )
        torch.testing.assert_close(got.positions, ref.positions)
        torch.testing.assert_close(got.swa_loc, ref.swa_loc)
        # Sentinel position -1 wraps to ring_stride - 1 via floored modulo.
        self.assertEqual(int(got.swa_loc[0].item()), 63)
        self.assertEqual(int(got.swa_loc[2].item()), -1)

        empty = build_ring_commit_inject_layout(
            req_pool_indices=torch.empty(0, dtype=torch.int64),
            prefix_lens=torch.empty(0, dtype=torch.int32),
            block_pos_offsets=block_pos,
            commit_lens=torch.empty(0, dtype=torch.int32),
            stride=stride,
            ring_stride=ring_stride,
        )
        self.assertEqual(empty.swa_loc.numel(), 0)
        self.assertEqual(empty.positions.numel(), 0)

    def test_execute_routes_by_flag_and_device(self):
        from sglang.kernels.ops.speculative.dspark.dspark_verify_window import (
            BuildRingCommitInjectLayout,
            CommitInjectLayoutResult,
        )

        sentinel = CommitInjectLayoutResult(
            swa_loc=torch.empty(0, dtype=torch.int32),
            positions=torch.empty(0, dtype=torch.int64),
        )
        fake_npu = MagicMock()
        fake_npu.device = SimpleNamespace(type="npu")
        fake_cuda = MagicMock()
        fake_cuda.device = SimpleNamespace(type="cuda")
        cpu_tensor = torch.zeros(2, dtype=torch.int64)

        kwargs = dict(
            prefix_lens=torch.zeros(2, dtype=torch.int32),
            block_pos_offsets=torch.arange(4, dtype=torch.int64),
            commit_lens=torch.ones(2, dtype=torch.int32),
            stride=4,
            ring_stride=64,
        )
        flag = envs.SGLANG_NPU_DSV41_FUSED_RING_COMMIT_INJECT

        with (
            patch.object(
                BuildRingCommitInjectLayout, "triton", return_value=sentinel
            ) as mock_triton,
            patch.object(
                BuildRingCommitInjectLayout, "torch", return_value=sentinel
            ) as mock_torch,
        ):
            with flag.override(False):
                BuildRingCommitInjectLayout.execute(req_pool_indices=fake_npu, **kwargs)
            mock_triton.assert_not_called()
            mock_torch.assert_called_once()

            mock_torch.reset_mock()
            with flag.override(True):
                BuildRingCommitInjectLayout.execute(
                    req_pool_indices=cpu_tensor, **kwargs
                )
            mock_triton.assert_not_called()
            mock_torch.assert_called_once()

            mock_torch.reset_mock()
            with flag.override(True):
                BuildRingCommitInjectLayout.execute(
                    req_pool_indices=fake_cuda, **kwargs
                )
            mock_triton.assert_not_called()
            mock_torch.assert_called_once()

            mock_torch.reset_mock()
            with flag.override(True):
                BuildRingCommitInjectLayout.execute(req_pool_indices=fake_npu, **kwargs)
            mock_triton.assert_called_once()
            mock_torch.assert_not_called()

    def test_ring_inject_loc_dispatch_guards(self):
        from sglang.srt.speculative.dspark_components import dspark_kv_inject

        bs, stride, ring = 2, 4, 64
        offsets = torch.arange(stride, dtype=torch.int64)
        injector = dspark_kv_inject.TargetHiddenKvInjector(
            draft_model=None,
            draft_model_runner=None,
            model_runner=None,
            device="cpu",
            verify_num_draft_tokens=stride,
            block_pos_offsets=offsets,
        )
        pool = SimpleNamespace(swa_req_ring_size=ring, sliding_window=32)
        positions = torch.arange(bs * stride, dtype=torch.int64)
        slots = torch.arange(bs, dtype=torch.int64).repeat_interleave(stride)
        commit_lens = torch.tensor([2, 3], dtype=torch.int32)
        cache_loc_2d = torch.zeros((bs, stride), dtype=torch.int64)
        flag = envs.SGLANG_NPU_DSV41_FUSED_RING_COMMIT_INJECT

        # Prefill (final_pos is not None) and CPU tensors must stay on torch path.
        with (
            flag.override(True),
            patch.object(dspark_kv_inject, "committed_ring_swa_locations") as fused,
        ):
            out = injector._ring_inject_loc(
                pool=pool,
                positions=positions,
                cache_loc_2d=cache_loc_2d,
                commit_lens=commit_lens,
                state_slot=slots,
                final_pos=torch.full_like(positions, 10),
            )
            fused.assert_not_called()
            self.assertEqual(out.dtype, torch.int32)

        # Simulated NPU tensor with final_pos=None dispatches to fused helper,
        # normalizing both [B] and [B, 1] commit_lens to 1-D [B].
        fake_pos = MagicMock()
        fake_pos.device = SimpleNamespace(type="npu")
        fake_pos.numel.return_value = bs * stride
        fake_slots = MagicMock()
        fake_slots.numel.return_value = bs * stride
        expected = torch.zeros(bs * stride, dtype=torch.int32)

        for commit_arg in (commit_lens, commit_lens.view(bs, 1)):
            with (
                flag.override(True),
                patch.object(
                    dspark_kv_inject,
                    "committed_ring_swa_locations",
                    return_value=expected,
                ) as fused,
            ):
                out = injector._ring_inject_loc(
                    pool=pool,
                    positions=fake_pos,
                    cache_loc_2d=cache_loc_2d,
                    commit_lens=commit_arg,
                    state_slot=fake_slots,
                    final_pos=None,
                )
                fused.assert_called_once()
                call_kwargs = fused.call_args.kwargs
                self.assertIs(call_kwargs["state_slots"], fake_slots)
                self.assertIs(call_kwargs["positions"], fake_pos)
                self.assertEqual(call_kwargs["commit_lens"].ndim, 1)
                torch.testing.assert_close(call_kwargs["commit_lens"], commit_lens)
                self.assertEqual(call_kwargs["stride"], stride)
                self.assertEqual(call_kwargs["ring_stride"], ring)
                self.assertIs(out, expected)

    def test_ring_inject_loc_prefill_window_boundary(self):
        from sglang.srt.speculative.dspark_components import dspark_kv_inject

        window, ring, chunk_len = 128, 256, 800
        injector = dspark_kv_inject.TargetHiddenKvInjector(
            draft_model=None,
            draft_model_runner=None,
            model_runner=None,
            device="cpu",
            verify_num_draft_tokens=6,
            block_pos_offsets=torch.arange(6, dtype=torch.int64),
        )
        pool = SimpleNamespace(swa_req_ring_size=ring, sliding_window=window)
        positions = torch.arange(chunk_len, dtype=torch.int64)
        slots = torch.ones(chunk_len, dtype=torch.int64)
        final_pos = torch.full_like(positions, chunk_len - 1)

        with (
            envs.SGLANG_NPU_DSV41_FUSED_RING_COMMIT_INJECT.override(True),
            patch.object(dspark_kv_inject, "committed_ring_swa_locations") as fused,
        ):
            out = injector._ring_inject_loc(
                pool=pool,
                positions=positions,
                cache_loc_2d=None,
                commit_lens=None,
                state_slot=slots,
                final_pos=final_pos,
            )
            fused.assert_not_called()

        self.assertEqual(out.dtype, torch.int32)
        self.assertTrue(torch.all(out[: chunk_len - window] == -1))
        expected_tail = (
            ring + torch.arange(chunk_len - window, chunk_len, dtype=torch.int64) % ring
        ).to(torch.int32)
        torch.testing.assert_close(out[chunk_len - window :], expected_tail)

    def test_missing_npu_operator_raises_actionable_import_error(self):
        from sglang.kernels.ops.speculative.dspark.dspark_verify_window import (
            build_ring_commit_inject_layout_triton,
            committed_ring_swa_locations,
        )

        # Simulate an older sgl-kernel-npu package that lacks the new operator.
        fake_pkg = SimpleNamespace()
        with patch.dict(
            sys.modules,
            {"sgl_kernel_npu.operators.speculative": fake_pkg},
        ):
            with self.assertRaises(ImportError) as ctx1:
                build_ring_commit_inject_layout_triton(
                    req_pool_indices=torch.zeros(1, dtype=torch.int64),
                    prefix_lens=torch.zeros(1, dtype=torch.int32),
                    block_pos_offsets=torch.arange(4, dtype=torch.int64),
                    commit_lens=torch.ones(1, dtype=torch.int32),
                    stride=4,
                    ring_stride=64,
                )
            self.assertIn("2026.12.0.post11", str(ctx1.exception))
            self.assertIn(
                "SGLANG_NPU_DSV41_FUSED_RING_COMMIT_INJECT=0", str(ctx1.exception)
            )

            with self.assertRaises(ImportError) as ctx2:
                committed_ring_swa_locations(
                    state_slots=torch.zeros(4, dtype=torch.int64),
                    positions=torch.arange(4, dtype=torch.int64),
                    commit_lens=torch.ones(1, dtype=torch.int32),
                    stride=4,
                    ring_stride=64,
                )
            self.assertIn("2026.12.0.post11", str(ctx2.exception))
            self.assertIn(
                "SGLANG_NPU_DSV41_FUSED_RING_COMMIT_INJECT=0", str(ctx2.exception)
            )

    def test_verify_epilogue_commit_gate_and_padded_slot_reuse(self):
        _assert_verify_epilogue_commit_gate(self, device="cpu", fused=False)


def _assert_verify_epilogue_commit_gate(
    test_case: unittest.TestCase, *, device: str, fused: bool
) -> None:
    from sglang.kernels.ops.speculative.dspark.dspark_verify_window import (
        BuildRingCommitInjectLayout,
        build_ring_commit_inject_layout,
    )
    from sglang.srt.speculative.dspark_components.dspark_verify import (
        DsparkVerifyEpilogue,
    )

    bs, stride, ring_stride = 4, 6, 64
    accept_lens = torch.tensor([5, 6, 3, 1], dtype=torch.int32, device=device)
    verify_lens = torch.tensor([4, 6, 1, 0], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([10, 62, 127, 5], dtype=torch.int32, device=device)
    # Reuse slot 0 for both live row 0 and padded row 3 (verify_len=0).
    req_pool_indices = torch.tensor([0, 2, 1, 0], dtype=torch.int64, device=device)
    block_pos_offsets = torch.arange(stride, dtype=torch.int64, device=device)
    pool = SimpleNamespace(swa_req_ring_size=ring_stride)

    recorded = []

    def _capture_write(*, main_hidden, swa_loc, positions, pool):
        recorded.append((swa_loc.clone(), positions.clone()))

    draft_model = SimpleNamespace(write_target_hidden_kv=_capture_write)
    epilogue = DsparkVerifyEpilogue.__new__(DsparkVerifyEpilogue)
    epilogue.stride = stride
    epilogue.inject_gate_buf = torch.tensor(1, dtype=torch.int32, device=device)
    epilogue.strided_hidden = torch.zeros(
        (bs * stride, 4), dtype=torch.float32, device=device
    )
    epilogue.commit_ctx = SimpleNamespace(
        resolve_pool=lambda: pool,
        block_pos_offsets=block_pos_offsets,
        draft_model=draft_model,
    )

    with (
        envs.SGLANG_NPU_DSV41_FUSED_RING_COMMIT_INJECT.override(fused),
        patch.object(
            BuildRingCommitInjectLayout,
            "triton",
            wraps=BuildRingCommitInjectLayout.triton,
        ) as triton_spy,
    ):
        for gate_val, expected_live in ((1, 11), (0, 0), (1, 11)):
            epilogue.inject_gate_buf.fill_(gate_val)
            epilogue._commit_inject(
                accept_lens, verify_lens, seq_lens, req_pool_indices, bs
            )
            got_swa_loc, got_positions = recorded[-1]
            expected_commit = (
                torch.minimum(accept_lens, verify_lens) * epilogue.inject_gate_buf
            )
            ref = build_ring_commit_inject_layout(
                req_pool_indices=req_pool_indices,
                prefix_lens=seq_lens[:bs],
                block_pos_offsets=block_pos_offsets,
                commit_lens=expected_commit,
                stride=stride,
                ring_stride=ring_stride,
            )
            torch.testing.assert_close(got_swa_loc, ref.swa_loc)
            torch.testing.assert_close(got_positions, ref.positions)
            test_case.assertEqual(int((got_swa_loc >= 0).sum().item()), expected_live)
            # Padded row 3 reuses slot 0 and must remain completely masked.
            test_case.assertTrue(
                torch.all(got_swa_loc[3 * stride : 4 * stride] == -1)
            )

        if fused:
            test_case.assertEqual(triton_spy.call_count, 3)
        else:
            triton_spy.assert_not_called()


@unittest.skipUnless(_HAS_NPU, "NPU required")
class TestRingCommitInjectLayout(unittest.TestCase):
    def test_matches_torch_reference(self):
        from sglang.kernels.ops.speculative.dspark.dspark_verify_window import (
            build_ring_commit_inject_layout,
            build_ring_commit_inject_layout_triton,
        )

        device = "npu"
        bs, stride, ring_stride = 8, 4, 64
        req_pool = torch.arange(bs, dtype=torch.int64, device=device)
        prefix = torch.tensor(
            [-1, 0, 5, 63, 64, 65, 127, 128], dtype=torch.int32, device=device
        )
        block_pos = torch.arange(stride, dtype=torch.int64, device=device)
        commit = torch.tensor(
            [0, 1, 2, 3, 4, 4, 1, 3], dtype=torch.int32, device=device
        )

        ref = build_ring_commit_inject_layout(
            req_pool_indices=req_pool,
            prefix_lens=prefix,
            block_pos_offsets=block_pos,
            commit_lens=commit,
            stride=stride,
            ring_stride=ring_stride,
        )
        got = build_ring_commit_inject_layout_triton(
            req_pool_indices=req_pool,
            prefix_lens=prefix,
            block_pos_offsets=block_pos,
            commit_lens=commit,
            stride=stride,
            ring_stride=ring_stride,
        )

        torch.testing.assert_close(got.positions, ref.positions)
        torch.testing.assert_close(got.swa_loc, ref.swa_loc)

        empty = build_ring_commit_inject_layout_triton(
            req_pool_indices=torch.empty(0, dtype=torch.int64, device=device),
            prefix_lens=torch.empty(0, dtype=torch.int32, device=device),
            block_pos_offsets=block_pos,
            commit_lens=torch.empty(0, dtype=torch.int32, device=device),
            stride=stride,
            ring_stride=ring_stride,
        )
        self.assertEqual(empty.swa_loc.numel(), 0)
        self.assertEqual(empty.positions.numel(), 0)

    def test_captures_and_replays(self):
        from sglang.kernels.ops.speculative.dspark.dspark_verify_window import (
            BuildRingCommitInjectLayout,
            build_ring_commit_inject_layout,
        )

        device = "npu"
        bs, stride, ring_stride = 8, 4, 64
        req_pool = torch.arange(bs, dtype=torch.int64, device=device)
        prefix = torch.tensor(
            [0, 1, 5, 63, 64, 65, 127, 128], dtype=torch.int32, device=device
        )
        block_pos = torch.arange(stride, dtype=torch.int64, device=device)
        commit = torch.tensor(
            [0, 1, 2, 3, 4, 4, 1, 3], dtype=torch.int32, device=device
        )

        inputs = dict(
            req_pool_indices=req_pool,
            prefix_lens=prefix,
            block_pos_offsets=block_pos,
            commit_lens=commit,
            stride=stride,
            ring_stride=ring_stride,
        )

        flag = envs.SGLANG_NPU_DSV41_FUSED_RING_COMMIT_INJECT
        graph = torch.npu.NPUGraph()
        stream = torch.npu.Stream()
        with (
            flag.override(True),
            patch.object(
                BuildRingCommitInjectLayout,
                "triton",
                wraps=BuildRingCommitInjectLayout.triton,
            ) as fused,
        ):
            BuildRingCommitInjectLayout.execute(**inputs)
            fused.assert_called_once()
            torch.npu.synchronize()
            fused.reset_mock()
            with torch.npu.graph(graph, stream=stream):
                got = BuildRingCommitInjectLayout.execute(**inputs)
            fused.assert_called_once()
        torch.npu.synchronize()

        # Reuse the captured tensors with different wraparound and commit masks.
        prefix.add_(63)
        commit.copy_(commit.flip(0))
        ref = build_ring_commit_inject_layout(**inputs)
        graph.replay()
        torch.npu.synchronize()

        torch.testing.assert_close(got.positions, ref.positions)
        torch.testing.assert_close(got.swa_loc, ref.swa_loc)

    def test_static_verify_replays_with_staged_positions(self):
        from sglang.srt.speculative.dspark_components import dspark_kv_inject

        device = "npu"
        bs, stride = 8, 4
        offsets = torch.arange(stride, device=device)
        positions = (torch.arange(bs, device=device)[:, None] * 63 + offsets).flatten()
        slots = torch.arange(bs, device=device).repeat_interleave(stride)
        commit_lens = torch.tensor([0, 1, 2, 3, 4, 4, 1, 3], device=device)
        cache_loc = torch.zeros_like(positions)
        pool = SimpleNamespace(swa_req_ring_size=64, sliding_window=32)
        injector = dspark_kv_inject.TargetHiddenKvInjector(
            draft_model=None,
            draft_model_runner=None,
            model_runner=None,
            device=device,
            verify_num_draft_tokens=stride,
            block_pos_offsets=offsets,
        )

        def run():
            return injector.committed_swa_loc(
                pool=pool,
                cache_loc=cache_loc,
                cache_loc_2d=cache_loc.view(bs, stride),
                positions=positions,
                state_slot=slots,
                commit_lens=commit_lens,
            )

        flag = envs.SGLANG_NPU_DSV41_FUSED_RING_COMMIT_INJECT
        graph = torch.npu.NPUGraph()
        stream = torch.npu.Stream()
        with (
            flag.override(True),
            patch.object(
                dspark_kv_inject,
                "committed_ring_swa_locations",
                wraps=dspark_kv_inject.committed_ring_swa_locations,
            ) as fused,
        ):
            run()
            fused.assert_called_once()
            torch.npu.synchronize()
            fused.reset_mock()
            with torch.npu.graph(graph, stream=stream):
                got = run()
            fused.assert_called_once()

        positions.sub_(1)
        commit_lens.copy_(commit_lens.flip(0))
        torch.npu.synchronize()
        graph.replay()
        with flag.override(False):
            ref = run()
        torch.testing.assert_close(got, ref, atol=0, rtol=0)

    def test_verify_epilogue_commit_gate_and_padded_slot_reuse_npu_fused(self):
        _assert_verify_epilogue_commit_gate(self, device="npu", fused=True)


if __name__ == "__main__":
    unittest.main()
