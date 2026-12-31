"""Dispatch, graph-capture, and integration tests for fused DSpark ring commit-inject layout."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=10, suite="extra-a-test-npu")
register_npu_ci(est_time=10, suite="extra-b-test-1-npu-a3")
register_npu_ci(est_time=10, suite="nightly-acc-test-4-npu-a5", nightly=True)

try:  # pragma: no cover - import guard for CPU-only hosts
    import torch_npu  # noqa: F401

    _HAS_NPU = torch.npu.is_available()
except Exception:  # pragma: no cover
    _HAS_NPU = False


def _make_injector(device: str, stride: int):
    from sglang.srt.speculative.dspark_components import dspark_kv_inject

    return dspark_kv_inject.TargetHiddenKvInjector(
        draft_model=None,
        draft_model_runner=None,
        model_runner=None,
        device=device,
        verify_num_draft_tokens=stride,
        block_pos_offsets=torch.arange(stride, dtype=torch.int64, device=device),
    )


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
    offsets = torch.arange(stride, dtype=torch.int64, device=device)
    pool = SimpleNamespace(swa_req_ring_size=ring_stride)

    recorded = []
    epilogue = DsparkVerifyEpilogue.__new__(DsparkVerifyEpilogue)
    epilogue.stride = stride
    epilogue.inject_gate_buf = torch.tensor(1, dtype=torch.int32, device=device)
    epilogue.strided_hidden = torch.zeros((bs * stride, 4), device=device)
    epilogue.commit_ctx = SimpleNamespace(
        resolve_pool=lambda: pool,
        block_pos_offsets=offsets,
        draft_model=SimpleNamespace(
            write_target_hidden_kv=lambda *, swa_loc, positions, **_: recorded.append(
                (swa_loc.clone(), positions.clone())
            )
        ),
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
            ref = build_ring_commit_inject_layout(
                req_pool_indices=req_pool_indices,
                prefix_lens=seq_lens[:bs],
                block_pos_offsets=offsets,
                commit_lens=torch.minimum(accept_lens, verify_lens) * gate_val,
                stride=stride,
                ring_stride=ring_stride,
            )
            torch.testing.assert_close(got_swa_loc, ref.swa_loc)
            torch.testing.assert_close(got_positions, ref.positions)
            test_case.assertEqual(int((got_swa_loc >= 0).sum().item()), expected_live)
            test_case.assertTrue(torch.all(got_swa_loc[3 * stride : 4 * stride] == -1))

        test_case.assertEqual(triton_spy.call_count, 3 if fused else 0)


class TestRingCommitInjectLayoutDispatch(unittest.TestCase):
    def test_execute_routes_by_flag_and_device(self):
        from sglang.kernels.ops.speculative.dspark import dspark_verify_window
        from sglang.kernels.ops.speculative.dspark.dspark_verify_window import (
            BuildRingCommitInjectLayout,
            CommitInjectLayoutResult,
        )

        flag = envs.SGLANG_NPU_DSV41_FUSED_RING_COMMIT_INJECT
        self.assertIs(flag.default, False)

        sentinel = CommitInjectLayoutResult(
            swa_loc=torch.empty(0, dtype=torch.int32),
            positions=torch.empty(0, dtype=torch.int64),
        )
        fake_npu = MagicMock(device=SimpleNamespace(type="npu"))
        fake_cuda = MagicMock(device=SimpleNamespace(type="cuda"))
        cpu_tensor = torch.zeros(2, dtype=torch.int64)
        kwargs = dict(
            prefix_lens=torch.zeros(2, dtype=torch.int32),
            block_pos_offsets=torch.arange(4, dtype=torch.int64),
            commit_lens=torch.ones(2, dtype=torch.int32),
            stride=4,
            ring_stride=64,
        )

        cases = [
            (False, fake_npu, False),
            (True, cpu_tensor, False),
            (True, fake_cuda, False),
            (True, fake_npu, True),
        ]
        for enabled, req_pool, expect_triton in cases:
            with (
                flag.override(enabled),
                patch.object(
                    BuildRingCommitInjectLayout, "triton", return_value=sentinel
                ) as mock_triton,
                patch.object(
                    BuildRingCommitInjectLayout, "torch", return_value=sentinel
                ) as mock_torch,
            ):
                BuildRingCommitInjectLayout.execute(
                    req_pool_indices=req_pool, **kwargs
                )
                self.assertEqual(mock_triton.call_count, int(expect_triton))
                self.assertEqual(mock_torch.call_count, int(not expect_triton))

        # Standard fused wrapper also flattens [B, 1] commit_lens like eager.
        commit_2d = torch.tensor([[1], [2]], dtype=torch.int32)
        kwargs_2d = {**kwargs, "req_pool_indices": cpu_tensor, "commit_lens": commit_2d}
        ref = dspark_verify_window.build_ring_commit_inject_layout(**kwargs_2d)
        fake_op = MagicMock(return_value=(ref.swa_loc, ref.positions))
        with patch.object(
            dspark_verify_window,
            "_import_npu_build_ring_commit_inject_layout",
            return_value=fake_op,
        ):
            dspark_verify_window.build_ring_commit_inject_layout_triton(**kwargs_2d)
        got_commit = fake_op.call_args.kwargs["commit_lens"]
        self.assertEqual(got_commit.ndim, 1)
        torch.testing.assert_close(got_commit, commit_2d.reshape(-1))

    def test_ring_inject_loc_dispatch_guards(self):
        from sglang.srt.speculative.dspark_components import dspark_kv_inject

        bs, stride, ring = 2, 4, 64
        injector = _make_injector("cpu", stride)
        pool = SimpleNamespace(swa_req_ring_size=ring, sliding_window=32)
        commit_lens = torch.tensor([2, 3], dtype=torch.int32)
        cache_loc_2d = torch.zeros((bs, stride), dtype=torch.int64)
        fake_pos = MagicMock(device=SimpleNamespace(type="npu"))
        fake_pos.numel.return_value = bs * stride
        fake_slots = MagicMock()
        fake_slots.numel.return_value = bs * stride
        expected = torch.zeros(bs * stride, dtype=torch.int32)

        # Both [B] and [B, 1] commit_lens normalize to 1-D [B] for the fused op.
        for commit_arg in (commit_lens, commit_lens.view(bs, 1)):
            with (
                envs.SGLANG_NPU_DSV41_FUSED_RING_COMMIT_INJECT.override(True),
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
                got_commit = fused.call_args.kwargs["commit_lens"]
                self.assertEqual(got_commit.ndim, 1)
                torch.testing.assert_close(got_commit, commit_lens)
                self.assertIs(out, expected)

    def test_ring_inject_loc_prefill_window_boundary(self):
        from sglang.srt.speculative.dspark_components import dspark_kv_inject

        window, ring, chunk_len = 128, 256, 800
        injector = _make_injector("cpu", stride=6)
        pool = SimpleNamespace(swa_req_ring_size=ring, sliding_window=window)
        positions = torch.arange(chunk_len, dtype=torch.int64)
        slots = torch.ones(chunk_len, dtype=torch.int64)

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
                final_pos=torch.full_like(positions, chunk_len - 1),
            )
            fused.assert_not_called()

        self.assertEqual(out.dtype, torch.int32)
        self.assertTrue(torch.all(out[: chunk_len - window] == -1))
        expected_tail = (
            ring + torch.arange(chunk_len - window, chunk_len) % ring
        ).to(torch.int32)
        torch.testing.assert_close(out[chunk_len - window :], expected_tail)

    def test_missing_npu_operator_raises_actionable_import_error(self):
        from sglang.kernels.ops.speculative.dspark.dspark_verify_window import (
            build_ring_commit_inject_layout_triton,
            committed_ring_swa_locations,
        )

        calls = [
            lambda: build_ring_commit_inject_layout_triton(
                req_pool_indices=torch.zeros(1, dtype=torch.int64),
                prefix_lens=torch.zeros(1, dtype=torch.int32),
                block_pos_offsets=torch.arange(4, dtype=torch.int64),
                commit_lens=torch.ones(1, dtype=torch.int32),
                stride=4,
                ring_stride=64,
            ),
            lambda: committed_ring_swa_locations(
                state_slots=torch.zeros(4, dtype=torch.int64),
                positions=torch.arange(4, dtype=torch.int64),
                commit_lens=torch.ones(1, dtype=torch.int32),
                stride=4,
                ring_stride=64,
            ),
        ]
        with patch.dict(
            sys.modules, {"sgl_kernel_npu.operators.speculative": SimpleNamespace()}
        ):
            for fn in calls:
                with self.assertRaises(ImportError) as ctx:
                    fn()
                self.assertIn("2026.12.0.post11", str(ctx.exception))
                self.assertIn(
                    "SGLANG_NPU_DSV41_FUSED_RING_COMMIT_INJECT=0", str(ctx.exception)
                )

    def test_verify_epilogue_commit_gate_and_padded_slot_reuse(self):
        _assert_verify_epilogue_commit_gate(self, device="cpu", fused=False)


@unittest.skipUnless(_HAS_NPU, "NPU required")
class TestRingCommitInjectLayout(unittest.TestCase):
    def test_captures_and_replays(self):
        from sglang.kernels.ops.speculative.dspark.dspark_verify_window import (
            BuildRingCommitInjectLayout,
            build_ring_commit_inject_layout,
        )

        device, bs, stride, ring_stride = "npu", 8, 4, 64
        prefix = torch.tensor(
            [-1, 0, 5, 63, 64, 65, 127, 128], dtype=torch.int32, device=device
        )
        commit = torch.tensor(
            [2, 1, 2, 3, 4, 4, 1, 3], dtype=torch.int32, device=device
        )
        inputs = dict(
            req_pool_indices=torch.arange(bs, dtype=torch.int64, device=device),
            prefix_lens=prefix,
            block_pos_offsets=torch.arange(stride, dtype=torch.int64, device=device),
            commit_lens=commit,
            stride=stride,
            ring_stride=ring_stride,
        )

        graph, stream = torch.npu.NPUGraph(), torch.npu.Stream()
        with (
            envs.SGLANG_NPU_DSV41_FUSED_RING_COMMIT_INJECT.override(True),
            patch.object(
                BuildRingCommitInjectLayout,
                "triton",
                wraps=BuildRingCommitInjectLayout.triton,
            ) as fused,
        ):
            warm = BuildRingCommitInjectLayout.execute(**inputs)
            ref_warm = build_ring_commit_inject_layout(**inputs)
            torch.testing.assert_close(warm.positions, ref_warm.positions)
            torch.testing.assert_close(warm.swa_loc, ref_warm.swa_loc)
            torch.npu.synchronize()
            fused.reset_mock()
            with torch.npu.graph(graph, stream=stream):
                got = BuildRingCommitInjectLayout.execute(**inputs)
            fused.assert_called_once()
        torch.npu.synchronize()

        prefix.add_(63)
        commit.copy_(commit.flip(0))
        ref = build_ring_commit_inject_layout(**inputs)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(got.positions, ref.positions)
        torch.testing.assert_close(got.swa_loc, ref.swa_loc)

        # Standard fused wrapper also accepts [B, 1] commit_lens like eager.
        inputs_2d = {**inputs, "commit_lens": commit.view(-1, 1)}
        with envs.SGLANG_NPU_DSV41_FUSED_RING_COMMIT_INJECT.override(True):
            got_2d = BuildRingCommitInjectLayout.execute(**inputs_2d)
        torch.testing.assert_close(got_2d.positions, ref.positions)
        torch.testing.assert_close(got_2d.swa_loc, ref.swa_loc)

    def test_static_verify_replays_with_staged_positions(self):
        from sglang.srt.speculative.dspark_components import dspark_kv_inject

        device, bs, stride = "npu", 8, 4
        offsets = torch.arange(stride, device=device)
        positions = (torch.arange(bs, device=device)[:, None] * 63 + offsets).flatten()
        slots = torch.arange(bs, device=device).repeat_interleave(stride)
        commit_lens = torch.tensor([0, 1, 2, 3, 4, 4, 1, 3], device=device)
        cache_loc = torch.zeros_like(positions)
        pool = SimpleNamespace(swa_req_ring_size=64, sliding_window=32)
        injector = _make_injector(device, stride)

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
        graph, stream = torch.npu.NPUGraph(), torch.npu.Stream()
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
        torch.npu.synchronize()
        with flag.override(False):
            ref = run()
        torch.testing.assert_close(got, ref, atol=0, rtol=0)

    def test_verify_epilogue_commit_gate_and_padded_slot_reuse_npu_fused(self):
        _assert_verify_epilogue_commit_gate(self, device="npu", fused=True)


if __name__ == "__main__":
    unittest.main()
