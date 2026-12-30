from __future__ import annotations

import os
import socket
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.kernels.ops._cuda_arch_guard import is_cuda_sm
from sglang.kernels.ops.moe.moe_finalize_cp_reduce_scatter import (
    CpFinalizeScatterTarget,
    _CpFinalizeWorkspace,
    _workspace_fits,
    can_use_moe_finalize_cp_reduce_scatter,
    clear_cp_finalize_workspaces,
    get_or_create_cp_finalize_workspace,
    moe_finalize_cp_reduce_scatter,
    prepare_cp_finalize_target,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _canonical_fp32_reference(
    rank: int,
    world: int,
    gemm2_out: torch.Tensor,
    perm_idx: torch.Tensor,
    weights: torch.Tensor,
    shared: torch.Tensor | None,
    top_k: int,
    group,
    *,
    round_routed: bool = False,
) -> torch.Tensor:
    from sglang.kernels.ops.moe.moe_finalize_fuse_shared import (
        moe_finalize_fuse_shared,
    )

    total_tokens = weights.shape[0]
    local_tokens = total_tokens // world
    hidden = shared.shape[1] if shared is not None else gemm2_out.shape[1]
    full = moe_finalize_fuse_shared(
        gemm2_out,
        perm_idx,
        weights,
        None if round_routed else shared,
        top_k,
        enable_pdl=False,
    )
    if round_routed:
        full = full[:, :hidden] + shared
    if shared is None and full.shape[1] > hidden:
        full = full[:, :hidden].contiguous()
    # Gather every rank's finalized shard for `rank` and sum in canonical 0..world-1 FP32 order.
    my_chunks = [
        torch.empty((local_tokens, hidden), dtype=torch.bfloat16, device=full.device)
        for _ in range(world)
    ]
    for dst in range(world):
        shard = full[dst * local_tokens : (dst + 1) * local_tokens].contiguous()
        if dst == rank:
            dist.gather(shard, gather_list=my_chunks, dst=dst, group=group)
        else:
            dist.gather(shard, dst=dst, group=group)
    acc = torch.zeros((local_tokens, hidden), dtype=torch.float32, device=full.device)
    for src in range(world):
        acc += my_chunks[src].float()
    return acc.to(torch.bfloat16)


def _gpu_worker(rank: int, world: int, port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")
    dist.init_process_group(backend="nccl", rank=rank, world_size=world)
    try:
        clear_cp_finalize_workspaces()
        group = dist.group.WORLD
        ws = get_or_create_cp_finalize_workspace(group, device, allow_init=True)
        assert ws is not None, f"rank={rank}: symmetric workspace init failed"

        # 1. Exact canonical FP32 parity across varied T, weight dtypes, shared/no-shared,
        #    strided gemm2_out, and -1 skipped indices.
        cases = [
            (128, 6144, 8, torch.float32, True, 0),
            (384, 6144, 8, torch.bfloat16, True, 64),
            (1024, 6144, 8, torch.float32, False, 0),
            (4096, 6144, 8, torch.float32, True, 32),
            (96, 256, 4, torch.float32, True, 0),
        ]
        for T, H, K, w_dtype, has_shared, pad_cols in cases:
            T_local = T // world
            gen = torch.Generator(device=device).manual_seed(1234 + rank + T + K)
            num_perm = T * K
            gemm2_out = (
                torch.randn(
                    (num_perm, H + pad_cols),
                    dtype=torch.bfloat16,
                    device=device,
                    generator=gen,
                )
                * 0.25
            )
            perm_idx = torch.randperm(
                num_perm, dtype=torch.int32, device=device, generator=gen
            )
            skip = torch.rand(num_perm, device=device, generator=gen) < 0.15
            perm_idx = torch.where(skip, torch.full_like(perm_idx, -1), perm_idx)
            weights = torch.rand(
                (T, K), dtype=torch.float32, device=device, generator=gen
            )
            weights = (weights / weights.sum(dim=-1, keepdim=True)).to(w_dtype)
            shared = (
                torch.randn((T, H), dtype=torch.bfloat16, device=device, generator=gen)
                * 0.25
                if has_shared
                else None
            )

            ref = _canonical_fp32_reference(
                rank, world, gemm2_out, perm_idx, weights, shared, K, group
            )
            out = torch.empty((T_local, H), dtype=torch.bfloat16, device=device)
            assert can_use_moe_finalize_cp_reduce_scatter(
                out, gemm2_out, perm_idx, weights, shared, K, world
            )
            moe_finalize_cp_reduce_scatter(
                out, gemm2_out, perm_idx, weights, shared, K, ws
            )
            torch.cuda.synchronize(device)
            dist.barrier(group=group)
            assert torch.equal(out, ref), (
                f"rank={rank} parity mismatch on T={T} H={H} K={K} dtype={w_dtype} "
                f"shared={has_shared} pad={pad_cols}: "
                f"max_diff={(out.float() - ref.float()).abs().max().item()}"
            )

        # 2. Native BF16 rounding before the shared add under graph replay.
        T, H, K = 1024, 6144, 8
        T_local = T // world
        gen = torch.Generator(device=device).manual_seed(7777 + rank)
        gemm2_out = (
            torch.randn((T * K, H), dtype=torch.bfloat16, device=device, generator=gen)
            * 0.25
        )
        perm_idx = torch.randperm(
            T * K, dtype=torch.int32, device=device, generator=gen
        )
        weights = torch.rand((T, K), dtype=torch.float32, device=device, generator=gen)
        shared = (
            torch.randn((T, H), dtype=torch.bfloat16, device=device, generator=gen)
            * 0.25
        )
        cg_inputs = (gemm2_out, perm_idx, weights, shared, K)
        cg_out = torch.empty((T_local, H), dtype=torch.bfloat16, device=device)

        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s):
            moe_finalize_cp_reduce_scatter(cg_out, *cg_inputs, ws, round_routed=True)
        torch.cuda.current_stream(device).wait_stream(s)
        torch.cuda.synchronize(device)
        dist.barrier(group=group)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            moe_finalize_cp_reduce_scatter(cg_out, *cg_inputs, ws, round_routed=True)
        for step in range(6):
            # Mutate input payloads between graph replays to verify fresh peer reads.
            torch.manual_seed(500 + step * 31 + rank)
            gemm2_out.normal_()
            weights.uniform_(0.1, 1.0)
            shared.normal_()
            cg_ref = _canonical_fp32_reference(
                rank, world, *cg_inputs, group, round_routed=True
            )
            cg_out.zero_()
            g.replay()
            torch.cuda.synchronize(device)
            assert torch.equal(cg_out, cg_ref), (
                f"rank={rank} step={step}: CG replay mismatch"
            )

        # Multi-tile alternating test: shrink ws_bytes to 20 MiB so 2-phase tiling
        # fits (world=8, H=6144 -> 15.75 MiB per 2-phase row) while local_tokens=256/384
        # require 3/4 tiles, then launch alternating single-tile and multi-tile calls
        # back-to-back on GPU without intervening host barriers.
        compact_ws = ws._replace(ws_bytes=20 * 1024 * 1024)
        mt_cases = []
        mt_outs = []
        for step, t_total in enumerate(
            (world * 64, world * 384, world * 256, world * 64, world * 384)
        ):
            t_local = t_total // world
            gen_mt = torch.Generator(device=device).manual_seed(900 + step * 17 + rank)
            g2 = (
                torch.randn(
                    (t_total * K, H),
                    dtype=torch.bfloat16,
                    device=device,
                    generator=gen_mt,
                )
                * 0.25
            )
            pi = torch.randperm(
                t_total * K, dtype=torch.int32, device=device, generator=gen_mt
            )
            wt = torch.rand(
                (t_total, K), dtype=torch.float32, device=device, generator=gen_mt
            )
            wt = wt / wt.sum(dim=-1, keepdim=True)
            sh = (
                torch.randn(
                    (t_total, H), dtype=torch.bfloat16, device=device, generator=gen_mt
                )
                * 0.25
            )
            out_mt = torch.empty((t_local, H), dtype=torch.bfloat16, device=device)
            mt_cases.append((t_total, g2, pi, wt, sh))
            mt_outs.append(out_mt)
        for (_, g2, pi, wt, sh), out_mt in zip(mt_cases, mt_outs):
            moe_finalize_cp_reduce_scatter(out_mt, g2, pi, wt, sh, K, compact_ws)
        torch.cuda.synchronize(device)
        dist.barrier(group=group)
        for step, ((t_total, g2, pi, wt, sh), out_mt) in enumerate(
            zip(mt_cases, mt_outs)
        ):
            ref_mt = _canonical_fp32_reference(rank, world, g2, pi, wt, sh, K, group)
            assert torch.equal(out_mt, ref_mt), (
                f"rank={rank} multi-tile step={step} T={t_total} mismatch"
            )
        dist.barrier(group=group)
    finally:
        clear_cp_finalize_workspaces()
        dist.destroy_process_group()


class TestMoeFinalizeCpReduceScatter(unittest.TestCase):
    def test_cpu_tensors_rejected(self):
        out = torch.empty((16, 6144), dtype=torch.bfloat16)
        gemm2 = torch.empty((128 * 8, 6144), dtype=torch.bfloat16)
        idx = torch.zeros(128 * 8, dtype=torch.int32)
        w = torch.ones((128, 8), dtype=torch.float32)
        sh = torch.zeros((128, 6144), dtype=torch.bfloat16)
        self.assertFalse(
            can_use_moe_finalize_cp_reduce_scatter(out, gemm2, idx, w, sh, 8, 8)
        )
        self.assertIsNone(prepare_cp_finalize_target(SimpleNamespace(world_size=8), sh))

    def test_workspace_fits_bounds(self):
        dummy_ws = _CpFinalizeWorkspace(
            ws_buf=torch.empty(0, dtype=torch.uint8),
            ws_hdl=None,
            peer_ws_ptrs=torch.zeros(8, dtype=torch.int64),
            fl_buf=torch.empty(0, dtype=torch.int64),
            fl_hdl=None,
            peer_flag_ptrs=torch.zeros(8, dtype=torch.int64),
            cta_epochs=torch.empty(0, dtype=torch.int64),
            ws_bytes=352 * 1024 * 1024,
            flag_stride=592,
            world_size=8,
            rank=0,
            device=torch.device("cpu"),
            verified_variants=frozenset({(torch.float32, 8, True)}),
        )
        self.assertTrue(_workspace_fits(dummy_ws, 4096, 6144))
        self.assertTrue(_workspace_fits(dummy_ws, 16, 6144))
        self.assertTrue(_workspace_fits(dummy_ws, 8192, 6144))
        tiny_ws = dummy_ws._replace(ws_bytes=1024)
        self.assertFalse(_workspace_fits(tiny_ws, 4096, 6144))

    def test_non_sm100_rejected(self):
        with mock.patch(
            "sglang.kernels.ops.moe.moe_finalize_cp_reduce_scatter.is_cuda_sm",
            return_value=False,
        ):
            self.assertIsNone(
                get_or_create_cp_finalize_workspace(
                    SimpleNamespace(world_size=8), torch.device("cpu"), allow_init=False
                )
            )

    def test_target_finalize_fails_closed_on_invalid_inputs(self):
        dummy_ws = _CpFinalizeWorkspace(
            ws_buf=torch.empty(0, dtype=torch.uint8),
            ws_hdl=None,
            peer_ws_ptrs=torch.zeros(8, dtype=torch.int64),
            fl_buf=torch.empty(0, dtype=torch.int64),
            fl_hdl=None,
            peer_flag_ptrs=torch.zeros(8, dtype=torch.int64),
            cta_epochs=torch.empty(0, dtype=torch.int64),
            ws_bytes=352 * 1024 * 1024,
            flag_stride=592,
            world_size=8,
            rank=0,
            device=torch.device("cpu"),
            verified_variants=frozenset({(torch.float32, 8, True)}),
        )
        out = torch.empty((16, 6144), dtype=torch.bfloat16)
        target = CpFinalizeScatterTarget(output=out, workspace=dummy_ws)
        deferred = SimpleNamespace(
            gemm2_out=torch.zeros((128 * 8, 6144), dtype=torch.bfloat16),
            expanded_idx_to_permuted_idx=torch.zeros(128 * 8, dtype=torch.int32),
            expert_weights=torch.ones((128, 8), dtype=torch.float32),
            top_k=8,
        )
        shared = torch.zeros((128, 6144), dtype=torch.bfloat16)
        sentinel = torch.ones((128, 6144), dtype=torch.bfloat16)
        with mock.patch(
            "sglang.srt.layers.moe.moe_runner.flashinfer_trtllm.finalize_flashinfer_trtllm_deferred_output",
            return_value=sentinel,
        ) as fallback:
            res = target.finalize(deferred, shared)
        fallback.assert_called_once_with(deferred, shared)
        self.assertIs(res, sentinel)
        self.assertIsNot(res, target.output)

    def test_ffn_exit_prepare_cp_finalize_scatter_gates(self):
        from sglang.srt.layers.layer_boundary.exit import FfnExit
        from sglang.srt.layers.layer_boundary.ops import (
            attn_cp_reduce_scatter_output,
            attn_cp_take_back_output,
        )

        def _make_exit(
            *,
            defer_moe_finalize=False,
            declared_sum=None,
            applied_at_exit=False,
            writes_at_handoff=False,
            transform=None,
            sum_impl=None,
            returns_over_dp=False,
            completes_sum=True,
            output_move=attn_cp_reduce_scatter_output,
        ):
            steps = SimpleNamespace(
                writes_at_handoff=writes_at_handoff,
                output=SimpleNamespace(transform=transform, sum_impl=sum_impl),
                returns_over_dp=returns_over_dp,
                output_move_completes_sum=completes_sum,
                output_move=output_move,
            )
            ffn_exit = SimpleNamespace()
            ffn_exit.defer_moe_finalize = defer_moe_finalize
            ffn_exit._declared_sum = declared_sum
            ffn_exit._update = SimpleNamespace(applied_at_exit=applied_at_exit)
            ffn_exit._scattered_output = None
            ffn_exit.boundary = SimpleNamespace(
                plan=SimpleNamespace(path_for=lambda _fb: steps)
            )
            return ffn_exit

        src = torch.empty((128, 6144), dtype=torch.bfloat16)
        fake_out = torch.empty((16, 6144), dtype=torch.bfloat16)
        fake_target = SimpleNamespace(output=fake_out)
        fake_parallel = SimpleNamespace(attn_cp_group=SimpleNamespace(world_size=8))

        with (
            mock.patch(
                "sglang.srt.layers.layer_boundary.exit.get_parallel",
                return_value=fake_parallel,
            ),
            mock.patch(
                "sglang.kernels.ops.moe.moe_finalize_cp_reduce_scatter.prepare_cp_finalize_target",
                return_value=fake_target,
            ) as prep,
        ):
            # Happy path sets _scattered_output.
            ex = _make_exit()
            self.assertIs(
                FfnExit.prepare_cp_finalize_scatter(ex, src, None), fake_target
            )
            self.assertIs(ex._scattered_output, fake_out)
            prep.assert_called_once()

            # Non-matching output_move, returns_over_dp, or incomplete sum all reject.
            for bad in (
                _make_exit(output_move=attn_cp_take_back_output),
                _make_exit(completes_sum=False),
                _make_exit(returns_over_dp=True),
                _make_exit(defer_moe_finalize=True),
                _make_exit(applied_at_exit=True),
            ):
                self.assertIsNone(FfnExit.prepare_cp_finalize_scatter(bad, src, None))
                self.assertIsNone(bad._scattered_output)

    def test_expanded_stride_zero_and_overlap_rejected(self):
        from sglang.kernels.ops.moe.moe_finalize_cp_reduce_scatter import (
            _ranges_disjoint,
            _tensor_byte_range,
        )

        # Expanded stride-0 output overlaps itself; byte-range helper must detect partial overlap.
        base = torch.empty((16, 6144), dtype=torch.bfloat16)
        r_a = _tensor_byte_range(base[:8], 8, 6144)
        r_b = _tensor_byte_range(base[4:12], 8, 6144)
        r_c = _tensor_byte_range(base[8:16], 8, 6144)
        self.assertFalse(_ranges_disjoint(r_a, r_b))
        self.assertTrue(_ranges_disjoint(r_a, r_c))

        # Verify stride-0 expanded output fails can_use even when mocked as CUDA SM100.
        out_expanded = torch.empty((1, 6144), dtype=torch.bfloat16).expand(2, 6144)
        gemm2 = torch.empty((16 * 8, 6144), dtype=torch.bfloat16)
        idx = torch.zeros(16 * 8, dtype=torch.int32)
        w = torch.ones((16, 8), dtype=torch.float32)
        with (
            mock.patch.object(torch.Tensor, "is_cuda", new=True),
            mock.patch(
                "sglang.kernels.ops.moe.moe_finalize_cp_reduce_scatter.is_cuda_sm",
                return_value=True,
            ),
        ):
            self.assertFalse(
                can_use_moe_finalize_cp_reduce_scatter(
                    out_expanded, gemm2, idx, w, None, 8, 8
                )
            )
            # Disjoint slices of one storage are allowed; overlapping slices are rejected.
            buf = torch.empty((32, 6144), dtype=torch.bfloat16)
            self.assertFalse(
                can_use_moe_finalize_cp_reduce_scatter(
                    buf[:2], buf[1:17], idx, w, None, 8, 8
                )
            )
            # Output overlapping expert_weights or permuted_idx must be rejected while
            # a disjoint control with identical shape/dtypes passes.
            w_bf16 = torch.ones((8, 8), dtype=torch.bfloat16)
            gemm2_small = torch.empty((64, 8), dtype=torch.bfloat16)
            idx_small = torch.zeros(64, dtype=torch.int32)
            out_ok = torch.empty((1, 8), dtype=torch.bfloat16)
            self.assertTrue(
                can_use_moe_finalize_cp_reduce_scatter(
                    out_ok, gemm2_small, idx_small, w_bf16, None, 8, 8
                )
            )
            self.assertFalse(
                can_use_moe_finalize_cp_reduce_scatter(
                    w_bf16[7:8], gemm2_small, idx_small, w_bf16, None, 8, 8
                )
            )
            idx_as_bf16 = idx_small.view(torch.bfloat16).view(16, 8)
            self.assertFalse(
                can_use_moe_finalize_cp_reduce_scatter(
                    idx_as_bf16[:1], gemm2_small, idx_small, w_bf16, None, 8, 8
                )
            )

    def test_partial_local_alloc_failure_aborts_before_rendezvous(self):
        import sys

        from sglang.kernels.ops.moe import moe_finalize_cp_reduce_scatter as mod

        clear_cp_finalize_workspaces()
        rendezvous_calls = []

        class _FakeSymmMem:
            @staticmethod
            def empty(*args, **kwargs):
                raise RuntimeError("simulated single-rank OOM")

            @staticmethod
            def rendezvous(*args, **kwargs):
                rendezvous_calls.append(args)
                return None

        pg = SimpleNamespace(group_name="fake_pg")
        grp = SimpleNamespace(
            device_group=pg, world_size=8, rank_in_group=0, unique_name="fake_pg"
        )
        all_reduce_calls = []

        def _fake_all_reduce(tensor, op=None, group=None):
            all_reduce_calls.append(tensor.tolist())

        with (
            mock.patch.object(mod, "is_cuda_sm", return_value=True),
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=False),
            mock.patch("torch.cuda.mem_get_info", return_value=(16 << 30, 16 << 30)),
            mock.patch(
                "torch.cuda.get_device_properties",
                return_value=SimpleNamespace(multi_processor_count=148),
            ),
            mock.patch("torch.distributed.all_reduce", side_effect=_fake_all_reduce),
            mock.patch.dict(
                sys.modules, {"torch.distributed._symmetric_memory": _FakeSymmMem}
            ),
            mock.patch.object(dist, "_symmetric_memory", _FakeSymmMem, create=True),
        ):
            ws = get_or_create_cp_finalize_workspace(
                grp, torch.device("cpu"), allow_init=True
            )
            self.assertIsNone(ws)
            # Vote happened (meta + local_ok=0), and rendezvous was NEVER entered.
            self.assertEqual(len(all_reduce_calls), 2)
            self.assertEqual(all_reduce_calls[1], [0])
            self.assertEqual(rendezvous_calls, [])
        clear_cp_finalize_workspaces()

    def test_rendezvous_failure_votes_uniformly_before_next_phase(self):
        import sys

        from sglang.kernels.ops.moe import moe_finalize_cp_reduce_scatter as mod

        for fail_call in (1, 2):
            clear_cp_finalize_workspaces()
            rendezvous_calls = []
            all_reduce_calls = []

            class _FakeHdl:
                def get_buffer(self, rank, shape, dtype):
                    return torch.zeros(shape, dtype=dtype)

            class _FakeSymmMem:
                @staticmethod
                def empty(n, dtype=None, device=None):
                    return torch.zeros(min(int(n), 16), dtype=dtype, device=device)

                @staticmethod
                def rendezvous(buf, group_name):
                    rendezvous_calls.append(len(rendezvous_calls) + 1)
                    if len(rendezvous_calls) == fail_call:
                        raise RuntimeError(f"simulated rendezvous failure #{fail_call}")
                    return _FakeHdl()

            pg = SimpleNamespace(group_name=f"fake_rdv_{fail_call}")
            grp = SimpleNamespace(
                device_group=pg,
                world_size=8,
                rank_in_group=0,
                unique_name=f"fake_rdv_{fail_call}",
            )

            def _fake_all_reduce(tensor, op=None, group=None):
                all_reduce_calls.append(tensor.tolist())

            with (
                mock.patch.object(mod, "is_cuda_sm", return_value=True),
                mock.patch(
                    "torch.cuda.is_current_stream_capturing", return_value=False
                ),
                mock.patch(
                    "torch.cuda.mem_get_info", return_value=(16 << 30, 16 << 30)
                ),
                mock.patch(
                    "torch.cuda.get_device_properties",
                    return_value=SimpleNamespace(multi_processor_count=148),
                ),
                mock.patch(
                    "torch.distributed.all_reduce", side_effect=_fake_all_reduce
                ),
                mock.patch.dict(
                    sys.modules, {"torch.distributed._symmetric_memory": _FakeSymmMem}
                ),
                mock.patch.object(dist, "_symmetric_memory", _FakeSymmMem, create=True),
            ):
                ws = get_or_create_cp_finalize_workspace(
                    grp, torch.device("cpu"), allow_init=True
                )
                self.assertIsNone(ws)
                self.assertEqual(len(rendezvous_calls), fail_call)
                # Calls: meta MIN, alloc MIN, then one MIN per completed/failed rendezvous.
                self.assertEqual(len(all_reduce_calls), 2 + fail_call)
                self.assertEqual(all_reduce_calls[-1], [0])
        clear_cp_finalize_workspaces()

    def test_single_rank_jit_failure_disables_group_uniformly(self):
        from sglang.kernels.ops.moe import moe_finalize_cp_reduce_scatter as mod

        clear_cp_finalize_workspaces()
        pg = SimpleNamespace(group_name="fake_jit_pg")
        grp = SimpleNamespace(
            device_group=pg, world_size=8, rank_in_group=0, unique_name="fake_jit_pg"
        )
        fake_ws = _CpFinalizeWorkspace(
            ws_buf=torch.empty(0, dtype=torch.uint8),
            ws_hdl=None,
            peer_ws_ptrs=torch.zeros(8, dtype=torch.int64),
            fl_buf=torch.empty(0, dtype=torch.int64),
            fl_hdl=None,
            peer_flag_ptrs=torch.zeros(8, dtype=torch.int64),
            cta_epochs=torch.empty(0, dtype=torch.int64),
            ws_bytes=352 * 1024 * 1024,
            flag_stride=512,
            world_size=8,
            rank=0,
            device=torch.device("cpu"),
            pg=pg,
        )

        def _all_gather_same(out_list, obj, group=None):
            for i in range(len(out_list)):
                out_list[i] = list(obj)

        # Simulate peer rank failing JIT: MIN reduces vote_t to 0 even when local rank succeeds.
        def _peer_failed_reduce(tensor, op=None, group=None):
            tensor.fill_(0)

        with (
            mock.patch.object(mod, "is_cuda_sm", return_value=True),
            mock.patch(
                "torch.distributed.all_gather_object", side_effect=_all_gather_same
            ),
            mock.patch.object(
                mod, "get_or_create_cp_finalize_workspace", return_value=fake_ws
            ),
            mock.patch.object(mod, "_jit_finalize_cp_rs_module", return_value=object()),
            mock.patch("torch.distributed.all_reduce", side_effect=_peer_failed_reduce),
        ):
            ok = mod.preinitialize_cp_finalize_workspace(
                grp, torch.device("cpu"), variants=((torch.float32, 8, True),)
            )
            self.assertFalse(ok)
            self.assertIsNone(mod._WORKSPACES[("fake_jit_pg", 0)])
        clear_cp_finalize_workspaces()

    def test_heterogeneous_variants_and_all_ar_skip_workspace_alloc(self):
        from sglang.kernels.ops.moe import moe_finalize_cp_reduce_scatter as mod
        from sglang.srt.layers.layer_boundary.ops import (
            attn_cp_reduce_scatter_output,
            attn_cp_take_back_output,
        )
        from sglang.srt.models.deepseek_v2 import DeepseekV2MoE as Glm5NextMoE
        from sglang.srt.models.glm5_next import _collect_cp_finalize_variants

        def _make_layer(output_move, completes_sum=True):
            mlp = mock.Mock(spec=Glm5NextMoE)
            mlp._shared_expert_tp1 = False
            mlp.num_fused_shared_experts = 0
            mlp.experts = SimpleNamespace(supports_routed_deferred_finalize=True)
            mlp.config = SimpleNamespace(num_experts_per_tok=8)
            mlp.shared_experts = object()
            path = SimpleNamespace(
                writes_at_handoff=False,
                output=SimpleNamespace(transform=None, sum_impl=None),
                returns_over_dp=False,
                output_move_completes_sum=completes_sum,
                output_move=output_move,
            )
            return SimpleNamespace(
                is_layer_sparse=True,
                mlp=mlp,
                ffn_boundary=SimpleNamespace(
                    plan=SimpleNamespace(paths={"prefill": path})
                ),
            )

        # All-AR boundary model produces no eligible CP ReduceScatter variants.
        self.assertEqual(
            _collect_cp_finalize_variants([_make_layer(attn_cp_take_back_output)]),
            (),
        )
        self.assertEqual(
            _collect_cp_finalize_variants(
                [_make_layer(attn_cp_reduce_scatter_output, completes_sum=False)]
            ),
            (),
        )
        self.assertEqual(
            _collect_cp_finalize_variants([_make_layer(attn_cp_reduce_scatter_output)]),
            ((torch.bfloat16, 8, True), (torch.float32, 8, True)),
        )

        local = _make_layer(attn_cp_reduce_scatter_output)
        local.mlp._shared_expert_tp1 = local.mlp.cp_local_shared = True
        self.assertEqual(
            _collect_cp_finalize_variants([local]),
            ((torch.bfloat16, 8, False), (torch.float32, 8, False)),
        )

        # Heterogeneous variant lists across ranks intersect to empty -> zero workspace alloc.
        clear_cp_finalize_workspaces()
        pg = SimpleNamespace(group_name="fake_het_pg")
        grp = SimpleNamespace(
            device_group=pg, world_size=2, rank_in_group=0, unique_name="fake_het_pg"
        )

        def _het_gather(out_list, obj, group=None):
            out_list[0] = list(obj)
            out_list[1] = [("torch.bfloat16", 8, True)]

        with (
            mock.patch.object(mod, "is_cuda_sm", return_value=True),
            mock.patch("torch.distributed.all_gather_object", side_effect=_het_gather),
            mock.patch.object(mod, "get_or_create_cp_finalize_workspace") as alloc_mock,
        ):
            ok = mod.preinitialize_cp_finalize_workspace(
                grp, torch.device("cpu"), variants=((torch.float32, 8, True),)
            )
            self.assertFalse(ok)
            alloc_mock.assert_not_called()
            self.assertIsNone(mod._WORKSPACES[("fake_het_pg", 0)])
        clear_cp_finalize_workspaces()

    def test_unowned_target_votes_uniformly_on_single_rank_rejection(self):
        from sglang.kernels.ops.moe import moe_finalize_cp_reduce_scatter as mod

        pg = SimpleNamespace(group_name="fake_vote_pg")
        ws = _CpFinalizeWorkspace(
            ws_buf=torch.empty(0, dtype=torch.uint8),
            ws_hdl=None,
            peer_ws_ptrs=torch.zeros(2, dtype=torch.int64),
            fl_buf=torch.empty(0, dtype=torch.int64),
            fl_hdl=None,
            peer_flag_ptrs=torch.zeros(2, dtype=torch.int64),
            cta_epochs=torch.empty(0, dtype=torch.int64),
            ws_bytes=352 * 1024 * 1024,
            flag_stride=512,
            world_size=2,
            rank=1,
            device=torch.device("cpu"),
            verified_variants=frozenset({(torch.float32, 1, False)}),
            pg=pg,
        )
        # Direct-target counterexample: gemm2 = x[::2], rank 0 out = x[1:2] (local_ok=0),
        # rank 1 out = x[1:2].clone() (local_ok=1). Group MIN forces both onto fallback.
        x = torch.zeros((3, 128), dtype=torch.bfloat16)
        deferred = SimpleNamespace(
            gemm2_out=x[::2],
            expanded_idx_to_permuted_idx=torch.zeros(2, dtype=torch.int32),
            expert_weights=torch.ones((2, 1), dtype=torch.float32),
            top_k=1,
        )
        out_r0 = x[1:2]
        out_r1 = x[1:2].clone()
        t_r0 = CpFinalizeScatterTarget(output=out_r0, workspace=ws, owned_output=False)
        t_r1 = CpFinalizeScatterTarget(output=out_r1, workspace=ws, owned_output=False)

        votes = []

        def _min_zero_reduce(tensor, op=None, group=None):
            votes.append(int(tensor.item()))
            tensor.fill_(0)

        sentinel = torch.ones((2, 128), dtype=torch.bfloat16)
        with (
            mock.patch.object(torch.Tensor, "is_cuda", new=True),
            mock.patch.object(mod, "is_cuda_sm", return_value=True),
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=False),
            mock.patch("torch.distributed.all_reduce", side_effect=_min_zero_reduce),
            mock.patch(
                "sglang.srt.layers.moe.moe_runner.flashinfer_trtllm.finalize_flashinfer_trtllm_deferred_output",
                return_value=sentinel,
            ) as fallback,
        ):
            self.assertIs(t_r0.finalize(deferred, None), sentinel)
            self.assertIs(t_r1.finalize(deferred, None), sentinel)
            self.assertEqual(votes, [0, 1])
            self.assertEqual(fallback.call_count, 2)

    def test_owned_target_accepts_padded_gemm2_stride_uniformly(self):
        from sglang.kernels.ops.moe import moe_finalize_cp_reduce_scatter as mod

        ws = _CpFinalizeWorkspace(
            ws_buf=torch.empty(0, dtype=torch.uint8),
            ws_hdl=None,
            peer_ws_ptrs=torch.zeros(8, dtype=torch.int64),
            fl_buf=torch.empty(0, dtype=torch.int64),
            fl_hdl=None,
            peer_flag_ptrs=torch.zeros(8, dtype=torch.int64),
            cta_epochs=torch.empty(0, dtype=torch.int64),
            ws_bytes=352 * 1024 * 1024,
            flag_stride=592,
            world_size=8,
            rank=0,
            device=torch.device("cpu"),
            verified_variants=frozenset({(torch.float32, 8, True)}),
        )
        idx = torch.zeros(64, dtype=torch.int32)
        wt = torch.ones((8, 8), dtype=torch.float32)
        sh = torch.zeros((8, 6144), dtype=torch.bfloat16)
        gemm2_padded = torch.empty((64, 6208), dtype=torch.bfloat16)[:, :6144]
        gemm2_contig = torch.empty((64, 6144), dtype=torch.bfloat16)
        with (
            mock.patch.object(torch.Tensor, "is_cuda", new=True),
            mock.patch.object(mod, "is_cuda_sm", return_value=True),
            mock.patch.object(
                mod,
                "moe_finalize_cp_reduce_scatter",
                side_effect=lambda out, *a, **kw: out,
            ) as fused,
        ):
            for g2 in (gemm2_padded, gemm2_contig):
                out = torch.empty((1, 6144), dtype=torch.bfloat16)
                target = CpFinalizeScatterTarget(
                    output=out, workspace=ws, owned_output=True
                )
                deferred = SimpleNamespace(
                    gemm2_out=g2,
                    expanded_idx_to_permuted_idx=idx,
                    expert_weights=wt,
                    top_k=8,
                )
                self.assertIs(target.finalize(deferred, sh), out)
            self.assertEqual(fused.call_count, 2)

    @unittest.skipUnless(
        torch.cuda.is_available()
        and torch.cuda.device_count() >= 2
        and is_cuda_sm(10, torch.device("cuda:0")),
        "Requires >=2 SM100/SM103 CUDA GPUs",
    )
    def test_multigpu_parity_and_cuda_graph(self):
        world = 8 if torch.cuda.device_count() >= 8 else 2
        port = _find_free_port()
        mp.spawn(_gpu_worker, args=(world, port), nprocs=world, join=True)


if __name__ == "__main__":
    unittest.main()
