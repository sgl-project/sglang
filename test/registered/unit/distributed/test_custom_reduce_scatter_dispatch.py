"""Unit tests for CustomAllReduceV2 NVLink multicast reduce-scatter dispatch."""

from __future__ import annotations

import types
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.distributed.device_communicators import custom_all_reduce_v2 as car_v2
from sglang.srt.distributed.device_communicators.configs.custom_all_reduce_v2 import (
    MB,
    AllReduceConfig,
    Heuristic,
    Range,
    _sm90_configs,
    _sm100_configs,
    _sm107_configs,
)
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeCudaTensor:
    """Lightweight tensor double for CPU-only CUDA dispatch checks."""

    def __init__(
        self,
        *,
        numel: int,
        dtype: torch.dtype = torch.bfloat16,
        contiguous: bool = True,
        device_type: str = "cuda",
        device_index: int = 0,
        ptr: int = 0x1000,
    ) -> None:
        self._numel = numel
        self.dtype = dtype
        self._contiguous = contiguous
        self.device = torch.device(device_type, device_index)
        self._ptr = ptr
        self.copy_ = MagicMock()

    def numel(self) -> int:
        return self._numel

    def element_size(self) -> int:
        return torch.empty((), dtype=self.dtype).element_size()

    def is_contiguous(self) -> bool:
        return self._contiguous

    def data_ptr(self) -> int:
        return self._ptr

    def clone(self) -> _FakeCudaTensor:
        return _FakeCudaTensor(
            numel=self._numel,
            dtype=self.dtype,
            contiguous=True,
            device_type=self.device.type,
            device_index=self.device.index or 0,
            ptr=0x2000,
        )

    def contiguous(self) -> _FakeCudaTensor:
        return self if self._contiguous else self.clone()


def _make_comm(
    *,
    world_size: int = 8,
    disabled: bool = False,
    multicast: bool = True,
    has_pull: bool = True,
    max_pull_size: int = 16 * 1024 * 1024,
    graph_mc_min_bytes: int = 0,
    graph_mc_max_bytes: int = 64 * 1024 * 1024,
    eager_mc_min_bytes: int = 0,
    eager_mc_max_bytes: int = 64 * 1024 * 1024,
    graph_rs_mc_max_bytes: int | None = None,
    eager_rs_mc_max_bytes: int | None = None,
    num_mc_blocks: int | None | object = ...,
    device: torch.device | None = None,
    forced_algo=None,
    in_capture: bool = False,
    warm_obj: bool = True,
) -> car_v2.CustomAllReduceV2:
    # Construct via the real __init__ (early-returning before any CUDA/IPC setup).
    with patch.object(car_v2, "can_use_custom_all_reduce_v2", return_value=False):
        comm = car_v2.CustomAllReduceV2(group=None, device=torch.device("cpu"))
    comm.world_size = world_size
    comm.device = torch.device("cuda", 0) if device is None else device
    comm.disabled = disabled
    comm.forced_algo = forced_algo
    comm._in_capture = in_capture
    comm._supports_graph_inputs = True
    comm._max_pull_size = max_pull_size
    comm._lease = SimpleNamespace(
        has_multicast=multicast,
        get_communicator=MagicMock(return_value=MagicMock()),
    )
    comm._hier = None
    comm._ring = None
    comm._hier_ring = None
    comm._inbox = None
    comm._has_pull = has_pull
    comm._eager_plan_cache = {}
    resolved_mc_blocks = (
        (16 if multicast else None) if num_mc_blocks is ... else num_mc_blocks
    )
    resolved_graph_rs = (
        graph_mc_max_bytes if graph_rs_mc_max_bytes is None else graph_rs_mc_max_bytes
    )
    resolved_eager_rs = (
        eager_mc_max_bytes if eager_rs_mc_max_bytes is None else eager_rs_mc_max_bytes
    )
    comm.config = AllReduceConfig(
        graph=Heuristic(
            64 * 1024,
            64 * 1024,
            32 * 1024 * 1024,
            Range(graph_mc_min_bytes, graph_mc_max_bytes),
            rs_mc_max_bytes=resolved_graph_rs,
        ),
        eager=Heuristic(
            64 * 1024,
            64 * 1024,
            16 * 1024 * 1024,
            Range(eager_mc_min_bytes, eager_mc_max_bytes),
            rs_mc_max_bytes=resolved_eager_rs,
        ),
        num_push_blocks=132,
        num_pull_blocks=64,
        num_mc_blocks=resolved_mc_blocks,
    )
    comm._comm = MagicMock()
    if warm_obj:
        _ = comm.obj
    return comm


def _make_group_stub(ca_comm, pynccl):
    group = SimpleNamespace(
        ca_comm=ca_comm,
        get_available_pynccl_comm=MagicMock(return_value=pynccl),
        is_symmetric_memory_enabled=MagicMock(return_value=False),
        debug_check_symmetric_mempool=MagicMock(),
    )
    group._maybe_custom_reduce_scatter = types.MethodType(
        GroupCoordinator._maybe_custom_reduce_scatter, group
    )
    group._reduce_scatter_tensor = types.MethodType(
        GroupCoordinator._reduce_scatter_tensor, group
    )
    return group


class TestCustomReduceScatterDispatch(CustomTestCase):
    def test_should_custom_rs_accepts_valid_multicast_shapes(self):
        with patch.object(car_v2, "_is_hip", False):
            comm = _make_comm(world_size=8)
            comm_with_ar_min = _make_comm(
                world_size=8,
                eager_mc_min_bytes=2 * 1024 * 1024,
                eager_mc_max_bytes=16 * 1024 * 1024,
            )
        with patch.object(torch.cuda, "is_available", return_value=False):
            for dtype in (torch.bfloat16, torch.float16, torch.float32):
                inp = _FakeCudaTensor(numel=8 * 64 * 5120, dtype=dtype)
                self.assertTrue(comm.should_custom_rs(inp))
            # Smallest valid 16-byte shard works even if all-reduce mc.min_bytes > 0.
            self.assertTrue(
                comm_with_ar_min.should_custom_rs(
                    _FakeCudaTensor(numel=8 * 8, dtype=torch.bfloat16)
                )
            )

    def test_should_custom_rs_is_rank_uniform_for_misaligned_pointers(self):
        # Per-rank addresses must never decide collective eligibility, otherwise
        # ranks can diverge between custom reduce-scatter and NCCL and deadlock.
        with patch.object(car_v2, "_is_hip", False):
            comm = _make_comm(world_size=8)
        with patch.object(torch.cuda, "is_available", return_value=False):
            for ptr in (0x1000, 0x1002, 0x1008, 0x1010):
                self.assertTrue(
                    comm.should_custom_rs(_FakeCudaTensor(numel=8 * 64, ptr=ptr))
                )

    def test_custom_reduce_scatter_aligns_misaligned_tensors_locally(self):
        comm = _make_comm(world_size=8)
        comm_obj = comm.obj

        # Aligned fast path: no clone or temporary output allocation.
        aligned_inp = _FakeCudaTensor(numel=8 * 64, ptr=0x1000)
        aligned_out = _FakeCudaTensor(numel=64, ptr=0x1000)
        with (
            patch.object(car_v2, "custom_reduce_scatter") as mock_rs,
            patch.object(torch, "empty_like") as mock_empty_like,
        ):
            ret = comm.custom_reduce_scatter(aligned_inp, aligned_out)
            self.assertIs(ret, aligned_out)
            mock_rs.assert_called_once_with(comm_obj, aligned_inp, aligned_out)
            mock_empty_like.assert_not_called()
            aligned_out.copy_.assert_not_called()

        # Misaligned input only: clone input, write directly into aligned output.
        bad_inp = _FakeCudaTensor(numel=8 * 64, ptr=0x1002)
        with (
            patch.object(car_v2, "custom_reduce_scatter") as mock_rs,
            patch.object(torch, "empty_like") as mock_empty_like,
        ):
            ret = comm.custom_reduce_scatter(bad_inp, aligned_out)
            self.assertIs(ret, aligned_out)
            mock_rs.assert_called_once()
            _, got_inp, got_out = mock_rs.call_args.args
            self.assertIsNot(got_inp, bad_inp)
            self.assertEqual(got_inp.data_ptr() % 16, 0)
            self.assertIs(got_out, aligned_out)
            mock_empty_like.assert_not_called()
            aligned_out.copy_.assert_not_called()

        # Misaligned output only: reduce into aligned temp buffer, then copy back.
        bad_out = _FakeCudaTensor(numel=64, ptr=0x1008)
        tmp_out = _FakeCudaTensor(numel=64, ptr=0x3000)
        with (
            patch.object(car_v2, "custom_reduce_scatter") as mock_rs,
            patch.object(torch, "empty_like", return_value=tmp_out) as mock_empty_like,
        ):
            ret = comm.custom_reduce_scatter(aligned_inp, bad_out)
            self.assertIs(ret, bad_out)
            mock_empty_like.assert_called_once_with(bad_out)
            mock_rs.assert_called_once_with(comm_obj, aligned_inp, tmp_out)
            bad_out.copy_.assert_called_once_with(tmp_out)

        # Both misaligned: clone input AND use aligned temp buffer for output.
        bad_out_both = _FakeCudaTensor(numel=64, ptr=0x1006)
        tmp_out_both = _FakeCudaTensor(numel=64, ptr=0x4000)
        with (
            patch.object(car_v2, "custom_reduce_scatter") as mock_rs,
            patch.object(
                torch, "empty_like", return_value=tmp_out_both
            ) as mock_empty_like,
        ):
            ret = comm.custom_reduce_scatter(bad_inp, bad_out_both)
            self.assertIs(ret, bad_out_both)
            mock_empty_like.assert_called_once_with(bad_out_both)
            mock_rs.assert_called_once()
            _, got_inp, got_out = mock_rs.call_args.args
            self.assertIsNot(got_inp, bad_inp)
            self.assertEqual(got_inp.data_ptr() % 16, 0)
            self.assertIs(got_out, tmp_out_both)
            bad_out_both.copy_.assert_called_once_with(tmp_out_both)

    def test_should_custom_rs_rejects_invalid_conditions(self):
        valid_inp = _FakeCudaTensor(numel=8 * 32 * 1024, dtype=torch.bfloat16)

        with (
            patch.object(car_v2, "_is_hip", False),
            patch.object(torch.cuda, "is_available", return_value=False),
        ):
            comm = _make_comm(world_size=8, max_pull_size=1024 * 1024)
            self.assertTrue(comm.should_custom_rs(valid_inp))

            # Disabled / no multicast / no pull / no mc blocks / zero pull cap / forced algo.
            self.assertFalse(_make_comm(disabled=True).should_custom_rs(valid_inp))
            self.assertFalse(_make_comm(multicast=False).should_custom_rs(valid_inp))
            self.assertFalse(_make_comm(has_pull=False).should_custom_rs(valid_inp))
            self.assertFalse(
                _make_comm(multicast=True, num_mc_blocks=None).should_custom_rs(
                    valid_inp
                )
            )
            self.assertFalse(_make_comm(max_pull_size=0).should_custom_rs(valid_inp))
            self.assertFalse(
                _make_comm(forced_algo="1shot_pull").should_custom_rs(valid_inp)
            )
            # Unsupported dtype.
            self.assertFalse(
                comm.should_custom_rs(_FakeCudaTensor(numel=8 * 64, dtype=torch.int32))
            )
            # Zero-element or non-16-byte-multiple per-rank shard bytes.
            self.assertFalse(
                comm.should_custom_rs(_FakeCudaTensor(numel=0, dtype=torch.bfloat16))
            )
            self.assertFalse(
                comm.should_custom_rs(
                    _FakeCudaTensor(numel=8 * 4, dtype=torch.bfloat16)
                )
            )
            # Not divisible by 16 * world_size (e.g. 8 * 6 = 48 bf16 elems = 96B, 12B/rank).
            self.assertFalse(
                comm.should_custom_rs(
                    _FakeCudaTensor(numel=8 * 6, dtype=torch.bfloat16)
                )
            )
            # Exceeds pull workspace cap (1 MiB).
            self.assertFalse(
                comm.should_custom_rs(
                    _FakeCudaTensor(numel=8 * 128 * 1024, dtype=torch.bfloat16)
                )
            )

        with (
            patch.object(car_v2, "_is_hip", True),
            patch.object(torch.cuda, "is_available", return_value=False),
        ):
            hip_comm = _make_comm(world_size=8, max_pull_size=1024 * 1024)
            self.assertEqual(hip_comm._max_rs_bytes, 0)
            self.assertFalse(hip_comm.should_custom_rs(valid_inp))

    def test_should_custom_rs_uses_active_graph_or_eager_mc_limit(self):
        inp = _FakeCudaTensor(numel=4 * 64 * 1024, dtype=torch.bfloat16)  # 512 KiB
        with patch.object(car_v2, "_is_hip", False):
            # Asymmetric limits: graph excludes multicast (e.g. SM90 world=4), eager allows 12 MiB.
            eager_only = _make_comm(
                world_size=4,
                max_pull_size=16 * 1024 * 1024,
                graph_mc_max_bytes=0,
                eager_mc_max_bytes=32 * 1024 * 1024,
                graph_rs_mc_max_bytes=0,
                eager_rs_mc_max_bytes=12 * 1024 * 1024,
            )
            with (
                patch.object(torch.cuda, "is_available", return_value=False),
                patch.object(
                    torch.cuda,
                    "is_current_stream_capturing",
                    side_effect=AssertionError("must not query capturing without CUDA"),
                ),
            ):
                self.assertTrue(eager_only.should_custom_rs(inp))

            # Active CUDA capture (including raw/piecewise/memory-saver capture)
            # must consult the pre-resolved graph RS cap without calling _can_use_graph().
            with (
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=True
                ) as mock_capturing,
                patch.object(
                    eager_only,
                    "_can_use_graph",
                    side_effect=AssertionError("must not call _can_use_graph()"),
                ),
            ):
                self.assertFalse(eager_only.should_custom_rs(inp))
                self.assertEqual(mock_capturing.call_count, 1)

            # Opposite asymmetry: graph allows 16 MiB, eager caps RS at 256 KiB.
            graph_higher = _make_comm(
                world_size=4,
                max_pull_size=16 * 1024 * 1024,
                graph_mc_max_bytes=16 * 1024 * 1024,
                eager_mc_max_bytes=256 * 1024,
            )
            with patch.object(torch.cuda, "is_available", return_value=False):
                self.assertFalse(graph_higher.should_custom_rs(inp))
            with (
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=True
                ) as mock_capturing,
                patch.object(
                    graph_higher,
                    "_can_use_graph",
                    side_effect=AssertionError("must not call _can_use_graph()"),
                ),
            ):
                self.assertTrue(graph_higher.should_custom_rs(inp))
                self.assertEqual(mock_capturing.call_count, 1)

            # Raw capture outside capture() before self.obj was materialized must
            # decline so lazy _Workspace.finalize() is never called mid-capture.
            cold_comm = _make_comm(
                world_size=4,
                max_pull_size=16 * 1024 * 1024,
                graph_mc_max_bytes=16 * 1024 * 1024,
                eager_mc_max_bytes=16 * 1024 * 1024,
                in_capture=False,
                warm_obj=False,
            )
            self.assertNotIn("obj", cold_comm.__dict__)
            with (
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=True
                ) as mock_capturing,
            ):
                self.assertFalse(cold_comm.should_custom_rs(inp))
                self.assertEqual(mock_capturing.call_count, 1)
                self.assertNotIn("obj", cold_comm.__dict__)

    def test_should_custom_rs_rejects_over_cap_without_cuda_queries_and_queries_capture_once(
        self,
    ):
        sm90 = _sm90_configs(132)
        with patch.object(car_v2, "_is_hip", False):
            tp4_comm = _make_comm(world_size=4, max_pull_size=16 * MB, in_capture=True)
            tp4_comm.config = sm90[4].clip(
                max_push_bytes=16 * MB, max_pull_bytes=16 * MB, world_size=4
            )
            tp8_warm = _make_comm(world_size=8, max_pull_size=16 * MB, warm_obj=True)
            tp8_warm.config = sm90[8].clip(
                max_push_bytes=16 * MB, max_pull_bytes=16 * MB, world_size=8
            )

        over_64m = _FakeCudaTensor(numel=8192 * 4096, dtype=torch.bfloat16)
        over_16m_bf16 = _FakeCudaTensor(numel=2048 * 4096, dtype=torch.bfloat16)
        over_16m_fp16 = _FakeCudaTensor(numel=2048 * 4096, dtype=torch.float16)
        in_12m_bf16 = _FakeCudaTensor(numel=1536 * 4096, dtype=torch.bfloat16)
        in_12m_fp16 = _FakeCudaTensor(numel=1536 * 4096, dtype=torch.float16)

        # Clipped production SM90 TP4 config rejects 64 MiB and 16 MiB ([2048, 4096])
        # without querying CUDA, and queries capture state once for in-cap 12 MiB.
        with (
            patch.object(torch.cuda, "is_available", return_value=True) as mock_avail,
            patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ) as mock_cap,
            patch.object(
                tp4_comm,
                "_can_use_graph",
                side_effect=AssertionError("must not call _can_use_graph()"),
            ),
        ):
            self.assertFalse(tp4_comm.should_custom_rs(over_64m))
            self.assertFalse(tp4_comm.should_custom_rs(over_16m_bf16))
            self.assertFalse(tp4_comm.should_custom_rs(over_16m_fp16))
            self.assertEqual(mock_avail.call_count, 0)
            self.assertEqual(mock_cap.call_count, 0)

            self.assertTrue(tp4_comm.should_custom_rs(in_12m_bf16))
            self.assertEqual(mock_avail.call_count, 1)
            self.assertEqual(mock_cap.call_count, 1)
            self.assertTrue(tp4_comm.should_custom_rs(in_12m_fp16))
            self.assertEqual(mock_avail.call_count, 2)
            self.assertEqual(mock_cap.call_count, 2)

        with (
            patch.object(torch.cuda, "is_available", return_value=True) as mock_avail,
            patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=True
            ) as mock_cap,
        ):
            self.assertFalse(tp4_comm.should_custom_rs(in_12m_bf16))
            self.assertEqual(mock_avail.call_count, 1)
            self.assertEqual(mock_cap.call_count, 1)

        # Warm symmetric SM90 TP8 config admits 16 MiB and rejects 64 MiB with 0 CUDA queries.
        with (
            patch.object(torch.cuda, "is_available", return_value=True) as mock_avail,
            patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=True
            ) as mock_cap,
        ):
            self.assertTrue(tp8_warm.should_custom_rs(over_16m_bf16))
            self.assertFalse(tp8_warm.should_custom_rs(over_64m))
            self.assertEqual(mock_avail.call_count, 0)
            self.assertEqual(mock_cap.call_count, 0)

    def test_default_disabled_configs_and_uncap_pull_thresholds(self):
        sm90 = _sm90_configs(132)
        sm100 = _sm100_configs(148)
        sm107 = _sm107_configs(148)
        inp_ws5 = _FakeCudaTensor(numel=5 * 64, dtype=torch.bfloat16)
        inp_ws8 = _FakeCudaTensor(numel=8 * 64, dtype=torch.bfloat16)
        inp_ws4 = _FakeCudaTensor(numel=4 * 64, dtype=torch.bfloat16)

        with patch.object(car_v2, "_is_hip", False):
            # Untuned SM90 (e.g. TP5), SM100 (Blackwell), and SM107 (Rubin) stay
            # disabled by default until crossovers are tuned.
            sm90_tp5 = _make_comm(world_size=5, max_pull_size=16 * MB)
            sm90_tp5.config = sm90[5].clip(
                max_push_bytes=16 * MB, max_pull_bytes=16 * MB, world_size=5
            )
            b_tp4 = _make_comm(world_size=4, max_pull_size=32 * MB, multicast=False)
            b_tp4.config = sm100[4].clip(
                max_push_bytes=32 * MB, max_pull_bytes=32 * MB, world_size=4
            )
            b_tp5 = _make_comm(
                world_size=5, max_pull_size=32 * MB, multicast=True, in_capture=True
            )
            b_tp5.config = sm100[5].clip(
                max_push_bytes=32 * MB, max_pull_bytes=32 * MB, world_size=5
            )
            b_tp8 = _make_comm(
                world_size=8, max_pull_size=32 * MB, multicast=True, warm_obj=True
            )
            b_tp8.config = sm100[8].clip(
                max_push_bytes=32 * MB, max_pull_bytes=32 * MB, world_size=8
            )
            r_tp8 = _make_comm(world_size=8, max_pull_size=32 * MB, multicast=True)
            r_tp8.config = sm107[8].clip(
                max_push_bytes=32 * MB, max_pull_bytes=32 * MB, world_size=8
            )

        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        ):
            self.assertFalse(sm90_tp5.should_custom_rs(inp_ws5))
            self.assertFalse(b_tp4.should_custom_rs(inp_ws4))
            self.assertFalse(b_tp5.should_custom_rs(inp_ws5))
            self.assertFalse(b_tp8.should_custom_rs(inp_ws8))
            self.assertFalse(r_tp8.should_custom_rs(inp_ws8))

            # uncap_pull_thresholds() lifts multicast-enabled contexts for sweeps
            # while keeping non-multicast TP4 and TP5 graph mode disabled.
            b_tp4.uncap_pull_thresholds()
            b_tp5.uncap_pull_thresholds()
            b_tp8.uncap_pull_thresholds()
            self.assertFalse(b_tp4.should_custom_rs(inp_ws4))
            self.assertTrue(b_tp5.should_custom_rs(inp_ws5))
            self.assertTrue(b_tp8.should_custom_rs(inp_ws8))

        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
        ):
            self.assertFalse(b_tp5.should_custom_rs(inp_ws5))
            self.assertTrue(b_tp8.should_custom_rs(inp_ws8))

    def test_group_coordinator_auto_dispatch_and_fallbacks(self):
        ca_comm = SimpleNamespace(
            disabled=False,
            should_custom_rs=MagicMock(return_value=True),
            custom_reduce_scatter=MagicMock(),
        )
        pynccl = SimpleNamespace(disabled=False, reduce_scatter=MagicMock())
        pynccl.change_state = MagicMock(return_value=nullcontext())
        group = _make_group_stub(ca_comm, pynccl)

        inp = _FakeCudaTensor(numel=8 * 64)
        out = _FakeCudaTensor(numel=64)

        # Default behavior (no extra env var): auto-dispatches to CustomAllReduceV2.
        with (
            patch("sglang.srt.distributed.parallel_state._is_cpu", False),
            patch("sglang.srt.distributed.parallel_state._is_npu", False),
            patch("sglang.srt.distributed.parallel_state.is_hip", return_value=False),
        ):
            ret = group._reduce_scatter_tensor(out, inp)
            self.assertIs(ret, out)
            ca_comm.should_custom_rs.assert_called_once_with(inp)
            ca_comm.custom_reduce_scatter.assert_called_once_with(inp, out)
            pynccl.reduce_scatter.assert_not_called()

        # Non-contiguous input/output: _reduce_scatter_tensor normalizes to contiguous
        # buffers before custom reduce-scatter and copies back into output.
        ca_comm.custom_reduce_scatter.reset_mock()
        nc_inp = _FakeCudaTensor(numel=8 * 64, contiguous=False)
        nc_out = _FakeCudaTensor(numel=64, contiguous=False)
        tmp_out = _FakeCudaTensor(numel=64, contiguous=True, ptr=0x3000)
        with (
            patch("sglang.srt.distributed.parallel_state._is_cpu", False),
            patch("sglang.srt.distributed.parallel_state._is_npu", False),
            patch("sglang.srt.distributed.parallel_state.is_hip", return_value=False),
            patch.object(torch, "empty_like", return_value=tmp_out) as mock_empty_like,
        ):
            ret = group._reduce_scatter_tensor(nc_out, nc_inp)
            self.assertIs(ret, nc_out)
            mock_empty_like.assert_called_once_with(
                nc_out, memory_format=torch.contiguous_format
            )
            ca_comm.custom_reduce_scatter.assert_called_once()
            got_inp, got_out = ca_comm.custom_reduce_scatter.call_args.args
            self.assertTrue(got_inp.is_contiguous())
            self.assertIs(got_out, tmp_out)
            nc_out.copy_.assert_called_once_with(tmp_out)
            pynccl.reduce_scatter.assert_not_called()

        # Fallbacks: ca_comm=None, disabled=True, legacy v1 (no should_custom_rs),
        # should_custom_rs=False, _is_hip=True, and _is_cpu=True.
        fallback_cases = [
            (None, False, False),
            (
                SimpleNamespace(
                    disabled=True,
                    should_custom_rs=MagicMock(return_value=True),
                    custom_reduce_scatter=MagicMock(),
                ),
                False,
                False,
            ),
            (SimpleNamespace(disabled=False), False, False),
            (
                SimpleNamespace(
                    disabled=False,
                    should_custom_rs=MagicMock(return_value=False),
                    custom_reduce_scatter=MagicMock(),
                ),
                False,
                False,
            ),
            (ca_comm, False, True),
            (ca_comm, True, False),
        ]
        for fallback_comm, is_cpu, hip in fallback_cases:
            ca_comm.custom_reduce_scatter.reset_mock()
            pynccl.reduce_scatter.reset_mock()
            fb_group = _make_group_stub(fallback_comm, pynccl)
            with (
                patch("sglang.srt.distributed.parallel_state._is_cpu", is_cpu),
                patch("sglang.srt.distributed.parallel_state._is_npu", False),
                patch("sglang.srt.distributed.parallel_state.is_hip", return_value=hip),
            ):
                ret = fb_group._reduce_scatter_tensor(out, inp)
                self.assertIs(ret, out)
                if fallback_comm is not None and hasattr(
                    fallback_comm, "custom_reduce_scatter"
                ):
                    fallback_comm.custom_reduce_scatter.assert_not_called()
                pynccl.reduce_scatter.assert_called_once_with(out, inp)


if __name__ == "__main__":
    unittest.main()
