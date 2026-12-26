"""Unit tests for CustomAllReduceV2 NVLink multicast reduce-scatter dispatch."""

from __future__ import annotations

import os
import types
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.distributed.device_communicators import custom_all_reduce_v2 as car_v2
from sglang.srt.distributed.device_communicators.configs.custom_all_reduce_v2 import (
    AllReduceConfig,
    Heuristic,
    Range,
)
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.environ import envs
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
    max_pull_size: int = 16 * 1024 * 1024,
    graph_mc_max_bytes: int = 64 * 1024 * 1024,
    eager_mc_max_bytes: int = 64 * 1024 * 1024,
    forced_algo=None,
) -> car_v2.CustomAllReduceV2:
    # Construct via the real __init__ (early-returning before any CUDA/IPC setup).
    with patch.object(car_v2, "can_use_custom_all_reduce_v2", return_value=False):
        comm = car_v2.CustomAllReduceV2(group=None, device=torch.device("cpu"))
    comm.world_size = world_size
    comm.disabled = disabled
    comm.forced_algo = forced_algo
    comm._in_capture = False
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
    comm._has_pull = True
    comm._eager_plan_cache = {}
    comm._config = AllReduceConfig(
        graph=Heuristic(
            64 * 1024, 64 * 1024, 32 * 1024 * 1024, Range(0, graph_mc_max_bytes)
        ),
        eager=Heuristic(
            64 * 1024, 64 * 1024, 16 * 1024 * 1024, Range(0, eager_mc_max_bytes)
        ),
        num_push_blocks=132,
        num_pull_blocks=64,
        num_mc_blocks=16 if multicast else None,
    )
    comm._comm = MagicMock()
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
    def test_env_default_is_opt_in_false(self):
        self.assertFalse(envs.SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER.default)
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER", None)
            envs.SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER.clear()
            self.addCleanup(envs.SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER.clear)
            self.assertFalse(envs.SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER.get())

    def test_should_custom_rs_accepts_valid_multicast_shapes(self):
        comm = _make_comm(world_size=8)
        with patch.object(car_v2, "_is_hip", False):
            for dtype in (torch.bfloat16, torch.float16, torch.float32):
                out = _FakeCudaTensor(numel=64 * 5120, dtype=dtype)
                inp = _FakeCudaTensor(numel=8 * 64 * 5120, dtype=dtype)
                self.assertTrue(comm.should_custom_rs(inp, out))

    def test_should_custom_rs_is_rank_uniform_for_misaligned_pointers(self):
        # Per-rank addresses must never decide collective eligibility, otherwise
        # ranks can diverge between custom reduce-scatter and NCCL and deadlock.
        comm = _make_comm(world_size=8)
        with patch.object(car_v2, "_is_hip", False):
            self.assertTrue(
                comm.should_custom_rs(
                    _FakeCudaTensor(numel=8 * 64, ptr=0x1002),
                    _FakeCudaTensor(numel=64, ptr=0x1000),
                )
            )
            self.assertTrue(
                comm.should_custom_rs(
                    _FakeCudaTensor(numel=8 * 64, ptr=0x1000),
                    _FakeCudaTensor(numel=64, ptr=0x1008),
                )
            )
            self.assertTrue(
                comm.should_custom_rs(
                    _FakeCudaTensor(numel=8 * 64, ptr=0x1002),
                    _FakeCudaTensor(numel=64, ptr=0x1006),
                )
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
        comm = _make_comm(world_size=8, max_pull_size=1024 * 1024)
        valid_out = _FakeCudaTensor(numel=32 * 1024, dtype=torch.bfloat16)
        valid_inp = _FakeCudaTensor(numel=8 * 32 * 1024, dtype=torch.bfloat16)

        with patch.object(car_v2, "_is_hip", False):
            self.assertTrue(comm.should_custom_rs(valid_inp, valid_out))

            # Disabled / no multicast / forced algo.
            self.assertFalse(
                _make_comm(disabled=True).should_custom_rs(valid_inp, valid_out)
            )
            self.assertFalse(
                _make_comm(multicast=False).should_custom_rs(valid_inp, valid_out)
            )
            self.assertFalse(
                _make_comm(forced_algo="1shot_pull").should_custom_rs(
                    valid_inp, valid_out
                )
            )
            # Unsupported dtype or dtype mismatch.
            self.assertFalse(
                comm.should_custom_rs(
                    _FakeCudaTensor(numel=8 * 64, dtype=torch.int32),
                    _FakeCudaTensor(numel=64, dtype=torch.int32),
                )
            )
            self.assertFalse(
                comm.should_custom_rs(
                    _FakeCudaTensor(numel=8 * 64, dtype=torch.bfloat16),
                    _FakeCudaTensor(numel=64, dtype=torch.float16),
                )
            )
            # Non-contiguous or CPU tensor.
            self.assertFalse(
                comm.should_custom_rs(
                    _FakeCudaTensor(numel=8 * 64, contiguous=False),
                    _FakeCudaTensor(numel=64),
                )
            )
            self.assertFalse(
                comm.should_custom_rs(
                    _FakeCudaTensor(numel=8 * 64, device_type="cpu"),
                    _FakeCudaTensor(numel=64, device_type="cpu"),
                )
            )
            # Zero-element or non-16-byte-multiple output bytes.
            self.assertFalse(
                comm.should_custom_rs(
                    _FakeCudaTensor(numel=0, dtype=torch.bfloat16),
                    _FakeCudaTensor(numel=0, dtype=torch.bfloat16),
                )
            )
            self.assertFalse(
                comm.should_custom_rs(
                    _FakeCudaTensor(numel=8 * 4, dtype=torch.bfloat16),
                    _FakeCudaTensor(numel=4, dtype=torch.bfloat16),
                )
            )
            # Exceeds pull workspace cap (1 MiB).
            self.assertFalse(
                comm.should_custom_rs(
                    _FakeCudaTensor(numel=8 * 128 * 1024, dtype=torch.bfloat16),
                    _FakeCudaTensor(numel=128 * 1024, dtype=torch.bfloat16),
                )
            )
            # Input numel != world_size * output numel.
            self.assertFalse(
                comm.should_custom_rs(
                    _FakeCudaTensor(numel=4 * 64),
                    _FakeCudaTensor(numel=64),
                )
            )

        with patch.object(car_v2, "_is_hip", True):
            self.assertFalse(comm.should_custom_rs(valid_inp, valid_out))

    def test_should_custom_rs_uses_active_graph_or_eager_mc_limit(self):
        # Asymmetric limits: graph excludes multicast (e.g. SM90 world=4), eager allows 32 MiB.
        eager_only = _make_comm(
            world_size=4,
            max_pull_size=32 * 1024 * 1024,
            graph_mc_max_bytes=0,
            eager_mc_max_bytes=32 * 1024 * 1024,
        )
        out = _FakeCudaTensor(numel=64 * 1024, dtype=torch.bfloat16)  # 128 KiB
        inp = _FakeCudaTensor(numel=4 * 64 * 1024, dtype=torch.bfloat16)  # 512 KiB
        with patch.object(car_v2, "_is_hip", False):
            with patch.object(eager_only, "_can_use_graph", return_value=False):
                self.assertTrue(eager_only.should_custom_rs(inp, out))
            with patch.object(eager_only, "_can_use_graph", return_value=True):
                self.assertFalse(eager_only.should_custom_rs(inp, out))

        # Opposite asymmetry: graph allows 16 MiB, eager caps multicast at 256 KiB.
        graph_higher = _make_comm(
            world_size=4,
            max_pull_size=16 * 1024 * 1024,
            graph_mc_max_bytes=16 * 1024 * 1024,
            eager_mc_max_bytes=256 * 1024,
        )
        with patch.object(car_v2, "_is_hip", False):
            with patch.object(graph_higher, "_can_use_graph", return_value=False):
                self.assertFalse(graph_higher.should_custom_rs(inp, out))
            with patch.object(graph_higher, "_can_use_graph", return_value=True):
                self.assertTrue(graph_higher.should_custom_rs(inp, out))

    def test_group_coordinator_default_off_and_opt_in_dispatch(self):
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

        # Default (env unset): opt-in flag is False, so NCCL runs.
        with (
            patch("sglang.srt.distributed.parallel_state._is_cpu", False),
            patch("sglang.srt.distributed.parallel_state._is_npu", False),
            patch("sglang.srt.distributed.parallel_state.is_hip", return_value=False),
            patch.dict(os.environ, {}, clear=False),
        ):
            os.environ.pop("SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER", None)
            envs.SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER.clear()
            self.addCleanup(envs.SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER.clear)
            ret = group._reduce_scatter_tensor(out, inp)
            self.assertIs(ret, out)
            ca_comm.custom_reduce_scatter.assert_not_called()
            pynccl.reduce_scatter.assert_called_once_with(out, inp)

        pynccl.reduce_scatter.reset_mock()
        with (
            patch("sglang.srt.distributed.parallel_state._is_cpu", False),
            patch("sglang.srt.distributed.parallel_state._is_npu", False),
            patch("sglang.srt.distributed.parallel_state.is_hip", return_value=False),
            envs.SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER.override(True),
        ):
            ret = group._reduce_scatter_tensor(out, inp)
            self.assertIs(ret, out)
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
            envs.SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER.override(True),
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

        ca_comm.custom_reduce_scatter.reset_mock()
        with (
            patch("sglang.srt.distributed.parallel_state._is_cpu", False),
            patch("sglang.srt.distributed.parallel_state._is_npu", False),
            patch("sglang.srt.distributed.parallel_state.is_hip", return_value=False),
            envs.SGLANG_ENABLE_CUSTOM_REDUCE_SCATTER.override(False),
        ):
            ret = group._reduce_scatter_tensor(out, inp)
            self.assertIs(ret, out)
            ca_comm.custom_reduce_scatter.assert_not_called()
            pynccl.reduce_scatter.assert_called_once_with(out, inp)


if __name__ == "__main__":
    unittest.main()
