"""The opt-in limits of the symmetric-memory all-reduce: a size cap that sends
large inputs back to the default all-reduce, and a switch to the two-shot kernel."""

from unittest.mock import MagicMock, patch

import torch

from sglang.srt.distributed.device_communicators import torch_symm_mem
from sglang.srt.distributed.device_communicators.torch_symm_mem import (
    TorchSymmMemCommunicator,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _communicator(*, cap=None, force_two_shot=False, max_size=1 << 30):
    comm = object.__new__(TorchSymmMemCommunicator)
    comm.disabled = False
    comm.device = torch.device("cpu")
    comm.dtype = torch.bfloat16
    comm.max_size = max_size
    comm.all_reduce_cap = cap
    comm.force_two_shot = force_two_shot
    comm.world_size = 4
    comm.device_capability = 10
    comm.group = MagicMock(group_name="g")
    comm.buffer = torch.zeros(1 << 16, dtype=torch.bfloat16)
    return comm


def _rows(n_bytes):
    return torch.zeros(n_bytes // 2, dtype=torch.bfloat16)


def test_cap_declines_inputs_at_or_above_it():
    comm = _communicator(cap=4096)
    assert comm.should_torch_symm_mem_allreduce(_rows(4092))
    assert not comm.should_torch_symm_mem_allreduce(_rows(4096))
    assert comm.all_reduce(_rows(8192)) is None


def test_no_cap_keeps_the_built_in_limit():
    comm = _communicator(cap=None, max_size=8192)
    assert comm.should_torch_symm_mem_allreduce(_rows(4096))
    assert not comm.should_torch_symm_mem_allreduce(_rows(8192))


def test_cap_never_raises_the_built_in_limit():
    comm = _communicator(cap=1 << 20, max_size=4096)
    assert not comm.should_torch_symm_mem_allreduce(_rows(4096))


def test_two_shot_switch_selects_the_kernel():
    for force, expected in (
        (False, "multimem_all_reduce_"),
        (True, "two_shot_all_reduce_"),
    ):
        ops = MagicMock()
        with patch.object(torch_symm_mem.torch, "ops", ops):
            _communicator(force_two_shot=force).all_reduce(_rows(64))
        called = [name for name, _, _ in ops.symm_mem.mock_calls]
        assert called == [expected]
