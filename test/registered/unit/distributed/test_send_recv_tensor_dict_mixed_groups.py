"""Tensor dicts that mix CPU-group and device-group tensors must round-trip.

``send_recv_tensor_dict`` posts CPU tensors on ``cpu_group`` and every other
tensor on ``device_group``. Those are distinct process groups, and
``batch_isend_irecv`` rejects a mixed-group op list.
"""

import inspect
import os
import tempfile
import unittest
from datetime import timedelta

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=25, suite="base-a-test-cpu")

_PAYLOAD_ALLOC_FUNCS = {"send_recv_tensor_dict", "_recv_buffer"}


class _HostDeviceTensor(torch.Tensor):
    """CPU storage that ``GroupCoordinator`` routes onto ``device_group``.

    CPU CI has no accelerator memory, but routing keys off ``tensor.is_cpu``.
    Gloo still needs a CPU device type, so these tensors keep CPU storage and
    report ``is_cpu == False``.
    """

    @property
    def is_cpu(self):
        return False


def _host_device_tensor(values, dtype=torch.float32):
    return torch.tensor(values, dtype=dtype).as_subclass(_HostDeviceTensor)


def _payload_device_flags(tensor_dict):
    return [
        (not value.is_cpu)
        for value in tensor_dict.values()
        if isinstance(value, torch.Tensor)
    ]


def _tensor_values(tensor):
    return torch.as_tensor(tensor).detach().cpu().clone()


class _PayloadRecvAlloc:
    """Make receive buffers for device-routed tensors report ``is_cpu == False``.

    ``send_recv_tensor_dict`` and ``recv_tensor_dict`` allocate payload buffers
    with ``torch.empty(..., device=...)``. Metadata receives also call
    ``torch.empty``, but those stay ordinary CPU tensors.
    """

    def __init__(self):
        self._real_empty = torch.empty
        self._flags = []

    def set_flags(self, flags):
        self._flags = list(flags)

    def __enter__(self):
        torch.empty = self._empty
        return self

    def __exit__(self, exc_type, exc, tb):
        torch.empty = self._real_empty
        self._flags = []
        return False

    def _empty(self, *args, **kwargs):
        tensor = self._real_empty(*args, **kwargs)
        if kwargs.get("device") is None or not self._flags:
            return tensor
        if not _called_from_payload_alloc():
            return tensor
        if self._flags.pop(0):
            return tensor.as_subclass(_HostDeviceTensor)
        return tensor


def _called_from_payload_alloc():
    frame = inspect.currentframe()
    while frame is not None:
        if frame.f_code.co_name in _PAYLOAD_ALLOC_FUNCS:
            return True
        frame = frame.f_back
    return False


def _make_coordinator(rank):
    return GroupCoordinator(
        group_ranks=[[0, 1]],
        local_rank=rank,
        torch_distributed_backend="gloo",
        use_pynccl=False,
        use_mscclpp=False,
        use_custom_allreduce=False,
        use_torch_symm_mem_all_reduce=False,
        use_hpu_communicator=False,
        use_xpu_communicator=False,
        group_name="pp",
    )


def _assert_dict_equal(got, expected):
    assert got.keys() == expected.keys(), (got.keys(), expected.keys())
    for key, want in expected.items():
        value = got[key]
        if isinstance(want, torch.Tensor):
            assert isinstance(value, torch.Tensor), (key, type(value))
            assert torch.equal(_tensor_values(value), _tensor_values(want)), (
                key,
                _tensor_values(value),
                _tensor_values(want),
            )
        else:
            assert value == want, (key, value, want)


def _rank_dict(rank, kind):
    cpu = torch.arange(4, dtype=torch.float32) + rank * 10
    device = _host_device_tensor(
        (torch.arange(3, dtype=torch.float32) + rank * 7).tolist()
    )
    if kind == "mixed":
        return {"cpu_t": cpu, "dev_t": device, "tag": rank}
    if kind == "cpu":
        return {"cpu_t": cpu, "tag": rank}
    if kind == "device":
        return {"dev_t": device, "tag": rank}
    raise ValueError(kind)


def _worker(rank, store_path):
    dist.init_process_group(
        "gloo",
        store=dist.FileStore(store_path, 2),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=60),
    )
    coord = _make_coordinator(rank)
    assert coord.cpu_group is not coord.device_group
    peer = 1 - rank

    with _PayloadRecvAlloc() as alloc:
        for kind in ("mixed", "cpu", "device"):
            send = _rank_dict(rank, kind)
            expect = _rank_dict(peer, kind)
            alloc.set_flags(_payload_device_flags(expect))
            got = coord.send_recv_tensor_dict(send, send_dst=peer, recv_src=peer)
            _assert_dict_equal(got, expect)

        # Rank 0 -> rank 1 unidirectional mixed dict.
        uni = _rank_dict(0, "mixed")
        if rank == 0:
            coord.send_tensor_dict(uni, dst=1)
        else:
            alloc.set_flags(_payload_device_flags(uni))
            got = coord.recv_tensor_dict(src=0)
            _assert_dict_equal(got, uni)

        # Rank 1 -> rank 0 unidirectional all-device dict.
        uni_dev = _rank_dict(1, "device")
        if rank == 1:
            coord.send_tensor_dict(uni_dev, dst=0)
        else:
            alloc.set_flags(_payload_device_flags(uni_dev))
            got = coord.recv_tensor_dict(src=1)
            _assert_dict_equal(got, uni_dev)

    dist.barrier()
    dist.destroy_process_group()


class TestSendRecvTensorDictMixedGroups(CustomTestCase):
    def test_mixed_cpu_and_device_tensors_round_trip_across_two_ranks(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.spawn(
                _worker,
                args=(os.path.join(tmp, "store"),),
                nprocs=2,
                join=True,
            )


if __name__ == "__main__":
    unittest.main()
