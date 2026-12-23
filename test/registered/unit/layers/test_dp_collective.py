import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.communication import dp_collective
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeStorage:
    def __init__(self, ptr: int):
        self._ptr = ptr

    def data_ptr(self) -> int:
        return self._ptr


class _FakeTensor:
    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        ptr: int,
        dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda:0",
        is_cuda: bool = True,
        contiguous: bool = True,
    ):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype
        self.device = torch.device(device)
        self.is_cuda = is_cuda
        self._contiguous = contiguous
        self._storage = _FakeStorage(ptr)

    def is_contiguous(self) -> bool:
        return self._contiguous

    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    def element_size(self) -> int:
        return self.dtype.itemsize

    def untyped_storage(self) -> _FakeStorage:
        return self._storage


class _FakeComm(dp_collective.CustomAllReduceV2):
    def __init__(self, *, disabled: bool = False, has_multicast: bool = True):
        self.disabled = disabled
        self.has_multicast = has_multicast
        self.group = "fake-group"
        self.obj = object()

    def close(self) -> None:
        pass


def _mock_cuda_sm103(monkeypatch) -> None:
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: (10, 3))


def _make_group(world_size: int, comm: _FakeComm) -> SimpleNamespace:
    return SimpleNamespace(
        world_size=world_size,
        ca_comm=comm,
        _dp_collective_key=None,
        unique_name=f"dp_ws{world_size}",
    )


@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize("rows", [1, 64, 128, 129])
@pytest.mark.parametrize("gather", [True, False])
def test_prepare_world_size_and_row_bounds(monkeypatch, world_size, rows, gather):
    registered = []
    _mock_cuda_sm103(monkeypatch)
    monkeypatch.setattr(dp_collective, "v2_push_slot_bytes", lambda _g: 2 * 1024 * 1024)
    monkeypatch.setattr(
        dp_collective.sp_collective,
        "register_comm",
        lambda provider, *, world_size, key: registered.append((world_size, key)),
    )

    group = _make_group(world_size, _FakeComm())
    local = _FakeTensor((rows, 6144), ptr=0x1000)
    other = _FakeTensor((rows * world_size, 6144), ptr=0x2000)
    src, dst = (local, other) if gather else (other, local)

    tuning = dp_collective._prepare(group, src, dst, local, gather=gather)
    expected_ok = world_size in (4, 8) and 0 < rows <= 128
    assert (tuning is not None) is expected_ok
    if expected_ok:
        assert group._dp_collective_key == group.unique_name
        assert registered == [(world_size, group.unique_name)]
    else:
        assert registered == []


def test_prepare_rejects_oversized_push_slot_at_ws4_rows128(monkeypatch):
    _mock_cuda_sm103(monkeypatch)
    monkeypatch.setattr(
        dp_collective.sp_collective,
        "register_comm",
        lambda *args, **kwargs: None,
    )
    local_bytes = 128 * 6144 * 2
    local = _FakeTensor((128, 6144), ptr=0x1000)
    other = _FakeTensor((512, 6144), ptr=0x2000)

    monkeypatch.setattr(dp_collective, "v2_push_slot_bytes", lambda _g: local_bytes - 1)
    assert (
        dp_collective._prepare(
            _make_group(4, _FakeComm()), local, other, local, gather=True
        )
        is None
    )

    monkeypatch.setattr(dp_collective, "v2_push_slot_bytes", lambda _g: local_bytes)
    assert (
        dp_collective._prepare(
            _make_group(4, _FakeComm()), local, other, local, gather=True
        )
        is not None
    )


def test_prepare_mxfp8_finalize_target_requires_ws8(monkeypatch):
    """Fused MXFP8 finalize reduce-scatter is hardcoded for world_size == 8."""
    import sglang.srt.layers.dp_attention as dp_attention

    local = _FakeTensor((48, 6144), ptr=0x1000)
    source = _FakeTensor((384, 6144), ptr=0x2000)
    _mock_cuda_sm103(monkeypatch)
    monkeypatch.setattr(dp_collective, "v2_push_slot_bytes", lambda _g: 2 * 1024 * 1024)
    monkeypatch.setattr(
        dp_collective.sp_collective,
        "register_comm",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(dp_attention, "get_local_dp_buffer", lambda _g: local)
    monkeypatch.setattr(dp_attention, "get_local_dp_buffer_len", lambda: 48)

    assert (
        dp_collective.prepare_mxfp8_finalize_target(
            _make_group(4, _FakeComm()), source, sizes=None
        )
        is None
    )
    target = dp_collective.prepare_mxfp8_finalize_target(
        _make_group(8, _FakeComm()), source, sizes=None
    )
    assert target is not None
    assert target.comm_key == "dp_ws8"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
