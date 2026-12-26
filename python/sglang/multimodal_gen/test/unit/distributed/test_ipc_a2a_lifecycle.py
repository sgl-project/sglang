import os
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
import torch
from torch.overrides import TorchFunctionMode

from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a import (
    IpcA2AState,
    _peer_cuda_device,
    _Unsupported,
    ipc_a2a_ready,
    ipc_shareable_zeros,
)
from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a_multi import (
    IpcA2AMultiState,
    _PipelinePool,
    ipc_a2a_multi_ready,
)
from sglang.multimodal_gen.runtime.distributed.device_communicators.tp_peer_partial import (
    TpPeerPartials,
    staged_partials,
)
from sglang.multimodal_gen.runtime.platforms import cuda as cuda_platform
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.third_party import pynvml

_IPC = "sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a"
_MULTI = f"{_IPC}_multi"
_TP = "sglang.multimodal_gen.runtime.distributed.device_communicators.tp_peer_partial"

# ipc_a2a_ready() only sets up the transport on CUDA. Elsewhere the platform may
# lack is_full_nvlink and torch may lack the accelerator allocator-settings API.
requires_cuda = pytest.mark.skipif(
    not current_platform.is_cuda(), reason="the IPC all-to-all transport is CUDA-only"
)


@requires_cuda
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("nvlink", [False, True])
def test_ipc_requires_nvlink_before_mapping_peer_memory(monkeypatch, rank, nvlink):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,1")
    state = IpcA2AState()
    with (
        patch(f"{_IPC}.dist.get_rank", return_value=rank),
        patch(f"{_IPC}.dist.get_process_group_ranks", return_value=[0, 1]),
        patch(f"{_IPC}.torch.cuda.current_device", return_value=rank),
        patch(f"{_IPC}._peer_cuda_device", return_value=1 - rank),
        patch(
            "sglang.multimodal_gen.runtime.platforms.current_platform.is_full_nvlink",
            return_value=nvlink,
        ) as topology,
        patch(f"{_IPC}.torch.cuda.can_device_access_peer", return_value=True) as peer,
        patch("ctypes.CDLL") as cudart,
        patch(f"{_IPC}.load_ipc_a2a_sync") as kernels,
        patch(f"{_IPC}.torch.zeros"),
        patch.object(state, "_share"),
    ):
        if nvlink:
            state.init(object())
            assert state.inited
            peer.assert_called_once_with(rank, 1 - rank)
            kernels.assert_called_once()
        else:
            with pytest.raises(_Unsupported, match="NVLink"):
                state.init(object())
            assert not state.inited
            peer.assert_not_called()
            cudart.assert_not_called()
            kernels.assert_not_called()
        topology.assert_called_once_with([1, 3])


@pytest.mark.parametrize(
    "new_ranks", [[0, 2], [0, 1]], ids=["different_pair", "same_pair"]
)
def test_ipc_transport_reinitializes_only_for_a_different_rank_pair(new_ranks):
    """A second group handle over the same pair (the SP device group that
    AllToAll4D passes vs the Ulysses group USP passes) must reuse the transport."""
    state = IpcA2AState()
    old_group = object()
    new_group = object()
    state.inited = True
    state.group = old_group
    state.ranks = [0, 1]
    state.calls = 7

    def initialize(group):
        state.inited = True
        state.group = group

    with (
        patch(f"{_IPC}.IPC_A2A", state),
        patch.dict(os.environ, {"SGLANG_DIFFUSION_IPC_A2A": "1"}),
        patch(f"{_IPC}.dist.get_process_group_ranks", return_value=new_ranks),
        patch(
            "sglang.multimodal_gen.runtime.platforms.current_platform.is_cuda",
            return_value=True,
        ),
        patch(
            "sglang.multimodal_gen.runtime.distributed.get_tp_world_size",
            return_value=1,
        ),
        patch.object(state, "init", side_effect=initialize) as init,
        patch(f"{_IPC}.torch.cuda.is_current_stream_capturing", return_value=False),
    ):
        assert ipc_a2a_ready(new_group)

    replaced = new_ranks != [0, 1]
    assert init.called == replaced
    assert state.group is (new_group if replaced else old_group)
    assert state.calls == (0 if replaced else 7)


def test_peer_cuda_device_uses_the_ulysses_group_mapping():
    group = object()
    members = [("node-a", 2), ("node-a", 3)]

    def gather(output, value, *, group):
        assert value == ("node-a", 3)
        output[:] = members

    with (
        patch(f"{_IPC}.socket.gethostname", return_value="node-a"),
        patch(f"{_IPC}.dist.get_world_size", return_value=2),
        patch(f"{_IPC}.dist.all_gather_object", side_effect=gather),
    ):
        assert _peer_cuda_device(group, rank=1, device=3) == 2


def test_drop_staging_clears_cached_buffers_and_nothing_else():
    from collections import OrderedDict

    from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a import (
        IpcA2AState,
    )

    state = IpcA2AState()
    state.inited = True
    state.calls = 7
    state.staging = OrderedDict(
        {(4, 4, "bf16"): ("local", "peer"), (8, 8, "bf16"): ("l", "p")}
    )

    state.drop_staging()

    assert state.staging == OrderedDict()
    assert state.inited is True and state.calls == 7
    state.drop_staging()  # idempotent on an empty cache


def test_drop_a2a_staging_buffers_clears_the_ulysses_cache():
    import torch

    from sglang.multimodal_gen.runtime.layers.attention.parallel import usp

    usp._A2A_STAGING_BUFFERS[("qkv", torch.float16, 0)] = torch.empty(
        8, dtype=torch.float16
    )
    with patch.object(torch.cuda, "is_available", return_value=False):
        usp.drop_a2a_staging_buffers()
        usp.drop_a2a_staging_buffers()  # idempotent on an empty cache
    assert usp._A2A_STAGING_BUFFERS == {}


@requires_cuda
@pytest.mark.parametrize("expandable", [False, True])
def test_ipc_buffers_are_allocated_outside_expandable_segments(expandable):
    settings = "expandable_segments:True" if expandable else ""
    calls = []
    with (
        patch(
            f"{_IPC}.torch._C._accelerator_getAllocatorSettings",
            return_value=settings,
        ),
        patch(
            f"{_IPC}.torch._C._accelerator_setAllocatorSettings",
            side_effect=lambda conf: calls.append(conf),
        ),
        patch(f"{_IPC}.torch.zeros", side_effect=lambda *a, **k: calls.append("alloc")),
    ):
        ipc_shareable_zeros(2, 8, dtype=None)
    expected = ["expandable_segments:False", "alloc", "expandable_segments:True"]
    assert calls == (expected if expandable else ["alloc"])


def test_multi_rank_transport_exports_only_ipc_shareable_buffers():
    # under expandable segments a plain allocation exports a handle whose import
    # needs pidfd_getfd, so one such buffer sends the whole group to NCCL
    state = IpcA2AMultiState()
    shareable, exported = [], []

    def shareable_zeros(*shape, dtype):
        shareable.append(MagicMock())
        return shareable[-1]

    def share(t, group):
        exported.append(t)
        return [t, t]

    agreed = MagicMock()
    agreed.item.return_value = 1
    with (
        patch(f"{_MULTI}.ipc_shareable_zeros", side_effect=shareable_zeros),
        patch(f"{_MULTI}.torch.zeros"),
        patch(f"{_MULTI}.torch.tensor", return_value=agreed),
        patch(f"{_MULTI}.torch.cuda.current_device", return_value=0),
        patch(f"{_MULTI}.torch.cuda.can_device_access_peer", return_value=True),
        patch(f"{_MULTI}.torch.cuda.is_current_stream_capturing", return_value=False),
        patch(f"{_MULTI}.dist.get_rank", return_value=0),
        patch(f"{_MULTI}.dist.get_world_size", return_value=2),
        patch(f"{_MULTI}.dist.all_reduce"),
        patch(
            f"{_MULTI}._member_devices_and_profile",
            return_value=([0, 1], (132, (9, 0))),
        ),
        patch(f"{_MULTI}._StreamMemOps"),
        patch(f"{_MULTI}.load_ipc_a2a_sync"),
        patch("ctypes.CDLL"),
        patch.object(state, "_share", side_effect=share),
        patch.object(state, "_peer_writes_delivered", return_value=True),
    ):
        state.init(object())
        state.get_staging(8, torch.bfloat16)
        _PipelinePool(state, torch.bfloat16, 8, 8, 2)
    # flags, timeout flag, staging, pipeline receive/output boxes and counters
    assert [any(t is s for s in shareable) for t in exported] == [True] * 7


@pytest.mark.parametrize("lands", [True, False])
def test_multi_rank_transport_requires_a_peer_write_that_lands(lands):
    """CUDA reports peer access between two RTX PRO 6000s on different CPU
    sockets, yet a stream write into the peer's memory never lands there; the
    transport's waits on such a peer never return, so it must stay off."""
    state = IpcA2AMultiState()
    real_zeros, real_tensor = torch.zeros, torch.tensor
    probes = []

    def share(t, group):
        probes.append(t)
        return [t, real_zeros(t.shape, dtype=t.dtype)]

    def write(stream, flag, value):
        flag.fill_(value)  # into rank 1's copy
        if lands:
            probes[0][1] = value  # rank 1's symmetric write into mine

    memops = MagicMock()
    memops.write.side_effect = write
    with (
        patch(f"{_MULTI}._PEER_WRITE_TIMEOUT_S", 0.05),
        patch(
            f"{_MULTI}.ipc_shareable_zeros",
            side_effect=lambda *shape, dtype: real_zeros(*shape, dtype=dtype),
        ),
        patch(
            f"{_MULTI}.torch.zeros",
            side_effect=lambda *shape, dtype, device: real_zeros(*shape, dtype=dtype),
        ),
        patch(
            f"{_MULTI}.torch.tensor",
            side_effect=lambda data, dtype, device: real_tensor(data, dtype=dtype),
        ),
        patch(f"{_MULTI}.torch.cuda.current_device", return_value=0),
        patch(f"{_MULTI}.torch.cuda.can_device_access_peer", return_value=True),
        patch(f"{_MULTI}.torch.cuda.synchronize"),
        patch(f"{_MULTI}.torch.cuda.Stream"),
        patch(f"{_MULTI}.dist.get_rank", return_value=0),
        patch(f"{_MULTI}.dist.get_world_size", return_value=2),
        patch(f"{_MULTI}.dist.all_reduce"),
        patch(f"{_MULTI}.dist.barrier"),
        patch(
            f"{_MULTI}._member_devices_and_profile",
            return_value=([0, 1], (132, (9, 0))),
        ),
        patch(f"{_MULTI}._StreamMemOps", return_value=memops),
        patch(f"{_MULTI}.load_ipc_a2a_sync"),
        patch("ctypes.CDLL"),
        patch.object(state, "_share", side_effect=share),
    ):
        if lands:
            state.init(object())
            assert state.inited
        else:
            with pytest.raises(_Unsupported, match="never arrived"):
                state.init(object())
            assert not state.inited


@pytest.mark.parametrize(
    "visible,nvml,sms,waves,expected_groups,pairs",
    [
        (
            "3,1",
            pynvml.NVML_P2P_STATUS_NOT_SUPPORTED,
            (110, 188),
            (1, 1),
            2,
            ((1, 3),),
        ),
        (
            "3,1",
            pynvml.NVML_P2P_STATUS_NOT_SUPPORTED,
            (188, 110),
            (1, 2),
            None,
            ((1, 3),),
        ),
        ("3,1", pynvml.NVML_P2P_STATUS_OK, (110, 188), (2, 1), None, ((1, 3),)),
        ("3,1", pynvml.NVMLError_NotSupported, (188, 188), (2, 1), None, ((1, 3),)),
        (
            "MIG-0,MIG-1",
            pynvml.NVML_P2P_STATUS_NOT_SUPPORTED,
            (188, 188),
            (2, 1),
            None,
            (),
        ),
        (
            "3,1,2,0",
            (
                pynvml.NVML_P2P_STATUS_OK,
                pynvml.NVML_P2P_STATUS_UNKNOWN,
                pynvml.NVML_P2P_STATUS_NOT_SUPPORTED,
            ),
            (188, 188),
            (1, 1),
            2,
            ((0, 1), (0, 2), (0, 3)),
        ),
        (
            "3,1,2,0",
            (
                pynvml.NVML_P2P_STATUS_OK,
                pynvml.NVML_P2P_STATUS_UNKNOWN,
                *(pynvml.NVML_P2P_STATUS_OK,) * 4,
            ),
            (188, 188),
            (2, 1),
            None,
            ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)),
        ),
    ],
)
def test_multi_rank_tile_floor_follows_topology_and_max_sm(
    monkeypatch, visible, nvml, sms, waves, expected_groups, pairs
):
    """Auto-grouping agrees on the NVLink/PCIe wave floor and group-max SM
    count so heterogeneous-SM or mixed-topology ranks pick the same plan."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    local_sms, peer_sms = sms
    local_waves, peer_waves = waves
    state, world, reduces = IpcA2AMultiState(), len(visible.split(",")), []

    def gather_profiles(members, local, group):
        host, device, profile = local
        assert device == 0 and profile == (local_sms, (12, 0))
        members[0] = local
        for rank in range(1, world):
            members[rank] = (host, rank, (peer_sms, (12, 0)))

    def reduce_min(tensor, op, group):
        assert op == torch.distributed.ReduceOp.MIN
        reduces.append(tensor.tolist())
        if tensor.numel() == 2:
            peer = torch.as_tensor([1, -peer_waves], dtype=tensor.dtype)
            tensor.copy_(torch.minimum(tensor, peer))

    get_p2p = MagicMock(
        side_effect=nvml if isinstance(nvml, (type, tuple)) else None,
        return_value=nvml,
    )
    with (
        patch.multiple(
            _MULTI,
            IPC_A2A_MULTI=state,
            ipc_shareable_zeros=MagicMock(),
            _device_capability=MagicMock(return_value=(12, 0)),
            _StreamMemOps=MagicMock(),
            load_ipc_a2a_sync=MagicMock(),
            _sm_count=MagicMock(return_value=local_sms),
        ),
        patch.multiple(
            f"{_MULTI}.torch",
            zeros=MagicMock(),
            tensor=MagicMock(
                side_effect=lambda v, dtype=None, **_: torch.as_tensor(v, dtype=dtype)
            ),
        ),
        patch.multiple(
            f"{_MULTI}.torch.cuda",
            current_device=MagicMock(return_value=0),
            can_device_access_peer=MagicMock(return_value=True),
            is_current_stream_capturing=MagicMock(return_value=False),
        ),
        patch.multiple(
            f"{_MULTI}.dist",
            get_rank=MagicMock(return_value=0),
            get_world_size=MagicMock(return_value=world),
            all_gather_object=MagicMock(side_effect=gather_profiles),
            all_reduce=MagicMock(side_effect=reduce_min),
        ),
        patch("ctypes.CDLL"),
        patch.object(current_platform, "is_cuda", return_value=True),
        patch.object(state, "_share"),
        patch.object(state, "_peer_writes_delivered", return_value=True),
        patch.object(state, "_prebuild_group_copies"),
        patch.multiple(
            pynvml,
            nvmlInit=MagicMock(),
            nvmlShutdown=MagicMock(),
            nvmlDeviceGetHandleByIndex=MagicMock(side_effect=lambda i: i),
            nvmlDeviceGetP2PStatus=get_p2p,
        ),
    ):
        assert ipc_a2a_multi_ready(object(), enabled=True) is True
        assert state.plan_device_profile == (max(sms), (12, 0))
        assert state.min_waves == max(waves)
        q = SimpleNamespace(
            shape=(1, 4096 // world, 16 * world, 128), dtype=torch.bfloat16
        )
        plan = state._plan(q, q, q, (None, None, None), True, -1, False)
        assert (None if plan is None else plan.groups) == expected_groups

    assert get_p2p.call_args_list == [
        call(a, b, pynvml.NVML_P2P_CAPS_INDEX_NVLINK) for a, b in pairs
    ]
    assert reduces == [[1], [1, -local_waves]]


@pytest.mark.parametrize(
    "visible,nvml,peer_push",
    [
        ("3,1", pynvml.NVML_P2P_STATUS_NOT_SUPPORTED, True),
        ("3,1", pynvml.NVML_P2P_STATUS_NOT_SUPPORTED, False),
        ("3,1", pynvml.NVML_P2P_STATUS_OK, True),
        ("3,1", pynvml.NVML_P2P_STATUS_UNKNOWN, True),
        ("3,1", pynvml.NVMLError_NotSupported, True),
        ("3,1", pynvml.NVMLError_LibraryNotFound, True),
        ("MIG-0,MIG-1", pynvml.NVML_P2P_STATUS_NOT_SUPPORTED, True),
    ],
)
def test_tp_peer_partials_push_mode_follows_nvlink_topology(
    monkeypatch, visible, nvml, peer_push
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    state, device_group, cpu_group = TpPeerPartials(), object(), object()
    reduces = []

    def open_peer(t, group, rank):
        assert len(reduces) == 2
        return torch.zeros_like(t)

    def all_reduce(tensor, op=None, group=None):
        assert op == torch.distributed.ReduceOp.MIN
        reduces.append((group, int(tensor.item())))
        if len(reduces) == 2 and not peer_push:
            tensor.zero_()

    init_err = nvml is pynvml.NVMLError_LibraryNotFound
    init_called = visible == "3,1"
    queried = init_called and not init_err
    with (
        patch(f"{_TP}.dist.get_world_size", return_value=2),
        patch(f"{_TP}.dist.get_rank", return_value=0),
        patch(f"{_TP}.dist.all_reduce", side_effect=all_reduce),
        patch(f"{_TP}.torch.cuda.current_device", return_value=0),
        patch(f"{_TP}._member_devices", return_value=[0, 1]),
        patch(f"{_TP}.torch.cuda.can_device_access_peer", return_value=True),
        patch(f"{_TP}._StreamMemOps"),
        patch(f"{_TP}.torch.tensor", side_effect=lambda v, **_: torch.as_tensor(v)),
        patch("ctypes.CDLL"),
        patch(f"{_TP}._peer_signal_delivered", return_value=True),
        patch(f"{_TP}._is_sm90_device", return_value=False),
        patch.object(
            pynvml, "nvmlInit", side_effect=nvml if init_err else None
        ) as nvml_init,
        patch.object(pynvml, "nvmlShutdown") as nvml_shutdown,
        patch.object(pynvml, "nvmlDeviceGetHandleByIndex", side_effect=lambda i: i),
        patch.object(
            pynvml,
            "nvmlDeviceGetP2PStatus",
            side_effect=nvml if isinstance(nvml, type) else None,
            return_value=nvml,
        ) as get_p2p,
        patch(f"{_TP}.ipc_shareable_zeros", side_effect=torch.zeros),
        patch(f"{_TP}._open_peer", side_effect=open_peer),
        patch(f"{_TP}.torch.empty", side_effect=lambda *s, **_: torch.zeros(*s)),
        patch(f"{_TP}.torch.cuda.synchronize"),
        patch(f"{_TP}.torch.cuda.Stream") as stream_cls,
    ):
        state.init(SimpleNamespace(device_group=device_group, cpu_group=cpu_group))
        _, _, peer_recv = state.next_slot(8, torch.bfloat16)

    want_push = queried and nvml == pynvml.NVML_P2P_STATUS_NOT_SUPPORTED
    push = want_push and peer_push
    assert (
        get_p2p.call_args_list
        == [call(1, 3, pynvml.NVML_P2P_CAPS_INDEX_NVLINK)] * queried
    )
    assert nvml_init.call_count == int(init_called)
    assert nvml_shutdown.call_count == int(queried)
    assert (
        reduces
        == [(device_group, 1), (device_group, int(want_push))] + [(cpu_group, 1)] * push
    )
    assert state.copy_stream is (stream_cls.return_value if push else None)
    assert (peer_recv is not None) is push and stream_cls.call_count == int(push)


def test_device_id_to_physical_device_id_resolves_uuid_masks(monkeypatch):
    uuids = ("GPU-0", "GPU-11aa", "GPU-11bb", "GPU-3c")
    nvml = SimpleNamespace(
        nvmlInit=MagicMock(),
        nvmlShutdown=MagicMock(),
        nvmlDeviceGetCount=MagicMock(return_value=len(uuids)),
        nvmlDeviceGetHandleByIndex=lambda i: i,
        nvmlDeviceGetUUID=lambda i: uuids[i],
    )
    resolve = cuda_platform.device_id_to_physical_device_id
    with patch.object(cuda_platform, "pynvml", nvml):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-3c,GPU-11a")
        assert [resolve(0), resolve(1)] == [3, 1]
        for bad in ("MIG-0", "GPU-11"):
            monkeypatch.setenv("CUDA_VISIBLE_DEVICES", bad)
            with pytest.raises(ValueError):
                resolve(0)
        nvml.nvmlDeviceGetCount.side_effect = RuntimeError("nvml failed")
        with pytest.raises(RuntimeError, match="nvml failed"):
            resolve(0)
    assert nvml.nvmlInit.call_count == nvml.nvmlShutdown.call_count == 4


@pytest.mark.parametrize("peer_oom", [False, True])
def test_tp_peer_partials_push_alloc_oom_falls_back_to_pull(peer_oom):
    state = TpPeerPartials()
    state.copy_stream, state.cpu_group = MagicMock(), object()
    alloc_error = (
        None if peer_oom else torch.AcceleratorError("CUDA error: out of memory")
    )

    def all_reduce(tensor, op=None, group=None):
        assert tensor.device.type == "cpu" and group is state.cpu_group
        assert op == torch.distributed.ReduceOp.MIN
        if peer_oom:
            tensor.zero_()

    def fake_empty(*shape, dtype, device):
        if alloc_error is not None:
            raise alloc_error
        return torch.zeros(*shape, dtype=dtype)

    with (
        patch(f"{_TP}.torch.cuda.synchronize") as sync,
        patch(f"{_TP}.torch.cuda.empty_cache") as empty_cache,
        patch(f"{_TP}.torch.cuda.current_stream"),
        patch(f"{_TP}.dist.all_reduce", side_effect=all_reduce) as reduce_mock,
        patch(f"{_TP}.ipc_shareable_zeros", wraps=torch.zeros) as shareable,
        patch(f"{_TP}._open_peer", side_effect=lambda t, g, r: torch.zeros_like(t)),
        patch(f"{_TP}.torch.empty", side_effect=fake_empty) as empty_mock,
    ):
        # OOM at 8 elems falls back to pull while keeping copy_stream for smaller sizes.
        assert state.next_slot(8, torch.bfloat16)[2] is None
        assert state.push_oom_bytes == 32

        # Smaller (< 32 B) recovers push reusing shared; 8 pulls without retry.
        alloc_error, peer_oom = None, False
        assert state.next_slot(4, torch.bfloat16)[2] is not None
        mine4 = state.buffers[torch.bfloat16][2]
        assert state.next_slot(8, torch.bfloat16)[2] is None
        assert state.buffers[torch.bfloat16][2] is mine4 and mine4.shape == (2, 4)

        # Medium (6) syncs before growing mine; larger (12) drops mine on regrowth.
        assert state.next_slot(6, torch.bfloat16)[2] is not None
        assert state.buffers[torch.bfloat16][2].shape == (2, 6)
        assert sync.call_count == 2 and shareable.call_count == 1
        assert state.next_slot(12, torch.bfloat16)[2] is None
        assert state.buffers[torch.bfloat16][2] is None
        assert empty_mock.call_count == reduce_mock.call_count == 3

        alloc_error = RuntimeError("illegal memory access")
        with pytest.raises(RuntimeError, match="illegal memory access"):
            state.next_slot(2, torch.bfloat16)
    assert empty_cache.call_count == 1 and reduce_mock.call_count == 3


def test_tp_peer_partials_push_mode_chunks_and_orders_copy_stream():
    dim = 4
    state, ops = TpPeerPartials(), []

    class _Stream:
        def __init__(self, name):
            self.name = name

        def record_event(self):
            ops.append(("record", self.name))
            return f"{self.name}_ev"

        def wait_event(self, ev):
            ops.append(("wait", self.name, ev))

        def __enter__(self):
            streams.append(self)

        def __exit__(self, *_):
            streams.pop()

    class _LogCopy(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.Tensor.copy_:
                ops.append(("copy", streams[-1].name, args[0].shape[0]))
            return func(*args, **(kwargs or {}))

    def partial_into(rows, out):
        ops.append(("partial", streams[-1].name, rows.shape[0]))
        out[:] = rows

    streams = [_Stream("main")]
    state.flag, state.peer_flag = "flag", "peer_flag"
    state.copy_stream = _Stream("copy")
    state.memops = SimpleNamespace(
        write=lambda s, flag, seq: ops.append(("write", s.name, flag, seq)),
        wait=lambda s, flag, seq: ops.append(("wait_flag", s.name, flag, seq)),
    )
    recv = torch.zeros(2, 12 * dim, dtype=torch.bfloat16)
    peer = torch.zeros_like(recv)
    mine_buf = torch.zeros(2, 11 * dim, dtype=torch.bfloat16)
    state.buffers[torch.bfloat16] = (recv, peer, mine_buf)
    state.push_oom_bytes = recv.nbytes
    layer = SimpleNamespace(
        tp_size=2,
        reduce_results=True,
        tp_group=None,
        supports_partial_into=lambda _: True,
        partial_into=partial_into,
    )

    with (
        patch(f"{_TP}.TP_PEER_PARTIALS", state),
        patch(f"{_TP}._PUSH_CHUNK_BYTES", 24),
        patch.object(state, "ready", return_value=True),
        patch(f"{_TP}.torch.cuda.current_stream", side_effect=lambda: streams[-1]),
        patch(f"{_TP}.torch.cuda.stream", side_effect=lambda s: s),
        _LogCopy(),
    ):
        empty = torch.empty(0, dim, dtype=torch.bfloat16)
        assert staged_partials(layer, empty, empty) is None and state.calls == 0

        cases = (
            (2, [2], False),
            (11, [4, 4, 3], False),
            (12, None, True),
            (12, None, False),
            (2, [2], False),
        )
        for seq, (nrows, chunks, handoff) in enumerate(cases, 1):
            ops.clear()
            x = torch.arange(nrows * dim, dtype=torch.bfloat16).view(nrows, dim) + seq
            mine, theirs = staged_partials(layer, x, x)
            slot = seq & 1
            want_mine, want_theirs = (mine_buf, recv) if chunks else (recv, peer)
            assert torch.equal(mine, x)
            assert (mine.data_ptr(), theirs.data_ptr()) == (
                want_mine[slot].data_ptr(),
                want_theirs[slot].data_ptr(),
            )
            if chunks:
                assert torch.equal(peer[slot, : x.numel()].view(nrows, dim), x)
                body = [
                    op
                    for rows in chunks
                    for op in (
                        ("partial", "main", rows),
                        ("record", "main"),
                        ("wait", "copy", "main_ev"),
                        ("copy", "copy", rows),
                    )
                ]
            else:
                body = [("record", "copy"), ("wait", "main", "copy_ev")] * handoff + [
                    ("partial", "main", nrows)
                ]
            assert ops == body + [
                ("write", "copy" if chunks else "main", "peer_flag", seq),
                ("wait_flag", "main", "flag", seq),
            ]


def test_tp_peer_partials_sm90_nvlink_push_mode_and_threshold(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,1")
    state, device_group, cpu_group = TpPeerPartials(), object(), object()
    reduces = []

    def all_reduce(tensor, op=None, group=None):
        assert op == torch.distributed.ReduceOp.MIN
        reduces.append((group, int(tensor.item())))

    with (
        patch(f"{_TP}.dist.get_world_size", return_value=2),
        patch(f"{_TP}.dist.get_rank", return_value=0),
        patch(f"{_TP}.dist.all_reduce", side_effect=all_reduce),
        patch(f"{_TP}.torch.cuda.current_device", return_value=0),
        patch(f"{_TP}._member_devices", return_value=[0, 1]),
        patch(f"{_TP}.torch.cuda.can_device_access_peer", return_value=True),
        patch(f"{_TP}._StreamMemOps"),
        patch(f"{_TP}.torch.tensor", side_effect=lambda v, **_: torch.as_tensor(v)),
        patch("ctypes.CDLL"),
        patch(f"{_TP}._peer_signal_delivered", return_value=True),
        patch(f"{_TP}._is_sm90_device", return_value=True),
        patch.object(pynvml, "nvmlInit"),
        patch.object(pynvml, "nvmlShutdown"),
        patch.object(pynvml, "nvmlDeviceGetHandleByIndex", side_effect=lambda i: i),
        patch.object(
            pynvml, "nvmlDeviceGetP2PStatus", return_value=pynvml.NVML_P2P_STATUS_OK
        ),
        patch(f"{_TP}.ipc_shareable_zeros", side_effect=torch.zeros),
        patch(f"{_TP}._open_peer", side_effect=lambda t, g, r: torch.zeros_like(t)),
        patch(f"{_TP}.torch.empty") as empty_mock,
        patch(f"{_TP}.torch.cuda.synchronize"),
        patch(f"{_TP}.torch.cuda.Stream") as stream_cls,
        patch(f"{_TP}._NVLINK_PUSH_MIN_BYTES", 32),
    ):
        state.init(SimpleNamespace(device_group=device_group, cpu_group=cpu_group))
        assert state.nvlink_push is True
        assert state.flag.numel() == 3
        assert state.has_consumed_flag is True
        assert state.copy_stream is stream_cls.return_value
        # Below threshold (8 bf16 = 16 B < 32 B): stays on pull without push alloc.
        _, _, small_recv = state.next_slot(8, torch.bfloat16)
        assert small_recv is None
        # At/above threshold (16 bf16 = 32 B >= 32 B): reuses shared[0]/shared[1]
        # with ZERO extra torch.empty allocations (mine stays None).
        large_mine, large_theirs, large_recv = state.next_slot(16, torch.bfloat16)
        shared, peer, cached_mine = state.buffers[torch.bfloat16]
        assert cached_mine is None
        assert empty_mock.call_count == 0
        assert large_mine.data_ptr() == shared[0].data_ptr()
        assert large_theirs.data_ptr() == shared[1].data_ptr()
        assert large_recv is not None and large_recv.data_ptr() == peer[1].data_ptr()
        # Consecutive PUSH -> PUSH and PUSH -> PULL transitions reuse the same slots.
        large_mine2, large_theirs2, large_recv2 = state.next_slot(16, torch.bfloat16)
        assert large_mine2.data_ptr() == shared[0].data_ptr()
        assert large_theirs2.data_ptr() == shared[1].data_ptr()
        assert large_recv2 is not None and large_recv2.data_ptr() == peer[1].data_ptr()
        _, _, pull_again = state.next_slot(8, torch.bfloat16)
        assert pull_again is None
        assert empty_mock.call_count == 0

    assert reduces == [(device_group, 1), (device_group, 2)]


def test_tp_peer_partials_sm90_3stage_pipelined_ordering():
    from sglang.kernels.ops.diffusion.common.partial_sum import PipelinedPartialSum
    from sglang.multimodal_gen.runtime.distributed.device_communicators.tp_peer_partial import (
        _run_staged_partials,
    )

    dim = 4
    nrows = 600
    state, ops = TpPeerPartials(), []

    class _Stream:
        def __init__(self, name):
            self.name = name

        def record_event(self):
            ops.append(("record", self.name))
            return f"{self.name}_ev"

        def wait_event(self, ev):
            ops.append(("wait", self.name, ev))

        def __enter__(self):
            streams.append(self)

        def __exit__(self, *_):
            streams.pop()

    class _LogCopy(TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if func is torch.Tensor.copy_:
                ops.append(("copy", streams[-1].name, args[0].shape[0]))
            return func(*args, **(kwargs or {}))

    def partial_into(rows, out):
        ops.append(("partial", streams[-1].name, rows.shape[0]))
        out[:] = rows

    streams = [_Stream("main")]
    state.nvlink_push = True
    state.flag = torch.zeros(3, dtype=torch.int32)
    state.peer_flag = torch.zeros(3, dtype=torch.int32)
    state.copy_stream = _Stream("copy")

    def _flag_label(flag, base):
        offset = (flag.data_ptr() - base.data_ptr()) // flag.element_size()
        return {0: "done", 1: "early", 2: "consumed"}[offset]

    state.memops = SimpleNamespace(
        write=lambda s, flag, seq: ops.append(
            ("write", s.name, _flag_label(flag, state.peer_flag), seq)
        ),
        wait=lambda s, flag, seq: ops.append(
            ("wait_flag", s.name, _flag_label(flag, state.flag), seq)
        ),
    )
    recv = torch.zeros(2, nrows * dim, dtype=torch.bfloat16)
    peer = torch.zeros_like(recv)
    state.buffers[torch.bfloat16] = (recv, peer, None)
    layer = SimpleNamespace(
        tp_size=2,
        reduce_results=True,
        tp_group=None,
        supports_partial_into=lambda _: True,
        partial_into=partial_into,
    )

    with (
        patch(f"{_TP}.TP_PEER_PARTIALS", state),
        patch(f"{_TP}._NVLINK_PUSH_MIN_BYTES", 0),
        patch.object(state, "ready", return_value=True),
        patch(f"{_TP}.torch.cuda.current_stream", side_effect=lambda: streams[-1]),
        patch(f"{_TP}.torch.cuda.stream", side_effect=lambda s: s),
        _LogCopy(),
    ):
        x = torch.arange(nrows * dim, dtype=torch.bfloat16).view(nrows, dim)
        res = _run_staged_partials(layer, x, x, pipelined=True)
        assert isinstance(res, PipelinedPartialSum)
        assert res.split_row == 384
        # Unpacks cleanly as 2-tuple (mine, theirs)
        m, t = res
        assert m.shape == (nrows, dim) and t.shape == (nrows, dim)
        assert ops == [
            ("partial", "main", 192),
            ("record", "main"),
            ("wait", "copy", "main_ev"),
            ("copy", "copy", 192),
            ("partial", "main", 192),
            ("record", "main"),
            ("wait", "copy", "main_ev"),
            ("copy", "copy", 192),
            ("write", "copy", "early", 1),
            ("partial", "main", 216),
            ("record", "main"),
            ("wait", "copy", "main_ev"),
            ("copy", "copy", 216),
            ("record", "copy"),
            ("write", "copy", "done", 1),
        ]
        # Waiters are ordered and idempotent
        ops.clear()
        res.wait_first()
        res.wait_first()
        res.wait_rest()
        res.wait_rest()
        assert ops == [
            ("wait_flag", "main", "early", 1),
            ("wait_flag", "main", "done", 1),
        ]
