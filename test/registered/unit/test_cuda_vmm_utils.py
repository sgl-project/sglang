"""Unit tests for the VMM cross-process handle helpers in ``vmm_utils``.

Round-trips export -> exchange -> import/map across ranks for both transports
(POSIX, FABRIC) and both mapping shapes (single base, multi-chunk span). The
only in-tree consumer, ``register_graph_inputs``, reaches this path only under
``expandable_segments``, so the tests allocate shareable buffers directly and
drive ``register_graph_inputs`` itself over hand-mapped spans. A
POSIX-only allocation forces ``export_shareable_handles`` down its POSIX
fallback (otherwise unreachable on FABRIC hardware); FABRIC cases need an
NVLink fabric (GB200/GB300) and skip elsewhere.
"""

from __future__ import annotations

import atexit
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
from cuda.bindings import driver as drv

from sglang.kernels.jit.utils import cache_once
from sglang.srt.utils import cuda_vmm_utils
from sglang.srt.utils.cuda_vmm_utils import (
    VmmGraphInputManager,
    adjacent_runs,
    check_drv,
    exchange_posix_fds,
    export_shareable_handles,
    get_allocation_granularity,
    get_device_allocation_handle_type,
    import_and_map_alloc,
    make_access_desc,
    make_device_allocation_prop,
    make_rw_access_desc,
    map_chunk_into_span,
    release_mappings,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=15, stage="base-b", runner_config="2-gpu-large")

_FABRIC = drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
_POSIX_FD = drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
_RECOMMENDED = drv.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED
_ALLOC_BYTES = 2 * 1024 * 1024


@cache_once
def _gloo_group() -> dist.ProcessGroup:
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(backend="gloo")
    atexit.register(dist.destroy_process_group)
    return dist.group.WORLD


def _make_prop(handle_type, device_id: int):
    prop = drv.CUmemAllocationProp()
    prop.type = drv.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = device_id
    prop.requestedHandleTypes = handle_type
    return prop


@cache_once
def _fabric_available() -> bool:
    """True if this device can create + export FABRIC handles (GB200/GB300)."""
    prop = _make_prop(_FABRIC, torch.cuda.current_device())
    err, gran = drv.cuMemGetAllocationGranularity(prop, _RECOMMENDED)
    if err != drv.CUresult.CUDA_SUCCESS:
        return False
    err, handle = drv.cuMemCreate(int(gran), prop, 0)
    if err != drv.CUresult.CUDA_SUCCESS:
        return False
    err, _ = drv.cuMemExportToShareableHandle(handle, _FABRIC, 0)
    drv.cuMemRelease(handle)
    return err == drv.CUresult.CUDA_SUCCESS


def _create_alloc(handle_type, size_hint: int):
    """Create a mapped, RW, shareable VMM allocation. Returns (handle, va, size)."""
    device_id = torch.cuda.current_device()
    prop = _make_prop(handle_type, device_id)
    gran = check_drv(
        drv.cuMemGetAllocationGranularity(prop, _RECOMMENDED),
        "cuMemGetAllocationGranularity",
    )
    size = ((size_hint + gran - 1) // gran) * gran
    handle = check_drv(drv.cuMemCreate(size, prop, 0), "cuMemCreate")
    va = check_drv(drv.cuMemAddressReserve(size, gran, 0, 0), "cuMemAddressReserve")
    check_drv(drv.cuMemMap(int(va), size, 0, handle, 0), "cuMemMap")
    check_drv(
        drv.cuMemSetAccess(int(va), size, [make_rw_access_desc(device_id)], 1),
        "cuMemSetAccess",
    )
    return handle, int(va), size


def _byte(rank: int, chunk: int) -> int:
    """A distinct nonzero fill byte per (rank, chunk)."""
    return (rank * 16 + chunk + 1) & 0xFF


def _assert_region(va: int, expected: int, peer: int, chunk: int) -> None:
    host = np.empty(16, dtype=np.uint8)
    check_drv(drv.cuMemcpyDtoH(host.ctypes.data, va, host.nbytes), "cuMemcpyDtoH")
    assert (host == expected).all(), (
        f"read {host.tolist()} from peer {peer} chunk {chunk}, expected all {expected}"
    )


@pytest.mark.parametrize(
    ("rejected", "expected"),
    [
        ((_FABRIC,), _POSIX_FD),
        ((_FABRIC, _POSIX_FD), 0),
    ],
)
def test_default_handle_type_fallback(monkeypatch, rejected, expected) -> None:
    device_id = torch.cuda.current_device()
    create = drv.cuMemCreate

    def reject_selected(size, prop, flags):
        if prop.requestedHandleTypes in rejected:
            return (drv.CUresult.CUDA_ERROR_NOT_SUPPORTED, None)
        return create(size, prop, flags)

    get_device_allocation_handle_type.cache_clear()
    monkeypatch.setattr(cuda_vmm_utils, "is_gpu_fabric_ready", lambda _device: True)
    monkeypatch.setattr(drv, "cuMemCreate", reject_selected)
    try:
        selected = get_device_allocation_handle_type(device_id)
        prop = make_device_allocation_prop(device_id)
        assert selected == expected
        assert prop.requestedHandleTypes == expected
        assert prop.allocFlags.gpuDirectRDMACapable == 0

        explicit = make_device_allocation_prop(
            device_id,
            handle_types=_FABRIC,
            gpu_direct_rdma=True,
        )
        assert explicit.requestedHandleTypes == _FABRIC
        assert explicit.allocFlags.gpuDirectRDMACapable == 1

        non_exportable = make_device_allocation_prop(device_id, handle_types=None)
        assert non_exportable.requestedHandleTypes == 0

        explicit_none = make_device_allocation_prop(device_id, handle_types=0)
        assert explicit_none.requestedHandleTypes == 0

        with pytest.raises(ValueError, match="handle_types must be"):
            make_device_allocation_prop(device_id, handle_types="fabric")
        with pytest.raises(ValueError, match="invalid CUDA handle-type value"):
            make_device_allocation_prop(device_id, handle_types=42)
    finally:
        get_device_allocation_handle_type.cache_clear()


@pytest.mark.parametrize(
    ("handle_types", "expected"),
    [
        (None, drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_NONE),
        (0, drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_NONE),
        (_POSIX_FD, _POSIX_FD),
        (_FABRIC, _FABRIC),
    ],
)
def test_allocation_prop_assigns_handle_type_enum(
    monkeypatch, handle_types, expected
) -> None:
    """CUDA bindings 13.0.x reject integer VMM handle types at assignment."""

    class Fields:
        pass

    class StrictAllocationProp:
        def __init__(self):
            self.location = Fields()
            self.allocFlags = Fields()
            self._requested_handle_types = None

        @property
        def requestedHandleTypes(self):
            return self._requested_handle_types

        @requestedHandleTypes.setter
        def requestedHandleTypes(self, value):
            if not isinstance(value, drv.CUmemAllocationHandleType):
                raise TypeError("requestedHandleTypes requires a CUDA enum")
            self._requested_handle_types = value

    monkeypatch.setattr(drv, "CUmemAllocationProp", StrictAllocationProp)

    prop = make_device_allocation_prop(0, handle_types=handle_types)

    assert prop.requestedHandleTypes is expected


def test_access_descriptor_permissions() -> None:
    flags = drv.CUmemAccess_flags
    assert make_access_desc(0).flags == flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    assert make_rw_access_desc(0).flags == flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    assert (
        make_access_desc(0, read_only=True).flags == flags.CU_MEM_ACCESS_FLAGS_PROT_READ
    )


def test_granularity_defaults_to_recommended(monkeypatch) -> None:
    prop = make_device_allocation_prop(0, handle_types=None)
    seen = []

    def granularity(_prop, flag):
        seen.append(flag)
        return (drv.CUresult.CUDA_SUCCESS, _ALLOC_BYTES)

    monkeypatch.setattr(drv, "cuMemGetAllocationGranularity", granularity)
    assert get_allocation_granularity(prop) == _ALLOC_BYTES
    assert seen == [_RECOMMENDED]


@pytest.mark.parametrize("n_chunks", [1, 3])
@pytest.mark.parametrize("transport", ["posix", "fabric"])
def test_handle_roundtrip(transport: str, n_chunks: int) -> None:
    group = _gloo_group()
    if transport == "fabric" and not _fabric_available():
        pytest.skip("FABRIC handles require an NVLink fabric (GB200/GB300)")
    rank = dist.get_rank(group)
    world = dist.get_world_size(group)
    device_id = torch.cuda.current_device()
    handle_type = _FABRIC if transport == "fabric" else _POSIX_FD

    handles, vas, sizes = [], [], []
    for chunk in range(n_chunks):
        handle, va, size = _create_alloc(handle_type, _ALLOC_BYTES)
        check_drv(drv.cuMemsetD8(va, _byte(rank, chunk), size), "cuMemsetD8")
        handles.append(handle)
        vas.append(va)
        sizes.append(size)
    torch.cuda.synchronize()

    posix_fds, peer_fds, mappings = [], {}, []
    try:
        fabric_handles, posix_fds, use_fabric = export_shareable_handles(
            handles, group, rank
        )
        assert use_fabric == (transport == "fabric")

        # FABRIC handles travel inline; POSIX fds are exchanged out-of-band
        # (process-local).
        local_meta = [
            (sizes[c], fabric_handles[c] if use_fabric else None)
            for c in range(n_chunks)
        ]
        all_meta = [None] * world
        dist.all_gather_object(all_meta, local_meta, group=group)
        if not use_fabric:
            peer_fds = exchange_posix_fds(
                group, rank, world, posix_fds, [n_chunks] * world
            )

        for peer in range(world):
            if peer == rank:
                continue
            peer_meta = all_meta[peer]
            if n_chunks == 1:
                size, fabric_handle = peer_meta[0]
                fd = None if use_fabric else peer_fds[(peer, 0)]
                peer_va = import_and_map_alloc(
                    fabric_handle,
                    fd,
                    size,
                    device_id,
                    use_fabric=use_fabric,
                    peer_rank=peer,
                )
                mappings.append((peer_va, size, [(0, size)]))
                _assert_region(peer_va, _byte(peer, 0), peer, 0)
                continue

            span_size = sum(size for size, _ in peer_meta)
            span_va = int(
                check_drv(
                    drv.cuMemAddressReserve(span_size, 0, 0, 0),
                    "cuMemAddressReserve(span)",
                )
            )
            rel, mapped = 0, []
            for chunk, (size, fabric_handle) in enumerate(peer_meta):
                fd = None if use_fabric else peer_fds[(peer, chunk)]
                map_chunk_into_span(
                    fabric_handle,
                    fd,
                    span_va,
                    rel,
                    size,
                    device_id,
                    use_fabric=use_fabric,
                    peer_rank=peer,
                )
                mapped.append((rel, size))
                rel += size
            mappings.append((span_va, span_size, mapped))
            rel = 0
            for chunk, (size, _) in enumerate(peer_meta):
                _assert_region(span_va + rel, _byte(peer, chunk), peer, chunk)
                rel += size
    finally:
        release_mappings(mappings)
        for fd in peer_fds.values():
            os.close(fd)
        for fd in posix_fds:
            os.close(fd)
        for handle, va, size in zip(handles, vas, sizes):
            check_drv(drv.cuMemUnmap(va, size), "cuMemUnmap")
            check_drv(drv.cuMemAddressFree(va, size), "cuMemAddressFree")
            check_drv(drv.cuMemRelease(handle), "cuMemRelease")


class _GraphInputHolder:
    """Collective stand-in: serves one pre-mapped graph input and records the
    per-rank pointers ``register_graph_inputs`` registers for it."""

    def __init__(self, bases_info, chunk_indices, offsets) -> None:
        self._bases = (bases_info, chunk_indices, offsets)
        self.peer_ptrs = None

    def get_graph_capture_bases(self):
        return self._bases

    def register_peer_mapped_inputs(self, peer_ptrs) -> None:
        self.peer_ptrs = peer_ptrs


def _create_span(handle_type, n_chunks: int, chunk_hint: int):
    """One reserved VA range backed by ``n_chunks`` separate allocations mapped
    back to back, as expandable segments lay out a tensor that outgrows one
    chunk. Returns (handles, span_va, chunk_size)."""
    device_id = torch.cuda.current_device()
    prop = _make_prop(handle_type, device_id)
    gran = check_drv(
        drv.cuMemGetAllocationGranularity(prop, _RECOMMENDED),
        "cuMemGetAllocationGranularity",
    )
    size = ((chunk_hint + gran - 1) // gran) * gran
    span_va = int(
        check_drv(
            drv.cuMemAddressReserve(size * n_chunks, gran, 0, 0),
            "cuMemAddressReserve",
        )
    )
    handles = []
    for chunk in range(n_chunks):
        handle = check_drv(drv.cuMemCreate(size, prop, 0), "cuMemCreate")
        va = span_va + chunk * size
        check_drv(drv.cuMemMap(va, size, 0, handle, 0), "cuMemMap")
        check_drv(
            drv.cuMemSetAccess(va, size, [make_rw_access_desc(device_id)], 1),
            "cuMemSetAccess",
        )
        handles.append(handle)
    return handles, span_va, size


def test_register_graph_inputs_follows_widest_input() -> None:
    """A graph input covering more than 16 allocator chunks on one rank must
    still register on every rank: the exchanged per-input struct is sized to
    the widest input across ranks, not to a fixed 16 slots."""
    group = _gloo_group()
    rank = dist.get_rank(group)
    world = dist.get_world_size(group)
    chunks_on = [20 if peer % 2 else 1 for peer in range(world)]
    handles, span_va, size = _create_span(_POSIX_FD, chunks_on[rank], _ALLOC_BYTES)
    for chunk in range(chunks_on[rank]):
        check_drv(
            drv.cuMemsetD8(span_va + chunk * size, _byte(rank, chunk), size),
            "cuMemsetD8",
        )
    torch.cuda.synchronize()

    holder = _GraphInputHolder(
        bases_info=[(span_va + chunk * size, size) for chunk in range(len(handles))],
        chunk_indices=[list(range(len(handles)))],
        offsets=[0],
    )
    manager = VmmGraphInputManager(obj=holder, group=group, rank=rank, world_size=world)
    try:
        manager.register_graph_inputs()
        (row,) = holder.peer_ptrs
        assert row[rank] == span_va
        for peer in range(world):
            if peer == rank:
                continue
            for chunk in range(chunks_on[peer]):
                _assert_region(
                    row[peer] + chunk * size, _byte(peer, chunk), peer, chunk
                )
    finally:
        manager.close()
        for chunk, handle in enumerate(handles):
            check_drv(drv.cuMemUnmap(span_va + chunk * size, size), "cuMemUnmap")
            check_drv(drv.cuMemRelease(handle), "cuMemRelease")
        check_drv(
            drv.cuMemAddressFree(span_va, size * len(handles)), "cuMemAddressFree"
        )


def test_adjacent_runs_split_at_gaps() -> None:
    """Allocations group into address-ordered runs that break wherever two are
    not back to back."""
    bases = [(300, 100), (100, 100), (500, 50), (200, 100), (550, 10)]
    assert adjacent_runs(bases) == [[1, 3, 0], [2, 4]]
    assert adjacent_runs([]) == []


def test_register_graph_inputs_maps_each_allocation_once() -> None:
    """Graph inputs that overlap on the same allocator chunks share one peer
    mapping of each chunk, and every input still resolves to the peer bytes it
    covers."""
    group = _gloo_group()
    rank = dist.get_rank(group)
    world = dist.get_world_size(group)
    spans = [_create_span(_POSIX_FD, n_chunks, _ALLOC_BYTES) for n_chunks in (5, 1)]
    bases_info = []
    for handles, span_va, size in spans:
        for chunk in range(len(handles)):
            va = span_va + chunk * size
            check_drv(
                drv.cuMemsetD8(va, _byte(rank, len(bases_info)), size), "cuMemsetD8"
            )
            bases_info.append((va, size))
    torch.cuda.synchronize()
    size = bases_info[0][1]
    # (allocations covered, byte offset from the first one)
    inputs = [
        ([0, 1, 2], 0),
        ([1, 2, 3], size // 2),
        ([2, 3, 4], 4096),
        ([0, 1, 2], 0),
        ([4], 0),
        ([5], size // 2),
    ]

    holder = _GraphInputHolder(
        bases_info=bases_info,
        chunk_indices=[chunks for chunks, _ in inputs],
        offsets=[offset for _, offset in inputs],
    )
    manager = VmmGraphInputManager(obj=holder, group=group, rank=rank, world_size=world)
    try:
        manager.register_graph_inputs()
        mapped = sum(len(chunks) for _, _, chunks in manager._peer_mappings)
        assert mapped == (world - 1) * len(bases_info)
        for (chunks, offset), row in zip(inputs, holder.peer_ptrs):
            assert row[rank] == bases_info[chunks[0]][0] + offset
            for peer in range(world):
                if peer == rank:
                    continue
                _assert_region(row[peer], _byte(peer, chunks[0]), peer, chunks[0])
                for position, chunk in enumerate(chunks):
                    _assert_region(
                        row[peer] - offset + position * size,
                        _byte(peer, chunk),
                        peer,
                        chunk,
                    )
    finally:
        manager.close()
        for handles, span_va, size in spans:
            for chunk, handle in enumerate(handles):
                check_drv(drv.cuMemUnmap(span_va + chunk * size, size), "cuMemUnmap")
                check_drv(drv.cuMemRelease(handle), "cuMemRelease")
            check_drv(
                drv.cuMemAddressFree(span_va, size * len(handles)), "cuMemAddressFree"
            )


def test_dwdp_release_with_pending_gpu_work() -> None:
    """Peer copies and their consumers must finish before DWDP unmaps the weights."""
    from sglang.srt.layers.moe.dwdp.layout import (
        DwdpExpertLayout,
        build_layer_weight_specs,
    )
    from sglang.srt.layers.moe.dwdp.transport import DWDPTransport
    from sglang.srt.layers.moe.dwdp.weight_buffer import WeightBuffer
    from sglang.srt.layers.moe.dwdp.weight_manager import DWDPWeightManager

    group = _gloo_group()
    rank, world = dist.get_rank(group), dist.get_world_size(group)
    device_id = torch.cuda.current_device()
    layout = DwdpExpertLayout(num_routed_experts=world, dwdp_size=world, dwdp_rank=rank)
    # One page per expert keeps the peer slice entirely in the prefetch buffer.
    page = cuda_vmm_utils.get_device_granularity(device_id)
    shard = torch.full((1, page), rank + 1, dtype=torch.uint8, device="cuda")
    params = {(0, "w"): shard}
    specs = build_layer_weight_specs(params, num_routed_experts=world)
    transport = DWDPTransport.create(
        layer_weight_specs=specs,
        local_params=params,
        group=SimpleNamespace(cpu_group=group, device_group=group),
        layout=layout,
        device_id=device_id,
    )
    buffer = WeightBuffer.create(
        layer_weight_specs=specs,
        handles=transport.handle_set,
        local_start=layout.local_expert_start,
        local_end=layout.local_expert_end,
        dwdp_size=world,
        device_id=device_id,
    )
    manager = DWDPWeightManager(
        weight_buffer=buffer,
        peer_views=transport.peer_views,
        peer_ranges=layout.peer_ranges,
        moe_layer_indices=[0],
        weight_names=["w"],
        dwdp_rank=rank,
        dwdp_size=world,
        transport=transport,
    )
    weights = buffer.get_full_tensor(0, "w")
    compute = torch.cuda.Stream()
    with torch.cuda.stream(compute):
        result = torch.empty_like(weights)
    try:
        with torch.cuda.stream(manager._copy_stream):
            torch.cuda._sleep(20_000_000)
        manager.prefetch_layer(0)
        with torch.cuda.stream(compute):
            manager.wait_prefetch(0)
            torch.cuda._sleep(20_000_000)
            result.copy_(weights)
    finally:
        manager.release()
        handle = transport.handle_set.get_handle(0, "w")
        check_drv(drv.cuMemRelease(handle), "cuMemRelease")

    assert compute.query()
    for peer in range(world):
        assert (result[peer] == peer + 1).all()


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(2,))
