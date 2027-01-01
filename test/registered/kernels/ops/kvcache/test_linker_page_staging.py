"""Direct-linker page staging on the GPU: relayout and load-back through slots."""

import sys
import threading

import pytest
import torch

from sglang.kernels.ops.kvcache.hicache import (
    relayout_page_unified_lf,
    relayout_page_unified_mla_lf,
)
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import DevicePoolEntry
from sglang.srt.mem_cache.hybrid_cache.linker_staging import (
    LinkerPageStaging,
    PageUnifiedMHAStagingLayout,
    PageUnifiedMLAStagingLayout,
    page_unified_staging_layout,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Linker staging copies run on CUDA"
)

LAYERS, HEADS, HEAD_DIM, PAGE_SIZE, POOL_PAGES = 3, 4, 64, 16, 12
MLA_DIM = 576


def _random(shape, device, generator):
    return (
        torch.randint(
            -(2**15), 2**15 - 1, shape, generator=generator, dtype=torch.int16
        )
        .view(torch.bfloat16)
        .to(device)
    )


def _entry(device="cuda", mla=False):
    """A dense KV entry laid out as the pool assembler builds it: every K
    buffer, then every V buffer, each layer mapped to (K, V); MLA maps each
    layer to its one latent buffer."""
    generator = torch.Generator().manual_seed(11)
    rows = POOL_PAGES * PAGE_SIZE
    if mla:
        buffers = [
            _random((rows, 1, MLA_DIM), device, generator) for _ in range(LAYERS)
        ]
        mapping = {layer: layer for layer in range(LAYERS)}
    else:
        buffers = [
            _random((rows, HEADS, HEAD_DIM), device, generator)
            for _ in range(2 * LAYERS)
        ]
        mapping = {layer: (layer, LAYERS + layer) for layer in range(LAYERS)}
    return DevicePoolEntry(
        name=PoolName.KV,
        indices_from_pool=PoolName.KV,
        device_pool=None,
        components=[buffers],
        layer_mapping=mapping,
        page_size=PAGE_SIZE,
        rows_are_pages=False,
    )


def _staging(entry, groups, slots=2, region_bytes=1 << 20, reserved=None):
    return LinkerPageStaging.page_unified(
        entry,
        groups,
        num_layers=LAYERS,
        slots=slots,
        max_objects=4096,
        region_bytes=region_bytes,
        reserved_load_slots=reserved,
    )


def _bits(tensor):
    # Random bf16 bit patterns include NaNs, so compare raw bits.
    return tensor.view(torch.int16)


def _gather_reference(staging, k_buffers, v_buffers, pages, page_size) -> None:
    """The relayout kernel's byte order: page_unified, by definition."""
    pages = torch.as_tensor(pages).cpu()
    rows = (pages[:, None] * page_size + torch.arange(page_size)).reshape(-1)
    count, groups = len(pages), staging.shape[1]
    for layer, pair in enumerate(zip(k_buffers, v_buffers, strict=True)):
        for kv, buffer in enumerate(pair):
            block = buffer[rows].view(count, page_size, groups, -1, buffer.shape[-1])
            staging[:count, :, layer, kv] = block.transpose(1, 2)


def _gather_mla_reference(staging, buffers, pages, page_size) -> None:
    """The MLA relayout kernel's byte order."""
    pages = torch.as_tensor(pages).cpu()
    rows = (pages[:, None] * page_size + torch.arange(page_size)).reshape(-1)
    count = len(pages)
    for layer, buffer in enumerate(buffers):
        staging[:count, layer] = buffer[rows].view(count, page_size, -1)


def _pool(layout):
    if isinstance(layout, PageUnifiedMLAStagingLayout):
        return [(buffer,) for buffer in layout.buffers]
    return list(zip(layout.k_buffers, layout.v_buffers))


def test_layout_follows_the_entry_layer_mapping():
    entry = _entry()
    buffers = entry.components[0]
    layout = page_unified_staging_layout(entry, 2, num_layers=LAYERS)
    assert isinstance(layout, PageUnifiedMHAStagingLayout)
    assert all(a is b for a, b in zip(layout.k_buffers, buffers[:LAYERS], strict=True))
    assert all(a is b for a, b in zip(layout.v_buffers, buffers[LAYERS:], strict=True))
    assert isinstance(
        page_unified_staging_layout(_entry(mla=True), 1, num_layers=LAYERS),
        PageUnifiedMLAStagingLayout,
    )
    with pytest.raises(ValueError, match="maps 3 layers"):
        page_unified_staging_layout(entry, 2, num_layers=LAYERS + 1)
    with pytest.raises(ValueError, match="run on CUDA"):
        page_unified_staging_layout(_entry("cpu"), 2, num_layers=LAYERS)
    entry.layer_mapping[LAYERS - 1] = (LAYERS - 1, 2 * LAYERS - 1, 0)
    with pytest.raises(ValueError, match="draft"):
        page_unified_staging_layout(entry, 2, num_layers=LAYERS)


@pytest.mark.parametrize("groups", [1, 2, 4])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_relayout_writes_page_unified_blocks(groups, index_dtype):
    layout = page_unified_staging_layout(_entry(), groups, num_layers=LAYERS)
    pages = torch.tensor([5, 1, 9], dtype=index_dtype)
    staging = torch.empty(
        layout.view_dims(4, LAYERS), dtype=layout.dtype, device="cuda"
    )
    relayout_page_unified_lf(layout.k_ptrs, layout.v_ptrs, pages.cuda(), staging)
    torch.cuda.synchronize()
    blocks = staging[: len(pages)].cpu()

    # (page, group, layer, K/V, token, head in group, dim), against the pool.
    heads = HEADS // groups
    page, group, layer, token = 1, groups - 1, LAYERS - 1, 3
    row = int(pages[page]) * PAGE_SIZE + token
    for kv, buffer in enumerate((layout.k_buffers[layer], layout.v_buffers[layer])):
        source = buffer[row, group * heads : (group + 1) * heads]
        assert torch.equal(
            _bits(blocks[page, group, layer, kv, token]), _bits(source.cpu())
        )

    expected = torch.empty_like(blocks)
    _gather_reference(
        expected,
        [b.cpu() for b in layout.k_buffers],
        [b.cpu() for b in layout.v_buffers],
        pages.long(),
        PAGE_SIZE,
    )
    assert torch.equal(_bits(blocks), _bits(expected))


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_mla_relayout_writes_page_unified_blocks(index_dtype):
    layout = page_unified_staging_layout(_entry(mla=True), 1, num_layers=LAYERS)
    pages = torch.tensor([5, 1, 9], dtype=index_dtype)
    staging = torch.empty(
        layout.view_dims(4, LAYERS), dtype=layout.dtype, device="cuda"
    )
    relayout_page_unified_mla_lf(layout.ptrs, pages.cuda(), staging)
    torch.cuda.synchronize()
    blocks = staging[: len(pages)].cpu()
    expected = torch.empty_like(blocks)
    _gather_mla_reference(
        expected, [b.cpu() for b in layout.buffers], pages.long(), PAGE_SIZE
    )
    assert torch.equal(_bits(blocks), _bits(expected))
    row = int(pages[2]) * PAGE_SIZE + 7
    assert torch.equal(
        _bits(blocks[2, LAYERS - 1, 7]), _bits(layout.buffers[-1][row, 0].cpu())
    )


@pytest.mark.parametrize("groups", [0, 2, 4], ids=["mla", "g2", "g4"])
def test_round_trip_through_shared_slots(groups):
    """Offload through a slot, read back the way the store lands objects, and
    scatter them to other pages, by layer group and as whole objects. The
    offload and the loads borrow slots from the same pool."""
    mla = groups == 0
    entry = _entry(mla=mla)
    staging = _staging(entry, 1 if mla else groups)
    layout = staging.layout
    objects = layout.objects_per_page
    pool = _pool(layout)
    original = [[b.clone() for b in parts] for parts in pool]
    src_pages, dst_pages = [5, 1, 9], [2, 7, 0]
    starts = [page * PAGE_SIZE for page in dst_pages]
    dst_rows = torch.tensor([s + t for s in starts for t in range(PAGE_SIZE)])
    with staging.offload_slot() as offload:
        staging.gather(offload, torch.tensor(src_pages))
        # The store reads the offload through offload_entry's page rows.
        tokens = staging.token_slots(offload, len(src_pages))
        ptrs, sizes = staging.offload_entry.get_page_buffer_meta(tokens)
        assert ptrs == staging.object_ranges(offload, len(src_pages))[0]
        assert sizes == [layout.bytes_per_page // objects] * len(ptrs)
        stored = offload.view[: len(src_pages)].clone()
    for layer_groups in ([range(0, 2), range(2, LAYERS)], [range(0, LAYERS)]):
        for parts in pool:
            for buffer in parts:
                buffer[dst_rows.cuda()] = 0
        for layers in layer_groups:
            with staging.load_slot(len(layers)) as slot:
                if len(layers) == LAYERS:
                    ptrs, sizes = staging.object_ranges(slot, len(src_pages))
                    offsets = [0] * len(ptrs)
                else:
                    ptrs, sizes, offsets = staging.read_ranges(
                        slot, len(src_pages), layers
                    )
                    ptrs, sizes, offsets = (
                        [item for (item,) in part] for part in (ptrs, sizes, offsets)
                    )
                # Play the store: each object's layer range lands at its pointer.
                flat_stored = stored.view(len(src_pages), objects, LAYERS, -1)
                flat_slot = slot.view.view(slot.pages, objects, len(layers), -1)
                for index, (ptr, size, offset) in enumerate(zip(ptrs, sizes, offsets)):
                    page, obj = divmod(index, objects)
                    assert ptr == flat_slot[page, obj].data_ptr()
                    assert size == flat_slot[page, obj].nbytes
                    assert offset == layers.start * layout.object_layer_bytes
                    flat_slot[page, obj] = flat_stored[
                        page, obj, layers.start : layers.stop
                    ]
                torch.cuda.synchronize()
                staging.scatter(slot, starts, layers)
        for parts, saved in zip(pool, original):
            for buffer, before in zip(parts, saved):
                for src, dst in zip(src_pages, dst_pages):
                    landed = buffer[dst * PAGE_SIZE : (dst + 1) * PAGE_SIZE]
                    expected = before[src * PAGE_SIZE : (src + 1) * PAGE_SIZE]
                    assert torch.equal(_bits(landed), _bits(expected))


def _bytes_at(staging, ptr, size):
    """The staging bytes a store range points at."""
    offset = ptr - staging.buffer.data_ptr()
    return staging.buffer.view(torch.uint8)[offset : offset + size]


@pytest.mark.parametrize("groups", [0, 2, 4], ids=["mla", "g2", "g4"])
def test_offload_and_load_split_into_slot_rounds(groups):
    """More pages than a slot holds go through in rounds, against a fake store
    that copies bytes only through the pointers the staging hands out."""
    mla = groups == 0
    entry = _entry(mla=mla)
    layout = page_unified_staging_layout(entry, 1 if mla else groups, num_layers=LAYERS)
    staging = LinkerPageStaging(
        entry,
        layout,
        slots=2,
        max_objects=4096,
        region_bytes=2 * layout.bytes_per_page,
    )
    assert staging.offload_pages == 1
    objects = layout.objects_per_page
    pool = _pool(layout)
    original = [[b.clone() for b in parts] for parts in pool]
    src_pages, dst_pages = [5, 1, 9], [2, 7, 0]
    starts = [page * PAGE_SIZE for page in dst_pages]
    dst_rows = torch.tensor([s + t for s in starts for t in range(PAGE_SIZE)]).cuda()
    store, rounds = {}, []

    def put(tokens, chunk):
        rounds.append(chunk)
        ptrs, sizes = staging.offload_entry.get_page_buffer_meta(tokens)
        for index, (ptr, size) in enumerate(zip(ptrs, sizes)):
            store[chunk.start * objects + index] = _bytes_at(staging, ptr, size).clone()
        return True

    def read(ptrs, sizes, offsets, chunk):
        rounds.append(chunk)
        for index, ((ptr,), (size,), (offset,)) in enumerate(zip(ptrs, sizes, offsets)):
            stored = store[chunk.start * objects + index]
            _bytes_at(staging, ptr, size).copy_(stored[offset : offset + size])
        return True

    assert staging.offload(torch.tensor(src_pages), put)
    assert rounds == [range(0, 1), range(1, 2), range(2, 3)]
    # One layer fits all three pages in a slot; two layers or all three fit one.
    for layer_groups, expected in (
        ([range(0, 1), range(1, LAYERS)], [range(0, 3), *rounds]),
        ([range(0, LAYERS)], rounds[:3]),
    ):
        rounds.clear()
        for parts in pool:
            for buffer in parts:
                buffer[dst_rows] = 0
        for layers in layer_groups:
            assert staging.load(starts, layers, read)
        assert rounds == expected
        for parts, saved in zip(pool, original):
            for buffer, before in zip(parts, saved):
                for src, dst in zip(src_pages, dst_pages):
                    landed = buffer[dst * PAGE_SIZE : (dst + 1) * PAGE_SIZE]
                    want = before[src * PAGE_SIZE : (src + 1) * PAGE_SIZE]
                    assert torch.equal(_bits(landed), _bits(want))

    rounds.clear()
    assert not staging.offload(
        torch.tensor(src_pages), lambda tokens, chunk: rounds.append(chunk)
    )
    assert rounds == [range(0, 1)]


def test_gather_waits_for_the_producer_event():
    """The relayout runs on the slot's stream, so a write still queued on
    another stream lands first only through ``ready``."""
    staging = _staging(_entry(), 2)
    buffers = staging.layout.k_buffers + staging.layout.v_buffers
    pages = [5, 1]
    with staging.offload_slot() as slot:
        staging.gather(slot, torch.tensor(pages))
    # Load every kernel first: a lazy module load would sync the device and
    # order the streams by accident.
    buffers[0][:1].clone().fill_(1)
    torch.cuda._sleep(1)
    torch.cuda.synchronize()
    producer = torch.cuda.Stream()
    with torch.cuda.stream(producer):
        # Hold the write back long enough that an unordered read sees old bytes.
        torch.cuda._sleep(200_000_000)
        for buffer in buffers:
            for page in pages:
                buffer[page * PAGE_SIZE : (page + 1) * PAGE_SIZE].fill_(1)
        written = torch.cuda.Event()
        written.record()
    with staging.offload_slot() as slot:
        staging.gather(slot, torch.tensor(pages), ready=written)
        staged = slot.view[: len(pages)].clone()
    assert torch.all(staged == 1)


def test_slots_share_one_allocation():
    staging = _staging(_entry(), 2, slots=3)
    page_bytes = staging.layout.bytes_per_page
    assert staging.slot_bytes % page_bytes == 0
    assert staging.buffer.nbytes == 3 * staging.slot_bytes
    # Fewer layers fit more pages in the same slot.
    assert staging.slot_pages(1) == staging.slot_pages(LAYERS) * LAYERS
    with staging.load_slot(1) as a, staging.offload_slot() as b:
        assert {a.index, b.index} <= {0, 1, 2} and a.index != b.index
        base = staging.buffer.data_ptr()
        for slot in (a, b):
            assert slot.view.data_ptr() == base + slot.index * staging.slot_bytes


def test_offloads_leave_reserved_slots_to_loads():
    staging = _staging(_entry(), 2, slots=2, reserved=1)
    entered = threading.Event()

    def offload():
        with staging.offload_slot():
            entered.set()

    with staging.load_slot(LAYERS):
        thread = threading.Thread(target=offload)
        thread.start()
        # One slot is free, but it is the load reserve.
        assert not entered.wait(0.2)
        with staging.load_slot(1):
            pass
    assert entered.wait(5)
    thread.join()


def test_sizes_and_bounds_are_checked():
    entry = _entry()
    page_bytes = page_unified_staging_layout(entry, 2, num_layers=LAYERS).bytes_per_page
    with pytest.raises(ValueError, match="raise linker_staging_mb"):
        _staging(entry, 2, slots=2, region_bytes=2 * page_bytes - 1)
    with pytest.raises(ValueError, match="offloads may use"):
        _staging(entry, 2, slots=1, reserved=1)
    staging = _staging(entry, 2, slots=2, region_bytes=2 * page_bytes)
    assert staging.offload_pages == 1
    with staging.load_slot(LAYERS) as slot:
        with pytest.raises(ValueError, match="exceed"):
            staging.object_ranges(slot, 2)
        with pytest.raises(ValueError, match="exceed"):
            staging.scatter(slot, [0, PAGE_SIZE], range(LAYERS))
        with pytest.raises(ValueError, match="layers"):
            staging.read_ranges(slot, 1, range(1))
    with staging.offload_slot() as slot:
        with pytest.raises(ValueError, match="exceed"):
            staging.gather(slot, torch.tensor([0, 1]))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
