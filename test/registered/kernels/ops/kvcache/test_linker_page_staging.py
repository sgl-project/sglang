"""Direct-linker page staging on the GPU: relayout and load-back through slots."""

import pytest
import torch

from sglang.kernels.ops.kvcache.hicache import relayout_page_unified_lf
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache import linker_staging
from sglang.srt.mem_cache.hybrid_cache.linker_pool_assembler import DevicePoolEntry
from sglang.srt.mem_cache.hybrid_cache.linker_staging import LinkerPageStaging
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Linker staging copies run on CUDA"
)

LAYERS, HEADS, HEAD_DIM, PAGE_SIZE, POOL_PAGES = 3, 4, 64, 16, 12


def _entry():
    generator = torch.Generator().manual_seed(11)
    buffers = [
        torch.randint(
            -(2**15),
            2**15 - 1,
            (POOL_PAGES * PAGE_SIZE, HEADS, HEAD_DIM),
            generator=generator,
            dtype=torch.int16,
        )
        .view(torch.bfloat16)
        .cuda()
        for _ in range(2 * LAYERS)
    ]
    return DevicePoolEntry(
        name=PoolName.KV,
        indices_from_pool=PoolName.KV,
        device_pool=None,
        components=[buffers],
        layer_mapping={layer: (2 * layer, 2 * layer + 1) for layer in range(LAYERS)},
        page_size=PAGE_SIZE,
        rows_are_pages=False,
    )


def _staging(entry, groups):
    return LinkerPageStaging(
        entry,
        groups,
        num_layers=LAYERS,
        region_bytes=1 << 20,
        load_slots=2,
        load_layers=2,
        max_objects=4096,
    )


def _bits(tensor):
    # Random bf16 bit patterns include NaNs, so compare raw bits.
    return tensor.view(torch.int16)


@pytest.mark.parametrize("groups", [1, 2, 4])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_relayout_writes_page_unified_blocks(groups, index_dtype):
    entry = _entry()
    staging = _staging(entry, groups)
    buffers = entry.components[0]
    pages = torch.tensor([5, 1, 9], dtype=index_dtype)
    relayout_page_unified_lf(
        staging.k_ptrs, staging.v_ptrs, pages.cuda(), staging.offload
    )
    torch.cuda.synchronize()
    blocks = staging.offload[: len(pages)].cpu()

    # (page, group, layer, K/V, token, head in group, dim), against the pool.
    heads = HEADS // groups
    page, group, layer, token = 1, groups - 1, LAYERS - 1, 3
    row = int(pages[page]) * PAGE_SIZE + token
    for kv in range(2):
        source = buffers[2 * layer + kv][row, group * heads : (group + 1) * heads]
        assert torch.equal(
            _bits(blocks[page, group, layer, kv, token]), _bits(source.cpu())
        )

    expected = torch.empty_like(blocks)
    linker_staging._gather_reference(
        expected,
        [b.cpu() for b in buffers[0::2]],
        [b.cpu() for b in buffers[1::2]],
        pages.long(),
        PAGE_SIZE,
    )
    assert torch.equal(_bits(blocks), _bits(expected))


@pytest.mark.parametrize("groups", [2, 4])
def test_staging_round_trip_through_load_slots(groups):
    """Offload blocks, read back the way the store lands them, and scatter
    them to other pages, by layer group and as whole objects."""
    entry = _entry()
    staging = _staging(entry, groups)
    buffers = entry.components[0]
    original = [buffer.clone() for buffer in buffers]
    src_pages, dst_pages = [5, 1, 9], [2, 7, 0]
    starts = [page * PAGE_SIZE for page in dst_pages]
    dst_rows = torch.tensor([s + t for s in starts for t in range(PAGE_SIZE)]).cuda()
    staging.gather(torch.tensor(src_pages))
    layout = staging.layout
    for layer_groups in ([range(0, 2), range(2, LAYERS)], [range(0, LAYERS)]):
        for buffer in buffers:
            buffer[dst_rows] = 0
        for layers in layer_groups:
            with staging.load_slot(len(layers)) as (view, stream):
                if len(layers) == LAYERS:
                    ptrs, sizes = staging.object_ranges(view, len(src_pages))
                    offsets = [0] * len(ptrs)
                else:
                    ptrs, sizes, offsets = staging.read_ranges(
                        view, len(src_pages), layers
                    )
                    ptrs, sizes, offsets = (
                        [item for (item,) in part] for part in (ptrs, sizes, offsets)
                    )
                # Play the store: each object's layer range lands at its pointer.
                for index, (ptr, size, offset) in enumerate(zip(ptrs, sizes, offsets)):
                    page, group = divmod(index, groups)
                    assert ptr == view[page, group].data_ptr()
                    assert size == view[page, group].nbytes
                    assert offset == layers.start * layout.layer_bytes
                    view[page, group] = staging.offload[
                        page, group, layers.start : layers.stop
                    ]
                torch.cuda.synchronize()
                staging.scatter(view, starts, layers, stream)
        for layer in range(LAYERS):
            for kv in range(2):
                index = 2 * layer + kv
                for src, dst in zip(src_pages, dst_pages):
                    rows = slice(src * PAGE_SIZE, (src + 1) * PAGE_SIZE)
                    landed = buffers[index][dst * PAGE_SIZE : (dst + 1) * PAGE_SIZE]
                    assert torch.equal(_bits(landed), _bits(original[index][rows]))
