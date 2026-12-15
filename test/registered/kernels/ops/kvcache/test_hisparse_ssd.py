import os

import pytest
import torch

from sglang.srt.utils import is_cuda
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not is_cuda(), reason="needs CUDA")

if is_cuda():
    from sglang.kernels.ops.kvcache.hisparse_ssd import (
        ERROR_OUT_OF_FRAMES,
        IO_OP_READ,
        IO_OP_WRITE,
        SSD_IO_ERRORS,
        SSD_POS_BASE,
        open_ssd_io_engine,
        resolve_ssd_misses,
    )

DEVICE = "cuda"
BLOCK = 8
TOP_K = 4
ITEM_BYTES = 64


class _Frames:
    """One layer's frame tables, sized like HiSparseSSDTier lays them out."""

    def __init__(self, *, max_reqs: int, max_blocks: int, num_frames: int, free: list):
        i32 = dict(dtype=torch.int32, device=DEVICE)
        self.frame_of = torch.full((max_reqs, max_blocks), -1, **i32)
        self.frame_owner = torch.full(
            (num_frames,), -1, dtype=torch.int64, device=DEVICE
        )
        self.last_use = torch.zeros((num_frames,), **i32)
        self.step = torch.tensor([7], **i32)
        self.free_frames = torch.full((num_frames + 1,), -1, **i32)
        self.free_frames[: len(free)] = torch.tensor(free, **i32)
        self.free_count = torch.tensor([len(free)], **i32)
        self.error = torch.zeros((1,), **i32)


def _resolve(frames, *, miss_src, miss_count, top_k_blocks, io_reqs, io_count):
    resolve_ssd_misses(
        miss_src=miss_src,
        miss_count=miss_count,
        top_k_blocks=top_k_blocks,
        req_pool_indices=torch.tensor([2], dtype=torch.int64, device=DEVICE),
        num_real_reqs=torch.tensor([1], dtype=torch.int32, device=DEVICE),
        frame_of=frames.frame_of,
        frame_owner=frames.frame_owner,
        last_use=frames.last_use,
        step=frames.step,
        free_frames=frames.free_frames,
        free_count=frames.free_count,
        io_reqs=io_reqs,
        io_count=io_count,
        error=frames.error,
        layer=1,
        num_layers=3,
        host_k_addr=1 << 40,
        host_v_addr=2 << 40,
        item_size_bytes=ITEM_BYTES,
        block_tokens=BLOCK,
        num_files=2,
    )


def test_resolve_reads_each_missing_block_once_and_patches_slots() -> None:
    """One read pair per non-resident block, also when top-k repeats a block;
    resident blocks need no read; every miss lands in its block's frame."""
    max_blocks = 16
    frames = _Frames(max_reqs=4, max_blocks=max_blocks, num_frames=10, free=[5, 6, 7])
    frames.frame_of[2, 3] = 9  # block 3 already resident
    frames.frame_owner[9] = 2 * max_blocks + 3
    # Selected blocks (5 repeated); misses in blocks 5, 3 and 11, none in block 0.
    top_k_blocks = torch.tensor([[5, 3, 5, 0]], dtype=torch.int32, device=DEVICE)
    miss_pos = [5 * BLOCK + 1, 5 * BLOCK + 6, 3 * BLOCK + 0, 11 * BLOCK + 2]
    top_k_blocks[0, 3] = 11
    miss_src = torch.full((1, TOP_K * BLOCK), 123, dtype=torch.int64, device=DEVICE)
    miss_src[0, : len(miss_pos)] = SSD_POS_BASE - torch.tensor(miss_pos, device=DEVICE)
    miss_count = torch.tensor([len(miss_pos)], dtype=torch.int32, device=DEVICE)
    io_reqs = torch.zeros((2 * TOP_K, 3), dtype=torch.int64, device=DEVICE)
    io_count = torch.full((1,), 99, dtype=torch.int32, device=DEVICE)

    _resolve(
        frames,
        miss_src=miss_src,
        miss_count=miss_count,
        top_k_blocks=top_k_blocks,
        io_reqs=io_reqs,
        io_count=io_count,
    )
    torch.cuda.synchronize()

    assert frames.error.item() == 0
    assert io_count.item() == 4  # blocks 5 and 11, K and V each
    assert frames.free_count.item() == 1
    f5, f11 = frames.frame_of[2, 5].item(), frames.frame_of[2, 11].item()
    assert {f5, f11} == {6, 7} and frames.frame_of[2, 0].item() == -1
    assert frames.frame_owner[f5].item() == 2 * max_blocks + 5
    frame_of_block = {5: f5, 3: 9, 11: f11}
    expected = [frame_of_block[p // BLOCK] * BLOCK + p % BLOCK for p in miss_pos]
    assert miss_src[0, : len(miss_pos)].tolist() == expected
    assert miss_src[0, len(miss_pos)].item() == 123  # past miss_count: untouched
    for f in (f5, 9, f11):
        assert frames.last_use[f].item() == 7


def test_resolve_out_of_frames_flags_error_and_keeps_free_stack() -> None:
    """Running out of frames must not hand out stale frames or leak the stack."""
    frames = _Frames(max_reqs=4, max_blocks=16, num_frames=10, free=[4])
    top_k_blocks = torch.tensor([[1, 2, 3, 4]], dtype=torch.int32, device=DEVICE)
    miss_pos = [1 * BLOCK, 2 * BLOCK]
    miss_src = torch.zeros((1, TOP_K * BLOCK), dtype=torch.int64, device=DEVICE)
    miss_src[0, :2] = SSD_POS_BASE - torch.tensor(miss_pos, device=DEVICE)
    miss_count = torch.tensor([2], dtype=torch.int32, device=DEVICE)
    io_reqs = torch.zeros((2 * TOP_K, 3), dtype=torch.int64, device=DEVICE)
    io_count = torch.zeros((1,), dtype=torch.int32, device=DEVICE)

    _resolve(
        frames,
        miss_src=miss_src,
        miss_count=miss_count,
        top_k_blocks=top_k_blocks,
        io_reqs=io_reqs,
        io_count=io_count,
    )
    torch.cuda.synchronize()

    assert frames.error.item() == ERROR_OUT_OF_FRAMES
    assert frames.free_count.item() == 1
    assert miss_count.item() == 0
    assert io_count.item() == 0
    assert (frames.frame_of == -1).all()


def _pinned(nbytes: int) -> torch.Tensor:
    buf = torch.empty(nbytes + 4096, dtype=torch.uint8, pin_memory=True)
    offset = (-buf.data_ptr()) % 4096
    return buf[offset : offset + nbytes]


def _io_rows(*, file_offs, host_addrs, op, file_idx, nbytes) -> torch.Tensor:
    rows = [
        [off, addr, nbytes | (op << 32) | (f << 48)]
        for off, addr, f in zip(file_offs, host_addrs, file_idx)
    ]
    return torch.tensor(rows, dtype=torch.int64, device=DEVICE)


def test_ssd_io_round_trip_and_refuses_foreign_memory(tmp_path):
    """Blocks written through one engine read back intact through another, with
    the request layout the tier emits; a batch larger than the engine's ring is
    served in full; a reader refuses host memory it was not given, sticks the
    error, and serves no row past the device-side count."""
    nbytes, n = 4096, 6
    paths = [str(tmp_path / f"kv{i}.bin") for i in range(2)]
    for path in paths:
        try:
            fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_DIRECT)
        except OSError:
            pytest.skip("the temp filesystem does not support O_DIRECT")
        os.ftruncate(fd, n * nbytes)
        os.close(fd)
    src, dst = _pinned(n * nbytes), _pinned(n * nbytes)
    src.copy_(torch.randint(0, 256, src.shape, dtype=torch.uint8))
    dst.zero_()
    writer = open_ssd_io_engine(
        paths=paths, writable=True, num_threads=4, regions=[src]
    )
    reader = open_ssd_io_engine(
        paths=paths, writable=False, num_threads=4, regions=[dst]
    )
    # Row i: file i % 2, extents in reverse order, so offsets and file index both count.
    layout = dict(
        file_offs=[(n // 2 - 1 - i // 2) * nbytes for i in range(n)],
        file_idx=[i % 2 for i in range(n)],
        nbytes=nbytes,
    )
    count = torch.tensor([n], dtype=torch.int32, device=DEVICE)
    writer.run(
        _io_rows(
            host_addrs=[src.data_ptr() + i * nbytes for i in range(n)],
            op=IO_OP_WRITE,
            **layout,
        ),
        count,
    )
    reader.run(
        _io_rows(
            host_addrs=[dst.data_ptr() + i * nbytes for i in range(n)],
            op=IO_OP_READ,
            **layout,
        ),
        count,
    )
    torch.cuda.synchronize()
    assert writer.error() == 0 and reader.error() == 0
    assert torch.equal(dst, src)

    # Beyond the 16384-entry ring: only the last row reads into block 1.
    big = 16385
    dst.zero_()
    reader.run(
        _io_rows(
            file_offs=[0] * big,
            host_addrs=[dst.data_ptr()] * (big - 1) + [dst.data_ptr() + nbytes],
            op=IO_OP_READ,
            file_idx=[0] * big,
            nbytes=nbytes,
        ),
        torch.tensor([big], dtype=torch.int32, device=DEVICE),
    )
    torch.cuda.synchronize()
    assert reader.error() == 0
    assert torch.equal(dst[nbytes : 2 * nbytes], src[4 * nbytes : 5 * nbytes])

    expected_src = src.clone()
    dst.zero_()
    rows = _io_rows(
        file_offs=[0, 0],
        host_addrs=[src.data_ptr(), dst.data_ptr()],
        op=IO_OP_READ,
        file_idx=[0, 0],
        nbytes=nbytes,
    )
    reader.run(rows, torch.tensor([1], dtype=torch.int32, device=DEVICE))
    torch.cuda.synchronize()
    assert "outside the registered" in SSD_IO_ERRORS[reader.error()]
    assert torch.equal(src, expected_src)
    assert not dst.any()
