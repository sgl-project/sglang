import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers.parallel_conv import (
    SpatialParallelConv2d,
    SpatialParallelConv3d,
    _ensure_recv_buf,
    _halo_p2p_memory_format,
    fill_halo_rows_,
    halo_exchange,
)


def _with_layout(x: torch.Tensor, layout: str) -> torch.Tensor:
    if layout == "channels_last":
        memory_format = torch.channels_last_3d if x.ndim == 5 else torch.channels_last
        return x.contiguous(memory_format=memory_format)
    if layout == "permuted":
        return x.transpose(1, -1).contiguous().transpose(1, -1)
    return x.contiguous()


def _check_p2p_buffers(ops):
    requests = _REAL_BATCH_ISEND_IRECV(ops)
    assert all(op.tensor.is_contiguous() for op in ops)
    return requests


_REAL_BATCH_ISEND_IRECV = dist.batch_isend_irecv


def _check_cpu_halos(rank: int, rendezvous: str, world_size: int) -> None:
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=120),
    )
    torch.set_num_threads(1)
    try:
        group = SimpleNamespace(
            rank_in_group=rank,
            world_size=world_size,
            ranks=list(range(world_size)),
            device_group=dist.group.WORLD,
            cpu_group=dist.group.WORLD,
        )
        heights = [3 + i % 2 for i in range(world_size)]
        start = sum(heights[:rank])
        end = start + heights[rank]
        with patch.object(dist, "batch_isend_irecv", side_effect=_check_p2p_buffers):
            for ndim in (4, 5):
                shape = (2, 3, sum(heights), 5)
                if ndim == 5:
                    shape = (2, 3, 2, sum(heights), 5)
                for dtype in (torch.float32, torch.bfloat16):
                    full = (
                        torch.arange(
                            torch.tensor(shape).prod().item(), dtype=torch.float32
                        )
                        .reshape(shape)
                        .remainder(23)
                        .to(dtype)
                    )
                    for layout in ("contiguous", "channels_last", "permuted"):
                        x = _with_layout(full[..., start:end, :], layout)
                        for halo in (1, 2):
                            for mode in ("zeros", "replicate", "reflect"):
                                padding = (0, 0, halo, halo)
                                if ndim == 5:
                                    padding += (0, 0)
                                expected = (
                                    F.pad(full, padding)
                                    if mode == "zeros"
                                    else F.pad(full, padding, mode=mode)
                                )[..., start : end + 2 * halo, :]
                                # Supply stale channels-last caches as well as
                                # exercising reuse of the returned CPU buffers.
                                cache_shape = list(shape)
                                cache_shape[-2] = halo
                                top = _with_layout(
                                    torch.empty(cache_shape, dtype=dtype),
                                    "channels_last",
                                )
                                bottom = torch.empty_like(top)
                                for iteration in range(2):
                                    old_top, old_bottom = top, bottom
                                    actual, top, bottom = halo_exchange(
                                        x,
                                        halo,
                                        top,
                                        bottom,
                                        height_pad_mode=mode,
                                        parallel_group=group,
                                    )
                                    torch.testing.assert_close(
                                        actual, expected, rtol=0, atol=0
                                    )
                                    assert top.is_contiguous()
                                    assert bottom.is_contiguous()
                                    if iteration:
                                        assert top is old_top
                                        assert bottom is old_bottom
                            padded_shape = list(x.shape)
                            padded_shape[-2] += 2 * halo
                            padded = _with_layout(
                                torch.zeros(padded_shape, dtype=dtype), layout
                            )
                            padded[..., halo:-halo, :].copy_(x)
                            top = _with_layout(
                                torch.empty(cache_shape, dtype=dtype),
                                "channels_last",
                            )
                            bottom = torch.empty_like(top)
                            expected = F.pad(full, padding)[
                                ..., start : end + 2 * halo, :
                            ]
                            for iteration in range(2):
                                old_top, old_bottom = top, bottom
                                top, bottom = fill_halo_rows_(
                                    padded, halo, top, bottom, parallel_group=group
                                )
                                torch.testing.assert_close(
                                    padded, expected, rtol=0, atol=0
                                )
                                if iteration:
                                    assert top is old_top
                                    assert bottom is old_bottom

                for layout in ("contiguous", "channels_last", "permuted"):
                    torch.manual_seed(42)
                    full = torch.randn(shape)
                    x = _with_layout(full[..., start:end, :], layout)
                    conv_type = (
                        SpatialParallelConv3d if ndim == 5 else SpatialParallelConv2d
                    )
                    conv = conv_type(3, 4, 3, padding=1, parallel_group=group)
                    conv_op = F.conv3d if ndim == 5 else F.conv2d
                    expected = conv_op(full, conv.weight, conv.bias, padding=1)[
                        ..., start:end, :
                    ]
                    torch.testing.assert_close(conv(x), expected, rtol=1e-5, atol=1e-5)
    finally:
        dist.destroy_process_group()


class TestCPUHaloExchange(unittest.TestCase):
    def test_receive_cache_compatibility(self):
        for shape in ((2, 3, 1, 5), (2, 3, 2, 1, 5)):
            reference = _with_layout(torch.empty(shape), "channels_last")
            stale = torch.empty_like(reference)
            received = _ensure_recv_buf(stale, reference)
            self.assertTrue(received.is_contiguous())
            self.assertIsNot(received, stale)
            self.assertIs(_ensure_recv_buf(received, reference), received)
            changed_dtype = reference.to(torch.bfloat16)
            received = _ensure_recv_buf(received, changed_dtype)
            self.assertEqual(received.dtype, changed_dtype.dtype)
            changed_shape = changed_dtype[..., :3]
            received = _ensure_recv_buf(received, changed_shape)
            self.assertEqual(received.shape, changed_shape.shape)
            self.assertTrue(received.is_contiguous())

    def test_non_cpu_layout_selection_is_unchanged(self):
        for shape, memory_format in (
            ((2, 3, 2, 5), torch.channels_last),
            ((2, 3, 2, 2, 5), torch.channels_last_3d),
        ):
            reference = torch.empty(shape, device="meta", memory_format=memory_format)
            self.assertEqual(_halo_p2p_memory_format(reference), memory_format)
            received = _ensure_recv_buf(None, reference)
            self.assertTrue(received.is_contiguous(memory_format=memory_format))
            self.assertIs(_ensure_recv_buf(received, reference), received)
            reference = reference.contiguous()
            self.assertEqual(
                _halo_p2p_memory_format(reference), torch.contiguous_format
            )

    def test_gloo_halos_and_convolutions(self):
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = Path(directory, "rendezvous").as_uri()
            mp.spawn(_check_cpu_halos, args=(rendezvous, 4), nprocs=4)

    def test_single_rank_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = Path(directory, "rendezvous").as_uri()
            mp.spawn(_check_cpu_halos, args=(rendezvous, 1), nprocs=1)


if __name__ == "__main__":
    unittest.main()
