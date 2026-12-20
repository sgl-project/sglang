# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU tests for CUDA H3 VAE zero-copy tile assembly, BitExactFusionGate
fallback, tile_order kernel math, and CudaVideoEncoder 1 MiB ffmpeg stdin pipe."""

from __future__ import annotations

import errno
import fcntl
import importlib
import sys
import types
from unittest import mock

import pytest
import torch

from sglang.kernels.ops.diffusion.layout.h3_vae_tile_assemble_triton import (
    _axis_tables,
)
from sglang.kernels.ops.diffusion.sites.bitexact_gate import BitExactFusionGate
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae import klvae
from sglang.test.kernels.minimax_h3_vae import _h3_tiny_vae as _tiny_vae


def _tiles_by_owner(gathered: torch.Tensor, owners: list[int]) -> list[torch.Tensor]:
    cursors = [0] * gathered.shape[0]
    ordered = []
    for owner in owners:
        ordered.append(gathered[owner, cursors[owner]])
        cursors[owner] += 1
    return ordered


def _cpu_tile_assemble_reference(
    tiles: torch.Tensor,
    i_max: int,
    j_max: int,
    y_overlap: tuple[int, ...],
    x_overlap: tuple[int, ...],
    *,
    tile_order: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Exact CPU Python mirror of _tile_assemble_kernel (separate FP32 mul/add)."""
    tile_h, tile_w = tiles.shape[-2:]
    y_index, y_weight = _axis_tables(tile_h, y_overlap, tiles.device)
    x_index, x_weight = _axis_tables(tile_w, x_overlap, tiles.device)
    out_h, out_w = y_index.shape[0], x_index.shape[0]
    lead = tiles.shape[1:-2]
    planes = 1
    for d in lead:
        planes *= d
    flat_tiles = tiles.reshape(tiles.shape[0], planes, tile_h, tile_w)
    out = tiles.new_empty(planes, out_h, out_w)
    slot_of = (
        (lambda idx: tile_order[idx]) if tile_order is not None else (lambda idx: idx)
    )
    for y in range(out_h):
        ti, ty, up_y = (int(y_index[y, k]) for k in range(3))
        ya, yb = float(y_weight[y, 0]), float(y_weight[y, 1])
        for x in range(out_w):
            tj, tx, left_x = (int(x_index[x, k]) for k in range(3))
            xa, xb = float(x_weight[x, 0]), float(x_weight[x, 1])
            logical = ti * j_max + tj
            val = flat_tiles[slot_of(logical), :, ty, tx].clone()
            if up_y >= 0:
                up = flat_tiles[slot_of(logical - j_max), :, up_y, tx]
                val = up * ya + val * yb
            if left_x >= 0:
                left = flat_tiles[slot_of(logical - 1), :, ty, left_x]
                val = left * xa + val * xb
            out[:, y, x] = val
    return out.reshape(*lead, out_h, out_w)


def test_tiles_for_assembly_zero_copy_single_gpu_and_multi_gpu_gather():
    # 1) Single-GPU batched decode: consecutive slices of one contiguous buffer
    batched = torch.randn(12, 1, 3, 2, 8, 8)
    rows_1g = [[batched[i * 4 + j] for j in range(4)] for i in range(3)]
    backing_1g, order_1g = klvae._tiles_for_assembly(rows_1g)
    assert order_1g is None
    assert backing_1g.data_ptr() == batched.data_ptr()
    assert backing_1g.shape == batched.shape
    assert backing_1g.is_contiguous()

    # 2) Multi-GPU all_gather: owner-interleaved slices of a single [world, max_tasks, ...] buffer
    world = 4
    num_tiles = 12
    owners = klvae.tile_owners(num_tiles, world)  # round-robin 0,1,2,3,0,1,2,3,...
    gathered = torch.randn(world, 3, 1, 3, 2, 8, 8)
    ordered = _tiles_by_owner(gathered, owners)
    rows_mg = [[ordered[i * 4 + j] for j in range(4)] for i in range(3)]
    backing_mg, order_mg = klvae._tiles_for_assembly(rows_mg)
    assert order_mg is not None
    assert backing_mg.data_ptr() == gathered.data_ptr()
    assert backing_mg.is_contiguous()
    for logical, slot in enumerate(order_mg):
        assert torch.equal(backing_mg[slot], ordered[logical])

    # 3) Multi-GPU with light_rank padding (8 ranks, 28 tiles -> [8, 4, ...] with padding slots)
    owners_8 = klvae.tile_owners(28, 8, light_rank=0)
    gathered_8 = torch.randn(8, 4, 1, 3, 2, 8, 8)
    ordered_8 = _tiles_by_owner(gathered_8, owners_8)
    rows_8 = [[ordered_8[i * 7 + j] for j in range(7)] for i in range(4)]
    backing_8, order_8 = klvae._tiles_for_assembly(rows_8)
    assert order_8 is not None and len(order_8) == 28
    assert backing_8.data_ptr() == gathered_8.data_ptr()
    for logical, slot in enumerate(order_8):
        assert torch.equal(backing_8[slot], ordered_8[logical])

    # 4) Distinct allocations fall back cleanly to torch.stack
    separate = [[torch.randn(1, 3, 2, 8, 8) for _ in range(3)] for _ in range(2)]
    backing_sep, order_sep = klvae._tiles_for_assembly(separate)
    assert order_sep is None
    assert backing_sep.shape == (6, 1, 3, 2, 8, 8)
    assert torch.equal(backing_sep, torch.stack([t for r in separate for t in r]))


@pytest.mark.parametrize("layout", [(4, 7), (1, 3), (3, 1), (2, 2), (3, 4, 16)])
def test_tile_assemble_axis_tables_and_tile_order_match_eager_bitwise(layout):
    i_max, j_max, *wide = layout
    vae = _tiny_vae()
    torch.manual_seed(0)
    size = wide[0] if wide else 24
    if wide:
        y_overlap, x_overlap = [9, 9], [7, 9, 10]
    else:
        y_overlap = torch.randint(2, size // 2, (i_max - 1,)).tolist()
        x_overlap = torch.randint(2, size // 2, (j_max - 1,)).tolist()

    # Simulate 4-rank all_gather backing tensor with non-trivial tile_order
    world = 4
    num_tiles = i_max * j_max
    owners = klvae.tile_owners(num_tiles, world)
    max_tasks = max(owners.count(r) for r in range(world))
    gathered = torch.randn(world, max_tasks, 1, 3, 2, size, size) * 3
    ordered = _tiles_by_owner(gathered, owners)
    rows = [[ordered[i * j_max + j] for j in range(j_max)] for i in range(i_max)]

    reference = vae._assemble_tiles_eager(rows, y_overlap, x_overlap)
    backing, tile_order = klvae._tiles_for_assembly(rows)
    assembled = _cpu_tile_assemble_reference(
        backing,
        i_max,
        j_max,
        tuple(y_overlap),
        tuple(x_overlap),
        tile_order=tile_order,
    )
    assert torch.equal(assembled, reference)


@pytest.mark.parametrize("bit_exact", [True, False])
def test_assemble_tiles_gate_verifies_on_cuda_and_falls_back_on_mismatch(
    monkeypatch, bit_exact
):
    vae = _tiny_vae()
    gate = BitExactFusionGate(f"test tile assemble {bit_exact}", per_signature=True)
    monkeypatch.setattr(klvae, "_TILE_ASSEMBLE_FUSION", gate)
    monkeypatch.setattr(
        klvae,
        "_output_kernel_candidate",
        lambda val, g, sig: g.can_attempt(sig) and not torch.is_grad_enabled(),
    )
    calls: list[tuple[bool, tuple[int, ...] | None]] = []

    def fake_kernel(tiles, i_max, j_max, y_ov, x_ov, *, tile_order=None):
        calls.append((tiles.is_contiguous(), tile_order))
        out = _cpu_tile_assemble_reference(
            tiles, i_max, j_max, y_ov, x_ov, tile_order=tile_order
        )
        return out if bit_exact else out + 1.0

    monkeypatch.setattr(klvae, "h3_vae_assemble_tiles", fake_kernel)

    gathered = torch.randn(2, 2, 1, 3, 2, 12, 12)
    owners = klvae.tile_owners(4, 2)
    ordered = _tiles_by_owner(gathered, owners)
    rows = [[ordered[0], ordered[1]], [ordered[2], ordered[3]]]
    expected = vae._assemble_tiles_eager(rows, [4], [4])

    with (
        torch.no_grad(),
        mock.patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
    ):
        # First sight runs both kernel and eager reference to verify bitwise equality.
        out1 = vae._assemble_tiles(rows, [4], [4])
        # Second call skips eager when bit_exact=True, or stays eager when disabled.
        out2 = vae._assemble_tiles(rows, [4], [4])

    assert torch.equal(out1, expected)
    assert torch.equal(out2, expected)
    if bit_exact:
        assert len(calls) == 2
        assert all(is_contig and order is not None for is_contig, order in calls)
        assert not gate.disabled
    else:
        assert len(calls) == 1
        assert gate.disabled


def test_cuda_video_encoder_enlarges_ffmpeg_stdin_pipe_to_1mib(monkeypatch):
    stubs: dict[str, types.ModuleType] = {}
    for mod_name in ("imageio", "imageio_ffmpeg", "blake3"):
        if mod_name not in sys.modules:
            try:
                importlib.import_module(mod_name)
            except ImportError:
                stubs[mod_name] = types.ModuleType(mod_name)
    with mock.patch.dict(sys.modules, stubs):
        entry_utils = importlib.import_module(
            "sglang.multimodal_gen.runtime.entrypoints.utils"
        )
        assert entry_utils._FFMPEG_STDIN_PIPE_BYTES == 1 << 20

        recorded_fcntl: list[tuple[int, int, int]] = []
        fake_stdin = types.SimpleNamespace(fileno=lambda: 42)
        fake_proc = types.SimpleNamespace(stdin=fake_stdin)

        enc = entry_utils.CudaVideoEncoder.__new__(entry_utils.CudaVideoEncoder)
        enc._command = ["ffmpeg"]
        enc._stderr = None

        with (
            mock.patch.object(entry_utils.subprocess, "Popen", return_value=fake_proc),
            mock.patch.object(
                fcntl,
                "F_SETPIPE_SZ",
                1031,
                create=True,
            ),
            mock.patch.object(
                fcntl,
                "fcntl",
                side_effect=lambda fd, cmd, arg: recorded_fcntl.append((fd, cmd, arg)),
            ),
        ):
            enc._start_ffmpeg()

        assert recorded_fcntl == [(42, 1031, 1 << 20)]

        # OSError (e.g. lowered fs.pipe-max-size) must warn and degrade gracefully.
        with (
            mock.patch.object(entry_utils.subprocess, "Popen", return_value=fake_proc),
            mock.patch.object(fcntl, "F_SETPIPE_SZ", 1031, create=True),
            mock.patch.object(
                fcntl, "fcntl", side_effect=OSError(errno.EPERM, "pipe-max-size")
            ),
        ):
            enc._start_ffmpeg()
