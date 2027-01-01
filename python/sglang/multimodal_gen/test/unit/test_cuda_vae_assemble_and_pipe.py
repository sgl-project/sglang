# SPDX-License-Identifier: Apache-2.0
"""Pure-CPU tests for H3 VAE shared-storage tile view detection, assembly gate
fallback/stack-avoidance, bounded Triton table caches, and CudaVideoEncoder
1 MiB ffmpeg stdin pipe."""

from __future__ import annotations

import errno
import fcntl
import importlib
import sys
import types
from unittest import mock

import pytest
import torch

from sglang.kernels.ops.diffusion.layout import (
    h3_vae_tile_assemble_triton as triton_mod,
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


def test_shared_tiles_view_zero_copy_single_gpu_and_multi_gpu_gather():
    # 1) Single-GPU batched decode: consecutive slices of one contiguous buffer
    batched = torch.randn(12, 1, 3, 2, 8, 8)
    tiles_1g = [batched[idx] for idx in range(12)]
    shared_1g = klvae._shared_tiles_view(tiles_1g)
    assert shared_1g is not None
    backing_1g, order_1g = shared_1g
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
    shared_mg = klvae._shared_tiles_view(ordered)
    assert shared_mg is not None
    backing_mg, order_mg = shared_mg
    assert order_mg is not None
    assert backing_mg.data_ptr() == gathered.data_ptr()
    assert backing_mg.is_contiguous()
    for logical, slot in enumerate(order_mg):
        assert torch.equal(backing_mg[slot], ordered[logical])

    # 3) Multi-GPU with light_rank padding (8 ranks, 28 tiles -> [8, 4, ...] with padding slots)
    owners_8 = klvae.tile_owners(28, 8, light_rank=0)
    gathered_8 = torch.randn(8, 4, 1, 3, 2, 8, 8)
    ordered_8 = _tiles_by_owner(gathered_8, owners_8)
    shared_8 = klvae._shared_tiles_view(ordered_8)
    assert shared_8 is not None
    backing_8, order_8 = shared_8
    assert order_8 is not None and len(order_8) == 28
    assert backing_8.data_ptr() == gathered_8.data_ptr()
    for logical, slot in enumerate(order_8):
        assert torch.equal(backing_8[slot], ordered_8[logical])

    # 4) Padded gather where light_rank keeps zero tiles (nonzero first live storage offset)
    owners_keep0 = klvae.tile_owners(24, 8, light_rank=0, keep=0)
    assert owners_keep0.count(0) == 0
    gathered_keep0 = torch.randn(8, 4, 1, 3, 2, 8, 8)
    ordered_keep0 = _tiles_by_owner(gathered_keep0, owners_keep0)
    shared_keep0 = klvae._shared_tiles_view(ordered_keep0)
    assert shared_keep0 is not None
    backing_keep0, order_keep0 = shared_keep0
    assert order_keep0 is not None and len(order_keep0) == 24
    assert backing_keep0.data_ptr() == gathered_keep0[1, 0].data_ptr()
    assert backing_keep0.shape[0] == 27
    assert backing_keep0.is_contiguous()
    for logical, slot in enumerate(order_keep0):
        assert torch.equal(backing_keep0[slot], ordered_keep0[logical])

    # 5) Distinct allocations, non-contiguous tiles, or unaligned offsets return None (no stack)
    separate = [torch.randn(1, 3, 2, 8, 8) for _ in range(6)]
    assert klvae._shared_tiles_view(separate) is None

    strided_buf = torch.randn(4, 1, 3, 2, 8, 16)
    strided_tiles = [strided_buf[idx, ..., ::2] for idx in range(4)]
    assert klvae._shared_tiles_view(strided_tiles) is None

    flat_buf = torch.randn(2 * (1 * 3 * 2 * 8 * 8) + 7)
    tile_numel = 1 * 3 * 2 * 8 * 8
    t0 = flat_buf[:tile_numel].view(1, 3, 2, 8, 8)
    t1 = flat_buf[tile_numel + 3 : 2 * tile_numel + 3].view(1, 3, 2, 8, 8)
    assert klvae._shared_tiles_view([t0, t1]) is None


def test_assemble_tiles_distinct_cuda_tiles_and_disabled_gate_never_stack(monkeypatch):
    vae = _tiny_vae()
    separate = [[torch.randn(1, 3, 2, 12, 12) for _ in range(2)] for _ in range(2)]
    expected_sep = vae._assemble_tiles_eager(separate, [4], [4])

    # 1) CUDA with distinct allocations (e.g. --performance-mode memory) stays eager without stacking.
    gate_cuda = BitExactFusionGate("test cuda distinct", per_signature=True)
    monkeypatch.setattr(klvae, "_TILE_ASSEMBLE_FUSION", gate_cuda)
    monkeypatch.setattr(klvae.current_platform, "is_rocm", lambda: False)
    with (
        torch.no_grad(),
        mock.patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
        mock.patch.object(torch, "stack", wraps=torch.stack) as stack_spy,
        mock.patch.object(klvae, "h3_vae_assemble_tiles") as kernel_mock,
    ):
        out_cuda = vae._assemble_tiles(separate, [4], [4])

    assert torch.equal(out_cuda, expected_sep)
    assert stack_spy.call_count == 0
    assert kernel_mock.call_count == 0
    assert not gate_cuda.disabled

    # 2) Disabled gate skips storage inspection entirely and never stacks (on both CUDA and ROCm).
    gathered = torch.randn(2, 2, 1, 3, 2, 12, 12)
    ordered = _tiles_by_owner(gathered, klvae.tile_owners(4, 2))
    shared_rows = [[ordered[0], ordered[1]], [ordered[2], ordered[3]]]
    expected_shared = vae._assemble_tiles_eager(shared_rows, [4], [4])

    gate_disabled = BitExactFusionGate("test disabled", per_signature=True)
    gate_disabled.disable()
    monkeypatch.setattr(klvae, "_TILE_ASSEMBLE_FUSION", gate_disabled)
    for is_rocm in (False, True):
        monkeypatch.setattr(klvae.current_platform, "is_rocm", lambda v=is_rocm: v)
        with (
            torch.no_grad(),
            mock.patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
            mock.patch.object(
                klvae, "_shared_tiles_view", wraps=klvae._shared_tiles_view
            ) as view_spy,
            mock.patch.object(torch, "stack", wraps=torch.stack) as stack_spy,
            mock.patch.object(klvae, "h3_vae_assemble_tiles") as kernel_mock,
        ):
            assert torch.equal(vae._assemble_tiles(separate, [4], [4]), expected_sep)
            assert torch.equal(
                vae._assemble_tiles(shared_rows, [4], [4]), expected_shared
            )
        assert view_spy.call_count == 0
        assert stack_spy.call_count == 0
        assert kernel_mock.call_count == 0


def test_assemble_tiles_rocm_defers_stack_until_gate_accepts_and_catches_errors(
    monkeypatch,
):
    vae = _tiny_vae()
    separate = [[torch.randn(1, 3, 2, 12, 12) for _ in range(2)] for _ in range(2)]
    expected = vae._assemble_tiles_eager(separate, [4], [4])
    monkeypatch.setattr(klvae.current_platform, "is_rocm", lambda: True)

    # 1) When the gate declines (e.g. during compile tracing / capture), ROCm must not stack.
    gate_declined = BitExactFusionGate("test rocm declined", per_signature=True)
    monkeypatch.setattr(klvae, "_TILE_ASSEMBLE_FUSION", gate_declined)
    monkeypatch.setattr(klvae, "_output_kernel_candidate", lambda val, g, sig: False)
    with (
        torch.no_grad(),
        mock.patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
        mock.patch.object(torch, "stack", wraps=torch.stack) as stack_spy,
        mock.patch.object(klvae, "h3_vae_assemble_tiles") as kernel_mock,
    ):
        out = vae._assemble_tiles(separate, [4], [4])
    assert torch.equal(out, expected)
    assert stack_spy.call_count == 0
    assert kernel_mock.call_count == 0

    # 2) When the gate accepts on ROCm, stacking happens inside gate.run and is verified.
    gate_ok = BitExactFusionGate("test rocm accepted", per_signature=True)
    monkeypatch.setattr(klvae, "_TILE_ASSEMBLE_FUSION", gate_ok)
    monkeypatch.setattr(
        klvae,
        "_output_kernel_candidate",
        lambda val, g, sig: g.can_attempt(sig) and not torch.is_grad_enabled(),
    )
    seen: list[tuple[tuple[int, ...], tuple[int, ...] | None]] = []

    def fake_kernel(tiles, i_max, j_max, y_ov, x_ov, *, tile_order=None):
        seen.append((tuple(tiles.shape), tile_order))
        return expected

    monkeypatch.setattr(klvae, "h3_vae_assemble_tiles", fake_kernel)
    with (
        torch.no_grad(),
        mock.patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
        mock.patch.object(torch, "stack", wraps=torch.stack) as stack_spy,
    ):
        out = vae._assemble_tiles(separate, [4], [4])
    assert torch.equal(out, expected)
    assert stack_spy.call_count == 1
    assert seen == [((4, 1, 3, 2, 12, 12), None)]
    assert gate_ok.is_verified(((1, 3, 2, 12, 12), 2, 2, (4,), (4,), False))

    # 3) A transient ROCm torch.stack OOM falls back to eager for THAT call
    # without disabling the fusion gate for subsequent windows / requests.
    small = [[torch.randn(1, 3, 1, 12, 12) for _ in range(2)] for _ in range(2)]
    expected_small = vae._assemble_tiles_eager(small, [4], [4])
    small_sig = ((1, 3, 1, 12, 12), 2, 2, (4,), (4,), False)
    large_sig = ((1, 3, 2, 12, 12), 2, 2, (4,), (4,), False)

    def fake_kernel_by_shape(tiles, i_max, j_max, y_ov, x_ov, *, tile_order=None):
        seen.append((tuple(tiles.shape), tile_order))
        return expected_small if tiles.shape[3] == 1 else expected

    monkeypatch.setattr(klvae, "h3_vae_assemble_tiles", fake_kernel_by_shape)
    gate_oom = BitExactFusionGate("test rocm oom", per_signature=True)
    monkeypatch.setattr(klvae, "_TILE_ASSEMBLE_FUSION", gate_oom)
    seen.clear()
    with (
        torch.no_grad(),
        mock.patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
    ):
        # Verify the smaller layout first.
        assert torch.equal(vae._assemble_tiles(small, [4], [4]), expected_small)
        assert gate_oom.is_verified(small_sig) and not gate_oom.disabled

        # Transient OOM while stacking the larger window stays local to that call.
        for oom_exc in (
            torch.OutOfMemoryError("HIP out of memory"),
            RuntimeError("HIP out of memory"),
            MemoryError("host OOM"),
        ):
            with mock.patch.object(torch, "stack", side_effect=oom_exc):
                out_oom = vae._assemble_tiles(separate, [4], [4])
            assert torch.equal(out_oom, expected)
            assert not gate_oom.disabled
            assert not gate_oom.is_verified(large_sig)

        # Later calls (both the previously verified small layout and the large
        # layout once memory is available) still use the fused kernel.
        assert torch.equal(vae._assemble_tiles(small, [4], [4]), expected_small)
        assert torch.equal(vae._assemble_tiles(separate, [4], [4]), expected)
    assert not gate_oom.disabled
    assert gate_oom.is_verified(small_sig) and gate_oom.is_verified(large_sig)
    assert seen == [
        ((4, 1, 3, 1, 12, 12), None),
        ((4, 1, 3, 1, 12, 12), None),
        ((4, 1, 3, 2, 12, 12), None),
    ]

    # 4) A non-OOM kernel launch failure still disables the gate and falls back.
    gate_err = BitExactFusionGate("test rocm kernel error", per_signature=True)
    monkeypatch.setattr(klvae, "_TILE_ASSEMBLE_FUSION", gate_err)
    monkeypatch.setattr(
        klvae,
        "h3_vae_assemble_tiles",
        mock.Mock(side_effect=RuntimeError("triton launch failure")),
    )
    with (
        torch.no_grad(),
        mock.patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
    ):
        assert torch.equal(vae._assemble_tiles(separate, [4], [4]), expected)
    assert gate_err.disabled


@pytest.mark.parametrize("bit_exact", [True, False])
def test_assemble_tiles_gate_verifies_on_cuda_and_falls_back_on_mismatch(
    monkeypatch, bit_exact
):
    vae = _tiny_vae()
    gate = BitExactFusionGate(f"test tile assemble {bit_exact}", per_signature=True)
    monkeypatch.setattr(klvae, "_TILE_ASSEMBLE_FUSION", gate)
    monkeypatch.setattr(klvae.current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(
        klvae,
        "_output_kernel_candidate",
        lambda val, g, sig: g.can_attempt(sig) and not torch.is_grad_enabled(),
    )
    gathered = torch.randn(2, 2, 1, 3, 2, 12, 12)
    owners = klvae.tile_owners(4, 2)
    ordered = _tiles_by_owner(gathered, owners)
    rows = [[ordered[0], ordered[1]], [ordered[2], ordered[3]]]
    expected = vae._assemble_tiles_eager(rows, [4], [4])

    calls: list[tuple[bool, tuple[int, ...] | None]] = []

    def fake_kernel(tiles, i_max, j_max, y_ov, x_ov, *, tile_order=None):
        calls.append((tiles.is_contiguous(), tile_order))
        return expected if bit_exact else expected + 1.0

    monkeypatch.setattr(klvae, "h3_vae_assemble_tiles", fake_kernel)

    with (
        torch.no_grad(),
        mock.patch.object(torch.Tensor, "is_cuda", property(lambda self: True)),
        mock.patch.object(torch, "stack", wraps=torch.stack) as stack_spy,
        mock.patch.object(
            klvae, "_shared_tiles_view", wraps=klvae._shared_tiles_view
        ) as view_spy,
    ):
        # First sight runs both kernel and eager reference to verify bitwise equality.
        out1 = vae._assemble_tiles(rows, [4], [4])
        # Second call skips eager when bit_exact=True, or bypasses storage inspection when disabled.
        out2 = vae._assemble_tiles(rows, [4], [4])

    assert torch.equal(out1, expected)
    assert torch.equal(out2, expected)
    assert stack_spy.call_count == 0
    if bit_exact:
        assert len(calls) == 2
        assert view_spy.call_count == 2
        assert all(is_contig and order is not None for is_contig, order in calls)
        assert not gate.disabled
    else:
        assert len(calls) == 1
        assert view_spy.call_count == 1
        assert gate.disabled


def test_triton_tile_assemble_caches_are_bounded_and_reuse_axes():
    cpu = torch.device("cpu")
    triton_mod._axis_tables.cache_clear()
    triton_mod._tile_map_tensor.cache_clear()
    try:
        # Changing width only reuses the cached height table.
        y1 = triton_mod._axis_tables(64, (16, 16), cpu)
        x1 = triton_mod._axis_tables(64, (12, 16, 12), cpu)
        y2 = triton_mod._axis_tables(64, (16, 16), cpu)
        x2 = triton_mod._axis_tables(64, (20, 20, 20), cpu)
        assert y1[0] is y2[0] and y1[1] is y2[1]
        assert x1[0] is not x2[0]
        assert triton_mod._axis_tables.cache_info().hits == 1

        # Axis table cache stays bounded under varying request sizes.
        max_axes = triton_mod._AXIS_TABLE_CACHE_MAXSIZE
        for overlap in range(1, max_axes + 25):
            triton_mod._axis_tables(256, (overlap,), cpu)
        assert triton_mod._axis_tables.cache_info().currsize == max_axes

        # Slot-map cache stays bounded under varying tile orders.
        max_maps = triton_mod._TILE_MAP_CACHE_MAXSIZE
        for i in range(max_maps + 25):
            triton_mod._tile_map_tensor((i, i + 1, i + 2), cpu)
        assert triton_mod._tile_map_tensor.cache_info().currsize == max_maps
    finally:
        triton_mod._axis_tables.cache_clear()
        triton_mod._tile_map_tensor.cache_clear()


def test_cuda_video_encoder_enlarges_ffmpeg_stdin_pipe_to_1mib(monkeypatch):
    stubs: dict[str, types.ModuleType] = {}
    for mod_name in ("imageio", "imageio_ffmpeg", "blake3"):
        if mod_name not in sys.modules:
            try:
                importlib.import_module(mod_name)
            except ImportError:
                stubs[mod_name] = types.ModuleType(mod_name)
    with mock.patch.dict(sys.modules, stubs):
        video_encoder = importlib.import_module(
            "sglang.multimodal_gen.runtime.postprocess.video.encoder"
        )
        assert video_encoder._FFMPEG_STDIN_PIPE_BYTES == 1 << 20

        recorded_fcntl: list[tuple[int, int, int]] = []
        fake_stdin = types.SimpleNamespace(fileno=lambda: 42)
        fake_proc = types.SimpleNamespace(stdin=fake_stdin)

        enc = video_encoder.CudaVideoEncoder.__new__(video_encoder.CudaVideoEncoder)
        enc._command = ["ffmpeg"]
        enc._stderr = None

        with (
            mock.patch.object(
                video_encoder.subprocess, "Popen", return_value=fake_proc
            ),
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
            mock.patch.object(
                video_encoder.subprocess, "Popen", return_value=fake_proc
            ),
            mock.patch.object(fcntl, "F_SETPIPE_SZ", 1031, create=True),
            mock.patch.object(
                fcntl, "fcntl", side_effect=OSError(errno.EPERM, "pipe-max-size")
            ),
        ):
            enc._start_ffmpeg()
