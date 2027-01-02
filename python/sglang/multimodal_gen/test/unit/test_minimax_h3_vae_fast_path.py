# SPDX-License-Identifier: Apache-2.0
"""H3 batched decode wiring, batching order and bit-exact output gates (CPU)."""

import logging
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.kernels.ops.diffusion.sites.bitexact_gate import BitExactFusionGate
from sglang.multimodal_gen.configs.models.vaes.minimax_h3_video import (
    MiniMaxH3VideoVAEConfig,
)
from sglang.multimodal_gen.configs.pipeline_configs.minimax_h3 import (
    FastH3PipelineConfig,
    MiniMaxH3PipelineConfig,
)
from sglang.multimodal_gen.runtime.models.vaes import minimax_h3_vae_cuda_opt
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    use_vae_fast_path,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae import (
    AutoencoderKLLegacy,
    klvae,
    processor,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.batching import (
    decode_windows,
    forward_many,
    partitions,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae.klvae import (
    AutoencoderKL,
    CrossWindowTileDecodeSchedule,
    TileDecodeSchedule,
    TileGrid,
)
from sglang.test.kernels.minimax_h3_vae import _h3_install_gate as _install_gate
from sglang.test.kernels.minimax_h3_vae import _h3_tiny_vae as _tiny_vae


def test_adjacent_batches_preserve_complete_sample_order_and_capacity():
    values = [torch.full((2, 3, 4), float(i)) for i in range(5)]
    calls = []

    def forward(x):
        calls.append(x.clone())
        return x + 7

    outputs = forward_many(values, forward=forward, capacity=5)
    assert [x.shape[0] for x in calls] == [4, 4, 2]
    for original, actual in zip(values, outputs):
        torch.testing.assert_close(actual, original + 7)
    values.insert(2, torch.zeros(2, 3, 5))
    assert list(partitions(values, capacity=8)) == [(0, 2), (2, 3), (3, 6)]


@pytest.mark.parametrize("limit", [0, 1, 2])
@pytest.mark.parametrize("use_head_tail", [False, True])
def test_windows_keep_time_axis_and_boundary_shapes(limit, use_head_tail):
    z = torch.arange(2 * 3 * 13).reshape(2, 3, 13, 1, 1)
    head = torch.full((2, 3, 1, 1, 1), -1) if use_head_tail else None
    tail = torch.full((2, 3, 1, 1, 1), -2) if use_head_tail else None
    calls = []

    def decode(x):
        calls.append(x.clone())
        return x.repeat_interleave(2, dim=2)

    vae = SimpleNamespace(tokens_chunk_size=3, token_overlap=1, _adaptive_decode=decode)
    outputs = dict(
        decode_windows(vae, z, head=head, tail=tail, count=4, window_limit=limit)
    )
    for index in range(4):
        expected = z[:, :, index * 3 : index * 3 + 4]
        if index == 0 and head is not None:
            expected = torch.cat([head, expected], dim=2)
        if index == 3 and tail is not None:
            expected = torch.cat([expected, tail], dim=2)
        torch.testing.assert_close(outputs[index], expected.repeat_interleave(2, dim=2))
    assert all(x.shape[0] % 2 == 0 for x in calls)
    if limit:
        assert max(x.shape[0] for x in calls) <= 2 * limit
    if use_head_tail:
        assert calls[0].shape[2] == 5 and calls[-1].shape[2] == 5


def test_config_caps_reach_the_vae_only_while_the_gate_is_on():
    config = MiniMaxH3VideoVAEConfig()
    assert (config.decoder_tile_batch, config.window_batch) == (64, 1)
    config.post_init()
    for name, value in (("decoder_tile_batch", -1), ("window_batch", True)):
        broken = MiniMaxH3VideoVAEConfig(**{name: value})
        with pytest.raises(ValueError, match=name):
            broken.post_init()
    # FastVideo's FastH3 recipe decodes all of a rank's tiles in one call.
    assert FastH3PipelineConfig().vae_config.decoder_tile_batch == 0
    assert MiniMaxH3PipelineConfig().vae_config.decoder_tile_batch == 64

    vae = _tiny_vae(decoder_tile_batch=5, window_batch=0)
    assert (vae.decoder_tile_batch, vae.window_batch) == (5, 0)
    assert vae._sgl_gate is None and vae._batch_caps() == (1, 1)
    gate = _install_gate(vae)
    assert vae._batch_caps() == (1, 1)
    with use_vae_fast_path(vae, True):
        assert gate.enabled and vae._batch_caps() == (5, 0)
    assert vae._batch_caps() == (1, 1)


def test_installer_shares_one_gate_between_attention_and_batched_decode(monkeypatch):
    monkeypatch.delenv("MINIMAX_H3_VAE_DECODER_VIT_FP32_NORM", raising=False)
    vae = _tiny_vae(decoder_tile_batch=0)
    # The installer admits the production wrapper class; the tiny VAE stands in.
    with mock.patch(
        "sglang.multimodal_gen.runtime.models.vaes.minimax_h3.MiniMaxH3VideoVAE",
        AutoencoderKLLegacy,
    ):
        assert minimax_h3_vae_cuda_opt.maybe_optimize_minimax_h3_vae(vae) is vae
    gate = vae._sgl_gate
    assert isinstance(gate, VaeFastPathGate) and not gate.enabled
    assert all(block.attn._sgl_gate is gate for block in vae.decoder.transformer_blocks)
    assert vae.decoder._sgl_gate is gate
    with use_vae_fast_path(vae, True):
        assert gate.enabled and vae._batch_caps() == (0, 1)
    assert not gate.enabled


@pytest.mark.parametrize(
    "caps,expected_batches",
    [
        # 2 windows x 9 tiles x 2 samples. Gate off: one tile of one window.
        (None, [2] * 18),
        # Both windows share a forward, then all nine tiles of the pair.
        ({"decoder_tile_batch": 0, "window_batch": 0}, [36]),
        # One window at a time, nine tiles per forward.
        ({"decoder_tile_batch": 64, "window_batch": 1}, [18, 18]),
        # Four tiles per forward, two windows per forward.
        ({"decoder_tile_batch": 4, "window_batch": 2}, [16, 16, 4]),
    ],
)
def test_batched_decode_matches_eager_on_cpu(monkeypatch, caps, expected_batches):
    vae = _tiny_vae(**(caps or {}))
    z = torch.randn(2, 4, 11, 16, 16)
    with torch.no_grad():
        eager = vae.decode_temporal(z)
    gate = _install_gate(vae)
    batches = []
    decode = vae.decode

    def recording_decode(latent):
        batches.append(int(latent.shape[0]))
        return decode(latent)

    monkeypatch.setattr(vae, "decode", recording_decode)
    with torch.no_grad(), use_vae_fast_path(vae, caps is not None):
        batched = vae.decode_temporal(z)
    assert gate.enabled is False
    assert batches == expected_batches
    torch.testing.assert_close(batched, eager, rtol=1e-4, atol=1e-4)


def _candidate_on_cpu(value, gate, sig=None):
    """Stand in for the device check so the gate logic runs on CPU tensors."""
    if sig is None:
        return gate.can_attempt_once() and not torch.is_grad_enabled()
    return gate.can_attempt(sig) and not torch.is_grad_enabled()


@pytest.mark.parametrize("bit_exact", [True, False])
def test_temporal_blend_write_restores_the_frames_on_a_mismatch(monkeypatch, bit_exact):
    vae = _tiny_vae()
    gate = BitExactFusionGate("test temporal blend", per_signature=True)
    monkeypatch.setattr(klvae, "_TEMPORAL_BLEND_FUSION", gate)
    monkeypatch.setattr(klvae, "_output_kernel_candidate", _candidate_on_cpu)
    monkeypatch.setattr(
        klvae, "can_use_minimax_h3_vae_temporal_blend_write", lambda *a, **k: True
    )

    def fake_kernel(part, overlap, *, blend_extent, out, start, count):
        blended = vae._blended_frames(part, overlap)[:, :, :count]
        out[:, :, start : start + count].copy_(blended if bit_exact else blended + 1)

    monkeypatch.setattr(klvae, "minimax_h3_vae_temporal_blend_write", fake_kernel)
    overlap = torch.randn(1, 3, 6, 8, 8)
    part = torch.randn(1, 3, 6, 8, 8)
    expected = torch.zeros(1, 3, 9, 8, 8)
    expected[:, :, 2:7] = vae._blended_frames(part, overlap)[:, :, :5]
    dec = torch.zeros(1, 3, 9, 8, 8)
    with torch.no_grad():
        vae._write_frames(dec, part, overlap, start=2, count=5)
        assert torch.equal(dec, expected)
        vae._write_frames(dec, part, None, start=2, count=5)
    expected[:, :, 2:7] = part[:, :, :5]
    assert torch.equal(dec, expected)
    assert gate.disabled is not bit_exact
    # The blend and the plain copy are separate signatures.
    assert gate.is_verified(True) is bit_exact and gate.is_verified(False) is bit_exact


def test_temporal_blend_copy_cannot_vouch_for_the_blend(monkeypatch):
    """Production writes the first window without an overlap. A kernel that
    copies correctly but blends wrongly must still be caught on the first
    blended write, so the no-overlap copy must not verify the blend path."""
    vae = _tiny_vae()
    gate = BitExactFusionGate("test temporal blend", per_signature=True)
    monkeypatch.setattr(klvae, "_TEMPORAL_BLEND_FUSION", gate)
    monkeypatch.setattr(klvae, "_output_kernel_candidate", _candidate_on_cpu)
    monkeypatch.setattr(
        klvae, "can_use_minimax_h3_vae_temporal_blend_write", lambda *a, **k: True
    )

    def copy_right_blend_wrong(part, overlap, *, blend_extent, out, start, count):
        blended = vae._blended_frames(part, overlap)[:, :, :count]
        out[:, :, start : start + count].copy_(
            blended if overlap is None else blended + 1
        )

    monkeypatch.setattr(
        klvae, "minimax_h3_vae_temporal_blend_write", copy_right_blend_wrong
    )
    first = torch.randn(1, 3, 6, 8, 8)
    second = torch.randn(1, 3, 6, 8, 8)
    dec = torch.zeros(1, 3, 12, 8, 8)
    with torch.no_grad():
        vae._write_frames(dec, first, None, start=0, count=6)
        assert gate.is_verified(False) and not gate.is_verified(True)
        vae._write_frames(dec, second, first, start=6, count=6)
    expected = torch.cat([first, vae._blended_frames(second, first)[:, :, :6]], dim=2)
    assert torch.equal(dec, expected)
    assert gate.disabled and not gate.is_verified(True)


@pytest.mark.parametrize("bit_exact", [True, False])
@pytest.mark.parametrize("runtime_owned", [False, True])
def test_denorm_kernel_runs_in_place_only_on_owned_frames(
    monkeypatch, caplog, runtime_owned, bit_exact
):
    vae = _tiny_vae()
    # warning_once caches by message, so each case needs its own gate name.
    gate = BitExactFusionGate(f"test denorm owned={runtime_owned}")
    monkeypatch.setattr(processor, "_DENORM_FUSION", gate)
    monkeypatch.setattr(processor, "_denorm_kernel_candidate", _candidate_on_cpu)
    monkeypatch.setattr(
        processor, "can_use_minimax_h3_vae_denorm_clamp", lambda *a, **k: True
    )
    seen = []

    def fake_kernel(value, *, mean, std, out=None):
        seen.append((tuple(value.shape), out is value))
        result = vae.processor._revert_tensor_eager(value, runtime_owned=False)
        if not bit_exact:
            result = result + 1
        if out is None:
            return result
        out.copy_(result)
        return out

    monkeypatch.setattr(processor, "minimax_h3_vae_denorm_clamp", fake_kernel)
    frames = torch.randn(2, 3, 4, 8, 8) * 0.6
    expected = vae.processor._revert_tensor_eager(frames.clone(), runtime_owned=False)
    with torch.no_grad(), caplog.at_level(logging.WARNING):
        result = vae.processor.revert_tensor(frames, runtime_owned=runtime_owned)
    assert torch.equal(result, expected)
    if bit_exact:
        # First sight verifies one frame out of place, then the full run follows.
        assert gate.verified and seen == [
            ((1, 3, 1, 8, 8), False),
            ((2, 3, 4, 8, 8), runtime_owned),
        ]
        # The kernel rewrites owned frames in place and allocates otherwise.
        assert (result.data_ptr() == frames.data_ptr()) is runtime_owned
    else:
        # The probe fails, nothing is written through the kernel, eager takes over.
        assert gate.disabled and seen == [((1, 3, 1, 8, 8), False)]
        assert (
            f"test denorm owned={runtime_owned} fast path is not bit-exact"
            in caplog.text
        )


def test_light_tile_rank_hands_one_tile_to_each_other_rank():
    assert klvae.tile_owners(10, 4) == [0, 1, 2, 3, 0, 1, 2, 3, 0, 1]
    owners = klvae.tile_owners(56, 8, light_rank=0)
    counts = [owners.count(rank) for rank in range(8)]
    assert counts == [1, 8, 8, 8, 8, 8, 8, 7]
    assert owners[0] == 0  # the light rank keeps its first tile
    # ranks with fewer round-robin tiles take first; the busiest load is unchanged
    owners = klvae.tile_owners(28, 8, light_rank=0)
    assert [owners.count(rank) for rank in range(8)] == [1, 4, 4, 4, 4, 4, 4, 3]
    assert klvae.tile_owners(56, 2, light_rank=1).count(1) == 27
    assert klvae.tile_owners(4, 1, light_rank=0) == [0, 0, 0, 0]
    # keeping none: 24 tiles on 8 ranks leave the light rank idle
    owners = klvae.tile_owners(24, 8, light_rank=0, keep=0)
    assert [owners.count(rank) for rank in range(8)] == [0, 4, 4, 4, 3, 3, 3, 3]


def test_tile_gather_places_results_by_owner(monkeypatch):
    owners = klvae.tile_owners(11, 4, light_rank=2)
    tiles = [torch.full((2,), float(index)) for index in range(11)]
    gathered = []
    for rank in range(4):
        mine = [tiles[i] for i in AutoencoderKL._local_tile_indices(None, owners, rank)]
        padded = max(owners.count(r) for r in range(4)) - len(mine)
        gathered.append(torch.stack(mine + [torch.zeros(2)] * padded))
    coordinator = SimpleNamespace(all_gather=lambda stacked, separate_tensors: gathered)
    monkeypatch.setattr(klvae, "get_tile_parallel_state", lambda: (2, 4))
    monkeypatch.setattr(
        klvae, "get_decode_parallel_group_coordinator", lambda: coordinator
    )
    mine = [tiles[i] for i in AutoencoderKL._local_tile_indices(None, owners, 2)]
    results = AutoencoderKL._all_gather_tiled_results(None, mine, owners)
    assert [int(t[0]) for t in results] == list(range(11))


def test_a_rank_without_tiles_joins_the_gather_with_their_shape(monkeypatch):
    owners = klvae.tile_owners(6, 4, light_rank=0, keep=0)
    assert 0 not in owners
    tiles = [torch.full((2, 3), float(index)) for index in range(6)]
    sent = []

    def all_gather(stacked, separate_tensors):
        sent.append(stacked)
        gathered = [stacked]
        for rank in range(1, 4):
            mine = [tiles[i] for i, owner in enumerate(owners) if owner == rank]
            mine += [torch.zeros(2, 3)] * (len(sent[0]) - len(mine))
            gathered.append(torch.stack(mine))
        return gathered

    coordinator = SimpleNamespace(all_gather=all_gather)
    monkeypatch.setattr(klvae, "get_tile_parallel_state", lambda: (0, 4))
    monkeypatch.setattr(
        klvae, "get_decode_parallel_group_coordinator", lambda: coordinator
    )
    results = AutoencoderKL._all_gather_tiled_results(
        None, [], owners, lambda: torch.empty(2, 3)
    )
    assert sent[0].shape == (2, 2, 3)
    assert [int(t[0, 0]) for t in results] == list(range(6))
    with pytest.raises(ValueError):
        AutoencoderKL._all_gather_tiled_results(None, [], owners)


def test_decoded_tile_like_decodes_each_latent_shape_once():
    calls = []

    def decode(tile):
        calls.append(tuple(tile.shape))
        return torch.zeros(tile.shape[0], 3, 4 * tile.shape[2], 16, 16)

    vae = SimpleNamespace(decode=decode, _decoded_tile_specs={})
    tile = torch.zeros(1, 24, 7, 1, 1)
    for _ in range(3):
        like = AutoencoderKL._decoded_tile_like(vae, tile)
        assert like.shape == (1, 3, 28, 16, 16) and like.dtype == torch.float32
    assert calls == [(1, 24, 7, 1, 1)]


def test_light_tile_budget_spends_the_tiles_handed_off():
    # a budget of one lightens one decode (ROCm's audio-first order)
    vae = SimpleNamespace(light_tile_rank=0, light_tile_budget=1, light_tile_keep=1)
    assert AutoencoderKL._decode_tile_owners(vae, 56, 8).count(0) == 1
    assert AutoencoderKL._decode_tile_owners(vae, 56, 8) == klvae.tile_owners(56, 8)
    # 24 tiles: rank 0 keeps one of its three until five handed-off tiles are spent
    vae = SimpleNamespace(light_tile_rank=0, light_tile_budget=5, light_tile_keep=1)
    for _ in range(3):
        assert AutoencoderKL._decode_tile_owners(vae, 24, 8).count(0) == 1
    assert vae.light_tile_budget == -1
    assert AutoencoderKL._decode_tile_owners(vae, 24, 8) == klvae.tile_owners(24, 8)


def test_decode_schedule_hook_order_cleanup_and_standalone_call():
    vae = _tiny_vae()
    device = torch.device("npu") if klvae.current_platform.is_npu() else torch.device("cpu")
    vae = vae.to(device)
    z = torch.randn(1, 4, 11, 16, 16, device=device)
    vae.decode_schedule = TileDecodeSchedule()
    with torch.no_grad():
        baseline = vae.decode_temporal(z)
        standalone_baseline = vae.tiled_decode(z[:, :, :5])

    events = []

    class RecordingSchedule(TileDecodeSchedule):
        def begin(self, model, grids):
            assert model is vae
            assert all(isinstance(g, TileGrid) for g in grids)
            events.append(("begin", [len(g.tiles) for g in grids]))

        def decode(self, model, grid, window):
            events.append(("decode", window, len(grid.tiles)))
            return super().decode(model, grid, window)

        def end(self, model):
            assert model is vae
            events.append(("end",))

    vae.decode_schedule = RecordingSchedule()
    with torch.no_grad():
        actual = vae.decode_temporal(z)
    assert torch.equal(actual, baseline)
    assert events == [
        ("begin", [9, 9]),
        ("decode", 0, 9),
        ("decode", 1, 9),
        ("end",),
    ]

    # Standalone tiled_decode outside decode_temporal passes window=None.
    events.clear()
    with torch.no_grad():
        standalone = vae.tiled_decode(z[:, :, :5])
    assert torch.equal(standalone, standalone_baseline)
    assert events == [("decode", None, 9)]

    # end() still runs if decode raises mid-call.
    class FailingSchedule(TileDecodeSchedule):
        def __init__(self):
            self.ended = False

        def decode(self, model, grid, window):
            if window == 1:
                raise RuntimeError("boom")
            return super().decode(model, grid, window)

        def end(self, model):
            self.ended = True

    failing = FailingSchedule()
    vae.decode_schedule = failing
    with torch.no_grad(), pytest.raises(RuntimeError, match="boom"):
        vae.decode_temporal(z)
    assert failing.ended


def _simulate_distributed_decode(
    *,
    num_windows: int,
    world_size: int,
    schedule_cls,
    light_rank: int | None = None,
    light_budget: int = 0,
    light_keep: int = 1,
    isolated_first_frame: bool = False,
    isolated_last_frame: bool = False,
    window_batch: int = 1,
    use_gate: bool = False,
    monkeypatch,
):
    """Run an exact multi-rank tiled decode simulation across ``world_size`` ranks.

    Uses a deterministic tile-local decoder on a 4x7 = 28-tile grid (matching
    MiniMax-H3 1344x768) so bit-exactness, wave sizes, per-rank load, and
    ``on_frames`` streaming order can all be asserted on CPU.
    """
    vae = AutoencoderKLLegacy.__new__(AutoencoderKLLegacy)
    torch.nn.Module.__init__(vae)
    vae.vae_ratio = 2
    vae.vae_ratio_t = 4
    vae.causal_encoder = True
    vae.use_3d_conv = True
    vae.transform = None
    vae.transform_rev = None
    vae.transform_rev_inplace = None
    vae.decoder = SimpleNamespace(mask_enabled=False)
    vae.setup_forward(
        clip_length=17,
        token_drop=3,
        decoder_tiling=True,
        parallel_tiling=True,
        decoder_tile_size=8,
        decoder_tile_overlap_min=2,
        decoder_tile_batch=64,
        window_batch=window_batch,
        isolated_first_frame=isolated_first_frame,
        isolated_last_frame=isolated_last_frame,
    )
    vae.eval()
    if use_gate:
        _install_gate(vae)

    # With vae_ratio=2, tile_size=8, overlap_min=2:
    # height=26 (latent 13) -> 4 rows, width=44 (latent 22) -> 7 cols => 28 tiles.
    def tile_decode(tile):
        # [B, C, T, h, w] -> [B, C, 4*T, 2*h, 2*w]
        return (
            (tile * 1.25 + 0.5)
            .repeat_interleave(4, dim=2)
            .repeat_interleave(2, dim=3)
            .repeat_interleave(2, dim=4)
        )

    vae.decode = tile_decode

    # Build a latent tensor that yields exactly ``num_windows`` chunks.
    # tokens_chunk_size = ceil(17/4) = 5, token_drop = 3 -> pseudo_num_chunks = num_windows + 1
    # z_tokens = (num_windows + 1) * 5 - 3 + isolated_tokens
    isolated_tokens = int(isolated_last_frame)  # frame_pre_padding == 3 != 0 for clip_length=17
    z_tokens = (num_windows + 1) * vae.tokens_chunk_size - vae.token_drop + isolated_tokens
    gen = torch.Generator().manual_seed(42)
    z = torch.randn((1, 2, z_tokens, 13, 22), generator=gen)

    # Sanity-check grid is 4x7 = 28 tiles.
    sample_grid = vae.decode_tile_grid(z[:, :, :5])
    assert (sample_grid.rows, sample_grid.cols, len(sample_grid.tiles)) == (4, 7, 28)

    # Execute wave-by-wave across all ranks by running rank 0 and intercepting
    # _all_gather_tiled_results to also execute the other ranks' local slices
    # for the exact same wave.
    per_rank_counts = [0] * world_size
    wave_sizes = []
    gather_slots = 0

    def traced_gather(tasks, owners, like=None):
        nonlocal gather_slots
        wave_sizes.append(len(owners))
        counts = [owners.count(r) for r in range(world_size)]
        for r, c in enumerate(counts):
            per_rank_counts[r] += c
        gather_slots += max(counts) * world_size
        # Reconstruct every tile in order (exact decode for all ranks).
        return [
            tile_decode(tile)
            for tile in current_wave_tiles[-1]
        ]

    current_wave_tiles = []
    orig_run_tile_tasks = vae._run_tile_tasks

    def recording_run_tile_tasks(tiles, tile_indices, forward_fn, cls_agg=None, *, tile_batch=1):
        current_wave_tiles.append(list(tiles))
        return orig_run_tile_tasks(
            tiles, tile_indices, forward_fn, cls_agg, tile_batch=tile_batch
        )

    monkeypatch.setattr(klvae, "get_tile_parallel_state", lambda: (0, world_size))
    monkeypatch.setattr(vae, "_run_tile_tasks", recording_run_tile_tasks)
    monkeypatch.setattr(vae, "_all_gather_tiled_results", traced_gather)

    vae.decode_schedule = schedule_cls()
    vae.light_tile_rank = light_rank
    vae.light_tile_budget = light_budget
    vae.light_tile_keep = light_keep

    streamed_chunks = []
    with torch.no_grad(), use_vae_fast_path(vae, use_gate):
        out = vae.decode_temporal(z, on_frames=lambda f: streamed_chunks.append(f.clone()))

    return out, streamed_chunks, per_rank_counts, wave_sizes, gather_slots


@pytest.mark.parametrize(
    "num_windows,base_max,opt_max,base_slots,opt_slots",
    [
        (7, 28, 25, 224, 200),
        (14, 56, 49, 448, 392),
        (21, 84, 74, 672, 592),
    ],
)
def test_cross_window_schedule_balances_load_and_is_bit_exact(
    monkeypatch, num_windows, base_max, opt_max, base_slots, opt_slots
):
    base_out, base_chunks, base_counts, base_waves, b_slots = (
        _simulate_distributed_decode(
            num_windows=num_windows,
            world_size=8,
            schedule_cls=TileDecodeSchedule,
            monkeypatch=monkeypatch,
        )
    )
    opt_out, opt_chunks, opt_counts, opt_waves, o_slots = (
        _simulate_distributed_decode(
            num_windows=num_windows,
            world_size=8,
            schedule_cls=CrossWindowTileDecodeSchedule,
            monkeypatch=monkeypatch,
        )
    )
    assert torch.equal(opt_out, base_out)
    assert len(opt_chunks) == len(base_chunks)
    for a, b in zip(opt_chunks, base_chunks):
        assert torch.equal(a, b)
    assert max(base_counts) == base_max
    assert max(opt_counts) == opt_max
    assert b_slots == base_slots
    assert o_slots == opt_slots
    assert len(opt_waves) == len(base_waves) == num_windows


def test_cross_window_schedule_respects_light_tile_budget_and_mixed_shapes(monkeypatch):
    # With audio overlap (rank 0 hands off 12 tiles, keep=0):
    # Windows 0..2 run lightened 28-tile waves ([0, 4, 4, 4, 4, 4, 4, 4]);
    # Windows 3..6 run balanced 32/24/32/24 waves ([4, 3, 4, 3] = 14 each).
    base_out, _, base_counts, _, _ = _simulate_distributed_decode(
        num_windows=7,
        world_size=8,
        schedule_cls=TileDecodeSchedule,
        light_rank=0,
        light_budget=12,
        light_keep=0,
        monkeypatch=monkeypatch,
    )
    opt_out, _, opt_counts, opt_waves, _ = _simulate_distributed_decode(
        num_windows=7,
        world_size=8,
        schedule_cls=CrossWindowTileDecodeSchedule,
        light_rank=0,
        light_budget=12,
        light_keep=0,
        monkeypatch=monkeypatch,
    )
    assert torch.equal(opt_out, base_out)
    assert opt_waves == [28, 28, 28, 32, 24, 32, 24]
    assert base_counts == [16, 28, 28, 28, 24, 24, 24, 24]
    assert opt_counts == [14, 26, 26, 26, 26, 26, 26, 26]

    # Mixed window shape (isolated_last_frame gives last window an extra token):
    # Interior windows 0..5 still balance (32,24,32,24,32,24 = 21/rank), last runs per-window.
    base_tail, _, _, _, _ = _simulate_distributed_decode(
        num_windows=7,
        world_size=8,
        schedule_cls=TileDecodeSchedule,
        isolated_last_frame=True,
        monkeypatch=monkeypatch,
    )
    opt_tail, _, tail_counts, tail_waves, _ = _simulate_distributed_decode(
        num_windows=7,
        world_size=8,
        schedule_cls=CrossWindowTileDecodeSchedule,
        isolated_last_frame=True,
        monkeypatch=monkeypatch,
    )
    assert torch.equal(opt_tail, base_tail)
    assert tail_waves == [32, 24, 32, 24, 32, 24, 28]
    assert max(tail_counts) == 25

    # window_batch > 1 falls back to per-window without breaking output.
    base_wb, _, _, _, _ = _simulate_distributed_decode(
        num_windows=4,
        world_size=8,
        schedule_cls=TileDecodeSchedule,
        window_batch=2,
        use_gate=True,
        monkeypatch=monkeypatch,
    )
    opt_wb, _, _, opt_wb_waves, _ = _simulate_distributed_decode(
        num_windows=4,
        world_size=8,
        schedule_cls=CrossWindowTileDecodeSchedule,
        window_batch=2,
        use_gate=True,
        monkeypatch=monkeypatch,
    )
    assert torch.equal(opt_wb, base_wb)
    assert opt_wb_waves == [28, 28]


def test_decoded_tile_like_tracks_npu_autocast_key(monkeypatch):
    calls = []

    class FakeNpuTile:
        shape = (1, 24, 7, 1, 1)
        dtype = torch.float32
        device = SimpleNamespace(type="npu")

        def new_empty(self, shape, dtype):
            return torch.empty(shape, dtype=dtype)

    autocast_state = {"enabled": False, "dtype": torch.bfloat16}
    monkeypatch.setattr(
        torch,
        "is_autocast_enabled",
        lambda device_type="cuda": (
            autocast_state["enabled"] if device_type == "npu" else False
        ),
    )
    monkeypatch.setattr(
        torch,
        "get_autocast_dtype",
        lambda device_type="cuda": autocast_state["dtype"],
    )

    def decode(tile):
        out_dtype = autocast_state["dtype"] if autocast_state["enabled"] else torch.float32
        calls.append(out_dtype)
        return torch.zeros(1, 3, 28, 16, 16, dtype=out_dtype)

    vae = SimpleNamespace(decode=decode, _decoded_tile_specs={})
    tile = FakeNpuTile()
    like_fp32 = AutoencoderKL._decoded_tile_like(vae, tile)
    assert like_fp32.dtype == torch.float32
    autocast_state["enabled"] = True
    like_bf16 = AutoencoderKL._decoded_tile_like(vae, tile)
    assert like_bf16.dtype == torch.bfloat16
    assert AutoencoderKL._decoded_tile_like(vae, tile).dtype == torch.bfloat16
    assert calls == [torch.float32, torch.bfloat16]
