"""Parity: layer-batched fold == per-layer loop of commit_kda_replayssm_spec.

The commit-side ReplaySSM fold used to launch commit_kda_replayssm_spec once per
KDA layer (a Python loop -> ~69 tiny eager launches at bs=1, dispatch-bound).
`commit_kda_replayssm_spec_all_layers` packs the layer into the head grid axis so
one launch folds every layer. This must be BIT-IDENTICAL to the loop: each
(layer, head, v-tile) block runs the same per-slot recurrent replay; batching only
fans out the grid. Any layer-offset / stride bug shows up as a per-layer mismatch.

Shapes cover GQA (H != HV), non-pow2 K/V, single accept step, padding (-1) slots,
varied accept_lens (incl. 0 = skip), track on/off, and single-layer (i_layer==0
must match the per-layer entry). GPU-only.
"""

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=5, stage="base-a-jit-kernel-unit", runner_config="amd")

if not torch.cuda.is_available():
    pytest.skip(
        "KDA ReplaySSM batched-fold parity needs CUDA (triton).",
        allow_module_level=True,
    )

import sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode as kda_fold  # noqa: E402
from sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode import (  # noqa: E402
    clear_kda_replayssm_pending,
    commit_kda_replayssm_after_verify,
    commit_kda_replayssm_spec,
    commit_kda_replayssm_spec_all_layers,
    flush_kda_replayssm_pending_all_layers,
)

DEV = "cuda"

# (num_layers, num_slots, HV, H, K, V, L, has_track)
SHAPES = [
    (3, 6, 4, 4, 64, 64, 16, False),  # square heads, no track
    (2, 5, 8, 2, 128, 128, 16, True),  # GQA 4:1, track on
    (4, 7, 6, 3, 96, 80, 16, False),  # non-pow2 K/V, GQA 2:1
    (2, 4, 4, 4, 64, 64, 16, True),  # track on
    (1, 4, 4, 4, 64, 64, 8, False),  # single layer -> i_layer==0 path
]
SHAPE_IDS = ["square", "gqa4-track", "nonpow2", "track", "single-layer"]


def _rand_rings(num_layers, num_slots, HV, H, K, V, L):
    torch.manual_seed(0)
    return dict(
        temporal=torch.randn(
            num_layers, num_slots, HV, V, K, device=DEV, dtype=torch.float32
        ),
        rawv=torch.randn(
            num_layers, num_slots, HV, L, V, device=DEV, dtype=torch.bfloat16
        ),
        rawk=torch.randn(
            num_layers, num_slots, H, L, K, device=DEV, dtype=torch.bfloat16
        ),
        gk=(-5.0)
        * torch.sigmoid(
            torch.randn(
                num_layers, num_slots, HV, L, K, device=DEV, dtype=torch.float32
            )
        ),
        beta=torch.sigmoid(
            torch.randn(num_layers, num_slots, HV, L, device=DEV, dtype=torch.float32)
        ),
    )


@pytest.mark.parametrize(
    "num_layers,num_slots,HV,H,K,V,L,has_track", SHAPES, ids=SHAPE_IDS
)
def test_fold_batched_matches_per_layer(
    num_layers, num_slots, HV, H, K, V, L, has_track
):
    r = _rand_rings(num_layers, num_slots, HV, H, K, V, L)
    B = min(3, num_slots - 1)
    # slots 1..B; one row is a -1 padding slot (must be skipped identically).
    slots = torch.arange(1, B + 1, device=DEV, dtype=torch.int32)
    if B > 1:
        slots[-1] = -1
    # accept_lens: mix 0 (skip), mid, full L.
    accept = torch.tensor(
        [[0, L // 2, L][i % 3] for i in range(B)], device=DEV, dtype=torch.int32
    )
    if has_track:
        track_idx = torch.arange(
            num_slots - B, num_slots, device=DEV, dtype=torch.int32
        )
        track_step = torch.tensor(
            [[-1, L // 2 - 1, 1][i % 3] for i in range(B)],
            device=DEV,
            dtype=torch.int32,
        )
    else:
        track_idx = track_step = None

    # reference: per-layer loop
    ref = r["temporal"].clone()
    for li in range(num_layers):
        commit_kda_replayssm_spec(
            checkpoint_state=ref[li],
            rawv_cache=r["rawv"][li],
            rawk_cache=r["rawk"][li],
            gk_cache=r["gk"][li],
            beta_cache=r["beta"][li],
            ssm_state_indices=slots,
            accept_lens=accept,
            max_cache_len=L,
            num_k_heads=H,
            mamba_track_indices=track_idx,
            mamba_steps_to_track=track_step,
            null_block_id=-1,
        )
    # batched: one launch
    bat = r["temporal"].clone()
    commit_kda_replayssm_spec_all_layers(
        checkpoint_state=bat,
        rawv_cache=r["rawv"],
        rawk_cache=r["rawk"],
        gk_cache=r["gk"],
        beta_cache=r["beta"],
        ssm_state_indices=slots,
        accept_lens=accept,
        max_cache_len=L,
        num_k_heads=H,
        mamba_track_indices=track_idx,
        mamba_steps_to_track=track_step,
        null_block_id=-1,
    )
    assert torch.equal(ref, bat), (
        f"batched fold != per-layer loop; max abs diff "
        f"{(ref - bat).abs().max().item():.3e}"
    )


def test_lazy_fold_defer_flush_track_and_cudagraph():
    """Verify cross-step lazy-fold defer, eager prefix layer, track-crossing fold,
    duplicate-slot atomic flush, clear, and CUDA graph capture/replay idempotency."""
    from types import SimpleNamespace

    NL, NSLOTS, HV, H, K, V, L = 6, 16, 4, 4, 128, 128, 16
    r = _rand_rings(NL, NSLOTS, HV, H, K, V, L)
    conv_ref = [torch.randn(NL, NSLOTS, 3, 64, device=DEV, dtype=torch.bfloat16)]
    cwin = [torch.randn(NL, 8, 4, 3, 64, device=DEV, dtype=torch.bfloat16)]
    st_eager = SimpleNamespace(
        temporal=r["temporal"].clone(),
        replayssm_rawv=r["rawv"],
        replayssm_rawk=r["rawk"],
        replayssm_g=r["gk"],
        replayssm_beta=r["beta"],
        conv=[c.clone() for c in conv_ref],
        intermediate_conv_window=cwin,
    )
    st_lazy = SimpleNamespace(
        temporal=r["temporal"].clone(),
        replayssm_rawv=r["rawv"],
        replayssm_rawk=r["rawk"],
        replayssm_g=r["gk"],
        replayssm_beta=r["beta"],
        conv=[c.clone() for c in conv_ref],
        intermediate_conv_window=cwin,
    )
    # 5 requests: slots 1, 2, 3, 4 and padding -1; slot 2 crosses a track boundary.
    slots = torch.tensor([1, 2, 3, 4, -1], device=DEV, dtype=torch.int32)
    accept = torch.tensor([3, 4, 2, 1, 3], device=DEV, dtype=torch.int32)
    last_step = torch.clamp(accept - 1, min=0)
    track_idx = torch.tensor([-1, 10, -1, -1, -1], device=DEV, dtype=torch.int32)
    track_step = torch.tensor([-1, 1, -1, -1, -1], device=DEV, dtype=torch.int32)
    pending = torch.zeros((NSLOTS,), device=DEV, dtype=torch.int32)

    commit_kda_replayssm_after_verify(
        spec_state=st_eager,
        state_batch_indices=slots,
        accept_lens=accept,
        last_correct_step_indices=last_step,
        mamba_track_indices=track_idx,
        mamba_steps_to_track=track_step,
        null_block_id=-1,
    )
    commit_kda_replayssm_after_verify(
        spec_state=st_lazy,
        state_batch_indices=slots,
        accept_lens=accept,
        last_correct_step_indices=last_step,
        mamba_track_indices=track_idx,
        mamba_steps_to_track=track_step,
        null_block_id=-1,
        pending_accept_len=pending,
        lazy_start_layer=1,
    )

    # Layer 0 (eager prefix) and track-crossing slot 2 + track slot 10 must already be exact.
    assert torch.equal(st_eager.temporal[0], st_lazy.temporal[0])
    assert torch.equal(st_eager.temporal[:, 2], st_lazy.temporal[:, 2])
    assert torch.equal(st_eager.temporal[:, 10], st_lazy.temporal[:, 10])
    assert torch.equal(st_eager.conv[0], st_lazy.conv[0])
    assert pending[1].item() == 3
    assert pending[2].item() == 0
    assert pending[3].item() == 2
    assert pending[4].item() == 1

    # Duplicate-slot flush on [1, 1, 2, -1] must fold slot 1 once and leave slots 3 & 4 pending.
    flush_kda_replayssm_pending_all_layers(
        spec_state=st_lazy,
        pending_accept_len=pending,
        slot_indices=torch.tensor([1, 1, 2, -1], device=DEV, dtype=torch.int32),
        start_layer=1,
        null_block_id=-1,
    )
    assert torch.equal(st_eager.temporal[:, 1], st_lazy.temporal[:, 1])
    assert pending[1].item() == 0
    assert pending[3].item() == 2
    assert pending[4].item() == 1

    # Clear slot 4 without folding (simulating slot reuse/eviction).
    clear_kda_replayssm_pending(
        pending, torch.tensor([4, -1], device=DEV, dtype=torch.int32), null_block_id=-1
    )
    assert pending[4].item() == 0

    # CUDA graph capture/replay of flush on slot 3 + idempotent second replay.
    g_slots = torch.tensor([3, -1], device=DEV, dtype=torch.int32)
    flush_kda_replayssm_pending_all_layers(
        spec_state=st_lazy,
        pending_accept_len=pending,
        slot_indices=torch.tensor([-1, -1], device=DEV, dtype=torch.int32),
        start_layer=1,
        null_block_id=-1,
    )
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        flush_kda_replayssm_pending_all_layers(
            spec_state=st_lazy,
            pending_accept_len=pending,
            slot_indices=g_slots,
            start_layer=1,
            null_block_id=-1,
        )
    assert pending[3].item() == 2
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(st_eager.temporal[:, 3], st_lazy.temporal[:, 3])
    assert pending[3].item() == 0
    # Second replay must be an idempotent no-op.
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(st_eager.temporal[:, 3], st_lazy.temporal[:, 3])


@pytest.mark.skipif(torch.version.hip is None, reason="V-major fold is HIP-only")
def test_hip_fold_matches_k_major_checkpoint_and_snapshot(monkeypatch):
    """A partial tile must preserve both the intermediate and final state exactly."""
    r = _rand_rings(num_layers=2, num_slots=3, HV=4, H=2, K=96, V=79, L=4)

    def fold():
        state = r["temporal"].clone()
        commit_kda_replayssm_spec_all_layers(
            checkpoint_state=state,
            rawv_cache=r["rawv"],
            rawk_cache=r["rawk"],
            gk_cache=r["gk"],
            beta_cache=r["beta"],
            ssm_state_indices=torch.tensor([1], device=DEV, dtype=torch.int32),
            accept_lens=torch.tensor([4], device=DEV, dtype=torch.int32),
            max_cache_len=4,
            num_k_heads=2,
            mamba_track_indices=torch.tensor([2], device=DEV, dtype=torch.int32),
            mamba_steps_to_track=torch.tensor([1], device=DEV, dtype=torch.int32),
        )
        return state

    got = fold()
    monkeypatch.setattr(kda_fold, "_fold_launch_config", lambda: (8, False, 3))
    ref = fold()
    assert not torch.equal(ref[:, 2], r["temporal"][:, 2])
    assert torch.equal(got, ref)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
