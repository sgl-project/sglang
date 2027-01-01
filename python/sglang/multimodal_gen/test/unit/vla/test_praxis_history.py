# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.praxis import (
    PraxisState,
)
from sglang.multimodal_gen.runtime.realtime.session import RealtimeSessionCache
from sglang.multimodal_gen.runtime.vla.praxis.geometry import ContiguousStreamContext


@pytest.mark.parametrize("chunks", [1, 2, 3])
@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="requires CUDA"
            ),
        ),
    ],
)
def test_sliding_history_keeps_only_window_storage(chunks, device):
    stream = ContiguousStreamContext(action_chunk=24, max_context_chunks=chunks)
    capacity = 21 + 24 * (chunks - 1)
    end = 0
    for n in (21, 24, 24, 24, 24):
        # Match the time-major backing storage of the camera canvas.
        frames = torch.arange(
            end * 6, (end + n) * 6, device=device, dtype=torch.float32
        )
        clip = frames.view(n, 3, 1, 2).transpose(0, 1).unsqueeze(0)
        stream.append_executed(clip, np.arange(end, end + n)[:, None])
        end += n
        start = max(0, end - capacity)
        expected = torch.arange(start * 6, end * 6, device=device, dtype=torch.float32)
        assert torch.equal(
            stream._clip, expected.view(-1, 3, 1, 2).transpose(0, 1)[None]
        )
        np.testing.assert_array_equal(stream._poses[:, 0], np.arange(start, end))
        assert stream._clip.untyped_storage().nbytes() == stream._clip.nbytes


@pytest.mark.parametrize("chunks", [1, 2])
def test_discarded_praxis_fork_preserves_committed_window(chunks):
    stream = ContiguousStreamContext(action_chunk=24, max_context_chunks=chunks)
    for n in [21] + [24] * (chunks - 1):
        stream.append_executed(torch.ones(1, 3, n, 1, 1), np.ones((n, 8)))
    state = PraxisState()
    state.episode = SimpleNamespace(session=SimpleNamespace(stream=stream))
    candidate = state.fork().episode.session.stream
    candidate.append_executed(torch.zeros(1, 3, 24, 1, 1), None)
    assert candidate._poses is None
    assert candidate._clip[:, :, -21:].count_nonzero() == 0
    assert torch.all(stream._clip == 1)
    assert np.all(stream._poses == 1)
    assert stream.n_raws == stream.max_raws


@pytest.mark.parametrize("chunks", [1, 2])
@pytest.mark.parametrize("bad_poses", [None, np.zeros((23, 8))])
def test_pose_gap_invalidates_alignment_until_reset(chunks, bad_poses):
    stream = ContiguousStreamContext(action_chunk=24, max_context_chunks=chunks)
    first = torch.ones(1, 3, 21, 1, 1)
    poses = np.ones((21, 8), dtype=np.float32)
    stream.append_executed(first, poses)
    stream.append_executed(torch.zeros(1, 3, 24, 1, 1), bad_poses)
    assert stream.boundary_poses() is None
    stream.append_executed(torch.ones(1, 3, 24, 1, 1), np.ones((24, 8)))
    assert stream._poses is None
    assert stream.depth == chunks

    stream.reset()
    assert stream.depth == 0
    assert stream.anchor_frame() is None
    assert stream.expected_next_rows == 21
    stream.append_executed(first, poses)
    np.testing.assert_array_equal(stream.boundary_poses(), poses[:1])
    assert torch.equal(stream._clip, first)


def test_invalid_chunk_length_preserves_history():
    stream = ContiguousStreamContext(action_chunk=24, max_context_chunks=1)
    with pytest.raises(ValueError, match="expected 21"):
        stream.append_executed(torch.ones(1, 3, 24, 1, 1))
    assert stream.n_raws == 0
    stream.append_executed(torch.ones(1, 3, 21, 1, 1), np.ones((21, 8)))
    frames, poses = stream._clip.clone(), stream._poses.copy()
    for n in (23, 25):
        with pytest.raises(ValueError, match="expected 24"):
            stream.append_executed(torch.zeros(1, 3, n, 1, 1))
        assert torch.equal(stream._clip, frames)
        np.testing.assert_array_equal(stream._poses, poses)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_two_praxis_sessions_fit_retained_history_budget():
    # Scale down the canvas. Two 21-frame windows fit, one 45-frame
    # backing storage plus a 21-frame peer would trigger LRU eviction.
    frame_bytes = 3 * 4
    latent_bytes = 2 * 2
    session_bytes = 21 * frame_bytes + latent_bytes
    cache = RealtimeSessionCache(max_bytes=60 * frame_bytes + 2 * latent_bytes)
    for step in range(4):
        for key in ("action/a", "action/b"):
            req = SimpleNamespace(
                realtime_session_id=key, extra={"action_session": True}
            )
            cache.attach(req)
            state = req.session.get_or_create_state(PraxisState)
            if step == 0:
                state.episode = SimpleNamespace(
                    session=SimpleNamespace(
                        stream=ContiguousStreamContext(
                            action_chunk=24, max_context_chunks=1
                        ),
                        _boundary_latents=[
                            torch.zeros(1, device="cuda", dtype=torch.bfloat16)
                            for _ in range(2)
                        ],
                    )
                )
            else:
                assert state.episode is not None
            stream = state.episode.session.stream
            n = 21 if step == 0 else 24
            stream.append_executed(
                torch.zeros(1, 3, n, 1, 1, device="cuda", dtype=torch.float32)
            )
            cache.commit_actions([req])
    for key in ("action/a", "action/b"):
        req = SimpleNamespace(realtime_session_id=key, extra={"action_session": True})
        cache.attach(req)
        assert req.session.resident_bytes() == session_bytes
