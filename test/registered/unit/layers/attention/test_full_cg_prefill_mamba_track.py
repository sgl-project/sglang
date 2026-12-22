import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    MambaAttnBackendBase,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class _FullCGLinearBackend(MambaAttnBackendBase):
    supports_full_prefill_cuda_graph = True

    def __init__(self, device: torch.device, conv_window: int = 3):
        self.device = device
        self.conv_states_shape = (4, conv_window)
        self.req_to_token_pool = SimpleNamespace(get_mamba_indices=lambda idx: idx)
        self._translate_mamba_indices = lambda idx: idx
        self.full_cg_prefill_metadata = None
        self.forward_metadata = None


def _make_batch(
    device: torch.device,
    *,
    req_slots: int,
    extend_seq_lens: list[int],
    extend_prefix_lens: list[int],
    mamba_track_mask: list[bool] | None,
    mamba_track_indices: list[int] | None,
    mamba_track_seqlens: list[int] | None,
):
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        batch_size=req_slots,
        req_pool_indices=torch.arange(
            1, req_slots + 1, dtype=torch.int64, device=device
        ),
        extend_seq_lens=torch.tensor(extend_seq_lens, dtype=torch.int32, device=device),
        extend_prefix_lens=torch.tensor(
            extend_prefix_lens, dtype=torch.int64, device=device
        ),
        mamba_track_mask=(
            None
            if mamba_track_mask is None
            else torch.tensor(mamba_track_mask, dtype=torch.bool, device=device)
        ),
        mamba_track_indices=(
            None
            if mamba_track_indices is None
            else torch.tensor(mamba_track_indices, dtype=torch.int64, device=device)
        ),
        mamba_track_seqlens=(
            None
            if mamba_track_seqlens is None
            else torch.tensor(mamba_track_seqlens, dtype=torch.int64, device=device)
        ),
    )


class TestFullCGPrefillMambaTrack(CustomTestCase):
    """Full prefill CUDA graph conv-state tracking must keep its scatter indices
    aliased to the static ``mamba_track_indices`` buffer refilled on every replay.
    """

    def _run_capture_and_replays(self, device: torch.device, use_cuda_graph: bool):
        req_slots, conv_window, dim, num_slots = 4, 3, 4, 16
        backend = _FullCGLinearBackend(device, conv_window=conv_window)
        conv_states = torch.zeros(
            (num_slots, conv_window, dim), dtype=torch.float32, device=device
        )
        static_inputs = torch.arange(
            1, 1 + 16 * dim, dtype=torch.float32, device=device
        ).view(16, dim)

        capture_batch = _make_batch(
            device,
            req_slots=req_slots,
            extend_seq_lens=[4, 4, 0, 0],
            extend_prefix_lens=[0, 0, 0, 0],
            mamba_track_mask=[False, False, False, False],
            mamba_track_indices=[0, 0, 0, 0],
            mamba_track_seqlens=[0, 0, 0, 0],
        )

        with patch(
            "sglang.srt.layers.attention.hybrid_linear_attn_backend.mamba_cache_chunk_size",
            return_value=4,
        ):
            backend.init_forward_metadata_out_graph(capture_batch, in_capture=True)
            md = backend.full_cg_prefill_metadata
            self.assertIs(md.conv_states_mask_indices, md.mamba_track_indices)
            self.assertEqual(
                md.conv_states_mask_indices.data_ptr(),
                md.mamba_track_indices.data_ptr(),
            )

            graph = None
            if use_cuda_graph:
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    backend.track_conv_states_extend(
                        capture_batch, static_inputs, conv_states
                    )
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    backend.track_conv_states_extend(
                        capture_batch, static_inputs, conv_states
                    )
            else:
                backend.track_conv_states_extend(
                    capture_batch, static_inputs, conv_states
                )

            # Still aliased after capture / first forward.
            self.assertIs(md.conv_states_mask_indices, md.mamba_track_indices)

            # Replay 1: req 0 tracked to slot 5 (chunk boundary at token 4 -> window [1, 2, 3]),
            # req 1 untracked (candidate slot 7 must remain untouched).
            conv_states.zero_()
            replay1 = _make_batch(
                device,
                req_slots=req_slots,
                extend_seq_lens=[6, 4, 0, 0],
                extend_prefix_lens=[0, 0, 0, 0],
                mamba_track_mask=[True, False],
                mamba_track_indices=[5, 7],
                mamba_track_seqlens=[6, 4],
            )
            backend.init_forward_metadata_out_graph(replay1, in_capture=False)
            if use_cuda_graph:
                graph.replay()
                torch.cuda.synchronize()
            else:
                backend.track_conv_states_extend(replay1, static_inputs, conv_states)

            self.assertTrue(torch.equal(conv_states[5], static_inputs[1:4]))
            self.assertTrue(torch.all(conv_states[7] == 0))

            # Replay 2: different live slots (3 and 6); slot 5 from replay 1 stays intact.
            replay2 = _make_batch(
                device,
                req_slots=req_slots,
                extend_seq_lens=[5, 8, 0, 0],
                extend_prefix_lens=[0, 0, 0, 0],
                mamba_track_mask=[True, True],
                mamba_track_indices=[3, 6],
                mamba_track_seqlens=[5, 8],
            )
            backend.init_forward_metadata_out_graph(replay2, in_capture=False)
            if use_cuda_graph:
                graph.replay()
                torch.cuda.synchronize()
            else:
                backend.track_conv_states_extend(replay2, static_inputs, conv_states)

            # req 0: start=0, aligned=4 -> window [1, 2, 3] into slot 3
            # req 1: start=5, aligned=8 -> window [10, 11, 12] into slot 6
            self.assertTrue(torch.equal(conv_states[3], static_inputs[1:4]))
            self.assertTrue(torch.equal(conv_states[6], static_inputs[10:13]))
            self.assertTrue(torch.equal(conv_states[5], static_inputs[1:4]))
            self.assertTrue(torch.all(conv_states[7] == 0))

    def test_full_cg_prefill_conv_track_updates_live_slots_across_replays(self):
        self._run_capture_and_replays(torch.device("cpu"), use_cuda_graph=False)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_full_cg_prefill_conv_track_cuda_graph_replay(self):
        self._run_capture_and_replays(torch.device("cuda"), use_cuda_graph=True)

    def test_full_cg_prefill_track_handles_missing_track_fields(self):
        device = torch.device("cpu")
        req_slots = 4
        backend = _FullCGLinearBackend(device, conv_window=3)

        capture_batch = _make_batch(
            device,
            req_slots=req_slots,
            extend_seq_lens=[4, 4, 0, 0],
            extend_prefix_lens=[0, 0, 0, 0],
            mamba_track_mask=[True, False, False, False],
            mamba_track_indices=[5, 0, 0, 0],
            mamba_track_seqlens=[4, 0, 0, 0],
        )

        with patch(
            "sglang.srt.layers.attention.hybrid_linear_attn_backend.mamba_cache_chunk_size",
            return_value=4,
        ):
            backend.init_forward_metadata_out_graph(capture_batch, in_capture=True)
            md = backend.full_cg_prefill_metadata
            self.assertEqual(md.mamba_track_indices[0].item(), 5)

            for mask, indices, seqlens in (
                (None, None, None),
                ([True, False], [9, 10], None),
                ([True, False], None, [4, 4]),
            ):
                with self.subTest(
                    has_mask=mask is not None,
                    has_indices=indices is not None,
                    has_seqlens=seqlens is not None,
                ):
                    replay = _make_batch(
                        device,
                        req_slots=req_slots,
                        extend_seq_lens=[1, 1, 0, 0],
                        extend_prefix_lens=[8, 8, 0, 0],
                        mamba_track_mask=mask,
                        mamba_track_indices=indices,
                        mamba_track_seqlens=seqlens,
                    )
                    backend.init_forward_metadata_out_graph(replay, in_capture=False)
                    self.assertTrue(torch.all(md.mamba_track_indices == 0))
                    self.assertTrue(torch.all(md.conv_states_mask_indices == 0))
                    self.assertTrue(torch.all(md.track_conv_indices == 0))

    def test_full_cg_prefill_track_zero_extend_lens_non_negative_conv_indices(self):
        device = torch.device("cpu")
        req_slots = 4
        backend = _FullCGLinearBackend(device, conv_window=3)

        zero_batch = _make_batch(
            device,
            req_slots=req_slots,
            extend_seq_lens=[0, 0, 0, 0],
            extend_prefix_lens=[0, 0, 0, 0],
            mamba_track_mask=[False, False, False, False],
            mamba_track_indices=[0, 0, 0, 0],
            mamba_track_seqlens=[0, 0, 0, 0],
        )

        with patch(
            "sglang.srt.layers.attention.hybrid_linear_attn_backend.mamba_cache_chunk_size",
            return_value=4,
        ):
            backend.init_forward_metadata_out_graph(zero_batch, in_capture=True)
            md = backend.full_cg_prefill_metadata
            self.assertGreaterEqual(int(md.track_conv_indices.min().item()), 0)
            self.assertTrue(torch.all(md.track_conv_indices == 0))


if __name__ == "__main__":
    unittest.main()
