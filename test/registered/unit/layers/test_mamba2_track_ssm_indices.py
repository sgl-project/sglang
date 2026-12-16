"""A tracked SSM position that sits on the global chunk grid must be read from
`h`, not rebuilt: rebuilding it is numerically fine but not bit-exact, which
makes the cached state drift with the prefill batch composition.
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.hybrid_linear_attn_backend import Mamba2AttnBackend
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

CHUNK = 128


def _backend():
    backend = object.__new__(Mamba2AttnBackend)
    backend.device = "cpu"
    backend._mamba_chunk_size = CHUNK
    return backend


def _forward_batch(extend_lens, prefix_lens, track_seqlens, track_mask):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_extend=lambda: True, is_target_verify=lambda: False
        ),
        extend_seq_lens=torch.tensor(extend_lens),
        extend_prefix_lens=torch.tensor(prefix_lens),
        mamba_track_seqlens=torch.tensor(track_seqlens),
        mamba_track_mask=torch.tensor(track_mask),
        mamba_track_indices=torch.arange(100, 100 + len(extend_lens)),
        # Exercise the legacy GPU planner, not the CPU-metadata fast path.
        mamba_prefill_track_mask_cpu=None,
        mamba_track_seqlens_cpu=None,
        extend_seq_lens_cpu=None,
        extend_prefix_lens_cpu=None,
    )


def _split(extend_lens, prefix_lens, track_seqlens, track_mask):
    backend = _backend()
    cache_indices = torch.arange(len(extend_lens))
    (
        _track_chunk_idx,
        h_src,
        h_dst,
        _h_batch_src,
        _final_src,
        _final_dst,
        seq_idx,
        end_locs,
        recompute_dst,
    ) = backend._init_track_ssm_indices(
        cache_indices,
        _forward_batch(extend_lens, prefix_lens, track_seqlens, track_mask),
    )
    return h_src, h_dst, seq_idx, end_locs, recompute_dst


class TestMamba2TrackSsmIndices(unittest.TestCase):
    def test_mixed_batch_splits_without_overlap(self):
        # req0 on grid (flat 0), req1 off grid (flat 192), req2 on grid (flat 512).
        h_src, h_dst, seq_idx, end_locs, recompute_dst = _split(
            extend_lens=[192, 320, 448],
            prefix_lens=[0, 0, 0],
            track_seqlens=[150, 200, 300],
            track_mask=[True, True, True],
        )
        self.assertEqual(h_src.tolist(), [1, 6])
        self.assertEqual(h_dst.tolist(), [100, 102])
        self.assertEqual(seq_idx.tolist(), [1])
        self.assertEqual(end_locs.tolist(), [320])
        self.assertEqual(recompute_dst.tolist(), [101])
        self.assertEqual(
            sorted(h_dst.tolist() + recompute_dst.tolist()), [100, 101, 102]
        )

    def test_end_locs_are_chunk_boundaries_of_the_flat_batch(self):
        # h is indexed by flat chunk, so a read index must satisfy
        # h_src * CHUNK == the flat token the state belongs to.
        starts = [0, 192, 512]
        h_src, h_dst, seq_idx, end_locs, _recompute_dst = _split(
            extend_lens=[192, 320, 448],
            prefix_lens=[0, 0, 0],
            track_seqlens=[150, 200, 300],
            track_mask=[True, True, True],
        )
        want = {100: starts[0] + 128, 102: starts[2] + 256}
        for dst, src in zip(h_dst.tolist(), h_src.tolist()):
            self.assertEqual(src * CHUNK, want[dst])
        for i, end in zip(seq_idx.tolist(), end_locs.tolist()):
            self.assertNotEqual(end % CHUNK, 0)
            self.assertGreaterEqual(end, starts[i])


class _GuardedMask(torch.Tensor):
    fail = True
    reads: list[str] = []

    def _hit(self, op: str):
        if self.fail:
            raise AssertionError(f"host CPU mask must avoid mamba_track_mask.{op}()")
        self.reads.append(op)

    def any(self, *a, **kw):
        self._hit("any")
        return super().any(*a, **kw)

    def nonzero(self, *a, **kw):
        self._hit("nonzero")
        return super().nonzero(*a, **kw)


class TestMambaTrackMaskCpuZeroSync(unittest.TestCase):
    @staticmethod
    def _make_backend():
        from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace

        b = _backend()
        b.topk, b.state_pool = 1, None
        b.req_to_token_pool = SimpleNamespace(get_mamba_indices=lambda rows: rows)
        b._state_ids = IdSpace(key=("mamba", None))
        return b

    @staticmethod
    def _make_decode_batch(mask_cpu, mask, bs=None):
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_mode import ForwardMode

        bs = len(mask_cpu) if bs is None else bs
        z = torch.zeros(bs, dtype=torch.int64)
        return ForwardBatch(
            forward_mode=ForwardMode.DECODE,
            batch_size=bs,
            input_ids=z,
            req_pool_indices=torch.arange(bs),
            seq_lens=torch.ones(bs, dtype=torch.int64),
            seq_lens_sum=bs,
            out_cache_loc=z,
            positions=z,
            mamba_track_mask_cpu=mask_cpu,
            mamba_track_mask=mask,
        )

    def test_pad_and_forward_metadata_zero_sync(self):
        batch = self._make_decode_batch([True, False], torch.tensor([True, False]))
        runner = SimpleNamespace(
            device="cpu",
            attn_backend=SimpleNamespace(
                get_cpu_graph_seq_len_fill_value=lambda: 1,
                get_cuda_graph_seq_len_fill_value=lambda: 1,
            ),
        )
        batch._pad_inputs_to_size(runner, num_tokens=4, bs=4)
        self.assertEqual(batch.mamba_track_mask_cpu, [True, False, False, False])
        batch.mamba_track_mask_cpu = [False]
        batch._pad_inputs_to_size(runner, num_tokens=4, bs=4)
        self.assertIsNone(batch.mamba_track_mask_cpu)

        _GuardedMask.fail = True
        for mask_cpu in ([], [True, False, True], [False, False]):
            mask = torch.tensor(mask_cpu, dtype=torch.bool).as_subclass(_GuardedMask)
            meta = self._make_backend()._forward_metadata(
                self._make_decode_batch(mask_cpu, mask)
            )
            self.assertEqual(meta.has_mamba_track_mask, any(mask_cpu))
            if any(mask_cpu):
                exp = torch.tensor(
                    [i for i, t in enumerate(mask_cpu) if t], dtype=torch.int64
                )
                torch.testing.assert_close(meta.mamba_track_mask_indices, exp)
            else:
                self.assertIsNone(meta.mamba_track_mask_indices)

        _GuardedMask.fail = False
        for mask_cpu in (None, [True], [False] * 4):
            _GuardedMask.reads = []
            dev_mask = torch.tensor([True, False, True]).as_subclass(_GuardedMask)
            meta = self._make_backend()._forward_metadata(
                self._make_decode_batch(mask_cpu, dev_mask, bs=3)
            )
            self.assertEqual(_GuardedMask.reads, ["any"])
            self.assertTrue(
                meta.has_mamba_track_mask and meta.mamba_track_mask_indices is None
            )

    def test_prepare_mixed_reuses_precomputed_indices(self):
        from sglang.srt.layers.attention.mamba.mamba2_metadata import (
            ForwardMetadata,
            Mamba2Metadata,
        )
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_mode import ForwardMode

        _GuardedMask.fail = True
        batch = ForwardBatch(
            forward_mode=ForwardMode.EXTEND,
            batch_size=2,
            input_ids=torch.zeros(5, dtype=torch.int64),
            req_pool_indices=torch.arange(2),
            seq_lens=torch.tensor([3, 2]),
            seq_lens_sum=5,
            out_cache_loc=torch.zeros(5, dtype=torch.int64),
            extend_num_tokens=5,
            extend_seq_lens=torch.tensor([3, 2]),
            extend_seq_lens_cpu=[3, 2],
            extend_prefix_lens=torch.zeros(2, dtype=torch.int64),
            extend_prefix_lens_cpu=[0, 0],
            mamba_track_indices=torch.tensor([7, 9]),
            mamba_track_mask=torch.tensor([True, True]).as_subclass(_GuardedMask),
        )
        pre = torch.arange(2)
        for indices in (pre, None):
            if indices is None:
                batch.mamba_track_mask = torch.tensor([True, True])
            meta = Mamba2Metadata.prepare_mixed(
                ForwardMetadata(
                    query_start_loc=torch.tensor([0, 3, 5], dtype=torch.int32),
                    mamba_cache_indices=torch.arange(2),
                    has_mamba_track_mask=True,
                    mamba_track_mask_indices=indices,
                ),
                64,
                batch,
            )
            torch.testing.assert_close(meta.mamba_track_mask_indices, pre)
            torch.testing.assert_close(
                meta.conv_states_mask_indices, torch.tensor([7, 9])
            )


if __name__ == "__main__":
    unittest.main()
