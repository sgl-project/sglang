"""The CUDA-graph captured GDN extend (linear/gdn_prefill_graph.py) against the
eager GDNAttnBackend.forward_extend.

One bucket is captured once, then replayed for batches of different shapes:
several sequences, cached prefixes, padding past the batch, chunk-aligned and
unaligned prefix-cache snapshots, and a batch without tracking. Each replay must
match the eager path bit for bit on the output, the conv / SSM state pools and
the track slots, for FP32 and BF16 SSM states. Building the eager metadata of a
tracked batch must not sync the host.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.linear.gdn_backend import (
    GDNAttnBackend,
    GDNKernelDispatcher,
)
from sglang.srt.layers.attention.linear.gdn_prefill_graph import (
    GDNPrefillGraphMetadata,
)
from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace
from sglang.srt.mem_cache.kv.decl import STATE_PART
from sglang.srt.mem_cache.kv.router import KVLayerRouter
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

HEADS, V_HEADS, HEAD_DIM, CONV = 2, 4, 128, 4
DIM = (2 * HEADS + V_HEADS) * HEAD_DIM
BUCKET, MAX_SEQS = 512, 16
NUM_SLOTS = 48
CHUNK = 64


def _layer():
    g = torch.Generator(device="cuda").manual_seed(7)

    def randn(*shape, dtype=torch.bfloat16, scale=0.2):
        return (torch.randn(*shape, generator=g, device="cuda") * scale).to(dtype)

    return SimpleNamespace(
        layer_id=0,
        num_q_heads=HEADS,
        num_k_heads=HEADS,
        num_v_heads=V_HEADS,
        head_q_dim=HEAD_DIM,
        head_k_dim=HEAD_DIM,
        head_v_dim=HEAD_DIM,
        q_dim=HEADS * HEAD_DIM,
        k_dim=HEADS * HEAD_DIM,
        v_dim=V_HEADS * HEAD_DIM,
        conv_weights=randn(DIM, CONV),
        bias=None,
        activation="silu",
        A_log=randn(V_HEADS, dtype=torch.float32),
        dt_bias=randn(V_HEADS, dtype=torch.float32),
    )


def _backend(conv_pool, ssm_pool):
    """The production backend on test pools: slot of request i is i + 1."""
    backend = GDNAttnBackend.__new__(GDNAttnBackend)
    backend.state_pool = None
    cache = SimpleNamespace(conv=[conv_pool], temporal=ssm_pool)
    backend.req_to_token_pool = SimpleNamespace(
        get_mamba_indices=lambda req_pool_indices: (req_pool_indices + 1).to(
            torch.int32
        ),
    )
    backend._state_ids = IdSpace(key=("state", None))
    pool = SimpleNamespace(layer_transfer_counter=None, start_layer=0)
    pool.layer_router = KVLayerRouter.from_layer_maps(pool, (), owner="full")
    pool.layer_router.bind_part(
        sub_pool="state",
        part=STATE_PART,
        view=SimpleNamespace(mamba2_layer_cache=lambda layer_id: cache),
        indices={0: 0},
    )
    backend.token_to_kv_pool = pool
    backend.device = torch.device("cuda")
    backend._mamba_chunk_size = CHUNK
    backend.conv_states_shape = conv_pool.shape
    backend.accept_count = None
    backend.prefill_graph_metadata = None
    backend.kernel_dispatcher = GDNKernelDispatcher(
        LinearAttnKernelBackend.TRITON,
        LinearAttnKernelBackend.TRITON,
        LinearAttnKernelBackend.TRITON,
    )
    return backend


def _batch(extend_lens, prefix_lens, track=None):
    """A ForwardBatch stand-in. ``track[row] = tracked length`` (from the
    prefix) marks prefix-cache snapshot rows; their track slots follow the
    cache slots (NUM_SLOTS // 2 + row)."""
    bs = len(extend_lens)
    dev = "cuda"
    starts = [sum(extend_lens[:i]) for i in range(bs)]
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        logical_forward_mode=ForwardMode.EXTEND,
        batch_size=bs,
        _original_batch_size=None,
        req_pool_indices=torch.arange(bs, device=dev),
        extend_seq_lens=torch.tensor(extend_lens, device=dev),
        extend_prefix_lens=torch.tensor(prefix_lens, device=dev),
        extend_start_loc=torch.tensor(starts, device=dev),
        extend_seq_lens_cpu=list(extend_lens),
        extend_prefix_lens_cpu=list(prefix_lens),
        tbo_parent_token_range=None,
        multi_item_delimiter_indices=None,
        mamba_track_mask=None,
        mamba_track_indices=None,
        mamba_track_seqlens=None,
        mamba_prefill_track_mask_cpu=None,
        mamba_track_seqlens_cpu=None,
    )
    if track is not None:
        mask = [row in track for row in range(bs)]
        track_lens = [prefix_lens[r] + track.get(r, 0) for r in range(bs)]
        batch.mamba_prefill_track_mask_cpu = mask
        batch.mamba_track_seqlens_cpu = track_lens
        batch.mamba_track_mask = torch.tensor(mask, device=dev)
        batch.mamba_track_seqlens = torch.tensor(track_lens, device=dev)
        batch.mamba_track_indices = torch.arange(
            NUM_SLOTS // 2, NUM_SLOTS // 2 + bs, device=dev, dtype=torch.int32
        )

    def aligned_lens():
        lens = batch.mamba_track_seqlens - batch.extend_prefix_lens
        return (lens // CHUNK) * CHUNK

    batch.mamba_track_aligned_lens = aligned_lens
    return batch


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestGDNPrefillGraph(CustomTestCase):
    def _setup(self, ssm_dtype):
        self.layer = _layer()
        g = torch.Generator(device="cuda").manual_seed(11)
        self.conv_pool = (
            torch.randn(NUM_SLOTS, DIM, CONV - 1, generator=g, device="cuda") * 0.3
        ).to(torch.bfloat16)
        self.ssm_pool = (
            torch.randn(
                NUM_SLOTS, V_HEADS, HEAD_DIM, HEAD_DIM, generator=g, device="cuda"
            )
            * 0.05
        ).to(ssm_dtype)
        self.backend = _backend(self.conv_pool, self.ssm_pool)
        # Static inputs the captured graph reads.
        self.mixed = torch.zeros(BUCKET, DIM, device="cuda", dtype=torch.bfloat16)
        self.a = torch.zeros(BUCKET, V_HEADS, device="cuda", dtype=torch.bfloat16)
        self.b = torch.zeros(BUCKET, V_HEADS, device="cuda", dtype=torch.bfloat16)

    def _fill(self, meta, batch):
        with patch(
            "sglang.srt.layers.attention.linear.gdn_backend.mamba_cache_chunk_size",
            return_value=CHUNK,
        ):
            self.backend._fill_prefill_graph_metadata(
                meta=meta,
                forward_batch=batch,
                cache_indices=self.backend._prefill_graph_cache_indices(batch),
            )
        if batch.mamba_track_indices is None:
            self.assertIsNone(self.backend.state_tracking_indices)
        else:
            torch.testing.assert_close(
                self.backend.state_tracking_indices,
                batch.mamba_track_indices.to(meta.track_dst.dtype),
            )
            self.assertEqual(
                self.backend.state_tracking_indices.data_ptr(),
                meta.track_dst.data_ptr(),
            )

    def _capture(self):
        meta = GDNPrefillGraphMetadata.allocate(
            num_tokens=BUCKET,
            max_seqs_cap=MAX_SEQS,
            track=True,
            cache_index_dtype=torch.int32,
            device=torch.device("cuda"),
        )
        capture_batch = _batch([BUCKET], [0])
        self._fill(meta, capture_batch)
        snapshot = (self.conv_pool.clone(), self.ssm_pool.clone())

        def run():
            return self.backend.forward_extend(
                self.layer, capture_batch, self.mixed, self.a, self.b
            )

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            run()  # warmup: Triton compile / autotune outside the capture
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = run()
        # Warmup and capture ran on the pools; restore them.
        self.conv_pool.copy_(snapshot[0])
        self.ssm_pool.copy_(snapshot[1])
        return meta, graph, out

    def _check_replay(self, meta, graph, out, *, lens, prefixes, track, seed):
        batch = _batch(lens, prefixes, track=track)
        total = sum(batch.extend_seq_lens_cpu)
        g = torch.Generator(device="cuda").manual_seed(seed)
        # Fresh requests start from zeroed slots (the pool clears on alloc).
        for row, prefix in enumerate(batch.extend_prefix_lens_cpu):
            if prefix == 0:
                self.conv_pool[row + 1].zero_()
                self.ssm_pool[row + 1].zero_()
        # Garbage past the batch must not leak into anything.
        self.mixed.copy_(torch.randn(BUCKET, DIM, generator=g, device="cuda"))
        self.a.copy_(torch.randn(BUCKET, V_HEADS, generator=g, device="cuda"))
        self.b.copy_(torch.randn(BUCKET, V_HEADS, generator=g, device="cuda"))

        # Eager reference on cloned pools.
        ref_conv, ref_ssm = self.conv_pool.clone(), self.ssm_pool.clone()
        ref_backend = _backend(ref_conv, ref_ssm)
        ref_batch = _batch(lens, prefixes, track=track)
        ref_backend.init_forward_metadata(ref_batch)
        ref_out = ref_backend.forward_extend(
            self.layer,
            ref_batch,
            self.mixed[:total],
            self.a[:total],
            self.b[:total],
        )

        self._fill(meta, batch)
        graph.replay()
        torch.cuda.synchronize()

        self.assertTrue(torch.equal(out[:, :total], ref_out[:, :total]))
        self.assertTrue(bool((out[:, total:] == 0).all()), "padded rows not zeroed")
        self.assertTrue(torch.equal(self.conv_pool, ref_conv), "conv pool differs")
        self.assertTrue(torch.equal(self.ssm_pool, ref_ssm), "ssm pool differs")

    def test_replays_match_eager(self):
        cases = [
            # (extend lens, prefix lens, track {row: tracked length from prefix}).
            # Tracked lengths are >= one chunk and within the row's extend, as
            # the scheduler sets them; a chunk multiple snapshots the final state.
            ([37, 100, 5, 192], [0, 64, 130, 0], {1: 70, 3: 192}),
            ([BUCKET], [256], {0: 300}),
            (
                [1, 2, 3, 5, 8, 13, 21, 34, 3, 9, 1, 30, 17, 4, 64, 20],
                [0, 5, 0, 64, 0, 3, 0, 128, 0, 0, 7, 0, 0, 1, 0, 64],
                {14: 64},
            ),
            ([200, 11], [0, 0], None),
            ([1], [900], None),
        ]
        for ssm_dtype in (torch.float32, torch.bfloat16):
            self._setup(ssm_dtype)
            meta, graph, out = self._capture()
            for i, (lens, prefixes, track) in enumerate(cases):
                with self.subTest(ssm_dtype=ssm_dtype, case=i):
                    self._check_replay(
                        meta,
                        graph,
                        out,
                        lens=lens,
                        prefixes=prefixes,
                        track=track,
                        seed=100 + i,
                    )

    def test_unaligned_checkpoint_preserves_fp32_precision_in_default_mode(self):
        """Default mode must write unaligned FP32 prefix-cache checkpoints
        directly into the state pool without BF16 rounding through per-chunk h,
        for both eager extend and captured prefill CUDA graphs."""
        self._setup(torch.float32)
        meta, graph, _ = self._capture()

        # Two sequences: row 0 extends 100 tokens with tracked boundary at 64
        # (chunk 1, unaligned), row 1 extends 192 tokens with tracked boundary
        # at 128 (chunk 2, unaligned) and row 2 is untracked.
        lens, prefixes, track = [100, 192, 70], [0, 64, 0], {0: 70, 1: 130}
        total = sum(lens)
        g = torch.Generator(device="cuda").manual_seed(41351)
        self.mixed.copy_(torch.randn(BUCKET, DIM, generator=g, device="cuda"))
        self.a.copy_(torch.randn(BUCKET, V_HEADS, generator=g, device="cuda"))
        self.b.copy_(torch.randn(BUCKET, V_HEADS, generator=g, device="cuda"))
        for row, prefix in enumerate(prefixes):
            if prefix == 0:
                self.conv_pool[row + 1].zero_()
                self.ssm_pool[row + 1].zero_()

        init_conv, init_ssm = self.conv_pool.clone(), self.ssm_pool.clone()

        # Truncated reference: run row 0 for its exact 64-token prefix and row 1
        # for its exact 128-token prefix so their final FP32 states sit in slots 1 and 2.
        trunc_conv, trunc_ssm = init_conv.clone(), init_ssm.clone()
        trunc_backend = _backend(trunc_conv, trunc_ssm)
        trunc_batch = _batch([64, 128], [0, 64], track=None)
        trunc_mixed = torch.cat([self.mixed[:64], self.mixed[100 : 100 + 128]], dim=0)
        trunc_a = torch.cat([self.a[:64], self.a[100 : 100 + 128]], dim=0)
        trunc_b = torch.cat([self.b[:64], self.b[100 : 100 + 128]], dim=0)
        trunc_backend.init_forward_metadata(trunc_batch)
        trunc_backend.forward_extend(
            self.layer, trunc_batch, trunc_mixed, trunc_a, trunc_b
        )

        # Eager unaligned tracking in default (non-batch-invariant) mode.
        eager_conv, eager_ssm = init_conv.clone(), init_ssm.clone()
        eager_backend = _backend(eager_conv, eager_ssm)
        eager_batch = _batch(lens, prefixes, track=track)
        eager_backend.init_forward_metadata(eager_batch)
        eager_backend.forward_extend(
            self.layer,
            eager_batch,
            self.mixed[:total],
            self.a[:total],
            self.b[:total],
        )

        # Captured CUDA-graph unaligned tracking in default mode.
        graph_batch = _batch(lens, prefixes, track=track)
        self._fill(meta, graph_batch)
        graph.replay()
        torch.cuda.synchronize()

        for row in (0, 1):
            track_slot = NUM_SLOTS // 2 + row
            ref_fp32 = trunc_ssm[row + 1]
            eager_ckpt = eager_ssm[track_slot]
            graph_ckpt = self.ssm_pool[track_slot]
            self.assertTrue(
                torch.equal(eager_ckpt, ref_fp32),
                f"eager FP32 checkpoint mismatch on row {row}: "
                f"max_abs={(eager_ckpt - ref_fp32).abs().max().item()}",
            )
            self.assertTrue(
                torch.equal(graph_ckpt, ref_fp32),
                f"graph FP32 checkpoint mismatch on row {row}: "
                f"max_abs={(graph_ckpt - ref_fp32).abs().max().item()}",
            )
            # Confirm the checkpoint actually preserves precision beyond BF16.
            self.assertFalse(
                torch.equal(eager_ckpt, eager_ckpt.to(torch.bfloat16).float())
            )
        # Untracked row 2 must leave its track slot untouched.
        self.assertTrue(
            torch.equal(eager_ssm[NUM_SLOTS // 2 + 2], init_ssm[NUM_SLOTS // 2 + 2])
        )
        self.assertTrue(
            torch.equal(self.ssm_pool[NUM_SLOTS // 2 + 2], init_ssm[NUM_SLOTS // 2 + 2])
        )

    def test_direct_pool_track_preserves_envelope_strided_pool(self):
        """Direct-pool FP32 tracking must honor stride(0) on non-contiguous
        envelope-strided state pools without mutating interstitial or untracked rows."""
        self._setup(torch.float32)
        envelope = torch.randn(
            NUM_SLOTS * 2,
            V_HEADS,
            HEAD_DIM,
            HEAD_DIM,
            device="cuda",
            dtype=torch.float32,
        )
        strided_ssm = envelope[::2]
        self.assertFalse(strided_ssm.is_contiguous())
        strided_ssm.copy_(self.ssm_pool)
        sentinel_odd = envelope[1::2].clone()

        lens, prefixes, track = [100, 128], [0, 0], {0: 70, 1: 128}
        total = sum(lens)
        g = torch.Generator(device="cuda").manual_seed(41352)
        mixed = torch.randn(
            total, DIM, generator=g, device="cuda", dtype=torch.bfloat16
        )
        a = torch.randn(
            total, V_HEADS, generator=g, device="cuda", dtype=torch.bfloat16
        )
        b = torch.randn(
            total, V_HEADS, generator=g, device="cuda", dtype=torch.bfloat16
        )

        ref_conv, ref_ssm = self.conv_pool.clone(), self.ssm_pool.clone()
        ref_backend = _backend(ref_conv, ref_ssm)
        ref_batch = _batch(lens, prefixes, track=track)
        ref_backend.init_forward_metadata(ref_batch)
        ref_out = ref_backend.forward_extend(self.layer, ref_batch, mixed, a, b)

        strided_conv = self.conv_pool.clone()
        strided_backend = _backend(strided_conv, strided_ssm)
        strided_batch = _batch(lens, prefixes, track=track)
        strided_backend.init_forward_metadata(strided_batch)
        strided_out = strided_backend.forward_extend(
            self.layer, strided_batch, mixed, a, b
        )

        self.assertTrue(torch.equal(strided_out, ref_out))
        self.assertTrue(torch.equal(strided_ssm, ref_ssm))
        self.assertTrue(torch.equal(envelope[1::2], sentinel_odd))

    def test_eager_metadata_with_tracking_does_not_sync(self):
        """Prefill metadata is built while the previous forward still runs; a host
        sync there holds the scheduler until that forward ends."""
        self._setup(torch.float32)
        override = get_context().override_server_args(_mamba_cache_chunk_size=CHUNK)
        override.install()
        self.addCleanup(override.restore)
        extend_kernel = self.backend.kernel_dispatcher.extend_kernel
        # Row 0 snapshots mid-chunk, row 1 on a chunk boundary, row 2 untracked.
        lens, prefixes, track = [200, 70, 33], [0, 64, 0], {0: 130, 1: 64}
        for uses_checkpoints in (False, True):
            with self.subTest(uses_checkpoints=uses_checkpoints):
                batch = _batch(lens, prefixes, track=track)
                torch.cuda.synchronize()
                with patch.object(
                    extend_kernel, "uses_state_checkpoints", uses_checkpoints
                ):
                    torch.cuda.set_sync_debug_mode("error")
                    try:
                        self.backend.init_forward_metadata(batch)
                    finally:
                        torch.cuda.set_sync_debug_mode("default")


if __name__ == "__main__":
    unittest.main()
