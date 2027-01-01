"""Sequence-length buckets for the partition count of aiter paged_attention_ragged decode.

``AiterAttnBackend`` launches the kernel with fewer partitions for batches of short
requests, and launches a few long requests apart from the short ones, through one
decode graph per variant and a matching choice in eager mode.
Partitions past a request's length exit early, so any count that covers the longest
request gives the same output; a count that does not drops KV silently.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.kv.router import PlainPoolRouter
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

_RUNNABLE = is_hip()
if _RUNNABLE:
    from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
    from sglang.srt.layers.attention.aiter_backend import (
        _AITER_PARTITION_SIZE_ROCM,
        AiterAttnBackend,
    )
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.model_executor.runner_utils.capture_mode import (
        _set_capture_attention_variant,
    )

_DEVICE = "cuda"
_NUM_Q_HEADS = 32
_NUM_KV_HEADS = 8
_HEAD_DIM = 128


def _make_backend(context_len=131072, **flags):
    backend = object.__new__(AiterAttnBackend)
    backend.use_mla = flags.get("use_mla", False)
    backend.use_triton_unified_attention = flags.get("unified", False)
    backend.kv_cache_is_vectorized_5d = flags.get("vec5d", False)
    backend.max_kv_len = context_len
    backend.max_num_partitions = -(-context_len // _AITER_PARTITION_SIZE_ROCM)
    backend._decode_partition_buckets = backend._build_decode_partition_buckets()
    with patch(
        "sglang.srt.layers.attention.aiter_backend.get_exec",
        return_value=SimpleNamespace(
            overlap=SimpleNamespace(
                enable_two_batch_overlap=flags.get("two_batch_overlap", False)
            )
        ),
    ):
        backend._decode_graph_variants = backend._build_decode_graph_variants()
    return backend


def _layer():
    return SimpleNamespace(
        layer_id=0,
        tp_q_head_num=_NUM_Q_HEADS,
        tp_k_head_num=_NUM_KV_HEADS,
        tp_v_head_num=_NUM_KV_HEADS,
        qk_head_dim=_HEAD_DIM,
        v_head_dim=_HEAD_DIM,
        k_scale=None,
        v_scale=None,
        sliding_window_size=-1,
        logit_cap=0.0,
        scaling=_HEAD_DIM**-0.5,
    )


def _variants(backend, mode=None, width=1):
    return backend.get_decode_graph_variants(mode or ForwardMode.DECODE, width)


@unittest.skipUnless(_RUNNABLE, "requires HIP with AITER")
class TestDecodePartitionBucketTable(CustomTestCase):
    def test_bucket_table(self):
        self.assertEqual(
            _make_backend(131072)._decode_partition_buckets,
            (("p16", 4096, 16), ("p128", 32768, 128), ("pmax", 131072, 512)),
        )
        self.assertEqual(
            _make_backend(40960)._decode_partition_buckets,
            (("p16", 4096, 16), ("pmax", 40960, 160)),
        )
        # No variants: too few partitions, other decode kernels, other modes, switch off.
        backends = [_make_backend(16384)] + [
            _make_backend(**{flag: True}) for flag in ("use_mla", "unified", "vec5d")
        ]
        with envs.SGLANG_AITER_DECODE_PARTITION_BUCKETS.override(False):
            backends.append(_make_backend())
        for backend in backends:
            self.assertIsNone(_variants(backend))
        for mode, width in (
            (ForwardMode.TARGET_VERIFY, 1),
            (ForwardMode.DLLM_EXTEND, 1),
            (ForwardMode.DECODE, 2),
        ):
            self.assertIsNone(_variants(_make_backend(), mode, width))

    def test_boundaries(self):
        backend = _make_backend()
        variants = _variants(backend)
        self.assertEqual(
            variants.capture_labels,
            ("p16", "p128", "split1", "split4", "split16", "pmax"),
        )
        for max_len, label in (
            (1, "p16"),
            (4096, "p16"),
            (4097, "p128"),
            (32768, "p128"),
            (32769, "split1"),
        ):
            batch = SimpleNamespace(seq_lens_cpu=torch.tensor([1, max_len, 7]))
            self.assertEqual(variants.select(batch), label, max_len)
        # Without a usable host copy of seq_lens, fall back to the full count.
        for seq_lens_cpu in (
            None,
            torch.tensor([]),
            torch.tensor([10], device=_DEVICE),
        ):
            self.assertEqual(
                variants.select(SimpleNamespace(seq_lens_cpu=seq_lens_cpu)), "pmax"
            )
        # A long request is launched apart when the others fit the first bucket.
        for lens, label in (
            ([4096, 40000, 1], "split1"),
            ([4097, 40000, 1], "split4"),
            ([40000] * 4 + [4096] * 60, "split4"),
            ([40000] * 5 + [1] * 59, "split16"),
            ([40000] * 17 + [1] * 47, "pmax"),
        ):
            for padding in (0, 100):
                batch = SimpleNamespace(seq_lens_cpu=torch.tensor(lens + [1] * padding))
                self.assertEqual(variants.select(batch), label, lens)
        with envs.SGLANG_AITER_DECODE_SPLIT_LONG_ROWS.override(False):
            self.assertEqual(_make_backend()._decode_graph_variants.splits, ())
        self.assertEqual(
            _make_backend(two_batch_overlap=True)._decode_graph_variants.splits, ()
        )


class _FakeKVPool:
    def __init__(self, k_cache, v_cache):
        self.kv = (k_cache, v_cache)
        self.start_layer = 0
        self.layer_transfer_counter = None
        self.layer_router = PlainPoolRouter(self, "full")

    def get_kv_buffer(self, _layer_id):
        return self.kv


@unittest.skipUnless(_RUNNABLE, "requires HIP with AITER")
class TestDecodePartitionBucketMetadata(CustomTestCase):
    """Eager and capture metadata, then the real kernel through forward_decode."""

    def setUp(self):
        torch.manual_seed(0)

    def tearDown(self):
        _set_capture_attention_variant(None)

    def _make_runnable_backend(self, seq_lens, kv_dtype):
        bs, max_len = len(seq_lens), max(seq_lens)
        backend = _make_backend()
        backend.use_sliding_window_kv_pool = False
        backend.decode_uses_page_table = False
        backend._kv_indices_scratch = None
        backend.kv_indptr = torch.zeros(bs + 1, dtype=torch.int32, device=_DEVICE)
        backend.kv_last_page_len = torch.ones(bs, dtype=torch.int32, device=_DEVICE)
        backend.decode_row_order = torch.zeros(bs, dtype=torch.int64, device=_DEVICE)
        # Each request's KV is scattered so that reading past its range is wrong.
        slots = torch.randperm(sum(seq_lens), device=_DEVICE).to(torch.int32)
        backend.req_to_token = torch.zeros(
            bs, max_len, dtype=torch.int32, device=_DEVICE
        )
        for i, chunk in enumerate(slots.split(seq_lens)):
            backend.req_to_token[i, : len(chunk)] = chunk
        k, v = torch.randn(2, len(slots), _NUM_KV_HEADS, _HEAD_DIM, device=_DEVICE).to(
            kv_dtype
        )
        backend.kv_cache_dtype = kv_dtype
        backend.token_to_kv_pool = _FakeKVPool(k, v)
        backend.input_dtype = torch.bfloat16
        backend.k_scale = backend.v_scale = torch.ones(1, device=_DEVICE)
        rows = bs * _NUM_Q_HEADS * backend.max_num_partitions
        backend.workspace_buffer = torch.empty(
            rows * (_HEAD_DIM + 2) * 4, dtype=torch.uint8, device=_DEVICE
        )
        return backend

    def _forward_batch(self, seq_lens, spec_info=None):
        lens = torch.tensor(seq_lens, dtype=torch.int32)
        return SimpleNamespace(
            batch_size=len(seq_lens),
            forward_mode=ForwardMode.DECODE,
            spec_info=spec_info,
            seq_lens=lens.to(_DEVICE),
            seq_lens_cpu=lens,
            seq_lens_sum=int(lens.sum()),
            req_pool_indices=torch.arange(len(seq_lens), device=_DEVICE),
        )

    def _decode(self, backend, forward_batch, num_partitions, q=None):
        backend.forward_metadata.decode_num_partitions = num_partitions
        if q is None:
            gen = torch.Generator(_DEVICE).manual_seed(1)
            q = torch.randn(
                forward_batch.batch_size,
                _NUM_Q_HEADS * _HEAD_DIM,
                device=_DEVICE,
                dtype=torch.bfloat16,
                generator=gen,
            )
        return backend.forward_decode(
            q, None, None, _layer(), forward_batch, save_kv_cache=False
        )

    def test_eager_decode_matches_max_partitions(self):
        cases = (
            ([1, 4095, 4096], 16),
            ([4097, 1], 128),
            ([32768, 300, 4097], 128),
        )
        for kv_dtype in (torch.bfloat16, fp8_dtype):
            for seq_lens, expected in cases:
                with self.subTest(kv_dtype=str(kv_dtype), max_len=max(seq_lens)):
                    backend = self._make_runnable_backend(seq_lens, kv_dtype)
                    forward_batch = self._forward_batch(seq_lens)
                    backend.init_forward_metadata(forward_batch)
                    num_partitions = backend.forward_metadata.decode_num_partitions
                    self.assertEqual(num_partitions, expected)
                    out = self._decode(backend, forward_batch, num_partitions)
                    ref = self._decode(backend, forward_batch, None)
                    self.assertTrue(torch.equal(out, ref))

    def test_eager_split_matches_one_launch(self):
        cases = (
            ([5, 32769, 300], "split1"),
            ([4096, 5000, 1, 40000, 257], "split4"),
            ([40000, 5000], "split4"),
            ([300, 5000] * 5 + [40000] + [7] * 9, "split16"),
        )
        for kv_dtype in (torch.bfloat16, fp8_dtype):
            for seq_lens, label in cases:
                with self.subTest(kv_dtype=str(kv_dtype), seq_lens=seq_lens):
                    backend = self._make_runnable_backend(seq_lens, kv_dtype)
                    forward_batch = self._forward_batch(seq_lens)
                    self.assertEqual(
                        backend._decode_graph_variants.select(forward_batch), label
                    )
                    backend.init_forward_metadata(forward_batch)
                    self.assertIsNotNone(backend.forward_metadata.decode_row_order)
                    out = self._decode(backend, forward_batch, 512)
                    with envs.SGLANG_AITER_DECODE_SPLIT_LONG_ROWS.override(False):
                        backend._decode_graph_variants = (
                            _make_backend()._decode_graph_variants
                        )
                    backend.init_forward_metadata(forward_batch)
                    self.assertIsNone(backend.forward_metadata.decode_row_order)
                    ref = self._decode(backend, forward_batch, 512)
                    self.assertTrue(torch.equal(out, ref))

    def test_too_few_partitions_drop_kv(self):
        # Too few partitions must change the output.
        seq_lens = [4097, 100]
        backend = self._make_runnable_backend(seq_lens, torch.bfloat16)
        forward_batch = self._forward_batch(seq_lens)
        backend.init_forward_metadata(forward_batch)
        out = self._decode(backend, forward_batch, 16)
        ref = self._decode(backend, forward_batch, None)
        self.assertFalse(torch.equal(out[0], ref[0]))

    def test_eager_speculative_decode_keeps_max_partitions(self):
        seq_lens = [10, 20]
        backend = self._make_runnable_backend(seq_lens, torch.bfloat16)
        spec_info = SimpleNamespace(
            kv_indptr=torch.tensor([0, 10, 30], dtype=torch.int32, device=_DEVICE),
            kv_indices=torch.arange(30, dtype=torch.int32, device=_DEVICE),
        )
        backend.init_forward_metadata(self._forward_batch(seq_lens, spec_info))
        self.assertIsNone(backend.forward_metadata.decode_num_partitions)

    def test_capture_uses_the_variant_partitions(self):
        backend = _make_backend()
        backend.use_sliding_window_kv_pool = False

        def apply_cuda_graph_metadata(**_kwargs):
            backend.forward_metadata = SimpleNamespace(decode_num_partitions=None)

        backend._apply_cuda_graph_metadata = apply_cuda_graph_metadata
        forward_batch = self._forward_batch([1, 1])
        for label, expected in (
            ("p16", 16),
            ("p128", 128),
            ("pmax", 512),
            (None, None),
        ):
            _set_capture_attention_variant(label)
            backend.init_forward_metadata_out_graph(forward_batch, in_capture=True)
            self.assertEqual(
                backend.forward_metadata.decode_num_partitions, expected, label
            )
        _set_capture_attention_variant("p16")
        backend.init_forward_metadata_out_graph(forward_batch)
        self.assertIsNone(backend.forward_metadata.decode_num_partitions)
        _set_capture_attention_variant("dense")
        with self.assertRaises(ValueError):
            backend.init_forward_metadata_out_graph(forward_batch, in_capture=True)

    def test_bucket_graphs_replay_like_eager(self):
        # The partition count is a launch argument baked in at capture; replay
        # rebuilds only the KV tables, so a graph serves only its own bucket.
        bs = 2
        backend = self._make_runnable_backend([32769, 32769], torch.bfloat16)
        backend.page_size = 1
        backend.cuda_graph_kv_indices = torch.zeros(
            bs * 32769, dtype=torch.int32, device=_DEVICE
        )
        variants = _variants(backend)
        seq_lens = torch.ones(bs, dtype=torch.int32, device=_DEVICE)
        q = torch.zeros(
            bs, _NUM_Q_HEADS * _HEAD_DIM, dtype=torch.bfloat16, device=_DEVICE
        )
        layer = _layer()

        def batch(lens):
            return SimpleNamespace(
                batch_size=bs,
                forward_mode=ForwardMode.DECODE,
                spec_info=None,
                seq_lens=seq_lens,
                seq_lens_cpu=lens,
                seq_lens_sum=int(lens.sum()),
                req_pool_indices=torch.arange(bs, device=_DEVICE),
            )

        def decode(forward_batch):
            return backend.forward_decode(
                q, None, None, layer, forward_batch, save_kv_cache=False
            )

        graphs, outputs, captured_partitions, pool = {}, {}, {}, None
        for label in variants.capture_labels:
            _set_capture_attention_variant(label)
            forward_batch = batch(torch.ones(bs, dtype=torch.int32))
            backend.init_forward_metadata_out_graph(forward_batch, in_capture=True)
            captured_partitions[label] = backend.forward_metadata.decode_num_partitions
            decode(forward_batch)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                outputs[label] = decode(forward_batch)
            graphs[label], pool = graph, graph.pool()
        _set_capture_attention_variant(None)
        self.assertEqual(
            captured_partitions,
            {
                "p16": 16,
                "p128": 128,
                "split1": 512,
                "split4": 512,
                "split16": 512,
                "pmax": 512,
            },
        )

        def eager_then_replay(max_len, label, flip=False):
            lens = torch.tensor([max_len, 5], dtype=torch.int32)
            if flip:
                lens = lens.flip(0)
            q.normal_()
            # Eager decode at the full count; it shares kv_indptr, so it runs first.
            eager_batch = self._forward_batch(lens.tolist())
            variants, backend._decode_graph_variants = (
                backend._decode_graph_variants,
                None,
            )
            backend.init_forward_metadata(eager_batch)
            ref = self._decode(backend, eager_batch, None, q)
            backend._decode_graph_variants = variants
            seq_lens.copy_(lens)
            backend.init_forward_metadata_out_graph(batch(lens))
            graphs[label].replay()
            return outputs[label], ref

        for max_len, label in (
            (4096, "p16"),
            (4097, "p128"),
            (32768, "p128"),
            (32769, "split1"),
        ):
            with self.subTest(max_len=max_len):
                lens = torch.tensor([max_len, 5])
                self.assertEqual(
                    variants.select(SimpleNamespace(seq_lens_cpu=lens)), label
                )
                out, ref = eager_then_replay(max_len, label)
                self.assertTrue(torch.equal(out, ref))
        # The long request sits in the second row, so replay has to reorder.
        lens = torch.tensor([5, 32769])
        self.assertEqual(variants.select(SimpleNamespace(seq_lens_cpu=lens)), "split1")
        out, ref = eager_then_replay(32769, "split1", flip=True)
        self.assertTrue(torch.equal(out, ref))
        out, ref = eager_then_replay(4097, "p16")
        self.assertFalse(torch.equal(out[0], ref[0]))


if __name__ == "__main__":
    unittest.main()
