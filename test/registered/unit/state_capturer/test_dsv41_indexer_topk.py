"""Unit tests for DeepSeek-V4.1 indexer top-k layer mapping, slot translation, and SGIT codec."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import zstandard

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_CODEC_PATH = (
    Path(__file__).resolve().parents[4]
    / "python/sglang/srt/state_capturer/indexer_topk_codec.py"
)
_SPEC = importlib.util.spec_from_file_location("indexer_topk_codec", _CODEC_PATH)
_CODEC = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _CODEC
_SPEC.loader.exec_module(_CODEC)


class TestDSV41IndexerTopkCodec(unittest.TestCase):
    def test_empty_and_partial_rows_roundtrip(self):
        enc = _CODEC.IndexerTopkEncoder(_CODEC.ZSTD)
        empty = np.empty((0, 8, 512), dtype=np.int32)
        payload = enc.encode(empty)
        self.assertTrue(_CODEC.is_zstd_indexer_topk(payload))
        decoded = _CODEC.decode_indexer_topk(payload)
        self.assertEqual(decoded.shape, (0, 8, 512))

        rows = np.full((130, 8, 512), -1, dtype=np.int32)
        rng = np.random.default_rng(7)
        for t in range(130):
            for l_idx in range(8):
                ratio = 2 if l_idx < 4 else 1
                vis = (t + 1) // ratio
                k = min(512, vis)
                if k > 0:
                    vals = rng.choice(vis, size=k, replace=False).astype(np.int32)
                    rng.shuffle(vals)
                    rows[t, l_idx, :k] = vals

        payload = enc.encode(rows)
        _, num_layers, top_k, chunks = _CODEC.unpack_sgit_chunks(enc.encode_bytes(rows))
        self.assertEqual((num_layers, top_k), (8, 512))
        self.assertEqual(
            [c for c, _ in chunks], [_CODEC.CHUNK_ROWS, _CODEC.CHUNK_ROWS, 2]
        )
        np.testing.assert_array_equal(
            _CODEC.decode_indexer_topk(payload),
            _CODEC.canonicalize_indexer_rows(rows),
        )

    def test_parallel_chunks_match_a_serial_encode(self):
        rng = np.random.default_rng(11)
        num_rows, num_layers, top_k = 64 * 40 + 5, 8, 512
        rows = np.full((num_rows, num_layers, top_k), -1, dtype=np.int32)
        # Each row keeps most of the row before it, as captured rows do.
        current = np.sort(
            rng.choice(60_000, size=(num_layers, top_k), replace=False), axis=-1
        )
        for t in range(num_rows):
            for l_idx in range(num_layers):
                keep = current[l_idx][rng.random(top_k) < 0.7]
                fresh = np.setdiff1d(rng.choice(60_000, size=top_k), keep)
                merged = np.concatenate([keep, fresh[: top_k - keep.size]])
                current[l_idx, : merged.size] = np.sort(merged)
                rows[t, l_idx, : merged.size] = current[l_idx, : merged.size]

        enc = _CODEC.IndexerTopkEncoder(_CODEC.ZSTD)
        canonical = _CODEC.canonicalize_indexer_rows(rows)
        for count in (1, 63, 64, 65, 129, num_rows):
            compressor = zstandard.ZstdCompressor(level=1)
            serial = _CODEC._HEADER.pack(
                b"SGIT", 1, 0, num_layers, top_k, _CODEC.CHUNK_ROWS, count
            ) + b"".join(
                _CODEC.encode_indexer_chunk(
                    canonical[start : min(start + _CODEC.CHUNK_ROWS, count)],
                    compressor,
                )
                for start in range(0, count, _CODEC.CHUNK_ROWS)
            )
            # Twice: worker threads reuse their compressors across requests.
            self.assertEqual(enc.encode_bytes(rows[:count]), serial)
            self.assertEqual(enc.encode_bytes(rows[:count]), serial)
        np.testing.assert_array_equal(
            _CODEC.decode_indexer_topk(enc.encode(rows)), canonical
        )

    def test_packed_rows_are_unpacked_before_they_are_encoded(self):
        """The scheduler sends an Elias-Fano row as its uint32 words."""

        def unpack(words, topk):
            topk.copy_(words[:, :1] + torch.arange(512, dtype=torch.int32))

        words = np.arange(3 * 2 * 176, dtype=np.uint32).reshape(3, 2, 176)
        topk = (words[..., :1] + np.arange(512)).astype(np.int32)
        with patch.object(_CODEC, "_ef_unpack", unpack):
            np.testing.assert_array_equal(_CODEC.unpack_indexer_rows(words), topk)
            for encoding in (_CODEC.BASE64_INT32, _CODEC.ZSTD):
                enc = _CODEC.IndexerTopkEncoder(encoding)
                self.assertEqual(enc.encode(words), enc.encode(topk))
                self.assertEqual(enc.encode(torch.from_numpy(words)), enc.encode(topk))
        # Neither top-k rows nor zero rows load the codec.
        self.assertIs(_CODEC.unpack_indexer_rows(topk), topk)
        self.assertEqual(_CODEC.unpack_indexer_rows(words[:0]).shape, (0, 2, 512))
        with pytest.raises(ValueError, match="176 words wide"):
            _CODEC.unpack_indexer_rows(np.zeros((1, 2, 0), dtype=np.uint32))
        with pytest.raises(ValueError, match="176 words wide"):
            _CODEC.IndexerTopkEncoder().encode(topk.astype(np.uint32))

    def test_base64_int32_not_misdetected_as_sgit(self):
        enc = _CODEC.IndexerTopkEncoder(_CODEC.BASE64_INT32)
        rows = np.zeros((4, 8, 16), dtype=np.int32)
        self.assertFalse(_CODEC.is_zstd_indexer_topk(enc.encode(rows)))

    def test_rejects_duplicate_and_invalid_negative_ids(self):
        bad_neg = np.array([[[-2, -1]]], dtype=np.int32)
        with pytest.raises(ValueError, match="outside"):
            _CODEC.canonicalize_indexer_rows(bad_neg)

        dup = np.array([[[5, 5, -1]]], dtype=np.int32)
        with pytest.raises(ValueError, match="duplicate"):
            _CODEC.canonicalize_indexer_rows(dup)


class TestPageIndicesToRawIndices(unittest.TestCase):
    def test_translates_slots_with_zero_padded_unused_pages(self):
        page_size = 64
        page_table = torch.tensor(
            [
                [5, 0, 9, 0, 0],
                [2, 0, 0, 0, 0],
            ],
            dtype=torch.int32,
        )
        compressed_seq_lens = torch.tensor([130, 10], dtype=torch.int32)
        out_page_indices = torch.tensor(
            [
                [0 * 64 + 7, 9 * 64 + 1, 5 * 64 + 63, -1],
                [2 * 64 + 9, 2 * 64 + 11, 0 * 64 + 0, -1],
            ],
            dtype=torch.int32,
        )
        metadata = types.SimpleNamespace(
            compressed_seq_lens=compressed_seq_lens,
            page_table=page_table,
            compressed_page_size=page_size,
        )

        seq_lens = metadata.compressed_seq_lens.reshape(-1)
        rows = seq_lens.shape[0]
        table = metadata.page_table[:rows]
        num_pages = table.shape[1]
        valid_pages = (seq_lens[:, None] + page_size - 1) // page_size
        cols = torch.arange(num_pages, dtype=torch.int32).unsqueeze(0)
        masked_table = torch.where(
            cols < valid_pages, table, torch.iinfo(torch.int32).max
        )
        sorted_pages, orig_p = masked_table.sort(dim=-1)
        clamped = out_page_indices.clamp_min(0)
        phys_pages = torch.div(clamped, page_size, rounding_mode="floor")
        in_page = clamped % page_size
        found = torch.searchsorted(sorted_pages, phys_pages).clamp_max(num_pages - 1)
        logical_page = orig_p.gather(1, found)
        raw_pos = logical_page * page_size + in_page
        valid = (
            (out_page_indices >= 0)
            & (sorted_pages.gather(1, found) == phys_pages)
            & (raw_pos < seq_lens[:, None])
        )
        raw = torch.where(valid, raw_pos.to(torch.int32), -1)

        expected = torch.tensor(
            [
                [1 * 64 + 7, 2 * 64 + 1, 0 * 64 + 63, -1],
                [0 * 64 + 9, -1, -1, -1],
            ],
            dtype=torch.int32,
        )
        torch.testing.assert_close(raw, expected)


if __name__ == "__main__":
    unittest.main()
