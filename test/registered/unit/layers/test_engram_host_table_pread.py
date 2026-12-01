"""Engram host tables read their rows from the checkpoint file with preadv.

``EngramEmbedding._load_rows`` fills a host table (one copy per node, or one
shard per rank) from the safetensors file directly instead of copying from the
mmap. The rows must be byte-identical to the copy, for any row range, and any
tensor the fast path can't read as stored falls back to the copy.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import json
import os
import struct
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

import sglang.srt.layers.engram as engram
from sglang.srt.arg_groups.engram_config import EngramReplication
from sglang.test.test_utils import CustomTestCase

ROWS, DIM, BLOCK = 1001, 64, 32


def _write_checkpoint(directory, tensors, *, index=True):
    """A safetensors file written by hand: torch's writer has no F8_E8M0."""
    names = {
        torch.float8_e4m3fn: "F8_E4M3",
        torch.float8_e8m0fnu: "F8_E8M0",
        torch.uint8: "U8",
        torch.float32: "F32",
    }
    header, blobs, offset = {}, [], 0
    for name, t in tensors.items():
        data = t.contiguous().view(-1).view(torch.uint8).numpy().tobytes()
        header[name] = {
            "dtype": names[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        blobs.append(data)
        offset += len(data)
    raw = json.dumps(header).encode()
    file = "model-00001-of-00001.safetensors" if index else "model.safetensors"
    with open(os.path.join(directory, file), "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))
    if index:
        with open(os.path.join(directory, "model.safetensors.index.json"), "w") as f:
            json.dump({"weight_map": {name: file for name in tensors}}, f)


def _tables(seed=0):
    g = torch.Generator().manual_seed(seed)
    weight = torch.randint(0, 256, (ROWS, DIM), dtype=torch.uint8, generator=g)
    scale = torch.randint(0, 256, (ROWS, DIM // BLOCK), dtype=torch.uint8, generator=g)
    return weight.view(torch.float8_e4m3fn), scale.view(torch.float8_e8m0fnu)


def _embedding(layer_id, row_start, rows, replication):
    """An EngramEmbedding with a host table, without the pinned mapping."""
    emb = engram.EngramEmbedding.__new__(engram.EngramEmbedding)
    nn.Module.__init__(emb)
    emb.layer_id, emb.row_start, emb.rows = layer_id, row_start, rows
    shared = replication == EngramReplication.PER_NODE
    n = ROWS if shared else rows
    emb.weight = nn.Parameter(
        torch.zeros(n, DIM, dtype=torch.float8_e4m3fn), requires_grad=False
    )
    emb.scale = nn.Parameter(
        torch.zeros(n, DIM // BLOCK, dtype=torch.float8_e8m0fnu), requires_grad=False
    )
    emb.host_table = SimpleNamespace(replication=replication, dirty=False)
    return emb


def _bytes(t):
    return t.view(torch.uint8)


class TestEngramHostTablePread(CustomTestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.weight, self.scale = _tables()
        _write_checkpoint(
            self.dir.name,
            {
                "layers.0.attn.pad": torch.zeros(13),
                "layers.7.engram.embed.weight": self.weight,
                "layers.7.engram.embed.scale": self.scale,
            },
        )
        model = SimpleNamespace(model_path=self.dir.name)
        self.patches = [
            patch.object(engram, "get_model", return_value=model),
            patch.object(engram, "_PREAD_CHUNK_BYTES", 4099),
        ]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        self.dir.cleanup()

    def _load(self, emb, weight, scale, expect_pread):
        reads = []
        real = engram._pread_into
        with patch.object(
            engram,
            "_pread_into",
            side_effect=lambda *a: reads.append(a[0]) or real(*a),
        ):
            emb._load_rows(emb.weight, weight)
            emb._load_rows(emb.scale, scale)
        self.assertEqual(len(reads), 2 if expect_pread else 0)
        self.assertTrue(emb.host_table.dirty)

    def test_shared_table_any_row_range(self):
        # The checkpoint copy isn't read: a zero loaded_weight would show through.
        zero_w, zero_s = torch.zeros_like(self.weight), torch.zeros_like(self.scale)
        for start, rows in ((0, ROWS), (250, 251), (ROWS - 1, 1), (500, 0)):
            with self.subTest(start=start, rows=rows):
                emb = _embedding(7, start, rows, EngramReplication.PER_NODE)
                self._load(emb, zero_w, zero_s, expect_pread=rows > 0)
                end = start + rows
                self.assertTrue(
                    torch.equal(
                        _bytes(emb.weight.data[start:end]),
                        _bytes(self.weight[start:end]),
                    )
                )
                self.assertTrue(
                    torch.equal(
                        _bytes(emb.scale.data[start:end]),
                        _bytes(self.scale[start:end]),
                    )
                )
                # Rows other ranks own stay untouched.
                self.assertFalse(_bytes(emb.weight.data[:start]).any())
                self.assertFalse(_bytes(emb.weight.data[end:]).any())

    def test_per_rank_shard(self):
        zero_w, zero_s = torch.zeros_like(self.weight), torch.zeros_like(self.scale)
        emb = _embedding(7, 334, 333, EngramReplication.NONE)
        self._load(emb, zero_w, zero_s, expect_pread=True)
        self.assertTrue(
            torch.equal(_bytes(emb.weight.data), _bytes(self.weight[334:667]))
        )
        self.assertTrue(
            torch.equal(_bytes(emb.scale.data), _bytes(self.scale[334:667]))
        )

    def test_single_file_checkpoint(self):
        other = tempfile.TemporaryDirectory()
        self.addCleanup(other.cleanup)
        _write_checkpoint(
            other.name,
            {
                "layers.7.engram.embed.weight": self.weight,
                "layers.7.engram.embed.scale": self.scale,
            },
            index=False,
        )
        emb = _embedding(7, 100, 400, EngramReplication.PER_NODE)
        with patch.object(
            engram, "get_model", return_value=SimpleNamespace(model_path=other.name)
        ):
            self._load(
                emb,
                torch.zeros_like(self.weight),
                torch.zeros_like(self.scale),
                expect_pread=True,
            )
        self.assertTrue(
            torch.equal(_bytes(emb.weight.data[100:500]), _bytes(self.weight[100:500]))
        )

    def test_falls_back_to_copy(self):
        # Not in the checkpoint under this layer's name.
        emb = _embedding(8, 10, 90, EngramReplication.PER_NODE)
        self._load(emb, self.weight, self.scale, expect_pread=False)
        self.assertTrue(
            torch.equal(_bytes(emb.weight.data[10:100]), _bytes(self.weight[10:100]))
        )
        # No published runtime context (offline tools).
        emb = _embedding(7, 10, 90, EngramReplication.PER_NODE)
        with patch.object(engram, "get_model", side_effect=ValueError("unpublished")):
            self._load(emb, self.weight, self.scale, expect_pread=False)
        self.assertTrue(
            torch.equal(_bytes(emb.scale.data[10:100]), _bytes(self.scale[10:100]))
        )

    def test_dtype_mismatch_falls_back(self):
        # An MXFP4 (uint8) host table never takes F8_E4M3 bytes as they are.
        emb = _embedding(7, 0, ROWS, EngramReplication.PER_NODE)
        emb.weight = nn.Parameter(
            torch.zeros(ROWS, DIM, dtype=torch.uint8), requires_grad=False
        )
        self.assertFalse(emb._read_host_rows(emb.weight, emb.weight.data))


if __name__ == "__main__":
    unittest.main()
