"""Engram host tables read their rows from the checkpoint file with preadv.

``EngramEmbedding._load_rows`` fills a host table (one copy per node, or one
shard per rank) straight from the file that backs the loaded weight instead of
copying from the safetensors mmap. The file is the one the weight is mapped
from, found in ``/proc/self/maps``. The rows must be byte-identical to the
copy for any row range. A weight that isn't an unmodified mapping of that file
(a tensor update, a file replaced on disk, a written page), and a read that
fails or ends early, must give exactly the copy.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import json
import os
import struct
import sys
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
_NAMES = {
    torch.float8_e4m3fn: "F8_E4M3",
    torch.float8_e8m0fnu: "F8_E8M0",
    torch.uint8: "U8",
    torch.float32: "F32",
}


def _write_checkpoint(path, tensors):
    """A safetensors file written by hand: torch's writer has no F8_E8M0."""
    header, blobs, offset = {}, [], 0
    for name, t in tensors.items():
        data = t.contiguous().view(-1).view(torch.uint8).numpy().tobytes()
        header[name] = {
            "dtype": _NAMES[t.dtype],
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(data)],
        }
        blobs.append(data)
        offset += len(data)
    raw = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw + b"".join(blobs))


def _mapped(path):
    """The file's tensors, sliced from one private mapping of the whole file, as
    safetensors' ``safe_open`` gives them."""
    size = os.path.getsize(path)
    storage = torch.UntypedStorage.from_file(path, shared=False, nbytes=size)
    raw = torch.empty(0, dtype=torch.uint8).set_(storage)
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    dtypes = {v: k for k, v in _NAMES.items()}
    out = {}
    for name, meta in header.items():
        lo, hi = (8 + n + o for o in meta["data_offsets"])
        out[name] = raw[lo:hi].view(dtypes[meta["dtype"]]).view(meta["shape"])
    return out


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


@unittest.skipUnless(sys.platform == "linux", "reads /proc/self/maps and pagemap")
class TestEngramHostTablePread(CustomTestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.weight, self.scale = _tables()
        self.path = os.path.join(self.dir.name, "model-00001-of-00001.safetensors")
        _write_checkpoint(
            self.path,
            {
                "layers.0.attn.pad": torch.zeros(13),
                "layers.7.engram.embed.weight": self.weight,
                "layers.7.engram.embed.scale": self.scale,
            },
        )
        p = patch.object(engram, "_PREAD_CHUNK_BYTES", 4099)
        p.start()
        self.addCleanup(p.stop)

    def _loaded(self):
        t = _mapped(self.path)
        return t["layers.7.engram.embed.weight"], t["layers.7.engram.embed.scale"]

    def _load(self, emb, weight, scale, expect_pread):
        reads = []
        real = engram._pread_into
        with patch.object(
            engram,
            "_pread_into",
            side_effect=lambda *a: reads.append(a[:2]) or real(*a),
        ):
            emb._load_rows(emb.weight, weight)
            emb._load_rows(emb.scale, scale)
        self.assertEqual(len(reads), 2 if expect_pread else 0)
        self.assertTrue(emb.host_table.dirty)
        return reads

    def _assert_rows(self, emb, start, end, weight=None, scale=None):
        weight = self.weight if weight is None else weight
        scale = self.scale if scale is None else scale
        lo, hi = (start, end) if emb.weight.shape[0] == ROWS else (0, end - start)
        self.assertTrue(
            torch.equal(_bytes(emb.weight.data[lo:hi]), _bytes(weight[start:end]))
        )
        self.assertTrue(
            torch.equal(_bytes(emb.scale.data[lo:hi]), _bytes(scale[start:end]))
        )

    def test_file_backing_offset(self):
        weight, scale = self._loaded()
        for t in (weight, weight[250:501], scale[ROWS - 1 :]):
            path, offset = engram._file_backing(t)
            self.assertEqual(os.path.realpath(path), os.path.realpath(self.path))
            with open(self.path, "rb") as f:
                f.seek(offset)
                raw = f.read(t.numel() * t.element_size())
            self.assertEqual(raw, _bytes(t).numpy().tobytes())

    def test_shared_table_any_row_range(self):
        weight, scale = self._loaded()
        for start, rows in ((0, ROWS), (250, 251), (ROWS - 1, 1), (500, 0)):
            with self.subTest(start=start, rows=rows):
                emb = _embedding(7, start, rows, EngramReplication.PER_NODE)
                self._load(emb, weight, scale, expect_pread=rows > 0)
                end = start + rows
                self._assert_rows(emb, start, end)
                # Rows other ranks own stay untouched.
                self.assertFalse(_bytes(emb.weight.data[:start]).any())
                self.assertFalse(_bytes(emb.weight.data[end:]).any())

    def test_per_rank_shard(self):
        weight, scale = self._loaded()
        emb = _embedding(7, 334, 333, EngramReplication.NONE)
        self._load(emb, weight, scale, expect_pread=True)
        self._assert_rows(emb, 334, 667)

    def test_safe_open(self):
        # The loader's own path: safetensors.safe_open(...).get_tensor(name).
        import safetensors

        path = os.path.join(self.dir.name, "e4m3.safetensors")
        weight = self.weight.view(torch.uint8)
        _write_checkpoint(path, {"w": weight})
        with safetensors.safe_open(path, framework="pt", device="cpu") as f:
            loaded = f.get_tensor("w")
        found = engram._file_backing(loaded[100:200])
        self.assertIsNotNone(found)
        self.assertEqual(os.path.realpath(found[0]), os.path.realpath(path))

    def test_in_memory_tensor_copies(self):
        # A tensor update, or a loader that read the file into memory.
        emb = _embedding(7, 10, 90, EngramReplication.PER_NODE)
        self._load(emb, self.weight.clone(), self.scale.clone(), expect_pread=False)
        self._assert_rows(emb, 10, 100)

    def test_replaced_file_copies(self):
        # A disk update: a new checkpoint lands at the path after the old one
        # was mapped. The rows are the mapped (loaded) ones, never the new file's.
        weight, scale = self._loaded()
        new_w, new_s = _tables(seed=1)
        other = os.path.join(self.dir.name, "new.safetensors")
        _write_checkpoint(
            other,
            {
                "layers.0.attn.pad": torch.zeros(13),
                "layers.7.engram.embed.weight": new_w,
                "layers.7.engram.embed.scale": new_s,
            },
        )
        os.replace(other, self.path)
        emb = _embedding(7, 100, 400, EngramReplication.PER_NODE)
        self._load(emb, weight, scale, expect_pread=False)
        self._assert_rows(emb, 100, 500)

    def test_written_mapping_copies(self):
        # A written (copy-on-write) page no longer matches the file.
        weight, scale = self._loaded()
        weight.view(torch.uint8)[600, 0] ^= 0xFF
        emb = _embedding(7, 0, ROWS, EngramReplication.PER_NODE)
        reads = []
        with patch.object(
            engram, "_pread_into", side_effect=lambda *a: reads.append(a)
        ):
            emb._load_rows(emb.weight, weight)
        self.assertEqual(reads, [])
        self.assertTrue(torch.equal(_bytes(emb.weight.data), _bytes(weight)))
        # The check covers the tensor's own pages: the scale, on other pages of
        # the same mapping, still reads from the file.
        self.assertIsNotNone(engram._file_backing(scale))

    def test_short_read_falls_back_to_copy(self):
        weight, scale = self._loaded()
        real = os.preadv
        calls = []

        def preadv(fd, buffers, offset):
            calls.append(offset)
            return real(fd, buffers, offset) if len(calls) == 1 else 0

        emb = _embedding(7, 0, ROWS, EngramReplication.PER_NODE)
        with patch.object(engram.os, "preadv", side_effect=preadv):
            with self.assertLogs(engram.logger, "WARNING"):
                emb._load_rows(emb.weight, weight)
        # Some chunks were written before the short read; the copy covers them.
        self.assertGreater(len(calls), 1)
        self.assertTrue(torch.equal(_bytes(emb.weight.data), _bytes(self.weight)))

    def test_dtype_mismatch_copies(self):
        # An MXFP4 (uint8) host table never takes F8_E4M3 bytes as they are.
        weight, _ = self._loaded()
        emb = _embedding(7, 0, ROWS, EngramReplication.PER_NODE)
        dst = torch.zeros(ROWS, DIM, dtype=torch.uint8)
        self.assertFalse(emb._read_host_rows(emb.weight, weight, dst))


if __name__ == "__main__":
    unittest.main()
