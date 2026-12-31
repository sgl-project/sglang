"""Engram host tables read their rows from the checkpoint file with preadv.

``EngramEmbedding._load_rows`` fills a host table (one copy per node, or one
shard per rank) straight from the file that backs the loaded weight instead of
copying from the safetensors mmap. The file is the one the weight is mapped
from, found in ``/proc/self/maps`` and checked by inode on the opened fd. The
rows must be byte-identical to the copy for any row range. A weight that isn't
an unmodified mapping of that file (a tensor update, a file replaced on disk,
even between finding and opening it, a written page), and a read that fails or
ends early, must give exactly the copy. A file truncated under the mapping must
give a load error, never a fault in the copy.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=35, suite="base-a-test-cpu")

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.layers.engram as engram
from sglang.srt.arg_groups.engram_config import (
    EngramConfig,
    EngramPlacement,
    EngramReplication,
)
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


class _UnpinnedHostTable:
    """``_HostTable`` without the memfd and the cudaHostRegister pin."""

    def __init__(self, replication, nbytes, name, group):
        self.replication = replication
        self.dirty = False
        self.bytes = torch.zeros(nbytes, dtype=torch.uint8)
        self.device_ptr = 0


def _embedding(layer_id, row_start, rows, replication):
    """An EngramEmbedding built by its constructor on one TP rank that owns rows
    [row_start, row_start + rows), with a host table of ``replication`` that
    isn't pinned."""
    parallel = SimpleNamespace(tp_size=1, tp_rank=0, tp_group=None)
    config = EngramConfig(placement=EngramPlacement.CPU, replication=replication)
    with (
        patch.object(engram, "get_parallel", return_value=parallel),
        patch.object(engram, "resolve_engram_config", return_value=config),
        patch.object(engram, "_get_model_ops", return_value=None),
        patch.object(engram, "shard_range", return_value=(row_start, row_start + rows)),
        patch.object(engram, "_HostTable", _UnpinnedHostTable),
        patch.object(engram, "_sorted_host_reads", return_value=False),
        patch.object(torch.cuda, "current_device", return_value=0),
    ):
        return engram.EngramEmbedding(ROWS, DIM, layer_id, (0, ROWS))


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

    def _backing(self, t):
        """(st_ino, offset) of ``t``'s backing file, or None; closes the fd."""
        found = engram._open_file_backing(t)
        if found is None:
            return None
        fd, offset = found
        try:
            return os.fstat(fd).st_ino, offset
        finally:
            os.close(fd)

    def test_file_backing_offset(self):
        weight, scale = self._loaded()
        for t in (weight, weight[250:501], scale[ROWS - 1 :]):
            ino, offset = self._backing(t)
            self.assertEqual(ino, os.stat(self.path).st_ino)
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

    def test_non_utf8_path(self):
        # /proc/self/maps gives pathnames as raw bytes. A checkpoint whose name
        # is not UTF-8 is still read with preadv, through the same name.
        weight, scale = self._loaded()
        bad = os.path.join(os.fsencode(self.dir.name), b"model-\xff.safetensors")
        os.rename(self.path, bad)  # the mapping now lists the new name
        emb = _embedding(7, 250, 251, EngramReplication.PER_NODE)
        self._load(emb, weight, scale, expect_pread=True)
        self._assert_rows(emb, 250, 501)

    def test_safe_open(self):
        # The loader's own path: safetensors.safe_open(...).get_tensor(name).
        import safetensors

        path = os.path.join(self.dir.name, "e4m3.safetensors")
        weight = self.weight.view(torch.uint8)
        _write_checkpoint(path, {"w": weight})
        with safetensors.safe_open(path, framework="pt", device="cpu") as f:
            loaded = f.get_tensor("w")
        found = self._backing(loaded[100:200])
        self.assertIsNotNone(found)
        self.assertEqual(found[0], os.stat(path).st_ino)

    def test_in_memory_tensor_copies(self):
        # A tensor update, or a loader that read the file into memory.
        emb = _embedding(7, 10, 90, EngramReplication.PER_NODE)
        self._load(emb, self.weight.clone(), self.scale.clone(), expect_pread=False)
        self._assert_rows(emb, 10, 100)

    def test_replaced_file_copies(self):
        # A disk update: a new checkpoint lands at the path after the old one
        # was mapped. The rows are the mapped (loaded) ones, never the new file's.
        weight, scale = self._loaded()
        os.replace(self._write_new_checkpoint(), self.path)
        emb = _embedding(7, 100, 400, EngramReplication.PER_NODE)
        self._load(emb, weight, scale, expect_pread=False)
        self._assert_rows(emb, 100, 500)

    def _write_new_checkpoint(self):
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
        return other

    def test_file_replaced_before_open_copies(self):
        # The new file lands at the path after /proc/self/maps is read but just
        # before the path is opened: the fd's inode is checked, not the path's.
        weight, scale = self._loaded()
        other = self._write_new_checkpoint()
        real_open = os.open

        def open_after_replace(path, *args):
            if os.path.exists(other):
                os.replace(other, self.path)
            return real_open(path, *args)

        emb = _embedding(7, 100, 400, EngramReplication.PER_NODE)
        with patch.object(engram.os, "open", side_effect=open_after_replace):
            self._load(emb, weight, scale, expect_pread=False)
        self.assertFalse(os.path.exists(other))
        self._assert_rows(emb, 100, 500)

    def _truncated_load(self, when):
        # Run in a fresh interpreter, so a fault (SIGBUS) fails the test instead
        # of killing the test process.
        out = subprocess.run(
            [sys.executable, __file__, "--truncated", when, self.path],
            capture_output=True,
            text=True,
            timeout=120,
        )
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])

    def test_truncated_file_raises(self):
        # Truncated under the mapping before the load: reading the missing pages
        # through the mapping would fault, so it must be a load error.
        self._truncated_load("before")

    def test_truncated_during_read_raises(self):
        # Truncated while preadv runs: the short read must not fall back to the
        # copy, which would fault on the missing pages.
        self._truncated_load("during")

    def test_written_mapping_copies(self):
        # A written (copy-on-write) page no longer matches the file.
        weight, scale = self._loaded()
        weight.view(torch.uint8)[600, 0] ^= 0xFF
        # Taken before the load: the chunked copy drops the source's pages after
        # copying them, and a dropped written page reads from the file again.
        want = _bytes(weight).clone()
        emb = _embedding(7, 0, ROWS, EngramReplication.PER_NODE)
        reads = []
        with patch.object(
            engram, "_pread_into", side_effect=lambda *a: reads.append(a)
        ):
            emb._load_rows(emb.weight, weight)
        self.assertEqual(reads, [])
        self.assertTrue(torch.equal(_bytes(emb.weight.data), want))
        # The check covers the tensor's own pages: the scale, on other pages of
        # the same mapping, still reads from the file.
        self.assertIsNotNone(self._backing(scale))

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


def _truncated_child(when, path):
    """Load the mapped weight with the file truncated before or during preadv.
    Exits 0 on the load error, 1 if the load passed, or dies by SIGBUS."""
    weight = _mapped(path)["layers.7.engram.embed.weight"]
    real, calls = os.preadv, []

    def preadv(fd, buffers, offset):
        calls.append(offset)
        if len(calls) == 2:
            os.truncate(path, 4096)
        return real(fd, buffers, offset)

    if when == "before":
        os.truncate(path, 4096)
    emb = _embedding(7, 0, ROWS, EngramReplication.PER_NODE)
    try:
        with (
            patch.object(engram, "_PREAD_CHUNK_BYTES", 4099),
            patch.object(engram.os, "preadv", side_effect=preadv),
        ):
            emb._load_rows(emb.weight, weight)
    except RuntimeError as e:
        print(e)
        sys.exit(0 if "truncated" in str(e) else 2)
    sys.exit(1)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--truncated"]:
        _truncated_child(*sys.argv[2:4])
    unittest.main()
