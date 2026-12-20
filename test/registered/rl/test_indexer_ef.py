"""Lossless fixed-width indexer capture, including overlap and prefix reuse."""

import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.state_capturer import indexer_topk as mod
from sglang.srt.state_capturer.indexer_topk_codec import (
    IndexerTopkEncoder,
    unpack_indexer_rows,
)
from sglang.srt.utils.device import async_d2h
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=25, stage="base-b", runner_config="1-gpu-small")


def make_capturer(context=262144, width=512, encoding="zstd", io_rank=True):
    config = SimpleNamespace(
        context_len=context,
        hf_text_config=SimpleNamespace(
            architectures=["DeepseekV4ForCausalLM"],
            index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
            index_topk=width,
        ),
    )
    features = SimpleNamespace(
        enable_return_indexer_topk=True, indexer_topk_encoding=encoding
    )
    with (
        patch.object(mod, "get_exec", return_value=SimpleNamespace(features=features)),
        patch.object(
            mod,
            "get_spec",
            return_value=SimpleNamespace(speculative_num_draft_tokens=None),
        ),
        patch.object(
            mod, "get_schedule", return_value=SimpleNamespace(chunked_prefill_size=1024)
        ),
        patch.object(mod, "max_prefill_buffer_tokens", return_value=1024),
        patch.object(mod, "is_scheduler_io_rank", return_value=io_rank),
    ):
        return mod.create_indexer_capturer(
            model_config=config, num_tokens=1024, max_running_requests=8, device="cuda"
        )


def unpacked(rows):
    """The top-k of ``get_topk`` rows, as their encoder unpacks it."""
    return torch.from_numpy(unpack_indexer_rows(rows.numpy()))


def stored(cache, idx):
    """The cache's rows, marked as ``get_topk`` marks them."""
    return cache.read_rows(idx).view(torch.uint32)


@unittest.skipUnless(torch.version.cuda and torch.cuda.is_available(), "needs CUDA")
class TestIndexerEF(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, SGLANG_INDEXER_NVME_CACHE_DIR=tmp.name)
        env.start()
        self.addCleanup(env.stop)

    def capturer(self, **kw):
        c = make_capturer(**kw)
        self.addCleanup(c.destroy)
        return c

    def test_boundaries_and_bitmap(self):
        c = self.capturer()
        cache = c.host_cache
        self.assertEqual(cache._nbytes, 1024 * 8 * 704)
        # Every possible padding count; include repeated high bytes and the last valid ID.
        x = torch.arange(512, dtype=torch.int32).view(1, 1, -1).expand(513, 8, -1)
        rows = (262143 - x).masked_fill(x >= torch.arange(513)[:, None, None], -1)
        rows[-1, 0, :8] = torch.tensor(
            [0, 255, 256, 65535, 65536, 131071, 131072, 196608]
        )
        rows[1, 1, 0] = -7
        ref = rows.masked_fill(rows < 0, 262144).sort(dim=-1).values
        ref.masked_fill_(ref == 262144, -1)
        idx = torch.arange(len(rows))
        cache.write_rows(idx, cache.pack_rows(rows.cuda()).cpu())
        self.assertTrue(torch.equal(unpacked(stored(cache, idx)), ref))
        # The empty row's 512 markers occupy the final 512 bits, not an empty bitmap.
        self.assertTrue((cache.buffer[0, :, 160:] == -1).all())
        self.assertTrue((cache.buffer[0, :, :160] == 0).all())
        self.assertEqual(cache.read_rows(idx[:0]).shape, (0, 8, 176))
        self.assertEqual(unpacked(stored(cache, idx[:0])).shape, (0, 8, 512))
        self.assertEqual(cache.pack_rows(rows[:0].cuda()).shape, (0, 8, 176))
        cache.evict_page_cache()
        self.assertTrue(torch.equal(unpacked(stored(cache, idx)), ref))
        # More rows than one gather or one grid dimension of 65535 blocks takes.
        long_idx = torch.arange(8203, dtype=torch.int32) % len(rows)
        self.assertTrue(torch.equal(unpacked(stored(cache, long_idx)), ref[long_idx]))
        on_device = c.unpack_held(cache.read_rows(long_idx).cuda())
        self.assertTrue(torch.equal(on_device.cpu(), ref[long_idx]))

    def test_forced_rows_unpack_on_the_device(self):
        """An extend's forced rows leave their hold file packed; every rank unpacks
        on its device what the host unpacks for a returned request."""
        c = self.capturer()
        cache = c.host_cache
        gen = torch.Generator().manual_seed(3)
        rows = torch.full((300, 8, 512), -1, dtype=torch.int32)
        for row in rows.view(-1, 512):
            valid = int(torch.randint(0, 513, (), generator=gen))
            row[:valid] = torch.randperm(262144, generator=gen)[:valid]
        ref = rows.masked_fill(rows < 0, 262144).sort(dim=-1).values
        ref.masked_fill_(ref == 262144, -1)
        idx = torch.arange(len(rows))
        cache.write_rows(idx, cache.pack_rows(rows.cuda()).cpu())

        path = cache.hold_rows(idx)
        held = c.read_held([(path, 0, 100), (path, 100, 200)], pin_memory=True)
        self.assertTrue(held.is_pinned())
        self.assertEqual(held.shape, (300, 8, c.stored_topk_size))
        self.assertEqual(c.stored_topk_size, 176)
        self.assertTrue(torch.equal(unpacked(held.view(torch.uint32)), ref))
        self.assertTrue(torch.equal(c.unpack_held(held.cuda()).cpu(), ref))
        self.assertEqual(c.unpack_held(held[:0].cuda()).shape, (0, 8, 512))
        # A rank that keeps no rows unpacks those it receives.
        other = self.capturer(io_rank=False)
        self.assertEqual(other.stored_topk_size, 176)
        self.assertTrue(torch.equal(other.unpack_held(held.cuda()).cpu(), ref))
        # Rows that are not packed are forced as they are stored.
        plain = self.capturer(width=256)
        self.assertEqual(plain.stored_topk_size, 256)
        topk = ref[:2, :, :256].cuda()
        self.assertIs(plain.unpack_held(topk), topk)

    def test_multiturn_overlap_and_flush(self):
        c = self.capturer()
        slots = torch.randperm(1024, generator=torch.Generator().manual_seed(7))
        pool = SimpleNamespace(req_to_token=slots[None].cuda())
        encoder = IndexerTopkEncoder("zstd")
        ref = (
            torch.arange(512, dtype=torch.int32)
            + torch.arange(227, dtype=torch.int32)[:, None, None] * 512
        )
        ref = ref.expand(-1, 8, -1).contiguous()
        start = 0
        for turn, n in enumerate([19, 45, 70, 13, 80]):
            end = start + n
            # Include a padded graph row, and physical locations that disagree with the virtual ones.
            batch = SimpleNamespace(
                out_cache_loc=torch.zeros(n + 1, dtype=torch.int64, device="cuda"),
                out_cache_loc_virtual=slots[start:end].cuda(),
            )
            for layer in range(8):
                c.capture(layer, ref[start:end, layer].flip(-1).cuda())
            overlap = turn % 2 == 0
            pending = c.on_forward_end(batch, True, n + 1, no_copy_to_cpu=overlap)
            if overlap:
                self.assertEqual(pending.topk.shape, (n, 8, 176))
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    pending.map_device_tensors(async_d2h)
                c.device_cache.buffer.zero_()
                stream.synchronize()
                pending.finalize()
            got = c.get_topk(0, end + 1, pool, start_len=start)
            # Packed: the scheduler leaves the unpacking to the rows' encoder.
            self.assertEqual((got.dtype, got.shape), (torch.uint32, (n, 8, 176)))
            self.assertTrue(torch.equal(unpacked(got), ref[start:end]))
            self.assertEqual(
                encoder.encode_bytes(got.numpy()), encoder.encode_bytes(ref[start:end])
            )
            start = end
        full = c.get_topk(0, 228, pool)
        self.assertTrue(torch.equal(unpacked(full), ref))
        c.on_flush_cache()
        self.assertEqual(c.host_cache._path.stat().st_blocks, 0)
        self.assertTrue(torch.equal(unpacked(full), ref))
        slot = slots[:1]
        c.host_cache.write_rows(slot, c.host_cache.pack_rows(ref[-1:].cuda()).cpu())
        self.assertTrue(torch.equal(unpacked(c.get_topk(0, 2, pool)), ref[-1:]))

    def test_invalid_capture_is_not_padding(self):
        c = self.capturer()
        cache = c.host_cache
        idx = torch.tensor([0])

        def assert_invalid():
            # Where a returned request's rows are unpacked.
            with self.assertRaisesRegex(Exception, "Invalid indexer EF row"):
                unpacked(stored(cache, idx))
            # Forced rows are unpacked on the device, which cannot raise.
            path = cache.hold_rows(idx)
            for pin_memory in (False, True):
                with self.assertRaisesRegex(Exception, "Invalid indexer EF row"):
                    c.read_held([(path, 0, 1)], pin_memory=pin_memory)

        assert_invalid()
        for bad in [262144, 262145, 2147483647]:
            x = torch.full((1, 8, 512), -1, device="cuda", dtype=torch.int32)
            x[0, 0, 0] = bad
            cache.write_rows(idx, cache.pack_rows(x).cpu())
            assert_invalid()
        cache.buffer[0].fill_(-1)
        assert_invalid()

    def test_int32_and_non_io_paths(self):
        for cfg in [
            dict(context=262145),
            dict(width=256),
            dict(encoding="base64_int32"),
        ]:
            c = self.capturer(**cfg)
            self.assertIs(type(c.host_cache), mod.NvmeMmapHostCache)
            x = torch.arange(c.index_topk, dtype=torch.int32, device="cuda").flip(0)
            rows = c._canonicalize_rows(x[None, None])
            expected = x if "encoding" in cfg else x.flip(0)
            self.assertTrue(torch.equal(rows[0, 0], expected))
        c = self.capturer(io_rank=False)
        self.assertIsNone(c.host_cache)
        self.assertIsNone(c.device_cache)


if __name__ == "__main__":
    unittest.main()
