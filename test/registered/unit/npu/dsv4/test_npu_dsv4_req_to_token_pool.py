"""Unit tests for sglang.srt.hardware_backend.npu.dsv4.dsv4_req_to_token_pool."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.disaggregation.decode import DecodeReqToTokenPool
from sglang.srt.hardware_backend.npu.dsv4 import dsv4_req_to_token_pool as p
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-a-test-npu")

_SCHEDULE = "sglang.srt.hardware_backend.npu.dsv4.dsv4_req_to_token_pool.get_schedule"


def _pool(**overrides):
    attrs = dict(
        _alloc_size=4,
        c128_page_size=1,
        _dsv4_allocator=None,
    )
    attrs.update(overrides)
    pool = object.__new__(p.DSV4NPUReqToTokenPool)
    for key, value in attrs.items():
        setattr(pool, key, value)
    return pool


class TestInitDsv4Tables(CustomTestCase):
    def test_shape(self):
        pool = _pool()
        # ``row_width`` is derived from the base token table; the table sizes
        # the C128 sidecar groups.
        pool.req_to_token = torch.zeros(pool._alloc_size, 1024, dtype=torch.int32)
        pool._init_dsv4_tables(
            device="cpu",
            enable_memory_saver=False,
            c128_page_size=2,
        )
        self.assertEqual(pool.c128_page_size, 2)
        self.assertIsNone(pool._dsv4_allocator)
        # group_tokens = 128*2=256; groups = ceil(1024/256)=4
        self.assertEqual(pool.req_to_c128_sidecar.shape, (4, 4))
        self.assertEqual(pool.req_to_c128_sidecar.dtype, torch.int32)


class TestWriteC128(CustomTestCase):
    def _pool(self, page_size=1):
        pool = _pool(c128_page_size=page_size)
        pool.req_to_c128_sidecar = torch.zeros(2, 8, dtype=torch.int32)
        pool._dsv4_allocator = MagicMock()
        return pool

    def test_noop_when_same_group(self):
        pool = self._pool(page_size=2)
        assert pool._dsv4_allocator is not None
        pool.write_c128((0, slice(1, 2)), torch.arange(2))
        pool._dsv4_allocator.replace_req_c128_prefix.assert_not_called()

    def test_writes_pages(self):
        pool = self._pool(page_size=1)
        assert pool._dsv4_allocator is not None
        values = torch.tensor([10, 20, 30, 40], dtype=torch.int32)
        pool.write_c128((0, slice(2, 6)), values)
        pool._dsv4_allocator.replace_req_c128_prefix.assert_called_once()
        args = pool._dsv4_allocator.replace_req_c128_prefix.call_args.args
        self.assertEqual(args[0], 0)
        self.assertEqual(args[1].tolist(), [0, 0, 10, 20, 30, 40])
        self.assertIs(args[2], pool)


class TestSetC128PrefixPages(CustomTestCase):
    def test_fresh_request_carries_pages(self):
        pool = _pool(_dsv4_allocator=MagicMock())
        req = SimpleNamespace(kv=SimpleNamespace(holds_kv=False))
        pages = torch.tensor([1, 2])
        pool.set_c128_prefix_pages(req, pages)
        self.assertIs(req.c128_prefix_page_ids, pages)
        assert pool._dsv4_allocator is not None
        pool._dsv4_allocator.replace_req_c128_prefix.assert_not_called()

    def test_allocated_request_installs_pages(self):
        pool = _pool(_dsv4_allocator=MagicMock())
        req = SimpleNamespace(kv=SimpleNamespace(holds_kv=True, req_pool_idx=3))
        pool.set_c128_prefix_pages(req, torch.tensor([1, 2]))
        assert pool._dsv4_allocator is not None
        pool._dsv4_allocator.replace_req_c128_prefix.assert_called_once()


class TestAlloc(CustomTestCase):
    def test_none_indices_returns_none(self):
        pool = _pool()
        pool.req_to_c128_sidecar = torch.zeros(2, 4, dtype=torch.int32)
        with patch.object(ReqToTokenPool, "alloc", return_value=None):
            self.assertIsNone(pool.alloc([]))

    def test_clears_fresh_and_installs_prefix(self):
        pool = _pool(_dsv4_allocator=MagicMock())
        pool.req_to_c128_sidecar = torch.ones(2, 4, dtype=torch.int32)
        fresh_req = SimpleNamespace(kv=SimpleNamespace(holds_kv=False))
        prefix_req = SimpleNamespace(
            kv=SimpleNamespace(holds_kv=False), c128_prefix_page_ids=torch.tensor([5])
        )
        with patch.object(ReqToTokenPool, "alloc", return_value=[0, 1]):
            indices = pool.alloc([fresh_req, prefix_req])
        self.assertEqual(indices, [0, 1])
        self.assertEqual(pool.req_to_c128_sidecar[0].tolist(), [0, 0, 0, 0])
        assert pool._dsv4_allocator is not None
        pool._dsv4_allocator.replace_req_c128_prefix.assert_called_once()
        self.assertIsNone(prefix_req.c128_prefix_page_ids)


class TestDsv4Free(CustomTestCase):
    def test_none_allocator_returns(self):
        pool = _pool(_dsv4_allocator=None)
        pool._dsv4_free(SimpleNamespace())

    def test_c128_allocator_takes_req(self):
        allocator = MagicMock()
        allocator.c128_attn_allocator = object()
        pool = _pool(_dsv4_allocator=allocator)
        pool._dsv4_free("req")
        allocator.free.assert_called_once()

    def test_missing_req_pool_idx_returns(self):
        allocator = MagicMock(spec=["get_kvcache"])
        pool = _pool(_dsv4_allocator=allocator)
        req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=None))
        pool._dsv4_free(req)
        allocator.get_kvcache.assert_not_called()

    def test_clears_request_scoped_state(self):
        kv = MagicMock()
        allocator = MagicMock(spec=["get_kvcache"])
        allocator.get_kvcache.return_value = kv
        pool = _pool(_dsv4_allocator=allocator)
        req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=7))
        pool._dsv4_free(req)
        kv.clear_request_scoped_state.assert_called_once_with(7)


class TestPoolInit(CustomTestCase):
    def test_npu_pool_init_and_free(self):
        with patch(_SCHEDULE, return_value=SimpleNamespace(c128_page_size=2)):
            pool = p.DSV4NPUReqToTokenPool(
                size=2, row_width=512, device="cpu", enable_memory_saver=False
            )
        self.assertEqual(pool.c128_page_size, 2)
        self.assertEqual(pool.req_to_c128_sidecar.shape[0], pool._alloc_size)
        allocator = MagicMock()
        allocator.c128_attn_allocator = object()
        pool.register_dsv4_allocator(allocator)
        req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=0), mamba_pool_idx=None)
        with patch.object(ReqToTokenPool, "free") as base_free:
            pool.free(req)
        allocator.free.assert_called_once_with(req=req, req_to_token_pool=pool)
        base_free.assert_called_once()

    def test_decode_pool_init(self):
        with patch(_SCHEDULE, return_value=SimpleNamespace(c128_page_size=1)):
            pool = p.DSV4NPUDecodeReqToTokenPool(
                size=2,
                row_width=512,
                device="cpu",
                enable_memory_saver=False,
                pre_alloc_size=1,
            )
        self.assertEqual(pool.req_to_c128_sidecar.shape[0], pool._alloc_size)
        allocator = MagicMock()
        allocator.c128_attn_allocator = object()
        pool.register_dsv4_allocator(allocator)
        req = SimpleNamespace()
        with patch.object(DecodeReqToTokenPool, "free") as base_free:
            pool.free(req)
        allocator.free.assert_called_once_with(req=req, req_to_token_pool=pool)
        base_free.assert_called_once()


if __name__ == "__main__":
    unittest.main()
