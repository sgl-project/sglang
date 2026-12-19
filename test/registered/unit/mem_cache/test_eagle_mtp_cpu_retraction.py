import gc
import unittest
import weakref
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.common import discard_kv_cache_backup
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.index_key_cache import IndexKeyCache
from sglang.srt.mem_cache.kv.alloc.chain import ChainAllocator
from sglang.srt.mem_cache.memory_pool import (
    DSATokenToKVPool,
    HybridLinearKVPool,
    KVCache,
    MHATokenToKVPool,
    MLATokenToKVPool,
)
from sglang.srt.mem_cache.qsa_kv_pool import QSATokenToKVPool
from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


# The fakes below keep the production copy methods and replace only the
# constructors, which allocate device buffers through the memory saver (DSA
# also insists on 64-token pages). Each sets exactly the fields that
# `get_cpu_copy` / `load_cpu_copy` and the registration checks read.


def _init_cpu_mla(pool, base):
    pool.dtype = torch.float32
    pool.layer_num = 2
    pool.page_size = 1
    pool.cpu_offloading_chunk_size = 7
    pool.kv_buffer = [
        (torch.arange(96 * 8, dtype=torch.float32) + base + layer * 10000).view(
            96, 1, 8
        )
        for layer in range(pool.layer_num)
    ]


class _CpuMLAPool(MLATokenToKVPool):
    def __init__(self, base):
        _init_cpu_mla(self, base)


class _CpuIndexKeyCache(IndexKeyCache):
    def __init__(self, pool, base):
        self.pool = pool
        # Includes packed index-key and scale bytes, not just the MLA KV.
        self.buffer = [
            (torch.arange(192 * 132).view(192, 132) + base + layer).to(torch.uint8)
            for layer in range(pool.layer_num)
        ]


class _CpuDSAPool(DSATokenToKVPool):
    def __init__(self, base):
        _init_cpu_mla(self, base)
        self.kpool_use_compress = False
        self.index_key_cache = _CpuIndexKeyCache(self, base)


class _CpuMHAPool(MHATokenToKVPool):
    def __init__(self, kv_cache_layout):
        self.dtype = torch.float32
        self.kv_cache_layout = kv_cache_layout


class _CpuHybridPool(HybridLinearKVPool):
    def __init__(self, full_kv_pool, mamba_pool):
        self.dtype = full_kv_pool.dtype
        self.full_kv_pool = full_kv_pool
        self.mamba_pool = mamba_pool
        self._mamba_translate = lambda ids: ids


class _CpuQSAPool(QSATokenToKVPool):
    """Two QSA layers over 96 KV slots and 4 request rows; every value is distinct."""

    def __init__(self, full_kv_pool, mamba_pool):
        _CpuHybridPool.__init__(self, full_kv_pool, mamba_pool)
        self.qsa_compress_ratio = 4
        self.qsa_ring_size = 8
        rows = 4 * self.qsa_ring_size
        keys = torch.arange(2 * (24 + rows) * 8).float().view(2, -1, 1, 8)
        self.qsa_compressed_k_buffer_pool = [k[:24].clone() for k in keys]
        self.qsa_key_state_buffer_pool = [k[24:].clone() for k in keys]
        self.qsa_rope_position_buffer = torch.arange(rows * 3).view(rows, 3)

    def index_state(self):
        return (
            *self.qsa_compressed_k_buffer_pool,
            *self.qsa_key_state_buffer_pool,
            self.qsa_rope_position_buffer,
        )


class _CpuChainAllocator(ChainAllocator):
    def __init__(self):
        pass


class _CpuDeepSeekV4Pool(DeepSeekV4TokenToKVPool):
    def __init__(self):
        pass


def make_pool(base, *, dsa=False):
    # Real MLA/DSA CPU-copy methods over small CPU tensors. No GPU allocation
    # or kernels; only device synchronization is patched by the test.
    return _CpuDSAPool(base) if dsa else _CpuMLAPool(base)


def make_allocator(target):
    return TokenToKVPoolAllocator(96, torch.float32, "cpu", target, need_sort=False)


class _StatePool:
    """Mamba state rows over a CPU tensor, counting CPU copies and restores."""

    def __init__(self, base):
        self.state = torch.arange(8, dtype=torch.float32).view(4, 2) + base
        self.copies = 0
        self.loads = 0

    def get_cpu_copy(self, indices):
        self.copies += 1
        return self.state[indices].clone()

    def load_cpu_copy(self, state, indices):
        self.loads += 1
        self.state[indices] = state


def make_hybrid(full_kv_pool, mamba_pool, cls=_CpuHybridPool):
    return cls(full_kv_pool, mamba_pool)


def make_req(indices):
    req = Req("retract", "", array("q", [1] * (len(indices) + 1)), SamplingParams())
    req.kv = ReqKvInfo(req_pool_idx=0)
    req.output_ids = []
    req_pool = SimpleNamespace(
        req_to_token=indices.unsqueeze(0).clone(), holds_state_slots=False
    )
    return req, req_pool


class TestEagleMtpCpuRetraction(unittest.TestCase):
    def setUp(self):
        cm = get_parallel().override(attn_dcp_size=1, attn_dcp_rank=0)
        cm.__enter__()
        self.addCleanup(cm.__exit__, None, None, None)
        sync = patch("torch.cuda.synchronize")
        sync.start()
        self.addCleanup(sync.stop)

    def test_poison_and_relocate_restores_every_draft_and_dsa_indexer(self):
        for dcp_size, rank, draft_count in ((1, 0, 1), (1, 0, 3), (2, 1, 2)):
            with self.subTest(dcp_size=dcp_size, draft_count=draft_count):
                with get_parallel().override(
                    attn_dcp_size=dcp_size, attn_dcp_rank=rank
                ):
                    target = make_pool(100)
                    drafts = tuple(
                        make_pool(1000 * (i + 1), dsa=True) for i in range(draft_count)
                    )
                    allocator = TokenToKVPoolAllocator(
                        192, torch.float32, "cpu", target, need_sort=False
                    )
                    allocator.register_cpu_retraction_draft_pools(drafts)
                    # DCP copy APIs consume page-aligned logical runs.
                    old = torch.arange(2, 21)
                    new = old + 64
                    req, req_pool = make_req(old)
                    owned = old.remainder(dcp_size) == rank
                    source_rows = old[owned] // dcp_size
                    dest_rows = new[owned] // dcp_size
                    expected = [
                        [buf[source_rows].clone() for buf in pool.kv_buffer]
                        for pool in (target, *drafts)
                    ]
                    expected_index = [
                        [buf[old].clone() for buf in pool.index_key_cache.buffer]
                        for pool in drafts
                    ]
                    req.offload_kv_cache(req_pool, allocator)
                    self.assertEqual(
                        len(req.kv.retraction_backup.draft_cpu_tensors), draft_count
                    )
                    for pool in (target, *drafts):
                        for buf in pool.kv_buffer:
                            buf.fill_(-100)
                    for pool in drafts:
                        for buf in pool.index_key_cache.buffer:
                            buf.fill_(0)
                    req_pool.req_to_token = new.unsqueeze(0)
                    req.load_kv_cache(req_pool, allocator)
                    self.assertIsNone(req.kv.retraction_backup)
                    for pool, saved in zip((target, *drafts), expected, strict=True):
                        for buf, value in zip(pool.kv_buffer, saved, strict=True):
                            torch.testing.assert_close(buf[dest_rows], value)
                            # Restoring must not mutate someone else's rows.
                            untouched = torch.ones(buf.shape[0], dtype=torch.bool)
                            untouched[dest_rows] = False
                            self.assertTrue(torch.all(buf[untouched] == -100))
                    for pool, saved in zip(drafts, expected_index, strict=True):
                        for buf, value in zip(
                            pool.index_key_cache.buffer, saved, strict=True
                        ):
                            torch.testing.assert_close(buf[new], value)

    def test_registration_deduplicates_shared_and_target_pools(self):
        target, draft = make_pool(100), make_pool(200)
        allocator = make_allocator(target)
        allocator.register_cpu_retraction_draft_pools((target, draft, draft))
        self.assertEqual(allocator.cpu_retraction_draft_pools, (draft,))

    def test_unregistered_draft_negative_control_loses_history(self):
        target, draft = make_pool(100), make_pool(200, dsa=True)
        allocator = TokenToKVPoolAllocator(
            96, torch.float32, "cpu", target, need_sort=False
        )
        old = torch.arange(2, 10)
        new = old + 64
        req, req_pool = make_req(old)
        expected = draft.kv_buffer[0][old].clone()
        req.offload_kv_cache(req_pool, allocator)
        self.assertEqual(req.kv.retraction_backup.draft_cpu_tensors, ())
        # The baseline only copies target state. Reused draft slots retain
        # unrelated history after target-only restore at new locations.
        draft.kv_buffer[0].fill_(-100)
        req_pool.req_to_token = new.unsqueeze(0)
        req.load_kv_cache(req_pool, allocator)
        self.assertFalse(torch.equal(draft.kv_buffer[0][new], expected))

    def test_registration_rejects_pool_without_cpu_copy(self):
        """A draft pool without a CPU copy must fail at startup, not on the first retraction."""
        no_cpu_copy = type("NoCpuCopyPool", (KVCache,), {"__init__": lambda self: None})
        no_cpu_copy.__abstractmethods__ = frozenset()
        allocator = make_allocator(make_pool(100))
        with self.assertRaisesRegex(NotImplementedError, "NoCpuCopyPool"):
            allocator.register_cpu_retraction_draft_pools((no_cpu_copy(),))
        self.assertEqual(allocator.cpu_retraction_draft_pools, ())

    def test_registration_rejects_fp4_draft_pool(self):
        """An FP4 draft's CPU copy drops its per-block scales, so a resumed draft
        would dequantize its bytes against another request's scales."""
        draft = make_pool(200)
        draft.dtype = torch.float4_e2m1fn_x2
        allocator = make_allocator(make_pool(100))
        with patch("sglang.srt.utils.device.is_cuda", return_value=True):
            with self.assertRaisesRegex(NotImplementedError, "FP4"):
                allocator.register_cpu_retraction_draft_pools((draft,))
        self.assertEqual(allocator.cpu_retraction_draft_pools, ())

    def test_registration_rejects_page_major_draft_layout(self):
        """A draft buffer that leads with pages must not be copied by token slot,
        which reads and overwrites whole pages."""
        allocator = make_allocator(make_pool(100))
        for layout in ("nhd", "hnd", "vectorized_5d"):
            mha = _CpuMHAPool(layout)
            for draft in (mha, make_hybrid(mha, _StatePool(0))):
                with self.subTest(layout=layout, pool=type(draft).__name__):
                    if layout == "nhd":
                        allocator.register_cpu_retraction_draft_pools((draft,))
                        self.assertEqual(allocator.cpu_retraction_draft_pools, (draft,))
                        continue
                    with self.assertRaisesRegex(NotImplementedError, layout):
                        allocator.register_cpu_retraction_draft_pools((draft,))

    def test_qsa_index_state_moves_with_the_request(self):
        """A QSA request resumed on other pages and in another request row selects
        blocks with its own compressed keys and pending ring, in the target and in
        a separate draft, and leaves everyone else's alone."""
        pools = target, draft = tuple(
            make_hybrid(make_pool(base), _StatePool(base), cls=_CpuQSAPool)
            for base in (100, 200)
        )
        allocator = make_allocator(target)
        allocator.register_cpu_retraction_draft_pools((draft,))
        # Two 8-token pages that change order, the last group incomplete.
        old = torch.cat([torch.arange(16, 24), torch.arange(40, 48)])[:13]
        new = torch.cat([torch.arange(72, 80), torch.arange(8, 16)])[:13]
        req, req_pool = make_req(old)
        req_pool.req_to_token = torch.stack([old, old, new, new])
        req.kv.req_pool_idx = 1
        req.kv.mamba_pool_idx = torch.tensor([2])
        groups, new_groups = [4, 5, 10, 11], [18, 19, 2, 3]
        ring, new_ring = list(range(8, 16)), list(range(24, 32))
        moves = [(old, new)] * 2 + [([2], [1])]
        moves += [(groups, new_groups)] * 2 + [(ring, new_ring)] * 3

        def buffers(pool):
            return (
                *pool.full_kv_pool.kv_buffer,
                pool.mamba_pool.state,
                *pool.index_state(),
            )

        expected = [
            [buf[src].clone() for buf, (src, _) in zip(buffers(pool), moves)]
            for pool in pools
        ]
        req.offload_kv_cache(req_pool, allocator)
        for pool in pools:
            for buf in buffers(pool):
                buf.fill_(-1)
        req.kv.req_pool_idx = 3
        req.kv.mamba_pool_idx = torch.tensor([1])
        req.load_kv_cache(req_pool, allocator)
        for pool, saved in zip(pools, expected):
            for buf, value, (_, dst) in zip(buffers(pool), saved, moves, strict=True):
                self.assertTrue(torch.equal(buf[dst], value))
                buf[dst] = -1
                self.assertTrue(torch.all(buf == -1))

    def test_draft_sharing_target_state_copies_it_once(self):
        """A draft on the target's Mamba pool must not back up and restore that
        state a second time; a draft with its own state must."""
        shared, private = _StatePool(0), _StatePool(100)
        target = make_hybrid(make_pool(100), shared)
        on_shared = make_hybrid(make_pool(200), shared)
        on_private = make_hybrid(make_pool(300), private)
        allocator = make_allocator(target)
        allocator.register_cpu_retraction_draft_pools((on_shared, on_private))
        self.assertEqual(allocator.cpu_retraction_draft_owns_state, (False, True))
        req, req_pool = make_req(torch.arange(1, 9))
        req.kv.mamba_pool_idx = torch.tensor([2])
        expected = private.state[2].clone()
        req.offload_kv_cache(req_pool, allocator)
        self.assertEqual((shared.copies, private.copies), (1, 1))
        private.state.fill_(-1)
        req.load_kv_cache(req_pool, allocator)
        self.assertEqual((shared.loads, private.loads), (1, 1))
        torch.testing.assert_close(private.state[2], expected)

    def test_chain_allocator_refuses_draft_pools(self):
        """The unified chain hands out virtual ids, so copying draft pools by them reads the wrong rows."""
        with self.assertRaises(NotImplementedError):
            _CpuChainAllocator().register_cpu_retraction_draft_pools((make_pool(200),))

    def test_discard_releases_request_owned_draft_snapshots(self):
        target, draft = make_pool(100), make_pool(200, dsa=True)
        allocator = TokenToKVPoolAllocator(
            96, torch.float32, "cpu", target, need_sort=False
        )
        allocator.register_cpu_retraction_draft_pools((draft,))
        req, req_pool = make_req(torch.arange(1, 9))
        req.offload_kv_cache(req_pool, allocator)
        saved = weakref.ref(req.kv.retraction_backup.draft_cpu_tensors[0]["kv"][0][0])
        discard_kv_cache_backup(req, None)
        gc.collect()
        self.assertIsNone(req.kv.retraction_backup)
        self.assertIsNone(saved())
        # Idempotent discard: abort/teardown can share this cleanup path.
        discard_kv_cache_backup(req, None)

    def test_failed_restore_retains_backup_for_cleanup(self):
        target, draft = make_pool(100), make_pool(200)
        allocator = TokenToKVPoolAllocator(
            96, torch.float32, "cpu", target, need_sort=False
        )
        allocator.register_cpu_retraction_draft_pools((draft,))
        req, req_pool = make_req(torch.arange(1, 9))
        req.offload_kv_cache(req_pool, allocator)
        with patch.object(draft, "load_cpu_copy", side_effect=RuntimeError("restore")):
            with self.assertRaisesRegex(RuntimeError, "restore"):
                req.load_kv_cache(req_pool, allocator)
        self.assertIsNotNone(req.kv.retraction_backup)
        discard_kv_cache_backup(req, None)
        self.assertIsNone(req.kv.retraction_backup)


class TestEagleCpuRetractionRegistration(unittest.TestCase):
    def test_registers_only_where_decode_takes_cpu_copies(self):
        """Registration validates every draft pool, so registering where no CPU copy
        is ever taken (no PD decode, host_pool, rebootstrap) can fail startup."""
        eagle = SpeculativeAlgorithm.EAGLE
        for algorithm, mode, backend, rebootstrap, unified, count, registered in (
            (eagle, "decode", "cpu_tensor", False, False, 1, True),
            (eagle, "decode", "cpu_tensor", False, False, 3, True),
            (
                SpeculativeAlgorithm.EAGLE3,
                "decode",
                "cpu_tensor",
                False,
                False,
                1,
                True,
            ),
            # STANDALONE also keeps a separate draft pool on the target's token ids.
            (
                SpeculativeAlgorithm.STANDALONE,
                "decode",
                "cpu_tensor",
                False,
                False,
                1,
                True,
            ),
            # The backend resolves to cpu_tensor without PD too, yet never runs.
            (eagle, "null", "cpu_tensor", False, False, 1, False),
            (eagle, "decode", "host_pool", False, False, 1, False),
            (eagle, "decode", "none", False, False, 1, False),
            # DeepSeek-V4 recomputes a retracted prefix instead of copying it.
            (eagle, "decode", "cpu_tensor", True, False, 1, False),
            (eagle, "decode", "cpu_tensor", False, True, 1, False),
            (
                SpeculativeAlgorithm.DFLASH,
                "decode",
                "cpu_tensor",
                False,
                False,
                1,
                False,
            ),
            (
                SpeculativeAlgorithm.FROZEN_KV_MTP,
                "decode",
                "cpu_tensor",
                False,
                False,
                1,
                False,
            ),
        ):
            with self.subTest(
                algorithm=algorithm,
                mode=mode,
                backend=backend,
                rebootstrap=rebootstrap,
                unified=unified,
                count=count,
            ):
                pools = tuple(object() for _ in range(count))
                worker = BaseSpecWorker()
                worker._target_worker = SimpleNamespace(
                    model_runner=SimpleNamespace(spec_algorithm=algorithm)
                )
                worker._draft_worker = SimpleNamespace(
                    alloc_memory_pool=Mock(),
                    draft_runners=[
                        SimpleNamespace(token_to_kv_pool=pool) for pool in pools
                    ],
                )
                allocator = Mock()
                allocator.get_kvcache.return_value = (
                    _CpuDeepSeekV4Pool() if rebootstrap else make_pool(100)
                )
                with (
                    patch(
                        "sglang.srt.speculative.base_spec_worker.get_memory",
                        return_value=SimpleNamespace(
                            enable_hierarchical_cache=False,
                            enable_unified_memory=unified,
                        ),
                    ),
                    patch(
                        "sglang.srt.speculative.base_spec_worker.get_disagg",
                        return_value=SimpleNamespace(
                            disaggregation_mode=mode,
                            disaggregation_decode_retraction_backup=backend,
                        ),
                    ),
                ):
                    worker.alloc_memory_pool(
                        req_to_token_pool=object(),
                        token_to_kv_pool_allocator=allocator,
                    )
                worker.draft_worker.alloc_memory_pool.assert_called_once()
                if registered:
                    allocator.register_cpu_retraction_draft_pools.assert_called_once_with(
                        pools
                    )
                else:
                    allocator.register_cpu_retraction_draft_pools.assert_not_called()


if __name__ == "__main__":
    unittest.main()
