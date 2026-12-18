# SPDX-License-Identifier: Apache-2.0

"""Host index bookkeeping (``use_host_indices``): allocation, prefix matching
and eviction hand out and free the same indices as device bookkeeping, and the
host copies of req_to_token and the full-to-SWA map stay equal to the device
tables.

    python3 -m pytest test/registered/unit/mem_cache/test_host_indices.py
"""

import random
import unittest
from array import array
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.beam_search import coordinator as beam_coordinator_module
from sglang.srt.beam_search.coordinator import BeamCoordinator
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.mem_cache import allocation as allocation_module
from sglang.srt.mem_cache import host_indices as host_indices_module
from sglang.srt.mem_cache import memory_pool as memory_pool_module
from sglang.srt.mem_cache.allocation import retire_window
from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator import swa as swa_module
from sglang.srt.mem_cache.base_prefix_cache import window_sub_pool_of
from sglang.srt.mem_cache.common import evict_from_tree_cache
from sglang.srt.mem_cache.host_indices import (
    HostIndexStateError,
    host_index_views,
    use_host_indices,
    validate_host_index_mode,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache import tree_core_registry
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.unified_radix_cache import fixtures
from sglang.test.kits.unified_radix_cache.config import CacheConfig
from sglang.test.kits.unified_radix_cache.fixtures import (
    build_fixture,
    match_prefix,
    node_children,
    node_device_value,
)

register_cpu_ci(10, "base-a-test-cpu")

PAGE = 4


def _allocator(need_sort: bool, host_indices: bool) -> PagedTokenToKVPoolAllocator:
    allocator = PagedTokenToKVPoolAllocator(
        size=64 * PAGE,
        page_size=PAGE,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=None,
        need_sort=need_sort,
    )
    if host_indices:
        allocator._use_host_indices()
    return allocator


class _Rows:
    """The token slots of each live request, as a request table holds them."""

    def __init__(self):
        self.rows: dict[int, list[int]] = {}
        self.next_id = 0

    def last_loc(self, rid: int) -> int:
        row = self.rows.get(rid, [])
        return row[-1] if row else -1


class PagedAllocatorHostIndicesTest(unittest.TestCase):
    def _same(self, outs) -> bool:
        """Whether the allocators handed out slots (the same ones)."""
        if outs[0] is None:
            self.assertTrue(all(out is None for out in outs))
            return False
        for out in outs[1:]:
            self.assertEqual(out.tolist(), outs[0].tolist())
        return True

    def _extend(self, rng, rows, allocators):
        live = list(rows.rows)
        new = [rows.next_id + i for i in range(rng.randrange(1, 4))]
        rows.next_id += len(new)
        batch = live[: rng.randrange(0, len(live) + 1)] + new
        prefix = [len(rows.rows.get(r, [])) for r in batch]
        seq = [p + rng.randrange(1, 3 * PAGE) for p in prefix]
        args = (
            torch.tensor(prefix),
            torch.tensor(prefix),
            torch.tensor(seq),
            torch.tensor(seq),
            torch.tensor([rows.last_loc(r) for r in batch]),
            sum(seq) - sum(prefix),
        )
        outs = [a.alloc_extend(*args) for a in allocators]
        if not self._same(outs):
            return
        at = 0
        for r, p, s in zip(batch, prefix, seq):
            rows.rows.setdefault(r, []).extend(outs[0][at : at + s - p].tolist())
            at += s - p

    def _decode(self, rng, rows, allocators):
        live = list(rows.rows)
        batch = live[: rng.randrange(1, len(live) + 1)]
        seq = torch.tensor([len(rows.rows[r]) + 1 for r in batch])
        last = torch.tensor([rows.last_loc(r) for r in batch])
        outs = [a.alloc_decode(seq, seq, last) for a in allocators]
        if self._same(outs):
            for r, loc in zip(batch, outs[0].tolist()):
                rows.rows[r].append(loc)

    def _free(self, rng, rows, allocators):
        row = torch.tensor(rows.rows.pop(rng.choice(list(rows.rows))))
        free = rng.choice(
            [
                lambda a: a.free(row),
                lambda a: a.free_segment(row, start_pos=0),
                lambda a: a.free_page_ids(torch.unique(row // PAGE)),
            ]
        )
        group = rng.random() < 0.3
        for a in allocators:
            if group:
                a.free_group_begin()
            free(a)
            if group:
                a.free_group_end()

    def _step(self, rng, rows, allocators):
        op = rng.random()
        if op < 0.35 or not rows.rows:
            self._extend(rng, rows, allocators)
        elif op < 0.6:
            self._decode(rng, rows, allocators)
        else:
            self._free(rng, rows, allocators)

    def _check_same(self, allocators):
        device, *hosts = allocators
        for host in hosts:
            self.assertEqual(host.free_pages.device.type, "cpu")
            self.assertEqual(host.free_pages.tolist(), device.free_pages.tolist())
            self.assertEqual(
                [ids.tolist() for ids in host.staged_pages],
                [ids.tolist() for ids in device.staged_pages],
            )
            self.assertEqual(host.available_size(), device.available_size())

    def test_allocation_and_frees_match_device_indices(self):
        """Extend and decode allocations, frees by token, segment and page
        (grouped or not), the staged-free merge and sort (``need_sort``) and
        clear hand out the same slots and leave the same free list."""
        for need_sort in (False, True):
            with self.subTest(need_sort=need_sort):
                rng = random.Random(0)
                allocators = [_allocator(need_sort, h) for h in (False, True)]
                rows = _Rows()
                for step in range(600):
                    self._step(rng, rows, allocators)
                    self._check_same(allocators)
                    if step == 300:
                        for a in allocators:
                            a.clear()
                        rows.rows.clear()
                        self._check_same(allocators)


_WINDOW = 3 * PAGE


class _Server:
    """A hybrid full + SWA unified radix cache whose requests prefill fresh
    pages after their prefix hit, may retire their window, finish into the tree,
    and are evicted under pressure."""

    def __init__(
        self,
        host_indices: bool,
        tree_page_size: int | None = None,
        tree_core: str | None = None,
    ):
        cfg = CacheConfig(
            page_size=PAGE,
            components=(ComponentType.FULL, ComponentType.SWA),
            num_layers=2,
            full_attention_layer_ids=(1,),
            sliding_window_size=_WINDOW,
            kv_size=96 * PAGE,
            max_num_reqs=4,
            max_context_len=96 * PAGE,
        )
        with mock.patch.object(fixtures, "get_device", lambda: "cpu"):
            self.cache, self.allocator, self.pool = build_fixture(
                cfg,
                host_indices=host_indices,
                tree_page_size=tree_page_size,
                tree_core_backend=tree_core,
            )
        self.sub_pool = window_sub_pool_of(self.allocator)
        self.rid = 0

    def serve(self, tokens: list[int], retire: bool) -> list[int]:
        """Matches, prefills and finishes one request; returns its matched
        prefix slots."""
        match = match_prefix(self.cache, tokens)
        self.rid += 1
        req = Req(
            rid=str(self.rid),
            origin_input_text="",
            origin_input_ids=array("q", tokens),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
        )
        req.output_ids = array("q")
        req.extra_key = None
        acquire_rows(self.pool, self.pool.state, [req])
        req.prefix_len = match.device_prefix_len
        req.last_node = match.last_device_node
        prefix = self.cache.prefix_device_indices(req)
        req.lock = self.cache.lock(req.last_node)
        req.kv.protect_prefix(req.prefix_len)
        need = len(tokens) - req.prefix_len
        evict_from_tree_cache(self.cache, need + PAGE)
        lens = torch.tensor([req.prefix_len])
        seq = torch.tensor([len(tokens)])
        last = prefix[-1:] if len(prefix) else torch.tensor([-1])
        out = self.allocator.alloc_extend(lens, lens, seq, seq, last, need)
        assert out is not None
        row = req.kv.req_pool_idx
        self.pool.write((row, slice(0, req.prefix_len)), prefix)
        self.pool.write((row, slice(req.prefix_len, len(tokens))), out)
        req.kv.kv_committed_len = req.kv.kv_allocated_len = len(tokens)
        if retire:
            retire_window(req, len(tokens) - 1, self.cache)
        req.finished_reason = FINISH_LENGTH(length=0)
        req.refresh_fill_ids()
        self.cache.checkpoint(req, up_to=len(tokens))
        self.cache.free_kv_row(req.kv, [(req.kv.cache_protected_len, len(tokens))])
        self.cache.unlock(req.lock)
        self.pool.free(req)
        return prefix.tolist()


def _fail_first(owner, name: str, message: str, *, run_first: bool = False):
    """Patch ``owner.name`` so that only its first call raises; with
    ``run_first`` that call still runs before raising."""
    original = getattr(owner, name)
    calls = 0

    def fail_once(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls > 1:
            return original(*args, **kwargs)
        if run_first:
            original(*args, **kwargs)
        raise RuntimeError(message)

    return mock.patch.object(owner, name, side_effect=fail_once)


def _fail_output_copy(test, server, message: str):
    """Fail the publisher's device copy of the new slots, the second host-extend
    copy after the row-id copy. Before raising, check that the take happened:
    the new slots are mapped in the SWA map and not yet in the request table."""
    original = allocation_module.async_h2d_tensor
    seen, table = [], []

    def copy(tensor, device):
        seen.append(tensor)
        if len(seen) == 1:
            table.append(server.pool.req_to_token_host.clone())
            return original(tensor, device)
        if len(seen) > 2:
            return original(tensor, device)
        mapping = server.allocator.full_to_swa_index_mapping
        test.assertTrue(bool((mapping[tensor] > 0).all()), "take not mapped yet")
        test.assertTrue(
            torch.equal(server.pool.req_to_token_host, table[0]),
            "table already published",
        )
        raise RuntimeError(message)

    patch = mock.patch.object(allocation_module, "async_h2d_tensor", side_effect=copy)
    return patch, seen


def _make_req(rid: str, tokens: list[int]) -> Req:
    req = Req(
        rid=rid,
        origin_input_text="",
        origin_input_ids=array("q", tokens),
        sampling_params=SamplingParams(temperature=0, max_new_tokens=1),
    )
    req.output_ids = array("q")
    req.extra_key = None
    return req


def _extend_batch(server: _Server, reqs: list, lengths: list[int]):
    """A prefill batch for ``alloc_for_extend``; each request's ``prefix_len``
    is what it already holds or matched."""
    prefixes = [req.prefix_len for req in reqs]
    seq = torch.tensor(lengths, dtype=torch.int64)
    return SimpleNamespace(
        reqs=reqs,
        token_to_kv_pool_allocator=server.allocator,
        req_to_token_pool=server.pool,
        tree_cache=server.cache,
        prefix_lens=prefixes,
        extend_lens=[n - p for n, p in zip(lengths, prefixes)],
        extend_num_tokens=sum(n - p for n, p in zip(lengths, prefixes)),
        seq_lens=seq,
        seq_lens_cpu=seq,
        device="cpu",
        hisparse_coordinator=None,
        maybe_evict_swa=lambda: None,
        is_dllm=lambda: False,
        model_config=SimpleNamespace(is_encoder_decoder=False),
    )


def _swa_tombstones(cache) -> int:
    """Nodes holding full KV whose window KV the tree dropped."""
    count, stack = 0, [cache.root_node_handle()]
    while stack:
        node = stack.pop()
        stack.extend(node_children(cache, node))
        if node == cache.root_node_handle():
            continue
        full = node_device_value(cache, node, ComponentType.FULL)
        swa = node_device_value(cache, node, ComponentType.SWA)
        count += full is not None and swa is None
    return count


class UnifiedRadixCacheHostIndicesTest(unittest.TestCase):
    def _check_same(self, device: _Server, host: _Server):
        for name in ("full_attn_allocator", "swa_attn_allocator"):
            self.assertEqual(
                getattr(host.allocator, name).get_all_free_pages().tolist(),
                getattr(device.allocator, name).get_all_free_pages().tolist(),
            )
        mapping = host.allocator.full_to_swa_index_mapping
        self.assertEqual(mapping.device.type, "cpu")
        self.assertTrue(
            torch.equal(mapping, device.allocator.full_to_swa_index_mapping)
        )
        self.assertTrue(
            torch.equal(mapping, host.allocator.get_kvcache().full_to_swa_index_mapping)
        )
        self.assertTrue(
            torch.equal(host.pool.req_to_token_host, host.pool.req_to_token)
        )
        self.assertEqual(
            host.cache.all_values_flatten().tolist(),
            device.cache.all_values_flatten().tolist(),
        )

    def test_tree_matches_device_indices(self):
        """Prefix hits (and the node splits a partial hit makes), inserts,
        window retirement (SWA tombstones in the tree), and full and window
        eviction under pressure match the same slots and free the same pages."""
        rng = random.Random(1)
        servers = [_Server(host_indices=h) for h in (False, True)]
        self.assertEqual(servers[1].cache.tree_core.device.type, "cpu")
        prompts: list[list[int]] = []
        hits = tombstones = lowest_free = 0
        for _ in range(150):
            if prompts and rng.random() < 0.5:
                base = rng.choice(prompts)
                tokens = base[: rng.randrange(1, len(base) + 1)]
            else:
                tokens = []
            tokens = tokens + [
                rng.randrange(1, 50) for _ in range(rng.randrange(1, 12 * PAGE))
            ]
            prompts.append(tokens)
            retire = rng.random() < 0.5
            prefixes = [s.serve(tokens, retire) for s in servers]
            self.assertEqual(prefixes[1], prefixes[0])
            hits += bool(prefixes[0])
            tombstones = max(tombstones, _swa_tombstones(servers[1].cache))
            lowest_free = min(
                lowest_free or servers[1].allocator.full_available_size(),
                servers[1].allocator.full_available_size(),
            )
            self._check_same(*servers)
        self.assertGreater(hits, 0)
        self.assertGreater(tombstones, 0)
        self.assertLess(lowest_free, 12 * PAGE)
        for s in servers:
            s.cache.reset()
        self._check_same(*servers)


class HostModeRegressionTest(unittest.TestCase):
    def test_host_mode_disables_fused_write(self):
        allocator = _allocator(False, True)
        self.assertFalse(allocator.supports_fused_decode_write)
        before = allocator.get_all_free_pages().clone()
        with self.assertRaisesRegex(ValueError, "no fused write"):
            allocator.alloc_decode(
                torch.tensor([1]),
                torch.tensor([1]),
                None,
                req_to_token_write=(torch.empty(0), torch.empty(0)),
            )
        self.assertTrue(torch.equal(before, allocator.get_all_free_pages()))

    def test_empty_host_extend_is_a_noop(self):
        server = _Server(host_indices=True)
        before = server.pool.req_to_token_host.clone()
        batch = _extend_batch(server, [], [])
        out, rows, rows_cpu = allocation_module.alloc_for_extend(batch)
        self.assertEqual((out.numel(), rows.numel(), rows_cpu.numel()), (0, 0, 0))
        self.assertTrue(torch.equal(before, server.pool.req_to_token_host))
        self.assertTrue(torch.equal(server.pool.req_to_token, before))


class HostIndexTransactionsTest(unittest.TestCase):
    def _mixed_batch(self):
        server = _Server(host_indices=True)
        allocator, pool = server.allocator, server.pool
        rows = torch.tensor(pool.alloc_rows(2), dtype=torch.int64)
        lengths = torch.tensor([PAGE, PAGE + 1])
        zeros = torch.zeros(2, dtype=torch.int64)
        out = allocator.alloc_extend(
            zeros, zeros, lengths, lengths, torch.tensor([-1, -1]), int(lengths.sum())
        )
        for row, start, length in zip(rows.tolist(), [0, PAGE], lengths.tolist()):
            pool.write(
                (row, slice(0, length)), out[start : start + length].to(torch.int32)
            )
        batch = SimpleNamespace(
            token_to_kv_pool_allocator=allocator,
            req_to_token_pool=pool,
            req_pool_indices=rows,
            req_pool_indices_cpu=rows,
            seq_lens=lengths,
            seq_lens_cpu=lengths,
            tree_cache=server.cache,
            model_config=SimpleNamespace(is_encoder_decoder=False),
            reqs=[],
            device="cpu",
            maybe_evict_swa=lambda: None,
        )
        return server, batch

    def _snapshot(self, server):
        a, p = server.allocator, server.pool
        return (
            p.req_to_token_host.clone(),
            a.full_to_swa_index_mapping.clone(),
            sorted(a.full_attn_allocator.get_all_free_pages().tolist()),
            sorted(a.swa_attn_allocator.get_all_free_pages().tolist()),
        )

    def _check_snapshot(self, server, before):
        a, p = server.allocator, server.pool
        table, mapping, full_free, swa_free = before
        self.assertTrue(torch.equal(table, p.req_to_token_host))
        self.assertTrue(torch.equal(p.req_to_token, p.req_to_token_host))
        self.assertTrue(torch.equal(mapping, a.full_to_swa_index_mapping))
        self.assertTrue(torch.equal(mapping, a.get_kvcache().full_to_swa_index_mapping))
        self.assertEqual(
            full_free, sorted(a.full_attn_allocator.get_all_free_pages().tolist())
        )
        self.assertEqual(
            swa_free, sorted(a.swa_attn_allocator.get_all_free_pages().tolist())
        )

    def test_decode_publication_failure_restores_mirrors(self):
        server, batch = self._mixed_batch()
        before = self._snapshot(server)
        apply = server.pool._apply_host_write
        calls = 0

        def fail_once(*args):
            nonlocal calls
            apply(*args)
            calls += 1
            if calls == 1:
                raise RuntimeError("publication failure")

        with mock.patch.object(server.pool, "_apply_host_write", side_effect=fail_once):
            with self.assertRaisesRegex(RuntimeError, "publication failure"):
                allocation_module._alloc_for_decode_host(batch, 1)
        self._check_snapshot(server, before)
        self.assertFalse(server.pool._host_index_state.failed)

    def test_swa_map_copy_failure_returns_only_new_pages(self):
        server, batch = self._mixed_batch()
        before = self._snapshot(server)
        copy = swa_module.async_h2d_tensor
        calls = 0

        def fail_once(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("map copy failure")
            return copy(*args)

        last = server.pool.req_to_token_host[
            batch.req_pool_indices_cpu, batch.seq_lens_cpu - 1
        ]
        with mock.patch.object(swa_module, "async_h2d_tensor", side_effect=fail_once):
            with self.assertRaisesRegex(RuntimeError, "map copy failure"):
                server.allocator.alloc_decode(
                    batch.seq_lens + 1, batch.seq_lens_cpu + 1, last
                )
        self._check_snapshot(server, before)

    def test_activation_refuses_used_or_guarded_allocator(self):
        for used in (False, True):
            allocator = _allocator(False, False)
            if used:
                allocator.alloc(PAGE)
            else:
                allocator.set_reuse_guard_event(object())
            with self.assertRaisesRegex(RuntimeError, "fresh"):
                allocator._use_host_indices()
            self.assertFalse(allocator.host_indices)

    def test_half_enabled_mode_is_rejected(self):
        allocator = _allocator(False, True)
        pool = ReqToTokenPool(4, 16, "cpu", False)
        with self.assertRaisesRegex(RuntimeError, "together"):
            validate_host_index_mode(allocator, pool)
        allocator = _allocator(False, False)
        pool._use_host_indices()
        with self.assertRaisesRegex(RuntimeError, "together"):
            validate_host_index_mode(allocator, pool)

    def test_default_off_window_wrapper_does_not_require_swa_children(self):
        wrapper = SimpleNamespace(has_window_pool=True, logical_attn_allocator=object())
        pool = SimpleNamespace(req_to_token_host=None)
        validate_host_index_mode(wrapper, pool)

    def test_host_swa_tail_failure_rolls_back_both_pools(self):
        server = _Server(host_indices=True)
        before = self._snapshot(server)
        allocator = server.allocator
        zero, lengths = torch.zeros(1, dtype=torch.int64), torch.tensor([3 * PAGE])
        copy = swa_module.async_h2d_tensor
        calls = 0

        def fail_once(*args):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise RuntimeError("tail clear failure")
            return copy(*args)

        with mock.patch.object(swa_module, "async_h2d_tensor", side_effect=fail_once):
            with self.assertRaisesRegex(RuntimeError, "tail clear failure"):
                allocator.alloc_extend_swa_tail(
                    zero, zero, lengths, lengths, torch.tensor([-1]), 3 * PAGE, PAGE
                )
        self._check_snapshot(server, before)

    def test_host_release_rejects_padding_and_negative_ids(self):
        for slot in (-1, 0):
            server, _ = self._mixed_batch()
            before = self._snapshot(server)
            with self.assertRaisesRegex(ValueError, "padding or negative"):
                server.allocator.free(torch.tensor([slot]))
            self._check_snapshot(server, before)

    def test_child_only_host_mode_is_rejected(self):
        server = _Server(host_indices=False)
        a, p = server.allocator, server.pool
        a.full_attn_allocator._use_host_indices()
        with self.assertRaisesRegex(RuntimeError, "together"):
            validate_host_index_mode(a, p)

    def test_incompatible_allocator_subclass_is_rejected_before_activation(self):
        class DeviceOnlyAllocator(PagedTokenToKVPoolAllocator):
            def alloc_extend(self, *args, **kwargs):
                raise AssertionError(
                    "device-only implementation cannot use host indices"
                )

        allocator = DeviceOnlyAllocator(256, PAGE, torch.bfloat16, "cpu", None, False)
        pool = ReqToTokenPool(4, 16, "cpu", False)
        with self.assertRaisesRegex(ValueError, "does not support host indices"):
            use_host_indices(allocator, pool)
        self.assertFalse(allocator.host_indices)
        self.assertIsNone(pool.req_to_token_host)

    def test_default_off_paths_do_not_call_host_failure_or_copy_helpers(self):
        from sglang.srt.mem_cache.allocator import paged as paged_module

        server = _Server(host_indices=False)
        zero, lengths = torch.zeros(1, dtype=torch.int64), torch.tensor([3])
        with (
            mock.patch.object(
                paged_module,
                "check_host_index_state",
                side_effect=AssertionError("host failure check"),
            ),
            mock.patch.object(
                host_indices_module.HostIndexState,
                "check",
                side_effect=AssertionError("host failure check"),
            ),
            mock.patch.object(
                host_indices_module.HostIndexState,
                "mutation",
                side_effect=AssertionError("host mutation guard"),
            ),
            mock.patch.object(
                swa_module,
                "async_h2d_tensor",
                side_effect=AssertionError("host mapping copy"),
            ),
            mock.patch.object(
                memory_pool_module,
                "async_h2d_tensor",
                side_effect=AssertionError("host table copy"),
            ),
        ):
            out = server.allocator.alloc_extend(
                zero, zero, lengths, lengths, torch.tensor([-1]), 3
            )
            server.pool.write((1, slice(0, 3)), out.to(torch.int32))
            server.allocator.free(out)

    def test_joint_activation_restores_both_children_after_table_failure(self):
        server = _Server(host_indices=False)
        allocator, pool = server.allocator, server.pool
        leaves = allocator.host_index_allocators()
        free_pages = tuple(leaf.free_pages for leaf in leaves)
        device_mapping = allocator.full_to_swa_index_mapping
        flags = tuple(leaf.supports_fused_decode_write for leaf in leaves)
        with mock.patch.object(
            pool,
            "_use_host_indices",
            side_effect=MemoryError("table activation failed"),
        ):
            with self.assertRaisesRegex(MemoryError, "table activation failed"):
                use_host_indices(allocator, pool)
        self.assertFalse(allocator.host_indices)
        self.assertIs(allocator.full_to_swa_index_mapping, device_mapping)
        self.assertIsNone(pool.req_to_token_host)
        for leaf, pages, fused in zip(leaves, free_pages, flags):
            self.assertFalse(leaf.host_indices)
            self.assertIs(leaf.free_pages, pages)
            self.assertEqual(leaf.supports_fused_decode_write, fused)
        validate_host_index_mode(allocator, pool)
        use_host_indices(allocator, pool)
        self.assertTrue(allocator.host_indices)
        validate_host_index_mode(allocator, pool)

    def test_host_bookkeeping_rejects_beam_admission_without_mutation(self):
        server = _Server(host_indices=True)
        allocator, pool = server.allocator, server.pool
        before = self._snapshot(server)
        rows_before = list(pool.free_slots)
        group = object()
        req = SimpleNamespace(
            sampling_params=SimpleNamespace(beam_width=2), beam_group=group
        )
        coordinator = SimpleNamespace(
            req_to_token_pool=pool, spec_algorithm=SimpleNamespace(is_none=lambda: True)
        )
        with (
            mock.patch.object(
                pool, "alloc_rows", side_effect=AssertionError("member rows allocated")
            ) as alloc_rows,
            mock.patch.object(
                beam_coordinator_module,
                "get_disagg",
                return_value=SimpleNamespace(disaggregation_mode="null"),
            ),
            mock.patch.object(
                beam_coordinator_module,
                "get_schedule",
                return_value=SimpleNamespace(page_size=allocator.page_size),
            ),
        ):
            error = BeamCoordinator.validate_and_init(coordinator, req, object())
        self.assertEqual(
            error, "Beam search is not supported with host index bookkeeping."
        )
        alloc_rows.assert_not_called()
        self.assertEqual(pool.free_slots, rows_before)
        self.assertIs(req.beam_group, group)
        self._check_snapshot(server, before)


class _FailingWrites:
    """A host map whose writes raise; reads go to the real tensor."""

    def __init__(self, tensor):
        self._tensor = tensor

    def __getitem__(self, key):
        return self._tensor[key]

    def __setitem__(self, key, value):
        raise RuntimeError("host map write failure")

    def __getattr__(self, name):
        return getattr(self._tensor, name)


class HostIndexOwnershipTest(unittest.TestCase):
    """Shared failure state, the extend transaction and its boundaries."""

    def _state(self, server):
        return server.pool._host_index_state

    def _held_and_fresh(self, server):
        """A chunked request holding a partial page plus a new request that
        shares its tree prefix, as one prefill batch."""
        shared = list(range(1, PAGE + 1))
        server.serve(shared + [99], retire=False)
        held = _make_req("held", shared + list(range(100, 100 + 2 * PAGE)))
        match = match_prefix(server.cache, held.origin_input_ids.tolist())
        held.prefix_len, held.last_node = (
            match.device_prefix_len,
            match.last_device_node,
        )
        held.lock = server.cache.lock(held.last_node)
        held.kv.protect_prefix(held.prefix_len)
        self.assertEqual(held.prefix_len, PAGE)
        allocation_module.alloc_for_extend(_extend_batch(server, [held], [PAGE + 2]))
        held.kv.kv_committed_len = held.kv.kv_allocated_len = PAGE + 2
        held.prefix_len = PAGE + 2
        fresh = _make_req("fresh", shared + list(range(200, 200 + PAGE + 1)))
        match = match_prefix(server.cache, fresh.origin_input_ids.tolist())
        fresh.prefix_len, fresh.last_node = (
            match.device_prefix_len,
            match.last_device_node,
        )
        fresh.lock = server.cache.lock(fresh.last_node)
        fresh.kv.protect_prefix(fresh.prefix_len)
        self.assertEqual(fresh.prefix_len, PAGE)
        return (
            held,
            fresh,
            _extend_batch(server, [held, fresh], [3 * PAGE, 2 * PAGE + 1]),
        )

    def _snapshot(self, server):
        return HostIndexTransactionsTest._snapshot(self, server) + (
            sorted(server.pool.free_slots),
        )

    def _check_parity(self, server):
        a, p = server.allocator, server.pool
        self.assertTrue(torch.equal(p.req_to_token, p.req_to_token_host))
        self.assertTrue(
            torch.equal(
                a.full_to_swa_index_mapping, a.get_kvcache().full_to_swa_index_mapping
            )
        )

    def _check_denied(self, server):
        a, p = server.allocator, server.pool
        self.assertTrue(self._state(server).failed)
        for read in (
            lambda: p.bookkeeping_req_to_token,
            lambda: p.req_to_token_host[1],
            lambda: a.full_to_swa_index_mapping[1],
            lambda: a.translate_loc_from_full_to_swa(torch.tensor([PAGE])),
            lambda: host_index_views(p, a),
            lambda: validate_host_index_mode(a, p),
            lambda: p.alloc_rows(1),
            lambda: p.free_rows([1]),
            lambda: a.alloc_extend(
                torch.zeros(1),
                torch.zeros(1),
                torch.ones(1),
                torch.ones(1),
                torch.tensor([-1]),
                1,
            ),
            lambda: a.free(torch.tensor([PAGE])),
            lambda: a.clear(),
        ):
            with self.assertRaisesRegex(HostIndexStateError, "restart before reusing"):
                read()

    def test_activation_shares_one_state(self):
        server = _Server(host_indices=True)
        state = self._state(server)
        leaves = server.allocator.host_index_allocators()
        self.assertIsNotNone(state)
        for owner in (server.allocator, *leaves):
            self.assertIs(owner._host_index_state, state)
        off = _Server(host_indices=False)
        self.assertIsNone(off.pool._host_index_state)
        self.assertIsNone(host_index_views(off.pool, off.allocator))
        views = host_index_views(server.pool, server.allocator)
        self.assertIs(views.req_to_token, server.pool.req_to_token_host)
        self.assertIs(
            views.full_to_swa_index_mapping, server.allocator.full_to_swa_index_mapping
        )

    def test_extend_publication_failure_is_undone_and_retry_succeeds(self):
        for stage in (
            "row_copy_before_take",
            "output_copy_after_map",
            "table_apply",
            "map_copy",
            "swa_take",
        ):
            server = _Server(host_indices=True)
            held, fresh, batch = self._held_and_fresh(server)
            before = self._snapshot(server)
            seen = None
            if stage == "row_copy_before_take":
                patch = mock.patch.object(
                    allocation_module,
                    "async_h2d_tensor",
                    side_effect=RuntimeError("publication fault"),
                )
            elif stage == "output_copy_after_map":
                patch, seen = _fail_output_copy(self, server, "publication fault")
            elif stage == "table_apply":
                patch = _fail_first(
                    server.pool,
                    "_apply_host_write",
                    "publication fault",
                    run_first=True,
                )
            elif stage == "map_copy":
                patch = _fail_first(swa_module, "async_h2d_tensor", "publication fault")
            else:
                patch = mock.patch.object(
                    server.allocator.swa_attn_allocator,
                    "alloc_extend",
                    side_effect=RuntimeError("publication fault"),
                )
            with patch:
                with self.assertRaisesRegex(RuntimeError, "publication fault"):
                    allocation_module.alloc_for_extend(batch)
            if seen is not None:
                self.assertEqual(len(seen), 2, "fault fired at the output copy")
            self.assertFalse(self._state(server).failed, stage)
            HostIndexTransactionsTest._check_snapshot(self, server, before[:4])
            self.assertEqual(sorted(server.pool.free_slots), before[4])
            self.assertIsNone(fresh.kv.req_pool_idx)
            self.assertIsNotNone(held.kv.req_pool_idx)
            allocation_module.alloc_for_extend(batch)
            self._check_parity(server)

    def test_failed_undo_latches_without_row_recycling(self):
        server = _Server(host_indices=True)
        held, fresh, batch = self._held_and_fresh(server)
        with (
            mock.patch.object(
                server.pool,
                "_apply_host_write",
                side_effect=RuntimeError("publication fault"),
            ),
            mock.patch.object(
                server.pool, "write", side_effect=RuntimeError("undo fault")
            ),
        ):
            with self.assertRaisesRegex(HostIndexStateError, "rollback failed"):
                allocation_module.alloc_for_extend(batch)
        self.assertIsNotNone(fresh.kv.req_pool_idx)
        self.assertNotIn(fresh.kv.req_pool_idx, server.pool.free_slots)
        self._check_denied(server)
        with self.assertRaisesRegex(HostIndexStateError, "restart before reusing"):
            allocation_module.alloc_for_extend(batch)

    def test_post_publication_failure_latches_without_row_recycling(self):
        server = _Server(host_indices=True)
        held, fresh, batch = self._held_and_fresh(server)
        with mock.patch.object(
            server.cache,
            "maybe_hand_to_session",
            side_effect=RuntimeError("session handoff fault"),
        ):
            with self.assertRaisesRegex(HostIndexStateError, "after mutation"):
                allocation_module.alloc_for_extend(batch)
        row = fresh.kv.req_pool_idx
        self.assertIsNotNone(row)
        self.assertNotIn(row, server.pool.free_slots)
        self._check_denied(server)

    def test_streaming_session_is_rejected_before_any_mutation(self):
        for streaming in (True, False):
            server = _Server(host_indices=True)
            req = _make_req("stream", [1, 2, 3])
            req.prefix_len = 0
            req.session = SimpleNamespace(streaming=streaming, session_id="s")
            batch = _extend_batch(server, [req], [3])
            evicted = []
            batch.maybe_evict_swa = lambda: evicted.append(True)
            before = self._snapshot(server)
            generation = server.pool.req_generation.clone()
            if streaming:
                with self.assertRaisesRegex(NotImplementedError, "streaming"):
                    allocation_module.alloc_for_extend(batch)
                self.assertEqual(evicted, [])
                self.assertIsNone(req.kv.req_pool_idx)
                HostIndexTransactionsTest._check_snapshot(self, server, before[:4])
                self.assertEqual(sorted(server.pool.free_slots), before[4])
                self.assertTrue(torch.equal(generation, server.pool.req_generation))
                self.assertFalse(self._state(server).failed)
            else:
                allocation_module.alloc_for_extend(batch)
                self.assertEqual(evicted, [True])
                self.assertIsNotNone(req.kv.req_pool_idx)

    def test_req_generation_never_rewinds(self):
        server = _Server(host_indices=True)
        pool = server.pool
        seen = []

        def bind(name):
            req = _make_req(name, [1, 2, 3])
            req.prefix_len = 0
            return req, _extend_batch(server, [req], [3])

        req, batch = bind("first")
        allocation_module.alloc_for_extend(batch)
        row = req.kv.req_pool_idx
        seen.append(int(pool.req_generation[row]))
        witness = seen[-1]
        server.cache.free_kv_row(req.kv, [(0, 3)])
        pool.free(req)
        req, batch = bind("failed")
        with _fail_first(pool, "_apply_host_write", "publication fault"):
            with self.assertRaisesRegex(RuntimeError, "publication fault"):
                allocation_module.alloc_for_extend(batch)
        self.assertIsNone(req.kv.req_pool_idx)
        seen.append(int(pool.req_generation[row]))
        req, batch = bind("rebound")
        allocation_module.alloc_for_extend(batch)
        self.assertEqual(req.kv.req_pool_idx, row)
        seen.append(int(pool.req_generation[row]))
        server.cache.free_kv_row(req.kv, [(0, 3)])
        pool.free(req)
        pool.clear()
        seen.append(int(pool.req_generation[row]))
        self.assertEqual(seen, [witness, witness + 1, witness + 2, witness + 2])
        self.assertNotEqual(int(pool.req_generation[row]), witness)

    def test_map_clear_failure_after_first_mutation_latches(self):
        server, _ = HostIndexTransactionsTest._mixed_batch(self)
        allocator = server.allocator
        target = torch.tensor([PAGE])
        device_map = allocator.get_kvcache().full_to_swa_index_mapping
        self.assertNotEqual(int(device_map[PAGE]), 0)
        allocator.full_to_swa_index_mapping = _FailingWrites(
            allocator.full_to_swa_index_mapping
        )
        with self.assertRaisesRegex(HostIndexStateError, "after mutation"):
            allocator.clear_full_to_swa_mapping(target)
        self.assertEqual(int(device_map[PAGE]), 0)
        self._check_denied(server)

    def test_reset_failure_after_first_mutation_latches(self):
        server, _ = HostIndexTransactionsTest._mixed_batch(self)
        allocator = server.allocator
        swa_free = allocator.swa_attn_allocator.available_size()
        with mock.patch.object(
            allocator.full_attn_allocator,
            "clear",
            side_effect=RuntimeError("reset fault"),
        ):
            with self.assertRaisesRegex(HostIndexStateError, "after mutation"):
                allocator.clear()
        self.assertGreater(allocator.swa_attn_allocator.available_size(), swa_free)
        self._check_denied(server)

    def test_free_failure_after_first_mutation_latches(self):
        server, batch = HostIndexTransactionsTest._mixed_batch(self)
        allocator = server.allocator
        row = server.pool.req_to_token_host[int(batch.req_pool_indices_cpu[0]), :PAGE]
        with mock.patch.object(
            allocator.full_attn_allocator,
            "free",
            side_effect=RuntimeError("full free fault"),
        ):
            with self.assertRaisesRegex(HostIndexStateError, "after mutation"):
                allocator.free(row.long())
        self._check_denied(server)

    def test_free_failure_before_mutation_is_retry_safe(self):
        server, batch = HostIndexTransactionsTest._mixed_batch(self)
        allocator = server.allocator
        row = server.pool.req_to_token_host[int(batch.req_pool_indices_cpu[0]), :PAGE]
        before = HostIndexTransactionsTest._snapshot(self, server)
        with mock.patch.object(
            swa_module,
            "async_h2d_tensor",
            side_effect=RuntimeError("index copy fault"),
        ):
            with self.assertRaisesRegex(RuntimeError, "index copy fault"):
                allocator.free(row.long())
        self.assertFalse(self._state(server).failed)
        HostIndexTransactionsTest._check_snapshot(self, server, before)
        allocator.free(row.long())
        self._check_parity(server)

    def test_unsupported_modes_are_rejected_before_mutation(self):
        server = _Server(host_indices=True)
        req = _make_req("unsupported", [1, 2, 3])
        req.prefix_len = 0
        cases = {
            "prefix cache": dict(
                tree_cache=SimpleNamespace(
                    supports_host_index_bookkeeping=lambda: False
                )
            ),
            "decoder-only": dict(model_config=SimpleNamespace(is_encoder_decoder=True)),
            "HiSparse": dict(hisparse_coordinator=object()),
            "DLLM": dict(is_dllm=lambda: True),
        }
        for message, fields in cases.items():
            batch = _extend_batch(server, [req], [3])
            for name, value in fields.items():
                setattr(batch, name, value)
            before = self._snapshot(server)
            with self.assertRaisesRegex(NotImplementedError, message):
                allocation_module.alloc_for_extend(batch)
            HostIndexTransactionsTest._check_snapshot(self, server, before[:4])
            self.assertEqual(sorted(server.pool.free_slots), before[4])
            self.assertIsNone(req.kv.req_pool_idx)
        before = self._snapshot(server)
        rows = torch.tensor([1], dtype=torch.int64)
        decode = SimpleNamespace(
            reqs=[req],
            token_to_kv_pool_allocator=server.allocator,
            req_to_token_pool=server.pool,
            tree_cache=server.cache,
            req_pool_indices=rows,
            req_pool_indices_cpu=rows,
            seq_lens=torch.tensor([PAGE]),
            seq_lens_cpu=torch.tensor([PAGE]),
            device="cpu",
            maybe_evict_swa=lambda: self.fail("evicted before refusal"),
            hisparse_coordinator=None,
            model_config=SimpleNamespace(is_encoder_decoder=False),
        )
        for tree_page in (PAGE + 2, 0, -PAGE):
            with mock.patch.object(
                type(server.cache),
                "page_size",
                new_callable=mock.PropertyMock,
                return_value=tree_page,
            ):
                batch = _extend_batch(server, [req], [3])
                batch.maybe_evict_swa = lambda: self.fail("evicted before refusal")
                with self.assertRaisesRegex(NotImplementedError, "multiple"):
                    allocation_module.alloc_for_extend(batch)
                with self.assertRaisesRegex(NotImplementedError, "multiple"):
                    allocation_module.alloc_for_decode(decode, 1)
        with get_parallel().override(dcp_enabled=True):
            with self.assertRaisesRegex(NotImplementedError, "context parallelism"):
                allocation_module.alloc_for_extend(_extend_batch(server, [req], [3]))
        HostIndexTransactionsTest._check_snapshot(self, server, before[:4])
        self.assertEqual(sorted(server.pool.free_slots), before[4])
        self.assertIsNone(req.kv.req_pool_idx)
        with self.assertRaisesRegex(ValueError, "row allocation hooks"):
            server.pool.register_on_alloc_rows(lambda rows: None)
        with self.assertRaisesRegex(NotImplementedError, "speculative"):
            allocation_module.alloc_for_spec_decode(
                server.cache,
                server.pool,
                reqs=[],
                req_pool_indices=None,
                cur_kv_lens=None,
                cur_kv_lens_cpu=None,
                nxt_kv_lens=None,
                nxt_kv_lens_cpu=None,
                num_needed_tokens=0,
            )
        with self.assertRaisesRegex(ValueError, "aux"):
            server.pool.attach_aux_cache(object())
        with self.assertRaisesRegex(ValueError, "document KV reuse"):
            server.cache.enable_uocr_doc_reuse(object())
        self.assertIsNone(server.cache.uocr_doc_reuse)
        self.assertFalse(self._state(server).failed)

    def test_kv_canary_table_perturbation_is_refused(self):
        from sglang.srt.kv_canary.perturb import req_to_token as perturb

        server = _Server(host_indices=True)
        entries = [
            SimpleNamespace(req_pool_idx=1, position=0, value=PAGE),
            SimpleNamespace(req_pool_idx=1, position=1, value=PAGE + 1),
        ]
        before = server.pool.req_to_token.clone()
        with (
            mock.patch.object(
                perturb,
                "should_run_perturbation",
                side_effect=AssertionError("draw before refusal"),
            ),
            mock.patch.object(perturb, "collect_active_slots", return_value=entries),
        ):
            with self.assertRaisesRegex(NotImplementedError, "host indices"):
                perturb.run(
                    maybe_inaccurate_forward_batch=None,
                    config=SimpleNamespace(req_to_token_prob=0.01),
                    req_to_token_pool=server.pool,
                    warmup_gate=None,
                )
        with mock.patch.object(
            perturb, "should_run_perturbation", return_value=False
        ) as draw:
            perturb.run(
                maybe_inaccurate_forward_batch=None,
                config=SimpleNamespace(req_to_token_prob=0.0),
                req_to_token_pool=server.pool,
                warmup_gate=None,
            )
        draw.assert_called_once()
        self.assertTrue(torch.equal(before, server.pool.req_to_token))

    def test_activation_scope(self):
        class StatefulTable(ReqToTokenPool):
            pass

        allocator = _allocator(False, False)
        with self.assertRaisesRegex(ValueError, "request table"):
            use_host_indices(allocator, StatefulTable(4, 16, "cpu", False))
        pool = ReqToTokenPool(4, 16, "cpu", False)
        pool.holds_state_slots = True
        with self.assertRaisesRegex(ValueError, "without state"):
            use_host_indices(allocator, pool)
        pool = ReqToTokenPool(4, 16, "cpu", False)
        with mock.patch.object(
            host_indices_module,
            "context_parallel_mode",
            return_value="context-parallel sharded KV",
        ):
            with self.assertRaisesRegex(ValueError, "context-parallel"):
                use_host_indices(allocator, pool)
        self.assertFalse(allocator.host_indices)
        self.assertIsNone(pool._host_index_state)
        pool.alloc_rows(1)
        with self.assertRaisesRegex(RuntimeError, "fresh request table"):
            use_host_indices(allocator, pool)

    def test_registered_decode_allocator_cannot_bypass_host_mode(self):
        server, batch = HostIndexTransactionsTest._mixed_batch(self)
        with mock.patch.dict(
            allocation_module.ALLOC_FOR_DECODE_FUNCS,
            {"cpu": mock.Mock(side_effect=AssertionError("registered allocator"))},
        ):
            allocation_module.alloc_for_decode(batch, 1)
        self._check_parity(server)
        off = SimpleNamespace(
            req_to_token_pool=SimpleNamespace(req_to_token_host=None), device="cpu"
        )
        registered = mock.Mock(return_value="registered")
        with mock.patch.dict(
            allocation_module.ALLOC_FOR_DECODE_FUNCS, {"cpu": registered}
        ):
            self.assertEqual(allocation_module.alloc_for_decode(off, 1), "registered")


class CoarserTreePageHostIndicesTest(unittest.TestCase):
    """A prefix tree at twice the allocator page, as a registered cache may
    build it: host mode allocates, publishes and undoes in allocator pages and
    hands out the same slots as device bookkeeping."""

    TREE = 2 * PAGE

    def _servers(self):
        return [_Server(host, tree_page_size=self.TREE) for host in (False, True)]

    def _req(self, server, rid, tokens):
        req = _make_req(rid, tokens)
        match = match_prefix(server.cache, tokens)
        req.prefix_len = match.device_prefix_len
        req.last_node = match.last_device_node
        req.lock = server.cache.lock(req.last_node)
        req.kv.protect_prefix(req.prefix_len)
        return req

    def _extend(self, server, reqs, lengths):
        out = allocation_module.alloc_for_extend(_extend_batch(server, reqs, lengths))
        for req, n in zip(reqs, lengths):
            req.kv.kv_committed_len = req.kv.kv_allocated_len = n
            req.prefix_len = n
        return out[0]

    def _decode(self, server, reqs):
        rows = torch.tensor([r.kv.req_pool_idx for r in reqs], dtype=torch.int64)
        lengths = torch.tensor([r.prefix_len for r in reqs], dtype=torch.int64)
        batch = SimpleNamespace(
            reqs=reqs,
            token_to_kv_pool_allocator=server.allocator,
            req_to_token_pool=server.pool,
            tree_cache=server.cache,
            req_pool_indices=rows,
            req_pool_indices_cpu=rows,
            seq_lens=lengths,
            seq_lens_cpu=lengths,
            device="cpu",
            maybe_evict_swa=lambda: None,
            hisparse_coordinator=None,
            model_config=SimpleNamespace(is_encoder_decoder=False),
        )
        out = allocation_module.alloc_for_decode(batch, 1)
        for req in reqs:
            req.kv.kv_committed_len = req.kv.kv_allocated_len = req.prefix_len + 1
            req.prefix_len += 1
        return out

    def _finish(self, server, req):
        n = req.prefix_len
        req.finished_reason = FINISH_LENGTH(length=0)
        req.refresh_fill_ids()
        server.cache.checkpoint(req, up_to=n)
        server.cache.free_kv_row(req.kv, [(req.kv.cache_protected_len, n)])
        server.cache.unlock(req.lock)
        server.pool.free(req)

    def _prepare(self, server):
        """A finished seed in the tree, then a chunked request holding a partial
        allocator page and a new request, both matching one tree page."""
        shared = list(range(1, self.TREE + 1))
        seed = self._req(server, "seed", shared + [7, 7, 7, 7])
        self._extend(server, [seed], [self.TREE + 4])
        self._finish(server, seed)
        held = self._req(server, "held", shared + list(range(100, 140)))
        fresh = self._req(server, "fresh", shared + list(range(200, 240)))
        self.assertEqual((held.prefix_len, fresh.prefix_len), (self.TREE, self.TREE))
        self._extend(server, [held], [self.TREE + 3])
        return held, fresh

    def _state(self, server):
        a, p = server.allocator, server.pool
        return (
            p.req_to_token.clone(),
            a.get_kvcache().full_to_swa_index_mapping.clone(),
            sorted(a.full_attn_allocator.get_all_free_pages().tolist()),
            sorted(a.swa_attn_allocator.get_all_free_pages().tolist()),
            sorted(p.free_slots),
        )

    def _assert_same(self, a, b):
        self.assertTrue(torch.equal(a[0], b[0]))
        self.assertTrue(torch.equal(a[1], b[1]))
        self.assertEqual(a[2:], b[2:])

    def test_mixed_extend_decode_and_finish_match_device_bookkeeping(self):
        outs, states = [], []
        for server in self._servers():
            held, fresh = self._prepare(server)
            lengths = [self.TREE + 3 + 2 * PAGE + 1, self.TREE + PAGE + 1]
            steps = [self._extend(server, [held, fresh], lengths).tolist()]
            steps.append(self._decode(server, [held, fresh]).tolist())
            steps.append(self._decode(server, [held, fresh]).tolist())
            states.append(self._state(server))
            for req in (held, fresh):
                self._finish(server, req)
            states.append(self._state(server))
            outs.append((steps, server.cache.all_values_flatten().tolist()))
            if server.pool._host_index_state is not None:
                self.assertTrue(
                    torch.equal(server.pool.req_to_token_host, server.pool.req_to_token)
                )
                self.assertTrue(
                    torch.equal(
                        server.allocator.full_to_swa_index_mapping,
                        server.allocator.get_kvcache().full_to_swa_index_mapping,
                    )
                )
        self.assertEqual(outs[1], outs[0])
        self._assert_same(states[2], states[0])
        self._assert_same(states[3], states[1])


class _ReadTripwire:
    """A device mirror host paths may write but must not read."""

    def __init__(self, tensor):
        self._tensor = tensor

    def __getitem__(self, key):
        raise AssertionError("host path read a device mirror")

    def __setitem__(self, key, value):
        self._tensor[key] = value

    def index_fill_(self, *args):
        return self._tensor.index_fill_(*args)

    def __getattr__(self, name):
        if name in ("device", "dtype", "shape"):
            return getattr(self._tensor, name)
        raise AssertionError(f"host path used device mirror .{name}")


class HostIndexBoundaryTest(unittest.TestCase):
    """Reads stay on the host; latched and half-enabled owners refuse."""

    def test_host_paths_do_not_read_device_mirrors(self):
        for tree_page in (PAGE, 2 * PAGE):
            flow = CoarserTreePageHostIndicesTest()
            flow.TREE = tree_page
            server = _Server(True, tree_page_size=tree_page)
            pool, allocator = server.pool, server.allocator
            kvcache = allocator.get_kvcache()
            table, mapping = pool.req_to_token, allocator._device_full_to_swa
            alias = kvcache.full_to_swa_index_mapping
            pool.req_to_token = _ReadTripwire(table)
            allocator._device_full_to_swa = _ReadTripwire(mapping)
            kvcache.full_to_swa_index_mapping = _ReadTripwire(alias)
            retired = []
            try:
                held, fresh = flow._prepare(server)
                lengths = [tree_page + 3 + 6 * PAGE + 1, tree_page + PAGE + 1]
                flow._extend(server, [held, fresh], lengths)
                protected = held.kv.cache_protected_len
                for _ in range(2):
                    if tree_page == PAGE:
                        retire_window(held, held.prefix_len - 1, server.cache)
                        retired.append(held.kv.get_evicted_seqlen(server.sub_pool))
                    flow._decode(server, [held, fresh])
                for req in (held, fresh):
                    flow._finish(server, req)
            finally:
                pool.req_to_token, allocator._device_full_to_swa = table, mapping
                kvcache.full_to_swa_index_mapping = alias
            if tree_page == PAGE:
                # Past the protected prefix: retirement freed window rows.
                self.assertGreater(retired[0], protected)
                self.assertGreaterEqual(retired[1], retired[0])
            self.assertTrue(torch.equal(pool.req_to_token_host, table))
            self.assertTrue(torch.equal(allocator.full_to_swa_index_mapping, mapping))

    def test_latched_map_writes_refuse_before_touching_either_mirror(self):
        server, _ = HostIndexTransactionsTest._mixed_batch(self)
        allocator = server.allocator
        device_map = allocator.get_kvcache().full_to_swa_index_mapping
        before = device_map.clone()
        allocator._host_index_state.fail()
        empty = torch.empty(0, dtype=torch.int64)
        target = torch.tensor([PAGE])
        for call in (
            lambda: allocator.set_full_to_swa_mapping(empty, empty),
            lambda: allocator.set_full_to_swa_mapping(target, target),
            lambda: allocator.clear_full_to_swa_mapping(empty),
            lambda: allocator.clear_full_to_swa_mapping(target),
        ):
            with self.assertRaisesRegex(HostIndexStateError, "restart before reusing"):
                call()
        self.assertTrue(torch.equal(before, device_map))

    def test_paged_group_free_failure_after_first_mutation_latches(self):
        allocator = _allocator(False, True)
        out = allocator.alloc(2 * PAGE)
        allocator.free_group_begin()
        allocator.free(out[:PAGE])
        allocator.free_page_ids(torch.tensor([int(out[PAGE]) // PAGE]))
        with mock.patch.object(
            allocator, "_release_page_ids", side_effect=RuntimeError("release fault")
        ):
            with self.assertRaisesRegex(HostIndexStateError, "after mutation"):
                allocator.free_group_end()
        self.assertTrue(allocator._host_index_state.failed)
        for call in (allocator.free_group_end, lambda: allocator.alloc(PAGE)):
            with self.assertRaisesRegex(HostIndexStateError, "restart before reusing"):
                call()

    def test_context_parallelism_is_refused_before_mutation(self):
        """Published decode context parallelism, on a CPU device, with no device
        predicate mocked."""
        allocator = _allocator(False, False)
        pool = ReqToTokenPool(4, 16, "cpu", False)
        with get_parallel().override(dcp_enabled=True):
            with self.assertRaisesRegex(ValueError, "decode context parallelism"):
                use_host_indices(allocator, pool)
        self.assertFalse(allocator.host_indices)
        self.assertIsNone(pool._host_index_state)
        with get_parallel().override(dcp_enabled=False):
            use_host_indices(allocator, pool)
        self.assertIsNotNone(pool._host_index_state)
        server, batch = HostIndexTransactionsTest._mixed_batch(self)
        batch.maybe_evict_swa = lambda: self.fail("evicted before refusal")
        before = HostIndexTransactionsTest._snapshot(self, server)
        with get_parallel().override(dcp_enabled=True):
            with self.assertRaisesRegex(NotImplementedError, "context parallelism"):
                allocation_module.alloc_for_decode(batch, 1)
        HostIndexTransactionsTest._check_snapshot(self, server, before)
        from sglang.srt import runtime_context

        class Unpublished:
            @property
            def dcp_enabled(self):
                raise RuntimeError(
                    "derived parallel width 'dcp_enabled' is not available"
                )

        class Broken:
            @property
            def dcp_enabled(self):
                raise ValueError("config namespace 'parallel' not published")

        with mock.patch.object(runtime_context, "get_parallel", Unpublished):
            self.assertIsNone(host_indices_module.context_parallel_mode())
        with mock.patch.object(runtime_context, "get_parallel", Broken):
            with self.assertRaisesRegex(ValueError, "not published"):
                host_indices_module.context_parallel_mode()

    def test_tree_built_before_activation_is_refused_before_effects(self):
        server = _Server(host_indices=False)
        use_host_indices(server.allocator, server.pool)
        self.assertIsNotNone(server.pool._host_index_state)
        self.assertFalse(server.cache.supports_host_index_bookkeeping())
        req = _make_req("late", [1, 2, 3])
        req.prefix_len = 0
        batch = _extend_batch(server, [req], [3])
        batch.maybe_evict_swa = lambda: self.fail("evicted before refusal")
        before = HostIndexOwnershipTest._snapshot(self, server)
        generation = server.pool.req_generation.clone()
        with self.assertRaisesRegex(NotImplementedError, "prefix cache"):
            allocation_module.alloc_for_extend(batch)
        HostIndexTransactionsTest._check_snapshot(self, server, before[:4])
        self.assertEqual(sorted(server.pool.free_slots), before[4])
        self.assertTrue(torch.equal(generation, server.pool.req_generation))
        self.assertIsNone(req.kv.req_pool_idx)
        built = _Server(host_indices=True)
        self.assertTrue(built.cache.supports_host_index_bookkeeping())

    def test_custom_tree_core_is_refused_in_host_mode_before_construction(self):
        built = []

        def custom_core(params, components):
            built.append(params)
            return tree_core_registry._TREE_CORE_REGISTRY["python"](params, components)

        name = "host-index-test-custom-core"
        with mock.patch.dict(tree_core_registry._TREE_CORE_REGISTRY):
            tree_core_registry.register_tree_core_backend(name, custom_core)
            with self.assertRaisesRegex(ValueError, "built-in Python TreeCore"):
                _Server(host_indices=True, tree_core=name)
            self.assertEqual(built, [])
            off = _Server(host_indices=False, tree_core=name)
            self.assertEqual(len(built), 1)
            self.assertEqual(off.cache._tree_core_backend, name)
            with self.assertRaisesRegex(ValueError, "already registered"):
                tree_core_registry.register_tree_core_backend("python", custom_core)
        on = _Server(host_indices=True)
        self.assertEqual(on.cache._tree_core_backend, "python")
        self.assertTrue(on.cache.supports_host_index_bookkeeping())

    def test_rust_tree_core_resolves_to_python_in_host_mode_on_cpu(self):
        def params(allocator):
            return SimpleNamespace(
                enable_session_radix_cache=False,
                tree_slots=None,
                component_registry_override=None,
                token_to_kv_pool_allocator=allocator,
            )

        on = _allocator(False, True)
        off = _allocator(False, False)
        self.assertEqual(on.index_device, torch.device(on.device))
        with (
            mock.patch.object(tree_core_registry.sys, "platform", "linux"),
            mock.patch.object(tree_core_registry.torch, "__version__", "2.14.1"),
        ):
            reason = tree_core_registry._rust_fallback_reason(params(on))
            self.assertIn("keeps device indices", reason)
            self.assertEqual(
                tree_core_registry.resolve_tree_core_backend("rust", params(on)),
                "python",
            )
            off_reason = tree_core_registry._rust_fallback_reason(params(off))
            self.assertNotIn("keeps device indices", off_reason or "")


if __name__ == "__main__":
    unittest.main()
