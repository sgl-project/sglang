# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Batch-level reuse of read-only prefix KV indices in `alloc_for_extend`.

Requests in the same extend batch sharing a locked radix node and prefix length
reuse a single read-only prefix index tensor while writing completely separate
`req_to_token_pool` rows. Held rows, unlocked/virtual nodes, session paths,
private/host load-back paths, and multimodal/media/embedding paths are skipped.
"""

import unittest
from array import array
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache.allocation import (
    _batch_prefix_kv_indices,
    _shared_prefix_cache_key,
    alloc_for_extend,
)
from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    MatchPrefixParams,
    TreeLock,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, ReqToTokenPool
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.multimodal.cache.prefix_identity import (
    EMPTY_MEDIA_PREFIX,
    MediaCacheSpan,
    MediaPrefixIdentity,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.session.streaming_session import _VirtualNode
from sglang.srt.utils import get_device
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")

_UNSET = -7
_PAGE_SIZE = 16


def _accelerator():
    try:
        device = get_device()
    except RuntimeError:
        return None
    return device if device in ("cuda", "xpu") else None


_ACCEL = _accelerator()
_WRITERS = [("cpu", "torch_native")] + (
    [(_ACCEL, "torch_native"), (_ACCEL, "triton")] if _ACCEL is not None else []
)


@contextmanager
def _attention_backend(backend: str):
    override = get_context().override_server_args(attention_backend=backend, dcp_size=1)
    override.install()
    try:
        yield
    finally:
        override.restore()


class _CpuPagedAllocator(PagedTokenToKVPoolAllocator):
    """PagedTokenToKVPoolAllocator with pure-PyTorch alloc_extend for CPU CI."""

    def alloc_extend(
        self,
        prefix_lens: torch.Tensor,
        prefix_lens_cpu: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        last_loc: torch.Tensor,
        extend_num_tokens: int,
        **kwargs,
    ):
        parts = []
        ps = self.page_size
        for pre, seq, last in zip(
            prefix_lens_cpu.tolist(), seq_lens_cpu.tolist(), last_loc.tolist()
        ):
            ext = seq - pre
            if ext <= 0:
                continue
            rem_in_page = (ps - (pre % ps)) % ps
            take_in_page = min(ext, rem_in_page)
            if take_in_page > 0:
                parts.append(
                    torch.arange(last + 1, last + 1 + take_in_page, dtype=torch.int64)
                )
            need_new = ext - take_in_page
            if need_new > 0:
                num_pages = (need_new + ps - 1) // ps
                new_slots = self.alloc(num_pages * ps)
                if new_slots is None:
                    return None
                parts.append(new_slots[:need_new])
        if not parts:
            return torch.empty((0,), dtype=torch.int64)
        return torch.cat(parts)


def _make_cache_env(
    device: str,
    cache_kind: str = "unified",
    *,
    page_size: int = _PAGE_SIZE,
    capacity: int = 2048,
):
    pool = ReqToTokenPool(
        size=32, row_width=512, device=device, enable_memory_saver=False
    )
    pool.req_to_token.fill_(_UNSET)
    kv_pool = MHATokenToKVPool(
        size=capacity,
        page_size=page_size,
        dtype=torch.bfloat16,
        head_num=1,
        head_dim=16,
        layer_num=1,
        device=device,
        enable_memory_saver=False,
    )
    alloc_cls = _CpuPagedAllocator if device == "cpu" else PagedTokenToKVPoolAllocator
    allocator = alloc_cls(
        size=capacity,
        page_size=page_size,
        dtype=torch.bfloat16,
        device=device,
        kvcache=kv_pool,
        need_sort=False,
    )
    params = CacheInitParams(
        disable=False,
        req_to_token_pool=pool,
        token_to_kv_pool_allocator=allocator,
        page_size=page_size,
        tree_core_backend="python",
    )
    if cache_kind == "unified":
        params.tree_slots = tree_slots_of([ComponentType.FULL])
        cache = UnifiedRadixCache(params)
    elif cache_kind == "radix":
        cache = RadixCache(params)
    else:
        raise ValueError(f"Unknown cache_kind: {cache_kind}")
    return pool, allocator, cache


def _insert_seq(allocator, cache, tokens: list[int], *, extra_key=None):
    slots = allocator.alloc(len(tokens))
    assert slots is not None
    cache.insert(
        InsertParams(
            key=RadixKey(array("q", tokens), extra_key=extra_key),
            value=slots,
        )
    )
    return slots


def _make_matched_req(
    cache,
    rid: str,
    tokens: list[int],
    *,
    lock_node: bool = True,
    extra_key=None,
    override_prefix_len: int | None = None,
    **overrides,
):
    mr = cache.match_prefix(
        MatchPrefixParams(key=RadixKey(array("q", tokens), extra_key=extra_key))
    )
    prefix_len = (
        mr.device_prefix_len if override_prefix_len is None else override_prefix_len
    )
    lock = cache.lock(mr.last_device_node) if lock_node else None
    fields = dict(
        rid=rid,
        prefix_len=prefix_len,
        last_node=mr.last_device_node,
        lock=lock,
        extra_key=extra_key,
        session=None,
        session_cut=None,
        host_loaded_length=0,
        host_hit_length=0,
        multimodal_inputs=None,
        mm_cache_proof=None,
        input_embeds=None,
        media_prefix_identity=EMPTY_MEDIA_PREFIX,
        dllm_incomplete_ids=array("q"),
        kv=ReqKvInfo(),
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _make_batch(pool, allocator, cache, reqs, extend_lens):
    seq_lens_cpu = torch.tensor(
        [r.prefix_len + e for r, e in zip(reqs, extend_lens)], dtype=torch.int64
    )
    return SimpleNamespace(
        device=pool.device,
        reqs=reqs,
        req_to_token_pool=pool,
        token_to_kv_pool_allocator=allocator,
        tree_cache=cache,
        hisparse_coordinator=None,
        prefix_lens=[r.prefix_len for r in reqs],
        extend_lens=list(extend_lens),
        seq_lens=seq_lens_cpu.to(pool.device),
        seq_lens_cpu=seq_lens_cpu,
        extend_num_tokens=sum(extend_lens),
        maybe_evict_swa=lambda: None,
        is_dllm=lambda: False,
    )


def _release_req(pool, cache, req):
    if req.kv.holds_kv:
        pool.free(req)
    if req.lock is not None:
        cache.unlock(req.lock)
        req.lock = None


class TestSharedPrefixKvIndexReuse(CustomTestCase):
    def test_shared_prefix_reuses_indices_and_writes_separate_rows(self):
        for device, backend in _WRITERS:
            for cache_kind in ("unified", "radix"):
                for depth in (1, 4):
                    with self.subTest(
                        device=device,
                        backend=backend,
                        cache_kind=cache_kind,
                        depth=depth,
                    ):
                        with _attention_backend(backend):
                            self._check_shared_reuse(device, cache_kind, depth)

    def _check_shared_reuse(self, device: str, cache_kind: str, depth: int):
        pool, allocator, cache = _make_cache_env(device, cache_kind)
        prefix_len = 64
        shared = [100 + i for i in range(prefix_len)]

        if depth == 1:
            _insert_seq(allocator, cache, shared + [500 + i for i in range(16)])
            _insert_seq(allocator, cache, shared + [600 + i for i in range(16)])
        else:
            for idx, sp in enumerate((16, 32, 48, 64)):
                _insert_seq(
                    allocator,
                    cache,
                    shared[:sp] + [1000 + idx * 100 + i for i in range(16)],
                )
            _insert_seq(allocator, cache, shared + [9000 + i for i in range(16)])

        reqs = [
            _make_matched_req(
                cache, f"r{i}", shared + [2000 + i * 50 + j for j in range(19)]
            )
            for i in range(4)
        ]
        self.assertEqual([r.prefix_len for r in reqs], [64, 64, 64, 64])
        expected_prefix = cache.path_device_indices(reqs[0].last_node)[:64].clone()

        batch = _make_batch(pool, allocator, cache, reqs, [19, 19, 19, 19])

        # Verify _batch_prefix_kv_indices returns the exact same tensor object
        # and avoids torch.cat for single-chunk paths (or calls it once for depth>1).
        cat_calls = 0
        orig_cat = torch.cat

        def counting_cat(tensors, *args, **kwargs):
            nonlocal cat_calls
            cat_calls += 1
            return orig_cat(tensors, *args, **kwargs)

        with (
            patch.object(
                cache, "prefix_device_indices", wraps=cache.prefix_device_indices
            ) as spy_pdi,
            patch.object(torch, "cat", side_effect=counting_cat),
        ):
            tensors, in_place = _batch_prefix_kv_indices(batch)

        self.assertEqual(spy_pdi.call_count, 1)
        self.assertEqual(in_place, [False, False, False, False])
        for t in tensors[1:]:
            self.assertIs(t, tensors[0])
        self.assertEqual(cat_calls, 0 if depth == 1 else 1)

        # Now run full alloc_for_extend and verify separate rows and exact values.
        with patch.object(
            cache, "prefix_device_indices", wraps=cache.prefix_device_indices
        ) as spy_alloc_pdi:
            out_cache_loc, _, rows_cpu = alloc_for_extend(batch)

        self.assertEqual(spy_alloc_pdi.call_count, 1)
        rows = rows_cpu.tolist()
        self.assertEqual(len(set(rows)), 4)

        offset = 0
        for row, r in zip(rows, reqs):
            self.assertTrue(
                torch.equal(
                    pool.req_to_token[row, :64], expected_prefix.to(torch.int32)
                )
            )
            self.assertTrue(
                torch.equal(
                    pool.req_to_token[row, 64:83],
                    out_cache_loc[offset : offset + 19].to(torch.int32),
                )
            )
            self.assertEqual(int(pool.req_to_token[row, 83].item()), _UNSET)
            self.assertEqual(r.kv.kv_allocated_len, 83)
            offset += 19

        allocator.free(out_cache_loc)
        for r in reqs:
            _release_req(pool, cache, r)

    def test_page_boundaries_and_different_suffixes(self):
        for device, backend in _WRITERS:
            for shared_len, expected_aligned in ((53, 48), (64, 64)):
                with self.subTest(
                    device=device, backend=backend, shared_len=shared_len
                ):
                    with _attention_backend(backend):
                        pool, allocator, cache = _make_cache_env(device, "unified")
                        shared = [300 + i for i in range(shared_len)]
                        # Pad inserted sequences to a page multiple beyond shared_len.
                        pad_len = ((shared_len + 32) // _PAGE_SIZE) * _PAGE_SIZE
                        _insert_seq(
                            allocator,
                            cache,
                            shared + [4000 + i for i in range(pad_len - shared_len)],
                        )
                        _insert_seq(
                            allocator,
                            cache,
                            shared + [5000 + i for i in range(pad_len - shared_len)],
                        )

                        suffix_lens = [5, 16, 23, 37]
                        reqs = [
                            _make_matched_req(
                                cache,
                                f"s{i}",
                                shared + [7000 + i * 100 + j for j in range(slen)],
                            )
                            for i, slen in enumerate(suffix_lens)
                        ]
                        self.assertEqual(
                            [r.prefix_len for r in reqs],
                            [expected_aligned] * len(suffix_lens),
                        )
                        extend_lens = [
                            shared_len + slen - expected_aligned for slen in suffix_lens
                        ]
                        expected_prefix = cache.path_device_indices(reqs[0].last_node)[
                            :expected_aligned
                        ].clone()

                        batch = _make_batch(pool, allocator, cache, reqs, extend_lens)
                        with patch.object(
                            cache,
                            "prefix_device_indices",
                            wraps=cache.prefix_device_indices,
                        ) as spy_pdi:
                            out, _, rows_cpu = alloc_for_extend(batch)

                        self.assertEqual(spy_pdi.call_count, 1)
                        offset = 0
                        for row, r, ext in zip(rows_cpu.tolist(), reqs, extend_lens):
                            self.assertTrue(
                                torch.equal(
                                    pool.req_to_token[row, :expected_aligned],
                                    expected_prefix.to(torch.int32),
                                )
                            )
                            self.assertTrue(
                                torch.equal(
                                    pool.req_to_token[
                                        row, expected_aligned : expected_aligned + ext
                                    ],
                                    out[offset : offset + ext].to(torch.int32),
                                )
                            )
                            self.assertEqual(
                                r.kv.kv_allocated_len, expected_aligned + ext
                            )
                            offset += ext

                        allocator.free(out)
                        for r in reqs:
                            _release_req(pool, cache, r)

    def test_mixed_hit_miss_and_distinct_prefix_keys(self):
        for device, backend in _WRITERS:
            with self.subTest(device=device, backend=backend):
                with _attention_backend(backend):
                    pool, allocator, cache = _make_cache_env(device, "unified")
                    seq_a = [100 + i for i in range(48)]
                    seq_b = [900 + i for i in range(64)]
                    _insert_seq(allocator, cache, seq_a + [1500 + i for i in range(16)])
                    _insert_seq(allocator, cache, seq_a + [1600 + i for i in range(16)])
                    _insert_seq(allocator, cache, seq_b + [2500 + i for i in range(16)])
                    _insert_seq(allocator, cache, seq_b + [2600 + i for i in range(16)])

                    # 2 reqs share (node_A, len=48), 1 miss, 2 share (node_B, len=64),
                    # 1 hits node_A with shorter prefix_len=32.
                    reqs = [
                        _make_matched_req(
                            cache, "a0", seq_a + [3100 + i for i in range(10)]
                        ),
                        _make_matched_req(cache, "miss", [8000 + i for i in range(20)]),
                        _make_matched_req(
                            cache, "b0", seq_b + [3200 + i for i in range(12)]
                        ),
                        _make_matched_req(
                            cache, "a1", seq_a + [3300 + i for i in range(14)]
                        ),
                        _make_matched_req(
                            cache,
                            "a_short",
                            seq_a + [3400 + i for i in range(8)],
                            override_prefix_len=32,
                        ),
                        _make_matched_req(
                            cache, "b1", seq_b + [3500 + i for i in range(6)]
                        ),
                    ]
                    extend_lens = [10, 20, 12, 14, 24, 6]
                    exp_a = cache.path_device_indices(reqs[0].last_node)[:48].clone()
                    exp_b = cache.path_device_indices(reqs[2].last_node)[:64].clone()

                    batch = _make_batch(pool, allocator, cache, reqs, extend_lens)
                    with patch.object(
                        cache,
                        "prefix_device_indices",
                        wraps=cache.prefix_device_indices,
                    ) as spy_pdi:
                        out, _, rows_cpu = alloc_for_extend(batch)

                    # 3 unique non-empty keys: (node_A, 48), (node_B, 64), (node_A, 32).
                    self.assertEqual(spy_pdi.call_count, 3)
                    rows = rows_cpu.tolist()
                    self.assertEqual(len(set(rows)), 6)
                    self.assertTrue(
                        torch.equal(pool.req_to_token[rows[0], :48], exp_a.int())
                    )
                    self.assertTrue(
                        torch.equal(pool.req_to_token[rows[3], :48], exp_a.int())
                    )
                    self.assertTrue(
                        torch.equal(pool.req_to_token[rows[4], :32], exp_a[:32].int())
                    )
                    self.assertTrue(
                        torch.equal(pool.req_to_token[rows[2], :64], exp_b.int())
                    )
                    self.assertTrue(
                        torch.equal(pool.req_to_token[rows[5], :64], exp_b.int())
                    )

                    allocator.free(out)
                    for r in reqs:
                        _release_req(pool, cache, r)

    def test_eviction_and_post_eviction_reuse(self):
        for device, backend in _WRITERS:
            with self.subTest(device=device, backend=backend):
                with _attention_backend(backend):
                    pool, allocator, cache = _make_cache_env(device, "unified")
                    shared = [400 + i for i in range(48)]
                    old_slots_0 = _insert_seq(
                        allocator, cache, shared + [1000 + i for i in range(16)]
                    )
                    _insert_seq(
                        allocator, cache, shared + [2000 + i for i in range(16)]
                    )

                    # First batch hits old slots.
                    reqs1 = [
                        _make_matched_req(
                            cache,
                            f"pre{i}",
                            shared + [3000 + i * 50 + j for j in range(8)],
                        )
                        for i in range(2)
                    ]
                    out1, _, rows1 = alloc_for_extend(
                        _make_batch(pool, allocator, cache, reqs1, [8, 8])
                    )
                    for row in rows1.tolist():
                        self.assertTrue(
                            torch.equal(
                                pool.req_to_token[row, :48], old_slots_0[:48].int()
                            )
                        )
                    allocator.free(out1)
                    for r in reqs1:
                        _release_req(pool, cache, r)

                    # Evict everything from the tree.
                    cache.evict(EvictParams(num_tokens=cache.evictable_size()))
                    self.assertEqual(cache.evictable_size(), 0)
                    miss = cache.match_prefix(
                        MatchPrefixParams(key=RadixKey(array("q", shared)))
                    )
                    self.assertEqual(miss.device_prefix_len, 0)

                    # Allocate decoy slots first so re-insertion lands on distinct slots.
                    decoy = allocator.alloc(64)
                    new_slots_0 = _insert_seq(
                        allocator, cache, shared + [4000 + i for i in range(16)]
                    )
                    _insert_seq(
                        allocator, cache, shared + [5000 + i for i in range(16)]
                    )
                    self.assertFalse(torch.equal(old_slots_0[:48], new_slots_0[:48]))

                    reqs2 = [
                        _make_matched_req(
                            cache,
                            f"post{i}",
                            shared + [6000 + i * 50 + j for j in range(8)],
                        )
                        for i in range(3)
                    ]
                    with patch.object(
                        cache,
                        "prefix_device_indices",
                        wraps=cache.prefix_device_indices,
                    ) as spy_pdi:
                        out2, _, rows2 = alloc_for_extend(
                            _make_batch(pool, allocator, cache, reqs2, [8, 8, 8])
                        )

                    self.assertEqual(spy_pdi.call_count, 1)
                    for row in rows2.tolist():
                        self.assertTrue(
                            torch.equal(
                                pool.req_to_token[row, :48], new_slots_0[:48].int()
                            )
                        )

                    allocator.free(out2)
                    allocator.free(decoy)
                    for r in reqs2:
                        _release_req(pool, cache, r)

    def test_concurrent_request_completion_preserves_remaining_rows_and_locks(self):
        for device, backend in _WRITERS:
            with self.subTest(device=device, backend=backend):
                with _attention_backend(backend):
                    pool, allocator, cache = _make_cache_env(device, "unified")
                    shared = [700 + i for i in range(48)]
                    _insert_seq(allocator, cache, shared + [100 + i for i in range(16)])
                    _insert_seq(allocator, cache, shared + [200 + i for i in range(16)])

                    reqs = [
                        _make_matched_req(
                            cache,
                            f"c{i}",
                            shared + [9000 + i * 50 + j for j in range(12)],
                        )
                        for i in range(3)
                    ]
                    out, _, rows_cpu = alloc_for_extend(
                        _make_batch(pool, allocator, cache, reqs, [12, 12, 12])
                    )
                    rows = rows_cpu.tolist()
                    snap_r1 = pool.req_to_token[rows[1], :60].clone()
                    snap_r2 = pool.req_to_token[rows[2], :60].clone()

                    # Request 0 finishes first and its row is clobbered.
                    _release_req(pool, cache, reqs[0])
                    pool.req_to_token[rows[0], :60].fill_(_UNSET)

                    # Remaining requests keep exact rows and still protect the shared prefix.
                    self.assertTrue(
                        torch.equal(pool.req_to_token[rows[1], :60], snap_r1)
                    )
                    self.assertTrue(
                        torch.equal(pool.req_to_token[rows[2], :60], snap_r2)
                    )
                    cache.evict(EvictParams(num_tokens=1024))
                    still_hit = cache.match_prefix(
                        MatchPrefixParams(key=RadixKey(array("q", shared)))
                    )
                    self.assertEqual(still_hit.device_prefix_len, 48)

                    # Request 1 finishes; request 2 still protects the prefix.
                    _release_req(pool, cache, reqs[1])
                    cache.evict(EvictParams(num_tokens=1024))
                    still_hit2 = cache.match_prefix(
                        MatchPrefixParams(key=RadixKey(array("q", shared)))
                    )
                    self.assertEqual(still_hit2.device_prefix_len, 48)
                    self.assertTrue(
                        torch.equal(pool.req_to_token[rows[2], :60], snap_r2)
                    )

                    # Once request 2 finishes, the shared prefix becomes evictable.
                    _release_req(pool, cache, reqs[2])
                    allocator.free(out)
                    cache.evict(EvictParams(num_tokens=1024))
                    self.assertEqual(cache.evictable_size(), 0)

    def test_skipped_paths_do_not_reuse(self):
        device = _ACCEL or "cpu"
        pool, allocator, cache = _make_cache_env(device, "unified")
        shared = [200 + i for i in range(48)]
        _insert_seq(allocator, cache, shared + [1000 + i for i in range(16)])
        _insert_seq(allocator, cache, shared + [2000 + i for i in range(16)])

        # 1. Held rows: read in-place from req_to_token without calling prefix_device_indices.
        held_row = pool.free_slots.pop(0)
        held_prefix = torch.arange(5000, 5048, dtype=torch.int32, device=device)
        pool.req_to_token[held_row, :48] = held_prefix
        r_held = _make_matched_req(
            cache,
            "held",
            shared + [3000 + i for i in range(4)],
            kv=ReqKvInfo(
                req_pool_idx=held_row, kv_committed_len=48, kv_allocated_len=48
            ),
        )
        r_new = _make_matched_req(cache, "new", shared + [3100 + i for i in range(4)])
        with patch.object(
            cache, "prefix_device_indices", wraps=cache.prefix_device_indices
        ) as spy_pdi:
            tensors, in_place = _batch_prefix_kv_indices(
                _make_batch(pool, allocator, cache, [r_held, r_new], [4, 4])
            )
        self.assertEqual(spy_pdi.call_count, 1)
        self.assertEqual(in_place, [True, False])
        self.assertTrue(torch.equal(tensors[0], held_prefix))
        _release_req(pool, cache, r_held)
        _release_req(pool, cache, r_new)

        # 2. Unlocked / mismatched lock / virtual node / session / host load-back /
        #    multimodal / media / input_embeds: each must bypass reuse and call
        #    prefix_device_indices independently.
        media_id = MediaPrefixIdentity.from_spans(
            [MediaCacheSpan(start=0, end=16, identity=b"x" * 32)]
        )
        skip_cases = [
            ("unlocked", dict(lock_node=False)),
            ("wrong_lock", dict(lock=TreeLock(node=-999, receipt=None))),
            ("session", dict(session=SimpleNamespace(streaming=False))),
            ("session_cut", dict(session_cut=SimpleNamespace())),
            ("host_loaded", dict(host_loaded_length=16)),
            ("host_hit", dict(host_hit_length=16)),
            ("multimodal", dict(multimodal_inputs=SimpleNamespace())),
            ("mm_proof", dict(mm_cache_proof=SimpleNamespace())),
            ("input_embeds", dict(input_embeds=[0.0])),
            ("media_identity", dict(media_prefix_identity=media_id)),
        ]
        for label, extra in skip_cases:
            with self.subTest(skip_case=label):
                r0 = _make_matched_req(
                    cache, f"{label}_0", shared + [4000 + i for i in range(4)], **extra
                )
                r1 = _make_matched_req(
                    cache, f"{label}_1", shared + [4100 + i for i in range(4)], **extra
                )
                with patch.object(
                    cache, "prefix_device_indices", wraps=cache.prefix_device_indices
                ) as spy_pdi:
                    _batch_prefix_kv_indices(
                        _make_batch(pool, allocator, cache, [r0, r1], [4, 4])
                    )
                self.assertEqual(spy_pdi.call_count, 2, msg=f"case={label}")
                for r in (r0, r1):
                    if extra.get("lock_node", True) and "lock" not in extra:
                        _release_req(pool, cache, r)

        # 3. Virtual node key returns None.
        vnode = _VirtualNode()
        r_virt = SimpleNamespace(
            rid="virt",
            prefix_len=48,
            last_node=vnode,
            lock=TreeLock(node=vnode, receipt=None),
            kv=ReqKvInfo(),
        )
        self.assertIsNone(_shared_prefix_cache_key(id(cache), r_virt))

        # 4. Private load-back via linker.private_load_indices must NOT reuse.
        r_priv0 = _make_matched_req(
            cache, "priv0", shared + [5000 + i for i in range(4)]
        )
        r_priv1 = _make_matched_req(
            cache, "priv1", shared + [5100 + i for i in range(4)]
        )
        r_priv0.prefix_len = 64
        r_priv1.prefix_len = 64
        tail0 = torch.arange(8000, 8016, dtype=torch.int64, device=device)
        tail1 = torch.arange(9000, 9016, dtype=torch.int64, device=device)
        cache.linker = SimpleNamespace(
            private_load_indices={"priv0": tail0, "priv1": tail1}
        )
        try:
            with patch.object(
                cache, "prefix_device_indices", wraps=cache.prefix_device_indices
            ) as spy_pdi:
                tensors, _ = _batch_prefix_kv_indices(
                    _make_batch(pool, allocator, cache, [r_priv0, r_priv1], [4, 4])
                )
            self.assertEqual(spy_pdi.call_count, 2)
            self.assertTrue(torch.equal(tensors[0][48:], tail0))
            self.assertTrue(torch.equal(tensors[1][48:], tail1))
        finally:
            cache.linker = None
            _release_req(pool, cache, r_priv0)
            _release_req(pool, cache, r_priv1)

        # 5. LMCache external_flows & UOCR doc_reuse & custom is_session_owned skip reuse.
        r_ext0 = _make_matched_req(cache, "ext0", shared + [5200 + i for i in range(4)])
        r_ext1 = _make_matched_req(cache, "ext1", shared + [5300 + i for i in range(4)])
        cache._external_flows = {"ext0": object(), "ext1": object()}
        try:
            with patch.object(
                cache, "prefix_device_indices", wraps=cache.prefix_device_indices
            ) as spy_pdi:
                _batch_prefix_kv_indices(
                    _make_batch(pool, allocator, cache, [r_ext0, r_ext1], [4, 4])
                )
            self.assertEqual(spy_pdi.call_count, 2)
        finally:
            delattr(cache, "_external_flows")

        cache.uocr_doc_reuse = SimpleNamespace(prefix_device_indices=lambda req: None)
        try:
            with patch.object(
                cache, "prefix_device_indices", wraps=cache.prefix_device_indices
            ) as spy_pdi:
                _batch_prefix_kv_indices(
                    _make_batch(pool, allocator, cache, [r_ext0, r_ext1], [4, 4])
                )
            self.assertEqual(spy_pdi.call_count, 2)
        finally:
            cache.uocr_doc_reuse = None

        # 5b. Custom is_session_owned override skips reuse.
        class _SessionOwnedCache(UnifiedRadixCache):
            def is_session_owned(self, req):
                return True

        pool_s, alloc_s, _ = _make_cache_env(device, "unified")
        params_s = CacheInitParams(
            disable=False,
            req_to_token_pool=pool_s,
            token_to_kv_pool_allocator=alloc_s,
            page_size=_PAGE_SIZE,
            tree_core_backend="python",
            tree_slots=tree_slots_of([ComponentType.FULL]),
        )
        cache_s = _SessionOwnedCache(params_s)
        _insert_seq(alloc_s, cache_s, shared + [1000 + i for i in range(16)])
        _insert_seq(alloc_s, cache_s, shared + [2000 + i for i in range(16)])
        rs0 = _make_matched_req(cache_s, "so0", shared + [3000 + i for i in range(4)])
        rs1 = _make_matched_req(cache_s, "so1", shared + [3100 + i for i in range(4)])
        with patch.object(
            cache_s, "prefix_device_indices", wraps=cache_s.prefix_device_indices
        ) as spy_so:
            _batch_prefix_kv_indices(
                _make_batch(pool_s, alloc_s, cache_s, [rs0, rs1], [4, 4])
            )
        self.assertEqual(spy_so.call_count, 2)
        _release_req(pool_s, cache_s, rs0)
        _release_req(pool_s, cache_s, rs1)

        # 6. Distinct cache instances produce distinct keys even for identical NodeId.
        _, _, cache2 = _make_cache_env(device, "unified")
        k1 = _shared_prefix_cache_key(id(cache), r_ext0)
        k2 = _shared_prefix_cache_key(id(cache2), r_ext0)
        self.assertIsNotNone(k1)
        self.assertIsNotNone(k2)
        self.assertNotEqual(k1, k2)

        _release_req(pool, cache, r_ext0)
        _release_req(pool, cache, r_ext1)

    def test_single_chunk_non_contiguous_fallback(self):
        device = _ACCEL or "cpu"
        for cache_kind in ("unified", "radix"):
            with self.subTest(cache_kind=cache_kind):
                _, allocator, cache = _make_cache_env(device, cache_kind)
                seq = [100 + i for i in range(32)]
                _insert_seq(allocator, cache, seq)
                mr = cache.match_prefix(
                    MatchPrefixParams(key=RadixKey(array("q", seq)))
                )
                # Force the single node value to be a non-contiguous strided view.
                strided = torch.arange(64, dtype=torch.int64, device=device)[::2]
                self.assertFalse(strided.is_contiguous())
                if cache_kind == "unified":
                    node = cache.tree_core.node_by_id(mr.last_device_node)
                    node.component_data[ComponentType.FULL].value = strided
                else:
                    mr.last_device_node.value = strided

                out = cache.path_device_indices(mr.last_device_node)
                self.assertTrue(out.is_contiguous())
                self.assertTrue(torch.equal(out, strided))


if __name__ == "__main__":
    unittest.main()
