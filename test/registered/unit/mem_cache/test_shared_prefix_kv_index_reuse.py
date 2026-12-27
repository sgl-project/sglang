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
import unittest
from array import array
from contextlib import contextmanager
from itertools import product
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
    def _check_allocation(self, batch, prefixes, lookups=1):
        pool, cache = batch.req_to_token_pool, batch.tree_cache
        with patch.object(
            cache, "prefix_device_indices", wraps=cache.prefix_device_indices
        ) as lookup:
            out, _, rows = alloc_for_extend(batch)
        self.assertEqual(lookup.call_count, lookups)
        self.assertEqual(len(set(rows.tolist())), len(batch.reqs))
        offset = 0
        for row, req, prefix, length in zip(
            rows.tolist(), batch.reqs, prefixes, batch.extend_lens, strict=True
        ):
            slots = pool.req_to_token[row]
            start = req.prefix_len
            end = start + length
            if prefix is not None:
                self.assertTrue(torch.equal(slots[:start], prefix.int()))
            else:
                self.assertEqual(start, 0)
            self.assertTrue(
                torch.equal(slots[start:end], out[offset : offset + length].int())
            )
            self.assertEqual(slots[end].item(), _UNSET)
            self.assertEqual(req.kv.kv_allocated_len, end)
            offset += length
        batch.token_to_kv_pool_allocator.free(out)
        for req in batch.reqs:
            _release_req(pool, cache, req)

    def test_shared_prefix_reuses_indices_and_writes_separate_rows(self):
        for (device, backend), cache_kind, depth in product(
            _WRITERS, ("unified", "radix"), (1, 4)
        ):
            with (
                self.subTest(
                    device=device, backend=backend, cache_kind=cache_kind, depth=depth
                ),
                _attention_backend(backend),
            ):
                self._check_shared_reuse(device, cache_kind, depth)

    def _check_shared_reuse(self, device: str, cache_kind: str, depth: int):
        pool, allocator, cache = _make_cache_env(device, cache_kind)
        prefix_len = 64
        shared = [100 + i for i in range(prefix_len)]

        if depth == 1:
            _insert_seq(allocator, cache, shared + list(range(500, 516)))
            _insert_seq(allocator, cache, shared + list(range(600, 616)))
        else:
            for idx, sp in enumerate((16, 32, 48, 64)):
                _insert_seq(
                    allocator,
                    cache,
                    shared[:sp] + [1000 + idx * 100 + i for i in range(16)],
                )
            _insert_seq(allocator, cache, shared + list(range(9000, 9016)))

        reqs = [
            _make_matched_req(
                cache, f"r{i}", shared + [2000 + i * 50 + j for j in range(19)]
            )
            for i in range(4)
        ]
        self.assertEqual([r.prefix_len for r in reqs], [64, 64, 64, 64])
        expected_prefix = cache.path_device_indices(reqs[0].last_node)[:64].clone()

        batch = _make_batch(pool, allocator, cache, reqs, [19, 19, 19, 19])

        with (
            patch.object(
                cache, "prefix_device_indices", wraps=cache.prefix_device_indices
            ) as spy_pdi,
            patch.object(torch, "cat", wraps=torch.cat) as cat,
        ):
            tensors, in_place = _batch_prefix_kv_indices(batch)

        self.assertEqual(spy_pdi.call_count, 1)
        self.assertEqual(in_place, [False, False, False, False])
        for t in tensors[1:]:
            self.assertIs(t, tensors[0])
        self.assertEqual(cat.call_count, 0 if depth == 1 else 1)
        self._check_allocation(batch, [expected_prefix] * len(reqs))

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
                        self._check_allocation(batch, [expected_prefix] * len(reqs))

    def test_mixed_hit_miss_and_distinct_prefix_keys(self):
        for device, backend in _WRITERS:
            with (
                self.subTest(device=device, backend=backend),
                _attention_backend(backend),
            ):
                pool, allocator, cache = _make_cache_env(device, "unified")
                seq_a = list(range(100, 148))
                seq_b = list(range(900, 964))
                _insert_seq(allocator, cache, seq_a + list(range(1500, 1516)))
                _insert_seq(allocator, cache, seq_a + list(range(1600, 1616)))
                _insert_seq(allocator, cache, seq_b + list(range(2500, 2516)))
                _insert_seq(allocator, cache, seq_b + list(range(2600, 2616)))

                # 2 reqs share (node_A, len=48), 1 miss, 2 share (node_B, len=64),
                # 1 hits node_A with shorter prefix_len=32.
                reqs = [
                    _make_matched_req(cache, "a0", seq_a + list(range(3100, 3110))),
                    _make_matched_req(cache, "miss", list(range(8000, 8020))),
                    _make_matched_req(cache, "b0", seq_b + list(range(3200, 3212))),
                    _make_matched_req(cache, "a1", seq_a + list(range(3300, 3314))),
                    _make_matched_req(
                        cache,
                        "a_short",
                        seq_a + list(range(3400, 3408)),
                        override_prefix_len=32,
                    ),
                    _make_matched_req(cache, "b1", seq_b + list(range(3500, 3506))),
                ]
                extend_lens = [10, 20, 12, 14, 24, 6]
                exp_a = cache.path_device_indices(reqs[0].last_node)[:48].clone()
                exp_b = cache.path_device_indices(reqs[2].last_node)[:64].clone()

                batch = _make_batch(pool, allocator, cache, reqs, extend_lens)
                # The same node with a shorter prefix needs a separate lookup.
                self._check_allocation(
                    batch, [exp_a, None, exp_b, exp_a, exp_a[:32], exp_b], lookups=3
                )

    def test_post_eviction_reuse(self):
        for device, backend in _WRITERS:
            with (
                self.subTest(device=device, backend=backend),
                _attention_backend(backend),
            ):
                pool, allocator, cache = _make_cache_env(device)
                shared = list(range(400, 448))

                def run_batch(base, count):
                    slots = _insert_seq(
                        allocator, cache, shared + list(range(base, base + 16))
                    )
                    _insert_seq(
                        allocator, cache, shared + list(range(base + 100, base + 116))
                    )
                    reqs = [
                        _make_matched_req(cache, f"r{i}", shared + [base + 200 + i] * 8)
                        for i in range(count)
                    ]
                    batch = _make_batch(pool, allocator, cache, reqs, [8] * count)
                    self._check_allocation(batch, [slots[:48]] * count)
                    return slots[:48]

                before = run_batch(1000, 2)
                cache.evict(EvictParams(num_tokens=cache.evictable_size()))
                self.assertEqual(cache.evictable_size(), 0)
                miss = cache.match_prefix(
                    MatchPrefixParams(key=RadixKey(array("q", shared)))
                )
                self.assertEqual(miss.device_prefix_len, 0)

                # Keep the old slots busy so stale indices cannot pass by coincidence.
                decoy = allocator.alloc(64)
                after = run_batch(4000, 3)
                self.assertFalse(torch.equal(before, after))
                allocator.free(decoy)

    def test_concurrent_request_completion_preserves_remaining_rows_and_locks(self):
        for device, backend in _WRITERS:
            with (
                self.subTest(device=device, backend=backend),
                _attention_backend(backend),
            ):
                pool, allocator, cache = _make_cache_env(device, "unified")
                shared = list(range(700, 748))
                _insert_seq(allocator, cache, shared + list(range(100, 116)))
                _insert_seq(allocator, cache, shared + list(range(200, 216)))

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
                saved = [pool.req_to_token[row, :60].clone() for row in rows]
                for i, req in enumerate(reqs):
                    _release_req(pool, cache, req)
                    pool.req_to_token[rows[i], :60].fill_(_UNSET)
                    cache.evict(EvictParams(num_tokens=1024))
                    match = cache.match_prefix(
                        MatchPrefixParams(key=RadixKey(array("q", shared)))
                    )
                    self.assertEqual(
                        match.device_prefix_len, 48 if i < len(reqs) - 1 else 0
                    )
                    for j in range(i + 1, len(reqs)):
                        self.assertTrue(
                            torch.equal(pool.req_to_token[rows[j], :60], saved[j])
                        )
                allocator.free(out)
                self.assertEqual(cache.evictable_size(), 0)

    def test_skipped_paths_do_not_reuse(self):
        device = _ACCEL or "cpu"
        pool, allocator, cache = _make_cache_env(device, "unified")
        shared = list(range(200, 248))
        _insert_seq(allocator, cache, shared + list(range(1000, 1016)))
        _insert_seq(allocator, cache, shared + list(range(2000, 2016)))

        def lookup_pair(first, second, expected_calls=2):
            batch = _make_batch(pool, allocator, cache, [first, second], [4, 4])
            with patch.object(
                cache, "prefix_device_indices", wraps=cache.prefix_device_indices
            ) as lookup:
                result = _batch_prefix_kv_indices(batch)
            self.assertEqual(lookup.call_count, expected_calls)
            return result

        held_row = pool.free_slots.pop(0)
        held_prefix = torch.arange(5000, 5048, dtype=torch.int32, device=device)
        pool.req_to_token[held_row, :48] = held_prefix
        r_held = _make_matched_req(
            cache,
            "held",
            shared + list(range(3000, 3004)),
            kv=ReqKvInfo(
                req_pool_idx=held_row, kv_committed_len=48, kv_allocated_len=48
            ),
        )
        r_new = _make_matched_req(cache, "new", shared + list(range(3100, 3104)))
        tensors, in_place = lookup_pair(r_held, r_new, expected_calls=1)
        self.assertEqual(in_place, [True, False])
        self.assertTrue(torch.equal(tensors[0], held_prefix))
        _release_req(pool, cache, r_held)
        _release_req(pool, cache, r_new)

        media_id = MediaPrefixIdentity.from_spans(
            [MediaCacheSpan(start=0, end=16, identity=b"x" * 32)]
        )
        skip_cases = [
            ("unlocked", dict(lock_node=False)),
            (
                "wrong_lock",
                dict(lock_node=False, lock=TreeLock(node=-999, receipt=None)),
            ),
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
                    cache, f"{label}_0", shared + list(range(4000, 4004)), **extra
                )
                r1 = _make_matched_req(
                    cache, f"{label}_1", shared + list(range(4100, 4104)), **extra
                )
                lookup_pair(r0, r1)
                if extra.get("lock_node", True):
                    _release_req(pool, cache, r0)
                    _release_req(pool, cache, r1)

        vnode = _VirtualNode()
        r_virt = SimpleNamespace(
            rid="virt",
            prefix_len=48,
            last_node=vnode,
            lock=TreeLock(node=vnode, receipt=None),
            kv=ReqKvInfo(),
        )
        self.assertIsNone(_shared_prefix_cache_key(id(cache), r_virt))

        private = [
            _make_matched_req(
                cache, f"priv{i}", shared + [5000 + i] * 4, override_prefix_len=64
            )
            for i in range(2)
        ]
        tails = {
            req.rid: torch.arange(start, start + 16, dtype=torch.int64, device=device)
            for req, start in zip(private, (8000, 9000), strict=True)
        }
        with patch.object(cache, "linker", SimpleNamespace(private_load_indices=tails)):
            tensors, _ = lookup_pair(*private)
        for req, tensor in zip(private, tensors, strict=True):
            self.assertTrue(torch.equal(tensor[48:], tails[req.rid]))
            _release_req(pool, cache, req)

        reqs = [
            _make_matched_req(cache, f"ext{i}", shared + [5200 + i] * 4)
            for i in range(2)
        ]
        flows = {req.rid: object() for req in reqs}
        with patch.object(cache, "_external_flows", flows, create=True):
            lookup_pair(*reqs)
        reuse = SimpleNamespace(prefix_device_indices=lambda req: None)
        with patch.object(cache, "uocr_doc_reuse", reuse, create=True):
            lookup_pair(*reqs)
        with patch.object(UnifiedRadixCache, "is_session_owned", return_value=True):
            lookup_pair(*reqs)

        _, _, cache2 = _make_cache_env(device)
        k1 = _shared_prefix_cache_key(id(cache), reqs[0])
        k2 = _shared_prefix_cache_key(id(cache2), reqs[0])
        self.assertIsNotNone(k1)
        self.assertIsNotNone(k2)
        self.assertNotEqual(k1, k2)
        for req in reqs:
            _release_req(pool, cache, req)
        cache.evict(EvictParams(num_tokens=1024))
        miss = cache.match_prefix(MatchPrefixParams(key=RadixKey(array("q", shared))))
        self.assertEqual(miss.device_prefix_len, 0)

    def test_single_chunk_non_contiguous_fallback(self):
        device = _ACCEL or "cpu"
        for cache_kind in ("unified", "radix"):
            with self.subTest(cache_kind=cache_kind):
                _, allocator, cache = _make_cache_env(device, cache_kind)
                seq = list(range(100, 132))
                _insert_seq(allocator, cache, seq)
                mr = cache.match_prefix(
                    MatchPrefixParams(key=RadixKey(array("q", seq)))
                )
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
