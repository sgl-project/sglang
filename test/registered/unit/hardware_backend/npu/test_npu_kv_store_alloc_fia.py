"""Unit tests for NPU KV cache store, dynamic-loop alloc_extend, and FIA page_size routing."""

from __future__ import annotations

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.kernels.ops.memory.allocator import alloc_extend_kernel
from sglang.srt.hardware_backend.npu import allocator_npu, memory_pool_npu
from sglang.srt.hardware_backend.npu.allocator_npu import (
    NPUPagedTokenToKVPoolAllocator,
)
from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMHATokenToKVPool
from sglang.srt.mem_cache import memory_pool
from sglang.srt.mem_cache.allocator.paged import alloc_extend_naive
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def _reference_reshape_and_cache(
    key: torch.Tensor,
    value: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    slot_indices: torch.Tensor,
) -> None:
    """CPU reference matching torch_npu._npu_reshape_and_cache semantics."""
    assert key.is_contiguous() and value.is_contiguous()
    assert slot_indices.dtype == torch.int32 and slot_indices.is_contiguous()
    assert key_cache.ndim == 4 and value_cache.ndim == 4
    num_heads, head_dim = key.shape[1], key.shape[2]
    v_head_dim = value.shape[2]
    assert key_cache.shape[2:] == (num_heads, head_dim)
    assert value_cache.shape[2:] == (num_heads, v_head_dim)
    slots = slot_indices.to(torch.int64)
    key_cache.view(-1, num_heads, head_dim).index_copy_(0, slots, key)
    value_cache.view(-1, num_heads, v_head_dim).index_copy_(0, slots, value)


def _reference_paged_fia(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    *,
    block_table: torch.Tensor,
    block_size: int,
    num_heads: int,
    num_key_value_heads: int,
    input_layout: str,
    scale: float,
    actual_seq_lengths: list[int] | None = None,
    actual_seq_lengths_kv: list[int] | torch.Tensor | None = None,
    sparse_mode: int = 0,
    atten_mask: torch.Tensor | None = None,
    **kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact FP32 paged GQA attention reference for BSND, TND, and BSH FIA layouts."""
    if isinstance(actual_seq_lengths_kv, torch.Tensor):
        kv_lens = actual_seq_lengths_kv.detach().cpu().to(torch.int64).tolist()
    else:
        kv_lens = [int(x) for x in actual_seq_lengths_kv]

    head_dim = key_cache.shape[-1] // num_key_value_heads
    v_head_dim = value_cache.shape[-1] // num_key_value_heads
    group_size = num_heads // num_key_value_heads
    k_pages = key_cache.view(-1, block_size, num_key_value_heads, head_dim)
    v_pages = value_cache.view(-1, block_size, num_key_value_heads, v_head_dim)

    def _attend_one(q_seq: torch.Tensor, req_idx: int, kv_len: int) -> torch.Tensor:
        q_len = q_seq.shape[0]
        num_blocks = (kv_len + block_size - 1) // block_size
        pages = block_table[req_idx, :num_blocks].to(torch.int64)
        k_seq = k_pages[pages].reshape(-1, num_key_value_heads, head_dim)[:kv_len]
        v_seq = v_pages[pages].reshape(-1, num_key_value_heads, v_head_dim)[:kv_len]
        if group_size > 1:
            k_seq = k_seq.repeat_interleave(group_size, dim=1)
            v_seq = v_seq.repeat_interleave(group_size, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q_seq.float(), k_seq.float()) * scale
        if sparse_mode == 3:
            # Right-aligned causal mask (prefix + query causal triangle).
            prefix_len = kv_len - q_len
            q_pos = prefix_len + torch.arange(q_len)[:, None]
            k_pos = torch.arange(kv_len)[None, :]
            scores = scores.masked_fill(k_pos > q_pos, -float("inf"))
        elif atten_mask is not None and sparse_mode == 0:
            scores = scores.masked_fill(
                atten_mask[:q_len, :kv_len].to(torch.bool), -float("inf")
            )
        probs = torch.softmax(scores, dim=-1)
        out = torch.einsum("hqk,khd->qhd", probs, v_seq.float())
        return out.to(query.dtype)

    if input_layout == "BSND":
        assert query.ndim == 4
        bs, s_q, h_q, d_q = query.shape
        assert h_q == num_heads and d_q == head_dim
        q_lens = actual_seq_lengths or [s_q] * bs
        outputs = [_attend_one(query[b, : q_lens[b]], b, kv_lens[b]) for b in range(bs)]
        return torch.stack(outputs, dim=0), torch.empty(1, dtype=query.dtype)

    if input_layout == "BSH":
        assert query.ndim == 3 and query.shape[1] == 1
        bs = query.shape[0]
        q_4d = query.view(bs, 1, num_heads, head_dim)
        outputs = [_attend_one(q_4d[b], b, kv_lens[b]) for b in range(bs)]
        return (
            torch.stack(outputs, dim=0).view(bs, 1, num_heads * v_head_dim),
            torch.empty(1, dtype=query.dtype),
        )

    if input_layout == "TND":
        assert query.ndim == 3
        cum_q = [int(x) for x in actual_seq_lengths]
        parts = []
        q_start = 0
        for b, q_end in enumerate(cum_q):
            parts.append(_attend_one(query[q_start:q_end], b, kv_lens[b]))
            q_start = q_end
        return torch.cat(parts, dim=0), torch.empty(1, dtype=query.dtype)

    raise AssertionError(f"Unexpected input_layout: {input_layout}")


def _run_alloc_extend_triton_grid(
    kernel_fn,
    *,
    bs: int,
    prefix_lens: torch.Tensor,
    seq_lens: torch.Tensor,
    last_loc: torch.Tensor,
    free_pages: torch.Tensor,
    out_indices: torch.Tensor,
    page_size: int,
    BLOCK_EXTEND: int,
) -> None:
    """Execute alloc_extend_kernel's body on CPU by emulating Triton's vector primitives."""
    import sglang.kernels.ops.memory.allocator as alloc_mod

    class _FakeTL:
        constexpr = int
        int32 = torch.int32
        int64 = torch.int64

        def __init__(self, pid: int):
            self._pid = pid

        def program_id(self, axis: int) -> int:
            assert axis == 0
            return self._pid

        @staticmethod
        def arange(start: int, end: int) -> torch.Tensor:
            return torch.arange(start, end, dtype=torch.int64)

        @staticmethod
        def sum(x: torch.Tensor, axis: int | None = None):
            res = x.sum() if axis is None else x.sum(dim=axis)
            return int(res.item()) if res.ndim == 0 else res

        @staticmethod
        def where(cond, a, b):
            return torch.where(cond, a, b)

        @staticmethod
        def load(ptr, mask=None, other=0):
            base, offset = ptr.tensor, ptr.offset
            if isinstance(offset, torch.Tensor):
                out = torch.full(offset.shape, other, dtype=base.dtype)
                valid = (
                    mask.to(torch.bool)
                    if mask is not None
                    else torch.ones_like(offset, dtype=torch.bool)
                )
                valid = valid & (offset >= 0) & (offset < base.numel())
                out[valid] = base[offset[valid].to(torch.int64)]
                return out
            idx = int(offset)
            if mask is False:
                return other
            return int(base[idx].item())

        @staticmethod
        def store(ptr, val, mask=None):
            base, offset = ptr.tensor, ptr.offset
            if isinstance(offset, torch.Tensor):
                valid = (
                    mask.to(torch.bool)
                    if mask is not None
                    else torch.ones_like(offset, dtype=torch.bool)
                )
                if not isinstance(val, torch.Tensor):
                    val = torch.full_like(offset, val, dtype=base.dtype)
                base[offset[valid].to(torch.int64)] = val[valid].to(base.dtype)
            else:
                if mask is not False:
                    base[int(offset)] = int(val)

    class _Ptr:
        def __init__(self, tensor: torch.Tensor, offset=0):
            self.tensor = tensor
            self.offset = offset

        def __add__(self, other):
            return _Ptr(self.tensor, self.offset + other)

        def __sub__(self, other):
            return _Ptr(self.tensor, self.offset - other)

    raw_fn = getattr(kernel_fn, "fn", kernel_fn)
    for pid in range(bs):
        with patch.object(alloc_mod, "tl", _FakeTL(pid)):
            raw_fn(
                _Ptr(prefix_lens),
                _Ptr(seq_lens),
                _Ptr(last_loc),
                _Ptr(free_pages),
                _Ptr(out_indices),
                page_size=page_size,
                BLOCK_EXTEND=BLOCK_EXTEND,
            )


class TestNPUKVStoreReshapeAndCache(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(
            patch.dict(os.environ, {"SGLANG_NPU_USE_SCATTER_PA_KV_CACHE": "0"})
        )

    @staticmethod
    def _make_npu_pool(
        *,
        use_fia: bool = True,
        dtype: torch.dtype = torch.bfloat16,
        page_size: int = 128,
        num_pages: int = 4,
        head_num: int = 2,
        head_dim: int = 16,
        v_head_dim: int | None = None,
    ):
        v_dim = head_dim if v_head_dim is None else v_head_dim
        pool = object.__new__(NPUMHATokenToKVPool)
        pool.is_modelslim_mxfp8 = False
        pool.use_fia = use_fia
        pool.use_scatter_pa_kv_cache = (
            memory_pool_npu.envs.SGLANG_NPU_USE_SCATTER_PA_KV_CACHE.get()
        )
        pool.dtype = dtype
        pool.store_dtype = dtype
        pool.start_layer = 0
        pool.page_size = page_size
        pool.head_num = head_num
        pool.head_dim = head_dim
        pool.v_head_dim = v_dim
        total_slots = num_pages * page_size
        if use_fia:
            pool.k_buffer = [
                torch.zeros((total_slots, 1, head_num, head_dim), dtype=dtype)
            ]
            pool.v_buffer = [
                torch.zeros((total_slots, 1, head_num, v_dim), dtype=dtype)
            ]
        else:
            pool.k_buffer = [
                torch.zeros((num_pages, page_size, head_num, head_dim), dtype=dtype)
            ]
            pool.v_buffer = [
                torch.zeros((num_pages, page_size, head_num, v_dim), dtype=dtype)
            ]
        return pool

    def test_fia_symmetric_kv_uses_fused_reshape_and_cache(self):
        for dtype in (torch.bfloat16, torch.float16):
            for page_size in (1, 128):
                with self.subTest(dtype=dtype, page_size=page_size):
                    pool = self._make_npu_pool(
                        use_fia=True, dtype=dtype, page_size=page_size, num_pages=4
                    )
                    layer = SimpleNamespace(layer_id=0)
                    loc = torch.tensor(
                        [0, page_size + (page_size - 1), 2 * page_size],
                        dtype=torch.int64,
                    )
                    # Non-contiguous views simulate sliced QKV projections.
                    raw_k = torch.randn((3, 16, 2), dtype=dtype).transpose(1, 2)
                    raw_v = torch.randn((3, 16, 2), dtype=dtype).transpose(1, 2)
                    assert not raw_k.is_contiguous()

                    fake_torch_npu = SimpleNamespace(
                        _npu_reshape_and_cache=MagicMock(
                            side_effect=_reference_reshape_and_cache
                        ),
                        npu_scatter_nd_update_=MagicMock(),
                    )
                    with patch.object(
                        memory_pool_npu, "torch_npu", fake_torch_npu, create=True
                    ):
                        pool.set_kv_buffer(layer, loc, raw_k, raw_v)

                    fake_torch_npu.npu_scatter_nd_update_.assert_not_called()
                    fake_torch_npu._npu_reshape_and_cache.assert_called_once()
                    kwargs = fake_torch_npu._npu_reshape_and_cache.call_args.kwargs
                    self.assertEqual(kwargs["key_cache"].shape, (4, page_size, 2, 16))
                    self.assertEqual(kwargs["slot_indices"].dtype, torch.int32)
                    torch.testing.assert_close(
                        pool.k_buffer[0].view(-1, 2, 16)[loc], raw_k
                    )
                    torch.testing.assert_close(
                        pool.v_buffer[0].view(-1, 2, 16)[loc], raw_v
                    )

    def test_fia_asymmetric_v_head_dim_falls_back_to_scatter_nd(self):
        pool = self._make_npu_pool(
            use_fia=True,
            page_size=4,
            num_pages=2,
            head_num=2,
            head_dim=8,
            v_head_dim=12,
        )
        layer = SimpleNamespace(layer_id=0)
        loc = torch.tensor([5, 1], dtype=torch.int64)
        cache_k = torch.randn((2, 2, 8), dtype=torch.bfloat16)
        cache_v = torch.randn((2, 2, 12), dtype=torch.bfloat16)

        def _scatter_nd(target, indices, updates):
            target.index_copy_(0, indices.view(-1).to(torch.int64), updates)

        fake_torch_npu = SimpleNamespace(
            _npu_reshape_and_cache=MagicMock(),
            npu_scatter_nd_update_=MagicMock(side_effect=_scatter_nd),
        )
        with (
            patch.object(memory_pool_npu, "torch_npu", fake_torch_npu, create=True),
            patch.object(
                memory_pool_npu,
                "scatter_nd_update_",
                fake_torch_npu.npu_scatter_nd_update_,
                create=True,
            ),
        ):
            pool.set_kv_buffer(layer, loc, cache_k, cache_v)

        fake_torch_npu._npu_reshape_and_cache.assert_not_called()
        self.assertEqual(fake_torch_npu.npu_scatter_nd_update_.call_count, 2)
        torch.testing.assert_close(pool.k_buffer[0].view(-1, 2, 8)[loc], cache_k)
        torch.testing.assert_close(pool.v_buffer[0].view(-1, 2, 12)[loc], cache_v)

    def test_fia_empty_loc_skips_kernel_launch(self):
        pool = self._make_npu_pool(use_fia=True, page_size=4, num_pages=2)
        layer = SimpleNamespace(layer_id=0)
        loc = torch.empty((0,), dtype=torch.int64)
        cache_k = torch.empty((0, 2, 16), dtype=torch.bfloat16)
        cache_v = torch.empty((0, 2, 16), dtype=torch.bfloat16)
        fake_torch_npu = SimpleNamespace(
            _npu_reshape_and_cache=MagicMock(),
            npu_scatter_nd_update_=MagicMock(),
        )
        with (
            patch.object(memory_pool_npu, "torch_npu", fake_torch_npu, create=True),
            patch.object(
                memory_pool_npu,
                "scatter_nd_update_",
                fake_torch_npu.npu_scatter_nd_update_,
                create=True,
            ),
        ):
            pool.set_kv_buffer(layer, loc, cache_k, cache_v)

        fake_torch_npu._npu_reshape_and_cache.assert_not_called()
        fake_torch_npu.npu_scatter_nd_update_.assert_not_called()

    def test_base_set_kv_buffer_impl_dispatches_npu_reshape_and_cache(self):
        for slots, expected_block in ((256, 128), (192, 64), (101, 1)):
            with self.subTest(slots=slots):
                k_cache = torch.zeros((slots, 2, 16), dtype=torch.bfloat16)
                v_cache = torch.zeros((slots, 2, 16), dtype=torch.bfloat16)
                indices = torch.tensor([0, slots // 2, slots - 1], dtype=torch.int64)
                k = torch.randn((3, 16, 2), dtype=torch.bfloat16).transpose(1, 2)
                v = torch.randn((3, 16, 2), dtype=torch.bfloat16).transpose(1, 2)
                fake_torch_npu = SimpleNamespace(
                    _npu_reshape_and_cache=MagicMock(
                        side_effect=_reference_reshape_and_cache
                    )
                )
                with (
                    patch.object(memory_pool, "_is_npu", True),
                    patch.object(memory_pool, "_is_cuda", False),
                    patch.object(memory_pool, "_is_hip", False),
                    patch.object(memory_pool, "_is_xpu", False),
                    patch.object(memory_pool, "_is_cpu", False),
                    patch.dict(sys.modules, {"torch_npu": fake_torch_npu}),
                ):
                    memory_pool._set_kv_buffer_impl(
                        k,
                        v,
                        k_cache,
                        v_cache,
                        indices,
                        row_dim=32,
                        store_dtype=torch.bfloat16,
                        device_module=torch,
                        size_limit=slots,
                    )

                fake_torch_npu._npu_reshape_and_cache.assert_called_once()
                call_args = fake_torch_npu._npu_reshape_and_cache.call_args.args
                self.assertEqual(
                    call_args[2].shape,
                    (slots // expected_block, expected_block, 2, 16),
                )
                torch.testing.assert_close(k_cache[indices], k)
                torch.testing.assert_close(v_cache[indices], v)


class TestNPUDynamicLoopAllocExtend(CustomTestCase):
    @staticmethod
    def _make_allocator(*, size: int, page_size: int, use_triton_kernels: bool = True):
        alloc = object.__new__(NPUPagedTokenToKVPoolAllocator)
        alloc.size = size
        alloc.page_size = page_size
        alloc.roundup = page_size - 1
        alloc.dtype = torch.bfloat16
        alloc.device = "cpu"
        alloc.need_sort = False
        alloc.debug_mode = True
        alloc.use_triton_kernels = use_triton_kernels
        alloc.num_pages = size // page_size
        # Non-sequential shuffled free_pages exercises real page indexing & slicing.
        perm = torch.randperm(alloc.num_pages, dtype=torch.int64) + 1
        alloc.free_pages = perm
        alloc.release_pages = torch.empty((0,), dtype=torch.int64)
        alloc.staged_pages = []
        alloc.num_staged_pages = 0
        alloc.free_group = None
        return alloc

    def test_dynamic_loop_alloc_extend_matches_naive_across_200_page_threshold(self):
        torch.manual_seed(2026)
        # Case 1: page_size=128 with > 200 new pages and multi-block (> 2048 tokens) loop.
        # Case 2: page_size=1 with > 200 new pages (hybrid Mamba/GDN RadixCache mode).
        # Case 3: unaligned partial-page fill + partial tail + multi-request batch.
        cases = [
            (
                128,
                128 * 512,
                [0, 50, 128, 260],
                [5000, 2400, 128 + 4100, 260 + 60],
            ),
            (
                1,
                8192,
                [0, 17, 100],
                [2300, 17 + 250, 100 + 1],
            ),
            (
                64,
                64 * 256,
                [13, 0, 64, 19, 127],
                [13 + 10, 4500, 64 + 128, 19 + 2100, 127 + 2],
            ),
        ]

        class _GridLauncher:
            def __getitem__(self, grid):
                (bs,) = grid

                def _launch(
                    pre_lens,
                    seq_lens,
                    last_loc,
                    free_pages,
                    out_indices,
                    page_size,
                    BLOCK_EXTEND=4096,
                ):
                    _run_alloc_extend_triton_grid(
                        alloc_extend_kernel,
                        bs=bs,
                        prefix_lens=pre_lens,
                        seq_lens=seq_lens,
                        last_loc=last_loc,
                        free_pages=free_pages,
                        out_indices=out_indices,
                        page_size=page_size,
                        BLOCK_EXTEND=BLOCK_EXTEND,
                    )

                return _launch

        for page_size, pool_size, pre_list, seq_list in cases:
            with self.subTest(page_size=page_size, pre_list=pre_list):
                alloc = self._make_allocator(size=pool_size, page_size=page_size)
                # Advance free_pages by 1 element first to test odd (non-16B) alignment.
                alloc.free_pages = alloc.free_pages[1:]
                initial_free = alloc.free_pages.clone()

                prefix_lens = torch.tensor(pre_list, dtype=torch.int64)
                seq_lens = torch.tensor(seq_list, dtype=torch.int64)
                prefix_lens_cpu = prefix_lens.clone()
                seq_lens_cpu = seq_lens.clone()
                extend_num_tokens = int((seq_lens - prefix_lens).sum().item())

                # Construct valid last_loc satisfying (last_loc + 1) % ps == pre % ps.
                last_loc = torch.tensor(
                    [
                        -1 if p == 0 else (500 + i) * page_size + (p - 1) % page_size
                        for i, p in enumerate(pre_list)
                    ],
                    dtype=torch.int64,
                )

                expected = torch.empty((extend_num_tokens,), dtype=torch.int64)
                alloc_extend_naive(
                    prefix_lens,
                    seq_lens,
                    last_loc,
                    initial_free,
                    expected,
                    page_size,
                    "cpu",
                )

                with (
                    patch.object(allocator_npu, "alloc_extend_kernel", _GridLauncher()),
                    patch.object(
                        allocator_npu, "_accepts_num_new_pages", return_value=False
                    ),
                    patch.dict(
                        sys.modules, {"sgl_kernel_npu.operators.mem_cache": MagicMock()}
                    ),
                ):
                    actual = alloc.alloc_extend(
                        prefix_lens=prefix_lens,
                        prefix_lens_cpu=prefix_lens_cpu,
                        seq_lens=seq_lens,
                        seq_lens_cpu=seq_lens_cpu,
                        last_loc=last_loc,
                        extend_num_tokens=extend_num_tokens,
                    )

                self.assertEqual(actual.dtype, torch.int32)
                torch.testing.assert_close(actual, expected.to(torch.int32))
                expected_new_pages = int(
                    (
                        (seq_lens + page_size - 1) // page_size
                        - (prefix_lens + page_size - 1) // page_size
                    )
                    .sum()
                    .item()
                )
                self.assertEqual(
                    len(alloc.free_pages), len(initial_free) - expected_new_pages
                )

    def test_alloc_extend_fallback_and_zero_token_edge_cases(self):
        alloc = self._make_allocator(
            size=128 * 16, page_size=128, use_triton_kernels=False
        )
        # Page 1 already holds the second request’s prefix.
        alloc.free_pages = alloc.free_pages[alloc.free_pages != 1]
        prefix_lens = torch.tensor([0, 64], dtype=torch.int64)
        seq_lens = torch.tensor([300, 64 + 128], dtype=torch.int64)
        last_loc = torch.tensor([-1, 128 + 63], dtype=torch.int64)
        out = alloc.alloc_extend(
            prefix_lens=prefix_lens,
            prefix_lens_cpu=prefix_lens.clone(),
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens.clone(),
            last_loc=last_loc,
            extend_num_tokens=428,
        )
        self.assertEqual(out.shape, (428,))
        self.assertEqual(out.dtype, torch.int32)
        self.assertEqual(len(torch.unique(out)), 428)

        empty = alloc.alloc_extend(
            prefix_lens=seq_lens,
            prefix_lens_cpu=seq_lens.clone(),
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens.clone(),
            last_loc=torch.tensor([out[299].item(), out[-1].item()], dtype=torch.int64),
            extend_num_tokens=0,
        )
        self.assertEqual(empty.shape, (0,))
        self.assertEqual(empty.dtype, torch.int32)


class TestAscendFIAPageSizeRouting(CustomTestCase):
    def setUp(self):
        super().setUp()
        fake_npu_ops = SimpleNamespace(npu_fused_infer_attention_score=MagicMock())
        fake_torch_npu = SimpleNamespace(
            npu_fused_infer_attention_score=MagicMock(),
            npu_fused_infer_attention_score_v2=MagicMock(),
            _npu_fused_infer_attention_score_get_max_workspace=MagicMock(
                return_value=torch.empty(1)
            ),
        )
        fake_torch_npu.npu_fused_infer_attention_score.out = MagicMock()
        self._mod_patch = patch.dict(
            sys.modules,
            {
                "torch_npu": fake_torch_npu,
                "torch_npu.contrib": MagicMock(),
                "sgl_kernel_npu": MagicMock(),
                "sgl_kernel_npu.attention": MagicMock(),
                "sgl_kernel_npu.attention.sinks_attention": MagicMock(),
                "sgl_kernel_npu.operators": MagicMock(),
                "sgl_kernel_npu.operators.attention": MagicMock(),
                "sgl_kernel_npu.operators.rope": MagicMock(),
                "sgl_kernel_npu.operators.mem_cache": MagicMock(),
                "sgl_kernel_npu.operators.quant": MagicMock(),
            },
        )
        self._mod_patch.start()
        self.addCleanup(self._mod_patch.stop)
        if not hasattr(torch.ops, "npu"):
            self._ops_patch = patch.object(torch.ops, "npu", fake_npu_ops, create=True)
            self._ops_patch.start()
            self.addCleanup(self._ops_patch.stop)

    @staticmethod
    def _build_backend_and_cache(
        *,
        page_size: int,
        kv_lens: list[int],
        num_q_heads: int = 8,
        num_kv_heads: int = 1,
        head_dim: int = 256,
        dtype: torch.dtype = torch.bfloat16,
    ):
        from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
            AscendAttnBackend,
            AscendAttnMaskBuilder,
            ForwardMetadata,
        )

        bs = len(kv_lens)
        max_kv = max(kv_lens)
        max_pages = (max_kv + page_size - 1) // page_size
        total_pages = bs * max_pages + 2
        k_cache = torch.randn(
            (total_pages, page_size, num_kv_heads, head_dim), dtype=dtype
        )
        v_cache = torch.randn(
            (total_pages, page_size, num_kv_heads, head_dim), dtype=dtype
        )
        block_tables = torch.arange(1, bs * max_pages + 1, dtype=torch.int32).view(
            bs, max_pages
        )

        backend = AscendAttnBackend.__new__(AscendAttnBackend)
        backend.device = torch.device("cpu")
        backend.page_size = page_size
        backend.use_mla = False
        backend.use_fia = True
        backend.use_fa = False
        backend.use_quant_flash_attn = False
        backend.is_hybrid_swa = False
        backend.use_sliding_window_kv_pool = False
        backend.enable_torch_compile = False
        backend.enable_sparsity_driven_kv_offload = False
        backend.dense_mla_dcp_target = False
        backend.use_fias_v2_bsnd = False
        backend.is_dllm_model = False
        backend.use_flash_mla = False
        backend.use_paged_mtp = False
        backend.attn_cp_size = 1
        backend.dcp_size = 1
        backend.runner_ids = ()
        backend.fia_mask = AscendAttnMaskBuilder.generate_mask_flag(2048)
        backend.mtp_mask = AscendAttnMaskBuilder.generate_mask_flag(2048)
        backend.forward_metadata = ForwardMetadata(
            block_tables=block_tables,
            seq_lens_cpu_int=torch.tensor(kv_lens, dtype=torch.int32),
            seq_lens_cpu_list=list(kv_lens),
            swa_out_cache_loc=None,
        )
        backend.token_to_kv_pool = SimpleNamespace(
            get_key_buffer=lambda _: k_cache,
            get_value_buffer=lambda _: v_cache,
            set_kv_buffer=MagicMock(),
        )
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=num_q_heads,
            tp_k_head_num=num_kv_heads,
            tp_v_head_num=num_kv_heads,
            qk_head_dim=head_dim,
            v_head_dim=head_dim,
            scaling=head_dim**-0.5,
            sliding_window_size=-1,
            is_cross_attention=False,
            logit_cap=0,
            attn_type=None,
        )
        return backend, layer, k_cache, v_cache

    def test_prefill_routes_bsnd_on_page128_and_tnd_on_page1_with_matching_outputs(
        self,
    ):
        module_name = "sglang.srt.hardware_backend.npu.attention.ascend_backend"
        torch.manual_seed(7)
        q = torch.randn((16, 8 * 256), dtype=torch.bfloat16)
        k = torch.randn((16, 1, 256), dtype=torch.bfloat16)
        v = torch.randn((16, 1, 256), dtype=torch.bfloat16)

        layouts_seen = {}
        outputs = {}
        # Build identical token-level KV history under page_size=128 and page_size=1.
        token_k_hist = torch.randn((48, 1, 256), dtype=torch.bfloat16)
        token_v_hist = torch.randn((48, 1, 256), dtype=torch.bfloat16)

        for page_size in (128, 1):
            backend, layer, k_cache, v_cache = self._build_backend_and_cache(
                page_size=page_size, kv_lens=[48]
            )
            # Populate block_tables[0] pages with identical logical KV tokens [0..48).
            num_blocks = (48 + page_size - 1) // page_size
            pages = backend.forward_metadata.block_tables[0, :num_blocks].to(
                torch.int64
            )
            padded_k = torch.zeros(
                (num_blocks * page_size, 1, 256), dtype=torch.bfloat16
            )
            padded_v = torch.zeros(
                (num_blocks * page_size, 1, 256), dtype=torch.bfloat16
            )
            padded_k[:48] = token_k_hist
            padded_v[:48] = token_v_hist
            k_cache[pages] = padded_k.view(num_blocks, page_size, 1, 256)
            v_cache[pages] = padded_v.view(num_blocks, page_size, 1, 256)

            backend.forward_metadata.seq_lens_list_cumsum = [16]
            batch = SimpleNamespace(
                batch_size=1,
                extend_seq_lens_cpu=[16],
                global_num_token_non_padded_cpu=16,
                attn_cp_metadata=None,
                out_cache_loc=torch.arange(16, dtype=torch.int64),
                forward_mode=SimpleNamespace(
                    is_context_parallel_extend=lambda: False,
                    is_target_verify=lambda: False,
                    is_draft_extend_v2=lambda: False,
                ),
            )

            def _fia_hook(*args, **kwargs):
                layouts_seen[page_size] = kwargs["input_layout"]
                q_arg = kwargs.get("query", args[0] if args else None)
                k_arg = kwargs.get("key", args[1] if len(args) > 1 else None)
                v_arg = kwargs.get("value", args[2] if len(args) > 2 else None)
                return _reference_paged_fia(
                    q_arg,
                    k_arg,
                    v_arg,
                    **{
                        k_: v_
                        for k_, v_ in kwargs.items()
                        if k_ not in ("query", "key", "value")
                    },
                )

            with patch(
                f"{module_name}.fused_infer_attention_score",
                side_effect=_fia_hook,
            ):
                outputs[page_size] = backend.forward_extend(
                    q, k, v, layer, batch, save_kv_cache=False
                )

        self.assertEqual(layouts_seen[128], "BSND")
        self.assertEqual(layouts_seen[1], "TND")
        torch.testing.assert_close(outputs[128], outputs[1], atol=0, rtol=0)

    def test_multi_sequence_long_prefill_routes_bsnd_only_when_page128_aligned(self):
        module_name = "sglang.srt.hardware_backend.npu.attention.ascend_backend"
        torch.manual_seed(23)
        q_lens = [512, 512]
        kv_lens = [640, 512]
        q = torch.randn((sum(q_lens), 8 * 256), dtype=torch.bfloat16)
        k = torch.randn((sum(q_lens), 1, 256), dtype=torch.bfloat16)
        v = torch.randn((sum(q_lens), 1, 256), dtype=torch.bfloat16)
        hist_k = [torch.randn((L, 1, 256), dtype=torch.bfloat16) for L in kv_lens]
        hist_v = [torch.randn((L, 1, 256), dtype=torch.bfloat16) for L in kv_lens]

        layouts_seen = {}
        outputs = {}
        for page_size in (128, 64):
            backend, layer, k_cache, v_cache = self._build_backend_and_cache(
                page_size=page_size, kv_lens=kv_lens
            )
            for b, L in enumerate(kv_lens):
                nblk = (L + page_size - 1) // page_size
                pages = backend.forward_metadata.block_tables[b, :nblk].to(torch.int64)
                pk = torch.zeros((nblk * page_size, 1, 256), dtype=torch.bfloat16)
                pv = torch.zeros((nblk * page_size, 1, 256), dtype=torch.bfloat16)
                pk[:L] = hist_k[b]
                pv[:L] = hist_v[b]
                k_cache[pages] = pk.view(nblk, page_size, 1, 256)
                v_cache[pages] = pv.view(nblk, page_size, 1, 256)

            backend.forward_metadata.seq_lens_list_cumsum = [512, 1024]
            batch = SimpleNamespace(
                batch_size=2,
                extend_seq_lens_cpu=q_lens,
                global_num_token_non_padded_cpu=1024,
                attn_cp_metadata=None,
                out_cache_loc=torch.arange(1024, dtype=torch.int64),
                forward_mode=SimpleNamespace(
                    is_context_parallel_extend=lambda: False,
                    is_target_verify=lambda: False,
                    is_draft_extend_v2=lambda: False,
                ),
            )

            seen = []

            def _fia_hook(*args, **kwargs):
                seen.append(kwargs["input_layout"])
                q_arg = kwargs.get("query", args[0] if args else None)
                k_arg = kwargs.get("key", args[1] if len(args) > 1 else None)
                v_arg = kwargs.get("value", args[2] if len(args) > 2 else None)
                return _reference_paged_fia(
                    q_arg,
                    k_arg,
                    v_arg,
                    **{
                        k_: v_
                        for k_, v_ in kwargs.items()
                        if k_ not in ("query", "key", "value")
                    },
                )

            with patch(
                f"{module_name}.fused_infer_attention_score",
                side_effect=_fia_hook,
            ):
                outputs[page_size] = backend.forward_extend(
                    q, k, v, layer, batch, save_kv_cache=False
                )
            layouts_seen[page_size] = seen

        self.assertEqual(layouts_seen[128], ["BSND", "BSND"])
        self.assertEqual(layouts_seen[64], ["TND"])
        torch.testing.assert_close(outputs[128], outputs[64], atol=0, rtol=0)

    def test_target_verify_routes_bsnd_on_page128_and_tnd_on_page1(self):
        torch.manual_seed(11)
        draft_tokens = 4
        verify_bs = 3
        kv_lens = [40, 28, 52]
        q = torch.randn((verify_bs * draft_tokens, 8 * 256), dtype=torch.bfloat16)
        k = torch.randn((verify_bs * draft_tokens, 1, 256), dtype=torch.bfloat16)
        v = torch.randn((verify_bs * draft_tokens, 1, 256), dtype=torch.bfloat16)
        hist_k = [torch.randn((L, 1, 256), dtype=torch.bfloat16) for L in kv_lens]
        hist_v = [torch.randn((L, 1, 256), dtype=torch.bfloat16) for L in kv_lens]

        layouts_seen = {}
        outputs = {}
        for page_size in (128, 1):
            backend, layer, k_cache, v_cache = self._build_backend_and_cache(
                page_size=page_size, kv_lens=kv_lens
            )
            backend.graph_mode = True
            backend.speculative_num_draft_tokens = draft_tokens
            for b, L in enumerate(kv_lens):
                nblk = (L + page_size - 1) // page_size
                pages = backend.forward_metadata.block_tables[b, :nblk].to(torch.int64)
                pk = torch.zeros((nblk * page_size, 1, 256), dtype=torch.bfloat16)
                pv = torch.zeros((nblk * page_size, 1, 256), dtype=torch.bfloat16)
                pk[:L] = hist_k[b]
                pv[:L] = hist_v[b]
                k_cache[pages] = pk.view(nblk, page_size, 1, 256)
                v_cache[pages] = pv.view(nblk, page_size, 1, 256)

            batch = SimpleNamespace(
                spec_info=None,
                out_cache_loc=torch.arange(verify_bs * draft_tokens),
                global_num_token_non_padded_cpu=verify_bs * draft_tokens,
                forward_mode=SimpleNamespace(
                    is_target_verify=lambda: True,
                    is_draft_extend_v2=lambda: False,
                ),
            )

            def _ops_fia(query_arg, key_arg, val_arg, **kwargs):
                layouts_seen[page_size] = kwargs["input_layout"]
                return _reference_paged_fia(query_arg, key_arg, val_arg, **kwargs)

            with patch(
                "sglang.srt.hardware_backend.npu.attention.ascend_backend.fused_infer_attention_score",
                side_effect=_ops_fia,
                create=True,
            ):
                outputs[page_size] = backend.forward_mtp(
                    q, k, v, layer, batch, save_kv_cache=False
                )

        self.assertEqual(layouts_seen[128], "BSND")
        self.assertEqual(layouts_seen[1], "TND")
        torch.testing.assert_close(outputs[128], outputs[1], atol=0, rtol=0)

    def test_decode_graph_routes_tnd_for_headdim256_and_bsh_for_headdim128(self):
        module_name = "sglang.srt.hardware_backend.npu.attention.ascend_backend"
        torch.manual_seed(19)
        kv_lens = [33, 65]

        # 1) head_dim=256 -> TND fast path, bit-identical to BSH reference.
        backend256, layer256, _, _ = self._build_backend_and_cache(
            page_size=128, kv_lens=kv_lens, num_q_heads=8, num_kv_heads=1, head_dim=256
        )
        q256 = torch.randn((2, 8 * 256), dtype=torch.bfloat16)
        k256 = torch.randn((2, 1, 256), dtype=torch.bfloat16)
        v256 = torch.randn((2, 1, 256), dtype=torch.bfloat16)
        batch = SimpleNamespace(out_cache_loc=torch.tensor([0, 1]))

        tnd_calls = []

        def _ops_fia_tnd(query_arg, key_arg, val_arg, **kwargs):
            tnd_calls.append(kwargs["input_layout"])
            return _reference_paged_fia(query_arg, key_arg, val_arg, **kwargs)

        with patch(
            "sglang.srt.hardware_backend.npu.attention.ascend_backend.fused_infer_attention_score",
            side_effect=_ops_fia_tnd,
            create=True,
        ):
            out_tnd = backend256.forward_decode_graph(
                q256, k256, v256, layer256, batch, save_kv_cache=False
            )

        self.assertEqual(tnd_calls, ["TND"])
        ref_bsh, _ = _reference_paged_fia(
            q256.view(2, 1, 8 * 256),
            backend256.token_to_kv_pool.get_key_buffer(0).view(-1, 128, 256),
            backend256.token_to_kv_pool.get_value_buffer(0).view(-1, 128, 256),
            block_table=backend256.forward_metadata.block_tables,
            block_size=128,
            num_heads=8,
            num_key_value_heads=1,
            input_layout="BSH",
            scale=layer256.scaling,
            actual_seq_lengths_kv=kv_lens,
            sparse_mode=0,
        )
        torch.testing.assert_close(out_tnd, ref_bsh.view(2, 8 * 256), atol=0, rtol=0)

        # 2) head_dim=128 -> preserves existing BSH workspace+.out path.
        backend128, layer128, _, _ = self._build_backend_and_cache(
            page_size=128, kv_lens=kv_lens, num_q_heads=8, num_kv_heads=1, head_dim=128
        )
        q128 = torch.randn((2, 8 * 128), dtype=torch.bfloat16)
        k128 = torch.randn((2, 1, 128), dtype=torch.bfloat16)
        v128 = torch.randn((2, 1, 128), dtype=torch.bfloat16)
        bsh_layouts = []

        def _fia_out(query_arg, key_arg, val_arg, *, out, workspace=None, **kwargs):
            bsh_layouts.append(kwargs["input_layout"])
            res, lse = _reference_paged_fia(query_arg, key_arg, val_arg, **kwargs)
            out[0].copy_(res)
            out[1].copy_(lse)
            return out

        fia_mock = MagicMock()
        fia_mock.out = MagicMock(side_effect=_fia_out)
        with (
            patch(
                f"{module_name}.fused_infer_attention_score_get_max_workspace",
                return_value=torch.empty(1),
            ),
            patch(f"{module_name}.fused_infer_attention_score_out", fia_mock.out),
        ):
            out_bsh = backend128.forward_decode_graph(
                q128, k128, v128, layer128, batch, save_kv_cache=False
            )

        self.assertEqual(bsh_layouts, ["BSH"])
        self.assertEqual(out_bsh.shape, (2, 8 * 128))


if __name__ == "__main__":
    unittest.main()
