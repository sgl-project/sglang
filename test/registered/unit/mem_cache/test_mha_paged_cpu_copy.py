"""CPU unit tests for paged MHA KV CPU backup/restore (vectorized_5d and HND).

Guards against indexing page-leading KV pool buffers directly by token slot IDs
during PD decode retraction (``cpu_tensor`` backup), which either raises
out-of-bounds errors when ``slot >= num_pages`` or silently copies/overwrites
entire pages when ``slot < num_pages``.

    python -m pytest test/registered/unit/mem_cache/test_mha_paged_cpu_copy.py -v
"""

import unittest
from array import array
from contextlib import ExitStack
from unittest.mock import patch

import torch

from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from sglang.srt.environ import envs
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.mem_cache.allocator import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    MambaPool,
    MHATokenToKVPool,
    ReqToTokenPool,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# Independent AITER SHUFFLE 5D 16-byte vector width contract (matches
# shuffle_5d_cache.py: X = 16 // element_size). Never derived from the pool
# under test so an allocator bug (e.g. X=4) cannot hide behind self-consistent
# test helpers.
_EXPECTED_AITER_VECTOR_X = {
    torch.bfloat16: 8,
    torch.float16: 8,
    torch.float8_e4m3fn: 16,
    torch.uint8: 16,
}


def _as_uint8(t: torch.Tensor) -> torch.Tensor:
    return t.contiguous().view(torch.uint8)


def _make_unique_linear_kv(
    total_slots: int,
    head_num: int,
    head_dim: int,
    v_head_dim: int,
    store_dtype: torch.dtype,
    layer_num: int,
    seed: int = 0,
):
    """Build distinct per-(layer, slot, head, dim) K/V tensors in ``store_dtype``."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    k_list, v_list = [], []
    itemsize = store_dtype.itemsize
    for _ in range(layer_num):
        k_bytes = torch.randint(
            1,
            250,
            (total_slots, head_num, head_dim * itemsize),
            generator=gen,
            dtype=torch.uint8,
        )
        v_bytes = torch.randint(
            1,
            250,
            (total_slots, head_num, v_head_dim * itemsize),
            generator=gen,
            dtype=torch.uint8,
        )
        k_list.append(
            k_bytes.view(store_dtype).reshape(total_slots, head_num, head_dim)
        )
        v_list.append(
            v_bytes.view(store_dtype).reshape(total_slots, head_num, v_head_dim)
        )
    return k_list, v_list


def _pack_to_pool_layout(
    pool: MHATokenToKVPool, k_linear: list[torch.Tensor], v_linear: list[torch.Tensor]
) -> None:
    """Populate ``pool`` from canonical (total_slots, H, D) K/V tensors."""
    page_size = pool.page_size
    for layer_id in range(pool.layer_num):
        kl, vl = k_linear[layer_id], v_linear[layer_id]
        total_slots, head_num, head_dim = kl.shape
        v_head_dim = vl.shape[-1]
        num_pages = total_slots // page_size
        if pool.kv_cache_layout == "nhd":
            pool.k_buffer[layer_id].copy_(kl)
            pool.v_buffer[layer_id].copy_(vl)
        elif pool.kv_cache_layout == "hnd":
            pool.k_buffer[layer_id].copy_(
                kl.view(num_pages, page_size, head_num, head_dim).permute(0, 2, 1, 3)
            )
            pool.v_buffer[layer_id].copy_(
                vl.view(num_pages, page_size, head_num, v_head_dim).permute(0, 2, 1, 3)
            )
        elif pool.kv_cache_layout == "vectorized_5d":
            x = _EXPECTED_AITER_VECTOR_X[pool.store_dtype]
            expected_k_shape = (num_pages, head_num, head_dim // x, page_size, x)
            expected_v_shape = (num_pages, head_num, page_size // x, v_head_dim, x)
            assert tuple(pool.k_buffer[layer_id].shape) == expected_k_shape, (
                f"Expected vectorized_5d K shape {expected_k_shape}, "
                f"got {tuple(pool.k_buffer[layer_id].shape)}"
            )
            assert tuple(pool.v_buffer[layer_id].shape) == expected_v_shape, (
                f"Expected vectorized_5d V shape {expected_v_shape}, "
                f"got {tuple(pool.v_buffer[layer_id].shape)}"
            )
            # K: (num_blocks, H, D_k // X, page_size, X)
            pool.k_buffer[layer_id].copy_(
                kl.view(num_pages, page_size, head_num, head_dim // x, x).permute(
                    0, 2, 3, 1, 4
                )
            )
            # V: (num_blocks, H, page_size // X, D_v, X)
            pool.v_buffer[layer_id].copy_(
                vl.view(num_pages, page_size // x, x, head_num, v_head_dim).permute(
                    0, 3, 1, 4, 2
                )
            )
        else:
            raise AssertionError(f"Unexpected layout {pool.kv_cache_layout!r}")


def _unpack_from_pool_layout(
    pool: MHATokenToKVPool,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Read entire ``pool`` back into canonical (total_slots, H, D) K/V tensors."""
    page_size = pool.page_size
    k_list, v_list = [], []
    for layer_id in range(pool.layer_num):
        kb, vb = pool.k_buffer[layer_id], pool.v_buffer[layer_id]
        if pool.kv_cache_layout == "nhd":
            k_list.append(kb.clone())
            v_list.append(vb.clone())
        elif pool.kv_cache_layout == "hnd":
            num_pages = (pool.size + page_size) // page_size
            expected_k_shape = (num_pages, pool.head_num, page_size, pool.head_dim)
            expected_v_shape = (num_pages, pool.head_num, page_size, pool.v_head_dim)
            assert tuple(kb.shape) == expected_k_shape, (
                f"Expected HND K shape {expected_k_shape}, got {tuple(kb.shape)}"
            )
            assert tuple(vb.shape) == expected_v_shape, (
                f"Expected HND V shape {expected_v_shape}, got {tuple(vb.shape)}"
            )
            k_list.append(
                kb.permute(0, 2, 1, 3)
                .reshape(num_pages * page_size, pool.head_num, pool.head_dim)
                .clone()
            )
            v_list.append(
                vb.permute(0, 2, 1, 3)
                .reshape(num_pages * page_size, pool.head_num, pool.v_head_dim)
                .clone()
            )
        elif pool.kv_cache_layout == "vectorized_5d":
            expected_x = _EXPECTED_AITER_VECTOR_X[pool.store_dtype]
            num_pages = (pool.size + page_size) // page_size
            expected_k_shape = (
                num_pages,
                pool.head_num,
                pool.head_dim // expected_x,
                page_size,
                expected_x,
            )
            expected_v_shape = (
                num_pages,
                pool.head_num,
                page_size // expected_x,
                pool.v_head_dim,
                expected_x,
            )
            assert tuple(kb.shape) == expected_k_shape, (
                f"Expected vectorized_5d K shape {expected_k_shape}, "
                f"got {tuple(kb.shape)}"
            )
            assert tuple(vb.shape) == expected_v_shape, (
                f"Expected vectorized_5d V shape {expected_v_shape}, "
                f"got {tuple(vb.shape)}"
            )
            k_list.append(
                kb.permute(0, 3, 1, 2, 4)
                .reshape(num_pages * page_size, pool.head_num, pool.head_dim)
                .clone()
            )
            v_list.append(
                vb.permute(0, 2, 4, 1, 3)
                .reshape(num_pages * page_size, pool.head_num, pool.v_head_dim)
                .clone()
            )
        else:
            raise AssertionError(f"Unexpected layout {pool.kv_cache_layout!r}")
    return k_list, v_list


def _make_pool(
    layout: str,
    *,
    num_pages: int = 6,
    page_size: int = 16,
    dtype: torch.dtype = torch.bfloat16,
    head_num: int = 2,
    head_dim: int = 32,
    v_head_dim: int | None = None,
    layer_num: int = 2,
    via_env: bool = True,
) -> MHATokenToKVPool:
    size = (num_pages - 1) * page_size
    common = dict(
        size=size,
        page_size=page_size,
        dtype=dtype,
        head_num=head_num,
        head_dim=head_dim,
        v_head_dim=v_head_dim,
        layer_num=layer_num,
        device="cpu",
        enable_memory_saver=False,
        enable_alt_stream=False,
    )
    if not via_env:
        return MHATokenToKVPool(**common, kv_cache_layout=layout)
    if layout == "vectorized_5d":
        with (
            patch("sglang.srt.mem_cache.memory_pool._use_aiter", True),
            envs.SGLANG_USE_HND_KVCACHE.override(False),
            envs.SGLANG_AITER_KV_CACHE_LAYOUT.override("vectorized_5d"),
        ):
            return MHATokenToKVPool(**common)
    if layout == "hnd":
        with envs.SGLANG_USE_HND_KVCACHE.override(True):
            return MHATokenToKVPool(**common)
    with envs.SGLANG_USE_HND_KVCACHE.override(False):
        return MHATokenToKVPool(**common, kv_cache_layout="nhd")


class TestMHAPagedCpuCopy(CustomTestCase):
    def _assert_kv_match(
        self,
        pool: MHATokenToKVPool,
        orig_k: list[torch.Tensor],
        orig_v: list[torch.Tensor],
        canary_k: list[torch.Tensor],
        canary_v: list[torch.Tensor],
        old_slots: torch.Tensor,
        new_slots: torch.Tensor,
    ) -> None:
        total_slots = pool.size + pool.page_size
        got_k, got_v = _unpack_from_pool_layout(pool)
        old_long = old_slots.long()
        new_long = new_slots.long()
        restored_set = set(new_long.tolist())
        sibling_slots = torch.tensor(
            [s for s in range(total_slots) if s not in restored_set], dtype=torch.long
        )
        self.assertGreater(sibling_slots.numel(), 0)

        for layer_id in range(pool.layer_num):
            self.assertTrue(
                torch.equal(
                    _as_uint8(got_k[layer_id][new_long]),
                    _as_uint8(orig_k[layer_id][old_long]),
                ),
                f"K mismatch on layer {layer_id} ({pool.kv_cache_layout})",
            )
            self.assertTrue(
                torch.equal(
                    _as_uint8(got_v[layer_id][new_long]),
                    _as_uint8(orig_v[layer_id][old_long]),
                ),
                f"V mismatch on layer {layer_id} ({pool.kv_cache_layout})",
            )
            self.assertTrue(
                torch.equal(
                    _as_uint8(got_k[layer_id][sibling_slots]),
                    _as_uint8(canary_k[layer_id][sibling_slots]),
                ),
                f"K sibling corruption on layer {layer_id} ({pool.kv_cache_layout})",
            )
            self.assertTrue(
                torch.equal(
                    _as_uint8(got_v[layer_id][sibling_slots]),
                    _as_uint8(canary_v[layer_id][sibling_slots]),
                ),
                f"V sibling corruption on layer {layer_id} ({pool.kv_cache_layout})",
            )

    def _assert_relocated_roundtrip(
        self,
        pool: MHATokenToKVPool,
        old_slots: torch.Tensor,
        new_slots: torch.Tensor,
        *,
        chunk_size: int,
        seed: int,
    ) -> None:
        total_slots = pool.size + pool.page_size
        pool.cpu_offloading_chunk_size = chunk_size
        orig_k, orig_v = _make_unique_linear_kv(
            total_slots,
            pool.head_num,
            pool.head_dim,
            pool.v_head_dim,
            pool.store_dtype,
            pool.layer_num,
            seed=seed,
        )
        _pack_to_pool_layout(pool, orig_k, orig_v)

        saved = pool.get_cpu_copy(old_slots)

        # Poison old slots AND replace the pool with fresh per-slot canary data
        # (simulating slot reuse by concurrent requests while retracted).
        canary_k, canary_v = _make_unique_linear_kv(
            total_slots,
            pool.head_num,
            pool.head_dim,
            pool.v_head_dim,
            pool.store_dtype,
            pool.layer_num,
            seed=seed + 1000,
        )
        _pack_to_pool_layout(pool, canary_k, canary_v)

        pool.load_cpu_copy(saved, new_slots)
        self._assert_kv_match(
            pool, orig_k, orig_v, canary_k, canary_v, old_slots, new_slots
        )

    def test_vectorized_5d_relocation_preserves_siblings(self):
        """SHUFFLE 5D backup/restore handles multi-page, partial-page,
        non-contiguous, shifted-offset, cross-chunk, and both bf16 (X=8) and
        fp8 (X=16) pools without touching sibling slots in the same page."""
        configs = [
            # (dtype, expected_x, page_size, head_dim, v_head_dim, via_env, chunk_size)
            (torch.bfloat16, 8, 16, 32, 32, True, 7),
            (torch.float16, 8, 64, 32, 32, False, 19),
            # FP8 uses store_dtype=uint8 (X=16); test both page_size==X and page_size>X.
            (torch.float8_e4m3fn, 16, 16, 32, 32, True, 5),
            (torch.float8_e4m3fn, 16, 64, 32, 48, True, 11),
        ]
        for idx, (
            dtype,
            expected_x,
            page_size,
            head_dim,
            v_head_dim,
            via_env,
            chunk_size,
        ) in enumerate(configs):
            with self.subTest(
                dtype=dtype,
                expected_x=expected_x,
                page_size=page_size,
                head_dim=head_dim,
                v_head_dim=v_head_dim,
                via_env=via_env,
            ):
                pool = _make_pool(
                    "vectorized_5d",
                    num_pages=6,
                    page_size=page_size,
                    dtype=dtype,
                    head_num=2,
                    head_dim=head_dim,
                    v_head_dim=v_head_dim,
                    layer_num=2,
                    via_env=via_env,
                )
                self.assertEqual(pool.kv_cache_layout, "vectorized_5d")
                self.assertEqual(pool._kv_vector_x, expected_x)
                self.assertEqual(
                    tuple(pool.k_buffer[0].shape),
                    (6, 2, head_dim // expected_x, page_size, expected_x),
                )
                self.assertEqual(
                    tuple(pool.v_buffer[0].shape),
                    (6, 2, page_size // expected_x, v_head_dim, expected_x),
                )

                # Non-contiguous, multi-page, partial-page slots including slots
                # both < num_pages (would overwrite whole pages) and >= num_pages
                # (would crash OOB) on the broken slot-as-page code.
                p = page_size
                old_slots = torch.tensor(
                    [
                        1,  # page 0, off 1 (< num_pages)
                        2,  # page 0, off 2 (< num_pages)
                        p + 0,
                        p + 3,
                        p + p - 1,
                        3 * p + 5,
                        3 * p + 6,
                        3 * p + 7,
                        3 * p + 8,
                        3 * p + 9,
                        2 * p + 1,
                        2 * p + p - 2,
                        5 * p + 11,
                    ],
                    dtype=torch.int32,
                )
                # Relocate to different pages AND different within-page offsets
                # (shifting both page_outer = off // X and page_inner = off % X),
                # leaving adjacent slots inside the same page & X-lane untouched.
                new_slots = torch.tensor(
                    [
                        4 * p + 2,
                        4 * p + 9,
                        5 * p + 4,
                        2 * p + 0,
                        2 * p + 7,
                        1 * p + 10,
                        1 * p + 11,
                        1 * p + 12,
                        1 * p + 13,
                        4 * p + 15,
                        3 * p + 3,
                        5 * p + 1,
                        0 * p + 14,
                    ],
                    dtype=torch.int32,
                )
                self._assert_relocated_roundtrip(
                    pool, old_slots, new_slots, chunk_size=chunk_size, seed=10 + idx
                )

    def test_vectorized_5d_small_slots_do_not_overwrite_whole_pages(self):
        """When all token slot IDs are smaller than num_pages, raw dim-0
        indexing silently copies and overwrites entire pages instead of raising
        IndexError. Verify only the exact target token slots are copied/written
        and every sibling slot in pages 0..num_pages-1 stays bit-exact."""
        pool = _make_pool(
            "vectorized_5d",
            num_pages=6,
            page_size=16,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=32,
            layer_num=2,
            via_env=True,
        )
        old_slots = torch.tensor([1, 2], dtype=torch.int32)
        new_slots = torch.tensor([3, 4], dtype=torch.int32)
        self._assert_relocated_roundtrip(
            pool, old_slots, new_slots, chunk_size=16, seed=99
        )

    def test_hnd_relocation_preserves_siblings(self):
        """HND backup/restore handles page_size=1 and page_size>1, bf16 and fp8,
        multi-page, partial-page, non-contiguous, and shifted-offset restores
        without corrupting sibling slots in the same physical page."""
        configs = [
            (torch.bfloat16, 1, 32, 32, True, 3),
            (torch.bfloat16, 16, 32, 48, True, 7),
            (torch.float8_e4m3fn, 64, 32, 32, False, 9),
        ]
        for idx, (
            dtype,
            page_size,
            head_dim,
            v_head_dim,
            via_env,
            chunk_size,
        ) in enumerate(configs):
            with self.subTest(
                dtype=dtype,
                page_size=page_size,
                head_dim=head_dim,
                v_head_dim=v_head_dim,
                via_env=via_env,
            ):
                num_pages = 20 if page_size == 1 else 6
                pool = _make_pool(
                    "hnd",
                    num_pages=num_pages,
                    page_size=page_size,
                    dtype=dtype,
                    head_num=2,
                    head_dim=head_dim,
                    v_head_dim=v_head_dim,
                    layer_num=2,
                    via_env=via_env,
                )
                self.assertTrue(pool.use_hnd)
                self.assertEqual(pool.kv_cache_layout, "hnd")
                self.assertEqual(
                    tuple(pool.k_buffer[0].shape), (num_pages, 2, page_size, head_dim)
                )
                self.assertEqual(
                    tuple(pool.v_buffer[0].shape), (num_pages, 2, page_size, v_head_dim)
                )

                if page_size == 1:
                    old_slots = torch.tensor(
                        [1, 4, 9, 13, 17, 2, 11], dtype=torch.int64
                    )
                    new_slots = torch.tensor(
                        [18, 3, 15, 7, 19, 6, 12], dtype=torch.int64
                    )
                else:
                    p = page_size
                    old_slots = torch.tensor(
                        [
                            1,
                            p + 2,
                            p + 3,
                            p + p - 1,
                            3 * p + 0,
                            3 * p + 5,
                            3 * p + 12,
                            2 * p + 7,
                            4 * p + 4,
                            4 * p + 15,
                        ],
                        dtype=torch.int32,
                    )
                    new_slots = torch.tensor(
                        [
                            5 * p + 13,
                            2 * p + 1,
                            2 * p + 9,
                            4 * p + 0,
                            1 * p + 6,
                            1 * p + 14,
                            5 * p + 3,
                            3 * p + 8,
                            0 * p + 10,
                            2 * p + 15,
                        ],
                        dtype=torch.int32,
                    )
                self._assert_relocated_roundtrip(
                    pool, old_slots, new_slots, chunk_size=chunk_size, seed=50 + idx
                )

    def test_cross_layout_cpu_copy_matches_nhd_bit_for_bit(self):
        """get_cpu_copy on nhd, hnd, and vectorized_5d produces byte-identical
        canonical (T, H, D) chunks for the same logical K/V tokens, including
        with asymmetric head_dim != v_head_dim and direct element-wise checks."""
        page_size, num_pages, head_num, head_dim, v_head_dim, layer_num = (
            16,
            5,
            2,
            32,
            48,
            2,
        )
        total_slots = num_pages * page_size
        orig_k, orig_v = _make_unique_linear_kv(
            total_slots,
            head_num,
            head_dim,
            v_head_dim,
            torch.bfloat16,
            layer_num,
            seed=123,
        )
        pools = {
            layout: _make_pool(
                layout,
                num_pages=num_pages,
                page_size=page_size,
                dtype=torch.bfloat16,
                head_num=head_num,
                head_dim=head_dim,
                v_head_dim=v_head_dim,
                layer_num=layer_num,
                via_env=(layout != "nhd"),
            )
            for layout in ("nhd", "hnd", "vectorized_5d")
        }
        slots = torch.tensor(
            [1, 17, 31, 33, 47, 48, 63, 70, 79, 15, 24], dtype=torch.int64
        )
        backups = {}
        for layout, pool in pools.items():
            pool.cpu_offloading_chunk_size = 4
            _pack_to_pool_layout(pool, orig_k, orig_v)
            backups[layout] = pool.get_cpu_copy(slots)

        for layout in ("hnd", "vectorized_5d"):
            for layer_id in range(layer_num):
                self.assertEqual(
                    len(backups[layout][layer_id]), len(backups["nhd"][layer_id])
                )
                for chunk_idx, ((k_got, v_got), (k_ref, v_ref)) in enumerate(
                    zip(backups[layout][layer_id], backups["nhd"][layer_id])
                ):
                    self.assertEqual(k_got.shape, k_ref.shape)
                    self.assertEqual(v_got.shape, v_ref.shape)
                    self.assertTrue(
                        torch.equal(_as_uint8(k_got), _as_uint8(k_ref)),
                        f"{layout} K backup diverged from nhd at layer={layer_id} chunk={chunk_idx}",
                    )
                    self.assertTrue(
                        torch.equal(_as_uint8(v_got), _as_uint8(v_ref)),
                        f"{layout} V backup diverged from nhd at layer={layer_id} chunk={chunk_idx}",
                    )

        # Independently verify SHUFFLE 5D element addressing directly against
        # shuffle_5d_cache.py's exact 16-byte vector width (X=8 for bf16) and
        # coordinate formulas after poisoning old slots and relocating.
        expected_x = 8
        new_slots = torch.tensor(
            [64, 50, 18, 78, 32, 3, 29, 45, 71, 55, 66], dtype=torch.int64
        )
        vec_pool = pools["vectorized_5d"]
        self.assertEqual(
            tuple(vec_pool.k_buffer[0].shape),
            (num_pages, head_num, head_dim // expected_x, page_size, expected_x),
        )
        self.assertEqual(
            tuple(vec_pool.v_buffer[0].shape),
            (num_pages, head_num, page_size // expected_x, v_head_dim, expected_x),
        )
        canary_k, canary_v = _make_unique_linear_kv(
            total_slots,
            head_num,
            head_dim,
            v_head_dim,
            torch.bfloat16,
            layer_num,
            seed=999,
        )
        # Verify asymmetric (head_dim != v_head_dim) relocated restore and
        # sibling preservation across all three layouts (nhd, hnd, vectorized_5d).
        for layout, pool in pools.items():
            _pack_to_pool_layout(pool, canary_k, canary_v)
            pool.load_cpu_copy(backups[layout], new_slots)
            self._assert_kv_match(
                pool, orig_k, orig_v, canary_k, canary_v, slots, new_slots
            )
        dst_to_src = dict(zip(new_slots.tolist(), slots.tolist()))
        for layer_id in range(layer_num):
            kb = vec_pool.k_buffer[layer_id].view(torch.uint16)
            vb = vec_pool.v_buffer[layer_id].view(torch.uint16)
            ok = orig_k[layer_id].view(torch.uint16)
            ov = orig_v[layer_id].view(torch.uint16)
            ck = canary_k[layer_id].view(torch.uint16)
            cv = canary_v[layer_id].view(torch.uint16)
            for s in range(total_slots):
                b, off = divmod(s, page_size)
                po, pi = divmod(off, expected_x)
                if s in dst_to_src:
                    ref_k, ref_v, ref_s = ok, ov, dst_to_src[s]
                else:
                    ref_k, ref_v, ref_s = ck, cv, s
                for h in range(head_num):
                    for d in range(head_dim):
                        self.assertEqual(
                            kb[b, h, d // expected_x, off, d % expected_x].item(),
                            ref_k[ref_s, h, d].item(),
                        )
                    for d in range(v_head_dim):
                        self.assertEqual(
                            vb[b, h, po, d, pi].item(),
                            ref_v[ref_s, h, d].item(),
                        )

    def test_hybrid_linear_kv_pool_paged_cpu_copy(self):
        """HybridLinearKVPool delegates full-attention KV backup/restore to its
        paged MHATokenToKVPool while carrying Mamba recurrent state alongside."""
        page_size, num_pages = 16, 5
        total_slots = num_pages * page_size
        mamba_shape = Mamba2StateShape.create(
            tp_world_size=1,
            intermediate_size=16,
            n_groups=1,
            num_heads=2,
            head_dim=8,
            state_size=4,
            conv_kernel=4,
        )
        mamba_layers = [0, 2]
        full_layers = [1, 3]
        with envs.SGLANG_MAMBA_SSM_DTYPE.override("bfloat16"):
            mamba_params = Mamba2CacheParams(shape=mamba_shape, layers=mamba_layers)

        for layout in ("vectorized_5d", "hnd"):
            with self.subTest(layout=layout):
                mamba_pool = MambaPool(
                    size=4,
                    spec_state_size=0,
                    cache_params=mamba_params,
                    mamba_layer_ids=mamba_layers,
                    device="cpu",
                    enable_memory_saver=False,
                )
                with ExitStack() as stack:
                    if layout == "vectorized_5d":
                        stack.enter_context(
                            patch("sglang.srt.mem_cache.memory_pool._use_aiter", True)
                        )
                        stack.enter_context(envs.SGLANG_USE_HND_KVCACHE.override(False))
                        stack.enter_context(
                            envs.SGLANG_AITER_KV_CACHE_LAYOUT.override("vectorized_5d")
                        )
                    else:
                        stack.enter_context(envs.SGLANG_USE_HND_KVCACHE.override(True))
                    hybrid = HybridLinearKVPool(
                        size=(num_pages - 1) * page_size,
                        dtype=torch.bfloat16,
                        page_size=page_size,
                        head_num=2,
                        head_dim=32,
                        full_attention_layer_ids=full_layers,
                        device="cpu",
                        mamba_pool=mamba_pool,
                        enable_memory_saver=False,
                    )

                self.assertEqual(hybrid.full_kv_pool.kv_cache_layout, layout)
                hybrid.full_kv_pool.cpu_offloading_chunk_size = 5

                orig_k, orig_v = _make_unique_linear_kv(
                    total_slots, 2, 32, 32, torch.bfloat16, len(full_layers), seed=200
                )
                _pack_to_pool_layout(hybrid.full_kv_pool, orig_k, orig_v)

                # Fill Mamba conv/temporal state with distinct per-slot values.
                gen = torch.Generator(device="cpu").manual_seed(201)
                for conv in mamba_pool.mamba_cache.conv:
                    conv.copy_(
                        torch.randn(conv.shape, generator=gen, dtype=torch.float32).to(
                            conv.dtype
                        )
                    )
                mamba_pool.mamba_cache.temporal.copy_(
                    torch.randn(
                        mamba_pool.mamba_cache.temporal.shape,
                        generator=gen,
                        dtype=torch.float32,
                    ).to(mamba_pool.mamba_cache.temporal.dtype)
                )
                orig_conv = [c.clone() for c in mamba_pool.mamba_cache.conv]
                orig_temp = mamba_pool.mamba_cache.temporal.clone()

                old_kv = torch.tensor(
                    [16, 17, 29, 31, 48, 55, 67, 79], dtype=torch.int32
                )
                new_kv = torch.tensor(
                    [34, 35, 66, 70, 19, 25, 49, 60], dtype=torch.int32
                )
                old_mamba = torch.tensor([1], dtype=torch.int64)
                new_mamba = torch.tensor([3], dtype=torch.int64)

                saved = hybrid.get_cpu_copy(old_kv, mamba_indices=old_mamba)

                # Overwrite KV pool with canary data and overwrite Mamba slots.
                canary_k, canary_v = _make_unique_linear_kv(
                    total_slots, 2, 32, 32, torch.bfloat16, len(full_layers), seed=299
                )
                _pack_to_pool_layout(hybrid.full_kv_pool, canary_k, canary_v)
                for conv in mamba_pool.mamba_cache.conv:
                    conv[:, 1] = -9.0
                    conv[:, 3] = -7.0
                mamba_pool.mamba_cache.temporal[:, 1] = -9.0
                mamba_pool.mamba_cache.temporal[:, 3] = -7.0
                canary_conv_slot2 = [
                    c[:, 2].clone() for c in mamba_pool.mamba_cache.conv
                ]
                canary_temp_slot2 = mamba_pool.mamba_cache.temporal[:, 2].clone()

                hybrid.load_cpu_copy(saved, new_kv, mamba_indices=new_mamba)

                self._assert_kv_match(
                    hybrid.full_kv_pool,
                    orig_k,
                    orig_v,
                    canary_k,
                    canary_v,
                    old_kv,
                    new_kv,
                )
                for conv, orig_c, sib_c in zip(
                    mamba_pool.mamba_cache.conv, orig_conv, canary_conv_slot2
                ):
                    self.assertTrue(torch.equal(conv[:, 3], orig_c[:, 1]))
                    self.assertTrue(torch.equal(conv[:, 2], sib_c))
                self.assertTrue(
                    torch.equal(mamba_pool.mamba_cache.temporal[:, 3], orig_temp[:, 1])
                )
                self.assertTrue(
                    torch.equal(
                        mamba_pool.mamba_cache.temporal[:, 2], canary_temp_slot2
                    )
                )

    def test_swa_kv_pool_paged_cpu_copy_with_window_filtering(self):
        """SWAKVPool backup/restore works when both full and SWA sub-pools use
        vectorized_5d or HND, including unmapped prefix slots (swa_idx==0) and
        narrower post-resume windows filtered via filter_window_cpu_copy."""
        page_size, full_pages, swa_pages = 16, 5, 4
        full_total = full_pages * page_size
        swa_total = swa_pages * page_size

        for layout in ("vectorized_5d", "hnd"):
            with self.subTest(layout=layout):
                swa_pool = SWAKVPool(
                    size=(full_pages - 1) * page_size,
                    size_swa=(swa_pages - 1) * page_size,
                    page_size=page_size,
                    dtype=torch.bfloat16,
                    head_num=2,
                    head_dim=32,
                    swa_head_num=2,
                    swa_head_dim=32,
                    swa_v_head_dim=48,
                    swa_attention_layer_ids=[0, 2],
                    full_attention_layer_ids=[1],
                    device="cpu",
                    enable_memory_saver=False,
                    enable_alt_stream=False,
                    kv_cache_layout=layout,
                )
                self.assertEqual(swa_pool.full_kv_pool.kv_cache_layout, layout)
                self.assertEqual(swa_pool.swa_kv_pool.kv_cache_layout, layout)
                swa_pool.full_kv_pool.cpu_offloading_chunk_size = 5
                swa_pool.swa_kv_pool.cpu_offloading_chunk_size = 3

                orig_fk, orig_fv = _make_unique_linear_kv(
                    full_total, 2, 32, 32, torch.bfloat16, 1, seed=300
                )
                orig_sk, orig_sv = _make_unique_linear_kv(
                    swa_total, 2, 32, 48, torch.bfloat16, 2, seed=301
                )
                _pack_to_pool_layout(swa_pool.full_kv_pool, orig_fk, orig_fv)
                _pack_to_pool_layout(swa_pool.swa_kv_pool, orig_sk, orig_sv)

                # 10 request tokens: first 3 are outside SWA window (mapped to 0),
                # remaining 7 map to multi-page/partial-page SWA slots.
                old_full = torch.tensor(
                    [16, 17, 18, 33, 34, 47, 48, 55, 66, 79], dtype=torch.int64
                )
                old_swa = torch.tensor(
                    [0, 0, 0, 17, 18, 31, 32, 39, 50, 62], dtype=torch.int64
                )
                mapping = torch.zeros(full_total + 1, dtype=torch.int64)
                mapping[-1] = -1
                mapping[old_full] = old_swa
                swa_pool.full_to_swa_index_mapping = mapping

                saved = swa_pool.get_cpu_copy(old_full)

                # Poison both pools with fresh canaries and relocate to new slots.
                canary_fk, canary_fv = _make_unique_linear_kv(
                    full_total, 2, 32, 32, torch.bfloat16, 1, seed=350
                )
                canary_sk, canary_sv = _make_unique_linear_kv(
                    swa_total, 2, 32, 48, torch.bfloat16, 2, seed=351
                )
                _pack_to_pool_layout(swa_pool.full_kv_pool, canary_fk, canary_fv)
                _pack_to_pool_layout(swa_pool.swa_kv_pool, canary_sk, canary_sv)

                # On resume, drop two more prefix tokens from the SWA window so
                # filter_window_cpu_copy must trim and re-chunk the 5D/HND backup.
                new_full = torch.tensor(
                    [64, 65, 66, 19, 20, 35, 36, 52, 53, 28], dtype=torch.int64
                )
                new_swa = torch.tensor(
                    [0, 0, 0, 0, 0, 49, 50, 21, 22, 37], dtype=torch.int64
                )
                mapping[:-1].zero_()
                mapping[new_full] = new_swa

                swa_pool.load_cpu_copy(saved, new_full)

                self._assert_kv_match(
                    swa_pool.full_kv_pool,
                    orig_fk,
                    orig_fv,
                    canary_fk,
                    canary_fv,
                    old_full,
                    new_full,
                )
                self._assert_kv_match(
                    swa_pool.swa_kv_pool,
                    orig_sk,
                    orig_sv,
                    canary_sk,
                    canary_sv,
                    old_swa[5:],
                    new_swa[5:],
                )

    def test_req_offload_and_load_kv_cache_with_paged_allocator(self):
        """End-to-end Req.offload_kv_cache -> free/reuse -> Req.load_kv_cache
        with PagedTokenToKVPoolAllocator and int32 ReqToTokenPool rows."""
        page_size, num_pages = 16, 10
        total_slots = num_pages * page_size

        def _alloc_partial(allocator: PagedTokenToKVPoolAllocator, n_tokens: int):
            zero = torch.tensor([0], dtype=torch.int64)
            seq = torch.tensor([n_tokens], dtype=torch.int64)
            return allocator.alloc_extend(zero, zero, seq, seq, zero, n_tokens)

        for layout in ("vectorized_5d", "hnd"):
            with self.subTest(layout=layout):
                pool = _make_pool(
                    layout,
                    num_pages=num_pages,
                    page_size=page_size,
                    dtype=torch.bfloat16,
                    head_num=2,
                    head_dim=32,
                    layer_num=2,
                    via_env=True,
                )
                allocator = PagedTokenToKVPoolAllocator(
                    size=(num_pages - 1) * page_size,
                    page_size=page_size,
                    dtype=torch.bfloat16,
                    device="cpu",
                    kvcache=pool,
                    need_sort=False,
                )
                req_to_token_pool = ReqToTokenPool(
                    size=4,
                    row_width=64,
                    device="cpu",
                    enable_memory_saver=False,
                )

                # Allocate 2 full pages + 5 tail tokens (37 tokens total) for req_a,
                # and 1 page + 3 tail tokens (19 tokens) for concurrent req_b.
                slots_a_old = _alloc_partial(allocator, 37)
                slots_b = _alloc_partial(allocator, 19)
                self.assertIsNotNone(slots_a_old)
                self.assertIsNotNone(slots_b)

                req_a = Req(
                    rid="req-a",
                    origin_input_text="",
                    origin_input_ids=array("q", range(30)),
                    sampling_params=SamplingParams(temperature=0),
                )
                req_a.output_ids = array("q", range(8))  # seqlen=38 -> 37 cached tokens
                req_a.kv = ReqKvInfo(req_pool_idx=0)
                req_to_token_pool.req_to_token[0, :37] = slots_a_old.to(torch.int32)

                orig_k, orig_v = _make_unique_linear_kv(
                    total_slots, 2, 32, 32, torch.bfloat16, 2, seed=400
                )
                _pack_to_pool_layout(pool, orig_k, orig_v)

                # Retract req_a to CPU backup and release its physical pages.
                req_a.offload_kv_cache(req_to_token_pool, allocator)
                self.assertIsNotNone(req_a.kv.retraction_backup)
                allocator.free(slots_a_old)

                # Another request allocates pages (reusing req_a's freed pages)
                # and poisons them while req_b keeps its live pages untouched.
                slots_c = allocator.alloc(16)
                self.assertIsNotNone(slots_c)
                slots_a_new = _alloc_partial(allocator, 37)
                self.assertIsNotNone(slots_a_new)
                self.assertFalse(torch.equal(slots_a_old, slots_a_new))

                # Fill non-req_b slots with fresh canary data before resuming req_a
                # (including unused tail offsets in req_a's new partial tail page!).
                canary_k, canary_v = _make_unique_linear_kv(
                    total_slots, 2, 32, 32, torch.bfloat16, 2, seed=450
                )
                # Keep req_b's original data intact in the canary snapshot.
                for layer_id in range(2):
                    canary_k[layer_id][slots_b.long()] = orig_k[layer_id][
                        slots_b.long()
                    ]
                    canary_v[layer_id][slots_b.long()] = orig_v[layer_id][
                        slots_b.long()
                    ]
                _pack_to_pool_layout(pool, canary_k, canary_v)

                # Resume req_a at its newly allocated slots.
                req_to_token_pool.req_to_token[0, :37] = slots_a_new.to(torch.int32)
                req_a.load_kv_cache(req_to_token_pool, allocator)
                self.assertIsNone(req_a.kv.retraction_backup)

                # _assert_kv_match checks both req_a's restored slots AND every
                # non-req_a slot (including req_b's live pages and unused tail
                # offsets in req_a's new partial tail page).
                self._assert_kv_match(
                    pool,
                    orig_k,
                    orig_v,
                    canary_k,
                    canary_v,
                    slots_a_old,
                    slots_a_new,
                )

    def test_bounds_and_dtype_validation_leaves_pool_untouched(self):
        """Negative slots, logical/physical upper-bound OOB (including after
        post-capture size shrink and with async asserts enabled), non-integer
        dtypes, and non-1D indices are rejected upfront before any gather or
        scatter, leaving the pool bit-for-bit untouched even on mixed
        multi-chunk destination lists."""
        for layout in ("vectorized_5d", "hnd"):
            with self.subTest(layout=layout):
                pool = _make_pool(layout, num_pages=4, page_size=16, layer_num=2)
                total_slots = pool.size + pool.page_size  # 64
                pool.cpu_offloading_chunk_size = 2

                orig_k, orig_v = _make_unique_linear_kv(
                    total_slots, 2, 32, 32, torch.bfloat16, 2, seed=700
                )
                _pack_to_pool_layout(pool, orig_k, orig_v)
                saved_1 = pool.get_cpu_copy(torch.tensor([17], dtype=torch.int64))
                saved_3 = pool.get_cpu_copy(
                    torch.tensor([17, 33, 49], dtype=torch.int64)
                )

                canary_k, canary_v = _make_unique_linear_kv(
                    total_slots, 2, 32, 32, torch.bfloat16, 2, seed=701
                )
                _pack_to_pool_layout(pool, canary_k, canary_v)
                before_k = [b.clone() for b in pool.k_buffer]
                before_v = [b.clone() for b in pool.v_buffer]

                def _assert_untouched() -> None:
                    for got, ref in zip(
                        pool.k_buffer + pool.v_buffer, before_k + before_v
                    ):
                        self.assertTrue(
                            torch.equal(_as_uint8(got), _as_uint8(ref)),
                            f"Pool was mutated after rejected {layout} CPU copy",
                        )

                # Negative source and destination slots must fail with IndexError
                # instead of wrapping page=-1 into the last physical page.
                with self.assertRaises(IndexError):
                    pool.get_cpu_copy(torch.tensor([-1], dtype=torch.int64))
                with self.assertRaises(IndexError):
                    pool.get_cpu_copy(torch.tensor([17, 18, -1], dtype=torch.int32))
                with self.assertRaises(IndexError):
                    pool.load_cpu_copy(saved_1, torch.tensor([-1], dtype=torch.int64))
                _assert_untouched()
                # Mixed valid (chunk 0) + negative (chunk 1) destination list:
                # upfront validation must reject before chunk 0 writes anything.
                with self.assertRaises(IndexError):
                    pool.load_cpu_copy(
                        saved_3, torch.tensor([17, 18, -1], dtype=torch.int32)
                    )
                _assert_untouched()

                # Physical upper-bound OOB (single and mixed multi-chunk), both
                # with default flags and with SGLANG_ENABLE_ASYNC_ASSERT=True.
                with self.assertRaises(IndexError):
                    pool.get_cpu_copy(torch.tensor([total_slots], dtype=torch.int64))
                with self.assertRaises(IndexError):
                    pool.load_cpu_copy(
                        saved_3, torch.tensor([17, 18, total_slots], dtype=torch.int64)
                    )
                _assert_untouched()
                with envs.SGLANG_ENABLE_ASYNC_ASSERT.override(True):
                    with self.assertRaises(IndexError):
                        pool.get_cpu_copy(
                            torch.tensor([total_slots], dtype=torch.int64)
                        )
                    with self.assertRaises(IndexError):
                        pool.load_cpu_copy(
                            saved_1, torch.tensor([-1], dtype=torch.int64)
                        )
                _assert_untouched()

                # Logical upper-bound OOB after post-capture size finalization:
                # self.size shrinks while reserved tensor shape[0] stays fixed.
                pool.size = 2 * pool.page_size  # logical slots: [0, 48), physical: 64
                logical_limit = pool.size + pool.page_size  # 48
                self.assertEqual(
                    len(pool.get_cpu_copy(torch.tensor([logical_limit - 1]))), 2
                )
                with self.assertRaises(IndexError):
                    pool.get_cpu_copy(torch.tensor([logical_limit], dtype=torch.int64))
                with self.assertRaises(IndexError):
                    pool.load_cpu_copy(
                        saved_3,
                        torch.tensor([17, 18, logical_limit], dtype=torch.int64),
                    )
                _assert_untouched()

                # Non-integer dtypes (nonempty and empty) and non-1D indices
                # (including 0-D scalar and empty 2-D) are rejected upfront on
                # both get_cpu_copy and load_cpu_copy before any length branch.
                for bad_indices in (
                    torch.tensor([1.5], dtype=torch.float32),
                    torch.tensor([True], dtype=torch.bool),
                    torch.tensor([1 + 0j], dtype=torch.complex64),
                    torch.empty(0, dtype=torch.float32),
                    torch.empty(0, dtype=torch.bool),
                    torch.empty(0, dtype=torch.complex64),
                    torch.quantize_per_tensor(torch.zeros(0), 1.0, 0, torch.quint8),
                    torch.quantize_per_tensor(
                        torch.tensor([1.0]), 1.0, 0, torch.quint8
                    ),
                    [1.5],
                ):
                    with self.assertRaises(TypeError):
                        pool.get_cpu_copy(bad_indices)
                    with self.assertRaises(TypeError):
                        pool.load_cpu_copy(saved_1, bad_indices)
                    _assert_untouched()

                for bad_rank_indices in (
                    torch.tensor(1, dtype=torch.int64),
                    torch.tensor([[1, 2]], dtype=torch.int64),
                    torch.empty((0, 2), dtype=torch.int64),
                ):
                    with self.assertRaises(ValueError):
                        pool.get_cpu_copy(bad_rank_indices)
                    with self.assertRaises(ValueError):
                        pool.load_cpu_copy(saved_1, bad_rank_indices)
                    _assert_untouched()

                # Restore full logical size and verify unsigned integer slot
                # vectors (uint8/uint16/uint32/uint64) round-trip cleanly on
                # both get_cpu_copy and load_cpu_copy while out-of-range uint64
                # values (>= total_slots and >= 2**63) still raise IndexError.
                pool.size = total_slots - pool.page_size
                for u_dtype in (
                    torch.uint8,
                    torch.uint16,
                    torch.uint32,
                    torch.uint64,
                ):
                    src_u = torch.tensor([1, 19, 37], dtype=u_dtype)
                    dst_u = torch.tensor([50, 2, 31], dtype=u_dtype)
                    self._assert_relocated_roundtrip(
                        pool, src_u, dst_u, chunk_size=2, seed=720
                    )

                _pack_to_pool_layout(pool, canary_k, canary_v)
                before_k = [b.clone() for b in pool.k_buffer]
                before_v = [b.clone() for b in pool.v_buffer]
                for bad_u64 in (total_slots, 2**63, 2**64 - 1):
                    with self.assertRaises(IndexError):
                        pool.get_cpu_copy(torch.tensor([bad_u64], dtype=torch.uint64))
                    with self.assertRaises(IndexError):
                        pool.load_cpu_copy(
                            saved_3,
                            torch.tensor([17, 18, bad_u64], dtype=torch.uint64),
                        )
                    _assert_untouched()

    def test_edge_cases_and_layout_guards(self):
        """Empty indices, zero-layer pools, Python-list indices, and
        unsupported custom layouts behave deterministically."""
        for layout in ("vectorized_5d", "hnd"):
            with self.subTest(layout=layout):
                pool = _make_pool(layout, num_pages=4, page_size=16, layer_num=2)
                before_k = [b.clone() for b in pool.k_buffer]
                before_v = [b.clone() for b in pool.v_buffer]

                # Valid empty indices (lists, tuples, ranges, and integer
                # tensors): no-op, leaves buffers untouched.
                for empty in (
                    [],
                    (),
                    range(0),
                    torch.empty(0, dtype=torch.int64),
                    torch.empty(0, dtype=torch.uint16),
                ):
                    saved_empty = pool.get_cpu_copy(empty)
                    self.assertEqual(saved_empty, [[], []])
                    pool.load_cpu_copy(saved_empty, empty)
                    for got, ref in zip(
                        pool.k_buffer + pool.v_buffer, before_k + before_v
                    ):
                        self.assertTrue(torch.equal(got, ref))

                # Python list indices round-trip cleanly.
                total_slots = pool.size + pool.page_size
                orig_k, orig_v = _make_unique_linear_kv(
                    total_slots, 2, 32, 32, torch.bfloat16, 2, seed=500
                )
                _pack_to_pool_layout(pool, orig_k, orig_v)
                saved_list = pool.get_cpu_copy([17, 35, 62])
                pool.load_cpu_copy(saved_list, [49, 2, 31])
                got_k, got_v = _unpack_from_pool_layout(pool)
                self.assertTrue(
                    torch.equal(
                        _as_uint8(got_k[0][[49, 2, 31]]),
                        _as_uint8(orig_k[0][[17, 35, 62]]),
                    )
                )
                self.assertTrue(
                    torch.equal(
                        _as_uint8(got_v[1][[49, 2, 31]]),
                        _as_uint8(orig_v[1][[17, 35, 62]]),
                    )
                )

                # Zero-layer pool (e.g. all-SWA model's empty full sub-pool).
                zero_layer_pool = _make_pool(
                    layout, num_pages=4, page_size=16, layer_num=0
                )
                self.assertEqual(
                    zero_layer_pool.get_cpu_copy(torch.tensor([1, 17])), []
                )
                zero_layer_pool.load_cpu_copy([], torch.tensor([1, 17]))

                # Scale buffers attached to a paged layout fail loudly rather
                # than silently dropping per-token scales during retraction.
                for scale_attr in (
                    "k_scale_buffer",
                    "v_scale_buffer",
                    "native_k_scale_buffer",
                    "native_v_scale_buffer",
                ):
                    scaled_pool = _make_pool(
                        layout, num_pages=4, page_size=16, layer_num=1
                    )
                    setattr(
                        scaled_pool,
                        scale_attr,
                        [torch.zeros(64, 4, dtype=torch.uint8)],
                    )
                    with self.assertRaises(NotImplementedError):
                        scaled_pool.get_cpu_copy(torch.tensor([1]))
                    with self.assertRaises(NotImplementedError):
                        scaled_pool.load_cpu_copy([], torch.tensor([1]))

        # Unknown non-NHD layout fails loudly rather than silently indexing dim 0.
        bad_pool = _make_pool("nhd", num_pages=4, page_size=16, layer_num=1)
        bad_pool.kv_cache_layout = "custom_paged"
        with self.assertRaises(NotImplementedError):
            bad_pool.get_cpu_copy(torch.tensor([1]))
        with self.assertRaises(NotImplementedError):
            bad_pool.load_cpu_copy([], torch.tensor([1]))


if __name__ == "__main__":
    unittest.main()
