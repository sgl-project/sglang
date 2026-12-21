"""CPU coverage for KPool request-slot selection and paged query rows."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.dsa import kpool_plan
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0, suite="base-a-test-cpu")


class _NoDeviceReadTensor(torch.Tensor):
    def tolist(self):
        raise AssertionError("Reading device request slots would synchronize")


def _batch(extend_lens=(3, 5), seq_lens=(5, 11), slots=(9, 2)):
    indices = torch.tensor(slots, dtype=torch.int64)
    return SimpleNamespace(
        batch_size=len(slots),
        extend_seq_lens_cpu=list(extend_lens),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int64),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int64),
        req_pool_indices=indices.as_subclass(_NoDeviceReadTensor),
        req_pool_indices_cpu=indices,
    )


def _expected_plan():
    return kpool_plan._KPoolCpuPlan(
        pool_batch_idx=[0, 1],
        pool_req=[9, 2],
        pool_pool_id=[0, 1],
        pool_n_from_tail=[2, 2],
        pool_chunk_src=[0, 3],
        pool_tail_logical_base=[0, 4],
        tail_req=[9, 2],
        tail_dst_logical_start=[4, 8],
        tail_chunk_src=[2, 5],
        tail_n_write=[1, 3],
        ragged_q_len=[3, 5],
        ragged_pool_pages=[1, 1],
        cu_pages_excl=[0, 1],
        cu_q_len_excl=[0, 3],
        total_pool_pages=2,
    )


def _replay_extend(prefix_lens, extend_lens, kpool, tail_size, pools, tails):
    """Run one extend's kpool plan over token positions, indexing the tail and
    the chunk as the assemble and tail-scatter kernels do."""
    slots = list(range(len(extend_lens)))
    seq_lens = [p + n for p, n in zip(prefix_lens, extend_lens)]
    plan = kpool_plan._kpool_cpu_plan(_batch(extend_lens, seq_lens, slots), kpool, 64)
    chunk = [
        (req, pos)
        for req, p, n in zip(slots, prefix_lens, extend_lens)
        for pos in range(p, p + n)
    ]
    for req, pool_id, n_tail, src, base in zip(
        plan.pool_req,
        plan.pool_pool_id,
        plan.pool_n_from_tail,
        plan.pool_chunk_src,
        plan.pool_tail_logical_base,
    ):
        group = [tails[req].get((base + s) % tail_size) for s in range(n_tail)]
        for s in range(n_tail, kpool):
            chunk_req, pos = chunk[src + s - n_tail]
            assert chunk_req == req
            group.append(pos)
        pools[(req, pool_id)] = group
    for req, dst, src, n in zip(
        plan.tail_req,
        plan.tail_dst_logical_start,
        plan.tail_chunk_src,
        plan.tail_n_write,
    ):
        for s in range(n):
            assert chunk[src + s][0] == req
            tails[req][(dst + s) % tail_size] = chunk[src + s][1]


class TestKPoolPlannerCpuMirror(unittest.TestCase):
    def test_extend_split_before_its_last_token_pools_the_same_tokens(self):
        """A prefill draft extend may run as every token but the last, then the
        last token alone; each pooled group must read the same positions and
        the tail must end the same as with one extend."""
        prefix_lens = [0, 0, 0, 0, 3, 5, 6, 2]
        extend_lens = [2, 4, 5, 9, 2, 7, 6, 2]
        for tail_size in (4, 10):
            with self.subTest(tail_size=tail_size):

                def history():
                    # Tails already hold the prefix's open group.
                    tails = [
                        {pos % tail_size: pos for pos in range(p - p % 4, p)}
                        for p in prefix_lens
                    ]
                    return {}, tails

                pools, tails = history()
                _replay_extend(prefix_lens, extend_lens, 4, tail_size, pools, tails)
                split_pools, split_tails = history()
                _replay_extend(
                    prefix_lens,
                    [n - 1 for n in extend_lens],
                    4,
                    tail_size,
                    split_pools,
                    split_tails,
                )
                _replay_extend(
                    [p + n - 1 for p, n in zip(prefix_lens, extend_lens)],
                    [1] * len(extend_lens),
                    4,
                    tail_size,
                    split_pools,
                    split_tails,
                )
                self.assertEqual(split_pools, pools)
                for (req, pool_id), group in pools.items():
                    self.assertEqual(group, list(range(4 * pool_id, 4 * pool_id + 4)))
                # Only the open group's slots are read later; closed ones may
                # keep stale entries on either path.
                for req, (p, n) in enumerate(zip(prefix_lens, extend_lens)):
                    open_group = range(p + n - (p + n) % 4, p + n)
                    for split_view in (tails, split_tails):
                        self.assertEqual(
                            [split_view[req][pos % tail_size] for pos in open_group],
                            list(open_group),
                        )

    def test_mirror_avoids_device_read_and_preserves_compression_rows(self):
        for tensor_lengths in (False, True):
            with self.subTest(tensor_lengths=tensor_lengths):
                batch = _batch()
                if tensor_lengths:
                    batch.extend_seq_lens_cpu = torch.tensor(batch.extend_seq_lens_cpu)
                plan = kpool_plan._kpool_cpu_plan(batch, 4, 64)
                self.assertEqual(plan, _expected_plan())

    def test_npu_fast_extend_plan_matches_reference_bitwise(self):
        from dataclasses import dataclass
        from typing import Optional
        from unittest.mock import patch

        from sglang.srt.environ import envs

        @dataclass(frozen=True)
        class _DummyMeta:
            kpool_extend_plan: Optional[kpool_plan.KPoolExtendPlan] = None

        orig_tensor = torch.tensor

        def tensor_no_pin(*args, **kwargs):
            kwargs.pop("pin_memory", None)
            return orig_tensor(*args, **kwargs)

        cases = [
            # (name, prefix_lens, extend_lens, slots, kpool, index_page_size, physical_page_size, use_cpu_indices, use_npu_seq_lens)
            ("single_aligned", [0], [16], [3], 4, 16, 64, True, False),
            ("single_unaligned", [5], [13], [7], 4, 16, 64, True, True),
            ("single_tail_only", [1], [2], [4], 4, 16, 64, True, False),
            (
                "multi_tail_only",
                [0, 1, 2],
                [2, 1, 1],
                [5, 2, 8],
                4,
                16,
                64,
                True,
                False,
            ),
            (
                "multi_exact_aligned",
                [0, 8, 16],
                [8, 12, 4],
                [0, 4, 2],
                4,
                16,
                64,
                True,
                True,
            ),
            (
                "multi_mixed_boundary",
                [0, 1, 3, 126, 510, 0],
                [3, 17, 130, 5, 19, 128],
                [1, 9, 4, 7, 2, 6],
                4,
                32,
                128,
                True,
                False,
            ),
            (
                "multi_device_req_indices",
                [2, 0, 7],
                [11, 6, 15],
                [11, 3, 6],
                4,
                16,
                64,
                False,
                True,
            ),
            ("empty_batch", [], [], [], 4, 16, 64, True, False),
            (
                "kpool_2_large_mix",
                [0, 3, 127],
                [1, 65, 258],
                [2, 5, 0],
                2,
                64,
                128,
                True,
                False,
            ),
        ]

        for (
            name,
            prefix_lens,
            extend_lens,
            slots,
            kpool,
            index_page_size,
            physical_page_size,
            use_cpu_indices,
            use_npu_seq_lens,
        ) in cases:
            with self.subTest(name=name):
                bs = len(slots)
                seq_lens = [p + q for p, q in zip(prefix_lens, extend_lens)]
                max_seq = max(seq_lens, default=0)
                num_pages = max(
                    (max_seq + physical_page_size - 1) // physical_page_size, 1
                )
                total_table_cols = num_pages * physical_page_size + physical_page_size
                # Distinct page IDs per (batch, page) aligned to kpool
                table = torch.zeros((max(bs, 1), total_table_cols), dtype=torch.int32)
                for b in range(bs):
                    for pg in range(total_table_cols // physical_page_size):
                        base = (b * 100 + pg + 1) * physical_page_size
                        start = pg * physical_page_size
                        table[b, start : start + physical_page_size] = torch.arange(
                            base, base + physical_page_size, dtype=torch.int32
                        )

                req_idx = torch.tensor(slots, dtype=torch.int64)
                batch = SimpleNamespace(
                    batch_size=bs,
                    forward_mode=SimpleNamespace(
                        is_extend_without_speculative=lambda: True,
                        is_draft_extend_v2=lambda: False,
                    ),
                    extend_seq_lens_cpu=list(extend_lens),
                    extend_prefix_lens_cpu=list(prefix_lens),
                    seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int64)
                    if use_npu_seq_lens
                    else None,
                    seq_lens=torch.tensor(seq_lens, dtype=torch.int64),
                    req_pool_indices=req_idx,
                    req_pool_indices_cpu=req_idx if use_cpu_indices else None,
                )
                npu_seq_lens_cpu = (
                    torch.tensor(seq_lens, dtype=torch.int64)
                    if use_npu_seq_lens
                    else None
                )
                cpu = kpool_plan._kpool_cpu_plan(
                    batch,
                    kpool,
                    index_page_size,
                    build_ragged_metadata=False,
                    npu_seq_lens_cpu=npu_seq_lens_cpu,
                )
                with patch.object(
                    kpool_plan.torch, "tensor", side_effect=tensor_no_pin
                ):
                    ref = kpool_plan._kpool_plan_to_npu(
                        cpu,
                        table,
                        None if use_cpu_indices else req_idx,
                        kpool,
                        index_page_size,
                    )
                fast = kpool_plan._build_kpool_extend_plan_npu_fast(
                    batch,
                    table,
                    None if use_cpu_indices else req_idx,
                    kpool,
                    index_page_size,
                    npu_seq_lens_cpu,
                )

                for field_name in (
                    "req",
                    "pool_id",
                    "n_from_tail",
                    "chunk_src",
                    "tail_logical_base",
                    "write_loc",
                ):
                    ref_t = getattr(ref.writes, field_name)
                    fast_t = getattr(fast.writes, field_name)
                    self.assertEqual(
                        ref_t.dtype, fast_t.dtype, f"writes.{field_name} dtype"
                    )
                    self.assertEqual(
                        ref_t.shape, fast_t.shape, f"writes.{field_name} shape"
                    )
                    self.assertTrue(
                        torch.equal(ref_t, fast_t),
                        f"writes.{field_name} mismatch: {ref_t} vs {fast_t}",
                    )
                for field_name in (
                    "req",
                    "dst_logical_start",
                    "chunk_src",
                    "n_write",
                ):
                    ref_t = getattr(ref.tails, field_name)
                    fast_t = getattr(fast.tails, field_name)
                    self.assertEqual(
                        ref_t.dtype, fast_t.dtype, f"tails.{field_name} dtype"
                    )
                    self.assertEqual(
                        ref_t.shape, fast_t.shape, f"tails.{field_name} shape"
                    )
                    self.assertTrue(
                        torch.equal(ref_t, fast_t),
                        f"tails.{field_name} mismatch: {ref_t} vs {fast_t}",
                    )

                # Also verify dispatch through init_kpool_extend_metadata toggle when layout is enabled.
                if (
                    kpool_plan._is_kpool_layout_enabled(kpool, physical_page_size)
                    and bs > 0
                ):
                    meta0 = _DummyMeta()
                    with (
                        envs.SGLANG_OPT_KPOOL_PLAN_FAST.override(False),
                        patch.object(
                            kpool_plan.torch, "tensor", side_effect=tensor_no_pin
                        ),
                    ):
                        out_ref = kpool_plan.init_kpool_extend_metadata(
                            meta0,
                            batch,
                            kpool=kpool,
                            physical_page_size=physical_page_size,
                            index_page_size=index_page_size,
                            topk_transform_method=None,
                            full_real_page_table=table,
                            build_ragged_metadata=False,
                            npu_seq_lens_cpu=npu_seq_lens_cpu,
                        )
                    with envs.SGLANG_OPT_KPOOL_PLAN_FAST.override(True):
                        out_fast = kpool_plan.init_kpool_extend_metadata(
                            meta0,
                            batch,
                            kpool=kpool,
                            physical_page_size=physical_page_size,
                            index_page_size=index_page_size,
                            topk_transform_method=None,
                            full_real_page_table=table,
                            build_ragged_metadata=False,
                            npu_seq_lens_cpu=npu_seq_lens_cpu,
                        )
                    self.assertTrue(
                        torch.equal(
                            out_ref.kpool_extend_plan.writes.write_loc,
                            out_fast.kpool_extend_plan.writes.write_loc,
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            out_ref.kpool_extend_plan.tails.dst_logical_start,
                            out_fast.kpool_extend_plan.tails.dst_logical_start,
                        )
                    )


if __name__ == "__main__":
    unittest.main()
