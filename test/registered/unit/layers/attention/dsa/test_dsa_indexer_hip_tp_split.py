import functools
import sys
import unittest
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace
from unittest import mock

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import dsa_indexer, dsa_indexer_hip
from sglang.srt.layers.attention.dsa.dsa_indexer import _IndexerTpSplit
from sglang.srt.layers.attention.dsa.dsa_indexer_hip import (
    tp_split_gather_topk,
    tp_split_topk_rows,
)
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import DSAIndexerMetadata
from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
    DSATopKBackend,
    TopkTransformMethod,
)
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    enable_breakable_cuda_graph,
)
from sglang.srt.models import deepseek_v2
from sglang.srt.runtime_context import get_parallel, override_platform
from sglang.srt.utils.aiter import use_aiter_gfx942
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_amd_ci(est_time=25, stage="base-b", runner_config="1-gpu-small-amd")


class _FakeTpGroup:
    def __init__(self, slots: list[torch.Tensor], rank_in_group: int) -> None:
        self._slots = slots
        self.rank_in_group = rank_in_group
        self.world_size = len(slots)

    def all_gather_into_tensor(self, output: torch.Tensor, input: torch.Tensor) -> None:
        if output.shape[0] % self.world_size != 0:
            raise AssertionError("output rows must divide evenly across ranks")
        slot = output.shape[0] // self.world_size
        rank_slice = output[self.rank_in_group * slot : (self.rank_in_group + 1) * slot]
        if output.dtype != torch.float32 or input.dtype != torch.float32:
            raise AssertionError("custom all-gather expects float32 views")
        if (
            input.shape != rank_slice.shape
            or input.stride() != rank_slice.stride()
            or input.data_ptr() != rank_slice.data_ptr()
        ):
            raise AssertionError("input must alias this rank's slot in output")
        slots = list(self._slots)
        slots[self.rank_in_group] = input.clone()
        output.copy_(torch.cat(slots, dim=0))


class TestDsaIndexerHipTpSplit(CustomTestCase):
    def test_tp_split_gather_returns_unpadded_rows_in_rank_order(self):
        """Uneven ROCm TP splits must gather top-k rows in rank order without raising ValueError or returning padding."""
        rows_per_rank = [5, 3, 4, 2]
        topk = 4
        slot = max(rows_per_rank)
        total_rows = sum(rows_per_rank)
        expected = torch.arange(total_rows * topk, dtype=torch.int32).reshape(
            total_rows, topk
        )
        expected[0, -1] = -1
        expected[-1, 0] = -1

        bounds = [0]
        for count in rows_per_rank:
            bounds.append(bounds[-1] + count)

        slots: list[torch.Tensor] = []
        for rank, count in enumerate(rows_per_rank):
            slot_buf = torch.full(size=(slot, topk), fill_value=-999, dtype=torch.int32)
            slot_buf[:count] = expected[bounds[rank] : bounds[rank + 1]]
            slots.append(slot_buf.view(torch.float32))

        for rank, count in enumerate(rows_per_rank):
            group = _FakeTpGroup(slots=slots, rank_in_group=rank)
            tp_split = _IndexerTpSplit(
                group=group,
                row_lo=bounds[rank],
                row_hi=bounds[rank + 1],
                rows_per_rank=rows_per_rank,
            )
            gather_buf, dst = tp_split_topk_rows(
                tp_split=tp_split,
                rows=count,
                topk=topk,
                device=torch.device("cpu"),
            )
            self.assertEqual(gather_buf.shape, (group.world_size * slot, topk))
            self.assertEqual(gather_buf.dtype, torch.int32)
            self.assertEqual(dst.shape, (count, topk))
            gather_buf.fill_(-777)
            dst.copy_(expected[bounds[rank] : bounds[rank + 1]])

            out = torch.empty(size=(total_rows, topk), dtype=torch.int32)
            tp_split_gather_topk(tp_split=tp_split, buf=gather_buf, out=out)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)


TP = 8
TOPK = 64
CACHED, NEW = 100_000, 6_000


# Adapted from _indexer() in test_dsa_indexer_tp_split_env.py of
# https://github.com/sgl-project/sglang/pull/54456
def _indexer(min_rows):
    indexer = dsa_indexer.Indexer(
        hidden_size=256,
        index_n_heads=4,
        index_head_dim=128,
        rope_head_dim=0,  # no rotary embedding: nothing here needs a GPU
        index_topk=TOPK,
        q_lora_rank=128,
        max_position_embeddings=4096,
        rope_theta=10000.0,
        layer_id=0,
        scale_fmt="ue8m0",
    )
    indexer.tp_split_min_rows = min_rows
    return indexer


def _wire(world):
    # per rank, the slot it puts into each of its all-gathers, in call order
    return [[] for _ in range(world)]


class _WireTpGroup:
    def __init__(self, wire, rank_in_group, pynccl_comm=None):
        self.wire = wire
        self.rank_in_group = rank_in_group
        self.world_size = len(wire)
        self.pynccl_comm = pynccl_comm
        self.gathered = []  # rows of the output of each all-gather, in call order

    def all_gather_into_tensor(self, output, input):
        nth = len(self.gathered)
        self.gathered.append(len(output))
        # aiter's in-place all-gather: this rank's float32 slot of the output
        slot = output[self.rank_in_group * (len(output) // self.world_size) :]
        assert output.dtype == input.dtype == torch.float32
        assert input.data_ptr() == slot.data_ptr()
        assert len(input) * self.world_size == len(output)
        self.wire[self.rank_in_group][nth : nth + 1] = [input.clone()]
        # The ranks run one after another: a rank's n-th gather is complete on the
        # second pass, once every rank's n-th slot is on the wire.
        if all(len(slots) > nth for slots in self.wire):
            output.copy_(torch.cat([slots[nth] for slots in self.wire]))

    def all_gatherv(self, *args, **kwargs):
        raise AssertionError("gfx942 with aiter gathers with all_gather_into_tensor")


def _tensors(value):
    if isinstance(value, torch.Tensor):
        yield value
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _tensors(item)


class _Allocations(TorchDispatchMode):
    """The bytes of every storage an op allocates while this is on. A view, and an op
    that writes in place or into ``out=``, return storage they were given, not new."""

    def __init__(self):
        super().__init__()
        self.nbytes = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        result = func(*args, **kwargs)
        given = {
            tensor.untyped_storage().data_ptr()
            for tensor in _tensors([*args, *kwargs.values()])
        }
        for tensor in _tensors(result):
            if tensor.untyped_storage().data_ptr() not in given:
                self.nbytes.append(tensor.untyped_storage().nbytes())
        return result


GATHER_TOPK = 3  # of the rows the gather helpers move in these tests


def _bound(world, rows, topk=GATHER_TOPK):
    # the bytes of `rows` int32 rows a slot, and not quite of one more
    return world * topk * 4 * (rows + 1) - 1


def _gather_on_every_rank(sizes, max_bytes=None, topk=GATHER_TOPK):
    """Each rank of a ``sizes`` row split writes its own top-k rows and gathers the
    others': the rows every rank must end up with, and what each rank did."""
    world, total = len(sizes), sum(sizes)
    bounds = [sum(sizes[:rank]) for rank in range(world + 1)]
    expected = torch.arange(total * topk, dtype=torch.int32).view(total, topk)
    # a top-k's -1 padding: NaN bits in the float32 view the rows travel as
    expected[0, -1] = expected[-1, 0] = -1
    wire = _wire(world)
    for _ in range(2):  # every rank sends its slots, then every rank gathers
        ranks = []
        for rank in range(world):
            group = _WireTpGroup(wire=wire, rank_in_group=rank)
            tp_split = _IndexerTpSplit(
                group=group,
                row_lo=bounds[rank],
                row_hi=bounds[rank + 1],
                rows_per_rank=sizes,
            )
            out = torch.full((total, topk), -555, dtype=torch.int32)
            with _Allocations() as allocations:
                buf, dst = tp_split_topk_rows(
                    tp_split=tp_split,
                    rows=sizes[rank],
                    topk=topk,
                    device=torch.device("cpu"),
                    out=out,
                    max_bytes=max_bytes,
                )
                buf.fill_(-777)  # what the padding of a slot would leave in a result
                dst.copy_(expected[bounds[rank] : bounds[rank + 1]])
                tp_split_gather_topk(tp_split=tp_split, buf=buf, out=out)
            ranks.append(
                SimpleNamespace(
                    out=out,
                    buf=buf,
                    dst=dst,
                    row_lo=bounds[rank],
                    gathered=group.gathered,
                    largest_allocation=max(allocations.nbytes),
                )
            )
    return expected, ranks


def _gather_buffer_bytes(sizes, max_bytes=None, topk=2048):
    """The bytes of a ``sizes`` row split's gather buffer at ``topk``, from its shape on
    the meta device: nothing is allocated."""
    meta = torch.device("meta")
    tp_split = _IndexerTpSplit(
        group=SimpleNamespace(world_size=len(sizes), rank_in_group=0),
        row_lo=0,
        row_hi=sizes[0],
        rows_per_rank=sizes,
    )
    buf, _ = tp_split_topk_rows(
        tp_split=tp_split,
        rows=sizes[0],
        topk=topk,
        device=meta,
        out=torch.empty((sum(sizes), topk), dtype=torch.int32, device=meta),
        max_bytes=max_bytes,
    )
    return buf.numel() * buf.element_size()


class TestUseAiterGfx942(CustomTestCase):
    def test_only_gfx942_with_aiter(self):
        cases = [
            (dict(is_hip=True, is_gfx95=False, is_gfx942=True), True, True),
            (dict(is_hip=True, is_gfx95=False, is_gfx942=True), False, False),
            (dict(is_hip=True, is_gfx95=True, is_gfx942=False), True, False),
            (dict(is_hip=False, is_gfx95=False, is_gfx942=False), True, False),
        ]
        for facts, aiter_on, expected in cases:
            with self.subTest(facts=facts, aiter_on=aiter_on):
                with (
                    override_platform(**facts),
                    envs.SGLANG_USE_AITER.override(aiter_on),
                ):
                    self.assertEqual(use_aiter_gfx942(), expected)


class TestDsaIndexerTpSplitGfx942(CustomTestCase):
    def setUp(self):
        self.graph_replay = False
        self.stream_capturing = False
        self.world_size = TP
        self.pynccl_comm = None

    def _split(
        self,
        min_rows=64,
        new=NEW,
        requests=None,
        rank=0,
        min_scores=0,
        min_saved=0,
        indexer=None,
        layer_id=None,
        **flags,
    ):
        # (cached, new) tokens of each request: one onto a long cached prefix unless
        # a test says otherwise
        requests = requests or [(CACHED, new)]
        new = sum(extend for _, extend in requests)
        batch = SimpleNamespace(
            seq_lens_cpu=torch.tensor([cached + extend for cached, extend in requests]),
            extend_seq_lens_cpu=[extend for _, extend in requests],
        )
        group = _WireTpGroup(
            wire=_wire(self.world_size),
            rank_in_group=rank,
            pynccl_comm=self.pynccl_comm,
        )
        # gfx942 with aiter unless a test says otherwise
        platform = dict(
            _is_cuda=False,
            _is_gfx95_supported=False,
            _use_aiter_gfx95=False,
            _use_aiter_gfx942=True,
        )
        with published_topology(tp_size=self.world_size):
            indexer = indexer or _indexer(min_rows)
            indexer.tp_split_min_rows = min_rows
            indexer.tp_split_min_scores = min_scores
            indexer.tp_split_min_saved_scores_per_shard_row = min_saved
            with (
                mock.patch.multiple(dsa_indexer, **{**platform, **flags}),
                mock.patch.object(
                    torch.cuda,
                    "is_current_stream_capturing",
                    lambda: self.stream_capturing,
                ),
                get_parallel().override(attn_tp_group=group),
                enable_breakable_cuda_graph() if self.graph_replay else nullcontext(),
            ):
                return indexer._indexer_tp_split(
                    forward_batch=batch, q_offset=new, layer_id=layer_id
                )

    def test_gfx942_breakable_graph_replay_still_splits(self):
        self.graph_replay = True
        self.assertIsNotNone(self._split())
        # a stream that is being captured never splits, on any platform
        self.stream_capturing = True
        self.assertIsNone(self._split())

    def test_gfx942_without_aiter_keeps_the_unsplit_path(self):
        self.assertIsNone(self._split(_use_aiter_gfx942=False))
        # not for want of PyNCCL: the platform itself is refused
        self.pynccl_comm = SimpleNamespace(available=True)
        self.assertIsNone(self._split(_use_aiter_gfx942=False))

    def test_no_split_below_the_row_floor_without_a_floor_or_at_tp1(self):
        self.assertIsNone(self._split(new=63))
        self.assertIsNotNone(self._split(new=64))
        self.assertIsNone(self._split(min_rows=None))
        self.world_size = 1
        self.assertIsNone(self._split())

    def test_saved_scores_per_shard_row_skips_short_or_skewed_cold_batches(self):
        """Critical-path saved scores ((scores * (tp - 1) / tp) / max(sizes)) must
        meet the floor, and multi-layer forwards memoize the plan past layer 0."""
        with published_topology(tp_size=TP):
            indexer = _indexer(256)
        gfx950 = dict(
            _is_gfx95_supported=True, _use_aiter_gfx95=True, _use_aiter_gfx942=False
        )

        def check(requests, world):
            self.world_size = world
            return self._split(
                min_rows=256,
                min_scores=24 * 1024 * 1024,
                min_saved=16 * 1024,
                requests=requests,
                indexer=indexer,
                **gfx950,
            )

        self.assertIsNotNone(check([(100_000, 256)], 8))
        self.assertIsNotNone(check([(100_000, 256)], 4))
        self.assertIsNone(check([(32_768, 256)], 8))
        self.assertIsNotNone(check([(0, 16_384)], 8))
        self.assertIsNone(check([(0, 16_384)], 4))
        self.assertIsNotNone(check([(0, 32_768)], 8))
        self.assertIsNotNone(check([(0, 32_768)], 4))
        skewed = [(0, 4096)] * 7 + [(100_000, 4096)]
        self.assertIsNone(check(skewed, 8))
        self.assertIsNone(check(skewed, 4))

        # Memoization across increasing layer IDs within one forward_batch:
        self.world_size = 8
        batch = SimpleNamespace(
            seq_lens_cpu=torch.tensor([100_256]),
            extend_seq_lens_cpu=[256],
        )
        next_batch = SimpleNamespace(
            seq_lens_cpu=torch.tensor([100_512]),
            extend_seq_lens_cpu=[512],
        )
        group = _WireTpGroup(wire=_wire(8), rank_in_group=0)
        with (
            published_topology(tp_size=8),
            mock.patch.multiple(dsa_indexer, _is_cuda=False, **gfx950),
            mock.patch.object(torch.cuda, "is_current_stream_capturing", lambda: False),
            get_parallel().override(attn_tp_group=group),
        ):
            s0 = indexer._indexer_tp_split(batch, 256, layer_id=0)
            with mock.patch.object(
                dsa_indexer,
                "_kv_balanced_scores_and_bounds",
                side_effect=AssertionError("layer 1 must reuse layer 0 memo"),
            ):
                s1 = indexer._indexer_tp_split(batch, 256, layer_id=1)
            self.assertEqual(s0, s1)
            # Layer 0 of the next forward step recomputes cleanly.
            s_next = indexer._indexer_tp_split(next_batch, 512, layer_id=0)
            self.assertEqual(sum(s_next.rows_per_rank), 512)

    def test_cuda_and_gfx950_keep_their_rules(self):
        cuda = dict(_is_cuda=True, _use_aiter_gfx942=False)
        gfx950 = dict(_is_gfx95_supported=True, _use_aiter_gfx942=False)
        # CUDA and gfx950 without aiter gather with PyNCCL's all_gatherv
        self.assertIsNone(self._split(**cuda))
        self.assertIsNone(self._split(**gfx950))
        self.assertIsNotNone(self._split(**gfx950, _use_aiter_gfx95=True))
        self.pynccl_comm = SimpleNamespace(available=True)
        self.assertIsNotNone(self._split(**cuda))
        self.assertIsNotNone(self._split(**gfx950))
        # inside a breakable graph only ROCm splits
        self.graph_replay = True
        self.assertIsNone(self._split(**cuda))
        self.assertIsNotNone(self._split(**gfx950))

    def test_a_gather_buffer_above_the_byte_bound_is_gathered_in_rounds(self):
        """Rows are split by the keys they score, so one rank can hold most of a batch;
        padding every rank's top-k gather slot to that shard took gigabytes."""
        # seven uncached 4,096-token prompts, then 4,096 tokens onto 350,000 cached
        mixed = [(0, 4096)] * 7 + [(350_000, 4096)]
        mixed_rows = [29039, 535, 535, 533, 533, 531, 531, 531]
        lone = [(0, 131_072)]
        lone_rows = [46340, 19195, 14729, 12417, 10940, 9890, 9095, 8466]
        cases = [
            # requests; rows per rank; bytes at topk 2048 with every slot padded to the
            # largest shard; rows a slot of each round under the bound
            (mixed, mixed_rows, 1_903_099_904, [16384, 12655]),
            (lone, lone_rows, 3_036_938_240, [16384, 16384, 13572]),
        ]
        for requests, sizes, padded_bytes, slots in cases:
            with self.subTest(requests=requests):
                # host-side lengths: every rank gets the shards of all ranks, the same
                splits = [self._split(requests=requests, rank=r) for r in range(TP)]
                self.assertEqual(
                    [split.rows_per_rank for split in splits], [sizes] * TP
                )
                self.assertEqual(_gather_buffer_bytes(sizes), padded_bytes)
                # 8 slots of 16,384 rows of 2,048 int32: the bound, to the byte
                bound = dsa_indexer_hip.TP_SPLIT_GATHER_MAX_BYTES
                self.assertEqual(_gather_buffer_bytes(sizes, bound), 1 << 30)
                max_bytes = _bound(TP, 16384)
                expected, ranks = _gather_on_every_rank(sizes, max_bytes)
                for rank, ran in enumerate(ranks):
                    self.assertEqual(ran.gathered, [TP * slot for slot in slots])
                    # nothing on the way is larger than the bound
                    self.assertLessEqual(ran.largest_allocation, max_bytes)
                    self.assertTrue(torch.equal(ran.out, expected), f"rank {rank}")

    def test_a_gather_buffer_within_the_byte_bound_is_the_one_padded_gather(self):
        """Within the bound the gather is the unbounded one: slots of the largest shard,
        a rank's top-k written into its slot, one all-gather."""
        # 6,000 tokens onto 100,000 cached, and one uncached 32,768-token prompt, whose
        # first rank holds 0.35 of the rows
        extend = self._split(requests=[(CACHED, NEW)]).rows_per_rank
        prompt = self._split(requests=[(0, 32_768)]).rows_per_rank
        self.assertEqual((max(extend), max(prompt)), (769, 11584))
        cases = [
            (extend, _bound(TP, 16384)),
            (prompt, _bound(TP, 16384)),
            # the largest shard fills a slot to the row
            ([8, 3, 3, 2], _bound(4, 8)),
        ]
        for sizes, max_bytes in cases:
            with self.subTest(sizes=sizes):
                world, slot = len(sizes), max(sizes)
                # at topk 2048 the bound leaves the buffer the size it was
                bound = dsa_indexer_hip.TP_SPLIT_GATHER_MAX_BYTES
                self.assertEqual(
                    _gather_buffer_bytes(sizes, bound), _gather_buffer_bytes(sizes)
                )
                expected, ranks = _gather_on_every_rank(sizes, max_bytes)
                for rank, ran in enumerate(ranks):
                    self.assertEqual(len(ran.buf), world * slot)
                    self.assertEqual(
                        ran.dst.data_ptr(), ran.buf[rank * slot].data_ptr()
                    )
                    self.assertEqual(ran.gathered, [world * slot])
                    self.assertTrue(torch.equal(ran.out, expected), f"rank {rank}")


class TestTpSplitBoundedGather(CustomTestCase):
    def test_rounds_gather_a_slot_of_every_shard_at_a_time(self):
        """Above the bound every rank writes its top-k to its rows of the result and
        all-gathers the next slot of rows of every shard a round, into one buffer."""
        cases = [
            # rows per rank; bound; rows of each all-gather
            # the largest shard is whole slots; shards of one row
            ([12, 1, 2, 1], _bound(4, 4), [16, 16, 16]),
            # the slots of the last round shrink to the 3 rows still to come
            ([11, 2, 2, 1], _bound(4, 4), [16, 16, 12]),
            # one row more than a slot holds
            ([9, 3, 2, 2], _bound(4, 8), [32, 4]),
            # 3 ranks; a shard ends one row into the second round
            ([13, 1, 6], _bound(3, 5), [15, 15, 9]),
            # the largest shard is not the first; another one takes three rounds
            ([1, 1, 29, 1, 1, 1, 1, 13], _bound(8, 6), [48, 48, 48, 48, 40]),
            # a bound below one row a slot: a row at a time
            ([3, 1, 1], 1, [3, 3, 3]),
        ]
        for sizes, max_bytes, gathers in cases:
            with self.subTest(sizes=sizes):
                expected, ranks = _gather_on_every_rank(sizes, max_bytes)
                for rank, ran in enumerate(ranks):
                    self.assertEqual(ran.dst.data_ptr(), ran.out[ran.row_lo].data_ptr())
                    # the same on every rank, or the all-gathers would not pair up
                    self.assertEqual(ran.gathered, gathers)
                    # the buffer, one round's rows, is the largest thing allocated
                    self.assertEqual(
                        ran.largest_allocation, gathers[0] * GATHER_TOPK * 4
                    )
                    # no row left out, none from a slot's padding, in row order
                    self.assertTrue(torch.equal(ran.out, expected), f"rank {rank}")


# 101 rows over 131 keys: 8 ranks do not divide the rows, so slots are padded;
# row r sees 31 + r keys, so the first rows' top-k is padded with -1.
RAGGED_CACHED, RAGGED_NEW = 30, 101
KEYS = RAGGED_CACHED + RAGGED_NEW
ROW_NUM_KEYS = torch.arange(RAGGED_CACHED + 1, KEYS + 1, dtype=torch.int32)
PRIME = 257  # above every key id, so no two keys of a row score the same


class _OnDevice0(torch.Tensor):
    # _get_topk_ragged asserts q_fp8 is on an indexed device; a CPU tensor has none
    @property
    def device(self):
        return torch.device("cpu", 0)


def _fake_fp8_mqa_logits(q, kv, scale, weights, ks, ke, *, clean_logits):
    assert len(q) == len(weights) == len(ks) == len(ke)
    # A score depends on its row and its key alone,
    # so scoring a slice of the rows gives that slice of the scores.
    return (q.view(-1, 1) * kv.view(torch.uint8).view(1, -1) % PRIME).float()


# Seven short uncached prompts, then an extend onto a long cached prefix: 72 rows
# over 222 keys. The prompts' rows score few keys, so 8 ranks split the rows
# [43, 20, 2, 1, 1, 2, 1, 2]; the keys of all requests but the first start above 0.
MIXED_REQUESTS = ((0, 9),) * 7 + ((150, 9),)


def _fake_topk_transform(
    logits,
    topk,
    ks,
    ke_offset=None,
    topk_indices_offset_override=None,
    *,
    row_num_keys,
    row_starts,
    **kwargs,
):
    # a chunk of rows comes with its rows' key counts and offsets; the whole batch
    # has them in its metadata
    lengths = row_num_keys if ke_offset is None else ke_offset
    offsets = topk_indices_offset_override
    if offsets is None:
        offsets = row_starts
    keys = torch.arange(logits.shape[1])
    seen = (keys >= ks[:, None]) & (keys < (ks + lengths)[:, None])
    scores, picked = logits.masked_fill(~seen, -torch.inf).topk(topk)
    # a pick is a key's place in its request, moved to where the request's keys start
    picked = picked - ks[:, None] + offsets[:, None]
    return torch.where(scores.isfinite(), picked, -1).int()


def _ragged_extend_inputs(requests):
    seq_lens = torch.tensor([cached + new for cached, new in requests])
    extend_lens = [new for _, new in requests]
    rows, keys = sum(extend_lens), int(seq_lens.sum())
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        seq_lens_cpu=seq_lens,
        extend_seq_lens_cpu=extend_lens,
    )
    # a request's keys follow the keys of the requests before it, and a row sees its
    # request's keys up to its own
    key_starts = (seq_lens.cumsum(0) - seq_lens).int()
    row_starts = key_starts.repeat_interleave(torch.tensor(extend_lens))
    row_num_keys = torch.cat(
        [torch.arange(cached + 1, cached + new + 1) for cached, new in requests]
    ).int()
    metadata = SimpleNamespace(
        attn_metadata=SimpleNamespace(topk_indices_offset=row_starts),
        get_logical_page_table=lambda: torch.zeros(len(requests), 1, dtype=torch.int32),
        get_indexer_kvcache_range=lambda: (row_starts, row_starts + row_num_keys),
        get_indexer_kvcache_start_cpu=lambda: None,
        get_indexer_seq_len=lambda: seq_lens,
        get_indexer_seq_len_cpu=lambda: seq_lens,
        get_seqlens_expanded=lambda: row_num_keys,
        get_token_to_batch_idx=lambda: None,
        topk_transform=functools.partial(
            _fake_topk_transform, row_num_keys=row_num_keys, row_starts=row_starts
        ),
    )
    # index-K as the pool hands it out: one byte per key, its id, and an fp32 scale
    index_k = torch.arange(keys, dtype=torch.uint8).view(keys, 1), torch.ones(keys, 1)
    pool = SimpleNamespace(
        index_page_size=64, get_index_k_scale_buffer=lambda *args: index_k
    )
    # row r's query is the integer r + 1, on one head of weight 1
    q = torch.arange(1, rows + 1).view(rows, 1, 1).as_subclass(_OnDevice0)
    inputs = dict(
        forward_batch=batch,
        layer_id=0,
        q_fp8=q,
        weights=torch.ones(rows, 1, 1),
        metadata=metadata,
    )
    return inputs, pool


@contextmanager
def _gfx942_with_aiter(kernel):
    stub = {"aiter.ops.triton.fp8_mqa_logits": SimpleNamespace(fp8_mqa_logits=kernel)}
    with (
        mock.patch.multiple(
            dsa_indexer,
            _is_cuda=False,
            _is_hip=True,
            _is_gfx95_supported=False,
            _use_aiter_gfx95=False,
            _use_aiter_gfx942=True,
            _use_aiter_preshuffle=True,  # index-K in aiter's 64-key pages
        ),
        # bound at import on gfx950 and on gfx942 with aiter only
        mock.patch.object(dsa_indexer, "dsa_indexer_hip", dsa_indexer_hip, create=True),
        mock.patch.dict(sys.modules, stub),
    ):
        yield


@contextmanager
def _gfx950_with_aiter(kernel):
    # gfx950 scores through dsa_indexer_hip
    def ragged_mqa_logits(
        indexer, q, weights, kv_fp8, ks, ke, metadata=None, ks_cpu=None
    ):
        return kernel(q, *kv_fp8, weights, ks, ke, clean_logits=False)

    with (
        _gfx942_with_aiter(kernel),
        mock.patch.multiple(
            dsa_indexer,
            _is_gfx95_supported=True,
            _use_aiter_gfx95=True,
            _use_aiter_gfx942=False,
        ),
        mock.patch.object(dsa_indexer_hip, "ragged_mqa_logits", ragged_mqa_logits),
    ):
        yield


class TestGetTopkRaggedTpSplitGfx942(CustomTestCase):
    def _unsplit_then_every_rank(
        self,
        requests,
        platform=_gfx942_with_aiter,
        max_bytes=None,
        pad=0,
        filter_topk=False,
    ):
        """The batch's top-k without the split, then with it as each rank gathers it,
        the rows of each rank's all-gathers and the rows of each scoring call."""
        world = TP
        inputs, pool = _ragged_extend_inputs(requests)
        rows = inputs["q_fp8"].shape[0]
        row_num_keys = inputs["metadata"].get_seqlens_expanded()
        kernel = mock.Mock(side_effect=_fake_fp8_mqa_logits)
        backend = SimpleNamespace(token_to_kv_pool=pool)
        bound = "TP_SPLIT_GATHER_MAX_BYTES"

        def fake_filter_topk(indexer, q, weights, kv_fp8, ks, ke, offsets, out) -> None:
            assert out.is_contiguous()
            logits = _fake_fp8_mqa_logits(
                q, *kv_fp8, weights, ks, ke, clean_logits=False
            )
            row_lo = int((q[:, 0, 0] - 1)[0].item())
            out.copy_(
                _fake_topk_transform(
                    logits,
                    indexer.index_topk,
                    ks,
                    ke_offset=row_num_keys[row_lo : row_lo + len(q)],
                    topk_indices_offset_override=offsets,
                    row_num_keys=row_num_keys,
                    row_starts=offsets,
                )
            )

        with (
            published_topology(tp_size=world),
            forward_context(ForwardContext(attn_backend=backend)),
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ),
            # the real one would initialize and cache the process-wide CP strategy
            mock.patch.object(dsa_indexer, "is_cp_active", return_value=False),
            # the gather's byte bound, as it is unless a test gives one
            (
                mock.patch.object(dsa_indexer_hip, bound, max_bytes)
                if max_bytes
                else nullcontext()
            ),
            (
                mock.patch.object(
                    dsa_indexer_hip, "filter_topk_usable", return_value=True
                )
                if filter_topk
                else nullcontext()
            ),
            (
                mock.patch.object(
                    dsa_indexer_hip, "filter_topk", side_effect=fake_filter_topk
                )
                if filter_topk
                else nullcontext()
            ),
        ):
            indexer = _indexer(None)  # built before the platform is faked
            with platform(kernel):
                indexer.tp_split_min_rows = None  # the split off
                unsplit_buf = (
                    torch.full((rows + pad, TOPK), -1, dtype=torch.int32)
                    if pad
                    else None
                )
                unsplit = indexer._get_topk_ragged(**inputs, topk_result=unsplit_buf)
                if filter_topk:
                    kernel.side_effect = AssertionError(
                        "filter_topk=True fell back to dense ragged_mqa_logits"
                    )
                indexer.tp_split_min_rows = 64  # on: the batches have more rows
                wire = _wire(world)
                # every rank sends its slots, then every rank gathers
                for _ in range(2):
                    kernel.reset_mock()
                    gathered, groups = [], []
                    for rank in range(world):
                        buf = (
                            torch.full((rows + pad, TOPK), -1, dtype=torch.int32)
                            if pad
                            else None
                        )
                        groups.append(_WireTpGroup(wire=wire, rank_in_group=rank))
                        with get_parallel().override(
                            tp_rank=rank, attn_tp_rank=rank, attn_tp_group=groups[-1]
                        ):
                            gathered.append(
                                indexer._get_topk_ragged(**inputs, topk_result=buf)
                            )
        return SimpleNamespace(
            unsplit=unsplit,
            gathered=gathered,
            all_gathers=[group.gathered for group in groups],
            scored=[len(call.args[0]) for call in kernel.call_args_list],
            row_starts=inputs["metadata"].attn_metadata.topk_indices_offset,
            row_num_keys=row_num_keys,
        )

    def test_every_rank_gathers_the_unsplit_topk(self):
        ran = self._unsplit_then_every_rank([(RAGGED_CACHED, RAGGED_NEW)])
        # the reference is a real top-k: a row picks min(keys it sees, TOPK), then -1
        picks = (ran.unsplit >= 0).sum(1)
        self.assertEqual(picks.tolist(), ROW_NUM_KEYS.clamp(max=TOPK).tolist())
        self.assertEqual(
            sum(ran.scored), RAGGED_NEW, f"every row is scored once, got {ran.scored}"
        )
        for rank, topk in enumerate(ran.gathered):
            self.assertTrue(torch.equal(topk, ran.unsplit), f"rank {rank}")

    def test_requests_with_their_own_key_starts_gather_the_unsplit_topk(self):
        """A batch whose first rank holds most rows, and whose later requests have keys
        that start above 0: every rank must gather the unsplit top-k, in one gather
        under the bound and in rounds above it."""
        cases = [
            # the bound as it is: every slot padded to the 43-row shard
            (_gfx942_with_aiter, None, [TP * 43]),
            (_gfx950_with_aiter, None, [TP * 43]),
            # 16 rows a slot: the 43-row shard takes 3 rounds, the 20-row one 2
            (_gfx942_with_aiter, TP * 16 * TOPK * 4, [TP * 16, TP * 16, TP * 11]),
            (_gfx950_with_aiter, TP * 16 * TOPK * 4, [TP * 16, TP * 16, TP * 11]),
        ]
        for platform, max_bytes, all_gathers in cases:
            with self.subTest(platform=platform.__name__, max_bytes=max_bytes):
                ran = self._unsplit_then_every_rank(
                    MIXED_REQUESTS, platform=platform, max_bytes=max_bytes
                )
                # the reference is a real top-k of each row's own request: min(keys
                # it sees, TOPK) picks, at or after the request's first key, then -1
                picked = ran.unsplit >= 0
                self.assertEqual(
                    picked.sum(1).tolist(), ran.row_num_keys.clamp(max=TOPK).tolist()
                )
                self.assertTrue((ran.unsplit >= ran.row_starts[:, None])[picked].all())
                # the last request's keys follow the prompts' 7 x 9
                self.assertEqual(ran.row_starts[-1].item(), 63)
                self.assertEqual(
                    sum(ran.scored), 72, f"every row is scored once: {ran.scored}"
                )
                for rank, topk in enumerate(ran.gathered):
                    self.assertTrue(torch.equal(topk, ran.unsplit), f"rank {rank}")
                self.assertEqual(ran.all_gathers, [all_gathers] * TP)

    def test_gfx950_filter_topk_gathers_in_rounds_without_touching_padded_tail(self):
        """gfx950 filter_topk under the byte bound writes each shard directly into
        topk_result[:q_offset], gathers in rounds, and preserves BCG padded tail rows."""
        rows = sum(new for _, new in MIXED_REQUESTS)
        ran = self._unsplit_then_every_rank(
            MIXED_REQUESTS,
            platform=_gfx950_with_aiter,
            max_bytes=TP * 16 * TOPK * 4,
            pad=8,
            filter_topk=True,
        )
        self.assertEqual(ran.scored, [])
        for rank, topk in enumerate(ran.gathered):
            self.assertTrue(
                torch.equal(topk[:rows], ran.unsplit[:rows]), f"rank {rank}"
            )
            self.assertTrue(bool((topk[rows:] == -1).all()), f"rank {rank} tail")
        self.assertEqual(ran.all_gathers, [[TP * 16, TP * 16, TP * 11]] * TP)

    def test_paged_tp_split_views_request_page_tables_without_per_row_expansion(self):
        """PAGED extend TP-split and sub-shard chunking (GLM ROCm default) must slice
        page_table_1 by overlapping requests, derive clipped cu_seqlens_q_topk from device
        cu_seqlens_q without compute_cu_seqlens or H2D uploads, and skip mapping when unfused."""
        inputs, pool = _ragged_extend_inputs(MIXED_REQUESTS)
        extend_lens = inputs["forward_batch"].extend_seq_lens_cpu
        seq_lens = inputs["forward_batch"].seq_lens_cpu
        num_reqs = len(MIXED_REQUESTS)
        max_k = int(seq_lens.max().item())
        total_k = int(seq_lens.sum().item())
        rows = sum(extend_lens)
        # Distinct non-trivial page_table_1 mapping per request
        page_table_1 = torch.arange(
            1000, 1000 + num_reqs * max_k, dtype=torch.int32
        ).view(num_reqs, max_k)
        cu_seqlens_q = torch.tensor(
            [0, *torch.tensor(extend_lens).cumsum(0).tolist()], dtype=torch.int32
        )
        token_to_batch_idx = torch.repeat_interleave(
            torch.arange(num_reqs, dtype=torch.int32), torch.tensor(extend_lens)
        )
        ks, ke = inputs["metadata"].get_indexer_kvcache_range()
        row_num_keys = inputs["metadata"].get_seqlens_expanded()
        attn_meta = SimpleNamespace(
            page_size=64,
            cu_seqlens_q=cu_seqlens_q,
            topk_indices_offset=None,
            dsa_seqlens_expanded=row_num_keys,
            indexer_k_start_end=(ks, ke),
            indexer_k_start_cpu=None,
            indexer_seq_lens=seq_lens,
            indexer_seq_lens_cpu=seq_lens,
            dsa_extend_seq_lens_list=extend_lens,
            token_to_batch_idx=token_to_batch_idx,
            real_page_table=torch.zeros((num_reqs, 4), dtype=torch.int32),
            indexer_logical_page_table=None,
            page_table_1=page_table_1,
            cache_seqlens_int32=seq_lens,
            shard_q_bounds=None,
        )
        paged_inputs = {
            **inputs,
            "metadata": DSAIndexerMetadata(
                attn_metadata=attn_meta,
                topk_transform_method=TopkTransformMethod.PAGED,
                topk_backend=DSATopKBackend.SGL_KERNEL,
            ),
        }

        seen_pt_rows = []
        boundary_crossing_chunks = []

        def fake_fast_topk_transform_fused(
            score, lengths, page_table_size_1, cu_seqlens_q, topk, row_starts
        ):
            seen_pt_rows.append(page_table_size_1.shape[0])
            if page_table_size_1.shape[0] >= 2:
                boundary_crossing_chunks.append(cu_seqlens_q.tolist())
            # Zero-copy slice of page_table_1 must share underlying storage!
            assert (
                page_table_size_1.untyped_storage().data_ptr()
                == page_table_1.untyped_storage().data_ptr()
            )
            assert cu_seqlens_q.dtype == torch.int32
            assert int(cu_seqlens_q[0].item()) == 0
            assert int(cu_seqlens_q[-1].item()) == score.shape[0]
            assert page_table_size_1.shape[0] == cu_seqlens_q.numel() - 1
            keys = torch.arange(score.shape[1])
            seen = (keys >= row_starts[:, None]) & (
                keys < (row_starts + lengths)[:, None]
            )
            vals, picked = score.masked_fill(~seen, -torch.inf).topk(topk)
            local_pos = torch.where(vals.isfinite(), picked - row_starts[:, None], 0)
            req_local = torch.searchsorted(
                cu_seqlens_q[1:], torch.arange(score.shape[0]), right=True
            )
            mapped = page_table_size_1[req_local[:, None], local_pos]
            return torch.where(vals.isfinite(), mapped, -1).int()

        def fake_fast_topk_v2(score, lengths, topk, row_starts=None):
            keys = torch.arange(score.shape[1])
            starts = torch.zeros_like(lengths) if row_starts is None else row_starts
            seen = (keys >= starts[:, None]) & (keys < (starts + lengths)[:, None])
            vals, picked = score.masked_fill(~seen, -torch.inf).topk(topk)
            return torch.where(vals.isfinite(), picked - starts[:, None], -1).int()

        sgl_stub = SimpleNamespace(
            fast_topk_transform_fused=fake_fast_topk_transform_fused,
            fast_topk_transform_ragged_fused=None,
            fast_topk_v2=fake_fast_topk_v2,
        )
        backend = SimpleNamespace(token_to_kv_pool=pool)
        with (
            published_topology(tp_size=TP),
            forward_context(ForwardContext(attn_backend=backend)),
            envs.SGLANG_OPT_USE_TOPK_V2.override(False),
            mock.patch.dict(sys.modules, {"sgl_kernel": sgl_stub}),
            mock.patch(
                "sglang.srt.layers.attention.dsa.dsa_indexer_metadata.compute_cu_seqlens",
                side_effect=AssertionError(
                    "PAGED shard must derive clipped lengths from device cu_seqlens_q"
                ),
            ),
            mock.patch.object(
                dsa_indexer,
                "async_h2d",
                side_effect=AssertionError(
                    "DSAIndexerMetadata path must not upload host q_lens"
                ),
            ),
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ),
            mock.patch.object(dsa_indexer, "is_cp_active", return_value=False),
            _gfx950_with_aiter(_fake_fp8_mqa_logits),
        ):
            indexer = _indexer(None)
            unsplit = indexer._get_topk_ragged(**paged_inputs)
            # 1. TP8 KV-balanced split (Rank 0=[0,43) and Rank 1=[43,63) cross request boundaries)
            # 2. Plus forced 11-row logits budget chunking so sub-chunks cut mid-request ([0,11), [11,22)...)
            for chunk_rows in (None, 11):
                indexer.tp_split_min_rows = 64
                wire = _wire(TP)
                seen_pt_rows.clear()
                boundary_crossing_chunks.clear()
                budget_ctx = (
                    ExitStack()
                    if chunk_rows is None
                    else mock.patch.multiple(
                        dsa_indexer,
                        mqa_logits_should_chunk=lambda **kw: (
                            kw["num_rows"] > chunk_rows,
                            chunk_rows * total_k * 4,
                        ),
                    )
                )
                with budget_ctx:
                    for _ in range(2):
                        gathered = []
                        for rank in range(TP):
                            group = _WireTpGroup(wire=wire, rank_in_group=rank)
                            with get_parallel().override(
                                tp_rank=rank, attn_tp_rank=rank, attn_tp_group=group
                            ):
                                gathered.append(
                                    indexer._get_topk_ragged(**paged_inputs)
                                )
                self.assertTrue(all(n <= num_reqs for n in seen_pt_rows), seen_pt_rows)
                self.assertLess(max(seen_pt_rows), rows)
                self.assertGreater(len(boundary_crossing_chunks), 0)
                for rank, topk in enumerate(gathered):
                    self.assertTrue(torch.equal(topk, unsplit), f"rank {rank}")

            # 3. Unfused top-k (SGLANG_DSA_FUSE_TOPK=0) must skip PAGED mapping construction completely
            with (
                envs.SGLANG_DSA_FUSE_TOPK.override(False),
                mock.patch.object(
                    dsa_indexer,
                    "_paged_chunk_requests",
                    side_effect=AssertionError(
                        "unfused top-k must skip _paged_chunk_requests"
                    ),
                ),
            ):
                indexer.tp_split_min_rows = None
                unsplit_unfused = indexer._get_topk_ragged(**paged_inputs)
                indexer.tp_split_min_rows = 64
                wire = _wire(TP)
                for _ in range(2):
                    gathered_unfused = []
                    for rank in range(TP):
                        group = _WireTpGroup(wire=wire, rank_in_group=rank)
                        with get_parallel().override(
                            tp_rank=rank, attn_tp_rank=rank, attn_tp_group=group
                        ):
                            gathered_unfused.append(
                                indexer._get_topk_ragged(**paged_inputs)
                            )
                for rank, topk in enumerate(gathered_unfused):
                    self.assertTrue(
                        torch.equal(topk, unsplit_unfused), f"unfused rank {rank}"
                    )

        # 4. Fallback without device cu_seqlens_q (including zero-length interior requests) uses async_h2d
        cu_q_fb, cu_q_topk_fb, batch_slice = dsa_indexer._paged_chunk_requests(
            [0, 0, 100, 100, 300, 300],
            50,
            250,
            torch.device("cpu"),
            cu_seqlens_q=None,
            allow_slice=True,
        )
        self.assertIsNone(cu_q_topk_fb)
        self.assertEqual(batch_slice, slice(1, 4))
        self.assertEqual(cu_q_fb.tolist(), [50, 0, 150])


# the real Indexer's rotary embedding takes get_rope_cpu here, which needs rope_scaling
class _StubIndexer(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.tp_split_min_rows = None
        self.tp_split_min_scores = 0
        self.tp_split_min_saved_scores_per_shard_row = 0


# IndexerKPool has no row split, so no tp_split_min_rows either
class _StubIndexerKPool(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()


class TestGlmDsaDefaultsTheSplitOnRocm(CustomTestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(published_topology(device="cpu"))

    def _indexer_of(self, arch, *, gfx95=False, gfx942=False, is_nextn=False, kpool=1):
        config = SimpleNamespace(
            architectures=[arch],
            rms_norm_eps=1e-6,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
            v_head_dim=8,
            q_lora_rank=8,
            kv_lora_rank=8,
            index_topk=TOPK,
            index_n_heads=4,
            index_head_dim=128,
            index_kpool=kpool,
        )
        with (
            mock.patch.multiple(
                deepseek_v2,
                _is_cuda=False,
                _use_aiter_gfx95=gfx95,
                _use_aiter_gfx942=gfx942,
            ),
            mock.patch.object(deepseek_v2, "dsa_indexer_cls", lambda: _StubIndexer),
            mock.patch.object(deepseek_v2, "IndexerKPool", _StubIndexerKPool),
            mock.patch.object(deepseek_v2, "get_rope_wrapper", lambda *a, **k: None),
        ):
            attn = deepseek_v2.DeepseekV2AttentionMLA(
                config=config,
                hidden_size=8,
                num_heads=8,
                qk_nope_head_dim=4,
                qk_rope_head_dim=4,
                v_head_dim=8,
                q_lora_rank=8,
                kv_lora_rank=8,
                layer_id=0,
                is_nextn=is_nextn,
            )
        return attn.indexer

    def test_glm_dsa_enables_tp_split_with_aiter_on_gfx950_and_gfx942(self):
        """GLM target and NextN draft MLA enable TP-split on gfx950 (with score and
        per-shard-row amortization floors) and gfx942 when AITER is active."""
        for arch, is_nextn in (
            ("GlmMoeDsaForCausalLM", False),
            ("GlmMoeDsaForCausalLMNextN", True),
        ):
            idx95 = self._indexer_of(arch, gfx95=True, is_nextn=is_nextn)
            self.assertIsNotNone(idx95.tp_split_min_rows)
            self.assertGreater(idx95.tp_split_min_scores, 0)
            self.assertGreater(idx95.tp_split_min_saved_scores_per_shard_row, 0)

            idx942 = self._indexer_of(arch, gfx942=True, is_nextn=is_nextn)
            self.assertIsNotNone(idx942.tp_split_min_rows)

    def test_other_models_other_platforms_and_kpool_keep_tp_split_off(self):
        for flags in (dict(gfx95=True), dict(gfx942=True)):
            self.assertIsNone(
                self._indexer_of("DeepseekV32ForCausalLM", **flags).tp_split_min_rows
            )
            pooled = self._indexer_of("GlmMoeDsaForCausalLM", kpool=4, **flags)
            self.assertIsInstance(pooled, _StubIndexerKPool)
            self.assertNotIn("tp_split_min_rows", vars(pooled))
        self.assertIsNone(self._indexer_of("GlmMoeDsaForCausalLM").tp_split_min_rows)


if __name__ == "__main__":
    unittest.main()
