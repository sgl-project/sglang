import sys
import unittest
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa import dsa_indexer, dsa_indexer_hip
from sglang.srt.layers.attention.dsa.dsa_indexer import _IndexerTpSplit
from sglang.srt.layers.attention.dsa.dsa_indexer_hip import (
    tp_split_gather_topk,
    tp_split_topk_rows,
)
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    enable_breakable_cuda_graph,
)
from sglang.srt.models import deepseek_v2
from sglang.srt.runtime_context import get_parallel, override_platform
from sglang.srt.utils.aiter import use_aiter_gfx942
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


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


class _WireTpGroup:
    def __init__(self, wire, rank_in_group, pynccl_comm=None):
        self.wire = wire
        self.rank_in_group = rank_in_group
        self.world_size = len(wire)
        self.pynccl_comm = pynccl_comm

    def all_gather_into_tensor(self, output, input):
        self.wire[self.rank_in_group] = input.clone()
        # The ranks run one after another: the gather is complete on the second pass,
        # once every rank's slot is on the wire.
        if all(slot is not None for slot in self.wire):
            output.copy_(torch.cat(self.wire))

    def all_gatherv(self, *args, **kwargs):
        raise AssertionError("gfx942 with aiter gathers with all_gather_into_tensor")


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

    def _split(self, min_rows=64, new=NEW, **flags):
        batch = SimpleNamespace(
            seq_lens_cpu=torch.tensor([CACHED + new]), extend_seq_lens_cpu=[new]
        )
        group = _WireTpGroup(
            wire=[None] * self.world_size, rank_in_group=0, pynccl_comm=self.pynccl_comm
        )
        # gfx942 with aiter unless a test says otherwise
        platform = dict(
            _is_cuda=False,
            _is_gfx95_supported=False,
            _use_aiter_gfx95=False,
            _use_aiter_gfx942=True,
        )
        with published_topology(tp_size=self.world_size):
            indexer = _indexer(min_rows)  # built before the platform is faked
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
                return indexer._indexer_tp_split(forward_batch=batch, q_offset=new)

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


def _fake_topk_transform(logits, topk, ke_offset=None, **kwargs):
    # a chunk of rows comes with its rows' key counts in ke_offset
    lengths = ROW_NUM_KEYS if ke_offset is None else ke_offset
    seen = torch.arange(logits.shape[1]) < lengths[:, None]
    scores, picked = logits.masked_fill(~seen, -torch.inf).topk(topk)
    return torch.where(scores.isfinite(), picked, -1).int()


def _ragged_extend_inputs():
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        seq_lens_cpu=torch.tensor([KEYS]),
        extend_seq_lens_cpu=[RAGGED_NEW],
    )
    # one request: its keys start at 0
    row_starts = torch.zeros(RAGGED_NEW, dtype=torch.int32)
    metadata = SimpleNamespace(
        attn_metadata=SimpleNamespace(topk_indices_offset=row_starts),
        get_logical_page_table=lambda: torch.zeros(1, 1, dtype=torch.int32),
        get_indexer_kvcache_range=lambda: (row_starts, ROW_NUM_KEYS),
        get_indexer_kvcache_start_cpu=lambda: None,
        get_indexer_seq_len=lambda: torch.tensor([KEYS]),
        get_indexer_seq_len_cpu=lambda: torch.tensor([KEYS]),
        get_seqlens_expanded=lambda: ROW_NUM_KEYS,
        get_token_to_batch_idx=lambda: None,
        topk_transform=_fake_topk_transform,
    )
    # index-K as the pool hands it out: one byte per key, its id, and an fp32 scale
    index_k = torch.arange(KEYS, dtype=torch.uint8).view(KEYS, 1), torch.ones(KEYS, 1)
    pool = SimpleNamespace(
        index_page_size=64, get_index_k_scale_buffer=lambda *args: index_k
    )
    # row r's query is the integer r + 1, on one head of weight 1
    q = torch.arange(1, RAGGED_NEW + 1).view(RAGGED_NEW, 1, 1).as_subclass(_OnDevice0)
    inputs = dict(
        forward_batch=batch,
        layer_id=0,
        q_fp8=q,
        weights=torch.ones(RAGGED_NEW, 1, 1),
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


class TestGetTopkRaggedTpSplitGfx942(CustomTestCase):
    def test_every_rank_gathers_the_unsplit_topk(self):
        world = TP
        inputs, pool = _ragged_extend_inputs()
        kernel = mock.Mock(side_effect=_fake_fp8_mqa_logits)
        backend = SimpleNamespace(token_to_kv_pool=pool)
        with (
            published_topology(tp_size=world),
            forward_context(ForwardContext(attn_backend=backend)),
            mock.patch.object(
                torch.cuda, "is_current_stream_capturing", return_value=False
            ),
            # the real one would initialize and cache the process-wide CP strategy
            mock.patch.object(dsa_indexer, "is_cp_active", return_value=False),
        ):
            indexer = _indexer(None)  # built before the platform is faked
            with _gfx942_with_aiter(kernel):
                indexer.tp_split_min_rows = None  # the split off
                unsplit = indexer._get_topk_ragged(**inputs)
                indexer.tp_split_min_rows = 64  # on: the extend has 101 rows
                wire = [None] * world  # the slot each rank puts into the all-gather
                for _ in range(2):  # every rank sends its slot, then every rank gathers
                    kernel.reset_mock()
                    gathered = []
                    for rank in range(world):
                        with get_parallel().override(
                            tp_rank=rank,
                            attn_tp_rank=rank,
                            attn_tp_group=_WireTpGroup(wire=wire, rank_in_group=rank),
                        ):
                            gathered.append(indexer._get_topk_ragged(**inputs))

        # the reference is a real top-k: a row picks min(keys it sees, TOPK), then -1
        picks = (unsplit >= 0).sum(1)
        self.assertEqual(picks.tolist(), ROW_NUM_KEYS.clamp(max=TOPK).tolist())
        scored = [len(call.args[0]) for call in kernel.call_args_list]
        self.assertEqual(
            sum(scored), RAGGED_NEW, f"every row is scored once, got {scored}"
        )
        for rank, topk in enumerate(gathered):
            self.assertTrue(torch.equal(topk, unsplit), f"rank {rank}")


# the real Indexer's rotary embedding takes get_rope_cpu here, which needs rope_scaling
class _StubIndexer(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.tp_split_min_rows = None


# IndexerKPool has no row split, so no tp_split_min_rows either
class _StubIndexerKPool(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()


class TestGlmDsaDefaultsTheSplitOnGfx942(CustomTestCase):
    def setUp(self):
        self.enterContext(published_topology(device="cpu"))

    def _indexer_of(self, arch, gfx942=True, is_nextn=False, kpool=1):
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
            mock.patch.object(deepseek_v2, "_use_aiter_gfx942", gfx942),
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

    def _min_rows(self, arch, **kwargs):
        return self._indexer_of(arch, **kwargs).tp_split_min_rows

    def test_glm_dsa_on_gfx942_splits_from_64_rows(self):
        self.assertEqual(self._min_rows("GlmMoeDsaForCausalLM"), 64)
        # the NextN draft head builds its own indexer through the same layer class
        self.assertEqual(self._min_rows("GlmMoeDsaForCausalLMNextN", is_nextn=True), 64)

    def test_other_models_other_platforms_and_kpool_set_nothing(self):
        self.assertIsNone(self._min_rows("DeepseekV32ForCausalLM"))
        self.assertIsNone(self._min_rows("GlmMoeDsaForCausalLM", gfx942=False))
        pooled = self._indexer_of("GlmMoeDsaForCausalLM", kpool=4)
        self.assertIsInstance(pooled, _StubIndexerKPool)
        self.assertNotIn("tp_split_min_rows", vars(pooled))


if __name__ == "__main__":
    unittest.main()
