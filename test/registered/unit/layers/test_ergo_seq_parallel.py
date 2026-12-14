# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Ergo sequence-parallel extend (layers/communication/ergo_seq_parallel.py): the
row layout of a pass and its NCCL-path collectives, with every rank of the
attention TP group simulated by a thread."""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.communication import ergo_seq_parallel as sp
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _World:
    """Collectives over threads: every rank posts its input, then reads all."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self.inputs = [None] * world_size
        self.barrier = threading.Barrier(world_size)

    def exchange(self, rank: int, tensor: torch.Tensor) -> list:
        self.inputs[rank] = tensor.clone()
        self.barrier.wait()
        everyone = list(self.inputs)
        self.barrier.wait()
        return everyone


class _Group:
    """The GroupCoordinator surface `SeqShard` and `layernorm_sp` use."""

    def __init__(self, world: _World, rank: int) -> None:
        self.world, self.world_size, self.rank_in_group = world, world.world_size, rank

    def all_gather_into_tensor(self, output, input_):
        output.copy_(torch.cat(self.world.exchange(self.rank_in_group, input_)))

    def reduce_scatter_tensor(self, output, input_):
        total = torch.stack(self.world.exchange(self.rank_in_group, input_)).sum(0)
        output.copy_(total.chunk(self.world_size)[self.rank_in_group])


def _run_ranks(world_size: int, fn) -> list:
    """fn(group) on every rank in its own thread; the results by rank."""
    world, results, errors = _World(world_size), [None] * world_size, []

    def body(rank):
        try:
            results[rank] = fn(_Group(world, rank))
        except BaseException as e:  # noqa: BLE001
            errors.append(e)
            world.barrier.abort()

    threads = [threading.Thread(target=body, args=(r,)) for r in range(world_size)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return results


class _RowParallel:
    """A row-parallel linear: this rank's input columns of `weight` [out, in]."""

    def __init__(self, weight: torch.Tensor, rank: int, world_size: int) -> None:
        self.weight = weight.chunk(world_size, dim=1)[rank]
        self.output_size = weight.shape[0]

    def __call__(self, x, skip_all_reduce=False, output_tensor=None):
        assert skip_all_reduce
        out = x @ self.weight.t()
        if output_tensor is not None:
            output_tensor.copy_(out)
            out = output_tensor
        return out, None


class TestSeqShardLayout(CustomTestCase):
    def _shard(self, num_tokens, world_size, rank):
        group = SimpleNamespace(world_size=world_size, rank_in_group=rank)
        return sp.SeqShard(num_tokens, group, hidden_size=8)

    def test_rows_cover_the_pass_in_order(self):
        for num_tokens, world_size in ((16, 4), (13, 4), (513, 8), (5, 8)):
            shards = [self._shard(num_tokens, world_size, r) for r in range(world_size)]
            rows = -(-num_tokens // world_size)
            self.assertTrue(all(s.rows == rows for s in shards))
            self.assertTrue(all(s.padded_tokens == rows * world_size for s in shards))
            self.assertEqual(sum(s.num_real_rows for s in shards), num_tokens)
            covered = [
                t
                for s in shards
                for t in range(s.first_row, s.first_row + s.num_real_rows)
            ]
            self.assertEqual(covered, list(range(num_tokens)))

    def test_shard_pads_with_zero_rows(self):
        full = torch.arange(13 * 3, dtype=torch.float32).view(13, 3) + 1
        last = self._shard(13, 4, 3)
        self.assertEqual((last.rows, last.first_row, last.num_real_rows), (4, 12, 1))
        rows = last.shard(full)
        self.assertEqual(rows.shape, (4, 3))
        torch.testing.assert_close(rows[0], full[12])
        self.assertTrue(torch.all(rows[1:] == 0))
        padded = last.pad(full)
        self.assertEqual(padded.shape, (16, 3))
        torch.testing.assert_close(padded[:13], full)
        self.assertTrue(torch.all(padded[13:] == 0))
        self.assertIs(last.pad(padded), padded)

    def test_reduce_scatter_rejects_other_row_counts(self):
        with self.assertRaises(ValueError):
            self._shard(13, 4, 0).reduce_scatter(torch.zeros(12, 8))


class TestSeqShardCollectives(CustomTestCase):
    def test_gather_row_parallel_and_outputs(self):
        torch.manual_seed(0)
        num_tokens, world_size, hidden, k = 13, 4, 8, 12
        full = torch.randn(num_tokens, hidden)
        attn = torch.randn(num_tokens, k)
        weight = torch.randn(hidden, k)
        aux = [torch.randn(num_tokens, hidden), torch.randn(num_tokens, hidden)]

        def rank_fn(group):
            shard = sp.SeqShard(num_tokens, group, hidden_size=hidden)
            rank = group.rank_in_group
            gathered = shard.gather(shard.shard(full))
            linear = _RowParallel(weight, rank, world_size)
            local_attn = attn.chunk(world_size, dim=1)[rank]
            out_rows = shard.row_parallel(linear, local_attn)
            hidden_out, packed = shard.gather_outputs(
                shard.shard(full), [shard.shard(a) for a in aux]
            )
            return shard, gathered, out_rows, hidden_out, packed

        expected_out = attn @ weight.t()
        for shard, gathered, out_rows, hidden_out, packed in _run_ranks(
            world_size, rank_fn
        ):
            torch.testing.assert_close(gathered, shard.pad(full))
            torch.testing.assert_close(
                out_rows, shard.shard(expected_out), rtol=1e-5, atol=1e-5
            )
            torch.testing.assert_close(hidden_out, full)
            torch.testing.assert_close(packed, torch.cat(aux, dim=-1))

    def test_gather_outputs_without_aux(self):
        full = torch.randn(7, 4)

        def rank_fn(group):
            shard = sp.SeqShard(7, group, hidden_size=4)
            return shard.gather_outputs(shard.shard(full), [])

        for hidden_out, packed in _run_ranks(2, rank_fn):
            torch.testing.assert_close(hidden_out, full)
            self.assertIsNone(packed)


def _draft_projector(fc: torch.Tensor):
    """A DSpark context projection: fc [hidden, K * hidden] + a row RMSNorm."""

    def project(packed: torch.Tensor) -> torch.Tensor:
        y = packed @ fc.t()
        return y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-6)

    return project


class TestDraftFcRows(CustomTestCase):
    """SGLANG_OPT_ERGO_PREFILL_DRAFT_FC_ROWS: the DSpark draft's context fc on
    each rank's rows, then one hidden-wide gather."""

    def test_gather_projected_outputs_matches_projecting_every_token(self):
        torch.manual_seed(0)
        num_tokens, world_size, hidden = 13, 4, 8
        full = torch.randn(num_tokens, hidden)
        aux = [torch.randn(num_tokens, hidden) for _ in range(3)]
        project = _draft_projector(torch.randn(hidden, 3 * hidden))
        seen_rows = []

        def projector(packed):
            seen_rows.append(packed.shape)
            return project(packed)

        def rank_fn(group):
            shard = sp.SeqShard(num_tokens, group, hidden_size=hidden)
            return shard.gather_projected_outputs(
                shard.shard(full), [shard.shard(a) for a in aux], projector
            )

        expected = project(torch.cat(aux, dim=-1))
        for hidden_out, projected in _run_ranks(world_size, rank_fn):
            torch.testing.assert_close(hidden_out, full)
            self.assertEqual(projected.shape, (num_tokens, hidden))
            torch.testing.assert_close(projected, expected, rtol=1e-5, atol=1e-5)
        # Each rank projects its own (padded) rows only.
        self.assertEqual(seen_rows, [torch.Size((4, 3 * hidden))] * world_size)

    def test_projects_only_full_capture_extends(self):
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
        from sglang.srt.models import ergo

        full, last = CaptureHiddenMode.FULL, CaptureHiddenMode.LAST
        fn = ergo._projects_draft_hidden
        self.assertTrue(fn(len, ForwardMode.EXTEND, full))
        self.assertFalse(fn(None, ForwardMode.EXTEND, full))
        self.assertFalse(fn(len, ForwardMode.EXTEND, last))
        self.assertFalse(fn(len, ForwardMode.EXTEND, None))
        for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY, ForwardMode.MIXED):
            self.assertFalse(fn(len, mode, full), mode)

    def test_set_projector_follows_the_knob(self):
        from sglang.srt.models import ergo

        def install(value, num_features=3, dp=False):
            target = SimpleNamespace(
                model=SimpleNamespace(aux_capture_layer_ids=(1, 5, 9))
            )
            target.model.draft_projector = None
            with (
                envs.SGLANG_OPT_ERGO_PREFILL_DRAFT_FC_ROWS.override(value),
                patch.object(ergo, "is_dp_attention_enabled", return_value=dp),
                patch.object(
                    ergo, "get_parallel", return_value=SimpleNamespace(tp_rank=0)
                ),
            ):
                ok = ergo.ErgoForCausalLM.set_dspark_target_hidden_projector(
                    target, len, num_context_features=num_features
                )
            return ok, target.model.draft_projector

        self.assertEqual(install(0), (False, None))
        self.assertEqual(install(1), (True, len))
        self.assertEqual(install(1, num_features=2), (False, None))
        self.assertEqual(install(1, dp=True), (False, None))
        with self.assertRaises(ValueError):
            install(2)

    def _forward(self, projector, mode, shard=None, num_tokens=6, hidden=4):
        """ErgoModel.forward's output tail over stand-in layers that each add
        their index to the residual stream; layers 0 and 2 are captured."""
        from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode
        from sglang.srt.models import ergo

        def identity(x):
            return x

        class _Layer:
            def __init__(self, index):
                self.index, self.attention_norm = index, identity

            def __call__(self, res, hidden_states, next_norm, pos, fb, sp_, **ar):
                res = res + self.index
                return res, res.to(torch.bfloat16)

        rows = shard.rows if shard is not None else num_tokens
        model = SimpleNamespace(
            layers=[_Layer(i) for i in range(3)],
            norm=identity,
            compute_dtype=torch.bfloat16,
            aux_capture_layer_ids=(0, 2),
            draft_projector=projector,
            _seq_shard=lambda fb, n: shard,
            _embed=lambda ids, embeds, fb, sp_: torch.zeros(rows, hidden),
            # SGLANG_OPT_ERGO_AR_NORM_FUSION / _SHARED_AR_SPLIT_PHASE: off here.
            _ar_norm_comm=lambda fb, n: None,
            _shared_split_comm=lambda fb, n: None,
        )
        batch = SimpleNamespace(
            forward_mode=mode, capture_hidden_mode=CaptureHiddenMode.FULL
        )
        ids = torch.zeros(num_tokens, dtype=torch.int64)
        return ergo.ErgoModel.forward(model, ids, None, batch)

    def test_replicated_extend_returns_projected_rows(self):
        def project(packed):
            return packed[:, :4] * 10

        hidden, aux = self._forward(project, ForwardMode.EXTEND)
        self.assertEqual(aux.shape, (6, 4))
        self.assertTrue(torch.all(aux == 0))  # layer 0 adds 0
        hidden, aux = self._forward(None, ForwardMode.EXTEND)
        self.assertEqual([a.shape for a in aux], [(6, 4), (6, 4)])
        hidden, aux = self._forward(project, ForwardMode.DECODE)
        self.assertIsInstance(aux, list)

    def test_seq_parallel_extend_projects_rows_before_the_gather(self):
        num_tokens, world_size, hidden = 7, 2, 4
        fc = torch.zeros(hidden, 2 * hidden)
        fc[:, hidden:] = torch.eye(hidden)  # picks the second capture (layer 2)

        def rank_fn(group):
            shard = sp.SeqShard(num_tokens, group, hidden_size=hidden)
            calls = []

            def projector(packed):
                calls.append(packed.shape[0])
                return (packed.float() @ fc.t()).to(packed.dtype)

            out = self._forward(
                projector,
                ForwardMode.EXTEND,
                shard=shard,
                num_tokens=num_tokens,
                hidden=hidden,
            )
            return out, calls

        for (hidden_out, projected), calls in _run_ranks(world_size, rank_fn):
            self.assertEqual(calls, [4])
            self.assertEqual(hidden_out.shape, (num_tokens, hidden))
            self.assertEqual(projected.shape, (num_tokens, hidden))
            # Layers 0..2 add 0 + 1 + 2 to a zero residual stream.
            self.assertTrue(torch.all(projected == 3))


class _ThreadPlane(sp.MultimemPlane):
    """A MultimemPlane over CPU buffers whose two kernels are emulated across
    the thread ranks (the data path into and out of the buffers is the real
    one)."""

    def __init__(self, group, rows: int, hidden: int) -> None:
        super().__init__(
            world_size=group.world_size,
            partial=torch.full((rows, hidden), float("nan"), dtype=torch.bfloat16),
            partial_mc=0,
            gathered=torch.zeros((rows, hidden), dtype=torch.bfloat16),
            gathered_mc=0,
            owner=None,
        )
        self.group = group
        self.calls = []

    def reduce_scatter(self, partial):
        assert partial.data_ptr() == self.partial.data_ptr()
        self.calls.append("rs")
        everyone = self.group.world.exchange(self.group.rank_in_group, partial)
        total = torch.stack([p.float() for p in everyone]).sum(0)
        return total.chunk(self.world_size)[self.group.rank_in_group].bfloat16()

    def all_gather(self, local_rows):
        self.calls.append("ag")
        out = self.gathered[: local_rows.shape[0] * self.world_size]
        out.copy_(
            torch.cat(self.group.world.exchange(self.group.rank_in_group, local_rows))
        )
        return out


class TestMultimemPath(CustomTestCase):
    def test_plane_is_used_only_when_the_pass_fits(self):
        group = SimpleNamespace(world_size=4, rank_in_group=0)
        plane = sp.MultimemPlane(
            world_size=4,
            partial=torch.empty(16, 8),
            partial_mc=0,
            gathered=torch.empty(16, 8),
            gathered_mc=0,
            owner=None,
        )
        self.assertIs(
            sp.SeqShard(16, group, hidden_size=8, multimem=plane).multimem, plane
        )
        self.assertIsNone(
            sp.SeqShard(17, group, hidden_size=8, multimem=plane).multimem
        )
        self.assertIsNone(
            sp.SeqShard(16, group, hidden_size=4, multimem=plane).multimem
        )

    def test_reduce_scatter_computed_writes_the_symmetric_buffer(self):
        torch.manual_seed(0)
        num_tokens, world_size, hidden = 13, 4, 8
        partials = [
            torch.randn(num_tokens, hidden).bfloat16() for _ in range(world_size)
        ]
        expected = torch.stack([p.float() for p in partials]).sum(0)

        def rank_fn(group):
            plane = _ThreadPlane(group, 16, hidden)
            shard = sp.SeqShard(num_tokens, group, hidden_size=hidden, multimem=plane)
            rank = group.rank_in_group
            seen = []

            def into_buffer(out):
                seen.append(
                    out is not None and out.data_ptr() == plane.partial.data_ptr()
                )
                out.copy_(partials[rank])
                return out

            in_place = shard.reduce_scatter_computed(into_buffer, torch.bfloat16)
            copied = shard.reduce_scatter_computed(
                lambda out: partials[rank].clone(), torch.bfloat16
            )
            gathered = shard.gather(shard.shard(partials[0]))
            return shard, seen, in_place, copied, gathered, plane.calls

        for shard, seen, in_place, copied, gathered, calls in _run_ranks(
            world_size, rank_fn
        ):
            self.assertEqual(seen, [True])
            want = shard.shard(expected)
            torch.testing.assert_close(in_place.float(), want, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(copied.float(), want, rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(gathered, shard.pad(partials[0]))
            self.assertEqual(calls, ["rs", "rs", "ag"])

    def test_reduce_scatter_computed_falls_back_to_nccl(self):
        partials = [torch.full((5, 2), float(r + 1)) for r in range(2)]

        def rank_fn(group):
            shard = sp.SeqShard(5, group, hidden_size=2)
            got = []

            def compute(out):
                got.append(out)
                return partials[group.rank_in_group]

            return shard, got, shard.reduce_scatter_computed(compute, torch.float32)

        for shard, got, rows in _run_ranks(2, rank_fn):
            self.assertEqual(got, [None])
            torch.testing.assert_close(rows, shard.shard(torch.full((5, 2), 3.0)))


def _cpu_peer_store(
    src,
    src_p_stride,
    src_row_stride,
    peers,
    rank,
    dst_offset,
    dst_row_stride,
    rows,
    cols,
    world,
):
    """ergo_head_parallel_kernel.peer_store_2d's copy, with `peers` the ranks'
    buffers themselves (threads share memory)."""
    flat = src.reshape(-1)
    for p in range(world):
        dst = peers[p].view(-1)
        for r in range(rows):
            s0, d0 = (
                p * src_p_stride + r * src_row_stride,
                dst_offset + r * dst_row_stride,
            )
            dst[d0 : d0 + cols] = flat[s0 : s0 + cols]


class _ThreadPeers:
    """Every rank's HeadParallelPeer buffers over threads."""

    def __init__(self, world: _World, max_tokens: int, n: int, k: int) -> None:
        w = world.world_size
        max_rows = -(-max_tokens // w)
        self.qkv = [torch.full((max_rows * w, n), float("nan")) for _ in range(w)]
        self.out = [torch.full((max_rows, w * k), float("nan")) for _ in range(w)]
        self.handle = SimpleNamespace(barrier=lambda channel=0: world.barrier.wait())

    def peer(self, rank: int):
        return SimpleNamespace(
            world=len(self.qkv),
            rank=rank,
            qkv=self.qkv[rank],
            out=self.out[rank],
            qkv_handle=self.handle,
            out_handle=self.handle,
            qkv_peers=self.qkv,
            out_peers=self.out,
        )


class TestHeadParallel(CustomTestCase):
    def test_mode_is_peer_or_off(self):
        for value, mode in (("", ""), ("peer", "peer"), (" PEER ", "peer")):
            with envs.SGLANG_OPT_ERGO_SP_HEAD_PARALLEL_ATTN.override(value):
                self.assertEqual(sp.head_parallel_mode(), mode)
        with envs.SGLANG_OPT_ERGO_SP_HEAD_PARALLEL_ATTN.override("nccl"):
            with self.assertRaises(ValueError):
                sp.head_parallel_mode()

    def test_matches_gather_project_and_row_parallel(self):
        torch.manual_seed(0)
        num_tokens, world_size, hidden, n, k = 13, 4, 8, 6, 5
        full = torch.randn(num_tokens, hidden)
        wqkv_full = torch.randn(world_size * n, hidden)  # rank-major blocks
        wo_full = torch.randn(hidden, world_size * k)  # rank p's columns at p*k
        attn = [torch.randn(num_tokens, k) for _ in range(world_size)]
        world = _World(world_size)
        peers = _ThreadPeers(world, 16, n, k)

        def rank_fn(group):
            rank = group.rank_in_group
            shard = sp.SeqShard(
                num_tokens, group, hidden_size=hidden, head_parallel=peers.peer(rank)
            )
            qkv = sp.head_parallel_qkv(
                shard.shard(full), wqkv_full, shard.head_parallel
            )[:num_tokens].clone()
            out = sp.head_parallel_out(
                attn[rank], shard.padded_tokens, wo_full, shard.head_parallel
            )
            return shard, qkv, out

        results = [None] * world_size

        def body(rank):
            results[rank] = rank_fn(_Group(world, rank))

        with patch.object(sp, "_peer_store", _cpu_peer_store):
            threads = [
                threading.Thread(target=body, args=(r,)) for r in range(world_size)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
        expected_out = sum(
            attn[p] @ wo_full[:, p * k : (p + 1) * k].t() for p in range(world_size)
        )
        for rank, (shard, qkv, out) in enumerate(results):
            torch.testing.assert_close(
                qkv, full @ wqkv_full[rank * n : (rank + 1) * n].t()
            )
            torch.testing.assert_close(
                out, shard.shard(expected_out), rtol=1e-5, atol=1e-5
            )

    def test_pass_larger_than_the_buffers_keeps_the_gather(self):
        group = SimpleNamespace(world_size=4, rank_in_group=0)
        peer = SimpleNamespace(out=torch.empty(4, 1))
        self.assertIs(
            sp.SeqShard(16, group, hidden_size=8, head_parallel=peer).head_parallel,
            peer,
        )
        self.assertIsNone(
            sp.SeqShard(17, group, hidden_size=8, head_parallel=peer).head_parallel
        )


class TestPeerEmbeddingSupport(CustomTestCase):
    """SGLANG_OPT_ERGO_PREFILL_EMBED_GATHER=2 serves even, unpadded fp32 vocab
    shards of the TP group only."""

    def _embedding(self, rank=1, tp=4, per=8, vocab=32, added=0, dtype=torch.float32):
        indices = SimpleNamespace(
            num_added_elements=added,
            org_vocab_start_index=rank * per,
            org_vocab_end_index=(rank + 1) * per,
        )
        return SimpleNamespace(
            tp_size=tp,
            weight=torch.empty(per, 4, dtype=dtype),
            use_attn_tp_group=False,
            shard_indices=indices,
            num_embeddings_per_partition=per,
            org_vocab_size=vocab,
        )

    def test_reasons(self):
        from sglang.srt.layers.communication.ergo_peer_embedding import PeerEmbedding

        group = SimpleNamespace(world_size=4, rank_in_group=1)
        self.assertIsNone(PeerEmbedding.supported(self._embedding(), group))
        for kw in ({"vocab": 30}, {"added": 2}, {"dtype": torch.bfloat16}, {"tp": 2}):
            self.assertIsNotNone(PeerEmbedding.supported(self._embedding(**kw), group))


class TestPrefillSeqShardDecision(CustomTestCase):
    def _decide(self, mode, num_tokens, min_tokens=512):
        group = SimpleNamespace(world_size=4, rank_in_group=1)
        parallel = SimpleNamespace(attn_tp_group=group)
        batch = SimpleNamespace(forward_mode=mode)
        with (
            envs.SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS.override(min_tokens),
            patch.object(sp, "get_parallel", return_value=parallel),
            patch.object(sp, "get_multimem_plane", return_value=None),
            # Eager pass; patched so the test needs no CUDA device.
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
        ):
            return sp.prefill_seq_shard(batch, num_tokens, 8)

    def test_extend_passes_from_min_tokens(self):
        shard = self._decide(ForwardMode.EXTEND, 512)
        self.assertIsNotNone(shard)
        self.assertEqual((shard.rows, shard.first_row), (128, 128))
        self.assertIsNone(self._decide(ForwardMode.EXTEND, 511))

    def test_other_modes_stay_replicated(self):
        for mode in (
            ForwardMode.DECODE,
            ForwardMode.TARGET_VERIFY,
            ForwardMode.MIXED,
            ForwardMode.IDLE,
        ):
            self.assertIsNone(self._decide(mode, 4096), mode)

    def test_requested_follows_the_moe_backend(self):
        parallel = SimpleNamespace(attn_tp_size=4)

        def requested(megamoe, prefill, mega, dp=False):
            backend = SimpleNamespace(is_megamoe=lambda: megamoe)
            with (
                envs.SGLANG_ERGO_PREFILL_SEQ_PARALLEL.override(prefill),
                envs.SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL.override(mega),
                patch.object(sp, "get_parallel", return_value=parallel),
                patch.object(sp, "get_moe_a2a_backend", return_value=backend),
                patch.object(sp, "is_dp_attention_enabled", return_value=dp),
            ):
                return sp.seq_parallel_requested()

        self.assertTrue(requested(False, True, False))
        self.assertFalse(requested(False, False, True))
        self.assertTrue(requested(True, False, True))
        # MegaMoE extends need their own knob (rows-only launches).
        self.assertFalse(requested(True, True, False))
        self.assertFalse(requested(False, True, False, dp=True))


if __name__ == "__main__":
    unittest.main()
