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


class TestPrefillSeqShardDecision(CustomTestCase):
    def _decide(self, mode, num_tokens, min_tokens=512):
        group = SimpleNamespace(world_size=4, rank_in_group=1)
        parallel = SimpleNamespace(attn_tp_group=group)
        batch = SimpleNamespace(forward_mode=mode)
        with (
            envs.SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS.override(min_tokens),
            patch.object(sp, "get_parallel", return_value=parallel),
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
