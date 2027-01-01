import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.speculative.dspark_components.dspark_vp_metadata import (
    pack_and_gather_draft_meta,
    pack_and_gather_verify_meta,
    vp_group_verify_plan,
)
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")


class TestDsparkVpShardedAccept(CustomTestCase):
    # CUDA verifies seeded requests with target draws, not blockwise rejection.
    @patch("sglang.srt.speculative.dspark_components.dspark_verify._is_cuda", False)
    def test_seeded_blockwise_accept_gathers_draft_vocab(self):
        """Identical target and draft laws must accept the whole draft block."""
        from sglang.kernels.ops.speculative.dspark.blockwise_rejection import (
            make_rejection_noise,
        )
        from sglang.srt.models.dspark import VocabShard
        from sglang.srt.sampling.sampling_batch_info import SamplingFacts
        from sglang.srt.speculative.dspark_components.dspark_draft import (
            DraftBlockResult,
        )
        from sglang.srt.speculative.dspark_components.dspark_verify import (
            accept_draft_tokens,
        )

        target_logits = torch.tensor([[-20.0, -20.0, 0.0, 0.0]]).repeat(3, 1)
        candidates = torch.tensor([[0, 0, 1]])
        draft_logits = target_logits[:2].unsqueeze(0)
        temperatures = torch.ones(1)
        sampling_info = SimpleNamespace(
            facts=SamplingFacts(seeded=True), temperatures=temperatures
        )

        def gather(local):
            return torch.cat((local, draft_logits[0, :, 2:]), dim=-1)

        def run(logits, shard):
            return accept_draft_tokens(
                candidates=candidates,
                target_logits=target_logits,
                draft_block=DraftBlockResult(
                    draft_tokens=candidates[:, 1:],
                    corrected_logits=logits,
                    greedy_mask=torch.zeros(1, dtype=torch.bool),
                    temperatures=temperatures,
                    greedy_draft=False,
                    vocab_shard=shard,
                ),
                sampling_info=sampling_info,
                draft_input=None,
                gamma=2,
                verify_num_draft_tokens=3,
                rejection_noise=make_rejection_noise(11, "cpu"),
            )

        full = run(draft_logits, None)
        sharded = run(
            draft_logits[..., :2], VocabShard(start=0, width=2, gather=gather)
        )
        self.assertEqual(full[0].tolist(), [2])
        for actual, expected in zip(sharded, full):
            torch.testing.assert_close(actual, expected)

    def test_pack_and_gather_meta_alignment_and_lamport_strip(self):
        anchor = torch.tensor([0, -1, 128000], dtype=torch.int64)
        temps = torch.tensor([0.0, 0.7, 1.0], dtype=torch.float32)

        def _fake_gather(t: torch.Tensor) -> torch.Tensor:
            self.assertEqual((t.shape[1] * t.element_size()) % 16, 0)
            # Simulate Lamport +0 -> -0 sign-bit sentinel on zero entries.
            bits = t.view(torch.int32).clone()
            bits[bits == 0] = -2147483648
            return torch.cat([bits, bits], dim=0).view(torch.float32)

        vp_a, vp_t = pack_and_gather_draft_meta(_fake_gather, anchor, temps, bs=3)
        self.assertTrue(torch.equal(vp_a[:3], anchor))
        self.assertTrue(torch.equal(vp_t[:3], temps))

        for slots in (6, 7, 9):
            cands = torch.arange(2 * slots, dtype=torch.int64).view(2, slots)
            cands[0, 0] = -1
            vp_c, vp_vt, vp_sim = pack_and_gather_verify_meta(
                _fake_gather,
                bsg=3,
                slots=slots,
                device=cands.device,
                candidates=cands,
                temperatures=temps[:2],
            )
            self.assertTrue(torch.equal(vp_c[:2], cands))
            self.assertTrue(torch.equal(vp_vt[:2], temps[:2]))
            self.assertTrue(torch.all(vp_c[2] == 0))
            self.assertIsNone(vp_sim)

            _, _, vp_sim2 = pack_and_gather_verify_meta(
                _fake_gather,
                bsg=3,
                slots=slots,
                device=cands.device,
                candidates=cands,
                temperatures=temps[:2],
                simulated_num_correct_drafts=torch.tensor([3], dtype=torch.int64),
            )
            self.assertEqual(vp_sim2[:3].tolist(), [3, 3, 0])
            _, _, vp_sim_idle = pack_and_gather_verify_meta(
                _fake_gather, bsg=3, slots=slots, device=cands.device, has_sim_len=True
            )
            self.assertTrue(torch.all(vp_sim_idle == 0))

    def test_vp_group_verify_plan(self):
        class _FakeGroup:
            def __init__(self, world_size: int):
                self.world_size = world_size
                self.cpu_group = object()
                self.device = torch.device("cpu")

        # Peer rows: [cannot_vp_sharded, need_draft_fallback].
        cases = [
            ([[0, 0]], True, True, (True, False)),
            ([[1, 0]], False, False, (False, False)),
            ([[0, 1], [1, 0]], True, True, (False, True)),
            ([[1, 0], [0, 0]], False, False, (False, False)),
        ]
        for peer_rows, can_vp, need_draft, expected in cases:
            group = _FakeGroup(len(peer_rows) + 1)

            def _fake_all_reduce(buf, op, group):
                self.assertEqual(op, torch.distributed.ReduceOp.SUM)
                for row in peer_rows:
                    buf[0] += row[0]
                    buf[1] += row[1]

            with patch("torch.distributed.all_reduce", side_effect=_fake_all_reduce):
                self.assertEqual(
                    vp_group_verify_plan(
                        group,
                        can_vp_sharded=can_vp,
                        need_draft_fallback=need_draft,
                        has_target_shard=False,
                        has_draft_shard=False,
                    ),
                    expected,
                )

        # Same-replica VP peers share identical inputs and skip the collective.
        with patch("torch.distributed.all_reduce") as mock_all_reduce:
            self.assertEqual(
                vp_group_verify_plan(
                    _FakeGroup(4),
                    can_vp_sharded=True,
                    need_draft_fallback=False,
                    has_target_shard=True,
                    has_draft_shard=True,
                    spans_replicas=False,
                ),
                (True, False),
            )
            self.assertEqual(
                vp_group_verify_plan(
                    _FakeGroup(4),
                    can_vp_sharded=False,
                    need_draft_fallback=True,
                    has_target_shard=True,
                    has_draft_shard=True,
                    spans_replicas=False,
                ),
                (False, True),
            )
            mock_all_reduce.assert_not_called()

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton kernel")
    def test_zero_residual_uses_a_valid_token(self):
        from sglang.kernels.ops.communication.dspark_sharded_accept import (
            accept_sampling_sharded,
        )

        # An empty target distribution forces rejection with zero residual mass.
        width = 128

        def gather(local):
            self.assertEqual(local.stride(0) * local.element_size() % 16, 0)
            return local

        length, bonus, _ = accept_sampling_sharded(
            candidates=torch.zeros((1, 2), dtype=torch.int64, device="cuda"),
            target_logits=torch.full((2, width), -torch.inf, device="cuda"),
            draft_logits=torch.zeros((1, 1, width), device="cuda"),
            temperatures=torch.ones(1, device="cuda"),
            vocab_start=0,
            width=width,
            gather_stacked=gather,
            key=123,
            offset=torch.zeros((), dtype=torch.int64, device="cuda"),
            target_sharded=True,
        )
        self.assertEqual(length.item(), 0)
        self.assertEqual(bonus.item(), 0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton kernel")
    def test_accept_sampling_sharded_target_sharded_parity(self):
        from sglang.kernels.ops.communication.dspark_sharded_accept import (
            accept_sampling_sharded,
        )

        dev = torch.device("cuda")
        torch.manual_seed(0)
        bs, slots, vocab, world = 4, 6, 128, 2
        shard_w = vocab // world
        cands = torch.randint(0, vocab, (bs, slots), device=dev)
        target = torch.randn(bs * slots, vocab, dtype=torch.bfloat16, device=dev)
        draft = torch.randn(bs, slots - 1, vocab, dtype=torch.bfloat16, device=dev)
        temps = torch.tensor([0.7, 1.0, 0.3, 0.0], dtype=torch.float32, device=dev)
        offset = torch.tensor(0, dtype=torch.int64, device=dev)

        from sglang.srt.models.dspark import VocabShard
        from sglang.srt.sampling.sampling_batch_info import SamplingFacts
        from sglang.srt.speculative.dspark_components import dspark_verify
        from sglang.srt.speculative.dspark_components.dspark_draft import (
            DraftBlockResult,
            DraftNoise,
        )

        peers = threading.local()

        def _run_sharded(sim_lens, *, local_batches=False, cutoff=None, idle_rank=None):
            barrier = threading.Barrier(world)
            staged, gathered, outputs, errors = (
                [None] * world,
                [None],
                [None] * world,
                [],
            )

            def _worker(rank: int) -> None:
                try:
                    start, end = rank * shard_w, (rank + 1) * shard_w

                    def _gather(local_tensor: torch.Tensor) -> torch.Tensor:
                        staged[rank] = local_tensor
                        barrier.wait()
                        if rank == 0:
                            gathered[0] = torch.cat(staged, dim=0)
                        barrier.wait()
                        return gathered[0]

                    if local_batches:
                        peers.group = SimpleNamespace(
                            world_size=world, rank_in_group=rank
                        )
                        rows = slice(rank * 2, rank * 2 + rank + 1)
                        shard = VocabShard(
                            start=start,
                            width=shard_w,
                            gather=SimpleNamespace(gather_stacked=_gather),
                        )
                        if rank == idle_rank:
                            outputs[rank] = dspark_verify.accept_vp_shards(
                                peers.group,
                                shard,
                                DraftNoise(123, offset),
                                target_logits=target[:, start:end].contiguous(),
                                draft_logits=draft[:, :, start:end].contiguous(),
                                slots=slots,
                                simulated_num_correct_drafts=sim_lens,
                            )
                            return
                        block = DraftBlockResult(
                            draft_tokens=cands[rows, 1:],
                            corrected_logits=draft[:, :, start:end].contiguous(),
                            greedy_mask=torch.zeros_like(temps[rows], dtype=torch.bool),
                            temperatures=temps[rows],
                            greedy_draft=False,
                            vocab_shard=shard,
                            noise=DraftNoise(123, offset),
                        )
                        outputs[rank] = dspark_verify.accept_draft_tokens(
                            candidates=cands[rows],
                            target_logits=target[:, start:end].contiguous(),
                            draft_block=block,
                            sampling_info=SimpleNamespace(facts=SamplingFacts()),
                            draft_input=None,
                            gamma=slots - 1,
                            verify_num_draft_tokens=slots,
                            cutoff_layout=(
                                None
                                if cutoff is None
                                else SimpleNamespace(verify_lens=cutoff[rows])
                            ),
                            target_sharded=True,
                            vp_stacked_target=True,
                            simulated_num_correct_drafts=(
                                None if sim_lens is None else sim_lens[rows]
                            ),
                        )
                        return
                    outputs[rank] = accept_sampling_sharded(
                        candidates=cands,
                        target_logits=target[:, start:end].contiguous(),
                        draft_logits=draft[:, :, start:end].contiguous(),
                        temperatures=temps,
                        vocab_start=start,
                        width=shard_w,
                        gather_stacked=_gather,
                        key=123,
                        offset=offset,
                        target_sharded=True,
                        simulated_num_correct_drafts=sim_lens,
                    )
                except BaseException as exc:
                    errors.append(exc)
                    barrier.abort()

            threads = [
                threading.Thread(target=_worker, args=(r,)) for r in range(world)
            ]
            with patch.object(
                dspark_verify, "lm_head_vp_group", side_effect=lambda: peers.group
            ):
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
            self.assertFalse(errors, f"worker errors: {errors}")
            return outputs

        for sim_lens in (
            None,
            torch.tensor([0, 2, 4, 1], dtype=torch.int32, device=dev),
        ):
            ref = accept_sampling_sharded(
                candidates=cands,
                target_logits=target,
                draft_logits=draft,
                temperatures=temps,
                vocab_start=0,
                width=vocab,
                gather_stacked=lambda t: t,
                key=123,
                offset=offset,
                target_sharded=False,
                simulated_num_correct_drafts=sim_lens,
            )
            for rank_out in _run_sharded(sim_lens):
                for a, b in zip(ref, rank_out):
                    self.assertTrue(torch.equal(a, b))

            idle, active = _run_sharded(sim_lens, local_batches=True, idle_rank=0)
            for empty_rows, local, expected in zip(idle, active, ref):
                self.assertEqual(empty_rows.numel(), 0)
                torch.testing.assert_close(local, expected[2:])

            for cutoff in (None, torch.tensor([1, 6, 2, 1], device=dev)):
                expected = accept_sampling_sharded(
                    candidates=cands,
                    target_logits=target,
                    draft_logits=draft,
                    temperatures=temps,
                    vocab_start=0,
                    width=vocab,
                    gather_stacked=lambda t: t,
                    key=123,
                    offset=offset,
                    verify_lens=cutoff,
                    simulated_num_correct_drafts=sim_lens,
                )
                for rank, result in enumerate(
                    _run_sharded(sim_lens, local_batches=True, cutoff=cutoff)
                ):
                    rows = slice(rank * 2, rank * 2 + rank + 1)
                    for vector, local in zip(expected, result):
                        torch.testing.assert_close(local, vector[rows])


if __name__ == "__main__":
    unittest.main()
