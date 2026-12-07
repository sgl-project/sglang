import threading
import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.nvlink_vocab_gather import (
    pack_and_gather_draft_meta,
    pack_and_gather_verify_meta,
    vp_group_verify_plan,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


class TestDsparkVpShardedAccept(unittest.TestCase):
    def test_pack_and_gather_meta_alignment_and_lamport_strip(self):
        anchor = torch.tensor([0, 42, 128000], dtype=torch.int64)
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
            cands[0, 0] = 0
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
                    ),
                    expected,
                )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton kernel")
    def test_accept_sampling_sharded_target_sharded_parity(self):
        from sglang.kernels.ops.speculative.dspark.sharded_accept_hip import (
            accept_sampling_sharded,
        )

        dev = torch.device("cuda")
        torch.manual_seed(0)
        bs, slots, vocab, world = 4, 6, 128, 2
        shard_w = vocab // world
        cands = torch.randint(0, vocab, (bs, slots), device=dev)
        target = torch.randn(bs * slots, vocab, dtype=torch.bfloat16, device=dev)
        draft = torch.randn(bs, slots - 1, vocab, dtype=torch.bfloat16, device=dev)
        temps = torch.tensor([0.7, 1.0, 0.3, 0.9], dtype=torch.float32, device=dev)
        offset = torch.tensor(0, dtype=torch.int64, device=dev)

        def _run_sharded(sim_lens):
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


if __name__ == "__main__":
    unittest.main()
