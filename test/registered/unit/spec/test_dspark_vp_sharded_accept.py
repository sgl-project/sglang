import threading
import unittest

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

            sim_len = torch.tensor([3], dtype=torch.int64)
            vp_c2, vp_vt2, vp_sim2 = pack_and_gather_verify_meta(
                _fake_gather,
                bsg=3,
                slots=slots,
                device=cands.device,
                candidates=cands,
                temperatures=temps[:2],
                simulated_num_correct_drafts=sim_len,
            )
            self.assertTrue(torch.equal(vp_c2[:2], cands))
            self.assertTrue(torch.equal(vp_vt2[:2], temps[:2]))
            self.assertIsNotNone(vp_sim2)
            self.assertEqual(vp_sim2[:2].tolist(), [3, 3])
            self.assertEqual(int(vp_sim2[2].item()), 0)

            _, _, vp_sim_idle = pack_and_gather_verify_meta(
                _fake_gather,
                bsg=3,
                slots=slots,
                device=cands.device,
                has_sim_len=True,
            )
            self.assertIsNotNone(vp_sim_idle)
            self.assertTrue(torch.all(vp_sim_idle == 0))

    def test_vp_group_verify_plan(self):
        test_case = self

        class _FakeGroup:
            def __init__(self, rows: list[list[int]]):
                self.world_size = len(rows)
                self.cpu_group = None
                self._rows = rows

            def all_gather(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
                test_case.assertEqual(dim, 0)
                return torch.tensor(self._rows, dtype=x.dtype, device=x.device)

        # All ranks can use VP sharded accept -> skip draft fallback.
        self.assertEqual(
            vp_group_verify_plan(
                _FakeGroup([[1, 1], [1, 0]]),
                can_vp_sharded=True,
                need_draft_fallback=True,
            ),
            (True, False),
        )
        # All-greedy fallback: no rank needs draft logits -> skip draft all-to-all.
        self.assertEqual(
            vp_group_verify_plan(
                _FakeGroup([[0, 0], [1, 0]]),
                can_vp_sharded=False,
                need_draft_fallback=False,
            ),
            (False, False),
        )
        # Mixed fallback with at least one sampling rank -> gather draft logits.
        self.assertEqual(
            vp_group_verify_plan(
                _FakeGroup([[0, 0], [1, 1]]),
                can_vp_sharded=False,
                need_draft_fallback=False,
            ),
            (False, True),
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton kernel")
    def test_accept_sampling_sharded_target_sharded_parity(self):
        from sglang.kernels.ops.speculative.dspark.sharded_accept_hip import (
            accept_sampling_sharded,
        )

        dev = torch.device("cuda")
        torch.manual_seed(0)
        bs, slots, vocab = 4, 6, 128
        world = 2
        shard_w = vocab // world
        cands = torch.randint(0, vocab, (bs, slots), device=dev)
        target = torch.randn(bs * slots, vocab, dtype=torch.bfloat16, device=dev)
        draft = torch.randn(bs, slots - 1, vocab, dtype=torch.bfloat16, device=dev)
        temps = torch.tensor([0.7, 1.0, 0.3, 0.9], dtype=torch.float32, device=dev)
        offset = torch.tensor(0, dtype=torch.int64, device=dev)

        def _single_rank_gather(local_tensor: torch.Tensor) -> torch.Tensor:
            self.assertEqual(local_tensor.ndim, 2)
            return local_tensor

        def _run_sharded(sim_lens):
            barrier = threading.Barrier(world)
            staged = [None] * world
            gathered_holder = [None]
            outputs = [None] * world
            errors: list[BaseException] = []

            def _worker(rank: int) -> None:
                try:
                    start = rank * shard_w
                    end = start + shard_w

                    def _gather_stacked(local_tensor: torch.Tensor) -> torch.Tensor:
                        self.assertEqual(local_tensor.ndim, 2)
                        staged[rank] = local_tensor
                        barrier.wait()
                        if rank == 0:
                            gathered_holder[0] = torch.cat(staged, dim=0)
                        barrier.wait()
                        return gathered_holder[0]

                    outputs[rank] = accept_sampling_sharded(
                        candidates=cands,
                        target_logits=target[:, start:end].contiguous(),
                        draft_logits=draft[:, :, start:end].contiguous(),
                        temperatures=temps,
                        vocab_start=start,
                        width=shard_w,
                        gather_stacked=_gather_stacked,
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

        ref = accept_sampling_sharded(
            candidates=cands,
            target_logits=target,
            draft_logits=draft,
            temperatures=temps,
            vocab_start=0,
            width=vocab,
            gather_stacked=_single_rank_gather,
            key=123,
            offset=offset,
            target_sharded=False,
        )
        for rank_out in _run_sharded(sim_lens=None):
            for a, b in zip(ref, rank_out):
                self.assertTrue(torch.equal(a, b))

        per_row_sim = torch.tensor([0, 2, 4, 1], dtype=torch.int32, device=dev)
        ref_sim = accept_sampling_sharded(
            candidates=cands,
            target_logits=target,
            draft_logits=draft,
            temperatures=temps,
            vocab_start=0,
            width=vocab,
            gather_stacked=_single_rank_gather,
            key=123,
            offset=offset,
            target_sharded=False,
            simulated_num_correct_drafts=per_row_sim,
        )
        for rank_out in _run_sharded(sim_lens=per_row_sim):
            for a, b in zip(ref_sim, rank_out):
                self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
