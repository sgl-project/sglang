import unittest

import torch

from sglang.srt.layers.nvlink_vocab_gather import (
    pack_and_gather_draft_meta,
    pack_and_gather_verify_meta,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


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

        cands = torch.tensor([[0, 5, 11, 2, 7, 9], [1, 2, 3, 4, 5, 6]])
        vp_c, vp_vt = pack_and_gather_verify_meta(
            _fake_gather,
            bsg=3,
            slots=6,
            device=cands.device,
            candidates=cands,
            temperatures=temps[:2],
        )
        self.assertTrue(torch.equal(vp_c[:2], cands))
        self.assertTrue(torch.equal(vp_vt[:2], temps[:2]))
        self.assertTrue(torch.all(vp_c[2] == 0))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Triton kernel")
    def test_accept_sampling_sharded_target_sharded_parity(self):
        from sglang.kernels.ops.speculative.dspark.sharded_accept_hip import (
            accept_sampling_sharded,
        )

        dev = torch.device("cuda")
        torch.manual_seed(0)
        bs, slots, vocab, n_shards = 4, 6, 128, 4
        width = vocab // n_shards
        cands = torch.randint(0, vocab, (bs, slots), device=dev)
        target = torch.randn(bs * slots, vocab, dtype=torch.bfloat16, device=dev)
        draft = torch.randn(bs, slots - 1, vocab, dtype=torch.bfloat16, device=dev)
        temps = torch.tensor([0.7, 1.0, 0.0, 0.9], dtype=torch.float32, device=dev)
        key = torch.tensor([123, 456], dtype=torch.uint32, device=dev)
        offset = torch.tensor([0], dtype=torch.int64, device=dev)

        def _gather_full(local_stats: torch.Tensor) -> torch.Tensor:
            self.assertEqual(local_stats.shape[1], 8)
            return local_stats.unsqueeze(0)

        ref = accept_sampling_sharded(
            candidates=cands,
            target_logits=target,
            draft_logits=draft,
            temperatures=temps,
            vocab_start=0,
            width=vocab,
            gather_stacked=_gather_full,
            key=key,
            offset=offset,
            target_sharded=False,
        )
        sharded = accept_sampling_sharded(
            candidates=cands,
            target_logits=target[:, :vocab].contiguous(),
            draft_logits=draft[:, :, :vocab].contiguous(),
            temperatures=temps,
            vocab_start=0,
            width=vocab,
            gather_stacked=_gather_full,
            key=key,
            offset=offset,
            target_sharded=True,
        )
        for a, b in zip(ref, sharded):
            self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
