"""Graph replay must use the current verify window and accepted length."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.ling import csa_ops
from sglang.srt.mem_cache.ling_csa_cache import LingCSAPending, LingCSAVerifyWorkspace
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def make_inputs(device):
    with torch.device(device):
        slots = torch.tensor([1])
        metadata = SimpleNamespace(
            verify_window=6,
            request_slots=slots,
            request_generations=torch.tensor([7]),
            prefix_lens=torch.tensor([64]),
            active_request_mask=slots > 0,
        )
        pending = LingCSAPending(
            torch.zeros(2, 4, 128, dtype=torch.bfloat16),
            torch.zeros(2, 4, 128, dtype=torch.bfloat16),
            torch.zeros(2, 3, dtype=torch.long),
            torch.zeros(2, dtype=torch.long),
            torch.full((2,), -1),
            torch.full((2,), -1),
        )
        workspace = LingCSAVerifyWorkspace(
            6,
            torch.zeros(2, 6, 128, dtype=torch.bfloat16),
            torch.zeros(2, 6, 128, dtype=torch.bfloat16),
            torch.zeros(2, 6, 3, dtype=torch.long),
            torch.full((2,), -1),
        )
        return SimpleNamespace(
            meta=metadata,
            pending=pending,
            workspace=workspace,
            table=torch.arange(256, dtype=torch.int32).view(2, 128),
            keys=torch.zeros(6, 128, dtype=torch.bfloat16),
            gates=torch.zeros(6, 128, dtype=torch.bfloat16),
            bias=torch.zeros(4, 128),
            positions=torch.arange(18).view(3, 6),
            accepted=torch.tensor([5]),
        )


def verify(batch):
    meta = batch.meta
    staged = csa_ops.prepare_verify_blocks(
        batch.keys,
        batch.gates,
        batch.bias,
        batch.positions,
        meta,
        batch.pending,
        batch.table,
        4,
        workspace=batch.workspace,
    )
    completed = []
    csa_ops.update_verify_pending(
        batch.workspace,
        batch.pending,
        batch.bias,
        batch.table,
        4,
        request_slots=meta.request_slots,
        generations=meta.request_generations,
        prefix_lens=meta.prefix_lens,
        active=meta.active_request_mask,
        commit_lens=batch.accepted,
        apply_completed=completed.append,
    )
    return staged, completed[0]


@unittest.skipUnless(
    torch.cuda.is_available() and not torch.version.hip, "requires CUDA"
)
class TestLingCSAVerifyPrepare(CustomTestCase):
    def test_weighted_replay(self):
        rng = torch.Generator().manual_seed(413)
        reference = make_inputs("cpu")
        batch = make_inputs("cuda")
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            verify(make_inputs("cuda"))
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            captured = verify(batch)

        # The second window carries one accepted member across the boundary.
        for prefix, accepted in [(64, 5), (69, 4)]:
            for field in ("keys", "gates", "bias"):
                source = getattr(reference, field)
                source.normal_(generator=rng)
                getattr(batch, field).copy_(source)
            reference.positions.copy_(torch.arange(18).view(3, 6) + prefix)
            batch.positions.copy_(reference.positions)
            for inputs in (reference, batch):
                inputs.meta.prefix_lens.fill_(prefix)
                inputs.accepted.fill_(accepted)
            expected = verify(reference)
            graph.replay()
            for actual, target in zip(captured, expected):
                mask = target.active_mask
                torch.testing.assert_close(actual.active_mask.cpu(), mask)
                torch.testing.assert_close(
                    actual.token_slots.cpu()[mask], target.token_slots[mask]
                )
                torch.testing.assert_close(
                    actual.rope_positions.cpu()[:, mask], target.rope_positions[:, mask]
                )
                torch.testing.assert_close(
                    actual.raw_key.cpu()[mask],
                    target.raw_key[mask],
                    atol=0.016,
                    rtol=0.016,
                )
            for actual, target in zip(
                batch.pending.tensors(), reference.pending.tensors()
            ):
                torch.testing.assert_close(actual.cpu(), target)
            torch.testing.assert_close(
                batch.workspace.generation.cpu(), reference.workspace.generation
            )


if __name__ == "__main__":
    unittest.main()
