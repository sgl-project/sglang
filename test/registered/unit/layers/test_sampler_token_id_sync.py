"""A two-rank TP group returns the min of the sampled token ids, and that token's logprob."""

import socket
import unittest
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    run_in_child,
)

maybe_stub_sgl_kernel()

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.logprob_processor import OutputLogprobProcessor
from sglang.srt.layers.sampler import Sampler

register_cpu_ci(est_time=32, suite="base-a-test-cpu")

_GRAMMAR_BATCH = SimpleNamespace(grammars=[object()])


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _sampler(group) -> Sampler:
    # Only the attribute _sync_token_ids_across_tp reads; the constructor needs a model.
    s = Sampler.__new__(Sampler)
    s.tp_sync_group = group
    return s


def _two_rank_worker(rank: int, port: int, results) -> None:
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2
    )
    try:
        ids = torch.tensor([5, 1, 7]) if rank == 0 else torch.tensor([3, 4, 7])
        _sampler(dist.group.WORLD)._sync_token_ids_across_tp(ids, _GRAMMAR_BATCH)
        results[rank] = ids.tolist()
    finally:
        dist.destroy_process_group()


def _diverging_draw_worker(rank: int, port: int, results) -> None:
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2
    )
    try:
        sampler = _sampler(dist.group.WORLD)
        sampler.output_logprob_processor = OutputLogprobProcessor()
        logits = torch.tensor([[0.0, 1.0, 2.0] if rank == 0 else [0.0, 2.0, 1.0]])
        output = LogitsProcessorOutput(next_token_logits=logits)
        sampling_info = SimpleNamespace(
            facts=SimpleNamespace(all_greedy=True),
            sampling_mask_batch_indices=None,
            sampling_support_logprobs_capture_indices=None,
            grammars=[object()],
        )
        (token,) = sampler.forward(
            output, sampling_info, True, [0], [None], positions=None
        ).tolist()
        expected = torch.log_softmax(logits, dim=-1)[0, 1].item()
        results[rank] = (token, output.next_token_logprobs.item() == expected)
    finally:
        dist.destroy_process_group()


class TestSamplerTokenIdSync(CustomTestCase):
    def _run_two_ranks(self, worker) -> dict:
        ctx = mp.get_context("fork")
        with ctx.Manager() as manager:
            results = manager.dict()
            port = _free_port()
            procs = [
                ctx.Process(target=run_in_child, args=(worker, rank, port, results))
                for rank in range(2)
            ]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=60)
            self.assertEqual([p.exitcode for p in procs], [0, 0])
            return dict(results)

    def test_two_rank_group_still_reduces_with_min(self):
        self.assertEqual(
            self._run_two_ranks(_two_rank_worker), {0: [3, 1, 7], 1: [3, 1, 7]}
        )

    def test_returned_logprob_describes_the_synced_token(self):
        self.assertEqual(
            self._run_two_ranks(_diverging_draw_worker), {0: (1, True), 1: (1, True)}
        )


if __name__ == "__main__":
    unittest.main()
