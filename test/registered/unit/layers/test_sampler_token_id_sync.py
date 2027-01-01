"""Sampled token IDs and their logprobs must agree after TP synchronization."""

import socket
import unittest

import msgspec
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
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

register_cpu_ci(est_time=32, suite="base-a-test-cpu")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _sampler(group) -> Sampler:
    # The constructor needs a distributed runtime; use the real TP group directly.
    s = Sampler.__new__(Sampler)
    torch.nn.Module.__init__(s)
    s.tp_sync_group = group
    s.output_logprob_processor = OutputLogprobProcessor()
    return s


def _two_rank_worker(rank: int, port: int, results) -> None:
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=2
    )
    try:
        # Each rank loses one local argmax to MIN; the last row already agrees.
        local_ids = [5, 1, 7] if rank == 0 else [3, 4, 7]
        logits = torch.zeros(3, 8)
        logits[torch.arange(3), local_ids] = 2.0
        output = LogitsProcessorOutput(next_token_logits=logits)
        info = SamplingBatchInfo.greedy(3, vocab_size=8, device="cpu")
        info = msgspec.structs.replace(info, grammars=[object()] * 3)
        ids = _sampler(dist.group.WORLD).forward(
            output,
            info,
            return_logprob=True,
            top_logprobs_nums=[0] * 3,
            token_ids_logprobs=[None] * 3,
            positions=torch.arange(3),
        )
        expected = logits.log_softmax(dim=-1)[torch.arange(3), ids]
        torch.testing.assert_close(output.next_token_logprobs, expected)
        results[rank] = ids.tolist()
    finally:
        dist.destroy_process_group()


class TestSamplerTokenIdSync(CustomTestCase):
    def test_logprobs_follow_min_reduced_token_ids(self):
        ctx = mp.get_context("fork")
        with ctx.Manager() as manager:
            results = manager.dict()
            port = _free_port()
            procs = [
                ctx.Process(
                    target=run_in_child, args=(_two_rank_worker, rank, port, results)
                )
                for rank in range(2)
            ]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=60)
            self.assertEqual([p.exitcode for p in procs], [0, 0])
            self.assertEqual(dict(results), {0: [3, 1, 7], 1: [3, 1, 7]})


if __name__ == "__main__":
    unittest.main()
