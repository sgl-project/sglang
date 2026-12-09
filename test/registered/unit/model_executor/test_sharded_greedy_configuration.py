"""A startup veto on one TP rank must preserve full logits on every rank."""

import datetime
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.layers import logits_processor
from sglang.srt.layers.logits_processor import (
    LogitsProcessor,
    initialize_deferred_decode_logits,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _startup_worker(rank, world, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        full = torch.arange(8, dtype=torch.float32).view(1, 8)
        local = full[:, rank * 4 : (rank + 1) * 4].contiguous()
        group = SimpleNamespace(cpu_group=dist.group.WORLD)

        def gather_logits(shard):
            peers = [torch.empty_like(shard) for _ in range(world)]
            dist.all_gather(peers, shard)
            return torch.cat(peers, -1)

        with (
            patch.object(logits_processor, "is_hip", return_value=True),
            patch.object(
                logits_processor,
                "get_parallel",
                return_value=SimpleNamespace(tp_group=group, tp_size=world),
            ),
        ):
            for veto_rank in (None, 0, 1):

                class Model(torch.nn.Module):
                    supports_deferred_decode_logits = True

                model = Model()
                processor = LogitsProcessor.__new__(LogitsProcessor)
                torch.nn.Module.__init__(processor)
                processor.defer_decode_gather_available = True
                processor.defer_decode_gather = processor.defer_verify_gather = False
                processor.vocab_size = 8
                processor.beam_trie_output_head = processor.final_logit_softcapping = (
                    None
                )
                processor.verify_lm_head = processor.logit_scale = None
                processor.do_tensor_parallel_all_gather = True
                processor.do_tensor_parallel_all_gather_dp_attn = False
                processor.use_attn_tp_group = processor.use_tp_lm_head_all_to_all = (
                    False
                )
                processor._gather_dp_attn_hidden_states = lambda hidden, meta: (
                    hidden,
                    hidden,
                )
                processor._compute_lm_head = lambda *a, **kw: local
                processor._logits_gatherer = gather_logits
                # Replace the CPU device gate, retaining startup and output policy.
                processor._can_defer_decode_gather = lambda *a: (
                    processor.defer_decode_gather
                )
                processor._can_use_tp_lm_head_all_to_all = lambda *a: False
                model.logits_processor = processor
                allowed = initialize_deferred_decode_logits(
                    model, local_allowed=rank != veto_rank
                )
                assert allowed == (veto_rank is None)
                metadata = SimpleNamespace(
                    forward_mode=ForwardMode.DECODE,
                    next_token_logits_buffer=None,
                    decode_deferred_gather=False,
                )
                actual = processor._get_logits(torch.ones(1, 4), None, metadata)
                if veto_rank is None:
                    torch.testing.assert_close(actual, local)
                    assert metadata.decode_deferred_gather
                else:
                    torch.testing.assert_close(actual, full)
                    assert not metadata.decode_deferred_gather
                    assert actual.argmax(-1).tolist() == [7]
    finally:
        dist.destroy_process_group()


class TestStartupVeto(CustomTestCase):
    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available(), "CPU Gloo required"
    )
    def test_rank_local_veto_preserves_full_logits_on_all_ranks(self):
        """A peer veto must keep global token 7 visible on both TP2 ranks."""
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(
                _startup_worker,
                args=(2, str(Path(directory) / "rendezvous")),
                nprocs=2,
                join=True,
            )


if __name__ == "__main__":
    unittest.main()
