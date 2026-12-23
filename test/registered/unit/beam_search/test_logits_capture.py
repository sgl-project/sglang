import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.beam_search.batch_tail import BeamTail, BeamTailEntry
from sglang.srt.beam_search.logits_capture import capture_pre_sample_logits
from sglang.srt.layers.logits_layout import LogitsLayout
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.sharded_verify import VocabShard
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _req(beam: bool):
    return SimpleNamespace(beam_group=SimpleNamespace() if beam else None)


def _decode_batch(reqs, members=2):
    entries, start = [], 0
    for i, req in enumerate(reqs):
        if req.beam_group is not None:
            entries.append(BeamTailEntry(req.beam_group, i, start, start + members))
            start += members
    tail = BeamTail(num_base_rows=len(reqs), entries=entries) if entries else None
    batch = SimpleNamespace(beam_tail=tail, forward_mode=ForwardMode.DECODE, reqs=reqs)
    return batch, start


class TestLogitsCapture(CustomTestCase):
    def test_mixed_decode_capture_survives_in_place_sampling(self):
        batch, num_tail = _decode_batch([_req(False), _req(True)])
        logits = torch.randn((2 + num_tail, 4))
        leader_row = logits[1].clone()
        output = LogitsProcessorOutput(next_token_logits=logits)
        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, positions=torch.zeros(2 + num_tail)
        )
        capture_pre_sample_logits(batch, forward_batch, output)
        output.next_token_logits.mul_(0)
        self.assertTrue(torch.equal(output.beam.leader_logits[0], leader_row))

    def test_vocab_shard_decode_logits_are_gathered(self):
        # A TP decode step sampled from vocabulary shards holds only this
        # rank's slice; beam selection needs the whole vocabulary.
        batch, num_tail = _decode_batch([_req(False), _req(True)])
        rows, vocab, tp = 2 + num_tail, 10, 2
        width = vocab // tp
        full = torch.randn((rows, vocab))

        class _Group:
            world_size = tp

            def all_gather_into_tensor(self, out, local):
                ranks = [full[:, r * width : (r + 1) * width] for r in range(tp)]
                out.copy_(torch.stack(ranks).reshape(-1))

        output = LogitsProcessorOutput(
            next_token_logits=full[:, :width].clone(),
            next_token_logits_layout=LogitsLayout(
                kind="vocab",
                vocab=VocabShard(start=0, valid=width, vocab_size=vocab),
            ),
        )
        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE, positions=torch.zeros(rows)
        )
        with patch(
            "sglang.srt.layers.logits_layout.get_parallel",
            return_value=SimpleNamespace(tp_group=_Group()),
        ):
            capture_pre_sample_logits(batch, forward_batch, output)
        self.assertIsNone(output.next_token_logits_layout)
        self.assertTrue(torch.equal(output.next_token_logits, full[:2]))
        self.assertTrue(torch.equal(output.beam.leader_logits[0], full[1]))
        self.assertTrue(torch.equal(output.beam.tail_logits, full[2:]))


if __name__ == "__main__":
    unittest.main()
