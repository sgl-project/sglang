import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.beam_search.batch_tail import BeamTail, BeamTailEntry
from sglang.srt.beam_search.logits_capture import capture_pre_sample_logits
from sglang.srt.beam_search.trie_config import TrieOutputHeadConfig
from sglang.srt.beam_search.trie_output_head import BeamTrieOutputHead
from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
    LogitsProcessorOutput,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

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
    @torch.inference_mode()
    def test_trie_dense_decode_graphs_share_rounded_logits(self):
        """Ordinary graph buckets must not each retain full-vocabulary logits."""
        for fp32 in (False, True):
            with self.subTest(fp32=fp32):
                self._check_trie_dense_decode(fp32)

    def _check_trie_dense_decode(self, fp32):
        with published_topology(enable_fp32_lm_head=fp32):
            processor = LogitsProcessor(SimpleNamespace(vocab_size=8))
            processor.beam_trie_output_head = BeamTrieOutputHead(
                TrieOutputHeadConfig("unused", 2, 2, 3), vocab_size=8
            )
            head = torch.nn.Linear(2, 8, bias=False, dtype=torch.bfloat16)
            # The first dot product is halfway between two BF16 values.
            head.weight.copy_(torch.tensor([[1.0, 1 / 256]]).expand(8, -1))
            hidden = torch.tensor([[1, 1], [2, 0]], dtype=torch.bfloat16)
            buffer = torch.full((2, 8), float("nan"))
            for rows in (2, 1):
                meta = LogitsMetadata(
                    forward_mode=ForwardMode.DECODE,
                    next_token_logits_buffer=buffer[:rows],
                )
                ids = torch.zeros(rows, dtype=torch.long)
                eager = processor(ids, hidden[:rows], head, meta).next_token_logits
                self.assertNotEqual(eager.data_ptr(), buffer.data_ptr())
                with (
                    model_capture_mode(),
                    patch.object(
                        processor, "_compute_lm_head", wraps=processor._compute_lm_head
                    ) as projection,
                ):
                    result = processor(ids, hidden[:rows], head, meta)
                if fp32:
                    # CUDA uses a different FP32 kernel when given an out tensor.
                    self.assertIsNone(projection.call_args.kwargs.get("out"))
                self.assertEqual(result.next_token_logits.data_ptr(), buffer.data_ptr())
                self.assertEqual(result.next_token_logits.dtype, torch.float32)
                self.assertTrue(torch.equal(result.next_token_logits, eager))
                expected = 1 + 1 / 256 if fp32 else 1.0
                self.assertEqual(result.next_token_logits[0, 0].item(), expected)

                prefill = LogitsMetadata(
                    forward_mode=ForwardMode.EXTEND,
                    next_token_logits_buffer=buffer[:rows],
                    extend_seq_lens=torch.ones_like(ids),
                )
                # The linear head cannot run the compact projection. Its beam
                # fallback must still own its output across ordinary replays.
                meta.beam_trie_levels = ids
                with model_capture_mode():
                    extend = processor(ids, hidden[:rows], head, prefill)
                    fallback = processor(ids, hidden[:rows], head, meta)
                buffer.fill_(float("nan"))
                self.assertTrue(torch.equal(extend.next_token_logits, eager))
                self.assertTrue(torch.equal(fallback.next_token_logits, eager))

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


if __name__ == "__main__":
    unittest.main()
