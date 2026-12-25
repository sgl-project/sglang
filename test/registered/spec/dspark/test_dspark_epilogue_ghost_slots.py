"""Regression: query-only FA3 graph slots are not DSpark acceptance rows."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.dspark_components.dspark_verify import DsparkVerifyEpilogue
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


class TestDsparkEpilogueGhostSlots(unittest.TestCase):
    @torch.inference_mode()
    def test_capture_and_replay_with_query_only_slots(self):
        capacity, slots, width, tier = 32, 60, 8, 256
        device = torch.device("cuda")

        def epilogue():
            return DsparkVerifyEpilogue(
                max_bs=capacity,
                verify_num_draft_tokens=width,
                device=device,
                tp_sync=SimpleNamespace(sync=lambda *_: None),
            )

        actual, reference = epilogue(), epilogue()
        runner = SimpleNamespace(
            model_runner=SimpleNamespace(is_draft_worker=False),
            ragged_verify_mode=True,
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=slots,
            input_ids=torch.zeros(tier, dtype=torch.int64, device=device),
            seq_lens=torch.arange(slots, dtype=torch.int64, device=device) + 100,
            req_pool_indices=torch.arange(slots, dtype=torch.int64, device=device),
        )
        out = LogitsProcessorOutput(
            next_token_logits=torch.zeros(tier, 64, device=device),
            hidden_states=torch.zeros(tier, 8, device=device),
        )

        def stage(n, offset):
            lengths = [1 + (i + offset) % width for i in range(n)]
            lens = torch.tensor(lengths, dtype=torch.int64, device=device)
            live_tokens = sum(lengths)
            for ep in (actual, reference):
                ep.begin_step(lens, armed=False)
                ep.draft_tokens_buf.zero_()
            # Real payload is a sequence of independently accepted candidates.
            # Poison the ghost suffix differently on each replay.
            batch.input_ids.fill_(63 - offset)
            out.next_token_logits.fill_(float(100 + offset))
            out.hidden_states.fill_(float(-100 - offset))
            pos = 0
            for i, length in enumerate(lengths):
                ids = (torch.arange(width, device=device) + i + offset) % 64
                batch.input_ids[pos : pos + length].copy_(ids[:length])
                out.next_token_logits[pos : pos + length].zero_()
                out.next_token_logits[pos : pos + length].scatter_(
                    1, ((ids[:length] + 1) % 64).view(-1, 1), 10.0
                )
                out.hidden_states[pos : pos + length].fill_(float(i + offset))
                for ep in (actual, reference):
                    ep.draft_tokens_buf[i * (width - 1) : (i + 1) * (width - 1)].copy_(
                        ids[1:]
                    )
                pos += length
            return live_tokens

        stage(capacity, 0)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            actual.capture_hook(runner, out, batch, tier)
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual.capture_hook(runner, out, batch, tier)

        for n, offset in ((capacity, 1), (19, 2), (capacity, 3)):
            with self.subTest(live_requests=n, offset=offset):
                live = stage(n, offset)
                # No graph-only rows or query-only tokens in the oracle.
                reference(
                    compact_logits=out.next_token_logits[:live],
                    compact_hidden=out.hidden_states[:live],
                    input_ids=batch.input_ids[:live],
                    seq_lens=batch.seq_lens[:n],
                    req_pool_indices=batch.req_pool_indices[:n],
                    bs=n,
                )
                graph.replay()
                torch.cuda.synchronize()
                for field in ("strided_logits", "strided_hidden"):
                    torch.testing.assert_close(
                        getattr(actual, field)[: n * width],
                        getattr(reference, field)[: n * width],
                        atol=0,
                        rtol=0,
                    )
                a, b = actual.read_accept(n), reference.read_accept(n)
                for field in (
                    "num_correct_drafts",
                    "bonus_tokens",
                    "cap_trim_lens",
                    "accept_lens",
                    "new_seq_lens",
                    "tokens",
                ):
                    torch.testing.assert_close(
                        getattr(a, field), getattr(b, field), atol=0, rtol=0
                    )


if __name__ == "__main__":
    unittest.main()
