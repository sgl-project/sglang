"""CUDA runtime staging: shrinking/reordered request rows and stable RS buffers."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.speculative.dmtp_worker import DMTPWorkerV2, _T1Proposer
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")


class TestDMTPPrepareCUDA(CustomTestCase):
    def test_t1_one_graph_handles_greedy_rs_and_row_reorder(self):
        bs, k, h = 4, 16, 256
        logits = torch.randn(bs, k, device="cuda")
        logits[:, :2] = 10.0
        ids = torch.arange(bs * k, device="cuda").view(bs, k)
        hidden = torch.randn(bs, h, device="cuda", dtype=torch.bfloat16)
        rows = torch.tensor([5, 1, 3, 0], device="cuda")
        temps = torch.ones(bs, device="cuda")
        greedy = torch.ones(bs, device="cuda", dtype=torch.bool)
        uniforms = torch.empty(bs, device="cuda")
        state = SimpleNamespace(
            tokens=torch.full((8,), -1, device="cuda", dtype=torch.int64),
            candidate_ids=torch.full((8, k), -1, device="cuda", dtype=torch.int64),
            q=torch.full((8, k), -1.0, device="cuda"),
            residual=torch.full((8, h), -1.0, device="cuda", dtype=torch.bfloat16),
        )
        proposer = _T1Proposer(
            mixer=SimpleNamespace(mix=lambda x: (x, None)),
            lm_head=None,
            conditioner=lambda x: x * 2,
            top_k=k,
            state=state,
            max_bs=bs,
            device="cuda",
        )
        pointers = [x.data_ptr() for x in vars(state).values()]
        with patch(
            "sglang.srt.speculative.dmtp_worker.candidate_topk",
            return_value=(ids, logits, None),
        ):
            for _ in range(3):
                proposer.propose(hidden, rows, temps, greedy, uniforms.uniform_())
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                proposer.propose(hidden, rows, temps, greedy, uniforms.uniform_())
            for step in range(6):
                temps.fill_(0.6 if step % 2 else 0.8)
                greedy.fill_(step % 3 == 0)
                greedy[0] = True
                rows.copy_(rows.roll(1))
                before = torch.cuda.get_rng_state().clone()
                graph.replay()
                torch.cuda.synchronize()
                self.assertFalse(torch.equal(before, torch.cuda.get_rng_state()))
                q = (logits / temps[:, None]).softmax(-1)
                argmax = logits.argmax(-1)
                q[greedy] = torch.nn.functional.one_hot(argmax[greedy], k).float()
                choice = (q.cumsum(-1) < uniforms[:, None]).sum(-1).clamp_max(k - 1)
                choice[greedy] = argmax[greedy]
                self.assertTrue(
                    torch.equal(
                        state.tokens[rows], ids.gather(1, choice[:, None])[:, 0]
                    )
                )
                self.assertTrue(torch.equal(state.q[rows], q))
                self.assertTrue(torch.equal(state.residual[rows], hidden * 2))
                self.assertEqual(pointers, [x.data_ptr() for x in vars(state).values()])

    def test_reorder_shrink_and_stable_buffers(self):
        for draft_width in (8, 9):
            for captured_sampler in (False, True):
                worker = object.__new__(DMTPWorkerV2)
                worker.draft_block_size = draft_width
                worker.block_size = 9
                worker._mask_offsets = torch.arange(1, draft_width - 1, device="cuda")
                rows, h, k = 12, 256, 16
                worker._t1_tokens_buf = torch.empty(
                    rows, device="cuda", dtype=torch.int64
                )
                worker._selector_candidate_buf = torch.empty(
                    rows, 8, k, device="cuda", dtype=torch.int64
                )
                worker._selector_q_buf = torch.empty(rows, 8, k, device="cuda")
                sampler = SimpleNamespace(
                    max_bs=8,
                    sampling_enabled=True,
                    candidate_out=torch.full(
                        (8, 8, k), -1, device="cuda", dtype=torch.int64
                    ),
                    q_out=torch.full((8, 8, k), -1.0, device="cuda"),
                    temperatures=torch.empty(8, device="cuda"),
                    greedy_mask=torch.empty(8, device="cuda", dtype=torch.bool),
                )
                worker._draft_sampler = sampler if captured_sampler else None
                state = worker._t1_state = SimpleNamespace(
                    tokens=torch.arange(rows, device="cuda") + 100,
                    candidate_ids=torch.arange(rows * k, device="cuda").view(rows, k),
                    q=torch.randn(rows, k, device="cuda").softmax(-1),
                    residual=torch.randn(rows, h, device="cuda", dtype=torch.bfloat16),
                )
                pointers = []
                # Reuse request slots after shrink; two successive PV writers
                # feed the same stable state, not a retained slot output alias.
                for step, indices in enumerate(
                    ([9, 2, 7, 1], [1, 9], [7, 2, 9, 1], [2])
                ):
                    index = torch.tensor(indices, device="cuda")
                    bs = len(indices)
                    info = SimpleNamespace(
                        temperatures=torch.tensor(
                            [0.0, 0.6, 0.8, 1.0e-6], device="cuda"
                        )[:bs, None],
                        top_ks=torch.tensor([1, 16, 16, 1], device="cuda")[:bs],
                    )
                    # Explicit event makes the side-stream write/read order deterministic.
                    side = torch.cuda.Stream()
                    side.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(side):
                        state.tokens.add_(1)
                        state.residual.add_(0.125)
                        done = torch.cuda.Event()
                        done.record()
                    torch.cuda.current_stream().wait_event(done)
                    block = torch.full((bs, 9), 1000, device="cuda", dtype=torch.int64)
                    block[:, 0] = 50
                    embeds = torch.randn(
                        bs * draft_width, h, device="cuda", dtype=torch.bfloat16
                    )
                    expected = embeds.clone().view(bs, draft_width, h)
                    expected[:, 1].add_(state.residual[index])
                    worker._fill_draft_block(
                        SimpleNamespace(req_pool_indices=index, sampling_info=info),
                        block,
                    )
                    result = worker._condition_draft_embeds(embeds)
                    worker._stage_draft_sampler(bs=bs, sampling_info=info)
                    self.assertTrue(torch.equal(result.view_as(expected), expected))
                    self.assertTrue(torch.equal(block[:, 1], state.tokens[index]))
                    self.assertTrue(
                        torch.equal(
                            worker._t1_candidate_ids, state.candidate_ids[index]
                        )
                    )
                    self.assertTrue(torch.equal(worker._t1_q, state.q[index]))
                    self.assertTrue(
                        torch.equal(block[:, 0], torch.full_like(block[:, 0], 50))
                    )
                    for slot in range(2, draft_width):
                        self.assertTrue(torch.all(block[:, slot] == 1000 + slot - 1))
                    if draft_width == 8:
                        self.assertTrue(torch.all(block[:, 8] == 1000))
                    if captured_sampler:
                        self.assertTrue(
                            torch.equal(
                                sampler.temperatures[:bs],
                                info.temperatures.flatten().clamp_min(1.0e-5),
                            )
                        )
                        self.assertTrue(
                            torch.equal(sampler.greedy_mask[:bs], info.top_ks <= 1)
                        )
                        self.assertTrue(torch.all(sampler.candidate_out[:, 1:] == -1))
                    pointers.append(
                        (
                            worker._t1.data_ptr(),
                            worker._t1_candidate_ids.data_ptr(),
                            worker._t1_q.data_ptr(),
                        )
                    )
                self.assertEqual(len(set(pointers)), 1)


if __name__ == "__main__":
    unittest.main()
