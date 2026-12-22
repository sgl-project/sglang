"""CUDA coverage for XPress refinement and the DFlash draft capture tail."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from sglang.kernels.ops.sampling.topk import radix_topk
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.models.xpress import XPressRefinerHead
from sglang.srt.speculative.dflash_worker_v2 import _XPressDraftSampler
from sglang.srt.speculative.draft_worker_common import make_draft_sampler_capture_hook
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


@torch.inference_mode()
def _check_fused_jacobi_matches_reference(topc, block_size, rank):
    torch.manual_seed(17)
    head = XPressRefinerHead(
        61, 32, block_size, rank=rank, mlp_hidden=2 * rank, topc=topc
    ).to(device="cuda", dtype=torch.bfloat16)
    head.fold_from_raw_(torch.randn_like(head.mix_L) * 0.1)
    head.build_fused_buffers()
    assert ("w2_t" in head._fused_buf) == (topc == 0)
    base = torch.randn(2, block_size, 61, device="cuda", dtype=torch.bfloat16)
    hidden = torch.randn(2, block_size, 32, device="cuda", dtype=torch.bfloat16)
    anchor = torch.randint(0, 61, (2,), device="cuda")
    block = torch.cat([anchor[:, None], base[:, 1:].argmax(dim=-1)], dim=1)
    candidates = (
        radix_topk(base[:, 1:].reshape(-1, 61), topc)[1].view(2, block_size - 1, topc)
        if topc
        else None
    )
    cache = head.hidden_cache(hidden)
    # The fused kernel rounds BF16 intermediates at different boundaries from
    # eager PyTorch. Check the score gap independently at each Jacobi pass.
    for passes in range(1, 5):
        prev = torch.cat([anchor[:, None], block[:, :-1]], dim=1)
        scores = (base + head.refine_bias(prev, cache))[:, 1:]
        actual = head.jacobi_refine_greedy(base, hidden, anchor, passes)
        selected_scores = scores.gather(-1, actual.unsqueeze(-1)).squeeze(-1)
        if candidates is not None:
            assert (candidates == actual.unsqueeze(-1)).any(dim=-1).all().item()
            scores = scores.gather(-1, candidates)
        torch.testing.assert_close(
            selected_scores, scores.amax(dim=-1), rtol=0, atol=0.02
        )
        block[:, 1:] = actual


@torch.inference_mode()
def _check_graph_replays_each_blocks_strided_anchor(topc):
    """The second block must read its own anchor, even when the padding differs."""
    batch_size, block_size, hidden_size, rank = 2, 16, 32, 256
    vocab_size = 520 if topc else 4104
    first_token, last_token = 1, vocab_size - 1
    device, dtype = "cuda", torch.bfloat16
    head = XPressRefinerHead(
        vocab_size, hidden_size, block_size, rank=rank, topc=topc
    ).to(device=device, dtype=dtype)
    for param in head.parameters():
        if param is not head.mix_L:
            param.zero_()
    # The first slot's winner depends on the anchor entering through the mixer.
    head.mix_L[0, 1, 0] = 1
    head.w1.weight[first_token, 0] = 1
    head.w1.weight[last_token, 0] = -1
    head.in_proj.weight[0, 2 * rank] = 1
    head.w2.weight[first_token, 0] = 1
    head.w2.weight[last_token, 0] = -1
    head.build_fused_buffers()
    lm_head = nn.Linear(hidden_size, vocab_size, bias=False, device=device, dtype=dtype)
    lm_head.weight.zero_()
    lm_head.weight[[first_token, last_token], 0] = 1
    draft_model = SimpleNamespace(
        config=SimpleNamespace(vocab_size=vocab_size, hidden_size=hidden_size),
        xpress_head=head,
        num_jacobi_passes=6,
    )
    sampler = _XPressDraftSampler(
        draft_model=draft_model,
        lm_head=lm_head,
        block_size=block_size,
        max_bs=batch_size,
        device=device,
    )
    hidden = torch.zeros(
        batch_size * block_size, hidden_size, device=device, dtype=dtype
    )
    hidden[:, 0] = 1
    block_ids = torch.ones((batch_size, block_size), device=device, dtype=torch.int64)
    block_ids[1, 0] = last_token
    batch = SimpleNamespace(
        input_ids=block_ids.flatten(),
        req_pool_indices=torch.arange(batch_size, device=device),
    )
    result = LogitsProcessorOutput(next_token_logits=None, hidden_states=hidden)
    hook = make_draft_sampler_capture_hook(sampler)

    current_stream = torch.cuda.current_stream()
    capture_stream = torch.cuda.Stream()
    capture_stream.wait_stream(current_stream)
    with torch.cuda.stream(capture_stream):
        sampler(hidden, batch.input_ids)
    current_stream.wait_stream(capture_stream)

    eager = sampler.out.clone()
    expected = torch.tensor([first_token, last_token], device=device)
    torch.testing.assert_close(eager.view(batch_size, -1)[:, 0], expected)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        hook(None, result, batch, batch.input_ids.numel())

    graph.replay()
    torch.testing.assert_close(sampler.out, eager)

    block_ids[:, 0].copy_(expected.flip(0))
    graph.replay()
    replayed = sampler.out.clone()
    sampler(hidden, batch.input_ids)
    torch.testing.assert_close(replayed, sampler.out)
    torch.testing.assert_close(replayed.view(batch_size, -1)[:, 0], expected.flip(0))

    # Reload a packed projection without recapturing. Replay must see the new
    # projection at the same storage address and now prefer the opposite token.
    head.in_proj.weight[0, 2 * rank] = -1
    head.build_fused_buffers()
    graph.replay()
    torch.testing.assert_close(sampler.out.view(batch_size, -1)[:, 0], expected)


@unittest.skipUnless(
    torch.cuda.is_available() and torch.version.hip is None, "requires NVIDIA CUDA"
)
class TestXPressCuda(CustomTestCase):
    def test_fused_jacobi_matches_reference(self):
        # Exercise the production-sized latent mixer and MLP with nonzero
        # weights as well as the smaller reference case.
        for block_size, rank in ((8, 32), (16, 256)):
            for topc in (0, 8):
                with self.subTest(topc=topc, block_size=block_size, rank=rank):
                    _check_fused_jacobi_matches_reference(topc, block_size, rank)

    def test_graph_replays_each_blocks_strided_anchor(self):
        for topc in (0, 512):
            with self.subTest(topc=topc):
                _check_graph_replays_each_blocks_strided_anchor(topc)


if __name__ == "__main__":
    unittest.main()
