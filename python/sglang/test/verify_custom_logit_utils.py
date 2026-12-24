"""Shared helpers for base and extra test modules."""

from types import SimpleNamespace

import torch

from sglang.srt.sampling.custom_logit_processor import (
    UNCOMMITTED_OUTPUT_IDS_KEY,
    CustomLogitProcessor,
)
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.sampling.sampling_batch_info import (
    ProcessorRows,
    SamplingBatchInfo,
    SamplingFacts,
)
from sglang.srt.sampling.sampling_pipeline import VerifyStep
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.speculative.ngram_info import NgramVerifyInput

VOCAB = 32
ROOT = 1


class _Req:
    """A request stub, hashable like Req: the barrier's tokens key on it."""

    def __init__(self, **fields):
        self.__dict__.update(fields)


class _CountUp(CustomLogitProcessor):
    """Forces the token after the last one the row sees, its uncommitted output
    ids included."""

    supports_uncommitted_output_ids = True

    def __call__(self, logits, custom_param_list):
        for i, params in enumerate(custom_param_list):
            req = params["__req__"]
            last = [*req.output_ids, *params.get(UNCOMMITTED_OUTPUT_IDS_KEY, ())][-1]
            logits[i, :] = -float("inf")
            logits[i, last + 1] = 0.0
        return logits


class _CountUpWithoutUncommitted(_CountUp):
    supports_uncommitted_output_ids = False


def _chain():
    # root -> 2 -> 3; the target logits favor 2, 3, then the bonus 4
    return dict(
        tokens=[ROOT, 2, 3],
        next_token=[1, 2, -1],
        next_sibling=[-1, -1, -1],
        argmax=[2, 3, 4],
    )


def _tree():
    # root -> {2 -> 3, 5}; the target logits favor 2, 3, then the bonus 4
    return dict(
        tokens=[ROOT, 2, 5, 3],
        next_token=[1, 3, -1, -1],
        next_sibling=[-1, 2, -1, -1],
        argmax=[2, 3, 9, 4],
    )


def _host_tree(layout, bs):
    return HostVerifyTree.from_host(
        torch.tensor([layout["next_token"]] * bs),
        torch.tensor([layout["next_sibling"]] * bs),
        torch.tensor([layout["tokens"]] * bs),
    )


def _sampling_info(processor, *, greedy, device):
    # Request 0 runs the processor after its committed output; request 1 has none.
    req = _Req(output_ids=[5, ROOT])
    return SamplingBatchInfo(
        temperatures=torch.ones((2, 1), device=device),
        top_ps=torch.ones(2, device=device),
        top_ks=torch.full((2,), VOCAB, dtype=torch.int32, device=device),
        min_ps=torch.zeros(2, device=device),
        vocab_size=VOCAB,
        facts=SamplingFacts(
            all_greedy=greedy, any_greedy=greedy, custom_logit_processor=True
        ),
        custom_params=[{"__req__": req}, None],
        custom_logit_processors=[
            ProcessorRows(
                processor=processor,
                rows_host=[0],
                rows=torch.tensor([0], device=device),
            )
        ],
        device=device,
    )


def _batch(processor, *, greedy, device):
    info = _sampling_info(processor, greedy=greedy, device=device)
    return SimpleNamespace(
        reqs=[info.custom_params[0]["__req__"], _Req()],
        device=device,
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        seq_lens=torch.tensor([7, 11], device=device),
        sampling_info=info,
        req_pool_indices=torch.tensor([3, 5], device=device),
        return_logprob=False,
    )


def _verify(batch, verify_input):
    return VerifyStep(
        batch=batch,
        rows=VerifyRows.tree(verify_input, full_mask=False),
        watermark=None,
    )


def _verify_input(layout, *, kind, bs):
    n = len(layout["tokens"])
    tensors = dict(
        draft_token=torch.tensor(layout["tokens"] * bs, device="cuda"),
        retrieve_index=torch.arange(bs * n, device="cuda").view(bs, n),
        retrieve_next_token=torch.tensor([layout["next_token"]] * bs, device="cuda"),
        retrieve_next_sibling=torch.tensor(
            [layout["next_sibling"]] * bs, device="cuda"
        ),
        custom_mask=torch.ones(bs * n * n, dtype=torch.bool, device="cuda"),
        positions=None,
    )
    if kind == "ngram":
        return NgramVerifyInput(draft_token_num=n, **tensors)
    return SimpleNamespace(
        draft_token_num=n,
        max_tree_depth=3,
        tree_topk=1 if kind == "eagle-chain" else 2,
        draft_probs=None,
        **tensors,
    )


def _logits(layout, bs, *, peak):
    n = len(layout["tokens"])
    logits = torch.zeros((bs * n, VOCAB), device="cuda")
    for b in range(bs):
        for i, token in enumerate(layout["argmax"]):
            logits[b * n + i, token] = peak
    return logits
