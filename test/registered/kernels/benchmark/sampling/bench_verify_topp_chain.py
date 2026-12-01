"""Sampled top-k 1 chain verify, MTP5 rows (6 per request), GLM-5-class vocabulary:
verify_topp_chain + the fused chain acceptance against the reference path (JIT softmax,
deterministic AIR top-p renorm, coins, target-only tree sampler; one-CTA or multi-CTA).
The reference's rank-0 broadcast of the result is not included."""

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.benchmark import marker
from sglang.kernels.jit.benchmark.utils import create_random
from sglang.kernels.jit.utils import is_hip_runtime
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=20, stage="base-b-kernel-benchmark", runner_config="1-gpu-b200"
)

NUM_DRAFT = 6
TOP_P = 0.95


def _tree(bs: int, device):
    index = torch.arange(bs * NUM_DRAFT, device=device, dtype=torch.int64)
    nxt = torch.arange(1, NUM_DRAFT + 1, device=device, dtype=torch.int64).repeat(bs, 1)
    nxt[:, -1] = -1
    return index.view(bs, NUM_DRAFT), nxt, torch.full_like(nxt, -1)


def chain(logits, temperatures, top_ps, candidates, index, nxt, sibling, state):
    from sglang.kernels.ops.sampling.verify_topp_chain import verify_topp_chain_sample
    from sglang.kernels.ops.speculative.eagle import chain_accept

    bs = candidates.shape[0]
    tokens, _ = verify_topp_chain_sample(
        logits, temperatures, top_ps, NUM_DRAFT, 12345, want_argmax=False, state=state
    )
    target = tokens.view(bs, NUM_DRAFT)
    chain_accept(
        predict=torch.empty((bs * NUM_DRAFT,), dtype=torch.int32, device=logits.device),
        accept_index=torch.empty(
            (bs, NUM_DRAFT), dtype=torch.int32, device=logits.device
        ),
        num_correct_drafts=torch.empty((bs,), dtype=torch.int32, device=logits.device),
        candidates=candidates,
        retrieve_index=index,
        retrieve_next_token=nxt,
        retrieve_next_sibling=sibling,
        target_predict=target,
        bonus_target=target,
        simulated_acc_len=None,
        real_draft_tokens=False,
        verify=True,
        finish=True,
    )


def _reference(multi_cta: bool):
    def run(logits, temperatures, top_ps, candidates, index, nxt, sibling, state):
        from flashinfer.sampling import top_p_renorm_probs

        from sglang.kernels.ops.sampling import softmax
        from sglang.kernels.ops.sampling.top_p_renorm_multi_cta import (
            air_top_p_renorm_multi_cta,
        )
        from sglang.kernels.ops.speculative.sampling import (
            tree_speculative_sampling_target_only,
            tree_speculative_sampling_target_only_multi_cta,
        )

        bs = candidates.shape[0]
        probs = softmax(logits, temperatures, rows_per_request=NUM_DRAFT)
        row_top_ps = top_ps.repeat_interleave(NUM_DRAFT, dim=0)
        if multi_cta:
            probs = air_top_p_renorm_multi_cta(probs, row_top_ps)
        else:
            probs = top_p_renorm_probs(probs, row_top_ps, is_deterministic=True)
        target_probs = probs.view(bs, NUM_DRAFT, -1)
        sample = (
            tree_speculative_sampling_target_only_multi_cta
            if multi_cta
            else tree_speculative_sampling_target_only
        )
        sample(
            torch.zeros((bs * NUM_DRAFT,), dtype=torch.int32, device=logits.device),
            torch.full((bs, NUM_DRAFT), -1, dtype=torch.int32, device=logits.device),
            torch.empty((bs,), dtype=torch.int32, device=logits.device),
            candidates,
            index,
            nxt,
            sibling,
            torch.rand((bs, NUM_DRAFT), device=logits.device),
            torch.rand((bs,), device=logits.device),
            target_probs,
            torch.zeros_like(target_probs),
            1.0,
            1.0,
            True,
        )

    return run


FN_MAP = {
    "chain_topp": chain,
    "reference": _reference(False),
    "reference_multi_cta": _reference(True),
}


@marker.parametrize("vocab_size", [154880], [154880])
@marker.parametrize("batch_size", [1, 2, 4, 8, 12, 16, 24, 32, 64], [1, 8, 32])
@marker.benchmark(
    "impl", ["chain_topp", "reference", "reference_multi_cta"], gate=["chain_topp"]
)
def benchmark(vocab_size: int, batch_size: int, impl: str):
    from sglang.kernels.ops.sampling.verify_topp_chain import new_state

    logits = create_random(batch_size * NUM_DRAFT, vocab_size, dtype=torch.float32)
    temperatures = torch.ones((batch_size, 1), device=logits.device)
    top_ps = torch.full((batch_size,), TOP_P, device=logits.device)
    candidates = torch.randint(
        0, vocab_size, (batch_size, NUM_DRAFT), device=logits.device
    )
    return marker.do_bench(
        FN_MAP[impl],
        input_args=(
            logits,
            temperatures,
            top_ps,
            candidates,
            *_tree(batch_size, logits.device),
            new_state(logits.device),
        ),
    )


if __name__ == "__main__":
    if is_hip_runtime() or not current_arch().is_sm(10):
        print("The reference JIT softmax requires an SM100-family CUDA GPU. Skipping.")
    else:
        benchmark.run()
