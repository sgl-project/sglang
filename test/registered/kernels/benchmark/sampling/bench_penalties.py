import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.jit.benchmark.utils import create_random
from sglang.kernels.ops.sampling.penalties import apply_penalties as jit_apply_penalties
from sglang.srt.sampling.penalties import (
    _compute_logit_penalties,
    apply_scaling_penalties,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=40, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)


def torch_apply_penalties(
    logits: torch.Tensor,
    batch_indices: torch.Tensor,
    penalty_indices: torch.Tensor,
    counts: torch.Tensor,
    lens: torch.Tensor,
    frequency: torch.Tensor,
    presence: torch.Tensor,
    repetition: torch.Tensor,
    min_new_tokens: torch.Tensor,
    stop_token_ids: torch.Tensor,
) -> None:
    """Faithfully matches PenaltyRows._build_logit_penalties() + _to_batch() + apply()."""
    n = penalty_indices.shape[0]
    bs = logits.shape[0]
    additive, scaling = _compute_logit_penalties(
        counts[penalty_indices],
        lens[penalty_indices],
        frequency[penalty_indices].view(n, 1),
        presence[penalty_indices].view(n, 1),
        repetition[penalty_indices].view(n, 1),
        min_new_tokens[penalty_indices].view(n, 1),
        stop_token_ids[penalty_indices],
    )
    if additive is not None:
        if n < bs:
            full_additive = torch.zeros(
                (bs, additive.shape[1]), dtype=additive.dtype, device=additive.device
            )
            full_additive[batch_indices] = additive
            additive = full_additive
        logits.add_(additive)
    if scaling is not None:
        if n < bs:
            full_scaling = torch.ones(
                (bs, scaling.shape[1]), dtype=scaling.dtype, device=scaling.device
            )
            full_scaling[batch_indices] = scaling
            scaling = full_scaling
        apply_scaling_penalties(logits, scaling)


FN_MAP = {
    "jit": jit_apply_penalties,
    "torch": torch_apply_penalties,
}


def _make_inputs(vocab_size: int, batch_size: int, num_penalized: int):
    device = "cuda"
    logits = create_random(batch_size, vocab_size, dtype=torch.float32, device=device)
    batch_indices = torch.arange(num_penalized, dtype=torch.int64, device=device)
    penalty_indices = torch.arange(num_penalized, dtype=torch.int64, device=device)
    counts = torch.zeros((num_penalized, vocab_size), dtype=torch.int32, device=device)
    gen = torch.Generator(device=device).manual_seed(0)
    history = torch.randint(
        0, vocab_size, (num_penalized, 500), generator=gen, device=device
    )
    counts.scatter_add_(1, history, torch.ones_like(history, dtype=torch.int32))
    lens = torch.full((num_penalized,), 500, dtype=torch.int32, device=device)
    frequency = torch.full((num_penalized,), 0.25, dtype=torch.float32, device=device)
    presence = torch.full((num_penalized,), 0.2, dtype=torch.float32, device=device)
    repetition = torch.full((num_penalized,), 1.1, dtype=torch.float32, device=device)
    min_new_tokens = torch.full((num_penalized,), 600, dtype=torch.int32, device=device)
    stop_token_ids = (
        torch.tensor([[0, 1, 2, vocab_size - 1]], dtype=torch.int64, device=device)
        .expand(num_penalized, 4)
        .contiguous()
    )
    return (
        logits,
        batch_indices,
        penalty_indices,
        counts,
        lens,
        frequency,
        presence,
        repetition,
        min_new_tokens,
        stop_token_ids,
    )


# Full-batch (n == B) gated benchmark: logits + counts is the symmetric active
# working set for both jit and torch, so CUDA-graph rotation keeps L2 cold.
@marker.parametrize("vocab_size", [32000, 129280, 152064, 262144], [152064])
@marker.parametrize("batch_size", [1, 32, 128, 256], [1, 128])
@marker.benchmark("impl", ["jit", "torch"], gate=["jit"])
def benchmark(vocab_size: int, batch_size: int, impl: str):
    inputs = _make_inputs(vocab_size, batch_size, batch_size)
    logits, counts = inputs[0], inputs[3]
    return marker.do_bench(
        FN_MAP[impl],
        input_args=inputs,
        graph_clone_args=(0, 3),
        memory_args=(logits, counts),
        memory_output=None,
    )


# Mixed-batch (B=128, n < B) sweep: uses eager per-iteration L2 flush instead
# of CUDA-graph rotation (rotating full [B, V] logits chooses too few copies to
# evict jit's n-row working set from L2), and caps total calls so in-place
# penalties stay finite. Not CI-gated because eager timings include launch cost.
@marker.parametrize("vocab_size", [152064, 262144], [152064])
@marker.parametrize("num_penalized", [1, 4, 13, 16, 32, 64], [1, 13])
@marker.benchmark(
    "impl",
    ["jit", "torch"],
    gate=[],
    gate_reason="mixed-batch sweep uses eager cold-L2 loop",
)
def benchmark_mixed(vocab_size: int, num_penalized: int, impl: str):
    inputs = _make_inputs(vocab_size, 128, num_penalized)
    logits, counts = inputs[0], inputs[3]
    return marker.do_bench(
        FN_MAP[impl],
        input_args=inputs,
        use_cuda_graph=False,
        warmup_iters=5,
        replay_iters=40,
        estimated_time_ms=None,
        memory_args=(logits[:num_penalized], counts),
        memory_output=None,
    )


if __name__ == "__main__":
    benchmark.run()
    benchmark_mixed.run()
